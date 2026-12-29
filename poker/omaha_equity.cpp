// Compare cached Omaha ranks and aggregate check-down equity by hand, opponent and turn.

#include "omaha_equity.hpp"
#include "equity/prepare.hpp"
#include "omaha_ranks.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace river::plo {
namespace {

struct Distribution {
    double weight = 0;
    double sum = 0;
    double squares = 0;
    double low = 0;
    double high = 0;

    void add(double value, double w) {
        weight += w;
        sum += value * w;
        squares += w * value * value;
        if (value < .25) low += w;
        if (value > .75) high += w;
    }

    EquityDistribution finish() const {
        if (weight == 0) return {};

        const double mean = sum / weight;
        const double variance = std::max(0., squares / weight - mean * mean);
        return {mean, std::sqrt(variance), low / weight, high / weight};
    }
};

struct WeightedScore {
    double points = 0;
    double weight = 0;
};

struct HandTotals {
    Distribution matchup;
    WeightedScore showdown;
    std::array<WeightedScore, deck_size> turns{};
    Distribution opponent;

    FlopEquity result(double probability) const {
        Distribution turn;
        for (const auto& t : turns) {
            if (t.weight > 0) turn.add(t.points / t.weight, t.weight);
        }

        return {probability, matchup.finish(), turn.finish(), opponent.finish()};
    }
};

equity::Counts compare(const FlopRanks& table, size_t i, size_t j) {
    const auto& left = table.rows[0][i];
    const auto& right = table.rows[1][j];
    equity::Counts scores{};

    for (size_t k = 0; k < table.runouts.size(); ++k) {
        if (!left[k] || !right[k]) continue;

        // Either drawn card can be the turn. The showdown result is identical.
        const int halves = (left[k] >= right[k]) + (left[k] > right[k]);
        const auto [a, b] = table.runouts[k];
        scores.turns[a].rivers++;
        scores.turns[b].rivers++;
        scores.turns[a].halves += halves;
        scores.turns[b].halves += halves;
    }

    return scores;
}

void accumulate(const equity::Counts& scores, HandTotals& oop, HandTotals& ip, double oop_weight,
                double ip_weight) {
    int count = 0;
    int points = 0;
    for (CardId turn = 0; turn < deck_size; ++turn) {
        const auto [rivers, halves] = scores.turns[turn];
        count += rivers;
        points += halves;

        oop.turns[turn].weight += rivers * ip_weight;
        oop.turns[turn].points += .5 * halves * ip_weight;
        ip.turns[turn].weight += rivers * oop_weight;
        ip.turns[turn].points += (rivers - .5 * halves) * oop_weight;
    }

    // Keep raw showdown sums as well. Rounding each matchup to an equity
    // before combining them can change the opponent variance near zero.
    oop.showdown.weight += count * ip_weight;
    oop.showdown.points += .5 * points * ip_weight;
    ip.showdown.weight += count * oop_weight;
    ip.showdown.points += (count - .5 * points) * oop_weight;
    oop.matchup.add(.5 * points / count, ip_weight);
    ip.matchup.add((count - .5 * points) / count, oop_weight);
}

// Both backends reduce integer counts in physical hand order. This keeps
// weighted sums and strict equity thresholds identical even for decimal weights.
EquityResult reduce(const std::array<Range, 2>& ranges, auto scores) {
    const auto& [left, right] = ranges;
    std::array<std::vector<HandTotals>, 2> totals;
    std::array<std::vector<std::uint64_t>, 2> masks;

    for (int p : {0, 1}) {
        totals[p].resize(ranges[p].size());
        masks[p].reserve(ranges[p].size());
        for (const auto& hand : ranges[p]) {
            if (!std::isfinite(hand.weight) || hand.weight <= 0 || hand.weight > 1)
                throw std::invalid_argument("Expected Omaha weights in (0, 1]");
            masks[p].push_back(hand.mask());
        }
    }

    // On the CPU the callback computes one matchup at a time. On the GPU it
    // supplies the next result downloaded from the current batch.
    double mass = 0;
    for (size_t i = 0; i < left.size(); ++i) {
        for (size_t j = 0; j < right.size(); ++j) {
            if (masks[0][i] & masks[1][j]) continue;

            accumulate(scores(i, j), totals[0][i], totals[1][j], left[i].weight, right[j].weight);
            mass += left[i].weight * right[j].weight;
        }
    }
    if (mass == 0) throw std::invalid_argument("No compatible Omaha deals");

    // Only now is each opponent's equity against the whole range available.
    std::array<std::vector<FlopEquity>, 2> result;
    for (int p : {0, 1}) {
        result[p].reserve(ranges[p].size());
        for (size_t i = 0; i < ranges[p].size(); ++i) {
            auto& hand = totals[p][i];
            for (size_t j = 0; j < ranges[1 - p].size(); ++j) {
                if (masks[p][i] & masks[1 - p][j]) continue;

                const auto& other = totals[1 - p][j].showdown;
                hand.opponent.add(other.points / other.weight, ranges[1 - p][j].weight);
            }
            const double probability = ranges[p][i].weight * hand.matchup.weight / mass;
            result[p].push_back(hand.result(probability));
        }
    }
    return result;
}

}  // namespace

RankFeatures rank_features(const FlopRanks::Row& ranks) {
    // The packed hand rank sorts correctly, but distances between packed
    // values have no poker meaning. Decode the category and leading rank.
    RankFeatures result{};
    int count = 0;
    for (const auto rank : ranks) {
        if (!rank) continue;
        const int category = rank >> 20;
        const int high = (rank >> 16) & 15;
        if (category < 0 || category > 8 || high < 2 || high > 14)
            throw std::invalid_argument("Invalid Omaha showdown rank");
        result[category]++;
        result[9 + category] += high - 2;
        count++;
    }
    if (!count) throw std::invalid_argument("No legal Omaha runouts");
    for (size_t i = 0; i < 9; ++i) {
        result[i] /= count;
        result[i + 9] /= 12 * count;
    }
    return result;
}

EquityResult flop_equity(std::string_view flop, const std::array<Range, 2>& ranges,
                         FlopRanks::Table* ranks) {
    FlopRanks table(flop, ranges);
    auto result = reduce(ranges, [&](size_t i, size_t j) { return compare(table, i, j); });
    if (ranks) *ranks = std::move(table.rows);
    return result;
}

EquityResult equity::aggregate(const std::array<Range, 2>& ranges, std::span<const Counts> scores) {
    size_t next = 0;
    auto result = reduce(ranges, [&](size_t, size_t) -> const Counts& {
        if (next == scores.size()) throw std::logic_error("Missing GPU matchup");
        return scores[next++];
    });
    if (next != scores.size()) throw std::logic_error("Unexpected GPU matchup");
    return result;
}

#ifndef POKER_CUDA
struct GpuEquity::Impl {};

GpuEquity::GpuEquity(size_t) {
    throw std::invalid_argument("GPU equity requires bazel build --config=cuda //poker:equity");
}

GpuEquity::~GpuEquity() = default;

std::vector<EquityResult> GpuEquity::evaluate(std::span<const EquitySpot>,
                                              std::span<FlopRanks::Table>) {
    throw std::logic_error("GPU equity unavailable");
}
#endif

}  // namespace river::plo

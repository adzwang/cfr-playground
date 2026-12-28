#include "omaha.hpp"
#include "omaha_cards.hpp"

#include <algorithm>
#include <bit>
#include <unordered_map>
#include <utility>

namespace river::plo {
namespace {

using Permutation = std::array<int, 4>;
using Index = std::unordered_map<std::uint64_t, unsigned>;

std::uint64_t permute(std::uint64_t mask, const Permutation& suits) {
    std::uint64_t result = 0;

    while (mask) {
        const CardId card = std::countr_zero(mask);
        result |= 1ULL << (card - suit_of(card) + suits[suit_of(card)]);
        mask &= mask - 1;
    }

    return result;
}

bool preserves(const Range& range, const Index& index, const Permutation& suits) {
    for (const auto& hand : range) {
        const auto other = index.find(permute(hand.mask(), suits));

        if (other == index.end() || range[other->second].weight != hand.weight) return false;
    }

    return true;
}

// Two suit permutations can give the same board but different ranges.
// Break ties by the weighted OOP combos first, then the weighted IP combos.
Permutation canonical_suits(std::uint64_t board, const std::array<Range, 2>& ranges) {
    Permutation suits{0, 1, 2, 3};
    std::uint64_t best = board;
    std::vector<Permutation> candidates;

    do {
        const auto mask = permute(board, suits);
        if (mask < best) {
            best = mask;
            candidates.clear();
        }
        if (mask == best) candidates.push_back(suits);
    } while (std::ranges::next_permutation(suits).found);

    for (const auto& range : ranges) {
        if (candidates.size() == 1) break;

        using WeightedRange = std::vector<std::pair<std::uint64_t, double>>;
        WeightedRange lowest, current;
        current.reserve(range.size());
        std::vector<Permutation> tied;

        for (const auto& candidate : candidates) {
            current.clear();
            for (const auto& hand : range)
                current.emplace_back(permute(hand.mask(), candidate), hand.weight);

            std::ranges::sort(current);
            if (tied.empty() || current < lowest) {
                lowest = current;
                tied.clear();
            }
            if (current == lowest) tied.push_back(candidate);
        }
        candidates = std::move(tied);
    }

    return candidates.front();
}

}  // namespace

std::string SuitMapping::canonicalise(std::string_view board, std::array<Range, 2>& ranges,
                                      bool collect_strategies) {
    const auto mask = Board(board).used;
    const auto suits = canonical_suits(mask, ranges);
    auto public_cards = permute(mask, suits);
    std::string name;

    while (public_cards) {
        const CardId card = std::bit_width(public_cards) - 1;
        name += card_name(card);
        public_cards ^= 1ULL << card;
    }

    for (int p : {0, 1}) {
        auto& range = ranges[p];
        original[p].clear();
        if (collect_strategies) original[p].reserve(range.size());

        for (auto& hand : range) {
            if (collect_strategies)
                original[p].emplace_back(permute(hand.mask(), suits), hand.name());

            for (int i = 0; i < hand.count; i++) {
                auto& card = hand.cards[i];
                card = card - suit_of(card) + suits[suit_of(card)];
            }
        }

        // Ranks survive a suit renaming. Resolve equal ranks consistently
        // so the two showdown sweeps add weights in the same order.
        std::ranges::sort(range, [](const Hand& a, const Hand& b) {
            if (a.rank != b.rank) return a.rank < b.rank;
            return a.mask() < b.mask();
        });
    }

    return name;
}

void SuitMapping::restore(Result& result) const {
    if (result.strategies.empty()) return;

    for (int p : {0, 1}) {
        // All decisions for this seat have the same columns. Compute the
        // inverse mapping once, skipping hands with no legal opponent.
        const auto player = static_cast<Player>(p);
        Index column;
        column.reserve(columns[p].size());
        for (size_t i = 0; i < columns[p].size(); i++)
            column.emplace(columns[p][i], i);

        std::vector<unsigned> order;
        std::vector<std::string> names;
        for (const auto& [mask, name] : original[p]) {
            auto it = column.find(mask);
            if (it == column.end()) continue;
            order.push_back(it->second);
            names.push_back(name);
        }

        std::vector<double> reordered(order.size());
        for (auto& strategy : result.strategies) {
            if (strategy.player != player) continue;
            strategy.hands = names;
            for (auto& row : strategy.probabilities) {
                for (size_t i = 0; i < order.size(); i++)
                    reordered[i] = row[order[i]];
                row.swap(reordered);
            }
        }
    }
}

void Deals::group_suits(std::string_view board) {
    // A permutation must preserve the fixed board AND both weighted ranges.
    // A board with no symmetry needs no extra indexing.
    const auto mask = Board(board).used;
    Permutation suits{0, 1, 2, 3};
    std::vector<Permutation> symmetries;

    while (std::ranges::next_permutation(suits).found) {
        if (permute(mask, suits) == mask) symmetries.push_back(suits);
    }

    if (symmetries.empty()) return;

    std::array<Index, 2> index;

    for (int p : {0, 1}) {
        index[p].reserve(hands[p].size());

        for (unsigned i = 0; i < hands[p].size(); i++) {
            index[p].emplace(hands[p][i].mask(), i);
        }

        std::erase_if(symmetries, [&](const auto& permutation) {
            return !preserves(hands[p], index[p], permutation);
        });

        if (symmetries.empty()) return;
    }

    for (int p : {0, 1}) {
        auto& [reps, group_of] = groups[p];
        const unsigned unseen = hands[p].size();
        group_of.assign(unseen, unseen);

        // Take the first member in strength order, keeping the sorted sweeps valid.
        for (unsigned i = 0; i < unseen; i++) {
            if (group_of[i] != unseen) continue;

            const unsigned group = reps.size();
            group_of[i] = group;

            for (const auto& permutation : symmetries) {
                const auto other = permute(hands[p][i].mask(), permutation);
                group_of[index[p].at(other)] = group;
            }

            reps.push_back(i);
        }

        if (reps.size() == unseen) {
            groups[p] = {};
            continue;
        }

        // Keep the per-combo reach. A blocker can remove only some members.
        initial[p].clear();
        for (auto rep : reps)
            initial[p].push_back(hands[p][rep].weight);
    }
}

std::span<const double> Deals::expand_reach(int p, std::span<const double> reach,
                                            Scratch& scratch) const {
    const auto& map = groups[p].group_of;
    if (map.empty()) return reach;

    scratch.expanded_reach.resize(map.size());
    for (size_t i = 0; i < map.size(); i++)
        scratch.expanded_reach[i] = reach[map[i]];

    return scratch.expanded_reach;
}

void Deals::expand_strategy(Strategy& strategy) const {
    const auto& map = groups[std::to_underlying(strategy.player)].group_of;
    if (map.empty()) return;

    for (auto& row : strategy.probabilities) {
        std::vector<double> expanded(map.size());

        for (size_t i = 0; i < map.size(); i++)
            expanded[i] = row[map[i]];

        row = std::move(expanded);
    }
}

}  // namespace river::plo

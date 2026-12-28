// Find suit permutations preserving a spot, group equivalent hands and restore original combo names.

#include "omaha_symmetry.hpp"
#include "omaha_cards.hpp"

#include <algorithm>
#include <bit>
#include <unordered_map>
#include <utility>

namespace river::plo {

std::uint64_t permute(std::uint64_t mask, const SuitPermutation& suits) {
    std::uint64_t result = 0;

    while (mask) {
        const CardId card = std::countr_zero(mask);
        result |= 1ULL << (card - suit_of(card) + suits[suit_of(card)]);
        mask &= mask - 1;
    }

    return result;
}

namespace {
using Index = std::unordered_map<std::uint64_t, unsigned>;

bool preserves(const Range& range, const Index& index, const SuitPermutation& suits) {
    for (const auto& hand : range) {
        const auto other = index.find(permute(hand.mask(), suits));

        if (other == index.end() || range[other->second].weight != hand.weight) return false;
    }

    return true;
}

// Two suit permutations can give the same board but different ranges.
// Break ties by the weighted OOP combos first, then the weighted IP combos.
SuitPermutation canonical_suits(std::uint64_t board, const std::array<Range, 2>& ranges) {
    SuitPermutation suits{0, 1, 2, 3};
    std::uint64_t best = board;
    std::vector<SuitPermutation> candidates;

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
        std::vector<SuitPermutation> tied;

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

std::vector<SuitPermutation> stabiliser(std::string_view board, const std::array<Range, 2>& hands) {
    // A permutation must preserve the fixed board AND both weighted ranges.
    // A board with no symmetry needs no extra indexing.
    const auto mask = Board(board).used;
    SuitPermutation suits{0, 1, 2, 3};
    std::vector<SuitPermutation> symmetries;

    while (std::ranges::next_permutation(suits).found) {
        if (permute(mask, suits) == mask) symmetries.push_back(suits);
    }

    for (const auto& range : hands) {
        if (symmetries.empty()) break;

        Index index;
        index.reserve(range.size());
        for (unsigned i = 0; i < range.size(); i++)
            index.emplace(range[i].mask(), i);

        std::erase_if(symmetries, [&](const auto& permutation) {
            return !preserves(range, index, permutation);
        });
    }
    return symmetries;
}

void Deals::group_suits(std::span<const SuitPermutation> symmetries) {
    if (symmetries.empty()) return;

    for (int p : {0, 1}) {
        auto& [reps, group_of] = groups[p];
        const unsigned unseen = hands[p].size();
        Index index;
        index.reserve(unseen);
        for (unsigned i = 0; i < unseen; i++)
            index.emplace(hands[p][i].mask(), i);

        group_of.assign(unseen, unseen);

        // Take the first member in strength order, keeping the sorted sweeps valid.
        for (unsigned i = 0; i < unseen; i++) {
            if (group_of[i] != unseen) continue;

            const unsigned group = reps.size();
            group_of[i] = group;

            for (const auto& permutation : symmetries) {
                const auto other = permute(hands[p][i].mask(), permutation);
                group_of[index.at(other)] = group;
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

template <typename Real>
std::span<const Real> Deals::expand_reach(int p, std::span<const Real> reach,
                                          ScratchFor<Real>& scratch) const {
    const auto& map = groups[p].group_of;
    if (map.empty()) return reach;

    scratch.expanded_reach.resize(map.size());
    for (size_t i = 0; i < map.size(); i++)
        scratch.expanded_reach[i] = reach[map[i]];

    return scratch.expanded_reach;
}

template std::span<const float> Deals::expand_reach(int, std::span<const float>,
                                                    ScratchFor<float>&) const;
template std::span<const double> Deals::expand_reach(int, std::span<const double>, Scratch&) const;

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

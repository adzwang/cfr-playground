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

}  // namespace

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

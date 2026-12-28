#include "omaha_turn.hpp"
#include "omaha_cards.hpp"
#include "omaha_symmetry.hpp"

#include <algorithm>
#include <stdexcept>
#include <unordered_map>

namespace river::plo {

size_t Runouts::estimate_bytes(size_t hands, size_t threads) {
    // Per card: ranked hands, blocker rows, initial reaches, group mappings,
    // parent indices, chance weights and the original output indices.
    constexpr size_t per_hand =
        sizeof(Hand) + sizeof(Deals::Row) + 2 * sizeof(double) + 4 * sizeof(unsigned);
    const size_t cards = max_rivers * (sizeof(River) + sizeof(Outcome) + hands * per_hand);
    return cards + threads * 2 * hands * sizeof(double);
}

bool Runouts::rank_river(const Spot& spot, const Deals& turn, CardId card, Deals& river) {
    Board board(spot.board + card_name(card));

    river.sparse = turn.sparse;
    river.slots = turn.slots;
    river.long_rows = turn.long_rows;

    for (int p : {0, 1}) {
        const auto& source = turn.blockers[p];
        auto& table = river.blockers[p];
        table.ids = source.ids;

        std::vector<unsigned> order;
        order.reserve(source.rows.size());
        std::vector<HandRank> ranks(source.rows.size());

        for (unsigned i = 0; i < source.rows.size(); i++) {
            if (source.rows[i].mask & (1ULL << card)) continue;

            ranks[i] = board.evaluate(turn.hands[p][i]);
            order.push_back(i);
        }

        if (order.empty()) return false;

        std::ranges::sort(order, [&](unsigned a, unsigned b) {
            if (ranks[a] != ranks[b]) return ranks[a] < ranks[b];
            return a < b;
        });

        table.rows.reserve(order.size());
        river.hands[p].reserve(order.size());

        for (auto i : order) {
            table.rows.push_back(source.rows[i]);
            table.rows.back().rank = ranks[i];
            river.hands[p].push_back(turn.hands[p][i]);
            river.hands[p].back().rank = ranks[i];
        }
    }

    // A combo may lose its last legal opponent when this card is dealt.
    return river.remove_dead_hands();
}

Runouts::Runouts(const Spot& spot, const Deals& turn, const SolveConfig& config) {
    std::array<std::vector<double>, 2> chance_weight;
    const int denominator = deck_size - 4 - 2 * hole_count(spot.game);
    std::array<std::unordered_map<std::uint64_t, unsigned>, 2> indices;

    for (int p : {0, 1}) {
        const auto& group = turn.groups[p].group_of;
        indices[p].reserve(turn.hands[p].size());
        chance_weight[p].resize(turn.initial[p].size());

        for (unsigned i = 0; i < turn.hands[p].size(); i++) {
            indices[p].emplace(turn.hands[p][i].mask(), i);
            chance_weight[p][group.empty() ? i : group[i]]++;
        }

        // Each disjoint private deal has exactly denominator possible rivers.
        // Average equivalent hero hands back into their single turn row.
        for (auto& size : chance_weight[p])
            size = 1.0 / (denominator * size);
    }

    std::vector<SuitPermutation> symmetries;
    if (config.suit_isomorphism) symmetries = stabiliser(spot.board, turn.hands);

    auto seen = Board(spot.board).used;
    for (CardId card = 0; card < deck_size; card++) {
        if (seen & (1ULL << card)) continue;

        Deals ranked;
        if (!rank_river(spot, turn, card, ranked)) continue;

        auto& river = rivers.emplace_back(std::move(ranked));

        // Only the subgroup that fixes this river can also share private
        // policies inside its subtree. A new symmetry of the five-card board
        // alone may be broken by turn actions.
        std::vector<SuitPermutation> fixed;
        for (const auto& suits : symmetries) {
            if (suits[suit_of(card)] == suit_of(card)) fixed.push_back(suits);
        }
        river.deals.group_suits(fixed);

        auto include = [&](const SuitPermutation& suits) {
            const auto other = card - suit_of(card) + suits[suit_of(card)];
            if (seen & (1ULL << other)) return;
            seen |= 1ULL << other;
            legal_cards++;

            Outcome outcome{other, {}};
            if (config.collect_strategies) {
                for (int p : {0, 1}) {
                    for (const auto& hand : river.deals.hands[p])
                        outcome.original[p].push_back(indices[p].at(permute(hand.mask(), suits)));
                }
            }
            river.outcomes.push_back(std::move(outcome));
        };

        include(identity);
        for (const auto& suits : symmetries)
            include(suits);

        for (int p : {0, 1}) {
            const auto& parent_group = turn.groups[p].group_of;
            const auto& child_group = river.deals.groups[p].group_of;
            auto& parent = river.parent[p];
            auto& probability = river.probability[p];
            parent.resize(river.deals.initial[p].size());
            probability.resize(parent.size());

            // Each child group belongs to one turn group. Count every
            // surviving physical combo, even if some siblings block this river.
            for (unsigned i = 0; i < river.deals.hands[p].size(); i++) {
                const auto index = indices[p].at(river.deals.hands[p][i].mask());
                const auto child = child_group.empty() ? i : child_group[i];
                parent[child] = parent_group.empty() ? index : parent_group[index];
                probability[child]++;
            }

            for (size_t i = 0; i < parent.size(); i++)
                probability[i] *= river.outcomes.size() * chance_weight[p][parent[i]];
        }
    }

    if (rivers.empty()) throw std::invalid_argument("No legal river cards");
}

void Runouts::gather(const River& river, int player, std::span<const double> turn_reach,
                     Workspace& work) const {
    const auto& parent = river.parent[player];
    auto& reach = work.reach[player];
    reach.resize(parent.size());

    for (size_t i = 0; i < parent.size(); i++)
        reach[i] = turn_reach[parent[i]];
}

void Runouts::scatter(const River& river, int player, std::span<const double> river_values,
                      std::span<double> turn_values, bool sampled) const {
    const auto& parent = river.parent[player];
    // Uniform sampling over representatives needs the inverse selection probability.
    const double scale = sampled ? rivers.size() : 1;

    for (size_t i = 0; i < parent.size(); i++) {
        const auto h = parent[i];
        turn_values[h] += river_values[i] * river.probability[player][i] * scale;
    }
}

}  // namespace river::plo

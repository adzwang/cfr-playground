// Build legal turn and river branches, reusing blocker indices and grouping equivalent runouts.

#include "omaha_turn.hpp"
#include "omaha_cards.hpp"
#include "omaha_ranks.hpp"
#include "omaha_symmetry.hpp"

#include <algorithm>
#include <optional>
#include <stdexcept>
#include <unordered_map>

namespace river::plo {

// A turn can remove more hands than just the ones holding its card.
// Map the surviving physical hands back to their flop rows once per turn.
struct Runouts::RiverRanks {
    const FlopRanks::Columns& columns;
    std::array<std::vector<const FlopRanks::Row*>, 2> rows;
};

size_t Runouts::estimate_bytes(size_t hands, size_t threads, Street street) {
    // Per card: ranked hands, blocker rows, initial reaches, group mappings,
    // parent indices, chance weights and the original output indices.
    constexpr size_t per_hand =
        sizeof(Hand) + sizeof(Deals::Row) + 2 * sizeof(double) + 4 * sizeof(unsigned);
    const size_t boards = street == Street::Flop ? max_turns * (1 + max_rivers) : max_rivers;
    const size_t cards = boards * (sizeof(Branch) + sizeof(Outcome) + hands * per_hand);
    const size_t levels = street == Street::Flop ? 2 : 1;
    const size_t ranks = street == Street::Flop ? hands * sizeof(FlopRanks::Row) : 0;
    return cards + ranks + levels * threads * 2 * hands * sizeof(double);
}

bool Runouts::deal(const std::string& board, const Deals& parent, CardId card, Deals& child,
                   const RiverRanks* cached) {
    const bool showdown = board.size() == 10;
    std::optional<Board> evaluator;
    if (showdown && !cached) evaluator.emplace(board);

    child.sparse = parent.sparse;
    child.slots = parent.slots;
    child.long_rows = parent.long_rows;

    for (int p : {0, 1}) {
        const auto& source = parent.blockers[p];
        auto& table = child.blockers[p];
        table.ids = source.ids;

        std::vector<unsigned> order;
        order.reserve(source.rows.size());
        std::vector<HandRank> ranks(source.rows.size());

        for (unsigned i = 0; i < source.rows.size(); i++) {
            if (source.rows[i].mask & (1ULL << card)) continue;

            if (cached)
                ranks[i] = (*cached->rows[p][i])[cached->columns[card]];
            else if (evaluator)
                ranks[i] = evaluator->evaluate(parent.hands[p][i]);
            order.push_back(i);
        }

        if (order.empty()) return false;

        if (showdown)
            std::ranges::sort(order, [&](unsigned a, unsigned b) {
                if (ranks[a] != ranks[b]) return ranks[a] < ranks[b];
                return a < b;
            });

        table.rows.reserve(order.size());
        child.hands[p].reserve(order.size());

        for (auto i : order) {
            table.rows.push_back(source.rows[i]);
            table.rows.back().rank = ranks[i];
            child.hands[p].push_back(parent.hands[p][i]);
            child.hands[p].back().rank = ranks[i];
        }
    }

    // A combo may lose its last legal opponent when this card is dealt.
    return child.remove_dead_hands();
}

Runouts::Runouts(const Spot& spot, const Deals& parent, const SolveConfig& config)
    : Runouts(spot.game, spot.board, parent, config.collect_strategies,
              config.suit_isomorphism ? stabiliser(spot.board, parent.hands)
                                      : std::vector<SuitPermutation>{}) {}

Runouts::Runouts(Game game, const std::string& board, const Deals& source, bool export_hands,
                 std::span<const SuitPermutation> symmetries, const RiverRanks* ranks) {
    // Only the final ranks are independent of card order. The betting histories
    // and chance weights below still distinguish turn-then-river from the reverse.
    std::optional<FlopRanks> flop;
    if (board.size() == 6) flop.emplace(board, source.hands);

    std::array<std::vector<double>, 2> chance_weight;
    cards_per_deal = deck_size - static_cast<int>(board.size() / 2) - 2 * hole_count(game);
    std::array<std::unordered_map<std::uint64_t, unsigned>, 2> indices;

    for (int p : {0, 1}) {
        const auto& group = source.groups[p].group_of;
        indices[p].reserve(source.hands[p].size());
        chance_weight[p].resize(source.initial[p].size());

        for (unsigned i = 0; i < source.hands[p].size(); i++) {
            indices[p].emplace(source.hands[p][i].mask(), i);
            chance_weight[p][group.empty() ? i : group[i]]++;
        }

        // Each disjoint private deal has exactly denominator possible next cards.
        // Average equivalent hero hands back into their single parent row.
        for (auto& size : chance_weight[p])
            size = 1.0 / (cards_per_deal * size);
    }

    auto seen = Board(board).used;
    branches.reserve(deck_size - board.size() / 2);
    for (CardId card = 0; card < deck_size; card++) {
        if (seen & (1ULL << card)) continue;

        Deals ranked;
        const auto next_board = board + card_name(card);
        if (!deal(next_board, source, card, ranked, ranks)) continue;

        auto& branch = branches.emplace_back(std::move(ranked));

        // Preserve the entire public history. Recomputing symmetries from
        // an unordered board could now exchange a flop card with the turn.
        std::vector<SuitPermutation> fixed;
        for (const auto& suits : symmetries) {
            if (suits[suit_of(card)] == suit_of(card)) fixed.push_back(suits);
        }
        branch.deals.group_suits(fixed);
        if (flop) {
            RiverRanks river{flop->columns[card], {}};
            for (int p : {0, 1}) {
                river.rows[p].reserve(branch.deals.hands[p].size());
                for (const auto& hand : branch.deals.hands[p]) {
                    const auto index = indices[p].at(hand.mask());
                    river.rows[p].push_back(&flop->rows[p][index]);
                }
            }

            branch.next.reset(
                new Runouts(game, next_board, branch.deals, export_hands, fixed, &river));
        }

        auto include = [&](const SuitPermutation& suits) {
            const auto other = card - suit_of(card) + suits[suit_of(card)];
            if (seen & (1ULL << other)) return;
            seen |= 1ULL << other;
            legal_cards++;

            Outcome outcome{other, suits, {}};
            if (export_hands) {
                for (int p : {0, 1}) {
                    for (const auto& hand : branch.deals.hands[p])
                        outcome.original[p].push_back(indices[p].at(permute(hand.mask(), suits)));
                }
            }
            branch.outcomes.push_back(std::move(outcome));
        };

        include(identity);
        for (const auto& suits : symmetries)
            include(suits);

        for (int p : {0, 1}) {
            const auto& parent_group = source.groups[p].group_of;
            const auto& child_group = branch.deals.groups[p].group_of;
            auto& parent = branch.parent[p];
            auto& probability = branch.probability[p];
            parent.resize(branch.deals.initial[p].size());
            probability.resize(parent.size());

            // Each child group belongs to one parent group. Count every
            // surviving physical combo, even if some siblings block this branch.
            for (unsigned i = 0; i < branch.deals.hands[p].size(); i++) {
                const auto index = indices[p].at(branch.deals.hands[p][i].mask());
                const auto child = child_group.empty() ? i : child_group[i];
                parent[child] = parent_group.empty() ? index : parent_group[index];
                probability[child]++;
            }

            for (size_t i = 0; i < parent.size(); i++)
                probability[i] *= branch.outcomes.size() * chance_weight[p][parent[i]];
        }
    }

    if (branches.empty()) throw std::invalid_argument("No legal public cards");
}

size_t Runouts::all_in_bytes(const Deals& parent, const SolveConfig& config) const {
    // Bound both the quadratic setup work and the size of each dot product.
    // The streamed terminal backend needs the original sequence of leaves.
    constexpr size_t max_hands = 128;
    const auto& hands = parent.initial;
    if (!config.all_in_cache || config.sample_rivers || config.suit_isomorphism ||
        config.gpu_terminals || hands[0].size() > max_hands || hands[1].size() > max_hands)
        return 0;

    size_t pairs = hands[0].size() * hands[1].size();
    for (const auto& turn : branches) {
        if (turn.next) pairs += turn.parent[0].size() * turn.parent[1].size();
    }
    return pairs * sizeof(std::int16_t);
}

void Runouts::build_all_in(const Deals& parent) {
    // Count ordered draws. Every disjoint pair has the same number of
    // legal draws, even when the public tree contains more possible cards.
    static_assert(max_turns * max_rivers <= std::numeric_limits<std::int16_t>::max());
    const size_t width = parent.initial[1].size();
    all_in.outcomes.assign(parent.initial[0].size() * width, 0);
    all_in.runouts = cards_per_deal;
    if (branches.front().next) all_in.runouts *= cards_per_deal - 1;

    for (auto& card : branches) {
        const auto& [oop, ip] = card.parent;
        if (card.next) {
            // Reuse the turn table for both turn jams and the flop sum.
            card.next->build_all_in(card.deals);
            const auto& turn = card.next->all_in.outcomes;
            for (size_t i = 0; i < oop.size(); i++)
                for (size_t j = 0; j < ip.size(); j++)
                    all_in.outcomes[oop[i] * width + ip[j]] += turn[i * ip.size() + j];
            continue;
        }

        // The river rows already have masks and ranks. The parent maps undo
        // both the rank sort and the removal of hands containing this card.
        const auto& left = card.deals.blockers[0].rows;
        const auto& right = card.deals.blockers[1].rows;
        for (size_t i = 0; i < oop.size(); i++) {
            for (size_t j = 0; j < ip.size(); j++) {
                if (left[i].mask & right[j].mask) continue;
                const int sign = (left[i].rank > right[j].rank) - (left[i].rank < right[j].rank);
                all_in.outcomes[oop[i] * width + ip[j]] += sign;
            }
        }
    }
}

}  // namespace river::plo

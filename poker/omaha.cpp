// Index shared card subsets and use them to exclude blocked deals from fold and showdown values.

#include "omaha.hpp"
#include "omaha_cards.hpp"
#include "omaha_symmetry.hpp"

#include <algorithm>
#include <bit>
#include <memory_resource>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace river::plo {

namespace {

constexpr unsigned subset_batch_size = 8;

// Give the compiler a fixed run of independent index loads. Keep the additions
// in the original order so rounding stays identical across CFR iterations.
template <bool Batched>
void for_each_subset(std::span<const unsigned> ids, unsigned begin, unsigned end, auto visit) {
    if constexpr (!Batched) {
        for (unsigned i = begin; i < end; i++)
            visit(ids[i]);
        return;
    }

    auto remaining = ids.subspan(begin, end - begin);

    while (remaining.size() >= subset_batch_size) {
        for (unsigned i = 0; i < subset_batch_size; i++)
            visit(remaining[i]);

        remaining = remaining.subspan(subset_batch_size);
    }

    for (auto id : remaining)
        visit(id);
}

// Every subset size is bounded both by the smaller range and by the deck.
// For example, a flop has at most 1,176 distinct pairs across both ranges.
size_t slot_bound(int cards, size_t hands) {
    size_t slots = 0;

    for (int i = 1; i <= cards; i++) {
        slots += std::min(hands * combinations(cards, i), combinations(deck_size - 3, i));
    }

    return slots;
}

}  // namespace

Chips pot_raise_to(Chips pot, Chips bet, Chips stack) {
    // Once both players have put in bet, the pot is pot + 2 * bet.
    return std::min<long long>(stack, pot + 3LL * bet);
}

size_t Deals::estimate_bytes(Game game, size_t oop, size_t ip, size_t threads,
                             bool suit_isomorphism) {
    const int cards = hole_count(game);
    const size_t subsets = (1U << cards) - 1;
    const size_t slots = slot_bound(cards, std::min(oop, ip));

    // Include spare vector capacity for IDs, initial reach, temporary weights
    // and an allowance for the hash table and accumulator per distinct subset.
    const size_t per_hand =
        sizeof(Hand) + sizeof(Row) + 3 * sizeof(double) + 2 * subsets * sizeof(unsigned);

    const size_t grouping =
        suit_isomorphism ? (oop + ip) * 56 + threads * std::max(oop, ip) * sizeof(double) : 0;

    return (oop + ip) * per_hand + slots * (48 + threads * sizeof(double)) + grouping;
}

Deals::Deals(const Spot& spot, const SolveConfig& config)
    : Deals(spot, config,
            {parse_range(spot.game, spot.board, spot.ranges[0]),
             parse_range(spot.game, spot.board, spot.ranges[1])}) {}

Deals::Deals(const Spot& spot, const SolveConfig& config, std::array<Range, 2> ranges)
    : hands(std::move(ranges)), sparse(config.sparse_reach) {
    if (hands[0].empty() || hands[1].empty()) throw std::invalid_argument("Empty Omaha range");

    build_blockers();
    if (!remove_dead_hands()) throw std::invalid_argument("No compatible Omaha deals");

    Scratch scratch;
    std::vector<double> compatible_weights(hands[0].size());
    fold(Player::OOP, initial[1], 1, compatible_weights, scratch);
    normalizer = expect(compatible_weights, Player::OOP);

    if (!(normalizer > 0)) throw std::invalid_argument("No positive Omaha deal weight");

    if (config.suit_isomorphism) group_suits(stabiliser(spot.board, hands));
}

bool Deals::remove_dead_hands() {
    Scratch scratch;

    // Use integer counts so cancellation cannot leave a phantom legal deal.
    // Removing a combo with no opponent cannot invalidate another legal deal.
    for (int p : {0, 1}) {
        scratch.reset(slots);

        for (size_t j = 0; j < hands[1 - p].size(); j++) {
            add_opponent_hand(1 - p, j, 1.0, scratch);
        }

        initial[p].reserve(hands[p].size());
        size_t kept = 0;

        for (size_t i = 0; i < hands[p].size(); i++) {
            if (compatible_weight(p, blockers[p].rows[i], scratch) == 0) continue;

            initial[p].push_back(hands[p][i].weight);
            hands[p][kept] = hands[p][i];
            blockers[p].rows[kept] = blockers[p].rows[i];
            kept++;
        }

        if (!kept) return false;

        hands[p].resize(kept);
        blockers[p].rows.resize(kept);
    }
    return true;
}

void Deals::build_blockers() {
    // Assign the same slot to a subset in either range, independent of card order.
    // Build the dictionary from the smaller range. The hot path only uses indices.
    const int small = hands[0].size() <= hands[1].size() ? 0 : 1;
    const int cards = hands[small].front().count;
    // All dictionary entries die together. Allocate their nodes in chunks.
    std::pmr::monotonic_buffer_resource arena;
    std::pmr::unordered_map<std::uint64_t, unsigned> dictionary(&arena);
    dictionary.reserve(slot_bound(cards, hands[small].size()));

    // First give every subset in the smaller range a temporary ID. Allocate
    // dense mass slots only when the larger range contains the same subset.
    constexpr unsigned unused = ~0U;
    std::vector<unsigned> remap;

    std::array<std::vector<unsigned>, 2> indices;
    for (int p : {small, 1 - small}) {
        auto& table = blockers[p];
        auto& ids = indices[p];
        table.rows.reserve(hands[p].size());

        if (p == small) {
            ids.reserve(hands[p].size() * ((1U << cards) - 1));
        } else {
            remap.assign(dictionary.size(), unused);
        }

        for (const auto& hand : hands[p]) {
            const auto mask = hand.mask();
            const unsigned begin = ids.size();
            std::array<unsigned, 32> even;
            size_t count = 0;

            for (auto subset = mask; subset; subset = (subset - 1) & mask) {
                unsigned id;

                if (p == small) {
                    id = dictionary.try_emplace(subset, dictionary.size()).first->second;
                } else {
                    auto entry = dictionary.find(subset);
                    if (entry == dictionary.end()) continue;

                    auto& slot = remap[entry->second];
                    if (slot == unused) slot = slots++;
                    id = slot;
                }

                if (std::popcount(subset) % 2 == 1) {
                    ids.push_back(id);
                } else {
                    even[count++] = id;
                }
            }

            const unsigned split = ids.size();
            ids.insert(ids.end(), even.begin(), even.begin() + count);
            table.rows.push_back({begin, split, unsigned(ids.size()), hand.rank, mask});
        }
    }

    // Compact in place, preserving odd/even order and the arithmetic order.
    auto& table = blockers[small];
    auto& ids = indices[small];
    unsigned next = 0;
    for (auto& row : table.rows) {
        const auto old = row;
        row.begin = next;

        for (unsigned i = old.begin; i < old.even; i++) {
            const auto slot = remap[ids[i]];
            if (slot != unused) ids[next++] = slot;
        }

        row.even = next;

        for (unsigned i = old.even; i < old.end; i++) {
            const auto slot = remap[ids[i]];
            if (slot != unused) ids[next++] = slot;
        }

        row.end = next;
    }
    ids.resize(next);

    for (int p : {0, 1})
        blockers[p].ids = std::make_shared<const std::vector<unsigned>>(std::move(indices[p]));

    // Queries have two runs (odd and even). On short rows the batch checks
    // cost more than they save. Choose once for the whole terminal sweep.
    const auto entries = blockers[0].ids->size() + blockers[1].ids->size();
    long_rows = entries >= 2 * subset_batch_size * (hands[0].size() + hands[1].size());
}

template <typename Real>
void Deals::ScratchFor<Real>::reset(size_t slots) {
    total_weight = 0;
    weight_by_subset.assign(slots, Real{0});
}

// Include one opponent combo in the current sweep. Its weight contributes
// once to the total and once to each tracked subset of its cards. For example,
// AsKsQhJh adds its weight to As, Ks and AsKs (among others). compatible_weight()
// uses those three entries to remove a combo sharing As and Ks exactly once.
// Setup passes 1 to count legal deals. At a leaf the weight is opponent reach.
template <bool Batched, typename Real>
[[gnu::always_inline]] inline void Deals::add_opponent_hand(int opponent, size_t hand, Real weight,
                                                            ScratchFor<Real>& scratch) const {
    if (weight == 0) return;

    const auto& table = blockers[opponent];
    const auto& row = table.rows[hand];

    scratch.total_weight += weight;

    for_each_subset<Batched>(*table.ids, row.begin, row.end,
                             [&](unsigned subset) { scratch.weight_by_subset[subset] += weight; });
}

template <bool Batched, typename Real>
[[gnu::always_inline]] inline Real Deals::compatible_weight(int player, const Row& row,
                                                            const ScratchFor<Real>& scratch) const {
    if (scratch.total_weight == 0) return 0;

    const auto& ids = *blockers[player].ids;
    Real result = scratch.total_weight;

    // With k shared cards the contribution is (1 - 1)^k, zero for every k > 0.
    for_each_subset<Batched>(ids, row.begin, row.even,
                             [&](unsigned subset) { result -= scratch.weight_by_subset[subset]; });

    for_each_subset<Batched>(ids, row.even, row.end,
                             [&](unsigned subset) { result += scratch.weight_by_subset[subset]; });

    return std::max(Real{0}, result);
}

double Deals::expect(const std::vector<double>& values, Player player) const {
    const int p = std::to_underlying(player);
    const auto& map = groups[p].group_of;

    if (map.empty()) {
        return std::inner_product(values.begin(), values.end(), initial[p].begin(), 0.0);
    }

    double result = 0;

    for (size_t i = 0; i < map.size(); i++) {
        result += hands[p][i].weight * values[map[i]];
    }

    return result;
}

// When very few opponent combos can reach a leaf, direct mask comparisons
// avoid clearing and reading the entire subset table. Never drop a tiny reach.
template <typename Real>
bool Deals::sparse_terminal(int p, std::span<const Real> reach, Real payoff, std::span<Real> values,
                            bool showdown) const {
    std::array<size_t, 4> active;
    size_t count = 0;

    for (size_t j = 0; j < reach.size(); j++) {
        if (reach[j] == 0) continue;
        if (count == active.size()) return false;
        active[count++] = j;
    }

    if (count == 0) {
        std::ranges::fill(values, 0.0);
        return true;
    }

    for (size_t i = 0; i < values.size(); i++) {
        const auto& own = own_row(p, i);
        Real sum = 0;

        for (size_t k = 0; k < count; k++) {
            const auto j = active[k];
            const auto& other = blockers[1 - p].rows[j];
            if (own.mask & other.mask) continue;

            if (!showdown || own.rank > other.rank)
                sum += reach[j];
            else if (own.rank < other.rank)
                sum -= reach[j];
        }

        values[i] = payoff * sum;
    }

    return true;
}

template <typename Real>
void Deals::fold(Player player, std::span<const std::type_identity_t<Real>> reach,
                 std::type_identity_t<Real> payoff, std::span<std::type_identity_t<Real>> values,
                 ScratchFor<Real>& scratch) const {
    const int p = std::to_underlying(player);
    reach = expand_reach(1 - p, reach, scratch);
    if (sparse && sparse_terminal(p, reach, payoff, values, false)) return;

    if (long_rows)
        fold_dense<true>(p, reach, payoff, values, scratch);
    else
        fold_dense<false>(p, reach, payoff, values, scratch);
}

template <bool Batched, typename Real>
void Deals::fold_dense(int p, std::span<const Real> reach, Real payoff, std::span<Real> values,
                       ScratchFor<Real>& scratch) const {
    scratch.reset(slots);

    for (size_t j = 0; j < reach.size(); j++) {
        add_opponent_hand<Batched>(1 - p, j, reach[j], scratch);
    }

    for (size_t i = 0; i < values.size(); i++) {
        values[i] = payoff * compatible_weight<Batched>(p, own_row(p, i), scratch);
    }
}

template <typename Real>
void Deals::showdown(Player player, std::span<const std::type_identity_t<Real>> reach,
                     std::type_identity_t<Real> stake, std::span<std::type_identity_t<Real>> values,
                     ScratchFor<Real>& scratch) const {
    const int p = std::to_underlying(player);
    reach = expand_reach(1 - p, reach, scratch);
    if (sparse && sparse_terminal(p, reach, stake, values, true)) return;

    if (long_rows)
        showdown_dense<true>(p, reach, stake, values, scratch);
    else
        showdown_dense<false>(p, reach, stake, values, scratch);
}

template <bool Batched, typename Real>
void Deals::showdown_dense(int p, std::span<const Real> reach, Real stake, std::span<Real> values,
                           ScratchFor<Real>& scratch) const {
    const auto& opponents = blockers[1 - p].rows;

    // Strict comparisons keep ties out of both sweeps.
    scratch.reset(slots);
    size_t j = 0;

    for (size_t i = 0; i < values.size(); i++) {
        const auto& own = own_row(p, i);

        while (j < opponents.size() && opponents[j].rank < own.rank) {
            add_opponent_hand<Batched>(1 - p, j, reach[j], scratch);
            j++;
        }

        values[i] = stake * compatible_weight<Batched>(p, own, scratch);
    }

    scratch.reset(slots);
    j = opponents.size();

    for (size_t i = values.size(); i-- > 0;) {
        const auto& own = own_row(p, i);

        while (j > 0 && opponents[j - 1].rank > own.rank) {
            j--;
            add_opponent_hand<Batched>(1 - p, j, reach[j], scratch);
        }

        values[i] -= stake * compatible_weight<Batched>(p, own, scratch);
    }
}

template void Deals::fold<float>(Player, std::span<const float>, float, std::span<float>,
                                 ScratchFor<float>&) const;
template void Deals::fold<double>(Player, std::span<const double>, double, std::span<double>,
                                  Scratch&) const;
template void Deals::showdown<float>(Player, std::span<const float>, float, std::span<float>,
                                     ScratchFor<float>&) const;
template void Deals::showdown<double>(Player, std::span<const double>, double, std::span<double>,
                                      Scratch&) const;

}  // namespace river::plo

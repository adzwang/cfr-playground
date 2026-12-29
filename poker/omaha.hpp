// Define Omaha hands, weighted ranges, suit mappings and per-board terminal evaluation.

#pragma once

#include "solver.hpp"

#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <type_traits>
#include <utility>

namespace river::plo {

int hole_count(Game game);
// Count board-compatible combos without ranking hands or allocating a strategy.
size_t range_size(Game game, std::string_view board, std::string_view range);

// Total river contribution after calling and raising the resulting pot.
Chips pot_raise_to(Chips pot, Chips bet, Chips stack);

struct Hand {
    std::array<std::uint8_t, 6> cards{};  // Card IDs in the first count slots
    int count = 0;
    HandRank rank = 0;  // Set on complete boards, using two hole cards and three board cards
    double weight = 1;  // Starting reach before river actions

    std::uint64_t mask() const;
    std::string name() const;
};

using Range = std::vector<Hand>;

Range parse_range(Game game, std::string_view board, std::string_view range,
                  size_t limit = std::numeric_limits<size_t>::max());

// Translate each canonical combo back to its original spelling and position.
// A nonempty map is only needed when returning strategy tables.
struct SuitMapping {
    std::array<std::vector<std::pair<std::uint64_t, std::string>>, 2> original;
    std::array<std::vector<std::uint64_t>, 2>
        columns;  // Canonical masks after dead hands are removed

    std::string canonicalise(std::string_view board, std::array<Range, 2>& ranges,
                             bool collect_strategies);
    void restore(Result& result) const;
};

class Runouts;
using SuitPermutation = std::array<int, 4>;

class Deals {
public:
    std::array<Range, 2> hands;
    std::array<std::vector<double>, 2> initial;
    double normalizer = 0;  // Sum of weight products over disjoint deals

    // One per worker. Card data, blocker indices and suit groups are shared.
    template <typename Real>
    struct ScratchFor {
        std::vector<Real> weight_by_subset;  // Opponent weight containing each card subset
        std::vector<Real> expanded_reach;
        Real total_weight = 0;  // Each opponent hand counted once

        void reset(size_t slots);
    };

    using Scratch = ScratchFor<double>;

    explicit Deals(const Spot& spot, const SolveConfig& config = {});
    Deals(const Spot& spot, const SolveConfig& config, std::array<Range, 2> ranges);

    static size_t estimate_bytes(Game game, size_t oop, size_t ip, size_t threads,
                                 bool suit_isomorphism);

    size_t slot_count() const { return slots; }
    double expect(const std::vector<double>& values, Player player) const;
    void expand_strategy(Strategy& strategy) const;

    // Deduce precision from scratch so callers can pass vectors and integer chip counts.
    template <typename Real>
    void fold(Player player, std::span<const std::type_identity_t<Real>> reach,
              std::type_identity_t<Real> payoff, std::span<std::type_identity_t<Real>> values,
              ScratchFor<Real>& scratch) const;

    template <typename Real>
    void showdown(Player player, std::span<const std::type_identity_t<Real>> reach,
                  std::type_identity_t<Real> stake, std::span<std::type_identity_t<Real>> values,
                  ScratchFor<Real>& scratch) const;

private:
    // A hand has at most 63 IDs. Even a full PLO6 range fits 32-bit offsets.
    struct Row {
        unsigned begin;
        unsigned even;
        unsigned end;
        HandRank rank;
        std::uint64_t mask;
    };

    friend class Runouts;
    friend struct TerminalPlan;
    friend struct BitsetPlan;

    // River views change row order and ranks. They all share the immutable
    // subset ID arrays built for the starting street.
    Deals() = default;
    bool remove_dead_hands();
    struct Blockers {
        std::vector<Row> rows;
        std::shared_ptr<const std::vector<unsigned>> ids;
    };

    struct Groups {
        std::vector<unsigned> representative;
        std::vector<unsigned> group_of;
    };

    std::array<Blockers, 2> blockers;
    std::array<Groups, 2> groups;
    size_t slots = 0;
    bool sparse = false;
    bool long_rows = false;

    void build_blockers();
    void group_suits(std::span<const SuitPermutation> symmetries);
    template <typename Real>
    std::span<const Real> expand_reach(int player, std::span<const Real> reach,
                                       ScratchFor<Real>& scratch) const;

    const Row& own_row(int p, size_t index) const {
        const auto& reps = groups[p].representative;
        return blockers[p].rows[reps.empty() ? index : reps[index]];
    }

    template <bool Batched, typename Real>
    void fold_dense(int player, std::span<const Real> reach, Real payoff, std::span<Real> values,
                    ScratchFor<Real>& scratch) const;

    template <bool Batched, typename Real>
    void showdown_dense(int player, std::span<const Real> reach, Real stake, std::span<Real> values,
                        ScratchFor<Real>& scratch) const;

    template <bool Batched = false, typename Real>
    void add_opponent_hand(int opponent, size_t hand, Real weight, ScratchFor<Real>& scratch) const;
    template <bool Batched = false, typename Real>
    Real compatible_weight(int player, const Row& row, const ScratchFor<Real>& scratch) const;
    template <typename Real>
    bool sparse_terminal(int player, std::span<const Real> reach, Real payoff,
                         std::span<Real> values, bool showdown) const;
};

}  // namespace river::plo

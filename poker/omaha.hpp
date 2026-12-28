#pragma once

#include "solver.hpp"

#include <cstdint>
#include <span>

namespace river::plo {

int hole_count(Game game);
// Count board-compatible combos without ranking hands or allocating a strategy.
size_t range_size(Game game, std::string_view board, std::string_view range);

// Total river contribution after calling and raising the resulting pot.
Chips pot_raise_to(Chips pot, Chips bet, Chips stack);

struct Hand {
    std::array<std::uint8_t, 6> cards{};  // Card IDs in the first count slots
    int count = 0;
    HandRank rank = 0;  // Best two hole cards with three board cards
    double weight = 1;  // Starting reach before river actions

    std::uint64_t mask() const;
    std::string name() const;
};

using Range = std::vector<Hand>;

Range parse_range(Game game, std::string_view board, std::string_view range);

class Deals {
public:
    std::array<Range, 2> hands;
    std::array<std::vector<double>, 2> initial;
    double normalizer;  // Sum of weight products over disjoint deals

    // One per worker. Card data, blocker indices and suit groups are shared.
    struct Scratch {
        std::vector<double> mass;
        std::vector<double> expanded_reach;
        double total = 0;

        void reset(size_t slots);
    };

    explicit Deals(const Spot& spot, const SolveConfig& config = {});

    static size_t estimate_bytes(Game game, size_t oop, size_t ip, size_t threads,
                                 bool suit_isomorphism);

    size_t slot_count() const { return slots; }
    double expect(const std::vector<double>& values, Player player) const;
    void expand_strategy(Strategy& strategy) const;

    void fold(Player player, std::span<const double> reach, double payoff, std::span<double> values,
              Scratch& scratch) const;

    void showdown(Player player, std::span<const double> reach, double stake,
                  std::span<double> values, Scratch& scratch) const;

private:
    // A hand has at most 63 IDs. Even a full PLO6 range fits 32-bit offsets.
    struct Row {
        unsigned begin;
        unsigned even;
        unsigned end;
        HandRank rank;
        std::uint64_t mask;
    };

    struct Blockers {
        std::vector<Row> rows;
        std::vector<unsigned> ids;
    };

    struct Groups {
        std::vector<unsigned> representative;
        std::vector<unsigned> group_of;
    };

    std::array<Blockers, 2> blockers;
    std::array<Groups, 2> groups;
    size_t slots = 0;
    bool sparse;

    void build_blockers();
    void group_suits(std::string_view board);
    std::span<const double> expand_reach(int player, std::span<const double> reach,
                                         Scratch& scratch) const;

    const Row& own_row(int p, size_t index) const {
        const auto& reps = groups[p].representative;
        return blockers[p].rows[reps.empty() ? index : reps[index]];
    }

    void add(int player, size_t index, double weight, Scratch& scratch) const;
    double compatible(int player, const Row& row, const Scratch& scratch) const;
    bool sparse_terminal(int player, std::span<const double> reach, double payoff,
                         std::span<double> values, bool showdown) const;
};

}  // namespace river::plo

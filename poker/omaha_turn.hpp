#pragma once

#include "omaha.hpp"

namespace river::plo {

// Built once per turn. Every betting history shares ranks and card removal,
// while each history has its own river strategies and regrets.
class Runouts {
public:
    struct Outcome {
        CardId card;
        // For strategy export only. Representative river index -> original turn hand.
        std::array<std::vector<unsigned>, 2> original;
    };

    struct River {
        Deals deals;
        std::vector<Outcome> outcomes;
        // The river is strength ordered. The turn has a different order and
        // may also have one policy row for an entire suit orbit.
        std::array<std::vector<unsigned>, 2> parent;
        std::array<std::vector<double>, 2> probability;

        explicit River(Deals&& ranked) : deals(std::move(ranked)) {}
    };

    struct Workspace {
        std::array<std::vector<double>, 2> reach;
        std::vector<double> values;
    };

    static constexpr size_t max_rivers = deck_size - 4;
    static size_t estimate_bytes(size_t hands, size_t threads);

    std::vector<River> rivers;
    size_t legal_cards = 0;

    Runouts(const Spot& spot, const Deals& turn, const SolveConfig& config);

    void gather(const River& river, int player, std::span<const double> turn_reach,
                Workspace& work) const;

    void scatter(const River& river, int player, std::span<const double> river_values,
                 std::span<double> turn_values, bool sampled) const;

private:
    static bool rank_river(const Spot& spot, const Deals& turn, CardId card, Deals& river);
};

}  // namespace river::plo

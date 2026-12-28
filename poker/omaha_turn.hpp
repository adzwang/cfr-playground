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

    template <typename Real>
    struct WorkspaceFor {
        std::array<std::vector<Real>, 2> reach;
        std::vector<Real> values;
    };

    using Workspace = WorkspaceFor<double>;

    static constexpr size_t max_rivers = deck_size - 4;
    static size_t estimate_bytes(size_t hands, size_t threads);

    std::vector<River> rivers;
    size_t legal_cards = 0;

    Runouts(const Spot& spot, const Deals& turn, const SolveConfig& config);

    template <typename Real>
    void gather(const River& river, int player, std::span<const Real> turn_reach,
                WorkspaceFor<Real>& work) const {
        const auto& parent = river.parent[player];
        auto& reach = work.reach[player];
        reach.resize(parent.size());

        for (size_t i = 0; i < parent.size(); i++)
            reach[i] = turn_reach[parent[i]];
    }

    template <typename Real>
    void scatter(const River& river, int player, std::span<const Real> river_values,
                 std::span<Real> turn_values, bool sampled) const {
        const auto& parent = river.parent[player];
        // Uniform sampling over representatives needs the inverse selection probability.
        const Real scale = sampled ? rivers.size() : 1;

        for (size_t i = 0; i < parent.size(); i++) {
            const auto h = parent[i];
            turn_values[h] +=
                river_values[i] * static_cast<Real>(river.probability[player][i]) * scale;
        }
    }

private:
    static bool rank_river(const Spot& spot, const Deals& turn, CardId card, Deals& river);
};

}  // namespace river::plo

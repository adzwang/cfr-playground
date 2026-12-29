// Map hand reaches down the public card tree and chance-weighted values back to the parent.

#pragma once

#include "omaha.hpp"

namespace river::plo {

// One signed count per physical OOP/IP pair, in parent hand order.
// A blocked pair and a pair that always ties both contribute zero.
struct AllInEquity {
    std::vector<std::int16_t> outcomes;
    int runouts = 0;

    template <typename Real>
    void evaluate(int player, std::span<const Real> reach, double stake,
                  std::span<Real> values) const {
        const double scale = (player == 0 ? stake : -stake) / runouts;
        for (size_t i = 0; i < values.size(); i++) {
            double sum = 0;
            for (size_t j = 0; j < reach.size(); j++) {
                const auto pair = player == 0 ? i * reach.size() + j : j * values.size() + i;
                sum += outcomes[pair] * double(reach[j]);
            }
            values[i] = static_cast<Real>(scale * sum);
        }
    }
};

// Each level deals one public card. Betting histories share this card tree,
// while their strategy and regret rows remain independent.
class Runouts {
public:
    struct Outcome {
        CardId card;
        SuitPermutation suits;
        // Representative hand index -> physical hand index on the parent board.
        std::array<std::vector<unsigned>, 2> original;
    };

    struct Branch {
        Deals deals;
        // Prefix of each seat's hand rows across representative boards on this street.
        std::array<size_t, 2> first_row{};
        std::vector<Outcome> outcomes;
        std::unique_ptr<Runouts> next;  // Only a turn branch has children.
        // A parent hand group can split after a card is revealed.
        std::array<std::vector<unsigned>, 2> parent;
        std::array<std::vector<double>, 2> probability;

        explicit Branch(Deals&& ranked) : deals(std::move(ranked)) {}
    };

    template <typename Real>
    struct WorkspaceFor {
        std::array<std::vector<Real>, 2> reach;
        std::vector<Real> values;
    };

    using Workspace = WorkspaceFor<double>;

    static constexpr size_t max_rivers = deck_size - 4;
    static constexpr size_t max_turns = deck_size - 3;
    static size_t estimate_bytes(size_t hands, size_t threads, Street street);

    std::vector<Branch> branches;
    size_t legal_cards = 0;
    AllInEquity all_in;

    Runouts(const Spot& spot, const Deals& parent, const SolveConfig& config);
    size_t all_in_bytes(const Deals& parent, const SolveConfig& config) const;
    void build_all_in(const Deals& parent);

    template <typename Real>
    void gather(const Branch& branch, int player, std::span<const Real> parent_reach,
                WorkspaceFor<Real>& work) const {
        const auto& parent = branch.parent[player];
        auto& reach = work.reach[player];
        reach.resize(parent.size());

        for (size_t i = 0; i < parent.size(); i++)
            reach[i] = parent_reach[parent[i]];
    }

    template <typename Real>
    void scatter(const Branch& branch, int player, std::span<const Real> child_values,
                 std::span<Real> parent_values, bool sampled) const {
        const auto& parent = branch.parent[player];
        // Uniform sampling over representatives needs the inverse selection probability.
        const Real scale = sampled ? branches.size() : 1;

        for (size_t i = 0; i < parent.size(); i++) {
            const auto h = parent[i];
            parent_values[h] +=
                child_values[i] * static_cast<Real>(branch.probability[player][i]) * scale;
        }
    }

private:
    int cards_per_deal;
    struct RiverRanks;

    Runouts(Game game, const std::string& board, const Deals& parent, bool export_hands,
            std::span<const SuitPermutation> symmetries, const RiverRanks* ranks = nullptr);

    static bool deal(const std::string& board, const Deals& parent, CardId card, Deals& child,
                     const RiverRanks* cached);
};

}  // namespace river::plo

// Replay the CUDA benchmark's turn updates on the CPU to check every strategy sum.

#pragma once

#include "game.hpp"

namespace gpu {

// A scalar, depth-first reference for short GPU tests. Evaluate pairs directly
// in turn order. The production CPU solver's subset sweeps sum in a different
// order, which can break a regret tie and change subsequent strategies.
class Reference {
    using Row = std::vector<float>;
    using Reach = std::array<Row, 2>;

    struct Combo {
        std::uint64_t mask = 0;  // Zero means the river removed this hand.
        HandRank rank = 0;
    };

    const GameTree& tree;
    std::vector<std::array<std::vector<Combo>, 2>> boards;
    Row regrets;
    Row sums;
    float probability;
    float discount;
    float weight;

    Row walk(int id, int hero, const Reach& reach) {
        const auto [node, board, first] = tree.nodes[id];
        Row values(reach[hero].size());

        if (node->kind == Node::Kind::Chance) {
            for (size_t r = 0; r < tree.runouts.branches.size(); r++) {
                auto child = walk(first + r, hero, reach);
                for (size_t h = 0; h < values.size(); h++)
                    values[h] += child[h] * probability;
            }
            return values;
        }

        if (node->kind != Node::Kind::Decision) {
            const auto& hands = boards[board];
            for (size_t h = 0; h < values.size(); h++) {
                const auto own = hands[hero][h];
                if (!own.mask) continue;
                for (size_t j = 0; j < hands[1 - hero].size(); j++) {
                    const auto other = hands[1 - hero][j];
                    if (!other.mask || (own.mask & other.mask)) continue;
                    const int sign = node->kind == Node::Kind::Fold
                                         ? (hero == 0 ? 1 : -1)
                                         : (own.rank > other.rank) - (own.rank < other.rank);
                    values[h] += sign * reach[1 - hero][j];
                }
                values[h] *= float(node->payoff);
            }
            return values;
        }

        const int actor = int(node->player);
        const int actions = node->children.size();
        Row total(reach[actor].size());
        for (int a = 0; a < actions; a++)
            for (size_t h = 0; h < total.size(); h++)
                total[h] += std::max(0.f, regrets[(first + a) * tree.width + h]);

        std::vector<Row> children;
        for (int a = 0; a < actions; a++) {
            Reach next = reach;
            Row policy(total.size());
            for (size_t h = 0; h < total.size(); h++) {
                const auto index = (first + a) * tree.width + h;
                policy[h] = total[h] > 0 ? std::max(0.f, regrets[index]) / total[h] : 1.f / actions;
                next[actor][h] *= policy[h];
                if (actor == hero) sums[index] += weight * reach[actor][h] * policy[h];
            }
            auto& child = children.emplace_back(walk(first + a, hero, next));
            for (size_t h = 0; h < values.size(); h++)
                values[h] += actor == hero ? policy[h] * child[h] : child[h];
        }

        if (actor == hero) {
            for (int a = 0; a < actions; a++) {
                for (size_t h = 0; h < values.size(); h++) {
                    float& regret = regrets[(first + a) * tree.width + h];
                    regret *= regret > 0 ? discount : 0.5f;
                    regret = regret + children[a][h] - values[h];
                }
            }
        }
        return values;
    }

public:
    explicit Reference(const GameTree& tree)
        : tree(tree),
          boards(tree.runouts.branches.size() + 1),
          regrets(tree.nodes.size() * tree.width),
          sums(regrets.size()),
          probability(1.f / (48 - 2 * tree.turn.hands[0].front().count)) {
        for (size_t b = 0; b < boards.size(); b++) {
            for (int p : {0, 1}) {
                auto& side = boards[b][p];
                side.resize(tree.turn.hands[p].size());
                const auto& hands = tree.deals(b).hands[p];
                for (size_t h = 0; h < hands.size(); h++)
                    side[tree.hand_index(b, p, h)] = {hands[h].mask(), hands[h].rank};
            }
        }
    }

    void verify(int iterations, const Row& gpu_sums) {
        Reach initial;
        for (int p : {0, 1}) {
            const auto& weights = tree.turn.initial[p];
            initial[p].assign(weights.begin(), weights.end());
        }
        for (int t = 1; t <= iterations; t++) {
            const float factor = (t - 1) * std::sqrt(float(t - 1));
            discount = factor / (1 + factor);
            weight = float(t) * t;
            for (int hero : {0, 1})
                walk(0, hero, initial);
        }

        if (sums != gpu_sums) {
            const auto mismatch = std::ranges::mismatch(sums, gpu_sums);
            throw std::runtime_error("CPU and GPU strategy sums differ at index " +
                                     std::to_string(mismatch.in1 - sums.begin()));
        }
    }
};

}  // namespace gpu

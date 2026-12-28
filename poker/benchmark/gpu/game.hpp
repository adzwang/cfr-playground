// Flatten the benchmark turn tree into levels and prepare dense payoff tables for each river.

#pragma once

#include "poker/betting_tree.hpp"
#include "poker/omaha_turn.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace gpu {

using namespace river;
using betting::Node;
using Values = std::vector<double>;

// Keep the host/device records in sync with turn.cu.
struct Branch {
    int parent, first, count, actor;
};

struct Leaf {
    int node, matrix;
    float payoff;
};

static_assert(sizeof(Branch) == 16 && sizeof(Leaf) == 12);

struct GameTree {
    struct Entry {
        const Node* node;
        int board;
        int first;
    };

    struct Level {
        size_t start;
        int count;
    };

    plo::Deals turn;
    plo::Runouts runouts;
    Node root;
    int width;
    std::vector<Entry> nodes;
    std::vector<Level> levels;
    std::vector<Branch> branches;
    std::vector<Leaf> leaves;

    explicit GameTree(const Spot& spot)
        : turn(spot),
          runouts(spot, turn, {}),
          root(betting::build(spot, {})),
          width(std::max(turn.hands[0].size(), turn.hands[1].size())) {
        // This benchmark deliberately targets small physical ranges, with no
        // suit compression. Policy rows keep their turn indices on every board.
        if (width > 128)
            throw std::invalid_argument("GPU benchmark supports up to 128 hands per seat");

        nodes.push_back({&root, 0, 0});
        for (size_t start = 0; start < nodes.size();) {
            const size_t end = nodes.size();
            const size_t first = branches.size();
            for (size_t i = start; i < end; i++)
                append_children(i);

            if (branches.size() != first) levels.push_back({first, int(branches.size() - first)});
            start = end;
        }
    }

    GameTree(const GameTree&) = delete;
    GameTree& operator=(const GameTree&) = delete;

    void append_children(int id) {
        const auto [node, board, unused] = nodes[id];
        const int first = nodes.size();
        nodes[id].first = first;

        if (node->kind == Node::Kind::Chance) {
            branches.push_back({id, first, int(runouts.branches.size()), -1});
            for (size_t r = 0; r < runouts.branches.size(); r++)
                nodes.push_back({&node->children.front(), int(r + 1), 0});
        } else if (node->kind == Node::Kind::Decision) {
            branches.push_back({id, first, int(node->children.size()), int(node->player)});
            for (const auto& child : node->children)
                nodes.push_back({&child, board, 0});
        } else {
            const int matrix = 2 * board + (node->kind == Node::Kind::Showdown);
            leaves.push_back({id, matrix, float(node->payoff)});
        }
    }

    const plo::Deals& deals(int board) const {
        return board == 0 ? turn : runouts.branches[board - 1].deals;
    }

    int hand_index(int board, int p, int i) const {
        return board == 0 ? i : int(runouts.branches[board - 1].parent[p][i]);
    }

    // A board and its transpose are shared across every terminal on that
    // board. Keep the hero index contiguous for neighboring CUDA threads.
    std::vector<signed char> matrices(int hero) const {
        const int cells = width * width;
        std::vector<signed char> result(2 * (1 + runouts.branches.size()) * cells);

        for (int b = 0; b <= int(runouts.branches.size()); b++) {
            const auto& hands = deals(b).hands;
            for (int i = 0; i < int(hands[0].size()); i++) {
                const auto& oop = hands[0][i];
                for (int j = 0; j < int(hands[1].size()); j++) {
                    const auto& ip = hands[1][j];
                    if (oop.mask() & ip.mask()) continue;

                    const int x = hand_index(b, 0, i);
                    const int y = hand_index(b, 1, j);
                    const int offset = 2 * b * cells + (hero == 0 ? y * width + x : x * width + y);
                    result[offset] = 1;
                    result[offset + cells] = (oop.rank > ip.rank) - (oop.rank < ip.rank);
                }
            }
        }
        return result;
    }
};

// Evaluate the downloaded policy on CPU using the regular double-precision
// blocker sweeps and chance projections. No GPU payoff matrix is used here.
struct Replay {
    const GameTree& tree;
    const std::vector<float>& sums;
    plo::Deals::Scratch scratch;

    double evaluate(int hero, bool best) {
        const auto values = walk(0, hero, best, tree.turn.initial[1 - hero]);
        return tree.turn.expect(values, Player(hero)) / tree.turn.normalizer;
    }

    Values walk(int id, int hero, bool best, const Values& opponent) {
        const auto [node, board, first] = tree.nodes[id];
        const auto& street = tree.deals(board);
        Values values(street.initial[hero].size());

        if (node->kind == Node::Kind::Fold) {
            const double payoff = hero == 0 ? node->payoff : -node->payoff;
            street.fold(Player(hero), opponent, payoff, values, scratch);
        } else if (node->kind == Node::Kind::Showdown) {
            street.showdown(Player(hero), opponent, node->payoff, values, scratch);
        } else if (node->kind == Node::Kind::Chance) {
            plo::Runouts::Workspace work;
            for (int r = 0; r < int(tree.runouts.branches.size()); r++) {
                const auto& river = tree.runouts.branches[r];
                tree.runouts.gather<double>(river, 1 - hero, opponent, work);
                auto child = walk(first + r, hero, best, work.reach[1 - hero]);
                tree.runouts.scatter<double>(river, hero, child, values, false);
            }
        } else {
            const int actor = int(node->player);
            const int actions = node->children.size();
            Values total(street.initial[actor].size());
            auto weight = [&](int a, int h) {
                return sums[(first + a) * tree.width + tree.hand_index(board, actor, h)];
            };
            for (int a = 0; a < actions; a++)
                for (size_t h = 0; h < total.size(); h++)
                    total[h] += weight(a, h);

            for (int a = 0; a < actions; a++) {
                auto prob = [&](int h) {
                    return total[h] == 0 ? 1.0 / actions : weight(a, h) / total[h];
                };
                Values next;
                if (actor != hero) {
                    next.resize(opponent.size());
                    for (size_t h = 0; h < next.size(); h++)
                        next[h] = opponent[h] * prob(h);
                }

                auto child = walk(first + a, hero, best, actor == hero ? opponent : next);
                for (size_t h = 0; h < values.size(); h++) {
                    if (actor != hero)
                        values[h] += child[h];
                    else if (best)
                        values[h] = a == 0 ? child[h] : std::max(values[h], child[h]);
                    else
                        values[h] += prob(h) * child[h];
                }
            }
        }
        return values;
    }
};

}  // namespace gpu

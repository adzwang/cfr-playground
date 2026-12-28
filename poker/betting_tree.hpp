#pragma once

#include "solver.hpp"

#include <utility>

namespace river::betting {

// Decisions carry their action names for export. Every chance node stores
// one river template regardless of the number of distinct runouts.
struct Node {
    enum class Kind : std::uint8_t { Decision, Chance, Showdown, Fold };

    Kind kind;
    Player player;      // Only used at decisions
    double payoff = 0;  // showdown stake or signed OOP fold payoff

    std::vector<std::string> actions;
    std::vector<Node> children;

    explicit Node(Player p) : kind(Kind::Decision), player(p) {}
    Node(Kind terminal, double amount) : kind(terminal), player{}, payoff(amount) {}

    void add(std::string action, Node child) {
        actions.push_back(std::move(action));
        children.push_back(std::move(child));
    }
};

// Only the first street and its river templates retain vectors and labels.
// A compact index identifies a contiguous block of child records. The
// records are never resized after construction, and each worker owns its
// own subtree's mutable policy cache flags.
struct ExecutionNode {
    size_t first_child = 0;
    size_t actions = 0;
    // Decisions address a row of the training arrays. Only terminals pay out.
    union {
        size_t offset = 0;
        double payoff;
    };
    Player player;
    Node::Kind kind;
    bool strategy_dirty = true;
};

Node build(const Spot& spot, const SolveConfig& config);

}  // namespace river::betting

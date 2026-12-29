// Define the labelled betting tree and the compact child indices used during traversal.

#pragma once

#include "solver.hpp"

#include <utility>

namespace river::betting {

// Decisions carry their action names for export. Every chance node stores
// one next-street template regardless of the number of distinct runouts.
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

// Only the first street and its continuation templates retain vectors and labels.
// A compact index identifies a contiguous block of child records. The
// execution tree is read-only once built.
struct ExecutionNode {
    size_t first_child = 0;
    size_t actions = 0;
    // Decisions address training rows. Chance nodes store zero unless the
    // remaining cards lead straight to showdown, in which case they store its stake.
    union {
        size_t offset = 0;
        double payoff;
    };
    Player player;
    Node::Kind kind;
};

Node build(const Spot& spot, const SolveConfig& config);

}  // namespace river::betting

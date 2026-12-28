#pragma once

#include "solver.hpp"

#include <utility>

namespace river::betting {

// Decision children correspond to actions. A chance node starts with one
// continuation template, then receives a copy per distinct runout at layout.
struct Node {
    enum class Kind { Decision, Chance, Showdown, Fold };

    Kind kind;
    Player player;      // Only used at decisions
    double payoff = 0;  // showdown stake or signed OOP fold payoff

    std::vector<std::string> actions;
    std::vector<Node> children;

    size_t offset = 0;
    bool strategy_dirty = true;

    explicit Node(Player p) : kind(Kind::Decision), player(p) {}
    Node(Kind terminal, double amount) : kind(terminal), player{}, payoff(amount) {}

    void add(std::string action, Node child) {
        actions.push_back(std::move(action));
        children.push_back(std::move(child));
    }
};

Node build(const Spot& spot, const SolveConfig& config);

}  // namespace river::betting

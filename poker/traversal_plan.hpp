#pragma once

#include "betting_tree.hpp"

#include <algorithm>
#include <vector>

namespace river {

// Plan on the unexpanded template. Only split betting decisions on
// the first street, so each worker owns complete runouts and their CFR state.
struct TraversalPlan {
    using Node = betting::Node;

    struct Decision {
        size_t parent;
        size_t action;
        size_t depth;
    };

    struct Job {
        size_t parent;
        size_t action;
        size_t cost;
    };

    size_t threads;
    std::vector<Decision> decisions;  // Parents before children
    std::vector<Job> jobs;            // Independent subtrees, largest first

    TraversalPlan(const Node& root, Street street, size_t requested) {
        const bool turn = street == Street::Turn;
        // Each opening bet, plus every IP action after OOP checks.
        const size_t openings = root.actions.size() + root.children.front().actions.size() - 1;
        threads = std::min(requested, turn ? openings : root.actions.size());
        if (threads == 1) return;

        // Smaller jobs give a worker finishing early a chance to help.
        // A river-only solve retains the original one-job-per-action plan.
        const size_t target = turn ? cost(root) / (3 * threads) : 0;
        split(root, 0, 0, 0, target, turn);
        std::ranges::stable_sort(jobs, std::greater{}, &Job::cost);
    }

private:
    // One river template per history is enough to compare their relative sizes.
    static size_t cost(const Node& node) {
        size_t total = 1;
        for (const auto& child : node.children)
            total += cost(child);
        return total;
    }

    void split(const Node& node, size_t parent, size_t action, size_t depth, size_t target,
               bool turn) {
        const size_t index = decisions.size();
        decisions.push_back({parent, action, depth});

        for (size_t a = 0; a < node.children.size(); a++) {
            auto& child = node.children[a];
            const size_t weight = turn ? cost(child) : 1;

            if (turn && child.kind == Node::Kind::Decision && weight > target) {
                split(child, index, a, depth + 1, target, turn);
            } else {
                jobs.push_back({index, a, weight});
            }
        }
    }
};

}  // namespace river

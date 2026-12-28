#include <algorithm>
#include <array>
#include <bit>
#include <format>
#include <iostream>
#include <random>
#include <string>
#include <vector>

// Set of claims made so far: bit `a` is set if claim `a` has been made.
// Claims only ever get stronger, so the set also gives their order.
using ClaimHistory = unsigned;
using InfoSetId = unsigned;

class Dudo {
public:
    static constexpr int NUM_SIDES = 6;
    static constexpr int NUM_ACTIONS = 2 * NUM_SIDES + 1;
    static constexpr int DUDO = NUM_ACTIONS - 1;
    static constexpr int NUM_HISTORIES = 1 << DUDO;

    using DiceRoll = std::array<int, 2>;
    using ActionValues = std::array<double, NUM_ACTIONS>;

    static constexpr std::array<int, DUDO> claim_num{1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2};
    static constexpr std::array<int, DUDO> claim_rank{2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6, 1};

    static std::string claim_history_to_string(ClaimHistory history) {
        std::string result{};

        for (int action = 0; action < DUDO; action++) {
            if (history & (1u << action)) {
                if (result.size() > 0) result += ',';

                result +=
                    std::to_string(claim_num[action]) + '*' + std::to_string(claim_rank[action]);
            }
        }

        return result;
    }

    void train(int iters) {
        double util = 0;

        for (int i = 0; i < iters; i++) {
            DiceRoll dice{die(gen), die(gen)};

            util += cfr(dice, 0, 1, 1);
        }

        std::cout << "Average game value: " << util / iters << '\n';

        for (int roll = 1; roll <= NUM_SIDES; roll++) {
            for (ClaimHistory history = 0; history < NUM_HISTORIES; history++) {
                std::cout << info_set_to_string(roll, history) << '\n';
            }
        }
    }

private:
    struct Node {
        ActionValues regret_sum{};
        ActionValues strategy_sum{};
    };

    // the strongest claim made, or -1 if there are none
    static int strongest_claim_in(ClaimHistory history) { return std::bit_width(history) - 1; }

    // legal actions are [min_action, max_action]: you can only go stronger, or dudo if there is
    // a claim to doubt
    static int min_action(ClaimHistory history) { return strongest_claim_in(history) + 1; }
    static int max_action(ClaimHistory history) { return history == 0 ? DUDO - 1 : DUDO; }

    static InfoSetId info_set_id(int player_roll, ClaimHistory history) {
        return (player_roll - 1) * NUM_HISTORIES + history;
    }

    // Scales the legal actions' positive weights to sum to 1, or uniform if there are none.
    // Illegal actions get 0.
    static ActionValues normalise(const ActionValues& weights, ClaimHistory history) {
        const int first = min_action(history);
        const int last = max_action(history);

        ActionValues result{};
        double normalising_sum = 0;

        for (int action = first; action <= last; action++) {
            result[action] = std::max(weights[action], 0.0);
            normalising_sum += result[action];
        }

        for (int action = first; action <= last; action++) {
            result[action] =
                normalising_sum > 0 ? result[action] / normalising_sum : 1.0 / (last - first + 1);
        }

        return result;
    }

    std::string info_set_to_string(int player_roll, ClaimHistory history) const {
        const Node& node = nodes[info_set_id(player_roll, history)];
        const ActionValues average = normalise(node.strategy_sum, history);

        std::string strategy_string = "[";

        for (std::size_t i = 0; i < average.size(); i++) {
            if (i > 0) strategy_string += ", ";

            strategy_string += std::format("{:.4f}", average[i]);
        }

        strategy_string += ']';

        std::string info_set_string =
            std::to_string(player_roll) + " - " + claim_history_to_string(history);

        return std::format("{:>4}: {}", info_set_string, strategy_string);
    }

    // payoff to the player who calls dudo on the strongest claim
    static double dudo_payoff(const DiceRoll& dice, int strongest_claim) {
        return num_rank(dice, claim_rank[strongest_claim]) < claim_num[strongest_claim] ? 1 : -1;
    }

    static int num_rank(const DiceRoll& dice, int rank) {
        return std::ranges::count_if(dice, [rank](int roll) { return roll == rank || roll == 1; });
    }

    double cfr(const DiceRoll& dice, ClaimHistory history, double p0, double p1) {
        // neither player ever gets here, so nothing below can change any regret or average
        if (p0 == 0 && p1 == 0) return 0;

        const int player = std::popcount(history) % 2;
        const double own_reach = player == 0 ? p0 : p1;
        const double opponent_reach = player == 0 ? p1 : p0;

        const int first = min_action(history);
        const int last = max_action(history);

        Node& node = nodes[info_set_id(dice[player], history)];
        const ActionValues strategy = normalise(node.regret_sum, history);

        // for each action, recursively call cfr with additional history and probability
        ActionValues util;
        double node_util = 0;

        for (int action = first; action <= last; action++) {
            if (action == DUDO) {
                util[action] = dudo_payoff(dice, first - 1);
            } else {
                const ClaimHistory next_history = history | (1u << action);

                util[action] = player == 0 ? -cfr(dice, next_history, p0 * strategy[action], p1)
                                           : -cfr(dice, next_history, p0, p1 * strategy[action]);
            }

            node_util += strategy[action] * util[action];
        }

        // for each action, accumulate the average strategy and counterfactual regret
        for (int action = first; action <= last; action++) {
            node.strategy_sum[action] += own_reach * strategy[action];
            node.regret_sum[action] += opponent_reach * (util[action] - node_util);
        }

        return node_util;
    }

    // one node for every roll and claim history, indexed by info_set_id
    std::vector<Node> nodes = std::vector<Node>(NUM_SIDES * NUM_HISTORIES);

    std::random_device rd;
    std::mt19937 gen{rd()};

    std::uniform_int_distribution<int> die{1, 6};
};

int main() {
    Dudo trainer{};
    trainer.train(1000000);

    return 0;
}

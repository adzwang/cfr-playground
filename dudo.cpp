#include <array>
#include <cstdlib>
#include <format>
#include <iostream>
#include <map>
#include <random>
#include <string>
#include <vector>

using InfoSetId = int;

class Dudo {
public:
    static constexpr int NUM_SIDES = 6;
    static constexpr int NUM_ACTIONS = 2 * NUM_SIDES + 1;
    static constexpr int DUDO = NUM_ACTIONS - 1;

    using ClaimHistory = std::array<bool, NUM_ACTIONS>;
    using DiceRoll = std::array<int, 2>;

    static constexpr std::array<int, DUDO> claim_num{1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2};
    static constexpr std::array<int, DUDO> claim_rank{2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6, 1};

    static std::string claim_history_to_string(ClaimHistory is_claimed) {
        std::string result{};

        for (int action = 0; action < DUDO; action++) {
            if (is_claimed[action]) {
                if (result.size() > 0) result += ',';

                result +=
                    std::to_string(claim_num[action]) + '*' + std::to_string(claim_rank[action]);
            }
        }

        return result;
    }

    static InfoSetId info_set_to_int(int player_roll, ClaimHistory is_claimed) {
        InfoSetId info_set_num = player_roll;
        for (int action = DUDO - 1; action >= 0; action--) {
            info_set_num = 2 * info_set_num + (is_claimed[action] ? 1 : 0);
        }

        return info_set_num;
    }

    static std::pair<int, ClaimHistory> int_to_info_set(InfoSetId info_set_num) {
        ClaimHistory is_claimed{};

        for (int action = 0; action < DUDO; action++) {
            is_claimed[action] = info_set_num % 2 == 1;
            info_set_num /= 2;
        }

        // whatever is left is the roll
        int player_roll = static_cast<int>(info_set_num);

        return {player_roll, is_claimed};
    }

    void train(int iters) {
        double util = 0;

        for (int i = 0; i < iters; i++) {
            DiceRoll dice{die(gen), die(gen)};

            util += cfr(dice, {}, 1, 1);
        }

        std::cout << "Average game value: " << util / iters << std::endl;

        for (auto& [_, node] : node_map) {
            std::cout << node.to_string() << std::endl;
        }
    }

private:
    class Node {
    public:
        InfoSetId info_set;
        // legal actions are [min_action, max_action]
        int min_action;
        int max_action;
        std::vector<double> regret_sum;
        std::vector<double> strategy;
        std::vector<double> strategy_sum;

        Node(InfoSetId info_set, int min_action, int max_action)
            : info_set(info_set),
              min_action(min_action),
              max_action(max_action),
              regret_sum(NUM_ACTIONS),
              strategy(NUM_ACTIONS),
              strategy_sum(NUM_ACTIONS) {}

        std::vector<double>& get_strategy(double realisation_weight) {
            double normalising_sum = 0;

            for (int action = 0; action < NUM_ACTIONS; action++) {
                strategy[action] = regret_sum[action] > 0 ? regret_sum[action] : 0;
                normalising_sum += strategy[action];
            }

            for (int action = 0; action < NUM_ACTIONS; action++) {
                if (normalising_sum > 0) {
                    strategy[action] /= normalising_sum;
                } else {
                    strategy[action] = uniform_probability(action);
                }

                strategy_sum[action] += realisation_weight * strategy[action];
            }

            return strategy;
        }

        std::vector<double> get_average_strategy() {
            std::vector<double> average_strategy(NUM_ACTIONS);
            double normalising_sum = 0;

            for (int action = 0; action < NUM_ACTIONS; action++) {
                normalising_sum += strategy_sum[action];
            }

            for (int action = 0; action < NUM_ACTIONS; action++) {
                if (normalising_sum > 0) {
                    average_strategy[action] = strategy_sum[action] / normalising_sum;
                } else {
                    average_strategy[action] = uniform_probability(action);
                }
            }

            return average_strategy;
        }

        // uniform over the legal actions, 0 for illegal ones
        double uniform_probability(int action) const {
            bool is_legal = action >= min_action && action <= max_action;
            return is_legal ? 1.0 / (max_action - min_action + 1) : 0;
        }

        std::string to_string() {
            std::string strategy_string = "[";

            std::vector<double> average = get_average_strategy();

            for (std::size_t i = 0; i < average.size(); i++) {
                if (i > 0) strategy_string += ", ";

                strategy_string += std::format("{:.4f}", average[i]);
            }

            strategy_string += ']';

            auto [player_roll, claim_history] = int_to_info_set(info_set);

            std::string info_set_string =
                std::to_string(player_roll) + " - " + claim_history_to_string(claim_history);

            return std::format("{:>4}: {}", info_set_string, strategy_string);
        }
    };

    double cfr(DiceRoll& dice, ClaimHistory history, double p0, double p1) {
        int plays = plays_in(history);
        int player = plays % 2;
        int opponent = 1 - player;

        int strongest_claim = strongest_claim_in(history);

        // return payoff for terminal states
        if (history[DUDO]) {
            int num_dice = num_rank(dice, claim_rank[strongest_claim]);

            if (num_dice < claim_num[strongest_claim]) {
                return -1;
            } else {
                return 1;
            }
        }

        // encode the rules: with no history, you can't dudo, with a history, you can only go stronger
        int min_allowed_action = strongest_claim + 1;
        int max_allowed_action = strongest_claim == -1 ? DUDO - 1 : DUDO;

        InfoSetId info_set = info_set_to_int(dice[player], history);

        // get information set node or create it if non-existent
        auto [it, inserted] =
            node_map.try_emplace(info_set, info_set, min_allowed_action, max_allowed_action);
        Node& node = it->second;

        // for each action, recursively call cfr with additional history and probability
        std::vector<double>& strategy = node.get_strategy(player == 0 ? p0 : p1);
        std::vector<double> util(NUM_ACTIONS);
        double node_util = 0;

        for (int action = min_allowed_action; action <= max_allowed_action; action++) {
            ClaimHistory next_history = history;
            next_history[action] = true;

            util[action] = player == 0 ? -cfr(dice, next_history, p0 * strategy[action], p1)
                                       : -cfr(dice, next_history, p0, p1 * strategy[action]);

            node_util += strategy[action] * util[action];
        }

        // for each action, compute and accumulate counterfactual regret
        for (int action = min_allowed_action; action <= max_allowed_action; action++) {
            // correct, if we never increment regret sum for disallowed actions,
            // they never are given any probability mass so they're nevr chosen

            double regret = util[action] - node_util;
            node.regret_sum[action] += (player == 0 ? p1 : p0) * regret;
        }

        return node_util;
    }

    int plays_in(ClaimHistory history) {
        int plays = 0;

        for (auto claimed : history) {
            if (claimed) plays++;
        }

        return plays;
    }

    int strongest_claim_in(ClaimHistory history) {
        for (int action = DUDO - 1; action >= 0; action--) {
            if (history[action]) return action;
        }

        return -1;
    }

    int num_rank(DiceRoll& dice, int rank) {
        int num_dice = 0;

        for (auto roll : dice) {
            if (roll == rank || roll == 1) num_dice++;
        }

        return num_dice;
    }

    std::map<InfoSetId, Node> node_map{};

    std::random_device rd;
    std::mt19937 gen{rd()};

    std::uniform_int_distribution<int> die{1, 6};
};

int main() {
    Dudo trainer{};
    trainer.train(100000);

    return 0;
}
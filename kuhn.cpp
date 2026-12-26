#include <algorithm>
#include <format>
#include <iostream>
#include <map>
#include <random>
#include <string>
#include <vector>

class KuhnPoker {
public:
    static constexpr int PASS = 0;
    static constexpr int BET = 1;
    static constexpr int NUM_ACTIONS = 2;

    void train(int iters) {
        std::array<int, 3> cards{1, 2, 3};
        double util = 0;

        for (int i = 0; i < iters; i++) {
            std::shuffle(cards.begin(), cards.end(), gen);

            util += cfr(cards, "", 1, 1);
        }

        std::cout << "Average game value: " << util / iters << std::endl;

        for (auto& [_, node] : node_map) {
            std::cout << node.to_string() << std::endl;
        }
    }

private:
    class Node {
    public:
        std::string info_set;
        std::vector<double> regret_sum;
        std::vector<double> strategy;
        std::vector<double> strategy_sum;

        explicit Node(std::string info_set)
            : info_set(std::move(info_set)),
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
                    strategy[action] = 1.0 / NUM_ACTIONS;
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
                    average_strategy[action] = 1.0 / NUM_ACTIONS;
                }
            }

            return average_strategy;
        }

        std::string to_string() {
            std::string strategy_string = "[";

            std::vector<double> average = get_average_strategy();

            for (std::size_t i = 0; i < average.size(); i++) {
                if (i > 0) strategy_string += ", ";

                strategy_string += std::format("{:.4f}", average[i]);
            }

            strategy_string += ']';

            return std::format("{:>4}: {}", info_set, strategy_string);
        }
    };

    double cfr(std::array<int, 3>& cards, std::string history, double p0, double p1) {
        int plays = history.size();
        int player = plays % 2;
        int opponent = 1 - player;

        // return payoff for terminal states
        if (plays > 1) {
            bool terminal_pass = history[plays - 1] == 'p';
            bool double_bet = history[plays - 1] == history[plays - 2] && history[plays - 1] == 'b';

            bool is_player_card_higher = cards[player] > cards[opponent];

            if (terminal_pass) {
                if (history == "pp") {
                    return is_player_card_higher ? 1 : -1;
                } else {
                    return 1;
                }
            } else if (double_bet) {
                return is_player_card_higher ? 2 : -2;
            }
        }

        std::string info_set = std::to_string(cards[player]) + history;

        // get information set node or create it if nonexistent
        auto [it, inserted] = node_map.try_emplace(info_set, info_set);
        Node& node = it->second;

        // for each action, recursively call cfr with additional history and probability
        std::vector<double>& strategy = node.get_strategy(player == 0 ? p0 : p1);
        std::vector<double> util(NUM_ACTIONS);
        double node_util = 0;

        for (int action = 0; action < NUM_ACTIONS; action++) {
            std::string next_history = history + (action == 0 ? 'p' : 'b');
            util[action] = player == 0 ? -cfr(cards, next_history, p0 * strategy[action], p1)
                                       : -cfr(cards, next_history, p0, p1 * strategy[action]);

            node_util += strategy[action] * util[action];
        }

        // for each action, compute and accumulate counterfactual regret
        for (int action = 0; action < NUM_ACTIONS; action++) {
            double regret = util[action] - node_util;
            node.regret_sum[action] += (player == 0 ? p1 : p0) * regret;
        }

        return node_util;
    }

    std::map<std::string, Node> node_map{};

    std::random_device rd;
    std::mt19937 gen{rd()};
};

int main() {
    KuhnPoker trainer{};
    trainer.train(100000000);

    return 0;
}
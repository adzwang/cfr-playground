#include <iostream>
#include <vector>
#include <random>

#include "strategy.hpp"

/*
- For each player, initialise all cumulative regrets to 0.
- For some number of iterations:
  - Compute a regret-matching strategy profile. (If all regrets for a player are non-positive, use a uniform random strategy.)
  - Add the strategy profile to the strategy profile sum.
  - Select each player action profile according to the strategy profile.
  - Compute player regrets.
  - Add player regrets to player cumulative regrets.
- Return the average strategy profile, i.e. the strategy profile sum divided by the number of iterations.
*/

class RPSRegretMatcher : public Strategy {
public:
    static constexpr int NUM_ACTIONS = 3;

    std::vector<double> regret_sum;
    std::vector<double> strategy;
    // we keep him around for the average strategy later
    std::vector<double> strategy_sum;
    std::vector<double> action_utility;

    RPSRegretMatcher() : regret_sum(NUM_ACTIONS), strategy(NUM_ACTIONS), strategy_sum(NUM_ACTIONS), action_utility(NUM_ACTIONS) {}

    int get_action(const std::vector<double>& probabilities) {
        double r = uniform(gen);
        
        int a = 0;
        double cumulative_probability = 0;

        while (a < NUM_ACTIONS - 1) {
            cumulative_probability += probabilities[a];

            if (r < cumulative_probability) break;

            a++;
        }

        return a;
    }

    void train(int iters) {
        for (int i = 0; i < iters; i++) {
            take_training_step();
        }
    }

    void take_training_step() {
        // get regret-matched mixed-strategy actions
        std::vector<double>& probabilities = get_strategy();

        // accumulate for average (taken out of get_strategy in multiplayer format)
        for (int a = 0; a < NUM_ACTIONS; a++) {
            strategy_sum[a] += probabilities[a];
        }

        int my_action = get_action(probabilities);
        int other_action = get_action(opponent_strategy->get_strategy());

        // compute action utilities
        action_utility[other_action] = 0; // draws have 0 utility
        action_utility[(other_action + 1 + 3) % NUM_ACTIONS] = 1; // the winner has +1 utility
        action_utility[(other_action - 1 + 3) % NUM_ACTIONS] = -1; // the loser has -1 utility

        // accumulate action regrets
        for (int a = 0; a < NUM_ACTIONS; a++) {
            regret_sum[a] += action_utility[a] - action_utility[my_action];
        }
    }

    std::vector<double> get_average_strategy() {
        std::vector<double> average_strategy(NUM_ACTIONS);
        double normalising_sum = 0;

        for (int a = 0; a < NUM_ACTIONS; a++) {
            normalising_sum += strategy_sum[a];
        }

        for (int a = 0; a < NUM_ACTIONS; a++) {
            if (normalising_sum > 0) {
                average_strategy[a] = strategy_sum[a] / normalising_sum;
            } else {
                average_strategy[a] = 1.0 / NUM_ACTIONS;
            }
        }

        return average_strategy;
    }

    std::vector<double>& get_strategy() override {
        double normalising_sum = 0;
        // compute a regret-matched current strategy
        for (int a = 0; a < NUM_ACTIONS; a++) {
            strategy[a] = regret_sum[a] > 0 ? regret_sum[a] : 0;
            normalising_sum += strategy[a];
        }

        // add strategy profile to strategy profile sum
        for (int a = 0; a < NUM_ACTIONS; a++) {
            if (normalising_sum > 0) {
                strategy[a] /= normalising_sum;
            } else {
                // non-positive normalising sum: make the strategy uniform

                strategy[a] = 1.0 / NUM_ACTIONS;
            }
        }

        return strategy;
    }

    void set_opponent_strategy(Strategy& strategy) {
        opponent_strategy = &strategy;
    }

private:
    std::random_device rd;
    std::mt19937 gen{rd()};
    std::uniform_real_distribution<> uniform{0.0,1.0};
    Strategy* opponent_strategy;
};

void print_strategy(std::vector<double> strategy) {
    for (const auto elem : strategy) {
        std::cout << elem << ' ';
    }

    std::cout << std::endl;
}

int main() {
    RPSRegretMatcher trainer1{};
    RPSRegretMatcher trainer2{};

    trainer1.set_opponent_strategy(trainer2);
    trainer2.set_opponent_strategy(trainer1);

    for (int i = 0; i < 10000000; i++) {
        trainer1.take_training_step();
        trainer2.take_training_step();
    }

    print_strategy(trainer1.get_average_strategy());
    print_strategy(trainer2.get_average_strategy());
}
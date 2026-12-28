#include "regret_matcher_strategy.hpp"

#include <iostream>

RegretMatcherStrategy::RegretMatcherStrategy(int num_actions)
    : NUM_ACTIONS{num_actions},
      regret_sum(num_actions),
      strategy_sum(num_actions),
      strategy(num_actions) {}

std::vector<double>& RegretMatcherStrategy::get_strategy() {
    double normalising_sum = 0;

    // compute a regret-matched current strategy
    for (int action = 0; action < NUM_ACTIONS; action++) {
        strategy[action] = regret_sum[action] > 0 ? regret_sum[action] : 0;
        normalising_sum += strategy[action];
    }

    // add strategy profile to strategy profile sum
    for (int action = 0; action < NUM_ACTIONS; action++) {
        if (normalising_sum > 0) {
            strategy[action] /= normalising_sum;
        } else {
            // non-positive normalising sum: make the strategy uniform

            strategy[action] = 1.0 / NUM_ACTIONS;
        }
    }

    return strategy;
}

int RegretMatcherStrategy::get_action(const std::vector<double>& probabilities) {
    assert(probabilities.size() == NUM_ACTIONS);

    double r = uniform(gen);

    int action = 0;
    double cumulative_probability = 0;

    while (action < NUM_ACTIONS - 1) {
        cumulative_probability += probabilities[action];

        if (r < cumulative_probability) break;

        action++;
    }

    return action;
}

void RegretMatcherStrategy::train(int iters) {
    for (int i = 0; i < iters; i++) {
        take_training_step();
    }
}

void RegretMatcherStrategy::take_training_step() {
    // get regret-matched mixed strategy actions
    std::vector<double>& probabilities = get_strategy();

    // accumulate for average sum
    for (int action = 0; action < NUM_ACTIONS; action++) {
        strategy_sum[action] += probabilities[action];
    }

    int my_action = get_action(probabilities);
    int other_action = get_action(opponent_strategy->get_strategy());

    accumulate_regrets(my_action, other_action);
}

std::vector<double> RegretMatcherStrategy::get_average_strategy() {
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

void RegretMatcherStrategy::set_opponent_strategy(Strategy& strategy) {
    opponent_strategy = &strategy;
}

void print_strategy(std::vector<double> strategy) {
    for (const auto elem : strategy) {
        if (elem < 1e-5) {
            std::cout << 0 << ' ';
            continue;
        }

        std::cout << elem << ' ';
    }

    std::cout << std::endl;
}
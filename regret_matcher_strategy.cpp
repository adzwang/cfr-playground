#include "regret_matcher_strategy.hpp"

#include <iostream>

RegretMatcherStrategy::RegretMatcherStrategy(int num_actions) : regret_sum(num_actions), strategy_sum(num_actions), strategy(num_actions), NUM_ACTIONS{num_actions} {}

std::vector<double>& RegretMatcherStrategy::get_strategy() {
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

int RegretMatcherStrategy::get_action(const std::vector<double>& probabilities) {
    assert(probabilities.size() == NUM_ACTIONS);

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

void RegretMatcherStrategy::train(int iters) {
    for (int i = 0; i < iters; i++) {
        take_training_step();
    }
}

void RegretMatcherStrategy::take_training_step() {
    // get regret-matched mixed strategy actions
    std::vector<double>& probabilities = get_strategy();

    // accumulate for average sum
    for (int a = 0; a < NUM_ACTIONS; a++) {
        strategy_sum[a] += probabilities[a];
    }

    int my_action = get_action(probabilities);
    int other_action = get_action(opponent_strategy->get_strategy());

    accumulate_regrets(my_action, other_action);
}

std::vector<double> RegretMatcherStrategy::get_average_strategy() {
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

void RegretMatcherStrategy::set_opponent_strategy(Strategy& strategy) {
    opponent_strategy = &strategy;
}

void print_strategy(std::vector<double> strategy) {
    for (const auto elem : strategy) {
        std::cout << elem << ' ';
    }

    std::cout << std::endl;
}
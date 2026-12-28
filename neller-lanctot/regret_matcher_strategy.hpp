#pragma once

#include "strategy.hpp"

#include <cassert>
#include <random>
#include <vector>

class RegretMatcherStrategy : public Strategy {
public:
    explicit RegretMatcherStrategy(int num_actions);

    /*
    * Return a normalised regret-matched strategy.
    */
    std::vector<double>& get_strategy();

    /*
    * Returns an action [0,NUM_ACTIONS) from a probabilities vector of
    * length NUM_ACTIONS, describing the pmf of the probabilities.
    */
    int get_action(const std::vector<double>& probabilities);

    /*
    * Trains the strategy for `iters` iters.
    */
    void train(int iters);

    /*
    * Takes one training step.
    */
    void take_training_step();

    /*
    * Accumulates regrets for not having taken other actions into
    * protected member `regret_sum`.
    */
    virtual void accumulate_regrets(int my_action, int other_action) = 0;

    /*
    * Returns the average strategy, which converges to the minimal
    * regret strategy.
    */
    std::vector<double> get_average_strategy();

    /*
    * Sets the opponent strategy to a `Strategy` object.
    */
    void set_opponent_strategy(Strategy& strategy);

protected:
    int NUM_ACTIONS;

    Strategy* opponent_strategy;
    std::vector<double> regret_sum;

private:
    std::random_device rd;
    std::mt19937 gen{rd()};
    std::uniform_real_distribution<> uniform{0.0, 1.0};

    std::vector<double> strategy_sum;
    std::vector<double> strategy;
};

void print_strategy(std::vector<double> strategy);

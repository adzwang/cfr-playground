#include <iostream>
#include <random>
#include <vector>

#include "regret_matcher_strategy.hpp"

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

class RPSRegretMatcher : public RegretMatcherStrategy {
public:
    static constexpr int NUM_ACTIONS = 3;

    std::vector<double> action_utility;

    RPSRegretMatcher() : RegretMatcherStrategy{NUM_ACTIONS}, action_utility(NUM_ACTIONS) {}

    void accumulate_regrets(int my_action, int other_action) override {
        // compute action utilities
        action_utility[other_action] = 0;                           // draws have 0 utility
        action_utility[(other_action + 1 + 3) % NUM_ACTIONS] = 1;   // the winner has +1 utility
        action_utility[(other_action - 1 + 3) % NUM_ACTIONS] = -1;  // the loser has -1 utility

        // accumulate action regrets
        for (int action = 0; action < NUM_ACTIONS; action++) {
            regret_sum[action] += action_utility[action] - action_utility[my_action];
        }
    }
};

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
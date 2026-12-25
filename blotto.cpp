/*
pure strategies: any 100a + 10b + c for a + b + c = 5, a b c positive

then we just write up as normal, we should use an array though of 500 size

encodings as ints

3 ways to send 5 people
3 ways to send 4 people, 1 person
3 ways to send 3 people,. 1 

s n
let's say 1 1 has one
2 1 has one
2 2 has 3
3 1 has one
3 2 has 4
3 3 has 3 ways to send 3 people
then, we can split into n-1, n

*/

#include <algorithm>
#include <cmath>
#include <iostream>
#include <ranges>
#include <string>
#include <vector>

#include "regret_matcher_strategy.hpp"

namespace {
constexpr int S = 5;
constexpr int N = 3;

int choose(int n, int r) {
    if (r == 0) return 1;
    if (r > n / 2) return choose(n, n - r);

    long res = 1;
    for (int k = 1; k <= r; ++k) {
        res *= n - k + 1;
        res /= k;
    }

    return res;
}

int compute_num_actions(int S, int N) {
    return choose(N + S - 1, N - 1);
}
}  // namespace

class BlottoRegretMatcher : public RegretMatcherStrategy {
public:
    BlottoRegretMatcher(int S, int N)
        : RegretMatcherStrategy{compute_num_actions(S, N)},
          S{S},
          N{N},
          allocations(std::move(get_allocations(S, N))) {
        // all possible allocations have the same .size()
        std::sort(allocations.begin(), allocations.end());
    }

    void accumulate_regrets(int my_action, int other_action) override {
        int my_utility = utility(my_action, other_action);

        for (int action = 0; action < NUM_ACTIONS; action++) {
            regret_sum[action] += utility(action, other_action) - my_utility;
        }
    }

    void print_allocations() {
        for (auto allocation : allocations) {
            std::string result = allocation |
                                 std::views::transform([](int x) { return std::to_string(x); }) |
                                 std::views::join_with(',') | std::ranges::to<std::string>();
            std::cout << result << ' ';
        }
        std::cout << std::endl;
    }

private:
    std::vector<std::vector<int>> get_allocations(int S, int N) {
        std::vector<std::vector<int>> allocations{};
        allocations.reserve(NUM_ACTIONS);

        std::vector<int> scratch(N);

        auto go = [&allocations, &scratch](this auto self, int S, int N) {
            if (N == 1) {
                scratch[N - 1] = S;
                allocations.push_back(scratch);

                return;
            }

            for (int i = 0; i <= S; i++) {
                scratch[N - 1] = i;
                self(S - i, N - 1);
            }
        };

        go(S, N);

        return allocations;
    }

    int utility(int action, int against) {
        int wins = 0;
        int losses = 0;

        for (int i = 0; i < N; i++) {
            int action_digit = allocations[action][i];
            int against_digit = allocations[against][i];

            if (action_digit > against_digit) {
                wins++;
            } else if (action_digit < against_digit) {
                losses++;
            }
        }

        return wins - losses;
    }

    int S;
    int N;
    std::vector<std::vector<int>> allocations;
};

class BlottoStupid : public Strategy {
public:
    BlottoStupid(int S, int N) : strategy(compute_num_actions(S, N)) {
        // 100% probability of picking S00
        strategy[strategy.size() - 1] = 1;
    }

    std::vector<double>& get_strategy() override { return strategy; }

private:
    std::vector<double> strategy;
};

int main() {
    BlottoRegretMatcher trainer1{S, N};
    BlottoRegretMatcher trainer2{S, N};

    trainer1.set_opponent_strategy(trainer2);
    trainer2.set_opponent_strategy(trainer1);

    for (int i = 0; i < 1000000; i++) {
        trainer1.take_training_step();
        trainer2.take_training_step();
    }

    trainer1.print_allocations();
    print_strategy(trainer1.get_average_strategy());
    print_strategy(trainer2.get_average_strategy());
}
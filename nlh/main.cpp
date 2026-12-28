#include "solver.hpp"

#include <charconv>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace {

int number(std::string_view s) {
    int value;
    auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), value);

    if (ec != std::errc{} || ptr != s.data() + s.size()) {
        throw std::invalid_argument("Expected integer: " + std::string(s));
    }

    return value;
}

std::vector<river::Chips> bets(std::string_view list) {
    std::vector<river::Chips> result;

    while (true) {
        auto pos = list.find(',');
        result.push_back(number(list.substr(0, pos)));

        if (pos == list.npos) {
            return result;
        }

        list.remove_prefix(pos + 1);
    }
}
}  // namespace

int main(int argc, char** argv) try {
    river::Spot spot{
        .board = "2c4d6h8sTc",
        .ranges = {"QsQh", "AsAh,JsJh"},
        .pot = 100,
        .stack = 100,
        .bets = {100},
    };

    river::IterationCount iterations = 10000;

    if (argc == 8) {
        spot = {argv[1], {argv[2], argv[3]}, number(argv[4]), number(argv[5]), bets(argv[6])};
        iterations = number(argv[7]);
    } else if (argc != 1) {
        std::cout << "Usage: bazel run //nlh:river -- BOARD OOP IP POT STACK BETS ITERATIONS\n"
                     "Example: bazel run //nlh:river -- 2c4d6h8sTc QsQh AsAh,JsJh:0.8 100 200 "
                     "50,100,200 5000\n";

        return argc == 2 && std::string_view(argv[1]) == "--help" ? 0 : 1;
    }

    auto result = river::solve(spot, iterations);

    std::cout << std::fixed << std::setprecision(6) << "Board " << spot.board << " | pot "
              << spot.pot << " | stack " << spot.stack << " | iterations " << iterations
              << "\nOOP EV " << result.oop_ev << " | IP EV " << spot.pot - result.oop_ev
              << " | exploitability " << result.exploitability << " chips\n";

    for (auto& strategy : result.strategies) {
        std::cout << '\n'
                  << strategy.history << (strategy.player == river::Player::OOP ? " OOP" : " IP")
                  << '\n';

        for (size_t hand = 0; hand < strategy.hands.size(); hand++) {
            std::cout << strategy.hands[hand];

            for (size_t action = 0; action < strategy.actions.size(); action++) {
                std::cout << "  " << strategy.actions[action] << ' '
                          << strategy.probabilities[action][hand];
            }

            std::cout << '\n';
        }
    }
} catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << '\n';

    return 1;
}

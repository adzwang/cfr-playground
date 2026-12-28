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

std::vector<std::string_view> split_list(std::string_view list) {
    std::vector<std::string_view> result;

    while (true) {
        auto pos = list.find(',');
        result.push_back(list.substr(0, pos));

        if (pos == list.npos) {
            return result;
        }

        list.remove_prefix(pos + 1);
    }
}

std::vector<double> ip_raise_sizes(std::string_view list) {
    std::vector<double> multiples;

    for (auto size : split_list(list)) {
        if (size == "jam") continue;

        if (size == "click") {
            multiples.push_back(2.0);
            continue;
        }

        if (!size.ends_with('x')) {
            throw std::invalid_argument("Expected a raise like click, +1.5x, 3x or jam");
        }

        size.remove_suffix(1);
        const bool raise_by = size.starts_with('+');

        if (raise_by) size.remove_prefix(1);

        double multiple;
        auto end = size.data() + size.size();
        auto [ptr, ec] = std::from_chars(size.data(), end, multiple);

        if (ec != std::errc{} || ptr != end) {
            throw std::invalid_argument("Invalid raise multiplier");
        }

        multiples.push_back(raise_by ? 1.0 + multiple : multiple);
    }

    return multiples;
}
}  // namespace

int main(int argc, char** argv) try {
    river::Spot spot{
        .board = "2c4d6h8sTc",
        .ranges = {"QsQh", "AsAh,JsJh"},
        .pot = 100,
        .stack = 400,
        .bets = {},
    };

    std::string_view bet_sizes = "standard";
    river::IterationCount iterations = 10000;

    if (argc == 8 || argc == 9) {
        spot.board = argv[1];
        spot.ranges = {argv[2], argv[3]};
        spot.pot = number(argv[4]);
        spot.stack = number(argv[5]);
        bet_sizes = argv[6];
        iterations = number(argv[7]);

        if (argc == 9) {
            spot.ip_raise_to = ip_raise_sizes(argv[8]);
        }
    } else if (argc != 1) {
        std::cout << "Usage: bazel run //nlh:river -- BOARD OOP IP POT STACK BETS ITERATIONS "
                     "[IP_RAISES]\n"
                     "BETS accepts a comma-separated chip list or standard for pot fractions "
                     "plus jam.\n"
                     "IP_RAISES defaults to click,2.5x,3x,4x,jam. +1.5x raises to 2.5x. "
                     "Jam is always included.\n"
                     "Example: bazel run //nlh:river -- 2c4d6h8sTc QsQh AsAh,JsJh:0.8 100 200 "
                     "50,100,200 5000\n";

        return argc == 2 && std::string_view(argv[1]) == "--help" ? 0 : 1;
    }

    if (bet_sizes == "standard") {
        spot.bets = river::standard_bets(spot.pot, spot.stack);
    } else {
        for (auto size : split_list(bet_sizes)) {
            spot.bets.push_back(number(size));
        }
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

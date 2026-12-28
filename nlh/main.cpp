#include "solver.hpp"

#include <charconv>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace {

template <typename T = int>
T number(std::string_view s) {
    T value;
    auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), value);

    if (ec != std::errc{} || ptr != s.data() + s.size()) {
        throw std::invalid_argument("Invalid number: " + std::string(s));
    }

    return value;
}

std::string read_range(std::string_view input) {
    if (!input.starts_with('@')) return std::string(input);

    std::filesystem::path path(input.substr(1));

    if (const char* directory = std::getenv("BUILD_WORKING_DIRECTORY")) {
        path = directory / path;
    }

    std::ifstream file(path);
    if (!file) throw std::invalid_argument("Cannot open range: " + path.string());

    std::string range;
    std::string line;

    while (std::getline(file, line)) {
        auto first = line.find_first_not_of(" \t\r");
        if (first == line.npos) continue;

        if (!range.empty()) range += ',';

        auto last = line.find_last_not_of(" \t\r");
        range += line.substr(first, last - first + 1);
    }

    return range;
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
    river::SolveConfig config;
    bool progress = false;
    std::vector<std::string_view> args;

    for (int i = 1; i < argc; i++) {
        std::string_view arg = argv[i];

        if (arg == "--help") {
            std::cout << "Usage: bazel run //nlh:river -- [BOARD OOP IP POT STACK BETS ITERATIONS "
                         "[IP_RAISES]] [options]\n"
                         "Ranges: all, QQ+,AKs,JsJh:0.5 or @path. Bets: standard or 25,50,100.\n"
                         "IP raises: click,2.5x,3x,4x,jam (jam always included).\n"
                         "--target=0.001 (fraction of pot) --interval=100 --progress --summary\n"
                         "--algorithm=cfr+|cfr|dcfr --delay=0 --linear\n";
            return 0;
        }

        if (arg == "--progress") {
            progress = true;
        } else if (arg == "--summary") {
            config.collect_strategies = false;
        } else if (arg == "--linear") {
            config.linear_averaging = true;
        } else if (arg.starts_with("--target=")) {
            config.target_exploitability = number<double>(arg.substr(9));
        } else if (arg.starts_with("--interval=")) {
            config.evaluation_interval = number(arg.substr(11));
        } else if (arg.starts_with("--delay=")) {
            config.averaging_delay = number(arg.substr(8));
        } else if (arg == "--algorithm=cfr") {
            config.algorithm = river::Algorithm::CFR;
        } else if (arg == "--algorithm=dcfr") {
            config.algorithm = river::Algorithm::DCFR;
        } else if (arg == "--algorithm=cfr+") {
            config.algorithm = river::Algorithm::CFRPlus;
        } else if (arg.starts_with("--")) {
            throw std::invalid_argument("Unknown option: " + std::string(arg));
        } else {
            args.push_back(arg);
        }
    }

    if (args.size() == 7 || args.size() == 8) {
        spot.board = args[0];
        spot.ranges = {read_range(args[1]), read_range(args[2])};
        spot.pot = number(args[3]);
        spot.stack = number(args[4]);
        bet_sizes = args[5];
        config.max_iterations = number(args[6]);

        if (args.size() == 8) {
            spot.ip_raise_to = ip_raise_sizes(args[7]);
        }
    } else if (!args.empty()) {
        throw std::invalid_argument("Expected seven or eight spot arguments. See --help");
    }

    if (progress) {
        config.on_progress = [&](const river::Progress& sample) {
            std::cerr << sample.iterations << " iterations | "
                      << 100 * sample.exploitability / spot.pot << "% pot | "
                      << sample.elapsed_seconds << " s\n";
        };
    }

    if (bet_sizes == "standard") {
        spot.bets = river::standard_bets(spot.pot, spot.stack);
    } else {
        for (auto size : split_list(bet_sizes)) {
            spot.bets.push_back(number(size));
        }
    }

    auto result = river::solve(spot, config);

    std::cout << std::fixed << std::setprecision(6) << "Board " << spot.board << " | pot "
              << spot.pot << " | stack " << spot.stack << " | iterations " << result.iterations
              << "\nOOP EV " << result.oop_ev << " | IP EV " << spot.pot - result.oop_ev
              << " | exploitability " << result.exploitability << " chips\n";

    if (config.target_exploitability) {
        std::cout << (result.target_reached ? "Target reached" : "Iteration limit reached") << " | "
                  << 100 * result.exploitability / spot.pot << "% pot\n";
    }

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

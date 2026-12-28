// Measure Hold'em solver throughput and time to a target exploitability across CFR variants.

#include "poker/solver.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>

namespace {

using namespace river;
using Clock = std::chrono::steady_clock;

struct Case {
    std::string_view name;
    Algorithm algorithm = Algorithm::CFRPlus;
    bool linear = false;
    IterationCount delay = 0;
    std::vector<double> seconds{};
    IterationCount iterations = 0;
    double exploitability = 0;
    bool reached = false;

    void measure(const Spot& spot, SolveConfig config) {
        config.algorithm = algorithm;
        config.linear_averaging = linear;
        config.averaging_delay = delay;

        const auto start = Clock::now();
        auto result = solve(spot, config);
        seconds.push_back(std::chrono::duration<double>(Clock::now() - start).count());

        iterations = result.iterations;
        exploitability = result.exploitability;
        reached = result.target_reached;
    }

    void report() {
        std::ranges::sort(seconds);
        const double median = seconds[seconds.size() / 2];

        std::cout << name << " | " << iterations << " iterations | " << median * 1000 << " ms | "
                  << iterations / median << " iterations/s | " << exploitability << " chips";
    }
};

void throughput(const Spot& spot, std::string_view name, IterationCount iterations) {
    Case benchmark{name};
    SolveConfig config;
    config.max_iterations = iterations;

    for (int repeat = 0; repeat < 5; repeat++) {
        benchmark.measure(spot, config);
    }

    benchmark.report();
    std::cout << '\n';
}

void convergence(const Spot& spot) {
    SolveConfig config;
    config.max_iterations = 2000;
    config.evaluation_interval = 50;
    config.target_exploitability = 0.005;
    config.collect_strategies = false;

    std::array cases{
        Case{"CFR", Algorithm::CFR},
        Case{"CFR+"},
        Case{"CFR+ linear", Algorithm::CFRPlus, true},
        Case{"CFR+ linear delay 50", Algorithm::CFRPlus, true, 50},
        Case{"DCFR", Algorithm::DCFR},
    };

    // Rotate the order so the same algorithm does not always run first.
    for (size_t repeat = 0; repeat < 3; repeat++) {
        for (size_t i = 0; i < cases.size(); i++) {
            cases[(i + repeat) % cases.size()].measure(spot, config);
        }
    }

    std::cout << "Full ranges | target 0.5% pot | interval 50 | median of 3 solves\n";

    for (auto& benchmark : cases) {
        benchmark.report();
        std::cout << (benchmark.reached ? " | reached\n" : " | capped\n");
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::cout << std::fixed << std::setprecision(4);
    const auto bets = standard_bets(100, 400);
    const Spot full{"2c4d6h8sTc", {"all", "all"}, 100, 400, bets};

    if (argc == 1) {
        throughput({"2c4d6h8sTc", {"QsQh", "AsAh,JsJh"}, 100, 400, bets}, "Polar", 1000);
        throughput(full, "Full", 50);
    } else if (argc == 2 && std::string_view(argv[1]) == "--convergence") {
        convergence(full);
    } else {
        std::cerr << "Usage: benchmark [--convergence]\n";
        return 1;
    }
}

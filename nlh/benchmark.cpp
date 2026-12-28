#include "solver.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>

namespace {

using namespace river;
using Clock = std::chrono::steady_clock;

// End-to-end timing includes the tree, training, best responses and output tables.
void benchmark(std::string_view name, const Spot& spot, IterationCount iterations) {
    std::array<double, 5> times;
    double exploitability = 0;

    for (double& elapsed : times) {
        const auto start = Clock::now();
        auto result = solve(spot, iterations);
        elapsed = std::chrono::duration<double>(Clock::now() - start).count();
        exploitability = result.exploitability;
    }

    std::ranges::sort(times);
    const double median = times[times.size() / 2];

    std::cout << name << " | " << iterations << " iterations | " << median * 1000 << " ms | "
              << iterations / median << " iterations/s | " << exploitability << " chips\n";
}

}  // namespace

int main() {
    std::cout << std::fixed << std::setprecision(4);
    const auto bets = standard_bets(100, 400);

    benchmark("Polar", {"2c4d6h8sTc", {"QsQh", "AsAh,JsJh"}, 100, 400, bets}, 1000);
    benchmark("Full", {"2c4d6h8sTc", {"all", "all"}, 100, 400, bets}, 50);
}

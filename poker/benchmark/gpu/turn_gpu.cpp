// Run the fixed CUDA turn benchmark and evaluate its learned strategy on the CPU.

#include "device.hpp"
#include "game.hpp"
#include "verify.hpp"

#include <chrono>
#include <iomanip>
#include <iostream>

namespace gpu {

using Clock = std::chrono::steady_clock;

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

std::vector<float> train(const GameTree& tree, const char* source, int iterations, int hole_cards) {
    const int width = tree.width;
    const int cells = tree.nodes.size() * width;
    const auto& initial = tree.turn.initial;
    const int hands[] = {int(initial[0].size()), int(initial[1].size())};

    Module module(source, "#define WIDTH " + std::to_string(width) + "\n#define OOP_HANDS " +
                              std::to_string(hands[0]) + "\n#define IP_HANDS " +
                              std::to_string(hands[1]) + "\n#define LEGAL_RIVERS " +
                              std::to_string(48 - 2 * hole_cards) + "\n");
    auto descend = module.kernel("descend");
    auto terminals = module.kernel("terminals");
    auto ascend = module.kernel("ascend");

    Buffer branches(tree.branches);
    Buffer leaves(tree.leaves);
    Buffer matrix_oop(tree.matrices(0));
    Buffer matrix_ip(tree.matrices(1));
    Buffer<float> oop(cells), ip(cells), values(cells), policy(cells), regrets(cells), sums(cells);

    const auto bytes =
        branches.bytes + leaves.bytes + matrix_oop.bytes + matrix_ip.bytes + 6 * sums.bytes;
    std::cout << "nodes=" << tree.nodes.size() << " levels=" << tree.levels.size()
              << " device_buffers_mib=" << bytes / 1048576.0 << '\n';

    const CUdeviceptr reach[] = {oop.address, ip.address};
    const CUdeviceptr matrices[] = {matrix_oop.address, matrix_ip.address};
    for (int p : {0, 1}) {
        std::vector<float> row(initial[p].begin(), initial[p].end());
        row.resize(width);
        check(cuMemcpyHtoD(reach[p], row.data(), width * sizeof(float)));
    }

    auto iteration = [&](int t) {
        const float prev = t - 1;
        const float factor = prev * std::sqrt(prev);
        const float discount = factor / (factor + 1);

        for (int hero : {0, 1}) {
            for (const auto& level : tree.levels) {
                launch(descend, level.count * width,
                       branches.address + level.start * sizeof(Branch), level.count,
                       regrets.address, policy.address, oop.address, ip.address);
            }

            launch(terminals, tree.leaves.size() * hands[hero], leaves.address,
                   int(tree.leaves.size()), hero, matrices[hero], reach[1 - hero], values.address);

            for (auto it = tree.levels.rbegin(); it != tree.levels.rend(); it++) {
                launch(ascend, it->count * hands[hero],
                       branches.address + it->start * sizeof(Branch), it->count, hero, reach[hero],
                       policy.address, values.address, regrets.address, sums.address, discount,
                       float(t) * t);
            }
        }
    };

    // Force lazy CUDA setup before timing and discard this pass's learned state.
    regrets.clear();
    sums.clear();
    iteration(1);
    regrets.clear();
    sums.clear();
    check(cuCtxSynchronize());

    const auto start = Clock::now();
    for (int t = 1; t <= iterations; t++)
        iteration(t);
    check(cuCtxSynchronize());
    const double seconds = elapsed(start);

    std::cout << "training_seconds=" << seconds
              << " ms_per_iteration=" << 1000 * seconds / iterations << '\n';
    return sums.download();
}

}  // namespace gpu

int main(int argc, char** argv) try {
    using namespace river;
    if (argc != 7) throw std::invalid_argument("Run via gpu/run.py");
    const auto start = gpu::Clock::now();
    const std::string game = argv[2];
    const int iterations = std::stoi(argv[4]);
    if (iterations < 1 || iterations > 1000000) throw std::invalid_argument("Bad iteration count");

    Spot spot{.board = argv[3],
              .ranges = {"AKQJ&ds", "QJT9&ds"},
              .pot = 100,
              .stack = 400,
              .game = Game::PLO4};
    if (game == "plo5") {
        spot.game = Game::PLO5;
        spot.ranges = {"AsKsQsJs9c,AhKhQhJh9c", "AsTs9s8s6d,AhTh9h8h6d,2c3c4d5d6d"};
    } else if (game == "plo6") {
        spot.game = Game::PLO6;
        spot.ranges = {"AsKsQsJs9c5d,AhKhQhJh9c5d", "AsTs9s8s6d4c,AhTh9h8h6d4c,2c3c4d5d6d7c"};
    } else if (game != "plo4") {
        throw std::invalid_argument("Expected plo4, plo5 or plo6");
    }

    if (spot.street() != Street::Turn) throw std::invalid_argument("Expected a turn board");
    gpu::Context context;
    gpu::GameTree tree(spot);
    std::cout << std::fixed << std::setprecision(7);
    auto sums = gpu::train(tree, argv[1], iterations, plo::hole_count(spot.game));
    for (float value : sums) {
        if (!std::isfinite(value) || value < 0) throw std::runtime_error("Invalid strategy sum");
    }

    const auto eval = gpu::Clock::now();
    gpu::Replay replay{tree, sums, {}};
    const double oop = 0.5 * spot.pot + replay.evaluate(0, false);
    const double ip = 0.5 * spot.pot + replay.evaluate(1, false);
    const double gap = 0.5 * (replay.evaluate(0, true) + replay.evaluate(1, true));
    if (!std::isfinite(oop) || !std::isfinite(ip) || !std::isfinite(gap) || gap < -1e-7 ||
        std::abs(oop + ip - spot.pot) > 1e-7)
        throw std::runtime_error("CPU evaluation failed");
    std::cout << "oop_ev=" << oop << " ip_ev=" << ip << " exploitability=" << gap
              << " eval_seconds=" << gpu::elapsed(eval) << " total_seconds=" << gpu::elapsed(start)
              << '\n';

    const int threads = std::stoi(argv[5]);
    const bool verify = std::stoi(argv[6]);
    if (verify) {
        gpu::Reference(tree).verify(iterations, sums);
        std::cout << "CPU reference matched all " << sums.size() << " strategy sum entries\n";
    }
    if (threads) {
        SolveConfig config;
        config.max_iterations = iterations;
        config.algorithm = Algorithm::DCFR;
        config.averaging_exponent = 2;  // Match this standalone experiment's quadratic weights.
        config.collect_strategies = false;
        config.threads = std::max(1, threads);
        config.suit_isomorphism = true;
        config.fp32 = true;
        const auto cpu_start = gpu::Clock::now();
        const auto result = solve(spot, config);
        std::cout << "cpu_threads=" << result.stats.threads
                  << " cpu_total_seconds=" << gpu::elapsed(cpu_start)
                  << " cpu_oop_ev=" << result.oop_ev
                  << " cpu_exploitability=" << result.exploitability << '\n';
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}

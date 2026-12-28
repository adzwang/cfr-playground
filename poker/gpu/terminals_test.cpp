// Compare CUDA fold and showdown vectors and multi-street training with the CPU Omaha solver.

#include "terminals.hpp"

#include <gtest/gtest.h>
#include <cmath>
#include <numeric>

namespace {
using namespace river;

std::generator<plo::Terminal> leaves(const std::vector<plo::Terminal>& cases) {
    for (const auto& leaf : cases)
        co_yield leaf;
}

TEST(Gpu, BlockerQueriesMatchDoubleSweeps) {
    SolveStats stats;
    // Keep the board objects alive for the entire lifetime of the GPU plan cache.
    std::vector<plo::Deals> boards;
    for (const auto& spot :
         {Spot{"AcKd8c7h2c", {"rundown&ss", "AA&ds"}, 100, 400, {100}, {}, Game::PLO4},
          Spot{"AcKc8c7c2c", {"AKQJ9&ds", "QJT98&ds"}, 100, 400, {100}, {}, Game::PLO5},
          Spot{"AcKc8c7c2c", {"AKQJ95&ts", "QJT986&ts"}, 100, 400, {100}, {}, Game::PLO6},
          Spot{"AcKd8c7h2c", {"QsJhTh9h", "QdJsTs9s"}, 100, 400, {100}, {}, Game::PLO4}}) {
        boards.emplace_back(spot, SolveConfig{.suit_isomorphism = true});
    }

    plo::TerminalBatch batch(stats);
    for (auto hero : {Player::OOP, Player::IP}) {
        const int p = std::to_underlying(hero);
        std::vector<std::vector<float>> reaches;
        std::vector<plo::Terminal> cases;
        for (const auto& board : boards) {
            for (int row = 0; row < 3; row++) {
                auto& reach = reaches.emplace_back(board.initial[1 - p].size());
                for (size_t i = 0; i < reach.size(); i++) {
                    if (row == 0) reach[i] = ((i * 17 + 3) % 37) / 37.0f;
                    if (row == 1 && i == reach.size() / 2) reach[i] = 0.125f;
                }
                cases.push_back({&board, reach, -50, false});
                cases.push_back({&board, reach, 150, true});
            }
        }

        batch.begin(hero, leaves(cases));
        for (const auto& leaf : cases) {
            const auto& board = *leaf.board;
            std::vector<double> reach(leaf.reach.begin(), leaf.reach.end());
            std::vector<double> expected(board.initial[p].size());
            std::vector<float> actual(expected.size());
            plo::Deals::Scratch scratch;
            if (leaf.showdown)
                board.showdown(hero, reach, leaf.payoff, expected, scratch);
            else
                board.fold(hero, reach, leaf.payoff, expected, scratch);
            batch.consume(leaf, actual);
            const double tolerance =
                0.000002 * std::abs(leaf.payoff) * std::accumulate(reach.begin(), reach.end(), 0.0);
            for (size_t i = 0; i < expected.size(); i++)
                ASSERT_NEAR(actual[i], expected[i], tolerance);
        }
        batch.end();
    }
    EXPECT_EQ(stats.gpu_batches, 2u);
    EXPECT_EQ(stats.gpu_showdowns, 24u);
    EXPECT_EQ(stats.gpu_folds, 24u);
}

TEST(Gpu, FlopTurnAndSampledTurnUseTheSameRunoutsAsCpu) {
    for (std::string board : {"AcKc8c", "AcKc8c7c", "AcKd8c7h"}) {
        const Spot spot{board, {"AKQJ&ds", "QJT9&ds"}, 100, 100, {100}, {}, Game::PLO4};
        SolveConfig config{.max_iterations = 3,
                           .algorithm = Algorithm::DCFR,
                           .collect_strategies = false,
                           .suit_isomorphism = true,
                           .sample_rivers = board == "AcKd8c7h",
                           .fp32 = true};

        const auto cpu = solve(spot, config);
        config.gpu_terminals = true;
        const auto gpu = solve(spot, config);
        EXPECT_NEAR(cpu.oop_ev, gpu.oop_ev, 0.001);
        EXPECT_NEAR(cpu.exploitability, gpu.exploitability, 0.001);
        EXPECT_GT(gpu.stats.gpu_folds, 0u);
        EXPECT_GT(gpu.stats.gpu_showdowns, 0u);
        if (board.size() == 6) {
            EXPECT_GT(gpu.stats.gpu_batches, 6u);
        }
    }
}

TEST(Gpu, TraversalMatchesExportedPoliciesAndCheckpoints) {
    const std::array cases = {
        Spot{"AcKc8c", {"AKQJ&ds", "QJT9&ds"}, 100, 100, {100}, {}, Game::PLO4},
        Spot{"AcKc8c7c", {"AKQJ9&ds", "QJT98&ds"}, 100, 250, {50, 100}, {2}, Game::PLO5},
        Spot{"AcKd8c7h2c",
             {"AsKsQhJh9d5d:0.7,AdKhQsJd9s5h", "QdJsTc9h8s6d,QhJcTs9s8h6h"},
             100,
             400,
             {25, 75, 100},
             {2, 3},
             Game::PLO6},
    };

    for (const auto& spot : cases) {
        SCOPED_TRACE(spot.board);
        SolveConfig config;
        config.max_iterations = 7;
        config.evaluation_interval = 3;
        config.averaging_delay = 1;
        config.algorithm = spot.game == Game::PLO4   ? Algorithm::DCFR
                           : spot.game == Game::PLO5 ? Algorithm::CFRPlus
                                                     : Algorithm::CFR;
        config.linear_averaging = config.algorithm == Algorithm::CFR;
        config.suit_isomorphism = true;
        config.fp32 = true;
        config.gpu_terminals = true;
        std::vector<double> gaps;
        config.on_progress = [&](const Progress& progress) {
            gaps.push_back(progress.exploitability);
        };
        const auto reference = solve(spot, config);
        const auto expected = gaps;
        ASSERT_EQ(expected.size(), 3u);

        gaps.clear();
        config.gpu_terminals = false;
        config.gpu_traversal = true;
        config.threads = 4;
        const auto device = solve(spot, config);
        EXPECT_EQ(gaps, expected);
        EXPECT_EQ(reference.stats.gpu_folds, device.stats.gpu_folds);
        EXPECT_EQ(reference.stats.gpu_showdowns, device.stats.gpu_showdowns);
        EXPECT_GT(device.stats.gpu_bytes, device.stats.training_bytes);
        EXPECT_EQ(reference.oop_ev, device.oop_ev);
        EXPECT_EQ(reference.exploitability, device.exploitability);
        ASSERT_EQ(reference.strategies.size(), device.strategies.size());
        ASSERT_FALSE(reference.strategies.empty());
        for (size_t i = 0; i < reference.strategies.size(); i++) {
            const auto& policy = reference.strategies[i];
            ASSERT_EQ(device.strategies[i].probabilities, policy.probabilities) << policy.history;
        }
    }
}

TEST(Gpu, TraversalRejectsIncompatibleSettings) {
    const Spot spot{"AcKc8c7c", {"AKQJ&ds", "QJT9&ds"}, 100, 100, {100}, {}, Game::PLO4};
    SolveConfig config;
    config.gpu_traversal = true;
    EXPECT_THROW(solve(spot, config), std::invalid_argument);
    config.fp32 = true;
    config.sample_rivers = true;
    EXPECT_THROW(solve(spot, config), std::invalid_argument);
    config.sample_rivers = false;
    config.gpu_terminals = true;
    EXPECT_THROW(solve(spot, config), std::invalid_argument);
}
}  // namespace

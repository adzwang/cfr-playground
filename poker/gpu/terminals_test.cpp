// Compare CUDA fold and showdown vectors and multi-street training with the CPU Omaha solver.

#include "terminals.hpp"
#include "bitsets.hpp"
#include "kernels.hpp"

#include <gtest/gtest.h>
#include <algorithm>
#include <cmath>
#include <future>
#include <numeric>

namespace {
using namespace river;

CUcontext current_context() {
    CUcontext context = nullptr;
    EXPECT_EQ(cuCtxGetCurrent(&context), CUDA_SUCCESS);
    return context;
}

TEST(Gpu, SolverKernelsReuseTheWorkerContextAndRestoreTheCaller) {
    ASSERT_EQ(cuInit(0), CUDA_SUCCESS);
    const auto caller = current_context();
    CUcontext first;
    CUfunction scan;
    {
        plo::SolverKernels kernels;
        first = current_context();
        ASSERT_NE(first, nullptr);
        scan = kernels.kernel("scan");
        // Another worker owns an independent context. Its first use and
        // teardown must not interfere with the active solve on this thread.
        auto worker = std::async(std::launch::async, [first] {
            const auto previous = current_context();
            {
                plo::SolverKernels second;
                EXPECT_NE(current_context(), first);
                EXPECT_NE(second.kernel("evaluate"), nullptr);
            }
            EXPECT_EQ(current_context(), previous);
        });
        worker.get();
        EXPECT_EQ(current_context(), first);
    }
    EXPECT_EQ(current_context(), caller);
    {
        plo::SolverKernels kernels;
        EXPECT_EQ(current_context(), first);
        EXPECT_EQ(kernels.kernel("scan"), scan);
    }
    EXPECT_EQ(current_context(), caller);
}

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
          // Both players need more than 32,767 prefix slots here. Exercise
          // the wide path between compact jobs within the same CUDA launch.
          Spot{"AcKd8c7h2c", {"rundown&ss", "rundown&ts"}, 100, 400, {100}, {}, Game::PLO6},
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
    const auto pairs = 2 * boards.size() * 3;  // Two seats and three reach vectors per board.
    EXPECT_EQ(stats.gpu_scans, pairs);
    EXPECT_EQ(stats.gpu_pairs, pairs);
    EXPECT_EQ(stats.gpu_showdowns, pairs);
    EXPECT_EQ(stats.gpu_folds, pairs);
}

TEST(Gpu, StreamedScansRespectChangedWeightsBoardsAndBatchBoundaries) {
    const Spot spot{"AcKd8c7h2c", {"QsJhTh9h", "QdJsTs9s"}, 100, 400, {100}, {}, Game::PLO4};
    const plo::Deals first(spot);
    const plo::Deals second(spot);
    SolveStats stats;
    plo::TerminalBatch batch(stats);

    // Reuse the producer's backing array even when its contents change.
    // Three identical rows start at index 2, then the board changes.
    auto produce = [&]() -> std::generator<plo::Terminal> {
        std::array<float, 1> reach{};
        for (int i = 0; i < 513; i++) {
            reach[0] = std::min(i, 2) * 0.25f;
            co_yield plo::Terminal{i < 5 ? &first : &second, reach, float(i + 1), false};
        }
    };

    batch.begin(Player::OOP, produce());
    for (int i = 0; i < 513; i++) {
        std::array<float, 1> result;
        batch.consume({i < 5 ? &first : &second, {}, float(i + 1), false}, result);
        EXPECT_EQ(result[0], std::min(i, 2) * 0.25f * (i + 1));
    }
    batch.end();
    EXPECT_EQ(stats.gpu_folds, 513u);
    EXPECT_EQ(stats.gpu_batches, 2u);
    EXPECT_EQ(stats.gpu_scans, 5u);  // Three weights, a board change and a new batch.
    EXPECT_EQ(stats.gpu_pairs, 0u);
}

TEST(Gpu, SharedReachPreservesEveryPayoffAndOutputOrder) {
    const Spot spot{"2c2d6h8sTc", {"AsAh3h4h", "JsJh3s4s"}, 100, 400, {100}, {}, Game::PLO4};
    const plo::Deals board(spot);
    SolveStats stats;
    plo::TerminalBatch batch(stats);
    // Aces win outright. The first fold can supply a second output
    // exactly once. The remaining jobs must keep their own payoffs.
    const std::array reach{0.5f};
    const std::array changed{0.25f};
    const std::vector<plo::Terminal> cases{
        {&board, reach, -50, false}, {&board, reach, 75, false},   {&board, reach, 100, true},
        {&board, reach, 150, true},  {&board, reach, -200, false}, {&board, changed, 250, true},
    };
    batch.begin(Player::OOP, leaves(cases));
    for (const auto& leaf : cases) {
        std::array<float, 1> result;
        batch.consume(leaf, result);
        EXPECT_EQ(result[0], leaf.payoff * leaf.reach[0]);
    }
    batch.end();
    EXPECT_EQ(stats.gpu_scans, 2u);
    EXPECT_EQ(stats.gpu_pairs, 1u);
    EXPECT_EQ(stats.gpu_folds, 3u);
    EXPECT_EQ(stats.gpu_showdowns, 3u);
}

TEST(Gpu, TraversalSharesOnlyTheRespondersFoldAndCallScan) {
    // Check/check and two possible bets with fold/call replies give five
    // leaves per pass. Only one bet has hero as the responding player.
    const Spot spot{"AcKd8c7h2c", {"AKQJ&ds", "QJT9&ds"}, 100, 100, {100}, {}, Game::PLO4};
    SolveConfig config{.max_iterations = 3, .fp32 = true, .gpu_traversal = true};
    const auto result = solve(spot, config);
    EXPECT_EQ(result.stats.gpu_folds, 12u);
    EXPECT_EQ(result.stats.gpu_showdowns, 18u);
    EXPECT_EQ(result.stats.gpu_scans, 24u);
    EXPECT_EQ(result.stats.gpu_pairs, 6u);
    EXPECT_EQ(result.stats.gpu_batches, 6u);
}

TEST(Gpu, BitsetsMatchPhysicalDealsAcrossTilesAndPartialWords) {
    // The same classes on both sides produce both blocked combos and
    // legal ties. One extra hand makes the final group of four partial.
    const std::string range = "AKQJ95&ts,AKQT95&ts,AKJT95&ts";
    const Spot spot{"AcKd8c7h2c", {range, range + ",AsKcQsJhTs4h"}, 100, 400, {100}, {},
                    Game::PLO6};
    const plo::Deals board(spot);
    ASSERT_GT(board.hands[0].size(), 512u);
    ASSERT_NE(board.hands[1].size() % 4, 0u);

    plo::BitsetPlan plan;
    for (int hero : {0, 1}) {
        const int n = board.hands[hero].size();
        plan.append(board, hero, 0, 0, false, -50);
        plan.append(board, hero, 0, n, true, 150);
        // Different reaches must keep separate jobs.
        plan.append(board, hero, 0, 2 * n, false, 50);
        plan.append(board, hero, 1, 3 * n, true, 100);
    }

    plo::SolverKernels kernels;
    plo::BitsetTerminals terminals(kernels, plan);
    for (int hero : {0, 1}) {
        const auto& own = board.hands[hero];
        const auto& other = board.hands[1 - hero];
        const size_t n = own.size();
        auto check = [&](const std::vector<float>& weights) {
            SolveStats stats;
            gpu::Buffer<float> reach(weights), values(4 * n);
            terminals.run(hero, reach.address, values.address, stats);
            const auto result = values.download();
            EXPECT_EQ(stats.gpu_pairs, 1u);
            EXPECT_EQ(stats.gpu_bitsets, 3u);
            EXPECT_EQ(stats.gpu_scans, 0u);

            size_t ties = 0;
            for (size_t i = 0; i < n; i++) {
                double mass = 0, profit = 0, shifted = 0;
                for (size_t j = 0; j < other.size(); j++) {
                    if (own[i].mask() & other[j].mask()) continue;
                    const int sign = (own[i].rank > other[j].rank) - (own[i].rank < other[j].rank);
                    ties += sign == 0;
                    mass += weights[j];
                    profit += weights[j] * sign;
                    shifted += weights[j + 1] * sign;
                }
                ASSERT_EQ(result[i], -50 * mass) << i;
                ASSERT_EQ(result[n + i], 150 * profit) << i;
                ASSERT_EQ(result[2 * n + i], 50 * mass) << i;
                ASSERT_EQ(result[3 * n + i], 100 * shifted) << i;
            }
            EXPECT_GT(ties, 0u);
        };

        // Binary fractions keep every weighted sum exact in FP32.
        std::vector<float> weights(other.size() + 1);
        for (size_t j = 0; j < weights.size(); j++)
            weights[j] = (j * 7 % 17) / 16.0f;
        check(weights);

        // Exercise empty tiles and a single live hand in the partial word.
        std::ranges::fill(weights, 0.f);
        check(weights);
        weights[other.size() - 1] = 0x1p-32f;
        check(weights);

        // Straddle word, warp and tile boundaries with empty words in between.
        weights[other.size() - 1] = 0.25f;
        for (int j : {31, 32, 127, 128, 511, 512})
            weights[j] = 0.5f;
        check(weights);

        // The last tile must ignore any shared sums left by the first.
        std::fill_n(weights.begin(), 512, 1.f);
        std::fill(weights.begin() + 512, weights.end(), 0.f);
        check(weights);
    }
}

TEST(Gpu, SelectsPlo6BitsetsByOverlapForEachTurnSolve) {
    Spot spot{"AcKd8c7h", {"AKQJ95&ts", "AKQJ95&ts"}, 100, 100, {100}, {}, Game::PLO6};
    SolveConfig config{
        .max_iterations = 3, .collect_strategies = false, .fp32 = true, .gpu_traversal = true};
    const auto shared = solve(spot, config);
    EXPECT_GT(shared.stats.gpu_bitsets, 0u);
    EXPECT_EQ(shared.stats.gpu_scans, 0u);
    EXPECT_GT(shared.stats.gpu_pairs, 0u);
    EXPECT_EQ(shared.stats.gpu_bitsets + shared.stats.gpu_pairs,
              shared.stats.gpu_folds + shared.stats.gpu_showdowns);

    // The first averaged policy uses binary fractions here, so its EV
    // and gap can be checked exactly against the streamed prefix path.
    auto first = config;
    first.max_iterations = 1;
    const auto bitsets = solve(spot, first);
    first.gpu_traversal = false;
    first.gpu_terminals = true;
    const auto prefix = solve(spot, first);
    EXPECT_EQ(bitsets.oop_ev, prefix.oop_ev);
    EXPECT_EQ(bitsets.exploitability, prefix.exploitability);

    spot.ranges[1] = "T87643&ts";
    const auto apart = solve(spot, config);
    EXPECT_EQ(apart.stats.hands, shared.stats.hands);
    EXPECT_EQ(apart.stats.gpu_bitsets, 0u);
    EXPECT_GT(apart.stats.gpu_scans, 0u);

    // The bitset evaluator indexes physical hands, whereas each grouped
    // reach column here represents several equivalent hands.
    spot.board = "AcKc8c7c";
    spot.ranges[1] = spot.ranges[0];
    config.suit_isomorphism = true;
    const auto grouped = solve(spot, config);
    ASSERT_LT(grouped.stats.policy_rows[0], grouped.stats.hands[0]);
    EXPECT_EQ(grouped.stats.gpu_bitsets, 0u);
    EXPECT_GT(grouped.stats.gpu_scans, 0u);
}

TEST(Gpu, UnequalQueryCountsAcrossWarpBoundaries) {
    // One opponent hand is also in hero's range. That hero row uses
    // all 64 subset lookups. Neighbours can have far fewer shared cards.
    const Spot spot{"2c2d6h8sTc", {"AKQJ97&ts", "AsKsQsJs9s5s,4c4d4h3c3d3h"}, 100, 400, {100}, {},
                    Game::PLO6};
    const auto opponent = plo::parse_range(spot.game, spot.board, spot.ranges[1]);
    const auto hands = plo::parse_range(spot.game, spot.board, spot.ranges[0]);
    ASSERT_GE(hands.size(), 64u);
    const auto shared = plo::parse_range(spot.game, spot.board, "AsKsQsJs9s5s").front();
    std::vector<plo::Deals> boards;
    for (size_t count : {31, 32, 33, 65}) {
        plo::Range hero(hands.begin(), hands.begin() + count - 1);
        hero.push_back(shared);
        std::ranges::sort(hero, {}, &plo::Hand::rank);
        boards.emplace_back(spot, SolveConfig{}, std::array{hero, opponent});
        ASSERT_EQ(boards.back().initial[0].size(), count);
    }

    SolveStats stats;
    plo::TerminalBatch batch(stats);
    const std::array reach{0.25f, 0.5f};
    std::vector<plo::Terminal> cases;
    for (const auto& board : boards) {
        cases.push_back({&board, reach, -50, false});
        cases.push_back({&board, reach, 150, true});
    }

    batch.begin(Player::OOP, leaves(cases));
    for (const auto& leaf : cases) {
        const auto& hero = leaf.board->hands[0];
        std::vector<float> actual(hero.size());
        batch.consume(leaf, actual);
        for (size_t i = 0; i < hero.size(); i++) {
            float expected = 0;
            for (size_t j = 0; j < opponent.size(); j++) {
                if (hero[i].mask() & opponent[j].mask()) continue;
                const int result =
                    (hero[i].rank > opponent[j].rank) - (hero[i].rank < opponent[j].rank);
                expected += reach[j] * leaf.payoff * (leaf.showdown ? result : 1);
            }
            EXPECT_EQ(actual[i], expected) << hero.size() << " hands, index " << i;
        }
    }
    batch.end();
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
        // The same river follows several turn histories with different
        // reaches. IP first acts after a check or either opening size.
        // Called turn jams bypass those decisions and go to showdown.
        Spot{"AcKd8c7h",
             {"AsKsQhJh9d5d:0.7,AdKhQsJd9s5h,AhKcQcJhTs9c:0.2", "QdJsTc9h8s6d,QhJcTs9c8h6h:0.4"},
             100,
             400,
             {50, 100},
             {3},
             Game::PLO6,
             {50, 100}},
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
        EXPECT_EQ(device.stats.gpu_bitsets, 0u);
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

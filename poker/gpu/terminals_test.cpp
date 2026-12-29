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
          // the packed path between compact jobs within the same CUDA launch.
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

TEST(Gpu, EmptyReachClearsBothOutputsAndTinyReachReactivatesTheRow) {
    plo::SolverKernels kernels;
    plo::Job job{};
    job.opponents = 33;
    job.hands = 3;
    job.live = 1;
    job.payoff = 100;
    job.fold_values = 3;
    job.fold_payoff = -50;
    gpu::Buffer jobs(std::vector{job});
    gpu::Buffer reach(std::vector<float>(33, 0));
    gpu::Buffer values(std::vector<float>(6, 42));
    auto mark = [&] {
        gpu::launch(kernels.kernel("mark_live_rows"), 32, jobs.address, 1, reach.address);
        return jobs.download().front().live;
    };
    ASSERT_EQ(mark(), 0);
    // Empty rows must not dereference any scan or query buffers.
    gpu::launch(kernels.kernel("evaluate"), 3, jobs.address, CUdeviceptr{}, values.address);
    EXPECT_EQ(values.download(), std::vector<float>(6, 0));

    const float tiny = 0x1p-80f;
    gpu::check(cuMemcpyHtoD(reach.address + 32 * sizeof(float), &tiny, sizeof(tiny)));
    EXPECT_EQ(mark(), 1);
    reach.clear();
    EXPECT_EQ(mark(), 0);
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

void check_mask_values(const plo::Deals& board, plo::BitsetPlan::Kind kind, bool grouped) {
    plo::BitsetPlan plan(kind);
    for (int hero : {0, 1}) {
        const int n = board.hands[hero].size();
        plan.append(board, hero, 0, 0, false, -50);
        plan.append(board, hero, 0, n, true, 150);
        // Different reaches must keep separate jobs.
        plan.append(board, hero, 0, 2 * n, false, 50);
        plan.append(board, hero, 1, 3 * n, true, 100);
    }
    ASSERT_EQ(plan.prefer_rank_groups(), grouped);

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
            EXPECT_EQ(stats.gpu_direct_masks, kind == plo::BitsetPlan::Kind::Direct);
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

        if (kind == plo::BitsetPlan::Kind::Direct) continue;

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

void check_bitset_deals(const Spot& spot, bool grouped) {
    const plo::Deals board(spot);
    ASSERT_GT(board.hands[0].size(), 512u);
    ASSERT_NE(board.hands[1].size() % 4, 0u);
    check_mask_values(board, plo::BitsetPlan::Kind::Cards, grouped);
}

TEST(Gpu, DirectMasksMatchPhysicalDealsAndUseTheLastBit) {
    const Spot spot{"2c2d6h8sTc", {}, 100, 100, {100}, {}, Game::PLO4};
    plo::Range hands;
    // Mix straights and high cards with both ties and blockers.
    for (auto ranks : {"AKQJ", "AK97"}) {
        const auto all = plo::parse_range(spot.game, spot.board, ranks);
        ASSERT_EQ(all.size(), 256u);
        for (int i = 0; i < 16; ++i)
            hands.push_back(all[i * 17]);
    }
    std::ranges::sort(hands, {}, &plo::Hand::rank);

    const plo::Deals board(spot, {}, {hands, hands});
    ASSERT_EQ(board.initial[0].size(), 32u);
    ASSERT_EQ(board.initial[1].size(), 32u);
    ASSERT_EQ(plo::BitsetPlan::select(board, nullptr, true), plo::BitsetPlan::Kind::Direct);
    check_mask_values(board, plo::BitsetPlan::Kind::Direct, false);

    auto wider = hands;
    wider.push_back(plo::parse_range(spot.game, spot.board, "AsKhQd9s").front());
    std::ranges::sort(wider, {}, &plo::Hand::rank);
    const plo::Deals wide(spot, {}, {hands, wider});
    ASSERT_EQ(wide.initial[1].size(), 33u);
    EXPECT_FALSE(plo::BitsetPlan::select(wide, nullptr, true));
}

TEST(Gpu, SmallOmahaRangesUseDirectMasksUnlessGrouped) {
    for (const auto& spot :
         {Spot{"AcKc8c7c2c", {"AsKsQhJh,AhKhQsJs", "QdJdTd9d"}, 100, 100, {100}, {}, Game::PLO4},
          Spot{
              "AcKd8c7h", {"AsKhQdJdTs,QsQh4d5s9h", "AhKsTc9c6c"}, 100, 100, {100}, {}, Game::PLO5},
          Spot{"Qc7s8c",
               {"AsKsAd5d4cKc,AcKdJhTs4s3s", "QdJsTc9h8s6d,QhJcTs9c8h6h"},
               100,
               100,
               {100},
               {},
               Game::PLO6}}) {
        SCOPED_TRACE(spot.board);
        SolveConfig config{.max_iterations = 1, .fp32 = true};
        const auto cpu = solve(spot, config);
        config.gpu_traversal = true;
        const auto gpu = solve(spot, config);
        ASSERT_TRUE(gpu.stats.gpu_direct_masks);
        EXPECT_EQ(gpu.stats.gpu_scans, 0u);
        EXPECT_EQ(gpu.stats.gpu_bitsets + gpu.stats.gpu_pairs,
                  gpu.stats.gpu_folds + gpu.stats.gpu_showdowns);
        EXPECT_NEAR(cpu.oop_ev, gpu.oop_ev, 1e-5);
        EXPECT_NEAR(cpu.exploitability, gpu.exploitability, 1e-5);

        if (spot.game == Game::PLO4) {
            config.suit_isomorphism = true;
            const auto grouped = solve(spot, config);
            ASSERT_LT(grouped.stats.policy_rows[0], grouped.stats.hands[0]);
            EXPECT_FALSE(grouped.stats.gpu_direct_masks);
            EXPECT_GT(grouped.stats.gpu_scans, 0u);
        }
    }
}

TEST(Gpu, AllInKernelUsesTheCurrentReachAndTheCorrectSeat) {
    plo::SolverKernels kernels;
    // Two calls on one board with different reaches. OOP has two hands,
    // IP has three. Zero counts include both ties and blocked deals.
    const gpu::Buffer<short> counts(std::vector<short>{
        12,
        -8,
        0,
        4,
        -6,
        0,  // OOP counts, one pair of hands per IP column
        -12,
        0,
        6,
        8,
        -4,
        0,  // IP counts, negated and transposed
    });
    const gpu::Buffer<float> reach(std::vector<float>{
        0.5f,
        1,
        0.25f,
        0,
        0.5f,
        0,
        0.25f,
        1,
        0.5f,
        0,
    });
    const gpu::Buffer<plo::AllInJob> jobs(std::vector<plo::AllInJob>{
        {{2, 3}, {0, 2}, {0, 2}, 0, 2.5f},
        {{2, 3}, {5, 7}, {5, 7}, 0, 2.5f},
    });
    gpu::Buffer<float> values(10);
    for (int hero : {0, 1}) {
        gpu::launch_packed<plo::row_block_size, plo::decision_lanes>(
            kernels.kernel("evaluate_all_in"), 2, jobs.address, hero, counts.address, reach.address,
            values.address);
    }
    EXPECT_EQ(values.download(), (std::vector<float>{0, -5, 5, -10, 7.5f, 30, -15, 5, -2.5f, 0}));
}

TEST(Gpu, AllInsReplaceOnlyForcedRunoutsInTrainingAndScreening) {
    for (const auto& spot :
         {Spot{"Qc7s8c",
               {"AsKsAd5d4cKc:0.2,AcKdJhTs4s3s", "QdJsTc9h8s6d,QhJcTs9c8h6h:0.4,AcKdQsQh4d3c"},
               100,
               100,
               {100},
               {},
               Game::PLO6},
          // More than one group of 16 hero hands, with several raise histories.
          Spot{"AcKd8c7h", {"AKQJ&ds", "QJT9&ds"}, 100, 400, {50, 100}, {3}, Game::PLO4}}) {
        SCOPED_TRACE(spot.board);
        SolveConfig config{.max_iterations = 700,
                           .target_exploitability = 0.001,
                           .evaluation_interval = 25,
                           .collect_strategies = false,
                           .fp32 = true,
                           .gpu_traversal = true};
        const auto cached = solve(spot, config);
        config.all_in_cache = false;
        const auto full = solve(spot, config);
        EXPECT_GT(cached.stats.gpu_checks, 0u);
        EXPECT_GT(cached.stats.gpu_all_ins, 0u);
        EXPECT_EQ(full.stats.gpu_all_ins, 0u);
        // Rounding near a zero regret can change the number of iterations.
        // Compare work per pass and independently verified final strategies.
        auto passes = [](const Result& result) {
            return 2 * (result.iterations + result.stats.gpu_checks);
        };
        EXPECT_LT(cached.stats.gpu_showdowns / passes(cached),
                  full.stats.gpu_showdowns / passes(full));
        EXPECT_EQ(cached.stats.gpu_folds / passes(cached), full.stats.gpu_folds / passes(full));
        EXPECT_LT(cached.stats.gpu_bytes, full.stats.gpu_bytes);
        EXPECT_TRUE(cached.target_reached);
        EXPECT_TRUE(full.target_reached);
        EXPECT_NEAR(cached.oop_ev, full.oop_ev, 0.2);
    }
}

TEST(Gpu, BitsetsMatchPhysicalDealsAcrossTilesAndPartialWords) {
    // One extra hand makes the final group of four partial.
    const std::string range = "AKQJ95&ts,AKQT95&ts,AKJT95&ts";
    check_bitset_deals(
        {"AcKd8c7h2c", {range, range + ",AsKcQsJhTs4h"}, 100, 400, {100}, {}, Game::PLO6}, false);
}

TEST(Gpu, GroupedRanksMatchPhysicalDealsAcrossTilesAndPartialWords) {
    // Top two pair ties most of the time. A set and a missed draw
    // test mixed groups at both ends of the sorted opponent range.
    const std::string range = "AKQJ95&ds";
    check_bitset_deals({"AcKd8c7h2s",
                        {range + ",KsKhQsJhTs4h,3c4s5h6dTdJc", range + ",KcKhQdJhTs4h"},
                        100,
                        400,
                        {100},
                        {},
                        Game::PLO6},
                       true);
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
        // Compare the same prefix arithmetic on both paths, including packed decision rows.
        config.gpu_direct_masks = false;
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

TEST(Gpu, ScreeningOnlySkipsChecksAboveTheTargetMargin) {
    const std::array cases = {
        Spot{"AcKc8c", {"AKQJ&ds", "QJT9&ds"}, 100, 100, {100}, {}, Game::PLO4},
        Spot{"AcKc8c7c", {"AKQJ9&ds", "QJT98&ds"}, 100, 250, {50, 100}, {2}, Game::PLO5},
        Spot{"AcKd8c7h", {"AKQJ95&ts:0.7", "QJT986&ts"}, 100, 400, {100}, {}, Game::PLO6},
    };

    for (const auto& spot : cases) {
        SCOPED_TRACE(spot.board);
        SolveConfig config{.max_iterations = 3,
                           .evaluation_interval = 3,
                           .averaging_delay = 1,
                           .collect_strategies = false,
                           .suit_isomorphism = true,
                           .fp32 = true,
                           .gpu_traversal = true};
        const auto reference = solve(spot, config);
        ASSERT_GT(reference.exploitability, 0.002);
        EXPECT_EQ(reference.stats.gpu_checks, 0u);
        EXPECT_EQ(reference.stats.cpu_checks, 1u);
        if (spot.game == Game::PLO6) {
            EXPECT_GT(reference.stats.gpu_bitsets, 0u);
        }

        // The CPU accepts equality. A near miss inside the 0.001-chip
        // cushion must also be verified, then training must continue.
        config.max_iterations = 4;
        config.target_exploitability = reference.exploitability / spot.pot + 1e-12;
        const auto hit = solve(spot, config);
        EXPECT_TRUE(hit.target_reached);
        EXPECT_EQ(hit.iterations, 3);
        EXPECT_EQ(hit.stats.gpu_checks, 1u);
        EXPECT_EQ(hit.stats.cpu_checks, 1u);
        EXPECT_EQ(hit.exploitability, reference.exploitability);
        EXPECT_EQ(hit.oop_ev, reference.oop_ev);

        config.target_exploitability = (reference.exploitability - 0.0005) / spot.pot;
        const auto near = solve(spot, config);
        EXPECT_EQ(near.iterations, 4);
        EXPECT_EQ(near.stats.cpu_checks, 2u);

        config.target_exploitability = (reference.exploitability - 0.002) / spot.pot;
        const auto skipped = solve(spot, config);
        EXPECT_EQ(skipped.stats.gpu_checks, 1u);
        EXPECT_EQ(skipped.stats.cpu_checks, 1u);
        EXPECT_EQ(skipped.iterations, 4);
        EXPECT_EQ(skipped.exploitability, near.exploitability);
        EXPECT_EQ(skipped.oop_ev, near.oop_ev);
    }
}

TEST(Gpu, ScreeningRespectsCallbacksAndExplicitIntervals) {
    const Spot spot{"AcKd8c7h2c", {"AKQJ&ds", "QJT9&ds"}, 100, 100, {100}, {}, Game::PLO4};
    SolveConfig config{
        .max_iterations = 21, .target_exploitability = 0., .fp32 = true, .gpu_traversal = true};
    const auto screened = solve(spot, config);
    EXPECT_EQ(screened.stats.gpu_checks, 2u);
    EXPECT_EQ(screened.stats.cpu_checks, 1u);

    config.evaluation_interval = 7;
    config.gpu_screening = false;
    const auto exact = solve(spot, config);
    EXPECT_EQ(exact.stats.cpu_checks, 3u);
    EXPECT_EQ(exact.stats.gpu_checks, 0u);
    EXPECT_EQ(exact.exploitability, screened.exploitability);
    ASSERT_EQ(exact.strategies.size(), screened.strategies.size());
    for (size_t i = 0; i < exact.strategies.size(); i++)
        EXPECT_EQ(exact.strategies[i].probabilities, screened.strategies[i].probabilities);

    config.gpu_screening = true;
    std::vector<int> checkpoints;
    config.on_progress = [&](const Progress& p) { checkpoints.push_back(p.iterations); };
    const auto progress = solve(spot, config);
    EXPECT_EQ(progress.stats.gpu_checks, 0u);
    EXPECT_EQ(checkpoints, (std::vector<int>{7, 14, 21}));
}

TEST(Gpu, SweepResetsTrainingAndRestoresEachOriginalSuitMapping) {
    SolveConfig first{.max_iterations = 8,
                      .target_exploitability = 0.0001,
                      .evaluation_interval = 2,
                      .averaging_exponent = 2,
                      .threads = 2,
                      .suit_isomorphism = true,
                      .fp32 = true,
                      .gpu_traversal = true};
    std::array runs{first, first, first, first};
    runs[1].algorithm = Algorithm::CFRPlus;
    runs[1].max_iterations = 3;
    runs[1].averaging_delay = 1;
    runs[2].averaging_exponent = 6;
    runs[2].on_progress = [](const Progress&) {};

    for (const auto& spot :
         {Spot{"AsKs8s7s2s", {"AKQJ&ds", "QJT9&ds"}, 100, 300, {100}, {2}, Game::PLO4},
          Spot{"AcKd8c7h", {"AKQJ&ds", "QJT9&ds"}, 100, 300, {100}, {2}, Game::PLO4}}) {
        const auto results = solve_gpu_sweep(spot, runs);
        ASSERT_EQ(results.size(), runs.size());
        for (size_t i = 0; i < runs.size(); i++) {
            SCOPED_TRACE(i);
            const auto fresh = solve(spot, runs[i]);
            const auto& result = results[i];
            EXPECT_EQ(result.stats.gpu_plan_reused, i != 0);
            EXPECT_FALSE(result.stats.reused);
            EXPECT_EQ(result.stats.gpu_checks, fresh.stats.gpu_checks);
            EXPECT_EQ(result.stats.cpu_checks, fresh.stats.cpu_checks);
            EXPECT_EQ(result.stats.gpu_scans, fresh.stats.gpu_scans);
            EXPECT_EQ(result.iterations, fresh.iterations);
            EXPECT_EQ(result.target_reached, fresh.target_reached);
            EXPECT_EQ(result.oop_ev, fresh.oop_ev);
            EXPECT_EQ(result.exploitability, fresh.exploitability);
            ASSERT_EQ(result.strategies.size(), fresh.strategies.size());
            for (size_t j = 0; j < result.strategies.size(); j++) {
                EXPECT_EQ(result.strategies[j].hands, fresh.strategies[j].hands);
                EXPECT_EQ(result.strategies[j].probabilities, fresh.strategies[j].probabilities);
            }
        }
    }
}

TEST(Gpu, SweepResetsBitsetTrainingAndRejectsLayoutChangesBeforeTraining) {
    const Spot spot{"AcKd8c7h", {"AKQJ95&ds", "AKQJ95&ds"}, 100, 100, {100}, {}, Game::PLO6};
    SolveConfig config{
        .max_iterations = 2, .collect_strategies = false, .fp32 = true, .gpu_traversal = true};
    std::array runs{config, config};
    const auto results = solve_gpu_sweep(spot, runs);
    ASSERT_EQ(results.size(), 2u);
    EXPECT_TRUE(results[1].stats.gpu_rank_groups);
    EXPECT_EQ(results[0].stats.gpu_bitsets, results[1].stats.gpu_bitsets);
    EXPECT_EQ(results[0].oop_ev, results[1].oop_ev);
    EXPECT_EQ(results[0].exploitability, results[1].exploitability);
    EXPECT_TRUE(solve_gpu_sweep(spot, {}).empty());

    runs[0].on_progress = [](const Progress&) { ADD_FAILURE() << "Started an invalid sweep"; };
    runs[1].gpu_direct_masks = false;
    EXPECT_THROW(solve_gpu_sweep(spot, runs), std::invalid_argument);
    runs[1] = config;
    runs[1].threads++;
    EXPECT_THROW(solve_gpu_sweep(spot, runs), std::invalid_argument);
    runs[1] = config;
    runs[1].gpu_traversal = false;
    EXPECT_THROW(solve_gpu_sweep(spot, runs), std::invalid_argument);
    runs[1] = config;
    runs[1].averaging_exponent = -1;
    EXPECT_THROW(solve_gpu_sweep(spot, runs), std::invalid_argument);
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

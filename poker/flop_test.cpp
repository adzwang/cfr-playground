// Test ordered turn and river draws, betting across streets, suit grouping and flop memory limits.

#include "omaha.hpp"

#include <gtest/gtest.h>
#include <algorithm>
#include <stdexcept>

namespace {

using namespace river;

Spot example(Game game = Game::PLO4) {
    const int length = 2 * plo::hole_count(game);
    return Spot{.board = "AcKcQc",
                .ranges = {std::string("JcTc3s4s5d6h").substr(0, length),
                           std::string("AsAh5h6d7d8h").substr(0, length)},
                .pot = 100,
                .stack = 100,
                .bets = {100},
                .game = game};
}

TEST(Flop, EachDealHasTwoOrderedDrawsWithoutReplacement) {
    for (auto game : {Game::PLO4, Game::PLO5, Game::PLO6}) {
        const auto spot = example(game);
        SolveConfig config;
        config.max_iterations = 1;
        config.collect_strategies = false;
        const auto result = solve(spot, config);
        const size_t turns = 49 - 2 * plo::hole_count(game);

        EXPECT_EQ(result.stats.legal_turns, turns);
        EXPECT_EQ(result.stats.legal_rivers, turns * (turns - 1));
        EXPECT_EQ(result.stats.river_representatives, result.stats.legal_rivers);
        EXPECT_EQ(result.stats.all_in_bytes, (1 + turns) * sizeof(std::int16_t));
        // Only a check-through leaves another street. Each betting round
        // contains four two-action decisions for the single possible deal.
        EXPECT_EQ(result.stats.training_cells, 8 * (1 + turns + turns * (turns - 1)));
        EXPECT_EQ(result.stats.training_bytes, 2 * sizeof(double) * result.stats.training_cells);

        // The royal flush always wins a showdown. Under uniform play, OOP's
        // jam earns 150 on average, calling or folding to IP's jam earns 100.
        // With probability 1/4 both check. Start at 100 and back up three streets.
        double expected = 100;
        for (int street = 0; street < 3; street++)
            expected = 0.5 * 150 + 0.25 * 100 + 0.25 * expected;

        EXPECT_NEAR(result.oop_ev, expected, 1e-9);
    }
}

TEST(Flop, CachedAllInsMatchEveryRunoutWithWeightedOverlappingRanges) {
    for (const auto game : {Game::PLO4, Game::PLO5, Game::PLO6}) {
        auto spot = example(game);
        spot.board = "Qc7s8c";
        const size_t length = 2 * plo::hole_count(game);
        auto hand = [length](std::string cards) { return cards.substr(0, length); };
        // The second OOP hand blocks the first IP hand. Several pairs
        // share ranks and can tie. The two ranges have different widths.
        spot.ranges = {
            hand("AsKsAd5d4cKc") + ":0.25," + hand("AcKdJhTs4s3s"),
            hand("AcKdQsQh4d3c") + "," + hand("AhKhAc5c9d2s") + ":0.3," + hand("QhJcTc9c8h6h")};
        SolveConfig config{.max_iterations = 4, .collect_strategies = false};
        const auto cached = solve(spot, config);
        ASSERT_GT(cached.stats.all_in_bytes, 0u);
        config.estimate_only = true;
        EXPECT_EQ(solve(spot, config).stats.estimated_bytes, cached.stats.estimated_bytes);

        config.estimate_only = false;
        config.all_in_cache = false;
        const auto full = solve(spot, config);
        EXPECT_EQ(full.stats.all_in_bytes, 0u);
        EXPECT_EQ(full.stats.estimated_bytes + cached.stats.all_in_bytes,
                  cached.stats.estimated_bytes);
        EXPECT_EQ(full.stats.training_cells, cached.stats.training_cells);
        EXPECT_NEAR(cached.oop_ev, full.oop_ev, 1e-9);
        EXPECT_NEAR(cached.exploitability, full.exploitability, 1e-9);
    }
}

TEST(Flop, CallsCarryPotAndStacksIntoLaterMenus) {
    auto spot = example();
    spot.stack = 150;
    spot.turn_bet_percent = {50, 100};
    spot.river_bet_percent = {25};
    const auto result = solve(spot, 1);

    using Menu = std::vector<std::string>;
    auto menu = [&](std::string_view history) {
        const auto it = std::ranges::find(result.strategies, history, &Strategy::history);
        if (it == result.strategies.end())
            throw std::logic_error("Missing " + std::string(history));
        EXPECT_EQ(it->player, Player::OOP);
        return it->actions;
    };

    EXPECT_EQ(menu("root/bet-100/call/turn-2c"), (Menu{"check", "bet-50"}));
    EXPECT_EQ(menu("root/check/check/turn-2c"), (Menu{"check", "bet-50", "bet-100"}));
    EXPECT_EQ(menu("root/check/check/turn-2c/bet-50/call/river-2d"), (Menu{"check", "bet-50"}));
    EXPECT_EQ(menu("root/check/check/turn-2d/check/check/river-2c"), (Menu{"check", "bet-25"}));

    for (const auto& strategy : result.strategies) {
        EXPECT_FALSE(strategy.history.contains("raise-to-150/call/turn-"));
        EXPECT_FALSE(strategy.history.contains("turn-2c/check/check/river-2c"));
    }
}

TEST(Flop, NestedSuitGroupingMatchesUngroupedSolve) {
    auto spot = example();
    spot.ranges = {"AsKsQsJs,AhKhQhJh,AdKdQdJd", "AsTs9s8s,AhTh9h8h,AdTd9d8d"};

    SolveConfig config;
    config.max_iterations = 4;
    config.collect_strategies = false;
    const auto baseline = solve(spot, config);

    config.suit_isomorphism = true;
    config.threads = 3;
    const auto grouped = solve(spot, config);
    EXPECT_EQ(grouped.stats.all_in_bytes, 0u);

    EXPECT_EQ(grouped.stats.legal_turns, baseline.stats.legal_turns);
    EXPECT_EQ(grouped.stats.legal_rivers, baseline.stats.legal_rivers);
    EXPECT_LT(grouped.stats.turn_representatives, grouped.stats.legal_turns);
    EXPECT_LT(grouped.stats.river_representatives, grouped.stats.legal_rivers);
    EXPECT_LT(grouped.stats.training_cells, baseline.stats.training_cells);
    // The instructions depend only on the betting sequence. Card grouping
    // changes the size of the tables, never the size of the instructions.
    EXPECT_EQ(grouped.stats.execution_bytes, baseline.stats.execution_bytes);
    EXPECT_NEAR(grouped.oop_ev, baseline.oop_ev, 1e-9);
    EXPECT_NEAR(grouped.exploitability, baseline.exploitability, 1e-9);
}

TEST(Flop, EstimateCountsSurvivingRowsAndChecksBeforeTraining) {
    auto spot = example();
    spot.board = "AcKc8c";
    spot.ranges = {"AKQJ&ds", "QJT9&ds"};

    SolveConfig config;
    config.max_iterations = 1;
    config.collect_strategies = false;
    config.suit_isomorphism = true;
    config.estimate_only = true;
    for (bool fp32 : {false, true}) {
        config.fp32 = fp32;
        const auto estimate = solve(spot, config);
        EXPECT_EQ(estimate.iterations, 0);
        EXPECT_TRUE(estimate.strategies.empty());
        const auto& bytes = estimate.stats.street_bytes;
        EXPECT_EQ(bytes[0], (4 + 9) * 4 * 2 * (fp32 ? sizeof(float) : sizeof(double)));
        EXPECT_GT(bytes[2], bytes[1]);
        EXPECT_EQ(bytes[0] + bytes[1] + bytes[2], estimate.stats.training_bytes);

        config.estimate_only = false;
        const auto trained = solve(spot, config);
        EXPECT_EQ(trained.stats.training_bytes, estimate.stats.training_bytes);
        EXPECT_EQ(trained.stats.estimated_bytes, estimate.stats.estimated_bytes);
        config.estimate_only = true;
    }

    // Standard openings on all streets. The setup fits this budget, but
    // only the grouped tables fit alongside it.
    spot.bets.clear();
    spot.turn_bet_percent.clear();
    spot.river_bet_percent.clear();
    config.omaha_memory_mib = 96;
    constexpr size_t budget = 96 * 1024 * 1024;
    EXPECT_LT(solve(spot, config).stats.estimated_bytes, budget);
    config.suit_isomorphism = false;
    EXPECT_GT(solve(spot, config).stats.estimated_bytes, budget);
    config.estimate_only = false;
    EXPECT_THROW(solve(spot, config), std::invalid_argument);
}

TEST(Flop, RejectsInvalidOptionsAndOversizedTrees) {
    auto spot = example();
    SolveConfig config;
    config.max_iterations = 1;
    config.sample_rivers = true;
    EXPECT_THROW(solve(spot, config), std::invalid_argument);
    config.sample_rivers = false;

    spot.turn_bet_percent = {101};
    EXPECT_THROW(solve(spot, config), std::invalid_argument);
    spot.turn_bet_percent.clear();
    config.omaha_memory_mib = 1;
    EXPECT_THROW(solve(spot, config), std::invalid_argument);

    spot.bets = {1};
    spot.stack = 1000000;
    EXPECT_THROW(solve(spot, config), std::invalid_argument);
}

}  // namespace

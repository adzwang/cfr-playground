// Test Omaha turn actions, river probabilities, sampling, precision and parallel traversal.

#include "omaha.hpp"
#include "omaha_turn.hpp"

#include <gtest/gtest.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace {

using namespace river;

Spot heads_up(Game game = Game::PLO4) {
    const size_t length = 2 * plo::hole_count(game);
    Spot spot{"2c2d6h8s",
              {std::string("QsQh3c4c5s3d").substr(0, length),
               std::string("AsAh3h4h5d3s").substr(0, length)},
              100,
              400,
              {100}};
    spot.game = game;
    spot.ip_raise_to.clear();
    return spot;
}

const Strategy& at(const Result& result, std::string_view history) {
    const auto it = std::ranges::find(result.strategies, history, &Strategy::history);
    if (it == result.strategies.end()) throw std::logic_error("Missing " + std::string(history));
    return *it;
}

TEST(Turn, EachDealHasItsOwnRemainingDeck) {
    for (auto game : {Game::PLO4, Game::PLO5, Game::PLO6}) {
        auto spot = heads_up(game);
        const auto result = solve(spot, 1);
        const size_t count = 48 - 2 * plo::hole_count(game);
        EXPECT_EQ(result.stats.legal_rivers, count);
        EXPECT_EQ(result.stats.river_representatives, count);

        for (const auto& strategy : result.strategies) {
            const auto pos = strategy.history.find("/river-");
            if (pos == std::string::npos) continue;
            const auto card = strategy.history.substr(pos + 7, 2);
            EXPECT_FALSE(spot.board.contains(card));
            EXPECT_FALSE(spot.ranges[0].contains(card));
            EXPECT_FALSE(spot.ranges[1].contains(card));
        }
    }
}

TEST(Turn, CachedValuesMatchRiverTraversalForEachHandAndBothSeats) {
    const Spot spot{"AcKd8c7h", {"AKQJ&ds", "QJT9&ds"}, 100, 400, {50, 100}, {3}, Game::PLO4};
    const plo::Deals parent(spot);
    plo::Runouts cards(spot, parent, {});
    cards.build_all_in(parent);

    for (int hero : {0, 1}) {
        auto reach = parent.initial[1 - hero];
        for (size_t i = 0; i < reach.size(); i++)
            reach[i] = (i % 7) / 7.0;

        std::vector<double> cached(parent.initial[hero].size());
        std::vector<double> expected(cached.size());
        cards.all_in.evaluate<double>(hero, reach, 450, cached);

        plo::Deals::Scratch scratch;
        plo::Runouts::Workspace work;
        for (const auto& river : cards.branches) {
            cards.gather<double>(river, 1 - hero, reach, work);
            work.values.resize(river.parent[hero].size());
            river.deals.showdown(Player(hero), work.reach[1 - hero], 450, work.values, scratch);
            cards.scatter<double>(river, hero, work.values, expected, false);
        }
        for (size_t i = 0; i < cached.size(); i++)
            EXPECT_NEAR(cached[i], expected[i], 1e-10) << hero << " hand " << i;
    }
}

TEST(Turn, WideRangesSkipQuadraticAllInTables) {
    const Spot spot{"AcKc8c7c", {"AKQJ9&ds", "QJT98&ds"}, 100, 400, {100}, {}, Game::PLO5};
    SolveConfig config{.max_iterations = 1, .collect_strategies = false};
    const auto result = solve(spot, config);
    ASSERT_GT(result.stats.hands[0], 128u);
    EXPECT_EQ(result.stats.all_in_bytes, 0u);
    config.all_in_cache = false;
    const auto full = solve(spot, config);
    EXPECT_EQ(result.oop_ev, full.oop_ev);
    EXPECT_EQ(result.exploitability, full.exploitability);
}

TEST(Turn, StandardOpeningsAndRepeatedRaisesForEitherSeat) {
    const Spot spot{.board = "2c2d6h8s",
                    .ranges = {"QsQh3c4c", "AsAh3h4h"},
                    .pot = 100,
                    .stack = 400,
                    .game = Game::PLO4};
    const auto result = solve(spot, 1);

    using Menu = std::vector<std::string>;
    const Menu openings{"check", "bet-25", "bet-33", "bet-50", "bet-67", "bet-75", "bet-100"};
    const Menu facing_lead{"fold",         "call",         "raise-to-100", "raise-to-125",
                           "raise-to-150", "raise-to-200", "raise-to-250"};
    const Menu facing_raise{"fold",         "call",         "raise-to-200",
                            "raise-to-313", "raise-to-375", "raise-to-400"};

    for (std::string path : {"root", "root/check"}) {
        EXPECT_EQ(at(result, path).actions, openings);
        path += "/bet-50";
        EXPECT_EQ(at(result, path).actions, facing_lead);

        path += "/raise-to-125";
        EXPECT_EQ(at(result, path).actions, facing_raise);

        // Repeat the 75-chip increment until only a short all-in is possible.
        path += "/raise-to-200/raise-to-275/raise-to-350";
        EXPECT_EQ(at(result, path).actions, (Menu{"fold", "call", "raise-to-400"}));
        EXPECT_EQ(at(result, path + "/raise-to-400").actions, (Menu{"fold", "call"}));
        EXPECT_EQ(at(result, path + "/call/river-Tc").actions, (Menu{"check", "bet-50"}));
    }
}

TEST(Turn, CustomRaisesRespectPotCapAndMergeOnlyLegalJams) {
    for (Game game : {Game::PLO4, Game::PLO5, Game::PLO6}) {
        auto spot = heads_up(game);
        spot.bets = {50};
        spot.stack = 260;
        spot.ip_raise_to = {2.0, 2.5, 4.96, 5.0};
        const auto result = solve(spot, 1);

        using Menu = std::vector<std::string>;
        // A jam is still illegal even though the repot exceeds 95% of the stack.
        EXPECT_EQ(
            at(result, "root/check/bet-50").actions,
            (Menu{"fold", "call", "raise-to-100", "raise-to-125", "raise-to-248", "raise-to-250"}));

        // Now 250 merges into 260. The click repeats the last 50-chip increment.
        EXPECT_EQ(at(result, "root/check/bet-50/raise-to-100").actions,
                  (Menu{"fold", "call", "raise-to-150", "raise-to-260"}));
    }
}

TEST(Turn, RiverMenuUsesNewPotAndStack) {
    auto spot = heads_up();
    spot.bets = {50};
    spot.stack = 800;
    spot.river_bet_percent = {50, 100};
    const auto result = solve(spot, 2);

    const auto& checked = at(result, "root/check/check/river-Tc");
    EXPECT_EQ(checked.player, Player::OOP);
    EXPECT_EQ(checked.actions, (std::vector<std::string>{"check", "bet-50", "bet-100"}));

    const auto& called = at(result, "root/bet-50/call/river-Tc");
    EXPECT_EQ(called.actions, (std::vector<std::string>{"check", "bet-100", "bet-200"}));

    const auto& raised = at(result, "root/bet-50/raise-to-250/call/river-Tc");
    EXPECT_EQ(raised.actions, (std::vector<std::string>{"check", "bet-300", "bet-550"}));
}

TEST(Turn, AllInCallsDealCardsWithoutFurtherDecisions) {
    auto spot = heads_up();
    const auto result = solve(spot, 3);
    EXPECT_EQ(at(result, "root/bet-100/raise-to-400").actions,
              (std::vector<std::string>{"fold", "call"}));
    for (const auto& s : result.strategies)
        EXPECT_FALSE(s.history.contains("raise-to-400/call"));

    // Locked nuts and a dead opponent. OOP can win at least the pot, and IP
    // can always fold. This checks the stake and the chance denominator.
    spot.board = "AcKcQc2d";
    spot.ranges = {"JcTc3s4s", "AsAh5h6h"};
    spot.stack = 100;
    SolveConfig config;
    config.algorithm = Algorithm::DCFR;
    config.max_iterations = 100;
    auto nuts = solve(spot, config);
    EXPECT_NEAR(nuts.oop_ev, 100, 0.01);
    EXPECT_LT(nuts.exploitability, 0.01);
}

TEST(Turn, SuitGroupingRespectsHistoryAndExpandsEveryRiver) {
    Spot spot{"AcKc8c7c", {"AKQJ&ds", "QJT9&ds"}, 100, 400, {100}};
    spot.game = Game::PLO4;
    spot.ip_raise_to.clear();
    SolveConfig config;
    config.max_iterations = 2;
    const auto full = solve(spot, config);

    config.suit_isomorphism = true;
    const auto grouped = solve(spot, config);
    EXPECT_EQ(grouped.stats.legal_rivers, 48u);
    EXPECT_EQ(grouped.stats.river_representatives, 22u);
    EXPECT_LT(grouped.stats.training_cells, full.stats.training_cells);
    EXPECT_NEAR(full.oop_ev, grouped.oop_ev, 1e-9);
    EXPECT_NEAR(full.exploitability, grouped.exploitability, 1e-9);
    ASSERT_EQ(full.strategies.size(), grouped.strategies.size());

    for (const auto& s : grouped.strategies) {
        const auto& other = at(full, s.history);
        EXPECT_EQ(s.actions, other.actions);
        EXPECT_TRUE(std::ranges::is_permutation(s.hands, other.hands));
        for (const auto& action : s.probabilities)
            EXPECT_EQ(action.size(), s.hands.size());
    }

    // Invariant under exchanging spades and hearts until IP's weights differ.
    spot.board = "AcKc8d7d";
    spot.ranges = {"AsKsQsJs,AhKhQhJh", "AsTs9s8s,AhTh9h8h:0.5"};
    const auto asymmetric = solve(spot, config);
    EXPECT_EQ(asymmetric.stats.legal_rivers, asymmetric.stats.river_representatives);
}

TEST(Turn, SeededSamplingAndExactReportsDoNotDependOnWorkers) {
    auto spot = heads_up();
    spot.ranges[1] += ",JsJh3h4h:0.7";
    SolveConfig config;
    config.sample_rivers = true;
    config.algorithm = Algorithm::DCFR;
    config.seed = 77;
    config.max_iterations = 80;
    const auto serial = solve(spot, config);
    EXPECT_EQ(serial.stats.all_in_bytes, 0u);

    config.threads = 2;
    config.on_progress = [](const Progress&) {};
    config.evaluation_interval = 10;
    const auto parallel = solve(spot, config);
    EXPECT_EQ(serial.oop_ev, parallel.oop_ev);
    EXPECT_EQ(serial.exploitability, parallel.exploitability);
    ASSERT_EQ(serial.strategies.size(), parallel.strategies.size());
    for (size_t i = 0; i < serial.strategies.size(); i++)
        EXPECT_EQ(serial.strategies[i].probabilities, parallel.strategies[i].probabilities);

    config.seed++;
    EXPECT_NE(serial.oop_ev, solve(spot, config).oop_ev);
}

TEST(Turn, SplitCheckAndRaiseSubtreesPreserveEveryPolicy) {
    Spot spot{"AcKc8d7d", {"AsKsQsJs,AhKhQhJh", "AsTs9s8s,AhTh9h8h,2c3c4d5d"}, 100, 200, {25, 100}};
    spot.game = Game::PLO4;

    SolveConfig config;
    config.max_iterations = 7;
    config.suit_isomorphism = true;
    config.sparse_reach = true;
    config.on_progress = [](const Progress&) {};
    config.evaluation_interval = 2;

    for (bool sampled : {false, true}) {
        SCOPED_TRACE(sampled);
        config.sample_rivers = sampled;
        config.threads = 1;
        const auto serial = solve(spot, config);

        // More workers than the three root actions. Both IP and OOP can
        // re-raise and their reach vectors have different lengths.
        config.threads = 8;
        const auto parallel = solve(spot, config);
        EXPECT_EQ(parallel.stats.threads, 5u);
        EXPECT_EQ(parallel.oop_ev, serial.oop_ev);
        EXPECT_EQ(parallel.exploitability, serial.exploitability);
        ASSERT_EQ(parallel.strategies.size(), serial.strategies.size());

        for (size_t i = 0; i < serial.strategies.size(); i++) {
            const auto& expected = serial.strategies[i];
            const auto& actual = parallel.strategies[i];
            ASSERT_EQ(actual.history, expected.history);
            ASSERT_EQ(actual.probabilities, expected.probabilities) << expected.history;
        }
    }
}

TEST(Turn, FloatTrainingUsesHalfTheStorageAndDoubleEvaluation) {
    for (Game game : {Game::PLO4, Game::PLO5, Game::PLO6}) {
        auto spot = heads_up(game);
        SolveConfig config;
        config.algorithm = Algorithm::DCFR;
        config.max_iterations = 12;
        config.evaluation_interval = 3;
        config.on_progress = [](const Progress& p) {
            EXPECT_TRUE(std::isfinite(p.exploitability));
        };

        const auto baseline = solve(spot, config);
        config.fp32 = true;
        const auto serial = solve(spot, config);
        EXPECT_EQ(baseline.stats.training_cells, serial.stats.training_cells);
        EXPECT_GT(serial.stats.training_bytes, 0u);
        EXPECT_EQ(serial.stats.training_bytes, 2 * sizeof(float) * serial.stats.training_cells);
        EXPECT_EQ(baseline.stats.training_bytes,
                  2 * sizeof(double) * baseline.stats.training_cells);

        config.threads = 3;
        const auto parallel = solve(spot, config);
        EXPECT_EQ(serial.oop_ev, parallel.oop_ev);
        EXPECT_EQ(serial.exploitability, parallel.exploitability);
        ASSERT_EQ(serial.strategies.size(), parallel.strategies.size());
        for (size_t i = 0; i < serial.strategies.size(); i++) {
            const auto& policy = serial.strategies[i].probabilities;
            ASSERT_EQ(policy, parallel.strategies[i].probabilities);

            // These fixtures have exactly one surviving hand per seat.
            double total = 0;
            for (const auto& row : policy) {
                ASSERT_EQ(row.size(), 1u);
                total += row[0];
            }
            EXPECT_NEAR(total, 1.0, 1e-12);
        }
    }
}

TEST(Turn, RangeCountsAndMemoryGuard) {
    auto spot = heads_up();
    EXPECT_EQ(plo::range_size(spot.game, spot.board, "all"), 194580u);
    EXPECT_THROW(plo::range_size(spot.game, "AcAcQdJs", "all"), std::invalid_argument);

    SolveConfig config;
    config.max_iterations = 1;
    config.omaha_memory_mib = 1;
    auto deep = heads_up();
    deep.stack = 1000000;
    deep.bets = {1};
    deep.ip_raise_to = {2.0};
    EXPECT_THROW(solve(deep, config), std::invalid_argument);

    spot.ranges = {"AA&ds", "KK&ds"};
    EXPECT_THROW(solve(spot, config), std::invalid_argument);
    spot = heads_up(Game::PLO6);
    spot.ranges = {"all", "all"};
    EXPECT_THROW(solve(spot, config), std::invalid_argument);

    spot = heads_up();
    spot.river_bet_percent = {101};
    EXPECT_THROW(solve(spot, config), std::invalid_argument);
    spot.board += "Tc";
    config.sample_rivers = true;
    EXPECT_THROW(solve(spot, config), std::invalid_argument);
}

}  // namespace

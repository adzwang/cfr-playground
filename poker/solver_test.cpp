// Check Hold'em range parsing, betting rules, training and reported strategy and value consistency.

#include "solver.hpp"
#include "card.hpp"

#include <gtest/gtest.h>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace {

using namespace river;
constexpr auto board = "2c4d6h8sTc";

double frequency(const Result& result, std::string history, std::string hand, std::string action) {
    for (const auto& strategy : result.strategies) {
        if (strategy.history != history) continue;

        for (size_t i = 0; i < strategy.hands.size(); i++) {
            if (strategy.hands[i] != hand) continue;

            for (size_t j = 0; j < strategy.actions.size(); j++) {
                if (strategy.actions[j] == action) {
                    return strategy.probabilities[j][i];
                }
            }
        }
    }

    throw std::runtime_error("Missing strategy");
}

TEST(Card, Encoding) {
    static_assert(parse_card("2c") == 0 && parse_card("As") == 51);
    static_assert(parse_card("Ah") == 50 && rank_of(50) == 14 && suit_of(50) == 2);

    for (CardId id = 0; id < deck_size; id++) {
        EXPECT_EQ(parse_card(card_name(id)), id) << "Card round trip";
    }

    EXPECT_THROW(parse_card("A"), std::invalid_argument);
    EXPECT_THROW(parse_card("Asx"), std::invalid_argument);
    EXPECT_THROW(parse_card("Xc"), std::invalid_argument);
    EXPECT_THROW(parse_card("Ax"), std::invalid_argument);
    EXPECT_THROW(card_name(-1), std::invalid_argument);
    EXPECT_THROW(card_name(deck_size), std::invalid_argument);
}

TEST(Holdem, RanksAndInvalidDeals) {
    EXPECT_EQ(parse_range(board, "all").size(), 1081u) << "Full range count";

    auto rank = [](std::string_view b, std::string_view h) {
        return parse_range(b, h).front().rank;
    };

    EXPECT_LT(rank("Ac2d3h4sKc", "5cQs"), rank("Ac2d3h4sKc", "5c6h")) << "Wheel";
    EXPECT_GT(rank("AcAdAhKdKh", "KsKc"), rank("AcAdAhKdKh", "QdQh")) << "Quads beat full house";
    EXPECT_GT(rank("2h4h6h8hTc", "Ah3d"), rank("2h4h6h8hTc", "Kh3d")) << "Flush kicker";
    EXPECT_GT(rank("2h3h4h5h5d", "6h7d"), rank("2h3h4h5h5d", "5c5s")) << "Straight flush";
    EXPECT_GT(rank("AcAdKsKc2d", "QdJh"), rank("AcAdKsKc2d", "TdJh")) << "Two pair kicker";

    EXPECT_THROW(parse_range(board, "2cAs"), std::invalid_argument);
    EXPECT_THROW(parse_range(board, "AsKh,KhAs"), std::invalid_argument);
    EXPECT_THROW(parse_range(board, "AsKh:nan"), std::invalid_argument);
    EXPECT_THROW(parse_range("AsAsQsJsTs", "all"), std::invalid_argument);
    EXPECT_THROW(solve({board, {"AsKh", "AsQd"}, 100, 100, {100}}, 1), std::invalid_argument);
    EXPECT_THROW(solve({board, {"AsKh", "AcQd"}, 100, 100, {101}}, 1), std::invalid_argument);
}

// Both players use uniform strategies on their first pass. For a pot-sized
// shove, the OOP EVs (including the pot) for win/tie/loss are 125/56.25/-12.5.
// Enumerate legal deals independently of the solver's sorted sweeps.
TEST(Holdem, WeightedBlockers) {
    Spot spot{
        board, {"AsAh:0.2,QsQh,JsJh,AsKd", "AhAs,QdQc:0.7,AsJs,JsJh,9s9h:0.4"}, 100, 100, {100}};
    auto result = solve(spot, 1);
    double total = 0, ev = 0;

    for (auto& a : parse_range(board, spot.ranges[0])) {
        for (auto& b : parse_range(board, spot.ranges[1])) {
            if (a.first == b.first || a.first == b.second || a.second == b.first ||
                a.second == b.second) {
                continue;
            }

            double w = a.weight * b.weight;
            total += w;
            ev += w * (a.rank > b.rank ? 125 : a.rank == b.rank ? 56.25 : -12.5);
        }
    }

    EXPECT_NEAR(result.oop_ev, ev / total, 1e-8);
}

TEST(Holdem, RangeClasses) {
    EXPECT_EQ(parse_range(board, "AA").size(), 6u) << "Pocket pair";
    EXPECT_EQ(parse_range(board, "TT+").size(), 27u) << "Pair ladder with a board blocker";
    EXPECT_EQ(parse_range(board, "AK").size(), 16u) << "All suits";
    EXPECT_EQ(parse_range(board, "AKs").size(), 4u) << "Suited hands";
    EXPECT_EQ(parse_range(board, "AKo").size(), 12u) << "Offsuit hands";
    EXPECT_EQ(parse_range(board, "ATs+").size(), 15u) << "Suited ladder";
    EXPECT_EQ(parse_range(board, "AQo+").size(), 24u) << "Offsuit ladder";
    EXPECT_EQ(parse_range(board, "KJ+").size(), 32u) << "Fixed high rank";

    auto weighted = parse_range(board, "TT+,ATs+,KQs,76s:0.5");
    EXPECT_EQ(weighted.size(), 49u) << "Mixed range with board removal";

    for (const auto& hand : weighted) {
        EXPECT_NEAR(hand.weight, rank_of(hand.first) == 7 ? 0.5 : 1, 1e-8);
    }

    EXPECT_THROW(parse_range(board, "AA,AsAh"), std::invalid_argument);
    EXPECT_THROW(parse_range(board, "KK+,AA"), std::invalid_argument);
    EXPECT_THROW(parse_range(board, "AAs"), std::invalid_argument);
    EXPECT_THROW(parse_range(board, "KAo"), std::invalid_argument);
    EXPECT_THROW(parse_range(board, "AKx"), std::invalid_argument);
    EXPECT_THROW(parse_range(board, "TT+:0"), std::invalid_argument);
    EXPECT_THROW(parse_range("AcAdAhAs2c", "AA"), std::invalid_argument);
}

TEST(Training, DefaultsToDiscountedCfr) {
    const Spot spot{board, {"QsQh", "AsAh,JsJh"}, 100, 100, {100}};
    SolveConfig config;
    EXPECT_EQ(config.algorithm, Algorithm::DCFR);
    EXPECT_EQ(config.averaging_exponent, 6);
    config.max_iterations = 20;
    config.algorithm = Algorithm::DCFR;
    const auto explicit_dcfr = solve(spot, config);
    const auto implicit = solve(spot, config.max_iterations);
    EXPECT_EQ(implicit.oop_ev, explicit_dcfr.oop_ev);
    EXPECT_EQ(implicit.exploitability, explicit_dcfr.exploitability);

    config.linear_averaging = true;
    EXPECT_THROW(solve(spot, config), std::invalid_argument);
}

TEST(Training, DiscountedAverageUsesAgeSinceDelay) {
    const Spot spot{board, {"QsQh", "AsAh,JsJh"}, 100, 100, {100}};
    auto check = [&](int rounds, int delay, double gamma) {
        SolveConfig config;
        config.max_iterations = rounds;
        config.averaging_delay = delay;
        config.averaging_exponent = gamma;
        return frequency(solve(spot, config), "root", "QsQh", "check");
    };

    // Changing gamma affects the average only. Isolate each strategy by
    // delaying averaging until the very last iteration of a separate solve.
    for (double gamma : {0., 1., 2., 3.5, 6., 8.}) {
        double weighted = 0, total = 0;
        for (int round = 3; round <= 12; round++) {
            const double weight = std::pow(round - 2, gamma);
            weighted += weight * check(round, round - 1, 2);
            total += weight;
        }
        EXPECT_NEAR(check(12, 2, gamma), weighted / total, 1e-12) << gamma;
    }

    EXPECT_THROW(check(3, 0, -1), std::invalid_argument);
    EXPECT_THROW(check(3, 0, std::numeric_limits<double>::infinity()), std::invalid_argument);
    EXPECT_THROW(check(3, 0, std::numeric_limits<double>::quiet_NaN()), std::invalid_argument);
}

TEST(Training, DelayedLinearAverage) {
    Spot spot{board, {"QsQh", "AsAh,JsJh"}, 100, 100, {100}};

    // At the root, own reach is constant. Isolate each training iteration
    // by delaying the average until the last update.
    auto check_frequency = [&](int iterations, int delay) {
        SolveConfig config;
        config.max_iterations = iterations;
        config.algorithm = Algorithm::CFRPlus;
        config.averaging_delay = delay;
        config.linear_averaging = true;

        return frequency(solve(spot, config), "root", "QsQh", "check");
    };

    const double second = check_frequency(2, 1);
    const double third = check_frequency(3, 2);
    const double fourth = check_frequency(4, 3);

    EXPECT_NEAR(check_frequency(4, 1), (second + 2 * third + 3 * fourth) / 6, 1e-8);
}

TEST(Training, Convergence) {
    Spot spot{board, {"QsQh", "AsAh,JsJh"}, 100, 100, {100}};
    SolveConfig config;
    config.target_exploitability = 0.001;
    config.evaluation_interval = 100;

    std::vector<Progress> samples;
    config.on_progress = [&](const Progress& sample) { samples.push_back(sample); };

    auto result = solve(spot, config);

    ASSERT_TRUE(result.target_reached && result.iterations < config.max_iterations) << "Early stop";
    EXPECT_LE(result.exploitability, 0.1) << "Target in pot units";
    ASSERT_TRUE(samples.size() > 1 && samples.front().exploitability > result.exploitability)
        << "Exploitability improves";
    EXPECT_NEAR(samples.back().exploitability, result.exploitability, 1e-8);
    EXPECT_NEAR(solve(spot, result.iterations).oop_ev, result.oop_ev, 1e-8);

    config.target_exploitability = 0;
    config.averaging_delay = 120;
    config.max_iterations = 225;
    config.algorithm = Algorithm::CFRPlus;
    config.linear_averaging = true;
    samples.clear();

    result = solve(spot, config);
    ASSERT_TRUE(!result.target_reached && result.iterations == 225) << "Stop at iteration cap";
    ASSERT_TRUE(samples.size() == 2 && samples[0].iterations == 200 && samples[1].iterations == 225)
        << "Skip delayed averages and include partial final interval";

    config.evaluation_interval = 0;
    EXPECT_THROW(solve(spot, config), std::invalid_argument);

    config = SolveConfig{};
    config.target_exploitability = -1;
    EXPECT_THROW(solve(spot, config), std::invalid_argument);
}

TEST(Training, AlgorithmsReachPolarEquilibrium) {
    Spot spot{board, {"QsQh", "AsAh,JsJh"}, 100, 100, {100}};
    SolveConfig config;

    for (auto algorithm : {Algorithm::CFRPlus, Algorithm::CFR, Algorithm::DCFR}) {
        config.algorithm = algorithm;
        auto result = solve(spot, config);

        EXPECT_NEAR(result.oop_ev, 25, 0.02);
        EXPECT_NEAR(result.exploitability, 0, 0.02);
    }
}

TEST(Training, PolarBluffFrequencyByStack) {
    Spot spot{board, {"QsQh", "AsAh,JsJh"}, 100, 100, {100}};

    // For an equal-weight polar range and a single all-in, the bluff frequency
    // is stack / (pot + stack) and the bluff catcher wins half the unbluffed pot.
    for (Chips stack : {50, 200, 400}) {
        spot.stack = stack;
        spot.bets = {stack};
        auto solved = solve(spot, 20000);
        const double bluff = double(stack) / (spot.pot + stack);

        EXPECT_NEAR(solved.oop_ev, 0.5 * spot.pot * (1 - bluff), 0.05);
        EXPECT_NEAR(frequency(solved, "root/check", "JsJh", "bet-" + std::to_string(stack)), bluff,
                    0.005);
    }
}

TEST(Training, UnevenRanges) {
    // Five equivalent bluff catchers exercise both full SIMD batches and
    // the scalar tail. Both opponent hands are compatible with every combo.
    Spot spot{board, {"QcQd,QcQh,QcQs,QdQh,QdQs", "AsAh,JsJh"}, 100, 100, {100}};

    for (auto algorithm : {Algorithm::CFRPlus, Algorithm::CFR, Algorithm::DCFR}) {
        SolveConfig config;
        config.algorithm = algorithm;
        config.max_iterations = 1;

        const auto initial = solve(spot, config);
        config.max_iterations = 500;
        const auto trained = solve(spot, config);

        ASSERT_FALSE(initial.strategies.empty());
        const auto& hands = initial.strategies.front().hands;
        EXPECT_EQ(hands.size(), 5u) << "Expected five bluff catchers";

        for (const auto& hand : hands) {
            EXPECT_NEAR(frequency(initial, "root", hand, "check"), 0.5, 1e-8);
            EXPECT_NEAR(frequency(trained, "root", hand, "check"),
                        frequency(trained, "root", hands.back(), "check"), 1e-8);
            EXPECT_NEAR(frequency(trained, "root/check/bet-100", hand, "call"),
                        frequency(trained, "root/check/bet-100", hands.back(), "call"), 1e-8);
        }
    }
}

TEST(Training, ThreadsDoNotChangeResults) {
    Spot holdem{board, {"TT+,AKs,76s", "88+,AQ,T9s"}, 100, 400, standard_bets(100, 400)};
    Spot omaha{"2c2d6h8sTc", {"AA&ds", "KQJT&ds"}, 100, 400, {}};
    omaha.game = Game::PLO4;
    omaha.bets = standard_bets(100, 400, omaha.game);

    for (const auto& spot : {holdem, omaha}) {
        SolveConfig config;
        config.max_iterations = 30;
        const auto expected = solve(spot, config);

        // More threads than root actions must also work.
        for (size_t threads : {2, 4, 32}) {
            SCOPED_TRACE(threads);
            config.threads = threads;
            const auto result = solve(spot, config);

            EXPECT_GT(result.stats.threads, 1u);
            EXPECT_EQ(result.oop_ev, expected.oop_ev);
            EXPECT_EQ(result.exploitability, expected.exploitability);
            ASSERT_EQ(result.strategies.size(), expected.strategies.size());

            for (size_t i = 0; i < expected.strategies.size(); i++) {
                EXPECT_EQ(result.strategies[i].probabilities, expected.strategies[i].probabilities);
            }
        }
    }
}

TEST(NoLimit, BetSizes) {
    const std::vector<Chips> expected = {25, 33, 50, 67, 75, 100, 125, 150, 200, 300, 400};

    EXPECT_EQ(standard_bets(100, 400), expected) << "Full opening menu";
    EXPECT_EQ(standard_bets(12, 10), (std::vector<Chips>{3, 4, 6, 8, 9, 10})) << "Short stack";
    EXPECT_EQ(standard_bets(100, 25), (std::vector<Chips>{25})) << "Only one jam";
    EXPECT_EQ(standard_bets(2, 4), (std::vector<Chips>{1, 2, 3, 4})) << "Rounding and duplicates";
    EXPECT_THROW(standard_bets(0, 100), std::invalid_argument);

    Spot spot{board, {"QsQh", "AsAh,JsJh"}, 100, 400, standard_bets(100, 400)};
    auto result = solve(spot, 1);

    for (Chips bet : expected) {
        auto action = "bet-" + std::to_string(bet);

        EXPECT_NEAR(frequency(result, "root", "QsQh", action), 1.0 / 12, 1e-8);
        EXPECT_NEAR(frequency(result, "root/check", "AsAh", action), 1.0 / 12, 1e-8);
    }

    EXPECT_NEAR(frequency(result, "root/bet-400", "JsJh", "fold"), 0.5, 1e-8);
    EXPECT_NEAR(frequency(result, "root/bet-300", "JsJh", "raise-to-400"), 1.0 / 3, 1e-8);
}

TEST(NoLimit, AllInThreshold) {
    EXPECT_EQ(standard_bets(95, 100), (std::vector<Chips>{24, 32, 48, 63, 71, 100}))
        << "Merge a pot bet at 95 percent";
    EXPECT_EQ(standard_bets(95, 101).at(5), 95) << "Keep 95 chips below a fractional cutoff";

    Spot spot{board, {"QsQh", "AsAh,JsJh"}, 100, 100, {25, 94, 95, 99, 100}};
    spot.ip_raise_to = {3.76, 3.8, 3.96, 4.0};

    auto result = solve(spot, 1);

    for (const auto& strategy : result.strategies) {
        if (strategy.history == "root" || strategy.history == "root/check") {
            EXPECT_EQ(strategy.actions,
                      (std::vector<std::string>{"check", "bet-25", "bet-94", "bet-100"}))
                << "Merge custom openings for both players";
        }
    }

    EXPECT_NEAR(frequency(result, "root/bet-25", "JsJh", "raise-to-94"), 0.25, 1e-8);
    EXPECT_NEAR(frequency(result, "root/bet-25", "JsJh", "raise-to-100"), 0.25, 1e-8);

    spot.bets = {95};
    EXPECT_NEAR(frequency(solve(spot, 1), "root", "QsQh", "bet-100"), 0.5, 1e-8);
}

TEST(NoLimit, IpRaises) {
    Spot spot{board, {"QsQh", "AsAh,JsJh"}, 100, 400, {33, 50, 100, 300, 400}};
    auto result = solve(spot, 1);

    auto actions = [&](std::string_view history) {
        for (const auto& strategy : result.strategies) {
            if (strategy.history == history) return strategy.actions;
        }

        throw std::runtime_error("Missing decision");
    };

    using Actions = std::vector<std::string>;

    EXPECT_EQ(actions("root/bet-50"), (Actions{"fold", "call", "raise-to-100", "raise-to-125",
                                               "raise-to-150", "raise-to-200", "raise-to-400"}))
        << "IP raise totals";
    EXPECT_EQ(actions("root/bet-33").at(3), "raise-to-83") << "Round half chips up";
    EXPECT_EQ(actions("root/bet-100").size(), 6u) << "Merge 4x with jam";
    EXPECT_EQ(actions("root/bet-300"), (Actions{"fold", "call", "raise-to-400"})) << "Short jam";
    EXPECT_EQ(actions("root/bet-400"), (Actions{"fold", "call"})) << "No raise facing jam";
    EXPECT_EQ(actions("root/check/bet-50"), (Actions{"fold", "call", "raise-to-400"}))
        << "OOP check-raises are all-in";
    EXPECT_EQ(actions("root/bet-50/raise-to-125"), (Actions{"fold", "call", "raise-to-400"}))
        << "OOP can rejam";
    EXPECT_EQ(actions("root/bet-50/raise-to-125/raise-to-400"), (Actions{"fold", "call"}))
        << "IP facing rejam";

    spot.ip_raise_to = {3.5, 3.5};
    result = solve(spot, 1);
    EXPECT_EQ(actions("root/bet-50"), (Actions{"fold", "call", "raise-to-175", "raise-to-400"}))
        << "Custom raise size";

    spot.ip_raise_to = {1.5};
    EXPECT_THROW(solve(spot, 1), std::invalid_argument);
}

TEST(Holdem, Equilibrium) {
    Spot spot{board, {"QsQh", "AsAh,JsJh"}, 100, 100, {100}};
    auto result = solve(spot, 10000);

    EXPECT_NEAR(result.oop_ev, 25, 0.02);
    EXPECT_NEAR(result.exploitability, 0, 0.01);
    EXPECT_NEAR(frequency(result, "root/check", "JsJh", "bet-100"), 0.5, 0.002);
    EXPECT_NEAR(frequency(result, "root/check/bet-100", "QsQh", "call"), 0.5, 0.002);

    spot.ranges[1] = "AsAh:0.5,JsJh";
    EXPECT_NEAR(frequency(solve(spot, 10000), "root/check", "JsJh", "bet-100"), 0.25, 0.002);

    spot.stack = 150;
    spot.bets = {50, 100, 150};
    spot.board = "AcKcQcJcTc";

    auto split = solve(spot, 5000);

    EXPECT_NEAR(split.oop_ev, 50, 0.05);
    EXPECT_NEAR(split.exploitability, 0, 0.05);
    EXPECT_GT(frequency(split, "root/bet-100/raise-to-150", "QsQh", "call"), 0.99)
        << "Call short all-in on shared nuts";

    for (auto& s : split.strategies) {
        for (size_t i = 0; i < s.hands.size(); i++) {
            double total = 0;

            for (auto& row : s.probabilities) {
                total += row[i];
            }

            EXPECT_NEAR(total, 1, 1e-8);
        }
    }
}
}  // namespace

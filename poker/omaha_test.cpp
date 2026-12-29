// Test Omaha ranking, range syntax, blockers, suit symmetry and river solving across hole counts.

#include "omaha.hpp"

#include <gtest/gtest.h>
#include <algorithm>
#include <bit>
#include <stdexcept>

namespace {

using namespace river;

constexpr auto board = "2c2d6h8sTc";

TEST(OmahaRanges, CountsAndWeights) {
    const auto game = Game::PLO4;
    auto parse = [=](std::string_view text) { return plo::parse_range(game, board, text); };

    EXPECT_EQ(parse("all").size(), 178365u) << "Full PLO4 range";
    EXPECT_EQ(plo::range_size(Game::PLO5, board, "all"), 1533939u) << "Full PLO5 range";
    EXPECT_EQ(plo::range_size(Game::PLO6, board, "all"), 10737573u) << "Full PLO6 range";

    auto hands = parse("AsAh3h4h:0.4,JsJh3h4h");
    ASSERT_EQ(hands.size(), 2u);
    EXPECT_EQ(hands[0].name(), "JsJh3h4h") << "Sort by hand strength";
    EXPECT_NEAR(hands[0].weight, 1, 1e-8);
    EXPECT_NEAR(hands[1].weight, 0.4, 1e-8);
}

TEST(OmahaRanges, RejectsMalformedCombos) {
    for (auto bad : {"", "AAx", "AsAh3h", "AsAh3h4h5s", "AsAh3h2c", "AsAh3hAs", "AsAh3h4h,4h3hAhAs",
                     "AsAh3h4h:0", "AsAh3h4h:nan", "AsAh3h4h:1.1"}) {
        EXPECT_THROW(plo::parse_range(Game::PLO4, board, bad), std::invalid_argument) << bad;
    }

    EXPECT_THROW(plo::parse_range(Game::PLO4, "2c2c6h8sTc", "AsAh3h4h"), std::invalid_argument);
}

TEST(OmahaRanges, RankPatternsAndSideCards) {
    auto count = [](std::string_view text) { return plo::range_size(Game::PLO4, board, text); };

    // Four available aces, 43 other cards. The side filter leaves 24 cards ranked 2 to 8.
    EXPECT_EQ(count("AA&!AAA"), 6u * 43 * 42 / 2);
    EXPECT_EQ(count("AA"), 6u * 43 * 42 / 2 + 4 * 43 + 1);
    EXPECT_EQ(count("QQ+&side<=8"), 3u * 6 * 24 * 23 / 2);
    EXPECT_EQ(count("AKQJ&suited-ace"), 4u * (64 - 27));
    EXPECT_EQ(count("AKQJ&ds"), 36u);
    EXPECT_EQ(count("A234&rundown"), 4u * 2 * 4 * 4);
    EXPECT_EQ(count("KA23&rundown"), 0u);
    EXPECT_EQ(count("AKQJ&rundown"), 256u);
    EXPECT_EQ(count("AA&rundown"), 0u);

    EXPECT_THROW(count("AA&"), std::invalid_argument);
    EXPECT_THROW(count("AK+"), std::invalid_argument);
    EXPECT_THROW(count("suits=221"), std::invalid_argument);
    EXPECT_THROW(count("suits=13"), std::invalid_argument);
    EXPECT_THROW(plo::parse_range(Game::PLO4, board, "AA&rundown"), std::invalid_argument);
}

TEST(OmahaRanges, OverlappingRulesUseMaximumWeight) {
    auto hands =
        plo::parse_range(Game::PLO4, board, "AKQJ:0.2,AKQJ&ds:0.5,AsKsQhJh:0.8,9d9c3s4s:0.25");
    ASSERT_EQ(hands.size(), 257u);

    int double_suited = 0;
    int overridden = 0;

    for (const auto& hand : hands) {
        if (hand.weight == 0.5) double_suited++;
        if (hand.weight == 0.8) overridden++;
    }

    EXPECT_EQ(double_suited, 35);
    EXPECT_EQ(overridden, 1);
}

TEST(OmahaRanges, RankPlanningPreservesUnionsAndWeights) {
    // A wheel, broadway, a repeated rank, and an exact combo outside every class.
    const auto hands =
        plo::parse_range(Game::PLO4, board, "rundown&ds:0.25,AA&!AAA:0.5,AsKsQhJh:0.75,JsJhJdJc");

    auto weight = [&](std::string_view text) {
        std::uint64_t mask = 0;
        for (size_t i = 0; i < text.size(); i += 2) {
            mask |= 1ULL << parse_card(text.substr(i, 2));
        }

        for (const auto& hand : hands) {
            if (hand.mask() == mask) return hand.weight;
        }

        return 0.0;
    };

    EXPECT_EQ(weight("As2s3h4h"), 0.25);
    EXPECT_EQ(weight("AsKsQhJh"), 0.75);
    EXPECT_EQ(weight("AsAh3s4h"), 0.5);
    EXPECT_EQ(weight("AsAhAc4h"), 0);
    EXPECT_EQ(weight("JsJhJdJc"), 1);
    EXPECT_EQ(weight("AsKsQh9h"), 0);

    // A suit-only alternative makes any rank prefix possible.
    EXPECT_EQ(plo::range_size(Game::PLO4, board, "AA,rainbow"),
              plo::range_size(Game::PLO4, board, "AA") +
                  plo::range_size(Game::PLO4, board, "rainbow&!AA"));
}

TEST(OmahaRanges, SixCardRunsIncludeBothAceEndpoints) {
    // With all four suits available, a six-rank run has
    // 4 choices of absent suit and 6! / (2! 2! 2!) suit assignments.
    const auto game = Game::PLO6;
    constexpr auto no_sevens = "7c7d7h7s8c";
    EXPECT_EQ(plo::range_size(game, no_sevens, "A23456&rundown&ts"), 360u);
    EXPECT_EQ(plo::range_size(game, no_sevens, "9TJQKA&rundown&ts"), 360u);
    // All other runs contain a seven, except 89TJQK which loses a quarter to 8c.
    EXPECT_EQ(plo::range_size(game, no_sevens, "rundown&ts"), 360u + 270 + 360);
    EXPECT_EQ(plo::range_size(game, no_sevens, "rundown&KA2345"), 0u);
}

TEST(OmahaRanges, BoundedExpansionRejectsOversizedFilters) {
    EXPECT_EQ(plo::parse_range(Game::PLO4, board, "AKQJ&ds", 36).size(), 36u);
    EXPECT_THROW(plo::parse_range(Game::PLO4, board, "AKQJ&ds", 35), std::invalid_argument);

    Spot spot{board, {"AA", "KK"}, 100, 400, {100}};
    spot.game = Game::PLO6;
    SolveConfig config;
    config.omaha_memory_mib = 1;
    EXPECT_THROW(solve(spot, config), std::invalid_argument);
}

TEST(OmahaRanges, DoubleSuitedShapes) {
    // The board leaves all four suits of A, K, Q, J, 9 and 5 available.
    auto count = [](std::string_view text) { return plo::range_size(Game::PLO6, board, text); };

    EXPECT_EQ(plo::range_size(Game::PLO5, board, "AKQJ9&ds"), 480u);
    EXPECT_EQ(count("AKQJ95&suits=33"), 120u);
    EXPECT_EQ(count("AKQJ95&suits=42"), 180u);
    EXPECT_EQ(count("AKQJ95&suits=321"), 1440u);
    EXPECT_EQ(count("AKQJ95&suits=2211"), 1080u);
    EXPECT_EQ(count("AKQJ95&ds"), 120u + 180 + 1440 + 1080);
    EXPECT_EQ(count("AKQJ95&ts"), 360u);
}

TEST(OmahaRanges, SuitCounts) {
    auto count = [](std::string_view text) { return plo::range_size(Game::PLO4, board, text); };

    // AKQJ has 4^4 suit assignments, split into shapes 1111, 211, 22, 31 and 4.
    EXPECT_EQ(count("AKQJ&rainbow"), 24u);
    EXPECT_EQ(count("AKQJ&suits=211"), 144u);
    EXPECT_EQ(count("AKQJ&double-suited"), 36u);
    EXPECT_EQ(count("AKQJ&max-suit=3"), 48u);
    EXPECT_EQ(count("AKQJ&monotone"), 4u);
    EXPECT_EQ(count("AKQJ&single-suited"), 144u + 48 + 4);
    EXPECT_EQ(count("AKQJ&ss&max-suit=2"), 144u);

    EXPECT_EQ(plo::range_size(Game::PLO5, board, "AKQJ9&rainbow"), 0u);
    EXPECT_EQ(plo::range_size(Game::PLO5, board, "AKQJ9&max-suit=3&ds"), 120u);
    EXPECT_EQ(plo::range_size(Game::PLO6, board, "AKQJ95&monotone"), 4u);
    EXPECT_EQ(plo::range_size(Game::PLO6, board, "AKQJ95&triple-suited"), 360u);
}

TEST(OmahaRanges, TopTwoSuits) {
    auto count = [](std::string_view text) { return plo::range_size(Game::PLO4, board, text); };

    EXPECT_EQ(count("AKQJ&ds&top2=same"), 12u);
    EXPECT_EQ(count("AKQJ&ds&top2=different"), 24u);
    EXPECT_EQ(count("AAKQ&top2=same"), 0u);
    EXPECT_EQ(count("AAKQ&top2=different"), 6u * 4 * 4);

    // Either king can match the ace. For each ace, three of the six
    // possible king pairs contain its suit.
    EXPECT_EQ(count("AKKQ&top2=same"), 4u * 3 * 4);
    EXPECT_EQ(count("AKKQ&top2=different"), 4u * 3 * 4);
    EXPECT_EQ(count("A234&top2=same"), 4u * 4 * 2);
}

TEST(OmahaRanges, SuitPatternsByDescendingRank) {
    auto hands = plo::parse_range(Game::PLO4, board, "AKQJ&pattern=abab");
    ASSERT_EQ(hands.size(), 12u);

    for (const auto& hand : hands) {
        std::array<int, 15> suits{};

        for (int i = 0; i < hand.count; i++) {
            suits[rank_of(hand.cards[i])] = suit_of(hand.cards[i]);
        }

        EXPECT_EQ(suits[14], suits[12]);
        EXPECT_EQ(suits[13], suits[11]);
        EXPECT_NE(suits[14], suits[13]);
    }

    EXPECT_EQ(plo::range_size(Game::PLO4, board, "AKQJ&pattern=a?a?"), 64u);
    EXPECT_EQ(plo::range_size(Game::PLO4, board, "AKKQ&pattern=aabb"), 12u);
    EXPECT_EQ(plo::range_size(Game::PLO4, board, "AAKQ&pattern=aabb"), 0u);
    EXPECT_EQ(plo::range_size(Game::PLO5, board, "AKQJ9&pattern=ababc"), 24u);
    EXPECT_EQ(plo::range_size(Game::PLO6, board, "AKQJ95&pattern=abcabc"), 24u);
    EXPECT_EQ(plo::range_size(Game::PLO6, board, "AKQJ95&pattern=aa????"), 1024u);
}

TEST(OmahaRanges, RejectsInvalidSuitFilters) {
    for (auto bad : {"max-suit=", "max-suit=0", "max-suit=5", "max-suit=22", "top2=other",
                     "pattern=aa", "pattern=abcde", "pattern=abce", "pattern=aaaaa"}) {
        EXPECT_THROW(plo::range_size(Game::PLO4, board, bad), std::invalid_argument) << bad;
    }
}

TEST(OmahaRanges, RemovesImpossibleDeals) {
    Spot spot{board, {"AsAh3h4h,JsJh3h4h", "AsKh7d9h"}, 100, 100, {100}};
    spot.game = Game::PLO4;

    plo::Deals deals(spot);
    ASSERT_TRUE(deals.hands[0].size() == 1 && deals.hands[0][0].name() == "JsJh3h4h")
        << "Remove hands blocking the entire opposing range";

    spot.ranges[0] = "AsAh3h4h";
    EXPECT_THROW(solve(spot, 1), std::invalid_argument);
}

TEST(OmahaRanges, RejectsOversizedSolveBeforeExpansion) {
    Spot spot{board, {"all", "all"}, 100, 100, {100}};
    spot.game = Game::PLO6;
    EXPECT_THROW(solve(spot, 1), std::invalid_argument);
}

// Independently enumerate all five-card sets and reject illegal selections.
HandRank reference_rank(const plo::Hand& hand, std::string_view community) {
    HandRank best = 0;
    const unsigned holes = (1U << hand.count) - 1;

    for (unsigned set = 0; set < (1U << (hand.count + 5)); set++) {
        if (std::popcount(set) != 5 || std::popcount(set & holes) != 2) continue;

        std::array<CardId, 5> five;
        int n = 0;

        for (int i = 0; i < hand.count + 5; i++) {
            if (!(set & (1U << i))) continue;

            five[n++] = i < hand.count ? hand.cards[i]
                                       : parse_card(community.substr(2 * (i - hand.count), 2));
        }

        best = std::max(best, evaluate_five(five));
    }

    return best;
}

class Omaha : public testing::TestWithParam<Game> {};

TEST_P(Omaha, ExactlyTwoHoleCards) {
    const auto game = GetParam();

    auto rank = [=](std::string text) {
        text.resize(2 * plo::hole_count(game));
        return plo::parse_range(game, "AcKcQcJcTc", text).front().rank;
    };

    // The royal on the board cannot play. One club cannot make a flush.
    EXPECT_GT(rank("2s3s9c8c4s5s"), rank("2d3d9d8d4d5d")) << "Straight flush beats straight";
    EXPECT_EQ(rank("2s3s9c8d4s5s"), rank("2d3d9d8d4d5d")) << "One club only";

    std::string low_cards = "2s3s4s5s";
    low_cards.resize(2 * (plo::hole_count(game) - 2));

    EXPECT_EQ(rank(low_cards + "9c8c"), rank("9c8c" + low_cards)) << "Last two cards can play";
}

TEST(OmahaBlockers, TwoSharedCardsRemoveTheOpponentWeightOnce) {
    Spot spot{board, {"AsKsThTd,AhKhTsTh", "AsKsQhJh:0.25,9c9d7h3s:0.125"}, 100, 100, {100}};
    spot.game = Game::PLO4;
    plo::Deals deals(spot);
    plo::Deals::Scratch scratch;
    std::vector<double> values(2);

    // Only As, Ks and AsKs appear in both ranges. Each gets the same 0.25.
    deals.fold(Player::OOP, deals.initial[1], 1, values, scratch);
    EXPECT_EQ(scratch.total_weight, 0.375);
    EXPECT_EQ(scratch.weight_by_subset, std::vector<double>(3, 0.25));

    // Both full houses beat both opponent hands. The second opponent is
    // always available, so its contribution stays 80 * 0.125 = 10 chips.
    deals.showdown(Player::OOP, deals.initial[1], 80, values, scratch);
    for (size_t i = 0; i < values.size(); i++) {
        const bool blocks = deals.hands[0][i].name() == "AsKsThTd";
        EXPECT_EQ(values[i], blocks ? 10 : 30);
    }
}

void check_blockers_against_enumeration(const Spot& spot) {
    plo::Deals deals(spot);

    for (int p : {0, 1}) {
        const auto player = p == 0 ? Player::OOP : Player::IP;
        const auto& own = deals.hands[p];
        const auto& opponents = deals.hands[1 - p];
        std::vector<double> fold(own.size()), showdown(own.size());
        auto reach = deals.initial[1 - p];

        for (size_t j = 0; j < reach.size(); j++) {
            reach[j] *= (j % 4) / 3.0;
        }

        plo::Deals::Scratch scratch;
        deals.fold(player, reach, -40, fold, scratch);
        deals.showdown(player, reach, 60, showdown, scratch);
        double normalizer = 0;

        for (size_t i = 0; i < own.size(); i++) {
            SCOPED_TRACE(own[i].name());
            EXPECT_EQ(own[i].rank, reference_rank(own[i], spot.board)) << "Wrong Omaha rank";
            double weight = 0;
            double value = 0;

            for (size_t j = 0; j < opponents.size(); j++) {
                if (own[i].mask() & opponents[j].mask()) continue;

                normalizer += own[i].weight * opponents[j].weight;
                weight += reach[j];

                if (own[i].rank > opponents[j].rank) value += reach[j];
                if (own[i].rank < opponents[j].rank) value -= reach[j];
            }

            EXPECT_NEAR(fold[i], -40 * weight, 1e-8);
            EXPECT_NEAR(showdown[i], 60 * value, 1e-8);
        }

        EXPECT_NEAR(deals.normalizer, normalizer, 1e-8);
    }
}

TEST_P(Omaha, BlockersMatchEnumeration) {
    const auto game = GetParam();

    // Every possible overlap with the first combo, including identical hands.
    const int k = plo::hole_count(game);
    auto combo = [k](std::string cards) { return cards.substr(0, 2 * k); };
    auto a = combo("AsAhKsKhJsJh");
    auto b = combo("AcAdKcKdJcJd");
    auto c = combo("QsQh9c7c3c3d");

    Spot spot{board, {a + ":0.6," + c + "," + combo("4s5s8h8c4d5h"), ""}, 100, 100, {100}};
    spot.game = game;

    for (int shared = 0; shared <= k; shared++) {
        if (shared) spot.ranges[1] += ',';

        spot.ranges[1] += a.substr(0, 2 * shared) + b.substr(2 * shared) + ":0.7";
    }

    spot.ranges[1] += "," + combo("6c6d8dTsQdQc") + "," + c;
    check_blockers_against_enumeration(spot);
}

TEST_P(Omaha, FullSubsetRowsMatchEnumeration) {
    // Identical ranges retain all 15, 31 or 63 IDs per hand. This exercises
    // short rows, full groups of eight and the odd/even remainder loops.
    const auto game = GetParam();
    const int k = plo::hole_count(game);
    std::string range;
    for (std::string hand : {"AsAhKsKhJsJh", "AcAdKcKdJcJd", "QsQh9c7c3c3d", "4s5s8h8c4d5h",
                             "6c6d8dTsQdQc", "AsAh9c7c3c3d"}) {
        if (!range.empty()) range += ',';
        range += hand.substr(0, 2 * k);
    }

    Spot spot{board, {range, range}, 100, 100, {100}};
    spot.game = game;
    check_blockers_against_enumeration(spot);
}

TEST(OmahaExecution, LongIterationLimitPreservesEarlyFp32Averages) {
    const Spot spot{board, {"QsQh3c4c", "AsAh3h4h,JsJh3h4h"}, 100, 100, {100}, {}, Game::PLO4};
    SolveConfig config{.max_iterations = 50,
                       .target_exploitability = 10.,
                       .evaluation_interval = 50,
                       .fp32 = true};
    for (double gamma : {6., 8.}) {
        config.averaging_exponent = gamma;
        config.max_iterations = 50;
        const auto reference = solve(spot, config);

        // The raw sum of weights at this limit would overflow a float.
        config.max_iterations = 1'000'000;
        const auto scaled = solve(spot, config);
        ASSERT_EQ(scaled.iterations, 50);
        EXPECT_EQ(scaled.oop_ev, reference.oop_ev);
        EXPECT_EQ(scaled.exploitability, reference.exploitability);
    }

    config.averaging_exponent = 1000;
    EXPECT_THROW(solve(spot, config), std::invalid_argument);
}

TEST(OmahaExecution, ThreadCountPreservesEveryDecision) {
    Spot spot{"AcKd8c7h2c",
              {"KcQcQsJd9d5s,AhAdTs9s6h4d,KcJsTd9d6s5s:0.5",
               "KcJcAsQd9h4s,QcTcKhKs6d4h,AsQhJhTh9h3d,AsKsTs8s3c5c,AdAhQdJs5d4c"},
              100,
              400,
              standard_bets(100, 400, Game::PLO6)};
    spot.game = Game::PLO6;
    SolveConfig config;
    config.max_iterations = 50;
    config.algorithm = Algorithm::DCFR;

    const auto serial = solve(spot, config);

    for (size_t threads : {2, 4, 12}) {
        config.threads = threads;
        const auto parallel = solve(spot, config);

        EXPECT_EQ(parallel.stats.threads, std::min(threads, spot.bets.size() + 1));
        EXPECT_EQ(serial.oop_ev, parallel.oop_ev);
        EXPECT_EQ(serial.exploitability, parallel.exploitability);
        ASSERT_EQ(serial.strategies.size(), parallel.strategies.size());

        for (size_t i = 0; i < serial.strategies.size(); i++) {
            const auto& a = serial.strategies[i];
            const auto& b = parallel.strategies[i];

            SCOPED_TRACE(a.history);
            EXPECT_EQ(a.history, b.history);
            EXPECT_EQ(a.hands, b.hands);
            EXPECT_EQ(a.actions, b.actions);
            EXPECT_EQ(a.probabilities, b.probabilities);
        }
    }

    config.threads = 0;
    EXPECT_THROW(solve(spot, config), std::invalid_argument);
}

TEST(OmahaExecution, SuitGroupingRequiresBothWeightedRanges) {
    // The board permits swapping hearts and spades. A given hero blocks
    // just one of the two suited versions of the opponent's first hand.
    Spot spot{"AcKc8d7d2c",
              {"AsKsQsJs,AhKhQhJh,9c9d6c6d", "AsTs9s8s,AhTh9h8h,5d4d3d2d"},
              100,
              400,
              {50, 100}};
    spot.game = Game::PLO4;
    SolveConfig config;
    config.max_iterations = 10;
    const auto full = solve(spot, config);

    config.threads = 3;
    config.suit_isomorphism = true;
    const auto reduced = solve(spot, config);

    EXPECT_EQ(reduced.stats.policy_rows[0], 2u);
    EXPECT_EQ(reduced.stats.policy_rows[1], 2u);
    EXPECT_NEAR(reduced.oop_ev, full.oop_ev, 1e-9);
    EXPECT_NEAR(reduced.exploitability, full.exploitability, 1e-9);
    ASSERT_EQ(reduced.strategies.size(), full.strategies.size());

    for (size_t i = 0; i < full.strategies.size(); i++) {
        const auto& a = full.strategies[i];
        const auto& b = reduced.strategies[i];

        ASSERT_EQ(a.hands, b.hands);
        ASSERT_EQ(a.actions, b.actions);

        for (size_t action = 0; action < a.actions.size(); action++) {
            ASSERT_EQ(b.probabilities[action].size(), a.hands.size());

            for (size_t h = 0; h < a.hands.size(); h++) {
                EXPECT_NEAR(a.probabilities[action][h], b.probabilities[action][h], 1e-9);
            }
        }
    }

    spot.ranges[1] = "AsTs9s8s,AhTh9h8h:0.9,5d4d3d2d";
    const auto asymmetric = solve(spot, config);
    EXPECT_EQ(asymmetric.stats.policy_rows, asymmetric.stats.hands);
}

TEST(OmahaExecution, CanonicalBoardAcrossDifferentRiverSpots) {
    Spot first{"AcKd8c7h2c", {"rundown&ss", "rundown&ts"}, 100, 100, {100}};
    first.game = Game::PLO6;
    auto second = first;
    second.board = "AdKc8d7s2d";
    auto different_bet = second;
    different_bet.bets = {50};

    SolveConfig config;
    config.suit_isomorphism = true;
    config.collect_strategies = false;
    config.max_iterations = 3;

    const auto a = solve(first, config);
    const auto b = solve(second, config);
    EXPECT_EQ(a.stats.canonical_board, first.board);
    EXPECT_EQ(a.stats.canonical_board, b.stats.canonical_board);
    EXPECT_EQ(a.stats.policy_rows, a.stats.hands);
    EXPECT_EQ(a.oop_ev, b.oop_ev);
    EXPECT_EQ(a.exploitability, b.exploitability);

    int checkpoints = 0;
    config.evaluation_interval = config.max_iterations;
    config.on_progress = [&](const Progress&) { checkpoints++; };
    const auto results = solve_batch(std::array{first, different_bet, second}, config);
    ASSERT_EQ(results.size(), 3u);
    EXPECT_EQ(checkpoints, 2);
    EXPECT_FALSE(results[0].stats.reused);
    EXPECT_FALSE(results[1].stats.reused);
    EXPECT_TRUE(results[2].stats.reused);
    EXPECT_EQ(results[2].oop_ev, a.oop_ev);
    EXPECT_TRUE(results[2].strategies.empty());
}

TEST(OmahaExecution, AllSuitPermutationsRestoreWeightedCombosAndActions) {
    // Hearts and spades can be swapped on this board. IP's weights break
    // the tie. AsAh5dQd conflicts with every IP hand and must stay omitted.
    Spot spot{"AcKc8d7d2c",
              {"AsKsQsJs,AhKhQhJh,9c9d6c6d,AsAh5dQd", "AsTs9s8s,AhTh9h8h:0.75,5d4d3d2d"},
              100,
              100,
              {50}};
    spot.game = Game::PLO4;

    std::vector<Spot> spots;
    std::string suits = "cdhs";
    do {
        auto renamed = spot;
        for (auto* text : {&renamed.board, &renamed.ranges[0], &renamed.ranges[1]}) {
            for (char& ch : *text) {
                const auto index = card_suits.find(ch);
                if (index != card_suits.npos) ch = suits[index];
            }
        }
        spots.push_back(renamed);
    } while (std::ranges::next_permutation(suits).found);

    auto changed = spot;
    changed.ranges[1] = "AsTs9s8s,AhTh9h8h:0.5,5d4d3d2d";
    spots.push_back(changed);

    SolveConfig config;
    config.suit_isomorphism = true;
    config.max_iterations = 5;
    const auto results = solve_batch(spots, config);
    ASSERT_EQ(results.size(), 25u);

    config.suit_isomorphism = false;
    for (size_t i = 0; i < spots.size(); i++) {
        SCOPED_TRACE(i);
        const auto& actual = results[i];
        EXPECT_EQ(actual.stats.reused, i > 0 && i < 24);
        EXPECT_EQ(actual.stats.hands[0], 3u);
        EXPECT_EQ(actual.stats.policy_rows, actual.stats.hands);

        const auto expected = solve(spots[i], config);
        EXPECT_NEAR(actual.oop_ev, expected.oop_ev, 1e-9);
        ASSERT_EQ(actual.strategies.size(), expected.strategies.size());
        for (size_t j = 0; j < expected.strategies.size(); j++) {
            const auto& a = actual.strategies[j];
            const auto& b = expected.strategies[j];
            ASSERT_EQ(a.hands, b.hands);
            ASSERT_EQ(a.actions, b.actions);
            for (size_t action = 0; action < a.actions.size(); action++) {
                for (size_t h = 0; h < a.hands.size(); h++)
                    EXPECT_NEAR(a.probabilities[action][h], b.probabilities[action][h], 1e-9);
            }
        }
    }
}

TEST(OmahaExecution, SparseLeavesAgreeWithDenseSweeps) {
    Spot spot{board,
              {"AsAh3h4h,JsJh3h4h", "AsKh7d9h,QsQh3c4c,AcAd3s4s,JsJh5d5h,7s9s5c4d"},
              100,
              100,
              {100}};
    spot.game = Game::PLO4;
    SolveConfig config;
    config.sparse_reach = false;
    plo::Deals dense(spot, config);
    config.sparse_reach = true;
    plo::Deals sparse(spot, config);
    plo::Deals::Scratch scratch;

    for (int count = 0; count <= 5; count++) {
        std::vector<double> reach(5);
        for (int i = 0; i < count; i++)
            reach[i] = (i + 1) * 1e-25;

        std::vector<double> actual(2), expected(2);
        dense.fold(Player::OOP, reach, 25, expected, scratch);
        sparse.fold(Player::OOP, reach, 25, actual, scratch);

        for (int i : {0, 1})
            EXPECT_NEAR(actual[i], expected[i], 1e-36);

        dense.showdown(Player::OOP, reach, 100, expected, scratch);
        sparse.showdown(Player::OOP, reach, 100, actual, scratch);

        for (int i : {0, 1})
            EXPECT_NEAR(actual[i], expected[i], 1e-36);
    }
}

TEST(PotLimit, BetsAndRepots) {
    const auto game = Game::PLO4;
    EXPECT_EQ(standard_bets(100, 400, game), (std::vector<int>{25, 33, 50, 67, 75, 100}))
        << "Opening bets capped at pot";
    EXPECT_EQ(standard_bets(100, 52, game), (std::vector<int>{25, 33, 52})) << "Merge near all-ins";

    Spot spot{board, {"QsQh3c4c", "AsAh3h4h,JsJh3h4h"}, 100, 1000, {50}};
    spot.game = game;
    auto result = solve(spot, 1);

    auto actions = [&](std::string_view history) {
        for (const auto& strategy : result.strategies) {
            if (strategy.history == history) return strategy.actions;
        }

        throw std::runtime_error("Missing decision");
    };

    using Menu = std::vector<std::string>;
    EXPECT_EQ(actions("root/bet-50"), (Menu{"fold", "call", "raise-to-100", "raise-to-125",
                                            "raise-to-150", "raise-to-200", "raise-to-250"}))
        << "IP raise sizes";
    EXPECT_EQ(actions("root/check/bet-50"), (Menu{"fold", "call", "raise-to-250"}))
        << "Check-raise";
    EXPECT_EQ(actions("root/bet-50/raise-to-250"), (Menu{"fold", "call", "raise-to-850"}))
        << "Repot";
    EXPECT_EQ(actions("root/bet-50/raise-to-250/raise-to-850"),
              (Menu{"fold", "call", "raise-to-1000"}))
        << "Short all-in";
    EXPECT_EQ(actions("root/bet-50/raise-to-250/raise-to-850/raise-to-1000"),
              (Menu{"fold", "call"}))
        << "No raising an all-in";

    spot.stack = 101;
    spot.bets = {100};
    result = solve(spot, 1);
    EXPECT_EQ(actions("root"), (Menu{"check", "bet-100"})) << "Cannot round over pot";

    spot.stack = 405;
    result = solve(spot, 1);
    EXPECT_EQ(actions("root/bet-100"), (Menu{"fold", "call", "raise-to-200", "raise-to-250",
                                             "raise-to-300", "raise-to-400"}))
        << "Cannot jam over pot";
    spot.bets = {101};
    EXPECT_THROW(solve(spot, 1), std::invalid_argument);
}

TEST_P(Omaha, BluffCatcherEquilibrium) {
    const auto game = GetParam();
    const auto length = 2 * plo::hole_count(game);
    auto combo = [=](std::string text) { return text.substr(0, length); };

    Spot spot{board,
              {combo("QsQh3c4c5s3d"), combo("AsAh3h4h5d3s") + "," + combo("JsJh3h4h5d3s")},
              100,
              100,
              {100}};
    spot.game = game;

    auto result = solve(spot, 10000);
    EXPECT_NEAR(result.oop_ev, 25, 0.02);
    EXPECT_NEAR(result.exploitability, 0, 0.02);
}

INSTANTIATE_TEST_SUITE_P(Variants, Omaha, testing::Values(Game::PLO4, Game::PLO5, Game::PLO6),
                         [](const testing::TestParamInfo<Game>& info) {
                             return "PLO" + std::to_string(plo::hole_count(info.param));
                         });

}  // namespace

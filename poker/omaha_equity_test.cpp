// Check cached Omaha ranks and weighted equities against direct five-card enumeration.

#include "omaha_equity.hpp"
#include "omaha_cards.hpp"
#include "omaha_ranks.hpp"

#include <gtest/gtest.h>
#include <algorithm>
#include <numeric>
#include <stdexcept>

namespace {

using namespace river;

std::array<plo::Range, 2> sample(Game game, const std::string& flop) {
    const int length = 2 * plo::hole_count(game);
    auto hand = [length](std::string cards) { return cards.substr(0, length); };

    return {
        plo::parse_range(game, flop, hand("AsKsAd5d4cKc") + ":0.3," + hand("2h2s3h3d7h6s")),
        plo::parse_range(game, flop, hand("AcAhKdKh9s9d") + "," + hand("AsJhTh9c7c6c") + ":0.8")};
}

TEST(FlopRanks, AllRunoutsMatchSingleBoardEvaluation) {
    for (const std::string flop : {"QsJsTs", "2c2d8h", "Qc7s8c", "3c4s5h"}) {
        for (Game game : {Game::PLO4, Game::PLO5, Game::PLO6}) {
            const auto hands = sample(game, flop);
            const plo::FlopRanks cache(flop, hands);
            size_t columns = 0;
            const auto used = plo::Board(flop).used;
            for (CardId t = 0; t < deck_size; ++t) {
                if (used & (1ULL << t)) continue;
                for (CardId r = t + 1; r < deck_size; ++r) {
                    if (used & (1ULL << r)) continue;
                    const auto k = cache.columns[t][r];
                    ASSERT_EQ(k, cache.columns[r][t]);
                    ASSERT_EQ(k, columns++);

                    plo::Board board(flop + card_name(t) + card_name(r));
                    for (int p : {0, 1}) {
                        for (size_t h = 0; h < hands[p].size(); ++h) {
                            const auto& hand = hands[p][h];
                            const auto expected =
                                (hand.mask() & board.used) ? 0 : board.evaluate(hand);
                            ASSERT_EQ(cache.rows[p][h][k], expected)
                                << hand.name() << " on " << flop << card_name(t) << card_name(r);
                        }
                    }
                }
            }
            EXPECT_EQ(columns, cache.runout_count);
        }
    }
}

TEST(FlopRanks, FlushRequiresTwoMatchingHoleCardsAndCanLoseToFullHouse) {
    const auto left = plo::parse_range(Game::PLO4, "QcJcTc", "AcKc2d3d,AcKh2d3d");
    const auto right = plo::parse_range(Game::PLO4, "QcJcTc", "AhAs9c8d,AhAs9c7c");
    const plo::FlopRanks cache("QcJcTc", {left, right});

    const auto unpaired = cache.columns[parse_card("4c")][parse_card("6s")];
    const auto paired = cache.columns[parse_card("Ad")][parse_card("Qd")];
    for (size_t i = 0; i < left.size(); ++i) {
        const bool suited = left[i].mask() & (1ULL << parse_card("Kc"));
        EXPECT_EQ(cache.rows[0][i][unpaired] >> 20, suited ? 8 : 4);
        EXPECT_EQ(cache.rows[1][i][paired] >> 20, 6);
    }
}

TEST(FlopRanks, AceCanBeLowInAStraightFlush) {
    const auto left = plo::parse_range(Game::PLO4, "3s4s5s", "As2sKcKd");
    const auto right = plo::parse_range(Game::PLO4, "3s4s5s", "Ah2dQcQd");
    const plo::FlopRanks cache("3s4s5s", {left, right});
    const auto column = cache.columns[parse_card("9s")][parse_card("Js")];
    EXPECT_EQ(cache.rows[0][0][column],
              evaluate_five({parse_card("As"), parse_card("2s"), parse_card("3s"), parse_card("4s"),
                             parse_card("5s")}));
    EXPECT_GT(cache.rows[0][0][column], cache.rows[1][0][column]);
}

TEST(FlopEquity, RankFeaturesExcludeBlockedDrawsAndDecodeTheLeadingRank) {
    plo::FlopRanks::Row row{};
    EXPECT_THROW(plo::rank_features(row), std::invalid_argument);

    row[0] = evaluate_five(
        {parse_card("As"), parse_card("2s"), parse_card("3s"), parse_card("4s"), parse_card("5s")});
    row[1] = evaluate_five(
        {parse_card("8s"), parse_card("8h"), parse_card("Ad"), parse_card("Kh"), parse_card("2c")});
    row[2] = evaluate_five(
        {parse_card("As"), parse_card("Ah"), parse_card("8d"), parse_card("Kh"), parse_card("2c")});
    const auto features = plo::rank_features(row);
    EXPECT_DOUBLE_EQ(features[8], 1.0 / 3);
    EXPECT_DOUBLE_EQ(features[1], 2.0 / 3);
    EXPECT_DOUBLE_EQ(features[9 + 8], 3.0 / 36);   // Five-high straight flush
    EXPECT_DOUBLE_EQ(features[9 + 1], 18.0 / 36);  // Pair of eights and pair of aces
    std::ranges::reverse(row);
    EXPECT_EQ(plo::rank_features(row), features);
}

TEST(FlopEquity, OptionalRankTablesPreserveThePhysicalHandOrder) {
    plo::FlopRanks::Table exported;
    for (auto game : {Game::PLO4, Game::PLO5, Game::PLO6}) {
        const auto hands = sample(game, "Qc7s8c");
        const auto result = plo::flop_equity("Qc7s8c", hands, &exported);
        EXPECT_EQ(exported, plo::FlopRanks("Qc7s8c", hands).rows);
        const int remaining = 49 - plo::hole_count(game);
        for (int p : {0, 1}) {
            ASSERT_EQ(exported[p].size(), result[p].size());
            for (const auto& row : exported[p]) {
                EXPECT_EQ(std::ranges::count_if(row, [](int r) { return r != 0; }),
                          remaining * (remaining - 1) / 2);
                const auto x = plo::rank_features(row);
                EXPECT_NEAR(std::accumulate(x.begin(), x.begin() + 9, 0.), 1., 1e-12);
            }
        }
    }
}

TEST(FlopEquity, WeightsBlockersAndBothTurnOrders) {
    const std::string flop = "Qc7s8c";
    for (const auto game : {Game::PLO4, Game::PLO5, Game::PLO6}) {
        const auto hands = sample(game, flop);
        const auto result = plo::flop_equity(flop, hands);
        const auto used = plo::Board(flop).used;

        double total = 0;
        for (int p : {0, 1}) {
            double mass = 0;
            for (size_t i = 0; i < hands[p].size(); ++i) {
                const auto& hand = hands[p][i];
                double score = 0, weight = 0;
                for (CardId t = 0; t < deck_size; ++t) {
                    for (CardId r = t + 1; r < deck_size; ++r) {
                        const auto drawn = (1ULL << t) | (1ULL << r);
                        if (drawn & (used | hand.mask())) continue;
                        plo::Board board(flop + card_name(t) + card_name(r));
                        const auto hero = board.evaluate(hand);
                        for (const auto& other : hands[1 - p]) {
                            if (other.mask() & (drawn | hand.mask())) continue;
                            const auto opponent = board.evaluate(other);
                            score += other.weight * (hero > opponent    ? 1
                                                     : hero == opponent ? .5
                                                                        : 0);
                            weight += other.weight;
                        }
                    }
                }

                const auto& row = result[p][i];
                EXPECT_NEAR(row.matchup.mean, score / weight, 1e-12);
                EXPECT_NEAR(row.turn.mean, score / weight, 1e-12);
                total += row.mass * row.matchup.mean;
                mass += row.mass;
            }
            EXPECT_NEAR(mass, 1, 1e-14);
        }
        EXPECT_NEAR(total, 1, 1e-14);
    }
}

TEST(FlopEquity, SplitsTiesAndSkipsHandsWithoutAnOpponent) {
    const auto left = plo::parse_range(Game::PLO4, "2c3d4h", "AsKhQdJc,AcKhQdJc");
    const auto right = plo::parse_range(Game::PLO4, "2c3d4h", "AcKsQhJd");
    const auto rows = plo::flop_equity("2c3d4h", {left, right});
    for (size_t i = 0; i < left.size(); ++i) {
        const bool blocked = left[i].mask() & right.front().mask();
        EXPECT_EQ(rows[0][i].mass, blocked ? 0 : 1);
        EXPECT_EQ(rows[0][i].matchup.mean, blocked ? 0 : .5);
    }

    EXPECT_EQ(rows[1][0].turn.mean, .5);
    EXPECT_EQ(rows[1][0].turn.deviation, 0);
    EXPECT_EQ(rows[1][0].opponent.mean, .5);
    EXPECT_THROW(plo::flop_equity("2c3d4h", {right, right}), std::invalid_argument);
    EXPECT_THROW(plo::flop_equity("Ac3d4h", {left, right}), std::invalid_argument);
}

}  // namespace

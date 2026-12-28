// Compare Hold'em showdown sweeps against explicit enumeration of disjoint hand pairs.

#include "showdown.hpp"

#include <gtest/gtest.h>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>

namespace {

using namespace river;

double reference(const Hand& hero, const Range& opponents, const std::vector<double>& reach) {
    double expected = 0;

    for (size_t j = 0; j < opponents.size(); j++) {
        const Hand& other = opponents[j];

        if (hero.first == other.first || hero.first == other.second || hero.second == other.first ||
            hero.second == other.second) {
            continue;
        }

        if (hero.rank > other.rank) expected += reach[j];
        if (hero.rank < other.rank) expected -= reach[j];
    }

    return expected;
}

void verify(const Range& own, const Range& opponents, const std::vector<double>& reach) {
    constexpr double stake = 37.5;
    std::vector<double> values(own.size(), 123);

    showdown(own, opponents, reach, stake, values);

    for (size_t i = 0; i < own.size(); i++) {
        const double expected = reference(own[i], opponents, reach) * stake;

        EXPECT_LT(std::abs(values[i] - expected), 1e-8) << own[i].name();
    }
}

void compare(const Range& own, const Range& opponents, std::mt19937& random) {
    std::vector<double> reach(opponents.size());

    for (double& weight : reach) {
        weight = random() % 4 == 0 ? 0 : std::generate_canonical<double, 32>(random);
    }

    verify(own, opponents, reach);
}

TEST(Showdown, SparseReach) {
    constexpr auto board = "2c4d6h8sTc";
    const auto own = parse_range(board, "JsJh,QsQh,KsKh,AsAh");
    const auto opponents = parse_range(board, "Qs8d,JsJh,QsQh,AsAh");

    verify(own, opponents, {0, 0, 0, 0});
    verify(own, opponents, {0.75, 0, 0, 0.25});

    // Only exactly zero reach may be skipped.
    std::vector<double> values(own.size());
    const std::vector<double> tiny{0, 1e-25, 0, 0};

    showdown(own, opponents, tiny, 1, values);

    EXPECT_EQ(values[1], tiny[1]);
}

TEST(Showdown, RandomRangesMatchEnumeration) {
    std::mt19937 random(314159);
    std::array<CardId, deck_size> deck;
    std::iota(deck.begin(), deck.end(), 0);

    for (int trial = 0; trial < 1000; trial++) {
        std::shuffle(deck.begin(), deck.end(), random);
        std::string board;

        for (int i = 0; i < 5; i++) {
            board += card_name(deck[i]);
        }

        SCOPED_TRACE(board);

        auto sample = [&] {
            std::string combos;
            const int count = 1 + random() % 46;

            for (int i = 0; i < count; i++) {
                if (i) combos += ',';
                combos += card_name(deck[5 + i]) + card_name(deck[5 + (i + 1) % 47]);
            }

            return parse_range(board, combos);
        };

        auto first = sample();
        std::shuffle(deck.begin() + 5, deck.end(), random);
        auto second = sample();

        compare(first, second, random);
        compare(second, first, random);
    }
}

TEST(Showdown, FullRangesMatchEnumeration) {
    std::mt19937 random(314159);

    for (auto board : {"AcKcQcJcTc", "AsAdAhAc2h", "2c4d6h8sTc"}) {
        SCOPED_TRACE(board);
        auto full = parse_range(board, "all");
        compare(full, full, random);
    }
}

}  // namespace

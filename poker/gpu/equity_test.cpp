// Check persistent GPU equity against the CPU for every feature, batch boundary and hole count.

#include "../omaha_equity.hpp"

#include <cuda.h>
#include <gtest/gtest.h>
#include <algorithm>
#include <stdexcept>

namespace {

using namespace river;

CUcontext current_context() {
    CUcontext context{};
    EXPECT_EQ(cuCtxGetCurrent(&context), CUDA_SUCCESS);
    return context;
}

plo::EquitySpot fixture(Game game, std::string flop, std::string oop, std::string ip) {
    return {flop, {plo::parse_range(game, flop, oop), plo::parse_range(game, flop, ip)}};
}

void check_distribution(const plo::EquityDistribution& actual,
                        const plo::EquityDistribution& expected) {
    EXPECT_EQ(actual.mean, expected.mean);
    EXPECT_EQ(actual.deviation, expected.deviation);
    EXPECT_EQ(actual.below_quarter, expected.below_quarter);
    EXPECT_EQ(actual.above_three_quarters, expected.above_three_quarters);
}

void check_rows(const plo::EquityResult& actual, const plo::EquityResult& expected) {
    for (int seat : {0, 1}) {
        ASSERT_EQ(actual[seat].size(), expected[seat].size());
        for (size_t i = 0; i < actual[seat].size(); ++i) {
            const auto& a = actual[seat][i];
            const auto& b = expected[seat][i];
            EXPECT_EQ(a.mass, b.mass);
            check_distribution(a.matchup, b.matchup);
            check_distribution(a.turn, b.turn);
            check_distribution(a.opponent, b.opponent);
        }
    }
}

TEST(GpuEquity, MixedBatchesRestoreContextAndKeepNoOldResults) {
    ASSERT_EQ(cuInit(0), CUDA_SUCCESS);
    const auto caller = current_context();
    std::vector<plo::EquitySpot> examples{
        fixture(Game::PLO4, "2c3d4h", "AsKhQdJc,AcKhQdJc", "AcKsQhJd"),
        fixture(Game::PLO5, "QcJcTc", "AcKc2d3d4d,AcKh2d3d4s:0.31", "AhAs9c7cTh,AhAs9c8dTh:0.11"),
        fixture(Game::PLO6, "Qc7s8c", "AsKsAd5d4cKc,AcKdJhTs4s3s:0.1",
                "QdJsTc9h8s6d,QhJcTs9c8h6h:0.42,AcKdQsQh4d3c")};
    std::vector<plo::EquityResult> expected;
    for (const auto& spot : examples)
        expected.push_back(plo::flop_equity(spot.flop, spot.ranges));

    {
        plo::GpuEquity evaluator(3);
        EXPECT_EQ(current_context(), caller);
        EXPECT_TRUE(evaluator.evaluate({}).empty());

        std::vector<plo::EquitySpot> many;
        for (int i = 0; i < 131; ++i)
            many.push_back(examples[i % examples.size()]);
        std::vector<plo::FlopRanks::Table> tables(many.size());
        EXPECT_THROW(evaluator.evaluate(examples, tables), std::invalid_argument);
        const auto result = evaluator.evaluate(many, tables);
        ASSERT_EQ(result.size(), many.size());
        std::vector<plo::FlopRanks::Table> reference;
        for (const auto& spot : examples)
            reference.push_back(plo::FlopRanks(spot.flop, spot.ranges).rows);
        for (size_t i = 0; i < many.size(); ++i) {
            check_rows(result[i], expected[i % expected.size()]);
            ASSERT_EQ(tables[i], reference[i % reference.size()]) << "spot " << i;
        }

        many.resize(1);
        many[0].ranges[0] = many[0].ranges[1];
        EXPECT_THROW(evaluator.evaluate(many), std::invalid_argument);
        EXPECT_EQ(current_context(), caller);
        many[0] = examples.back();
        check_rows(evaluator.evaluate(many).front(), expected.back());
        EXPECT_EQ(current_context(), caller);
    }
    EXPECT_EQ(current_context(), caller);
}

TEST(GpuEquity, SplitOneWideFlopWithoutLosingOrReorderingMatchups) {
    // These two sets of ranks are disjoint, so every matchup is legal.
    auto wide = fixture(Game::PLO4, "2c2h3s", "AKQJ,AKQT", "9876,9875");
    ASSERT_GT(wide.ranges[0].size() * wide.ranges[1].size(), 131072u);
    plo::GpuEquity evaluator;
    const auto result = evaluator.evaluate(std::span(&wide, 1));
    check_rows(result.front(), plo::flop_equity(wide.flop, wide.ranges));
}

}  // namespace

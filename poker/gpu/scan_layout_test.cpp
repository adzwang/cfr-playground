// Check GPU blocker list addresses, warp tails and rank order without requiring CUDA.

#include "scan_layout.hpp"

#include <gtest/gtest.h>

namespace {
using namespace river::plo;

TEST(ScanLayout, CompactIndicesCoverBothSignedPrefixesAndUnsignedColumns) {
    ScanLayout layout;
    std::array<BlockerList, 2> lists{{{32766}, {1}}};
    layout.build(lists);
    EXPECT_EQ(layout.query_format(65536), QueryFormat::Compact);
    EXPECT_EQ(layout.query_format(65537), QueryFormat::Wide);

    // Both lists fit individually, but the last prefix slot is one-based.
    lists[1].count++;
    layout.build(lists);
    EXPECT_EQ(layout.query_format(1), QueryFormat::Packed);
    layout.entries = PackedQuery::limit;
    EXPECT_EQ(layout.query_format(65536), QueryFormat::Packed);
    EXPECT_EQ(layout.query_format(65537), QueryFormat::Wide);
    layout.entries++;
    EXPECT_EQ(layout.query_format(1), QueryFormat::Wide);
}

TEST(ScanLayout, PackedIndicesShareOneSignEvenWhenBoundariesAreZero) {
    constexpr int last = PackedQuery::limit;
    for (Query query : {Query{0, 0, -last}, Query{0, -32768, -last}, Query{1, 32768, last},
                        Query{-last, -last, -last}, Query{last, last, last}}) {
        auto decoded = pack_query(query).unpack();
        EXPECT_EQ(decoded.weaker, query.weaker);
        EXPECT_EQ(decoded.weaker_or_tied, query.weaker_or_tied);
        EXPECT_EQ(decoded.total, query.total);
    }
}

TEST(ScanLayout, InterleavesOnlyEqualLengthsAndPacksPartialWarps) {
    // Empty lists still have a subset ID but need no GPU descriptor.
    std::vector<BlockerList> lists{{13}, {2}, {0}, {1}, {2}, {12}, {2}};
    ScanLayout layout;
    layout.build(lists);

    ASSERT_EQ(layout.segments.size(), 6u);
    ASSERT_EQ(layout.short_lists, 5);
    EXPECT_EQ(layout.entries, 32);
    EXPECT_EQ(lists[3].first, 0);
    constexpr std::array pairs{1, 4, 6};
    for (int lane = 0; lane < 3; lane++) {
        const auto& list = lists[pairs[lane]];
        EXPECT_EQ(list.slot(0), 1 + lane);
        EXPECT_EQ(list.slot(1), 4 + lane);
    }
    EXPECT_EQ(lists[5].first, 7);
    EXPECT_EQ(lists[5].stride, 1);
    EXPECT_EQ(layout.segments.back().long_list.begin, 19);
    EXPECT_EQ(layout.segments.back().long_list.end, 32);
}

TEST(ScanLayout, EveryRankHasOneSlotAndOneScanInRankOrder) {
    // Vary the number of lists in each bucket across warp boundaries.
    for (int width : {1, 31, 32, 33, 63, 64, 65}) {
        SCOPED_TRACE(width);
        std::vector<BlockerList> lists;
        for (int i = 0; i < width; i++) {
            for (int length = 13; length >= 0; length--)
                lists.push_back({length});
        }
        lists.push_back({97});

        ScanLayout layout;
        layout.build(lists);
        ASSERT_EQ(layout.short_lists, 12 * width);
        ASSERT_EQ(layout.segments.size(), size_t(13 * width + 1));
        ASSERT_EQ(layout.entries, 91 * width + 97);

        // Emulate the plan builder writing physical columns, then read
        // them back with the descriptors used by the CUDA scan kernel.
        std::vector<int> columns(layout.entries, -1);
        int rank = 0;
        for (const auto& list : lists) {
            ASSERT_EQ(list.rank_begin, rank);
            for (int j = 0; j < list.count; j++) {
                const int slot = list.slot(j);
                ASSERT_GE(slot, 0);
                ASSERT_LT(slot, layout.entries);
                ASSERT_EQ(columns[slot], -1);
                columns[slot] = rank++;
            }
        }

        for (int i = 0; i < layout.short_lists; i++) {
            const auto row = layout.segments[i].short_list;
            ASSERT_EQ(row.count, 1 + i / width);
            const int lane = (i % width) % 32;
            ASSERT_EQ(row.stride, std::min(32, width - i % width + lane));
            if (lane) {
                EXPECT_EQ(row.first, layout.segments[i - 1].short_list.first + 1);
            }
            const int first = columns.at(row.first);
            ASSERT_GE(first, 0);
            for (int j = 0; j < row.count; j++) {
                auto& column = columns.at(row.first + j * row.stride);
                ASSERT_EQ(column, first + j);
                column = -1;
            }
        }
        for (size_t i = layout.short_lists; i < layout.segments.size(); i++) {
            const auto row = layout.segments[i].long_list;
            const int first = columns.at(row.begin);
            ASSERT_GE(first, 0);
            for (int j = row.begin; j < row.end; j++) {
                ASSERT_EQ(columns.at(j), first + j - row.begin);
                columns[j] = -1;
            }
        }
        EXPECT_EQ(std::ranges::count(columns, -1), layout.entries);
    }
}
}  // namespace

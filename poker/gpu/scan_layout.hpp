// Assign GPU positions to blocker lists while keeping each list's ranks contiguous on the CPU.

#pragma once

#include "layout.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <span>
#include <vector>

namespace river::plo {

// One entry per subset, including subsets with no surviving opponent hands.
struct BlockerList {
    int count = 0;
    int rank_begin = 0;
    int first = 0;
    int stride = 1;

    int slot(int offset) const { return first + offset * stride; }
};

struct ScanLayout {
    static constexpr int short_limit = 12;
    static constexpr int warp_size = 32;

    std::vector<Segment> segments;
    int short_lists = 0;
    int entries = 0;

    // Prefix indices are signed and one-based. Reach columns are unsigned
    // and zero-based. Both bounds apply to one board and one opponent.
    bool fits_compact_indices(size_t reach_columns) const {
        return entries <= std::numeric_limits<short>::max() &&
               reach_columns <= size_t(std::numeric_limits<unsigned short>::max()) + 1;
    }

    // Each short list gets one thread. Group by length so neighbouring
    // threads do the same number of additions and read adjacent columns.
    void build(std::span<BlockerList> lists) {
        short_lists = 0;
        entries = 0;
        struct Bucket {
            int count = 0;
            int used = 0;
            int first_segment = 0;
            int first_column = 0;
        };
        std::array<Bucket, short_limit + 1> buckets{};
        int long_lists = 0;
        for (auto& list : lists) {
            list.rank_begin = entries;
            entries += list.count;
            if (list.count > short_limit)
                long_lists++;
            else if (list.count)
                buckets[list.count].count++;
        }

        int column = 0;
        for (int length = 1; length <= short_limit; length++) {
            auto& bucket = buckets[length];
            bucket.first_segment = short_lists;
            bucket.first_column = column;
            short_lists += bucket.count;
            column += bucket.count * length;
        }

        segments.resize(short_lists + long_lists);
        int next_long = short_lists;
        for (auto& list : lists) {
            if (!list.count) continue;
            if (list.count > short_limit) {
                // A whole warp scans each long list in contiguous chunks.
                list.first = column;
                list.stride = 1;
                column += list.count;
                segments[next_long++].long_list = {list.first, column};
                continue;
            }

            auto& bucket = buckets[list.count];
            const int index = bucket.used++;
            const int lane = index % warp_size;
            const int group = index - lane;
            // The last group uses only its active lanes, with no padding.
            list.first = bucket.first_column + group * list.count + lane;
            list.stride = std::min(warp_size, bucket.count - group);
            segments[bucket.first_segment + index].short_list = {
                list.first, static_cast<unsigned short>(list.count),
                static_cast<unsigned short>(list.stride)};
        }
    }
};

}  // namespace river::plo

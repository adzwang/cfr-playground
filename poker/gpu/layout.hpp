// Share the memory layout of blocker lists, rank boundaries and batch requests with NVRTC.

#pragma once

namespace river {
namespace plo {

// The first Job::short_lists segments are strided. The rest are contiguous.
union Segment {
    struct {
        int first;
        unsigned short count;
        unsigned short stride;
    } short_list;
    struct {
        int begin;
        int end;
    } long_list;
};
static_assert(sizeof(Segment) == 2 * sizeof(int), "Keep scan descriptors at two words");

// Signed, one-based indices into a terminal's inclusive prefix sums.
// Zero denotes an empty interval. Odd subsets subtract and even subsets add.
template <typename Index>
struct BlockerQuery {
    Index weaker;
    Index weaker_or_tied;
    Index total;
};

using Query = BlockerQuery<int>;
using CompactQuery = BlockerQuery<short>;
static_assert(sizeof(CompactQuery) == 6, "Store three signed 16-bit prefix indices");

// A warp reads the same lookup for adjacent hero hands. The final warp
// uses only its active lanes. One hand has at most 64 lookups in PLO6.
struct QueryRow {
    int first;
    unsigned short count;
    unsigned short stride;
};

struct Job {
    const Segment* segments;
    // Each job uses either unsigned short columns and CompactQuery,
    // or int columns and Query. The whole CUDA block uses the same width.
    const void* columns;
    const QueryRow* rows;
    const void* queries;
    int short_lists;
    int lists;
    int hands;
    int reach;
    int prefix;
    int values;
    float payoff;
    unsigned short showdown;
    unsigned short compact;
    // A showdown can also produce a fold at a separate output offset.
    int fold_values;  // -1 when there is no second output
    float fold_payoff;
};

// In PLO6 each set bit represents one physical opponent hand. These
// boundaries split the sorted opponent range into wins, ties and losses.
struct BitsetHand {
    int weaker;
    int weaker_or_tied;
    unsigned char cards[6];
};

struct BitsetJob {
    int hands;
    int opponents;
    int words;       // 32 opponents per word, rounded up
    int masks;       // First word of the 52 card masks
    int first_hand;  // First BitsetHand on this board
    int reach;
    int showdown_values;  // -1 when only a fold is requested
    int fold_values;      // -1 when only a showdown is requested
    float payoff;
    float fold_payoff;
};

// The first river decision for each seat reads a turn row through a
// river-to-turn hand map. All other decision inputs are contiguous.
struct ReachRow {
    int first;
    int parent_map;  // -1 for a contiguous row
};

// Child rows at a decision have the same width as their parent.
// Only the acting player needs new reach rows after an action.
struct Decision {
    int hands[2];
    int values[2];
    int children[2];
    int actor;
    int actions;
    int policy;  // First entry in both the regret and strategy sum arrays.
    ReachRow reach;
    int next_reach;
};

// Deals without a fused decision need a contiguous child reach row.
struct DealRow {
    ReachRow source;
    int destination;
    int hands;
};

// A chance row belongs to one parent hand. Each link leads to one
// surviving child group, with the same weight as Runouts::scatter.
struct ChanceRow {
    int value;
    int first;
    int end;
};

struct ChanceLink {
    int value;
    float probability;
};

}  // namespace plo
}  // namespace river

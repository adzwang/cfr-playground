// Share the memory layout of blocker lists, rank boundaries and batch requests with NVRTC.

#pragma once

namespace river {
namespace plo {

struct Segment {
    int begin;
    int end;
};

// Signed, one-based indices into a terminal's inclusive prefix sums.
// Zero denotes an empty interval. Odd subsets subtract and even subsets add.
struct Query {
    int weaker;
    int weaker_or_tied;
    int total;
};

struct Job {
    const Segment* segments;
    const int* columns;
    const int* offsets;
    const Query* queries;
    int short_lists;
    int lists;
    int hands;
    int reach;
    int prefix;
    int values;
    float payoff;
    int showdown;
};

// Child rows at a decision have the same width as their parent.
// Only the acting player needs new reach rows after an action.
struct Decision {
    int hands[2];
    int values[2];
    int children[2];
    int actor;
    int actions;
    int policy;
    int reach;
    int next_reach;
};

// A chance row belongs to one parent hand. Each link leads to one
// surviving child group, with the same weight as Runouts::scatter.
struct ChanceRow {
    int reach;
    int value;
    int first;
    int end;
};

struct ChanceLink {
    int reach;
    int value;
    float probability;
};

}  // namespace plo
}  // namespace river

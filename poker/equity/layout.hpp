// Share rank lookup indices and per-turn showdown counts between the CPU and CUDA.

#pragma once

namespace river {
namespace plo {
namespace equity {

constexpr int pairs = 91;
constexpr int triples = 455;
constexpr int runout_count = 1176;

struct PairScores {
    int ordinary[triples];
    int flush[triples];
};

struct HoleCards {
    unsigned long long mask;
    int first_board;
    int count;
    unsigned char pair[15];
    unsigned char suit[15];  // Zero for mixed suits, otherwise 1 through 4.
};

struct BoardTriples {
    unsigned long long drawn;
    unsigned short indices[10];  // Suit row times 455 plus the triple column.
    unsigned char first, second;
};

struct Match {
    int oop, ip;
};

// At most 40 rivers per turn in heads-up PLO4. A tie scores one half-pot.
struct Score {
    unsigned char rivers;
    unsigned char halves;
};

struct Counts {
    Score turns[52];
};

}  // namespace equity
}  // namespace plo
}  // namespace river

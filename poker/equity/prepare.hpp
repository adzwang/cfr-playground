// Prepare identical Omaha flop rank inputs and reduce exact matchup scores on either backend.

#pragma once

#include "layout.hpp"
#include "poker/omaha_equity.hpp"

namespace river::plo::equity {

using Table = std::array<PairScores, pairs>;
const Table& pair_scores();

struct Prepared {
    std::vector<BoardTriples> boards;
    std::vector<HoleCards> hands;  // OOP followed by IP, preserving physical hand order.

    Prepared(std::string_view flop, const std::array<Range, 2>& ranges);
};

// Scores are ordered by OOP hand, then IP hand, skipping incompatible pairs.
EquityResult aggregate(const std::array<Range, 2>& ranges, std::span<const Counts> scores);

}  // namespace river::plo::equity

// Compute exact check-down equity and weighted equity distributions on an Omaha flop.

#pragma once

#include "omaha.hpp"

namespace river::plo {

struct EquityDistribution {
    double mean = 0;
    double deviation = 0;
    double below_quarter = 0;
    double above_three_quarters = 0;
};

struct FlopEquity {
    double mass = 0;              // Probability of this hand among all compatible deals.
    EquityDistribution matchup;   // Equity against each compatible opposing hand.
    EquityDistribution turn;      // Equity conditional on each possible turn.
    EquityDistribution opponent;  // Opposing hands' equities against our whole range.
};

// Each seat's results follow parse_range order. Dead hands have zero mass.
// This compares all compatible hand pairs. The CFR solver only needs the rank cache.
std::array<std::vector<FlopEquity>, 2> flop_equity(std::string_view flop,
                                                   const std::array<Range, 2>& ranges);

}  // namespace river::plo

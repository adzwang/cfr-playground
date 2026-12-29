// Compute exact check-down equity and weighted equity distributions on an Omaha flop.

#pragma once

#include "omaha_ranks.hpp"

#include <memory>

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

using EquityResult = std::array<std::vector<FlopEquity>, 2>;

// Each of the nine categories contributes its frequency and the sum of
// its normalized leading ranks divided by the number of legal draws.
// These describe the hand alone, before conditioning on an opponent.
using RankFeatures = std::array<double, 18>;
RankFeatures rank_features(const FlopRanks::Row& ranks);

struct EquitySpot {
    std::string flop;
    std::array<Range, 2> ranges;
};

// Create, call and destroy on the same thread. The caller's CUDA context is
// restored after each call. Upload up to 4,096 physical hands per flop across
// both seats. Each game may use a different Omaha variant.
class GpuEquity {
public:
    explicit GpuEquity(size_t threads = 1);
    ~GpuEquity();

    GpuEquity(const GpuEquity&) = delete;
    GpuEquity& operator=(const GpuEquity&) = delete;

    // Optionally return the existing rank rows, one table per spot. With
    // an empty span the ranks stay on the device.
    std::vector<EquityResult> evaluate(std::span<const EquitySpot> spots,
                                       std::span<FlopRanks::Table> tables = {});

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

// Each seat's results follow parse_range order. Dead hands have zero mass.
// This compares all compatible hand pairs. The CFR solver only needs the rank cache.
EquityResult flop_equity(std::string_view flop, const std::array<Range, 2>& ranges,
                         FlopRanks::Table* ranks = nullptr);

}  // namespace river::plo

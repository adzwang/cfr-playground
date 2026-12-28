// Expose the Hold'em showdown sweep for sorted ranges and a terminal opponent reach vector.

#pragma once

#include "solver.hpp"

#include <span>

namespace river {

// Both ranges must be sorted weakest first. Write one counterfactual value
// per own hand using the opponent's unnormalised reach at this terminal.
void showdown(const Range& own_hands, const Range& opponent_hands,
              std::span<const double> opponent_reach, double stake, std::span<double> values);

}  // namespace river

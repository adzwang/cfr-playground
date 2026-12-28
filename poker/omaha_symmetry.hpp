// Declare suit permutations that preserve the board and both players' weighted Omaha ranges.

#pragma once

#include "omaha.hpp"

namespace river::plo {

inline constexpr SuitPermutation identity{0, 1, 2, 3};

std::uint64_t permute(std::uint64_t mask, const SuitPermutation& suits);

// Non-identity permutations preserving the public cards and both weighted ranges.
std::vector<SuitPermutation> stabiliser(std::string_view board, const std::array<Range, 2>& hands);

}  // namespace river::plo

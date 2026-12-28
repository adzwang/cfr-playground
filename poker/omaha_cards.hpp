// Declare the Omaha board evaluator and the combination counter used in range expansion.

#pragma once

#include "omaha.hpp"

namespace river::plo {

constexpr size_t combinations(int n, int k) {
    size_t result = 1;

    for (int i = 1; i <= k; i++) {
        result = result * (n + 1 - i) / i;
    }

    return result;
}

class Board {
public:
    std::uint64_t used = 0;

    explicit Board(std::string_view board);

    HandRank evaluate(const Hand& hand);

private:
    int count;
    std::array<CardId, 5> cards{};
    HandRank pairs[deck_size][deck_size]{};

    HandRank evaluate_pair(CardId a, CardId b) const;
};

}  // namespace river::plo

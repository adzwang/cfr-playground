// Convert between card names, deck indices, ranks and suits shared by Hold'em and Omaha.

#pragma once

#include <stdexcept>
#include <string>
#include <string_view>

namespace river {

// IDs run from 2c = 0 through As = 51. Each rank occupies four consecutive IDs.
using CardId = int;

inline constexpr std::string_view card_ranks = "23456789TJQKA";
inline constexpr std::string_view card_suits = "cdhs";
inline constexpr int deck_size = card_ranks.size() * card_suits.size();

constexpr CardId parse_card(std::string_view name) {
    if (name.size() != 2) {
        throw std::invalid_argument("Expected a two-character card");
    }

    auto rank = card_ranks.find(name[0]);
    auto suit = card_suits.find(name[1]);

    if (rank == card_ranks.npos || suit == card_suits.npos) {
        throw std::invalid_argument("Invalid card: " + std::string(name));
    }

    return 4 * rank + suit;
}

// Given a valid ID, return the poker rank (2 through 14) or suit index (0 through 3).
constexpr int rank_of(CardId id) {
    return id / 4 + 2;
}

constexpr int suit_of(CardId id) {
    return id % 4;
}

inline std::string card_name(CardId id) {
    if (id < 0 || id >= deck_size) {
        throw std::invalid_argument("Invalid card ID");
    }

    return {card_ranks[rank_of(id) - 2], card_suits[suit_of(id)]};
}

}  // namespace river

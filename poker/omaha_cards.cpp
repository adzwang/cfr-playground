// Validate public cards and cache ranks for Omaha's two-hole-card, three-board-card rule.

#include "omaha_cards.hpp"

#include <algorithm>
#include <bit>
#include <stdexcept>

namespace river::plo {

int hole_count(Game game) {
    switch (game) {
        case Game::PLO4:
            return 4;
        case Game::PLO5:
            return 5;
        case Game::PLO6:
            return 6;
        default:
            throw std::invalid_argument("Expected PLO4, PLO5 or PLO6");
    }
}

std::uint64_t Hand::mask() const {
    std::uint64_t result = 0;

    for (int i = 0; i < count; i++) {
        result |= 1ULL << cards[i];
    }

    return result;
}

std::string Hand::name() const {
    std::string result;

    for (int i = 0; i < count; i++) {
        result += card_name(cards[i]);
    }

    return result;
}

Board::Board(std::string_view board) {
    if (board.size() != 6 && board.size() != 8 && board.size() != 10)
        throw std::invalid_argument("Expected three, four or five board cards");
    count = board.size() / 2;

    for (int i = 0; i < count; i++) {
        cards[i] = parse_card(board.substr(2 * i, 2));
        used |= 1ULL << cards[i];
    }

    if (std::popcount(used) != count) throw std::invalid_argument("Duplicate board card");
}

HandRank Board::evaluate(const Hand& hand) {
    HandRank best = 0;

    for (int i = 1; i < hand.count; i++) {
        for (int j = 0; j < i; j++) {
            const CardId a = hand.cards[i];
            const CardId b = hand.cards[j];

            if (!pairs[a][b]) {
                pairs[a][b] = pairs[b][a] = evaluate_pair(a, b);
            }

            best = std::max(best, pairs[a][b]);
        }
    }

    return best;
}

// Exactly two hole cards and one of the board triples.
HandRank Board::evaluate_pair(CardId a, CardId b) const {
    HandRank best = 0;

    for (int i = 2; i < count; i++) {
        for (int j = 1; j < i; j++) {
            for (int k = 0; k < j; k++) {
                best = std::max(best, evaluate_five({a, b, cards[i], cards[j], cards[k]}));
            }
        }
    }

    return best;
}

}  // namespace river::plo

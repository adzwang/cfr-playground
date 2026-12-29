// Reduce Omaha runout ranking to ten board-triple lookups per hand, including suited triples.

#include "omaha_ranks.hpp"
#include "equity/prepare.hpp"
#include "omaha_cards.hpp"

#include <algorithm>
#include <stdexcept>

namespace river::plo {
namespace equity {
namespace {

constexpr int rank_count = card_ranks.size();
static_assert(pairs == combinations(rank_count + 1, 2));
static_assert(triples == combinations(rank_count + 2, 3));
static_assert(runout_count == FlopRanks::runout_count);

// Enumerate multisets in order of their largest rank. Ranks are zero-based.
int pair_index(int a, int b) {
    if (a > b) std::swap(a, b);
    return a + b * (b + 1) / 2;
}

int triple_index(int a, int b, int c) {
    if (a > c) std::swap(a, c);
    if (b > c) std::swap(b, c);
    return pair_index(a, b) + c * (c + 1) * (c + 2) / 6;
}

void set_score(PairScores& scores, int column, std::array<int, 5> ranks) {
    // Give repeated ranks distinct suits. Five copies cannot occur.
    std::array<int, card_ranks.size()> copies{};
    std::array<CardId, 5> cards;
    bool distinct = true;

    for (size_t i = 0; i < cards.size(); ++i) {
        const int rank = ranks[i];
        const int suit = copies[rank]++;
        if (suit == 4) return;
        distinct &= suit == 0;
        cards[i] = 4 * rank + suit;
    }

    if (distinct) {
        // All five are clubs. Change just one suit for the ordinary score.
        scores.flush[column] = evaluate_five(cards);
        ++cards[0];
    }

    scores.ordinary[column] = evaluate_five(cards);
}

}  // namespace

const Table& pair_scores() {
    // Construct once, using the same score encoding as the single-board evaluator.
    static const auto table = [] {
        Table scores{};
        for (int a = 0; a < rank_count; ++a) {
            for (int b = 0; b <= a; ++b) {
                auto& pair = scores[pair_index(a, b)];
                // The c, d, e loop order is exactly triple_index(c, d, e).
                int column = 0;
                for (int c = 0; c < rank_count; ++c)
                    for (int d = 0; d <= c; ++d)
                        for (int e = 0; e <= d; ++e)
                            set_score(pair, column++, {a, b, c, d, e});
            }
        }
        return scores;
    }();

    return table;
}

namespace {

BoardTriples encode_board(const std::array<CardId, 5>& cards) {
    BoardTriples board{};
    board.first = cards[3];
    board.second = cards[4];
    board.drawn = (1ULL << board.first) | (1ULL << board.second);
    int next = 0;
    for (int i = 2; i < 5; ++i) {
        for (int j = 1; j < i; ++j) {
            for (int k = 0; k < j; ++k) {
                const CardId a = cards[i], b = cards[j], c = cards[k];
                const bool suited = suit_of(a) == suit_of(b) && suit_of(b) == suit_of(c);
                const int row = suited ? 1 + suit_of(a) : 0;
                board.indices[next++] = row * triples + triple_index(a / 4, b / 4, c / 4);
            }
        }
    }
    return board;
}

HoleCards encode_hand(const Hand& hand, int count, std::uint64_t used) {
    if (hand.count != count) throw std::invalid_argument("Mixed Omaha hand sizes");
    HoleCards result{};
    for (int i = 0; i < count; ++i) {
        const CardId a = hand.cards[i];
        if (a >= deck_size) throw std::invalid_argument("Invalid hole card");
        if ((used | result.mask) & (1ULL << a))
            throw std::invalid_argument("Duplicate or blocked Omaha card");

        result.mask |= 1ULL << a;
        for (int j = 0; j < i; ++j) {
            const CardId b = hand.cards[j];
            result.pair[result.count] = pair_index(a / 4, b / 4);
            result.suit[result.count] = suit_of(a) == suit_of(b) ? 1 + suit_of(a) : 0;
            ++result.count;
        }
    }
    return result;
}

}  // namespace

Prepared::Prepared(std::string_view flop, const std::array<Range, 2>& ranges) {
    if (flop.size() != 6) throw std::invalid_argument("Expected a three-card Omaha flop");
    if (ranges[0].empty() || ranges[1].empty()) throw std::invalid_argument("Empty Omaha range");
    const int count = ranges[0].front().count;
    if (count < 4 || count > 6) throw std::invalid_argument("Expected four to six hole cards");
    const auto used = Board(flop).used;
    std::array<CardId, 5> cards{};
    for (int i = 0; i < 3; ++i)
        cards[i] = parse_card(flop.substr(2 * i, 2));

    boards.reserve(runout_count);
    for (CardId t = 0; t < deck_size; ++t) {
        if (used & (1ULL << t)) continue;
        cards[3] = t;
        for (CardId r = t + 1; r < deck_size; ++r) {
            if (used & (1ULL << r)) continue;
            cards[4] = r;
            boards.push_back(encode_board(cards));
        }
    }

    hands.reserve(ranges[0].size() + ranges[1].size());
    for (const auto& range : ranges)
        for (const auto& hand : range)
            hands.push_back(encode_hand(hand, count, used));
}

}  // namespace equity

namespace {

// Row zero is for mixed suits. The other four rows each allow one flush suit.
using HandScores = std::array<HandRank, 5 * equity::triples>;

void merge(HandRank* best, const HandRank* candidate) {
    for (int i = 0; i < equity::triples; ++i)
        best[i] = std::max(best[i], candidate[i]);
}

HandScores best_pairs(const equity::HoleCards& hand) {
    const auto& table = equity::pair_scores();
    HandScores best{};

    for (int i = 0; i < hand.count; ++i) {
        const auto& pair = table[hand.pair[i]];
        merge(best.data(), pair.ordinary);
        if (const int suit = hand.suit[i]) merge(best.data() + suit * equity::triples, pair.flush);
    }

    // A suited board triple can still play with an off-suit hole pair.
    for (int suit = 1; suit <= 4; ++suit)
        merge(best.data() + suit * equity::triples, best.data());

    return best;
}

}  // namespace

FlopRanks::FlopRanks(std::string_view flop, const std::array<Range, 2>& hands) {
    const equity::Prepared game(flop, hands);
    for (size_t i = 0; i < game.boards.size(); ++i) {
        const auto& board = game.boards[i];
        columns[board.first][board.second] = columns[board.second][board.first] = i;
        runouts[i] = {board.first, board.second};
    }

    size_t next = 0;
    for (int p : {0, 1}) {
        rows[p].resize(hands[p].size());
        for (auto& row : rows[p]) {
            const auto& hand = game.hands[next++];
            const auto scores = best_pairs(hand);
            for (size_t i = 0; i < game.boards.size(); ++i) {
                const auto& board = game.boards[i];
                if (hand.mask & board.drawn) continue;

                HandRank best = 0;
                for (auto index : board.indices)
                    best = std::max(best, scores[index]);
                row[i] = best;
            }
        }
    }
}

}  // namespace river::plo

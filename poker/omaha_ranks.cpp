// Reduce Omaha runout ranking to ten board-triple lookups per hand, including suited triples.

#include "omaha_ranks.hpp"
#include "omaha_cards.hpp"

#include <algorithm>
#include <bit>
#include <stdexcept>

namespace river::plo {
namespace {

constexpr int rank_count = card_ranks.size();
constexpr int pairs = combinations(rank_count + 1, 2);
constexpr int triples = combinations(rank_count + 2, 3);
using Scores = std::array<HandRank, triples>;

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

struct PairScores {
    Scores ordinary{};
    Scores flush{};

    void set(int column, std::array<int, 5> ranks) {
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
            flush[column] = evaluate_five(cards);
            ++cards[0];
        }

        ordinary[column] = evaluate_five(cards);
    }
};

const auto& pair_scores() {
    // Construct once, using the same score encoding as the single-board evaluator.
    static const auto table = [] {
        std::array<PairScores, pairs> scores;
        for (int a = 0; a < rank_count; ++a) {
            for (int b = 0; b <= a; ++b) {
                auto& pair = scores[pair_index(a, b)];
                // The c, d, e loop order is exactly triple_index(c, d, e).
                int column = 0;
                for (int c = 0; c < rank_count; ++c)
                    for (int d = 0; d <= c; ++d)
                        for (int e = 0; e <= d; ++e)
                            pair.set(column++, {a, b, c, d, e});
            }
        }
        return scores;
    }();

    return table;
}

// Row zero is for mixed suits. The other four rows each allow one flush suit.
using HandScores = std::array<Scores, 5>;

void merge(Scores& best, const Scores& candidate) {
    for (int i = 0; i < triples; ++i)
        best[i] = std::max(best[i], candidate[i]);
}

HandScores best_pairs(const Hand& hand) {
    const auto& table = pair_scores();
    HandScores best{};

    for (int i = 1; i < hand.count; ++i) {
        const CardId a = hand.cards[i];
        for (int j = 0; j < i; ++j) {
            const CardId b = hand.cards[j];
            const auto& pair = table[pair_index(a / 4, b / 4)];
            merge(best[0], pair.ordinary);
            if (suit_of(a) == suit_of(b)) merge(best[1 + suit_of(a)], pair.flush);
        }
    }

    // A suited board triple can still play with an off-suit hole pair.
    for (int suit = 1; suit <= 4; ++suit)
        merge(best[suit], best[0]);

    return best;
}

struct BoardTriples {
    struct Index {
        std::uint16_t row, column;
    };

    std::array<Index, 10> choices;
    std::uint64_t drawn;

    explicit BoardTriples(const std::array<CardId, 5>& cards) {
        drawn = (1ULL << cards[3]) | (1ULL << cards[4]);
        int next = 0;
        for (int i = 2; i < 5; ++i) {
            for (int j = 1; j < i; ++j) {
                for (int k = 0; k < j; ++k) {
                    const CardId a = cards[i], b = cards[j], c = cards[k];
                    const bool suited = suit_of(a) == suit_of(b) && suit_of(b) == suit_of(c);
                    auto& index = choices[next++];
                    index.row = suited ? 1 + suit_of(a) : 0;
                    index.column = triple_index(a / 4, b / 4, c / 4);
                }
            }
        }
    }

    HandRank evaluate(const HandScores& scores) const {
        HandRank best = 0;
        for (auto [row, column] : choices)
            best = std::max(best, scores[row][column]);
        return best;
    }
};

}  // namespace

FlopRanks::FlopRanks(std::string_view flop, const std::array<Range, 2>& hands) {
    if (flop.size() != 6) throw std::invalid_argument("Expected a three-card Omaha flop");
    if (hands[0].empty() || hands[1].empty()) throw std::invalid_argument("Empty Omaha range");
    const int count = hands[0].front().count;
    if (count < 4 || count > 6) throw std::invalid_argument("Expected four to six hole cards");
    const auto used = Board(flop).used;
    std::array<CardId, 5> cards{};
    for (int i = 0; i < 3; ++i)
        cards[i] = parse_card(flop.substr(2 * i, 2));

    std::vector<BoardTriples> boards;
    boards.reserve(runout_count);
    for (CardId t = 0; t < deck_size; ++t) {
        if (used & (1ULL << t)) continue;
        cards[3] = t;
        for (CardId r = t + 1; r < deck_size; ++r) {
            if (used & (1ULL << r)) continue;
            cards[4] = r;
            const auto index = boards.size();
            columns[t][r] = columns[r][t] = index;
            runouts[index] = {t, r};
            boards.emplace_back(cards);
        }
    }

    for (int p : {0, 1}) {
        rows[p].reserve(hands[p].size());
        for (const auto& hand : hands[p]) {
            if (hand.count != count) throw std::invalid_argument("Mixed Omaha hand sizes");
            for (int i = 0; i < count; ++i)
                if (hand.cards[i] >= deck_size) throw std::invalid_argument("Invalid hole card");
            const auto mask = hand.mask();
            if ((mask & used) || std::popcount(mask) != hand.count)
                throw std::invalid_argument("Duplicate or blocked Omaha card");

            const auto scores = best_pairs(hand);
            auto& row = rows[p].emplace_back();
            for (size_t i = 0; i < boards.size(); ++i) {
                if (!(mask & boards[i].drawn)) row[i] = boards[i].evaluate(scores);
            }
        }
    }
}

}  // namespace river::plo

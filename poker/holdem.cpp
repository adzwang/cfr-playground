// Rank Hold'em hands and expand weighted range expressions into sorted, board-compatible combos.

#include "solver.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <functional>
#include <stdexcept>

namespace river {

// Compare category first, then groups ordered by multiplicity and rank.
HandRank evaluate_five(const std::array<CardId, 5>& cards) {
    int counts[15]{};
    bool flush = true;

    for (CardId card : cards) {
        ++counts[rank_of(card)];
        flush &= suit_of(card) == suit_of(cards[0]);
    }

    std::array<int, 5> groups{};
    int num_groups = 0;

    for (int rank = 14; rank >= 2; --rank) {
        if (counts[rank]) {
            groups[num_groups++] = 16 * counts[rank] + rank;
        }
    }

    int straight = 0;

    if (num_groups == 5) {
        if (groups[0] - groups[4] == 4) {
            straight = groups[0] % 16;
        } else if (groups[0] == 30 && groups[1] == 21) {
            straight = 5;  // A-5
        }
    }

    std::sort(groups.begin(), groups.end(), std::greater<>());

    const int top = groups[0] / 16;
    const int next = groups[1] / 16;
    int category = 0;

    if (straight && flush) {
        category = 8;
    } else if (top == 4) {
        category = 7;
    } else if (top == 3 && next == 2) {
        category = 6;
    } else if (flush) {
        category = 5;
    } else if (straight) {
        category = 4;
    } else if (top == 3) {
        category = 3;
    } else if (top == 2) {
        category = next == 2 ? 2 : 1;
    }

    if (straight) {
        return (category << 20) + (straight << 16);
    }

    for (int group : groups) {
        category = category * 16 + group % 16;
    }

    return category;
}

namespace {

HandRank holdem(const std::array<CardId, 7>& cards) {
    HandRank best = 0;

    for (int i = 0; i < 7; i++) {
        for (int j = 0; j < i; j++) {
            std::array<CardId, 5> subset;
            int num_cards = 0;

            for (int k = 0; k < 7; k++) {
                if (k != i && k != j) {
                    subset[num_cards++] = cards[k];
                }
            }

            best = std::max(best, evaluate_five(subset));
        }
    }

    return best;
}
}  // namespace

std::string Hand::name() const {
    return card_name(first) + card_name(second);
}

Range parse_range(std::string_view board, std::string_view range) {
    if (board.size() != 10) {
        throw std::invalid_argument("Expected five board cards");
    }

    std::array<CardId, 7> cards{};
    bool used[deck_size]{};
    bool seen[deck_size][deck_size]{};

    for (int i = 0; i < 5; i++) {
        CardId card = parse_card(board.substr(2 * i, 2));

        if (used[card]) {
            throw std::invalid_argument("Duplicate board card");
        }

        used[card] = true;
        cards[i] = card;
    }

    Range result;

    auto add = [&](CardId a, CardId b, double weight) {
        if (a == b || used[a] || used[b]) {
            throw std::invalid_argument("Hand has duplicate or board card");
        }

        if (seen[a][b]) {
            throw std::invalid_argument("Duplicate combo");
        }

        seen[a][b] = seen[b][a] = true;
        cards[5] = a;
        cards[6] = b;

        result.push_back({a, b, holdem(cards), weight});
    };

    auto add_class = [&](std::string_view token, double weight) {
        const bool plus = token.ends_with('+');

        if (plus) token.remove_suffix(1);

        if (token.size() < 2 || token.size() > 3) {
            throw std::invalid_argument("Expected a hand class or exact combo");
        }

        const auto high = card_ranks.find(token[0]);
        const auto low = card_ranks.find(token[1]);
        const char suits = token.size() == 3 ? token[2] : ' ';

        if (high == card_ranks.npos || low > high ||
            (token.size() == 3 && (low == high || (suits != 's' && suits != 'o')))) {
            throw std::invalid_argument("Invalid hand class: " + std::string(token));
        }

        // TT+ moves both ranks. ATs+ holds the ace fixed and moves the kicker.
        const bool pair = high == low;
        const auto last = plus ? (pair ? card_ranks.size() - 1 : high - 1) : low;

        for (auto rank = low; rank <= last; rank++) {
            for (int first = 0; first < 4; first++) {
                for (int second = 0; second < 4; second++) {
                    if (pair && first <= second) continue;
                    if (suits == 's' && first != second) continue;
                    if (suits == 'o' && first == second) continue;

                    CardId a = 4 * (pair ? rank : high) + first;
                    CardId b = 4 * rank + second;

                    if (!used[a] && !used[b]) add(a, b, weight);
                }
            }
        }
    };

    if (range == "all") {
        for (CardId a = 0; a < deck_size; a++) {
            for (CardId b = 0; b < a; b++) {
                if (!used[a] && !used[b]) add(a, b, 1);
            }
        }
    } else {
        while (true) {
            auto end = range.find(',');
            auto token = range.substr(0, end);
            auto colon = token.find(':');
            double weight = 1;

            if (colon != token.npos) {
                auto last = token.data() + token.size();
                auto [ptr, ec] = std::from_chars(token.data() + colon + 1, last, weight);

                if (ec != std::errc{} || ptr != last || !(weight > 0 && weight <= 1)) {
                    throw std::invalid_argument("Weights must be in (0,1]");
                }

                token = token.substr(0, colon);
            }

            if (token.size() == 4 && !token.ends_with('+')) {
                add(parse_card(token.substr(0, 2)), parse_card(token.substr(2, 2)), weight);
            } else {
                add_class(token, weight);
            }

            if (end == range.npos) break;

            range.remove_prefix(end + 1);
        }
    }

    if (result.empty()) {
        throw std::invalid_argument("Range has no combos left on this board");
    }

    std::ranges::sort(result, {}, &Hand::rank);

    return result;
}
}  // namespace river

// Expand Omaha range expressions into weighted combos using rank, suit and board filters.

#include "omaha_cards.hpp"

#include <algorithm>
#include <bit>
#include <charconv>
#include <cstddef>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>

namespace river::plo {
namespace {

struct Features {
    const Hand& cards;
    int ranks[15]{};
    std::array<int, 4> suits{};
    unsigned rank_mask = 0;
    unsigned ace_suits = 0;
    int count;

    explicit Features(const Hand& hand) : cards(hand), count(hand.count) {
        for (int i = 0; i < count; i++) {
            const int rank = rank_of(hand.cards[i]);
            const int suit = suit_of(hand.cards[i]);

            ranks[rank]++;
            suits[suit]++;
            rank_mask |= 1U << rank;

            if (rank == 14) ace_suits |= 1U << suit;
        }
    }

    int highest_pair() const {
        for (int rank = 14; rank >= 2; rank--) {
            if (ranks[rank] >= 2) return rank;
        }

        return 0;
    }

    bool side_cards_at_most(int limit) const {
        const int pair = highest_pair();
        if (!pair) return false;

        for (int rank = 14; rank > limit; rank--) {
            if (ranks[rank] > (rank == pair ? 2 : 0)) return false;
        }

        return true;
    }

    bool suited_ace() const {
        for (int suit = 0; suit < 4; suit++) {
            if ((ace_suits & (1U << suit)) && suits[suit] >= 2) return true;
        }

        return false;
    }

    int suited_groups() const {
        return std::ranges::count_if(suits, [](int n) { return n >= 2; });
    }

    bool rundown() const {
        // Require every rank exactly once. Allow the ace at either end.
        if (std::popcount(rank_mask) != count) return false;

        const unsigned run = (1U << count) - 1;

        if ((rank_mask >> std::countr_zero(rank_mask)) == run) return true;

        const unsigned wheel = (1U << 14) | ((run >> 1) << 2);
        return rank_mask == wheel;
    }
};

using Filter = std::function<bool(const Features&)>;

// Read the pattern from highest rank to lowest. At a tied rank, try each
// remaining card of that rank so the result never depends on suit ID order.
bool matches_pattern(std::uint64_t remaining, std::string_view pattern,
                     std::array<unsigned, 4> bindings = {}, unsigned used_suits = 0) {
    if (pattern.empty()) return true;

    const auto highest = std::bit_width(remaining) - 1;
    const auto candidates = remaining & (0xfULL << (highest / 4 * 4));
    const char label = pattern.front();

    for (auto choices = candidates; choices; choices &= choices - 1) {
        const CardId card = std::countr_zero(choices);
        const auto rest = remaining ^ (1ULL << card);

        if (label == '?') {
            if (matches_pattern(rest, pattern.substr(1), bindings, used_suits)) return true;
            continue;
        }

        const unsigned suit = 1U << suit_of(card);
        const unsigned bound = bindings[label - 'a'];

        if (bound ? bound != suit : (used_suits & suit) != 0) continue;

        auto next = bindings;
        next[label - 'a'] = suit;

        if (matches_pattern(rest, pattern.substr(1), next, used_suits | suit)) return true;
    }

    return false;
}

Filter suit_pattern(std::string_view pattern, int count) {
    if (pattern.size() != size_t(count) || pattern.find_first_not_of("abcd?") != pattern.npos) {
        throw std::invalid_argument("Expected one suit label (a, b, c, d or ?) per hole card");
    }

    return [labels = std::string(pattern)](const Features& hand) {
        return matches_pattern(hand.cards.mask(), labels);
    };
}

int rank_value(char rank) {
    const auto index = card_ranks.find(rank);

    if (index == card_ranks.npos) throw std::invalid_argument("Invalid Omaha rank");

    return 2 + index;
}

Filter parse_filter(std::string_view text, int count) {
    if (text.starts_with('!')) {
        if (text.starts_with("!!")) throw std::invalid_argument("Expected a filter after !");

        auto filter = parse_filter(text.substr(1), count);
        return [filter](const Features& hand) { return !filter(hand); };
    }

    if (text == "all") return [](const Features&) { return true; };
    if (text == "suited-ace") return &Features::suited_ace;
    if (text == "rundown") return &Features::rundown;

    if (text == "rainbow") return [](const Features& hand) { return hand.suited_groups() == 0; };
    if (text == "monotone") {
        return [](const Features& hand) { return std::ranges::max(hand.suits) == hand.count; };
    }

    if (text == "ss" || text == "single-suited") {
        return [](const Features& hand) { return hand.suited_groups() == 1; };
    }

    if (text == "ds" || text == "double-suited") {
        return [](const Features& hand) { return hand.suited_groups() == 2; };
    }

    if (text == "ts" || text == "triple-suited") {
        return [](const Features& hand) { return hand.suited_groups() == 3; };
    }

    if (text.starts_with("max-suit=")) {
        text.remove_prefix(9);

        if (text.size() != 1 || text.front() < '1' || text.front() > '0' + count) {
            throw std::invalid_argument("Expected a maximum suit count from 1 to the hand size");
        }

        return [limit = text.front() - '0'](const Features& hand) {
            return std::ranges::max(hand.suits) == limit;
        };
    }

    if (text == "top2=same" || text == "top2=different") {
        // Keep the two classes disjoint even if several cards tie for second.
        return [same = text == "top2=same"](const Features& hand) {
            return matches_pattern(hand.cards.mask(), "aa") == same;
        };
    }

    if (text.starts_with("pattern=")) {
        return suit_pattern(text.substr(8), count);
    }

    if (text.starts_with("suits=")) {
        text.remove_prefix(6);
        std::array<int, 4> shape{};
        int total = 0;

        for (size_t i = 0; i < text.size(); i++) {
            if (i >= shape.size() || text[i] < '1' || text[i] > '6') {
                throw std::invalid_argument("Expected a suit shape like suits=2211");
            }

            shape[i] = text[i] - '0';
            total += shape[i];
        }

        if (total != count || !std::ranges::is_sorted(shape, std::greater<>())) {
            throw std::invalid_argument("Suit counts must descend and sum to the hole-card count");
        }

        return [shape](const Features& hand) {
            auto actual = hand.suits;
            std::ranges::sort(actual, std::greater<>());
            return actual == shape;
        };
    }

    if (text.size() == 7 && text.starts_with("side<=")) {
        const int limit = rank_value(text.back());
        return [limit](const Features& hand) { return hand.side_cards_at_most(limit); };
    }

    if (text.size() == 3 && text[0] == text[1] && text[2] == '+') {
        const int minimum = rank_value(text[0]);
        return [minimum](const Features& hand) { return hand.highest_pair() >= minimum; };
    }

    // A rank pattern specifies the minimum multiplicity of each named rank.
    if (text.empty() || text.size() > size_t(count)) {
        throw std::invalid_argument("Invalid Omaha filter: " + std::string(text));
    }

    std::vector<std::pair<int, int>> required;

    for (char ch : text) {
        const int rank = rank_value(ch);
        const int copies = std::ranges::count(text, ch);

        if (copies > 4) throw std::invalid_argument("Too many copies of one rank");

        const auto item = std::pair{rank, copies};
        if (!std::ranges::contains(required, item)) required.push_back(item);
    }

    return [required](const Features& hand) {
        for (auto [rank, copies] : required) {
            if (hand.ranks[rank] < copies) return false;
        }

        return true;
    };
}

struct Rule {
    std::vector<Filter> filters;
    double weight;
    size_t rank_filters = 0;
    bool needs_rundown = false;
    bool requires_ranks = false;

    void add(std::string_view text, int count) {
        auto filter = parse_filter(text, count);
        if (text == "rundown") needs_rundown = true;
        const bool negated = text.starts_with('!');
        if (negated) text.remove_prefix(1);

        // Only these predicates can reject a whole rank layout before
        // assigning suits. Keep them at the front, including negations.
        if (text == "rundown" || text.starts_with("side<=") || card_ranks.contains(text.front())) {
            if (!negated) requires_ranks = true;
            filters.insert(filters.begin() + rank_filters, std::move(filter));
            rank_filters++;
        } else {
            filters.push_back(std::move(filter));
        }
    }

    bool accepts_ranks(const Features& hand) const {
        for (size_t i = 0; i < rank_filters; i++) {
            if (!filters[i](hand)) return false;
        }

        return true;
    }

    bool matches(const Features& hand) const {
        for (const auto& filter : filters) {
            if (!filter(hand)) return false;
        }

        return true;
    }
};

double parse_weight(std::string_view text) {
    double weight;
    const auto end = text.data() + text.size();
    const auto [ptr, ec] = std::from_chars(text.data(), end, weight);

    if (ec != std::errc{} || ptr != end || !(weight > 0 && weight <= 1)) {
        throw std::invalid_argument("Weights must be in (0,1]");
    }

    return weight;
}

struct Selection {
    std::vector<Rule> rules;
    std::unordered_map<std::uint64_t, Hand> exact;

    Selection(int count, std::uint64_t board, std::string_view range) {
        while (true) {
            const auto end = range.find(',');
            auto token = range.substr(0, end);
            const auto colon = token.find(':');
            const double weight = colon == token.npos ? 1 : parse_weight(token.substr(colon + 1));
            token = token.substr(0, colon);

            if (token.size() == 2U * count && card_suits.contains(token[1]) &&
                card_ranks.contains(token.front())) {
                Hand hand;
                hand.count = count;
                hand.weight = weight;

                for (int i = 0; i < count; i++) {
                    hand.cards[i] = parse_card(token.substr(2 * i, 2));
                }

                const auto mask = hand.mask();

                if (std::popcount(mask) != count || (mask & board)) {
                    throw std::invalid_argument("Duplicate or blocked Omaha card");
                }

                if (!exact.emplace(mask, hand).second) {
                    throw std::invalid_argument("Duplicate Omaha combo");
                }
            } else {
                Rule rule{{}, weight};

                while (true) {
                    const auto split = token.find('&');
                    rule.add(token.substr(0, split), count);

                    if (split == token.npos) break;

                    token.remove_prefix(split + 1);
                }

                rules.push_back(std::move(rule));
            }

            if (end == range.npos) break;

            range.remove_prefix(end + 1);
        }
    }

    double weight(const Hand& hand) const {
        double result = 0;

        if (!exact.empty()) {
            const auto it = exact.find(hand.mask());
            if (it != exact.end()) result = it->second.weight;
        }

        const Features features(hand);

        for (const auto& rule : rules) {
            if (rule.weight > result && rule.matches(features)) result = rule.weight;
        }

        return result;
    }
};

// A prefix tree of allowed rank sequences. Walking it in card-ID order
// preserves the previous combo order, including ties in the showdown sort.
// A zero child means this prefix cannot lead to a matching hand.
class RankPlan {
public:
    explicit RankPlan(const Selection& selection, int count) {
        // An unrestricted alternative (e.g. "ds") needs every rank layout.
        for (const auto& rule : selection.rules) {
            if (!rule.requires_ranks) return;
        }

        children.emplace_back();

        for (const auto& [mask, exact] : selection.exact) {
            Hand sorted;
            auto remaining = mask;

            while (remaining) {
                sorted.cards.at(sorted.count++) = std::countr_zero(remaining);
                remaining &= remaining - 1;
            }

            insert(sorted);
        }

        Hand layout;
        layout.count = count;

        if (std::ranges::all_of(selection.rules, &Rule::needs_rundown)) {
            // Consecutive ranks with the ace high, plus the ace-low wheel.
            for (int low = 2; low + count - 1 <= 14; low++) {
                for (int i = 0; i < count; i++)
                    layout.cards.at(i) = 4 * (low + i - 2);
                accept(layout, selection);
            }

            for (int i = 0; i < count - 1; i++)
                layout.cards.at(i) = 4 * i;
            layout.cards.at(count - 1) = parse_card("Ac");
            accept(layout, selection);
            return;
        }

        // Even for PLO6 there are at most C(18, 6) = 18,564 layouts.
        auto enumerate = [&](auto& self, int position, int first) -> void {
            if (position == count) {
                accept(layout, selection);
                return;
            }

            for (int rank = first; rank <= 14; rank++) {
                layout.cards.at(position) = 4 * (rank - 2);
                self(self, position + 1, rank);
            }
        };

        enumerate(enumerate, 0, 2);
    }

    bool empty() const { return children.empty(); }

    unsigned next(unsigned prefix, CardId card) const {
        return children[prefix][rank_of(card) - 2];
    }

private:
    std::vector<std::array<unsigned, 13>> children;

    void accept(const Hand& layout, const Selection& selection) {
        const Features ranks(layout);

        for (const auto& rule : selection.rules) {
            if (rule.accepts_ranks(ranks)) {
                insert(layout);
                return;
            }
        }
    }

    void insert(const Hand& layout) {
        unsigned prefix = 0;

        for (int i = 0; i < layout.count; i++) {
            const auto rank = rank_of(layout.cards[i]) - 2;

            if (!children[prefix][rank]) {
                children[prefix][rank] = children.size();
                children.emplace_back();
            }

            prefix = children[prefix][rank];
        }
    }
};

// Counting and solving visit exactly the same board-compatible combos.
// Count-only calls skip hand ranking, sorting and allocation of the expanded range.
size_t expand(Game game, Board& board, std::string_view text, Range* output, size_t limit) {
    Hand hand;
    hand.count = hole_count(game);

    const bool all = text == "all";
    if (all && !output) return combinations(deck_size - std::popcount(board.used), hand.count);

    Selection selection(hand.count, board.used, text);

    if (selection.exact.size() > limit)
        throw std::invalid_argument("Omaha range exceeds memory budget");

    if (selection.rules.empty()) {
        if (output) {
            output->reserve(selection.exact.size());
            for (const auto& entry : selection.exact)
                output->push_back(entry.second);
        }

        return selection.exact.size();
    }

    if (all) {
        const auto total = combinations(deck_size - std::popcount(board.used), hand.count);
        if (total > limit) throw std::invalid_argument("Omaha range exceeds memory budget");
        output->reserve(total);
    }

    const RankPlan plan(selection, hand.count);

    size_t matches = 0;

    auto enumerate = [&](auto& self, int position, CardId next, auto prefix) -> void {
        if (position == hand.count) {
            hand.weight = all ? 1 : selection.weight(hand);
            if (!hand.weight) return;

            if (++matches > limit) throw std::invalid_argument("Omaha range exceeds memory budget");
            if (output) output->push_back(hand);
            return;
        }

        for (CardId card = next; card <= deck_size - (hand.count - position); card++) {
            if (board.used & (1ULL << card)) continue;

            hand.cards[position] = card;

            // Compile a separate loop for unrestricted scans so suit-only
            // filters pay no rank-plan overhead on every card.
            if constexpr (std::is_same_v<decltype(prefix), std::nullptr_t>) {
                self(self, position + 1, card + 1, nullptr);
            } else {
                const unsigned child = plan.next(prefix, card);
                if (child) self(self, position + 1, card + 1, child);
            }
        }
    };

    if (plan.empty())
        enumerate(enumerate, 0, 0, nullptr);
    else
        enumerate(enumerate, 0, 0, 0u);

    return matches;
}

}  // namespace

size_t range_size(Game game, std::string_view board_text, std::string_view range) {
    Board board(board_text);
    return expand(game, board, range, nullptr, std::numeric_limits<size_t>::max());
}

Range parse_range(Game game, std::string_view board_text, std::string_view range, size_t limit) {
    Board board(board_text);
    Range result;

    expand(game, board, range, &result, limit);

    if (result.empty())
        throw std::invalid_argument("No Omaha combos match this range on the board");

    // An incomplete board has a different ordering on each runout. Rank only complete boards.
    if (board_text.size() < 10) return result;

    for (auto& hand : result)
        hand.rank = board.evaluate(hand);

    std::ranges::sort(result, {}, &Hand::rank);

    return result;
}

}  // namespace river::plo

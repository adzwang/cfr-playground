#include "solver.hpp"
#include "card.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {

using namespace river;
constexpr auto board = "2c4d6h8sTc";

void check(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void near(double value, double target, double tolerance = 1e-8) {
    if (!(std::abs(value - target) <= tolerance)) {
        std::cerr << "Expected " << target << ", got " << value << '\n';

        throw std::runtime_error("Value outside tolerance");
    }
}

template <class F>
void invalid(F f) {
    try {
        f();
    } catch (const std::invalid_argument&) {
        return;
    }

    throw std::runtime_error("Expected invalid input to be rejected");
}

double frequency(const Result& result, std::string history, std::string hand, std::string action) {
    for (const auto& strategy : result.strategies) {
        if (strategy.history != history) continue;

        for (size_t i = 0; i < strategy.hands.size(); i++) {
            if (strategy.hands[i] != hand) continue;

            for (size_t j = 0; j < strategy.actions.size(); j++) {
                if (strategy.actions[j] == action) {
                    return strategy.probabilities[j][i];
                }
            }
        }
    }

    throw std::runtime_error("Missing strategy");
}

void card_encoding() {
    static_assert(parse_card("2c") == 0 && parse_card("As") == 51);
    static_assert(parse_card("Ah") == 50 && rank_of(50) == 14 && suit_of(50) == 2);

    for (CardId id = 0; id < deck_size; id++) {
        check(parse_card(card_name(id)) == id, "Card round trip");
    }

    invalid([] { parse_card("A"); });
    invalid([] { parse_card("Asx"); });
    invalid([] { parse_card("Xc"); });
    invalid([] { parse_card("Ax"); });
    invalid([] { card_name(-1); });
    invalid([] { card_name(deck_size); });
}

void cards() {
    check(parse_range(board, "all").size() == 1081, "Full range count");

    auto rank = [](std::string_view b, std::string_view h) {
        return parse_range(b, h).front().rank;
    };

    check(rank("Ac2d3h4sKc", "5cQs") < rank("Ac2d3h4sKc", "5c6h"), "Wheel");
    check(rank("AcAdAhKdKh", "KsKc") > rank("AcAdAhKdKh", "QdQh"), "Quads beat full house");
    check(rank("2h4h6h8hTc", "Ah3d") > rank("2h4h6h8hTc", "Kh3d"), "Flush kicker");
    check(rank("2h3h4h5h5d", "6h7d") > rank("2h3h4h5h5d", "5c5s"), "Straight flush");
    check(rank("AcAdKsKc2d", "QdJh") > rank("AcAdKsKc2d", "TdJh"), "Two pair kicker");

    invalid([] { parse_range(board, "2cAs"); });
    invalid([] { parse_range(board, "AsKh,KhAs"); });
    invalid([] { parse_range(board, "AsKh:nan"); });
    invalid([] { parse_range("AsAsQsJsTs", "all"); });
    invalid([] { solve({board, {"AsKh", "AsQd"}, 100, 100, {100}}, 1); });
    invalid([] { solve({board, {"AsKh", "AcQd"}, 100, 100, {101}}, 1); });
}

// Both players use uniform strategies on their first pass. For a pot-sized
// shove, the OOP EVs (including the pot) for win/tie/loss are 125/56.25/-12.5.
// Enumerate legal deals independently of the solver's sorted sweeps.
void blockers() {
    Spot spot{
        board, {"AsAh:0.2,QsQh,JsJh,AsKd", "AhAs,QdQc:0.7,AsJs,JsJh,9s9h:0.4"}, 100, 100, {100}};
    auto result = solve(spot, 1);
    double total = 0, ev = 0;

    for (auto& a : parse_range(board, spot.ranges[0])) {
        for (auto& b : parse_range(board, spot.ranges[1])) {
            if (a.first == b.first || a.first == b.second || a.second == b.first ||
                a.second == b.second) {
                continue;
            }

            double w = a.weight * b.weight;
            total += w;
            ev += w * (a.rank > b.rank ? 125 : a.rank == b.rank ? 56.25 : -12.5);
        }
    }

    near(result.oop_ev, ev / total);
}

void equilibrium() {
    Spot spot{board, {"QsQh", "AsAh,JsJh"}, 100, 100, {100}};
    auto result = solve(spot, 10000);

    near(result.oop_ev, 25, 0.02);
    near(result.exploitability, 0, 0.01);
    near(frequency(result, "root/check", "JsJh", "bet-100"), 0.5, 0.002);
    near(frequency(result, "root/check/bet-100", "QsQh", "call"), 0.5, 0.002);

    spot.ranges[1] = "AsAh:0.5,JsJh";
    near(frequency(solve(spot, 10000), "root/check", "JsJh", "bet-100"), 0.25, 0.002);

    spot.stack = 150;
    spot.bets = {50, 100, 150};
    spot.board = "AcKcQcJcTc";

    auto split = solve(spot, 5000);

    near(split.oop_ev, 50, 0.05);
    near(split.exploitability, 0, 0.05);
    check(frequency(split, "root/bet-100/raise-to-150", "QsQh", "call") > 0.99,
          "Call short all-in on shared nuts");

    for (auto& s : split.strategies) {
        for (size_t i = 0; i < s.hands.size(); i++) {
            double total = 0;

            for (auto& row : s.probabilities) {
                total += row[i];
            }

            near(total, 1);
        }
    }
}
}  // namespace

int main() {
    card_encoding();
    cards();
    blockers();
    equilibrium();
}

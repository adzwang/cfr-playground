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

void range_classes() {
    check(parse_range(board, "AA").size() == 6, "Pocket pair");
    check(parse_range(board, "TT+").size() == 27, "Pair ladder with a board blocker");
    check(parse_range(board, "AK").size() == 16, "All suits");
    check(parse_range(board, "AKs").size() == 4, "Suited hands");
    check(parse_range(board, "AKo").size() == 12, "Offsuit hands");
    check(parse_range(board, "ATs+").size() == 15, "Suited ladder");
    check(parse_range(board, "AQo+").size() == 24, "Offsuit ladder");
    check(parse_range(board, "KJ+").size() == 32, "Fixed high rank");

    auto weighted = parse_range(board, "TT+,ATs+,KQs,76s:0.5");
    check(weighted.size() == 49, "Mixed range with board removal");

    for (const auto& hand : weighted) {
        near(hand.weight, rank_of(hand.first) == 7 ? 0.5 : 1);
    }

    invalid([] { parse_range(board, "AA,AsAh"); });
    invalid([] { parse_range(board, "KK+,AA"); });
    invalid([] { parse_range(board, "AAs"); });
    invalid([] { parse_range(board, "KAo"); });
    invalid([] { parse_range(board, "AKx"); });
    invalid([] { parse_range(board, "TT+:0"); });
    invalid([] { parse_range("AcAdAhAs2c", "AA"); });
}

void delayed_average() {
    Spot spot{board, {"QsQh", "AsAh,JsJh"}, 100, 100, {100}};

    // At the root, own reach is constant. Isolate each training iteration
    // by delaying the average until the last update.
    auto check_frequency = [&](int iterations, int delay) {
        SolveConfig config;
        config.max_iterations = iterations;
        config.averaging_delay = delay;
        config.linear_averaging = true;

        return frequency(solve(spot, config), "root", "QsQh", "check");
    };

    const double second = check_frequency(2, 1);
    const double third = check_frequency(3, 2);
    const double fourth = check_frequency(4, 3);

    near(check_frequency(4, 1), (second + 2 * third + 3 * fourth) / 6);
}

void convergence() {
    Spot spot{board, {"QsQh", "AsAh,JsJh"}, 100, 100, {100}};
    SolveConfig config;
    config.target_exploitability = 0.001;
    config.evaluation_interval = 100;

    std::vector<Progress> samples;
    config.on_progress = [&](const Progress& sample) { samples.push_back(sample); };

    auto result = solve(spot, config);

    check(result.target_reached && result.iterations < config.max_iterations, "Early stop");
    check(result.exploitability <= 0.1, "Target in pot units");
    check(samples.size() > 1 && samples.front().exploitability > result.exploitability,
          "Exploitability improves");
    near(samples.back().exploitability, result.exploitability);
    near(solve(spot, result.iterations).oop_ev, result.oop_ev);

    config.target_exploitability = 0;
    config.averaging_delay = 120;
    config.max_iterations = 225;
    config.linear_averaging = true;
    samples.clear();

    result = solve(spot, config);
    check(!result.target_reached && result.iterations == 225, "Stop at iteration cap");
    check(samples.size() == 2 && samples[0].iterations == 200 && samples[1].iterations == 225,
          "Skip delayed averages and include partial final interval");

    config.evaluation_interval = 0;
    invalid([&] { solve(spot, config); });

    config = SolveConfig{};
    config.target_exploitability = -1;
    invalid([&] { solve(spot, config); });

    config = SolveConfig{};
    for (auto algorithm : {Algorithm::CFRPlus, Algorithm::CFR, Algorithm::DCFR}) {
        config.algorithm = algorithm;
        result = solve(spot, config);

        near(result.oop_ev, 25, 0.02);
        near(result.exploitability, 0, 0.02);
    }

    // For an equal-weight polar range and a single all-in, the bluff frequency
    // is stack / (pot + stack) and the bluff catcher wins half the unbluffed pot.
    for (Chips stack : {50, 200, 400}) {
        spot.stack = stack;
        spot.bets = {stack};
        auto solved = solve(spot, 20000);
        const double bluff = double(stack) / (spot.pot + stack);

        near(solved.oop_ev, 0.5 * spot.pot * (1 - bluff), 0.05);
        near(frequency(solved, "root/check", "JsJh", "bet-" + std::to_string(stack)), bluff, 0.005);
    }
}

void uneven_ranges() {
    // Five equivalent bluff catchers exercise both full SIMD batches and
    // the scalar tail. Both opponent hands are compatible with every combo.
    Spot spot{board, {"QcQd,QcQh,QcQs,QdQh,QdQs", "AsAh,JsJh"}, 100, 100, {100}};

    for (auto algorithm : {Algorithm::CFRPlus, Algorithm::CFR, Algorithm::DCFR}) {
        SolveConfig config;
        config.algorithm = algorithm;
        config.max_iterations = 1;

        const auto initial = solve(spot, config);
        config.max_iterations = 500;
        const auto trained = solve(spot, config);

        const auto& hands = initial.strategies.front().hands;
        check(hands.size() == 5, "Expected five bluff catchers");

        for (const auto& hand : hands) {
            near(frequency(initial, "root", hand, "check"), 0.5);
            near(frequency(trained, "root", hand, "check"),
                 frequency(trained, "root", hands.back(), "check"));
            near(frequency(trained, "root/check/bet-100", hand, "call"),
                 frequency(trained, "root/check/bet-100", hands.back(), "call"));
        }
    }
}

void bet_sizes() {
    const std::vector<Chips> expected = {25, 33, 50, 67, 75, 100, 125, 150, 200, 300, 400};

    check(standard_bets(100, 400) == expected, "Full opening menu");
    check(standard_bets(12, 10) == std::vector<Chips>{3, 4, 6, 8, 9, 10}, "Short stack");
    check(standard_bets(100, 25) == std::vector<Chips>{25}, "Only one jam");
    check(standard_bets(2, 4) == std::vector<Chips>{1, 2, 3, 4}, "Rounding and duplicates");
    invalid([] { standard_bets(0, 100); });

    Spot spot{board, {"QsQh", "AsAh,JsJh"}, 100, 400, standard_bets(100, 400)};
    auto result = solve(spot, 1);

    for (Chips bet : expected) {
        auto action = "bet-" + std::to_string(bet);

        near(frequency(result, "root", "QsQh", action), 1.0 / 12);
        near(frequency(result, "root/check", "AsAh", action), 1.0 / 12);
    }

    near(frequency(result, "root/bet-400", "JsJh", "fold"), 0.5);
    near(frequency(result, "root/bet-300", "JsJh", "raise-to-400"), 1.0 / 3);
}

void all_in_threshold() {
    check(standard_bets(95, 100) == std::vector<Chips>{24, 32, 48, 63, 71, 100},
          "Merge a pot bet at 95 percent");
    check(standard_bets(95, 101).at(5) == 95, "Keep 95 chips below a fractional cutoff");

    Spot spot{board, {"QsQh", "AsAh,JsJh"}, 100, 100, {25, 94, 95, 99, 100}};
    spot.ip_raise_to = {3.76, 3.8, 3.96, 4.0};

    auto result = solve(spot, 1);

    for (const auto& strategy : result.strategies) {
        if (strategy.history == "root" || strategy.history == "root/check") {
            check(strategy.actions ==
                      std::vector<std::string>{"check", "bet-25", "bet-94", "bet-100"},
                  "Merge custom openings for both players");
        }
    }

    near(frequency(result, "root/bet-25", "JsJh", "raise-to-94"), 0.25);
    near(frequency(result, "root/bet-25", "JsJh", "raise-to-100"), 0.25);

    spot.bets = {95};
    near(frequency(solve(spot, 1), "root", "QsQh", "bet-100"), 0.5);
}

void ip_raises() {
    Spot spot{board, {"QsQh", "AsAh,JsJh"}, 100, 400, {33, 50, 100, 300, 400}};
    auto result = solve(spot, 1);

    auto actions = [&](std::string_view history) {
        for (const auto& strategy : result.strategies) {
            if (strategy.history == history) return strategy.actions;
        }

        throw std::runtime_error("Missing decision");
    };

    using Actions = std::vector<std::string>;

    check(actions("root/bet-50") == Actions{"fold", "call", "raise-to-100", "raise-to-125",
                                            "raise-to-150", "raise-to-200", "raise-to-400"},
          "IP raise totals");
    check(actions("root/bet-33")[3] == "raise-to-83", "Round half chips up");
    check(actions("root/bet-100").size() == 6, "Merge 4x with jam");
    check(actions("root/bet-300") == Actions{"fold", "call", "raise-to-400"}, "Short jam");
    check(actions("root/bet-400") == Actions{"fold", "call"}, "No raise facing jam");
    check(actions("root/check/bet-50") == Actions{"fold", "call", "raise-to-400"},
          "OOP check-raises are all-in");
    check(actions("root/bet-50/raise-to-125") == Actions{"fold", "call", "raise-to-400"},
          "OOP can rejam");
    check(actions("root/bet-50/raise-to-125/raise-to-400") == Actions{"fold", "call"},
          "IP facing rejam");

    spot.ip_raise_to = {3.5, 3.5};
    result = solve(spot, 1);
    check(actions("root/bet-50") == Actions{"fold", "call", "raise-to-175", "raise-to-400"},
          "Custom raise size");

    spot.ip_raise_to = {1.5};
    invalid([&] { solve(spot, 1); });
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
    range_classes();
    delayed_average();
    convergence();
    uneven_ranges();
    bet_sizes();
    all_in_threshold();
    ip_raises();
    equilibrium();
}

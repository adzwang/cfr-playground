// Build legal betting sequences for each street, carrying commitments, pot limits and stacks forward.

#include "betting_tree.hpp"
#include "omaha.hpp"
#include "omaha_turn.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>

namespace river {
namespace {

// Round the cutoff up so a whole-chip wager below the threshold stays separate.
constexpr Chips all_in_cutoff(Chips stack) {
    return (1LL * stack * ALL_IN_THRESHOLD_PERCENT + 99) / 100;
}

}  // namespace

std::vector<Chips> standard_bets(Chips pot, Chips stack, Game game) {
    if (pot <= 0 || stack <= 0) {
        throw std::invalid_argument("Pot and stack must be positive");
    }

    constexpr std::pair<int, int> pot_fractions[] = {
        {1, 4}, {1, 3}, {1, 2}, {2, 3}, {3, 4}, {1, 1}, {5, 4}, {3, 2}, {2, 1}, {3, 1},
    };

    std::vector<Chips> bets;
    const Chips maximum = game == Game::NLH ? stack : std::min(stack, pot);
    const Chips cutoff = maximum == stack ? all_in_cutoff(stack) : maximum;

    for (auto [numerator, denominator] : pot_fractions) {
        // Round half chips up. An overbet can exceed the range of Chips before capping.
        const auto amount = (1LL * pot * numerator + denominator / 2) / denominator;

        if (amount >= cutoff) break;
        if (amount == 0 || (!bets.empty() && bets.back() == amount)) continue;

        bets.push_back(static_cast<Chips>(amount));
    }

    bets.push_back(maximum);

    return bets;
}

namespace betting {
namespace {

using enum Player;

struct Round {
    const Spot& spot;
    Street street;
    Chips pot;
    Chips stack;
    std::span<const Chips> bets;
    size_t& remaining_rivers;  // Shared construction budget for all turn histories.

    std::vector<Chips> next_sizes(Chips new_pot, Chips remaining) const {
        const auto& percentages =
            street == Street::Flop ? spot.turn_bet_percent : spot.river_bet_percent;
        if (percentages.empty()) return standard_bets(new_pot, remaining, spot.game);

        std::vector<Chips> sizes;
        for (int percent : percentages) {
            const Chips target = std::max(1LL, (1LL * new_pot * percent + 50) / 100);
            const auto bet = std::min(target, remaining);
            if (!std::ranges::contains(sizes, bet)) sizes.push_back(bet);
        }
        return sizes;
    }

    Node finish_round(Chips matched) const {
        const double stake = pot / 2.0 + matched;
        if (street == Street::River) return Node(Node::Kind::Showdown, stake);

        Node chance(Node::Kind::Chance, stake);
        if (matched == stack) {
            // An all-in on the flop still needs two public cards for showdown.
            if (street == Street::Flop) {
                chance.children.emplace_back(Node::Kind::Chance, stake);
                chance.children.front().children.emplace_back(Node::Kind::Showdown, stake);
            } else {
                chance.children.emplace_back(Node::Kind::Showdown, stake);
            }
        } else {
            // Both players have paid the same amount. Reset commitments
            // and build one betting template shared by all possible next cards.
            const Chips new_pot = pot + 2 * matched;
            const Chips remaining = stack - matched;
            const auto sizes = next_sizes(new_pot, remaining);
            const auto next = street == Street::Flop ? Street::Turn : Street::River;
            const Round round{spot, next, new_pot, remaining, sizes, remaining_rivers};
            round.check_budget();
            chance.children.push_back(round.open(OOP));
        }
        return chance;
    }

    std::set<Chips> raise_targets(Player player, Chips committed, Chips bet) const {
        if (bet == stack) return {};

        const Chips maximum = spot.game == Game::NLH ? stack : plo::pot_raise_to(pot, bet, stack);
        std::set<Chips> targets{maximum};

        // On the river only IP facing an opening lead uses the full menu.
        // Before the river either seat can use it again after every full raise.
        if (street == Street::River && (player != IP || committed != 0)) {
            return targets;
        }

        // Heads-up, our previous contribution is the amount they raised from.
        // A click repeats that increment. A short all-in is already in targets.
        const auto minimum = 2LL * bet - committed;
        const Chips cutoff = maximum == stack ? all_in_cutoff(stack) : maximum;

        for (double multiple : spot.ip_raise_to) {
            const double target = multiple == 2.0 ? minimum : std::round(bet * multiple);

            if (target >= minimum && target < cutoff) {
                targets.insert(static_cast<Chips>(target));
            }
        }

        return targets;
    }

    bool opens_all_in(Chips bet) const {
        const bool can_jam = spot.game == Game::NLH || stack <= pot;
        return can_jam && bet >= all_in_cutoff(stack);
    }

    // A one-chip opening can generate a long chain of clicks and millions of
    // branches before the solver's full memory estimate sees the built tree.
    // Count non-all-in calls iteratively first. Both seats have the same tree.
    void check_budget() const {
        if (street == Street::River) return;

        // A flop continuation has at least the check-through on the turn.
        // Bound it locally, then charge the actual turns to the shared budget.
        size_t available = remaining_rivers;
        if (!available) throw std::invalid_argument("Betting tree exceeds the Omaha memory budget");
        available--;  // Both players check.

        std::vector<std::pair<Chips, Chips>> pending;

        for (Chips bet : bets) {
            if (!opens_all_in(bet)) pending.emplace_back(0, bet);
        }

        while (!pending.empty()) {
            auto [committed, bet] = pending.back();
            pending.pop_back();

            if (available < 2) {
                throw std::invalid_argument(
                    "Raises exceed the Omaha memory budget. Use larger openings, "
                    "fewer raise sizes or adjust --memory-mib.");
            }
            available -= 2;  // Either seat could have opened.

            for (Chips target : raise_targets(IP, committed, bet)) {
                if (target < stack) pending.emplace_back(bet, target);
            }
        }
        if (street == Street::Turn) remaining_rivers = available;
    }

    Node facing(Player player, Chips committed, Chips bet) const {
        Node node(player);

        node.add("fold",
                 Node(Node::Kind::Fold, (player == OOP ? -1 : 1) * (pot / 2.0 + committed)));
        node.add("call", finish_round(bet));

        for (Chips target : raise_targets(player, committed, bet)) {
            node.add("raise-to-" + std::to_string(target),
                     facing(player == OOP ? IP : OOP, bet, target));
        }

        return node;
    }

    Node open(Player player) const {
        Node node(player);

        if (player == OOP) {
            node.add("check", open(IP));
        } else {
            node.add("check", finish_round(0));
        }

        bool jam_added = false;

        for (Chips bet : bets) {
            if (opens_all_in(bet)) {
                if (jam_added) continue;

                bet = stack;
                jam_added = true;
            }

            node.add("bet-" + std::to_string(bet), facing(player == OOP ? IP : OOP, 0, bet));
        }

        return node;
    }
};

}  // namespace

Node build(const Spot& spot, const SolveConfig& config) {
    // Charge at least one copy of a minimal river template per history.
    // Cards share its instructions. Actual CFR rows are checked after grouping.
    constexpr size_t mib = 1024 * 1024;
    const auto limit = std::min(config.omaha_memory_mib, std::numeric_limits<size_t>::max() / mib);
    constexpr size_t minimum = 9 * (sizeof(Node) + sizeof(ExecutionNode)) + 8 * sizeof(std::string);
    size_t remaining_rivers = limit * mib / minimum;
    Round first{spot, spot.street(), spot.pot, spot.stack, spot.bets, remaining_rivers};
    std::vector<Chips> openings;

    if (first.street != Street::River) {
        if (first.bets.empty()) {
            openings = standard_bets(spot.pot, spot.stack, spot.game);
            first.bets = openings;
        }
        first.check_budget();
    }

    return first.open(Player::OOP);
}

}  // namespace betting
}  // namespace river

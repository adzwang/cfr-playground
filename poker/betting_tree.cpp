#include "betting_tree.hpp"
#include "omaha.hpp"

#include <algorithm>
#include <cmath>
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

    std::vector<Chips> river_sizes(Chips new_pot, Chips remaining) const {
        if (spot.river_bet_percent.empty()) return standard_bets(new_pot, remaining, spot.game);

        std::vector<Chips> sizes;
        for (int percent : spot.river_bet_percent) {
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
            chance.children.emplace_back(Node::Kind::Showdown, stake);
        } else {
            // Both players have paid the same amount. Reset commitments
            // and build one public betting template for every river card.
            const Chips new_pot = pot + 2 * matched;
            const Chips remaining = stack - matched;
            const auto sizes = river_sizes(new_pot, remaining);
            const Round river{spot, Street::River, new_pot, remaining, sizes};
            chance.children.push_back(river.open(OOP));
        }
        return chance;
    }

    // IP can raise a lead by multiple sizes. Other raises use the legal maximum.
    std::set<Chips> raise_targets(Player player, Chips committed, Chips bet) const {
        if (bet == stack) return {};

        const Chips maximum = spot.game == Game::NLH ? stack : plo::pot_raise_to(pot, bet, stack);
        std::set<Chips> targets{maximum};

        if (player == IP && committed == 0) {
            for (double multiple : spot.ip_raise_to) {
                const double target = std::round(bet * multiple);

                if (target < maximum && (maximum < stack || target < all_in_cutoff(stack))) {
                    targets.insert(static_cast<Chips>(target));
                }
            }
        }

        return targets;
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

        const bool can_jam = spot.game == Game::NLH || stack <= pot;
        bool jam_added = false;

        for (Chips bet : bets) {
            if (can_jam && bet >= all_in_cutoff(stack)) {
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

Node build(const Spot& spot) {
    const Round first{spot, spot.street(), spot.pot, spot.stack, spot.bets};
    return first.open(Player::OOP);
}

}  // namespace betting
}  // namespace river

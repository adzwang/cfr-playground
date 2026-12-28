#include "solver.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <set>
#include <stdexcept>
#include <utility>

namespace river {
namespace {

using enum Player;

// Round the cutoff up so a whole-chip wager below the threshold stays separate.
constexpr Chips all_in_cutoff(Chips stack) {
    return (1LL * stack * ALL_IN_THRESHOLD_PERCENT + 99) / 100;
}

constexpr auto index_of(Player p) {
    return std::to_underlying(p);
}

constexpr Player opponent(Player p) {
    return p == OOP ? IP : OOP;
}

using Values = std::vector<double>;
using Matrix = std::vector<Values>;
using Reach = std::array<Values, 2>;

struct Mass {
    double total = 0;
    double by_card[deck_size]{};

    void add(const Hand& h, double w) {
        total += w;
        by_card[h.first] += w;
        by_card[h.second] += w;
    }

    double compatible(const Hand& h) const { return total - by_card[h.first] - by_card[h.second]; }
};

struct Deals {
    std::array<Range, 2> hands;
    Reach initial;
    std::array<std::vector<int>, 2> identical;
    double normalizer;

    explicit Deals(const Spot& spot) {
        for (Player p : {OOP, IP}) {
            hands[index_of(p)] = parse_range(spot.board, spot.ranges[index_of(p)]);
        }

        // Remove hands that block every possible opponent hand.
        for (Player p : {OOP, IP}) {
            Mass count;

            for (auto& h : hands[index_of(opponent(p))]) {
                count.add(h, 1);
            }

            std::erase_if(hands[index_of(p)], [&](const Hand& h) {
                // A matching pair is subtracted twice, so check borderline cases.
                if (count.compatible(h) > 0) {
                    return false;
                }

                return std::ranges::none_of(hands[index_of(opponent(p))], [&](const Hand& other) {
                    return h.first != other.first && h.first != other.second &&
                           h.second != other.first && h.second != other.second;
                });
            });

            for (auto& h : hands[index_of(p)]) {
                initial[index_of(p)].push_back(h.weight);
            }
        }

        // Look up shared combos so fold payoffs can correct for double counting.
        for (Player p : {OOP, IP}) {
            int index[deck_size][deck_size]{};
            int i = 0;

            for (auto& h : hands[index_of(opponent(p))]) {
                index[h.first][h.second] = index[h.second][h.first] = ++i;
            }

            for (auto& h : hands[index_of(p)]) {
                identical[index_of(p)].push_back(index[h.first][h.second] - 1);
            }
        }

        normalizer = expect(fold(OOP, initial[index_of(IP)], 1), OOP);

        if (!(normalizer > 0)) {
            throw std::invalid_argument("No compatible deals with positive mass");
        }
    }

    double expect(const Values& values, Player player) const {
        return std::inner_product(values.begin(), values.end(), initial[index_of(player)].begin(),
                                  0.0);
    }

    Values fold(Player player, const Values& opponent_reach, double payoff) const {
        const auto& own_hands = hands[index_of(player)];
        const auto& opponent_hands = hands[index_of(opponent(player))];

        Mass mass;

        for (size_t j = 0; j < opponent_reach.size(); j++) {
            mass.add(opponent_hands[j], opponent_reach[j]);
        }

        Values values(own_hands.size());

        for (size_t i = 0; i < values.size(); i++) {
            int same = identical[index_of(player)][i];
            double correction = same < 0 ? 0 : opponent_reach[same];

            values[i] = payoff * (mass.compatible(own_hands[i]) + correction);
        }

        return values;
    }

    Values showdown(Player player, const Values& opponent_reach, double stake) const {
        const auto& own_hands = hands[index_of(player)];
        const auto& opponent_hands = hands[index_of(opponent(player))];

        // Two linear sweeps over sorted ranges. Strict comparisons omit ties,
        // including the identical combo, so no double-block correction is needed.
        Values values(own_hands.size());

        for (int direction : {1, -1}) {
            Mass mass;
            const int num_hands = values.size();
            const int num_opponent_hands = opponent_reach.size();
            int j = direction == 1 ? 0 : num_opponent_hands - 1;

            for (int i = direction == 1 ? 0 : num_hands - 1; i >= 0 && i < num_hands;
                 i += direction) {
                const auto& hero = own_hands[i];

                while (j >= 0 && j < num_opponent_hands &&
                       direction * opponent_hands[j].rank < direction * hero.rank) {
                    mass.add(opponent_hands[j], opponent_reach[j]);
                    j += direction;
                }

                values[i] += direction * stake * mass.compatible(hero);
            }
        }

        return values;
    }
};

struct Node {
    enum class Kind { Decision, Showdown, Fold };

    Kind kind;
    Player player;      // Only used at decisions
    double payoff = 0;  // showdown stake or signed OOP fold payoff

    std::vector<std::string> actions;
    std::vector<Node> children;

    Matrix regret_sum;
    Matrix strategy_sum;

    explicit Node(Player p) : kind(Kind::Decision), player(p) {}
    Node(Kind terminal, double amount) : kind(terminal), player{}, payoff(amount) {}

    void add(std::string action, Node child) {
        actions.push_back(std::move(action));
        children.push_back(std::move(child));
    }

    void init(const Deals& deals) {
        const auto num_hands = deals.hands[index_of(player)].size();

        regret_sum = Matrix(actions.size(), Values(num_hands));
        strategy_sum = Matrix(actions.size(), Values(num_hands));
    }

    Matrix policy(bool average) const {
        Matrix strategy = average ? strategy_sum : regret_sum;

        for (size_t hand = 0; hand < strategy.front().size(); hand++) {
            double total = 0;

            for (auto& row : strategy) {
                total += row[hand];
            }

            for (auto& row : strategy) {
                row[hand] = total > 0 ? row[hand] / total : 1.0 / strategy.size();
            }
        }

        return strategy;
    }
};

struct Tree {
    const Spot& spot;
    Deals deals;
    double half;

    explicit Tree(const Spot& s) : spot(s), deals(s), half(s.pot / 2.0) {}

    // Only IP facing an opening bet has non-all-in sizes in this tree.
    std::set<Chips> raise_targets(Player player, Chips committed, Chips bet) const {
        if (bet == spot.stack) return {};

        std::set<Chips> targets{spot.stack};

        if (player == IP && committed == 0) {
            for (double multiple : spot.ip_raise_to) {
                const double target = std::round(bet * multiple);

                if (target < all_in_cutoff(spot.stack)) {
                    targets.insert(static_cast<Chips>(target));
                }
            }
        }

        return targets;
    }

    Node facing(Player player, Chips committed, Chips bet) const {
        Node node(player);

        node.add("fold", Node(Node::Kind::Fold, (player == OOP ? -1 : 1) * (half + committed)));
        node.add("call", Node(Node::Kind::Showdown, half + bet));

        for (Chips target : raise_targets(player, committed, bet)) {
            node.add("raise-to-" + std::to_string(target), facing(opponent(player), bet, target));
        }

        node.init(deals);

        return node;
    }

    Node open(Player player) const {
        Node node(player);

        if (player == OOP) {
            node.add("check", open(IP));
        } else {
            node.add("check", Node(Node::Kind::Showdown, half));
        }

        bool jam_added = false;

        for (Chips bet : spot.bets) {
            if (bet >= all_in_cutoff(spot.stack)) {
                if (jam_added) continue;

                bet = spot.stack;
                jam_added = true;
            }

            node.add("bet-" + std::to_string(bet), facing(opponent(player), 0, bet));
        }

        node.init(deals);

        return node;
    }

    enum class Mode { Train, Average, BestResponse };

    // Returns one counterfactual value per hand of player. Opponent reach is
    // already included at the leaves, so opponent branches simply add.
    Values walk(Node& node, Player player, const Values& own_reach, const Values& opponent_reach,
                Mode mode) const {
        if (node.kind == Node::Kind::Showdown) {
            return deals.showdown(player, opponent_reach, node.payoff);
        }

        if (node.kind == Node::Kind::Fold) {
            return deals.fold(player, opponent_reach, player == OOP ? node.payoff : -node.payoff);
        }

        bool acting = node.player == player;
        auto strategy = node.policy(mode != Mode::Train);

        Matrix action_util;
        Values node_util(own_reach.size());

        // Follow each action with the updated reach of the player who took it.
        for (size_t action = 0; action < strategy.size(); action++) {
            Values next_reach = acting ? own_reach : opponent_reach;

            for (size_t hand = 0; hand < next_reach.size(); hand++) {
                next_reach[hand] *= strategy[action][hand];
            }

            action_util.push_back(
                acting ? walk(node.children[action], player, next_reach, opponent_reach, mode)
                       : walk(node.children[action], player, own_reach, next_reach, mode));

            for (size_t hand = 0; hand < node_util.size(); hand++) {
                double util = action_util.back()[hand];

                if (!acting) {
                    node_util[hand] += util;
                } else if (mode == Mode::BestResponse) {
                    node_util[hand] = action == 0 ? util : std::max(node_util[hand], util);
                } else {
                    node_util[hand] += strategy[action][hand] * util;
                }
            }
        }

        // Update each private hand independently, clipping cumulative regret at zero.
        if (acting && mode == Mode::Train) {
            for (size_t action = 0; action < strategy.size(); action++) {
                for (size_t hand = 0; hand < node_util.size(); hand++) {
                    double& regret_sum = node.regret_sum[action][hand];
                    regret_sum =
                        std::max(0.0, regret_sum + action_util[action][hand] - node_util[hand]);

                    node.strategy_sum[action][hand] += own_reach[hand] * strategy[action][hand];
                }
            }
        }

        return node_util;
    }

    double evaluate(Node& root, Player p, Mode mode) const {
        auto values =
            walk(root, p, deals.initial[index_of(p)], deals.initial[index_of(opponent(p))], mode);

        return deals.expect(values, p) / deals.normalizer;
    }

    void collect(const Node& node, std::string history, Result& result) const {
        if (node.kind != Node::Kind::Decision) {
            return;
        }

        Strategy s{history, node.player, node.actions, {}, node.policy(true)};

        for (auto& h : deals.hands[index_of(node.player)]) {
            s.hands.push_back(h.name());
        }

        result.strategies.push_back(std::move(s));

        for (size_t a = 0; a < node.actions.size(); a++) {
            collect(node.children[a], history + "/" + node.actions[a], result);
        }
    }
};
}  // namespace

std::vector<Chips> standard_bets(Chips pot, Chips stack) {
    if (pot <= 0 || stack <= 0) {
        throw std::invalid_argument("Pot and stack must be positive");
    }

    constexpr std::pair<int, int> pot_fractions[] = {
        {1, 4}, {1, 3}, {1, 2}, {2, 3}, {3, 4}, {1, 1}, {5, 4}, {3, 2}, {2, 1}, {3, 1},
    };

    std::vector<Chips> bets;

    for (auto [numerator, denominator] : pot_fractions) {
        // Round half chips up. An overbet can exceed the range of Chips before capping.
        const auto amount = (1LL * pot * numerator + denominator / 2) / denominator;

        if (amount >= all_in_cutoff(stack)) break;
        if (amount == 0 || (!bets.empty() && bets.back() == amount)) continue;

        bets.push_back(static_cast<Chips>(amount));
    }

    bets.push_back(stack);

    return bets;
}

Result solve(const Spot& spot, IterationCount iterations) {
    if (iterations <= 0 || spot.pot <= 0 || spot.stack <= 0 || spot.bets.empty()) {
        throw std::invalid_argument(
            "Expected positive iterations, pot, stack and at least one bet");
    }

    std::set<Chips> seen;

    for (Chips b : spot.bets) {
        if (b <= 0 || b > spot.stack || !seen.insert(b).second) {
            throw std::invalid_argument(
                "Bets must be unique, positive and no larger than the stack");
        }
    }

    for (double multiple : spot.ip_raise_to) {
        if (!std::isfinite(multiple) || multiple < 2.0) {
            throw std::invalid_argument("IP must raise to at least 2x the opening bet or jam");
        }
    }

    Tree tree(spot);
    auto root = tree.open(OOP);

    using enum Tree::Mode;

    for (IterationCount t = 0; t < iterations; t++) {
        for (Player p : {OOP, IP}) {
            tree.evaluate(root, p, Train);
        }
    }

    Result result{};

    result.oop_ev = tree.half + tree.evaluate(root, OOP, Average);
    result.exploitability =
        (tree.evaluate(root, OOP, BestResponse) + tree.evaluate(root, IP, BestResponse)) / 2;

    tree.collect(root, "root", result);

    return result;
}
}  // namespace river

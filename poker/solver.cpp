#include "solver.hpp"
#include "omaha.hpp"
#include "root_workers.hpp"
#include "showdown.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <deque>
#include <experimental/simd>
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

// Terminal sweeps only need two card IDs. Store them next to each other
// in the same order as the sorted hands and reach vectors.
struct HoleCards {
    std::uint8_t first;
    std::uint8_t second;

    HoleCards(const Hand& hand)
        : first(static_cast<std::uint8_t>(hand.first)),
          second(static_cast<std::uint8_t>(hand.second)) {}
};

using Blockers = std::vector<HoleCards>;

struct Mass {
    double total = 0;
    double by_card[deck_size]{};

    void add(HoleCards h, double w) {
        if (w == 0) return;

        total += w;
        by_card[h.first] += w;
        by_card[h.second] += w;
    }

    double compatible(HoleCards h) const { return total - by_card[h.first] - by_card[h.second]; }
};

// All hero combos of the same rank have the same opponent rank boundaries.
// Blocked cards and reach weights still depend on the individual hands and history.
struct RankGroup {
    size_t begin;
    size_t end;
    size_t weaker_end;
    size_t stronger_begin;
};

using RankGroups = std::vector<RankGroup>;

RankGroups group_ranks(const Range& own, const Range& opponents) {
    RankGroups groups;
    size_t i = 0;
    size_t j = 0;

    while (i < own.size()) {
        const size_t begin = i;
        const auto rank = own[i].rank;

        while (i < own.size() && own[i].rank == rank) {
            i++;
        }

        while (j < opponents.size() && opponents[j].rank < rank) {
            j++;
        }

        const size_t weaker_end = j;

        while (j < opponents.size() && opponents[j].rank == rank) {
            j++;
        }

        groups.push_back({begin, i, weaker_end, j});
    }

    return groups;
}

void evaluate_showdown(const Blockers& own, const Blockers& opponents, const RankGroups& groups,
                       std::span<const double> reach, double stake, std::span<double> values) {
    Mass wins;
    size_t j = 0;

    for (const auto& group : groups) {
        for (; j < group.weaker_end; j++) {
            wins.add(opponents[j], reach[j]);
        }

        for (size_t i = group.begin; i < group.end; i++) {
            // if our opponents win with some mass by some hand, then
            // then if own[i] blocks it, we remove that mass.
            values[i] = stake * wins.compatible(own[i]);
        }
    }

    Mass losses;
    j = opponents.size();

    for (auto group = groups.rbegin(); group != groups.rend(); ++group) {
        while (j > group->stronger_begin) {
            --j;
            losses.add(opponents[j], reach[j]);
        }

        for (size_t i = group->begin; i < group->end; i++) {
            values[i] -= stake * losses.compatible(own[i]);
        }
    }
}

struct Deals {
    struct Scratch {};
    std::array<Range, 2> hands;
    Reach initial;
    std::array<Blockers, 2> blockers;
    std::array<RankGroups, 2> groups;
    std::array<std::vector<int>, 2> identical;
    double normalizer;

    Deals(const Spot& spot, const SolveConfig&) {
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

            blockers[index_of(p)].reserve(hands[index_of(p)].size());

            for (auto& h : hands[index_of(p)]) {
                initial[index_of(p)].push_back(h.weight);
                blockers[index_of(p)].emplace_back(h);
            }
        }

        // Rank boundaries and overlapping combos stay fixed for the whole solve.
        for (Player p : {OOP, IP}) {
            groups[index_of(p)] = group_ranks(hands[index_of(p)], hands[index_of(opponent(p))]);

            int index[deck_size][deck_size]{};
            int i = 0;

            for (auto& h : hands[index_of(opponent(p))]) {
                index[h.first][h.second] = index[h.second][h.first] = ++i;
            }

            for (auto& h : hands[index_of(p)]) {
                identical[index_of(p)].push_back(index[h.first][h.second] - 1);
            }
        }

        Values compatible(hands[index_of(OOP)].size());
        Scratch scratch;
        fold(OOP, initial[index_of(IP)], 1, compatible, scratch);
        normalizer = expect(compatible, OOP);

        if (!(normalizer > 0)) {
            throw std::invalid_argument("No compatible deals with positive mass");
        }
    }

    double expect(const Values& values, Player player) const {
        return std::inner_product(values.begin(), values.end(), initial[index_of(player)].begin(),
                                  0.0);
    }

    void showdown(Player player, const Values& opponent_reach, double stake, Values& values,
                  Scratch&) const {
        evaluate_showdown(blockers[index_of(player)], blockers[index_of(opponent(player))],
                          groups[index_of(player)], opponent_reach, stake, values);
    }

    void fold(Player player, const Values& opponent_reach, double payoff, Values& values,
              Scratch&) const {
        const auto& own_hands = blockers[index_of(player)];
        const auto& opponent_hands = blockers[index_of(opponent(player))];

        Mass mass;

        for (size_t j = 0; j < opponent_reach.size(); j++) {
            mass.add(opponent_hands[j], opponent_reach[j]);
        }

        for (size_t i = 0; i < values.size(); i++) {
            int same = identical[index_of(player)][i];
            double correction = same < 0 ? 0 : opponent_reach[same];

            values[i] = payoff * (mass.compatible(own_hands[i]) + correction);
        }
    }
};

}  // namespace

void showdown(const Range& own_hands, const Range& opponent_hands,
              std::span<const double> opponent_reach, double stake, std::span<double> values) {
    const auto groups = group_ranks(own_hands, opponent_hands);
    const Blockers own(own_hands.begin(), own_hands.end());
    const Blockers opponents(opponent_hands.begin(), opponent_hands.end());
    evaluate_showdown(own, opponents, groups, opponent_reach, stake, values);
}

namespace {

// Each worker reuses these vectors at the same depth across actions and iterations.
struct Workspace {
    Matrix strategy;
    Matrix action_util;
    Values next_reach;
    Values totals;

    void prepare(size_t actions, size_t hands, size_t own_hands) {
        if (strategy.size() < actions) {
            strategy.resize(actions);
            action_util.resize(actions);
        }

        next_reach.resize(hands);
        totals.resize(hands);

        for (size_t action = 0; action < actions; action++) {
            strategy[action].resize(hands);
            action_util[action].resize(own_hands);
        }
    }
};

struct Update {
    Algorithm algorithm;
    double average_weight;
    double positive_discount = 1;
    double negative_discount = 1;

    Update(const SolveConfig& config, IterationCount iteration) : algorithm(config.algorithm) {
        const double age = std::max(0, iteration - config.averaging_delay);
        average_weight = config.linear_averaging ? age : double(age > 0);

        if (algorithm == Algorithm::DCFR) {
            // DCFR(1.5, 0, 2). Apply the previous round's discount before
            // adding this round's regret. Quadratic weights give the same
            // normalised average as discounting the running strategy sum.
            const double previous = iteration - 1;
            const double factor = previous * std::sqrt(previous);

            positive_discount = factor / (factor + 1);
            negative_discount = 0.5;
            average_weight = age * age;
        }
    }
};

// Regrets and strategy sums have separate storage and never alias the
// input rows. Making that explicit lets GCC vectorise the hand updates.
void update_row(const Update& update, size_t hands, const double* action_util,
                const double* node_util, const double* own_reach, const double* strategy,
                double* __restrict__ regrets, double* __restrict__ strategy_sum) {
    for (size_t hand = 0; hand < hands; hand++) {
        double regret = regrets[hand];

        if (update.algorithm == Algorithm::DCFR) {
            regret *= regret > 0 ? update.positive_discount : update.negative_discount;
        }

        regret = regret + action_util[hand] - node_util[hand];

        if (update.algorithm == Algorithm::CFRPlus) {
            regret = std::max(0.0, regret);
        }

        regrets[hand] = regret;
        strategy_sum[hand] += update.average_weight * own_reach[hand] * strategy[hand];
    }
}

void normalise(const Values& weights, const Values& totals, double uniform, Values& probabilities) {
    namespace simd = std::experimental;
    using Batch = simd::native_simd<double>;
    const size_t hands = totals.size();
    size_t hand = 0;

    for (; hand + Batch::size() <= hands; hand += Batch::size()) {
        Batch total(totals.data() + hand, simd::element_aligned);
        Batch weight(weights.data() + hand, simd::element_aligned);
        const auto empty = total == 0.0;

        // Select uniform / 1 for hands with no positive weights. The
        // denominator must be valid in every lane before the division.
        simd::where(empty, total) = 1.0;
        simd::where(empty, weight) = uniform;

        const auto prob = simd::max(weight, Batch(0.0)) / total;
        prob.copy_to(probabilities.data() + hand, simd::element_aligned);
    }

    for (; hand < hands; hand++) {
        const double weight = std::max(0.0, weights[hand]);
        probabilities[hand] = totals[hand] > 0 ? weight / totals[hand] : uniform;
    }
}

struct Node {
    enum class Kind { Decision, Showdown, Fold };

    Kind kind;
    Player player;      // Only used at decisions
    double payoff = 0;  // showdown stake or signed OOP fold payoff

    std::vector<std::string> actions;
    std::vector<Node> children;

    Matrix current_strategy;
    bool strategy_dirty = true;
    Matrix regret_sum;
    Matrix strategy_sum;

    explicit Node(Player p) : kind(Kind::Decision), player(p) {}
    Node(Kind terminal, double amount) : kind(terminal), player{}, payoff(amount) {}

    void add(std::string action, Node child) {
        actions.push_back(std::move(action));
        children.push_back(std::move(child));
    }

    void init(const Reach& initial) {
        if (kind != Kind::Decision) return;

        const auto num_hands = initial[index_of(player)].size();

        for (auto& child : children) {
            child.init(initial);
        }

        current_strategy = Matrix(actions.size(), Values(num_hands));
        regret_sum = Matrix(actions.size(), Values(num_hands));
        strategy_sum = Matrix(actions.size(), Values(num_hands));
    }

    void policy(bool average, Matrix& strategy, Values& totals) const {
        const Matrix& weights = average ? strategy_sum : regret_sum;
        const double uniform = 1.0 / actions.size();

        std::ranges::fill(totals, 0.0);

        for (const auto& row : weights) {
            for (size_t hand = 0; hand < totals.size(); hand++) {
                totals[hand] += std::max(0.0, row[hand]);
            }
        }

        for (size_t action = 0; action < actions.size(); action++) {
            normalise(weights[action], totals, uniform, strategy[action]);
        }
    }
};

struct BettingTree {
    const Spot& spot;
    double half;

    explicit BettingTree(const Spot& s) : spot(s), half(s.pot / 2.0) {}

    // IP can raise a lead by multiple sizes. Other raises use the legal maximum.
    std::set<Chips> raise_targets(Player player, Chips committed, Chips bet) const {
        if (bet == spot.stack) return {};

        const Chips maximum =
            spot.game == Game::NLH ? spot.stack : plo::pot_raise_to(spot.pot, bet, spot.stack);
        std::set<Chips> targets{maximum};

        if (player == IP && committed == 0) {
            for (double multiple : spot.ip_raise_to) {
                const double target = std::round(bet * multiple);

                if (target < maximum &&
                    (maximum < spot.stack || target < all_in_cutoff(spot.stack))) {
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

        return node;
    }

    Node open(Player player) const {
        Node node(player);

        if (player == OOP) {
            node.add("check", open(IP));
        } else {
            node.add("check", Node(Node::Kind::Showdown, half));
        }

        const bool can_jam = spot.game == Game::NLH || spot.stack <= spot.pot;
        bool jam_added = false;

        for (Chips bet : spot.bets) {
            if (can_jam && bet >= all_in_cutoff(spot.stack)) {
                if (jam_added) continue;

                bet = spot.stack;
                jam_added = true;
            }

            node.add("bet-" + std::to_string(bet), facing(opponent(player), 0, bet));
        }

        return node;
    }
};

// Estimate the main allocations before expanding "all" or allocating a strategy
// matrix. Estimate scratch space once per traversal depth, shared by siblings.
void check_omaha_memory(const Spot& spot, const SolveConfig& config, const Node& root) {
    const size_t oop = plo::range_size(spot.game, spot.board, spot.ranges[0]);
    const size_t ip = plo::range_size(spot.game, spot.board, spot.ranges[1]);
    constexpr size_t mib = 1024 * 1024;
    const size_t threads = std::min(config.threads, root.actions.size());
    size_t bytes = plo::Deals::estimate_bytes(spot.game, oop, ip, threads, config.suit_isomorphism);

    std::vector<size_t> scratch;

    auto account = [&](auto& self, const Node& node, size_t depth) -> void {
        if (node.kind != Node::Kind::Decision) return;

        const size_t hands = node.player == OOP ? oop : ip;
        const size_t actions = node.actions.size();

        bytes += hands * actions * 3 * sizeof(double);

        if (config.collect_strategies) {
            bytes += hands * (actions * sizeof(double) + sizeof(std::string));
        }

        if (scratch.size() <= depth) scratch.push_back(0);

        const size_t workspace = (2 + 2 * actions) * std::max(oop, ip) * sizeof(double);
        scratch[depth] = std::max(scratch[depth], workspace);

        for (const auto& child : node.children) {
            self(self, child, depth + 1);
        }
    };

    account(account, root, 0);
    bytes += scratch.front();
    bytes += threads * std::accumulate(scratch.begin() + 1, scratch.end(), size_t{0});
    if (threads > 1) bytes += threads * oop * sizeof(double);

    const size_t estimate = (bytes + mib - 1) / mib;

    if (estimate > config.omaha_memory_mib) {
        throw std::invalid_argument(
            "Estimated Omaha solve size " + std::to_string(estimate) + " MiB exceeds " +
            std::to_string(config.omaha_memory_mib) +
            " MiB budget. Narrow ranges, simplify the tree or adjust --memory-mib.");
    }
}

template <typename GameDeals>
struct Tree {
    struct alignas(64) Worker {
        std::deque<Workspace> workspaces;
        Values root_reach;
        typename GameDeals::Scratch scratch;
    };

    GameDeals deals;
    Values root_util;
    std::vector<Worker> workers;
    RootWorkers pool;

    Tree(const Spot& spot, const SolveConfig& config, size_t threads)
        : deals(spot, config), workers(threads), pool(threads) {}

    enum class Mode { Train, Average, BestResponse };

    // Writes one counterfactual value per hand of player. Opponent reach is
    // already included at the leaves, so opponent branches simply add.
    void walk(Node& node, Player player, const Values& own_reach, const Values& opponent_reach,
              Mode mode, const Update* update, size_t depth, Values& node_util, Worker& worker) {
        if (node.kind == Node::Kind::Showdown) {
            deals.showdown(player, opponent_reach, node.payoff, node_util, worker.scratch);
            return;
        }

        if (node.kind == Node::Kind::Fold) {
            const double payoff = player == OOP ? node.payoff : -node.payoff;
            deals.fold(player, opponent_reach, payoff, node_util, worker.scratch);
            return;
        }

        const bool acting = node.player == player;
        const auto& reach = acting ? own_reach : opponent_reach;
        const auto num_actions = node.actions.size();

        auto& workspaces = worker.workspaces;
        if (workspaces.size() <= depth) workspaces.resize(depth + 1);

        auto& work = workspaces[depth];
        work.prepare(num_actions, reach.size(), own_reach.size());

        // Alternating traversals use a policy twice between regret updates.
        // Best responses read the average without overwriting the training cache.
        if (mode != Mode::Train) {
            node.policy(true, work.strategy, work.totals);
        } else if (node.strategy_dirty) {
            node.policy(false, node.current_strategy, work.totals);
            node.strategy_dirty = false;
        }

        const auto& policy = mode == Mode::Train ? node.current_strategy : work.strategy;
        std::ranges::fill(node_util, 0.0);

        auto visit = [&](size_t action, Worker& owner, Values& next) {
            const auto& strategy = policy[action];

            for (size_t hand = 0; hand < reach.size(); hand++) {
                next[hand] = reach[hand] * strategy[hand];
            }

            walk(node.children[action], player, acting ? next : own_reach,
                 acting ? opponent_reach : next, mode, update, depth + 1, work.action_util[action],
                 owner);
        };

        const bool parallel = depth == 0 && pool.size() > 1;

        if (parallel) {
            pool.run(num_actions, [&](size_t id, size_t action) {
                auto& owner = workers[id];
                owner.root_reach.resize(reach.size());
                visit(action, owner, owner.root_reach);
            });
        }

        // Combine in action order regardless of which worker finished first.
        for (size_t action = 0; action < num_actions; action++) {
            if (!parallel) visit(action, worker, work.next_reach);

            const auto& strategy = policy[action];
            const auto& action_util = work.action_util[action];

            for (size_t hand = 0; hand < node_util.size(); hand++) {
                const double util = action_util[hand];

                if (!acting) {
                    node_util[hand] += util;
                } else if (mode == Mode::BestResponse) {
                    node_util[hand] = action == 0 ? util : std::max(node_util[hand], util);
                } else {
                    node_util[hand] += strategy[hand] * util;
                }
            }
        }

        if (!acting || mode != Mode::Train) return;

        node.strategy_dirty = true;

        for (size_t action = 0; action < num_actions; action++) {
            update_row(*update, node_util.size(), work.action_util[action].data(), node_util.data(),
                       own_reach.data(), policy[action].data(), node.regret_sum[action].data(),
                       node.strategy_sum[action].data());
        }
    }

    double evaluate(Node& root, Player player, Mode mode, const Update* update = nullptr) {
        const auto& own = deals.initial[index_of(player)];
        const auto& opp = deals.initial[index_of(opponent(player))];

        root_util.resize(own.size());
        walk(root, player, own, opp, mode, update, 0, root_util, workers.front());

        return deals.expect(root_util, player) / deals.normalizer;
    }

    void collect(const Node& node, std::string history, Result& result) const {
        if (node.kind != Node::Kind::Decision) {
            return;
        }

        Values totals(deals.initial[index_of(node.player)].size());
        Strategy s{history, node.player, node.actions, {}, Matrix(node.actions.size(), totals)};
        node.policy(true, s.probabilities, totals);

        if constexpr (std::is_same_v<GameDeals, plo::Deals>) {
            deals.expand_strategy(s);
        }

        s.hands.reserve(deals.hands[index_of(node.player)].size());

        for (auto& h : deals.hands[index_of(node.player)]) {
            s.hands.push_back(h.name());
        }

        result.strategies.push_back(std::move(s));

        for (size_t a = 0; a < node.actions.size(); a++) {
            collect(node.children[a], history + "/" + node.actions[a], result);
        }
    }
};

template <typename GameDeals>
Result train(const Spot& spot, const SolveConfig& config, Node& root) {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();

    Tree<GameDeals> tree(spot, config, std::min(config.threads, root.actions.size()));
    root.init(tree.deals.initial);

    using Mode = typename Tree<GameDeals>::Mode;

    Result result{};
    result.stats.threads = tree.pool.size();

    for (int p : {0, 1}) {
        result.stats.hands[p] = tree.deals.hands[p].size();
        result.stats.policy_rows[p] = tree.deals.initial[p].size();
    }

    if constexpr (std::is_same_v<GameDeals, plo::Deals>) {
        result.stats.blocker_slots = tree.deals.slot_count();
    }

    const auto training_start = Clock::now();
    const bool monitor = config.target_exploitability.has_value() || config.on_progress;

    while (result.iterations < config.max_iterations) {
        result.iterations++;
        Update update(config, result.iterations);

        for (Player player : {OOP, IP}) {
            tree.evaluate(root, player, Mode::Train, &update);
        }

        if (result.iterations <= config.averaging_delay) continue;

        const bool checkpoint = monitor && result.iterations % config.evaluation_interval == 0;

        if (!checkpoint && result.iterations < config.max_iterations) continue;

        const double oop_response = tree.evaluate(root, OOP, Mode::BestResponse);
        const double ip_response = tree.evaluate(root, IP, Mode::BestResponse);
        result.exploitability = std::max(0.0, (oop_response + ip_response) / 2);

        if (config.on_progress) {
            const double seconds = std::chrono::duration<double>(Clock::now() - start).count();
            config.on_progress({result.iterations, result.exploitability, seconds});
        }

        if (config.target_exploitability &&
            result.exploitability <= *config.target_exploitability * spot.pot) {
            result.target_reached = true;
            break;
        }
    }

    result.stats.iteration_seconds =
        std::chrono::duration<double>(Clock::now() - training_start).count();
    result.oop_ev = spot.pot / 2.0 + tree.evaluate(root, OOP, Mode::Average);
    if (config.collect_strategies) {
        tree.collect(root, "root", result);
    }

    return result;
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

Result solve(const Spot& spot, const SolveConfig& config) {
    if (config.threads == 0) throw std::invalid_argument("Expected at least one thread");

    if (config.evaluation_interval <= 0 || config.averaging_delay < 0 ||
        config.averaging_delay >= config.max_iterations) {
        throw std::invalid_argument(
            "Expected a positive interval and a delay shorter than the solve");
    }

    if (config.target_exploitability &&
        (!std::isfinite(*config.target_exploitability) || *config.target_exploitability < 0)) {
        throw std::invalid_argument("Invalid exploitability target");
    }

    if (config.algorithm == Algorithm::DCFR && config.linear_averaging) {
        throw std::invalid_argument("DCFR uses quadratic averaging");
    }

    if (config.max_iterations <= 0 || spot.pot <= 0 || spot.stack <= 0 || spot.bets.empty()) {
        throw std::invalid_argument(
            "Expected positive iterations, pot, stack and at least one bet");
    }

    std::set<Chips> seen;

    for (Chips b : spot.bets) {
        if (spot.game != Game::NLH && b > spot.pot) {
            throw std::invalid_argument("An Omaha opening bet cannot exceed the pot");
        }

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

    auto root = BettingTree(spot).open(OOP);

    if (spot.game == Game::NLH) {
        return train<Deals>(spot, config, root);
    }

    check_omaha_memory(spot, config, root);

    return train<plo::Deals>(spot, config, root);
}

Result solve(const Spot& spot, IterationCount iterations) {
    SolveConfig config;
    config.max_iterations = iterations;

    return solve(spot, config);
}
}  // namespace river

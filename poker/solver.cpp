#include "solver.hpp"
#include "betting_tree.hpp"
#include "omaha.hpp"
#include "omaha_turn.hpp"
#include "root_workers.hpp"
#include "showdown.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <deque>
#include <experimental/simd>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <span>
#include <stdexcept>
#include <utility>

namespace river {
namespace {

using enum Player;
using betting::Node;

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

// Every decision uses the same slice in all three arrays. The action rows
// within a decision are contiguous and each contains one entry per hand.
struct TrainingStorage {
    Values current_strategy;
    Values regret_sum;
    Values strategy_sum;

    explicit TrainingStorage(size_t cells)
        : current_strategy(cells), regret_sum(cells), strategy_sum(cells) {}
};

struct MatrixView {
    std::span<double> entries;
    size_t hands;

    std::span<double> operator[](size_t action) const {
        return entries.subspan(action * hands, hands);
    }
};

// Each worker reuses these vectors at the same depth across actions and iterations.
struct Workspace {
    Values strategy;
    Matrix action_util;
    Values next_reach;
    Values totals;

    void prepare(size_t actions, size_t hands, size_t own_hands) {
        if (action_util.size() < actions) action_util.resize(actions);
        if (strategy.size() < actions * hands) strategy.resize(actions * hands);

        next_reach.resize(hands);
        totals.resize(hands);

        for (size_t action = 0; action < actions; action++) {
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

void normalise(std::span<const double> weights, const Values& totals, double uniform,
               std::span<double> probabilities) {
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

// Assign disjoint slices in traversal order before starting the workers.
size_t layout(Node& node, const Reach& initial, const plo::Runouts* runouts, size_t next = 0) {
    if (node.kind == Node::Kind::Chance) {
        // Until layout, a chance node has just one betting template.
        // Each legal representative needs independent CFR state.
        node.children.resize(runouts->rivers.size(), node.children.front());
        for (size_t r = 0; r < node.children.size(); r++)
            next = layout(node.children[r], runouts->rivers[r].deals.initial, nullptr, next);
        return next;
    }
    if (node.kind != Node::Kind::Decision) return next;

    node.offset = next;
    next += node.actions.size() * initial[index_of(node.player)].size();

    for (auto& child : node.children) {
        next = layout(child, initial, runouts, next);
    }

    return next;
}

void compute_policy(const Node& node, std::span<const double> weights, auto& strategy,
                    Values& totals) {
    const auto hands = totals.size();
    const double uniform = 1.0 / node.actions.size();

    std::ranges::fill(totals, 0.0);

    for (size_t action = 0; action < node.actions.size(); action++) {
        const auto row = weights.subspan(node.offset + action * hands, hands);

        for (size_t hand = 0; hand < hands; hand++) {
            totals[hand] += std::max(0.0, row[hand]);
        }
    }

    for (size_t action = 0; action < node.actions.size(); action++) {
        const auto row = weights.subspan(node.offset + action * hands, hands);
        normalise(row, totals, uniform, strategy[action]);
    }
}

// Keep the selected hands from the memory check. Only "all" has a closed-form
// count, so defer allocating it until the whole tree fits the budget.
std::array<plo::Range, 2> prepare_ranges(const Spot& spot, const SolveConfig& config,
                                         const Node& root) {
    constexpr size_t mib = 1024 * 1024;
    std::array<plo::Range, 2> ranges;
    std::array<size_t, 2> counts{};

    // Bound the temporary expansion even for filters matching millions of hands.
    const size_t budget =
        std::min(config.omaha_memory_mib, std::numeric_limits<size_t>::max() / mib) * mib;
    const size_t per_hand = plo::Deals::estimate_bytes(spot.game, 1, 0, 1, false);
    size_t remaining = budget / per_hand;

    for (size_t p : {0, 1}) {
        if (spot.ranges[p] == "all") {
            counts[p] = plo::range_size(spot.game, spot.board, "all");
        } else {
            ranges[p] = plo::parse_range(spot.game, spot.board, spot.ranges[p], remaining);
            counts[p] = ranges[p].size();
            remaining -= counts[p];
        }
    }

    const auto [oop, ip] = counts;
    const size_t threads = std::min(config.threads, root.actions.size());
    size_t bytes = plo::Deals::estimate_bytes(spot.game, oop, ip, threads, config.suit_isomorphism);

    if (config.suit_isomorphism && config.collect_strategies) {
        bytes +=
            (oop + ip) * (sizeof(std::pair<std::uint64_t, std::string>) + sizeof(std::uint64_t));
    }

    if (spot.street() == Street::Turn) {
        // Per-board ranks, blocker rows, reach projections and output mappings.
        // The much larger subset ID lists are shared by all river boards.
        bytes += plo::Runouts::estimate_bytes(oop + ip, threads);
    }

    std::vector<size_t> scratch;

    auto account = [&](auto& self, const Node& node, size_t depth, size_t copies) -> void {
        if (node.kind == Node::Kind::Chance) {
            self(self, node.children.front(), depth + 1, plo::Runouts::max_rivers);
            return;
        }
        if (node.kind != Node::Kind::Decision) return;

        const size_t hands = node.player == OOP ? oop : ip;
        const size_t actions = node.actions.size();

        bytes += copies * (hands * actions * 3 * sizeof(double) + actions * sizeof(Node));

        if (config.collect_strategies) {
            bytes += copies *
                     (hands * (actions * sizeof(double) + sizeof(std::string)) + sizeof(Strategy));
        }

        // A chance node consumes a depth without a decision workspace.
        if (scratch.size() <= depth) scratch.resize(depth + 1);

        const size_t workspace = (2 + 2 * actions) * std::max(oop, ip) * sizeof(double);
        scratch[depth] = std::max(scratch[depth], workspace);

        for (const auto& child : node.children) {
            self(self, child, depth + 1, copies);
        }
    };

    account(account, root, 0, 1);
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

    for (size_t p : {0, 1}) {
        if (spot.ranges[p] == "all") {
            ranges[p] = plo::parse_range(spot.game, spot.board, "all");
        }
    }

    return ranges;
}

template <typename GameDeals>
struct Tree {
    struct alignas(64) Worker {
        std::deque<Workspace> workspaces;
        Values root_reach;
        plo::Runouts::Workspace river;
        typename GameDeals::Scratch scratch;
    };

    GameDeals deals;
    std::unique_ptr<plo::Runouts> runouts;
    std::optional<size_t> sample;
    std::optional<Update> sampled_update;
    TrainingStorage storage;
    Values root_util;
    std::vector<Worker> workers;
    RootWorkers pool;

    Tree(Node& root, GameDeals&& game_deals, size_t threads, std::unique_ptr<plo::Runouts> rivers)
        : deals(std::move(game_deals)),
          runouts(std::move(rivers)),
          storage(layout(root, deals.initial, runouts.get())),
          workers(threads),
          pool(threads) {}

    enum class Mode { Train, Average, BestResponse };

    void walk_chance(Node& node, Player player, const Values& own_reach,
                     const Values& opponent_reach, Mode mode, const Update* update, size_t depth,
                     Values& values, Worker& worker) {
        const auto p = index_of(player);
        auto& work = worker.river;
        std::ranges::fill(values, 0.0);

        const bool sampled = mode == Mode::Train && sample.has_value();
        const size_t first = sampled ? *sample : 0;
        const size_t end = sampled ? first + 1 : runouts->rivers.size();

        for (size_t r = first; r < end; r++) {
            const auto& river = runouts->rivers[r];
            runouts->gather(river, p, own_reach, work);
            runouts->gather(river, 1 - p, opponent_reach, work);
            work.values.resize(work.reach[p].size());

            walk(node.children[r], player, work.reach[p], work.reach[1 - p], mode,
                 sampled ? &*sampled_update : update, depth + 1, work.values, worker, river.deals);

            runouts->scatter(river, p, work.values, values, sampled);
        }
    }

    // Writes one counterfactual value per hand of player. Opponent reach is
    // already included at the leaves, so opponent branches simply add.
    void walk(Node& node, Player player, const Values& own_reach, const Values& opponent_reach,
              Mode mode, const Update* update, size_t depth, Values& node_util, Worker& worker,
              const GameDeals& street) {
        if constexpr (std::is_same_v<GameDeals, plo::Deals>) {
            if (node.kind == Node::Kind::Chance) {
                walk_chance(node, player, own_reach, opponent_reach, mode, update, depth, node_util,
                            worker);
                return;
            }
        }

        if (node.kind == Node::Kind::Showdown) {
            street.showdown(player, opponent_reach, node.payoff, node_util, worker.scratch);
            return;
        }

        if (node.kind == Node::Kind::Fold) {
            const double payoff = player == OOP ? node.payoff : -node.payoff;
            street.fold(player, opponent_reach, payoff, node_util, worker.scratch);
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
        MatrixView policy{work.strategy, reach.size()};

        if (mode == Mode::Train) {
            policy.entries = std::span(storage.current_strategy)
                                 .subspan(node.offset, num_actions * reach.size());

            if (node.strategy_dirty) {
                compute_policy(node, storage.regret_sum, policy, work.totals);
                node.strategy_dirty = false;
            }
        } else {
            compute_policy(node, storage.strategy_sum, policy, work.totals);
        }

        std::ranges::fill(node_util, 0.0);

        auto visit = [&](size_t action, Worker& owner, Values& next) {
            const auto strategy = policy[action];

            for (size_t hand = 0; hand < reach.size(); hand++) {
                next[hand] = reach[hand] * strategy[hand];
            }

            walk(node.children[action], player, acting ? next : own_reach,
                 acting ? opponent_reach : next, mode, update, depth + 1, work.action_util[action],
                 owner, street);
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

            const auto strategy = policy[action];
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
            const size_t row = node.offset + action * node_util.size();
            update_row(*update, node_util.size(), work.action_util[action].data(), node_util.data(),
                       own_reach.data(), policy[action].data(), storage.regret_sum.data() + row,
                       storage.strategy_sum.data() + row);
        }
    }

    double evaluate(Node& root, Player player, Mode mode, const Update* update = nullptr) {
        const auto& own = deals.initial[index_of(player)];
        const auto& opp = deals.initial[index_of(opponent(player))];

        root_util.resize(own.size());
        walk(root, player, own, opp, mode, update, 0, root_util, workers.front(), deals);

        return deals.expect(root_util, player) / deals.normalizer;
    }

    void collect(const Node& node, std::string history, Result& result, const GameDeals& street,
                 const plo::Runouts::Outcome* outcome = nullptr) const {
        if constexpr (std::is_same_v<GameDeals, plo::Deals>) {
            if (node.kind == Node::Kind::Chance) {
                for (size_t r = 0; r < runouts->rivers.size(); r++) {
                    const auto& river = runouts->rivers[r];
                    for (const auto& card : river.outcomes) {
                        collect(node.children[r], history + "/river-" + card_name(card.card),
                                result, river.deals, &card);
                    }
                }
                return;
            }
        }
        if (node.kind != Node::Kind::Decision) return;

        const auto p = index_of(node.player);
        Values totals(street.initial[p].size());
        Strategy s{history, node.player, node.actions, {}, Matrix(node.actions.size(), totals)};
        compute_policy(node, storage.strategy_sum, s.probabilities, totals);

        if constexpr (std::is_same_v<GameDeals, plo::Deals>) {
            street.expand_strategy(s);
        }

        if (outcome) {
            s.hands.reserve(outcome->original[p].size());
            for (auto i : outcome->original[p])
                s.hands.push_back(deals.hands[p][i].name());
        } else if (result.stats.canonical_board.empty()) {
            s.hands.reserve(street.hands[p].size());
            for (const auto& hand : street.hands[p])
                s.hands.push_back(hand.name());
        }

        result.strategies.push_back(std::move(s));

        for (size_t a = 0; a < node.actions.size(); a++)
            collect(node.children[a], history + "/" + node.actions[a], result, street, outcome);
    }
};

template <typename GameDeals>
Result train(const Spot& spot, const SolveConfig& config, Node& root, GameDeals&& deals,
             std::chrono::steady_clock::time_point start) {
    using Clock = std::chrono::steady_clock;

    std::unique_ptr<plo::Runouts> runouts;
    if constexpr (std::is_same_v<GameDeals, plo::Deals>) {
        if (spot.street() == Street::Turn)
            runouts = std::make_unique<plo::Runouts>(spot, deals, config);
    }
    Tree<GameDeals> tree(root, std::move(deals), std::min(config.threads, root.actions.size()),
                         std::move(runouts));

    using Mode = typename Tree<GameDeals>::Mode;

    Result result{};
    result.stats.threads = tree.pool.size();
    result.stats.training_cells = tree.storage.regret_sum.size();

    std::mt19937 generator(config.seed);
    std::vector<IterationCount> visits;
    if (tree.runouts) {
        result.stats.legal_rivers = tree.runouts->legal_cards;
        result.stats.river_representatives = tree.runouts->rivers.size();
        visits.resize(tree.runouts->rivers.size());
    }

    for (int p : {0, 1}) {
        result.stats.hands[p] = tree.deals.hands[p].size();
        result.stats.policy_rows[p] = tree.deals.initial[p].size();
    }

    if constexpr (std::is_same_v<GameDeals, plo::Deals>) {
        result.stats.blocker_slots = tree.deals.slot_count();
        if (config.suit_isomorphism && spot.street() != Street::Turn)
            result.stats.canonical_board = spot.board;
    }

    const auto training_start = Clock::now();
    const bool monitor = config.target_exploitability.has_value() || config.on_progress;

    while (result.iterations < config.max_iterations) {
        result.iterations++;
        Update update(config, result.iterations);

        if (config.sample_rivers) {
            // Use the same public sample for both players and every history.
            // Discount river regrets in visit time. Average in global time.
            std::uniform_int_distribution<size_t> draw(0, visits.size() - 1);
            tree.sample = draw(generator);
            tree.sampled_update.emplace(config, ++visits[*tree.sample]);
            tree.sampled_update->average_weight = update.average_weight;
        }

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
        tree.collect(root, "root", result, tree.deals);
    }

    return result;
}

}  // namespace

namespace {

// A batch shares one SolveConfig. The rest of the game must match exactly,
// including combo weights, action order and the raise menu.
struct BatchKey {
    Game game;
    std::string board;
    Chips pot;
    Chips stack;
    std::vector<Chips> bets;
    std::vector<double> raises;
    std::array<std::vector<std::pair<std::uint64_t, double>>, 2> ranges;

    auto operator<=>(const BatchKey&) const = default;
};

struct Batch {
    std::map<BatchKey, size_t> solved;
    std::vector<Result> results;
    std::vector<plo::SuitMapping> mappings;
};

Result solve_one(const Spot& spot, const SolveConfig& config, plo::SuitMapping& mapping,
                 Batch* batch) {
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

    if (config.max_iterations <= 0 || spot.pot <= 0 || spot.stack <= 0) {
        throw std::invalid_argument("Expected positive iterations, pot and stack");
    }

    if (spot.street() == Street::River && spot.bets.empty()) {
        throw std::invalid_argument("Expected at least one river bet");
    }

    if (config.sample_rivers && spot.street() != Street::Turn)
        throw std::invalid_argument("River sampling requires a four-card Omaha board");

    if (spot.street() == Street::Turn) {
        if (spot.pot + 2LL * spot.stack > std::numeric_limits<Chips>::max())
            throw std::invalid_argument("Turn pot and stacks exceed the chip limit");

        for (int percent : spot.river_bet_percent) {
            if (percent <= 0 || percent > 100)
                throw std::invalid_argument("Expected a river bet percentage from 1 to 100");
        }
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
            throw std::invalid_argument("Expected click, a raise multiple of at least 2x or max");
        }
    }

    const auto start = std::chrono::steady_clock::now();
    auto root = betting::build(spot, config);

    if (spot.game == Game::NLH) {
        return train(spot, config, root, Deals(spot, config), start);
    }

    auto ranges = prepare_ranges(spot, config, root);
    if (!config.suit_isomorphism || spot.street() == Street::Turn)
        return train(spot, config, root, plo::Deals(spot, config, std::move(ranges)), start);

    Spot canonical = spot;
    canonical.board = mapping.canonicalise(spot.board, ranges, config.collect_strategies);

    if (batch) {
        BatchKey key{spot.game, canonical.board,  spot.pot, spot.stack,
                     spot.bets, spot.ip_raise_to, {}};
        for (int p : {0, 1}) {
            key.ranges[p].reserve(ranges[p].size());
            for (const auto& hand : ranges[p])
                key.ranges[p].emplace_back(hand.mask(), hand.weight);
        }

        const auto [entry, inserted] =
            batch->solved.try_emplace(std::move(key), batch->results.size());
        if (!inserted) {
            mapping.columns = batch->mappings[entry->second].columns;
            Result reused = batch->results[entry->second];
            reused.stats.reused = true;
            reused.stats.iteration_seconds = 0;
            return reused;
        }
    }

    plo::Deals deals(canonical, config, std::move(ranges));
    if (config.collect_strategies) {
        for (int p : {0, 1}) {
            mapping.columns[p].reserve(deals.hands[p].size());
            for (const auto& hand : deals.hands[p])
                mapping.columns[p].push_back(hand.mask());
        }
    }
    return train(canonical, config, root, std::move(deals), start);
}

}  // namespace

Result solve(const Spot& spot, const SolveConfig& config) {
    plo::SuitMapping mapping;
    auto result = solve_one(spot, config, mapping, nullptr);
    if (!result.stats.canonical_board.empty()) mapping.restore(result);
    return result;
}

std::vector<Result> solve_batch(std::span<const Spot> spots, const SolveConfig& config) {
    Batch batch;
    batch.results.reserve(spots.size());
    batch.mappings.resize(spots.size());

    for (size_t i = 0; i < spots.size(); i++)
        batch.results.push_back(solve_one(spots[i], config, batch.mappings[i], &batch));

    // Keep shared results in canonical suits until the last possible reuse.
    for (size_t i = 0; i < spots.size(); i++) {
        if (!batch.results[i].stats.canonical_board.empty())
            batch.mappings[i].restore(batch.results[i]);
    }

    return std::move(batch.results);
}

Result solve(const Spot& spot, IterationCount iterations) {
    SolveConfig config;
    config.max_iterations = iterations;

    return solve(spot, config);
}
}  // namespace river

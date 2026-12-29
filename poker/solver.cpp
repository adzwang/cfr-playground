// Traverse the game for alternating CFR updates, evaluate best responses and export average strategies.

#include "solver.hpp"
#include "betting_tree.hpp"
#include "omaha.hpp"
#include "omaha_turn.hpp"
#include "root_workers.hpp"
#include "showdown.hpp"
#include "traversal_plan.hpp"

#ifdef POKER_CUDA
#include "gpu/terminals.hpp"
#include "gpu/traversal.hpp"
#endif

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
#include <type_traits>
#include <utility>

namespace river {
namespace {

using enum Player;
using betting::ExecutionNode;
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
    template <typename Real>
    using ScratchFor = Scratch;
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

// Every decision uses the same slice in both arrays. The action rows
// within a decision are contiguous and each contains one entry per hand.
template <typename Real>
struct TrainingStorage {
    using Values = std::vector<Real>;
    Values regret_sum;
    Values strategy_sum;

    explicit TrainingStorage(size_t cells, bool device_regrets)
        : regret_sum(device_regrets ? 0 : cells), strategy_sum(cells) {}
};

template <typename Real>
struct MatrixView {
    std::span<Real> entries;
    size_t hands;
    size_t offset;  // Same slice for regrets and cumulative strategies.

    std::span<Real> operator[](size_t action) const {
        return entries.subspan(action * hands, hands);
    }
};

// Each worker reuses these vectors at the same depth across actions and iterations.
template <typename Real>
struct DecisionWorkspace {
    using Values = std::vector<Real>;
    using Matrix = std::vector<Values>;
    Values strategy;
    Matrix action_util;
    Values next_reach;
    Values totals;

    void prepare(size_t actions, size_t hands, size_t own_hands) {
        if (action_util.size() < actions) action_util.resize(actions);
        if (strategy.size() < actions * hands) strategy.resize(actions * hands);

        totals.resize(hands);

        for (size_t action = 0; action < actions; action++) {
            action_util[action].resize(own_hands);
        }
    }
};

// The largest possible sum of iteration weights is bounded by N^(gamma+1).
// Scale every contribution by the same power of two when a long solve would
// approach overflow. Leave headroom for suit multiplicities and rounding.
template <typename Real>
int average_shift(const SolveConfig& config) {
    if (config.algorithm != Algorithm::DCFR) return 0;

    const auto rounds = config.max_iterations - config.averaging_delay;
    const double bits = (config.averaging_exponent + 1) * std::log2(rounds);
    constexpr int available = std::numeric_limits<Real>::max_exponent - 8;
    const double shift = std::max(0.0, std::ceil(bits) - available);
    if (shift > 1 - std::numeric_limits<Real>::min_exponent)
        throw std::invalid_argument(
            "DCFR exponent too large for this iteration limit and precision");
    return static_cast<int>(shift);
}

template <typename Real>
Real iteration_weight(const SolveConfig& config, IterationCount iteration, int shift) {
    const auto age = iteration - config.averaging_delay;
    if (age <= 0) return 0;
    if (config.algorithm != Algorithm::DCFR) return config.linear_averaging ? age : 1;

    if (shift) return std::exp2(config.averaging_exponent * std::log2(age) - shift);
    return std::pow(age, config.averaging_exponent);
}

template <typename Real>
struct Update {
    Algorithm algorithm;
    Real average_weight;
    Real positive_discount = 1;
    Real negative_discount = 1;

    Update(Algorithm algorithm, IterationCount iteration, Real weight)
        : algorithm(algorithm), average_weight(weight) {
        if (algorithm == Algorithm::DCFR) {
            // Apply the previous round's discount before adding the new regret.
            const Real previous = iteration - 1;
            const Real factor = previous * std::sqrt(previous);

            positive_discount = factor / (factor + 1);
            negative_discount = Real{0.5};
        }
    }
};

// Regrets and strategy sums have separate storage and never alias the
// input rows. Making that explicit lets GCC vectorise the hand updates.
template <typename Real>
void update_row(const Update<Real>& update, size_t hands, const Real* action_util,
                const Real* node_util, const Real* own_reach, const Real* strategy,
                Real* __restrict__ regrets, Real* __restrict__ strategy_sum) {
    for (size_t hand = 0; hand < hands; hand++) {
        Real regret = regrets[hand];

        if (update.algorithm == Algorithm::DCFR) {
            regret *= regret > 0 ? update.positive_discount : update.negative_discount;
        }

        regret = regret + action_util[hand] - node_util[hand];

        if (update.algorithm == Algorithm::CFRPlus) {
            regret = std::max(Real{0}, regret);
        }

        regrets[hand] = regret;
        strategy_sum[hand] += update.average_weight * own_reach[hand] * strategy[hand];
    }
}

template <typename Stored, typename Real>
void normalise(std::span<const Stored> weights, const std::vector<Real>& totals, Real uniform,
               std::span<Real> probabilities) {
    namespace simd = std::experimental;
    using Batch = simd::native_simd<Real>;
    const size_t hands = totals.size();
    size_t hand = 0;

    for (; hand + Batch::size() <= hands; hand += Batch::size()) {
        Batch total(totals.data() + hand, simd::element_aligned);
        Batch weight(weights.data() + hand, simd::element_aligned);
        const auto empty = total == Real{0};

        // Select uniform / 1 for hands with no positive weights. The
        // denominator must be valid in every lane before the division.
        simd::where(empty, total) = Real{1};
        simd::where(empty, weight) = uniform;

        const auto prob = simd::max(weight, Batch(Real{0})) / total;
        prob.copy_to(probabilities.data() + hand, simd::element_aligned);
    }

    for (; hand < hands; hand++) {
        const Real weight = std::max(Real{0}, Real(weights[hand]));
        probabilities[hand] = totals[hand] > 0 ? weight / totals[hand] : uniform;
    }
}

// Betting actions depend on commitments, not on the cards. Store one executable
// template per history. Within each decision the boards have disjoint slices
// of the training arrays, ordered by board, then action, then private hand.
struct ExecutionTree {
    using Widths = std::array<size_t, 2>;

    std::vector<ExecutionNode> nodes;
    bool has_all_in = false;
    size_t cells = 0;
    std::array<size_t, 3> street_cells{};

    ExecutionTree(const Node& root, const auto& initial, plo::Runouts* runouts) {
        widths[0] = {initial[0].size(), initial[1].size()};
        if (runouts) index_boards(*runouts, 1);

        nodes.reserve(count(root));
        nodes.emplace_back();
        emit(root, 0, 0);
    }

    const ExecutionNode& child(const ExecutionNode& node, size_t action) const {
        return nodes[node.first_child + action];
    }

    static size_t offset(const ExecutionNode& node, const plo::Runouts::Branch* board) {
        if (!board) return node.offset;
        return node.offset + board->first_row[index_of(node.player)] * node.actions;
    }

private:
    // Sum the actual policy widths at each distance from the starting street.
    // Dead hands and suit-equivalent hands never claim an extra row.
    std::array<Widths, 3> widths{};

    void index_boards(plo::Runouts& cards, size_t level) {
        auto& rows = widths.at(level);
        for (auto& board : cards.branches) {
            board.first_row = rows;
            for (size_t p : {0, 1})
                rows[p] += board.deals.initial[p].size();

            if (board.next) index_boards(*board.next, level + 1);
        }
    }

    static size_t count(const Node& node) {
        size_t total = 1;
        for (const auto& child : node.children)
            total += count(child);
        return total;
    }

    void emit(const Node& source, size_t index, size_t level) {
        auto& node = nodes[index];
        node.kind = source.kind;
        node.player = source.player;

        if (node.kind == Node::Kind::Fold || node.kind == Node::Kind::Showdown) {
            node.payoff = source.payoff;
            return;
        }

        if (node.kind == Node::Kind::Decision) {
            node.offset = cells;
            node.actions = source.actions.size();
            const auto entries = node.actions * widths.at(level)[index_of(node.player)];
            street_cells[level] += entries;
            cells += entries;
        } else {
            level++;
        }

        const size_t first = nodes.size();
        node.first_child = first;
        nodes.resize(first + source.children.size());
        for (size_t a = 0; a < source.children.size(); a++)
            emit(source.children[a], first + a, level);

        if (node.kind == Node::Kind::Chance) {
            const auto& next = nodes[first];
            node.payoff = next.kind == Node::Kind::Showdown || next.kind == Node::Kind::Chance
                              ? next.payoff
                              : 0;
            has_all_in |= node.payoff > 0;
        }
    }
};

template <typename Stored, typename Real>
void compute_policy(size_t actions, std::span<const Stored> weights, auto& strategy,
                    std::vector<Real>& totals) {
    const auto hands = totals.size();
    const Real uniform = Real{1} / actions;

    // Fold/call and check/bet dominate small menus. Keep the two weights
    // in registers and avoid writing and rereading a separate row of totals.
    if (actions == 2) {
        const auto* first = weights.data();
        const auto* second = first + hands;
        Real* __restrict__ left = strategy[0].data();
        Real* __restrict__ right = strategy[1].data();

        namespace simd = std::experimental;
        using Batch = simd::native_simd<Real>;
        size_t hand = 0;

        for (; hand + Batch::size() <= hands; hand += Batch::size()) {
            auto a = simd::max(Batch(first + hand, simd::element_aligned), Batch(Real{0}));
            auto b = simd::max(Batch(second + hand, simd::element_aligned), Batch(Real{0}));
            auto sum = a + b;
            const auto empty = sum == Real{0};

            simd::where(empty, sum) = Real{1};
            simd::where(empty, a) = uniform;
            simd::where(empty, b) = uniform;

            (a / sum).copy_to(left + hand, simd::element_aligned);
            (b / sum).copy_to(right + hand, simd::element_aligned);
        }

        for (; hand < hands; hand++) {
            const Real a = std::max(Real{0}, Real(first[hand]));
            const Real b = std::max(Real{0}, Real(second[hand]));
            const Real sum = a + b;
            const Real divisor = sum > 0 ? sum : Real{1};

            left[hand] = sum > 0 ? a / divisor : uniform;
            right[hand] = sum > 0 ? b / divisor : uniform;
        }
        return;
    }

    std::ranges::fill(totals, Real{0});

    for (size_t action = 0; action < actions; action++) {
        const auto row = weights.subspan(action * hands, hands);

        for (size_t hand = 0; hand < hands; hand++) {
            totals[hand] += std::max(Real{0}, Real(row[hand]));
        }
    }

    for (size_t action = 0; action < actions; action++) {
        const auto row = weights.subspan(action * hands, hands);
        normalise(row, totals, uniform, std::span(strategy[action]));
    }
}

constexpr size_t mib = 1024 * 1024;

void check_memory(size_t bytes, const SolveConfig& config) {
    const size_t estimate = bytes / mib + (bytes % mib != 0);
    if (estimate > config.omaha_memory_mib) {
        throw std::invalid_argument(
            "Estimated Omaha solve size " + std::to_string(estimate) + " MiB exceeds " +
            std::to_string(config.omaha_memory_mib) +
            " MiB budget. Narrow ranges, simplify the tree or adjust --memory-mib.");
    }
}

struct OmahaInput {
    std::array<plo::Range, 2> ranges;
    size_t overhead;
};

// First bound the cost of building the board data. Once we know which
// boards and hands survive, we can count the two training arrays exactly.
OmahaInput prepare_ranges(const Spot& spot, const SolveConfig& config, const Node& root,
                          const TraversalPlan& plan) {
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
    const size_t threads = plan.threads;
    // FP32 training and double evaluation reuse the same cards, ranks and tree.
    // Allow separate typed scratch buffers for the two passes.
    const size_t scratch_threads = config.fp32 ? threads + (threads + 1) / 2 : threads;
    size_t bytes =
        plo::Deals::estimate_bytes(spot.game, oop, ip, scratch_threads, config.suit_isomorphism);
    if (config.fp32) bytes += (oop + ip) * sizeof(float);

    if (config.suit_isomorphism && config.collect_strategies) {
        bytes +=
            (oop + ip) * (sizeof(std::pair<std::uint64_t, std::string>) + sizeof(std::uint64_t));
    }

    if (spot.street() != Street::River) {
        // Per-board ranks, blocker rows, reach projections and output mappings.
        // The much larger subset ID lists are shared by all river boards.
        bytes += plo::Runouts::estimate_bytes(oop + ip, scratch_threads, spot.street());
    }

    size_t export_bytes = 0;
    bytes += sizeof(Node);
    std::vector<size_t> scratch;

    auto account = [&](auto& self, const Node& node, size_t depth, size_t copies) -> void {
        // Each betting history has one execution record. Export, if requested,
        // still needs the physical boards and original hand names.
        bytes +=
            node.children.capacity() * sizeof(Node) + node.actions.capacity() * sizeof(std::string);
        bytes += sizeof(ExecutionNode);

        if (node.kind == Node::Kind::Chance) {
            const bool flop = spot.street() == Street::Flop && copies == 1;
            const size_t cards = flop ? plo::Runouts::max_turns : plo::Runouts::max_rivers;
            self(self, node.children.front(), depth + 1, copies * cards);
            return;
        }
        if (node.kind != Node::Kind::Decision) return;

        const size_t hands = node.player == OOP ? oop : ip;
        const size_t actions = node.actions.size();

        if (config.collect_strategies) {
            export_bytes += copies * (hands * (actions * sizeof(double) + sizeof(std::string)) +
                                      sizeof(Strategy));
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
    size_t work_bytes = scratch.front();
    work_bytes += threads * std::accumulate(scratch.begin() + 1, scratch.end(), size_t{0});
    if (threads > 1) {
        work_bytes += threads * std::max(oop, ip) * sizeof(double);
        // Split decisions remain live until the batch completes. The root
        // was counted above. Each additional parent needs its own workspace.
        for (const auto& decision : plan.decisions) {
            if (decision.depth != 0) work_bytes += scratch[decision.depth];
        }
    }

    bytes += work_bytes + (config.fp32 ? work_bytes / 2 : 0);
    check_memory(bytes + (config.estimate_only ? 0 : export_bytes), config);

    for (size_t p : {0, 1}) {
        if (spot.ranges[p] == "all") {
            ranges[p] = plo::parse_range(spot.game, spot.board, "all");
        }
    }

    return {std::move(ranges), bytes + export_bytes};
}

enum class Mode { Train, Average, BestResponse };

// Real controls traversal arithmetic and scratch. Stored controls the persistent
// CFR arrays. A double evaluator reads float sums directly, without a second tree.
template <typename GameDeals, typename Real, typename Stored = Real>
struct Traversal {
    using Values = std::vector<Real>;
    using Workspace = DecisionWorkspace<Real>;
    using Policy = MatrixView<Real>;
    using Step = Update<Real>;

    struct alignas(64) Worker {
        std::deque<Workspace> workspaces;
        Values job_reach;
        // Turn reach and values must survive the nested river traversal.
        plo::Runouts::WorkspaceFor<Real> turn;
        plo::Runouts::WorkspaceFor<Real> river;
        typename GameDeals::template ScratchFor<Real> scratch;
    };

    struct SplitState {
        const ExecutionNode* node;
        Workspace work;
        Policy policy;
        std::array<const Values*, 2> reach;
    };

    const GameDeals& deals;
    const plo::Runouts* runouts;
    const ExecutionTree& execution;
    TrainingStorage<Stored>& storage;
    RootWorkers& pool;
    const TraversalPlan& plan;

    std::optional<size_t> sample;
    std::optional<Step> sampled_update;
    std::array<Values, 2> converted;  // Rounded once for FP32 training
    Values root_util;
    std::vector<SplitState> split;
    std::vector<Worker> workers;

    Traversal(const GameDeals& game, const plo::Runouts* rivers, const ExecutionTree& nodes,
              TrainingStorage<Stored>& arrays, RootWorkers& threads, const TraversalPlan& schedule)
        : deals(game),
          runouts(rivers),
          execution(nodes),
          storage(arrays),
          pool(threads),
          plan(schedule),
          split(plan.decisions.size()),
          workers(plan.threads) {
        if constexpr (std::is_same_v<Real, float>) {
            for (size_t p : {0, 1}) {
                converted[p].assign(game.initial[p].begin(), game.initial[p].end());
                if (std::ranges::contains(converted[p], 0.0f))
                    throw std::invalid_argument("Omaha range contains weights too small for FP32");
            }
        }

        // The schedule is parent-first. Resolve the handful of shared
        // decisions once, independently of any specific river.
        if (split.empty()) return;

        split.front().node = &execution.nodes.front();
        for (size_t i = 1; i < split.size(); i++) {
            const auto& decision = plan.decisions[i];
            split[i].node = &execution.child(*split[decision.parent].node, decision.action);
        }
    }

    const auto& initial() const {
        if constexpr (std::is_same_v<Real, float>)
            return converted;
        else
            return deals.initial;
    }

    void walk_chance(const ExecutionNode& node, Player player, const Values& own_reach,
                     const Values& opponent_reach, Mode mode, const Step* update, size_t depth,
                     Values& values, Worker& worker, const plo::Runouts& cards) {
        const auto p = index_of(player);
        if (node.payoff > 0 && !cards.all_in.outcomes.empty()) {
            cards.all_in.evaluate<Real>(p, opponent_reach, node.payoff, values);
            return;
        }
        auto& work = cards.branches.front().next ? worker.turn : worker.river;
        std::ranges::fill(values, 0.0);

        const bool sampled = mode == Mode::Train && sample.has_value();
        const size_t first = sampled ? *sample : 0;
        const size_t end = sampled ? first + 1 : cards.branches.size();

        for (size_t i = first; i < end; i++) {
            const auto& branch = cards.branches[i];
            cards.gather<Real>(branch, p, own_reach, work);
            cards.gather<Real>(branch, 1 - p, opponent_reach, work);
            work.values.resize(work.reach[p].size());

            walk(execution.child(node, 0), player, work.reach[p], work.reach[1 - p], mode,
                 sampled ? &*sampled_update : update, depth + 1, work.values, worker, branch.deals,
                 &branch);

            cards.scatter<Real>(branch, p, work.values, values, sampled);
        }
    }

#ifdef POKER_CUDA
    std::unique_ptr<plo::TerminalBatch> gpu;
    std::deque<Workspace> ahead;

    static plo::Terminal terminal(const ExecutionNode& node, const plo::Deals& board, Player player,
                                  const Values& reach) {
        const bool showdown = node.kind == Node::Kind::Showdown;
        const float payoff = showdown || player == OOP ? node.payoff : -node.payoff;
        return {&board, reach, payoff, showdown};
    }

    // Only the opponent's reach enters a terminal payoff. Their regrets
    // stay fixed during this player's update, so we can read ahead without
    // knowing the results of the current player's earlier decisions.
    std::generator<plo::Terminal> terminals(const ExecutionNode& node, Player player,
                                            const Values& reach, size_t depth,
                                            const plo::Deals& street,
                                            const plo::Runouts::Branch* board = nullptr) {
        if (node.kind == Node::Kind::Fold || node.kind == Node::Kind::Showdown) {
            co_yield terminal(node, street, player, reach);
            co_return;
        }

        if (node.kind == Node::Kind::Chance) {
            const auto& cards = board ? *board->next : *runouts;
            const auto p = index_of(opponent(player));
            plo::Runouts::WorkspaceFor<Real> work;
            const size_t first = sample.value_or(0);
            const size_t end = sample ? first + 1 : cards.branches.size();

            for (size_t i = first; i < end; i++) {
                const auto& branch = cards.branches[i];
                cards.gather<Real>(branch, p, reach, work);
                co_yield std::ranges::elements_of(terminals(execution.child(node, 0), player,
                                                            work.reach[p], depth + 1, branch.deals,
                                                            &branch));
            }
            co_return;
        }

        if (ahead.size() <= depth) ahead.resize(depth + 1);
        auto& work = ahead[depth];
        const bool propagate = node.player != player;
        Policy policy{};
        if (propagate) {
            work.strategy.resize(node.actions * reach.size());
            work.totals.resize(reach.size());
            work.next_reach.resize(reach.size());
            policy = {work.strategy, reach.size(), execution.offset(node, board)};
            fill_policy(node, Mode::Train, work, policy);
        }

        for (size_t action = 0; action < node.actions; action++) {
            if (propagate) action_reach(reach, policy[action], work.next_reach);
            co_yield std::ranges::elements_of(terminals(execution.child(node, action), player,
                                                        propagate ? work.next_reach : reach,
                                                        depth + 1, street, board));
        }
    }
#endif

    // Writes one counterfactual value per hand of player. Opponent reach is
    // already included at the leaves, so opponent branches simply add.
    void walk(const ExecutionNode& node, Player player, const Values& own_reach,
              const Values& opponent_reach, Mode mode, const Step* update, size_t depth,
              Values& node_util, Worker& worker, const GameDeals& street,
              const plo::Runouts::Branch* board = nullptr) {
        if constexpr (std::is_same_v<GameDeals, plo::Deals>) {
            if (node.kind == Node::Kind::Chance) {
                walk_chance(node, player, own_reach, opponent_reach, mode, update, depth, node_util,
                            worker, board ? *board->next : *runouts);
                return;
            }
        }

#ifdef POKER_CUDA
        if constexpr (std::is_same_v<Real, float>) {
            if (gpu && (node.kind == Node::Kind::Showdown || node.kind == Node::Kind::Fold)) {
                gpu->consume(terminal(node, street, player, opponent_reach), node_util);
                return;
            }
        }
#endif

        if (node.kind == Node::Kind::Showdown) {
            street.showdown(player, opponent_reach, node.payoff, node_util, worker.scratch);
            return;
        }

        if (node.kind == Node::Kind::Fold) {
            const Real payoff = player == OOP ? node.payoff : -node.payoff;
            street.fold(player, opponent_reach, payoff, node_util, worker.scratch);
            return;
        }

        const bool acting = node.player == player;
        const auto& reach = acting ? own_reach : opponent_reach;
        auto& workspaces = worker.workspaces;
        if (workspaces.size() <= depth) workspaces.resize(depth + 1);

        auto& work = workspaces[depth];
#ifdef POKER_CUDA
        // The read-ahead traversal already applied every opponent action
        // probability. We only need to add the returned child values here.
        if (gpu && !acting) {
            std::ranges::fill(node_util, Real{0});
            auto& child_values = work.next_reach;
            child_values.resize(node_util.size());
            for (size_t action = 0; action < node.actions; action++) {
                walk(execution.child(node, action), player, own_reach, opponent_reach, mode, update,
                     depth + 1, child_values, worker, street, board);
                for (size_t i = 0; i < node_util.size(); i++)
                    node_util[i] += child_values[i];
            }
            return;
        }
#endif
        // A best response maximises over our actions. Only the opponent's
        // policy affects those child values, so skip our own normalisation.
        const bool maximise = acting && mode == Mode::BestResponse;
        work.prepare(node.actions, reach.size(), own_reach.size());
        Policy policy{work.strategy, reach.size(), execution.offset(node, board)};
        if (!maximise) fill_policy(node, mode, work, policy);
        work.next_reach.resize(reach.size());

        for (size_t action = 0; action < node.actions; action++) {
            const auto& child = execution.child(node, action);
            // Own reach only weights future strategy sums during training.
            const bool propagate =
                !acting || (mode == Mode::Train && child.kind != Node::Kind::Fold &&
                            child.kind != Node::Kind::Showdown);
            if (propagate) action_reach(reach, policy[action], work.next_reach);

            walk(child, player, acting && propagate ? work.next_reach : own_reach,
                 acting ? opponent_reach : work.next_reach, mode, update, depth + 1,
                 work.action_util[action], worker, street, board);
        }

        finish(node, player, own_reach, mode, update, work, policy, node_util);
    }

    static void action_reach(const Values& reach, std::span<const Real> strategy, Values& next) {
        for (size_t hand = 0; hand < reach.size(); hand++) {
            next[hand] = reach[hand] * strategy[hand];
        }
    }

    void fill_policy(const ExecutionNode& node, Mode mode, Workspace& work, Policy policy) {
        const auto& weights = mode == Mode::Train ? storage.regret_sum : storage.strategy_sum;
        compute_policy(node.actions, std::span(weights).subspan(policy.offset), policy,
                       work.totals);
    }

    void finish(const ExecutionNode& node, Player player, const Values& own_reach, Mode mode,
                const Step* update, const Workspace& work, Policy policy, Values& node_util) {
        const bool acting = node.player == player;
        const auto num_actions = node.actions;
        std::ranges::fill(node_util, 0.0);

        // Combine in action order regardless of which worker finished first.
        for (size_t action = 0; action < num_actions; action++) {
            const auto strategy = policy[action];
            const auto& action_util = work.action_util[action];

            for (size_t hand = 0; hand < node_util.size(); hand++) {
                const Real util = action_util[hand];

                if (!acting) {
                    node_util[hand] += util;
                } else if (mode == Mode::BestResponse) {
                    node_util[hand] = action == 0 ? util : std::max(node_util[hand], util);
                } else {
                    node_util[hand] += strategy[hand] * util;
                }
            }
        }

        if constexpr (std::is_same_v<Stored, Real>) {
            if (!acting || mode != Mode::Train) return;

            for (size_t action = 0; action < num_actions; action++) {
                const size_t row = policy.offset + action * node_util.size();
                update_row(*update, node_util.size(), work.action_util[action].data(),
                           node_util.data(), own_reach.data(), policy[action].data(),
                           storage.regret_sum.data() + row, storage.strategy_sum.data() + row);
            }
        }
    }

    void walk_parallel(Player player, Mode mode, const Step* update) {
        const auto p = index_of(player);

        // Push reach down the shared decisions once. Their inputs and policies
        // stay fixed while the workers evaluate disjoint children.
        split.front().reach = {&initial()[0], &initial()[1]};
        for (size_t i = 0; i < split.size(); i++) {
            const auto& decision = plan.decisions[i];
            auto& state = split[i];

            if (i != 0) {
                const auto& parent = split[decision.parent];
                const auto actor = index_of(parent.node->player);
                state.reach = parent.reach;
                auto& incoming = state.work.next_reach;
                incoming.resize(parent.reach[actor]->size());
                action_reach(*parent.reach[actor], parent.policy[decision.action], incoming);
                state.reach[actor] = &incoming;
            }

            const auto actor = index_of(state.node->player);
            const auto hands = state.reach[actor]->size();
            state.work.prepare(state.node->actions, hands, state.reach[p]->size());
            state.policy = {state.work.strategy, hands, state.node->offset};
            fill_policy(*state.node, mode, state.work, state.policy);
        }

        pool.run(plan.jobs.size(), [&](size_t id, size_t ticket) {
            const auto [parent, action, cost] = plan.jobs[ticket];
            const auto& decision = plan.decisions[parent];
            auto& state = split[parent];
            auto& worker = workers[id];

            auto reach = state.reach;
            const auto actor = index_of(state.node->player);
            worker.job_reach.resize(reach[actor]->size());
            action_reach(*reach[actor], state.policy[action], worker.job_reach);
            reach[actor] = &worker.job_reach;

            walk(execution.child(*state.node, action), player, *reach[p], *reach[1 - p], mode,
                 update, decision.depth + 1, state.work.action_util[action], worker, deals);
        });

        // Children finish before parents. Each parent still sums in action order.
        for (size_t i = split.size(); i-- > 0;) {
            const auto& decision = plan.decisions[i];
            auto& state = split[i];
            auto& out =
                i == 0 ? root_util : split[decision.parent].work.action_util[decision.action];
            finish(*state.node, player, *state.reach[p], mode, update, state.work, state.policy,
                   out);
        }
    }

    void traverse(Player player, Mode mode, const Step* update) {
        const auto& own = initial()[index_of(player)];
        const auto& opp = initial()[index_of(opponent(player))];

        root_util.resize(own.size());
#ifdef POKER_CUDA
        if constexpr (std::is_same_v<Real, float>) {
            if (gpu) gpu->begin(player, terminals(execution.nodes.front(), player, opp, 0, deals));
        }
#endif
        if (plan.threads == 1) {
            walk(execution.nodes.front(), player, own, opp, mode, update, 0, root_util,
                 workers.front(), deals);
        } else {
            walk_parallel(player, mode, update);
        }
#ifdef POKER_CUDA
        if (gpu) gpu->end();
#endif
    }

    double evaluate(Player player, Mode mode) {
        static_assert(std::is_same_v<Real, double>);
        traverse(player, mode, nullptr);
        return deals.expect(root_util, player) / deals.normalizer;
    }

    // Export walks physical cards, even when training shared a representative.
    // Each mapping takes a child index back one street toward the original range.
    struct ExportPath {
        const plo::Runouts::Outcome& card;
        const ExportPath* parent;

        unsigned original(int player, unsigned index) const {
            index = card.original[player][index];
            return parent ? parent->original(player, index) : index;
        }

        CardId physical(CardId id) const {
            id = id - suit_of(id) + card.suits[suit_of(id)];
            return parent ? parent->physical(id) : id;
        }
    };

    void collect(const Node& node, const ExecutionNode& record, std::string history, Result& result,
                 const GameDeals& street, const plo::Runouts::Branch* board = nullptr,
                 const ExportPath* path = nullptr) const {
        if constexpr (std::is_same_v<GameDeals, plo::Deals>) {
            if (node.kind == Node::Kind::Chance) {
                if (node.children.front().kind != Node::Kind::Decision) return;
                const auto* next = board ? board->next.get() : runouts;
                for (const auto& branch : next->branches) {
                    const auto label = branch.next ? "/turn-" : "/river-";
                    for (const auto& card : branch.outcomes) {
                        const ExportPath child{card, path};
                        const auto id = path ? path->physical(card.card) : card.card;
                        collect(node.children.front(), execution.child(record, 0),
                                history + label + card_name(id), result, branch.deals, &branch,
                                &child);
                    }
                }
                return;
            }
        }
        if (node.kind != Node::Kind::Decision) return;

        const auto p = index_of(node.player);
        Values totals(street.initial[p].size());
        Strategy s{history, node.player, node.actions, {}, Matrix(node.actions.size(), totals)};
        const auto offset = execution.offset(record, board);
        const std::span<const Stored> sums(storage.strategy_sum);
        compute_policy(record.actions, sums.subspan(offset), s.probabilities, totals);

        if constexpr (std::is_same_v<GameDeals, plo::Deals>) {
            street.expand_strategy(s);
        }

        if (path) {
            s.hands.reserve(street.hands[p].size());
            for (unsigned i = 0; i < street.hands[p].size(); i++)
                s.hands.push_back(deals.hands[p][path->original(p, i)].name());
        } else if (result.stats.canonical_board.empty()) {
            s.hands.reserve(street.hands[p].size());
            for (const auto& hand : street.hands[p])
                s.hands.push_back(hand.name());
        }

        result.strategies.push_back(std::move(s));

        for (size_t a = 0; a < node.actions.size(); a++)
            collect(node.children[a], execution.child(record, a), history + "/" + node.actions[a],
                    result, street, board, path);
    }
};

// Callers provide one output slot per configuration. A normal solve uses
// a single stack slot and needs no heap allocation for the surrounding batch.
struct TrainingRuns {
    std::span<const SolveConfig> configs;
    std::span<Result> results;
};

template <typename Real, typename GameDeals>
void train_as(const Spot& spot, TrainingRuns runs, const Node& root, const TraversalPlan& plan,
              const GameDeals& deals, std::chrono::steady_clock::time_point start,
              size_t overhead) {
    using Clock = std::chrono::steady_clock;

    const auto& config = runs.configs.front();
    std::unique_ptr<plo::Runouts> runouts;
    if constexpr (std::is_same_v<GameDeals, plo::Deals>) {
        if (spot.street() != Street::River)
            runouts = std::make_unique<plo::Runouts>(spot, deals, config);
    }

    ExecutionTree execution(root, deals.initial, runouts.get());
    Result result{};
    result.stats.threads = plan.threads;
    result.stats.training_cells = execution.cells;
    result.stats.training_bytes = 2 * sizeof(Real) * result.stats.training_cells;

    result.stats.execution_bytes = execution.nodes.size() * sizeof(ExecutionNode);
    const auto first = static_cast<size_t>(spot.street());
    for (size_t i = first; i < 3; i++)
        result.stats.street_bytes[i] = 2 * sizeof(Real) * execution.street_cells[i - first];

    std::vector<IterationCount> visits;
    if (spot.street() == Street::Flop) {
        result.stats.legal_turns = runouts->legal_cards;
        result.stats.turn_representatives = runouts->branches.size();
        for (const auto& turn : runouts->branches) {
            result.stats.legal_rivers += turn.outcomes.size() * turn.next->legal_cards;
            result.stats.river_representatives += turn.next->branches.size();
        }
    } else if (runouts) {
        result.stats.legal_rivers = runouts->legal_cards;
        result.stats.river_representatives = runouts->branches.size();
        visits.resize(runouts->branches.size());
    }

    for (int p : {0, 1}) {
        result.stats.hands[p] = deals.hands[p].size();
        result.stats.policy_rows[p] = deals.initial[p].size();
    }

    if constexpr (std::is_same_v<GameDeals, plo::Deals>) {
        result.stats.estimated_bytes = overhead + result.stats.training_bytes;
        if (runouts && execution.has_all_in) {
            const auto bytes = runouts->all_in_bytes(deals, config);
            // Leave an otherwise feasible solve on the original path if the
            // optional cache would push it over the host memory budget.
            if ((result.stats.estimated_bytes + bytes + mib - 1) / mib <= config.omaha_memory_mib) {
                result.stats.all_in_bytes = bytes;
                result.stats.estimated_bytes += bytes;
            }
        }
        result.stats.blocker_slots = deals.slot_count();
        if (config.suit_isomorphism && spot.street() == Street::River)
            result.stats.canonical_board = spot.board;
    }

    if (config.estimate_only) {
        runs.results.front() = std::move(result);
        return;
    }
    if constexpr (std::is_same_v<GameDeals, plo::Deals>) {
        check_memory(result.stats.estimated_bytes, config);
        if (result.stats.all_in_bytes) runouts->build_all_in(deals);
    }

    TrainingStorage<Real> storage(execution.cells, config.gpu_traversal);
    RootWorkers pool(plan.threads);
    Traversal<GameDeals, Real> tree(deals, runouts.get(), execution, storage, pool, plan);

#ifdef POKER_CUDA
    std::unique_ptr<plo::GpuTraversal> resident;
    if constexpr (std::is_same_v<Real, float>) {
        if (config.gpu_traversal)
            resident = std::make_unique<plo::GpuTraversal>(execution.nodes, deals, runouts.get(),
                                                           execution.cells, config.gpu_direct_masks,
                                                           result.stats);
    }
    if (config.gpu_terminals) tree.gpu = std::make_unique<plo::TerminalBatch>(result.stats);
#endif

    // Float training gets a second set of typed workspaces, but the same
    // tree and pool. A double solve can reuse its training workspaces.
    using Evaluator = Traversal<GameDeals, double, Real>;
    std::optional<Evaluator> separate;
    auto& evaluator = [&]() -> Evaluator& {
        if constexpr (std::is_same_v<Real, double>)
            return tree;
        else
            return separate.emplace(deals, runouts.get(), execution, storage, pool, plan);
    }();

    // All runs share the tree and workspaces. Keep result.stats at the
    // same address because both CUDA backends hold a reference to it.
    const auto layout = result.stats;
    for (size_t i = 0; i < runs.configs.size(); i++) {
        const auto& run = runs.configs[i];
        if (i != 0) {
            start = Clock::now();
            result = {};
            result.stats = layout;
            result.stats.gpu_plan_reused = true;
#ifdef POKER_CUDA
            if constexpr (std::is_same_v<Real, float>) resident->reset();
#endif
        }

        const int shift = average_shift<Real>(run);
        std::mt19937 generator(run.seed);
        const auto training_start = Clock::now();
        const bool monitor = run.target_exploitability.has_value() || run.on_progress;
        // A progress callback promises a CPU-verified value at every checkpoint.
        const bool screen =
            run.gpu_traversal && run.gpu_screening && run.target_exploitability && !run.on_progress;
        const auto interval = run.evaluation_interval.value_or(screen ? 10 : 100);

        while (result.iterations < run.max_iterations) {
            result.iterations++;
            const Real weight = iteration_weight<Real>(run, result.iterations, shift);
            Update<Real> update(run.algorithm, result.iterations, weight);

            if (run.sample_rivers) {
                // Use the same public sample for both players and every history.
                // Discount river regrets in visit time. Average in global time.
                std::uniform_int_distribution<size_t> draw(0, visits.size() - 1);
                tree.sample = draw(generator);
                tree.sampled_update.emplace(run.algorithm, ++visits[*tree.sample], weight);
            }

#ifdef POKER_CUDA
            if (resident) {
                resident->iteration(update.positive_discount, update.negative_discount,
                                    update.average_weight, run.algorithm == Algorithm::CFRPlus);
            } else
#endif
            {
                for (Player player : {OOP, IP})
                    tree.traverse(player, Mode::Train, &update);
            }

            if (result.iterations <= run.averaging_delay) continue;

            const bool checkpoint = monitor && result.iterations % interval == 0;

            if (!checkpoint && result.iterations < run.max_iterations) continue;

#ifdef POKER_CUDA
            if constexpr (std::is_same_v<GameDeals, plo::Deals> && std::is_same_v<Real, float>) {
                if (screen && result.iterations < run.max_iterations) {
                    // The cushion is empirical. Only the CPU may accept a solution.
                    constexpr double margin = 0.00001;
                    const double cutoff = (*run.target_exploitability + margin) * spot.pot;
                    const double estimate = resident->estimate_exploitability(deals);
                    result.stats.gpu_checks++;
                    if (std::isfinite(estimate) && estimate > cutoff) continue;
                }
                if (resident) resident->download(storage.strategy_sum);
            }
#endif
            result.stats.cpu_checks++;
            const double oop_response = evaluator.evaluate(OOP, Mode::BestResponse);
            const double ip_response = evaluator.evaluate(IP, Mode::BestResponse);
            result.exploitability = std::max(0.0, (oop_response + ip_response) / 2);

            if (run.on_progress) {
                const double seconds = std::chrono::duration<double>(Clock::now() - start).count();
                run.on_progress({result.iterations, result.exploitability, seconds});
            }

            if (run.target_exploitability &&
                result.exploitability <= *run.target_exploitability * spot.pot) {
                result.target_reached = true;
                break;
            }
        }

        result.stats.iteration_seconds =
            std::chrono::duration<double>(Clock::now() - training_start).count();
        result.oop_ev = spot.pot / 2.0 + evaluator.evaluate(OOP, Mode::Average);
        if (run.collect_strategies) {
            evaluator.collect(root, execution.nodes.front(), "root", result, tree.deals);
        }

        runs.results[i] = std::move(result);
    }
}

template <typename GameDeals>
void train(const Spot& spot, TrainingRuns runs, const Node& root, const TraversalPlan& plan,
           const GameDeals& deals, std::chrono::steady_clock::time_point start,
           size_t overhead = 0) {
    if constexpr (std::is_same_v<GameDeals, plo::Deals>) {
        if (runs.configs.front().fp32)
            return train_as<float>(spot, runs, root, plan, deals, start, overhead);
    }
    return train_as<double>(spot, runs, root, plan, deals, start, overhead);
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

void validate_config(const Spot& spot, const SolveConfig& config) {
    if (config.gpu_terminals || config.gpu_traversal) {
#ifndef POKER_CUDA
        throw std::invalid_argument(
            "CUDA training requires bazel build --config=cuda //poker:river");
#endif
        if (!config.fp32 || config.sparse_reach || spot.game == Game::NLH)
            throw std::invalid_argument("CUDA training requires Omaha FP32 and dense reach");
        if (config.gpu_terminals && config.threads != 1)
            throw std::invalid_argument("GPU terminals require one CPU worker");
        if (config.gpu_traversal && (config.gpu_terminals || config.sample_rivers))
            throw std::invalid_argument(
                "GPU traversal uses exact chance and cannot combine with terminal-only mode or "
                "sampling");
    }

    if (config.fp32 && spot.game == Game::NLH)
        throw std::invalid_argument("FP32 training is available for Omaha only");

    if (config.threads == 0) throw std::invalid_argument("Expected at least one thread");

    if ((config.evaluation_interval && *config.evaluation_interval <= 0) ||
        config.averaging_delay < 0 || config.averaging_delay >= config.max_iterations) {
        throw std::invalid_argument(
            "Expected a positive interval and a delay shorter than the solve");
    }

    if (config.target_exploitability &&
        (!std::isfinite(*config.target_exploitability) || *config.target_exploitability < 0)) {
        throw std::invalid_argument("Invalid exploitability target");
    }

    if (config.algorithm == Algorithm::DCFR && config.linear_averaging) {
        throw std::invalid_argument("Use --gamma=1 for linear DCFR averaging");
    }

    if (!std::isfinite(config.averaging_exponent) || config.averaging_exponent < 0)
        throw std::invalid_argument("Expected a finite, nonnegative averaging exponent");

    if (config.max_iterations <= 0 || spot.pot <= 0 || spot.stack <= 0) {
        throw std::invalid_argument("Expected positive iterations, pot and stack");
    }

    // Check the weight scale before allocating the game or starting any run.
    if (config.fp32)
        average_shift<float>(config);
    else
        average_shift<double>(config);

    if (spot.street() == Street::River && spot.bets.empty()) {
        throw std::invalid_argument("Expected at least one river bet");
    }

    if (config.sample_rivers && spot.street() != Street::Turn)
        throw std::invalid_argument("River sampling requires a four-card Omaha board");

    if (spot.street() != Street::River) {
        if (spot.pot + 2LL * spot.stack > std::numeric_limits<Chips>::max())
            throw std::invalid_argument("Pot and stacks exceed the chip limit");

        auto validate = [](const auto& sizes) {
            for (int percent : sizes) {
                if (percent <= 0 || percent > 100)
                    throw std::invalid_argument("Expected a bet percentage from 1 to 100");
            }
        };
        if (spot.street() == Street::Flop) validate(spot.turn_bet_percent);
        validate(spot.river_bet_percent);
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
}

void solve_runs(const Spot& spot, TrainingRuns runs, plo::SuitMapping& mapping,
                Batch* batch = nullptr) {
    for (const auto& run : runs.configs)
        validate_config(spot, run);
    const auto& config = runs.configs.front();
    const auto start = std::chrono::steady_clock::now();
    const auto root = betting::build(spot, config);
    const TraversalPlan plan(root, spot.street(), config.threads);

    if (spot.game == Game::NLH) {
        return train(spot, runs, root, plan, Deals(spot, config), start);
    }

    auto [ranges, overhead] = prepare_ranges(spot, config, root, plan);
    if (!config.suit_isomorphism || spot.street() != Street::River)
        return train(spot, runs, root, plan, plo::Deals(spot, config, std::move(ranges)), start,
                     overhead);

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
            auto& reused = runs.results.front();
            reused = batch->results[entry->second];
            reused.stats.reused = true;
            reused.stats.iteration_seconds = 0;
            return;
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
    return train(canonical, runs, root, plan, deals, start, overhead);
}

}  // namespace

std::vector<Result> solve_gpu_sweep(const Spot& spot, std::span<const SolveConfig> configs) {
    if (configs.empty()) return {};
    const auto& first = configs.front();
    for (const auto& run : configs) {
        if (!run.gpu_traversal || run.estimate_only || run.threads != first.threads ||
            run.omaha_memory_mib != first.omaha_memory_mib ||
            run.gpu_direct_masks != first.gpu_direct_masks ||
            run.all_in_cache != first.all_in_cache ||
            run.suit_isomorphism != first.suit_isomorphism ||
            run.collect_strategies != first.collect_strategies)
            throw std::invalid_argument(
                "A GPU sweep requires full traversal and a fixed game layout");
    }

    plo::SuitMapping mapping;
    std::vector<Result> results(configs.size());
    solve_runs(spot, {configs, results}, mapping);
    for (auto& result : results)
        if (!result.stats.canonical_board.empty()) mapping.restore(result);
    return results;
}

Result solve(const Spot& spot, const SolveConfig& config) {
    plo::SuitMapping mapping;
    Result result{};
    solve_runs(spot, {{&config, 1}, {&result, 1}}, mapping);
    if (!result.stats.canonical_board.empty()) mapping.restore(result);
    return result;
}

std::vector<Result> solve_batch(std::span<const Spot> spots, const SolveConfig& config) {
    Batch batch;
    batch.results.reserve(spots.size());
    batch.mappings.resize(spots.size());

    for (size_t i = 0; i < spots.size(); i++) {
        Result result{};
        solve_runs(spots[i], {{&config, 1}, {&result, 1}}, batch.mappings[i], &batch);
        batch.results.push_back(std::move(result));
    }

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

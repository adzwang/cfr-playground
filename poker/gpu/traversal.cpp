// Compile the betting tree and runout mappings into GPU work grouped by depth for exact CFR.

#include "traversal.hpp"

#include "bitsets.hpp"
#include "blockers.hpp"
#include "kernels.hpp"

#include <deque>
#include <limits>
#include <optional>
#include <unordered_map>

namespace river::plo {
namespace {

using gpu::Buffer;
using gpu::check;
using Kind = betting::Node::Kind;
using Node = betting::ExecutionNode;
using Pair = std::array<int, 2>;
using Reaches = std::array<ReachRow, 2>;

int index(size_t value) {
    if (value > std::numeric_limits<int>::max() - 128)
        throw std::length_error("CUDA traversal exceeds 32-bit indexing capacity");
    return int(value);
}

int allocate(int& end, size_t size) {
    const int first = end;
    end = index(end + size);
    return first;
}

struct Level {
    std::vector<Decision> decisions;
    std::vector<DealRow> deals;
    int deal_width = 0;
    std::array<std::vector<ChanceRow>, 2> chance;
    int width = 0;
};

struct Leaves {
    std::vector<Job> jobs;
    std::vector<BlockerBatch> batches;
    size_t showdowns = 0;

    void append(const DevicePlan& board, int reach, int values, bool showdown, float payoff) {
        auto job = board.job;
        job.reach = reach;
        job.values = values;
        job.showdown = showdown;
        job.payoff = payoff;
        if (batches.empty() || !batches.back().try_append(jobs, board, job)) {
            batches.push_back({jobs.size()});
            batches.back().try_append(jobs, board, job);
        }
        showdowns += job.showdown;
    }
};

// Construction visits public histories once. Decisions keep the CPU training
// offsets so a checkpoint can download the sums directly into the CPU evaluator.
struct Schedule {
    std::span<const Node> nodes;
    BoardPlans& boards;
    std::optional<BitsetPlan> bitsets;
    std::deque<Level> levels;
    std::vector<ChanceLink> links;
    std::vector<unsigned> parents;
    std::unordered_map<const Runouts::Branch*, Pair> parent_offsets;
    std::unordered_map<const Runouts*, int> all_in_offsets;
    std::vector<short> outcomes;
    std::vector<AllInJob> all_ins;
    std::array<Leaves, 2> leaves;
    int reaches = 0;
    Pair values{};

    Schedule(std::span<const Node> nodes, BoardPlans& boards, const Deals& root,
             const Runouts* runouts, bool direct_masks)
        : nodes(nodes), boards(boards) {
        if (auto kind = BitsetPlan::select(root, runouts, direct_masks))
            bitsets.emplace(*kind);
        else
            boards.preload(root, runouts);

        Reaches reach{};
        for (int p : {0, 1}) {
            reach[p] = {allocate(reaches, root.initial[p].size()), -1};
            values[p] = index(root.initial[p].size());
        }
        visit(nodes.front(), root, runouts, nullptr, 0, reach, {});
    }

    // A public card always maps the same surviving hands to the same parent
    // hands. Only the base of the reach row depends on the betting history.
    Pair parent_maps(const Runouts::Branch& card) {
        auto [entry, added] = parent_offsets.try_emplace(&card);
        if (added) {
            for (int p : {0, 1}) {
                entry->second[p] = index(parents.size());
                const auto& map = card.parent[p];
                index(parents.size() + map.size());
                parents.insert(parents.end(), map.begin(), map.end());
            }
        }
        return entry->second;
    }

    void all_in(const Runouts& cards, const Deals& board, Reaches reach, Pair value, double stake) {
        const auto& table = cards.all_in;
        const int oop = index(board.initial[0].size());
        const int ip = index(board.initial[1].size());
        const auto [offset, added] = all_in_offsets.try_emplace(&cards, index(outcomes.size()));
        if (added) {
            // Index each copy by opponent first, hero second. Reverse the
            // sign for IP so both passes use the same kernel.
            const int start = offset->second;
            outcomes.resize(index(outcomes.size() + 2 * table.outcomes.size()));
            for (int i = 0; i < oop; i++) {
                for (int j = 0; j < ip; j++) {
                    const short wins = table.outcomes[i * ip + j];
                    outcomes[start + j * oop + i] = wins;
                    outcomes[start + oop * ip + i * ip + j] = -wins;
                }
            }
        }
        all_ins.push_back({{oop, ip},
                           {reach[0].first, reach[1].first},
                           {value[0], value[1]},
                           offset->second,
                           float(stake / table.runouts)});
    }

    void visit(const Node& node, const Deals& board, const Runouts* cards,
               const Runouts::Branch* branch, size_t depth, Reaches reach, Pair value) {
        if (node.kind != Kind::Decision && (reach[0].parent_map >= 0 || reach[1].parent_map >= 0))
            throw std::logic_error("Only decisions can consume mapped river reaches");

        if (node.kind == Kind::Fold || node.kind == Kind::Showdown) {
            const bool showdown = node.kind == Kind::Showdown;
            for (int p : {0, 1}) {
                const int opponent = reach[1 - p].first;
                const float payoff = p && !showdown ? -node.payoff : node.payoff;
                if (bitsets)
                    bitsets->append(board, p, opponent, value[p], showdown, payoff);
                else
                    leaves[p].append(boards.get(&board, p), opponent, value[p], showdown, payoff);
            }
            return;
        }

        if (node.kind == Kind::Chance && node.payoff > 0 && !cards->all_in.outcomes.empty()) {
            all_in(*cards, board, reach, value, node.payoff);
            return;
        }

        if (depth >= levels.size()) levels.resize(depth + 1);
        auto& level = levels[depth];

        if (node.kind == Kind::Chance) {
            chance(level, nodes[node.first_child], board, *cards, depth, reach, value);
            return;
        }

        Decision decision{};
        const int actor = int(node.player);
        decision.actor = actor;
        decision.actions = index(node.actions);
        decision.policy =
            index(node.offset + (branch ? branch->first_row[actor] * node.actions : 0));
        decision.reach = reach[actor];
        decision.next_reach = allocate(reaches, node.actions * board.initial[actor].size());

        for (int p : {0, 1}) {
            decision.hands[p] = index(board.initial[p].size());
            decision.values[p] = value[p];
            decision.children[p] = allocate(values[p], node.actions * board.initial[p].size());
            level.width = std::max(level.width, decision.hands[p]);
        }
        level.decisions.push_back(decision);

        for (int a = 0; a < decision.actions; a++) {
            // The actor has now produced a river row. The other seat can
            // still need its turn row after a check or any opening bet.
            reach[actor] = {decision.next_reach + a * decision.hands[actor], -1};
            for (int p : {0, 1})
                value[p] = decision.children[p] + a * decision.hands[p];
            visit(nodes[node.first_child + a], board, cards, branch, depth + 1, reach, value);
        }
    }

    void chance(Level& level, const Node& child, const Deals& board, const Runouts& cards,
                size_t depth, Reaches reach, Pair value) {
        // Invert child -> parent maps once. One GPU thread then combines a
        // parent's children in CPU scatter order without atomic additions.
        Pair first{};
        for (int p : {0, 1}) {
            auto& rows = level.chance[p];
            first[p] = index(rows.size());
            for (int h = 0; h < index(board.initial[p].size()); h++)
                rows.push_back({value[p] + h, 0, 0});

            for (const auto& card : cards.branches) {
                for (auto h : card.parent[p])
                    rows[first[p] + h].end++;
            }
            int end = index(links.size());
            for (size_t i = first[p]; i < rows.size(); i++) {
                const int start = allocate(end, rows[i].end);
                rows[i].first = rows[i].end = start;
            }
            links.resize(end);
        }

        for (const auto& card : cards.branches) {
            // Uncached turn all-ins go straight to a blocker scan. Flop deals can
            // lead to another chance node. Gather contiguous rows for both.
            const bool fuse = !card.next && child.kind == Kind::Decision;
            const Pair maps = parent_maps(card);
            Reaches next_reach{};
            Pair next_value{};
            for (int p : {0, 1}) {
                const auto& parent = card.parent[p];
                const ReachRow source{reach[p].first, maps[p]};
                if (fuse) {
                    next_reach[p] = source;
                } else {
                    const int start = allocate(reaches, parent.size());
                    next_reach[p] = {start, -1};
                    level.deals.push_back({source, start, index(parent.size())});
                    level.deal_width = std::max(level.deal_width, index(parent.size()));
                }
                next_value[p] = allocate(values[p], parent.size());
                for (int h = 0; h < index(parent.size()); h++) {
                    auto& row = level.chance[p][first[p] + parent[h]];
                    links[row.end++] = {next_value[p] + h, float(card.probability[p][h])};
                }
            }
            visit(child, card.deals, card.next.get(), &card, depth + 1, next_reach, next_value);
        }
    }
};

struct RowKernels {
    CUfunction wide;
    CUfunction packed;
};

template <typename T>
struct Table {
    std::unique_ptr<Buffer<T>> data;
    size_t count = 0;

    void upload(const std::vector<T>& host) {
        count = host.size();
        if (count) data = std::make_unique<Buffer<T>>(host);
    }

    CUdeviceptr at(size_t i = 0) const { return data->address + i * sizeof(T); }
    size_t bytes() const { return count * sizeof(T); }

    template <typename... Args>
    void run_rows(RowKernels kernels, int width, Args... args) const {
        if (!count) return;
        if (width <= 2 * decision_lanes) {
            gpu::launch_packed<row_block_size, decision_lanes>(kernels.packed, index(count), at(),
                                                               args...);
            return;
        }

        // CUDA's y dimension has a maximum of 65,535 rows per launch.
        for (size_t i = 0; i < count; i += 65535) {
            const int batch = std::min<size_t>(65535, count - i);
            launch_rows(kernels.wide, width, batch, at(i), args...);
        }
    }
};

struct DeviceLevel {
    Table<Decision> decisions;
    Table<DealRow> deals;
    Table<ChanceRow> chance[2];
    int width, deal_width;
};

}  // namespace

struct GpuTraversal::Impl {
    SolveStats& stats;
    SolverKernels module;
    RowKernels descend{module.kernel("descend"), module.kernel("descend_packed")};
    RowKernels ascend{module.kernel("ascend"), module.kernel("ascend_packed")};
    RowKernels respond{module.kernel("respond"), module.kernel("respond_packed")};
    RowKernels deal{module.kernel("deal"), module.kernel("deal_packed")};
    CUfunction average = module.kernel("average");
    CUfunction mark_live_rows = module.kernel("mark_live_rows");
    CUfunction scan = module.kernel("scan");
    CUfunction evaluate = module.kernel("evaluate");
    CUfunction evaluate_all_in = module.kernel("evaluate_all_in");

    BoardPlans boards;
    std::optional<BitsetTerminals> bitsets;
    std::vector<DeviceLevel> levels;
    Table<ChanceLink> links;
    Table<unsigned> parents;
    Table<AllInJob> all_ins;
    Table<short> outcomes;
    Table<Job> jobs[2];
    std::vector<BlockerBatch> batches[2];
    size_t showdowns[2], pairs[2]{};
    Buffer<float> regrets, sums;
    std::unique_ptr<Buffer<float>> reach, values, prefix;
    std::vector<float> initial;
    std::vector<float> root_values;
    std::vector<double> root_utilities;

    Impl(std::span<const Node> nodes, const Deals& deals, const Runouts* cards, size_t cells,
         bool direct_masks, SolveStats& stats)
        : stats(stats), regrets(index(cells)), sums(cells) {
        Schedule schedule(nodes, boards, deals, cards, direct_masks);
        levels.resize(schedule.levels.size());
        links.upload(schedule.links);
        parents.upload(schedule.parents);
        all_ins.upload(schedule.all_ins);
        outcomes.upload(schedule.outcomes);
        size_t bytes = boards.bytes() + links.bytes() + parents.bytes();
        bytes += all_ins.bytes() + outcomes.bytes();
        for (size_t i = 0; i < levels.size(); i++) {
            auto& level = levels[i];
            const auto& host = schedule.levels[i];
            level.width = host.width;
            level.deal_width = host.deal_width;
            level.decisions.upload(host.decisions);
            level.deals.upload(host.deals);
            bytes += level.decisions.bytes() + level.deals.bytes();
            for (int p : {0, 1}) {
                level.chance[p].upload(host.chance[p]);
                bytes += level.chance[p].bytes();
            }
        }

        if (schedule.bitsets) {
            bitsets.emplace(module, *schedule.bitsets);
            bytes += bitsets->bytes();
        }

        size_t prefixes = 0;
        for (int p : {0, 1}) {
            initial.insert(initial.end(), deals.initial[p].begin(), deals.initial[p].end());
            if (bitsets) continue;

            auto& leaves = schedule.leaves[p];
            jobs[p].upload(leaves.jobs);
            showdowns[p] = leaves.showdowns;
            batches[p] = std::move(leaves.batches);
            for (const auto& batch : batches[p]) {
                prefixes = std::max(prefixes, batch.prefixes);
                pairs[p] += batch.pairs;
            }
            bytes += jobs[p].bytes();
        }

        reach = std::make_unique<Buffer<float>>(schedule.reaches);
        values = std::make_unique<Buffer<float>>(std::ranges::max(schedule.values));
        if (prefixes) prefix = std::make_unique<Buffer<float>>(prefixes);
        stats.gpu_bytes = bytes + regrets.bytes + sums.bytes + reach->bytes + values->bytes +
                          (prefix ? prefix->bytes : 0);

        reset();
    }

    void reset() {
        // Every other reach row, terminal flag and child value is overwritten
        // by the next pass before it is read.
        regrets.clear();
        sums.clear();
        check(cuMemcpyHtoD(reach->address, initial.data(), initial.size() * sizeof(float)));
    }

    CUdeviceptr parent_map() const { return parents.count ? parents.at() : 0; }

    void forward(CUdeviceptr weights) {
        const auto maps = parent_map();
        for (const auto& level : levels) {
            level.decisions.run_rows(descend, level.width, weights, reach->address, maps);
            level.deals.run_rows(deal, level.deal_width, reach->address, maps);
        }
    }

    // Training and best response differ only in how they combine decisions.
    void backward(int hero, auto combine) {
        if (all_ins.count) {
            gpu::launch_packed<row_block_size, decision_lanes>(
                evaluate_all_in, index(all_ins.count), all_ins.at(), hero, outcomes.at(),
                reach->address, values->address);
            stats.gpu_all_ins += all_ins.count;
            stats.gpu_batches++;
        }

        if (bitsets)
            bitsets->run(hero, reach->address, values->address, stats);
        else
            evaluate_prefixes(hero);

        for (auto it = levels.rbegin(); it != levels.rend(); ++it) {
            const auto& rows = it->chance[hero];
            if (rows.count)
                gpu::launch(average, index(rows.count), rows.at(), index(rows.count), links.at(),
                            values->address);
            combine(*it);
        }
    }

    void pass(int hero, float positive, float negative, float weight, int clamp) {
        forward(regrets.address);
        backward(hero, [&](const DeviceLevel& level) {
            level.decisions.run_rows(ascend, level.width, hero, reach->address, values->address,
                                     regrets.address, sums.address, positive, negative, weight,
                                     clamp, parent_map());
        });
    }

    double best_response(const Deals& root, int hero) {
        backward(hero, [&](const DeviceLevel& level) {
            level.decisions.run_rows(respond, level.width, hero, values->address);
        });

        // The schedule stores the root at offset zero. Use the same initial
        // weights and suit multiplicities as the double-precision evaluator.
        root_values.resize(root.initial[hero].size());
        check(
            cuMemcpyDtoH(root_values.data(), values->address, root_values.size() * sizeof(float)));
        root_utilities.assign(root_values.begin(), root_values.end());
        return root.expect(root_utilities, Player(hero)) / root.normalizer;
    }

    void evaluate_prefixes(int hero) {
        // Refresh the flags on each descent, including best-response checks.
        // A grid-stride loop covers larger schedules without a grid per batch.
        const int count = index(jobs[hero].count);
        gpu::launch(mark_live_rows, 32 * std::min(count, 65536), jobs[hero].at(), count,
                    reach->address);
        for (const auto& batch : batches[hero]) {
            const auto start = jobs[hero].at(batch.first);
            launch_rows(scan, batch.scan_width, batch.scans, start, reach->address,
                        prefix->address);
            stats.gpu_scans += batch.scans;
            launch_rows(evaluate, batch.hands, batch.count, start, prefix->address,
                        values->address);
        }

        stats.gpu_batches += batches[hero].size();
        stats.gpu_showdowns += showdowns[hero];
        stats.gpu_pairs += pairs[hero];
        stats.gpu_folds += jobs[hero].count + pairs[hero] - showdowns[hero];
    }
};

GpuTraversal::GpuTraversal(std::span<const Node> nodes, const Deals& deals, const Runouts* cards,
                           size_t cells, bool direct_masks, SolveStats& stats)
    : impl(std::make_unique<Impl>(nodes, deals, cards, cells, direct_masks, stats)) {}

GpuTraversal::~GpuTraversal() = default;

void GpuTraversal::reset() {
    impl->reset();
}

void GpuTraversal::iteration(float positive, float negative, float weight, bool clamp) {
    for (int p : {0, 1})
        impl->pass(p, positive, negative, weight, clamp);
}

double GpuTraversal::estimate_exploitability(const Deals& root) {
    // The average policy stays fixed for both responses, so share the descent.
    impl->forward(impl->sums.address);
    const double oop = impl->best_response(root, 0);
    const double ip = impl->best_response(root, 1);
    return (oop + ip) / 2;
}

void GpuTraversal::download(std::span<float> sums) {
    if (sums.size_bytes() != impl->sums.bytes)
        throw std::logic_error("GPU strategy sum layout differs from CPU evaluator");
    check(cuMemcpyDtoH(sums.data(), impl->sums.address, sums.size_bytes()));
}

}  // namespace river::plo

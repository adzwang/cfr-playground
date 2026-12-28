// Compile the betting tree and runout mappings into GPU work grouped by depth for exact CFR.

#include "traversal.hpp"

#include "blockers.hpp"

#include <deque>
#include <limits>

namespace river::plo {
namespace {

using gpu::Buffer;
using gpu::check;
using Kind = betting::Node::Kind;
using Node = betting::ExecutionNode;
using Pair = std::array<int, 2>;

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
    std::array<std::vector<ChanceRow>, 2> chance;
    int width = 0;
};

struct Batch {
    size_t first;
    int count = 0;
    int scan_width = 0;
    int hands = 0;
    size_t prefixes = 0;
};

struct Leaves {
    std::vector<Job> jobs;
    std::vector<Batch> batches;
    size_t showdowns = 0;

    void append(const DevicePlan& board, const Node& node, int hero, int reach, int values) {
        if (batches.empty() || batches.back().count == 65535 ||
            batches.back().prefixes + board.prefix_count > prefix_limit)
            batches.push_back({jobs.size()});

        auto& batch = batches.back();
        auto job = board.job;
        job.prefix = index(batch.prefixes);
        job.reach = reach;
        job.values = values;
        job.showdown = node.kind == Kind::Showdown;
        job.payoff = hero && !job.showdown ? -node.payoff : node.payoff;
        jobs.push_back(job);

        batch.count++;
        batch.prefixes += board.prefix_count;
        batch.scan_width = std::max(batch.scan_width, board.scan_width());
        batch.hands = std::max(batch.hands, job.hands);
        showdowns += job.showdown;
    }
};

// Construction visits public histories once. Decisions keep the CPU training
// offsets so a checkpoint can download the sums directly into the CPU evaluator.
struct Schedule {
    std::span<const Node> nodes;
    BoardPlans& boards;
    std::deque<Level> levels;
    std::vector<ChanceLink> links;
    std::array<Leaves, 2> leaves;
    int reaches = 0;
    Pair values{};

    Schedule(std::span<const Node> nodes, BoardPlans& boards, const Deals& root,
             const Runouts* runouts)
        : nodes(nodes), boards(boards) {
        Pair reach{};
        for (int p : {0, 1}) {
            reach[p] = allocate(reaches, root.initial[p].size());
            values[p] = index(root.initial[p].size());
        }
        visit(nodes.front(), root, runouts, nullptr, 0, reach, {});
    }

    void visit(const Node& node, const Deals& board, const Runouts* cards,
               const Runouts::Branch* branch, size_t depth, Pair reach, Pair value) {
        if (node.kind == Kind::Fold || node.kind == Kind::Showdown) {
            for (int p : {0, 1})
                leaves[p].append(boards.get(&board, p), node, p, reach[1 - p], value[p]);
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
            reach[actor] = decision.next_reach + a * decision.hands[actor];
            for (int p : {0, 1})
                value[p] = decision.children[p] + a * decision.hands[p];
            visit(nodes[node.first_child + a], board, cards, branch, depth + 1, reach, value);
        }
    }

    void chance(Level& level, const Node& child, const Deals& board, const Runouts& cards,
                size_t depth, Pair reach, Pair value) {
        // Invert child -> parent maps once. One GPU thread then combines a
        // parent's children in CPU scatter order without atomic additions.
        Pair first{};
        for (int p : {0, 1}) {
            auto& rows = level.chance[p];
            first[p] = index(rows.size());
            for (int h = 0; h < index(board.initial[p].size()); h++)
                rows.push_back({reach[p] + h, value[p] + h, 0, 0});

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
            Pair next_reach{}, next_value{};
            for (int p : {0, 1}) {
                const auto& parent = card.parent[p];
                next_reach[p] = allocate(reaches, parent.size());
                next_value[p] = allocate(values[p], parent.size());
                for (int h = 0; h < index(parent.size()); h++) {
                    auto& row = level.chance[p][first[p] + parent[h]];
                    links[row.end++] = {next_reach[p] + h, next_value[p] + h,
                                        float(card.probability[p][h])};
                }
            }
            visit(child, card.deals, card.next.get(), &card, depth + 1, next_reach, next_value);
        }
    }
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
};

struct DeviceLevel {
    Table<Decision> decisions;
    Table<ChanceRow> chance[2];
    int width;

    template <typename... Args>
    void run(CUfunction kernel, Args... args) const {
        // CUDA's y dimension has a maximum of 65,535 rows per launch.
        for (size_t i = 0; i < decisions.count; i += 65535) {
            const int count = std::min<size_t>(65535, decisions.count - i);
            launch_rows(kernel, width, count, decisions.at(i), args...);
        }
    }
};

}  // namespace

struct GpuTraversal::Impl {
    SolveStats& stats;
    gpu::Context context;
    gpu::Module module{terminal_source};
    CUfunction descend = module.kernel("descend");
    CUfunction ascend = module.kernel("ascend");
    CUfunction deal = module.kernel("deal");
    CUfunction average = module.kernel("average");
    CUfunction scan = module.kernel("scan");
    CUfunction evaluate = module.kernel("evaluate");

    BoardPlans boards;
    std::vector<DeviceLevel> levels;
    Table<ChanceLink> links;
    Table<Job> jobs[2];
    std::vector<Batch> batches[2];
    size_t showdowns[2];
    Buffer<float> regrets, sums, policy;
    std::unique_ptr<Buffer<float>> reach, values, prefix;

    Impl(std::span<const Node> nodes, const Deals& deals, const Runouts* cards, size_t cells,
         SolveStats& stats)
        : stats(stats), regrets(index(cells)), sums(cells), policy(cells) {
        boards.preload(deals, cards);
        Schedule schedule(nodes, boards, deals, cards);
        levels.resize(schedule.levels.size());
        links.upload(schedule.links);
        size_t bytes = boards.bytes() + links.bytes();
        for (size_t i = 0; i < levels.size(); i++) {
            auto& level = levels[i];
            const auto& host = schedule.levels[i];
            level.width = host.width;
            level.decisions.upload(host.decisions);
            bytes += level.decisions.bytes();
            for (int p : {0, 1}) {
                level.chance[p].upload(host.chance[p]);
                bytes += level.chance[p].bytes();
            }
        }

        size_t prefixes = 0;
        std::vector<float> initial;
        for (int p : {0, 1}) {
            initial.insert(initial.end(), deals.initial[p].begin(), deals.initial[p].end());
            auto& leaves = schedule.leaves[p];
            jobs[p].upload(leaves.jobs);
            showdowns[p] = leaves.showdowns;
            batches[p] = std::move(leaves.batches);
            for (const auto& batch : batches[p])
                prefixes = std::max(prefixes, batch.prefixes);
            bytes += jobs[p].bytes();
        }

        reach = std::make_unique<Buffer<float>>(schedule.reaches);
        values = std::make_unique<Buffer<float>>(std::ranges::max(schedule.values));
        prefix = std::make_unique<Buffer<float>>(prefixes);
        stats.gpu_bytes = bytes + regrets.bytes + sums.bytes + policy.bytes + reach->bytes +
                          values->bytes + prefix->bytes;

        regrets.clear();
        sums.clear();
        check(cuMemcpyHtoD(reach->address, initial.data(), initial.size() * sizeof(float)));
    }

    void pass(int hero, float positive, float negative, float weight, int clamp) {
        for (const auto& level : levels) {
            level.run(descend, regrets.address, policy.address, reach->address);
            for (const auto& rows : level.chance) {
                if (rows.count)
                    gpu::launch(deal, index(rows.count), rows.at(), index(rows.count), links.at(),
                                reach->address);
            }
        }

        for (const auto& batch : batches[hero]) {
            const auto start = jobs[hero].at(batch.first);
            launch_rows(scan, batch.scan_width, batch.count, start, reach->address,
                        prefix->address);
            launch_rows(evaluate, batch.hands, batch.count, start, prefix->address,
                        values->address);
        }

        for (auto it = levels.rbegin(); it != levels.rend(); ++it) {
            const auto& rows = it->chance[hero];
            if (rows.count)
                gpu::launch(average, index(rows.count), rows.at(), index(rows.count), links.at(),
                            values->address);
            it->run(ascend, hero, reach->address, policy.address, values->address, regrets.address,
                    sums.address, positive, negative, weight, clamp);
        }
        stats.gpu_batches += batches[hero].size();
        stats.gpu_showdowns += showdowns[hero];
        stats.gpu_folds += jobs[hero].count - showdowns[hero];
    }
};

GpuTraversal::GpuTraversal(std::span<const Node> nodes, const Deals& deals, const Runouts* cards,
                           size_t cells, SolveStats& stats)
    : impl(std::make_unique<Impl>(nodes, deals, cards, cells, stats)) {}

GpuTraversal::~GpuTraversal() = default;

void GpuTraversal::iteration(float positive, float negative, float weight, bool clamp) {
    for (int p : {0, 1})
        impl->pass(p, positive, negative, weight, clamp);
}

void GpuTraversal::download(std::span<float> sums) {
    if (sums.size_bytes() != impl->sums.bytes)
        throw std::logic_error("GPU strategy sum layout differs from CPU evaluator");
    check(cuMemcpyDtoH(sums.data(), impl->sums.address, sums.size_bytes()));
}

}  // namespace river::plo

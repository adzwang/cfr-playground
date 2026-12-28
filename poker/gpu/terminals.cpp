// Build board-specific blocker queries once and execute bounded batches of Omaha leaves on CUDA.

#include "terminals.hpp"

#include "device.hpp"
#include "layout.hpp"

#include <algorithm>
#include <bit>
#include <unordered_map>

namespace river::plo {

// Each list contains the physical opponent hands holding a particular subset,
// in increasing rank order. One extra list contains the entire opponent range.
// The columns used to read reach can repeat when suit grouping is enabled.
struct TerminalPlan {
    std::vector<Segment> segments;
    std::vector<int> columns;
    std::vector<int> offsets{0};
    std::vector<Query> queries;
    int short_lists = 0;

    TerminalPlan(const Deals& board, int hero) {
        const int opponent = 1 - hero;
        const auto& other = board.blockers[opponent];
        const auto& group = board.groups[opponent].group_of;
        const auto all = board.slot_count();
        std::vector<Segment> lists(all + 1);

        auto each = [&](auto visit) {
            for (size_t i = 0; i < other.rows.size(); i++) {
                visit(all, i);
                const auto& row = other.rows[i];
                for (auto j = row.begin; j < row.end; j++)
                    visit((*other.ids)[j], i);
            }
        };

        each([&](size_t id, size_t) { lists[id].end++; });
        int size = 0;
        for (auto& list : lists) {
            const int count = list.end;
            list = {size, size};
            size += count;
        }

        std::vector<HandRank> ranks(size);
        columns.resize(size);
        each([&](size_t id, size_t i) {
            const int j = lists[id].end++;
            columns[j] = group.empty() ? i : group[i];
            ranks[j] = other.rows[i].rank;
        });

        // One signed lookup per subset. The rank boundaries and subset
        // membership stay fixed for every action history on this board.
        for (size_t i = 0; i < board.initial[hero].size(); i++) {
            const auto& row = board.own_row(hero, i);
            auto append = [&](size_t id, int sign) {
                const auto [begin, end] = lists[id];
                if (begin == end) return;
                const auto first = ranks.begin() + begin;
                const auto [lo, hi] = std::equal_range(first, ranks.begin() + end, row.rank);
                auto index = [&](auto it) -> int {
                    return it == first ? 0 : sign * (it - ranks.begin());
                };
                queries.push_back({index(lo), index(hi), sign * end});
            };

            append(all, 1);
            for (auto j = row.begin; j < row.end; j++)
                append((*board.blockers[hero].ids)[j], j < row.even ? -1 : 1);

            offsets.push_back(queries.size());
        }

        for (const auto& list : lists) {
            if (list.begin != list.end) segments.push_back(list);
        }
        auto middle = std::partition(segments.begin(), segments.end(),
                                     [](Segment s) { return s.end - s.begin <= 12; });
        short_lists = middle - segments.begin();
    }
};

namespace {
using gpu::Buffer;
using gpu::check;

const char source[] =
#include "poker/gpu/terminals.inc"
    ;

template <typename T>
const T* address(const Buffer<T>& buffer) {
    return reinterpret_cast<const T*>(buffer.address);
}

struct DevicePlan {
    Buffer<Segment> segments;
    Buffer<int> columns;
    Buffer<int> offsets;
    Buffer<Query> queries;
    Job job;
    size_t prefix_count;

    explicit DevicePlan(const TerminalPlan& plan)
        : segments(plan.segments),
          columns(plan.columns),
          offsets(plan.offsets),
          queries(plan.queries),
          job{address(segments),
              address(columns),
              address(offsets),
              address(queries),
              plan.short_lists,
              int(plan.segments.size()),
              int(plan.offsets.size() - 1)},
          prefix_count(plan.columns.size()) {}
};

constexpr size_t batch_limit = 512;
constexpr size_t prefix_limit = 4 * 1024 * 1024;
constexpr size_t row_limit = 512 * 1024;

void reserve(std::unique_ptr<Buffer<float>>& buffer, size_t count) {
    if (!buffer || buffer->bytes < count * sizeof(float))
        buffer = std::make_unique<Buffer<float>>(std::bit_ceil(count));
}

void launch(CUfunction kernel, int width, int height, CUdeviceptr jobs, CUdeviceptr input,
            CUdeviceptr output) {
    void* args[] = {&jobs, &input, &output};
    const int blocks = std::min(256, (width + 127) / 128);
    check(cuLaunchKernel(kernel, blocks, height, 1, 128, 1, 1, 0, nullptr, args, nullptr));
}
}  // namespace

struct TerminalBatch::Impl {
    SolveStats& stats;
    gpu::Context context;
    gpu::Module module{source};
    CUfunction scan = module.kernel("scan");
    CUfunction evaluate = module.kernel("evaluate");
    std::array<std::unordered_map<const Deals*, DevicePlan>, 2> plans;
    Buffer<Job> device_jobs{batch_limit};
    std::unique_ptr<Buffer<float>> input, prefix, output;
    std::vector<Job> jobs;
    std::vector<float> reaches, results;
    std::vector<const Deals*> boards;
    std::optional<std::generator<Terminal>> stream;
    std::optional<std::ranges::iterator_t<std::generator<Terminal>>> cursor;
    int hero = 0;
    size_t next = 0;

    explicit Impl(SolveStats& stats) : stats(stats) {}

    const DevicePlan& plan(const Deals* board) {
        auto& cache = plans[hero];
        if (auto it = cache.find(board); it != cache.end()) return it->second;
        return cache.try_emplace(board, TerminalPlan(*board, hero)).first->second;
    }

    void refill() {
        next = 0;
        jobs.clear();
        boards.clear();
        reaches.clear();
        size_t prefixes = 0, values = 0;
        int scan_width = 0, hands = 0;

        while (jobs.size() < batch_limit && *cursor != stream->end()) {
            const Terminal leaf = **cursor;
            if (leaf.reach.size() != leaf.board->initial[1 - hero].size())
                throw std::logic_error("GPU reach width differs from the board's opponent range");
            const auto& device = plan(leaf.board);
            Job job = device.job;

            // A particularly wide range can still run as a single job.
            if (!jobs.empty() &&
                (prefixes + device.prefix_count > prefix_limit || values + job.hands > row_limit ||
                 reaches.size() + leaf.reach.size() > row_limit))
                break;

            job.reach = reaches.size();
            job.prefix = prefixes;
            job.values = values;
            job.payoff = leaf.payoff;
            job.showdown = leaf.showdown;

            jobs.push_back(job);
            boards.push_back(leaf.board);
            reaches.insert(reaches.end(), leaf.reach.begin(), leaf.reach.end());
            prefixes += device.prefix_count;
            values += job.hands;
            hands = std::max(hands, job.hands);
            const int warps = std::min(1024, job.lists - job.short_lists);
            scan_width = std::max({scan_width, job.short_lists, 32 * warps});
            ++*cursor;
        }

        if (jobs.empty()) throw std::logic_error("GPU terminal stream ended early");

        reserve(input, reaches.size());
        reserve(prefix, prefixes);
        reserve(output, values);
        results.resize(values);
        check(cuMemcpyHtoD(device_jobs.address, jobs.data(), jobs.size() * sizeof(Job)));
        check(cuMemcpyHtoD(input->address, reaches.data(), reaches.size() * sizeof(float)));
        launch(scan, scan_width, jobs.size(), device_jobs.address, input->address, prefix->address);
        launch(evaluate, hands, jobs.size(), device_jobs.address, prefix->address, output->address);
        check(cuMemcpyDtoH(results.data(), output->address, values * sizeof(float)));
        stats.gpu_batches++;
    }
};

TerminalBatch::TerminalBatch(SolveStats& stats) : impl(std::make_unique<Impl>(stats)) {}
TerminalBatch::~TerminalBatch() = default;

void TerminalBatch::begin(Player player, std::generator<Terminal> leaves) {
    impl->hero = std::to_underlying(player);
    impl->stream.emplace(std::move(leaves));
    impl->cursor.emplace(impl->stream->begin());
}

void TerminalBatch::consume(const Terminal& leaf, std::span<float> values) {
    auto& batch = *impl;
    if (batch.next == batch.jobs.size()) batch.refill();

    const auto& job = batch.jobs[batch.next];
    if (leaf.board != batch.boards[batch.next] || values.size() != size_t(job.hands) ||
        job.payoff != leaf.payoff || job.showdown != leaf.showdown)
        throw std::logic_error("GPU terminal order differs from traversal");

    std::copy_n(batch.results.data() + job.values, values.size(), values.begin());
    batch.next++;
    if (leaf.showdown)
        batch.stats.gpu_showdowns++;
    else
        batch.stats.gpu_folds++;
}

void TerminalBatch::end() {
    if (impl->next != impl->jobs.size() || *impl->cursor != impl->stream->end())
        throw std::logic_error("Unconsumed GPU terminals");
    impl->cursor.reset();
    impl->stream.reset();
}

}  // namespace river::plo

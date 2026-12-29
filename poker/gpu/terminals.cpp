// Build board-specific blocker queries once and execute bounded batches of Omaha leaves on CUDA.

#include "terminals.hpp"

#include "../omaha_turn.hpp"
#include "blockers.hpp"
#include "kernels.hpp"
#include "scan_layout.hpp"

#include <algorithm>
#include <bit>
#include <cstring>

namespace river::plo {

// Each list contains the physical opponent hands holding a particular subset,
// in increasing rank order. One extra list contains the entire opponent range.
// The columns used to read reach can repeat when suit grouping is enabled.
struct TerminalPlan {
    static constexpr size_t query_width = 32;

    ScanLayout scans;
    std::vector<int> columns;
    std::vector<QueryRow> rows;
    std::vector<Query> queries;

    // Transpose one warp at a time. Each hand still visits its subsets in
    // the same order, including when the final warp has fewer than 32 hands.
    void append_warp(std::span<QueryRow> warp, std::span<const Query> source) {
        const int base = queries.size();
        const size_t slots = warp.size() * std::ranges::max(warp, {}, &QueryRow::count).count;

        // A single high-overlap hand can need 64 lookups beside hands with
        // just one. Keep compact rows when padding would exceed useful data.
        if (slots > 2 * source.size()) {
            queries.insert(queries.end(), source.begin(), source.end());
            for (auto& row : warp) {
                row.first += base;
                row.stride = 1;
            }
            return;
        }

        queries.resize(base + slots);
        for (size_t lane = 0; lane < warp.size(); lane++) {
            auto& row = warp[lane];
            for (int j = 0; j < row.count; j++)
                queries[base + lane + j * warp.size()] = source[row.first + j];
            row.first = base + lane;
            row.stride = warp.size();
        }
    }

    TerminalPlan(const Deals& board, int hero) {
        const int opponent = 1 - hero;
        const auto& other = board.blockers[opponent];
        const auto& group = board.groups[opponent].group_of;
        const auto all = board.slot_count();
        std::vector<BlockerList> lists(all + 1);

        auto each = [&](auto visit) {
            for (size_t i = 0; i < other.rows.size(); i++) {
                visit(all, i);
                const auto& row = other.rows[i];
                for (auto j = row.begin; j < row.end; j++)
                    visit((*other.ids)[j], i);
            }
        };

        each([&](size_t id, size_t) { lists[id].count++; });
        scans.build(lists);

        // Refill in rank order, writing directly to the final GPU layout.
        // The per-list count doubles as a cursor during this pass.
        for (auto& list : lists)
            list.count = 0;
        std::vector<HandRank> ranks(scans.entries);
        columns.resize(scans.entries);
        each([&](size_t id, size_t i) {
            auto& list = lists[id];
            const int offset = list.count++;
            columns[list.slot(offset)] = group.empty() ? i : group[i];
            ranks[list.rank_begin + offset] = other.rows[i].rank;
        });

        // Rank boundaries and subset membership stay fixed across all actions.
        std::vector<Query> pending;
        rows.resize(board.initial[hero].size());
        for (size_t i = 0; i < rows.size(); i++) {
            rows[i].first = pending.size();
            const auto& row = board.own_row(hero, i);
            auto append = [&](size_t id, int sign) {
                const auto& list = lists[id];
                if (!list.count) return;
                const auto first = ranks.begin() + list.rank_begin;
                const auto end = first + list.count;
                const auto [lo, hi] = std::equal_range(first, end, row.rank);
                // A boundary points just past the final included rank.
                // Store its prefix slot as a signed, one-based index.
                auto index = [&](auto it) -> int {
                    return it == first ? 0 : sign * (list.slot(it - first - 1) + 1);
                };
                pending.push_back({index(lo), index(hi), index(end)});
            };

            append(all, 1);
            for (auto j = row.begin; j < row.end; j++)
                append((*board.blockers[hero].ids)[j], j < row.even ? -1 : 1);

            rows[i].count = pending.size() - rows[i].first;
            const size_t width = i % query_width + 1;
            if (width == query_width || i + 1 == rows.size()) {
                append_warp(std::span(rows).subspan(i + 1 - width, width), pending);
                pending.clear();
            }
        }
    }
};

using gpu::Buffer;
using gpu::check;

namespace {

template <typename T>
CUdeviceptr append(std::vector<T>& rows, const std::vector<T>& data) {
    const auto start = rows.size() * sizeof(T);
    rows.insert(rows.end(), data.begin(), data.end());
    return start;
}

// One upload may mix all three formats. Align each new array independently.
template <typename T>
size_t append_indices(std::vector<std::byte>& bytes, const std::vector<T>& data, bool compact,
                      auto narrow) {
    using Small = decltype(narrow(data.front()));
    const auto alignment = compact ? alignof(Small) : alignof(T);
    const auto start = (bytes.size() + alignment - 1) / alignment * alignment;
    bytes.resize(start + data.size() * (compact ? sizeof(Small) : sizeof(T)));
    auto* out = bytes.data() + start;

    if (compact) {
        for (const auto& item : data) {
            const Small value = narrow(item);
            std::memcpy(out, &value, sizeof(value));
            out += sizeof(value);
        }
    } else {
        std::memcpy(out, data.data(), data.size() * sizeof(T));
    }
    return start;
}

struct Location {
    DevicePlan* plan;
    CUdeviceptr segments, columns, rows, queries;
};

}  // namespace

void BoardPlans::upload(std::span<const Deals* const> boards, int hero) {
    std::vector<Segment> lists;
    std::vector<QueryRow> ranges;
    std::vector<std::byte> packed;
    std::vector<Location> pending;

    auto flush = [&] {
        if (pending.empty()) return;
        const auto& a = segments.emplace_back(lists);
        const auto& b = rows.emplace_back(ranges);
        const auto& data = indices.emplace_back(packed);
        allocated += a.bytes + b.bytes + data.bytes;

        for (const auto& entry : pending) {
            auto& job = entry.plan->job;
            job.segments = reinterpret_cast<const Segment*>(a.address + entry.segments);
            job.rows = reinterpret_cast<const QueryRow*>(b.address + entry.rows);
            job.columns = reinterpret_cast<const void*>(data.address + entry.columns);
            job.queries = reinterpret_cast<const void*>(data.address + entry.queries);
        }

        pending.clear();
        lists.clear();
        ranges.clear();
        packed.clear();
    };

    for (const auto* board : boards) {
        auto [entry, added] = plans[hero].try_emplace(board);
        if (!added) continue;

        TerminalPlan plan(*board, hero);
        auto& device = entry->second;
        device.job.fold_values = -1;
        device.job.short_lists = plan.scans.short_lists;
        device.job.lists = int(plan.scans.segments.size());
        device.job.hands = int(plan.rows.size());
        device.prefix_count = plan.columns.size();
        device.job.opponents = int(board->initial[1 - hero].size());
        device.job.live = 1;  // Streamed jobs always scan their staged rows.
        const auto format = plan.scans.query_format(device.job.opponents);
        device.job.format = format;
        const auto columns =
            append_indices(packed, plan.columns, format != QueryFormat::Wide,
                           [](int column) { return static_cast<unsigned short>(column); });
        const auto queries =
            format == QueryFormat::Packed
                ? append_indices(packed, plan.queries, true, pack_query)
                : append_indices(packed, plan.queries, format == QueryFormat::Compact, [](Query q) {
                      return CompactQuery{short(q.weaker), short(q.weaker_or_tied), short(q.total)};
                  });
        pending.push_back({&device, append(lists, plan.scans.segments), columns,
                           append(ranges, plan.rows), queries});

        // Limit staging memory even when one board has a very wide range.
        const size_t bytes =
            lists.size() * sizeof(Segment) + ranges.size() * sizeof(QueryRow) + packed.size();
        if (bytes >= 16 * 1024 * 1024) flush();
    }
    flush();
}

void BoardPlans::preload(const Deals& root, const Runouts* cards) {
    std::vector<const Deals*> boards{&root};
    auto collect = [&](auto& self, const Runouts* draws) -> void {
        if (!draws) return;
        for (const auto& branch : draws->branches) {
            boards.push_back(&branch.deals);
            self(self, branch.next.get());
        }
    };
    collect(collect, cards);
    for (int hero : {0, 1})
        upload(boards, hero);
}

const DevicePlan& BoardPlans::get(const Deals* board, int hero) {
    auto& cache = plans[hero];
    if (auto it = cache.find(board); it != cache.end()) return it->second;
    upload({&board, 1}, hero);
    return cache.at(board);
}

namespace {

constexpr size_t batch_limit = 512;
constexpr size_t row_limit = 512 * 1024;

void reserve(std::unique_ptr<Buffer<float>>& buffer, size_t count) {
    if (!buffer || buffer->bytes < count * sizeof(float))
        buffer = std::make_unique<Buffer<float>>(std::bit_ceil(count));
}

}  // namespace

struct TerminalBatch::Impl {
    // Jobs can move when grouping scans. Results stay in traversal order.
    struct Output {
        const Deals* board;
        int values;
        int hands;
        float payoff;
        bool showdown;
    };

    SolveStats& stats;
    SolverKernels module;
    CUfunction scan = module.kernel("scan");
    CUfunction evaluate = module.kernel("evaluate");
    BoardPlans plans;
    Buffer<Job> device_jobs{batch_limit};
    std::unique_ptr<Buffer<float>> input, prefix, output;
    std::vector<Job> jobs;
    std::vector<float> reaches, results;
    std::vector<Output> outputs;
    std::optional<std::generator<Terminal>> stream;
    std::optional<std::ranges::iterator_t<std::generator<Terminal>>> cursor;
    int hero = 0;
    size_t next = 0;

    explicit Impl(SolveStats& stats) : stats(stats) {}

    void refill() {
        next = 0;
        jobs.clear();
        outputs.clear();
        reaches.clear();
        size_t values = 0;
        BlockerBatch batch;

        while (outputs.size() < batch_limit && *cursor != stream->end()) {
            const Terminal leaf = **cursor;
            if (leaf.reach.size() != leaf.board->initial[1 - hero].size())
                throw std::logic_error("GPU reach width differs from the board's opponent range");
            const auto& device = plans.get(leaf.board, hero);
            Job job = device.job;

            // The generator overwrites reach buffers between actions. Compare
            // against the staged copy, even when the source pointer is unchanged.
            const bool reuse =
                !outputs.empty() && outputs.back().board == leaf.board &&
                std::ranges::equal(leaf.reach, std::span(reaches).last(leaf.reach.size()));
            if (!jobs.empty() && (values + job.hands > row_limit ||
                                  (!reuse && reaches.size() + leaf.reach.size() > row_limit)))
                break;

            job.reach = reuse ? reaches.size() - leaf.reach.size() : reaches.size();
            job.values = values;
            job.payoff = leaf.payoff;
            job.showdown = leaf.showdown;
            if (!batch.try_append(jobs, device, job)) break;

            outputs.push_back({leaf.board, job.values, job.hands, leaf.payoff, leaf.showdown});
            if (!reuse) reaches.insert(reaches.end(), leaf.reach.begin(), leaf.reach.end());
            values += job.hands;
            ++*cursor;
        }

        if (jobs.empty()) throw std::logic_error("GPU terminal stream ended early");

        reserve(input, reaches.size());
        reserve(prefix, batch.prefixes);
        reserve(output, values);
        results.resize(values);
        check(cuMemcpyHtoD(device_jobs.address, jobs.data(), jobs.size() * sizeof(Job)));
        check(cuMemcpyHtoD(input->address, reaches.data(), reaches.size() * sizeof(float)));
        launch_rows(scan, batch.scan_width, batch.scans, device_jobs.address, input->address,
                    prefix->address);
        launch_rows(evaluate, batch.hands, batch.count, device_jobs.address, prefix->address,
                    output->address);
        check(cuMemcpyDtoH(results.data(), output->address, values * sizeof(float)));
        stats.gpu_batches++;
        stats.gpu_scans += batch.scans;
        stats.gpu_pairs += batch.pairs;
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
    if (batch.next == batch.outputs.size()) batch.refill();

    const auto& job = batch.outputs[batch.next];
    if (leaf.board != job.board || values.size() != size_t(job.hands) ||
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
    if (impl->next != impl->outputs.size() || *impl->cursor != impl->stream->end())
        throw std::logic_error("Unconsumed GPU terminals");
    impl->cursor.reset();
    impl->stream.reset();
}

}  // namespace river::plo

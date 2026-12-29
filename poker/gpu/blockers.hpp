// Share board-specific CUDA blocker tables and kernel launch geometry between both training modes.

#pragma once

#include "../omaha.hpp"
#include "device.hpp"
#include "layout.hpp"

#include <algorithm>
#include <deque>
#include <unordered_map>

namespace river::plo {

extern const char terminal_source[];

struct DevicePlan {
    Job job;
    size_t prefix_count;

    int scan_width() const {
        const int warps = std::min(1024, job.lists - job.short_lists);
        return std::max(job.short_lists, 32 * warps);
    }
};

class BoardPlans {
    // Store many small boards in each allocation. Jobs point into these
    // buffers for the lifetime of the solve.
    std::deque<gpu::Buffer<Segment>> segments;
    std::deque<gpu::Buffer<int>> columns;
    std::deque<gpu::Buffer<QueryRow>> rows;
    std::deque<gpu::Buffer<Query>> queries;
    size_t allocated = 0;
    void upload(std::span<const Deals* const> boards, int hero);

    std::array<std::unordered_map<const Deals*, DevicePlan>, 2> plans;

public:
    const DevicePlan& get(const Deals* board, int hero);
    void preload(const Deals& root, const Runouts* cards);
    size_t bytes() const { return allocated; }
};

inline constexpr size_t prefix_limit = 4 * 1024 * 1024;

// Consecutive leaves can use the same opponent reach on the same board.
// Keep the jobs that build prefix sums at the front. A fold followed by
// a showdown can share both the scan and the per-hand evaluation loop.
struct BlockerBatch {
    size_t first = 0;
    int count = 0;
    int scans = 0;
    int pairs = 0;
    int scan_width = 0;
    int hands = 0;
    size_t prefixes = 0;

    bool try_append(std::vector<Job>& jobs, const DevicePlan& plan, Job job) {
        Job* last = scans ? &jobs[first + scans - 1] : nullptr;
        const bool reuse = last && last->segments == job.segments && last->reach == job.reach;
        if (reuse && !last->showdown && job.showdown) {
            // Hero folds or calls the same bet. The two payoffs and output
            // slots differ, but every signed total is already read for the call.
            job.prefix = last->prefix;
            job.fold_values = last->values;
            job.fold_payoff = last->payoff;
            *last = job;
            pairs++;
            return true;
        }

        if (count == 65535) return false;  // CUDA grid height limit
        if (reuse) {
            job.prefix = last->prefix;
        } else {
            // An oversized board can still run alone.
            if (count && prefixes + plan.prefix_count > prefix_limit) return false;
            job.prefix = prefixes;
            prefixes += plan.prefix_count;
            scan_width = std::max(scan_width, plan.scan_width());
        }

        jobs.push_back(job);
        if (!reuse) {
            std::swap(jobs[first + scans], jobs.back());
            scans++;
        }
        count++;
        hands = std::max(hands, job.hands);
        return true;
    }
};

// Each row owns a separate job. Wide rows use a grid-stride loop in the kernel.
template <typename... Args>
void launch_rows(CUfunction kernel, int width, int height, Args... args) {
    void* params[] = {&args...};
    const int blocks = std::min(256, (width + 127) / 128);
    gpu::check(cuLaunchKernel(kernel, blocks, height, 1, 128, 1, 1, 0, nullptr, params, nullptr));
}

}  // namespace river::plo

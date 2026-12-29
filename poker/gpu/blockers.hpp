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

// Each row owns a separate job. Wide rows use a grid-stride loop in the kernel.
template <typename... Args>
void launch_rows(CUfunction kernel, int width, int height, Args... args) {
    void* params[] = {&args...};
    const int blocks = std::min(256, (width + 127) / 128);
    gpu::check(cuLaunchKernel(kernel, blocks, height, 1, 128, 1, 1, 0, nullptr, params, nullptr));
}

}  // namespace river::plo

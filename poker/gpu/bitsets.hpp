// Plan and execute PLO6 turn terminals using card masks shared across betting histories.

#pragma once

#include "../omaha.hpp"
#include "device.hpp"
#include "kernels.hpp"
#include "layout.hpp"

#include <unordered_map>

namespace river::plo {

// One plan covers both player passes. Only the terminal jobs depend
// on the betting history. The construction data dies after upload.
struct BitsetPlan {
    static bool preferred(const Deals& root, const Runouts* cards);

    struct Pass {
        std::vector<BitsetJob> jobs;
        int width = 0;
        size_t folds = 0;
        size_t showdowns = 0;
        size_t pairs = 0;
    };

    std::array<Pass, 2> passes;
    std::vector<unsigned> masks;
    std::vector<BitsetHand> hands;

    void append(const Deals& board, int hero, int reach, int values, bool showdown, float payoff);
    bool prefer_rank_groups() const;

private:
    std::array<std::unordered_map<const Deals*, BitsetJob>, 2> boards;
    BitsetJob describe(const Deals& board, int hero);
};

class BitsetTerminals {
    bool grouped_ranks;
    CUfunction evaluate;
    gpu::Buffer<unsigned> masks;
    gpu::Buffer<BitsetHand> hands;

    struct Pass {
        gpu::Buffer<BitsetJob> jobs;
        int width;
        size_t folds, showdowns, pairs;

        explicit Pass(const BitsetPlan::Pass& plan);
    };

    std::array<Pass, 2> passes;

public:
    BitsetTerminals(const SolverKernels& kernels, const BitsetPlan& plan);
    size_t bytes() const;
    void run(int hero, CUdeviceptr reach, CUdeviceptr values, SolveStats& stats) const;
};

}  // namespace river::plo

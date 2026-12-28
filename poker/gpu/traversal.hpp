// Run alternating Omaha CFR passes on CUDA and return strategy sums for exact CPU evaluation.

#pragma once

#include "../betting_tree.hpp"
#include "../omaha_turn.hpp"

namespace river::plo {

class GpuTraversal {
public:
    GpuTraversal(std::span<const betting::ExecutionNode> nodes, const Deals& deals,
                 const Runouts* cards, size_t cells, SolveStats& stats);
    ~GpuTraversal();

    void iteration(float positive, float negative, float weight, bool clamp);
    void download(std::span<float> sums);

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

}  // namespace river::plo

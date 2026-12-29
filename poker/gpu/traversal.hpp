// Train Omaha on CUDA, estimate best responses and export strategy sums for CPU verification.

#pragma once

#include "../betting_tree.hpp"
#include "../omaha_turn.hpp"

namespace river::plo {

class GpuTraversal {
public:
    GpuTraversal(std::span<const betting::ExecutionNode> nodes, const Deals& deals,
                 const Runouts* cards, size_t cells, bool direct_masks, SolveStats& stats);
    ~GpuTraversal();

    void reset();
    void iteration(float positive, float negative, float weight, bool clamp);
    double estimate_exploitability(const Deals& root);
    void download(std::span<float> sums);

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

}  // namespace river::plo

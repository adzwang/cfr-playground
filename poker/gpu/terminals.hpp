// Stream terminal reaches in traversal order and return one GPU value vector per training leaf.

#pragma once

#include "../omaha.hpp"

#include <generator>

namespace river::plo {

struct Terminal {
    const Deals* board;
    std::span<const float> reach;
    float payoff;
    bool showdown;
};

// The producer may run ahead because the opponent's strategy stays fixed
// throughout the current player's update. A batch can span several boards.
// Plans are keyed by board address. Each board must outlive this batch object.
class TerminalBatch {
public:
    explicit TerminalBatch(SolveStats& stats);
    ~TerminalBatch();

    void begin(Player player, std::generator<Terminal> leaves);
    void consume(const Terminal& leaf, std::span<float> values);
    void end();

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

}  // namespace river::plo

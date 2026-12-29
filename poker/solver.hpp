// Define the public solver API for spots, training options, progress, strategies and results.

#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "card.hpp"

namespace river {

using HandRank = int;
using Chips = int;
using IterationCount = int;

// When a jam is legal, merge sizes at or above this percentage of the effective stack.
inline constexpr int ALL_IN_THRESHOLD_PERCENT = 95;
static_assert(ALL_IN_THRESHOLD_PERCENT > 0 && ALL_IN_THRESHOLD_PERCENT <= 100);

enum class Street { Flop, Turn, River };
enum class Player { OOP, IP };
enum class Game { NLH, PLO4, PLO5, PLO6 };

// Higher wins. The caller supplies five distinct cards.
HandRank evaluate_five(const std::array<CardId, 5>& cards);

// One exact pair of hole cards in a player's range on a fixed board.
struct Hand {
    CardId first;   // First hole card ID
    CardId second;  // Second hole card ID
    HandRank rank;  // Best five of seven. Higher wins, equal ranks split the pot.
    double weight;  // Relative reach weight in (0, 1] before river betting

    std::string name() const;  // E.g. "AsAh"
};

using Range = std::vector<Hand>;

// Accepts "all", exact combos and classes such as "TT+,ATs+,AcKd:0.5". Weakest first.
Range parse_range(std::string_view board, std::string_view range);

// Standard opening sizes, rounded to whole chips, up to the legal maximum.
std::vector<Chips> standard_bets(Chips pot, Chips stack, Game game = Game::NLH);

// Inputs at the start of a betting round. Omaha accepts three to five board cards.
struct Spot {
    std::string board;                  // E.g. "2c4d6h8s" or "2c4d6h8sTc"
    std::array<std::string, 2> ranges;  // Out of position (OOP), then in position (IP)
    Chips pot;                          // Chips already in the middle
    Chips stack;                        // Effective stack remaining per player
    std::vector<Chips> bets = {};       // Chips. Empty selects standard before the river.

    // Both seats at every flop or turn raise, IP facing a lead on the river.
    // 2.0 means click (minimum raise). Larger multiples scale the opposing
    // player's total this street. The legal maximum is always offered.
    std::vector<double> ip_raise_to = {2.0, 2.5, 3.0, 4.0};
    Game game = Game::NLH;

    // Following a turn, size openings against the new river pot. Empty selects
    // the standard menu. The first street still uses absolute chip amounts.
    std::vector<int> river_bet_percent = {100};

    // Applied after a flop call or check-through, as percentages of the new pot.
    std::vector<int> turn_bet_percent = {100};

    Street street() const {
        if (game != Game::NLH && board.size() == 6) return Street::Flop;
        return game != Game::NLH && board.size() == 8 ? Street::Turn : Street::River;
    }
};

// Average strategy at one public decision point. Each private hand here
// defines a separate information set, like a card plus history in Kuhn.
// If actions = {"fold", "call"} and hands[0] = "QsQh", probabilities[1][0]
// is the chance of calling with QsQh. For each hand the actions sum to 1.
struct Strategy {
    std::string history;                             // E.g. "root/check/check/river-Tc/bet-100"
    Player player;                                   // Player to act
    std::vector<std::string> actions;                // Legal choices at this history
    std::vector<std::string> hands;                  // Acting player's combo names
    std::vector<std::vector<double>> probabilities;  // [action index][hand index]
};

struct Progress {
    IterationCount iterations;
    double exploitability;  // Chips
    double elapsed_seconds;
};

enum class Algorithm { CFRPlus, CFR, DCFR };

struct SolveConfig {
    IterationCount max_iterations = 10000;
    std::optional<double> target_exploitability;        // Fraction of the starting pot
    std::optional<IterationCount> evaluation_interval;  // 10 with GPU screening, otherwise 100
    Algorithm algorithm = Algorithm::DCFR;
    IterationCount averaging_delay = 0;
    bool linear_averaging = false;  // CFR and CFR+ only
    double averaging_exponent = 6;  // DCFR strategy weight = (iteration - delay)^gamma
    bool collect_strategies = true;
    std::function<void(const Progress&)> on_progress;
    size_t threads = 1;              // Includes the caller. Flop and turn can split after a check.
    bool suit_isomorphism = false;   // PLO only, canonicalise suits and group equivalent hands
    bool sparse_reach = false;       // PLO terminal shortcut for very few live opponent hands
    size_t omaha_memory_mib = 2048;  // Budget for the estimated dense solve size
    bool sample_rivers = false;      // Turn only, one river orbit per iteration
    std::uint32_t seed = 1;
    bool fp32 = false;             // Omaha training only. Evaluate and export in double precision.
    bool gpu_terminals = false;    // CUDA batches of Omaha folds and showdowns during FP32 training
    bool gpu_traversal = false;    // Keep the exact Omaha training passes on the GPU.
    bool gpu_direct_masks = true;  // Small ungrouped Omaha ranges only.
    bool gpu_screening = true;     // Screen target checks during GPU traversal without a callback.
    bool all_in_cache = true;      // Exact flop/turn all-ins on small ungrouped Omaha ranges.
    bool estimate_only = false;    // Return sizing stats without allocating CFR arrays or training.
};

struct SolveStats {
    size_t threads = 1;
    std::array<size_t, 2> hands{};
    std::array<size_t, 2> policy_rows{};  // Private hands after any suit grouping
    size_t blocker_slots = 0;
    size_t gpu_bytes = 0;   // Full traversal device buffers, excluding CUDA driver overhead
    size_t gpu_checks = 0;  // FP32 best-response estimates
    size_t cpu_checks = 0;  // Double-precision best-response evaluations, including the final one
    size_t gpu_batches = 0;
    size_t gpu_scans = 0;           // Scheduled prefix rows, including any skipped when empty
    size_t gpu_bitsets = 0;         // Terminal rows evaluated using direct or card masks
    bool gpu_direct_masks = false;  // One compatibility word per hero hand
    bool gpu_rank_groups = false;   // PLO6 bitsets use rank comparisons across 32 hands
    bool gpu_plan_reused = false;   // Fresh training on an already uploaded schedule
    size_t gpu_pairs = 0;           // Fold and showdown outputs evaluated in one pass
    size_t gpu_folds = 0;
    size_t gpu_showdowns = 0;
    size_t gpu_all_ins = 0;        // Called all-ins evaluated directly, including GPU screening
    size_t all_in_bytes = 0;       // Signed outcome tables shared across betting histories
    double iteration_seconds = 0;  // Training loop including best-response checkpoints
    std::string canonical_board;   // Canonical board for river-only Omaha solves
    size_t legal_turns = 0;
    size_t turn_representatives = 0;
    size_t legal_rivers = 0;  // From a flop, counts ordered (turn, river) pairs
    size_t river_representatives = 0;
    size_t training_cells = 0;             // Entries per persistent training array
    size_t training_bytes = 0;             // Regret and cumulative strategy arrays
    std::array<size_t, 3> street_bytes{};  // Training bytes on flop, turn and river
    size_t execution_bytes = 0;            // Flat betting instructions
    size_t estimated_bytes = 0;            // Omaha host estimate, excludes CUDA staging and VRAM
    bool reused = false;                   // An earlier spot in this batch supplied the solution
};

struct Result {
    IterationCount iterations;
    bool target_reached;
    double oop_ev;          // Expected chips won net of river contributions. IP gets pot - oop_ev.
    double exploitability;  // Mean gain in chips from a unilateral best response
    std::vector<Strategy> strategies;  // One table per nonterminal betting history
    SolveStats stats;
};

// One iteration updates OOP, then IP, using the same chance selection.
Result solve(const Spot& spot, const SolveConfig& config);
Result solve(const Spot& spot, IterationCount iterations);

// Train independently on one uploaded Omaha game. All runs must use GPU
// traversal with identical threads, suit grouping, export and memory settings.
// The plan and workspaces are released when this call returns.
std::vector<Result> solve_gpu_sweep(const Spot& spot, std::span<const SolveConfig> configs);

// In input order. With suit isomorphism enabled, equivalent Omaha river spots
// share one training run within this call. Progress reports training only.
std::vector<Result> solve_batch(std::span<const Spot> spots, const SolveConfig& config);
}  // namespace river

// Select card bitsets for overlapping PLO6 ranges and build one mask per card and board.

#include "bitsets.hpp"

#include "../omaha_turn.hpp"

#include <algorithm>

namespace river::plo {

bool BitsetPlan::preferred(const Deals& root, const Runouts* cards) {
    // The crossover was measured on turns with one reach per physical
    // hand. Grouped suit orbits need the prefix plan's column mapping.
    if (!cards || root.hands[0].front().count != 6) return false;

    // With two partial words the shared table costs more than scanning
    // tiny ranges. The overlap rule alone would always choose bitsets.
    if (root.hands[0].size() < 32 && root.hands[1].size() < 32) return false;

    auto grouped = [](const Deals& board) {
        return board.hands[0].size() != board.initial[0].size() ||
               board.hands[1].size() != board.initial[1].size();
    };
    if (grouped(root)) return false;
    for (const auto& river : cards->branches)
        if (river.next || grouped(river.deals)) return false;

    // Count the full-range entry and all shared subsets for each live
    // hand. Compare with the estimated number of 32-bit mask lookups.
    size_t entries = 0;
    for (const auto& table : root.blockers)
        for (const auto& row : table.rows)
            entries += 1 + row.end - row.begin;

    return root.hands[0].size() * root.hands[1].size() / 32 <= entries;
}

BitsetJob BitsetPlan::describe(const Deals& board, int hero) {
    auto [entry, added] = boards[hero].try_emplace(&board);
    auto& job = entry->second;
    if (!added) return job;

    const auto& own = board.hands[hero];
    const auto& other = board.hands[1 - hero];
    job.hands = own.size();
    job.opponents = other.size();
    job.words = (job.opponents + 31) / 32;
    job.masks = masks.size();
    job.first_hand = hands.size();
    job.showdown_values = -1;
    job.fold_values = -1;

    masks.resize(masks.size() + deck_size * job.words);
    for (int i = 0; i < job.opponents; i++) {
        for (auto card : other[i].cards)
            masks[job.masks + card * job.words + i / 32] |= 1u << (i % 32);
    }

    // Only river showdowns use the rank boundaries. Turn folds just
    // need the six cards, with all turn ranks still zero.
    for (const auto& hand : own) {
        auto [lo, hi] = std::ranges::equal_range(other, hand.rank, {}, &Hand::rank);
        auto& row = hands.emplace_back();
        row.weaker = lo - other.begin();
        row.weaker_or_tied = hi - other.begin();
        std::ranges::copy(hand.cards, row.cards);
    }
    return job;
}

void BitsetPlan::append(const Deals& board, int hero, int reach, int values, bool showdown,
                        float payoff) {
    auto& pass = passes[hero];
    auto job = describe(board, hero);
    job.reach = reach;
    pass.width = std::max(pass.width, job.hands);

    if (showdown) {
        pass.showdowns++;
        job.showdown_values = values;
        job.payoff = payoff;

        // Calling and folding to the same bet share all compatibility tests.
        if (!pass.jobs.empty()) {
            auto& last = pass.jobs.back();
            if (last.showdown_values < 0 && last.first_hand == job.first_hand &&
                last.reach == reach) {
                last.showdown_values = values;
                last.payoff = payoff;
                pass.pairs++;
                return;
            }
        }
    } else {
        pass.folds++;
        job.fold_values = values;
        job.fold_payoff = payoff;
    }
    pass.jobs.push_back(job);
}

bool BitsetPlan::prefer_rank_groups() const {
    // Every betting history on the same board shares the same rank bounds.
    // Count each seat and board once, excluding turn folds without ranks.
    std::vector<bool> seen(hands.size());
    size_t boards_seen = 0, hero_hands = 0, words = 0, tied = 0;
    for (const auto& pass : passes) {
        for (const auto& job : pass.jobs) {
            if (job.showdown_values < 0 || seen[job.first_hand]) continue;
            seen[job.first_hand] = true;
            boards_seen++;
            hero_hands += job.hands;
            words += size_t(job.hands) * job.words;
            for (int i = 0; i < job.hands; i++) {
                const auto& hand = hands[job.first_hand + i];
                // Only complete 32-hand groups inside [lo, hi) are all ties.
                const int first = (hand.weaker + 31) / 32;
                tied += std::max(0, hand.weaker_or_tied / 32 - first);
            }
        }
    }

    // Empirical cutoffs for the PLO6 turn fixtures on an RTX 3060.
    return boards_seen && hero_hands >= 1024 * boards_seen && tied * 5 >= words * 3;
}

BitsetTerminals::Pass::Pass(const BitsetPlan::Pass& plan)
    : jobs(plan.jobs),
      width(plan.width),
      folds(plan.folds),
      showdowns(plan.showdowns),
      pairs(plan.pairs) {}

BitsetTerminals::BitsetTerminals(const SolverKernels& kernels, const BitsetPlan& plan)
    : grouped_ranks(plan.prefer_rank_groups()),
      evaluate(kernels.kernel(grouped_ranks ? "evaluate_rank_words" : "evaluate_bitsets")),
      masks(plan.masks),
      hands(plan.hands),
      passes{Pass(plan.passes[0]), Pass(plan.passes[1])} {}

size_t BitsetTerminals::bytes() const {
    return masks.bytes + hands.bytes + passes[0].jobs.bytes + passes[1].jobs.bytes;
}

void BitsetTerminals::run(int hero, CUdeviceptr reach, CUdeviceptr values,
                          SolveStats& stats) const {
    const auto& pass = passes[hero];
    const size_t count = pass.folds + pass.showdowns - pass.pairs;
    constexpr int threads = 256;
    const int blocks = (pass.width + threads - 1) / threads;
    auto rows = hands.address;
    auto cards = masks.address;

    // CUDA limits the grid's y dimension to 65,535 terminal rows.
    for (size_t i = 0; i < count; i += 65535) {
        auto jobs = pass.jobs.address + i * sizeof(BitsetJob);
        void* args[] = {&jobs, &rows, &cards, &reach, &values};
        const auto height = std::min<size_t>(65535, count - i);
        gpu::check(
            cuLaunchKernel(evaluate, blocks, height, 1, threads, 1, 1, 0, nullptr, args, nullptr));
        stats.gpu_batches++;
    }

    stats.gpu_bitsets += count;
    stats.gpu_rank_groups = grouped_ranks;
    stats.gpu_folds += pass.folds;
    stats.gpu_showdowns += pass.showdowns;
    stats.gpu_pairs += pass.pairs;
}

}  // namespace river::plo

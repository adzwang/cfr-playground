// Choose the terminal mask representation and upload the immutable masks once per solve.

#include "bitsets.hpp"

#include "../omaha_turn.hpp"

#include <algorithm>

namespace river::plo {

namespace {

// Both mask formats index physical hands. A suit group can instead give
// several hands a single reach column, including on a later street.
bool grouped(const Deals& board, const Runouts* cards) {
    for (int p : {0, 1})
        if (board.hands[p].size() != board.initial[p].size()) return true;

    if (cards) {
        for (const auto& branch : cards->branches)
            if (grouped(branch.deals, branch.next.get())) return true;
    }
    return false;
}

}  // namespace

std::optional<BitsetPlan::Kind> BitsetPlan::select(const Deals& root, const Runouts* cards,
                                                   bool direct_masks) {
    // Each later board can only remove combinations.
    if (direct_masks && root.hands[0].size() <= mask_lanes && root.hands[1].size() <= mask_lanes) {
        if (grouped(root, cards)) return std::nullopt;
        return Kind::Direct;
    }

    // The wider card-bitset crossover was measured on PLO6 turns.
    if (!cards || cards->branches.empty() || cards->branches.front().next ||
        root.hands[0].front().count != 6 ||
        (root.hands[0].size() < mask_lanes && root.hands[1].size() < mask_lanes) ||
        grouped(root, cards))
        return std::nullopt;

    // Count the full-range entry and all shared subsets for each live
    // hand. Compare with the estimated number of 32-bit mask lookups.
    size_t entries = 0;
    for (const auto& table : root.blockers)
        for (const auto& row : table.rows)
            entries += 1 + row.end - row.begin;

    if (root.hands[0].size() * root.hands[1].size() / 32 <= entries) return Kind::Cards;
    return std::nullopt;
}

BitsetJob BitsetPlan::describe(const Deals& board, int hero) {
    auto [entry, added] = boards[hero].try_emplace(&board);
    auto& job = entry->second;
    if (!added) return job;

    const auto& own = board.hands[hero];
    const auto& other = board.hands[1 - hero];
    job.hands = own.size();
    job.opponents = other.size();
    job.masks = masks.size();
    job.showdown_values = -1;
    job.fold_values = -1;

    if (kind == Kind::Direct) {
        // Three adjacent arrays, each read across a warp of hero hands.
        // Compatible ties contribute to folds but have zero showdown payoff.
        if (job.hands > mask_lanes || job.opponents > mask_lanes)
            throw std::logic_error("Direct masks require at most 32 hands per seat");

        masks.resize(masks.size() + 3 * job.hands);
        for (int i = 0; i < job.hands; ++i) {
            auto* row = masks.data() + job.masks + i;
            const auto blocked = own[i].mask();
            for (int j = 0; j < job.opponents; ++j) {
                if (blocked & other[j].mask()) continue;

                row[0] |= 1u << j;
                if (own[i].rank > other[j].rank) row[job.hands] |= 1u << j;
                if (own[i].rank < other[j].rank) row[2 * job.hands] |= 1u << j;
            }
        }
        return job;
    }

    job.words = (job.opponents + 31) / 32;
    job.first_hand = hands.size();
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
            if (last.showdown_values < 0 && last.masks == job.masks && last.reach == reach) {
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
    if (kind == Kind::Direct) return false;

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
    : direct(plan.kind == BitsetPlan::Kind::Direct),
      grouped_ranks(plan.prefer_rank_groups()),
      evaluate(kernels.kernel(direct          ? "evaluate_direct"
                              : grouped_ranks ? "evaluate_rank_words"
                                              : "evaluate_bitsets")),
      masks(plan.masks),
      passes{Pass(plan.passes[0]), Pass(plan.passes[1])} {
    if (!direct) hands.emplace(plan.hands);
}

size_t BitsetTerminals::bytes() const {
    return masks.bytes + (hands ? hands->bytes : 0) + passes[0].jobs.bytes + passes[1].jobs.bytes;
}

void BitsetTerminals::run(int hero, CUdeviceptr reach, CUdeviceptr values,
                          SolveStats& stats) const {
    const auto& pass = passes[hero];
    const size_t count = pass.folds + pass.showdowns - pass.pairs;
    if (direct) {
        gpu::launch_packed<row_block_size, mask_lanes>(evaluate, count, pass.jobs.address,
                                                       masks.address, reach, values);
        stats.gpu_batches++;
        stats.gpu_direct_masks = true;
    } else {
        constexpr int threads = 256;
        const int blocks = (pass.width + threads - 1) / threads;
        auto rows = hands->address;
        auto cards = masks.address;

        // CUDA limits the grid's y dimension to 65,535 terminal rows.
        for (size_t i = 0; i < count; i += 65535) {
            auto jobs = pass.jobs.address + i * sizeof(BitsetJob);
            void* args[] = {&jobs, &rows, &cards, &reach, &values};
            const auto height = std::min<size_t>(65535, count - i);
            gpu::check(cuLaunchKernel(evaluate, blocks, height, 1, threads, 1, 1, 0, nullptr, args,
                                      nullptr));
            stats.gpu_batches++;
        }
    }

    stats.gpu_bitsets += count;
    stats.gpu_rank_groups = grouped_ranks;
    stats.gpu_folds += pass.folds;
    stats.gpu_showdowns += pass.showdowns;
    stats.gpu_pairs += pass.pairs;
}

}  // namespace river::plo

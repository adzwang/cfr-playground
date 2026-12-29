// Evaluate weighted folds and showdowns with direct opponent masks or PLO6 card masks.

__device__ unsigned lower_bits(int count) {
    if (count <= 0) return 0;
    if (count >= 32) return ~0u;
    return (1u << count) - 1;
}

// Four consecutive opponents have 16 possible compatible subsets. All
// hero hands in this block share the same weighted sums for each subset.
__device__ void subset_sums(unsigned* active, float* sums, const float* reach, int first,
                            int opponents) {
    float weight[4];
    #pragma unroll
    for (int i = 0; i < 4; i++)
        weight[i] = first + i < opponents ? reach[first + i] : 0;

    // Eight lanes cover one 32-hand mask. Share its activity across heroes.
    // A whole warp can skip building tables if all four masks are empty.
    const bool any = weight[0] != 0 || weight[1] != 0 || weight[2] != 0 || weight[3] != 0;
    const unsigned live = __ballot_sync(0xffffffffu, any);
    const int lane = threadIdx.x % 32;
    if (lane % 8 == 0)
        active[threadIdx.x / 8] = (live >> lane) & 0xffu;
    if (!live) return;

    #pragma unroll
    for (int mask = 0; mask < 16; mask++) {
        const float low = (mask & 1 ? weight[0] : 0) + (mask & 2 ? weight[1] : 0);
        const float high = (mask & 4 ? weight[2] : 0) + (mask & 8 ? weight[3] : 0);
        sums[mask] = low + high;
    }
}

template <bool GroupRanks>
__device__ void bitset_rows(const BitsetJob* jobs, const BitsetHand* hands,
                            const unsigned* masks, const float* reaches, float* values) {
    const auto& job = jobs[blockIdx.y];
    if (blockIdx.x * blockDim.x >= job.hands) return;

    // Even the inactive lanes of a partial block must help build the
    // table and participate in both barriers before reusing its storage.
    const int h = blockIdx.x * blockDim.x + threadIdx.x;
    const auto hand = hands[job.first_hand + (h < job.hands ? h : 0)];
    __shared__ unsigned active[16];
    __shared__ float sums[128 * 16];
    float mass = 0;
    float profit = 0;

    for (int tile = 0; tile < job.opponents; tile += 512) {
        if (threadIdx.x < 128)
            subset_sums(active, sums + threadIdx.x * 16, reaches + job.reach,
                        tile + threadIdx.x * 4, job.opponents);
        __syncthreads();

        if (h < job.hands) {
            for (int base = tile; base < min(job.opponents, tile + 512); base += 32) {
                if (!active[(base - tile) / 32]) continue;

                unsigned valid = ~0u;
                #pragma unroll
                for (int k = 0; k < 6; k++)
                    valid &= ~masks[job.masks + hand.cards[k] * job.words + base / 32];

                const float* table = sums + (base - tile) / 4 * 16;
                if (GroupRanks) {
                    if (job.fold_values >= 0) {
                        #pragma unroll
                        for (int i = 0; i < 8; i++)
                            mass += table[16 * i + ((valid >> (4 * i)) & 15u)];
                    }
                    if (job.showdown_values < 0) continue;

                    // All surviving hands have the same sign for this word.
                    if (base + 32 <= hand.weaker || base >= hand.weaker_or_tied) {
                        const float sign = base >= hand.weaker_or_tied ? -1.0f : 1.0f;
                        #pragma unroll
                        for (int i = 0; i < 8; i++)
                            profit += sign * table[16 * i + ((valid >> (4 * i)) & 15u)];
                        continue;
                    }
                    if (base >= hand.weaker && base + 32 <= hand.weaker_or_tied) continue;

                    const unsigned wins = valid & lower_bits(hand.weaker - base);
                    const unsigned losses = valid & ~lower_bits(hand.weaker_or_tied - base);
                    #pragma unroll
                    for (int i = 0; i < 8; i++)
                        profit += table[16 * i + ((wins >> (4 * i)) & 15u)] -
                                  table[16 * i + ((losses >> (4 * i)) & 15u)];
                    continue;
                }

                const unsigned wins = lower_bits(hand.weaker - base);
                const unsigned losses = ~lower_bits(hand.weaker_or_tied - base);

                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    const int shift = 4 * i;
                    const unsigned subset = (valid >> shift) & 15u;
                    const float weight = table[16 * i + subset];
                    mass += weight;
                    if (job.showdown_values < 0) continue;

                    // Only groups straddling a rank boundary need a
                    // second lookup. Tied hands contribute zero.
                    const int j = base + shift;
                    if (j + 4 <= hand.weaker)
                        profit += weight;
                    else if (j >= hand.weaker_or_tied)
                        profit -= weight;
                    else if (j < hand.weaker || j + 4 > hand.weaker_or_tied)
                        profit += table[16 * i + (subset & (wins >> shift))] -
                                  table[16 * i + (subset & (losses >> shift))];
                }
            }
        }
        __syncthreads();
    }

    if (h >= job.hands) return;
    if (job.showdown_values >= 0) values[job.showdown_values + h] = job.payoff * profit;
    if (job.fold_values >= 0) values[job.fold_values + h] = job.fold_payoff * mass;
}

extern "C" __global__ void evaluate_bitsets(const BitsetJob* jobs, const BitsetHand* hands,
                                            const unsigned* masks, const float* reaches,
                                            float* values) {
    bitset_rows<false>(jobs, hands, masks, reaches, values);
}

extern "C" __global__ void evaluate_rank_words(const BitsetJob* jobs, const BitsetHand* hands,
                                            const unsigned* masks, const float* reaches,
                                            float* values) {
    bitset_rows<true>(jobs, hands, masks, reaches, values);
}

// Each warp owns a terminal row. Load the opposing range once and have
// each hero lane sum just the live, compatible combinations.
extern "C" __global__ void evaluate_direct(unsigned count, const BitsetJob* jobs,
                                            const unsigned* masks, const float* reach,
                                            float* values) {
    const unsigned row = blockIdx.x * (row_block_size / mask_lanes) + threadIdx.x / mask_lanes;
    if (row >= count) return;

    const auto& job = jobs[row];
    const int lane = threadIdx.x % mask_lanes;
    __shared__ float weights[row_block_size];
    const float weight = lane < job.opponents ? reach[job.reach + lane] : 0.f;
    weights[threadIdx.x] = weight;
    const unsigned active = __ballot_sync(0xffffffffu, weight != 0.f);
    __syncwarp();
    if (lane >= job.hands) return;

    float total = 0, wins = 0, losses = 0;
    if (active) {
        const unsigned* hand = masks + job.masks + lane;
        const unsigned win = hand[job.hands];
        const unsigned loss = hand[2 * job.hands];

        for (unsigned live = active & hand[0]; live; live &= live - 1) {
            const int bit = __ffs(live) - 1;
            const float w = weights[threadIdx.x - lane + bit];
            total += w;
            if (win & (1u << bit)) wins += w;
            if (loss & (1u << bit)) losses += w;
        }
    }
    if (job.fold_values >= 0) values[job.fold_values + lane] = job.fold_payoff * total;
    if (job.showdown_values >= 0) values[job.showdown_values + lane] = job.payoff * (wins - losses);
}

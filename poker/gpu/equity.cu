// Rank all legal runouts once per hand and count heads-up showdowns by turn card.

namespace river {
namespace plo {
namespace equity {

// Each block builds a private hand's five rows of 455 scores in shared memory.
// Lanes beyond column 454 still help read the 1,176 public runouts.
extern "C" __global__ void equity_ranks(const HoleCards* hands, const BoardTriples* boards,
                                        const PairScores* table, int* ranks) {
    const auto& hand = hands[blockIdx.x];
    __shared__ int lookup[5 * triples];
    const int lane = threadIdx.x;
    if (lane < triples) {
        #pragma unroll
        for (int suit = 0; suit <= 4; ++suit)
            lookup[suit * triples + lane] = 0;

        for (int i = 0; i < hand.count; ++i) {
            const auto& pair = table[hand.pair[i]];
            lookup[lane] = max(lookup[lane], pair.ordinary[lane]);
            if (const int suit = hand.suit[i]) {
                auto& flush = lookup[suit * triples + lane];
                flush = max(flush, pair.flush[lane]);
            }
        }

        #pragma unroll
        for (int suit = 1; suit <= 4; ++suit) {
            auto& flush = lookup[suit * triples + lane];
            flush = max(flush, lookup[lane]);
        }
    }
    __syncthreads();

    for (int i = lane; i < runout_count; i += blockDim.x) {
        const auto& board = boards[hand.first_board + i];
        int best = 0;
        if (!(hand.mask & board.drawn)) {
            #pragma unroll
            for (int k = 0; k < 10; ++k)
                best = max(best, lookup[board.indices[k]]);
        }
        ranks[blockIdx.x * runout_count + i] = best;
    }
}

// One block per compatible deal. Pack the river count and half-pot score
// into one atomic add. Neither byte can exceed 80 for any Omaha variant.
extern "C" __global__ void equity_matches(const Match* jobs, const HoleCards* hands,
                                          const BoardTriples* boards, const int* ranks,
                                          Counts* output) {
    const auto job = jobs[blockIdx.x];
    const int lane = threadIdx.x;
    __shared__ unsigned totals[52];
    if (lane < 52) totals[lane] = 0;
    __syncthreads();

    for (int i = lane; i < runout_count; i += blockDim.x) {
        const int a = ranks[job.oop * runout_count + i];
        const int b = ranks[job.ip * runout_count + i];
        if (!a || !b) continue;

        const auto& board = boards[hands[job.oop].first_board + i];
        const unsigned score = 256 + (a >= b) + (a > b);
        atomicAdd(&totals[board.first], score);
        atomicAdd(&totals[board.second], score);
    }
    __syncthreads();

    if (lane < 52) {
        auto& score = output[blockIdx.x].turns[lane];
        score.rivers = totals[lane] >> 8;
        score.halves = totals[lane] & 255;
    }
}

}  // namespace equity
}  // namespace plo
}  // namespace river

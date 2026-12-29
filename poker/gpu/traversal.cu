// Propagate reaches down the betting tree and update values, regrets and averages on return.

__device__ float input_reach(ReachRow row, int hand, const float* reach, const unsigned* parents) {
    if (row.parent_map >= 0) hand = parents[row.parent_map + hand];
    return reach[row.first + hand];
}

__device__ float positive_total(const Decision& node, const float* weights, int hand) {
    const int width = node.hands[node.actor];
    float total = 0;
    for (int a = 0; a < node.actions; a++)
        total += fmaxf(0.f, weights[node.policy + a * width + hand]);
    return total;
}

__device__ float action_probability(float weight, float total, int actions) {
    return total > 0 ? fmaxf(0.f, weight) / total : 1.f / actions;
}

// Wide rows split one decision across blocks. Narrow rows pack eight
// independent decisions into a block, with a second pass for hands 17-32.
struct RowThreads {
    unsigned row;
    int first;
    int stride;
};

__device__ RowThreads wide_row() {
    return {blockIdx.y, int(blockIdx.x * blockDim.x + threadIdx.x), int(blockDim.x * gridDim.x)};
}

__device__ RowThreads packed_row() {
    const unsigned row =
        blockIdx.x * (row_block_size / decision_lanes) + threadIdx.x / decision_lanes;
    return {row, int(threadIdx.x % decision_lanes), decision_lanes};
}

// Both orientations store adjacent hero hands together. Each lane reads
// one signed win count and the group shares the opponent's reach weight.
extern "C" __global__ void evaluate_all_in(unsigned count, const AllInJob* jobs, int hero,
                                           const short* outcomes, const float* reach,
                                           float* values) {
    const auto threads = packed_row();
    if (threads.row >= count) return;

    const auto& job = jobs[threads.row];
    const int width = job.hands[hero];
    const int opponents = job.hands[1 - hero];
    const auto* weights = reach + job.reach[1 - hero];
    const auto* table = outcomes + job.outcomes + hero * width * opponents;
    for (int h = threads.first; h < width; h += threads.stride) {
        float sum = 0;
        for (int j = 0; j < opponents; j++)
            sum += table[j * width + h] * weights[j];
        values[job.values[hero] + h] = job.scale * sum;
    }
}

// Normalize positive regrets for training or cumulative strategy weights for screening.
__device__ void descend_row(RowThreads threads, const Decision* decisions, const float* weights,
                            float* reach, const unsigned* parents) {
    const Decision& node = decisions[threads.row];
    const int width = node.hands[node.actor];
    for (int h = threads.first; h < width; h += threads.stride) {
        const float input = input_reach(node.reach, h, reach, parents);
        const float total = positive_total(node, weights, h);

        for (int a = 0; a < node.actions; a++) {
            const int i = a * width + h;
            const float prob = action_probability(weights[node.policy + i], total, node.actions);
            reach[node.next_reach + i] = input * prob;
        }
    }
}

extern "C" __global__ void descend(const Decision* decisions, const float* weights, float* reach,
                                   const unsigned* parents) {
    descend_row(wide_row(), decisions, weights, reach, parents);
}

extern "C" __global__ void descend_packed(unsigned count, const Decision* decisions,
                                          const float* weights, float* reach,
                                          const unsigned* parents) {
    const auto threads = packed_row();
    if (threads.row < count) descend_row(threads, decisions, weights, reach, parents);
}

// Hero chooses the best action for each hand. Opponent frequencies are
// already included in the reach at each leaf, so those children simply add.
__device__ void respond_row(RowThreads threads, const Decision* decisions, int hero,
                            float* values) {
    const Decision& node = decisions[threads.row];
    const int width = node.hands[hero];
    for (int h = threads.first; h < width; h += threads.stride) {
        const float* children = values + node.children[hero] + h;
        float value = children[0];
        for (int a = 1; a < node.actions; a++) {
            const float child = children[a * width];
            value = node.actor == hero ? fmaxf(value, child) : value + child;
        }
        values[node.values[hero] + h] = value;
    }
}

extern "C" __global__ void respond(const Decision* decisions, int hero, float* values) {
    respond_row(wide_row(), decisions, hero, values);
}

extern "C" __global__ void respond_packed(unsigned count, const Decision* decisions, int hero,
                                          float* values) {
    const auto threads = packed_row();
    if (threads.row < count) respond_row(threads, decisions, hero, values);
}

__device__ void ascend_row(RowThreads threads, const Decision* decisions, int hero,
                           const float* reach, float* values, float* regrets, float* sums,
                           float positive, float negative, float weight, int clamp,
                           const unsigned* parents) {
    const Decision& node = decisions[threads.row];
    const int width = node.hands[hero];
    for (int h = threads.first; h < width; h += threads.stride) {
        // This thread owns every action for this hand. Its regrets still
        // match the descent, so we can reconstruct the same probabilities.
        const float total = node.actor == hero ? positive_total(node, regrets, h) : 0;
        float value = 0;
        for (int a = 0; a < node.actions; a++) {
            const int i = a * width + h;
            const float child = values[node.children[hero] + i];
            if (node.actor == hero) {
                const float prob =
                    action_probability(regrets[node.policy + i], total, node.actions);
                value += prob * child;
            } else {
                value += child;
            }
        }
        values[node.values[hero] + h] = value;
        if (node.actor != hero) continue;

        const float input = input_reach(node.reach, h, reach, parents);
        for (int a = 0; a < node.actions; a++) {
            const int i = a * width + h;
            const int index = node.policy + i;
            const float old = regrets[index];
            const float discounted = old * (old > 0 ? positive : negative);
            const float regret = discounted + values[node.children[hero] + i] - value;
            regrets[index] = clamp ? fmaxf(regret, 0.f) : regret;
            sums[index] += weight * input * action_probability(old, total, node.actions);
        }
    }
}

extern "C" __global__ void ascend(const Decision* decisions, int hero, const float* reach,
                                  float* values, float* regrets, float* sums, float positive,
                                  float negative, float weight, int clamp,
                                  const unsigned* parents) {
    ascend_row(wide_row(), decisions, hero, reach, values, regrets, sums, positive, negative,
               weight, clamp, parents);
}

extern "C" __global__ void ascend_packed(unsigned count, const Decision* decisions, int hero,
                                         const float* reach, float* values, float* regrets,
                                         float* sums, float positive, float negative, float weight,
                                         int clamp, const unsigned* parents) {
    const auto threads = packed_row();
    if (threads.row < count)
        ascend_row(threads, decisions, hero, reach, values, regrets, sums, positive, negative,
                   weight, clamp, parents);
}

__device__ void deal_row(RowThreads threads, const DealRow* deals, float* reach,
                         const unsigned* parents) {
    const DealRow row = deals[threads.row];
    for (int h = threads.first; h < row.hands; h += threads.stride)
        reach[row.destination + h] = input_reach(row.source, h, reach, parents);
}

extern "C" __global__ void deal(const DealRow* deals, float* reach, const unsigned* parents) {
    deal_row(wide_row(), deals, reach, parents);
}

extern "C" __global__ void deal_packed(unsigned count, const DealRow* deals, float* reach,
                                       const unsigned* parents) {
    const auto threads = packed_row();
    if (threads.row < count) deal_row(threads, deals, reach, parents);
}

extern "C" __global__ void average(const ChanceRow* rows, int count, const ChanceLink* links,
                                   float* values) {
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= count) return;
    const ChanceRow row = rows[id];
    float total = 0;
    for (int i = row.first; i < row.end; i++)
        total += values[links[i].value] * links[i].probability;
    values[row.value] = total;
}

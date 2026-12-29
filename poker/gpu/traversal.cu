// Propagate reaches down the betting tree and update values, regrets and averages on return.

__device__ float input_reach(ReachRow row, int hand, const float* reach, const unsigned* parents) {
    if (row.parent_map >= 0)
        hand = parents[row.parent_map + hand];
    return reach[row.first + hand];
}

__device__ float positive_total(const Decision& node, const float* regrets, int hand) {
    const int width = node.hands[node.actor];
    float total = 0;
    for (int a = 0; a < node.actions; a++)
        total += fmaxf(0.f, regrets[node.policy + a * width + hand]);
    return total;
}

__device__ float action_probability(float regret, float total, int actions) {
    return total > 0 ? fmaxf(0.f, regret) / total : 1.f / actions;
}

extern "C" __global__ void descend(const Decision* decisions, const float* regrets,
                                    float* reach, const unsigned* parents) {
    const Decision& node = decisions[blockIdx.y];
    const int width = node.hands[node.actor];
    for (int h = blockIdx.x * blockDim.x + threadIdx.x; h < width; h += blockDim.x * gridDim.x) {
        const float input = input_reach(node.reach, h, reach, parents);
        const float total = positive_total(node, regrets, h);

        for (int a = 0; a < node.actions; a++) {
            const int i = a * width + h;
            const float prob = action_probability(regrets[node.policy + i], total, node.actions);
            reach[node.next_reach + i] = input * prob;
        }
    }
}

extern "C" __global__ void ascend(const Decision* decisions, int hero, const float* reach,
                                   float* values, float* regrets, float* sums,
                                   float positive, float negative, float weight, int clamp,
                                   const unsigned* parents) {
    const Decision& node = decisions[blockIdx.y];
    const int width = node.hands[hero];
    for (int h = blockIdx.x * blockDim.x + threadIdx.x; h < width; h += blockDim.x * gridDim.x) {
        // This thread owns every action for this hand. Its regrets still
        // match the descent, so we can reconstruct the same probabilities.
        const float total = node.actor == hero ? positive_total(node, regrets, h) : 0;
        float value = 0;
        for (int a = 0; a < node.actions; a++) {
            const int i = a * width + h;
            const float child = values[node.children[hero] + i];
            if (node.actor == hero) {
                const float prob = action_probability(regrets[node.policy + i], total, node.actions);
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

extern "C" __global__ void deal(const DealRow* deals, float* reach, const unsigned* parents) {
    const DealRow row = deals[blockIdx.y];
    for (int h = blockIdx.x * blockDim.x + threadIdx.x; h < row.hands; h += blockDim.x * gridDim.x)
        reach[row.destination + h] = input_reach(row.source, h, reach, parents);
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

// NVRTC specializes the kernels for the two private range sizes and the
// number of legal rivers for a given deal. Every node uses turn hand indices.
// A child's row stores the policy and regrets of its incoming action.
struct Branch {
    int parent, first, count, actor;
};

struct Leaf {
    int node, matrix;
    float payoff;
};

extern "C" __global__ void descend(const Branch* branches, int count, const float* regrets,
                                   float* policy, float* oop, float* ip) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count * WIDTH) return;

    const int h = i % WIDTH;
    const auto branch = branches[i / WIDTH];
    const int parent = branch.parent * WIDTH + h;
    const int first = branch.first * WIDTH + h;

    float total = 0;
    if (branch.actor >= 0) {
        for (int a = 0; a < branch.count; a++)
            total += fmaxf(0.f, regrets[first + a * WIDTH]);
    }

    for (int a = 0; a < branch.count; a++) {
        const int child = first + a * WIDTH;
        float prob = 1;
        if (branch.actor >= 0) {
            prob = total > 0 ? fmaxf(0.f, regrets[child]) / total : 1.f / branch.count;
            policy[child] = prob;
        }

        // Chance is weighted once, on the way up.
        oop[child] = branch.actor == 0 ? oop[parent] * prob : oop[parent];
        ip[child] = branch.actor == 1 ? ip[parent] * prob : ip[parent];
    }
}

// Small-range experiment. Each board has a shared compatibility matrix for
// folds and a signed win/tie/loss matrix for showdowns. Blocked pairs are zero.
extern "C" __global__ void terminals(const Leaf* leaves, int count, int hero,
                                     const signed char* matrices, const float* opponent,
                                     float* values) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int heroes = hero == 0 ? OOP_HANDS : IP_HANDS;
    const int opponents = hero == 0 ? IP_HANDS : OOP_HANDS;
    if (i >= count * heroes) return;

    const auto leaf = leaves[i / heroes];
    const int h = i % heroes;
    const int offset = leaf.node * WIDTH;
    const auto* row = matrices + leaf.matrix * WIDTH * WIDTH + h;

    float value = 0;
    for (int j = 0; j < opponents; j++)
        value += opponent[offset + j] * row[j * WIDTH];

    values[offset + h] = value * (hero == 0 ? leaf.payoff : -leaf.payoff);
}

extern "C" __global__ void ascend(const Branch* branches, int count, int hero, const float* own,
                                  const float* policy, float* values, float* regrets, float* sums,
                                  float positive, float weight) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int heroes = hero == 0 ? OOP_HANDS : IP_HANDS;
    if (i >= count * heroes) return;

    const auto branch = branches[i / heroes];
    const int h = i % heroes;
    const int first = branch.first * WIDTH + h;
    const int parent = branch.parent * WIDTH + h;
    float value = 0;

    for (int a = 0; a < branch.count; a++) {
        const int child = first + a * WIDTH;
        if (branch.actor == hero)
            value += policy[child] * values[child];
        else if (branch.actor < 0)
            value += values[child] * (1.f / LEGAL_RIVERS);
        else
            value += values[child];
    }

    values[parent] = value;
    if (branch.actor != hero) return;

    for (int a = 0; a < branch.count; a++) {
        const int child = first + a * WIDTH;
        const float regret = regrets[child];
        const float discounted = regret * (regret > 0 ? positive : 0.5f);
        regrets[child] = discounted + values[child] - value;
        sums[child] += weight * own[parent] * policy[child];
    }
}

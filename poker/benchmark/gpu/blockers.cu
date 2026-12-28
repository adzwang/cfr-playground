// Each terminal has one row of reaches and one row of values. In each row
// all OOP hands come first, followed by all IP hands. All terminals on this
// board share a single set of ranks and masks.
template <int lanes>
__device__ void evaluate(int count, int oop, int ip, int showdown, const unsigned long long* masks,
                         const int* ranks, const float* reach, float* values) {
    const int thread = blockIdx.x * blockDim.x + threadIdx.x;
    const int index = thread / lanes;
    if (index >= count) return;

    const int lane = thread % lanes;
    const int hero = index % (oop + ip);
    const int offset = index - hero;
    const int begin = hero < oop ? oop : 0;
    const int end = hero < oop ? oop + ip : oop;
    const auto mask = masks[hero];
    const int rank = ranks[hero];

    float sum = 0;
    for (int j = begin + lane; j < end; j += lanes) {
        const int sign = showdown ? (rank > ranks[j]) - (rank < ranks[j]) : 1;
        if (!(mask & masks[j])) sum += sign * reach[offset + j];
    }

    // A warp owns a whole hand, so either all 32 lanes participate or
    // the entire warp returned at the bounds check.
    if (lanes == 32) {
        for (int step = 16; step > 0; step /= 2)
            sum += __shfl_down_sync(0xffffffff, sum, step);
    }
    if (lane == 0) values[index] = sum;
}

extern "C" __global__ void per_thread(int count, int oop, int ip, int showdown,
                                      const unsigned long long* masks, const int* ranks,
                                      const float* reach, float* values) {
    evaluate<1>(count, oop, ip, showdown, masks, ranks, reach, values);
}

extern "C" __global__ void per_warp(int count, int oop, int ip, int showdown,
                                    const unsigned long long* masks, const int* ranks,
                                    const float* reach, float* values) {
    evaluate<32>(count, oop, ip, showdown, masks, ranks, reach, values);
}

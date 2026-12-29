using namespace river::plo;

// Short lists need only a single thread. Longer ones use a warp and
// carry the previous 32 entries' total into the next chunk.
template <typename Column>
__device__ void scan_lists(const Job& job, const float* reaches, float* sums) {
    const auto* columns = static_cast<const Column*>(job.columns);
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const float* reach = reaches + job.reach;
    float* prefix = sums + job.prefix;

    for (int i = id; i < job.short_lists; i += stride) {
        const auto list = job.segments[i].short_list;
        float sum = 0;
        for (int k = 0; k < list.count; ++k) {
            const int j = list.first + k * list.stride;
            sum += reach[columns[j]];
            prefix[j] = sum;
        }
    }

    const int lane = id % 32;
    for (int i = job.short_lists + id / 32; i < job.lists; i += stride / 32) {
        const auto list = job.segments[i].long_list;
        float carry = 0;
        for (int base = list.begin; base < list.end; base += 32) {
            const int j = base + lane;
            float x = j < list.end ? reach[columns[j]] : 0;
            for (int delta = 1; delta < 32; delta *= 2) {
                const float previous = __shfl_up_sync(0xffffffff, x, delta);
                if (lane >= delta) x += previous;
            }
            x += carry;
            if (j < list.end) prefix[j] = x;
            carry = __shfl_sync(0xffffffff, x, 31);
        }
    }
}

extern "C" __global__ void scan(const Job* jobs, const float* reaches, float* sums) {
    const Job& job = jobs[blockIdx.y];
    if (job.compact)
        scan_lists<unsigned short>(job, reaches, sums);
    else
        scan_lists<int>(job, reaches, sums);
}

__device__ float mass(const float* sums, int index) {
    if (index == 0) return 0;
    return index < 0 ? -sums[-index - 1] : sums[index - 1];
}

template <typename Lookup>
__device__ void evaluate_hands(const Job& job, const float* sums, float* values) {
    const auto* queries = static_cast<const Lookup*>(job.queries);
    const float* prefix = sums + job.prefix;
    const int id = blockIdx.x * blockDim.x + threadIdx.x;

    for (int i = id; i < job.hands; i += gridDim.x * blockDim.x) {
        float showdown = 0;
        float fold = 0;
        const QueryRow row = job.rows[i];
        for (int j = 0; j < row.count; ++j) {
            const int k = row.first + j * row.stride;
            const Lookup q = queries[k];
            const float total = mass(prefix, q.total);
            fold += total;
            if (job.showdown) {
                // A tie contributes zero. Only strictly stronger hands beat us.
                const float losses = total - mass(prefix, q.weaker_or_tied);
                showdown += mass(prefix, q.weaker) - losses;
            }
        }
        if (job.fold_values >= 0)
            values[job.fold_values + i] = job.fold_payoff * fmaxf(0.0f, fold);
        values[job.values + i] = job.payoff * (job.showdown ? showdown : fmaxf(0.0f, fold));
    }
}

extern "C" __global__ void evaluate(const Job* jobs, const float* sums, float* values) {
    const Job& job = jobs[blockIdx.y];
    if (job.compact)
        evaluate_hands<CompactQuery>(job, sums, values);
    else
        evaluate_hands<Query>(job, sums, values);
}

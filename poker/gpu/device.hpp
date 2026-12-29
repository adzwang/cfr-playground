// Own CUDA contexts and typed device allocations for solver and benchmark runs.

#pragma once

#include <cuda.h>

#include <stdexcept>
#include <string>
#include <vector>

namespace gpu {

inline void check(CUresult result) {
    if (result == CUDA_SUCCESS) return;

    const char* error = nullptr;
    cuGetErrorString(result, &error);
    throw std::runtime_error(error ? error : "CUDA driver error");
}

class Context {
    CUcontext context{};

public:
    Context() {
        check(cuInit(0));
#if CUDA_VERSION >= 13000
        check(cuCtxCreate(&context, nullptr, 0, 0));
#else
        check(cuCtxCreate(&context, 0, 0));
#endif
    }

    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;
    ~Context() { cuCtxDestroy(context); }
};

template <typename T>
struct Buffer {
    CUdeviceptr address;
    size_t bytes;

    explicit Buffer(size_t count) : bytes(count * sizeof(T)) { check(cuMemAlloc(&address, bytes)); }

    explicit Buffer(const std::vector<T>& data) : Buffer(data.size()) {
        check(cuMemcpyHtoD(address, data.data(), bytes));
    }

    void clear() { check(cuMemsetD8(address, 0, bytes)); }

    std::vector<T> download() const {
        std::vector<T> data(bytes / sizeof(T));
        check(cuMemcpyDtoH(data.data(), address, bytes));
        return data;
    }

    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { cuMemFree(address); }
};

template <typename... Args>
void launch(CUfunction kernel, int items, Args... args) {
    constexpr int block = 128;
    void* params[] = {&args...};
    check(cuLaunchKernel(kernel, (items + block - 1) / block, 1, 1, block, 1, 1, 0, nullptr, params,
                         nullptr));
}

// A one-dimensional grid can address a large number of independent rows.
// Round up in rows so the total number of threads need not fit in an int.
template <unsigned Block, unsigned Lanes, typename... Args>
void launch_packed(CUfunction kernel, unsigned count, Args... args) {
    static_assert(Block % Lanes == 0);
    if (!count) return;

    constexpr unsigned rows = Block / Lanes;
    const unsigned blocks = 1 + (count - 1) / rows;
    void* params[] = {&count, &args...};
    check(cuLaunchKernel(kernel, blocks, 1, 1, Block, 1, 1, 0, nullptr, params, nullptr));
}

}  // namespace gpu

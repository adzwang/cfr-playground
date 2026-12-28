#pragma once

#include <cuda.h>
#include <nvrtc.h>

#include <fstream>
#include <iterator>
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

inline void check(nvrtcResult result) {
    if (result != NVRTC_SUCCESS) throw std::runtime_error(nvrtcGetErrorString(result));
}

class Context {
    CUcontext context{};

public:
    Context() {
        check(cuInit(0));
        check(cuCtxCreate(&context, 0, 0));
    }

    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;
    ~Context() { cuCtxDestroy(context); }
};

// Use the installed NVIDIA runtime compiler. CPU-only Bazel builds never
// include this header and the benchmark does not need nvcc.
class Module {
    CUmodule module{};

    struct Program {
        nvrtcProgram handle{};
        ~Program() { nvrtcDestroyProgram(&handle); }
    };

public:
    Module(const char* source, const std::string& constants) {
        std::ifstream file(source);
        if (!file) throw std::runtime_error("Cannot open CUDA source");

        std::string code = constants;
        code.append(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());

        int major, minor;
        check(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, 0));
        check(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, 0));
        const auto arch = "--gpu-architecture=compute_" + std::to_string(10 * major + minor);

        Program program;
        check(nvrtcCreateProgram(&program.handle, code.c_str(), source, 0, nullptr, nullptr));
        const char* options[] = {arch.c_str(), "--fmad=false"};
        const auto status = nvrtcCompileProgram(program.handle, 2, options);

        size_t bytes;
        if (status != NVRTC_SUCCESS) {
            check(nvrtcGetProgramLogSize(program.handle, &bytes));
            std::string log(bytes, '\0');
            check(nvrtcGetProgramLog(program.handle, log.data()));
            throw std::runtime_error(log);
        }

        check(nvrtcGetPTXSize(program.handle, &bytes));
        std::vector<char> ptx(bytes);
        check(nvrtcGetPTX(program.handle, ptx.data()));
        check(cuModuleLoadData(&module, ptx.data()));
    }

    CUfunction kernel(const char* name) const {
        CUfunction function;
        check(cuModuleGetFunction(&function, module, name));
        return function;
    }

    Module(const Module&) = delete;
    Module& operator=(const Module&) = delete;
    ~Module() { cuModuleUnload(module); }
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

}  // namespace gpu

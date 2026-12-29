// Compile CUDA source to portable PTX for Bazel and standalone profiling tools.

#pragma once

#include <nvrtc.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

namespace gpu {

inline void check(nvrtcResult result) {
    if (result != NVRTC_SUCCESS) throw std::runtime_error(nvrtcGetErrorString(result));
}

// The build host does not need a GPU. The driver generates native
// instructions for the actual device when loading this PTX.
inline int portable_target() {
    int count = 0;
    check(nvrtcGetNumSupportedArchs(&count));
    if (!count) throw std::runtime_error("NVRTC reported no supported architectures");

    std::vector<int> targets(count);
    check(nvrtcGetSupportedArchs(targets.data()));
    return *std::min_element(targets.begin(), targets.end());
}

inline std::vector<char> compile_ptx(const std::string& code, int capability) {
    struct Program {
        nvrtcProgram handle{};
        ~Program() { nvrtcDestroyProgram(&handle); }
    };

    const auto arch = "--gpu-architecture=compute_" + std::to_string(capability);
    Program program;
    check(nvrtcCreateProgram(&program.handle, code.c_str(), "solver.cu", 0, nullptr, nullptr));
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
    return ptx;
}

}  // namespace gpu

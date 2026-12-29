// Compile and load specialised kernels for the standalone CUDA benchmarks.

#pragma once

#include "../../gpu/compiler.hpp"
#include "../../gpu/device.hpp"

#include <fstream>
#include <iterator>

namespace gpu {

class Module {
    CUmodule module{};

public:
    static std::string read(const char* source, const std::string& constants) {
        std::ifstream file(source);
        if (!file) throw std::runtime_error("Cannot open CUDA source");

        std::string code = constants;
        code.append(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());

        return code;
    }

    Module(const char* source, const std::string& constants) : Module(read(source, constants)) {}

    static int device_target() {
        int major, minor;
        check(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, 0));
        check(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, 0));
        return 10 * major + minor;
    }

    explicit Module(const std::string& code, int capability = device_target()) {
        const auto ptx = compile_ptx(code, capability);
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

}  // namespace gpu

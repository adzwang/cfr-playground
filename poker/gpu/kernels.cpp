// Load the embedded solver PTX once per worker and preserve the caller's CUDA context.

#include "kernels.hpp"

#include "device.hpp"

namespace river::plo {
namespace {

constexpr char ptx[] =
#include "poker/gpu/terminals.inc"
    ;

// A private context owns the module. Destroying the context at thread exit
// releases the module too. No game buffers or policies survive a solve.
struct Session {
    gpu::Context owner;
    CUcontext context;
    CUmodule module;

    Session() {
        // Context creation pushes the new context onto this thread's stack.
        gpu::check(cuModuleLoadData(&module, ptx));
        gpu::check(cuCtxPopCurrent(&context));
    }
};

}  // namespace

SolverKernels::SolverKernels() {
    thread_local Session session;
    gpu::check(cuCtxPushCurrent(session.context));
    module = session.module;
}

SolverKernels::~SolverKernels() {
    CUcontext current;
    cuCtxPopCurrent(&current);
}

CUfunction SolverKernels::kernel(const char* name) const {
    CUfunction function;
    gpu::check(cuModuleGetFunction(&function, module, name));
    return function;
}

}  // namespace river::plo

// Bind the calling thread's cached solver kernels for the lifetime of one GPU solve.

#pragma once

#include <cuda.h>

namespace river::plo {

// Declare this before the device buffers so they are freed while the
// solver context is still current. Construct and destroy on one thread.
class SolverKernels {
    CUmodule module;

public:
    SolverKernels();
    SolverKernels(const SolverKernels&) = delete;
    SolverKernels& operator=(const SolverKernels&) = delete;
    ~SolverKernels();

    CUfunction kernel(const char* name) const;
};

}  // namespace river::plo

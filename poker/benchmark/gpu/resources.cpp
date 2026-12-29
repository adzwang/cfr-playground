// Query static resource limits for the same NVRTC kernels and block size used by the solver.

#include "device.hpp"

#include <cupti_profiler_target.h>

#include <iostream>
#include <string_view>

namespace {

void counter_access() {
    CUpti_Profiler_Initialize_Params init{CUpti_Profiler_Initialize_Params_STRUCT_SIZE};
    auto status = cuptiProfilerInitialize(&init);
    if (status == CUPTI_SUCCESS) {
        CUpti_Profiler_GetCounterAvailability_Params request{
            CUpti_Profiler_GetCounterAvailability_Params_STRUCT_SIZE};
        gpu::check(cuCtxGetCurrent(&request.ctx));
        status = cuptiProfilerGetCounterAvailability(&request);
        if (status == CUPTI_SUCCESS) {
            std::vector<uint8_t> image(request.counterAvailabilityImageSize);
            request.pCounterAvailabilityImage = image.data();
            status = cuptiProfilerGetCounterAvailability(&request);
        }
        CUpti_Profiler_DeInitialize_Params done{CUpti_Profiler_DeInitialize_Params_STRUCT_SIZE};
        cuptiProfilerDeInitialize(&done);
    }

    const char* message = nullptr;
    cuptiGetResultString(status, &message);
    std::cout << "counter_access=" << (message ? message : "unknown") << '\n';
}

}  // namespace

int main(int argc, char** argv) try {
    if (argc != 2) return 1;
    gpu::Context context;
    counter_access();
    const gpu::Module module(gpu::Module::read(argv[1], ""), gpu::portable_target());
    int threads, sms;
    gpu::check(
        cuDeviceGetAttribute(&threads, CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR, 0));
    gpu::check(cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, 0));
    std::cout << "SMs=" << sms << " threads_per_SM=" << threads << '\n';

    for (const char* name :
         {"descend", "deal", "mark_live_rows", "scan", "evaluate", "evaluate_bitsets",
          "evaluate_rank_words", "evaluate_direct", "evaluate_all_in", "average", "ascend",
          "respond", "descend_packed", "deal_packed", "ascend_packed", "respond_packed"}) {
        const int block = std::string_view(name) == "evaluate_bitsets" ||
                                  std::string_view(name) == "evaluate_rank_words"
                              ? 256
                              : 128;
        const auto kernel = module.kernel(name);
        int blocks, registers, local;
        gpu::check(cuOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, block, 0));
        gpu::check(cuFuncGetAttribute(&registers, CU_FUNC_ATTRIBUTE_NUM_REGS, kernel));
        gpu::check(cuFuncGetAttribute(&local, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, kernel));
        std::cout << name << " registers=" << registers << " local_bytes=" << local
                  << " blocks_per_SM=" << blocks
                  << " occupancy_ceiling_pct=" << 100.0 * blocks * block / threads << '\n';
    }
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}

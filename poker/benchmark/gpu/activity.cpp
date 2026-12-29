// Record the solver's CUDA launches, GPU kernel times and transfers through CUPTI's activity API.

#include <cupti_activity.h>

#include <cinttypes>
#include <cstdio>
#include <cstdlib>

namespace {

FILE* output = nullptr;

#define check(expr) checked(expr, #expr)
void checked(CUptiResult status, const char* expr) {
    if (status == CUPTI_SUCCESS) return;
    const char* message = nullptr;
    cuptiGetResultString(status, &message);
    std::fprintf(stderr, "CUPTI %s error %d %s\n", expr, int(status), message ? message : "");
    std::_Exit(1);
}

void CUPTIAPI request(uint8_t** data, size_t* bytes, size_t* limit) {
    *bytes = 4 * 1024 * 1024;
    *data = static_cast<uint8_t*>(std::malloc(*bytes));
    if (!*data) std::_Exit(1);
    *limit = 0;
}

void record(const char* type, const char* name, uint32_t id, uint64_t start, uint64_t end,
            uint64_t bytes = 0, int x = 0, int y = 0, int threads = 0, int registers = 0,
            int local = 0) {
    std::fprintf(output, "%s,%s,%u,%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%d,%d,%d,%d,%d\n", type,
                 name, id, start, end, bytes, x, y, threads, registers, local);
}

void CUPTIAPI complete(CUcontext context, uint32_t stream, uint8_t* data, size_t, size_t valid) {
    CUpti_Activity* entry = nullptr;
    while (valid) {
        const auto result = cuptiActivityGetNextRecord(data, valid, &entry);
        if (result == CUPTI_ERROR_MAX_LIMIT_REACHED) break;
        check(result);
        if (entry->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) {
            const auto& k = *reinterpret_cast<CUpti_ActivityKernel9*>(entry);
            record("kernel", k.name, k.correlationId, k.start, k.end, 0, k.gridX, k.gridY,
                   k.blockX * k.blockY * k.blockZ, k.registersPerThread, k.localMemoryPerThread);
        } else if (entry->kind == CUPTI_ACTIVITY_KIND_MEMCPY) {
            const auto& copy = *reinterpret_cast<CUpti_ActivityMemcpy6*>(entry);
            const char* direction = copy.copyKind == CUPTI_ACTIVITY_MEMCPY_KIND_HTOD   ? "upload"
                                    : copy.copyKind == CUPTI_ACTIVITY_MEMCPY_KIND_DTOH ? "download"
                                                                                       : "other";
            record("copy", direction, copy.correlationId, copy.start, copy.end, copy.bytes);
        } else if (entry->kind == CUPTI_ACTIVITY_KIND_DRIVER) {
            const auto& call = *reinterpret_cast<CUpti_ActivityAPI*>(entry);
            const char* name = nullptr;
            if (cuptiGetCallbackName(CUPTI_CB_DOMAIN_DRIVER_API, call.cbid, &name) != CUPTI_SUCCESS)
                name = "unknown";
            record("driver", name, call.correlationId, call.start, call.end);
        }
    }
    size_t dropped = 0;
    check(cuptiActivityGetNumDroppedRecords(context, stream, &dropped));
    if (dropped) {
        std::fprintf(stderr, "CUPTI dropped %zu records\n", dropped);
        std::_Exit(1);
    }
    std::free(data);
}

void finish() {
    check(cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED));
    if (std::fflush(output) || std::ferror(output)) std::_Exit(1);
}

}  // namespace

extern "C" int InitializeInjection() {
    const char* path = std::getenv("POKER_ACTIVITY_TRACE");
    if (!path || !(output = std::fopen(path, "w"))) return 0;
    std::fputs("kind,name,id,start_ns,end_ns,bytes,grid_x,grid_y,threads,registers,local_bytes\n",
               output);
    check(cuptiActivityRegisterCallbacks(request, complete));
    check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
    check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMCPY));
    check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_DRIVER));
    std::atexit(finish);
    return 1;
}

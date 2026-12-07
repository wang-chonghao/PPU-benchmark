// Native PPU runtime variant of probe_common.cuh; identical timing/capture protocol.
#pragma once
#include <hggc_runtime.h>
#include <hggc_profiler_api.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(call) do { hggcError_t e = (call); if (e != hggcSuccess) { \
    std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #call, hggcGetErrorString(e)); \
    std::exit(1); } } while (0)

struct Buffers {
    float *a, *b;
    explicit Buffers(size_t bytes) {
        CHECK(hggcMalloc(&a, bytes));
        CHECK(hggcMalloc(&b, bytes));
    }
    ~Buffers() { hggcFree(b); hggcFree(a); }
};

template<class Launch>
float elapsed(Launch launch, int repetitions) {
    hggcEvent_t first, last;
    CHECK(hggcEventCreate(&first));
    CHECK(hggcEventCreate(&last));
    CHECK(hggcEventRecord(first));
    for (int i = 0; i < repetitions; ++i) launch();
    CHECK(hggcEventRecord(last));
    CHECK(hggcEventSynchronize(last));
    CHECK(hggcGetLastError());
    float ms;
    CHECK(hggcEventElapsedTime(&ms, first, last));
    CHECK(hggcEventDestroy(first));
    CHECK(hggcEventDestroy(last));
    if (!(ms > 0)) { std::fprintf(stderr, "invalid event time\n"); std::exit(1); }
    return ms * 1000.0f / repetitions;
}

template<class Launch>
void capture_one(Launch launch) {
    launch();
    CHECK(hggcDeviceSynchronize());
    CHECK(hggcProfilerStart());
    launch();
    CHECK(hggcDeviceSynchronize());
    CHECK(hggcProfilerStop());
}

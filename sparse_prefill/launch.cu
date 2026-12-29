// Minimal C ABI. Pointers and the current stream belong to the calling PyTorch process.
#include <cstdint>
#include <hggc_runtime.h>
#ifdef BUILD_CARRY
#define SPARSE_KERNEL carry
static constexpr int max_tsm = 120 * 1024;
#else
#define SPARSE_KERNEL onebank
static constexpr int max_tsm = 160 * 1024;
#endif

#if defined(__HGGC_ARCH__)
#ifdef BUILD_CARRY
#include "carry.cu"
#else
#include "onebank.cu"
#endif
#else
// The SDK registers the addresses of two empty CuTe constexpr objects.
// Neither carries data. The device pass uses the original CuTe definitions.
namespace cute {
static constexpr struct UnderscoreToken {} _{};
static constexpr struct ProductToken {} product{};
}
// Only the launch stub is needed by the host pass. Generate the ABI declaration
// verbatim from the same upstream header, without parsing device-only intrinsics.
namespace flashmla::sparse_prefill::wipc {
#include "params_host.inc"
constexpr int H = 128;
__global__ void SPARSE_KERNEL(__grid_constant__ const WipcParams params) {}
}
#endif
using namespace flashmla::sparse_prefill::wipc;
static constexpr int threads_per_block = 256;
static bool valid_tsm(int bytes) {
#ifdef BUILD_CARRY
    return bytes == max_tsm;
#else
    return bytes == 88 * 1024 || bytes == max_tsm;
#endif
}
static_assert(sizeof(WipcParams)==176);

extern "C" const char* sparse_error(int code) {
    return hggcGetErrorString(static_cast<hggcError_t>(code));
}

extern "C" int sparse_configure(int tsm, int* blocks) {
    if (!valid_tsm(tsm)) return int(hggcErrorInvalidValue);
    auto status = hggcFuncSetAttribute(SPARSE_KERNEL, hggcFuncAttributeMaxDynamicSharedMemorySize,
                                      max_tsm);
    if (status != hggcSuccess) return int(status);
    return int(hggcOccupancyMaxActiveBlocksPerMultiprocessor(
        blocks, SPARSE_KERNEL, threads_per_block, tsm));
}

extern "C" int sparse_launch(int tsm, int rows, float scale, const void* q, const void* kv,
                            const int32_t* indices, const float* sink, uint8_t* out,
                            float* row_max, float* lse, void* stream) {
    if (!valid_tsm(tsm)) return int(hggcErrorInvalidValue);
    WipcParams p{};
    p.s_q = rows;
    p.s_kv = 8192;
    p.h_q = H;
    p.topk = 128;
    p.scale_softmax_log2 = scale * 1.4426950408889634f;
    p.q_ptr = q;
    p.k_ptr = kv;
    p.indices_ptr = indices;
    p.attn_sink_ptr = sink;
    p.out_ptr = out;
    p.max_logits = row_max;
    p.lse = lse;
    p.stride_q_s_q = H * 512;
    p.stride_q_h_q = 512;
    p.stride_kv_bytes = 512 * 2;
    p.stride_kv_u32 = p.stride_kv_bytes;
    p.stride_indices_s_q = 128;
    SPARSE_KERNEL<<<rows * (H / 64), threads_per_block, tsm,
              reinterpret_cast<hggcStream_t>(stream)>>>(p);
    return int(hggcGetLastError());
}

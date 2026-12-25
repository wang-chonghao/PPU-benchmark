// One dependent walk through shuffled, disjoint regions. Only the target reads
// are global loads in each loop. No index buffer, timestamps or scratch reads.
#include "gemm_calibration/native_common.cuh"
#include <algorithm>
#include <cstdint>
#include <numeric>
#include <random>
#include <string>

using U = unsigned;
constexpr U Words = 1024;  // 4 KiB per independent group, not a page-size assumption

#define READER(name, policy) \
__device__ __forceinline__ U name(const U* p) { \
    U v; asm volatile("ld.global." policy ".u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); \
    return v; \
}
READER(ca, "ca")
READER(cr, "cr")
READER(bl, "bl")
READER(ba, "ba")
READER(p128, "bl.L2::128B")
READER(p256, "bl.L2::256B")

__host__ __device__ inline U position(U lane, U stride, U unique) {
    // 99 permutes a contiguous warp. Other strides are in words.
    return stride == 99 ? (lane * 13) % 32 : (lane % unique) * stride;
}
__host__ __device__ inline U slot(U group) {
    // Rotate aligned offsets to avoid testing only one low address pattern.
    return group * Words + ((group * 5u + (group >> 3)) & 3u) * 128u;
}

// First word encodes its relative offset; the last load supplies the next group.
// For prefetch tests only the first read carries the hint. The second is plain bl.
#define KERNEL(tag, first, second, pair) \
extern "C" __global__ void cp_##tag(const U* data, U* out, U count, U start, \
                                    U delta, U lanes, U stride, U unique) { \
    U lane = threadIdx.x; \
    if (lane >= lanes) return; \
    U pos = start + position(lane, stride, unique); \
    U g = 0, sum = lane + 1; \
    _Pragma("unroll 1") \
    for (U i=0; i<count; ++i) { \
        const U* base = data + slot(g); \
        U x = first(base + pos); \
        U y = pair ? second(base + (x & 511u) + delta) : x; \
        sum = (sum * 33u + x) ^ y; \
        g = (y >> 9) & (count - 1); \
    } \
    out[lane] = sum ^ g; \
}
#define BOTH(tag, second) \
    KERNEL(tag##_one, tag, second, false) \
    KERNEL(tag##_pair, tag, second, true)
BOTH(ca, ca)
BOTH(cr, cr)
BOTH(bl, bl)
BOTH(ba, ba)
BOTH(p128, bl)
BOTH(p256, bl)

__global__ void churn(U* buf, U n, U seed) {
    for (U i=blockIdx.x*blockDim.x+threadIdx.x; i<n; i+=gridDim.x*blockDim.x)
        buf[i] = (i ^ seed) * 2654435761u;
}

int main(int argc, char** argv) {
    if (argc != 11) {
        std::fprintf(stderr,"kernel groups start_B delta_B lanes stride_words unique seed samples profile\n");
        return 2;
    }
    std::string kernel = argv[1];
    auto number = [&](int i) -> U {
        char* end;
        auto value = std::strtoul(argv[i], &end, 10);
        if (!*argv[i] || *end || value > 0xfffffffful) std::exit(2);
        return U(value);
    };
    U count=number(2), start=number(3), delta=number(4), lanes=number(5);
    U stride=number(6), unique=number(7), seed=number(8), samples=number(9), profile=number(10);
    if (count<256 || count>65536 || (count & (count-1)) || start%4 || delta%4 ||
        start>256 || delta>512 || !lanes || lanes>32 || unique<1 || unique>lanes ||
        (stride>16 && stride!=99) || !samples || samples>101 || profile>1) return 2;
    start/=4; delta/=4;
    bool pair = kernel.find("_pair") != std::string::npos;
    if (!pair && delta) return 2;
    std::mt19937 rng(seed);
    std::vector<U> order(count), host(size_t(count)*Words);
    std::iota(order.begin(), order.end(), 0u);
    std::shuffle(order.begin()+1, order.end(), rng);
    U expected[32]={}, result[32]={};
    for (U t=0;t<lanes;++t) expected[t]=t+1;
    for (U i=0;i<count;++i) {
        U g=order[i], next=order[(i+1)%count];
        U* base=host.data()+slot(g);
        for (U j=0;j<512;++j)
            base[j] = (rng() & ~((count<<9)-1u)) | (next<<9) | j;
        for (U t=0;t<lanes;++t) {
            U pos=start+position(t,stride,unique);
            if (pos+delta>=512) return 2;
            expected[t]=(expected[t]*33u+base[pos]) ^ base[pos+delta];
        }
    }

    U *raw, *out, *scratch;
    constexpr U scratch_words=64u<<20;
    CHECK(hggcMalloc(&raw,host.size()*4+511));
    auto data=reinterpret_cast<U*>((reinterpret_cast<uintptr_t>(raw)+511u)&~uintptr_t(511));
    CHECK(hggcMalloc(&out,32*4));
    CHECK(hggcMalloc(&scratch,scratch_words*4));
    CHECK(hggcMemcpy(data,host.data(),host.size()*4,hggcMemcpyHostToDevice));
    auto launch=[&]() {
#define RUN(tag) if (kernel=="cp_" #tag) { cp_##tag<<<1,32>>>(data,out,count,start,delta,lanes,stride,unique); return; }
#define DISPATCH(tag) RUN(tag##_one) RUN(tag##_pair)
        DISPATCH(ca) DISPATCH(cr) DISPATCH(bl) DISPATCH(ba) DISPATCH(p128) DISPATCH(p256)
        std::exit(2);
    };
    auto verify=[&]() {
        CHECK(hggcMemcpy(result,out,32*4,hggcMemcpyDeviceToHost));
        for (U t=0;t<lanes;++t) if (result[t]!=expected[t]) {
            std::fprintf(stderr,"mismatch lane %u expected %u got %u\n",t,expected[t],result[t]);
            std::exit(3);
        }
    };
    auto prepare=[&](U i) {
        CHECK(hggcMemset(out,0,128));
        churn<<<512,256>>>(scratch,scratch_words,seed+i);
        CHECK(hggcDeviceSynchronize());
    };
    launch(); verify(); // unprofiled warm-up
    if (profile) {
        prepare(0);
        CHECK(hggcProfilerStart());
        launch();
        CHECK(hggcDeviceSynchronize());
        CHECK(hggcProfilerStop());
        verify();
        std::puts("PROFILE_OK");
    } else {
        for (U i=0;i<samples;++i) {
            prepare(i);
            float us=elapsed(launch,1);
            verify();
            std::printf("SAMPLE %u %.9g\n",i,us);
        }
    }
    CHECK(hggcFree(raw)); CHECK(hggcFree(out)); CHECK(hggcFree(scratch));
}

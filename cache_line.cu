// The runtime lane count prevents scalarizing the loads. The impossible
// address guards force both final load results to be used before clock64().
#include "gemm_calibration/native_common.cuh"
#include "cache_line_walk.h"

using Tick = unsigned long long;
#define WALK(tag, policy) \
extern "C" __global__ void line_##tag(const Word* data, Tick* result, Word addr, \
                                      Word prefix, Word probe, Word lanes) { \
    if (threadIdx.x >= lanes) return; addr += threadIdx.x; \
    _Pragma("unroll 1") \
    for (Word i=0; i<prefix; ++i) { \
        asm volatile("ld.global." policy ".u32 %0, [%1];" : "=r"(addr) : "l"(data+addr) : "memory"); \
    } \
    if (addr==0xffffffffu) return; \
    Tick begin=clock64(); \
    _Pragma("unroll 1") \
    for (Word i=0; i<probe; ++i) { \
        asm volatile("ld.global." policy ".u32 %0, [%1];" : "=r"(addr) : "l"(data+addr) : "memory"); \
    } \
    if (addr==0xffffffffu) return; \
    Tick end=clock64(); \
    result[0]=addr; result[1]=end-begin; \
}
WALK(ca, "ca")
WALK(cr, "cr")
WALK(bl, "bl")

__global__ void clear_cache(Word* data, Word n, Word seed) {
    for (Word i=blockIdx.x*blockDim.x+threadIdx.x; i<n; i+=gridDim.x*blockDim.x)
        data[i]=i^seed;
}

int main(int argc, char** argv) {
    if (argc!=13) {
        std::fprintf(stderr,"line policy pattern count stride start seed rounds pressure refresh target samples profile\n");
        return 2;
    }
    auto arg=[&](int i) {
        char* end=nullptr;
        auto n=std::strtoul(argv[i], &end, 10);
        if (!*argv[i] || *end || n>0xfffffffful) std::exit(2);
        return Word(n);
    };
    const std::string policy=argv[1];
    const Word samples=arg(11), profile=arg(12);
    if (!samples || samples>101 || profile>1) return 2;
    auto walk=make_walk(argv[2],arg(3),arg(4),arg(5),arg(6),arg(7),arg(8),arg(9),arg(10));
    std::printf("PLAN %u %u %u %u %zu\n",walk.first,walk.prefix,walk.probe,walk.last,walk.data.size()*4);
    Word *raw, *scratch;
    Tick *out, host[2]={};
    constexpr Word scratch_words=64u<<20;
    CHECK(hggcMalloc(&raw,walk.data.size()*4+1023));
    auto data=reinterpret_cast<Word*>((reinterpret_cast<uintptr_t>(raw)+1023)&~uintptr_t(1023));
    CHECK(hggcMalloc(&scratch,scratch_words*4));
    CHECK(hggcMalloc(&out,sizeof(host)));
    CHECK(hggcMemcpy(data,walk.data.data(),walk.data.size()*4,hggcMemcpyHostToDevice));
    auto launch=[&]() {
#define LAUNCH(tag) if (policy==#tag) {line_##tag<<<1,32>>>(data,out,walk.first,walk.prefix,walk.probe,1);return;}
        LAUNCH(ca)
        LAUNCH(cr)
        LAUNCH(bl)
        std::exit(2);
    };
    auto verify=[&]() {
        CHECK(hggcMemcpy(host,out,sizeof(host),hggcMemcpyDeviceToHost));
        if (host[0]!=walk.last || (walk.probe && (!host[1] || host[1]>=(1ull<<60)))) {
            std::fprintf(stderr,"bad chain/timer %llu (expected %u) %llu\n",host[0],walk.last,host[1]);
            std::exit(3);
        }
    };
    auto prepare=[&](Word i) {
        CHECK(hggcMemset(out,0xff,sizeof(host)));
        clear_cache<<<512,256>>>(scratch,scratch_words,arg(6)+i);
        CHECK(hggcDeviceSynchronize());
    };
    launch(); verify();
    if (profile) {
        prepare(0);
        CHECK(hggcProfilerStart());
        launch();
        CHECK(hggcDeviceSynchronize());
        CHECK(hggcProfilerStop());
        verify();
        std::puts("PROFILE_OK");
    } else {
        for (Word i=0;i<samples;++i) {
            prepare(i);
            float us=elapsed(launch,1);
            verify();
            std::printf("SAMPLE %u %.9g %llu\n",i,us,host[1]);
        }
    }
    CHECK(hggcFree(out)); CHECK(hggcFree(scratch)); CHECK(hggcFree(raw));
}

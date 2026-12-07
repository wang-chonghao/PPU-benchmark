// Explicit two-register-slot GEMM. Mapping follows the audited TileLang
// 256x256x64 / 512-thread kernel; prefetch is explicit inside each K64 tile.
#include "native_common.cuh"
#include <tl_templates/ppu/instruction/mma.h>
#include <tl_templates/ppu/copy.h>
#include <tl_templates/ppu/ldsm.h>
#include <algorithm>
#include <cstdint>
#include <unordered_set>
#ifndef ALIGNED_BF16
#define ALIGNED_BF16 0
#endif
#if ALIGNED_BF16
using Input = bfloat16_t;
constexpr auto InputType = tl::DataType::kBFloat16;
#else
using Input = half_t;
constexpr auto InputType = tl::DataType::kFloat16;
#endif

__device__ __forceinline__ void fetch(Input* a, Input* b, const Input* A,
                                    const Input* B, int tile, int M, int N, int K) {
    const int t = __builtin_ppu_to_uniform_b32((int)threadIdx.x);
    const int slot = tile & 1;
    tl::aiu_load(a + slot*16384 + (t>>5)*1024,
        A, K*2, M, 128, 16, K*2, tile*128,
        (int)blockIdx.y*256 + (t>>5)*16, 0, tl::AiuPrefetch::kLLC128B);
    tl::aiu_load(b + slot*16384 + ((t&127)>>5)*4096 + (t>>7)*1024,
        B, N*2, K, 128, 16, N*2, (int)blockIdx.x*512 + ((t&127)>>5)*128,
        tile*64 + (t>>7)*16, 0, tl::AiuPrefetch::kLLC128B);
    tl::cp_async_commit();
}

template<int Micro>
__device__ __forceinline__ void read_fragment(Input* a, Input* b, int slot,
                                             Input (&ar)[32], Input (&br)[32]) {
    const int t = __builtin_ppu_to_uniform_b32((int)threadIdx.x);
    #pragma unroll
    for (int i=0; i<4; ++i)
        tl::tix_ldmatrix_swzl_x4(a + slot*16384 + ((t&127)>>5)*4096 + i*1024 + Micro*16,
                               ar+i*8, 0, false);
    #pragma unroll
    for (int j=0; j<4; ++j)
        tl::tix_ldmatrix_swzl_x4_trans(b + slot*16384 + (t>>7)*4096 + Micro*1024 + j*16,
                                     br+j*8, 0, false);
}

__device__ __forceinline__ void multiply(float (&c)[128], const Input (&a)[32], const Input (&b)[32]) {
    #pragma unroll
    for (int i=0; i<4; ++i) {
        #pragma unroll
        for (int j=0; j<4; ++j)
            tl::mma_sync<InputType,InputType,tl::DataType::kFloat32,16,16,16,false,true>(
                c+i*32+j*8, reinterpret_cast<const unsigned*>(a+i*8),
                reinterpret_cast<const unsigned*>(b+j*8));
    }
}

template<bool Prefetch>
__global__ __launch_bounds__(512,1) void aligned_gemm(
    const Input* __restrict__ A, const Input* __restrict__ B, float* __restrict__ C,
    int M, int N, int K) {
    extern __shared__ __align__(1024) unsigned char storage[];
    Input* a=reinterpret_cast<Input*>(storage);
    Input* b=reinterpret_cast<Input*>(storage+65536);
    float c[128] = {};
    fetch(a,b,A,B,0,M,N,K);
    #pragma unroll 1
    for(int tile=0; tile<K/64; ++tile) {
        // All readers finished the older tile before its TSM slot is reused.
        __syncthreads();
        if(tile+1<K/64) {
            fetch(a,b,A,B,tile+1,M,N,K);
            tl::cp_async_wait<1>();
        } else {
            tl::cp_async_wait<0>();
        }
        __syncthreads();
        Input a0[32],b0[32];
        read_fragment<0>(a,b,tile&1,a0,b0);
        if constexpr(Prefetch) {
            Input a1[32],b1[32];
            read_fragment<1>(a,b,tile&1,a1,b1);
            multiply(c,a0,b0);
            read_fragment<2>(a,b,tile&1,a0,b0);
            multiply(c,a1,b1);
            read_fragment<3>(a,b,tile&1,a1,b1);
            multiply(c,a0,b0);
            multiply(c,a1,b1);
        } else {
            multiply(c,a0,b0);
            read_fragment<1>(a,b,tile&1,a0,b0); multiply(c,a0,b0);
            read_fragment<2>(a,b,tile&1,a0,b0); multiply(c,a0,b0);
            read_fragment<3>(a,b,tile&1,a0,b0); multiply(c,a0,b0);
        }
    }
    const int t=(int)threadIdx.x;
    #pragma unroll
    for(int i=0;i<64;++i) {
        const int row=(int)blockIdx.y*256+((t&127)>>5)*64+(i>>4)*16+(i&1)*8+((t&31)>>2);
        const int col=(int)blockIdx.x*256+(t>>7)*64+((i&15)>>1)*8+(t&3)*2;
        *reinterpret_cast<float2*>(C+(size_t)row*N+col)=*reinterpret_cast<float2*>(c+i*2);
    }
}

// Full-output exact test: integer inputs periodic in K, exactly representable
// in both FP16/BF16. A second sampled random test checks all K positions.
static int value_a(int r,int k) { return ((r*3+k*5)%17)-8; }
static int value_b(int k,int c) { return ((k*7+c*11)%17)-8; }
static void run(int M,int N,int K,bool prefetch,int repeats,bool random_input) {
    std::vector<Input> a((size_t)M*K),b((size_t)K*N);
    std::vector<float> out((size_t)M*N);
    uint32_t rng=731;
    auto random_value=[&](){rng=1664525u*rng+1013904223u;return (int)((rng>>24)&15)-8;};
    for(int r=0;r<M;++r)for(int k=0;k<K;++k)a[(size_t)r*K+k]=Input(random_input?random_value():value_a(r,k));
    for(int k=0;k<K;++k)for(int c=0;c<N;++c)b[(size_t)k*N+c]=Input(random_input?random_value():value_b(k,c));
    Input *da,*db; float* dc;
    CHECK(hggcMalloc(&da,a.size()*sizeof(Input))); CHECK(hggcMalloc(&db,b.size()*sizeof(Input)));
    CHECK(hggcMalloc(&dc,out.size()*sizeof(float)));
    CHECK(hggcMemcpy(da,a.data(),a.size()*sizeof(Input),hggcMemcpyHostToDevice));
    CHECK(hggcMemcpy(db,b.data(),b.size()*sizeof(Input),hggcMemcpyHostToDevice));
    CHECK(hggcFuncSetAttribute(aligned_gemm<true>,hggcFuncAttributeMaxDynamicSharedMemorySize,131072));
    CHECK(hggcFuncSetAttribute(aligned_gemm<false>,hggcFuncAttributeMaxDynamicSharedMemorySize,131072));
    auto launch=[&](){
        if(prefetch) aligned_gemm<true><<<dim3(N/256,M/256),512,131072>>>(da,db,dc,M,N,K);
        else aligned_gemm<false><<<dim3(N/256,M/256),512,131072>>>(da,db,dc,M,N,K);
    };
    launch(); CHECK(hggcDeviceSynchronize());
    CHECK(hggcMemcpy(out.data(),dc,out.size()*sizeof(float),hggcMemcpyDeviceToHost));
    std::unordered_set<size_t> samples;
    if(random_input && M*N>65536) {
        uint64_t state=982451653;
        while(samples.size()<4096) {
            state=state*6364136223846793005ULL+1442695040888963407ULL;
            samples.insert((state>>24)%out.size());
        }
        // Include corners and both sides of CTA boundaries explicitly.
        for(int r:{0,255,256,M-1})for(int c:{0,255,256,N-1})
            if(r<M && c<N)samples.insert((size_t)r*N+c);
    }
    size_t checked=0;
    for(size_t idx=0;idx<out.size();++idx) {
        // Full random check on small cases; 4096 deterministic samples on large ones.
        if(!samples.empty() && !samples.count(idx))continue;
        int r=idx/N,c=idx%N; float expected=0;
        if(random_input)for(int k=0;k<K;++k)expected+=float(a[(size_t)r*K+k])*float(b[(size_t)k*N+c]);
        else for(int k=0;k<17 && k<K;++k)expected+=value_a(r,k)*value_b(k,c)*(1+(K-1-k)/17);
        if(out[idx]!=expected) { std::fprintf(stderr,"FAIL row=%d col=%d got=%g expected=%g\n",r,c,out[idx],expected); std::exit(2); }
        ++checked;
    }
    for(int i=0;i<5;++i)launch(); CHECK(hggcDeviceSynchronize());
    std::vector<float> times;
    for(int i=0;i<7;++i)times.push_back(elapsed(launch,repeats));
    std::sort(times.begin(),times.end());
    double us=times[3], flops=2.0*M*N*K;
    std::printf("{\"dtype\":\"%s\",\"shape\":[%d,%d,%d],\"register_prefetch\":%s,\"random\":%s,\"checked\":%zu,\"hot_median_us\":%.6f,\"tflops\":%.6f,\"mfu_415_pct\":%.6f}\n",
        ALIGNED_BF16?"bf16":"fp16",M,N,K,prefetch?"true":"false",random_input?"true":"false",checked,us,flops/us/1e6,flops/us/1e6/415*100);
    CHECK(hggcFree(dc));CHECK(hggcFree(db));CHECK(hggcFree(da));
}
int main(int argc,char** argv) {
    int size=argc>1?std::atoi(argv[1]):4096;
    if(size<256 || size>8192 || size%256) {std::fprintf(stderr,"size must be a multiple of 256, in [256,8192]\n");return 1;}
    for(bool p:{false,true}) {
        run(256,256,64,p,1,true); run(256,256,192,p,1,true);
        run(size,size,size,p,10,false);run(size,size,size,p,10,true);
    }
}

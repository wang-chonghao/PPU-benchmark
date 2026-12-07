// PPU SDK only. Uses the pinned official native tc02/AIU wrappers, not PTX MMA emulation.
#include "native_common.cuh"
#include <cutlass/arch/memory_ppu.h>
#include <deep_gemm/cute_free/arch/ppu_tc02_copy.cuh>
#include <algorithm>
#include <string>
using BF = cutlass::bfloat16_t;
using namespace deep_gemm::arch;
int read_batches_per_step=1; // host-only, recorded runtime read/write ratio knob

// Each warp streams over sixteen distinct 512-byte fragments in an 8 KiB
// swizzled tile. Rotation depends on the runtime batch index; no empty-asm
// retention trick. Every result contributes to the output checksum.
template<int U, int Slots, int H, int Mode>
__global__ void probe(const BF* input, uint32_t* output, int steps, int same, int tiles, int copies, int read_batches) {
    constexpr int mode=Mode;
    extern __shared__ __align__(128) uint32_t smem[];
    int warps=blockDim.x/32;
    int read_words=(warps>16 ? warps : 16)*2048;
    int total_words=read_words+((warps==32 && mode<3) ? 0 : 8192);
    int lane=threadIdx.x%32, warp=threadIdx.x/32;
    for(int i=threadIdx.x;i<total_words;i+=blockDim.x)
        smem[i]=i<read_words ? 0x3f813f81u+uint32_t(i/2048)*0x00010001u : 0u;
    __syncthreads();
    int stream_warp=same ? 0 : warp;
    uint32_t v[Slots][4];
    uint32_t sum[Slots][4] = {};
    #pragma unroll
    for(int s=0;s<Slots;++s)for(int j=0;j<4;++j)v[s][j]=0x3f813f81u+uint32_t(stream_warp)*0x00010001u;
    #pragma unroll 1
    for(int it=0;it<steps*U;++it){
        // modes 0=empty, 1=matrix-read, 2=scalar-read, 3=AIU, 4=AIU+matrix-read.
        // Warp 0 issues AIU then participates in the reads, just as the GEMM loader warp can.
        if((mode==3 || mode==4) && warp==0){
            for(int cp=0;cp<copies;++cp){
                size_t tile=((size_t(blockIdx.x)*steps*U+it)*copies+cp)%tiles;
                aiu_bulk_tensor_load_bf16<H,64>(reinterpret_cast<BF*>(smem+read_words)+cp*H*64,input+tile*H*64,H,64,0,0);
            }
        }
        if(mode==3 || mode==4)cutlass::arch::cp_async_fence();
        // Read work is varied independently of AIU copies; keep a real loop.
        #pragma unroll 1
        for(int rb=0;rb<read_batches;++rb){
            #pragma unroll
            for(int s=0;s<Slots;++s){
                int fragment=(it*read_batches+rb+s)&15;
                int offset=stream_warp*512+(fragment/4)*128+(fragment%4)*2;
                int base=smem_ptr_to_tsm_base(smem,offset);
                if(mode==1 || mode==4)tsm_ldmatrix_swzl_bf16<64,false>(base,v[s]);
                if(mode==2){
                    volatile uint32_t* ptr=smem+stream_warp*2048+fragment*128+lane*4;
                    #pragma unroll
                    for(int j=0;j<4;++j)v[s][j]=ptr[j];
                }
            }
            // Consume only after the independent batch, and retain EVERY batch.
            // This adds explicit VALU work, which must be reported with the loads.
            #pragma unroll
            for(int s=0;s<Slots;++s){
                #pragma unroll
                for(int j=0;j<4;++j)sum[s][j]+=v[s][j];
            }
        }
        if(mode==3 || mode==4)cutlass::arch::cp_async_wait<0>();

    }
    __syncthreads(); // final AIU destination is visible to the validation copy
    #pragma unroll
    for(int s=0;s<Slots;++s)for(int j=0;j<4;++j)
        output[((blockIdx.x*blockDim.x+threadIdx.x)*Slots+s)*4+j]=
            sum[s][j];
    if(mode==3 || mode==4){
        size_t checks=size_t(gridDim.x)*blockDim.x*Slots*4;
        for(int i=threadIdx.x;i<copies*H*32;i+=blockDim.x)
            output[checks+size_t(blockIdx.x)*copies*H*32+i]=smem[read_words+i];
    }
}

int arg(int argc,char** argv,const char* name,int def){
    for(int i=1;i+1<argc;++i)if(!std::strcmp(argv[i],name))return std::stoi(argv[i+1]);return def;
}
template<int U,int Slots,int H,int Mode>
void execute_mode(int blocks,int warps,int steps,int same,int mib,bool profile,int copies){
    constexpr int mode=Mode;
    int tiles=std::max(1,(mib*1024*1024)/(H*64*2));
    size_t count=size_t(tiles)*H*64;
    BF* input;uint32_t* output;
    CHECK(hggcMalloc(&input,count*2));
    std::vector<uint16_t> host(count,0x3f80);
    CHECK(hggcMemcpy(input,host.data(),count*2,hggcMemcpyHostToDevice));
    size_t words=size_t(blocks)*warps*32*Slots*4;
    size_t copy_words=(mode==3 || mode==4) ? size_t(blocks)*copies*H*32 : 0;
    CHECK(hggcMalloc(&output,(words+copy_words)*4));
    int shared_bytes=std::max(16,warps)*8192+((warps==32 && mode<3) ? 0 : 32768);
    CHECK(hggcFuncSetAttribute(probe<U,Slots,H,Mode>,hggcFuncAttributeMaxDynamicSharedMemorySize,shared_bytes));
    auto launch=[&](){probe<U,Slots,H,Mode><<<blocks,warps*32,shared_bytes>>>(input,output,steps,same,tiles,copies,read_batches_per_step);};
    launch();CHECK(hggcDeviceSynchronize());
    std::vector<uint32_t> result(words+copy_words);
    CHECK(hggcMemcpy(result.data(),output,(words+copy_words)*4,hggcMemcpyDeviceToHost));
    for(size_t i=0;i<result.size();++i){
        int check_warp=same ? 0 : int(i/(Slots*4*32))%warps;
        uint32_t expected=i>=words ? 0x3f803f80u :
            (0x3f813f81u+uint32_t(check_warp)*0x00010001u)*uint32_t(U)*uint32_t(steps)*uint32_t(read_batches_per_step);
        if(result[i]!=expected){
            std::fprintf(stderr,"validation failed at %zu: %08x expected %08x\n",i,result[i],expected);
            std::exit(2);
        }
    }
    hggcFuncAttributes attrs;CHECK(hggcFuncGetAttributes(&attrs,probe<U,Slots,H,Mode>));
    int occupancy;CHECK(hggcOccupancyMaxActiveBlocksPerMultiprocessor(&occupancy,probe<U,Slots,H,Mode>,warps*32,shared_bytes));
    if(profile){capture_one(launch);}else{
        for(int i=0;i<5;++i)launch();CHECK(hggcDeviceSynchronize());
        std::puts("sample,steps,us,registers_per_thread,local_bytes,shared_bytes,occupancy_blocks,check");
        for(int i=0;i<7;++i)std::printf("%d,%d,%.9f,%d,%zu,%zu,%d,passed\n",i,steps,elapsed(launch,5),attrs.numRegs,attrs.localSizeBytes,size_t(shared_bytes)+attrs.sharedSizeBytes,occupancy);
    }
    CHECK(hggcFree(output));CHECK(hggcFree(input));
}

template<int U,int S,int H>
void execute(int b,int w,int n,int m,int a,int size,bool p,int copies){
#ifdef PROBE_AUDIT_MODE
    if(m!=PROBE_AUDIT_MODE)std::exit(3);
    execute_mode<U,S,H,PROBE_AUDIT_MODE>(b,w,n,a,size,p,copies);
#else
    switch(m){
        case 0:execute_mode<U,S,H,0>(b,w,n,a,size,p,copies);break;
        case 1:execute_mode<U,S,H,1>(b,w,n,a,size,p,copies);break;
        case 2:execute_mode<U,S,H,2>(b,w,n,a,size,p,copies);break;
        case 3:execute_mode<U,S,H,3>(b,w,n,a,size,p,copies);break;
        case 4:execute_mode<U,S,H,4>(b,w,n,a,size,p,copies);break;
    }
#endif
}
template<int U,int S> void height(int h,int b,int w,int n,int m,int a,int size,bool p,int copies){
    if(h==16)execute<U,S,16>(b,w,n,m,a,size,p,copies);
    else if(h==64)execute<U,S,64>(b,w,n,m,a,size,p,copies);
    else execute<U,S,256>(b,w,n,m,a,size,p,copies);
}
template<int U> void slots(int s,int h,int b,int w,int n,int m,int a,int size,bool p,int copies){
    if(s==8)height<U,8>(h,b,w,n,m,a,size,p,copies);
    else if(s==1)height<U,1>(h,b,w,n,m,a,size,p,copies);
    else if(s==4)height<U,4>(h,b,w,n,m,a,size,p,copies);
    else height<U,16>(h,b,w,n,m,a,size,p,copies);
}
int main(int argc,char** argv){
    int u=arg(argc,argv,"--unroll",16),s=arg(argc,argv,"--slots",4),h=arg(argc,argv,"--height",64);
    int b=arg(argc,argv,"--blocks",1),w=arg(argc,argv,"--warps",8),n=arg(argc,argv,"--steps",128);
    int m=arg(argc,argv,"--mode",1),a=arg(argc,argv,"--same",0),size=arg(argc,argv,"--mib",1);
    bool p=arg(argc,argv,"--profile",0);
    int copies=arg(argc,argv,"--copies",1);
    read_batches_per_step=arg(argc,argv,"--read_batches",1);
    if(read_batches_per_step<1 || read_batches_per_step>64)return 3;
    if(static_cast<long long>(n)*u*read_batches_per_step>2147483647LL)return 3;
    if(w>28 && !(w==32 && m<3))return 3;
    if(copies<1 || copies>8 || copies*h*64*2>32768)return 3;
    if((u!=1&&u!=4&&u!=16&&u!=64)||(s!=1&&s!=4&&s!=8&&s!=16)||(h!=16&&h!=64&&h!=256)||b<1||b>4096||w<1||w>32||n<1||n>1000000||size<1||size>512||m<0||m>4||(a!=0&&a!=1))return 3;
#ifdef PROBE_AUDIT_U
    if(u!=PROBE_AUDIT_U || s!=PROBE_AUDIT_S || h!=PROBE_AUDIT_H)return 3;
    execute<PROBE_AUDIT_U,PROBE_AUDIT_S,PROBE_AUDIT_H>(b,w,n,m,a,size,p,copies);
#else
    if(u==1)slots<1>(s,h,b,w,n,m,a,size,p,copies);
    else if(u==4)slots<4>(s,h,b,w,n,m,a,size,p,copies);
    else if(u==16)slots<16>(s,h,b,w,n,m,a,size,p,copies);
    else slots<64>(s,h,b,w,n,m,a,size,p,copies);
#endif
}

// PPU SDK only. Uses the pinned official native tc02/AIU wrappers, not PTX MMA emulation.
#include "../probe_common.cuh"
#include <cutlass/arch/memory_ppu.h>
#include <deep_gemm/cute_free/arch/ppu_tc02_copy.cuh>
#include <algorithm>
#include <string>
using BF = cutlass::bfloat16_t;
using namespace deep_gemm::arch;

template<int U, int Slots, int H>
__global__ void probe(const BF* input, uint32_t* output, int steps, int mode, int same, int tiles, int copies) {
    __shared__ __align__(128) uint32_t smem[16384]; // disjoint 32 KiB read and write areas
    int lane=threadIdx.x%32, warp=threadIdx.x/32;
    for(int i=threadIdx.x;i<16384;i+=blockDim.x)smem[i]=0x3f803f80u;
    __syncthreads();
    // A read fragment occupies 16 rows of a width-64 swizzled tile.
    int row=(same ? 0 : warp)*16;
    int base=smem_ptr_to_tsm_base(smem,row*64*2/16);
    uint32_t v[Slots][4];
    #pragma unroll
    for(int s=0;s<Slots;++s)for(int j=0;j<4;++j)v[s][j]=0x3f803f80u;
    #pragma unroll 1
    for(int it=0;it<steps;++it){
        // modes 0=empty, 1=matrix-read, 2=scalar-read, 3=AIU, 4=AIU+matrix-read.
        // Warp 0 issues AIU then participates in the reads, just as the GEMM loader warp can.
        if((mode==3 || mode==4) && warp==0){
            for(int cp=0;cp<copies;++cp){
                size_t tile=((size_t(blockIdx.x)*steps+it)*copies+cp)%tiles;
                aiu_bulk_tensor_load_bf16<H,64>(reinterpret_cast<BF*>(smem+8192)+cp*H*64,input+tile*H*64,H,64,0,0);
            }
        }
        if(mode==3 || mode==4)cutlass::arch::cp_async_fence();
        #pragma unroll
        for(int u=0;u<U;++u){
            #pragma unroll
            for(int s=0;s<Slots;++s){
                if(mode==1 || mode==4)tsm_ldmatrix_swzl_bf16<64,false>(base,v[s]);
                if(mode==2){
                    volatile uint32_t* ptr=smem+(same?0:warp*512)+lane*4;
                    #pragma unroll
                    for(int j=0;j<4;++j)v[s][j]=ptr[j];
                }
                // No arithmetic recurrence. PASM must confirm U*Slots retained loads.
                asm volatile(""::"r"(v[s][0]),"r"(v[s][1]),"r"(v[s][2]),"r"(v[s][3]));
            }
        }
        if(mode==3 || mode==4)cutlass::arch::cp_async_wait<0>();
        __syncthreads(); // identical block barrier frequency in all five modes
    }
    #pragma unroll
    for(int s=0;s<Slots;++s)for(int j=0;j<4;++j)
        output[((blockIdx.x*blockDim.x+threadIdx.x)*Slots+s)*4+j]=
            mode==3 ? smem[8192+lane*4+j] : v[s][j];
}

int arg(int argc,char** argv,const char* name,int def){
    for(int i=1;i+1<argc;++i)if(!std::strcmp(argv[i],name))return std::stoi(argv[i+1]);return def;
}
template<int U,int Slots,int H>
void execute(int blocks,int warps,int steps,int mode,int same,int mib,bool profile,int copies){
    int tiles=std::max(1,(mib*1024*1024)/(H*64*2));
    size_t count=size_t(tiles)*H*64;
    BF* input;uint32_t* output;
    CHECK(cudaMalloc(&input,count*2));
    std::vector<uint16_t> host(count,0x3f80);
    CHECK(cudaMemcpy(input,host.data(),count*2,cudaMemcpyHostToDevice));
    size_t words=size_t(blocks)*warps*32*Slots*4;
    CHECK(cudaMalloc(&output,words*4));
    auto launch=[&](){probe<U,Slots,H><<<blocks,warps*32>>>(input,output,steps,mode,same,tiles,copies);};
    launch();CHECK(cudaDeviceSynchronize());
    std::vector<uint32_t> result(words);
    CHECK(cudaMemcpy(result.data(),output,words*4,cudaMemcpyDeviceToHost));
    for(auto v:result)if(v!=0x3f803f80u){std::fprintf(stderr,"fragment/copy validation failed: %08x\n",v);std::exit(2);}
    cudaFuncAttributes attrs;CHECK(cudaFuncGetAttributes(&attrs,probe<U,Slots,H>));
    int occupancy;CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occupancy,probe<U,Slots,H>,warps*32,0));
    if(profile){capture_one(launch);}else{
        for(int i=0;i<5;++i)launch();CHECK(cudaDeviceSynchronize());
        std::puts("sample,steps,us,registers_per_thread,local_bytes,shared_bytes,occupancy_blocks,check");
        for(int i=0;i<7;++i)std::printf("%d,%d,%.9f,%d,%zu,%zu,%d,passed\n",i,steps,elapsed(launch,5),attrs.numRegs,attrs.localSizeBytes,attrs.sharedSizeBytes,occupancy);
    }
    CHECK(cudaFree(output));CHECK(cudaFree(input));
}
template<int U,int S> void height(int h,int b,int w,int n,int m,int a,int size,bool p,int copies){
    if(h==16)execute<U,S,16>(b,w,n,m,a,size,p,copies);
    else if(h==64)execute<U,S,64>(b,w,n,m,a,size,p,copies);
    else execute<U,S,256>(b,w,n,m,a,size,p,copies);
}
template<int U> void slots(int s,int h,int b,int w,int n,int m,int a,int size,bool p,int copies){
    if(s==1)height<U,1>(h,b,w,n,m,a,size,p,copies);
    else if(s==4)height<U,4>(h,b,w,n,m,a,size,p,copies);
    else height<U,16>(h,b,w,n,m,a,size,p,copies);
}
int main(int argc,char** argv){
    int u=arg(argc,argv,"--unroll",16),s=arg(argc,argv,"--slots",4),h=arg(argc,argv,"--height",64);
    int b=arg(argc,argv,"--blocks",1),w=arg(argc,argv,"--warps",8),n=arg(argc,argv,"--steps",128);
    int m=arg(argc,argv,"--mode",1),a=arg(argc,argv,"--same",0),size=arg(argc,argv,"--mib",1);
    bool p=arg(argc,argv,"--profile",0);
    int copies=arg(argc,argv,"--copies",1);
    if(copies<1 || copies>8 || copies*h*64*2>32768)return 3;
    if((u!=1&&u!=4&&u!=16&&u!=64)||(s!=1&&s!=4&&s!=16)||(h!=16&&h!=64&&h!=256)||b<1||b>4096||w<1||w>16||n<1||size<1||size>512||m<0||m>4||(a!=0&&a!=1))return 3;
    if(u==1)slots<1>(s,h,b,w,n,m,a,size,p,copies);
    else if(u==4)slots<4>(s,h,b,w,n,m,a,size,p,copies);
    else if(u==16)slots<16>(s,h,b,w,n,m,a,size,p,copies);
    else slots<64>(s,h,b,w,n,m,a,size,p,copies);
}

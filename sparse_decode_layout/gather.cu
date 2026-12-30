// PPU 1.5 FP4 history gather only. Inputs are arbitrary packed bits.
// No conversion, attention math, cache rebuild, or timing of the input conversion.
#include <hggc_runtime.h>
#include <hggc_profiler_api.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <algorithm>
#define CHECK(e) do{hggcError_t err=(e); if(err!=hggcSuccess){fprintf(stderr,"%s %d %s\n",#e,__LINE__,hggcGetErrorString(err));exit(1);}}while(0)
using U=uint32_t;using B=uint8_t;using L=uint64_t;
constexpr U N=16384, POOL=N*288;
__host__ __device__ inline U mix(U a){
 a^=a>>16;a*=0x7feb352du;a^=a>>15;a*=0x846ca68bu;return a^(a>>16);
}
__host__ __device__ inline L raw(U row,U word){
 const U x=row*36+word;
 return (L(mix(2*x))<<32)|mix(2*x+1);
}
__host__ __device__ inline L step(L acc,L bits,B scale){
 return ((acc<<7)|(acc>>57))^bits^(L(scale)<<31);
}
__global__ void populate(L* a,L* s,U rows){
 for(U q=blockIdx.x*blockDim.x+threadIdx.x;q<rows*36;q+=gridDim.x*blockDim.x){
  U row=q/36,j=q%36,local=row%N;
  L v=raw(row,j);
  a[q]=v;
  s[(row/N)*N*36+(j<32?local*32+j:N*32+local*4+j-32)]=v;
 }
}
// One 512-thread CTA handles 128 history rows. Each 256-thread group
// covers 64 rows in two interleaved passes. Each row is split across 4 lanes.
template<bool Split>
__global__ void layout_gather(const B* __restrict__ cache,const U* __restrict__ idx,L* __restrict__ out,U k){
 U t=threadIdx.x, pos=(t>>8)*64+((t&255)>>3)+((t&4)?32:0);
 U seq=blockIdx.x/(k/128),i=blockIdx.x*128+pos,lane=t&3,row=idx[i];
 const B* pool=cache+seq*POOL;
 const B* data=pool+row*(Split?256:288)+lane*8;
 const B* scale=pool+(Split?N*256+row*32:row*288+256)+lane;
 L words[8];B sc[8];
 #pragma unroll
 for(int j=0;j<8;++j){
  words[j]=__ldca(reinterpret_cast<const L*>(data+j*32));
  sc[j]=__ldca(scale+j*4);
 }
 L acc=0;
 #pragma unroll
 for(int j=0;j<8;++j) acc=step(acc,words[j],sc[j]);
 out[i*4+lane]=acc;
}
__global__ void scrub(U *data,U len,U seed){
 for(U i=blockIdx.x*blockDim.x+threadIdx.x;i<len;i+=gridDim.x*blockDim.x)data[i]=i+seed;
}
int main(int argc,char**argv){
 if(argc!=7){fprintf(stderr,"gather idx.bin topk pools samples repeat mode(hot/scrub/profile_a/profile_s)\n");return 2;}
 int k=atoi(argv[2]),pools=atoi(argv[3]),samples=atoi(argv[4]),rep=atoi(argv[5]);
 const char* mode=argv[6];bool cold=!strcmp(mode,"scrub"),prof=!strcmp(mode,"profile_a")||!strcmp(mode,"profile_s");
 if(k<128||k>2048||k%128||pools<1||pools>64||samples<1||rep<1||(!prof&&!cold&&strcmp(mode,"hot")))return 2;
 std::vector<U> ids(k*pools);std::ifstream f(argv[1],std::ios::binary);
 if(!f.read((char*)ids.data(),k*sizeof(U))||f.peek()!=EOF)return 3;
 for(int i=0;i<k;++i)if(ids[i]>=N||(i&&ids[i]<=ids[i-1]))return 3;
 for(int i=k;i<k*pools;i++)ids[i]=ids[i%k];
 L *a,*s,*out;U *di,*trash=nullptr;
 CHECK(hggcMalloc(&a,pools*POOL));CHECK(hggcMalloc(&s,pools*POOL));CHECK(hggcMalloc(&out,k*pools*4*sizeof(L)));CHECK(hggcMalloc(&di,k*pools*sizeof(U)));
 if((uintptr_t(a)|uintptr_t(s))%256)return 4;
 constexpr U len=64u<<20;
 if(cold||prof)CHECK(hggcMalloc(&trash,len*4));
 CHECK(hggcMemcpy(di,ids.data(),k*pools*sizeof(U),hggcMemcpyHostToDevice));
 hggcStream_t stream;CHECK(hggcStreamCreate(&stream));
 populate<<<1024,256,0,stream>>>(a,s,pools*N);CHECK(hggcStreamSynchronize(stream));
 auto launch=[&](int b){
  if(b)layout_gather<true><<<pools*k/128,512,0,stream>>>((B*)s,di,out,k);
  else layout_gather<false><<<pools*k/128,512,0,stream>>>((B*)a,di,out,k);
 };
 std::vector<L> host(k*pools*4),ref(host.size());
 for(U i=0;i<ids.size();++i)for(U l=0;l<4;l++){
  U row=(i/k)*N+ids[i];L x=0;
  for(int j=0;j<8;++j){U w=4*j+l; x=step(x,raw(row,w),B(raw(row,32+w/8)>>(8*(w%8))));}
  ref[i*4+l]=x;
 }
 auto verify=[&](){
  CHECK(hggcStreamSynchronize(stream));CHECK(hggcMemcpy(host.data(),out,host.size()*sizeof(L),hggcMemcpyDeviceToHost));
  if(host!=ref){fprintf(stderr,"gather checksum mismatch\n");exit(5);}
 };
 for(int b=0;b<2;b++){CHECK(hggcMemset(out,0,host.size()*8));CHECK(hggcDeviceSynchronize());launch(b);verify();}
 puts("CHECK_OK");
 if(prof){
  scrub<<<1024,256,0,stream>>>(trash,len,7);CHECK(hggcStreamSynchronize(stream));
  CHECK(hggcProfilerStart());launch(!strcmp(mode,"profile_s"));CHECK(hggcStreamSynchronize(stream));CHECK(hggcProfilerStop());verify();return 0;
 }
 hggcGraph_t graph[2];hggcGraphExec_t exec[2];hggcEvent_t start,stop;
 CHECK(hggcEventCreate(&start));CHECK(hggcEventCreate(&stop));
 for(int b=0;b<2;b++){
  CHECK(hggcStreamBeginCapture(stream,hggcStreamCaptureModeGlobal));
  for(int i=0;i<(cold?1:rep);++i)launch(b);
  CHECK(hggcStreamEndCapture(stream,&graph[b]));CHECK(hggcGraphInstantiate(&exec[b],graph[b],0));
  CHECK(hggcGraphLaunch(exec[b],stream));verify();
 }
 for(int it=0;it<samples;it++)for(int q=0;q<2;q++){
  int b=(it&1)^q;
  if(cold)scrub<<<1024,256,0,stream>>>(trash,len,it+1);
  else CHECK(hggcGraphLaunch(exec[b],stream));
  CHECK(hggcEventRecord(start,stream));CHECK(hggcGraphLaunch(exec[b],stream));CHECK(hggcEventRecord(stop,stream));
  CHECK(hggcEventSynchronize(stop));float ms=0;CHECK(hggcEventElapsedTime(&ms,start,stop));
  if(!(ms>0))return 6;
  printf("TIME %d %s %.9f\n",it,b?"soa":"aos",ms*1000./(cold?1:rep));
 }
 verify();
 for(int b=0;b<2;b++){CHECK(hggcGraphExecDestroy(exec[b]));CHECK(hggcGraphDestroy(graph[b]));}
 CHECK(hggcEventDestroy(start));CHECK(hggcEventDestroy(stop));CHECK(hggcStreamDestroy(stream));
 CHECK(hggcFree(di));CHECK(hggcFree(out));CHECK(hggcFree(a));CHECK(hggcFree(s));if(trash)CHECK(hggcFree(trash));
}

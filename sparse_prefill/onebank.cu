// Derived from T-Head FlashMLA-for-sail WIPC (MIT, see headers.zip/flash/LICENSE).
// Shape-specialized derivative. BF16, topk=128 valid keys, 1 KV head, no position transforms.
// grid.x=s_q*(H/64), block.x=256, dynamic TSM=sizeof(Plan). Each CTA owns one 64-head group.
#include "sparse/sparse_prefill_wipc.cuh"
namespace flashmla::sparse_prefill::wipc {
template <int HEAD_DIM, bool FUSED, bool ENABLE_NORM, bool PER_TOKEN_SCALE, int H_Q_STATIC>
struct alignas(8192) OneBank {
    static_assert(HEAD_DIM == 512 || HEAD_DIM == 576);
    static constexpr uint32_t kBankElems  = 64u * HEAD_DIM;
    static constexpr uint32_t kBankStride = kBankElems * sizeof(InputT);
    static constexpr uint32_t kSPBase     = kBankStride;
    static constexpr int kHeadDim = HEAD_DIM;

    cute::array_aligned<InputT, kBankElems, 8192> bank;
    cute::array_aligned<InputT, 2 * 64 * 64, 8192> sP;
    alignas(16) float sScale[3][64];
    alignas(16) float sSinkScale[4][64];
    alignas(16) float sRope[4][64];
    alignas(16) float sSink[64];
    alignas(16) float2 sCrossN[2][32];
    alignas(16) float2 sCrossN_L[2][32];
    alignas(16) uint8_t sValid[3][64];
    alignas(16) uint64_t sHasInvalid[3];
    alignas(16) uint32_t sNeedScale[3];
    alignas(16) float sSinkHi[H_Q_STATIC == 128 ? 64 : 1];
    alignas(16) float sGroupPartials[PER_TOKEN_SCALE ? 32 : 1];
    alignas(16) float sQNorm[ENABLE_NORM ? 4 : 1][64];
};


constexpr int H=128;
using Plan=OneBank<512,false,false,false,H>;
static_assert(sizeof(Plan)==88*1024);
static_assert(offsetof(Plan,sP)==65536);
__global__ void onebank(__grid_constant__ const WipcParams params) {
#if ACOMPUTE_VERSION >= 10500
    extern __shared__ char smem_raw[];
    auto& smem=*reinterpret_cast<Plan*>(smem_raw);
    constexpr uint32_t p_base=Plan::kSPBase;
    const int tid=threadIdx.x;
    const int r=blockIdx.x/(H/64),head=(blockIdx.x%(H/64))*64;
    if(tid<H){
        if(tid<64) smem.sSink[tid]=__ldg(params.attn_sink_ptr+tid);
        else smem.sSinkHi[tid-64]=__ldg(params.attn_sink_ptr+tid);
    }
    const float scale=params.scale_softmax_log2;
    const auto dst=flashmla::dsa::hs64::hs64_pair_k_dst<0,0>(0u,tid);
    const int* idx=params.indices_ptr+int64_t(r)*params.stride_indices_s_q;
    int ids[2][2];
    auto barrier=[&](){__ppu_barrier_sync(6,256,kTsmBarFc);};
    // All warps finish using the old contents before the single 64 KiB bank is reused.
    auto kv=[&](int b){
        barrier();
        issue_kv_from_idx<512,false,1>(params,dst,0,0,smem.sValid[b],&smem.sHasInvalid[b],tid,ids[b]);
        FLASH_MLA_PIPE_WAIT_PRIOR(0);
        barrier();
    };
    issue_load_q_unfused<512>(params,r,head,0,tid);
    FLASH_MLA_PIPE_COMMIT();
    prefetch_idx_row(idx,0,128,tid,ids[0]);
    prefetch_idx_row(idx,1,128,tid,ids[1]);
    FLASH_MLA_PIPE_WAIT_PRIOR(0);
    barrier();
    {
        TiledMmaQK mma;
        auto thr=mma.get_slice(tid);
        Tensor q=make_tensor(make_smem_ptr(smem.bank.data()),SmemLayoutQ_T<512>{});
        auto tile=local_tile(q,Shape<_64,_64>{},Coord<_0,_0>{});
        using QFrag=decltype(thr.partition_fragment_A(tile));
        QFrag rq[8];
        cute::for_each(cute::make_int_sequence<8>{},[&](auto i){
            rq[decltype(i)::value]=thr.partition_fragment_A(tile);
        });
        wg0_load_all_q_regs<512>(rq,0,tid);
        float m[2]={-INFINITY,-INFINITY},truth[2]={-INFINITY,-INFINITY},den[2]={0,0};
        uint32_t exact=1;

        #pragma unroll
        for(int b=0;b<2;++b){
            kv(b);
            Tensor rp=partition_fragment_C(mma,Shape<_64,_64>{});
            cute::clear(rp);
            wg0_qk_full_regQ<512,0,1>(rq,0,rp,tid,false);
            wg0_online_softmax_lazy8_fast<p_base,false,true>(rp,smem.sValid[b],smem.sHasInvalid[b],
                smem,b,scale,tid,m,truth,den,exact,scale,scale);
        }
        wg0_finalize_stats_direct<H>(params,r,head,0,smem,tid,m,truth,den);
    }
    TiledMmaPV mma;
    Tensor lo=partition_fragment_C(mma,Shape<_64,_256>{});
    Tensor hi=partition_fragment_C(mma,Shape<_64,_256>{});
    cute::fill(lo,0.f);cute::fill(hi,0.f);
    // Both P tiles survived in sP. Re-read KV for PV instead of keeping two banks.
    kv(0);
    wg1_pv_full_512<false,false,false>(p_base,0,smem.sScale[0],0u,lo,hi,tid);
    kv(1);
    wg1_pv_full_512<true,false,false>(p_base+kSPStride,0,smem.sScale[1],smem.sNeedScale[1],lo,hi,tid);
    wg1_store_bf16_half<H>(lo,0,0,smem,params,r,head,tid);
    wg1_store_bf16_half<H>(hi,256,0,smem,params,r,head,tid);
#endif
}
}

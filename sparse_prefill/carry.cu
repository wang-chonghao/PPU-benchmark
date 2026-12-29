// Derived from T-Head FlashMLA-for-sail WIPC (MIT, see headers.zip/flash/LICENSE).
// Shape-specialized derivative. BF16, topk=128 valid keys, 1 KV head, no position transforms.
// grid.x=s_q*(H/64), block.x=256, dynamic TSM=sizeof(Plan). Each CTA owns one 64-head group.
#include "sparse/sparse_prefill_wipc.cuh"
namespace flashmla::sparse_prefill::wipc {
template <bool DO_SCALE, typename FragO>
__forceinline__ __device__ void pv_half(
    uint32_t sP_off, uint32_t bank_off, const float* sScale_stage, uint32_t need_scale_mask,
    FragO& rO_lo, int tid_wg)
{
    TiledMmaPV mma;
    const int warp_P = __builtin_ppu_to_uniform_b32(tid_wg / 32);
    const int cute_warp_P = (warp_P & 1) * 32;
    const int cute_warp_V = __ppu_read_firstlane(tid_wg / 32) * 32;

    auto copy_P  = make_tiled_copy_A(SmemCopyAtomPU16{}, mma);
    auto thr_P   = copy_P.get_thread_slice(cute_warp_P);
    auto copy_Vt = make_tiled_copy_B(SmemCopyAtomVtU16{}, mma);
    auto thr_Vt  = copy_Vt.get_thread_slice(cute_warp_V);

    auto sP   = make_sP_buf(sP_off);
    auto sVlo = make_sV_half(bank_off);
    auto tP   = thr_P.partition_S(make_mix_tensor_like(sP));
    auto tVlo = thr_Vt.partition_S(make_mix_tensor_like(sVlo));

    auto thr_mma = mma.get_slice(tid_wg);
    auto sP_seed = local_tile(sP, Shape<_64, _16>{}, Coord<_0, _0>{});
    auto sV_seed = local_tile(sVlo, Shape<_256, _16>{}, Coord<_0, _0>{});
    using FragP1 = decltype(thr_mma.partition_fragment_A(sP_seed));
    using FragV1 = decltype(thr_mma.partition_fragment_B(sV_seed));

    constexpr int kVDepth = 1;
    cute::array<FragP1, 2> prob;
    cute::array<FragV1, kVDepth> val;

    auto load_p = [&](auto k) {
        constexpr int ki = decltype(k)::value;
        auto dst = thr_P.retile_D(prob[ki & 1]);
        cute::copy(copy_P, tP(_, _, Int<ki>{}), dst(_, _, _0{}));
    };
    auto load_v = [&](auto s) {
        constexpr int si = decltype(s)::value;
        constexpr int ki = si;
        auto dst = thr_Vt.retile_D(val[si % kVDepth]);
        cute::copy(copy_Vt, tVlo(_, _, Int<ki>{}), dst(_, _, _0{}));
    };

    load_p(Int<0>{});
    load_v(Int<0>{});

    if constexpr (DO_SCALE) {
        if (__ppu_read_firstlane(need_scale_mask) != 0u) {
            const uint32_t wm_lo = __ppu_read_firstlane((tid_wg >> 5) & 1);
            const uint32_t pair_mask = __ppu_read_firstlane((need_scale_mask >> (wm_lo * 8)) & 0x00ff00ffu);
            const int r0 = wm_lo * 16 + ((tid_wg & 31) >> 2);
            auto rc_lo = make_tensor(rO_lo.data(), flashmla::dsa::hs64::hs64_convert_layout_acc_rowcol<Base512>(rO_lo.layout()));
            auto scale_row_pk2 = [&](auto& rc, auto m_c, float2 s2) {
                constexpr int m = decltype(m_c)::value;
                #pragma unroll
                for (int n = 0; n < 16; n += 2) {
                    const float2 v = __fmul2_rn(float2{rc(m, n), rc(m, n + 1)}, s2);
                    rc(m, n) = v.x; rc(m, n + 1) = v.y;
                }
            };
            if (__ppu_read_firstlane((pair_mask & 0xffu) != 0u)) {
                const float2 s0 = {sScale_stage[r0],     sScale_stage[r0]};
                const float2 s1 = {sScale_stage[r0 + 8], sScale_stage[r0 + 8]};
                scale_row_pk2(rc_lo, Int<0>{}, s0);
                scale_row_pk2(rc_lo, Int<1>{}, s1);
            }
            if (__ppu_read_firstlane((pair_mask >> 16) != 0u)) {
                const float2 s2 = {sScale_stage[r0 + 32], sScale_stage[r0 + 32]};
                const float2 s3 = {sScale_stage[r0 + 40], sScale_stage[r0 + 40]};
                scale_row_pk2(rc_lo, Int<2>{}, s2);
                scale_row_pk2(rc_lo, Int<3>{}, s3);
            }
        }
    }

    cute::for_each(cute::make_int_sequence<4>{}, [&](auto k){
        constexpr int ki = decltype(k)::value;
        if constexpr(ki > 0) {load_p(k);load_v(k);}
        cute::gemm(mma, prob[ki & 1](_, _, _0{}), val[0](_, _, _0{}), rO_lo);
    });
}

template <int HEAD_DIM, bool FUSED, bool ENABLE_NORM, bool PER_TOKEN_SCALE, int H_Q_STATIC>
struct alignas(8192) CarryPlan {
    static_assert(HEAD_DIM == 512 || HEAD_DIM == 576);
    static constexpr uint32_t kBankElems  = 64u * HEAD_DIM;
    static constexpr uint32_t kBankStride = kBankElems * sizeof(InputT);
    static constexpr uint32_t kSPBase     = kBankStride+32768;
    static constexpr int kHeadDim = HEAD_DIM;

    cute::array_aligned<InputT, kBankElems+16384, 8192> bank;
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
using Plan=CarryPlan<512,false,false,false,H>;
static_assert(sizeof(Plan)==120*1024);
static_assert(offsetof(Plan,sP)==98304);
__global__ void carry(__grid_constant__ const WipcParams params) {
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
    // KV0 occupies [0,64) KiB. Before KV1 overwrites [32,64), every warp
    // saves its PV fragments for that half. KV1 then occupies [32,96).
    // The barrier inside kv() must follow preserve() and precede the copy.
    auto kv=[&](int b){
        barrier();
        issue_kv_from_idx<512,false,1>(params,dst,0,b*32768,smem.sValid[b],&smem.sHasInvalid[b],tid,ids[b]);
        FLASH_MLA_PIPE_WAIT_PRIOR(0);
        barrier();
    };
    TiledMmaPV pv;
    auto v0hi=make_sV_half(32768);
    auto seedv=local_tile(v0hi,Shape<_256,_16>{},Coord<_0,_0>{});
    using VTile=decltype(pv.get_slice(tid).partition_fragment_B(seedv));
    cute::array<VTile,4> kept;
    auto preserve=[&](){
        auto cp=make_tiled_copy_B(SmemCopyAtomVtU16{},pv);
        auto th=cp.get_thread_slice(__ppu_read_firstlane(tid/32)*32);
        auto src=th.partition_S(make_mix_tensor_like(v0hi));
        cute::for_each(cute::make_int_sequence<4>{},[&](auto k){
            constexpr int i=decltype(k)::value;
            auto d=th.retile_D(kept[i]);
            cute::copy(cp,src(_,_,Int<i>{}),d(_,_,_0{}));
        });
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
            if(b==1) preserve();
            kv(b);
            Tensor rp=partition_fragment_C(mma,Shape<_64,_64>{});
            cute::clear(rp);
            wg0_qk_full_regQ<512,0,1>(rq,b*32768,rp,tid,false);
            wg0_online_softmax_lazy8_fast<p_base,false,true>(rp,smem.sValid[b],smem.sHasInvalid[b],
                smem,b,scale,tid,m,truth,den,exact,scale,scale);
        }
        wg0_finalize_stats_direct<H>(params,r,head,0,smem,tid,m,truth,den);
    }
    TiledMmaPV mma;

    barrier();

    {
        Tensor tmp=partition_fragment_C(mma,Shape<_64,_256>{});
        cute::fill(tmp,0.f);
        auto cp=make_tiled_copy_A(SmemCopyAtomPU16{},pv);
        auto th=cp.get_thread_slice(((tid/32)&1)*32);
        auto sp=make_sP_buf(p_base);
        auto src=th.partition_S(make_mix_tensor_like(sp));
        auto seed=local_tile(sp,Shape<_64,_16>{},Coord<_0,_0>{});
        auto prob=pv.get_slice(tid).partition_fragment_A(seed);
        cute::for_each(cute::make_int_sequence<4>{},[&](auto k){
            constexpr int i=decltype(k)::value;
            auto d=th.retile_D(prob);
            cute::copy(cp,src(_,_,Int<i>{}),d(_,_,_0{}));
            cute::gemm(pv,prob(_,_,_0{}),kept[i](_,_,_0{}),tmp);
        });
        pv_half<true>(p_base+kSPStride,64*1024,smem.sScale[1],smem.sNeedScale[1],tmp,tid);
        wg1_store_bf16_half<H>(tmp,256,0,smem,params,r,head,tid);
    }
    {
        Tensor tmp=partition_fragment_C(mma,Shape<_64,_256>{});
        cute::fill(tmp,0.f);
        pv_half<false>(p_base,0*1024,smem.sScale[0],0u,tmp,tid);
        pv_half<true>(p_base+kSPStride,32*1024,smem.sScale[1],smem.sNeedScale[1],tmp,tid);
        wg1_store_bf16_half<H>(tmp,0,0,smem,params,r,head,tid);
    }

#endif
}
}

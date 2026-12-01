/*
 * DSA prefill cache: persistent-ready mainloop (explicit coordinates).
 *
 * ISOLATION NOTE (2026-08-01): the upstream FlashMLA kernels under
 * csrc/sm90/decode/sparse_fp8/ and csrc/smxx/decode/combine/ are NOT
 * modified. This file is a derived copy of the devfunc body of
 * csrc/sm90/decode/sparse_fp8/splitkv_mla.cuh, rewritten to take explicit
 * coordinates instead of reading blockIdx so the persistent executor can call
 * it once per (round, query-range) task. Every query consumes its complete
 * 2048-entry TopK. Attention math, WGMMA shapes,
 * and barrier semantics remain derived from the original; numerical output is
 * checked against the original flash_mla_with_kvcache path.
 *
 * Types and helpers (SharedMemoryPlan, TmaParams, store_o, scale_softmax,
 * gemm wrappers, NamedBarrier...) are reused by include from the untouched
 * upstream headers; only the kernel body is copied and adapted here.
 */

#pragma once

#include "sm90/dsa_cache/common.cuh"
#include "sm90/dsa_cache/prefill/descriptors.cuh"
#include "params.h"

#include "sm90/decode/sparse_fp8/components/dequant.h"
#include "sm90/decode/sparse_fp8/components/helpers.h"
#include "sm90/decode/sparse_fp8/config.h"

#include <cuda_fp8.h>
#include <math_constants.h>
#include <cutlass/barrier.h>
#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>

#include <kerutils/kerutils.cuh>

#include "flashmla_utils.h"

using namespace cute;

namespace sm90::dsa_cache::prefill {

using namespace sm90::decode::sparse_fp8;  // helpers/types from the untouched upstream headers
using cutlass::arch::NamedBarrier;
using cutlass::arch::fence_view_async_shared;
using fp8_e8m0 = __nv_fp8_e8m0;  // splitkv_mla.cuh:25

// Copied from splitkv_mla.cuh:22 (kept local to avoid including the upstream
// kernel header; value must stay identical).
static constexpr float MAX_INIT_VAL = -1e30;  // Prevent (-inf) - (-inf) = nan

// Copied from splitkv_mla.cuh:32-84 (same rationale).
template<typename Tensor0, typename Tensor1, typename Tensor2>
__forceinline__ __device__ void scale_softmax(
    Tensor0 &rP,
    Tensor1 &rS,
    Tensor2 &rO,
    float scale_softmax_log2,
    float sScale[],
    float rM[2],
    float rL[2],
    bool is_kv_valid[],
    int block_idx,
    int idx_in_warpgroup
) {
    float scale_for_olds[2];
    CUTE_UNROLL
    for (int local_row_idx = 0; local_row_idx < 2; ++local_row_idx) {
        Tensor cur_rP = flatten(rP(make_coord(_, local_row_idx, _), _, _));
        Tensor cur_rS = flatten(rS(make_coord(_, local_row_idx, _), _, _));
        Tensor cur_rO = flatten(rO(make_coord(_, local_row_idx, _), _, _));

        float cur_max = -INFINITY;
        CUTE_UNROLL
        for (int i = 0; i < size(cur_rP); ++i) {
            if (!is_kv_valid[(i&1)+(i/2)*8+(idx_in_warpgroup%4)*2])
                cur_rP(i) = -INFINITY;
            cur_max = max(cur_max, cur_rP(i));
        }
        cur_max = max(cur_max, __shfl_xor_sync(0xffffffff, cur_max, 1));
        cur_max = max(cur_max, __shfl_xor_sync(0xffffffff, cur_max, 2));

        cur_max *= scale_softmax_log2;
        float old_max = rM[local_row_idx];
        rM[local_row_idx] = max(cur_max, old_max);
        float scale_for_old = exp2f(old_max - rM[local_row_idx]);
        scale_for_olds[local_row_idx] = scale_for_old;

        CUTE_UNROLL
        for (int i = 0; i < size(cur_rO); ++i) {
            cur_rO(i) *= scale_for_old;
        }

        float cur_sum = 0;
        CUTE_UNROLL
        for (int i = 0; i < size(cur_rP); ++i) {
            cur_rP(i) = exp2f(cur_rP(i)*scale_softmax_log2 - rM[local_row_idx]);
            cur_rS(i) = (bf16)cur_rP(i);
            cur_sum += cur_rP(i);
        }

        rL[local_row_idx] = rL[local_row_idx]*scale_for_old + cur_sum;
    }
    if (idx_in_warpgroup%4 == 0)
        *(float2*)(sScale + 2*(idx_in_warpgroup/4)) = *(float2*)(scale_for_olds);
}

// Compact, loop-invariant V3.2 parameters. The generic decode structure also
// carries MODEL1, extra-KV, topk-length, and sink fields which this executor
// cannot consume.
struct SparsePrefillAttentionParams {
    int topk;
    float sm_scale_div_log2;
    const int *indices;
    bf16 *out;
    float *lse;
};

template<int NUM_HEADS, bool UseRowIds = false, typename TMAParams>
__device__ void sparse_prefill_attention(
    const SparsePrefillAttentionParams &params,
    const int *row_ids,
    bf16 *active_kv,
    int num_rows,
    int global_row_begin,
    const DecodingSchedMeta sched_meta,
    const TMAParams &tma_params,
    int head_block_idx, int s_q_idx) {
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)) || (defined(__CLION_IDE__) || defined(__VSCODE_IDE__))
    using KT = sm90::decode::sparse_fp8::KernelTemplate<ModelType::V32, NUM_HEADS>;
    static constexpr int kOutputRowElements =
        NUM_HEADS * KT::HEAD_DIM_V;

    const int idx_in_cluster = KT::CLUSTER_SIZE == 1 ? 0 : head_block_idx % 2;
    const int warpgroup_idx = cutlass::canonical_warp_group_idx();
    const int idx_in_warpgroup = threadIdx.x % 128;
    const int warp_idx = cutlass::canonical_warp_idx_sync();

    auto g_row_of = [&](int batch_idx) {
        const int execution_row = global_row_begin + batch_idx;
        if constexpr (UseRowIds) {
            return __ldg(row_ids + execution_row);
        } else {
            return execution_row;
        }
    };

    // Define shared tensors
    extern __shared__ char wksp_buf[];
    typename KT::SharedMemoryPlan &plan = *reinterpret_cast<typename KT::SharedMemoryPlan*>(wksp_buf);
    Tensor sQ = make_tensor(make_smem_ptr(plan.q.data()), typename KT::SmemLayoutQ{});
    Tensor sOBuf = make_tensor(make_smem_ptr(plan.u.oBuf.data()), typename KT::SmemLayoutOBuf{});
    Tensor sOAccumBuf = make_tensor(make_smem_ptr(plan.u.oAccumBuf.data()), typename KT::SmemLayoutOAccumBuf{});
    Tensor sS = make_tensor(make_smem_ptr(plan.s.data()), typename KT::SmemLayoutS{});
    float* sM = plan.sM;
    float* sL = plan.sL;
    float* sScale = plan.sScale;

    // Empty partition: return before any barrier init. All CTAs of a task
    // observe the same sched_meta, so skipping the cluster protocol together
    // is safe (the executor caller also skips the task).
    if (sched_meta.begin_req_idx >= num_rows) return;

    // Prefetch TMA descriptors
    if (warp_idx == 0 && elect_one_sync()) {
        cute::prefetch_tma_descriptor(tma_params.tma_Q.get_tma_descriptor());
        cute::prefetch_tma_descriptor(&tma_params.tensor_map_o);
    }

    // Initialize TMA barriers (fresh per task invocation; the original kernel
    // initializes once per launch, the executor once per task)
    if (warp_idx == 0 && elect_one_sync()) {
        plan.bar_q.init(1);
        if constexpr (KT::CLUSTER_SIZE == 2) {
            CUTE_UNROLL
            for (int i = 0; i < KT::NUM_K_BUFS; ++i) {
                plan.bar_k_local_ready[i].init(128);
                plan.bar_k_remote_ready[i].init(1);
                plan.bar_k_avail[i].init(4);
            }
        } else {
            CUTE_UNROLL
            for (int i = 0; i < KT::NUM_K_BUFS; ++i) {
                plan.bar_k_local_ready[i].init(128);
                plan.bar_k_avail[i].init(256);
            }
        }
        cutlass::arch::fence_barrier_init();
    }
    ku::barrier_cluster_arrive_relaxed();

    int bar_phase_k = 0; // Don't use array here to prevent using local memory

    if (warp_idx == 0 && elect_one_sync()) {
        Tensor gQ = flat_divide(
            tma_params.tma_Q.get_tma_tensor(tma_params.shape_Q)(_, _, s_q_idx, g_row_of(sched_meta.begin_req_idx)),
            Tile<Int<KT::BLOCK_M>, Int<KT::HEAD_DIM_K>>{}
        )(_, _, head_block_idx, _0{});
        launch_tma_copy(tma_params.tma_Q, gQ, sQ, plan.bar_q, TMA::CacheHintSm90::EVICT_FIRST);
        plan.bar_q.arrive_and_expect_tx(KT::BLOCK_M*KT::HEAD_DIM_K*sizeof(bf16));
    }

    ku::barrier_cluster_wait_acquire();

    struct MainloopArgs {
        int start_block_idx, end_block_idx;
    };
    auto get_cur_req_info = [&](int) -> MainloopArgs {
        return {0, params.topk / KT::TOPK_BLOCK_SIZE};
    };

    if (warpgroup_idx == 0) {
        cutlass::arch::warpgroup_reg_alloc<192>();

        auto tiled_mma_QK = typename KT::TiledMMA_QK{};
        auto thr_mma_QK = tiled_mma_QK.get_slice(idx_in_warpgroup);
        auto tiled_mma_PV = typename KT::TiledMMA_PV_LocalP{};
        auto thr_mma_PV = tiled_mma_PV.get_slice(idx_in_warpgroup);

        float rL[2], rM[2];
        Tensor rO = partition_fragment_C(typename KT::TiledMMA_PV_LocalP{}, Shape<Int<KT::BLOCK_M>, Int<KT::HEAD_DIM_V/2>>{});
        Tensor rP = partition_fragment_C(typename KT::TiledMMA_QK{}, Shape<Int<KT::BLOCK_M>, Int<KT::TOPK_BLOCK_SIZE>>{});
        Tensor rS = make_tensor<bf16>(partition_shape_A(typename KT::TiledMMA_PV_LocalP{}, Shape<Int<KT::BLOCK_M>, Int<KT::TOPK_BLOCK_SIZE>>{}));

        float rAttn_sink[2] = {-CUDART_INF_F, -CUDART_INF_F};

        #pragma unroll 1
        for (int batch_idx = sched_meta.begin_req_idx; batch_idx <= sched_meta.end_req_idx; ++batch_idx) {
            MainloopArgs args = get_cur_req_info(batch_idx);

            rL[0] = rL[1] = 0.0f;
            rM[0] = rM[1] = MAX_INIT_VAL;
            cute::fill(rO, 0.);

            // Wait for Q
            plan.bar_q.wait((sched_meta.begin_req_idx-batch_idx)&1);

            CUTE_NO_UNROLL
            for (int block_idx = args.start_block_idx; block_idx < args.end_block_idx; block_idx++) {
                int buf_idx = (block_idx-args.start_block_idx) % KT::NUM_K_BUFS;
                Tensor sK = make_tensor(make_smem_ptr(plan.u.k[buf_idx].data()), typename KT::SmemLayoutK{});
                Tensor sV = make_tensor(make_smem_ptr(plan.u.k[buf_idx].data()), typename KT::SmemLayoutHalfV{});

                // Wait, issue WGMMA
                plan.bar_k_local_ready[buf_idx].wait(bar_phase_k>>buf_idx&1);
                if constexpr (KT::CLUSTER_SIZE == 2) {
                    plan.bar_k_remote_ready[buf_idx].wait(bar_phase_k>>buf_idx&1);
                }

                gemm<true, -1>(
                    tiled_mma_QK,
                    thr_mma_QK.partition_fragment_A(sQ),
                    thr_mma_QK.partition_fragment_B(sK),
                    rP
                );

                bar_phase_k ^= 1<<buf_idx;

                cute::warpgroup_wait<0>();

                // Calculate S = softmax(mask(scale(P)))
                if (block_idx != args.start_block_idx)
                    NamedBarrier::arrive_and_wait(256, KT::NamedBarriers::sScale_and_sS_free);  // Make sure that sScale and sS is free

                // Since in our case KT::TOPK_BLOCK_SIZE == KT::BLOCK_M, so we only need to do OOB checking for the last 2 blocks
                scale_softmax(rP, rS, rO, params.sm_scale_div_log2, sScale, rM, rL, plan.is_kv_valid[buf_idx], block_idx, idx_in_warpgroup);

                // Store S into shared, inform warpgroup 1
                KT::save_rPb_to_sP(rS, sS, idx_in_warpgroup);
                fence_view_async_shared();

                // Issue O += S @ V
                gemm<false, -1>(
                    tiled_mma_PV,
                    rS,
                    thr_mma_PV.partition_fragment_B(sV),
                    rO
                );

                NamedBarrier::arrive(256, KT::NamedBarriers::sScale_and_sS_ready);

                cute::warpgroup_wait<0>();

                if constexpr (KT::CLUSTER_SIZE == 2) {
                    plan.bar_k_avail[buf_idx].arrive(0, idx_in_warpgroup == 32);
                    plan.bar_k_avail[buf_idx].arrive(1, idx_in_warpgroup == 64);
                } else {
                    plan.bar_k_avail[buf_idx].arrive();
                }
            }

            // Copy the next q
            if (threadIdx.x/32 == 0 && elect_one_sync()) {
                if (batch_idx != sched_meta.end_req_idx) {
                    Tensor gQ = flat_divide(
                        tma_params.tma_Q.get_tma_tensor(tma_params.shape_Q)(_, _, s_q_idx, g_row_of(batch_idx+1)),
                        Tile<Int<KT::BLOCK_M>, Int<KT::HEAD_DIM_K>>{}
                    )(_, _, head_block_idx, _0{});
                    launch_tma_copy(tma_params.tma_Q, gQ, sQ, plan.bar_q, TMA::CacheHintSm90::EVICT_FIRST);
                    plan.bar_q.arrive_and_expect_tx(KT::BLOCK_M*KT::HEAD_DIM_K*sizeof(bf16));
                }
                // The adapted main does not use a PDL trigger. This dedicated
                // Prefill path always writes final output directly.
            }

            // Synchronize L and M across warpgroups
            rL[0] += __shfl_xor_sync(0xffffffff, rL[0], 1);
            rL[0] += __shfl_xor_sync(0xffffffff, rL[0], 2);

            rL[1] += __shfl_xor_sync(0xffffffff, rL[1], 1);
            rL[1] += __shfl_xor_sync(0xffffffff, rL[1], 2);

            if (idx_in_warpgroup%4 == 0) {
                CUTE_UNROLL
                for (int i = 0; i < 2; ++i) {
                    int row = get_AorC_row_idx(i, idx_in_warpgroup);
                    sL[row] = rL[i];
                    sM[row] = rM[i];
                }
            }

            float o_scales[2];
            CUTE_UNROLL
            for (int i = 0; i < 2; ++i) {
                o_scales[i] = rL[i] == 0.0f ? 0.0f :
                    __fdividef(1.0f, rL[i] + exp2f(rAttn_sink[i] - rM[i]));
                if (idx_in_warpgroup%4 == 0) {
                    int row = get_AorC_row_idx(i, idx_in_warpgroup);
                    plan.sOScale[row] = o_scales[i];
                }
            }

            // This is a synchronization point for warpgroup 0/1.
            // Warpgroup 0 should wait wg 1 for oBuf/oAccumBuf (overlapped with k) to be free
            // Warpgroup 1 should wait wg 0 for sL to be ready
            NamedBarrier::arrive_and_wait(256, KT::NamedBarriers::oBuf_free_and_sL_ready);

            CUTE_UNROLL
            for (int i = 0; i < 2; ++i)
                rL[i] = rL[i] == 0.0f ? 1.0f : rL[i];

            int start_head_idx = head_block_idx*KT::BLOCK_M;
            int num_valid_seq_q = min(NUM_HEADS - start_head_idx, KT::BLOCK_M);
            bf16* o_ptr = params.out +
                g_row_of(batch_idx) * kOutputRowElements +
                start_head_idx * KT::HEAD_DIM_V;
            Tensor gO = make_tensor(make_gmem_ptr(o_ptr), make_layout(
                Shape<Int<KT::BLOCK_M>, Int<KT::HEAD_DIM_V>>{},
                make_stride(Int<KT::HEAD_DIM_V>{}, _1{})
            ));
            float* gSoftmaxLse = params.lse +
                g_row_of(batch_idx) * NUM_HEADS + start_head_idx;

            KT::template store_o<true>(rO, gO, sOBuf, sOAccumBuf, plan, o_scales, tma_params, g_row_of(batch_idx), s_q_idx, head_block_idx, num_valid_seq_q, warpgroup_idx, idx_in_warpgroup);

            int i = threadIdx.x;
            if (i < num_valid_seq_q) {
                float cur_L = sL[i];
                gSoftmaxLse[i] = cur_L == 0.0f ? INFINITY : logf(cur_L) + sM[i] / (float)M_LOG2E;
            }

            cute::tma_store_wait<0>();

            KT::sync_all_threads_in_cluster();
        }
    } else if (warpgroup_idx == 1) {
        cutlass::arch::warpgroup_reg_dealloc<160>();

        auto tiled_mma_PV = typename KT::TiledMMA_PV_RemoteP{};
        auto thr_mma_PV = tiled_mma_PV.get_slice(idx_in_warpgroup);
        Tensor rO = partition_fragment_C(tiled_mma_PV, Shape<Int<KT::BLOCK_M>, Int<KT::HEAD_DIM_V/2>>{});

        #pragma unroll 1
        for (int batch_idx = sched_meta.begin_req_idx; batch_idx <= sched_meta.end_req_idx; ++batch_idx) {
            MainloopArgs args = get_cur_req_info(batch_idx);
            cute::fill(rO, 0.);

            CUTE_NO_UNROLL
            for (int block_idx = args.start_block_idx; block_idx < args.end_block_idx; block_idx++) {
                int buf_idx = (block_idx-args.start_block_idx) % KT::NUM_K_BUFS;
                Tensor sV = make_tensor(make_smem_ptr(plan.u.k[buf_idx].data() + (typename KT::SmemLayoutV{})(_256{}, _0{})), typename KT::SmemLayoutHalfV{});

                // Wait for S and sScale
                NamedBarrier::arrive_and_wait(256, KT::NamedBarriers::sScale_and_sS_ready);

                // Scale O
                float cur_scales[2];
                *(float2*)cur_scales = *(float2*)(sScale + (idx_in_warpgroup/4)*2);
                CUTE_UNROLL
                for (int local_row_idx = 0; local_row_idx < 2; ++local_row_idx) {
                    Tensor cur_rO = flatten(rO(make_coord(_, local_row_idx, _), _, _));
                    CUTE_UNROLL
                    for (int i = 0; i < size(cur_rO); ++i) {
                        cur_rO(i) *= cur_scales[local_row_idx];
                    }
                }

                // Issue O += S @ V, and wait
                gemm<false, -1>(
                    tiled_mma_PV,
                    thr_mma_PV.partition_fragment_A(sS),
                    thr_mma_PV.partition_fragment_B(sV),
                    rO
                );
                cute::warpgroup_wait<0>();

                if constexpr (KT::CLUSTER_SIZE == 2) {
                    plan.bar_k_avail[buf_idx].arrive(0, idx_in_warpgroup == 32);
                    plan.bar_k_avail[buf_idx].arrive(1, idx_in_warpgroup == 64);
                } else {
                    plan.bar_k_avail[buf_idx].arrive();
                }

                if (block_idx != args.end_block_idx-1)
                    NamedBarrier::arrive(256, KT::NamedBarriers::sScale_and_sS_free);   // Tell WG0 that sScale and sS are available
            }

            NamedBarrier::arrive_and_wait(256, KT::NamedBarriers::oBuf_free_and_sL_ready);

            float o_scales[2];
            CUTE_UNROLL
            for (int i = 0; i < 2; ++i) {
                int row = get_AorC_row_idx(i, idx_in_warpgroup);
                o_scales[i] = plan.sOScale[row];
            }

            int start_head_idx = head_block_idx*KT::BLOCK_M;
            int num_valid_seq_q = min(NUM_HEADS - start_head_idx, KT::BLOCK_M);
            bf16* o_ptr = params.out +
                g_row_of(batch_idx) * kOutputRowElements +
                start_head_idx * KT::HEAD_DIM_V;
            Tensor gO = make_tensor(make_gmem_ptr(o_ptr), make_layout(
                Shape<Int<KT::BLOCK_M>, Int<KT::HEAD_DIM_V>>{},
                make_stride(Int<KT::HEAD_DIM_V>{}, _1{})
            ));

            KT::template store_o<true>(rO, gO, sOBuf, sOAccumBuf, plan, o_scales, tma_params, g_row_of(batch_idx), s_q_idx, head_block_idx, num_valid_seq_q, warpgroup_idx, idx_in_warpgroup);

            cute::tma_store_wait<0>();

            KT::sync_all_threads_in_cluster();
        }
    } else {
        // Producer warpgroup
        cutlass::arch::warpgroup_reg_dealloc<152>();

        static_assert(KT::CLUSTER_SIZE == 1 || KT::CLUSTER_SIZE == 2);
        static constexpr int NUM_TOKENS_PER_THREAD = KT::CLUSTER_SIZE == 1 ? 2 : 1;
        static constexpr int NUM_TOKENS_PER_ROUND = 32; // If head is 128, each CTA is responsible for dequantizing 32 tokens (1 rounds); if head is 64, each CTA is responsible for dequantizing 64 tokens (2 rounds)
        int warp_idx = __shfl_sync(0xffffffff, idx_in_warpgroup / 32, 0);
        int lane_idx = idx_in_warpgroup % 32;
        int my_token_idx_base = warp_idx*8 + lane_idx%8;

        CUTE_NO_UNROLL
        for (int batch_idx = sched_meta.begin_req_idx; batch_idx <= sched_meta.end_req_idx; ++batch_idx) {
            MainloopArgs args = get_cur_req_info(batch_idx);
            const int* gIndices =
                params.indices + g_row_of(batch_idx) * params.topk;

            int nxt_token_indexs[NUM_TOKENS_PER_THREAD];
            CUTE_UNROLL
            for (int round = 0; round < NUM_TOKENS_PER_THREAD; ++round) {
                nxt_token_indexs[round] = __ldg(gIndices + args.start_block_idx*KT::TOPK_BLOCK_SIZE + idx_in_cluster*(KT::TOPK_BLOCK_SIZE/2) + round*NUM_TOKENS_PER_ROUND + my_token_idx_base);
            }

            auto process_one_block = [&](int block_idx) {
                int buf_idx = (block_idx-args.start_block_idx) % KT::NUM_K_BUFS;

                const int* indices_base = gIndices + block_idx*KT::TOPK_BLOCK_SIZE;
                transac_bar_t* peer_bar_k_remote_ready = get_peer_addr(&(plan.bar_k_remote_ready[buf_idx]));

                CUTE_UNROLL
                for (int round = 0; round < NUM_TOKENS_PER_THREAD; ++round) {
                    int my_token_idx = my_token_idx_base + round*NUM_TOKENS_PER_ROUND;
                    bf16* sK_nope_base = plan.u.k[buf_idx].data() + (idx_in_cluster*(KT::TOPK_BLOCK_SIZE/2) + my_token_idx)*8 + ((lane_idx/8)*16)*KT::TOPK_BLOCK_SIZE;
                    bf16* sK_nope_peer_base = get_peer_addr(sK_nope_base);

                    // Get prefetched token index
                    int token_index = nxt_token_indexs[round];
                    if (block_idx + 1 != args.end_block_idx)
                        nxt_token_indexs[round] = __ldg(gIndices + (block_idx+1)*KT::TOPK_BLOCK_SIZE + idx_in_cluster*(KT::TOPK_BLOCK_SIZE/2) + my_token_idx);

                    const int safe_slot = token_index < 0 ? 0 : token_index;
                    fp8* k_ptr = reinterpret_cast<fp8*>(active_kv);
                    fp8* gK_base =
                        k_ptr + static_cast<size_t>(safe_slot) * kPackedKvBytes;
                    bf16 scales[KT::NUM_SCALES];
                    static_assert(KT::NUM_SCALES == 4);
                    float scales_float[KT::NUM_SCALES];
                    *(float4*)(scales_float) = load_128b_from_gmem<float4, L1CacheHint::EVICT_LAST, L2PrefetchHint::B128>((float*)(gK_base+KT::HEAD_DIM_NOPE));
                    CUTE_UNROLL
                    for (int i = 0; i < KT::NUM_SCALES; ++i) {
                        scales[i] = (bf16)scales_float[i];
                    }

                    // Wait for the nope buffer to be available
                    if (round == 0) {
                        plan.bar_k_avail[buf_idx].wait((bar_phase_k>>buf_idx&1)^1);
                    }

                    if (KT::CLUSTER_SIZE == 2 && round == 0 && idx_in_warpgroup == 0) {
                        plan.bar_k_remote_ready[buf_idx].arrive_and_expect_tx((KT::TOPK_BLOCK_SIZE/2)*(KT::HEAD_DIM_NOPE+KT::HEAD_DIM_ROPE)*sizeof(bf16));
                    }

                    // Collectively copy from global memory and dequant
                    // For more detail about the layout of K/V, please refer to comments in flash_mla_interface.py

                    fp8* gK_nope = gK_base + (lane_idx/8)*16;
                    if (token_index == -1) {
                        CUTE_UNROLL
                        for (int i = 0; i < KT::NUM_SCALES; ++i)
                            scales[i] = (bf16)0.0f;
                    }
                    CUTE_UNROLL
                    for (int dim_idx = 0; dim_idx < KT::HEAD_DIM_NOPE/64; dim_idx += 1) {
                        fp8x16 cur_fp8x16 = load_128b_from_gmem<fp8x16, L1CacheHint::EVICT_LAST, L2PrefetchHint::B256>(gK_nope + dim_idx*64);   // We use EVICT_LAST here since gK_base may not be aligned to 32B (for V3.2) and the performance is the best among all cache hints (for MODEL1)
                        bf16 scale = scales[dim_idx/2];
                        auto dequant_and_save_bf16x8 = [&](const fp8x8 &data, int offset) {
                            int smem_offset = (dim_idx*64 + offset) * KT::TOPK_BLOCK_SIZE;
                            bf16x8 cur_bf16x8 = cvt_fp8x8_bf16x8(data, __bfloat162bfloat162(*(__nv_bfloat16*)(&scale)));
                            *(__int128_t*)(sK_nope_base + smem_offset) = *(__int128_t*)&cur_bf16x8;
                            if constexpr (KT::CLUSTER_SIZE == 2) {
                                st_async_128b(sK_nope_peer_base + smem_offset, cur_bf16x8, peer_bar_k_remote_ready);
                            }
                        };
                        if (token_index == -1)
                            *(uint128_t*)(&cur_fp8x16) = uint128_t();
                        dequant_and_save_bf16x8(cur_fp8x16.lo, 0);
                        dequant_and_save_bf16x8(cur_fp8x16.hi, 8);
                    }

                    bf16* gK_rope = (bf16*)(gK_base+KT::HEAD_DIM_NOPE+KT::NUM_SCALES*sizeof(float)) + (lane_idx/8)*8;
                    bf16* sK_rope_base = plan.u.k[buf_idx].data() + (idx_in_cluster*(KT::TOPK_BLOCK_SIZE/2) + my_token_idx)*8 + ((lane_idx/8)*8)*KT::TOPK_BLOCK_SIZE;
                    bf16* sK_rope_peer_base = get_peer_addr(sK_rope_base);

                    CUTE_UNROLL
                    for (int dim_idx = 0; dim_idx < KT::HEAD_DIM_ROPE/32; dim_idx += 1) {
                        bf16x8 cur_bf16x8 = load_128b_from_gmem<bf16x8, L1CacheHint::EVICT_LAST, L2PrefetchHint::B128>(gK_rope + dim_idx*32);
                        // V3.2 does not mask the RoPE part for invalid indices
                        // because it is not involved in the SV GEMM.
                        int smem_offset = (KT::HEAD_DIM_NOPE + dim_idx*32) * KT::TOPK_BLOCK_SIZE;
                        *(__int128_t*)(sK_rope_base + smem_offset) = *(__int128_t*)&cur_bf16x8;
                        if constexpr (KT::CLUSTER_SIZE == 2) {
                            st_async_128b(sK_rope_peer_base + smem_offset, cur_bf16x8, peer_bar_k_remote_ready);
                        }
                    }
                }

                fence_view_async_shared();

                if (idx_in_warpgroup < 32) {
                    // We put this after fence_view_async_shared() since this won't be read by async proxy
                    auto is_index_valid = [&](int index) -> bool {
                        return index != -1;
                    };
                    int2 indices = __ldg((int2*)(indices_base + lane_idx*2));
                    *(char2*)(&plan.is_kv_valid[buf_idx][lane_idx*2]) = {
                        is_index_valid(indices.x),
                        is_index_valid(indices.y)
                    };
                }

                // Signal the barrier
                plan.bar_k_local_ready[buf_idx].arrive();
                bar_phase_k ^= 1 << buf_idx;
            };

            CUTE_NO_UNROLL
            for (int block_idx = args.start_block_idx; block_idx < args.end_block_idx; ++block_idx) {
                process_one_block(block_idx);
            }

            KT::sync_all_threads_in_cluster();
        }
    }
#else
    if (cute::thread0()) {
        CUTE_INVALID_CONTROL_PATH("This kernel only supports sm90");
    }
#endif
}

inline constexpr int kDualBankExecThreads = 384;

template<int NUM_HEADS>
struct DualBankGeometry {
    using KT = sm90::decode::sparse_fp8::KernelTemplate<ModelType::V32, NUM_HEADS>;
    static constexpr int kClusterSize = NUM_HEADS / 64;
    static constexpr int kMainClusters = 104 / kClusterSize;
    static constexpr int kPrepClusters = 10 / kClusterSize;
    static constexpr int kResidentClusters = kMainClusters + kPrepClusters;
    static_assert(KT::CLUSTER_SIZE == kClusterSize);
};

struct alignas(128) DualBankPhaseState {
    uint32_t arrival;
    uint32_t epoch;
    uint32_t kv_prepare_cursors[2];
    uint32_t padding[28];
};
static_assert(sizeof(DualBankPhaseState) == 128);

template<typename KT>
__device__ __forceinline__ void dual_bank_phase_barrier(
    DualBankPhaseState* state,
    uint32_t next_epoch,
    int num_clusters,
    int rank,
    int reset_prep_slot) {
    KT::sync_all_threads_in_cluster();
    if (rank == 0 && threadIdx.x == 0) {
        uint32_t ticket;
        const uint32_t one = 1;
        asm volatile(
            "atom.add.acq_rel.gpu.u32 %0, [%1], %2;"
            : "=r"(ticket)
            : "l"(&state->arrival), "r"(one)
            : "memory");
        if (ticket + 1 == static_cast<uint32_t>(num_clusters)) {
            state->arrival = 0;
            if (reset_prep_slot >= 0) {
                state->kv_prepare_cursors[reset_prep_slot] = 0;
            }
            asm volatile(
                "st.release.gpu.u32 [%0], %1;"
                :
                : "l"(&state->epoch), "r"(next_epoch)
                : "memory");
        } else {
            uint32_t observed;
            do {
                asm volatile(
                    "ld.acquire.gpu.u32 %0, [%1];"
                    : "=r"(observed)
                    : "l"(&state->epoch)
                    : "memory");
                if (observed >= next_epoch) {
                    break;
                }
                __nanosleep(64);
            } while (true);
        }
    }
    KT::sync_all_threads_in_cluster();
}

// 656B = 512B (32 lanes x 16B) + 144B (9 lanes x 16B).
__device__ __forceinline__ void copy_packed_row(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    int lane) {
    const uint4 v0 = *reinterpret_cast<const uint4*>(src + lane * 16);
    uint4 v1;
    if (lane < 9) {
        v1 = *reinterpret_cast<const uint4*>(src + 512 + lane * 16);
    }
    *reinterpret_cast<uint4*>(dst + lane * 16) = v0;
    if (lane < 9) {
        *reinterpret_cast<uint4*>(dst + 512 + lane * 16) = v1;
    }
}

constexpr uint32_t kWarpsPerExecCta = kDualBankExecThreads / 32;
constexpr uint32_t kDescriptorsPerWarpClaim = 8;
constexpr uint32_t kQueueClaimSize =
    kWarpsPerExecCta * kDescriptorsPerWarpClaim;  // 96 contiguous descriptors

// 128-byte aligned static SMEM so `extern __shared__ char wksp_buf[]`
// (TMA / WGMMA swizzle layouts) stays 128-byte aligned after static SMEM.
struct alignas(128) ExecSharedState {
    uint32_t prep_base[2];
    uint8_t padding[128 - 2 * sizeof(uint32_t)];
};
static_assert(sizeof(ExecSharedState) == 128);

struct PrefillExecutorParams {
    SparsePrefillAttentionParams attention;
    int num_requests;
    int capacity;
    const int* actual_rounds;
    int64_t host_pool_rows;
    const uint8_t* host_pool;
    uint8_t* banks;
    const uint8_t* fresh_kv;
    int fresh_rows;
    const int32_t* host_page_table;
    const int64_t* host_locs_i64;
    int64_t host_locs_stride;
    const int* request_indices;
    const int* execution_round_offsets;
    const int* execution_row_ids;
    const PrefillKvPrepareDescriptor* kv_prepare_descriptors;
    const int* round_kv_prepare_counts;
    DualBankPhaseState* phase;
    int* status;
    bool no_overlap;
    unsigned long long* timing_out;
};

__device__ __forceinline__ uint8_t* prefill_bank_row(
    const PrefillExecutorParams& p, int bank, int active, int local_slot) {
    return p.banks +
        ((static_cast<size_t>(bank) * p.num_requests + active) * p.capacity +
         local_slot) * kPackedKvBytes;
}

// CTA-batched lock-free KV bank preparation (kind: 1=Host UVA, 2=B_c->B_n,
// 3=Fresh HBM). Double-buffered prep_base[2] needs only 1 __syncthreads() per
// 96-descriptor batch and preserves sequential sorted PCIe burst coalescing.
__device__ __forceinline__ void prepare_prefill_kv_bank(
    const PrefillExecutorParams& p, int round_id, ExecSharedState& smem) {
    const uint32_t count = static_cast<uint32_t>(
        p.round_kv_prepare_counts[round_id]);
    if (count == 0u) {
        return;
    }
    const int target = round_id & 1;
    const int source = target ^ 1;
    const int lane = threadIdx.x & 31;
    const int warp_in_cta = threadIdx.x >> 5;
    const PrefillKvPrepareDescriptor* descriptors = p.kv_prepare_descriptors +
        static_cast<size_t>(p.execution_round_offsets[round_id]) *
            p.attention.topk;
    uint32_t* cursor = &p.phase->kv_prepare_cursors[target];
    int buf = 0;
    while (true) {
        if (threadIdx.x == 0) {
            smem.prep_base[buf] = atomicAdd(cursor, kQueueClaimSize);
        }
        __syncthreads();
        const uint32_t base = smem.prep_base[buf];
        buf ^= 1;
        if (base >= count) {
            break;
        }
        const uint32_t end = min(base + kQueueClaimSize, count);
        for (uint32_t idx = base + warp_in_cta; idx < end;
             idx += kWarpsPerExecCta) {
            const PrefillKvPrepareDescriptor descriptor = descriptors[idx];
            const int active = static_cast<int>(descriptor.active);
            if (descriptor.kind == 0 || active >= p.num_requests ||
                p.status[active] != 0) {
                continue;
            }
            const uint8_t* src = nullptr;
            if (descriptor.kind == 1) {
                const int request = p.request_indices[active];
                const int64_t host_row = lookup_host_row(
                    p.host_page_table, p.host_locs_i64, p.host_locs_stride,
                    request, static_cast<int>(descriptor.source));
                if (host_row < 0 || host_row >= p.host_pool_rows) {
                    if (lane == 0) {
                        atomicCAS(p.status + active, 0, 17);
                    }
                    continue;
                }
                src = p.host_pool +
                    static_cast<size_t>(host_row) * kPackedKvBytes;
            } else if (descriptor.kind == 2) {
                src = prefill_bank_row(
                    p, source, active, static_cast<int>(descriptor.source));
            } else if (descriptor.kind == 3) {
                if (descriptor.source >= static_cast<uint32_t>(p.fresh_rows)) {
                    if (lane == 0) {
                        atomicCAS(p.status + active, 0, 13);
                    }
                    continue;
                }
                src = p.fresh_kv +
                    static_cast<size_t>(descriptor.source) * kPackedKvBytes;
            }
            if (src != nullptr) {
                copy_packed_row(
                    src,
                    prefill_bank_row(
                        p, target, active,
                        static_cast<int>(descriptor.dst_slot)),
                    lane);
            }
        }
    }
}

template<int NUM_HEADS, typename TMAParams>
__global__ void __launch_bounds__(kDualBankExecThreads, 1, 2)
prefill_executor_kernel(
    __grid_constant__ const PrefillExecutorParams p,
    __grid_constant__ const TMAParams tma) {
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)) || (defined(__CLION_IDE__) || defined(__VSCODE_IDE__))
    const int rank = blockIdx.x;
    const int partition = blockIdx.z;
    using Geometry = DualBankGeometry<NUM_HEADS>;
    using KT = typename Geometry::KT;
    __shared__ ExecSharedState smem;

    // Round 0: all resident clusters cooperatively load B_0.
    const bool is_timer = (p.timing_out != nullptr && rank == 0 && partition == 0 && threadIdx.x == 0);
    unsigned long long t_mark = is_timer ? clock64() : 0ull;
    unsigned long long t_attn_cyc = 0ull;
    unsigned long long t_h2d_cyc = 0ull;

    uint32_t next_epoch = 1;
    prepare_prefill_kv_bank(p, 0, smem);
    dual_bank_phase_barrier<KT>(
        p.phase, next_epoch++, Geometry::kResidentClusters, rank, 0);
    if (is_timer) {
        const unsigned long long now = clock64();
        t_h2d_cyc += (now - t_mark);
        t_mark = now;
    }

    const int num_rounds = p.actual_rounds[0];
    const size_t bank_bytes =
        static_cast<size_t>(p.num_requests) * p.capacity * kPackedKvBytes;
    for (int round_id = 0; round_id < num_rounds; ++round_id) {
        const bool has_next = round_id + 1 < num_rounds;
        // On the final round (or in serial no-overlap ablation mode), all
        // resident clusters run Attention without concurrent next-round prep.
        const int active_clusters = (has_next && !p.no_overlap)
            ? Geometry::kMainClusters
            : Geometry::kResidentClusters;
        const bool run_attention = partition < active_clusters;
        if (has_next && !p.no_overlap && !run_attention) {
            prepare_prefill_kv_bank(p, round_id + 1, smem);
        }
        if (run_attention) {
            const int execution_begin =
                p.execution_round_offsets[round_id];
            const int rows = p.execution_round_offsets[round_id + 1] -
                execution_begin;
            if (rows > 0) {
                bf16* kv = reinterpret_cast<bf16*>(
                    p.banks + static_cast<size_t>(round_id & 1) * bank_bytes);
                const int rows_per_partition = rows / active_clusters;
                const int remainder = rows % active_clusters;
                const int row_begin =
                    partition * rows_per_partition + min(partition, remainder);
                const int row_end = row_begin + rows_per_partition +
                    (partition < remainder ? 1 : 0);
                if (row_begin < row_end) {
                    DecodingSchedMeta scheduler{};
                    scheduler.begin_req_idx = row_begin;
                    scheduler.end_req_idx = row_end - 1;
                    sparse_prefill_attention<NUM_HEADS, true>(
                        p.attention, p.execution_row_ids, kv, rows,
                        execution_begin, scheduler, tma, rank, 0);
                }
            }
            if (is_timer && (!has_next || !p.no_overlap)) {
                const unsigned long long now = clock64();
                t_attn_cyc += (now - t_mark);
                t_mark = now;
            }
            if (has_next && !p.no_overlap) {
                // Attention clusters join the dedicated preparation clusters
                // after finishing their assigned query range.
                prepare_prefill_kv_bank(p, round_id + 1, smem);
            }
        }
        if (has_next && p.no_overlap) {
            dual_bank_phase_barrier<KT>(
                p.phase, next_epoch++, Geometry::kResidentClusters, rank, -1);
            if (is_timer) {
                const unsigned long long now = clock64();
                t_attn_cyc += (now - t_mark);
                t_mark = now;
            }
            prepare_prefill_kv_bank(p, round_id + 1, smem);
        }
        if (has_next) {
            dual_bank_phase_barrier<KT>(
                p.phase, next_epoch++, Geometry::kResidentClusters, rank,
                (round_id + 1) & 1);
            if (is_timer) {
                const unsigned long long now = clock64();
                t_h2d_cyc += (now - t_mark);
                t_mark = now;
            }
        }
    }
    if (is_timer) {
        atomicAdd(&p.timing_out[0], t_attn_cyc);
        atomicAdd(&p.timing_out[1], t_h2d_cyc);
    }
#else
    if (cute::thread0()) {
        CUTE_INVALID_CONTROL_PATH("This kernel only supports sm90");
    }
#endif
}

}  // namespace sm90::dsa_cache::prefill

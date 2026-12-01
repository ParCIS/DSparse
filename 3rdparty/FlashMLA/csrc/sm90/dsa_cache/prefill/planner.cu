#include "api/dsa_cache.h"
#include "sm90/dsa_cache/common.cuh"
#include "sm90/dsa_cache/prefill/descriptors.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>

namespace sm90::dsa_cache::prefill {
namespace {

bool prefill_no_reuse_enabled() {
    static const bool enabled = []() {
        const char* v = std::getenv("DSPARSE_NO_PREFILL_REUSE");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    return enabled;
}

constexpr int kRoundLookahead = 8;
constexpr int kMaxSummaryWords = (kMaxContext / 32 + 127) / 128;  // 256 for 1M
constexpr int kMaxSpeculativeSmem = 192 * 1024;  // 2 * 96 KiB -> up to 768K
constexpr int kMaxPrepareSmem = kMaxPlannerDynamicSmem + 32768 * sizeof(uint16_t);  // 192 KiB

__device__ __forceinline__ uint4 load_vec4_words(
    const unsigned int* __restrict__ ptr,
    int vec_idx,
    int words,
    bool aligned) {
    const int base = vec_idx << 2;
    if (aligned && base + 4 <= words) {
        return reinterpret_cast<const uint4*>(ptr)[vec_idx];
    }
    uint4 v = {0u, 0u, 0u, 0u};
    if (base < words) v.x = ptr[base];
    if (base + 1 < words) v.y = ptr[base + 1];
    if (base + 2 < words) v.z = ptr[base + 2];
    if (base + 3 < words) v.w = ptr[base + 3];
    return v;
}

__device__ __forceinline__ void store_vec4_words(
    unsigned int* __restrict__ ptr,
    int vec_idx,
    int words,
    bool aligned,
    uint4 v) {
    const int base = vec_idx << 2;
    if (aligned && base + 4 <= words) {
        reinterpret_cast<uint4*>(ptr)[vec_idx] = v;
        return;
    }
    if (base < words) ptr[base] = v.x;
    if (base + 1 < words) ptr[base + 1] = v.y;
    if (base + 2 < words) ptr[base + 2] = v.z;
    if (base + 3 < words) ptr[base + 3] = v.w;
}

__global__ void build_ragged_chunk_bits_kernel(
    const int* __restrict__ logical_topk, int total_q_rows, int topk,
    const int* __restrict__ cu_seqlens_q, const int* __restrict__ kv_lens,
    int n, int max_rounds, int launch_words, int summary_stride,
    int max_seqlen_k,
    unsigned int* __restrict__ chunk_bits,
    unsigned int* __restrict__ chunk_summaries,
    int* __restrict__ status) {
    extern __shared__ unsigned int local_bits[];
    const int active = blockIdx.x / max_rounds;
    const int chunk = blockIdx.x % max_rounds;
    if (active >= n) {
        return;
    }
    const int q_begin = cu_seqlens_q[active];
    const int q_end = cu_seqlens_q[active + 1];
    const int kv_len = kv_lens[active];
    if (q_begin < 0 || q_end <= q_begin || q_end > total_q_rows ||
        kv_len <= 0 || kv_len > max_seqlen_k) {
        if (threadIdx.x == 0) {
            atomicCAS(status + active, kOk, kTokenOutOfRange);
        }
        return;
    }
    const int row_lo = q_begin + chunk * 8;
    if (row_lo >= q_end) {
        return;
    }
    const int request_words = (kv_len + 31) / 32;
    const int req_vec4 = (request_words + 3) >> 2;
    uint4* local_v4 = reinterpret_cast<uint4*>(local_bits);
    for (int v = threadIdx.x; v < req_vec4; v += blockDim.x) {
        local_v4[v] = {0u, 0u, 0u, 0u};
    }
    __syncthreads();
    const int row_hi = min(q_end, row_lo + 8);
    for (int64_t index = static_cast<int64_t>(row_lo) * topk + threadIdx.x;
         index < static_cast<int64_t>(row_hi) * topk;
         index += blockDim.x) {
        const int token = logical_topk[index];
        if (token >= 0 && token < kv_len) {
            atomicOr(local_bits + (token >> 5), 1u << (token & 31));
        }
    }
    __syncthreads();
    unsigned int* output = chunk_bits +
        (static_cast<int64_t>(active) * max_rounds + chunk) * launch_words;
    unsigned int* summary_out = chunk_summaries +
        (static_cast<int64_t>(active) * max_rounds + chunk) * summary_stride;
    const bool aligned = (launch_words & 3) == 0;
    const int summary_words = (req_vec4 + 31) >> 5;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int num_warps = blockDim.x >> 5;
    for (int group = warp; group < summary_words; group += num_warps) {
        const int vec_idx = (group << 5) | lane;
        bool non_zero = false;
        if (vec_idx < req_vec4) {
            const uint4 v = local_v4[vec_idx];
            store_vec4_words(output, vec_idx, request_words, aligned, v);
            non_zero = (v.x | v.y | v.z | v.w) != 0u;
        }
        const unsigned int mask = __ballot_sync(0xffffffffu, non_zero);
        if (lane == 0) {
            summary_out[group] = mask;
        }
    }
}

__global__ void premerge_ragged_super_chunks_kernel(
    const int* __restrict__ cu_seqlens_q,
    const int* __restrict__ kv_lens,
    int n, int max_rounds, int super_rounds,
    int launch_words, int summary_stride,
    const unsigned int* __restrict__ chunk_bits,
    const unsigned int* __restrict__ chunk_summaries,
    unsigned int* __restrict__ super_bits,
    unsigned int* __restrict__ super_summaries,
    const int* __restrict__ status) {
    const int active = blockIdx.x / super_rounds;
    const int super_idx = blockIdx.x % super_rounds;
    if (active >= n || status[active] != kOk) {
        return;
    }
    const int q_count = cu_seqlens_q[active + 1] - cu_seqlens_q[active];
    const int n_chunks = (q_count + 7) / 8;
    const int chunk_base = super_idx << 2;
    if (chunk_base + 4 > n_chunks) {
        return;
    }
    const int request_words = (kv_lens[active] + 31) / 32;
    const int req_vec4 = (request_words + 3) >> 2;
    const int summary_words = (req_vec4 + 31) >> 5;
    const bool aligned = (launch_words & 3) == 0;
    const unsigned int* req_bits = chunk_bits +
        static_cast<int64_t>(active) * max_rounds * launch_words;
    const unsigned int* req_sums = chunk_summaries +
        static_cast<int64_t>(active) * max_rounds * summary_stride;
    unsigned int* out_bits = super_bits +
        (static_cast<int64_t>(active) * super_rounds + super_idx) * launch_words;
    unsigned int* out_sum = super_summaries +
        (static_cast<int64_t>(active) * super_rounds + super_idx) * summary_stride;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int num_warps = blockDim.x >> 5;
    for (int group = warp; group < summary_words; group += num_warps) {
        const unsigned int s0 = req_sums[static_cast<int64_t>(chunk_base + 0) * summary_stride + group];
        const unsigned int s1 = req_sums[static_cast<int64_t>(chunk_base + 1) * summary_stride + group];
        const unsigned int s2 = req_sums[static_cast<int64_t>(chunk_base + 2) * summary_stride + group];
        const unsigned int s3 = req_sums[static_cast<int64_t>(chunk_base + 3) * summary_stride + group];
        const unsigned int any_s = s0 | s1 | s2 | s3;
        if (lane == 0) {
            out_sum[group] = any_s;
        }
        const int vec_idx = (group << 5) | lane;
        if (vec_idx < req_vec4) {
            const unsigned int bit = 1u << lane;
            uint4 u = {0u, 0u, 0u, 0u};
            if ((any_s & bit) != 0u) {
                if ((s0 & bit) != 0u) {
                    const uint4 c = load_vec4_words(
                        req_bits + static_cast<int64_t>(chunk_base + 0) * launch_words,
                        vec_idx, request_words, aligned);
                    u.x |= c.x; u.y |= c.y; u.z |= c.z; u.w |= c.w;
                }
                if ((s1 & bit) != 0u) {
                    const uint4 c = load_vec4_words(
                        req_bits + static_cast<int64_t>(chunk_base + 1) * launch_words,
                        vec_idx, request_words, aligned);
                    u.x |= c.x; u.y |= c.y; u.z |= c.z; u.w |= c.w;
                }
                if ((s2 & bit) != 0u) {
                    const uint4 c = load_vec4_words(
                        req_bits + static_cast<int64_t>(chunk_base + 2) * launch_words,
                        vec_idx, request_words, aligned);
                    u.x |= c.x; u.y |= c.y; u.z |= c.z; u.w |= c.w;
                }
                if ((s3 & bit) != 0u) {
                    const uint4 c = load_vec4_words(
                        req_bits + static_cast<int64_t>(chunk_base + 3) * launch_words,
                        vec_idx, request_words, aligned);
                    u.x |= c.x; u.y |= c.y; u.z |= c.z; u.w |= c.w;
                }
            }
            store_vec4_words(out_bits, vec_idx, request_words, aligned, u);
        }
    }
}

__global__ void build_ragged_request_rounds_kernel(
    const int* __restrict__ cu_seqlens_q, const int* __restrict__ kv_lens,
    int n, int max_rounds, int super_rounds, int capacity, int launch_words,
    int summary_stride, int padded_words, bool use_spec_buf, bool use_super_chunks,
    unsigned int* __restrict__ chunk_bits,
    const unsigned int* __restrict__ chunk_summaries,
    const unsigned int* __restrict__ super_bits,
    const unsigned int* __restrict__ super_summaries,
    int* __restrict__ request_round_offsets,
    int* __restrict__ request_round_counts,
    int* __restrict__ status) {
    extern __shared__ unsigned int smem_buf[];
    __shared__ unsigned int smem_summaries[kRoundLookahead][kMaxSummaryWords];
    __shared__ int chunk;
    __shared__ int round;
    __shared__ int union_count;
    __shared__ int available;
    __shared__ int accepted;
    __shared__ int step_is_super;
    __shared__ int force_fine;
    __shared__ int cumulative_new[kRoundLookahead];
    const int active = blockIdx.x;
    if (active >= n) {
        return;
    }
    if (status[active] != kOk) {
        if (threadIdx.x == 0) {
            request_round_counts[active] = 0;
        }
        return;
    }
    const int q_begin = cu_seqlens_q[active];
    const int q_count = cu_seqlens_q[active + 1] - q_begin;
    const int request_words = (kv_lens[active] + 31) / 32;
    const int req_vec4 = (request_words + 3) >> 2;
    const int summary_words = (req_vec4 + 31) >> 5;
    const int n_chunks = (q_count + 7) / 8;
    const bool aligned = (launch_words & 3) == 0;
    int* offsets = request_round_offsets +
        static_cast<int64_t>(active) * (max_rounds + 1);
    unsigned int* request_bits = chunk_bits +
        static_cast<int64_t>(active) * max_rounds * launch_words;
    const unsigned int* request_summaries = chunk_summaries +
        static_cast<int64_t>(active) * max_rounds * summary_stride;
    const unsigned int* req_super_bits = use_super_chunks
        ? (super_bits + static_cast<int64_t>(active) * super_rounds * launch_words)
        : nullptr;
    const unsigned int* req_super_sums = use_super_chunks
        ? (super_summaries + static_cast<int64_t>(active) * super_rounds * summary_stride)
        : nullptr;

    unsigned int* union_bits = smem_buf;
    unsigned int* cand_bits = use_spec_buf ? (smem_buf + padded_words) : nullptr;
    uint4* union_v4 = reinterpret_cast<uint4*>(union_bits);
    for (int v = threadIdx.x; v < req_vec4; v += blockDim.x) {
        union_v4[v] = {0u, 0u, 0u, 0u};
    }
    if (threadIdx.x == 0) {
        chunk = 0;
        round = 0;
        union_count = 0;
        force_fine = 0;
        offsets[0] = q_begin;
        request_round_counts[active] = 0;
    }
    __syncthreads();

    while (chunk < n_chunks && round < max_rounds) {
        if (threadIdx.x < kRoundLookahead) {
            cumulative_new[threadIdx.x] = 0;
        }
        if (threadIdx.x == 0) {
            const int rem = n_chunks - chunk;
            const bool can_super =
                use_super_chunks && !force_fine && ((chunk & 3) == 0) && (rem >= 4);
            step_is_super = can_super ? 1 : 0;
            if (can_super) {
                available = min(kRoundLookahead, rem >> 2);
            } else if (force_fine) {
                available = min(4, rem);
            } else if (use_super_chunks && ((chunk & 3) != 0)) {
                available = min(4 - (chunk & 3), rem);
            } else {
                available = min(kRoundLookahead, rem);
            }
        }
        __syncthreads();
        const int avail = available;
        const int cur_chunk = chunk;
        const bool is_super = (step_is_super != 0);
        const int base_idx = is_super ? (cur_chunk >> 2) : cur_chunk;
        const unsigned int* src_bits = is_super ? req_super_bits : request_bits;
        const unsigned int* src_sums = is_super ? req_super_sums : request_summaries;

        const int total_sum_elems = avail * summary_words;
        for (int idx = threadIdx.x; idx < total_sum_elems; idx += blockDim.x) {
            const int item = idx / summary_words;
            const int sw = idx % summary_words;
            smem_summaries[item][sw] = src_sums[
                static_cast<int64_t>(base_idx + item) * summary_stride + sw];
        }
        __syncthreads();

        union_v4 = reinterpret_cast<uint4*>(union_bits);
        uint4* cand_v4 = reinterpret_cast<uint4*>(cand_bits);
        int local_new[kRoundLookahead] = {};
        for (int vec = threadIdx.x; vec < req_vec4; vec += blockDim.x) {
            const int sw = vec >> 5;
            const unsigned int sbit = 1u << (vec & 31);
            unsigned int hit_items = 0u;
#pragma unroll
            for (int item = 0; item < kRoundLookahead; ++item) {
                if (item < avail && (smem_summaries[item][sw] & sbit) != 0u) {
                    hit_items |= (1u << item);
                }
            }
            if (hit_items == 0u) {
                if (use_spec_buf) {
                    cand_v4[vec] = union_v4[vec];
                }
                continue;
            }
            const uint4 orig = union_v4[vec];
            uint4 cum = orig;
            int added = 0;
#pragma unroll
            for (int item = 0; item < kRoundLookahead; ++item) {
                if (item < avail) {
                    if ((hit_items & (1u << item)) != 0u) {
                        const uint4 c = load_vec4_words(
                            src_bits +
                                static_cast<int64_t>(base_idx + item) * launch_words,
                            vec, request_words, aligned);
                        added += __popc(c.x & ~cum.x) + __popc(c.y & ~cum.y) +
                                 __popc(c.z & ~cum.z) + __popc(c.w & ~cum.w);
                        cum.x |= c.x;
                        cum.y |= c.y;
                        cum.z |= c.z;
                        cum.w |= c.w;
                    }
                    local_new[item] += added;
                }
            }
            if (use_spec_buf) {
                cand_v4[vec] = cum;
            }
        }
#pragma unroll
        for (int item = 0; item < kRoundLookahead; ++item) {
            if (item < avail) {
                const int warp_total = __reduce_add_sync(
                    0xffffffffu, local_new[item]);
                if ((threadIdx.x & 31) == 0) {
                    atomicAdd(cumulative_new + item, warp_total);
                }
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            accepted = 0;
            for (int item = 0; item < avail; ++item) {
                if (union_count + cumulative_new[item] > capacity) {
                    break;
                }
                accepted = item + 1;
            }
        }
        __syncthreads();
        const int acc = accepted;
        if (!is_super && acc == 0 && union_count == 0) {
            if (threadIdx.x == 0) {
                status[active] = kFinalPlacementFailed;
            }
            return;
        }
        if (acc > 0) {
            if (use_spec_buf && acc == avail) {
                unsigned int* tmp = union_bits;
                union_bits = cand_bits;
                cand_bits = tmp;
                union_v4 = reinterpret_cast<uint4*>(union_bits);
            } else {
                for (int vec = threadIdx.x; vec < req_vec4; vec += blockDim.x) {
                    const int sw = vec >> 5;
                    const unsigned int sbit = 1u << (vec & 31);
                    unsigned int hit_items = 0u;
#pragma unroll
                    for (int item = 0; item < kRoundLookahead; ++item) {
                        if (item < acc &&
                            (smem_summaries[item][sw] & sbit) != 0u) {
                            hit_items |= (1u << item);
                        }
                    }
                    if (hit_items == 0u) {
                        continue;
                    }
                    uint4 val = union_v4[vec];
#pragma unroll
                    for (int item = 0; item < kRoundLookahead; ++item) {
                        if ((hit_items & (1u << item)) != 0u) {
                            const uint4 c = load_vec4_words(
                                src_bits +
                                    static_cast<int64_t>(base_idx + item) * launch_words,
                                vec, request_words, aligned);
                            val.x |= c.x;
                            val.y |= c.y;
                            val.z |= c.z;
                            val.w |= c.w;
                        }
                    }
                    union_v4[vec] = val;
                }
                __syncthreads();
            }
            if (threadIdx.x == 0) {
                union_count += cumulative_new[acc - 1];
                chunk += is_super ? (acc << 2) : acc;
            }
            __syncthreads();
        }
        if (is_super && acc < avail && union_count < capacity) {
            // A super-chunk overflowed as a whole; step down to its 4
            // constituent 8-row chunks so round boundaries stay bit-exact.
            if (threadIdx.x == 0) {
                force_fine = 1;
            }
            __syncthreads();
            continue;
        }
        const bool finalize = (!is_super && (acc == 0 || acc < avail)) ||
            union_count == capacity || chunk == n_chunks;
        if (!finalize) {
            continue;
        }
        unsigned int* output = request_bits +
            static_cast<int64_t>(round) * launch_words;
        for (int vec = threadIdx.x; vec < req_vec4; vec += blockDim.x) {
            store_vec4_words(output, vec, request_words, aligned, union_v4[vec]);
            union_v4[vec] = {0u, 0u, 0u, 0u};
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            ++round;
            offsets[round] = q_begin + min(chunk * 8, q_count);
            union_count = 0;
            force_fine = 0;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        if (chunk != n_chunks) {
            status[active] = kFinalPlacementFailed;
        } else {
            request_round_counts[active] = round;
        }
    }
}

// Build the complete ragged execution schedule in one CTA. One lane owns one
// global round, so round counts and row IDs are emitted in deterministic
// request order without the former per-request scan over all prior requests.
// The parallel Hillis-Steele scan also removes the single-thread round scan.
__global__ void build_ragged_execution_schedule_kernel(
    const int* request_round_offsets, const int* request_round_counts,
    int n, int max_rounds, int* actual_rounds,
    int* execution_round_offsets, int* execution_row_ids,
    int* round_kv_prepare_counts, int* phase_state) {
    __shared__ int scratch[kWideThreads];
    __shared__ int inclusive_offsets[kWideThreads];
    __shared__ int global_rounds;
    if (threadIdx.x < 32) {
        phase_state[threadIdx.x] = 0;
    }
    int local = 0;
    for (int active = threadIdx.x; active < n; active += blockDim.x) {
        local = max(local, request_round_counts[active]);
    }
    scratch[threadIdx.x] = local;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            scratch[threadIdx.x] = max(
                scratch[threadIdx.x], scratch[threadIdx.x + stride]);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        global_rounds = scratch[0];
        actual_rounds[0] = scratch[0];
    }
    __syncthreads();

    const int round = threadIdx.x;
    int round_rows = 0;
    if (round < max_rounds && round < global_rounds) {
        for (int active = 0; active < n; ++active) {
            const int request_rounds = request_round_counts[active];
            const int local_round =
                round - (global_rounds - request_rounds);
            if (local_round >= 0 && local_round < request_rounds) {
                const int* offsets = request_round_offsets +
                    static_cast<int64_t>(active) * (max_rounds + 1);
                round_rows += offsets[local_round + 1] - offsets[local_round];
            }
        }
    }
    scratch[round] = round_rows;
    inclusive_offsets[round] = round_rows;
    __syncthreads();

    for (int offset = 1; offset < blockDim.x; offset <<= 1) {
        const int prior = round >= offset
            ? inclusive_offsets[round - offset] : 0;
        __syncthreads();
        if (round >= offset) {
            inclusive_offsets[round] += prior;
        }
        __syncthreads();
    }

    if (round < max_rounds) {
        const int begin = round == 0 ? 0 : inclusive_offsets[round - 1];
        execution_round_offsets[round] = begin;
        round_kv_prepare_counts[round] = 0;
        int output = begin;
        if (round < global_rounds) {
            for (int active = 0; active < n; ++active) {
                const int request_rounds = request_round_counts[active];
                const int local_round = round - (global_rounds - request_rounds);
                if (local_round < 0 || local_round >= request_rounds) {
                    continue;
                }
                const int* offsets = request_round_offsets +
                    static_cast<int64_t>(active) * (max_rounds + 1);
                const int row_begin = offsets[local_round];
                const int count = offsets[local_round + 1] - row_begin;
                for (int item = 0; item < count; ++item) {
                    execution_row_ids[output + item] = row_begin + item;
                }
                output += count;
            }
        }
        if (round == max_rounds - 1) {
            execution_round_offsets[max_rounds] = inclusive_offsets[round];
        }
    }
}

__device__ __forceinline__ int ragged_ordered_prefix(
    int flag, int* warp_counts, int* warp_offsets, int* tile_total) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    int prefix = flag;
    for (int delta = 1; delta < 32; delta <<= 1) {
        const int value = __shfl_up_sync(0xffffffffu, prefix, delta);
        if (lane >= delta) {
            prefix += value;
        }
    }
    if (lane == 31) {
        warp_counts[warp] = prefix;
    }
    __syncthreads();
    if (warp == 0) {
        const int value = lane < blockDim.x / 32 ? warp_counts[lane] : 0;
        int sum = value;
        for (int delta = 1; delta < 32; delta <<= 1) {
            const int prior = __shfl_up_sync(0xffffffffu, sum, delta);
            if (lane >= delta) {
                sum += prior;
            }
        }
        if (lane < blockDim.x / 32) {
            warp_offsets[lane] = sum - value;
        }
        if (lane + 1 == blockDim.x / 32) {
            *tile_total = sum;
        }
    }
    __syncthreads();
    return warp_offsets[warp] + prefix - flag;
}

__device__ __forceinline__ void select_bitset_victims(
    const int* __restrict__ slots,
    const unsigned int* __restrict__ desired_bits,
    int capacity,
    int needed,
    int* __restrict__ scratch,
    int* selected) {
    if (threadIdx.x == 0) {
        *selected = 0;
    }
    __syncthreads();
    if (needed <= 0) {
        return;
    }
    const int lane = threadIdx.x & 31;
    const volatile int* volatile_selected = selected;
    for (int base_slot = 0; base_slot < capacity; base_slot += blockDim.x) {
        // Warp-uniform early exit so all 32 lanes take identical branches
        // across __ballot_sync / __shfl_sync without serialized atomics.
        int done = 0;
        if (lane == 0) {
            done = (*volatile_selected >= needed);
        }
        if (__shfl_sync(0xffffffffu, done, 0)) {
            break;
        }
        const int slot = base_slot + threadIdx.x;
        const int token = slot < capacity ? slots[slot] : -1;
        const int flag = slot < capacity &&
            (token < 0 ||
             (desired_bits[token >> 5] & (1u << (token & 31))) == 0);
        const unsigned int mask = __ballot_sync(0xffffffffu, flag);
        int base = 0;
        if (lane == 0 && mask != 0) {
            base = atomicAdd(selected, __popc(mask));
        }
        base = __shfl_sync(0xffffffffu, base, 0);
        const unsigned int lower = lane == 0
            ? 0u : mask & ((1u << lane) - 1u);
        const int output = base + __popc(lower);
        if (flag && output < needed) {
            scratch[output] = slot;
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void clear_request_remap(
    int* remap, int total_q_rows, int topk, int q_begin, int q_end) {
    if (q_begin < 0 || q_begin >= q_end || q_end > total_q_rows) {
        return;
    }
    const int64_t begin = static_cast<int64_t>(q_begin) * topk;
    const int64_t end = static_cast<int64_t>(q_end) * topk;
    for (int64_t index = begin + threadIdx.x; index < end;
         index += blockDim.x) {
        remap[index] = -1;
    }
}

__global__ void build_ragged_desired_bits_kernel(
    const unsigned int* __restrict__ round_bits, int launch_words,
    const int* __restrict__ kv_lens,
    const int* __restrict__ request_round_counts,
    unsigned int* __restrict__ desired_bits,
    int* __restrict__ status, int n, int max_rounds, int capacity) {
    extern __shared__ unsigned int selected_bits[];
    __shared__ int selected_count;
    __shared__ int new_count;
    __shared__ int remaining;
    __shared__ int take_all;
    __shared__ int tile_total;
    __shared__ int warp_counts[kWideThreads / 32];
    __shared__ int warp_offsets[kWideThreads / 32];
    const int active = blockIdx.x / max_rounds;
    const int local_round = blockIdx.x % max_rounds;
    // local_round 0 and 1 write into empty banks and never perform eviction,
    // so prepare_ragged_prefill_kernel skips reading desired_bits for them.
    if (active >= n || local_round < 2 || status[active] != kOk ||
        local_round >= request_round_counts[active]) {
        return;
    }
    const int request_words = (kv_lens[active] + 31) / 32;
    const int req_vec4 = (request_words + 3) >> 2;
    const bool aligned = (launch_words & 3) == 0;
    uint4* sel_v4 = reinterpret_cast<uint4*>(selected_bits);
    for (int v = threadIdx.x; v < req_vec4; v += blockDim.x) {
        sel_v4[v] = {0u, 0u, 0u, 0u};
    }
    if (threadIdx.x == 0) {
        selected_count = 0;
    }
    __syncthreads();
    const unsigned int* request_round_bits = round_bits +
        static_cast<int64_t>(active) * max_rounds * launch_words;
    for (int history = local_round;
         history >= 0 && selected_count < capacity; history -= 2) {
        if (threadIdx.x == 0) {
            new_count = 0;
        }
        __syncthreads();
        const unsigned int* source = request_round_bits +
            static_cast<int64_t>(history) * launch_words;
        int local_new = 0;
        for (int v = threadIdx.x; v < req_vec4; v += blockDim.x) {
            const uint4 src = load_vec4_words(source, v, request_words, aligned);
            const uint4 cur = sel_v4[v];
            local_new += __popc(src.x & ~cur.x) + __popc(src.y & ~cur.y) +
                         __popc(src.z & ~cur.z) + __popc(src.w & ~cur.w);
        }
        const int warp_total = __reduce_add_sync(0xffffffffu, local_new);
        if ((threadIdx.x & 31) == 0) {
            atomicAdd(&new_count, warp_total);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            remaining = capacity - selected_count;
            take_all = new_count <= remaining;
        }
        __syncthreads();
        if (take_all) {
            for (int v = threadIdx.x; v < req_vec4; v += blockDim.x) {
                const uint4 src = load_vec4_words(source, v, request_words, aligned);
                uint4 cur = sel_v4[v];
                cur.x |= src.x;
                cur.y |= src.y;
                cur.z |= src.z;
                cur.w |= src.w;
                sel_v4[v] = cur;
            }
            if (threadIdx.x == 0) {
                selected_count += new_count;
            }
            __syncthreads();
        } else {
            for (int base = 0; base < request_words && remaining > 0;
                 base += blockDim.x) {
                const int word = base + threadIdx.x;
                const unsigned int candidates = word < request_words
                    ? source[word] & ~selected_bits[word] : 0;
                const int count = __popc(candidates);
                const int prefix = ragged_ordered_prefix(
                    count, warp_counts, warp_offsets, &tile_total);
                const int take = max(0, min(count, remaining - prefix));
                unsigned int chosen = 0;
                unsigned int pending = candidates;
                for (int item = 0; item < take; ++item) {
                    const int bit = __ffs(pending) - 1;
                    chosen |= 1u << bit;
                    pending &= pending - 1;
                }
                if (word < request_words) {
                    selected_bits[word] |= chosen;
                }
                __syncthreads();
                if (threadIdx.x == 0) {
                    const int accepted = min(remaining, tile_total);
                    selected_count += accepted;
                    remaining -= accepted;
                }
                __syncthreads();
            }
        }
    }
    unsigned int* output = desired_bits +
        (static_cast<int64_t>(active) * max_rounds + local_round) * launch_words;
    for (int v = threadIdx.x; v < req_vec4; v += blockDim.x) {
        store_vec4_words(output, v, request_words, aligned, sel_v4[v]);
    }
}

__global__ void prepare_ragged_prefill_kernel(
    int total_q_rows, int topk,
    const int* __restrict__ cu_seqlens_q,
    const int* __restrict__ request_round_offsets,
    const int* __restrict__ request_round_counts,
    const int* __restrict__ actual_rounds,
    const int* __restrict__ execution_round_offsets,
    const unsigned int* __restrict__ round_bits,
    unsigned int* __restrict__ desired_bits,
    int launch_words, int padded_words,
    const int* __restrict__ request_indices,
    const int* __restrict__ expected_epochs,
    const int* __restrict__ kv_lens,
    const int* __restrict__ host_ready_lens,
    const int* __restrict__ request_epoch,
    int* __restrict__ bank_token_to_slot,
    int* __restrict__ bank_slot_to_token,
    int* __restrict__ working_tokens,
    int* __restrict__ missing_tokens,
    int* __restrict__ lru_scratch,
    PrefillKvPrepareDescriptor* __restrict__ kv_prepare_descriptors,
    int* __restrict__ round_kv_prepare_counts,
    int* __restrict__ physical_remap,
    int* __restrict__ compact_remap_scratch,
    int* __restrict__ status,
    int n, int max_rounds, int layer, int max_requests,
    int capacity, int max_context, bool no_reuse) {
    extern __shared__ unsigned int prepare_smem[];
    unsigned int* smem_word_offsets = prepare_smem;
    uint16_t* smem_miss_item =
        reinterpret_cast<uint16_t*>(prepare_smem + padded_words);

    const int active = blockIdx.x;
    if (active >= n) {
        return;
    }
    __shared__ int working_count;
    __shared__ int nz_word_count;
    __shared__ int missing_count;
    __shared__ int destination_count;
    __shared__ int code;
    __shared__ int descriptor_offset;
    __shared__ int tile_total;
    __shared__ int warp_counts[kWideThreads / 32];
    __shared__ int warp_offsets[kWideThreads / 32];
    const int request = request_indices[active];
    const int q_begin = cu_seqlens_q[active];
    const int q_end = cu_seqlens_q[active + 1];
    const int q_count = q_end - q_begin;
    const int rounds = request_round_counts[active];
    const int execution_rounds = actual_rounds[0];
    const int global_start = execution_rounds - rounds;
    const int kv_len = kv_lens[active];
    const int request_words = (kv_len + 31) / 32;
    const int req_vec4 = (request_words + 3) >> 2;
    const bool aligned = (launch_words & 3) == 0;
    if (threadIdx.x == 0) {
        code = status[active];
        if (code == kOk && (request < 0 || request >= max_requests)) {
            code = kRequestOutOfRange;
        } else if (code == kOk &&
                   (q_begin < 0 || q_end <= q_begin || q_end > total_q_rows ||
                   rounds > max_rounds || kv_len < q_count ||
                   kv_len > max_context)) {
            code = kTokenOutOfRange;
        } else if (code == kOk && request_epoch[request] <= 0) {
            code = kRequestInactive;
        } else if (code == kOk &&
                   request_epoch[request] != expected_epochs[active]) {
            code = kEpochMismatch;
        }
        for (int other = 0; code == kOk && other < n; ++other) {
            if (other != active && request_indices[other] == request) {
                code = kDuplicateRequest;
            }
        }
        status[active] = code;
    }
    __syncthreads();
    if (code != kOk) {
        clear_request_remap(
            physical_remap, total_q_rows, topk, q_begin, q_end);
        return;
    }

    int* bank_inverse = bank_token_to_slot +
        static_cast<int64_t>(active) * 2 * max_context;
    int* bank_slots = bank_slot_to_token +
        static_cast<int64_t>(active) * 2 * capacity;
    int* working = working_tokens + static_cast<int64_t>(active) * capacity;
    int* missing = missing_tokens + static_cast<int64_t>(active) * capacity;
    int* scratch = lru_scratch + static_cast<int64_t>(active) * capacity;

    // A Prefill call starts from empty banks. Clear only inverse entries named
    // by the two compact slot lists using 128-bit vectorized slot reads/writes.
    int4* bank_slots_v4 = reinterpret_cast<int4*>(bank_slots);
    const int total_slot_v4 = (2 * capacity) >> 2;
    const int cap_v4 = capacity >> 2;
    for (int v = threadIdx.x; v < total_slot_v4; v += blockDim.x) {
        const int bank = (v >= cap_v4) ? 1 : 0;
        const int4 toks = bank_slots_v4[v];
        int* inv = bank_inverse + static_cast<int64_t>(bank) * max_context;
        const int ts[4] = {toks.x, toks.y, toks.z, toks.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (ts[k] >= 0 && ts[k] < max_context) {
                inv[ts[k]] = -1;
            } else if (ts[k] != -1) {
                atomicCAS(&code, kOk, kTokenOutOfRange);
            }
        }
        bank_slots_v4[v] = {-1, -1, -1, -1};
    }
    __syncthreads();
    if (code != kOk) {
        if (threadIdx.x == 0) {
            status[active] = code;
        }
        clear_request_remap(
            physical_remap, total_q_rows, topk, q_begin, q_end);
        return;
    }

    const int* active_offsets = request_round_offsets +
        static_cast<int64_t>(active) * (max_rounds + 1);
    const int fresh_begin = kv_len - q_count;
    const int ready = host_ready_lens[
        static_cast<int64_t>(layer) * max_requests + request];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int num_warps = blockDim.x >> 5;
    const unsigned int lane_lt_mask = (1u << lane) - 1u;

    for (int local_round = 0; local_round < rounds; ++local_round) {
        const int round = global_start + local_round;
        const int target = round & 1;
        const int source = target ^ 1;
        const int row_begin = active_offsets[local_round];
        const int64_t logical_begin = static_cast<int64_t>(row_begin) * topk;
        const unsigned int* current_bits = round_bits +
            (static_cast<int64_t>(active) * max_rounds + local_round) * launch_words;

        // Two-stage zero-spill coalesced warp-cooperative bitset extraction:
        // Stage 1: Coalesced 128-bit uint4 tile scan (1 iter @ 128K, 4 @ 512K,
        // 8 @ 1M), computing smem_word_offsets[word] and compacting non-zero
        // (word, bits) pairs into (scratch[], missing[]). Zero stack spill!
        // Stage 2: All 32 warps cooperatively expand non-zero words (32 bits in
        // parallel per warp via __ballot_sync), giving 100% coalesced writes to
        // working[] and zero thread-0 serialization on dense sink/local clusters.
        if (threadIdx.x == 0) {
            working_count = 0;
            nz_word_count = 0;
        }
        __syncthreads();
        for (int vec_base = 0; vec_base < req_vec4; vec_base += kWideThreads) {
            const int vec = vec_base + threadIdx.x;
            const uint4 v = (vec < req_vec4)
                ? load_vec4_words(current_bits, vec, request_words, aligned)
                : make_uint4(0u, 0u, 0u, 0u);
            const int c0 = __popc(v.x);
            const int c1 = __popc(v.y);
            const int c2 = __popc(v.z);
            const int c3 = __popc(v.w);
            const int pop = c0 + c1 + c2 + c3;
            const int tile_prefix = ragged_ordered_prefix(
                pop, warp_counts, warp_offsets, &tile_total);
            const int base_off = working_count + tile_prefix;
            const int base_word = vec << 2;
            if (base_word < request_words) {
                smem_word_offsets[base_word] = static_cast<unsigned int>(base_off);
                if (base_word + 1 < request_words) {
                    smem_word_offsets[base_word + 1] =
                        static_cast<unsigned int>(base_off + c0);
                }
                if (base_word + 2 < request_words) {
                    smem_word_offsets[base_word + 2] =
                        static_cast<unsigned int>(base_off + c0 + c1);
                }
                if (base_word + 3 < request_words) {
                    smem_word_offsets[base_word + 3] =
                        static_cast<unsigned int>(base_off + c0 + c1 + c2);
                }
            }
            if (__any_sync(0xffffffffu, pop != 0)) {
                const unsigned int ws[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int word = base_word + j;
                    const unsigned int bits = (word < request_words) ? ws[j] : 0u;
                    const bool nz = bits != 0u;
                    const unsigned int mask = __ballot_sync(0xffffffffu, nz);
                    if (mask != 0u) {
                        int base_nz = 0;
                        if (lane == 0) {
                            base_nz = atomicAdd(&nz_word_count, __popc(mask));
                        }
                        base_nz = __shfl_sync(0xffffffffu, base_nz, 0);
                        if (nz) {
                            const int dst_nz = base_nz + __popc(mask & lane_lt_mask);
                            if (dst_nz < capacity) {
                                scratch[dst_nz] = word;
                                missing[dst_nz] = static_cast<int>(bits);
                            }
                        }
                    }
                }
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                working_count += tile_total;
            }
            __syncthreads();
        }
        const int nz_cnt = min(nz_word_count, capacity);
        for (int base_idx = warp * 32; base_idx < nz_cnt; base_idx += num_warps * 32) {
            const int idx = base_idx + lane;
            const int my_word = (idx < nz_cnt) ? scratch[idx] : -1;
            const unsigned int my_bits = (idx < nz_cnt)
                ? static_cast<unsigned int>(missing[idx]) : 0u;
            const int my_off = (my_word >= 0)
                ? static_cast<int>(smem_word_offsets[my_word]) : 0;
            const int count = min(32, nz_cnt - base_idx);
            for (int k = 0; k < count; ++k) {
                const int word = __shfl_sync(0xffffffffu, my_word, k);
                const unsigned int bits = __shfl_sync(0xffffffffu, my_bits, k);
                const int base_out = __shfl_sync(0xffffffffu, my_off, k);
                const bool set = ((bits >> lane) & 1u) != 0u;
                const unsigned int mask = __ballot_sync(0xffffffffu, set);
                if (set) {
                    const int dst = base_out + __popc(mask & lane_lt_mask);
                    const int token = (word << 5) | lane;
                    if (token < max_context && dst < capacity) {
                        working[dst] = token;
                    }
                }
            }
        }
        __syncthreads();

        int* target_inverse = bank_inverse + static_cast<int64_t>(target) * max_context;
        int* source_inverse = bank_inverse + static_cast<int64_t>(source) * max_context;
        int* target_slots = bank_slots + target * capacity;
        unsigned int* current_desired = desired_bits +
            (static_cast<int64_t>(active) * max_rounds + local_round) * launch_words;
        const int w_count = working_count;

        if (no_reuse && local_round >= 2) {
            int4* target_slots_v4 = reinterpret_cast<int4*>(target_slots);
            for (int v = threadIdx.x; v < cap_v4; v += blockDim.x) {
                const int4 toks = target_slots_v4[v];
                const int ts[4] = {toks.x, toks.y, toks.z, toks.w};
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    if (ts[k] >= 0 && ts[k] < max_context) {
                        target_inverse[ts[k]] = -1;
                    }
                }
                target_slots_v4[v] = {-1, -1, -1, -1};
            }
            __syncthreads();
        }

        if (no_reuse || local_round < 2) {
            // Empty-bank fast path: bank 0 (local_round=0) and bank 1
            // (local_round=1) are completely empty, so every token in working[]
            // maps directly to slot = item without victim selection or hit checks.
            if (threadIdx.x == 0) {
                if (w_count > capacity) {
                    code = kFinalPlacementFailed;
                }
                const int descriptor_capacity =
                    (execution_round_offsets[round + 1] -
                     execution_round_offsets[round]) * topk;
                descriptor_offset = atomicAdd(
                    round_kv_prepare_counts + round, w_count);
                if (descriptor_offset + w_count > descriptor_capacity) {
                    code = kFinalPlacementFailed;
                }
            }
            __syncthreads();
            if (code != kOk) {
                if (threadIdx.x == 0) {
                    status[active] = code;
                }
                clear_request_remap(
                    physical_remap, total_q_rows, topk, q_begin, q_end);
                return;
            }
            PrefillKvPrepareDescriptor* descriptors = kv_prepare_descriptors +
                static_cast<int64_t>(execution_round_offsets[round]) * topk +
                descriptor_offset;
            const int base_physical = active * capacity;
            const bool check_source = (!no_reuse) && (local_round == 1);
            for (int item = threadIdx.x; item < w_count; item += blockDim.x) {
                const int token = working[item];
                target_slots[item] = token;
                target_inverse[token] = item;
                compact_remap_scratch[logical_begin + item] = base_physical + item;
                int kind = 0;
                int src = -1;
                if (check_source && source_inverse[token] >= 0) {
                    kind = 2;
                    src = source_inverse[token];
                } else if (token >= fresh_begin && token < kv_len) {
                    kind = 3;
                    src = q_begin + token - fresh_begin;
                } else if (token < ready) {
                    kind = 1;
                    src = token;
                } else {
                    atomicCAS(&code, kOk, kTokenNotReady);
                }
                descriptors[item] = {
                    static_cast<uint32_t>(kind),
                    static_cast<uint32_t>(active),
                    static_cast<uint32_t>(src),
                    static_cast<uint32_t>(item),
                };
            }
        } else {
            if (threadIdx.x == 0) {
                missing_count = 0;
            }
            __syncthreads();
            const int base_physical = active * capacity;
            for (int item = threadIdx.x; item < w_count; item += blockDim.x) {
                const int token = working[item];
                const int hit_slot = target_inverse[token];
                const bool is_missing = hit_slot < 0;
                if (!is_missing) {
                    // Record hit slot directly, eliminating the post-update
                    // target_inverse gather pass over working_count.
                    compact_remap_scratch[logical_begin + item] =
                        base_physical + hit_slot;
                }
                const unsigned int active_mask = __activemask();
                const unsigned int mask = __ballot_sync(active_mask, is_missing);
                int base = 0;
                if (lane == 0 && mask != 0) {
                    base = atomicAdd(&missing_count, __popc(mask));
                }
                base = __shfl_sync(active_mask, base, 0);
                const unsigned int lower = lane == 0
                    ? 0u : mask & ((1u << lane) - 1u);
                if (is_missing) {
                    const int miss_idx = base + __popc(lower);
                    missing[miss_idx] = token;
                    smem_miss_item[miss_idx] = static_cast<uint16_t>(item);
                }
            }
            __syncthreads();
            const int m_count = missing_count;
            select_bitset_victims(
                target_slots, current_desired, capacity, m_count, scratch,
                &destination_count);
            if (threadIdx.x == 0) {
                if (destination_count < m_count) {
                    code = kFinalPlacementFailed;
                }
                const int descriptor_capacity =
                    (execution_round_offsets[round + 1] -
                     execution_round_offsets[round]) * topk;
                descriptor_offset = atomicAdd(
                    round_kv_prepare_counts + round, m_count);
                if (descriptor_offset + m_count > descriptor_capacity) {
                    code = kFinalPlacementFailed;
                }
            }
            __syncthreads();
            if (code != kOk) {
                if (threadIdx.x == 0) {
                    status[active] = code;
                }
                clear_request_remap(
                    physical_remap, total_q_rows, topk, q_begin, q_end);
                return;
            }
            PrefillKvPrepareDescriptor* descriptors = kv_prepare_descriptors +
                static_cast<int64_t>(execution_round_offsets[round]) * topk +
                descriptor_offset;
            for (int item = threadIdx.x; item < m_count; item += blockDim.x) {
                const int token = missing[item];
                const int slot = scratch[item];
                const int victim = target_slots[slot];
                if (victim >= 0) {
                    target_inverse[victim] = -1;
                }
                target_slots[slot] = token;
                target_inverse[token] = slot;
                compact_remap_scratch[logical_begin + smem_miss_item[item]] =
                    base_physical + slot;
                int kind = 0;
                int src = -1;
                if (source_inverse[token] >= 0) {
                    kind = 2;
                    src = source_inverse[token];
                } else if (token >= fresh_begin && token < kv_len) {
                    kind = 3;
                    src = q_begin + token - fresh_begin;
                } else if (token < ready) {
                    kind = 1;
                    src = token;
                } else {
                    atomicCAS(&code, kOk, kTokenNotReady);
                }
                descriptors[item] = {
                    static_cast<uint32_t>(kind),
                    static_cast<uint32_t>(active),
                    static_cast<uint32_t>(src),
                    static_cast<uint32_t>(slot),
                };
            }
        }
        __syncthreads();
        if (code != kOk) {
            if (threadIdx.x == 0) {
                status[active] = code;
            }
            clear_request_remap(
                physical_remap, total_q_rows, topk, q_begin, q_end);
            return;
        }
        // Flush precomputed word_offsets from SMEM to current_desired via
        // coalesced 128-bit stores (no second bitset scan).
        const uint4* off_v4 = reinterpret_cast<const uint4*>(smem_word_offsets);
        for (int v = threadIdx.x; v < req_vec4; v += blockDim.x) {
            store_vec4_words(current_desired, v, request_words, aligned, off_v4[v]);
        }
        if (threadIdx.x == 0) {
            status[active] = code;
        }
        __syncthreads();
    }
}

__global__ void remap_ragged_prefill_kernel(
    const int* __restrict__ logical_topk, int total_q_rows, int topk,
    const int* __restrict__ request_round_offsets,
    const int* __restrict__ request_round_counts,
    const int* __restrict__ kv_lens,
    const unsigned int* __restrict__ round_bits,
    const unsigned int* __restrict__ word_offsets,
    const int* __restrict__ compact_source,
    int* __restrict__ physical_remap,
    int* __restrict__ status,
    int n, int max_rounds, int launch_words, int capacity) {
    extern __shared__ int compact_slots[];
    const int active = blockIdx.x / max_rounds;
    const int local_round = blockIdx.x % max_rounds;
    if (active >= n || status[active] != kOk ||
        local_round >= request_round_counts[active]) {
        return;
    }
    const int* offsets = request_round_offsets +
        static_cast<int64_t>(active) * (max_rounds + 1);
    const int row_begin = offsets[local_round];
    const int row_end = offsets[local_round + 1];
    const int64_t logical_begin = static_cast<int64_t>(row_begin) * topk;
    const int64_t logical_end = static_cast<int64_t>(row_end) * topk;
    const int kv_len = kv_lens[active];
    const int request_words = (kv_len + 31) / 32;
    const unsigned int* bits = round_bits +
        (static_cast<int64_t>(active) * max_rounds + local_round) * launch_words;
    const unsigned int* prefixes = word_offsets +
        (static_cast<int64_t>(active) * max_rounds + local_round) * launch_words;
    const int final_word = request_words - 1;
    const int union_count = prefixes[final_word] + __popc(bits[final_word]);
    if (union_count > capacity) {
        if (threadIdx.x == 0) {
            atomicCAS(status + active, kOk, kFinalPlacementFailed);
        }
        return;
    }
    const int full_v4 = union_count >> 2;
    if ((topk & 3) == 0) {
        const int4* src_v4 = reinterpret_cast<const int4*>(compact_source + logical_begin);
        int4* dst_v4 = reinterpret_cast<int4*>(compact_slots);
        for (int v = threadIdx.x; v < full_v4; v += blockDim.x) {
            dst_v4[v] = src_v4[v];
        }
        for (int item = (full_v4 << 2) + threadIdx.x; item < union_count; item += blockDim.x) {
            compact_slots[item] = compact_source[logical_begin + item];
        }
    } else {
        for (int item = threadIdx.x; item < union_count; item += blockDim.x) {
            compact_slots[item] = compact_source[logical_begin + item];
        }
    }
    __syncthreads();

    auto remap_one = [&](int token) -> int {
        if (token < 0 || token >= kv_len) {
            return -1;
        }
        const int word = token >> 5;
        const int bit = token & 31;
        const unsigned int lower = bit ? (bits[word] & ((1u << bit) - 1u)) : 0u;
        const int rank = prefixes[word] + __popc(lower);
        if (rank < 0 || rank >= union_count) {
            atomicCAS(status + active, kOk, kRemapFailed);
            return -1;
        }
        return compact_slots[rank];
    };

    if ((topk & 3) == 0) {
        const int64_t v_begin = logical_begin >> 2;
        const int64_t v_end = logical_end >> 2;
        const int4* in_v4 = reinterpret_cast<const int4*>(logical_topk);
        int4* out_v4 = reinterpret_cast<int4*>(physical_remap);
        for (int64_t v = v_begin + blockIdx.y * blockDim.x + threadIdx.x;
             v < v_end; v += static_cast<int64_t>(blockDim.x) * gridDim.y) {
            const int4 t = in_v4[v];
            out_v4[v] = {
                remap_one(t.x), remap_one(t.y), remap_one(t.z), remap_one(t.w)};
        }
    } else {
        for (int64_t index = logical_begin + blockIdx.y * blockDim.x + threadIdx.x;
             index < logical_end; index += blockDim.x * gridDim.y) {
            physical_remap[index] = remap_one(logical_topk[index]);
        }
    }
}

void configure_prefill_planner_dynamic_smem() {
    int device = 0;
    C10_CUDA_CHECK(cudaGetDevice(&device));
    static std::atomic<unsigned long long> configured_devices{0};
    const unsigned long long bit = device < 64 ? 1ull << device : 0;
    if (bit != 0 &&
        (configured_devices.load(std::memory_order_acquire) & bit) != 0) {
        return;
    }
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        build_ragged_chunk_bits_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        kMaxPlannerDynamicSmem));
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        build_ragged_request_rounds_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        kMaxSpeculativeSmem));
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        build_ragged_desired_bits_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        kMaxPlannerDynamicSmem));
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        prepare_ragged_prefill_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        kMaxPrepareSmem));
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        remap_ragged_prefill_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        32 * 1024 * sizeof(int)));
    if (bit != 0) {
        configured_devices.fetch_or(bit, std::memory_order_release);
    }
}

}  // namespace

void run_planner(
    const at::Tensor& logical_topk,
    const at::Tensor& cu_seqlens_q,
    const at::Tensor& request_indices,
    const at::Tensor& expected_epochs,
    const at::Tensor& kv_lens,
    const at::Tensor& host_ready_lens,
    const at::Tensor& request_epoch,
    at::Tensor& bank_token_to_slot,
    at::Tensor& bank_slot_to_token,
    at::Tensor& working_tokens,
    at::Tensor& missing_tokens,
    at::Tensor& lru_scratch,
    at::Tensor& chunk_bits,
    at::Tensor& desired_bits,
    at::Tensor& request_round_offsets,
    at::Tensor& request_round_counts,
    at::Tensor& actual_rounds,
    at::Tensor& kv_prepare_descriptors,
    at::Tensor& round_kv_prepare_counts,
    at::Tensor& execution_round_offsets,
    at::Tensor& execution_row_ids,
    at::Tensor& physical_remap,
    at::Tensor& compact_remap_scratch,
    at::Tensor& phase_state,
    at::Tensor& status,
    int64_t max_seqlen_k,
    int64_t max_rounds,
    int64_t layer_id) {
    TORCH_CHECK(logical_topk.is_cuda() && logical_topk.is_contiguous() &&
                logical_topk.dtype() == at::kInt && logical_topk.dim() == 3 &&
                logical_topk.size(1) == 1,
                "logical_topk must be CUDA int32 [total_q_rows, 1, topk]");
    TORCH_CHECK(cu_seqlens_q.is_cuda() && cu_seqlens_q.is_contiguous() &&
                cu_seqlens_q.dtype() == at::kInt && cu_seqlens_q.dim() == 1,
                "cu_seqlens_q must be contiguous CUDA int32 [n + 1]");
    TORCH_CHECK(request_indices.is_cuda() && request_indices.is_contiguous() &&
                request_indices.dtype() == at::kInt && request_indices.dim() == 1,
                "request_indices must be contiguous CUDA int32 [n]");
    const int64_t n = request_indices.numel();
    const int64_t total = logical_topk.size(0);
    const int64_t topk = logical_topk.size(2);
    TORCH_CHECK(bank_token_to_slot.is_cuda() && bank_token_to_slot.is_contiguous() &&
                bank_token_to_slot.dtype() == at::kInt && bank_token_to_slot.dim() == 3,
                "bank_token_to_slot must be contiguous CUDA int32 [n, 2, max_context]");
    TORCH_CHECK(bank_slot_to_token.is_cuda() && bank_slot_to_token.is_contiguous() &&
                bank_slot_to_token.dtype() == at::kInt && bank_slot_to_token.dim() == 3,
                "bank_slot_to_token must be contiguous CUDA int32 [n, 2, capacity]");
    const int64_t capacity = bank_slot_to_token.size(2);
    const int64_t max_context = bank_token_to_slot.size(2);
    TORCH_CHECK(n > 0 && max_rounds > 0 && max_rounds <= kWideThreads &&
                cu_seqlens_q.numel() == n + 1,
                "ragged Prefill requires a non-empty batch and max_rounds <= 1024");
    TORCH_CHECK((capacity == 16384 || capacity == 32768) && max_context > 0 &&
                    max_context <= kMaxContext,
                "Prefill requires 16384- or 32768-slot banks and max_context <= 1M");
    TORCH_CHECK(max_seqlen_k > 0 && max_seqlen_k <= max_context,
                "max_seqlen_k must be in [1, max_context]");
    auto check_active = [&](const at::Tensor& tensor, const char* name) {
        TORCH_CHECK(tensor.is_cuda() && tensor.is_contiguous() &&
                    tensor.dtype() == at::kInt && tensor.dim() == 1 &&
                    tensor.numel() == n, name,
                    " must be contiguous CUDA int32 [n]");
    };
    check_active(expected_epochs, "expected_epochs");
    check_active(kv_lens, "kv_lens");
    TORCH_CHECK(host_ready_lens.is_cuda() && host_ready_lens.is_contiguous() &&
                host_ready_lens.dtype() == at::kInt && host_ready_lens.dim() == 2,
                "host_ready_lens must be contiguous CUDA int32 [layers, requests]");
    TORCH_CHECK(request_epoch.is_cuda() && request_epoch.is_contiguous() &&
                request_epoch.dtype() == at::kInt && request_epoch.dim() == 1 &&
                request_epoch.numel() == host_ready_lens.size(1),
                "request_epoch must match Host requests");
    TORCH_CHECK(layer_id >= 0 && layer_id < host_ready_lens.size(0),
                "layer_id out of range");
    TORCH_CHECK(bank_token_to_slot.sizes() ==
                    at::IntArrayRef({n, 2, max_context}),
                "bank_token_to_slot has an invalid shape");
    TORCH_CHECK(bank_slot_to_token.sizes() ==
                    at::IntArrayRef({n, 2, capacity}),
                "batched bank state has an invalid shape");
    TORCH_CHECK(working_tokens.sizes() == at::IntArrayRef({n, capacity}) &&
                missing_tokens.sizes() == at::IntArrayRef({n, capacity}) &&
                lru_scratch.sizes() == at::IntArrayRef({n, capacity}),
                "ragged token workspaces have an invalid shape");
    const int64_t launch_words = (max_seqlen_k + 31) / 32;
    const int64_t required_bitset_words = n * max_rounds * launch_words;
    TORCH_CHECK(chunk_bits.dim() == 1 &&
                    chunk_bits.numel() >= required_bitset_words,
                "ragged chunk bitset arena is too small");
    TORCH_CHECK(desired_bits.dim() == 1 &&
                    desired_bits.numel() >= required_bitset_words,
                "ragged desired bitset arena is too small");
    TORCH_CHECK(request_round_offsets.sizes() ==
                    at::IntArrayRef({n, max_rounds + 1}) &&
                request_round_counts.numel() == n && actual_rounds.numel() == 1,
                "ragged round workspaces have an invalid shape");
    TORCH_CHECK(kv_prepare_descriptors.sizes() ==
                    at::IntArrayRef({total * topk, 4}) &&
                round_kv_prepare_counts.numel() == max_rounds,
                "ragged KV preparation workspaces have an invalid shape");
    TORCH_CHECK(execution_round_offsets.numel() == max_rounds + 1 &&
                execution_row_ids.numel() == total,
                "ragged execution layout workspaces have an invalid shape");
    TORCH_CHECK(physical_remap.sizes() == logical_topk.sizes() &&
                compact_remap_scratch.sizes() == logical_topk.sizes() &&
                status.numel() >= n,
                "ragged output workspaces have an invalid shape");
    TORCH_CHECK(phase_state.numel() == 32,
                "Prefill phase state must be exactly 128 bytes");
    const at::Tensor* integer_tensors[] = {
        &cu_seqlens_q, &request_indices, &expected_epochs, &kv_lens,
        &host_ready_lens, &request_epoch, &bank_token_to_slot,
        &bank_slot_to_token, &working_tokens, &missing_tokens, &lru_scratch,
        &chunk_bits, &desired_bits, &request_round_offsets,
        &request_round_counts, &actual_rounds, &kv_prepare_descriptors,
        &round_kv_prepare_counts, &execution_round_offsets, &execution_row_ids,
        &physical_remap, &compact_remap_scratch, &phase_state, &status};
    const auto device = logical_topk.device();
    for (const auto* tensor : integer_tensors) {
        TORCH_CHECK(tensor->is_cuda() && tensor->is_contiguous() &&
                    tensor->dtype() == at::kInt && tensor->device() == device,
                    "Prefill Planner workspaces must be contiguous CUDA int32 on one device");
    }
    const c10::cuda::CUDAGuard guard(logical_topk.device());
    const auto stream = at::cuda::getCurrentCUDAStream();
    configure_prefill_planner_dynamic_smem();
    C10_CUDA_CHECK(cudaMemsetAsync(
        status.data_ptr<int>(), 0, n * sizeof(int), stream));
    const int padded_words = static_cast<int>(((launch_words + 3) / 4) * 4);
    const int padded_bytes = padded_words * static_cast<int>(sizeof(unsigned int));
    const int num_vec4 = padded_words >> 2;
    const int summary_stride = (num_vec4 + 31) >> 5;
    const bool use_spec_buf = (2 * padded_bytes) <= kMaxSpeculativeSmem;
    const int rounds_smem = use_spec_buf ? (2 * padded_bytes) : padded_bytes;
    const int prepare_smem =
        padded_bytes + static_cast<int>(capacity * sizeof(uint16_t));

    const int64_t super_rounds = max_rounds >> 2;
    const int64_t super_bits_words = n * super_rounds * launch_words;
    const int64_t chunk_sum_words = n * max_rounds * summary_stride;
    const int64_t super_sum_words = n * super_rounds * summary_stride;
    const bool use_super_chunks = (max_rounds >= 16) && (super_rounds > 0) &&
        (super_bits_words + chunk_sum_words + super_sum_words <= desired_bits.numel());

    unsigned int* desired_ptr =
        reinterpret_cast<unsigned int*>(desired_bits.data_ptr<int>());
    unsigned int* super_bits_ptr = use_super_chunks ? desired_ptr : nullptr;
    unsigned int* chunk_sum_ptr =
        use_super_chunks ? (desired_ptr + super_bits_words) : desired_ptr;
    unsigned int* super_sum_ptr =
        use_super_chunks ? (chunk_sum_ptr + chunk_sum_words) : nullptr;

    // desired_bits is unused during the first kernels; repurpose it to store
    // compact 1-bit-per-uint4 summaries and (when max_rounds >= 16) parallel
    // 4-chunk super-chunks that cut single-SM round-packing traffic by ~4x.
    build_ragged_chunk_bits_kernel<<<n * max_rounds, kThreads,
                                      padded_bytes, stream>>>(
        logical_topk.data_ptr<int>(), total, topk,
        cu_seqlens_q.data_ptr<int>(), kv_lens.data_ptr<int>(), n, max_rounds,
        launch_words, summary_stride, max_seqlen_k,
        reinterpret_cast<unsigned int*>(chunk_bits.data_ptr<int>()),
        chunk_sum_ptr,
        status.data_ptr<int>());
    if (use_super_chunks) {
        premerge_ragged_super_chunks_kernel<<<n * super_rounds, kThreads, 0, stream>>>(
            cu_seqlens_q.data_ptr<int>(), kv_lens.data_ptr<int>(),
            n, max_rounds, super_rounds, launch_words, summary_stride,
            reinterpret_cast<const unsigned int*>(chunk_bits.data_ptr<int>()),
            chunk_sum_ptr, super_bits_ptr, super_sum_ptr,
            status.data_ptr<int>());
    }
    build_ragged_request_rounds_kernel<<<n, kWideThreads, rounds_smem, stream>>>(
        cu_seqlens_q.data_ptr<int>(), kv_lens.data_ptr<int>(), n, max_rounds,
        super_rounds, capacity, launch_words, summary_stride, padded_words,
        use_spec_buf, use_super_chunks,
        reinterpret_cast<unsigned int*>(chunk_bits.data_ptr<int>()),
        chunk_sum_ptr, super_bits_ptr, super_sum_ptr,
        request_round_offsets.data_ptr<int>(),
        request_round_counts.data_ptr<int>(), status.data_ptr<int>());
    build_ragged_execution_schedule_kernel<<<1, kWideThreads, 0, stream>>>(
        request_round_offsets.data_ptr<int>(),
        request_round_counts.data_ptr<int>(), n, max_rounds,
        actual_rounds.data_ptr<int>(), execution_round_offsets.data_ptr<int>(),
        execution_row_ids.data_ptr<int>(), round_kv_prepare_counts.data_ptr<int>(),
        phase_state.data_ptr<int>());
    build_ragged_desired_bits_kernel<<<n * max_rounds, kWideThreads,
                                        padded_bytes, stream>>>(
        reinterpret_cast<const unsigned int*>(chunk_bits.data_ptr<int>()),
        launch_words, kv_lens.data_ptr<int>(),
        request_round_counts.data_ptr<int>(),
        reinterpret_cast<unsigned int*>(desired_bits.data_ptr<int>()),
        status.data_ptr<int>(), n, max_rounds, capacity);
    prepare_ragged_prefill_kernel<<<n, kWideThreads, prepare_smem, stream>>>(
        total, topk,
        cu_seqlens_q.data_ptr<int>(), request_round_offsets.data_ptr<int>(),
        request_round_counts.data_ptr<int>(), actual_rounds.data_ptr<int>(),
        execution_round_offsets.data_ptr<int>(),
        reinterpret_cast<const unsigned int*>(chunk_bits.data_ptr<int>()),
        reinterpret_cast<unsigned int*>(desired_bits.data_ptr<int>()),
        launch_words, padded_words,
        request_indices.data_ptr<int>(), expected_epochs.data_ptr<int>(),
        kv_lens.data_ptr<int>(),
        host_ready_lens.data_ptr<int>(), request_epoch.data_ptr<int>(),
        bank_token_to_slot.data_ptr<int>(),
        bank_slot_to_token.data_ptr<int>(),
        working_tokens.data_ptr<int>(), missing_tokens.data_ptr<int>(),
        lru_scratch.data_ptr<int>(),
        reinterpret_cast<PrefillKvPrepareDescriptor*>(
            kv_prepare_descriptors.data_ptr<int>()),
        round_kv_prepare_counts.data_ptr<int>(),
        physical_remap.data_ptr<int>(),
        compact_remap_scratch.data_ptr<int>(),
        status.data_ptr<int>(), n, max_rounds, layer_id,
        request_epoch.size(0), capacity, max_context,
        prefill_no_reuse_enabled());
    remap_ragged_prefill_kernel<<<
        dim3(n * max_rounds, 8), kWideThreads, capacity * sizeof(int), stream>>>(
        logical_topk.data_ptr<int>(), total, topk,
        request_round_offsets.data_ptr<int>(),
        request_round_counts.data_ptr<int>(), kv_lens.data_ptr<int>(),
        reinterpret_cast<const unsigned int*>(chunk_bits.data_ptr<int>()),
        reinterpret_cast<const unsigned int*>(desired_bits.data_ptr<int>()),
        compact_remap_scratch.data_ptr<int>(), physical_remap.data_ptr<int>(),
        status.data_ptr<int>(), n, max_rounds, launch_words, capacity);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace sm90::dsa_cache::prefill

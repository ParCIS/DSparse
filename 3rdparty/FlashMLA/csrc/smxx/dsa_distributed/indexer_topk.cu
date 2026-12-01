// Candidate packing and exact global TopK adapted from SGLang a85383d8e7
// (Apache-2.0). Public symbols are intentionally new FlashMLA interfaces.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <torch/all.h>

#include <cstdint>

#include "smxx/dsa_distributed/radix_topk.cuh"
#include "smxx/dsa_distributed/topk_partition.cuh"

namespace flash_mla::distributed {

using radix_topk::convert_to_uint32;
using radix_topk::DenseScoreAccessor;
using radix_topk::kThreadsPerBlock;
using radix_topk::select;
static_assert(radix_topk::TopK == kTopK);

struct alignas(8) TopKCandidate {
  int32_t score_bits;
  int32_t logical_position;
};
static_assert(sizeof(TopKCandidate) == 8);

constexpr int32_t kInvalidScoreBits = -0x800000;
constexpr int32_t kInvalidPosition = -1;

__device__ __forceinline__ int clamp_length(int value, int width) {
  value = value < 0 ? 0 : value;
  return value > width ? width : value;
}

__device__ __forceinline__ int clamp_candidate_length(int value, int length) {
  value = value < 0 ? 0 : value;
  value = value > kTopK ? kTopK : value;
  return value > length ? length : value;
}

struct CandidateScoreAccessor {
  static constexpr int kMaxCachedWorld = 8;
  const TopKCandidate* candidates;
  const int32_t* recv_offsets;
  const int32_t* query_source_offsets;
  int num_queries;
  int world_size;
  bool fixed_width = false;
  const int32_t* smem_recv_offsets = nullptr;
  const int32_t* smem_source_offsets = nullptr;

  __device__ __forceinline__ TopKCandidate candidate(int dense_position) const {
    if (fixed_width) {
      const int source_rank = dense_position >> 11;
      const int local_offset = dense_position & (kTopK - 1);
      return candidates[smem_recv_offsets[source_rank] + local_offset];
    }
    int low = 0;
    int high = world_size;
    while (low < high) {
      const int middle = (low + high) >> 1;
      if (smem_source_offsets[middle] <= dense_position) low = middle + 1;
      else high = middle;
    }
    const int source_rank = low > 0 ? low - 1 : 0;
    return candidates[smem_recv_offsets[source_rank] + dense_position -
                      smem_source_offsets[source_rank]];
  }
};

__device__ __forceinline__ void init_candidate_accessor_for_query(
    CandidateScoreAccessor& candidates,
    int query,
    int candidate_length,
    int32_t* smem_recv,
    int32_t* smem_source,
    int* smem_fixed_width) {
  const int thread = threadIdx.x;
  if (thread < candidates.world_size) {
    const int idx = thread * candidates.num_queries + query;
    smem_recv[thread] = candidates.recv_offsets[idx];
    smem_source[thread] = candidates.query_source_offsets[idx];
  }
  __syncthreads();
  candidates.smem_recv_offsets = smem_recv;
  candidates.smem_source_offsets = smem_source;
  if (thread == 0) {
    int fixed = (candidate_length == candidates.world_size * kTopK) ? 1 : 0;
    for (int source = 0; source < candidates.world_size; ++source) {
      if (smem_source[source] != source * kTopK) {
        fixed = 0;
      }
    }
    *smem_fixed_width = fixed;
  }
  __syncthreads();
  candidates.fixed_width = (*smem_fixed_width != 0);
}

// Register-resident 11-bit (2048-bin) radix merge for distributed TopK
// candidates (candidate_length <= MaxItems * 1024 <= 16384 for world_size <= 8).
// Performs a single coalesced 64-bit load per candidate into registers, then
// finishes all radix passes (11 + 11 + 10 = 32 exact FP32 bits) with zero
// further global memory reads.
template <int MaxItems>
static __device__ __forceinline__ void select_candidates_reg11(
    const CandidateScoreAccessor& candidates,
    int candidate_length,
    int32_t* __restrict__ output_positions) {
  constexpr int kBlockSize = kThreadsPerBlock;
  constexpr int kBins = 2048;
  constexpr uint32_t kMask11 = kBins - 1;
  constexpr uint32_t kMask10 = 1023u;

  alignas(128) __shared__ int histogram[kBins + 1];
  alignas(128) __shared__ int warp_totals[32];
  alignas(128) __shared__ int warp_suffix[32];
  alignas(128) __shared__ int smem_threshold_bin;
  alignas(128) __shared__ int smem_above_count;
  alignas(128) __shared__ int smem_counter;
  alignas(128) __shared__ int smem_tie_counter;

  const int thread = threadIdx.x;
  const int lane = thread & 31;
  const int warp = thread >> 5;

  histogram[2 * thread] = 0;
  histogram[2 * thread + 1] = 0;
  if (thread == 0) {
    histogram[kBins] = 0;
    smem_counter = 0;
    smem_tie_counter = 0;
  }
  __syncthreads();

  uint32_t reg_key[MaxItems];
  int32_t reg_pos[MaxItems];
  uint32_t active_mask = 0u;

#pragma unroll
  for (int i = 0; i < MaxItems; ++i) {
    const int idx = thread + i * kBlockSize;
    if (idx < candidate_length) {
      const TopKCandidate cand = candidates.candidate(idx);
      const uint32_t key = convert_to_uint32(__int_as_float(cand.score_bits));
      reg_key[i] = key;
      reg_pos[i] = cand.logical_position;
      active_mask |= (1u << i);
      atomicAdd(&histogram[key >> 21], 1);
    }
  }
  __syncthreads();

  const auto scan_and_find_threshold = [&](int remaining_k) {
    const int a = histogram[2 * thread];
    const int b = histogram[2 * thread + 1];
    const int pair_sum = a + b;
    int val = pair_sum;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int n = __shfl_down_sync(0xffffffffu, val, off);
      if (lane + off < 32) val += n;
    }
    if (lane == 0) warp_totals[warp] = val;
    __syncthreads();

    if (thread < 32) {
      int wv = warp_totals[thread];
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const int n = __shfl_down_sync(0xffffffffu, wv, off);
        if (thread + off < 32) wv += n;
      }
      warp_suffix[thread] = wv - warp_totals[thread];
    }
    __syncthreads();

    const int higher = (val - pair_sum) + warp_suffix[warp];
    histogram[2 * thread + 1] = b + higher;
    histogram[2 * thread] = pair_sum + higher;
    __syncthreads();

    const int c0 = histogram[2 * thread];
    const int c1 = histogram[2 * thread + 1];
    const int c2 = histogram[2 * thread + 2];
    if (c0 > remaining_k && c1 <= remaining_k) {
      smem_threshold_bin = 2 * thread;
      smem_above_count = c1;
    } else if (c1 > remaining_k && c2 <= remaining_k) {
      smem_threshold_bin = 2 * thread + 1;
      smem_above_count = c2;
    }
    __syncthreads();
  };

  int remaining_k = kTopK;
  constexpr int kShifts[3] = {21, 10, 0};
  constexpr uint32_t kMasks[3] = {kMask11, kMask11, kMask10};

#pragma unroll
  for (int pass = 0; pass < 3; ++pass) {
    if (pass > 0) {
      histogram[2 * thread] = 0;
      histogram[2 * thread + 1] = 0;
      __syncthreads();
      if (active_mask != 0u) {
#pragma unroll
        for (int i = 0; i < MaxItems; ++i) {
          if (active_mask & (1u << i)) {
            atomicAdd(&histogram[(reg_key[i] >> kShifts[pass]) & kMasks[pass]], 1);
          }
        }
      }
      __syncthreads();
    }

    scan_and_find_threshold(remaining_k);
    const int threshold_bin = smem_threshold_bin;
    remaining_k -= smem_above_count;

    if (active_mask != 0u) {
      uint32_t next_mask = 0u;
#pragma unroll
      for (int i = 0; i < MaxItems; ++i) {
        if (active_mask & (1u << i)) {
          const int bin =
              static_cast<int>((reg_key[i] >> kShifts[pass]) & kMasks[pass]);
          if (bin > threshold_bin) {
            output_positions[atomicAdd(&smem_counter, 1)] = reg_pos[i];
          } else if (bin == threshold_bin) {
            if (pass == 2 && remaining_k > 0) {
              const int tie_rank = atomicAdd(&smem_tie_counter, 1);
              if (tie_rank < remaining_k) {
                output_positions[kTopK - remaining_k + tie_rank] = reg_pos[i];
              }
            } else {
              next_mask |= (1u << i);
            }
          }
        }
      }
      active_mask = next_mask;
    }

    if (remaining_k == 0) break;
  }
  __syncthreads();
}

__global__ __launch_bounds__(kThreadsPerBlock) void pack_local_candidates_kernel(
    const float* __restrict__ scores,
    const int32_t* __restrict__ lengths,
    const int32_t* __restrict__ score_starts,
    const int32_t* __restrict__ logical_positions,
    const int32_t* __restrict__ send_offsets,
    const int32_t* __restrict__ candidate_lengths,
    TopKCandidate* __restrict__ send_candidates,
    int64_t score_stride,
    int width) {
  const int query = blockIdx.x;
  const int thread = threadIdx.x;
  const int start = clamp_length(score_starts[query], width);
  const float* query_scores =
      scores + static_cast<int64_t>(query) * score_stride + start;
  const int length = clamp_length(lengths[query], width - start);
  const int32_t* query_positions = logical_positions + start;
  const int candidate_length = clamp_candidate_length(candidate_lengths[query], length);
  const int destination_start = send_offsets[query];
  if (length <= kTopK) {
    for (int column = thread; column < kTopK; column += kThreadsPerBlock) {
      send_candidates[destination_start + column] = column < candidate_length
          ? TopKCandidate{__float_as_int(query_scores[column]), query_positions[column]}
          : TopKCandidate{kInvalidScoreBits, kInvalidPosition};
    }
    return;
  }
  if (candidate_length == 0) {
    for (int column = thread; column < kTopK; column += kThreadsPerBlock) {
      send_candidates[destination_start + column] =
          TopKCandidate{kInvalidScoreBits, kInvalidPosition};
    }
    return;
  }
  __shared__ int selected_indices[kTopK];
  select(DenseScoreAccessor{query_scores, 0}, selected_indices, length);
  for (int column = thread; column < kTopK; column += kThreadsPerBlock) {
    if (column < candidate_length) {
      const int selected = selected_indices[column];
      send_candidates[destination_start + column] = TopKCandidate{
          __float_as_int(query_scores[selected]), query_positions[selected]};
    } else {
      send_candidates[destination_start + column] =
          TopKCandidate{kInvalidScoreBits, kInvalidPosition};
    }
  }
}

__global__ void materialize_decode_metadata_kernel(
    const int32_t* __restrict__ sequence_lengths,
    const int32_t* __restrict__ num_real_requests,
    int32_t* __restrict__ local_token_counts,
    int32_t* __restrict__ local_score_starts,
    int32_t* __restrict__ query_source_offsets,
    int32_t* __restrict__ query_candidate_lengths,
    int num_queries,
    int local_reducer_queries,
    int rank,
    int world_size,
    int reducer_query_offset) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  const int active_queries = min(max(num_real_requests[0], 0), num_queries);
  int score_start = 0;
  for (int query = 0; query < num_queries; ++query) {
    const int length = query < active_queries ? max(sequence_lengths[query], 0) : 0;
    const int local_count = max(length + world_size - 1 - rank, 0) / world_size;
    local_token_counts[query] = local_count;
    local_score_starts[query] = score_start;
    score_start += local_count;
  }
  for (int local_query = 0; local_query < local_reducer_queries; ++local_query) {
    const int query = reducer_query_offset + local_query;
    const int length = query < active_queries ? max(sequence_lengths[query], 0) : 0;
    int source_offset = 0;
    for (int source = 0; source < world_size; ++source) {
      const int index = source * local_reducer_queries + local_query;
      const int source_count = max(length + world_size - 1 - source, 0) / world_size;
      query_source_offsets[index] = source_offset;
      source_offset += min(source_count, kTopK);
    }
    query_candidate_lengths[local_query] = source_offset;
  }
}

__global__ void prepare_sglang_decode_step_kernel(
    const int64_t* __restrict__ req_pool_indices,
    const int32_t* __restrict__ sequence_lengths,
    const int32_t* __restrict__ num_real_requests,
    const int32_t* __restrict__ request_epoch,
    const int32_t* __restrict__ indexer_page_table,
    int32_t* __restrict__ mapped_sequence_lengths,
    int32_t* __restrict__ request_indices,
    int32_t* __restrict__ local_token_counts,
    int32_t* __restrict__ local_score_starts,
    int32_t* __restrict__ query_source_offsets,
    int32_t* __restrict__ query_candidate_lengths,
    int32_t* __restrict__ owner_page_table,
    int64_t* __restrict__ index_store_locs,
    int32_t* __restrict__ status,
    int batch,
    int dummy_slot_begin,
    int owner_pages_per_slot,
    int local_reducer_queries,
    int rank,
    int world_size,
    int reducer_query_offset) {
  const int query = blockIdx.x;
  if (query >= batch) return;

  __shared__ int slot;
  __shared__ int length;
  if (threadIdx.x == 0) {
    const int active = min(max(num_real_requests[0], 0), batch);
    const int dummy_slot = dummy_slot_begin + query;
    int mapped_slot = dummy_slot;
    int mapped_length = 1;
    int valid = 0;
    int code = 0;
    if (query < active) {
      const int64_t req_pool_index = req_pool_indices[query];
      if (req_pool_index <= 0 || req_pool_index >= dummy_slot_begin) {
        code = 1;
      } else if (request_epoch[req_pool_index] <= 0) {
        code = 2;
      } else if (sequence_lengths[query] <= 0) {
        code = 3;
      } else {
        mapped_slot = req_pool_index;
        mapped_length = sequence_lengths[query];
        valid = 1;
      }
    }
    if (code != 0) {
      atomicCAS(status, 0, code);
      mapped_slot = dummy_slot;
      mapped_length = 1;
    }
    slot = mapped_slot;
    length = valid ? mapped_length : 0;
    mapped_sequence_lengths[query] = mapped_length;
    request_indices[query] = mapped_slot;

    const int local_count =
        max(length + world_size - 1 - rank, 0) / world_size;
    local_token_counts[query] = local_count;
    local_score_starts[query] = 0;

    const int logical_position = mapped_length - 1;
    const int owner_position = logical_position / world_size;
    const int owner_page = owner_position / 64;
    const int page_id = indexer_page_table[
        static_cast<int64_t>(mapped_slot) * owner_pages_per_slot + owner_page];
    index_store_locs[query] =
        valid && logical_position % world_size == rank && page_id >= 0
            ? static_cast<int64_t>(page_id) * 64 + owner_position % 64
            : -1;

    const int local_query = query - reducer_query_offset;
    if (local_query >= 0 && local_query < local_reducer_queries) {
      int source_offset = 0;
      for (int source = 0; source < world_size; ++source) {
        const int index = source * local_reducer_queries + local_query;
        query_source_offsets[index] = source_offset;
        const int source_count =
            max(length + world_size - 1 - source, 0) / world_size;
        source_offset += min(source_count, kTopK);
      }
      query_candidate_lengths[local_query] = source_offset;
    }
  }
  __syncthreads();

  for (int page = threadIdx.x; page < owner_pages_per_slot;
       page += blockDim.x) {
    owner_page_table[static_cast<int64_t>(query) * owner_pages_per_slot + page] =
        indexer_page_table[static_cast<int64_t>(slot) * owner_pages_per_slot + page];
  }
}

__global__ __launch_bounds__(kThreadsPerBlock) void pack_decode_candidates_kernel(
    const float* __restrict__ scores,
    const int32_t* __restrict__ lengths,
    const int32_t* __restrict__ score_starts,
    TopKCandidate* __restrict__ send_candidates,
    int64_t score_stride,
    int width,
    int rank,
    int world_size) {
  const int query = blockIdx.x;
  const int thread = threadIdx.x;
  const int start = clamp_length(score_starts[query], width);
  const float* query_scores =
      scores + static_cast<int64_t>(query) * score_stride + start;
  const int length = clamp_length(lengths[query], width - start);
  const int candidate_length = min(length, kTopK);
  const int destination_start = query * kTopK;
  if (candidate_length == 0) return;
  if (length <= kTopK) {
    for (int column = thread; column < candidate_length; column += kThreadsPerBlock) {
      send_candidates[destination_start + column] = TopKCandidate{
          __float_as_int(query_scores[column]), rank + column * world_size};
    }
    return;
  }
  __shared__ int selected_indices[kTopK];
  select(DenseScoreAccessor{query_scores, 0}, selected_indices, length);
  for (int column = thread; column < candidate_length; column += kThreadsPerBlock) {
    const int selected = selected_indices[column];
    send_candidates[destination_start + column] = TopKCandidate{
        __float_as_int(query_scores[selected]), rank + selected * world_size};
  }
}

template <int MaxItems>
__global__ __launch_bounds__(kThreadsPerBlock) void select_global_topk_kernel(
    CandidateScoreAccessor candidates,
    const int32_t* __restrict__ candidate_lengths,
    int32_t* __restrict__ output) {
  const int query = blockIdx.x;
  const int thread = threadIdx.x;
  const int candidate_length =
      candidate_lengths[query] < 0 ? 0 : candidate_lengths[query];
  int32_t* query_output = output + static_cast<int64_t>(query) * kTopK;
  __shared__ int32_t smem_recv[CandidateScoreAccessor::kMaxCachedWorld];
  __shared__ int32_t smem_source[CandidateScoreAccessor::kMaxCachedWorld];
  __shared__ int smem_fixed_width;
  init_candidate_accessor_for_query(
      candidates, query, candidate_length, smem_recv, smem_source, &smem_fixed_width);
  if (candidate_length <= kTopK) {
    for (int column = thread; column < kTopK; column += kThreadsPerBlock) {
      query_output[column] =
          column < candidate_length ? candidates.candidate(column).logical_position : -1;
    }
    return;
  }
  select_candidates_reg11<MaxItems>(candidates, candidate_length, query_output);
}

template <int WorldSize>
__global__ __launch_bounds__(kThreadsPerBlock) void select_partition_topk_kernel(
    CandidateScoreAccessor candidates,
    const int32_t* __restrict__ candidate_lengths,
    int32_t* __restrict__ output) {
  constexpr int kMaxItems = (WorldSize * kTopK) / kThreadsPerBlock;
  const int query = blockIdx.x;
  const int thread = threadIdx.x;
  const int candidate_length =
      candidate_lengths[query] < 0 ? 0 : candidate_lengths[query];
  __shared__ int32_t smem_recv[CandidateScoreAccessor::kMaxCachedWorld];
  __shared__ int32_t smem_source[CandidateScoreAccessor::kMaxCachedWorld];
  __shared__ int smem_fixed_width;
  init_candidate_accessor_for_query(
      candidates, query, candidate_length, smem_recv, smem_source, &smem_fixed_width);

  __shared__ int32_t selected_positions[kTopK];
  if (candidate_length <= kTopK) {
    for (int column = thread; column < kTopK; column += kThreadsPerBlock) {
      selected_positions[column] =
          column < candidate_length ? candidates.candidate(column).logical_position : -1;
    }
    __syncthreads();
  } else {
    select_candidates_reg11<kMaxItems>(candidates, candidate_length, selected_positions);
  }
  extern __shared__ __align__(16) unsigned char workspace[];
  auto& storage = *reinterpret_cast<PartitionStorage<WorldSize>*>(workspace);
  partition_topk<WorldSize, kThreadsPerBlock, true>(
      selected_positions, output, candidates.num_queries, query, storage);
}

template <int WorldSize>
void launch_select_partition(
    const at::Tensor& candidates,
    const at::Tensor& recv_offsets,
    const at::Tensor& query_source_offsets,
    const at::Tensor& candidate_lengths,
    at::Tensor& output) {
  const auto num_queries = candidate_lengths.size(0);
  const auto stream = at::cuda::getCurrentCUDAStream().stream();
  constexpr auto partition_smem = sizeof(PartitionStorage<WorldSize>);
  select_partition_topk_kernel<WorldSize>
      <<<num_queries, kThreadsPerBlock, partition_smem, stream>>>(
      CandidateScoreAccessor{
          reinterpret_cast<const TopKCandidate*>(candidates.data_ptr<int32_t>()),
          recv_offsets.data_ptr<int32_t>(),
          query_source_offsets.data_ptr<int32_t>(),
          static_cast<int>(num_queries), WorldSize},
      candidate_lengths.data_ptr<int32_t>(),
      output.data_ptr<int32_t>());
  const auto result = cudaGetLastError();
  TORCH_CHECK(result == cudaSuccess, "fused DLI TopK partition failed: ", cudaGetErrorString(result));
}

void check_received_candidates(
    const at::Tensor& candidates,
    const at::Tensor& recv_offsets,
    const at::Tensor& query_source_offsets,
    const at::Tensor& candidate_lengths) {
  TORCH_CHECK(candidates.is_cuda() && recv_offsets.is_cuda() && query_source_offsets.is_cuda() &&
                  candidate_lengths.is_cuda(), "DLI candidate tensors must be CUDA tensors");
  TORCH_CHECK(candidates.scalar_type() == at::kInt && recv_offsets.scalar_type() == at::kInt &&
                  query_source_offsets.scalar_type() == at::kInt && candidate_lengths.scalar_type() == at::kInt,
              "DLI candidate tensors must be int32");
  TORCH_CHECK(candidates.dim() == 2 && candidates.is_contiguous() && candidates.size(1) == 2,
              "recv_candidates must be contiguous [total_candidates, 2]");
  TORCH_CHECK(recv_offsets.dim() == 2 && recv_offsets.is_contiguous(),
              "recv_offsets must be contiguous [world_size, num_queries]");
  TORCH_CHECK(query_source_offsets.dim() == 2 && query_source_offsets.is_contiguous(),
              "query_source_offsets must be contiguous [world_size, num_queries]");
  TORCH_CHECK(candidate_lengths.dim() == 1 && candidate_lengths.is_contiguous(),
              "query_candidate_lengths must be contiguous [num_queries]");
  TORCH_CHECK(recv_offsets.sizes() == query_source_offsets.sizes(), "offset shapes must match");
  TORCH_CHECK(recv_offsets.size(1) == candidate_lengths.size(0), "query dimensions must match");
  TORCH_CHECK(recv_offsets.device() == candidates.device() && query_source_offsets.device() == candidates.device() &&
                  candidate_lengths.device() == candidates.device(), "DLI tensors must use one CUDA device");
}

void run_pack_local_topk_candidates(
    const at::Tensor& scores,
    const at::Tensor& lengths,
    const at::Tensor& score_starts,
    const at::Tensor& logical_positions,
    const at::Tensor& send_offsets,
    const at::Tensor& candidate_lengths,
    at::Tensor& send_candidates) {
  TORCH_CHECK(scores.is_cuda() && lengths.is_cuda() &&
                  score_starts.is_cuda() && logical_positions.is_cuda() &&
                  send_offsets.is_cuda() && candidate_lengths.is_cuda() &&
                  send_candidates.is_cuda(),
              "DLI tensors must be CUDA tensors");
  TORCH_CHECK(scores.scalar_type() == at::kFloat, "scores must be float32");
  TORCH_CHECK(lengths.scalar_type() == at::kInt &&
                  score_starts.scalar_type() == at::kInt &&
                  logical_positions.scalar_type() == at::kInt &&
                  send_offsets.scalar_type() == at::kInt &&
                  candidate_lengths.scalar_type() == at::kInt &&
                  send_candidates.scalar_type() == at::kInt,
              "DLI metadata must be int32");
  TORCH_CHECK(scores.dim() == 2 && scores.stride(1) == 1, "scores must be [num_queries, width]");
  TORCH_CHECK(lengths.dim() == 1 && lengths.is_contiguous(), "lengths must be contiguous [num_queries]");
  TORCH_CHECK(score_starts.dim() == 1 && score_starts.is_contiguous(),
              "score_starts must be contiguous [num_queries]");
  TORCH_CHECK(logical_positions.dim() == 1 && logical_positions.is_contiguous(),
              "logical_positions must be contiguous [width]");
  TORCH_CHECK(send_offsets.dim() == 1 && send_offsets.is_contiguous() && candidate_lengths.dim() == 1 &&
                  candidate_lengths.is_contiguous(), "candidate metadata must be contiguous [num_queries]");
  TORCH_CHECK(lengths.size(0) == scores.size(0) && score_starts.size(0) == scores.size(0) &&
                  send_offsets.size(0) == scores.size(0) &&
                  candidate_lengths.size(0) == scores.size(0), "query dimensions must match");
  TORCH_CHECK(logical_positions.size(0) >= scores.size(1), "logical_positions must cover score width");
  TORCH_CHECK(send_candidates.dim() == 2 && send_candidates.is_contiguous() && send_candidates.size(1) == 2,
              "send_candidates must be contiguous [total_candidates, 2]");
  TORCH_CHECK(scores.device() == lengths.device() && scores.device() == score_starts.device() &&
                  scores.device() == logical_positions.device() &&
                  scores.device() == send_offsets.device() && scores.device() == candidate_lengths.device() &&
                  scores.device() == send_candidates.device(), "DLI tensors must use one CUDA device");
  const c10::cuda::CUDAGuard guard(scores.device());
  const auto num_queries = scores.size(0);
  if (num_queries == 0 || send_candidates.size(0) == 0) return;
  const auto stream = at::cuda::getCurrentCUDAStream().stream();
  pack_local_candidates_kernel<<<num_queries, kThreadsPerBlock, 0, stream>>>(
      scores.data_ptr<float>(), lengths.data_ptr<int32_t>(),
      score_starts.data_ptr<int32_t>(), logical_positions.data_ptr<int32_t>(),
      send_offsets.data_ptr<int32_t>(), candidate_lengths.data_ptr<int32_t>(),
      reinterpret_cast<TopKCandidate*>(send_candidates.data_ptr<int32_t>()), scores.stride(0), scores.size(1));
  const auto result = cudaGetLastError();
  TORCH_CHECK(result == cudaSuccess, "DLI candidate packing failed: ", cudaGetErrorString(result));
}

void run_materialize_decode_metadata(
    const at::Tensor& sequence_lengths,
    const at::Tensor& num_real_requests,
    at::Tensor& local_token_counts,
    at::Tensor& local_score_starts,
    at::Tensor& query_source_offsets,
    at::Tensor& query_candidate_lengths,
    int64_t rank,
    int64_t world_size,
    int64_t reducer_query_offset) {
  TORCH_CHECK(world_size == 1 || world_size == 2 || world_size == 4 ||
                  world_size == 8,
              "world_size must be 1, 2, 4, or 8");
  TORCH_CHECK(rank >= 0 && rank < world_size, "rank is out of range");
  TORCH_CHECK(sequence_lengths.is_cuda() && sequence_lengths.scalar_type() == at::kInt &&
                  sequence_lengths.dim() == 1 && sequence_lengths.is_contiguous(),
              "sequence_lengths must be contiguous CUDA int32 [num_queries]");
  TORCH_CHECK(num_real_requests.is_cuda() && num_real_requests.scalar_type() == at::kInt &&
                  num_real_requests.numel() == 1 && num_real_requests.is_contiguous(),
              "num_real_requests must be contiguous CUDA int32 [1]");
  const int64_t num_queries = sequence_lengths.numel();
  const int64_t local_queries = query_candidate_lengths.numel();
  const at::Tensor* vectors[] = {&local_token_counts, &local_score_starts};
  for (const at::Tensor* tensor : vectors) {
    TORCH_CHECK(tensor->is_cuda() && tensor->device() == sequence_lengths.device() &&
                    tensor->scalar_type() == at::kInt && tensor->is_contiguous() &&
                    tensor->dim() == 1 && tensor->numel() == num_queries,
                "Decode DLI query metadata must be CUDA int32 [num_queries]");
  }
  TORCH_CHECK(query_source_offsets.sizes() == at::IntArrayRef({world_size, local_queries}) &&
                  query_source_offsets.is_cuda() && query_source_offsets.is_contiguous() &&
                  query_source_offsets.scalar_type() == at::kInt,
              "query_source_offsets must be CUDA int32 [world_size, local_reducer_queries]");
  TORCH_CHECK(query_candidate_lengths.is_cuda() &&
                  query_candidate_lengths.scalar_type() == at::kInt &&
                  query_candidate_lengths.is_contiguous() &&
                  query_candidate_lengths.dim() == 1,
              "query_candidate_lengths must be CUDA int32 [local_reducer_queries]");
  TORCH_CHECK(reducer_query_offset >= 0 &&
                  reducer_query_offset + local_queries <= num_queries,
              "reducer query range is outside the bucket");
  TORCH_CHECK(num_real_requests.device() == sequence_lengths.device() &&
                  query_source_offsets.device() == sequence_lengths.device() &&
                  query_candidate_lengths.device() == sequence_lengths.device(),
              "Decode DLI metadata must use one CUDA device");
  const c10::cuda::CUDAGuard guard(sequence_lengths.device());
  materialize_decode_metadata_kernel<<<1, 1, 0, at::cuda::getCurrentCUDAStream()>>>(
      sequence_lengths.data_ptr<int32_t>(), num_real_requests.data_ptr<int32_t>(),
      local_token_counts.data_ptr<int32_t>(), local_score_starts.data_ptr<int32_t>(),
      query_source_offsets.data_ptr<int32_t>(),
      query_candidate_lengths.data_ptr<int32_t>(), num_queries, local_queries,
      rank, world_size, reducer_query_offset);
  const auto result = cudaGetLastError();
  TORCH_CHECK(result == cudaSuccess, "Decode DLI metadata materialization failed: ",
              cudaGetErrorString(result));
}

void run_prepare_sglang_decode_step(
    const at::Tensor& req_pool_indices,
    const at::Tensor& sequence_lengths,
    const at::Tensor& num_real_requests,
    const at::Tensor& request_epoch,
    const at::Tensor& indexer_page_table,
    at::Tensor& mapped_sequence_lengths,
    at::Tensor& request_indices,
    at::Tensor& local_token_counts,
    at::Tensor& local_score_starts,
    at::Tensor& query_source_offsets,
    at::Tensor& query_candidate_lengths,
    at::Tensor& owner_page_table,
    at::Tensor& index_store_locs,
    at::Tensor& status,
    int64_t dummy_slot_begin,
    int64_t rank,
    int64_t world_size,
    int64_t reducer_query_offset) {
  TORCH_CHECK(world_size == 1 || world_size == 2 || world_size == 4 ||
                  world_size == 8,
              "world_size must be 1, 2, 4, or 8");
  TORCH_CHECK(rank >= 0 && rank < world_size,
              "rank is outside world_size");
  TORCH_CHECK(req_pool_indices.is_cuda() && req_pool_indices.is_contiguous() &&
                  req_pool_indices.scalar_type() == at::kLong &&
                  req_pool_indices.dim() == 1,
              "req_pool_indices must be contiguous CUDA int64 [batch]");
  const auto batch = req_pool_indices.numel();
  const auto device = req_pool_indices.device();
  const at::Tensor* batch_i32[] = {
      &sequence_lengths,          &mapped_sequence_lengths,
      &request_indices,
      &local_token_counts,        &local_score_starts};
  for (const auto* tensor : batch_i32) {
    TORCH_CHECK(tensor->is_cuda() && tensor->device() == device &&
                    tensor->is_contiguous() &&
                    tensor->scalar_type() == at::kInt && tensor->dim() == 1 &&
                    tensor->numel() == batch,
                "Decode step vectors must be CUDA int32 [batch]");
  }
  TORCH_CHECK(request_epoch.is_cuda() && request_epoch.device() == device &&
                  request_epoch.is_contiguous() &&
                  request_epoch.scalar_type() == at::kInt &&
                  request_epoch.dim() == 1,
              "request_epoch must be a CUDA int32 vector");
  TORCH_CHECK(indexer_page_table.is_cuda() &&
                  indexer_page_table.device() == device &&
                  indexer_page_table.is_contiguous() &&
                  indexer_page_table.scalar_type() == at::kInt &&
                  indexer_page_table.dim() == 2 &&
                  indexer_page_table.size(0) == request_epoch.numel(),
              "indexer_page_table must be CUDA int32 [requests, pages]");
  TORCH_CHECK(num_real_requests.is_cuda() &&
                  num_real_requests.device() == device &&
                  num_real_requests.is_contiguous() &&
                  num_real_requests.scalar_type() == at::kInt &&
                  num_real_requests.numel() == 1,
              "num_real_requests must be CUDA int32 [1]");
  const auto local_queries = query_candidate_lengths.numel();
  TORCH_CHECK(query_source_offsets.is_cuda() &&
                  query_source_offsets.device() == device &&
                  query_source_offsets.is_contiguous() &&
                  query_source_offsets.scalar_type() == at::kInt &&
                  query_source_offsets.sizes() ==
                      at::IntArrayRef({world_size, local_queries}) &&
                  query_candidate_lengths.is_cuda() &&
                  query_candidate_lengths.device() == device &&
                  query_candidate_lengths.is_contiguous() &&
                  query_candidate_lengths.scalar_type() == at::kInt &&
                  query_candidate_lengths.dim() == 1,
              "Reducer metadata has an invalid shape");
  TORCH_CHECK(owner_page_table.is_cuda() &&
                  owner_page_table.device() == device &&
                  owner_page_table.is_contiguous() &&
                  owner_page_table.scalar_type() == at::kInt &&
                  owner_page_table.dim() == 2 &&
                  owner_page_table.size(0) == batch &&
                  owner_page_table.size(1) == indexer_page_table.size(1),
              "owner_page_table must be CUDA int32 [batch, pages]");
  TORCH_CHECK(index_store_locs.is_cuda() &&
                  index_store_locs.device() == device &&
                  index_store_locs.is_contiguous() &&
                  index_store_locs.scalar_type() == at::kLong &&
                  index_store_locs.sizes() == req_pool_indices.sizes(),
              "index_store_locs must be CUDA int64 [batch]");
  TORCH_CHECK(status.is_cuda() && status.device() == device &&
                  status.is_contiguous() &&
                  status.scalar_type() == at::kInt && status.numel() == 1,
              "status must be CUDA int32 [1]");
  TORCH_CHECK(dummy_slot_begin >= 0 &&
                  dummy_slot_begin + batch <= request_epoch.numel() &&
                  reducer_query_offset >= 0 &&
                  reducer_query_offset + local_queries <= batch,
              "Decode bucket does not fit persistent request state");

  const c10::cuda::CUDAGuard guard(device);
  const auto stream = at::cuda::getCurrentCUDAStream();
  C10_CUDA_CHECK(cudaMemsetAsync(
      status.data_ptr<int32_t>(), 0, sizeof(int32_t), stream));
  prepare_sglang_decode_step_kernel<<<batch, 128, 0, stream>>>(
      req_pool_indices.data_ptr<int64_t>(),
      sequence_lengths.data_ptr<int32_t>(),
      num_real_requests.data_ptr<int32_t>(),
      request_epoch.data_ptr<int32_t>(), indexer_page_table.data_ptr<int32_t>(),
      mapped_sequence_lengths.data_ptr<int32_t>(),
      request_indices.data_ptr<int32_t>(),
      local_token_counts.data_ptr<int32_t>(),
      local_score_starts.data_ptr<int32_t>(),
      query_source_offsets.data_ptr<int32_t>(),
      query_candidate_lengths.data_ptr<int32_t>(),
      owner_page_table.data_ptr<int32_t>(),
      index_store_locs.data_ptr<int64_t>(), status.data_ptr<int32_t>(), batch,
      dummy_slot_begin, owner_page_table.size(1),
      local_queries, rank, world_size, reducer_query_offset);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void run_pack_decode_topk_candidates(
    const at::Tensor& scores,
    const at::Tensor& lengths,
    const at::Tensor& score_starts,
    at::Tensor& send_candidates,
    int64_t rank,
    int64_t world_size) {
  TORCH_CHECK(world_size == 1 || world_size == 2 || world_size == 4 ||
                  world_size == 8,
              "world_size must be 1, 2, 4, or 8");
  TORCH_CHECK(rank >= 0 && rank < world_size, "rank is out of range");
  TORCH_CHECK(scores.is_cuda() && scores.scalar_type() == at::kFloat &&
                  scores.dim() == 2 && scores.stride(1) == 1,
              "scores must be CUDA float32 [num_queries, width]");
  const at::Tensor* vectors[] = {&lengths, &score_starts};
  for (const at::Tensor* tensor : vectors) {
    TORCH_CHECK(tensor->is_cuda() && tensor->device() == scores.device() &&
                    tensor->scalar_type() == at::kInt && tensor->is_contiguous() &&
                    tensor->dim() == 1 && tensor->numel() == scores.size(0),
                "Decode candidate metadata must be CUDA int32 [num_queries]");
  }
  TORCH_CHECK(send_candidates.is_cuda() && send_candidates.device() == scores.device() &&
                  send_candidates.scalar_type() == at::kInt && send_candidates.is_contiguous() &&
                  send_candidates.sizes() == at::IntArrayRef({scores.size(0) * kTopK, 2}),
              "send_candidates must be CUDA int32 [num_queries * 2048, 2]");
  const c10::cuda::CUDAGuard guard(scores.device());
  if (scores.size(0) == 0) return;
  pack_decode_candidates_kernel<<<
      scores.size(0), kThreadsPerBlock, 0, at::cuda::getCurrentCUDAStream()>>>(
      scores.data_ptr<float>(), lengths.data_ptr<int32_t>(),
      score_starts.data_ptr<int32_t>(),
      reinterpret_cast<TopKCandidate*>(send_candidates.data_ptr<int32_t>()),
      scores.stride(0), scores.size(1), rank, world_size);
  const auto result = cudaGetLastError();
  TORCH_CHECK(result == cudaSuccess, "Decode DLI candidate packing failed: ",
              cudaGetErrorString(result));
}

void run_select_global_topk(
    const at::Tensor& recv_candidates,
    const at::Tensor& recv_offsets,
    const at::Tensor& query_source_offsets,
    const at::Tensor& query_candidate_lengths,
    at::Tensor& logical_positions) {
  check_received_candidates(recv_candidates, recv_offsets, query_source_offsets, query_candidate_lengths);
  TORCH_CHECK(logical_positions.is_cuda() && logical_positions.scalar_type() == at::kInt &&
                  logical_positions.is_contiguous(), "logical_positions must be contiguous CUDA int32");
  TORCH_CHECK(logical_positions.sizes() == at::IntArrayRef({query_candidate_lengths.size(0), kTopK}),
              "logical_positions must be [num_queries, 2048]");
  TORCH_CHECK(logical_positions.device() == recv_candidates.device(), "DLI tensors must use one CUDA device");
  const auto world_size = recv_offsets.size(0);
  TORCH_CHECK(world_size >= 1 && world_size <= CandidateScoreAccessor::kMaxCachedWorld,
              "world_size must be in [1, 8]");
  const c10::cuda::CUDAGuard guard(recv_candidates.device());
  const auto num_queries = query_candidate_lengths.size(0);
  if (num_queries == 0) return;
  const auto stream = at::cuda::getCurrentCUDAStream().stream();
  const CandidateScoreAccessor accessor{
      reinterpret_cast<const TopKCandidate*>(recv_candidates.data_ptr<int32_t>()),
      recv_offsets.data_ptr<int32_t>(), query_source_offsets.data_ptr<int32_t>(),
      static_cast<int>(num_queries), static_cast<int>(world_size)};
  if (world_size <= 2) {
    select_global_topk_kernel<4><<<num_queries, kThreadsPerBlock, 0, stream>>>(
        accessor, query_candidate_lengths.data_ptr<int32_t>(),
        logical_positions.data_ptr<int32_t>());
  } else if (world_size <= 4) {
    select_global_topk_kernel<8><<<num_queries, kThreadsPerBlock, 0, stream>>>(
        accessor, query_candidate_lengths.data_ptr<int32_t>(),
        logical_positions.data_ptr<int32_t>());
  } else {
    select_global_topk_kernel<16><<<num_queries, kThreadsPerBlock, 0, stream>>>(
        accessor, query_candidate_lengths.data_ptr<int32_t>(),
        logical_positions.data_ptr<int32_t>());
  }
  const auto result = cudaGetLastError();
  TORCH_CHECK(result == cudaSuccess, "DLI global TopK failed: ", cudaGetErrorString(result));
}

void run_select_partition_topk(
    const at::Tensor& recv_candidates,
    const at::Tensor& recv_offsets,
    const at::Tensor& query_source_offsets,
    const at::Tensor& query_candidate_lengths,
    at::Tensor& output,
    int64_t world_size) {
  check_received_candidates(recv_candidates, recv_offsets, query_source_offsets, query_candidate_lengths);
  TORCH_CHECK(world_size == 2 || world_size == 4 || world_size == 8, "world_size must be 2, 4, or 8");
  TORCH_CHECK(recv_offsets.size(0) == world_size, "metadata world size mismatch");
  TORCH_CHECK(output.is_cuda() && output.scalar_type() == at::kInt && output.is_contiguous(),
              "partitioned_payload must be contiguous CUDA int32");
  const auto num_queries = query_candidate_lengths.size(0);
  TORCH_CHECK(output.dim() == 3 && output.size(0) == world_size &&
                  output.size(1) == num_queries && output.size(2) > 1,
              "partitioned_payload must be [world_size, num_queries, partition_width+1]");
  TORCH_CHECK(output.size(2) == kTopK / world_size + 1,
              "partitioned_payload width must be 2048 / world_size + 1");
  TORCH_CHECK(output.device() == recv_candidates.device(), "DLI tensors must use one CUDA device");
  const c10::cuda::CUDAGuard guard(recv_candidates.device());
  if (num_queries == 0) return;
#define LAUNCH_SELECT_PARTITION(W) \
  if (world_size == W) { \
    launch_select_partition<W>(recv_candidates, recv_offsets, \
        query_source_offsets, query_candidate_lengths, output); \
    return; \
  }
  LAUNCH_SELECT_PARTITION(2)
  LAUNCH_SELECT_PARTITION(4)
  LAUNCH_SELECT_PARTITION(8)
#undef LAUNCH_SELECT_PARTITION
}

}  // namespace flash_mla::distributed

void dsa_dist_pack_local_topk_candidates(
    const at::Tensor& scores,
    const at::Tensor& lengths,
    const at::Tensor& score_starts,
    const at::Tensor& logical_positions,
    const at::Tensor& send_offsets,
    const at::Tensor& candidate_lengths,
    at::Tensor& send_candidates) {
  using namespace flash_mla::distributed;
  run_pack_local_topk_candidates(
      scores, lengths, score_starts, logical_positions, send_offsets, candidate_lengths, send_candidates);
}

void dsa_dist_materialize_decode_metadata(
    const at::Tensor& sequence_lengths,
    const at::Tensor& num_real_requests,
    at::Tensor& local_token_counts,
    at::Tensor& local_score_starts,
    at::Tensor& query_source_offsets,
    at::Tensor& query_candidate_lengths,
    int64_t rank,
    int64_t world_size,
    int64_t reducer_query_offset) {
  flash_mla::distributed::run_materialize_decode_metadata(
      sequence_lengths, num_real_requests, local_token_counts,
      local_score_starts, query_source_offsets, query_candidate_lengths, rank, world_size,
      reducer_query_offset);
}

void dsa_dist_prepare_sglang_decode_step(
    const at::Tensor& req_pool_indices,
    const at::Tensor& sequence_lengths,
    const at::Tensor& num_real_requests,
    const at::Tensor& request_epoch,
    const at::Tensor& indexer_page_table,
    at::Tensor& mapped_sequence_lengths,
    at::Tensor& request_indices,
    at::Tensor& local_token_counts,
    at::Tensor& local_score_starts,
    at::Tensor& query_source_offsets,
    at::Tensor& query_candidate_lengths,
    at::Tensor& owner_page_table,
    at::Tensor& index_store_locs,
    at::Tensor& status,
    int64_t dummy_slot_begin,
    int64_t rank,
    int64_t world_size,
    int64_t reducer_query_offset) {
  flash_mla::distributed::run_prepare_sglang_decode_step(
      req_pool_indices, sequence_lengths, num_real_requests,
      request_epoch, indexer_page_table, mapped_sequence_lengths,
      request_indices, local_token_counts, local_score_starts,
      query_source_offsets, query_candidate_lengths, owner_page_table,
      index_store_locs, status, dummy_slot_begin, rank,
      world_size, reducer_query_offset);
}

void dsa_dist_pack_decode_topk_candidates(
    const at::Tensor& scores,
    const at::Tensor& lengths,
    const at::Tensor& score_starts,
    at::Tensor& send_candidates,
    int64_t rank,
    int64_t world_size) {
  flash_mla::distributed::run_pack_decode_topk_candidates(
      scores, lengths, score_starts, send_candidates, rank, world_size);
}

void dsa_dist_select_global_topk(
    const at::Tensor& recv_candidates,
    const at::Tensor& recv_offsets,
    const at::Tensor& query_source_offsets,
    const at::Tensor& query_candidate_lengths,
    at::Tensor& logical_positions) {
  using namespace flash_mla::distributed;
  run_select_global_topk(
      recv_candidates, recv_offsets, query_source_offsets, query_candidate_lengths, logical_positions);
}

void dsa_dist_select_partition_topk(
    const at::Tensor& recv_candidates,
    const at::Tensor& recv_offsets,
    const at::Tensor& query_source_offsets,
    const at::Tensor& query_candidate_lengths,
    at::Tensor& output,
    int64_t world_size) {
  using namespace flash_mla::distributed;
  run_select_partition_topk(
      recv_candidates, recv_offsets, query_source_offsets, query_candidate_lengths, output, world_size);
}

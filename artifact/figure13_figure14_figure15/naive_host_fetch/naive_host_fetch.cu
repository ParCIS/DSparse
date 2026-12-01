// Straightforward non-PTX, non-persistent Host-Fetch baseline kernels for
// Section 9.4.2 scaling benchmarks (matching the earliest EuroSys baseline).
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <torch/library.h>

#include <cstdint>

namespace sm90::dsa_cache::prefill {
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
    int64_t layer_id);
}  // namespace sm90::dsa_cache::prefill

namespace {

constexpr int kPackedKvBytes = 656;

// Naive Decode Host-Fetch: 1 block per request, 256 threads (8 warps),
// plain uint4 UVA copy without PTX or persistent LRU reuse.
__global__ void naive_decode_fill_kernel(
    const int* __restrict__ logical_topk,
    const int* __restrict__ valid_lengths,
    const uint8_t* __restrict__ host_pool,
    uint8_t* __restrict__ device_pool,
    const uint8_t* __restrict__ fresh_kv,
    const int32_t* __restrict__ host_page_table,
    const int* __restrict__ num_real_requests,
    const int* __restrict__ metadata_status,
    const int* __restrict__ request_indices,
    const int* __restrict__ sequence_lengths,
    const int* __restrict__ physical_slots,
    int* __restrict__ physical_topk,
    int* __restrict__ status,
    int topk,
    int capacity,
    int max_pages,
    int max_requests,
    int64_t host_rows,
    int64_t pool_rows,
    int64_t logical_stride,
    int64_t valid_stride) {
  const int row = blockIdx.x;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x / 32;
  if (threadIdx.x == 0) status[row] = metadata_status[0];
  for (int i = threadIdx.x; i < topk; i += blockDim.x) {
    physical_topk[row * topk + i] = -1;
  }
  __syncthreads();
  if (row >= num_real_requests[0] || metadata_status[0] != 0) return;

  const int req = request_indices[row];
  const int valid = valid_lengths[row * valid_stride];
  if (req < 0 || req >= max_requests || valid < 0 || valid > topk) {
    if (threadIdx.x == 0) status[row] = 17;
    return;
  }
  const int newest = sequence_lengths[row] - 1;
  const int max_context = max_pages * 64;

  for (int i = warp; i < valid; i += blockDim.x / 32) {
    const int token = logical_topk[row * logical_stride + i];
    if (token < 0 || token > newest || token >= max_context) {
      if (lane == 0) atomicCAS(status + row, 0, 17);
      continue;
    }
    const bool is_fresh = (token == newest);
    const int slot = physical_slots[static_cast<int64_t>(req) * (capacity + 1) +
                                    (is_fresh ? capacity : i)];
    int64_t hrow = -1;
    if (!is_fresh) {
      const int32_t page_id =
          host_page_table[static_cast<int64_t>(req) * max_pages + (token >> 6)];
      if (page_id >= 0) {
        hrow = (static_cast<int64_t>(page_id) << 6) | (token & 63);
      }
    }
    if (slot < 0 || slot >= pool_rows ||
        (!is_fresh && (hrow < 0 || hrow >= host_rows))) {
      if (lane == 0) atomicCAS(status + row, 0, 17);
      continue;
    }
    const uint8_t* src = is_fresh
                             ? fresh_kv + static_cast<int64_t>(row) * kPackedKvBytes
                             : host_pool + hrow * kPackedKvBytes;
    uint8_t* dst = device_pool + static_cast<int64_t>(slot) * kPackedKvBytes;
    for (int byte = lane * 16; byte < kPackedKvBytes; byte += 512) {
      *reinterpret_cast<uint4*>(dst + byte) =
          *reinterpret_cast<const uint4*>(src + byte);
    }
    if (lane == 0) {
      physical_topk[row * topk + i] = slot;
    }
  }
}

// Naive Prefill Host-Fetch: non-persistent single-bank fill per round,
// 64 blocks x 128 threads, plain uint4 UVA copy without PTX.
__global__ void naive_prefill_fill_kernel(
    const int* __restrict__ descriptors,
    const int* __restrict__ counts,
    const int* __restrict__ offsets,
    const int32_t* __restrict__ host_page_table,
    const uint8_t* __restrict__ host_pool,
    const uint8_t* __restrict__ fresh_kv,
    uint8_t* __restrict__ bank,
    int* __restrict__ status,
    int round,
    int64_t host_rows,
    int fresh_rows,
    int max_pages,
    int bank_capacity) {
  const int lane = threadIdx.x & 31;
  const int begin = offsets[round] * 2048;
  const int max_context = max_pages * 64;
  for (int i = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
       i < counts[round];
       i += gridDim.x * (blockDim.x / 32)) {
    const int* d = descriptors + (begin + i) * 4;
    if (d[0] == 0 || *status != 0) continue;
    if (d[1] != 0 || d[3] < 0 || d[3] >= bank_capacity) {
      if (lane == 0) atomicCAS(status, 0, 17);
      continue;
    }
    const uint8_t* src = nullptr;
    if (d[0] == 1 && d[2] >= 0 && d[2] < max_context) {
      const int32_t page_id = host_page_table[d[2] >> 6];
      if (page_id >= 0) {
        const int64_t row = (static_cast<int64_t>(page_id) << 6) | (d[2] & 63);
        if (row >= 0 && row < host_rows) {
          src = host_pool + row * kPackedKvBytes;
        }
      }
    } else if (d[0] == 3 && d[2] >= 0 && d[2] < fresh_rows) {
      src = fresh_kv + static_cast<int64_t>(d[2]) * kPackedKvBytes;
    }
    if (!src) {
      if (lane == 0) atomicCAS(status, 0, 17);
      continue;
    }
    uint8_t* dst = bank + static_cast<int64_t>(d[3]) * kPackedKvBytes;
    for (int byte = lane * 16; byte < kPackedKvBytes; byte += 512) {
      *reinterpret_cast<uint4*>(dst + byte) =
          *reinterpret_cast<const uint4*>(src + byte);
    }
  }
}

void naive_decode_fill(
    const at::Tensor& logical_topk,
    const at::Tensor& valid_lengths,
    const at::Tensor& host_pool,
    at::Tensor& device_pool,
    const at::Tensor& fresh_kv,
    const at::Tensor& host_locs,
    const at::Tensor& num_real_requests,
    const at::Tensor& metadata_status,
    const at::Tensor& request_indices,
    const at::Tensor& sequence_lengths,
    const at::Tensor& physical_slots,
    at::Tensor& physical_topk,
    at::Tensor& status) {
  const int64_t batch = logical_topk.size(0);
  const int64_t topk = logical_topk.size(2);
  const int64_t max_requests = physical_slots.size(0);
  const int64_t capacity = physical_slots.size(1) - 1;
  TORCH_CHECK(topk <= capacity, "naive decode buffer must fit local topk");
  TORCH_CHECK(host_locs.dtype() == at::kInt && host_locs.dim() == 2,
              "host_locs must be CUDA int32 [requests, max_pages]");

  void* host_dev_ptr = nullptr;
  C10_CUDA_CHECK(cudaHostGetDevicePointer(&host_dev_ptr, host_pool.data_ptr(), 0));
  const c10::cuda::CUDAGuard guard(device_pool.device());

  naive_decode_fill_kernel<<<batch, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      logical_topk.data_ptr<int>(),
      valid_lengths.data_ptr<int>(),
      static_cast<const uint8_t*>(host_dev_ptr),
      device_pool.data_ptr<uint8_t>(),
      fresh_kv.data_ptr<uint8_t>(),
      host_locs.data_ptr<int32_t>(),
      num_real_requests.data_ptr<int>(),
      metadata_status.data_ptr<int>(),
      request_indices.data_ptr<int>(),
      sequence_lengths.data_ptr<int>(),
      physical_slots.data_ptr<int>(),
      physical_topk.data_ptr<int>(),
      status.data_ptr<int>(),
      static_cast<int>(topk),
      static_cast<int>(capacity),
      static_cast<int>(host_locs.size(1)),
      static_cast<int>(max_requests),
      host_pool.size(0),
      device_pool.size(0),
      logical_topk.stride(0),
      valid_lengths.stride(0));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void naive_prefill_fill(
    const at::Tensor& descriptors,
    const at::Tensor& counts,
    const at::Tensor& offsets,
    const at::Tensor& host_locs,
    const at::Tensor& host_pool,
    const at::Tensor& fresh_kv,
    at::Tensor& bank,
    at::Tensor& status,
    int64_t round) {
  TORCH_CHECK(bank.is_cuda() && bank.dtype() == at::kByte &&
                  bank.is_contiguous() && bank.dim() == 2 &&
                  bank.size(1) == kPackedKvBytes,
              "Expected contiguous CUDA uint8 [capacity, 656] bank");
  TORCH_CHECK(host_locs.dtype() == at::kInt && host_locs.size(0) == 1,
              "Expected single-request paged int32 host_locs [1, max_pages]");
  TORCH_CHECK(round >= 0 && round < counts.numel(), "Invalid round");

  void* host_dev_ptr = nullptr;
  C10_CUDA_CHECK(cudaHostGetDevicePointer(&host_dev_ptr, host_pool.data_ptr(), 0));
  const c10::cuda::CUDAGuard guard(bank.device());

  naive_prefill_fill_kernel<<<64, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
      descriptors.data_ptr<int>(),
      counts.data_ptr<int>(),
      offsets.data_ptr<int>(),
      host_locs.data_ptr<int32_t>(),
      static_cast<const uint8_t*>(host_dev_ptr),
      fresh_kv.data_ptr<uint8_t>(),
      bank.data_ptr<uint8_t>(),
      status.data_ptr<int>(),
      static_cast<int>(round),
      host_pool.size(0),
      static_cast<int>(fresh_kv.size(0)),
      static_cast<int>(host_locs.size(1)),
      static_cast<int>(bank.size(0)));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

TORCH_LIBRARY(dsparse_naive_hf, m) {
  m.def(
      "naive_decode_fill(Tensor logical_topk, Tensor valid_lengths, "
      "Tensor host_pool, Tensor(a!) device_pool, Tensor fresh_kv, "
      "Tensor host_locs, Tensor num_real_requests, Tensor metadata_status, "
      "Tensor request_indices, Tensor sequence_lengths, "
      "Tensor physical_slots, Tensor(b!) physical_topk, "
      "Tensor(c!) status) -> ()",
      &naive_decode_fill);
  m.def(
      "naive_prefill_fill(Tensor descriptors, Tensor counts, Tensor offsets, "
      "Tensor host_locs, Tensor host_pool, Tensor fresh_kv, "
      "Tensor(a!) bank, Tensor(b!) status, int round) -> ()",
      &naive_prefill_fill);
  m.def(
      "run_prefill_planner(Tensor logical_topk, Tensor cu_seqlens_q, "
      "Tensor request_indices, Tensor expected_epochs, Tensor kv_lens, "
      "Tensor host_ready_lens, Tensor request_epoch, "
      "Tensor(a!) bank_token_to_slot, Tensor(b!) bank_slot_to_token, "
      "Tensor(c!) working_tokens, Tensor(d!) missing_tokens, "
      "Tensor(e!) lru_scratch, Tensor(f!) chunk_bits, "
      "Tensor(g!) desired_bits, Tensor(h!) request_round_offsets, "
      "Tensor(i!) request_round_counts, Tensor(j!) actual_rounds, "
      "Tensor(k!) kv_prepare_descriptors, Tensor(l!) round_kv_prepare_counts, "
      "Tensor(m!) execution_round_offsets, Tensor(n!) execution_row_ids, "
      "Tensor(o!) physical_remap, Tensor(p!) compact_remap_scratch, "
      "Tensor(q!) phase_state, Tensor(r!) status, "
      "int max_seqlen_k, int max_rounds, int layer_id) -> ()",
      &sm90::dsa_cache::prefill::run_planner);
}

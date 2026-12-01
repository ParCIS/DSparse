// The hit-protecting LRU/cache-fill algorithm is adapted from SGLang's
// HiSparse Decode implementation (Apache-2.0). This FlashMLA kernel has a
// different component contract; it is not the SGLang HiSparse kernel itself.
#include "api/dsa_cache_decode_graph.h"
#include "sm90/dsa_cache/common.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <torch/all.h>

#include <cstdint>
#include <cstdlib>

namespace sm90::dsa_cache::decode {
namespace {

bool decode_no_reuse_enabled() {
  static const bool enabled = []() {
    const char *v = std::getenv("DSPARSE_NO_DECODE_REUSE");
    return v != nullptr && v[0] != '\0' && v[0] != '0';
  }();
  return enabled;
}

constexpr int kBlockThreads = 1024;
constexpr int kWarpSize = 32;
constexpr int kTokenHit = -1;
constexpr int kHashEmpty = -1;

__device__ __forceinline__ int hash_slot(int key, int size) {
  return static_cast<int>((static_cast<uint32_t>(key) * 2654435761u) %
                          static_cast<uint32_t>(size));
}

__device__ __forceinline__ int warp_inclusive_scan(int *data, int lane,
                                                   int offset, int count,
                                                   int accumulator) {
  const int index = lane + offset;
  int value = index < count ? data[index] : 0;
#pragma unroll
  for (int delta = 1; delta < kWarpSize; delta <<= 1) {
    const int other = __shfl_up_sync(0xffffffff, value, delta);
    if (lane >= delta)
      value += other;
  }
  value += accumulator;
  if (index < count)
    data[index] = value;
  return __shfl_sync(0xffffffff, value, 31);
}

__device__ __forceinline__ void copy_656_warp(int lane, const uint8_t *source,
                                              uint8_t *destination) {
  constexpr int chunks = kPackedKvBytes / 16;
  for (int chunk = lane; chunk < chunks; chunk += kWarpSize) {
    uint64_t low;
    uint64_t high;
    const uint64_t *src =
        reinterpret_cast<const uint64_t *>(source) + chunk * 2;
    asm volatile("ld.global.nc.v2.b64 {%0,%1},[%2];"
                 : "=l"(low), "=l"(high)
                 : "l"(src)
                 : "memory");
    uint64_t *dst = reinterpret_cast<uint64_t *>(destination) + chunk * 2;
    asm volatile("st.global.cg.v2.b64 [%0],{%1,%2};"
                 :
                 : "l"(dst), "l"(low), "l"(high)
                 : "memory");
  }
}

template <int TopK, int Capacity> struct SharedLayout {
  static constexpr int hash_size = TopK * 2;
  static constexpr int cache_chunks = (Capacity + kWarpSize - 1) / kWarpSize;
  static constexpr int token_chunks = (TopK + kWarpSize - 1) / kWarpSize;
  static constexpr int int32_count =
      TopK + 2 * (cache_chunks + 1) + hash_size + 2;
  static constexpr int int16_count = Capacity + hash_size;
  static constexpr size_t bytes =
      int32_count * sizeof(int32_t) + int16_count * sizeof(int16_t);
};

template <int TopK, int Capacity, int BlockThreads>
__global__ __launch_bounds__(BlockThreads, BlockThreads <= 512 ? 2 : 1)
void decode_cache_fill_kernel(
    const int *__restrict__ logical_topk, int64_t logical_topk_stride,
    const int *__restrict__ valid_lengths, int64_t valid_lengths_stride,
    const uint8_t *__restrict__ host_pool, int64_t host_pool_rows,
    uint8_t *__restrict__ device_pool, int64_t device_pool_rows,
    const uint8_t *__restrict__ fresh_kv,
    const int32_t *__restrict__ host_page_table,
    const int64_t *__restrict__ host_locs_i64,
    int64_t host_stride, const int *__restrict__ num_real_requests,
    const int *__restrict__ metadata_status,
    const int *__restrict__ request_indices,
    const int *__restrict__ sequence_lengths, int *__restrict__ cache_tokens,
    int16_t *__restrict__ lru_slots, const int *__restrict__ physical_slots,
    int *__restrict__ physical_topk, int *__restrict__ cache_metrics,
    int *__restrict__ status, int layer_id, int max_requests, bool no_reuse) {
  constexpr int num_warps = BlockThreads / kWarpSize;
  constexpr int cache_chunks = SharedLayout<TopK, Capacity>::cache_chunks;
  constexpr int token_chunks = SharedLayout<TopK, Capacity>::token_chunks;
  constexpr int hash_size = SharedLayout<TopK, Capacity>::hash_size;
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid / kWarpSize;
  const int lane = tid & (kWarpSize - 1);
  const uint32_t lanes_before = (uint32_t{1} << lane) - 1;

  int *output = physical_topk + static_cast<int64_t>(row) * TopK;
  for (int i = tid; i < TopK; i += BlockThreads)
    output[i] = -1;
  if (cache_metrics != nullptr && tid < 3)
    cache_metrics[row * 3 + tid] = 0;
  if (tid == 0)
    status[row] = metadata_status[0];
  __syncthreads();
  if (row >= num_real_requests[0] || metadata_status[0] != kOk)
    return;

  const int request = request_indices[row];
  const int valid_length =
      valid_lengths[static_cast<int64_t>(row) * valid_lengths_stride];
  const int newest_token = sequence_lengths[row] - 1;
  const int64_t state_offset =
      (static_cast<int64_t>(layer_id) * max_requests + request) * Capacity;
  int *tokens = cache_tokens + state_offset;
  int16_t *lru = lru_slots + state_offset;
  const int *physical =
      physical_slots + static_cast<int64_t>(request) * (Capacity + 1);

  extern __shared__ char shared_raw[];
  using Layout = SharedLayout<TopK, Capacity>;
  int *shared_i32 = reinterpret_cast<int *>(shared_raw);
  int *topk_tokens = shared_i32;
  int *hit_offsets = topk_tokens + TopK;
  int *evict_offsets = hit_offsets + cache_chunks + 1;
  int *hash_keys = evict_offsets + cache_chunks + 1;
  int &total_hits_shared = hash_keys[hash_size];
  int &newest_present_shared = hash_keys[hash_size + 1];
  int16_t *shared_i16 =
      reinterpret_cast<int16_t *>(shared_i32 + Layout::int32_count);
  int16_t *ordered_slots = shared_i16;
  int16_t *hash_values = ordered_slots + Capacity;

  if (tid == 0) {
    total_hits_shared = 0;
    newest_present_shared = 0;
  }
  for (int i = tid; i < hash_size; i += BlockThreads)
    hash_keys[i] = kHashEmpty;
  for (int i = tid; i <= cache_chunks; i += BlockThreads) {
    hit_offsets[i] = 0;
    evict_offsets[i] = 0;
  }
  __syncthreads();

  for (int i = tid; i < TopK; i += BlockThreads) {
    if (i >= valid_length) {
      topk_tokens[i] = kTokenHit;
      continue;
    }
    const int token =
        logical_topk[static_cast<int64_t>(row) * logical_topk_stride + i];
    if (token == newest_token) {
      topk_tokens[i] = kTokenHit;
      output[i] = physical[Capacity];
      newest_present_shared = 1;
      continue;
    }
    int slot = hash_slot(token, hash_size);
    while (true) {
      const int old = atomicCAS(hash_keys + slot, kHashEmpty, token);
      if (old == kHashEmpty || old == token) {
        hash_values[slot] = static_cast<int16_t>(i);
        break;
      }
      slot = (slot + 1) % hash_size;
    }
    topk_tokens[i] = token;
  }
  __syncthreads();

  constexpr int cache_iterations = (cache_chunks + num_warps - 1) / num_warps;
  int total_hits = 0;
  int total_evictable = 0;
  for (int iteration = 0; iteration < cache_iterations; ++iteration) {
    const int chunk = warp + iteration * num_warps;
    const bool valid_chunk = chunk < cache_chunks;
    const int lru_index = chunk * kWarpSize + lane;
    const bool valid_slot = valid_chunk && lru_index < Capacity;
    const int16_t cache_slot = valid_slot ? lru[lru_index] : -1;
    const int token = (!no_reuse && cache_slot >= 0) ? tokens[cache_slot] : -1;
    int topk_index = -1;
    if (token >= 0) {
      int hash = hash_slot(token, hash_size);
      while (true) {
        const int key = hash_keys[hash];
        if (key == token) {
          topk_index = static_cast<int>(hash_values[hash]);
          break;
        }
        if (key == kHashEmpty)
          break;
        hash = (hash + 1) % hash_size;
      }
    }
    const bool hit = topk_index >= 0;
    const bool evictable = valid_slot && !hit;
    if (hit) {
      topk_tokens[topk_index] = kTokenHit;
      output[topk_index] = physical[cache_slot];
    }
    int local_hit = 0;
    int local_evict = 0;
    if (valid_chunk) {
      const uint32_t hit_mask = __ballot_sync(0xffffffff, hit);
      const uint32_t evict_mask = __ballot_sync(0xffffffff, evictable);
      local_hit = __popc(hit_mask & lanes_before);
      local_evict = __popc(evict_mask & lanes_before);
      if (lane == 0) {
        hit_offsets[chunk + 1] = __popc(hit_mask);
        evict_offsets[chunk + 1] = __popc(evict_mask);
      }
    }
    __syncthreads();
    if (warp == 0) {
      total_hits = warp_inclusive_scan(hit_offsets, lane, chunk + 1,
                                       cache_chunks + 1, total_hits);
      total_evictable = warp_inclusive_scan(evict_offsets, lane, chunk + 1,
                                            cache_chunks + 1, total_evictable);
      if (tid == 0)
        total_hits_shared = total_hits;
    }
    __syncthreads();
    if (hit)
      ordered_slots[hit_offsets[chunk] + local_hit] = cache_slot;
    if (evictable) {
      ordered_slots[Capacity - 1 - evict_offsets[chunk] - local_evict] =
          cache_slot;
    }
  }
  __syncthreads();

  for (int i = tid; i <= token_chunks; i += BlockThreads)
    hit_offsets[i] = 0;
  __syncthreads();
  int total_misses = 0;
  constexpr int token_iterations = (token_chunks + num_warps - 1) / num_warps;
  for (int iteration = 0; iteration < token_iterations; ++iteration) {
    const int chunk = warp + iteration * num_warps;
    const bool valid_chunk = chunk < token_chunks;
    const int topk_index = chunk * kWarpSize + lane;
    const bool valid_token = valid_chunk && topk_index < TopK;
    const bool miss = valid_token && topk_tokens[topk_index] != kTokenHit;
    int token = 0;
    int local_miss = 0;
    if (miss)
      token = topk_tokens[topk_index];
    if (valid_chunk) {
      const uint32_t miss_mask = __ballot_sync(0xffffffff, miss);
      local_miss = __popc(miss_mask & lanes_before);
      if (lane == 0)
        hit_offsets[chunk + 1] = __popc(miss_mask);
    }
    __syncthreads();
    if (warp == 0) {
      total_misses = warp_inclusive_scan(hit_offsets, lane, chunk + 1,
                                         token_chunks + 1, total_misses);
    }
    __syncthreads();
    if (miss) {
      const int miss_offset = hit_offsets[chunk] + local_miss;
      const int16_t victim = ordered_slots[Capacity - 1 - miss_offset];
      topk_tokens[miss_offset] = token;
      output[topk_index] = physical[victim];
      tokens[victim] = token;
    }
  }
  __syncthreads();

  total_misses = valid_length - total_hits_shared - newest_present_shared;
  const int evictable_count = Capacity - total_hits_shared;
  for (int i = tid; i < Capacity; i += BlockThreads) {
    if (i < total_misses) {
      lru[evictable_count - total_misses + i] = ordered_slots[Capacity - 1 - i];
    } else if (i < evictable_count) {
      lru[i - total_misses] = ordered_slots[Capacity - 1 - i];
    } else {
      lru[i] = ordered_slots[i - evictable_count];
    }
  }
  if (cache_metrics != nullptr && tid == 0) {
    cache_metrics[row * 3] = total_hits_shared;
    cache_metrics[row * 3 + 1] = total_misses;
    cache_metrics[row * 3 + 2] = newest_present_shared;
  }

  const int copies = total_misses + newest_present_shared;
  for (int item = warp; item < copies; item += num_warps) {
    const bool newest = item == total_misses;
    const int token = newest ? newest_token : topk_tokens[item];
    const int slot = newest ? Capacity : ordered_slots[Capacity - 1 - item];
    const int device_row = physical[slot];
    const int64_t host_row =
        newest ? -1
               : lookup_host_row(host_page_table, host_locs_i64, host_stride,
                                 request, token);
    if (!newest && (host_row < 0 || host_row >= host_pool_rows)) {
      if (lane == 0) {
        atomicCAS(status + row, kOk, static_cast<int>(kHostLocationInvalid));
      }
      continue;
    }
    const uint8_t *source =
        newest ? fresh_kv + static_cast<int64_t>(row) * kPackedKvBytes
               : host_pool + host_row * kPackedKvBytes;
    uint8_t *destination =
        device_pool + static_cast<int64_t>(device_row) * kPackedKvBytes;
    copy_656_warp(lane, source, destination);
  }
}

template <int TopK, int Capacity, int BlockThreads>
void launch_decode_cache_fill(
    const at::Tensor &logical_topk, const at::Tensor &valid_lengths,
    const uint8_t *host_device_pointer, const at::Tensor &host_pool,
    at::Tensor &device_pool, const at::Tensor &fresh_kv,
    const at::Tensor &host_locs, const at::Tensor &num_real_requests,
    const at::Tensor &metadata_status, const at::Tensor &request_indices,
    const at::Tensor &sequence_lengths, at::Tensor &cache_tokens,
    at::Tensor &lru_slots, const at::Tensor &physical_slots,
    at::Tensor &physical_topk, at::Tensor &cache_metrics, at::Tensor &status,
    int layer_id) {
  auto kernel = decode_cache_fill_kernel<TopK, Capacity, BlockThreads>;
  constexpr size_t shared_bytes = SharedLayout<TopK, Capacity>::bytes;
  if constexpr (shared_bytes > 48u * 1024u) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes));
  }
  const int32_t *host_page_ptr =
      host_locs.dtype() == at::kInt ? host_locs.data_ptr<int32_t>() : nullptr;
  const int64_t *host_i64_ptr =
      host_locs.dtype() == at::kLong ? host_locs.data_ptr<int64_t>() : nullptr;
  int *metrics_ptr =
      cache_metrics.numel() > 0 ? cache_metrics.data_ptr<int>() : nullptr;
  kernel<<<logical_topk.size(0), BlockThreads, shared_bytes,
           at::cuda::getCurrentCUDAStream()>>>(
      logical_topk.data_ptr<int>(), logical_topk.stride(0),
      valid_lengths.data_ptr<int>(), valid_lengths.stride(0),
      host_device_pointer, host_pool.size(0), device_pool.data_ptr<uint8_t>(),
      device_pool.size(0), fresh_kv.data_ptr<uint8_t>(),
      host_page_ptr, host_i64_ptr, host_locs.size(1),
      num_real_requests.data_ptr<int>(), metadata_status.data_ptr<int>(),
      request_indices.data_ptr<int>(), sequence_lengths.data_ptr<int>(),
      cache_tokens.data_ptr<int>(), lru_slots.data_ptr<int16_t>(),
      physical_slots.data_ptr<int>(), physical_topk.data_ptr<int>(),
      metrics_ptr, status.data_ptr<int>(), layer_id,
      cache_tokens.size(1), decode_no_reuse_enabled());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

} // namespace

void run_cache_fill(
    const at::Tensor &logical_topk, const at::Tensor &valid_lengths,
    at::Tensor &host_pool, at::Tensor &device_pool, const at::Tensor &fresh_kv,
    const at::Tensor &host_locs, const at::Tensor &num_real_requests,
    const at::Tensor &metadata_status, const at::Tensor &request_indices,
    const at::Tensor &sequence_lengths, at::Tensor &cache_tokens,
    at::Tensor &lru_slots, const at::Tensor &physical_slots,
    at::Tensor &physical_topk, at::Tensor &cache_metrics, at::Tensor &status,
    int64_t layer_id) {
  TORCH_CHECK(logical_topk.is_cuda() && logical_topk.dtype() == at::kInt &&
                  logical_topk.dim() == 3 && logical_topk.size(1) == 1 &&
                  logical_topk.stride(2) == 1,
              "logical_topk must be CUDA int32 [batch, 1, width] with "
              "contiguous width");
  const int64_t batch = logical_topk.size(0);
  const int64_t topk = logical_topk.size(2);
  TORCH_CHECK(batch > 0, "batch must be positive");
  TORCH_CHECK(valid_lengths.is_cuda() && valid_lengths.dtype() == at::kInt &&
                  valid_lengths.dim() == 1 && valid_lengths.numel() == batch,
              "valid_lengths must be CUDA int32 [batch]");
  TORCH_CHECK(host_pool.device().is_cpu() && host_pool.dtype() == at::kByte &&
                  host_pool.is_contiguous() && host_pool.dim() == 2 &&
                  host_pool.size(1) == kPackedKvBytes,
              "host_pool must be registered mapped CPU uint8 [rows, 656]");
  TORCH_CHECK(device_pool.is_cuda() && device_pool.dtype() == at::kByte &&
                  device_pool.is_contiguous() && device_pool.dim() == 2 &&
                  device_pool.size(1) == kPackedKvBytes,
              "device_pool must be contiguous CUDA uint8 [rows, 656]");
  TORCH_CHECK(fresh_kv.is_cuda() && fresh_kv.dtype() == at::kByte &&
                  fresh_kv.is_contiguous() &&
                  fresh_kv.sizes() == at::IntArrayRef({batch, kPackedKvBytes}),
              "fresh_kv must be contiguous CUDA uint8 [batch, 656]");
  TORCH_CHECK(host_locs.is_cuda() &&
                  (host_locs.dtype() == at::kInt ||
                   host_locs.dtype() == at::kLong) &&
                  host_locs.is_contiguous() && host_locs.dim() == 2,
              "host_locs must be contiguous CUDA int32 [requests, max_pages] "
              "or int64 [requests, context]");
  TORCH_CHECK(
      num_real_requests.is_cuda() && num_real_requests.dtype() == at::kInt &&
          num_real_requests.is_contiguous() && num_real_requests.numel() == 1,
      "num_real_requests must be contiguous CUDA int32 [1]");
  TORCH_CHECK(
      metadata_status.is_cuda() && metadata_status.dtype() == at::kInt &&
          metadata_status.is_contiguous() && metadata_status.numel() == 1,
      "metadata_status must be contiguous CUDA int32 [1]");
  TORCH_CHECK(
      request_indices.is_cuda() && request_indices.dtype() == at::kInt &&
          request_indices.is_contiguous() && request_indices.numel() == batch,
      "request_indices must be contiguous CUDA int32 [batch]");
  TORCH_CHECK(
      sequence_lengths.is_cuda() && sequence_lengths.dtype() == at::kInt &&
          sequence_lengths.is_contiguous() && sequence_lengths.numel() == batch,
      "sequence_lengths must be contiguous CUDA int32 [batch]");
  TORCH_CHECK(cache_tokens.is_cuda() && cache_tokens.dtype() == at::kInt &&
                  cache_tokens.is_contiguous() && cache_tokens.dim() == 3,
              "cache_tokens must be contiguous CUDA int32 [layers, requests, "
              "capacity]");
  const int64_t layers = cache_tokens.size(0);
  const int64_t requests = cache_tokens.size(1);
  const int64_t capacity = cache_tokens.size(2);
  TORCH_CHECK(
      lru_slots.is_cuda() && lru_slots.dtype() == at::kShort &&
          lru_slots.is_contiguous() &&
          lru_slots.sizes() == cache_tokens.sizes(),
      "lru_slots must be contiguous CUDA int16 [layers, requests, capacity]");
  TORCH_CHECK(
      physical_slots.is_cuda() && physical_slots.dtype() == at::kInt &&
          physical_slots.is_contiguous() &&
          physical_slots.sizes() == at::IntArrayRef({requests, capacity + 1}),
      "physical_slots must be contiguous CUDA int32 [requests, capacity + 1]");
  TORCH_CHECK(host_locs.size(0) == requests,
              "host_locs and candidate cache must have the same requests");
  TORCH_CHECK(physical_topk.is_cuda() && physical_topk.dtype() == at::kInt &&
                  physical_topk.is_contiguous() &&
                  physical_topk.sizes() == logical_topk.sizes(),
              "physical_topk must match logical_topk");
  TORCH_CHECK(cache_metrics.is_cuda() && cache_metrics.dtype() == at::kInt &&
                  cache_metrics.is_contiguous() &&
                  (cache_metrics.numel() == 0 ||
                   cache_metrics.sizes() == at::IntArrayRef({batch, 3})),
              "cache_metrics must be empty or contiguous CUDA int32 [batch, 3]");
  TORCH_CHECK(status.is_cuda() && status.dtype() == at::kInt &&
                  status.is_contiguous() && status.numel() == batch,
              "status must be contiguous CUDA int32 [batch]");
  TORCH_CHECK(layer_id >= 0 && layer_id < layers, "layer_id is out of range");
  const auto device = logical_topk.device();
  const at::Tensor *device_tensors[] = {
      &valid_lengths,     &device_pool,     &fresh_kv,        &host_locs,
      &num_real_requests, &metadata_status, &request_indices, &sequence_lengths,
      &cache_tokens,      &lru_slots,       &physical_slots,  &physical_topk,
      &cache_metrics,     &status};
  for (const at::Tensor *tensor : device_tensors) {
    TORCH_CHECK(tensor->device() == device,
                "DSA Cache Decode tensors must use one CUDA device");
  }
  const c10::cuda::CUDAGuard guard(device);
  void *host_device_pointer =
      resolve_host_device_pointer_cached(host_pool.data_ptr());

#define LAUNCH_DECODE_CACHE_FILL_CASE(K, C, T)                                 \
  if (topk == K && capacity == C) {                                            \
    launch_decode_cache_fill<K, C, T>(                                         \
        logical_topk, valid_lengths,                                           \
        static_cast<const uint8_t *>(host_device_pointer), host_pool,          \
        device_pool, fresh_kv, host_locs, num_real_requests, metadata_status,  \
        request_indices, sequence_lengths, cache_tokens, lru_slots,            \
        physical_slots, physical_topk, cache_metrics, status,                  \
        static_cast<int>(layer_id));                                           \
    return;                                                                    \
  }
  LAUNCH_DECODE_CACHE_FILL_CASE(2048, 4096, 1024)
  LAUNCH_DECODE_CACHE_FILL_CASE(1024, 2048, 1024)
  LAUNCH_DECODE_CACHE_FILL_CASE(512, 1024, 512)
  LAUNCH_DECODE_CACHE_FILL_CASE(256, 512, 512)
#undef LAUNCH_DECODE_CACHE_FILL_CASE
  TORCH_CHECK(false, "unsupported DSA Cache Decode (topk, capacity): (", topk,
              ", ", capacity, ")");
}

} // namespace sm90::dsa_cache::decode

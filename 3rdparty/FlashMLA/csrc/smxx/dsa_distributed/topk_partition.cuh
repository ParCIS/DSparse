#pragma once

// Adapted from SGLang a85383d8e7 (Apache-2.0).

#include <cuda_runtime.h>
#include <cstdint>

namespace flash_mla::distributed {

constexpr int kTopK = 2048;
constexpr int kWarpSize = 32;
constexpr int kLogicalWarps = kTopK / kWarpSize;
constexpr uint8_t kInvalidFlag = 0x40;
constexpr uint8_t kOverflowFlag = 0x80;

__device__ __forceinline__ uint32_t mix32(uint32_t x) {
  x = (x ^ (x >> 16)) * 0x7FEB352D;
  x = (x ^ (x >> 15)) * 0x846CA68B;
  return x ^ (x >> 16);
}

__device__ __forceinline__ uint32_t lane_mask_lt() {
  uint32_t mask;
  asm("mov.u32 %0, %%lanemask_lt;" : "=r"(mask));
  return mask;
}

__device__ __forceinline__ void scan_64(
    const uint16_t* counts, uint16_t* offsets, uint16_t* total) {
  const int lane = threadIdx.x & 31;
  constexpr uint32_t full_mask = 0xFFFFFFFFu;
  uint32_t first = counts[lane];
  uint32_t inclusive = first;
#pragma unroll
  for (int delta = 1; delta < 32; delta <<= 1) {
    const uint32_t value = __shfl_up_sync(full_mask, inclusive, delta);
    if (lane >= delta) inclusive += value;
  }
  offsets[lane] = static_cast<uint16_t>(inclusive - first);
  const uint32_t first_total = __shfl_sync(full_mask, inclusive, 31);
  uint32_t second = counts[32 + lane];
  inclusive = second;
#pragma unroll
  for (int delta = 1; delta < 32; delta <<= 1) {
    const uint32_t value = __shfl_up_sync(full_mask, inclusive, delta);
    if (lane >= delta) inclusive += value;
  }
  offsets[32 + lane] = static_cast<uint16_t>(first_total + inclusive - second);
  const uint32_t second_total = __shfl_sync(full_mask, inclusive, 31);
  if (lane == 0) *total = static_cast<uint16_t>(first_total + second_total);
}

template <int WorldSize>
struct PartitionStorage {
  uint8_t owners[kTopK];
  uint8_t local_offsets[kTopK];
  uint16_t warp_counts[WorldSize][kLogicalWarps];
  uint16_t warp_offsets[WorldSize][kLogicalWarps];
  uint16_t bucket_totals[WorldSize];
  uint16_t overflow_counts[kLogicalWarps];
  uint16_t overflow_offsets[kLogicalWarps];
  uint16_t overflow_total;
  uint16_t deficit_ends[WorldSize];
};

template <int WorldSize>
__device__ __forceinline__ void clear_warp_counts(PartitionStorage<WorldSize>& storage) {
  auto* counts = &storage.warp_counts[0][0];
  for (int index = threadIdx.x; index < WorldSize * kLogicalWarps; index += blockDim.x) counts[index] = 0;
}

template <int WorldSize>
__device__ __forceinline__ void scan_owner_counts(PartitionStorage<WorldSize>& storage) {
  const int warp = threadIdx.x / kWarpSize;
  if (warp < WorldSize) scan_64(storage.warp_counts[warp], storage.warp_offsets[warp], &storage.bucket_totals[warp]);
}

template <int WorldSize, int BlockThreads, bool WriteValidLengths>
__device__ __forceinline__ void partition_topk(
    const int32_t* __restrict__ positions,
    int32_t* __restrict__ output,
    int num_queries,
    int query,
    PartitionStorage<WorldSize>& storage) {
  constexpr int max_width = kTopK / WorldSize;
  constexpr int output_width = max_width + (WriteValidLengths ? 1 : 0);
  constexpr int warps = BlockThreads / kWarpSize;
  constexpr uint32_t full_mask = 0xFFFFFFFFu;
  const int lane = threadIdx.x & 31;
  const int physical_warp = threadIdx.x / 32;

  for (int slot = threadIdx.x; slot < kTopK; slot += BlockThreads) {
    const int rank = slot / max_width;
    const int offset = slot - rank * max_width;
    output[(static_cast<int64_t>(rank) * num_queries + query) * output_width + offset] = -1;
  }
  clear_warp_counts(storage);
  __syncthreads();

#pragma unroll
  for (int iteration = 0; iteration < kTopK / BlockThreads; ++iteration) {
    const int token_index = iteration * BlockThreads + threadIdx.x;
    const int logical_warp = iteration * warps + physical_warp;
    const int32_t token = positions[token_index];
    const bool valid = token >= 0;
    const uint8_t owner = valid ? static_cast<uint8_t>(mix32(static_cast<uint32_t>(token)) & (WorldSize - 1)) : 0;
    const uint32_t valid_mask = __ballot_sync(full_mask, valid);
    const uint32_t peers = __match_any_sync(full_mask, owner) & valid_mask;
    const int leader = __ffs(peers) - 1;
    storage.owners[token_index] = valid ? owner : kInvalidFlag;
    storage.local_offsets[token_index] = static_cast<uint8_t>(__popc(peers & lane_mask_lt()));
    if (valid && lane == leader) storage.warp_counts[owner][logical_warp] = static_cast<uint16_t>(__popc(peers));
  }
  __syncthreads();
  scan_owner_counts(storage);
  __syncthreads();

#pragma unroll
  for (int iteration = 0; iteration < kTopK / BlockThreads; ++iteration) {
    const int token_index = iteration * BlockThreads + threadIdx.x;
    const int logical_warp = iteration * warps + physical_warp;
    const uint8_t encoded = storage.owners[token_index];
    const bool valid = !(encoded & kInvalidFlag);
    const uint8_t owner = encoded & (WorldSize - 1);
    const int natural_offset = storage.warp_offsets[owner][logical_warp] + storage.local_offsets[token_index];
    const bool overflow = valid && natural_offset >= max_width;
    const uint32_t overflow_mask = __ballot_sync(full_mask, overflow);
    storage.owners[token_index] = valid ? static_cast<uint8_t>(owner | (overflow ? kOverflowFlag : 0)) : kInvalidFlag;
    storage.local_offsets[token_index] = static_cast<uint8_t>(__popc(overflow_mask & lane_mask_lt()));
    if (lane == 0) storage.overflow_counts[logical_warp] = static_cast<uint16_t>(__popc(overflow_mask));
  }
  __syncthreads();
  if (physical_warp == 0) scan_64(storage.overflow_counts, storage.overflow_offsets, &storage.overflow_total);
  if (threadIdx.x == 0) {
    int cumulative = 0;
#pragma unroll
    for (int rank = 0; rank < WorldSize; ++rank) {
      const int count = storage.bucket_totals[rank];
      cumulative += max_width - (count < max_width ? count : max_width);
      storage.deficit_ends[rank] = static_cast<uint16_t>(cumulative);
    }
  }
  __syncthreads();

#pragma unroll
  for (int iteration = 0; iteration < kTopK / BlockThreads; ++iteration) {
    const int token_index = iteration * BlockThreads + threadIdx.x;
    const int logical_warp = iteration * warps + physical_warp;
    uint8_t owner = storage.owners[token_index];
    if (owner & kOverflowFlag) {
      const int ordinal = storage.overflow_offsets[logical_warp] + storage.local_offsets[token_index];
      owner = 0;
#pragma unroll
      for (int rank = 0; rank < WorldSize - 1; ++rank) owner += ordinal >= storage.deficit_ends[rank];
      storage.owners[token_index] = owner;
    }
  }
  clear_warp_counts(storage);
  __syncthreads();

#pragma unroll
  for (int iteration = 0; iteration < kTopK / BlockThreads; ++iteration) {
    const int token_index = iteration * BlockThreads + threadIdx.x;
    const int logical_warp = iteration * warps + physical_warp;
    const uint8_t encoded = storage.owners[token_index];
    const bool valid = !(encoded & kInvalidFlag);
    const uint8_t owner = encoded & (WorldSize - 1);
    const uint32_t valid_mask = __ballot_sync(full_mask, valid);
    const uint32_t peers = __match_any_sync(full_mask, owner) & valid_mask;
    const int leader = __ffs(peers) - 1;
    storage.local_offsets[token_index] = static_cast<uint8_t>(__popc(peers & lane_mask_lt()));
    if (valid && lane == leader) storage.warp_counts[owner][logical_warp] = static_cast<uint16_t>(__popc(peers));
  }
  __syncthreads();
  scan_owner_counts(storage);
  __syncthreads();

#pragma unroll
  for (int iteration = 0; iteration < kTopK / BlockThreads; ++iteration) {
    const int token_index = iteration * BlockThreads + threadIdx.x;
    const int logical_warp = iteration * warps + physical_warp;
    const uint8_t owner = storage.owners[token_index];
    if (!(owner & kInvalidFlag)) {
      const int offset = storage.warp_offsets[owner][logical_warp] + storage.local_offsets[token_index];
      output[(static_cast<int64_t>(owner) * num_queries + query) * output_width + offset] = positions[token_index];
    }
  }
  if constexpr (WriteValidLengths) {
    if (threadIdx.x < WorldSize) {
      output[(static_cast<int64_t>(threadIdx.x) * num_queries + query) * output_width + max_width] =
          storage.bucket_totals[threadIdx.x];
    }
  }
}

}  // namespace flash_mla::distributed

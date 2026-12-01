#pragma once

// Adapted from SGLang a85383d8e7 (Apache-2.0), which in turn documents its
// dense-score selector as adapted from TileLang's DeepSeek-V3.2 TopK kernel.

#include <c10/macros/Macros.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace flash_mla::distributed::radix_topk {

constexpr int TopK = 2048;
constexpr int kThreadsPerBlock = 1024;

static __device__ __forceinline__ auto convert_to_uint32(float x) -> uint32_t {
  uint32_t bits = __float_as_uint(x);
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

static __device__ __forceinline__ auto coarse_bin(float x) -> uint8_t {
  return static_cast<uint8_t>(convert_to_uint32(x) >> 24);
}

struct DenseScoreAccessor {
  const float* input;
  int row_start;

  __device__ __forceinline__ float operator()(int index) const {
    return input[index + row_start];
  }
};

template <typename ScoreAccessor>
static __device__ void select(const ScoreAccessor& scores, int* __restrict__ index, int length) {
  int topk = TopK;
  constexpr auto kBlockSize = 1024;
  constexpr auto kRadix = 256;
  // Static shared-memory narrow candidate list (24 KiB): fits inside default
  // 48 KiB SMEM alongside caller's selected_indices (8 KiB) and PartitionStorage
  // (~6.3 KiB), cutting global scans from 8 passes down to 2 passes whenever the
  // threshold bin fits within kNarrowCap elements.
  constexpr int kNarrowCap = 3072;

  alignas(128) __shared__ int histogram[kRadix + 1];
  alignas(128) __shared__ int warp_totals[8];
  alignas(128) __shared__ int counters[3];
  alignas(128) __shared__ int threshold_bin_id;
  __shared__ int narrow_idx[kNarrowCap];
  __shared__ uint32_t narrow_key[kNarrowCap];
  auto& counter = counters[0];
  auto& tie_counter = counters[1];
  auto& narrow_count = counters[2];
  const int thread = threadIdx.x;

  if (thread < kRadix + 1) histogram[thread] = 0;
  __syncthreads();
  for (int idx = thread; idx < length; idx += kBlockSize) {
    atomicAdd(&histogram[coarse_bin(scores(idx))], 1);
  }
  __syncthreads();

  const auto reverse_cumsum = [&] {
    int val = 0;
    if (thread < kRadix) {
      const int lane = thread & 31;
      const int warp = thread >> 5;
      val = histogram[thread];
#pragma unroll
      for (int offset = 1; offset < 32; offset <<= 1) {
        const int other = __shfl_down_sync(0xffffffffu, val, offset);
        if (lane + offset < 32) val += other;
      }
      if (lane == 0) warp_totals[warp] = val;
    }
    __syncthreads();
    if (thread < kRadix) {
      const int warp = thread >> 5;
      int higher = 0;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        if (w > warp) higher += warp_totals[w];
      }
      histogram[thread] = val + higher;
    }
    __syncthreads();
  };

  reverse_cumsum();
  if (thread < kRadix && histogram[thread] > topk && histogram[thread + 1] <= topk) {
    threshold_bin_id = thread;
    counter = 0;
    tie_counter = 0;
    narrow_count = 0;
  }
  __syncthreads();
  auto threshold_bin = threshold_bin_id;
  const auto coarse_threshold_bin = threshold_bin;
  const int coarse_bin_count = histogram[threshold_bin] - histogram[threshold_bin + 1];
  topk -= histogram[threshold_bin + 1];

  if (topk == 0) {
    for (int idx = thread; idx < length; idx += kBlockSize) {
      if (static_cast<int>(coarse_bin(scores(idx))) > threshold_bin) {
        index[atomicAdd(&counter, 1)] = idx;
      }
    }
    __syncthreads();
    return;
  }

  // Emit values strictly above the coarse threshold. When the threshold bin fits
  // in SMEM (<= kNarrowCap), collect its (idx, key) pairs in the same pass so
  // all subsequent refinement rounds run purely out of shared memory with zero
  // further global rescans. Otherwise fall back to global rescan until a later
  // refinement round narrows below kNarrowCap.
  bool in_smem = coarse_bin_count <= kNarrowCap;
  for (int idx = thread; idx < length; idx += kBlockSize) {
    const auto key = convert_to_uint32(scores(idx));
    const auto bin = static_cast<int>(key >> 24);
    if (bin > threshold_bin) {
      index[atomicAdd(&counter, 1)] = idx;
    } else if (in_smem && bin == threshold_bin) {
      const int pos = atomicAdd(&narrow_count, 1);
      if (pos < kNarrowCap) {
        narrow_idx[pos] = idx;
        narrow_key[pos] = key;
      }
    }
  }
  __syncthreads();

  constexpr auto kRefinementRounds = 3;
  uint32_t prefix_mask = uint32_t{0xFF} << 24;
  uint32_t prefix_value = static_cast<uint32_t>(coarse_threshold_bin) << 24;
#pragma unroll
  for (int round = 0; round < kRefinementRounds; ++round) {
    const int offset = 16 - round * 8;

    if (thread < kRadix + 1) histogram[thread] = 0;
    __syncthreads();
    if (in_smem) {
      const int count = min(narrow_count, kNarrowCap);
      for (int i = thread; i < count; i += kBlockSize) {
        const uint32_t key = narrow_key[i];
        if ((key & prefix_mask) == prefix_value) {
          atomicAdd(&histogram[(key >> offset) & 0xFF], 1);
        }
      }
    } else {
      for (int idx = thread; idx < length; idx += kBlockSize) {
        const auto key = convert_to_uint32(scores(idx));
        if ((key & prefix_mask) == prefix_value) {
          atomicAdd(&histogram[(key >> offset) & 0xFF], 1);
        }
      }
    }
    __syncthreads();

    reverse_cumsum();
    if (thread < kRadix && histogram[thread] > topk && histogram[thread + 1] <= topk) {
      threshold_bin_id = thread;
      if (!in_smem) {
        narrow_count = 0;
      }
    }
    __syncthreads();
    threshold_bin = threshold_bin_id;
    const int round_bin_count = histogram[threshold_bin] - histogram[threshold_bin + 1];
    topk -= histogram[threshold_bin + 1];

    if (in_smem) {
      const int count = min(narrow_count, kNarrowCap);
      for (int i = thread; i < count; i += kBlockSize) {
        const uint32_t key = narrow_key[i];
        if ((key & prefix_mask) != prefix_value) {
          continue;
        }
        const auto bin = static_cast<int>((key >> offset) & 0xFF);
        if (bin > threshold_bin) {
          index[atomicAdd(&counter, 1)] = narrow_idx[i];
        } else if (round == kRefinementRounds - 1 && bin == threshold_bin && topk > 0) {
          const auto tie_rank = atomicAdd(&tie_counter, 1);
          if (tie_rank < topk) index[TopK - topk + tie_rank] = narrow_idx[i];
        }
      }
    } else {
      const bool collect_narrow =
          (round < kRefinementRounds - 1) && (topk > 0) && (round_bin_count <= kNarrowCap);
      for (int idx = thread; idx < length; idx += kBlockSize) {
        const auto key = convert_to_uint32(scores(idx));
        if ((key & prefix_mask) != prefix_value) {
          continue;
        }
        const auto bin = static_cast<int>((key >> offset) & 0xFF);
        if (bin > threshold_bin) {
          index[atomicAdd(&counter, 1)] = idx;
        } else if (collect_narrow && bin == threshold_bin) {
          const int pos = atomicAdd(&narrow_count, 1);
          if (pos < kNarrowCap) {
            narrow_idx[pos] = idx;
            narrow_key[pos] = key;
          }
        } else if (round == kRefinementRounds - 1 && bin == threshold_bin && topk > 0) {
          // Values in the final threshold bin have identical FP32 scores. They
          // may fill only the slots after all strictly-greater values. The former
          // shared output counter let a tied value race a greater value for the
          // final slot and made TopK inexact by one element.
          const auto tie_rank = atomicAdd(&tie_counter, 1);
          if (tie_rank < topk) index[TopK - topk + tie_rank] = idx;
        }
      }
      if (collect_narrow) {
        in_smem = true;
      }
    }
    __syncthreads();
    if (topk == 0 || round == kRefinementRounds - 1) break;
    prefix_mask |= uint32_t{0xFF} << offset;
    prefix_value |= static_cast<uint32_t>(threshold_bin) << offset;
  }
}

}  // namespace flash_mla::distributed::radix_topk

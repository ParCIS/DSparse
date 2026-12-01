// Packed all-to-all transport adapted from SGLang a85383d8e7 (Apache-2.0).
// This file contains only the packed-A2A path; the retired AG+RS path is not
// present in this extension.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <torch/all.h>

#include <cstdint>

namespace {

constexpr int kThreads = 256;
constexpr int kMergeVecThreads = 64;
constexpr int kMaxWorldSize = 8;

__global__ void pack_a2a_kernel(
    const __nv_bfloat16* __restrict__ local_out,
    const float* __restrict__ local_lse,
    uint8_t* __restrict__ send_bytes,
    int world_size,
    int local_heads,
    int value_dim) {
  const int query = blockIdx.x;
  const int destination = blockIdx.y;
  const int num_queries = gridDim.x;
  const int64_t partial_bytes =
      static_cast<int64_t>(num_queries) * local_heads * value_dim * sizeof(__nv_bfloat16);
  const int64_t chunk_bytes = partial_bytes + static_cast<int64_t>(num_queries) * local_heads * sizeof(float);
  constexpr int elements_per_int4 = 16 / sizeof(__nv_bfloat16);
  const int elements = local_heads * value_dim;
  const __nv_bfloat16* source =
      local_out + (static_cast<int64_t>(query) * world_size * local_heads + destination * local_heads) * value_dim;
  __nv_bfloat16* destination_out = reinterpret_cast<__nv_bfloat16*>(send_bytes + destination * chunk_bytes) +
      static_cast<int64_t>(query) * local_heads * value_dim;
  for (int vector = threadIdx.x; vector < elements / elements_per_int4; vector += blockDim.x) {
    reinterpret_cast<int4*>(destination_out)[vector] = reinterpret_cast<const int4*>(source)[vector];
  }
  if (threadIdx.x < local_heads) {
    float* destination_lse = reinterpret_cast<float*>(send_bytes + destination * chunk_bytes + partial_bytes);
    destination_lse[query * local_heads + threadIdx.x] =
        local_lse[query * world_size * local_heads + destination * local_heads + threadIdx.x];
  }
}

__global__ void merge_packed_a2a_vec8_kernel(
    const uint8_t* __restrict__ recv_bytes,
    __nv_bfloat16* __restrict__ merged_out,
    int world_size,
    int num_queries,
    int heads,
    int value_dim) {
  const int head = blockIdx.x % heads;
  const int query = blockIdx.x / heads;
  const int64_t partial_bytes =
      static_cast<int64_t>(num_queries) * heads * value_dim * sizeof(__nv_bfloat16);
  const int64_t chunk_bytes = partial_bytes + static_cast<int64_t>(num_queries) * heads * sizeof(float);
  __shared__ float weights[kMaxWorldSize];
  if (threadIdx.x < 32) {
    const int lane = threadIdx.x;
    float lse = -CUDART_INF_F;
    if (lane < world_size) {
      const float raw = *reinterpret_cast<const float*>(
          recv_bytes + static_cast<int64_t>(lane) * chunk_bytes + partial_bytes +
          (static_cast<int64_t>(query) * heads + head) * sizeof(float));
      lse = isinf(raw) ? -CUDART_INF_F : raw;
    }
    float max_lse = lse;
    max_lse = fmaxf(max_lse, __shfl_xor_sync(0xffffffffu, max_lse, 4));
    max_lse = fmaxf(max_lse, __shfl_xor_sync(0xffffffffu, max_lse, 2));
    max_lse = fmaxf(max_lse, __shfl_xor_sync(0xffffffffu, max_lse, 1));
    const float safe_max = max_lse == -CUDART_INF_F ? 0.0f : max_lse;
    const float weight = (lane < world_size && lse != -CUDART_INF_F)
        ? expf(lse - safe_max) : 0.0f;
    float denom = weight;
    denom += __shfl_xor_sync(0xffffffffu, denom, 4);
    denom += __shfl_xor_sync(0xffffffffu, denom, 2);
    denom += __shfl_xor_sync(0xffffffffu, denom, 1);
    denom = denom == 0.0f ? 1.0f : denom;
    if (lane < world_size) {
      weights[lane] = weight / denom;
    }
  }
  __syncthreads();
  const int64_t output_offset = (static_cast<int64_t>(query) * heads + head) * value_dim;
  const int num_vecs = value_dim >> 3;
  uint4* out_vecs = reinterpret_cast<uint4*>(merged_out + output_offset);
  for (int vec = threadIdx.x; vec < num_vecs; vec += blockDim.x) {
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int source = 0; source < kMaxWorldSize; ++source) {
      if (source < world_size) {
        const float w = weights[source];
        if (w != 0.0f) {
          const uint4 raw_vec = reinterpret_cast<const uint4*>(
              recv_bytes + static_cast<int64_t>(source) * chunk_bytes +
              output_offset * sizeof(__nv_bfloat16))[vec];
          const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw_vec);
#pragma unroll
          for (int p = 0; p < 4; ++p) {
            const float2 f = __bfloat1622float2(pairs[p]);
            acc[2 * p] += w * f.x;
            acc[2 * p + 1] += w * f.y;
          }
        }
      }
    }
    uint4 out_vec;
    __nv_bfloat162* out_pairs = reinterpret_cast<__nv_bfloat162*>(&out_vec);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      out_pairs[p] = __float22bfloat162_rn(make_float2(acc[2 * p], acc[2 * p + 1]));
    }
    out_vecs[vec] = out_vec;
  }
}

__global__ void merge_packed_a2a_kernel(
    const uint8_t* __restrict__ recv_bytes,
    __nv_bfloat16* __restrict__ merged_out,
    int world_size,
    int num_queries,
    int heads,
    int value_dim) {
  const int head = blockIdx.x % heads;
  const int query = blockIdx.x / heads;
  const int64_t partial_bytes =
      static_cast<int64_t>(num_queries) * heads * value_dim * sizeof(__nv_bfloat16);
  const int64_t chunk_bytes = partial_bytes + static_cast<int64_t>(num_queries) * heads * sizeof(float);
  __shared__ float weights[kMaxWorldSize];
  if (threadIdx.x == 0) {
    float lses[kMaxWorldSize];
    float max_lse = -CUDART_INF_F;
#pragma unroll
    for (int source = 0; source < kMaxWorldSize; ++source) {
      if (source < world_size) {
        const float raw = *reinterpret_cast<const float*>(
            recv_bytes + source * chunk_bytes + partial_bytes + (query * heads + head) * sizeof(float));
        lses[source] = isinf(raw) ? -CUDART_INF_F : raw;
        max_lse = fmaxf(max_lse, lses[source]);
      }
    }
    const float safe_max = max_lse == -CUDART_INF_F ? 0.0f : max_lse;
    float denominator = 0.0f;
#pragma unroll
    for (int source = 0; source < kMaxWorldSize; ++source) {
      if (source < world_size) {
        const float value = lses[source] == -CUDART_INF_F ? 0.0f : expf(lses[source] - safe_max);
        weights[source] = value;
        denominator += value;
      }
    }
    denominator = denominator == 0.0f ? 1.0f : denominator;
#pragma unroll
    for (int source = 0; source < kMaxWorldSize; ++source) {
      if (source < world_size) weights[source] /= denominator;
    }
  }
  __syncthreads();
  const int64_t output_offset = (static_cast<int64_t>(query) * heads + head) * value_dim;
  for (int value = threadIdx.x; value < value_dim; value += blockDim.x) {
    float accumulator = 0.0f;
#pragma unroll
    for (int source = 0; source < kMaxWorldSize; ++source) {
      if (source < world_size && weights[source] != 0.0f) {
        const auto* input = reinterpret_cast<const __nv_bfloat16*>(
            recv_bytes + source * chunk_bytes + (output_offset + value) * sizeof(__nv_bfloat16));
        accumulator += weights[source] * __bfloat162float(*input);
      }
    }
    merged_out[output_offset + value] = __float2bfloat16(accumulator);
  }
}

}  // namespace

void dsa_dist_pack_a2a(
    const at::Tensor& local_out,
    const at::Tensor& local_lse,
    at::Tensor& send_bytes,
    int64_t world_size) {
  TORCH_CHECK(local_out.is_cuda() && local_lse.is_cuda() && send_bytes.is_cuda(),
              "packed-A2A tensors must be CUDA tensors");
  TORCH_CHECK(local_out.scalar_type() == at::kBFloat16, "local_out must be BF16");
  TORCH_CHECK(local_lse.scalar_type() == at::kFloat && send_bytes.scalar_type() == at::kByte,
              "local_lse must be FP32 and send_bytes must be uint8");
  TORCH_CHECK(local_out.is_contiguous() && local_lse.is_contiguous() && send_bytes.is_contiguous(),
              "packed-A2A tensors must be contiguous");
  TORCH_CHECK(local_out.device() == local_lse.device() && local_out.device() == send_bytes.device(),
              "packed-A2A tensors must use one CUDA device");
  TORCH_CHECK(local_out.dim() == 3 && local_lse.dim() == 2,
              "local_out must be [Q, world*H, V] and local_lse [Q, world*H]");
  const int queries = local_out.size(0);
  const int total_heads = local_out.size(1);
  const int value_dim = local_out.size(2);
  const int world = static_cast<int>(world_size);
  TORCH_CHECK(world == 2 || world == 4 || world == 8, "world_size must be 2, 4, or 8");
  TORCH_CHECK(total_heads % world == 0, "total heads must be divisible by world_size");
  const int local_heads = total_heads / world;
  TORCH_CHECK(local_lse.sizes() == at::IntArrayRef({queries, total_heads}), "local_lse shape mismatch");
  const int64_t expected = static_cast<int64_t>(world) * queries * local_heads *
      (static_cast<int64_t>(value_dim) * sizeof(at::BFloat16) + sizeof(float));
  TORCH_CHECK(send_bytes.numel() == expected, "send_bytes size mismatch");
  TORCH_CHECK((static_cast<int64_t>(local_heads) * value_dim * sizeof(at::BFloat16)) % 16 == 0,
              "each partial-output row must be 16-byte aligned");
  if (queries == 0) return;
  const c10::cuda::CUDAGuard guard(local_out.device());
  const auto stream = at::cuda::getCurrentCUDAStream().stream();
  pack_a2a_kernel<<<dim3(queries, world), kThreads, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(local_out.data_ptr<at::BFloat16>()),
      local_lse.data_ptr<float>(), send_bytes.data_ptr<uint8_t>(), world, local_heads, value_dim);
  const auto result = cudaGetLastError();
  TORCH_CHECK(result == cudaSuccess, "packed-A2A pack failed: ", cudaGetErrorString(result));
}

void dsa_dist_merge_packed_a2a(
    const at::Tensor& recv_bytes,
    at::Tensor& merged_out,
    int64_t world_size) {
  TORCH_CHECK(recv_bytes.is_cuda() && merged_out.is_cuda(), "packed-A2A tensors must be CUDA tensors");
  TORCH_CHECK(recv_bytes.scalar_type() == at::kByte && merged_out.scalar_type() == at::kBFloat16,
              "recv_bytes must be uint8 and merged_out must be BF16");
  TORCH_CHECK(recv_bytes.is_contiguous() && merged_out.is_contiguous(),
              "packed-A2A tensors must be contiguous");
  TORCH_CHECK(recv_bytes.device() == merged_out.device(), "packed-A2A tensors must use one CUDA device");
  TORCH_CHECK(merged_out.dim() == 3, "merged_out must be [Q, H, V]");
  const int queries = merged_out.size(0);
  const int heads = merged_out.size(1);
  const int value_dim = merged_out.size(2);
  const int world = static_cast<int>(world_size);
  TORCH_CHECK(world == 2 || world == 4 || world == 8, "world_size must be 2, 4, or 8");
  const int64_t expected = static_cast<int64_t>(world) * queries * heads *
      (static_cast<int64_t>(value_dim) * sizeof(at::BFloat16) + sizeof(float));
  TORCH_CHECK(recv_bytes.numel() == expected, "recv_bytes size mismatch");
  if (queries == 0 || heads == 0) return;
  const c10::cuda::CUDAGuard guard(recv_bytes.device());
  const auto stream = at::cuda::getCurrentCUDAStream().stream();
  const int64_t partial_bytes =
      static_cast<int64_t>(queries) * heads * value_dim * sizeof(__nv_bfloat16);
  const int64_t chunk_bytes = partial_bytes + static_cast<int64_t>(queries) * heads * sizeof(float);
  const uint8_t* recv_ptr = recv_bytes.data_ptr<uint8_t>();
  auto* out_ptr = reinterpret_cast<__nv_bfloat16*>(merged_out.data_ptr<at::BFloat16>());
  const bool can_vec8 = (value_dim % 8 == 0) && ((chunk_bytes & 15) == 0) &&
      ((reinterpret_cast<uintptr_t>(recv_ptr) & 15) == 0) &&
      ((reinterpret_cast<uintptr_t>(out_ptr) & 15) == 0);
  if (can_vec8) {
    merge_packed_a2a_vec8_kernel<<<queries * heads, kMergeVecThreads, 0, stream>>>(
        recv_ptr, out_ptr, world, queries, heads, value_dim);
  } else {
    merge_packed_a2a_kernel<<<queries * heads, kThreads, 0, stream>>>(
        recv_ptr, out_ptr, world, queries, heads, value_dim);
  }
  const auto result = cudaGetLastError();
  TORCH_CHECK(result == cudaSuccess, "packed-A2A merge failed: ", cudaGetErrorString(result));
}

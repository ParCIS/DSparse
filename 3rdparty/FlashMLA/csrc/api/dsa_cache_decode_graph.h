#pragma once

#include <torch/all.h>

namespace sm90::dsa_cache::decode {

// Fixed-address Decode support for CUDA Graph capture. Cache fill updates the
// persistent cache in place; attention consumes the generated physical TopK.
std::vector<int64_t> workspace_config(
    const at::Tensor& anchor,
    int64_t q_heads);

void prepare_metadata(
    const at::Tensor& anchor,
    at::Tensor& tile_scheduler_metadata,
    at::Tensor& num_splits,
    int64_t topk,
    int64_t q_heads);

void run_cache_fill(
    const at::Tensor& logical_topk,
    const at::Tensor& valid_lengths,
    at::Tensor& host_pool,
    at::Tensor& device_pool,
    const at::Tensor& fresh_kv,
    const at::Tensor& host_locs,
    const at::Tensor& num_real_requests,
    const at::Tensor& metadata_status,
    const at::Tensor& request_indices,
    const at::Tensor& sequence_lengths,
    at::Tensor& cache_tokens,
    at::Tensor& lru_slots,
    const at::Tensor& physical_slots,
    at::Tensor& physical_topk,
    at::Tensor& cache_metrics,
    at::Tensor& status,
    int64_t layer_id);

void run_preallocated(
    const at::Tensor& q,
    const at::Tensor& logical_topk,
    const at::Tensor& valid_lengths,
    at::Tensor& host_pool,
    at::Tensor& device_pool,
    const at::Tensor& fresh_kv,
    const at::Tensor& host_locs,
    const at::Tensor& num_real_requests,
    const at::Tensor& metadata_status,
    const at::Tensor& request_indices,
    const at::Tensor& sequence_lengths,
    at::Tensor& cache_tokens,
    at::Tensor& lru_slots,
    const at::Tensor& physical_slots,
    at::Tensor& physical_topk,
    at::Tensor& cache_metrics,
    at::Tensor& status,
    at::Tensor& out,
    at::Tensor& lse,
    at::Tensor& tile_scheduler_metadata,
    at::Tensor& num_splits,
    at::Tensor& lse_accum,
    at::Tensor& o_accum,
    int64_t layer_id,
    double softmax_scale);

}  // namespace sm90::dsa_cache::decode

#pragma once

#include <torch/all.h>

namespace sm90::dsa_cache {
namespace prefill {

// Test/benchmark-only low-level entry point. Production callers must use
// dsa_cache_prefill().
void run_executor(
    const at::Tensor &q,
    at::Tensor &remap,
    at::Tensor &host_pool,
    at::Tensor &banks,
    const at::Tensor &fresh_kv,
    const at::Tensor &host_locs,
    const at::Tensor &request_indices,
    const at::Tensor &execution_round_offsets,
    const at::Tensor &execution_row_ids,
    const at::Tensor &actual_rounds,
    const at::Tensor &kv_prepare_descriptors,
    const at::Tensor &round_kv_prepare_counts,
    at::Tensor &phase_state,
    at::Tensor &out,
    at::Tensor &lse,
    at::Tensor &status,
    double softmax_scale);

// Test/benchmark-only low-level entry point. Production callers must use
// dsa_cache_prefill().
void run_planner(
    const at::Tensor &logical_topk,
    const at::Tensor &cu_seqlens_q,
    const at::Tensor &request_indices,
    const at::Tensor &expected_epochs,
    const at::Tensor &kv_lens,
    const at::Tensor &host_ready_lens,
    const at::Tensor &request_epoch,
    at::Tensor &bank_token_to_slot,
    at::Tensor &bank_slot_to_token,
    at::Tensor &working_tokens,
    at::Tensor &missing_tokens,
    at::Tensor &lru_scratch,
    at::Tensor &chunk_bits,
    at::Tensor &desired_bits,
    at::Tensor &request_round_offsets,
    at::Tensor &request_round_counts,
    at::Tensor &actual_rounds,
    at::Tensor &kv_prepare_descriptors,
    at::Tensor &round_kv_prepare_counts,
    at::Tensor &execution_round_offsets,
    at::Tensor &execution_row_ids,
    at::Tensor &physical_remap,
    at::Tensor &compact_remap_scratch,
    at::Tensor &phase_state,
    at::Tensor &status,
    int64_t max_seqlen_k,
    int64_t max_rounds,
    int64_t layer_id);

// Production Prefill entry point. Planner and Executor are submitted to the
// current CUDA stream as one host-side operation. When reuse_plan is true,
// the 6-kernel Planner is skipped and only phase_state is asynchronously zeroed.
void run(
    const at::Tensor &q,
    const at::Tensor &logical_topk,
    at::Tensor &host_pool,
    at::Tensor &banks,
    const at::Tensor &fresh_kv,
    const at::Tensor &host_locs,
    const at::Tensor &host_ready_lens,
    const at::Tensor &request_epoch,
    const at::Tensor &cu_seqlens_q,
    const at::Tensor &request_indices,
    const at::Tensor &expected_epochs,
    const at::Tensor &kv_lens,
    at::Tensor &bank_token_to_slot,
    at::Tensor &bank_slot_to_token,
    at::Tensor &working_tokens,
    at::Tensor &missing_tokens,
    at::Tensor &lru_scratch,
    at::Tensor &chunk_bits,
    at::Tensor &desired_bits,
    at::Tensor &request_round_offsets,
    at::Tensor &request_round_counts,
    at::Tensor &actual_rounds,
    at::Tensor &kv_prepare_descriptors,
    at::Tensor &round_kv_prepare_counts,
    at::Tensor &execution_round_offsets,
    at::Tensor &execution_row_ids,
    at::Tensor &physical_remap,
    at::Tensor &compact_remap_scratch,
    at::Tensor &phase_state,
    at::Tensor &out,
    at::Tensor &lse,
    at::Tensor &status,
    int64_t max_seqlen_k,
    int64_t max_rounds,
    int64_t layer_id,
    double softmax_scale,
    bool reuse_plan = false);

}  // namespace prefill

void stage_fresh_to_host_batch(
    const at::Tensor &fresh_kv,
    at::Tensor &host_pool,
    const at::Tensor &host_locs,
    const at::Tensor &host_ready_lens,
    const at::Tensor &request_epoch,
    const at::Tensor &request_indices,
    const at::Tensor &expected_epochs,
    const at::Tensor &prefix_lens,
    const at::Tensor &final_kv_lens,
    const at::Tensor &local_cu_seqlens_q,
    const at::Tensor &local_request_indices,
    const at::Tensor &local_expected_epochs,
    const at::Tensor &local_fragment_kv_lens,
    at::Tensor &status,
    int64_t layer_id);

void publish_host_ready_batch(
    at::Tensor &host_ready_lens,
    const at::Tensor &request_indices,
    const at::Tensor &final_kv_lens,
    const at::Tensor &status,
    int64_t layer_id);

void finish_decode_step(
    const at::Tensor& fresh_kv,
    at::Tensor& host_pool,
    const at::Tensor& host_locs,
    at::Tensor& host_ready_lens,
    const at::Tensor& request_indices,
    const at::Tensor& sequence_lengths,
    const at::Tensor& num_real_requests,
    const at::Tensor& metadata_status,
    bool stage_host,
    int64_t writer_rank = 0,
    int64_t writer_world_size = 1);

}  // namespace sm90::dsa_cache

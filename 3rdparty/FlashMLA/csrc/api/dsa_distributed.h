#pragma once

#include <torch/all.h>

void dsa_dist_pack_local_topk_candidates(
    const at::Tensor& scores,
    const at::Tensor& lengths,
    const at::Tensor& score_starts,
    const at::Tensor& logical_positions,
    const at::Tensor& send_offsets,
    const at::Tensor& candidate_lengths,
    at::Tensor& send_candidates);

void dsa_dist_materialize_decode_metadata(
    const at::Tensor& sequence_lengths,
    const at::Tensor& num_real_requests,
    at::Tensor& local_token_counts,
    at::Tensor& local_score_starts,
    at::Tensor& query_source_offsets,
    at::Tensor& query_candidate_lengths,
    int64_t rank,
    int64_t world_size,
    int64_t reducer_query_offset);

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
    int64_t reducer_query_offset);

void dsa_dist_pack_decode_topk_candidates(
    const at::Tensor& scores,
    const at::Tensor& lengths,
    const at::Tensor& score_starts,
    at::Tensor& send_candidates,
    int64_t rank,
    int64_t world_size);

void dsa_dist_select_global_topk(
    const at::Tensor& recv_candidates,
    const at::Tensor& recv_offsets,
    const at::Tensor& query_source_offsets,
    const at::Tensor& query_candidate_lengths,
    at::Tensor& logical_positions);

void dsa_dist_select_partition_topk(
    const at::Tensor& recv_candidates,
    const at::Tensor& recv_offsets,
    const at::Tensor& query_source_offsets,
    const at::Tensor& query_candidate_lengths,
    at::Tensor& partitioned_payload,
    int64_t world_size);

void dsa_dist_pack_a2a(
    const at::Tensor& local_out,
    const at::Tensor& local_lse,
    at::Tensor& send_bytes,
    int64_t world_size);

void dsa_dist_merge_packed_a2a(
    const at::Tensor& recv_bytes,
    at::Tensor& merged_out,
    int64_t world_size);

void dsa_dist_register_host_memory(const at::Tensor& tensor);

void dsa_dist_unregister_host_memory(const at::Tensor& tensor);

int64_t dsa_dist_host_device_pointer(const at::Tensor& tensor);

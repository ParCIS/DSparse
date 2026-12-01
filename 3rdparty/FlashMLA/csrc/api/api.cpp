#include <torch/extension.h>

#include "dense_decode.h"
#include "dense_fwd.h"
#include "dsa_cache.h"
#include "dsa_cache_decode_graph.h"
#include "dsa_distributed.h"
#include "sparse_decode.h"
#include "sparse_fwd.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "FlashMLA";
    m.def("sparse_decode_fwd", &sparse_attn_decode_interface);
    m.def("dense_decode_fwd", &dense_attn_decode_interface);
    m.def("sparse_prefill_fwd", &sparse_attn_prefill_interface);
#ifndef FLASH_MLA_DISABLE_SM100
    m.def("dense_prefill_fwd", &FMHACutlassSM100FwdRun);
    m.def("dense_prefill_bwd", &FMHACutlassSM100BwdRun);
#endif

    m.def("dsa_dist_pack_local_topk_candidates",
          &dsa_dist_pack_local_topk_candidates,
          py::arg("scores"), py::arg("lengths"),
          py::arg("score_starts"), py::arg("logical_positions"),
          py::arg("send_offsets"),
          py::arg("candidate_lengths"), py::arg("send_candidates"));
    m.def("_dsa_dist_materialize_decode_metadata",
          &dsa_dist_materialize_decode_metadata,
          py::arg("sequence_lengths"), py::arg("num_real_requests"),
          py::arg("local_token_counts"), py::arg("local_score_starts"),
          py::arg("query_source_offsets"),
          py::arg("query_candidate_lengths"), py::arg("rank"),
          py::arg("world_size"), py::arg("reducer_query_offset"));
    m.def("_dsa_dist_prepare_sglang_decode_step",
          &dsa_dist_prepare_sglang_decode_step,
          py::arg("req_pool_indices"), py::arg("sequence_lengths"),
          py::arg("num_real_requests"), py::arg("request_epoch"),
          py::arg("indexer_page_table"),
          py::arg("mapped_sequence_lengths"), py::arg("request_indices"),
          py::arg("local_token_counts"), py::arg("local_score_starts"),
          py::arg("query_source_offsets"),
          py::arg("query_candidate_lengths"),
          py::arg("owner_page_table"), py::arg("index_store_locs"),
          py::arg("status"), py::arg("dummy_slot_begin"), py::arg("rank"),
          py::arg("world_size"), py::arg("reducer_query_offset"));
    m.def("_dsa_dist_pack_decode_topk_candidates",
          &dsa_dist_pack_decode_topk_candidates,
          py::arg("scores"), py::arg("lengths"),
          py::arg("score_starts"), py::arg("send_candidates"),
          py::arg("rank"), py::arg("world_size"));
    m.def("dsa_dist_select_global_topk", &dsa_dist_select_global_topk,
          py::arg("recv_candidates"), py::arg("recv_offsets"),
          py::arg("query_source_offsets"),
          py::arg("query_candidate_lengths"), py::arg("logical_positions"));
    m.def("dsa_dist_select_partition_topk", &dsa_dist_select_partition_topk,
          py::arg("recv_candidates"), py::arg("recv_offsets"),
          py::arg("query_source_offsets"),
          py::arg("query_candidate_lengths"),
          py::arg("partitioned_payload"), py::arg("world_size"));
    m.def("dsa_dist_pack_a2a", &dsa_dist_pack_a2a,
          py::arg("local_out"), py::arg("local_lse"),
          py::arg("send_bytes"), py::arg("world_size"));
    m.def("dsa_dist_merge_packed_a2a", &dsa_dist_merge_packed_a2a,
          py::arg("recv_bytes"), py::arg("merged_out"),
          py::arg("world_size"));
    m.def("dsa_dist_register_host_memory", &dsa_dist_register_host_memory,
          py::arg("tensor"));
    m.def("dsa_dist_unregister_host_memory", &dsa_dist_unregister_host_memory,
          py::arg("tensor"));
    m.def("dsa_dist_host_device_pointer", &dsa_dist_host_device_pointer,
          py::arg("tensor"));

    // Test/benchmark-only low-level entry point. Production callers must use
    // dsa_cache_prefill().
    m.def("_run_dsa_cache_prefill_planner",
          &sm90::dsa_cache::prefill::run_planner,
          "Test/benchmark-only Planner; production callers use dsa_cache_prefill.",
          py::arg("logical_topk"), py::arg("cu_seqlens_q"),
          py::arg("request_indices"), py::arg("expected_epochs"),
          py::arg("kv_lens"), py::arg("host_ready_lens"),
          py::arg("request_epoch"), py::arg("bank_token_to_slot"),
          py::arg("bank_slot_to_token"), py::arg("working_tokens"),
          py::arg("missing_tokens"), py::arg("lru_scratch"),
          py::arg("chunk_bits"), py::arg("desired_bits"),
          py::arg("request_round_offsets"),
          py::arg("request_round_counts"), py::arg("actual_rounds"),
          py::arg("kv_prepare_descriptors"), py::arg("round_kv_prepare_counts"),
          py::arg("execution_round_offsets"), py::arg("execution_row_ids"),
          py::arg("physical_remap"), py::arg("compact_remap_scratch"),
          py::arg("phase_state"),
          py::arg("status"), py::arg("max_seqlen_k"),
          py::arg("max_rounds"), py::arg("layer_id"));
    // Test/benchmark-only low-level entry point. Production callers must use
    // dsa_cache_prefill().
    m.def("_run_dsa_cache_prefill_executor",
          &sm90::dsa_cache::prefill::run_executor,
          "Test/benchmark-only Executor; production callers use dsa_cache_prefill.",
          py::arg("q"), py::arg("remap"), py::arg("host_pool"),
          py::arg("banks"), py::arg("fresh_kv"), py::arg("host_locs"),
          py::arg("request_indices"),
          py::arg("execution_round_offsets"), py::arg("execution_row_ids"),
          py::arg("actual_rounds"),
          py::arg("kv_prepare_descriptors"), py::arg("round_kv_prepare_counts"),
          py::arg("phase_state"),
          py::arg("out"), py::arg("lse"), py::arg("status"),
          py::arg("softmax_scale"));
    m.def("dsa_cache_prefill",
          &sm90::dsa_cache::prefill::run,
          py::arg("q"), py::arg("logical_topk"), py::arg("host_pool"),
          py::arg("banks"), py::arg("fresh_kv"), py::arg("host_locs"),
          py::arg("host_ready_lens"), py::arg("request_epoch"),
          py::arg("cu_seqlens_q"), py::arg("request_indices"),
          py::arg("expected_epochs"), py::arg("kv_lens"),
          py::arg("bank_token_to_slot"), py::arg("bank_slot_to_token"),
          py::arg("working_tokens"), py::arg("missing_tokens"),
          py::arg("lru_scratch"), py::arg("chunk_bits"),
          py::arg("desired_bits"), py::arg("request_round_offsets"),
          py::arg("request_round_counts"), py::arg("actual_rounds"),
          py::arg("kv_prepare_descriptors"), py::arg("round_kv_prepare_counts"),
          py::arg("execution_round_offsets"), py::arg("execution_row_ids"),
          py::arg("physical_remap"), py::arg("compact_remap_scratch"),
          py::arg("phase_state"),
          py::arg("out"), py::arg("lse"), py::arg("status"),
          py::arg("max_seqlen_k"), py::arg("max_rounds"),
          py::arg("layer_id"),
          py::arg("softmax_scale"),
          py::arg("reuse_plan") = false);

    m.def("_dsa_cache_decode_workspace_config",
          &sm90::dsa_cache::decode::workspace_config,
          py::arg("anchor"), py::arg("q_heads"));
    m.def("_dsa_cache_decode_prepare_metadata",
          &sm90::dsa_cache::decode::prepare_metadata,
          py::arg("anchor"), py::arg("tile_scheduler_metadata"),
          py::arg("num_splits"), py::arg("topk"), py::arg("q_heads"));
    m.def(
          "_dsa_cache_decode_fill",
          &sm90::dsa_cache::decode::run_cache_fill,
          py::arg("logical_topk"), py::arg("valid_lengths"),
          py::arg("host_pool"), py::arg("device_pool"),
          py::arg("fresh_kv"), py::arg("host_locs"),
          py::arg("num_real_requests"), py::arg("metadata_status"),
          py::arg("request_indices"), py::arg("sequence_lengths"),
          py::arg("cache_tokens"), py::arg("lru_slots"),
          py::arg("physical_slots"), py::arg("physical_topk"),
          py::arg("cache_metrics"), py::arg("status"),
          py::arg("layer_id"));
    m.def(
          "_dsa_cache_decode_preallocated",
          &sm90::dsa_cache::decode::run_preallocated,
          py::arg("q"), py::arg("logical_topk"),
          py::arg("valid_lengths"), py::arg("host_pool"),
          py::arg("device_pool"), py::arg("fresh_kv"),
          py::arg("host_locs"), py::arg("num_real_requests"),
          py::arg("metadata_status"), py::arg("request_indices"),
          py::arg("sequence_lengths"), py::arg("cache_tokens"),
          py::arg("lru_slots"), py::arg("physical_slots"),
          py::arg("physical_topk"), py::arg("cache_metrics"),
          py::arg("status"), py::arg("out"), py::arg("lse"),
          py::arg("tile_scheduler_metadata"), py::arg("num_splits"),
          py::arg("lse_accum"), py::arg("o_accum"),
          py::arg("layer_id"), py::arg("softmax_scale"));
    m.def("dsa_cache_stage_fresh_to_host_batch",
          &sm90::dsa_cache::stage_fresh_to_host_batch,
          py::arg("fresh_kv"), py::arg("host_pool"), py::arg("host_locs"),
          py::arg("host_ready_lens"), py::arg("request_epoch"),
          py::arg("request_indices"), py::arg("expected_epochs"),
          py::arg("prefix_lens"), py::arg("final_kv_lens"),
          py::arg("local_cu_seqlens_q"),
          py::arg("local_request_indices"),
          py::arg("local_expected_epochs"),
          py::arg("local_fragment_kv_lens"), py::arg("status"),
          py::arg("layer_id"));
    m.def("dsa_cache_publish_host_ready_batch",
          &sm90::dsa_cache::publish_host_ready_batch,
          py::arg("host_ready_lens"), py::arg("request_indices"),
          py::arg("final_kv_lens"), py::arg("status"),
          py::arg("layer_id"));
    m.def("_dsa_cache_finish_decode_step",
          &sm90::dsa_cache::finish_decode_step,
          py::arg("fresh_kv"), py::arg("host_pool"),
          py::arg("host_locs"), py::arg("host_ready_lens"),
          py::arg("request_indices"), py::arg("sequence_lengths"),
          py::arg("num_real_requests"), py::arg("metadata_status"),
          py::arg("stage_host"),
          py::arg("writer_rank") = 0,
          py::arg("writer_world_size") = 1);
}

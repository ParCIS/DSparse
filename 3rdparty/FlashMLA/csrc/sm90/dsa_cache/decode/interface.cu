#include "api/dsa_cache_decode_graph.h"
#include "api/common.h"
#include "api/sparse_decode.h"
#include "params.h"
#include "sm90/dsa_cache/common.cuh"
#include "sm90/decode/sparse_fp8/splitkv_mla.h"
#include "smxx/decode/combine/combine.h"
#include "smxx/decode/get_decoding_sched_meta/get_decoding_sched_meta.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

namespace sm90::dsa_cache::decode {
namespace {

constexpr int kDecodeSq = 1;
constexpr int kDecodeQkDim = 576;
constexpr int kDecodeValueDim = 512;
constexpr int kDecodePageSize = 64;
constexpr int kDecodeBlockTopk = 64;
constexpr int kDecodeFixedOverheadBlocks = 5;

int decode_num_sm_parts(int64_t q_heads) {
    TORCH_CHECK(q_heads == 64 || q_heads == 128,
                "DSA Cache Decode supports 64 or 128 query heads");
    const Arch arch;
    TORCH_CHECK(arch.is_sm90a(),
                "DSA Cache Decode Graph supports Hopper only");
    return std::max(arch.num_sms / (static_cast<int>(q_heads) / 64), 1);
}

void run_preallocated_attention(
    const at::Tensor& q,
    const at::Tensor& device_pool,
    const at::Tensor& physical_topk,
    at::Tensor& out,
    at::Tensor& lse,
    at::Tensor& tile_scheduler_metadata,
    at::Tensor& num_splits,
    at::Tensor& lse_accum,
    at::Tensor& o_accum,
    float softmax_scale) {
    using bf16 = cutlass::bfloat16_t;

    const c10::cuda::CUDAGuard guard(q.device());
    const int batch = q.size(0);
    const int q_heads = q.size(2);
    const int topk = physical_topk.size(2);
    const int num_sm_parts = tile_scheduler_metadata.size(0);
    const int total_num_splits = batch + num_sm_parts;

    TORCH_CHECK(
        q.is_cuda() && q.dtype() == at::kBFloat16 &&
            q.sizes() == at::IntArrayRef(
                {batch, kDecodeSq, q_heads, kDecodeQkDim}) &&
            q.stride(3) == 1,
        "q must be CUDA BF16 [batch, 1, {64, 128}, 576] with contiguous D");
    TORCH_CHECK(
        device_pool.is_cuda() && device_pool.device() == q.device() &&
            device_pool.dtype() == at::kByte && device_pool.is_contiguous() &&
            device_pool.dim() == 2 &&
            device_pool.size(0) % kDecodePageSize == 0 &&
            device_pool.size(1) == kPackedKvBytes,
        "device_pool must be contiguous CUDA uint8 [page-aligned rows, 656]");
    TORCH_CHECK(topk > 0 && total_num_splits == lse_accum.size(0),
                "invalid DSA Decode workspace");

    const auto stream = at::cuda::getCurrentCUDAStream().stream();
    SparseAttnDecodeParams params = {
        batch, kDecodeSq, q_heads, 1, kDecodeQkDim, kDecodeValueDim,
        softmax_scale, softmax_scale * LOG_2_E,
        static_cast<int>(device_pool.size(0) / kDecodePageSize),
        kDecodePageSize, topk, ModelType::V32,

        q.data_ptr<bf16>(),
        reinterpret_cast<bf16*>(device_pool.data_ptr<uint8_t>()),
        physical_topk.data_ptr<int>(), nullptr, nullptr,
        lse.data_ptr<float>(), out.data_ptr<bf16>(),

        0, 0, 0, nullptr, nullptr, nullptr,

        int64_stride_to_int(q.stride(0)),
        int64_stride_to_int(q.stride(1)),
        int64_stride_to_int(q.stride(2)),
        kDecodePageSize * kPackedKvBytes, kPackedKvBytes,
        int64_stride_to_int(physical_topk.stride(0)),
        int64_stride_to_int(physical_topk.stride(1)),
        int64_stride_to_int(lse.stride(0)),
        int64_stride_to_int(lse.stride(1)),
        int64_stride_to_int(out.stride(0)),
        int64_stride_to_int(out.stride(1)),
        int64_stride_to_int(out.stride(2)),

        0, 0, 0, 0, stream};

    params.lse_accum = lse_accum.data_ptr<float>();
    params.o_accum = o_accum.data_ptr<float>();
    params.stride_lse_accum_split =
        int64_stride_to_int(lse_accum.stride(0));
    params.stride_lse_accum_s_q =
        int64_stride_to_int(lse_accum.stride(1));
    params.stride_o_accum_split = int64_stride_to_int(o_accum.stride(0));
    params.stride_o_accum_s_q = int64_stride_to_int(o_accum.stride(1));
    params.stride_o_accum_h_q = int64_stride_to_int(o_accum.stride(2));
    params.tile_scheduler_metadata_ptr =
        reinterpret_cast<DecodingSchedMeta*>(
            tile_scheduler_metadata.data_ptr<int>());
    params.num_splits_ptr = num_splits.data_ptr<int>();
    params.num_sm_parts = num_sm_parts;

    DISPATCH_NUM_HEADS(q_heads, NUM_HEADS, [&]() {
        sm90::decode::sparse_fp8::
            run_flash_splitkv_mla_fp8_sparse_kernel<ModelType::V32, NUM_HEADS>(
                params);
    });

    CombineParams combine_params = {
        batch, kDecodeSq, q_heads, kDecodeValueDim,
        params.lse, params.out,
        params.stride_lse_b, params.stride_lse_s_q,
        params.stride_o_b, params.stride_o_s_q, params.stride_o_h_q,
        params.lse_accum, params.o_accum,
        params.stride_lse_accum_split, params.stride_lse_accum_s_q,
        params.stride_o_accum_split, params.stride_o_accum_s_q,
        params.stride_o_accum_h_q,
        params.tile_scheduler_metadata_ptr, params.num_splits_ptr,
        params.num_sm_parts, nullptr, stream};
    smxx::decode::run_flash_mla_combine_kernel<bf16>(combine_params);
}

}  // namespace

std::vector<int64_t> workspace_config(
    const at::Tensor& anchor,
    int64_t q_heads) {
    TORCH_CHECK(anchor.is_cuda() && anchor.dim() == 1 && anchor.numel() > 0,
                "anchor must be a non-empty CUDA Decode vector");
    const c10::cuda::CUDAGuard guard(anchor.device());
    const int num_sm_parts = decode_num_sm_parts(q_heads);
    return {
        num_sm_parts,
        static_cast<int64_t>(DecodingSchedMetaSize / sizeof(int)),
        anchor.numel() + num_sm_parts};
}

void prepare_metadata(
    const at::Tensor& anchor,
    at::Tensor& tile_scheduler_metadata,
    at::Tensor& num_splits,
    int64_t topk,
    int64_t q_heads) {
    TORCH_CHECK(anchor.is_cuda() && anchor.dim() == 1 && anchor.numel() > 0,
                "anchor must be a non-empty CUDA Decode vector");
    TORCH_CHECK(topk > 0, "topk must be positive");
    const c10::cuda::CUDAGuard guard(anchor.device());
    const int num_sm_parts = decode_num_sm_parts(q_heads);
    TORCH_CHECK(
        tile_scheduler_metadata.is_cuda() &&
            tile_scheduler_metadata.device() == anchor.device() &&
            tile_scheduler_metadata.dtype() == at::kInt &&
            tile_scheduler_metadata.is_contiguous() &&
            tile_scheduler_metadata.sizes() == at::IntArrayRef(
                {num_sm_parts, DecodingSchedMetaSize / sizeof(int)}),
        "tile_scheduler_metadata has the wrong DSA Decode shape");
    TORCH_CHECK(
        num_splits.is_cuda() && num_splits.device() == anchor.device() &&
            num_splits.dtype() == at::kInt && num_splits.is_contiguous() &&
            num_splits.numel() == anchor.numel() + 1,
        "num_splits must be contiguous CUDA int32 [batch + 1]");

    GetDecodeSchedMetaParams params = {
        static_cast<int>(anchor.numel()), kDecodeSq,
        kDecodeBlockTopk, kDecodeFixedOverheadBlocks,
        static_cast<int>(topk), 0,
        nullptr, nullptr, nullptr,
        reinterpret_cast<DecodingSchedMeta*>(
            tile_scheduler_metadata.data_ptr<int>()),
        num_splits.data_ptr<int>(), num_sm_parts,
        at::cuda::getCurrentCUDAStream().stream()};
    smxx::decode::run_get_decoding_sched_meta_kernel(params);
}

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
    double softmax_scale) {
    run_cache_fill(
        logical_topk, valid_lengths, host_pool, device_pool, fresh_kv,
        host_locs, num_real_requests, metadata_status, request_indices,
        sequence_lengths, cache_tokens, lru_slots, physical_slots,
        physical_topk, cache_metrics, status, layer_id);
    run_preallocated_attention(
        q, device_pool, physical_topk, out, lse, tile_scheduler_metadata,
        num_splits, lse_accum, o_accum, static_cast<float>(softmax_scale));
}

}  // namespace sm90::dsa_cache::decode

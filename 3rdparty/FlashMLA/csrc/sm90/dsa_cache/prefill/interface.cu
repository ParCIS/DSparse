/* SM90 call-local dual-bank DSA Cache Prefill executor. */
#include "api/dsa_cache.h"
#include "api/common.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime_api.h>

#include "sm90/dsa_cache/prefill/executor.cuh"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <vector>

namespace sm90::dsa_cache::prefill {
namespace {

bool prefill_no_overlap_enabled() {
    static const bool enabled = []() {
        const char* v = std::getenv("DSPARSE_NO_PREFILL_REUSE");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    return enabled;
}

bool prefill_h2d_timing_enabled() {
    static const bool enabled = []() {
        const char* v = std::getenv("DSPARSE_PROFILE_PREFILL_H2D");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    return enabled;
}

unsigned long long* get_prefill_timing_buf(int device) {
    static unsigned long long* bufs[16] = {nullptr};
    if (device < 0 || device >= 16) return nullptr;
    if (bufs[device] == nullptr) {
        C10_CUDA_CHECK(cudaMalloc(&bufs[device], 2 * sizeof(unsigned long long)));
        C10_CUDA_CHECK(cudaMemset(bufs[device], 0, 2 * sizeof(unsigned long long)));
    }
    return bufs[device];
}

void ensure_dual_bank_kernel_ready(
    const void* kernel,
    size_t smem_size,
    const cudaLaunchConfig_t& config,
    int resident_clusters) {
    struct ReadyKernel { int device; const void* kernel; };
    static std::mutex mutex;
    static std::vector<ReadyKernel> ready;
    int device = -1;
    C10_CUDA_CHECK(cudaGetDevice(&device));
    std::lock_guard<std::mutex> lock(mutex);
    const auto found = std::find_if(
        ready.begin(), ready.end(), [&](const ReadyKernel& item) {
            return item.device == device && item.kernel == kernel;
        });
    if (found != ready.end()) return;
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
    int max_active_clusters = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveClusters(
        &max_active_clusters, kernel, &config));
    TORCH_CHECK(
        max_active_clusters >= resident_clusters,
        "dual-bank grid barrier requires all clusters resident: ",
        resident_clusters, " requested, ", max_active_clusters,
        " active");
    ready.push_back({device, kernel});
}

template<typename ShapeQ, typename TMAQ>
struct ExecTmaParams {
    ShapeQ shape_Q;
    TMAQ tma_Q;
    CUtensorMap tensor_map_o;
};

template<int NUM_HEADS>
auto build_exec_tma(
    const bf16* q, int d_qk, int total_q_rows,
    int64_t stride_q_b, int64_t stride_q_s_q, int64_t stride_q_h_q,
    void* out,
    int64_t stride_o_b, int64_t stride_o_s_q, int64_t stride_o_h_q) {
    using KT = sm90::decode::sparse_fp8::KernelTemplate<ModelType::V32, NUM_HEADS>;
    auto shape_Q = make_shape(NUM_HEADS, d_qk, 1, total_q_rows);
    auto tma_Q = cute::make_tma_copy(
        SM90_TMA_LOAD{},
        make_tensor(
            make_gmem_ptr(const_cast<bf16*>(q)),
            make_layout(
                shape_Q,
                make_stride(static_cast<int>(stride_q_h_q), _1{},
                            static_cast<int>(stride_q_s_q),
                            static_cast<int>(stride_q_b)))),
        typename KT::SmemLayoutQ{});
    CUtensorMap tensor_map_o{};
    constexpr int OBUF_SW = KT::OBUF_SW;
    uint64_t size[5] = {
        OBUF_SW, static_cast<uint64_t>(NUM_HEADS), KT::HEAD_DIM_V / OBUF_SW,
        1, static_cast<uint64_t>(total_q_rows)};
    uint64_t stride[4] = {
        static_cast<uint64_t>(stride_o_h_q) * sizeof(bf16),
        OBUF_SW * sizeof(bf16),
        static_cast<uint64_t>(stride_o_s_q) * sizeof(bf16),
        static_cast<uint64_t>(stride_o_b) * sizeof(bf16)};
    uint32_t box_size[5] = {
        OBUF_SW, KT::BLOCK_M, KT::HEAD_DIM_V / OBUF_SW, 1, 1};
    uint32_t elem_stride[5] = {1, 1, 1, 1, 1};
    CUresult result = CUTLASS_CUDA_DRIVER_WRAPPER_CALL(cuTensorMapEncodeTiled)(
        &tensor_map_o,
        CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        5,
        out,
        size,
        stride,
        box_size,
        elem_stride,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        OBUF_SW == 64 ? CU_TENSOR_MAP_SWIZZLE_128B
                      : CU_TENSOR_MAP_SWIZZLE_NONE,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(result == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed");
    return ExecTmaParams<decltype(shape_Q), decltype(tma_Q)>{
        shape_Q, tma_Q, tensor_map_o};
}

}  // namespace

void run_executor(
    const at::Tensor& q,
    at::Tensor& remap,
    at::Tensor& host_pool,
    at::Tensor& banks,
    const at::Tensor& fresh_kv,
    const at::Tensor& host_locs,
    const at::Tensor& request_indices,
    const at::Tensor& execution_round_offsets,
    const at::Tensor& execution_row_ids,
    const at::Tensor& actual_rounds,
    const at::Tensor& kv_prepare_descriptors,
    const at::Tensor& round_kv_prepare_counts,
    at::Tensor& phase_state,
    at::Tensor& out,
    at::Tensor& lse,
    at::Tensor& status,
    double softmax_scale) {
    TORCH_CHECK(q.is_cuda() && q.is_contiguous() && q.dtype() == at::kBFloat16 &&
                q.dim() == 4 && q.size(1) == 1 && q.size(3) == 576,
                "q must be contiguous CUDA bf16 [total_q, 1, heads, 576]");
    const int rows = q.size(0);
    const int q_heads = q.size(2);
    TORCH_CHECK(q_heads == 64 || q_heads == 128,
                "Prefill Executor requires 64 or 128 query heads");
    const int topk = remap.size(2);
    const int max_rounds = execution_round_offsets.numel() - 1;
    const int n = request_indices.numel();
    TORCH_CHECK(rows > 0 && topk == 2048 && max_rounds > 0 && n > 0,
                "Prefill Executor requires non-empty rows, TopK, rounds, and active requests");
    TORCH_CHECK(remap.is_cuda() && remap.is_contiguous() && remap.dtype() == at::kInt &&
                remap.sizes() == at::IntArrayRef({rows, 1, topk}),
                "remap must be CUDA int32 [total_q, 1, topk]");
    TORCH_CHECK(host_pool.device().is_cpu() && host_pool.is_contiguous() &&
                host_pool.dtype() == at::kByte &&
                host_pool.dim() == 2 && host_pool.size(1) == kPackedKvBytes,
                "host_pool must be registered mapped CPU uint8 [rows, 656]");
    TORCH_CHECK(banks.is_cuda() && banks.is_contiguous() && banks.dtype() == at::kByte &&
                banks.dim() == 4 && banks.size(0) == 2 && banks.size(1) == n &&
                banks.size(3) == kPackedKvBytes,
                "banks must be CUDA uint8 [2, active_requests, capacity, 656]");
    const int capacity = banks.size(2);
    TORCH_CHECK(capacity == 16384 || capacity == 32768, "Prefill Executor requires 16384- or 32768-slot banks");
    TORCH_CHECK(fresh_kv.is_cuda() && fresh_kv.is_contiguous() &&
                fresh_kv.dtype() == at::kByte && fresh_kv.dim() == 2 &&
                fresh_kv.size(1) == kPackedKvBytes,
                "fresh_kv must be CUDA uint8 [fresh_rows, 656]");
    TORCH_CHECK(host_locs.is_cuda() && host_locs.is_contiguous() &&
                (host_locs.dtype() == at::kInt || host_locs.dtype() == at::kLong) &&
                host_locs.dim() == 2,
                "host_locs must be CUDA int32 [requests, max_pages] or int64 [requests, max_context]");
    TORCH_CHECK(request_indices.is_cuda() && request_indices.is_contiguous() &&
                request_indices.dtype() == at::kInt &&
                request_indices.sizes() == at::IntArrayRef({n}),
                "request_indices must be contiguous CUDA int32 [active_requests]");
    TORCH_CHECK(execution_round_offsets.numel() == max_rounds + 1 &&
                execution_row_ids.numel() == rows && actual_rounds.numel() == 1,
                "Prefill execution layout has an invalid shape");
    TORCH_CHECK(kv_prepare_descriptors.sizes() == at::IntArrayRef({static_cast<int64_t>(rows) * topk, 4}) &&
                round_kv_prepare_counts.numel() == max_rounds,
                "Prefill KV preparation descriptors have an invalid shape");
    TORCH_CHECK(phase_state.numel() == sizeof(DualBankPhaseState) / sizeof(int),
                "Prefill phase state must be exactly 128 bytes");
    TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.dtype() == at::kBFloat16 &&
                out.sizes() == at::IntArrayRef({rows, 1, q_heads, 512}),
                "out must be contiguous CUDA bf16 [total_q, 1, heads, 512]");
    TORCH_CHECK(lse.is_cuda() && lse.is_contiguous() && lse.dtype() == at::kFloat &&
                lse.sizes() == at::IntArrayRef({rows, 1, q_heads}),
                "lse must be contiguous CUDA float32 [total_q, 1, heads]");
    const at::Tensor* cuda_tensors[] = {
        &remap, &banks, &fresh_kv, &host_locs, &request_indices,
        &execution_round_offsets, &execution_row_ids,
        &actual_rounds, &kv_prepare_descriptors, &round_kv_prepare_counts,
        &phase_state, &out, &lse, &status};
    const auto device = q.device();
    for (const auto* tensor : cuda_tensors) {
        TORCH_CHECK(tensor->is_cuda() && tensor->is_contiguous() &&
                    tensor->device() == device,
                    "Prefill Executor CUDA tensors must be contiguous on one device");
    }
    const at::Tensor* integer_tensors[] = {
        &remap, &request_indices, &execution_round_offsets, &execution_row_ids,
        &actual_rounds, &kv_prepare_descriptors,
        &round_kv_prepare_counts, &phase_state, &status};
    for (const auto* tensor : integer_tensors) {
        TORCH_CHECK(tensor->dtype() == at::kInt,
                    "Prefill Executor metadata must use int32");
    }
    const c10::cuda::CUDAGuard guard(device);
    const auto stream = at::cuda::getCurrentCUDAStream();
    void* host_device_ptr =
        resolve_host_device_pointer_cached(host_pool.data_ptr());
    PrefillExecutorParams params{};
    params.num_requests = n;
    params.capacity = capacity;
    params.actual_rounds = actual_rounds.data_ptr<int>();
    params.host_pool_rows = host_pool.size(0);
    params.host_pool = static_cast<const uint8_t*>(host_device_ptr);
    params.banks = banks.data_ptr<uint8_t>();
    params.fresh_kv = fresh_kv.data_ptr<uint8_t>();
    params.fresh_rows = fresh_kv.size(0);
    if (host_locs.dtype() == at::kInt) {
        params.host_page_table = host_locs.data_ptr<int32_t>();
        params.host_locs_i64 = nullptr;
    } else {
        params.host_page_table = nullptr;
        params.host_locs_i64 = host_locs.data_ptr<int64_t>();
    }
    params.host_locs_stride = host_locs.size(1);
    params.request_indices = request_indices.data_ptr<int>();
    params.execution_round_offsets = execution_round_offsets.data_ptr<int>();
    params.execution_row_ids = execution_row_ids.data_ptr<int>();
    params.kv_prepare_descriptors =
        reinterpret_cast<const PrefillKvPrepareDescriptor*>(
            kv_prepare_descriptors.data_ptr<int>());
    params.round_kv_prepare_counts = round_kv_prepare_counts.data_ptr<int>();
    params.phase = reinterpret_cast<DualBankPhaseState*>(phase_state.data_ptr<int>());
    params.status = status.data_ptr<int>();
    params.no_overlap = prefill_no_overlap_enabled();
    const int dev_idx = device.index();
    const bool profile_h2d = prefill_h2d_timing_enabled() && dev_idx == 0;
    params.timing_out = profile_h2d ? get_prefill_timing_buf(dev_idx) : nullptr;
    params.attention = {
        topk, static_cast<float>(softmax_scale * 1.4426950408889634),
        remap.data_ptr<int>(), reinterpret_cast<bf16*>(out.data_ptr()),
        lse.data_ptr<float>()};

    DISPATCH_NUM_HEADS(q_heads, NUM_HEADS, [&]() {
        auto tma = build_exec_tma<NUM_HEADS>(
            reinterpret_cast<const bf16*>(q.data_ptr()),
            576, rows, q.stride(0), q.stride(1), q.stride(2),
            out.data_ptr(), out.stride(0), out.stride(1), out.stride(2));
        using Geometry = DualBankGeometry<NUM_HEADS>;
        using KT = typename Geometry::KT;
        constexpr size_t smem_size = sizeof(KT::SharedMemoryPlan);
        const void* kernel = reinterpret_cast<const void*>(
            &prefill_executor_kernel<NUM_HEADS, decltype(tma)>);
        cudaLaunchConfig_t config{};
        config.gridDim = dim3(
            Geometry::kClusterSize, 1, Geometry::kResidentClusters);
        config.blockDim = dim3(kDualBankExecThreads, 1, 1);
        config.dynamicSmemBytes = smem_size;
        config.stream = stream.stream();
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeClusterDimension;
        attr[0].val.clusterDim.x = Geometry::kClusterSize;
        attr[0].val.clusterDim.y = 1;
        attr[0].val.clusterDim.z = 1;
        config.attrs = attr;
        config.numAttrs = 1;
        ensure_dual_bank_kernel_ready(
            kernel, smem_size, config, Geometry::kResidentClusters);
        void* kernel_params[] = {&params, &tma};
        C10_CUDA_CHECK(cudaLaunchKernelExC(
            &config, kernel, kernel_params));
    });

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    if (profile_h2d && params.timing_out != nullptr) {
        static int call_cnt = 0;
        if (++call_cnt % 78 == 0) {
            unsigned long long host_vals[2] = {0ull, 0ull};
            C10_CUDA_CHECK(cudaStreamSynchronize(stream.stream()));
            C10_CUDA_CHECK(cudaMemcpy(
                host_vals, params.timing_out, 2 * sizeof(unsigned long long),
                cudaMemcpyDeviceToHost));
            C10_CUDA_CHECK(cudaMemsetAsync(
                params.timing_out, 0, 2 * sizeof(unsigned long long),
                stream.stream()));
            const double tot = static_cast<double>(host_vals[0] + host_vals[1]);
            const double h2d_frac = tot > 0.0 ? static_cast<double>(host_vals[1]) / tot : 0.0;
            std::fprintf(
                stderr,
                "[PREFILL_H2D_SPLIT] pass=%d rows=%d attn_cyc=%llu h2d_cyc=%llu h2d_frac=%.5f\n",
                call_cnt / 78, rows, host_vals[0], host_vals[1], h2d_frac);
            std::fflush(stderr);
        }
    }
}

void run(
    const at::Tensor& q,
    const at::Tensor& logical_topk,
    at::Tensor& host_pool,
    at::Tensor& banks,
    const at::Tensor& fresh_kv,
    const at::Tensor& host_locs,
    const at::Tensor& host_ready_lens,
    const at::Tensor& request_epoch,
    const at::Tensor& cu_seqlens_q,
    const at::Tensor& request_indices,
    const at::Tensor& expected_epochs,
    const at::Tensor& kv_lens,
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
    at::Tensor& out,
    at::Tensor& lse,
    at::Tensor& status,
    int64_t max_seqlen_k,
    int64_t max_rounds,
    int64_t layer_id,
    double softmax_scale,
    bool reuse_plan) {
    if (reuse_plan) {
        TORCH_CHECK(phase_state.is_cuda() && phase_state.is_contiguous() &&
                    phase_state.dtype() == at::kInt &&
                    phase_state.device() == q.device() &&
                    phase_state.numel() == sizeof(DualBankPhaseState) / sizeof(int),
                    "Prefill phase state must be contiguous CUDA int32[32]");
        const c10::cuda::CUDAGuard guard(q.device());
        const auto stream = at::cuda::getCurrentCUDAStream();
        C10_CUDA_CHECK(cudaMemsetAsync(
            phase_state.data_ptr<int>(), 0,
            phase_state.numel() * sizeof(int), stream));
    } else {
        run_planner(
            logical_topk, cu_seqlens_q, request_indices, expected_epochs,
            kv_lens, host_ready_lens, request_epoch, bank_token_to_slot,
            bank_slot_to_token, working_tokens, missing_tokens, lru_scratch,
            chunk_bits, desired_bits, request_round_offsets,
            request_round_counts, actual_rounds, kv_prepare_descriptors,
            round_kv_prepare_counts, execution_round_offsets, execution_row_ids,
            physical_remap, compact_remap_scratch, phase_state, status,
            max_seqlen_k, max_rounds, layer_id);
    }
    run_executor(
        q, physical_remap, host_pool, banks, fresh_kv, host_locs,
        request_indices, execution_round_offsets, execution_row_ids,
        actual_rounds, kv_prepare_descriptors, round_kv_prepare_counts,
        phase_state, out, lse, status, softmax_scale);
}

}  // namespace sm90::dsa_cache::prefill

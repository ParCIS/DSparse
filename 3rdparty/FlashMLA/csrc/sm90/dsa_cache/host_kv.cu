#include "api/dsa_cache.h"
#include "sm90/dsa_cache/common.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

namespace sm90::dsa_cache {
namespace {

__device__ __forceinline__ void set_status(int* status, StatusCode code) {
    atomicCAS(status, kOk, static_cast<int>(code));
}

__global__ void validate_host_transaction_kernel(
    const int* host_ready_lens, const int* request_epoch,
    const int* request_indices, const int* expected_epochs,
    const int* prefix_lens, const int* final_kv_lens,
    int n, int layer, int max_requests, int max_context, int* status) {
    const int active = blockIdx.x * blockDim.x + threadIdx.x;
    if (active >= n) {
        return;
    }
    const int request = request_indices[active];
    if (request < 0 || request >= max_requests) {
        set_status(status, kRequestOutOfRange);
        return;
    }
    const int epoch = request_epoch[request];
    if (epoch <= 0) {
        set_status(status, kRequestInactive);
        return;
    }
    if (epoch != expected_epochs[active]) {
        set_status(status, kEpochMismatch);
        return;
    }
    const int prefix = prefix_lens[active];
    const int final_len = final_kv_lens[active];
    if (prefix < 0 || final_len <= prefix || final_len > max_context) {
        set_status(status, kHostReadyOutOfRange);
        return;
    }
    if (host_ready_lens[static_cast<int64_t>(layer) * max_requests + request] !=
        prefix) {
        set_status(status, kHostReadyMismatch);
    }
}

__global__ void validate_local_fragments_kernel(
    const int* cu_seqlens_q, const int* local_request_indices,
    const int* local_expected_epochs, const int* kv_lens,
    const int* request_epoch, const int* batch_request_indices,
    const int* batch_expected_epochs, const int* prefix_lens,
    const int* final_kv_lens, int n, int batch, int total_q_rows,
    int max_requests, int max_context, int* status) {
    const int active = blockIdx.x * blockDim.x + threadIdx.x;
    if (active >= n) {
        return;
    }
    const int q_begin = cu_seqlens_q[active];
    const int q_end = cu_seqlens_q[active + 1];
    const int request = local_request_indices[active];
    const int kv_len = kv_lens[active];
    if (q_begin < 0 || q_end <= q_begin || q_end > total_q_rows ||
        (active == 0 && q_begin != 0) ||
        (active + 1 == n && q_end != total_q_rows) ||
        request < 0 || request >= max_requests ||
        kv_len < q_end - q_begin || kv_len > max_context) {
        set_status(status, kHostReadyOutOfRange);
        return;
    }
    int batch_index = -1;
    if (active < batch && batch_request_indices[active] == request) {
        batch_index = active;
    } else {
        for (int index = 0; index < batch; ++index) {
            if (batch_request_indices[index] == request) {
                batch_index = index;
                break;
            }
        }
    }
    const int fragment_len = q_end - q_begin;
    if (batch_index < 0 ||
        local_expected_epochs[active] != batch_expected_epochs[batch_index] ||
        kv_len - fragment_len < prefix_lens[batch_index] ||
        kv_len > final_kv_lens[batch_index]) {
        set_status(status, kHostReadyOutOfRange);
        return;
    }
    const int epoch = request_epoch[request];
    if (epoch <= 0) {
        set_status(status, kRequestInactive);
    } else if (epoch != local_expected_epochs[active]) {
        set_status(status, kEpochMismatch);
    }
}

__device__ __forceinline__ int find_active_request(
    const int* cu_seqlens_q, int n, int row) {
    int lo = 0;
    int hi = n;
    while (lo + 1 < hi) {
        const int mid = (lo + hi) / 2;
        if (cu_seqlens_q[mid] <= row) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

__global__ void stage_fresh_rows_kernel(
    const uint8_t* fresh_kv, uint8_t* host_pool,
    const int32_t* host_page_table, const int64_t* host_locs_i64,
    int64_t host_loc_stride,
    const int* cu_seqlens_q, const int* request_indices,
    const int* kv_lens, int n, int64_t host_pool_rows, int* status) {
    // 256 threads = 8 warps per CTA; each warp stages 1 packed 656B row so one
    // __threadfence_system() flushes 8 rows at CTA granularity (8x fewer CTAs
    // and 8x fewer PCIe system fences).
    constexpr int kWarpsPerBlock = 8;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int total_rows = cu_seqlens_q[n];
    const int row = blockIdx.x * kWarpsPerBlock + warp;
    if (status[0] != kOk) {
        return;
    }
    if (row < total_rows) {
        const int active = find_active_request(cu_seqlens_q, n, row);
        const int q_begin = cu_seqlens_q[active];
        const int q_end = cu_seqlens_q[active + 1];
        const int logical_position =
            kv_lens[active] - (q_end - q_begin) + row - q_begin;
        const int request = request_indices[active];
        const int64_t host_row = lookup_host_row(
            host_page_table, host_locs_i64, host_loc_stride,
            request, logical_position);
        if (host_row < 0 || host_row >= host_pool_rows) {
            if (lane == 0) {
                set_status(status, kHostLocationInvalid);
            }
        } else {
            for (int byte = lane * 16; byte < kPackedKvBytes; byte += 32 * 16) {
                *reinterpret_cast<uint4*>(
                    host_pool + static_cast<size_t>(host_row) * kPackedKvBytes +
                    byte) =
                    *reinterpret_cast<const uint4*>(
                        fresh_kv + static_cast<size_t>(row) * kPackedKvBytes +
                        byte);
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
    }
}

__global__ void publish_host_ready_kernel(
    int* host_ready_lens, const int* request_indices,
    const int* final_kv_lens, const int* status,
    int n, int layer, int max_requests) {
    const int active = blockIdx.x * blockDim.x + threadIdx.x;
    if (active >= n || status[0] != kOk) {
        return;
    }
    const int request = request_indices[active];
    host_ready_lens[static_cast<int64_t>(layer) * max_requests + request] =
        final_kv_lens[active];
}

__global__ void stage_decode_step_kernel(
    const uint8_t* fresh_kv, uint8_t* host_pool,
    const int32_t* host_page_table, const int64_t* host_locs_i64,
    int64_t host_loc_stride,
    const int* request_indices, const int* sequence_lengths,
    const int* num_real_requests, const int* metadata_status,
    int batch, int num_layers, int writer_rank, int writer_world_size,
    int64_t host_pool_rows) {
    // 256 threads = 8 warps per CTA; each warp handles one (layer, row) pair
    // owned by this writer rank (layer % writer_world_size == writer_rank).
    constexpr int kWarpsPerBlock = 8;
    if (metadata_status[0] != kOk) {
        return;
    }
    const int real_batch = min(max(num_real_requests[0], 0), batch);
    if (real_batch <= 0) {
        return;
    }
    const int my_layers =
        (num_layers - writer_rank + writer_world_size - 1) / writer_world_size;
    const int total_items = my_layers * real_batch;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int item = blockIdx.x * kWarpsPerBlock + warp;
    if (item < total_items) {
        const int local_layer = item / real_batch;
        const int row = item - local_layer * real_batch;
        const int layer = writer_rank + local_layer * writer_world_size;
        const int request = request_indices[row];
        const int64_t host_row = lookup_host_row(
            host_page_table, host_locs_i64, host_loc_stride,
            request, sequence_lengths[row] - 1);
        for (int byte = lane * 16; byte < kPackedKvBytes; byte += 32 * 16) {
            *reinterpret_cast<uint4*>(
                host_pool +
                (static_cast<size_t>(layer) * host_pool_rows + host_row) *
                    kPackedKvBytes + byte) =
                *reinterpret_cast<const uint4*>(
                    fresh_kv +
                    (static_cast<size_t>(layer) * batch + row) * kPackedKvBytes +
                    byte);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
    }
}

__global__ void publish_decode_step_kernel(
    int* host_ready_lens, const int* request_indices,
    const int* sequence_lengths, const int* num_real_requests,
    const int* metadata_status, int batch, int max_requests) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (metadata_status[0] != kOk ||
        row >= min(max(num_real_requests[0], 0), batch)) return;
    host_ready_lens[static_cast<int64_t>(blockIdx.y) * max_requests +
                    request_indices[row]] = sequence_lengths[row];
}

void check_cuda_i32_vector(
    const at::Tensor& tensor, int64_t size, const char* name,
    const c10::Device& device) {
    TORCH_CHECK(tensor.is_cuda() && tensor.is_contiguous() &&
                tensor.dtype() == at::kInt && tensor.dim() == 1 &&
                tensor.numel() == size && tensor.device() == device,
                name, " must be contiguous CUDA int32 with the expected size");
}

struct HostLocBinding {
    const int32_t* page_table = nullptr;
    const int64_t* token_locs = nullptr;
    int64_t stride = 0;
    int64_t max_context_cap = 0;
};

HostLocBinding bind_host_locs(const at::Tensor& host_locs) {
    TORCH_CHECK(
        host_locs.is_cuda() && host_locs.is_contiguous() &&
            host_locs.dim() == 2 &&
            (host_locs.dtype() == at::kInt || host_locs.dtype() == at::kLong),
        "host_locs must be contiguous CUDA int32 [slots, max_pages] or int64 [slots, max_context]");
    HostLocBinding b{};
    b.stride = host_locs.size(1);
    if (host_locs.dtype() == at::kInt) {
        b.page_table = host_locs.data_ptr<int32_t>();
        b.max_context_cap = b.stride * kHostPageSize;
    } else {
        b.token_locs = host_locs.data_ptr<int64_t>();
        b.max_context_cap = b.stride;
    }
    return b;
}

}  // namespace

void stage_fresh_to_host_batch(
    const at::Tensor& fresh_kv,
    at::Tensor& host_pool,
    const at::Tensor& host_locs,
    const at::Tensor& host_ready_lens,
    const at::Tensor& request_epoch,
    const at::Tensor& request_indices,
    const at::Tensor& expected_epochs,
    const at::Tensor& prefix_lens,
    const at::Tensor& final_kv_lens,
    const at::Tensor& local_cu_seqlens_q,
    const at::Tensor& local_request_indices,
    const at::Tensor& local_expected_epochs,
    const at::Tensor& local_fragment_kv_lens,
    at::Tensor& status,
    int64_t layer_id) {
    TORCH_CHECK(fresh_kv.is_cuda() && fresh_kv.is_contiguous() &&
                fresh_kv.dtype() == at::kByte && fresh_kv.dim() == 2 &&
                fresh_kv.size(1) == kPackedKvBytes,
                "fresh_kv must be CUDA uint8 [local_q, 656]");
    TORCH_CHECK(host_pool.device().is_cpu() && host_pool.is_contiguous() &&
                host_pool.dtype() == at::kByte && host_pool.dim() == 2 &&
                host_pool.size(1) == kPackedKvBytes,
                "host_pool must be registered mapped CPU uint8 [rows, 656]");
    const auto host_binding = bind_host_locs(host_locs);
    TORCH_CHECK(host_ready_lens.is_cuda() && host_ready_lens.is_contiguous() &&
                host_ready_lens.dtype() == at::kInt && host_ready_lens.dim() == 2,
                "host_ready_lens must be CUDA int32 [layers, requests]");
    TORCH_CHECK(request_epoch.is_cuda() && request_epoch.is_contiguous() &&
                request_epoch.dtype() == at::kInt && request_epoch.dim() == 1,
                "request_epoch must be CUDA int32 [requests]");
    TORCH_CHECK(host_locs.size(0) == host_ready_lens.size(1) &&
                host_locs.size(0) == request_epoch.size(0),
                "Host request dimensions must match");
    TORCH_CHECK(layer_id >= 0 && layer_id < host_ready_lens.size(0),
                "layer_id out of range");
    const auto device = fresh_kv.device();
    TORCH_CHECK(host_locs.device() == device &&
                host_ready_lens.device() == device &&
                request_epoch.device() == device,
                "Host-view CUDA tensors must use the FreshKV device");
    TORCH_CHECK(status.is_cuda() && status.is_contiguous() &&
                status.dtype() == at::kInt && status.numel() == 1 &&
                status.device() == device,
                "status must be contiguous CUDA int32 [1]");

    const int64_t batch = request_indices.numel();
    check_cuda_i32_vector(request_indices, batch, "request_indices", device);
    check_cuda_i32_vector(expected_epochs, batch, "expected_epochs", device);
    check_cuda_i32_vector(prefix_lens, batch, "prefix_lens", device);
    check_cuda_i32_vector(final_kv_lens, batch, "final_kv_lens", device);
    TORCH_CHECK(batch > 0, "Host transaction batch must be non-empty");

    const int64_t local_n = local_request_indices.numel();
    check_cuda_i32_vector(
        local_request_indices, local_n, "local_request_indices", device);
    check_cuda_i32_vector(
        local_expected_epochs, local_n, "local_expected_epochs", device);
    check_cuda_i32_vector(
        local_fragment_kv_lens, local_n, "local_fragment_kv_lens", device);
    check_cuda_i32_vector(
        local_cu_seqlens_q, local_n + 1, "local_cu_seqlens_q", device);

    const c10::cuda::CUDAGuard guard(device);
    const auto stream = at::cuda::getCurrentCUDAStream();
    constexpr int kValidationThreads = 256;
    validate_host_transaction_kernel<<<
        (batch + kValidationThreads - 1) / kValidationThreads,
        kValidationThreads, 0, stream>>>(
        host_ready_lens.data_ptr<int>(), request_epoch.data_ptr<int>(),
        request_indices.data_ptr<int>(), expected_epochs.data_ptr<int>(),
        prefix_lens.data_ptr<int>(), final_kv_lens.data_ptr<int>(),
        static_cast<int>(batch), static_cast<int>(layer_id),
        static_cast<int>(host_locs.size(0)),
        static_cast<int>(host_binding.max_context_cap), status.data_ptr<int>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (local_n > 0) {
        validate_local_fragments_kernel<<<
            (local_n + kValidationThreads - 1) / kValidationThreads,
            kValidationThreads, 0, stream>>>(
            local_cu_seqlens_q.data_ptr<int>(),
            local_request_indices.data_ptr<int>(),
            local_expected_epochs.data_ptr<int>(),
            local_fragment_kv_lens.data_ptr<int>(),
            request_epoch.data_ptr<int>(), request_indices.data_ptr<int>(),
            expected_epochs.data_ptr<int>(), prefix_lens.data_ptr<int>(),
            final_kv_lens.data_ptr<int>(), static_cast<int>(local_n),
            static_cast<int>(batch),
            static_cast<int>(fresh_kv.size(0)),
            static_cast<int>(host_locs.size(0)),
            static_cast<int>(host_binding.max_context_cap), status.data_ptr<int>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
        TORCH_CHECK(fresh_kv.size(0) == 0,
                    "empty local metadata requires empty fresh_kv");
    }

    if (fresh_kv.size(0) > 0) {
        void* host_device_ptr =
            resolve_host_device_pointer_cached(host_pool.data_ptr());
        constexpr int kRowsPerBlock = 8;
        const int blocks =
            static_cast<int>((fresh_kv.size(0) + kRowsPerBlock - 1) / kRowsPerBlock);
        stage_fresh_rows_kernel<<<blocks, 256, 0, stream>>>(
            fresh_kv.data_ptr<uint8_t>(),
            static_cast<uint8_t*>(host_device_ptr),
            host_binding.page_table, host_binding.token_locs,
            host_binding.stride,
            local_cu_seqlens_q.data_ptr<int>(),
            local_request_indices.data_ptr<int>(),
            local_fragment_kv_lens.data_ptr<int>(), static_cast<int>(local_n),
            host_pool.size(0), status.data_ptr<int>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

void publish_host_ready_batch(
    at::Tensor& host_ready_lens,
    const at::Tensor& request_indices,
    const at::Tensor& final_kv_lens,
    const at::Tensor& status,
    int64_t layer_id) {
    TORCH_CHECK(host_ready_lens.is_cuda() && host_ready_lens.is_contiguous() &&
                host_ready_lens.dtype() == at::kInt && host_ready_lens.dim() == 2,
                "host_ready_lens must be CUDA int32 [layers, requests]");
    TORCH_CHECK(layer_id >= 0 && layer_id < host_ready_lens.size(0),
                "layer_id out of range");
    const auto device = host_ready_lens.device();
    const int64_t batch = request_indices.numel();
    check_cuda_i32_vector(request_indices, batch, "request_indices", device);
    check_cuda_i32_vector(final_kv_lens, batch, "final_kv_lens", device);
    TORCH_CHECK(status.is_cuda() && status.is_contiguous() &&
                status.dtype() == at::kInt && status.numel() == 1 &&
                status.device() == device,
                "status must be contiguous CUDA int32 [1]");
    TORCH_CHECK(batch > 0, "Host transaction batch must be non-empty");
    const c10::cuda::CUDAGuard guard(device);
    const auto stream = at::cuda::getCurrentCUDAStream();
    constexpr int kThreads = 256;
    publish_host_ready_kernel<<<
        (batch + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        host_ready_lens.data_ptr<int>(), request_indices.data_ptr<int>(),
        final_kv_lens.data_ptr<int>(), status.data_ptr<int>(),
        static_cast<int>(batch), static_cast<int>(layer_id),
        static_cast<int>(host_ready_lens.size(1)));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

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
    int64_t writer_rank,
    int64_t writer_world_size) {
  TORCH_CHECK(fresh_kv.is_cuda() && fresh_kv.is_contiguous() &&
                  fresh_kv.dtype() == at::kByte && fresh_kv.dim() == 3 &&
                  fresh_kv.size(2) == kPackedKvBytes,
              "fresh_kv must be CUDA uint8 [layers, batch, 656]");
  const auto num_layers = fresh_kv.size(0);
  const auto batch = fresh_kv.size(1);
  TORCH_CHECK(host_pool.device().is_cpu() && host_pool.is_contiguous() &&
                  host_pool.dtype() == at::kByte && host_pool.dim() == 3 &&
                  host_pool.size(2) == kPackedKvBytes &&
                  host_pool.size(0) == num_layers,
              "host_pool must be registered mapped CPU uint8 [layers, rows, 656]");
  const auto host_binding = bind_host_locs(host_locs);
  TORCH_CHECK(host_ready_lens.is_cuda() && host_ready_lens.is_contiguous() &&
                  host_ready_lens.dtype() == at::kInt &&
                  host_ready_lens.dim() == 2 &&
                  host_ready_lens.size(0) == num_layers,
              "host_ready_lens must be CUDA int32 [layers, requests]");
  const auto device = fresh_kv.device();
  TORCH_CHECK(num_layers > 0 && batch > 0 &&
                  request_indices.numel() == batch &&
                  sequence_lengths.numel() == batch,
              "Decode finish vectors must match fresh_kv batch");
  TORCH_CHECK(writer_world_size >= 1 && writer_rank >= 0 &&
                  writer_rank < writer_world_size,
              "invalid writer_rank/writer_world_size for finish_decode_step");
  check_cuda_i32_vector(request_indices, batch, "request_indices", device);
  check_cuda_i32_vector(sequence_lengths, batch, "sequence_lengths", device);
  TORCH_CHECK(host_locs.device() == device &&
                  host_ready_lens.device() == device &&
                  host_locs.size(0) == host_ready_lens.size(1),
              "Host-view request dimensions must match");
  check_cuda_i32_vector(num_real_requests, 1, "num_real_requests", device);
  check_cuda_i32_vector(metadata_status, 1, "metadata_status", device);

  const c10::cuda::CUDAGuard guard(device);
  const auto stream = at::cuda::getCurrentCUDAStream();
  constexpr int kThreads = 256;
  if (stage_host && writer_rank < num_layers) {
    void* host_device_ptr =
        resolve_host_device_pointer_cached(host_pool.data_ptr());
    const int64_t my_layers =
        (num_layers - writer_rank + writer_world_size - 1) / writer_world_size;
    constexpr int kWarpsPerBlock = 8;
    const int blocks = static_cast<int>(
        (my_layers * batch + kWarpsPerBlock - 1) / kWarpsPerBlock);
    stage_decode_step_kernel<<<blocks, 256, 0, stream>>>(
        fresh_kv.data_ptr<uint8_t>(), static_cast<uint8_t*>(host_device_ptr),
        host_binding.page_table, host_binding.token_locs,
        host_binding.stride,
        request_indices.data_ptr<int>(), sequence_lengths.data_ptr<int>(),
        num_real_requests.data_ptr<int>(), metadata_status.data_ptr<int>(),
        static_cast<int>(batch), static_cast<int>(num_layers),
        static_cast<int>(writer_rank), static_cast<int>(writer_world_size),
        host_pool.size(1));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  const dim3 publish_grid(
      (batch + kThreads - 1) / kThreads, static_cast<unsigned>(num_layers));
  publish_decode_step_kernel<<<publish_grid, kThreads, 0, stream>>>(
      host_ready_lens.data_ptr<int>(), request_indices.data_ptr<int>(),
      sequence_lengths.data_ptr<int>(), num_real_requests.data_ptr<int>(),
      metadata_status.data_ptr<int>(), batch, host_ready_lens.size(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace sm90::dsa_cache

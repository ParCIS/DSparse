#include "api/dsa_distributed.h"
#include "sm90/dsa_cache/common.cuh"

#include <c10/cuda/CUDAException.h>
#include <cuda_runtime_api.h>

#include <array>
#include <cstdint>
#include <mutex>

namespace sm90::dsa_cache {
namespace {

struct CachedHostPtrEntry {
    int device = -1;
    void* host_ptr = nullptr;
    void* dev_ptr = nullptr;
};

constexpr size_t kHostPtrCacheSize = 16;
std::mutex g_host_ptr_cache_mutex;
std::array<CachedHostPtrEntry, kHostPtrCacheSize> g_host_ptr_cache{};
size_t g_host_ptr_cache_next = 0;

}  // namespace

void* resolve_host_device_pointer_cached(void* host_ptr) {
    int device = -1;
    C10_CUDA_CHECK(cudaGetDevice(&device));
    {
        std::lock_guard<std::mutex> lock(g_host_ptr_cache_mutex);
        for (const auto& entry : g_host_ptr_cache) {
            if (entry.host_ptr == host_ptr && entry.device == device &&
                entry.dev_ptr != nullptr) {
                return entry.dev_ptr;
            }
        }
    }
    void* dev_ptr = nullptr;
    C10_CUDA_CHECK(cudaHostGetDevicePointer(&dev_ptr, host_ptr, 0));
    {
        std::lock_guard<std::mutex> lock(g_host_ptr_cache_mutex);
        for (auto& entry : g_host_ptr_cache) {
            if (entry.host_ptr == host_ptr && entry.device == device) {
                entry.dev_ptr = dev_ptr;
                return dev_ptr;
            }
        }
        g_host_ptr_cache[g_host_ptr_cache_next] = {device, host_ptr, dev_ptr};
        g_host_ptr_cache_next = (g_host_ptr_cache_next + 1) % kHostPtrCacheSize;
    }
    return dev_ptr;
}

void invalidate_host_device_pointer_cache(void* host_ptr) {
    std::lock_guard<std::mutex> lock(g_host_ptr_cache_mutex);
    for (auto& entry : g_host_ptr_cache) {
        if (host_ptr == nullptr || entry.host_ptr == host_ptr) {
            entry = {};
        }
    }
}

}  // namespace sm90::dsa_cache

namespace {

void check_host_tensor(const at::Tensor& tensor) {
    TORCH_CHECK(
        tensor.device().is_cpu() && tensor.is_contiguous(),
        "shared Host KV tensor must be contiguous CPU memory");
    TORCH_CHECK(tensor.numel() > 0, "shared Host KV tensor must be non-empty");
}

}  // namespace

void dsa_dist_register_host_memory(const at::Tensor& tensor) {
    check_host_tensor(tensor);
    sm90::dsa_cache::invalidate_host_device_pointer_cache(nullptr);
    C10_CUDA_CHECK(cudaHostRegister(
        tensor.data_ptr(), tensor.nbytes(),
        cudaHostRegisterPortable | cudaHostRegisterMapped));
}

void dsa_dist_unregister_host_memory(const at::Tensor& tensor) {
    check_host_tensor(tensor);
    sm90::dsa_cache::invalidate_host_device_pointer_cache(nullptr);
    C10_CUDA_CHECK(cudaHostUnregister(tensor.data_ptr()));
}

int64_t dsa_dist_host_device_pointer(const at::Tensor& tensor) {
    check_host_tensor(tensor);
    void* pointer = sm90::dsa_cache::resolve_host_device_pointer_cached(
        tensor.data_ptr());
    return static_cast<int64_t>(reinterpret_cast<uintptr_t>(pointer));
}

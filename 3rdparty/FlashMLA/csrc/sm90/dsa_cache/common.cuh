#pragma once

#include <cstdint>

namespace sm90::dsa_cache {

inline constexpr int kThreads = 256;
inline constexpr int kWideThreads = 1024;
inline constexpr int kPackedKvBytes = 656;
inline constexpr int kHostPageSize = 64;
inline constexpr int kMaxContext = 1 << 20;
inline constexpr int kMaxPlannerDynamicSmem = kMaxContext / 8;

// Cached cudaHostGetDevicePointer lookup (invalidated on unregister).
void* resolve_host_device_pointer_cached(void* host_ptr);
void invalidate_host_device_pointer_cache(void* host_ptr);

#ifdef __CUDACC__
__device__ __forceinline__ int64_t lookup_host_row(
    const int32_t* __restrict__ host_page_table,
    const int64_t* __restrict__ host_locs_i64,
    int64_t stride,
    int request,
    int logical_position) {
    if (host_page_table != nullptr) {
        const int32_t page_id = host_page_table[
            static_cast<int64_t>(request) * stride + (logical_position >> 6)];
        return page_id < 0
            ? static_cast<int64_t>(-1)
            : (static_cast<int64_t>(page_id) << 6) | (logical_position & 63);
    }
    return host_locs_i64[
        static_cast<int64_t>(request) * stride + logical_position];
}
#endif

enum StatusCode : int {
    kOk = 0,
    kRequestOutOfRange = 1,
    kDuplicateRequest = 2,
    kRequestAlreadyActive = 3,
    kRequestInactive = 4,
    kEpochMismatch = 5,
    kEpochOverflow = 6,
    kHostReadyOutOfRange = 7,
    kTokenOutOfRange = 8,
    kDuplicateToken = 9,
    kPhysicalSlotInvalid = 10,
    kDuplicatePhysicalSlot = 11,
    kPhysicalHashFull = 12,
    kTokenNotReady = 13,
    kFinalPlacementFailed = 14,
    kInvalidRecency = 15,
    kRemapFailed = 16,
    kHostLocationInvalid = 17,
    kHostReadyMismatch = 18,
};

}  // namespace sm90::dsa_cache

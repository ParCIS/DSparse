/*
 * DSA Cache Prefill: compact hot execution descriptors.
 *
 * These tensors are produced by the DSA planner and consumed directly on the
 * GPU.  Reference-only diagnostics deliberately stay out of this ABI.
 */
#pragma once

#include <cstdint>

namespace sm90::dsa_cache::prefill {

// Planner output consumed by the call-local dual-bank Executor.
struct alignas(16) PrefillKvPrepareDescriptor {
    uint32_t kind;       // 0=None, 1=Host, 2=other bank, 3=Fresh
    uint32_t active;
    uint32_t source;
    uint32_t dst_slot;
};

static_assert(sizeof(PrefillKvPrepareDescriptor) == 16);

}  // namespace sm90::dsa_cache::prefill

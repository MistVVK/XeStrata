// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/core/hip_arena.hpp - Radeon (HIP) coarse-grained host memory for the RAM expert arena.
//
// On AMD GPUs running through SYCL's HIP backend, sycl::malloc_host allocates fine-grained (coherent) host memory
// that the GPU does not cache across PCIe reads.  For read-mostly expert arenas (FileExpertSource's resident complement
// and PinnedArena's host USM blocks), coarse-grained host memory can be cached by the GPU and refreshed at dispatch
// boundaries.  This module probes candidate HIP host allocation modes (coherent control, hipHostMallocNonCoherent,
// hipHostMallocUncached, and page-aligned hipHostRegister with hipExtHostRegisterCoarseGrained) using both stream and
// SYCL command-graph stale-read tests alongside GPU/DMA/CPU read bandwidth measurements, and selects the fastest safe
// mode automatically (controlled by XESTRATA_HIP_ARENA).
//
// Non-HIP backends never resolve HIP symbols or run probes; active() returns false immediately.
#pragma once

#include <cstddef>

namespace strata::core::hip_arena {

enum Mode : int {
    kCoherent = 0,     ///< Standard sycl::malloc_host (fine-grained / coherent control)
    kNonCoherent = 1,  ///< hipHostMalloc(Portable | NonCoherent): coarse-grained host pinned memory
    kUncached = 2,     ///< hipHostMalloc(Portable | Uncached): GPU-uncached host pinned memory
    kRegister = 3,     ///< Page-aligned host memory + hipHostRegister(Mapped | Portable | CoarseGrained)
};

/// True when the current engine device runs on the HIP backend and HIP host memory symbols are available.
bool active();

/// Selects the allocation mode for a RAM expert arena of `bytes` on the current HIP device.
/// Controlled by XESTRATA_HIP_ARENA=auto|coherent|noncoherent|uncached|register (0/off=coherent, 1/on=auto).
/// Probes once per device and caches the decision; falls back to kCoherent whenever anything is in doubt.
int choose(size_t bytes);

/// Allocates `bytes` of host-pinned, GPU-readable memory using `mode` on the current HIP device.
/// Any coarse-grained refusal falls back to kCoherent (sycl::malloc_host).
/// On success sets `*p` (non-null) and optionally `*taken` to the actual Mode used, and returns true.
bool alloc(void** p, size_t bytes, int mode, int* taken = nullptr);

/// Releases a block allocated by alloc() (either a HIP coarse-grained block or a fallback host USM block).
/// Synchronizes the owning device before releasing a HIP-managed block.
void free_arena(void* p);

/// If `p` is the exact base pointer of a block owned by hip_arena, synchronizes its owning device, frees it,
/// and returns true.  Otherwise returns false without touching `p`.
bool free_if_owned(const void* p);

/// True if `p` is the exact base pointer of a block currently owned by hip_arena.
bool is_owned(const void* p);

/// True if `p` points anywhere inside a block currently owned by hip_arena (whose host and device pointers are equal).
/// When `owner_device` is non-null, writes the owning engine device ordinal.
bool contains(const void* p, int* owner_device = nullptr);

/// True when memory registered via gpu::host_register on the current HIP device has an identity device pointer
/// (hipHostGetDevicePointer(p) == p), so GPU kernels can read registered host memory at its host address.
/// Probed once per device and cached.
bool registered_identity_alias();

const char* mode_name(int mode);

}  // namespace strata::core::hip_arena

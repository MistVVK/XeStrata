// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// include/strata/kernels/cpu/pinned_copy.hpp - runtime-dispatched non-temporal copy into pinned host staging buffers.
#pragma once

#include <cstddef>

namespace strata::kernels::cpu {

/// Copies `bytes` from `src` into `dst` (expected to be a pinned host staging buffer that a GPU DMA will read
/// rather than the CPU).  When `use_nt` is true and `bytes >= 4096`, dispatches at run time to AVX-512
/// (`_mm512_stream_si512`) or AVX2 (`_mm256_stream_si256`) non-temporal stores followed by `_mm_sfence()` to avoid
/// polluting L2/L3 caches, falling back to `std::memcpy` on smaller transfers, overlapping spans, or CPUs without
/// those extensions.
void copy_to_pinned(void* dst, const void* src, size_t bytes, bool use_nt = true) noexcept;

}  // namespace strata::kernels::cpu

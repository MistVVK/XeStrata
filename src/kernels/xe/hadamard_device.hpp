// SPDX-FileCopyrightText: 2026 ruc1j
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/kernels/xe/hadamard_device.hpp - the in-place butterfly of one block-Hadamard transform, shared by the rotated
// paths: the APR experts' hadamard_rows (iq_kernels.cpp), KV rotation (kv_q4.cpp), and the .yskn products' rotation
// (yskn.cpp).  Uses the same natural (Sylvester) order and pairs as the CPU's hadamard_rotate (cpu/hadamard.hpp), so
// the rotated values are the same floats on every path.
//
// Two forms:
// - hadamard_sub_group_block<BLOCK, SG>: register-resident sub-group WHT using sycl::permute_group_by_xor (0 B local
//   memory, 0 work-group barriers), adapting automatically to SG16 / SG32 / SG64 from device sub_group_sizes.
// - hadamard_block: local-memory fallback for arbitrary power-of-two block sizes or devices without matching SG widths.
#pragma once

#include "device_caps.hpp"
#include "xe_shuffle.hpp"

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>

namespace strata::kernels::xe {

/// Whether sub-group width `SG` is compiled for the current device target (others compile an empty body and are never
/// launched because `hadamard_sub_group_width` only returns widths reported by the device's `sub_group_sizes`).
template<int SG>
inline constexpr bool hadamard_sg_enabled() {
#if defined(__SYCL_DEVICE_ONLY__)
#if defined(__AMDGCN__)
#if defined(__AMDGCN_WAVEFRONT_SIZE__) && (__AMDGCN_WAVEFRONT_SIZE__ == 64)
    return SG == 64;
#else
    return SG == 32;
#endif
#elif defined(__NVPTX__)
    return SG == 32;
#else
    return SG == 16 || SG == 32;
#endif
#else
    return SG == 16 || SG == 32 || SG == 64;
#endif
}

/// Required sub-group size attribute value valid on the current compile target.
template<int SG>
inline constexpr int kHadamardReqSg =
#if defined(__SYCL_DEVICE_ONLY__) && defined(__AMDGCN__) && defined(__AMDGCN_WAVEFRONT_SIZE__) && \
    (__AMDGCN_WAVEFRONT_SIZE__ == 64)
    64;
#else
    hadamard_sg_enabled<SG>() ? SG : 32;
#endif

/// Best sub-group width among {16, 32, 64} reported by `d` keeping at most 32 floats/lane (`BLOCK / SG <= 32`) to
/// avoid register spills; returns 0 if none qualifies (caller falls back to local-memory `hadamard_block`).
inline int hadamard_sub_group_width(const sycl::device& d, int block) {
    if (has_sub_group(d, 16) && block <= 512) return 16;
    if (has_sub_group(d, 32) && block <= 1024) return 32;
    if (has_sub_group(d, 64) && block <= 2048) return 64;
    return 0;
}

/// Register-local butterfly stages (bits log2(SG) .. log2(BLOCK) - 1).
/// Constant loop bounds with full unrolling keep `v` in registers rather than spilling to private memory.
template<int NV>
inline void hadamard_regs(float (&v)[NV]) {
    if constexpr (NV > 1) {
#pragma unroll
        for (int h = 1; h < NV; h <<= 1) {
#pragma unroll
            for (int j = 0; j < NV; ++j) {
                if ((j & h) == 0) {
                    const float a = v[j];
                    const float c = v[j + h];
                    v[j] = a + c;
                    v[j + h] = a - c;
                }
            }
        }
    }
}

/// Sub-group XOR butterfly stages across `SPAN` lanes (`SPAN <= SG`, power of two).
/// Uses ternary select instead of sign-bit manipulation to minimize register pressure.
template<int SPAN, int NV>
inline void hadamard_lanes(const sycl::sub_group& sg, int lane, float (&v)[NV]) {
#pragma unroll
    for (int h = 1; h < SPAN; h <<= 1) {
        const bool hi = (lane & h) != 0;
#pragma unroll
        for (int j = 0; j < NV; ++j) {
            const float self = v[j];
            const float other = strata_shfl_xor(sg, self, (size_t) h);
            v[j] = hi ? (other - self) : (self + other);
        }
    }
}

/// Register-resident Sylvester Walsh-Hadamard transform of size `BLOCK` in a sub-group of width `SG`.
/// Runs stages in exact `len = 1, 2, ..., BLOCK / 2` order (bitwise equal to `hadamard_block` and CPU `hadamard_rotate`).
/// - When `BLOCK >= SG`: lane holds elements `j * SG + lane` for `j = 0 .. BLOCK / SG - 1` (coalesced).
/// - When `BLOCK < SG`:  sub-group transforms `SG / BLOCK` independent blocks; lane holds `lane % BLOCK` of block
///   `lane / BLOCK` in `v[0]`.
template<int BLOCK, int SG>
inline void hadamard_sub_group_block(const sycl::sub_group& sg, int lane,
                                     float (&v)[(BLOCK >= SG) ? (BLOCK / SG) : 1]) {
    static_assert(BLOCK >= 2 && (BLOCK & (BLOCK - 1)) == 0, "BLOCK must be a power of two");
    static_assert(SG >= 2 && (SG & (SG - 1)) == 0, "SG must be a power of two");
    if constexpr (BLOCK >= SG) {
        constexpr int NV = BLOCK / SG;
        hadamard_lanes<SG, NV>(sg, lane, v);
        hadamard_regs<NV>(v);
    } else {
        hadamard_lanes<BLOCK, 1>(sg, lane, v);
    }
}

/// Register-resident Sylvester Walsh-Hadamard transform of size `BLOCK` in a sub-group of width `SG` with
/// 4 contiguous elements per lane per outer chunk: `v[g * 4 + c]` holds element `(g * SG + lane) * 4 + c`
/// for `g = 0 .. (BLOCK / (4 * SG)) - 1`, `c = 0..3`. Enables 64-bit coalesced BF16/FP16 loads and 32-bit
/// coalesced int8x4 stores while executing stages in exact `len = 1, 2, ..., BLOCK / 2` order (bitwise equal
/// to `hadamard_sub_group_block`). Requires `BLOCK >= 4 * SG`.
template<int BLOCK, int SG>
inline void hadamard_sub_group_block_vec4(const sycl::sub_group& sg, int lane, float (&v)[BLOCK / SG]) {
    static_assert(BLOCK >= 4 * SG && (BLOCK & (BLOCK - 1)) == 0 && (SG & (SG - 1)) == 0,
                  "hadamard_sub_group_block_vec4 requires power-of-two BLOCK >= 4 * SG");
    constexpr int NV = BLOCK / SG;
    constexpr int NG = NV / 4;
    // Stages 1, 2 within each contiguous 4-element group
#pragma unroll
    for (int g = 0; g < NG; ++g) {
        const float x0 = v[g * 4 + 0], x1 = v[g * 4 + 1], x2 = v[g * 4 + 2], x3 = v[g * 4 + 3];
        const float a0 = x0 + x1, a1 = x0 - x1, a2 = x2 + x3, a3 = x2 - x3;
        v[g * 4 + 0] = a0 + a2;
        v[g * 4 + 1] = a1 + a3;
        v[g * 4 + 2] = a0 - a2;
        v[g * 4 + 3] = a1 - a3;
    }
    // Stages 4 .. 4*(SG/2) across lanes
    hadamard_lanes<SG, NV>(sg, lane, v);
    // Outer stages across NG contiguous 4-element groups
    if constexpr (NG > 1) {
#pragma unroll
        for (int h = 1; h < NG; h <<= 1) {
#pragma unroll
            for (int g = 0; g < NG; ++g) {
                if ((g & h) == 0) {
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const float a = v[g * 4 + c];
                        const float b = v[(g + h) * 4 + c];
                        v[g * 4 + c] = a + b;
                        v[(g + h) * 4 + c] = a - b;
                    }
                }
            }
        }
    }
}

/// `buf[0..block)` transformed in place: `n` work-items of the group `g`, work-item `lid`.  The caller loads buf
/// before (the first stage's barrier covers the load) and reads it after a barrier following this.  No scale here:
/// the caller multiplies by 1 / sqrt(block), the float the CPU's hadamard_rotate computes (hadamard_rows does too).
template<class Group>
inline void hadamard_block(float* buf, int block, int lid, int n, Group g) {
    for (int len = 1; len < block; len <<= 1) {
        sycl::group_barrier(g);
        for (int p = lid; p < block / 2; p += n) {
            const int i = (p / len) * 2 * len + p % len;
            const float a = buf[i], c = buf[i + len];
            buf[i] = a + c;
            buf[i + len] = a - c;
        }
    }
}

}  // namespace strata::kernels::xe

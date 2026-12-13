// SPDX-FileCopyrightText: 2026 ruc1j
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/kernels/xe_shuffle.hpp - a sub-group's xor exchange (sycl::permute_group_by_xor) on AMD's cross-lane
// paths.
//
// intel/llvm's HIP backend lowers permute_group_by_xor to ds_bpermute_b32, a trip through the LDS crossbar of tens of
// cycles, and the kernels' reductions are chains of five of them.  RDNA does the same exchanges in the vector ALU:
// xor 1 and 2 are DPP quad permutes, xor 4 and 8 DPP row_xmask (gfx10 and later), xor 16 v_permlanex16_b32 with the
// identity selects.  Every lane reads the same lane's value as before, so every sum is bitwise the same.  Other
// offsets, other value sizes and other targets keep permute_group_by_xor.  Here under include/ so the headers there
// (q8_act.hpp, qk_norm_rope.hpp) reach it; src/kernels/xe/xe_shuffle.hpp includes this file.
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>
#include <type_traits>

template <class T, class Mask>
inline T strata_shfl_xor(const sycl::sub_group& sg, T v, Mask mask) {
    const auto o = static_cast<sycl::sub_group::linear_id_type>(mask);
#if defined(__SYCL_DEVICE_ONLY__) && defined(__AMDGCN__) && (defined(__GFX10__) || defined(__GFX11__) || defined(__GFX12__))
    if constexpr (sizeof(T) == 4 && std::is_trivially_copyable_v<T>) {
        const int x = sycl::bit_cast<int>(v);
        int r;
        switch (o) {
            case 1u: r = __builtin_amdgcn_mov_dpp(x, 0xB1, 0xF, 0xF, false); break;    // quad_perm [1,0,3,2]
            case 2u: r = __builtin_amdgcn_mov_dpp(x, 0x4E, 0xF, 0xF, false); break;    // quad_perm [2,3,0,1]
            case 4u: r = __builtin_amdgcn_mov_dpp(x, 0x164, 0xF, 0xF, false); break;   // row_xmask:4
            case 8u: r = __builtin_amdgcn_mov_dpp(x, 0x168, 0xF, 0xF, false); break;   // row_xmask:8
            case 16u: r = __builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xFEDCBA98u, false, false); break;
            default: return sycl::permute_group_by_xor(sg, v, o);
        }
        return sycl::bit_cast<T>(r);
    }
#endif
    return sycl::permute_group_by_xor(sg, v, o);
}

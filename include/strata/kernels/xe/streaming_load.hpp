// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/kernels/xe/streaming_load.hpp - 3-vendor abstract streaming (non-temporal / cache-streaming) load
// helper for single-use weight reads in decode kernels so weight streams do not evict activations or KV cache from L1.
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>
#include <type_traits>

namespace strata::kernels::xe {

// Streaming load from a global memory address `p`.
// - NVIDIA (__NVPTX__): ld.global.cs (cache-streaming, evict-first in L1/L2)
// - AMD (__AMDGCN__): __builtin_nontemporal_load (GLC/SLC non-temporal hint)
// - Intel / Host: normal load fallback
template <typename T>
inline T streaming_load(const T* p) {
    if constexpr (std::is_same_v<T, sycl::half>) {
        return sycl::bit_cast<sycl::half>(streaming_load<uint16_t>(reinterpret_cast<const uint16_t*>(p)));
    } else if constexpr (std::is_same_v<T, sycl::half2>) {
        return sycl::bit_cast<sycl::half2>(streaming_load<uint32_t>(reinterpret_cast<const uint32_t*>(p)));
    } else {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
        if constexpr (sizeof(T) == 1) {
            uint16_t r;
            asm("ld.global.cs.u8 %0, [%1];" : "=h"(r) : "l"(p));
            return static_cast<T>(r);
        } else if constexpr (sizeof(T) == 2) {
            uint16_t r;
            asm("ld.global.cs.u16 %0, [%1];" : "=h"(r) : "l"(p));
            return sycl::bit_cast<T>(r);
        } else if constexpr (sizeof(T) == 4) {
            if constexpr (std::is_same_v<T, float>) {
                float r;
                asm("ld.global.cs.f32 %0, [%1];" : "=f"(r) : "l"(p));
                return r;
            } else {
                uint32_t r;
                asm("ld.global.cs.u32 %0, [%1];" : "=r"(r) : "l"(p));
                return sycl::bit_cast<T>(r);
            }
        } else if constexpr (sizeof(T) == 8) {
            if constexpr (std::is_same_v<T, double>) {
                double r;
                asm("ld.global.cs.f64 %0, [%1];" : "=d"(r) : "l"(p));
                return r;
            } else {
                uint64_t r;
                asm("ld.global.cs.u64 %0, [%1];" : "=l"(r) : "l"(p));
                return sycl::bit_cast<T>(r);
            }
        } else {
            return *p;
        }
#elif defined(__SYCL_DEVICE_ONLY__) && defined(__AMDGCN__)
        static_assert(std::is_arithmetic_v<T>, "streaming_load on AMDGCN requires an arithmetic type");
        return __builtin_nontemporal_load(p);
#else
        return *p;
#endif
    }
}

template <bool Stream, typename T>
inline T load_weight(const T* p) {
    if constexpr (Stream) return streaming_load<T>(p);
    else return *p;
}

}  // namespace strata::kernels::xe

// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/kernels/cpu/pinned_copy.cpp - runtime-dispatched non-temporal stores into pinned host staging memory.
//
// Compiled on baseline x86-64; the AVX2 and AVX-512 streaming loops live in internal-linkage target-attribute
// functions reached only behind cpu_avx512_ok() / cpu_avx2_ok(), matching check_isa_guard.py's rule.
#include "strata/kernels/cpu/pinned_copy.hpp"

#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/platform/env.hpp"

#include <cstdint>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace strata::kernels::cpu {
namespace {

#if defined(__x86_64__) || defined(_M_X64)

__attribute__((target("avx512f")))
void copy_nt_avx512(uint8_t* dst, const uint8_t* src, size_t bytes) noexcept {
    const uintptr_t unaligned = reinterpret_cast<uintptr_t>(dst) & 63u;
    if (unaligned != 0) {
        const size_t head = 64u - (size_t) unaligned;
        std::memcpy(dst, src, head);
        dst += head;
        src += head;
        bytes -= head;
    }
    while (bytes >= 256) {
        const __m512i v0 = _mm512_loadu_si512(reinterpret_cast<const void*>(src));
        const __m512i v1 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + 64));
        const __m512i v2 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + 128));
        const __m512i v3 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + 192));
        _mm512_stream_si512(reinterpret_cast<__m512i*>(dst), v0);
        _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + 64), v1);
        _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + 128), v2);
        _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + 192), v3);
        dst += 256;
        src += 256;
        bytes -= 256;
    }
    while (bytes >= 64) {
        _mm512_stream_si512(reinterpret_cast<__m512i*>(dst),
                            _mm512_loadu_si512(reinterpret_cast<const void*>(src)));
        dst += 64;
        src += 64;
        bytes -= 64;
    }
    _mm_sfence();
    if (bytes != 0) std::memcpy(dst, src, bytes);
}

__attribute__((target("avx2")))
void copy_nt_avx2(uint8_t* dst, const uint8_t* src, size_t bytes) noexcept {
    const uintptr_t unaligned = reinterpret_cast<uintptr_t>(dst) & 31u;
    if (unaligned != 0) {
        const size_t head = 32u - (size_t) unaligned;
        std::memcpy(dst, src, head);
        dst += head;
        src += head;
        bytes -= head;
    }
    while (bytes >= 128) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 32));
        const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 64));
        const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 96));
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst), v0);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + 32), v1);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + 64), v2);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + 96), v3);
        dst += 128;
        src += 128;
        bytes -= 128;
    }
    while (bytes >= 32) {
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst),
                            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src)));
        dst += 32;
        src += 32;
        bytes -= 32;
    }
    _mm_sfence();
    if (bytes != 0) std::memcpy(dst, src, bytes);
}

#endif  // x86_64

bool nt_copy_allowed() noexcept {
    static const bool ok = [] {
        const char* v = strata::env_get("NT_COPY");
        return !(v != nullptr && v[0] == '0' && v[1] == '\0');
    }();
    return ok;
}

}  // namespace

void copy_to_pinned(void* dst, const void* src, size_t bytes, bool use_nt) noexcept {
    if (bytes == 0 || dst == src) return;
#if defined(__x86_64__) || defined(_M_X64)
    if (use_nt && bytes >= 4096 && nt_copy_allowed()) {
        const uintptr_t da = reinterpret_cast<uintptr_t>(dst);
        const uintptr_t sa = reinterpret_cast<uintptr_t>(src);
        const bool disjoint = (da + bytes <= sa) || (sa + bytes <= da);
        if (disjoint) {
            auto* d = static_cast<uint8_t*>(dst);
            const auto* s = static_cast<const uint8_t*>(src);
            if (cpu_avx512_ok()) {
                copy_nt_avx512(d, s, bytes);
                return;
            }
            if (cpu_avx2_ok()) {
                copy_nt_avx2(d, s, bytes);
                return;
            }
        }
    }
#else
    (void) use_nt;
#endif
    std::memcpy(dst, src, bytes);
}

}  // namespace strata::kernels::cpu

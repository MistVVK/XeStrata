// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/image/comfy_quant_kernels.cpp - see include/strata/image/comfy_quant_kernels.hpp.
#include "strata/image/comfy_quant_kernels.hpp"

#include "strata/core/runtime.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/rows_cols.hpp"

#include <sycl/sycl.hpp>

#include <stdexcept>
#include <string>

namespace strata::image {

namespace comfy_quant_detail {

using strata::kernels::f16_from_f32;

sycl::queue& queue_for(void* stream) { return core::Runtime::get().stream(stream); }

void finish(void* stream, const sycl::event& e, const char* what) {
    if (stream == nullptr) core::Runtime::get().wait(e, what);
}

// FP8 e4m3 byte as float: 4 exponent bits (bias 7), 3 mantissa bits, subnormal m/8 * 2^-6.
float e4m3(uint8_t b) {
    const uint32_t s = (b >> 7) & 1u, e = (b >> 3) & 0xFu, m = b & 7u;
    const float v = e == 0u ? static_cast<float>(m) * 0.001953125f
                            : sycl::bit_cast<float>(((e + 120u) << 23) | (m << 20));
    return s != 0u ? -v : v;
}

}  // namespace comfy_quant_detail

void comfy_w4a8_dequant16(const int8_t* codes, const uint8_t* s_rel, const float* s_channel, const float* codebook,
                          int64_t r0, int64_t r1, int64_t N, int64_t K, int64_t group, uint16_t* out16, void* stream) {
    if (r1 <= r0) return;
    (void) N;
    const int64_t rows = r1 - r0;
    if (group <= 0 || K % group != 0 || group % 2 != 0)
        throw std::runtime_error("comfy_w4a8_dequant16: " + std::to_string(K) + " columns in groups of " +
                                 std::to_string(group));
    const int64_t groups = K / group;
    const auto e = kernels::for_rows_cols(comfy_quant_detail::queue_for(stream), rows, groups, [=](int64_t r,
                                                                                                    int64_t g) {
        const float sg = comfy_quant_detail::e4m3(s_rel[r * groups + g]);
        const float sc = s_channel[r];
        const uint8_t* const src = reinterpret_cast<const uint8_t*>(codes) + r * (K / 2) + g * (group / 2);
        uint16_t* const dst = out16 + r * K + g * group;
        for (int64_t c = 0; c < group / 2; ++c) {
            const uint8_t byte = src[c];
            dst[2 * c] = comfy_quant_detail::f16_from_f32(codebook[byte & 0xFu] * sg * sc);
            dst[2 * c + 1] = comfy_quant_detail::f16_from_f32(codebook[byte >> 4] * sg * sc);
        }
    });
    comfy_quant_detail::finish(stream, e, "comfy_w4a8_dequant16");
}

void comfy_w4a8_dequant_i8(const int8_t* codes, const uint8_t* s_rel, const float* codebook, int64_t r0, int64_t r1,
                           int64_t N, int64_t K, int64_t group, int8_t* out8, void* stream) {
    if (r1 <= r0) return;
    (void) N;
    const int64_t rows = r1 - r0;
    if (group <= 0 || K % group != 0 || group % 2 != 0)
        throw std::runtime_error("comfy_w4a8_dequant_i8: " + std::to_string(K) + " columns in groups of " +
                                 std::to_string(group));
    const int64_t groups = K / group;
    const auto e = kernels::for_rows_cols(comfy_quant_detail::queue_for(stream), rows, groups, [=](int64_t r,
                                                                                                    int64_t g) {
        const float sg = comfy_quant_detail::e4m3(s_rel[r * groups + g]);
        const uint8_t* const src = reinterpret_cast<const uint8_t*>(codes) + r * (K / 2) + g * (group / 2);
        int8_t* const dst = out8 + r * K + g * group;
        for (int64_t c = 0; c < group / 2; ++c) {
            const uint8_t byte = src[c];
            const uint32_t lo = byte & 0xFu;
            const uint32_t hi = byte >> 4;
            const float v0 = (codebook != nullptr ? codebook[lo] : static_cast<float>(lo) - 8.0f) * sg;
            const float v1 = (codebook != nullptr ? codebook[hi] : static_cast<float>(hi) - 8.0f) * sg;
            dst[2 * c] = static_cast<int8_t>(sycl::clamp(sycl::rint(v0), -127.0f, 127.0f));
            dst[2 * c + 1] = static_cast<int8_t>(sycl::clamp(sycl::rint(v1), -127.0f, 127.0f));
        }
    });
    comfy_quant_detail::finish(stream, e, "comfy_w4a8_dequant_i8");
}

void comfy_int8_dequant16(const int8_t* w, const float* row_scale, int64_t r0, int64_t r1, int64_t N, int64_t K,
                          uint16_t* out16, void* stream) {
    if (r1 <= r0) return;
    (void) N;
    const int64_t rows = r1 - r0;
    const auto e = kernels::for_rows_cols(comfy_quant_detail::queue_for(stream), rows, K, [=](int64_t r, int64_t c) {
        out16[r * K + c] = comfy_quant_detail::f16_from_f32(static_cast<float>(w[r * K + c]) * row_scale[r]);
    });
    comfy_quant_detail::finish(stream, e, "comfy_int8_dequant16");
}

}  // namespace strata::image

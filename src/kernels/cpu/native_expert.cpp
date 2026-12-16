// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-FileCopyrightText: 2026 hiruhiru2005
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/kernels/cpu/native_expert.cpp - self-contained CPU native (GGUF-form) expert & row kernels (no ggml-cpu link).
// Uses XeStrata's own AVX-512 / AVX2 / scalar kernels and block layouts from third_party/main/ggml/ggml-common.h.
// Legacy formats (Q4_1, Q8_1, TQ1_0, TQ2_0, etc.) are intentionally unsupported.
#include "strata/artifact/dequant.hpp"
#include "strata/kernels/cpu/canon_expert.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/cpu/iq_avx512.hpp"
#include "strata/kernels/cpu/iq_avx2.hpp"
#include "strata/kernels/cpu/kq_avx2.hpp"
#include "strata/kernels/cpu/nvfp4_avx2.hpp"
#include "strata/kernels/cpu/nvfp4_avx512.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/nvfp4.hpp"
#include "strata/kernels/expert_act.hpp"
#include "strata/kernels/swiglu_clamp.hpp"
#include "strata/kernels/cpu/hadamard.hpp"
#include "strata/kernels/cpu/tq_cpu.hpp"
#include "strata/platform/env.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <vector>

namespace strata::kernels::cpu {
namespace {

constexpr int kTypeF32     = 0;
constexpr int kTypeF16     = 1;
constexpr int kTypeQ4_0    = 2;
constexpr int kTypeQ5_0    = 6;
constexpr int kTypeQ5_1    = 7;
constexpr int kTypeQ8_0    = 8;
constexpr int kTypeQ2_K    = 10;
constexpr int kTypeQ3_K    = 11;
constexpr int kTypeQ4_K    = 12;
constexpr int kTypeQ5_K    = 13;
constexpr int kTypeQ6_K    = 14;
constexpr int kTypeQ8_K    = 15;
constexpr int kTypeIQ2_XXS = 16;
constexpr int kTypeIQ2_XS  = 17;
constexpr int kTypeIQ3_XXS = 18;
constexpr int kTypeIQ1_S   = 19;
constexpr int kTypeIQ4_NL  = 20;
constexpr int kTypeIQ3_S   = 21;
constexpr int kTypeIQ2_S   = 22;
constexpr int kTypeIQ4_XS  = 23;
constexpr int kTypeIQ1_M   = 29;
constexpr int kTypeBF16    = 30;
constexpr int kTypeMXFP4   = 39;
constexpr int kTypeNVFP4   = 40;
constexpr int kTypeQ2_0    = 42;
constexpr int kTypePQ2_0   = 142;

struct TypeGeom {
    int blck = 0;          // elements per block (0 = unsupported / legacy)
    size_t bytes = 0;      // bytes per block
    int dot_act = -1;      // activation type id for vec_dot (-1 = dequant-only)
};

// Modern GGUF formats supported natively by XeStrata (no legacy Q4_1 / Q8_1 / TQ1_0 / TQ2_0).
TypeGeom type_geom(int type) noexcept {
    switch (type) {
    case kTypeF32:     return {1, 4, kTypeF32};
    case kTypeF16:
    case kTypeBF16:    return {1, 2, kTypeF32};
    case kTypeQ4_0:    return {32, 18, kTypeQ8_0};
    case kTypeQ5_0:    return {32, 22, kTypeQ8_0};
    case kTypeQ5_1:    return {32, 24, kTypeQ8_0};
    case kTypeQ8_0:    return {32, 34, kTypeQ8_0};
    case kTypeQ2_K:    return {256, 84, kTypeQ8_K};
    case kTypeQ3_K:    return {256, 110, kTypeQ8_K};
    case kTypeQ4_K:    return {256, 144, kTypeQ8_K};
    case kTypeQ5_K:    return {256, 176, kTypeQ8_K};
    case kTypeQ6_K:    return {256, 210, kTypeQ8_K};
    case kTypeQ8_K:    return {256, 292, kTypeQ8_K};
    case kTypeIQ2_XXS: return {256, 66, kTypeQ8_K};
    case kTypeIQ2_XS:  return {256, 74, kTypeQ8_K};
    case kTypeIQ3_XXS: return {256, 98, kTypeQ8_K};
    case kTypeIQ1_S:   return {256, 50, kTypeQ8_K};
    case kTypeIQ4_NL:  return {32, 18, kTypeQ8_0};
    case kTypeIQ3_S:   return {256, 110, kTypeQ8_K};
    case kTypeIQ2_S:   return {256, 82, kTypeQ8_K};
    case kTypeIQ4_XS:  return {256, 136, kTypeQ8_K};
    case kTypeIQ1_M:   return {256, 56, kTypeQ8_K};
    case kTypeMXFP4:   return {32, 17, kTypeQ8_0};
    case kTypeNVFP4:   return {64, 36, kTypeQ8_0};
    case kTypeQ2_0:    return {64, 18, kTypeQ8_0};
    case kTypePQ2_0:   return {128, 34, -1};
    default:           return {};
    }
}

inline uint16_t f32_to_f16_bits(float v) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t exp = (u >> 23) & 0xFFu;
    const uint32_t man = u & 0x7FFFFFu;
    if (exp == 0xFFu) {
        if (man == 0) return (uint16_t) (sign | 0x7C00u);
        return (uint16_t) (sign | 0x7E00u | (man >> 13));
    }
    const int e = (int) exp - 127 + 15;
    if (e >= 31) return (uint16_t) (sign | 0x7C00u);
    if (e <= 0) {
        if (e < -10) return (uint16_t) sign;
        const uint32_t m = man | 0x800000u;
        const int shift = 14 - e;
        uint32_t half_m = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1u);
        const uint32_t halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (half_m & 1u))) ++half_m;
        return (uint16_t) (sign | half_m);
    }
    uint32_t half_m = man >> 13;
    const uint32_t rem = man & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half_m & 1u))) {
        ++half_m;
        if (half_m == 0x400u) return (uint16_t) (sign | ((uint32_t) (e + 1) << 10));
    }
    return (uint16_t) (sign | ((uint32_t) e << 10) | half_m);
}

inline float e8m0_to_f32_half(uint8_t x) noexcept {
    const uint32_t bits = x < 2 ? (0x00200000u << x) : ((uint32_t) (x - 1) << 23);
    float f = 0.f;
    std::memcpy(&f, &bits, 4);
    return f;
}

void quantize_q8_k_scalar(const float* x, void* dst, int64_t n) {
    auto* y = static_cast<block_q8_K*>(dst);
    const int64_t nb = n / QK_K;
    for (int64_t i = 0; i < nb; ++i) {
        const float* xb = x + i * QK_K;
        float maxv = 0.f, amax = 0.f;
        for (int j = 0; j < QK_K; ++j) {
            const float ax = std::fabs(xb[j]);
            if (ax > amax) { amax = ax; maxv = xb[j]; }
        }
        if (amax == 0.f) {
            y[i].d = 0.f;
            std::memset(y[i].qs, 0, sizeof(y[i].qs));
            std::memset(y[i].bsums, 0, sizeof(y[i].bsums));
            continue;
        }
        const float iscale = -127.f / maxv;
        for (int j = 0; j < QK_K; ++j) {
            const int v = (int) std::nearbyint(iscale * xb[j]);
            y[i].qs[j] = (int8_t) std::min(127, std::max(-128, v));
        }
        for (int j = 0; j < QK_K / 16; ++j) {
            int sum = 0;
            for (int l = 0; l < 16; ++l) sum += y[i].qs[j * 16 + l];
            y[i].bsums[j] = (int16_t) sum;
        }
        y[i].d = 1.f / iscale;
    }
}

void dequantize_q2_K_blk(const uint8_t* blk, float* out) {
    const uint8_t* sc = blk;
    const uint8_t* qs = blk + 16;
    const float d = strata::fp16_to_fp32(strata::read_u16(blk + 80));
    const float dmin = strata::fp16_to_fp32(strata::read_u16(blk + 82));
    float* y = out;
    int is = 0;
    for (int n = 0; n < 256; n += 128) {
        int shift = 0;
        for (int j = 0; j < 4; ++j) {
            uint8_t s = sc[is++];
            float dl = d * (float) (s & 0x0F), ml = dmin * (float) (s >> 4);
            for (int l = 0; l < 16; ++l) *y++ = dl * (float) ((int8_t) ((qs[l] >> shift) & 3)) - ml;
            s = sc[is++];
            dl = d * (float) (s & 0x0F);
            ml = dmin * (float) (s >> 4);
            for (int l = 0; l < 16; ++l) *y++ = dl * (float) ((int8_t) ((qs[l + 16] >> shift) & 3)) - ml;
            shift += 2;
        }
        qs += 32;
    }
}

void dequantize_mxfp4_blk(const uint8_t* blk, float* out) {
    const float d = e8m0_to_f32_half(blk[0]);
    const uint8_t* qs = blk + 1;
    for (int j = 0; j < 16; ++j) {
        out[j]      = (float) kvalues_mxfp4[qs[j] & 0x0F] * d;
        out[j + 16] = (float) kvalues_mxfp4[qs[j] >> 4]   * d;
    }
}

void dequantize_nvfp4_blk(const uint8_t* blk, float* out) {
    const uint8_t* d = blk;
    const uint8_t* qs = blk + 4;
    for (int ib = 0; ib < 4; ++ib) {
        const float sc = nvfp4::ue4m3_half(d[ib]);
        const uint8_t* q = qs + (ptrdiff_t) ib * 8;
        float* y = out + (ptrdiff_t) ib * 16;
        for (int j = 0; j < 8; ++j) {
            y[j]     = (float) kvalues_fp4[q[j] & 0x0F] * sc;
            y[j + 8] = (float) kvalues_fp4[q[j] >> 4]   * sc;
        }
    }
}

void dequantize_iq2_xxs_blk(const uint8_t* blk, float* out) {
    const float d = strata::fp16_to_fp32(strata::read_u16(blk));
    const uint16_t* qs = reinterpret_cast<const uint16_t*>(blk + 2);
    float* y = out;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        uint32_t aux[2];
        std::memcpy(aux, qs, 8);
        qs += 4;
        const auto* aux8 = reinterpret_cast<const uint8_t*>(aux);
        const float db = d * (0.5f + (float) (aux[1] >> 28)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            const auto* grid = reinterpret_cast<const uint8_t*>(&iq2xxs_grid[aux8[l]]);
            const uint8_t signs = ksigns_iq2xs[(aux[1] >> (7 * l)) & 127];
            for (int j = 0; j < 8; ++j) y[j] = db * (float) grid[j] * ((signs & kmask_iq2xs[j]) ? -1.f : 1.f);
            y += 8;
        }
    }
}

void dequantize_iq2_xs_blk(const uint8_t* blk, float* out) {
    const float d = strata::fp16_to_fp32(strata::read_u16(blk));
    const uint16_t* qs = reinterpret_cast<const uint16_t*>(blk + 2);
    const uint8_t* sc = blk + 2 + 64;
    float* y = out;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const float db[2] = {d * (0.5f + (float) (sc[ib32] & 0x0F)) * 0.25f,
                             d * (0.5f + (float) (sc[ib32] >> 4)) * 0.25f};
        for (int l = 0; l < 4; ++l) {
            const uint16_t q = qs[ib32 * 4 + l];
            const auto* grid = reinterpret_cast<const uint8_t*>(&iq2xs_grid[q & 511]);
            const uint8_t signs = ksigns_iq2xs[q >> 9];
            for (int j = 0; j < 8; ++j) y[j] = db[l / 2] * (float) grid[j] * ((signs & kmask_iq2xs[j]) ? -1.f : 1.f);
            y += 8;
        }
    }
}

void dequantize_iq2_s_blk(const uint8_t* blk, float* out) {
    const float d = strata::fp16_to_fp32(strata::read_u16(blk));
    const uint8_t* qs = blk + 2;
    const uint8_t* qh = blk + 2 + 64;
    const uint8_t* sc = blk + 2 + 64 + 8;
    const uint8_t* signs = qs + 32;
    float* y = out;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const float db[2] = {d * (0.5f + (float) (sc[ib32] & 0x0F)) * 0.25f,
                             d * (0.5f + (float) (sc[ib32] >> 4)) * 0.25f};
        for (int l = 0; l < 4; ++l) {
            const uint16_t idx = (uint16_t) qs[ib32 * 4 + l] | (uint16_t) (((qh[ib32] << (8 - 2 * l)) & 0x300));
            const auto* grid = reinterpret_cast<const uint8_t*>(&iq2s_grid[idx]);
            const uint8_t sg = signs[ib32 * 4 + l];
            for (int j = 0; j < 8; ++j) y[j] = db[l / 2] * (float) grid[j] * ((sg & kmask_iq2xs[j]) ? -1.f : 1.f);
            y += 8;
        }
    }
}

void dequantize_iq3_xxs_blk(const uint8_t* blk, float* out) {
    const float d = strata::fp16_to_fp32(strata::read_u16(blk));
    const uint8_t* qs = blk + 2;
    const uint8_t* ss = blk + 2 + 64;
    float* y = out;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        uint32_t aux32 = 0;
        std::memcpy(&aux32, ss + (ptrdiff_t) ib32 * 4, 4);
        const float db = d * (0.5f + (float) (aux32 >> 28)) * 0.5f;
        for (int l = 0; l < 4; ++l) {
            const uint8_t signs = ksigns_iq2xs[(aux32 >> (7 * l)) & 127];
            const auto* g1 = reinterpret_cast<const uint8_t*>(&iq3xxs_grid[qs[ib32 * 8 + 2 * l]]);
            const auto* g2 = reinterpret_cast<const uint8_t*>(&iq3xxs_grid[qs[ib32 * 8 + 2 * l + 1]]);
            for (int j = 0; j < 4; ++j) {
                y[j]     = db * (float) g1[j] * ((signs & kmask_iq2xs[j])     ? -1.f : 1.f);
                y[j + 4] = db * (float) g2[j] * ((signs & kmask_iq2xs[j + 4]) ? -1.f : 1.f);
            }
            y += 8;
        }
    }
}

void dequantize_iq3_s_blk(const uint8_t* blk, float* out) {
    const float d = strata::fp16_to_fp32(strata::read_u16(blk));
    const uint8_t* qs = blk + 2;
    const uint8_t* qh = blk + 2 + 64;
    const uint8_t* signs = blk + 2 + 64 + 8;
    const uint8_t* sc = blk + 2 + 64 + 8 + 32;
    float* y = out;
    for (int ib32 = 0; ib32 < 8; ib32 += 2) {
        const float db1 = d * (1.f + 2.f * (float) (sc[ib32 / 2] & 0x0F));
        const float db2 = d * (1.f + 2.f * (float) (sc[ib32 / 2] >> 4));
        for (int k = 0; k < 2; ++k) {
            const float db = k == 0 ? db1 : db2;
            const int g = ib32 + k;
            for (int l = 0; l < 4; ++l) {
                const uint16_t i1 = (uint16_t) qs[g * 8 + 2 * l] | (uint16_t) (((qh[g] << (8 - 2 * l)) & 256));
                const uint16_t i2 = (uint16_t) qs[g * 8 + 2 * l + 1] | (uint16_t) (((qh[g] << (7 - 2 * l)) & 256));
                const auto* g1 = reinterpret_cast<const uint8_t*>(&iq3s_grid[i1]);
                const auto* g2 = reinterpret_cast<const uint8_t*>(&iq3s_grid[i2]);
                const uint8_t sg = signs[g * 4 + l];
                for (int j = 0; j < 4; ++j) {
                    y[j]     = db * (float) g1[j] * ((sg & kmask_iq2xs[j])     ? -1.f : 1.f);
                    y[j + 4] = db * (float) g2[j] * ((sg & kmask_iq2xs[j + 4]) ? -1.f : 1.f);
                }
                y += 8;
            }
        }
    }
}

void dequantize_iq1_s_blk(const uint8_t* blk, float* out) {
    const float d = strata::fp16_to_fp32(strata::read_u16(blk));
    const uint8_t* qs = blk + 2;
    const uint16_t* qh = reinterpret_cast<const uint16_t*>(blk + 2 + 32);
    float* y = out;
    for (int ib = 0; ib < 8; ++ib) {
        const float dl = d * (float) (2 * ((qh[ib] >> 12) & 7) + 1);
        const float delta = (qh[ib] & 0x8000u) ? -IQ1S_DELTA : IQ1S_DELTA;
        for (int l = 0; l < 4; ++l) {
            const uint16_t idx = (uint16_t) qs[ib * 4 + l] | (uint16_t) (((qh[ib] >> (3 * l)) & 7) << 8);
            const auto* grid = reinterpret_cast<const int8_t*>(&iq1s_grid[idx]);
            for (int j = 0; j < 8; ++j) y[j] = dl * ((float) grid[j] + delta);
            y += 8;
        }
    }
}

void dequantize_iq1_m_blk(const uint8_t* blk, float* out) {
    const uint8_t* qs = blk;
    const uint8_t* qh = blk + 32;
    uint16_t sc[4];
    std::memcpy(sc, blk + 48, 8);
    const uint16_t d16 = (uint16_t) (((sc[0] >> 12) & 0xFu) | (((sc[1] >> 12) & 0xFu) << 4) |
                                     (((sc[2] >> 12) & 0xFu) << 8) | (((sc[3] >> 12) & 0xFu) << 12));
    const float d = strata::fp16_to_fp32(d16);
    float* y = out;
    for (int ib = 0; ib < 8; ++ib) {
        for (int l = 0; l < 4; ++l) {
            const int ib16 = 2 * ib + l / 2;
            const float dl = d * (float) (2 * ((sc[ib16 / 4] >> (3 * (ib16 % 4))) & 7) + 1);
            const uint8_t hb = qh[ib * 2 + l / 2];
            const uint16_t idx = (uint16_t) qs[ib * 4 + l] | (uint16_t) (((hb >> (4 * (l & 1))) & 7) << 8);
            const float delta = (hb & (0x08u << (4 * (l & 1)))) ? -IQ1M_DELTA : IQ1M_DELTA;
            const auto* grid = reinterpret_cast<const int8_t*>(&iq1s_grid[idx]);
            for (int j = 0; j < 8; ++j) y[j] = dl * ((float) grid[j] + delta);
            y += 8;
        }
    }
}

void dequantize_q8_k_to_float(const void* act, float* out, int n) {
    const auto* y = static_cast<const block_q8_K*>(act);
    const int nb = n / QK_K;
    for (int i = 0; i < nb; ++i) {
        const float d = y[i].d;
        for (int j = 0; j < QK_K; ++j) out[i * QK_K + j] = (float) y[i].qs[j] * d;
    }
}

float scalar_dot_row(int type, const uint8_t* row, const void* act, int n) {
    if (type == kTypeF32) {
        const auto* w = reinterpret_cast<const float*>(row);
        const auto* x = static_cast<const float*>(act);
        float sum = 0.f;
        for (int i = 0; i < n; ++i) sum += w[i] * x[i];
        return sum;
    }
    if (type == kTypeF16) {
        const auto* x = static_cast<const float*>(act);
        float sum = 0.f;
        for (int i = 0; i < n; ++i) sum += strata::fp16_to_fp32(strata::read_u16(row + 2 * (size_t) i)) * x[i];
        return sum;
    }
    if (type == kTypeBF16) {
        const auto* x = static_cast<const float*>(act);
        float sum = 0.f;
        for (int i = 0; i < n; ++i) sum += strata::bf16_to_fp32(strata::read_u16(row + 2 * (size_t) i)) * x[i];
        return sum;
    }
    if (type == kTypeQ8_0) {
        const auto* y = static_cast<const block_q8_0*>(act);
        const int nb = n / 32;
        float sum = 0.f;
        for (int i = 0; i < nb; ++i) {
            const uint8_t* b = row + (size_t) i * 34;
            const float dw = strata::fp16_to_fp32(strata::read_u16(b));
            const float dx = strata::fp16_to_fp32(strata::read_u16(reinterpret_cast<const uint8_t*>(&y[i].d)));
            const auto* qw = reinterpret_cast<const int8_t*>(b + 2);
            int s = 0;
            for (int j = 0; j < 32; ++j) s += (int) qw[j] * (int) y[i].qs[j];
            sum += (float) s * dw * dx;
        }
        return sum;
    }
    if (type == kTypeQ4_0) {
        const auto* y = static_cast<const block_q8_0*>(act);
        const int nb = n / 32;
        float sum = 0.f;
        for (int i = 0; i < nb; ++i) {
            const uint8_t* b = row + (size_t) i * 18;
            const float dw = strata::fp16_to_fp32(strata::read_u16(b));
            const float dx = strata::fp16_to_fp32(strata::read_u16(reinterpret_cast<const uint8_t*>(&y[i].d)));
            const uint8_t* qs = b + 2;
            int s = 0;
            for (int j = 0; j < 16; ++j) {
                s += ((int) (qs[j] & 0x0F) - 8) * (int) y[i].qs[j];
                s += ((int) (qs[j] >> 4)   - 8) * (int) y[i].qs[j + 16];
            }
            sum += (float) s * dw * dx;
        }
        return sum;
    }
    if (type == kTypeQ5_0) {
        const auto* y = static_cast<const block_q8_0*>(act);
        const int nb = n / 32;
        float sum = 0.f;
        for (int i = 0; i < nb; ++i) {
            const uint8_t* b = row + (size_t) i * 22;
            const float dw = strata::fp16_to_fp32(strata::read_u16(b));
            const float dx = strata::fp16_to_fp32(strata::read_u16(reinterpret_cast<const uint8_t*>(&y[i].d)));
            uint32_t h = 0;
            std::memcpy(&h, b + 2, 4);
            const uint8_t* qs = b + 6;
            int s = 0;
            for (int j = 0; j < 16; ++j) {
                const int w0 = ((int) (qs[j] & 0x0F) | (int) (((h >> j) & 1u) << 4)) - 16;
                const int w1 = ((int) (qs[j] >> 4)   | (int) (((h >> (j + 16)) & 1u) << 4)) - 16;
                s += w0 * (int) y[i].qs[j] + w1 * (int) y[i].qs[j + 16];
            }
            sum += (float) s * dw * dx;
        }
        return sum;
    }
    if (type == kTypeQ5_1) {
        const auto* y = static_cast<const block_q8_0*>(act);
        const int nb = n / 32;
        float sum = 0.f;
        for (int i = 0; i < nb; ++i) {
            const uint8_t* b = row + (size_t) i * 24;
            const float dw = strata::fp16_to_fp32(strata::read_u16(b));
            const float mw = strata::fp16_to_fp32(strata::read_u16(b + 2));
            const float dx = strata::fp16_to_fp32(strata::read_u16(reinterpret_cast<const uint8_t*>(&y[i].d)));
            uint32_t h = 0;
            std::memcpy(&h, b + 4, 4);
            const uint8_t* qs = b + 8;
            int s = 0;
            int sq = 0;
            for (int j = 0; j < 16; ++j) {
                const int w0 = (int) (qs[j] & 0x0F) | (int) (((h >> j) & 1u) << 4);
                const int w1 = (int) (qs[j] >> 4)   | (int) (((h >> (j + 16)) & 1u) << 4);
                const int q0 = (int) y[i].qs[j];       // NOLINT(bugprone-signed-char-misuse): q8_0's values are signed
                const int q1 = (int) y[i].qs[j + 16];  // NOLINT(bugprone-signed-char-misuse): q8_0's values are signed
                s += w0 * q0 + w1 * q1;
                sq += q0 + q1;
            }
            sum += ((float) s * dw + (float) sq * mw) * dx;
        }
        return sum;
    }
    // Generic fallback for any other supported modern type (non-AVX2 CPUs or unaligned dims)
    thread_local std::vector<float> wf, xf;
    wf.resize((size_t) n);
    xf.resize((size_t) n);
    native_row_to_float(type, row, wf.data(), n);
    const int vt = type_geom(type).dot_act;
    if (vt == kTypeQ8_0) native_row_to_float(kTypeQ8_0, act, xf.data(), n);
    else if (vt == kTypeQ8_K) dequantize_q8_k_to_float(act, xf.data(), n);
    else std::memcpy(xf.data(), act, (size_t) n * 4);
    float sum = 0.f;
    for (int i = 0; i < n; ++i) sum += wf[i] * xf[i];
    return sum;
}

bool tq_rows_own(int type) { return tq_supported(type); }

}  // namespace

bool native_experts_available() noexcept { return true; }

void native_quant_q8_0(const float* x, void* dst, int64_t n) {
    auto* out = static_cast<uint8_t*>(dst);
    const int64_t nb = n / 32;
    for (int64_t i = 0; i < nb; ++i) {
        const float* xb = x + i * 32;
        float amax = 0.f;
        for (int j = 0; j < 32; ++j) {
            const float ax = std::fabs(xb[j]);
            if (ax > amax) amax = ax;
        }
        const float d = amax / 127.f;
        const float id = d != 0.f ? 1.f / d : 0.f;
        uint8_t* b = out + (size_t) i * 34;
        const uint16_t h = f32_to_f16_bits(d);
        std::memcpy(b, &h, 2);
        auto* qs = reinterpret_cast<int8_t*>(b + 2);
        for (int j = 0; j < 32; ++j) {
            const float v = xb[j] * id;
            const int q = (int) std::round(v);
            qs[j] = (int8_t) std::min(127, std::max(-127, q));
        }
    }
}

static bool iq4xs_512_on() {
    static const bool on = [] {
        const char* v = strata::env_get("IQ512_IQ4XS");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

bool iq512_supported(int type) noexcept {
    return type == 16 || type == 17 || type == 18 || type == 19 || type == 21 || type == 22 ||
           (type == 23 && iq4xs_512_on()) || type == 29;
}

bool iq256_supported(int type) noexcept {
    return type == 16 || type == 17 || type == 18 || type == 19 || type == 21 || type == 22 || type == 23 ||
           type == 29;
}

bool kq256_supported(int type) noexcept { return type == 10 || type == 11 || type == 12 || type == 13 || type == 14; }

size_t native_row_bytes(int type, int64_t n) {
    if (n <= 0) return 0;
    if (tq_supported(type)) return (n % kTqBlock == 0) ? (size_t) (n / kTqBlock) * tq_block_bytes(type) : 0;
    const TypeGeom g = type_geom(type);
    if (g.blck <= 0 || n % g.blck != 0) return 0;
    return (size_t) (n / g.blck) * g.bytes;
}

size_t native_vec_act_bytes(int type, int64_t n) {
    if (native_row_bytes(type, n) == 0) return 0;
    const int vt = tq_supported(type) ? kTypeQ8_0 : type_geom(type).dot_act;
    if (vt < 0) return 0;
    return native_row_bytes(vt, n);
}

void native_vec_quant(int type, const float* x, void* dst, int64_t n) {
    const int vt = tq_supported(type) ? kTypeQ8_0 : type_geom(type).dot_act;
    if (vt == kTypeF32) std::memcpy(dst, x, (size_t) n * 4);
    else if (vt == kTypeQ8_0) native_quant_q8_0(x, dst, n);
    else if (vt == kTypeQ8_K) {
        if (cpu_avx2_ok() && strata::env_get("NO_Q8K_AVX2") == nullptr) q8k_quant_avx2(x, dst, n);
        else quantize_q8_k_scalar(x, dst, n);
    }
}

void native_vec_rows(int type, const uint8_t* rows, size_t row_bytes, int64_t n, int64_t r0, int64_t r1,
                     const void* act, float* y) {
    const void* acts[1] = {act};
    float* ys[1] = {y};
    native_vec_rows_multi(type, rows, row_bytes, n, r0, r1, acts, 1, ys);
}

bool native_row_to_float(int type, const void* src, float* dst, int64_t n) {
    if (native_row_bytes(type, n) == 0) return false;
    const auto* p = static_cast<const uint8_t*>(src);
    switch (type) {
    case kTypeF32:    strata::dequantize_f32(p, dst, (int) n); return true;
    case kTypeF16:    strata::dequantize_f16(p, dst, (int) n); return true;
    case kTypeBF16:   strata::dequantize_bf16(p, dst, (int) n); return true;
    case kTypeQ4_0:   for (int64_t b = 0; b < n / 32;  ++b) strata::dequantize_q4_0(p + (size_t) b * 18, dst + b * 32); return true;
    case kTypeQ5_0:   for (int64_t b = 0; b < n / 32;  ++b) strata::dequantize_q5_0(p + (size_t) b * 22, dst + b * 32); return true;
    case kTypeQ5_1:   for (int64_t b = 0; b < n / 32;  ++b) strata::dequantize_q5_1(p + (size_t) b * 24, dst + b * 32); return true;
    case kTypeQ8_0:   for (int64_t b = 0; b < n / 32;  ++b) strata::dequantize_q8_0(p + (size_t) b * 34, dst + b * 32); return true;
    case kTypeIQ4_NL: for (int64_t b = 0; b < n / 32;  ++b) strata::dequantize_iq4_nl(p + (size_t) b * 18, dst + b * 32); return true;
    case kTypeIQ4_XS: for (int64_t b = 0; b < n / 256; ++b) strata::dequantize_iq4_xs(p + (size_t) b * 136, dst + b * 256); return true;
    case kTypeQ2_K:   for (int64_t b = 0; b < n / 256; ++b) dequantize_q2_K_blk(p + (size_t) b * 84, dst + b * 256); return true;
    case kTypeQ3_K:   for (int64_t b = 0; b < n / 256; ++b) strata::dequantize_q3_K(p + (size_t) b * 110, dst + b * 256); return true;
    case kTypeQ4_K:   for (int64_t b = 0; b < n / 256; ++b) strata::dequantize_q4_K(p + (size_t) b * 144, dst + b * 256); return true;
    case kTypeQ5_K:   for (int64_t b = 0; b < n / 256; ++b) strata::dequantize_q5_K(p + (size_t) b * 176, dst + b * 256); return true;
    case kTypeQ6_K:   for (int64_t b = 0; b < n / 256; ++b) strata::dequantize_q6_K(p + (size_t) b * 210, dst + b * 256); return true;
    case kTypeMXFP4:  for (int64_t b = 0; b < n / 32;  ++b) dequantize_mxfp4_blk(p + (size_t) b * 17, dst + b * 32); return true;
    case kTypeNVFP4:  for (int64_t b = 0; b < n / 64;  ++b) dequantize_nvfp4_blk(p + (size_t) b * 36, dst + b * 64); return true;
    case kTypeQ2_0:   for (int64_t b = 0; b < n / 64;  ++b) strata::dequantize_q2_0(p + (size_t) b * 18, dst + b * 64); return true;
    case kTypePQ2_0:  for (int64_t b = 0; b < n / 128; ++b) strata::dequantize_pq2_0(p + (size_t) b * 34, dst + b * 128); return true;
    case kTypeIQ2_XXS: for (int64_t b = 0; b < n / 256; ++b) dequantize_iq2_xxs_blk(p + (size_t) b * 66, dst + b * 256); return true;
    case kTypeIQ2_XS:  for (int64_t b = 0; b < n / 256; ++b) dequantize_iq2_xs_blk(p + (size_t) b * 74, dst + b * 256); return true;
    case kTypeIQ2_S:   for (int64_t b = 0; b < n / 256; ++b) dequantize_iq2_s_blk(p + (size_t) b * 82, dst + b * 256); return true;
    case kTypeIQ3_XXS: for (int64_t b = 0; b < n / 256; ++b) dequantize_iq3_xxs_blk(p + (size_t) b * 98, dst + b * 256); return true;
    case kTypeIQ3_S:   for (int64_t b = 0; b < n / 256; ++b) dequantize_iq3_s_blk(p + (size_t) b * 110, dst + b * 256); return true;
    case kTypeIQ1_S:   for (int64_t b = 0; b < n / 256; ++b) dequantize_iq1_s_blk(p + (size_t) b * 50, dst + b * 256); return true;
    case kTypeIQ1_M:   for (int64_t b = 0; b < n / 256; ++b) dequantize_iq1_m_blk(p + (size_t) b * 56, dst + b * 256); return true;
    default: return false;
    }
}

bool native_fmt(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, NativeFmt& f, std::string& err, int up_type,
                bool has_gate) {
    if (up_type < 0) up_type = gu_type;
    const bool tq_g = tq_supported(gu_type), tq_d = tq_supported(d_type);
    const TypeGeom gg = type_geom(gu_type), ug = type_geom(up_type), dg = type_geom(d_type);
    if ((!tq_g && gg.dot_act < 0) || (!tq_d && dg.dot_act < 0)) {
        err = "native experts: unsupported CPU expert type " +
              std::to_string((!tq_g && gg.dot_act < 0) ? gu_type : d_type);
        return false;
    }
    const int vdt_g = tq_g ? kTypeQ8_0 : gg.dot_act;
    const int vdt_d = tq_d ? kTypeQ8_0 : dg.dot_act;
    if (!tq_g && (ug.dot_act < 0 || ug.dot_act != vdt_g)) {
        err = "native experts: gate and up of types that read different activations";
        return false;
    }
    if (tq_g && up_type != gu_type) {
        err = "native experts: a trellis gate with an up of another type";
        return false;
    }
    const size_t gu_row = native_row_bytes(gu_type, n_embd);
    const size_t up_row = native_row_bytes(up_type, n_embd);
    const size_t d_row = native_row_bytes(d_type, n_ff);
    const size_t act_b = gu_type == kTypeQ2_0 ? sizeof(ActQ) : native_row_bytes(vdt_g, n_embd);
    const size_t h_b = native_row_bytes(vdt_d, n_ff);
    if (gu_row == 0 || up_row == 0 || d_row == 0 || act_b == 0 || h_b == 0) {
        err = "native experts: expert geometry is not whole blocks";
        return false;
    }
    f.gu_type = gu_type;
    f.d_type = d_type;
    f.gu_act = vdt_g;
    f.d_act = vdt_d;
    f.n_embd = n_embd;
    f.n_ff = n_ff;
    f.up_type = up_type;
    f.has_gate = has_gate;
    f.gu_row = gu_row;
    f.up_row = up_row;
    f.d_row = d_row;
    f.up_off = has_gate ? f.gu_row * (size_t) n_ff : 0;
    f.down_off = f.up_off + f.up_row * (size_t) n_ff;
    f.bytes = f.down_off + f.d_row * (size_t) n_embd;
    if (gu_type == nvfp4::kType || up_type == nvfp4::kType || d_type == nvfp4::kType) {
        f.tail_off = f.bytes;
        f.bytes += nvfp4::kTailBytes;
    }
    f.act_bytes = act_b;
    if (gu_type == kTypeQ2_0 && n_embd > H) {
        err = "native experts: a Q2_0 layer wider than the ActQ";
        return false;
    }
    f.h_bytes = h_b;
    if (f.act_bytes > kNativeActBytes || f.h_bytes > kNativeHBytes || n_ff > kNativeMaxFF) {
        err = "native experts: activation larger than the pool's buffers";
        return false;
    }
    return true;
}

size_t native_r1q2_scale_offset(const NativeFmt& f, int m) {
    const size_t blocks = (size_t) f.n_embd / kTqBlock;
    const size_t gu = (size_t) f.n_ff * 2 + blocks * 2 + (size_t) f.n_ff * ((blocks + 3) / 4);
    if (m < 0 || m > 2) std::abort();
    return (size_t) m * gu;
}

bool native_r1q2_fmt(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, const float (&p2)[3][4],
                      NativeFmt& f, std::string& err) {
    if (gu_type < 182 || gu_type > 194 || d_type < 182 || d_type > 194 || n_embd <= 0 || n_ff <= 0 ||
        n_embd > kTqMaxN || n_ff > kNativeMaxFF || n_embd % kTqBlock || n_ff % kTqBlock) {
        err = "native experts: invalid bih3 R1Q2 type or dimensions";
        return false;
    }
    for (int m = 0; m < 3; ++m) for (int q = 0; q < 4; ++q) {
        if (!(p2[m][q] > 0.f) || !std::isfinite(p2[m][q])) {
            err = "native experts: invalid R1Q2 scale";
            return false;
        }
    }
    f = NativeFmt{};
    f.gu_type = f.up_type = gu_type; f.d_type = d_type;
    f.gu_act = f.d_act = kTypeQ8_0;
    f.n_embd = n_embd; f.n_ff = n_ff;
    const size_t gb = (size_t) n_embd / kTqBlock, db = (size_t) n_ff / kTqBlock;
    f.gu_row = f.up_row = gb * 4 * (size_t) (gu_type - 180);
    f.d_row = db * 4 * (size_t) (d_type - 180);
    f.up_off = f.gu_row * (size_t) n_ff;
    f.down_off = 2 * f.up_off;
    const size_t codes = f.down_off + f.d_row * (size_t) n_embd;
    f.sc_off = (codes + 15) / 16 * 16;
    const size_t ds = (size_t) n_embd * 2 + db * 2 + (size_t) n_embd * ((db + 3) / 4);
    f.bytes = (f.sc_off + native_r1q2_scale_offset(f, 2) + ds + 255) / 256 * 256;
    f.act_bytes = native_row_bytes(kTypeQ8_0, n_embd);
    f.h_bytes = native_row_bytes(kTypeQ8_0, n_ff);
    if (f.act_bytes > kNativeActBytes || f.h_bytes > kNativeHBytes) {
        err = "native experts: R1Q2 activation larger than the pool's buffers";
        return false;
    }
    f.r1q2 = true;
    std::memcpy(f.p2, p2, sizeof f.p2);
    return true;
}

namespace {
TqR1q2Scales r1q2_scales(const NativeFmt& f, const uint8_t* blob, int m) {
    const size_t rows = (size_t) (m < 2 ? f.n_ff : f.n_embd);
    const size_t blocks = (size_t) (m < 2 ? f.n_embd : f.n_ff) / kTqBlock;
    const uint8_t* p = blob + f.sc_off + native_r1q2_scale_offset(f, m);
    TqR1q2Scales scales{p, p + 2 * rows, p + 2 * rows + 2 * blocks, (blocks + 3) / 4, {}};
    for (int q = 0; q < 4; ++q) scales.p2[q] = f.p2[m][q];
    return scales;
}

bool q8k_avx2(int type) {
    static const bool on = cpu_avx2_ok() && strata::env_get("NO_Q8K_AVX2") == nullptr;
    return on && type == kTypeQ8_K;
}
}  // namespace

static_assert(sizeof(ActQ) <= sizeof(NativeAct) && alignof(ActQ) <= alignof(NativeAct),
              "a Q2_0 layer's ActQ is kept in a NativeAct");

void native_quant_act(const NativeFmt& f, const float* x, void* dst) {
    if (f.had_gu) {
        thread_local std::vector<float> tmp;
        tmp.assign(x, x + f.n_embd);
        hadamard_rotate(tmp.data(), (int) f.n_embd, f.had_block, f.gu_signs);
        x = tmp.data();
    }
    if (canon_layer(f)) {
        canon_quant(x, f.n_embd, 256, dst, f.gu_type == kTypeQ2_0 ? CanonOrder::q2_planes : CanonOrder::plain);
        return;
    }
    if (f.gu_type == kTypeQ2_0) { act_quant_any(x, (int) f.n_embd, *new (dst) ActQ); return; }
    if (q8k_avx2(f.gu_act)) { q8k_quant_avx2(x, dst, f.n_embd); return; }
    if (f.gu_act == kTypeQ8_0) { native_quant_q8_0(x, dst, f.n_embd); return; }
    if (f.gu_act == kTypeQ8_K) { quantize_q8_k_scalar(x, dst, f.n_embd); return; }
    std::memcpy(dst, x, (size_t) f.n_embd * 4);
}

void native_quant_h(const NativeFmt& f, const float* h, void* dst) {
    if (f.had_d) {
        thread_local std::vector<float> tmp;
        tmp.assign(h, h + f.n_ff);
        hadamard_rotate(tmp.data(), (int) f.n_ff, f.had_block, f.d_signs);
        h = tmp.data();
    }
    if (canon_layer(f)) {
        canon_quant(h, f.n_ff, 32, dst, f.d_type == kTypeQ2_0 ? CanonOrder::q2_planes : CanonOrder::iq4nl_calls);
        return;
    }
    if (q8k_avx2(f.d_act)) { q8k_quant_avx2(h, dst, f.n_ff); return; }
    if (f.d_act == kTypeQ8_0) { native_quant_q8_0(h, dst, f.n_ff); return; }
    if (f.d_act == kTypeQ8_K) { quantize_q8_k_scalar(h, dst, f.n_ff); return; }
    std::memcpy(dst, h, (size_t) f.n_ff * 4);
}

namespace {
const char* mt_min_env() {
    static const char* env = strata::env_get("IQ_MT_MIN");
    return env;
}
}  // namespace

int native_gu_mt_min(int) {
    static const int mt_min = mt_min_env() ? (int) std::strtol(mt_min_env(), nullptr, 10) : 1;
    return mt_min;
}

namespace {
bool kq_avx2_on() {
    static const bool on = cpu_avx2_ok() && strata::env_get("NO_KQ256") == nullptr;
    return on;
}
bool kq_on(int type) {
    return kq_avx2_on() && (type == kTypeQ8_0 || kq256_supported(type));
}
int kq_mt_min(int, int mt_min) {
    return mt_min_env() != nullptr ? mt_min : 1;
}

void part_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
               int r0, int r1, int mt_min) {
    static const bool cpu512 = cpu_avx512_ok();
    static const bool avx512 = cpu512 && strata::env_get("NO_IQ512") == nullptr;
    static const bool avx2 = cpu_avx2_ok() && strata::env_get("NO_IQ256") == nullptr;
    static const bool iq4nl_mt = cpu_avx2_ok() && strata::env_get("NO_IQ4NL") == nullptr;
    if (n % 256 == 0 && nt >= mt_min && (iq512_supported(type) || (!cpu512 && iq256_supported(type)))) {
        if (avx512 && iq512_supported(type)) {
            iq512_rows(type, w, row_bytes, n, act, nt, out, r0, r1);
            return;
        }
        if (avx2 && iq256_supported(type)) {
            iq256_rows(type, w, row_bytes, n, act, nt, out, r0, r1);
            return;
        }
    }
    if (n % 32 == 0 && nt >= mt_min && type == kTypeIQ4_NL && iq4nl_mt) {
        iq4nl256_down_rows(w, row_bytes, n, act, nt, out, r0, r1);
        return;
    }
    if (type == nvfp4::kType) {
        static const bool nv512 = cpu_avx512_ok() && strata::env_get("NO_NVFP4_512") == nullptr;
        static const bool nv256 = cpu_avx2_ok() && strata::env_get("NO_NVFP4_256") == nullptr;
        if (nv512 && nvfp4_512_fits(n)) {
            nvfp4_512_rows(w, row_bytes, n, act, nt, out, r0, r1, 1.0f);
            return;
        }
        if (nv256 && nvfp4_256_fits(n)) {
            nvfp4_256_rows(w, row_bytes, n, act, nt, out, r0, r1, 1.0f);
            return;
        }
    }
    if (type == kTypeQ5_0 && n % 32 == 0 && n <= 8192 && kq_avx2_on()) {
        for (int t = 0; t < nt; ++t) kq256_down_t1_q5_0(w, row_bytes, n, act[t], out[t], r0, r1);
        return;
    }
    if (n % 256 == 0 && nt >= kq_mt_min(type, mt_min) && kq_on(type)) {
        if (type == kTypeQ8_0) q80_256_rows(w, row_bytes, n, act, nt, out, r0, r1);
        else kq256_rows(type, w, row_bytes, n, act, nt, out, r0, r1);
        return;
    }
    for (int r = r0; r < r1; ++r) {
        const uint8_t* wr = w + (size_t) r * row_bytes;
        for (int t = 0; t < nt; ++t) out[t][r] = scalar_dot_row(type, wr, act[t], n);
    }
}
}  // namespace

void native_vec_rows_multi(int type, const uint8_t* rows, size_t row_bytes, int64_t n, int64_t r0, int64_t r1,
                           const void* const* acts, int nt, float* const* ys) {
    if (nt <= 0 || r0 >= r1) return;
    part_rows(type, rows, row_bytes, (int) n, acts, nt, ys, (int) r0, (int) r1, native_gu_mt_min(type));
}

void native_gu_rows(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt, float* const* ff,
                    int r0, int r1) {
    if (!f.has_gate || f.act == kActRelu2) {
        const float su = nvfp4::tail_scale(blob, f.tail_off, 1);
        const int up_t = f.up_type >= 0 ? f.up_type : f.gu_type;
        const size_t up_row = f.up_row > 0 ? f.up_row : f.gu_row;
        const int mt = native_gu_mt_min(up_t);
        for (int t0 = 0; t0 < nt; t0 += MAXT) {
            const int k = std::min(MAXT, nt - t0);
            part_rows(up_t, blob + f.up_off, up_row, (int) f.n_embd, act + t0, k, ff + t0, r0, r1, mt);
            for (int t = 0; t < k; ++t)
                for (int r = r0; r < r1; ++r)
                    ff[t0 + t][r] = relu2(ff[t0 + t][r] * su);
        }
        return;
    }
    if (f.act == kActSitu) {
        const float sg = nvfp4::tail_scale(blob, f.tail_off, 0), su = nvfp4::tail_scale(blob, f.tail_off, 1);
        const int up_t = f.up_type >= 0 ? f.up_type : f.gu_type;
        const size_t up_row = f.up_row > 0 ? f.up_row : f.gu_row;
        const int mt = native_gu_mt_min(f.gu_type);
        thread_local float ub[MAXT][kNativeMaxFF];
        for (int t0 = 0; t0 < nt; t0 += MAXT) {
            const int k = std::min(MAXT, nt - t0);
            float* up[MAXT] = {};
            for (int t = 0; t < k; ++t) up[t] = ub[t];
            part_rows(f.gu_type, blob, f.gu_row, (int) f.n_embd, act + t0, k, ff + t0, r0, r1, mt);
            part_rows(up_t, blob + f.up_off, up_row, (int) f.n_embd, act + t0, k, up, r0, r1, mt);
            for (int t = 0; t < k; ++t)
                for (int r = r0; r < r1; ++r)
                    ff[t0 + t][r] = situ(ff[t0 + t][r] * sg, up[t][r] * su, f.situ_beta, f.situ_linear_beta);
        }
        return;
    }
    if (f.r1q2) {
        tq_bih3_r1q2_gu_rows(f.gu_type, blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1,
                              r1q2_scales(f, blob, 0), r1q2_scales(f, blob, 1));
        return;
    }

    if (canon_layer(f)) { canon_gu_rows(f, blob, act, nt, ff, r0, r1); return; }
    if (f.gu_type == kTypeQ2_0) {
        thread_local float ub[MAXT][kNativeMaxFF];
        const int nbk = (int) (f.n_embd / 64);
        for (int t0 = 0; t0 < nt; t0 += MAXT) {
            const int k = std::min(MAXT, nt - t0);
            float* up[MAXT] = {};
            const ActQ* qa[MAXT] = {};
            for (int t = 0; t < k; ++t) {
                up[t] = ub[t];
                qa[t] = std::launder(static_cast<const ActQ*>(act[t0 + t]));
            }
            q2_rows_any(blob, f.gu_row, nbk, qa, k, ff + t0, r0, r1);
            q2_rows_any(blob + f.up_off, f.gu_row, nbk, qa, k, up, r0, r1);
            for (int t = 0; t < k; ++t)
                for (int r = r0; r < r1; ++r)
                    ff[t0 + t][r] = (ff[t0 + t][r] / (1.f + std::exp(-ff[t0 + t][r]))) * up[t][r];
        }
        return;
    }
    if (native_mixed_gu(f)) {
        thread_local float ub[MAXT][kNativeMaxFF];
        const int mt = native_gu_mt_min(f.gu_type);
        const float lim = expert_swiglu_limit();
        const float sg = nvfp4::tail_scale(blob, f.tail_off, 0), su = nvfp4::tail_scale(blob, f.tail_off, 1);
        for (int t0 = 0; t0 < nt; t0 += MAXT) {
            const int k = std::min(MAXT, nt - t0);
            float* up[MAXT] = {};
            for (int t = 0; t < k; ++t) up[t] = ub[t];
            part_rows(f.gu_type, blob, f.gu_row, (int) f.n_embd, act + t0, k, ff + t0, r0, r1, mt);
            part_rows(f.up_type, blob + f.up_off, f.up_row, (int) f.n_embd, act + t0, k, up, r0, r1, mt);
            for (int t = 0; t < k; ++t)
                for (int r = r0; r < r1; ++r) ff[t0 + t][r] = swiglu_host(ff[t0 + t][r] * sg, up[t][r] * su, lim);
        }
        return;
    }
    const float sg = nvfp4::tail_scale(blob, f.tail_off, 0), su = nvfp4::tail_scale(blob, f.tail_off, 1);
    if (f.gu_type == nvfp4::kType) {
        static const bool nv512 = cpu_avx512_ok() && strata::env_get("NO_NVFP4_512") == nullptr;
        static const bool nv256 = cpu_avx2_ok() && strata::env_get("NO_NVFP4_256") == nullptr;
        if (nv512 && nvfp4_512_fits((int) f.n_embd)) {
            nvfp4_512_gu_rows(blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1, sg, su);
            return;
        }
        if (nv256 && nvfp4_256_fits((int) f.n_embd)) {
            nvfp4_256_gu_rows(blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1, sg, su);
            return;
        }
    }
    static const bool avx512 = cpu_avx512_ok() && strata::env_get("NO_IQ512") == nullptr;
    static const bool avx2 = cpu_avx2_ok() && strata::env_get("NO_IQ256") == nullptr;
    const int mt_min = native_gu_mt_min(f.gu_type);
    if (tq_rows_own(f.gu_type)) {
        tq_gu_rows(tq_isa(), f.gu_type, blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1);
        return;
    }
    static const bool cpu512 = cpu_avx512_ok();
    if (nt >= mt_min && (iq512_supported(f.gu_type) || (!cpu512 && iq256_supported(f.gu_type)))) {
        if (avx512 && iq512_supported(f.gu_type)) {
            iq512_gu_rows(f.gu_type, blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1);
            return;
        }
        if (avx2 && iq256_supported(f.gu_type)) {
            iq256_gu_rows(f.gu_type, blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1);
            return;
        }
    }
    if (sg == 1.0f && su == 1.0f && f.n_embd % 256 == 0 && nt >= kq_mt_min(f.gu_type, mt_min) && kq_on(f.gu_type)) {
        if (f.gu_type == kTypeQ8_0) q80_256_gu_rows(blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1);
        else kq256_gu_rows(f.gu_type, blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1);
        return;
    }
    const int n = (int) f.n_embd;
    const float lim = expert_swiglu_limit();
    for (int r = r0; r < r1; ++r) {
        const uint8_t* gr = blob + (size_t) r * f.gu_row;
        const uint8_t* ur = blob + f.up_off + (size_t) r * f.gu_row;
        for (int t = 0; t < nt; ++t) {
            const float g = scalar_dot_row(f.gu_type, gr, act[t], n);
            const float u = scalar_dot_row(f.gu_type, ur, act[t], n);
            ff[t][r] = swiglu_host(g * sg, u * su, lim);
        }
    }
}

void native_down_rows(const NativeFmt& f, const uint8_t* blob, const void* const* hq, int nt, float* const* out,
                      int r0, int r1) {
    if (f.r1q2) {
        tq_bih3_r1q2_rows(f.d_type, blob + f.down_off, f.d_row, (int) f.n_ff, hq, nt, out, r0, r1,
                           r1q2_scales(f, blob, 2));
        return;
    }

    if (canon_layer(f)) { canon_down_rows(f, blob, hq, nt, out, r0, r1); return; }
    static const bool iq4nl_mt = cpu_avx2_ok() && strata::env_get("NO_IQ4NL") == nullptr;
    const int mt_min = native_gu_mt_min(f.gu_type);
    if (tq_rows_own(f.d_type)) {
        tq_rows(tq_isa(), f.d_type, blob + f.down_off, f.d_row, (int) f.n_ff, hq, nt, out, r0, r1);
        return;
    }
    const float sd = nvfp4::tail_scale(blob, f.tail_off, 2);
    if (f.d_type == nvfp4::kType) {
        static const bool nv512 = cpu_avx512_ok() && strata::env_get("NO_NVFP4_512") == nullptr;
        static const bool nv256 = cpu_avx2_ok() && strata::env_get("NO_NVFP4_256") == nullptr;
        if (nv512 && nvfp4_512_fits((int) f.n_ff)) {
            nvfp4_512_rows(blob + f.down_off, f.d_row, (int) f.n_ff, hq, nt, out, r0, r1, sd);
            return;
        }
        if (nv256 && nvfp4_256_fits((int) f.n_ff)) {
            nvfp4_256_rows(blob + f.down_off, f.d_row, (int) f.n_ff, hq, nt, out, r0, r1, sd);
            return;
        }
    }
    if (nt >= mt_min && f.d_type == kTypeIQ4_NL && iq4nl_mt) {
        iq4nl256_down_rows(blob + f.down_off, f.d_row, (int) f.n_ff, hq, nt, out, r0, r1);
        return;
    }
    static const bool cpu512 = cpu_avx512_ok();
    static const bool avx512 = cpu512 && strata::env_get("NO_IQ512") == nullptr;
    static const bool avx2 = cpu_avx2_ok() && strata::env_get("NO_IQ256") == nullptr;
    if (f.n_ff % 256 == 0 && nt >= mt_min && (iq512_supported(f.d_type) || (!cpu512 && iq256_supported(f.d_type)))) {
        if (avx512 && iq512_supported(f.d_type)) {
            iq512_rows(f.d_type, blob + f.down_off, f.d_row, (int) f.n_ff, hq, nt, out, r0, r1);
            return;
        }
        if (avx2 && iq256_supported(f.d_type)) {
            iq256_rows(f.d_type, blob + f.down_off, f.d_row, (int) f.n_ff, hq, nt, out, r0, r1);
            return;
        }
    }
    if (sd == 1.0f && f.d_type == kTypeQ5_0 && f.n_ff % 32 == 0 && f.n_ff <= 8192 && kq_avx2_on()) {
        for (int t = 0; t < nt; ++t) kq256_down_t1_q5_0(blob + f.down_off, f.d_row, (int) f.n_ff, hq[t], out[t], r0, r1);
        return;
    }
    if (sd == 1.0f && f.n_ff % 256 == 0 && nt >= kq_mt_min(f.d_type, mt_min) && kq_on(f.d_type)) {
        if (f.d_type == kTypeQ8_0) q80_256_rows(blob + f.down_off, f.d_row, (int) f.n_ff, hq, nt, out, r0, r1);
        else kq256_rows(f.d_type, blob + f.down_off, f.d_row, (int) f.n_ff, hq, nt, out, r0, r1);
        return;
    }
    const int n = (int) f.n_ff;
    for (int r = r0; r < r1; ++r) {
        const uint8_t* dr = blob + f.down_off + (size_t) r * f.d_row;
        for (int t = 0; t < nt; ++t) out[t][r] = scalar_dot_row(f.d_type, dr, hq[t], n) * sd;
    }
}

}  // namespace strata::kernels::cpu

// SPDX-FileCopyrightText: 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND Apache-2.0
// XeStrata adapted radiance's IQR layout and reference routines for load-time packing and CPU fallback.
// src/kernels/cpu/iqr_cpu.cpp - IQR-V4 encoding classifier, load-time repacker/unrepacker, and CPU reference/fallback
// kernels (written after radiance's libr4d/r4d_iqr_layout.cpp and libref/ref_{quant,gemm}.cpp).

#include "strata/kernels/iqr.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/platform/env.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define STRATA_IQR_X86_SIMD 1
#define STRATA_IQR_AVX2_FN __attribute__((target("avx2,fma")))
#define STRATA_IQR_AVX512VNNI_FN __attribute__((target("avx512f,avx512vnni,avx2,fma")))
#if !defined(STRATA_AVXVNNI)
#if (defined(__clang__) && __clang_major__ >= 12) || (defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 11)
#define STRATA_AVXVNNI 1
#else
#define STRATA_AVXVNNI 0
#endif
#endif
#if STRATA_AVXVNNI
#define STRATA_IQR_AVXVNNI_FN __attribute__((target("avx2,fma,avxvnni")))
#endif
#if !defined(STRATA_AVXVNNIINT8)
#define STRATA_AVXVNNIINT8 0
#endif
#if STRATA_AVXVNNIINT8
#define STRATA_IQR_AVXVNNIINT8_FN __attribute__((target("avx2,fma,avxvnniint8")))
#endif
#else
#define STRATA_IQR_X86_SIMD 0
#if !defined(STRATA_AVXVNNI)
#define STRATA_AVXVNNI 0
#endif
#if !defined(STRATA_AVXVNNIINT8)
#define STRATA_AVXVNNIINT8 0
#endif
#endif

namespace strata::kernels::iqr {
namespace {

int log2_exact(int64_t v) noexcept {
    if (v <= 0 || (v & (v - 1)) != 0) return -1;
    int l = 0;
    while ((int64_t{1} << l) < v) ++l;
    return l;
}

int unsigned_bits(uint32_t dt) noexcept {
    switch (dt) {
        case rad::kRadU1: return 1;
        case rad::kRadU2: return 2;
        case rad::kRadU3: return 3;
        case rad::kRadU4: return 4;
        case rad::kRadU5: return 5;
        case rad::kRadU6: return 6;
        case rad::kRadU7: return 7;
        case rad::kRadU8: return 8;
        default: return 0;
    }
}

uint32_t get_bits(const uint8_t* row, int64_t bit_off, int width) noexcept {
    if (width <= 0 || width > 32) return 0u;
    const uint8_t* b = row + (bit_off >> 3);
    const int sh = static_cast<int>(bit_off & 7);
    const int nbytes = (sh + width + 7) >> 3;
    uint64_t w = 0;
    for (int i = 0; i < nbytes; ++i) w |= static_cast<uint64_t>(b[i]) << (8 * i);
    return static_cast<uint32_t>((w >> sh) & ((uint64_t{1} << static_cast<unsigned>(width)) - 1u));
}

void put_bits(uint8_t* row, int64_t bit_off, uint32_t val, int width) noexcept {
    uint8_t* b = row + (bit_off >> 3);
    const int sh = static_cast<int>(bit_off & 7);
    const int nbytes = (sh + width + 7) >> 3;
    const uint64_t v = static_cast<uint64_t>(val) << sh;
    for (int i = 0; i < nbytes; ++i) b[i] |= static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
}

void set_err(std::string* err, const char* msg) {
    if (err) *err = msg;
}

bool classify_scale(const rad::RadEncoding& enc, ScaleKind& out) noexcept {
    const rad::RadEncPlane* sc = rad::rad_enc_plane(enc, "scale");
    const rad::RadEncPlane* s2 = rad::rad_enc_plane(enc, "scale.1");
    if (!sc || sc->kind != rad::kRadPlaneTiled) return false;

    if (sc->block[0] == 1 && sc->block[1] == 0 && sc->dtype == rad::kRadF32 && !s2) {
        const rad::RadEncPlane* cf = rad::rad_enc_plane(enc, "scale.col");
        if (cf && (cf->kind != rad::kRadPlaneTiled || cf->dtype != rad::kRadF32 || cf->block[0] != 0 ||
                   cf->block[1] != kBlockK)) {
            return false;
        }
        out = ScaleKind::RowF32;
        return true;
    }
    if (sc->block[0] == 1 && sc->block[1] == 256 && sc->dtype == rad::kRadU8 && s2 &&
        s2->kind == rad::kRadPlaneTiled && s2->dtype == rad::kRadBf16 && s2->block[0] == 1 && s2->block[1] == 0) {
        out = ScaleKind::U8Group256RowBf16;
        return true;
    }
    if (sc->block[0] == 1 && sc->block[1] == kBlockK) {
        if (!s2) {
            if (sc->dtype != rad::kRadBf16) return false;
            out = ScaleKind::Bf16Group128;
            return true;
        }
        if (sc->dtype != rad::kRadF8E4m3) return false;
        if (s2->kind != rad::kRadPlaneTiled || (s2->dtype != rad::kRadF32 && s2->dtype != rad::kRadBf16) ||
            s2->block[1] != 0) {
            return false;
        }
        if (s2->block[0] == 0) {
            out = ScaleKind::E4m3Group128TensorF32;
            return true;
        }
        if (s2->block[0] == 1) {
            out = ScaleKind::E4m3Group128RowF32;
            return true;
        }
    }
    return false;
}

float load_scale2_f32(const uint8_t* p, bool is_bf16, int idx) noexcept {
    if (is_bf16) {
        uint16_t h = 0;
        std::memcpy(&h, p + static_cast<size_t>(idx) * sizeof(uint16_t), sizeof(h));
        return f32_from_bf16(h);
    }
    float v = 0.0f;
    std::memcpy(&v, p + static_cast<size_t>(idx) * sizeof(float), sizeof(v));
    return v;
}

int8_t quant_i8_rne(float x) noexcept {
    const float r = std::nearbyintf(x);
    if (r >= 127.0f) return 127;
    if (r <= -127.0f) return -127;
    return static_cast<int8_t>(static_cast<int>(r));
}

float eval_scale_dev(const WeightDev& w, int r, int kb) noexcept {
    const int nkb = w.cols / kBlockK;
    switch (w.form.scale) {
        case ScaleKind::RowF32: {
            const float rs = static_cast<const float*>(w.scale)[r];
            const float cf = w.scale2 ? static_cast<const float*>(w.scale2)[kb] : 1.0f;
            return rs * cf;
        }
        case ScaleKind::Bf16Group128: {
            const auto* sp = static_cast<const uint16_t*>(w.scale);
            const size_t idx = w.form.kind == Kind::SignedI8
                                   ? static_cast<size_t>(r) * static_cast<size_t>(nkb) + static_cast<size_t>(kb)
                                   : tile_major_index(r, kb, nkb);
            return f32_from_bf16(sp[idx]);
        }
        case ScaleKind::E4m3Group128TensorF32:
        case ScaleKind::E4m3Group128RowF32: {
            const auto* sp = static_cast<const uint8_t*>(w.scale);
            const size_t idx = tile_major_index(r, kb, nkb);
            const float s2 = static_cast<const float*>(w.scale2)[w.form.scale == ScaleKind::E4m3Group128RowF32 ? r : 0];
            return f32_from_bf16(bf16_from_f32(s2 * f32_from_fp8_e4m3(sp[idx])));
        }
        case ScaleKind::U8Group256RowBf16: {
            const int nkb256 = w.cols / 256;
            const auto* sp = static_cast<const uint8_t*>(w.scale);
            const auto* s2 = static_cast<const uint16_t*>(w.scale2);
            const float sv = static_cast<float>(sp[static_cast<size_t>(r) * static_cast<size_t>(nkb256) +
                                                   static_cast<size_t>(kb / 2)]);
            return sv * f32_from_bf16(s2[r]);
        }
    }
    return 0.0f;
}

uint32_t read_stream_bits(const uint32_t* d, int nd, int bit_off, int width) noexcept {
    if (width <= 0) return 0u;
    if (width > 32) width = 32;
    const int q = bit_off >> 5;
    const int s = bit_off & 31;
    const uint32_t mask = (width == 32) ? 0xFFFFFFFFu : ((1u << static_cast<unsigned>(width)) - 1u);
    if (s == 0 || s + width <= 32) return (d[q] >> s) & mask;
    const uint32_t lo = d[q] >> s;
    const uint32_t hi = (q + 1 < nd ? d[q + 1] : 0u) << (32 - s);
    return (lo | hi) & mask;
}

template<typename LoadFn>
void had_quant_row_impl(LoadFn load_fn, int K, int8_t* q_row, float* s_row, ActScaleMode mode, bool rotated = true) {
    if (mode == ActScaleMode::PerRow) {
        std::vector<float> tmp(static_cast<size_t>(K));
        float amax = 0.0f;
        for (int b = 0; b < K; b += kBlockK) {
            for (int i = 0; i < kBlockK; ++i) tmp[static_cast<size_t>(b) + static_cast<size_t>(i)] = load_fn(b + i);
            if (rotated) cpu::fwht128_inplace(tmp.data() + b);
            for (int i = 0; i < kBlockK; ++i) {
                amax = std::max(amax, std::fabs(tmp[static_cast<size_t>(b) + static_cast<size_t>(i)]));
            }
        }
        const float m = std::max(amax, 1e-8f);
        const float inv = 127.0f / m;
        s_row[0] = rotated ? (m / (127.0f * std::sqrt(static_cast<float>(kBlockK)))) : (m / 127.0f);
        for (int i = 0; i < K; ++i) q_row[i] = quant_i8_rne(tmp[static_cast<size_t>(i)] * inv);
        return;
    }

    const int grp = (mode == ActScaleMode::Group256) ? 256 : kBlockK;
    const int ngrp = K / grp;
    float buf[256];
    for (int g = 0; g < ngrp; ++g) {
        const int base = g * grp;
        for (int i = 0; i < grp; ++i) buf[i] = load_fn(base + i);
        if (rotated) {
            for (int b = 0; b < grp; b += kBlockK) cpu::fwht128_inplace(buf + b);
        }
        float amax = 0.0f;
        for (int i = 0; i < grp; ++i) amax = std::max(amax, std::fabs(buf[i]));
        const float sc = amax > 0.0f ? amax * (1.0f / 127.0f) : 1.0f;
        const float inv = amax > 0.0f ? 1.0f / sc : 0.0f;
        s_row[g] = sc;
        for (int i = 0; i < grp; ++i) q_row[base + i] = quant_i8_rne(buf[i] * inv);
    }
}

template<typename LoadX>
void logits_vocab_impl(const VheadDev& head, LoadX load_x, int M, float* logits, int64_t ld_logits) {
    const int K = head.cols;
    const int nkb = K / kBlockK;
    std::vector<int8_t> xh(static_cast<size_t>(M) * static_cast<size_t>(K));
    std::vector<int8_t> xl(static_cast<size_t>(M) * static_cast<size_t>(K));
    std::vector<float> xs(static_cast<size_t>(M) * static_cast<size_t>(nkb));

    float buf[kBlockK];
    for (int m = 0; m < M; ++m) {
        for (int kb = 0; kb < nkb; ++kb) {
            const int k0 = kb * kBlockK;
            for (int i = 0; i < kBlockK; ++i) buf[i] = load_x(m, k0 + i);
            cpu::fwht128_inplace(buf);
            float amax = 0.0f;
            for (int i = 0; i < kBlockK; ++i) amax = std::max(amax, std::fabs(buf[i]));
            const float inv = amax > 0.0f ? kVocabQMax / amax : 0.0f;
            xs[static_cast<size_t>(m) * static_cast<size_t>(nkb) + static_cast<size_t>(kb)] = amax / kVocabQMax;
            for (int i = 0; i < kBlockK; ++i) {
                const float cl = std::min(std::max(std::nearbyintf(buf[i] * inv), -kVocabQMax), kVocabQMax);
                const int q = static_cast<int>(cl);
                const int hi = (q + 64) >> 7;
                const int lo = q - (hi << 7);
                const size_t idx = static_cast<size_t>(m) * static_cast<size_t>(K) + static_cast<size_t>(k0 + i);
                xh[idx] = static_cast<int8_t>(hi);
                xl[idx] = static_cast<int8_t>(lo);
            }
        }
    }

    for (int m = 0; m < M; ++m) {
        std::memset(logits + static_cast<size_t>(m) * static_cast<size_t>(ld_logits), 0,
                    static_cast<size_t>(head.n_vocab) * sizeof(float));
    }

    std::vector<int8_t> wrow(static_cast<size_t>(K));
    for (int ci = 0; ci < head.n_classes; ++ci) {
        const VheadClassDev& cl = head.classes[ci];
        for (int r = 0; r < cl.weight.rows; ++r) {
            const int vid = cl.ids[r] - head.vocab_offset;
            if (vid < 0 || vid >= head.n_vocab) continue;
            cpu::dequant_row_i8(cl.weight, r, wrow.data());
            const float rs = static_cast<const float*>(cl.weight.scale)[r];
            const auto* cf = static_cast<const float*>(cl.weight.scale2);
            for (int m = 0; m < M; ++m) {
                float acc = 0.0f;
                for (int kb = 0; kb < nkb; ++kb) {
                    int32_t dhi = 0, dlo = 0;
                    const int k0 = kb * kBlockK;
                    const size_t xbase = static_cast<size_t>(m) * static_cast<size_t>(K) + static_cast<size_t>(k0);
                    for (int i = 0; i < kBlockK; ++i) {
                        const int32_t wv =
                            wrow[static_cast<size_t>(k0) + static_cast<size_t>(i)];  // NOLINT(bugprone-signed-char-misuse)
                        dhi += wv * static_cast<int32_t>(xh[xbase + static_cast<size_t>(i)]);
                        dlo += wv * static_cast<int32_t>(xl[xbase + static_cast<size_t>(i)]);
                    }
                    const int32_t d = (dhi << 7) + dlo;
                    const float f = (cf ? cf[kb] : 1.0f) *
                                    xs[static_cast<size_t>(m) * static_cast<size_t>(nkb) + static_cast<size_t>(kb)];
                    acc = std::fma(static_cast<float>(d), f, acc);
                }
                logits[static_cast<size_t>(m) * static_cast<size_t>(ld_logits) + static_cast<size_t>(vid)] = acc * rs;
            }
        }
    }
}

template<typename StoreFn>
void embed_lookup_impl(const WeightDev& em, const int32_t* token_ids, int M, StoreFn store_fn) {
    const int K = em.cols;
    const int nkb = K / kBlockK;
    const int B = em.form.bits;
    const int64_t code_row_bytes =
        em.form.kind == Kind::SignedI8 ? static_cast<int64_t>(K) : (static_cast<int64_t>(K) * B + 7) / 8;

    std::vector<float> row_vals(static_cast<size_t>(K));
    for (int m = 0; m < M; ++m) {
        const int id = token_ids[m];
        if (id < 0 || id >= em.rows) {
            for (int k = 0; k < K; ++k) store_fn(m, k, 0.0f);
            continue;
        }
        const int run_rows = em.form.run_rows > 0 ? em.form.run_rows : 256;
        const int run0 = (id / run_rows) * run_rows;
        const int r_in_run = id - run0;
        const int span = trellis_span(em.form.state_bits, B);
        const uint32_t st_mask = (1u << em.form.state_bits) - 1u;

        for (int kb = 0; kb < nkb; ++kb) {
            float sc = 1.0f;
            if (em.form.scale == ScaleKind::RowF32) {
                const float rs = static_cast<const float*>(em.scale)[id];
                const float cf = em.scale2 ? static_cast<const float*>(em.scale2)[kb] : 1.0f;
                sc = rs * cf;
            } else if (em.form.scale == ScaleKind::Bf16Group128) {
                sc = f32_from_bf16(
                    static_cast<const uint16_t*>(em.scale)[static_cast<size_t>(id) * static_cast<size_t>(nkb) +
                                                           static_cast<size_t>(kb)]);
            } else if (em.form.scale == ScaleKind::E4m3Group128TensorF32 ||
                       em.form.scale == ScaleKind::E4m3Group128RowF32) {
                const uint8_t e = static_cast<const uint8_t*>(
                    em.scale)[static_cast<size_t>(id) * static_cast<size_t>(nkb) + static_cast<size_t>(kb)];
                const float s2 =
                    static_cast<const float*>(em.scale2)[em.form.scale == ScaleKind::E4m3Group128RowF32 ? id : 0];
                sc = f32_from_bf16(bf16_from_f32(s2 * f32_from_fp8_e4m3(e)));
            } else if (em.form.scale == ScaleKind::U8Group256RowBf16) {
                const int nkb256 = K / 256;
                const uint8_t s1 = static_cast<const uint8_t*>(
                    em.scale)[static_cast<size_t>(id) * static_cast<size_t>(nkb256) + static_cast<size_t>(kb / 2)];
                const float s2 = f32_from_bf16(static_cast<const uint16_t*>(em.scale2)[id]);
                sc = static_cast<float>(s1) * s2;
            }

            const int k0 = kb * kBlockK;
            for (int i = 0; i < kBlockK; ++i) {
                const int k = k0 + i;
                int8_t qv = 0;
                if (em.form.kind == Kind::SignedI8) {
                    qv = reinterpret_cast<const int8_t*>(em.codes)[static_cast<size_t>(id) * static_cast<size_t>(K) +
                                                                   static_cast<size_t>(k)];
                } else if (is_trellis(em.form.kind)) {
                    uint32_t st = 0;
                    for (int s = 0; s < span; ++s) {
                        const int rp = run0 + ((r_in_run - s + run_rows) % run_rows);
                        const uint32_t c = get_bits(em.codes + static_cast<size_t>(rp) * static_cast<size_t>(code_row_bytes),
                                                    static_cast<int64_t>(k) * B, B);
                        const int sh = s * B;
                        if (sh >= 0 && sh < 32) st |= c << static_cast<unsigned>(sh);
                    }
                    st &= st_mask;
                    qv = (em.form.kind == Kind::TrellisMad) ? mad_value(st, em.form.mad_a, em.form.mad_b) : em.lut[st];
                } else if (em.form.kind == Kind::ScalarTable) {
                    const uint32_t c = get_bits(em.codes + static_cast<size_t>(id) * static_cast<size_t>(code_row_bytes),
                                                static_cast<int64_t>(k) * B, B);
                    qv = em.lut[c];
                } else if (em.form.kind == Kind::Zero) {
                    const uint32_t c = get_bits(em.codes + static_cast<size_t>(id) * static_cast<size_t>(code_row_bytes),
                                                static_cast<int64_t>(k) * B, B);
                    const int z = em.zeros[static_cast<size_t>(id) * static_cast<size_t>(nkb) + static_cast<size_t>(kb)];
                    qv = static_cast<int8_t>(static_cast<int>(c) - z);
                }
                row_vals[static_cast<size_t>(k)] = static_cast<float>(qv) * sc;
            }
            if (em.form.rotated) cpu::fwht128_inplace(row_vals.data() + k0);
        }
        for (int k = 0; k < K; ++k) store_fn(m, k, row_vals[static_cast<size_t>(k)]);
    }
}

bool classify_v2_transform(const rad::RadEncoding& enc, int& out_fwht_block) noexcept {
    if (enc.transform[0] == '\0') {
        out_fwht_block = 0;
        return true;
    }
    if (std::strncmp(enc.transform, "fwht128", rad::kRadEncStr) == 0) {
        out_fwht_block = 128;
        return true;
    }
    if (std::strncmp(enc.transform, "fwht256", rad::kRadEncStr) == 0) {
        out_fwht_block = 256;
        return true;
    }
    if (std::strncmp(enc.transform, "fwht512", rad::kRadEncStr) == 0) {
        out_fwht_block = 512;
        return true;
    }
    return false;
}

bool classify_v2_scale_tail(const rad::RadEncoding& enc, int32_t first_idx, ScaleKind& out) noexcept {
    if (first_idx < 0 || first_idx >= enc.n_planes) return false;
    const int32_t rem = enc.n_planes - first_idx;
    const rad::RadEncPlane& sc = enc.plane[first_idx];
    if (std::strncmp(sc.role, "scale", rad::kRadEncStr) != 0 || sc.kind != rad::kRadPlaneTiled ||
        sc.extent[0] != 0 || sc.extent[1] != 0) {
        return false;
    }
    if (rem == 1) {
        if (sc.dtype == rad::kRadF32 && sc.block[0] == 1 && sc.block[1] == 0) {
            out = ScaleKind::RowF32;
            return true;
        }
        if (sc.dtype == rad::kRadBf16 && sc.block[0] == 1 && sc.block[1] == kBlockK) {
            out = ScaleKind::Bf16Group128;
            return true;
        }
        return false;
    }
    if (rem == 2) {
        const rad::RadEncPlane& s2 = enc.plane[first_idx + 1];
        if (sc.dtype == rad::kRadF8E4m3 && sc.block[0] == 1 && sc.block[1] == kBlockK &&
            std::strncmp(s2.role, "scale.1", rad::kRadEncStr) == 0 && s2.kind == rad::kRadPlaneTiled &&
            s2.dtype == rad::kRadF32 && s2.block[0] == 1 && s2.block[1] == 0 && s2.extent[0] == 0 &&
            s2.extent[1] == 0) {
            out = ScaleKind::E4m3Group128RowF32;
            return true;
        }
        return false;
    }
    return false;
}

bool classify_encoding_mix_v2(const rad::RadEncoding& enc, Form& out_form, std::string* err) noexcept {
    out_form = Form{};
    out_form.family = rad::ContainerFamily::MixV2;
    out_form.g = 1;

    int fwht_block = 0;
    if (!classify_v2_transform(enc, fwht_block)) {
        set_err(err, "iqr v2: unsupported transform (expected empty, fwht128, fwht256, or fwht512)");
        return false;
    }
    out_form.fwht_block = fwht_block;
    out_form.rotated = (fwht_block > 0);

    if (enc.n_planes < 2) {
        set_err(err, "iqr v2: missing codes or scale plane");
        return false;
    }
    if (rad::rad_enc_plane(enc, "scale.col") != nullptr || rad::rad_enc_plane(enc, "trellis.mad") != nullptr ||
        rad::rad_enc_plane(enc, "zero") != nullptr || rad::rad_enc_plane(enc, "table") != nullptr) {
        set_err(err, "iqr v2: forbidden plane role");
        return false;
    }

    const rad::RadEncPlane& cp = enc.plane[0];
    if (std::strncmp(cp.role, "codes", rad::kRadEncStr) != 0 || cp.kind != rad::kRadPlaneTiled ||
        cp.extent[0] != 0 || cp.extent[1] != 0) {
        set_err(err, "iqr v2: invalid codes plane");
        return false;
    }

    if (rad::rad_enc_is(enc, "i8")) {
        if (cp.dtype != rad::kRadI8 || cp.block[0] != 1 || cp.block[1] != 1) {
            set_err(err, "iqr v2: i8 codes must be tiled i8(1,1)");
            return false;
        }
        ScaleKind sc = ScaleKind::Bf16Group128;
        if (!classify_v2_scale_tail(enc, 1, sc) || sc != ScaleKind::Bf16Group128) {
            set_err(err, "iqr v2: i8 weights require bf16(1,128) scale plane");
            return false;
        }
        out_form.kind = Kind::SignedI8;
        out_form.scale = sc;
        out_form.bits = 8;
        out_form.state_bits = 0;
        out_form.run_rows = 0;
        return true;
    }

    if (rad::rad_enc_is(enc, "mix.mad1")) {
        if (!out_form.rotated) {
            set_err(err, "iqr v2: mix.mad1 requires fwht128/256/512 transform");
            return false;
        }
        const int b = unsigned_bits(cp.dtype);
        if (b < 2 || b > 6 || cp.block[0] != 1 || cp.block[1] != 1) {
            set_err(err, "iqr v2: mix.mad1 codes must be u2..u6(1,1)");
            return false;
        }
        if (enc.n_planes < 3) {
            set_err(err, "iqr v2: mix.mad1 missing trellis.madg or scale plane");
            return false;
        }
        const rad::RadEncPlane& mp = enc.plane[1];
        if (std::strncmp(mp.role, "trellis.madg", rad::kRadEncStr) != 0 || mp.kind != rad::kRadPlaneTable ||
            mp.dtype != rad::kRadU32 || mp.extent[0] != 1 || mp.extent[1] != 2) {
            set_err(err, "iqr v2: invalid trellis.madg plane for mix.mad1");
            return false;
        }
        const int run_rows = static_cast<int>(mp.block[0]);
        const int L = static_cast<int>(mp.block[1]);
        const int lrun = log2_exact(run_rows);
        if (lrun < 4 || run_rows > 256 || L <= b || L > 16 || b * run_rows < L) {
            set_err(err, "iqr v2: unsupported mix.mad1 trellis parameters");
            return false;
        }
        if (trellis_span(L, b) > kTileRows) {
            set_err(err, "iqr v2: mix.mad1 trellis span exceeds 16-row tile");
            return false;
        }
        ScaleKind sc = ScaleKind::RowF32;
        if (!classify_v2_scale_tail(enc, 2, sc)) {
            set_err(err, "iqr v2: unsupported scale plane configuration for mix.mad1");
            return false;
        }
        out_form.kind = Kind::TrellisMad;
        out_form.scale = sc;
        out_form.bits = b;
        out_form.state_bits = L;
        out_form.run_rows = run_rows;
        return true;
    }

    if (rad::rad_enc_is(enc, "trellis")) {
        if (!out_form.rotated) {
            set_err(err, "iqr v2: trellis LUT requires fwht128/256/512 transform");
            return false;
        }
        const int b = unsigned_bits(cp.dtype);
        if (b < 2 || b > 4 || cp.block[0] != 1 || cp.block[1] != 1) {
            set_err(err, "iqr v2: trellis LUT codes must be u2..u4(1,1)");
            return false;
        }
        if (enc.n_planes < 3) {
            set_err(err, "iqr v2: trellis LUT missing table or scale plane");
            return false;
        }
        const rad::RadEncPlane& tp = enc.plane[1];
        const int L = log2_exact(tp.extent[0]);
        const int run_rows = static_cast<int>(tp.block[0]);
        const int lrun = log2_exact(run_rows);
        if (std::strncmp(tp.role, "trellis", rad::kRadEncStr) != 0 || tp.kind != rad::kRadPlaneTable ||
            tp.dtype != rad::kRadI8 || tp.extent[1] != 1 || tp.block[1] != 1 || L <= b || L > 12 || lrun < 4 ||
            run_rows > 256 || b * run_rows < L) {
            set_err(err, "iqr v2: invalid trellis LUT plane parameters");
            return false;
        }
        if (trellis_span(L, b) > kTileRows) {
            set_err(err, "iqr v2: trellis LUT span exceeds 16-row tile");
            return false;
        }
        ScaleKind sc = ScaleKind::RowF32;
        if (!classify_v2_scale_tail(enc, 2, sc)) {
            set_err(err, "iqr v2: unsupported scale plane configuration for trellis LUT");
            return false;
        }
        out_form.kind = Kind::TrellisLut;
        out_form.scale = sc;
        out_form.bits = b;
        out_form.state_bits = L;
        out_form.run_rows = run_rows;
        return true;
    }

    if (rad::rad_enc_is(enc, "mix.madg")) {
        if (!out_form.rotated) {
            set_err(err, "iqr v2: mix.madg requires fwht128/256/512 transform");
            return false;
        }
        const int g = static_cast<int>(cp.block[0]);
        const int k = unsigned_bits(cp.dtype);
        if ((g != 2 && g != 4) || cp.block[1] != 1 || k < 2 || k > 7) {
            set_err(err, "iqr v2: invalid mix.madg codes plane");
            return false;
        }
        if (enc.n_planes < 3) {
            set_err(err, "iqr v2: mix.madg missing trellis.madg or scale plane");
            return false;
        }
        const rad::RadEncPlane& mp = enc.plane[1];
        if (std::strncmp(mp.role, "trellis.madg", rad::kRadEncStr) != 0 || mp.kind != rad::kRadPlaneTable ||
            mp.dtype != rad::kRadU32 || static_cast<int>(mp.extent[0]) != g || mp.extent[1] != 2) {
            set_err(err, "iqr v2: invalid trellis.madg table plane for mix.madg");
            return false;
        }
        const int run_rows = static_cast<int>(mp.block[0]);
        const int L = static_cast<int>(mp.block[1]);
        if (!madg_recipe_valid(g, k, L, run_rows)) {
            set_err(err, "iqr v2: unsupported mix.madg (g,k,L,run) tuple");
            return false;
        }
        ScaleKind sc = ScaleKind::RowF32;
        if (!classify_v2_scale_tail(enc, 2, sc)) {
            set_err(err, "iqr v2: unsupported scale plane configuration for mix.madg");
            return false;
        }
        out_form.kind = Kind::TrellisMadG;
        out_form.scale = sc;
        out_form.g = g;
        out_form.bits = k;
        out_form.state_bits = L;
        out_form.run_rows = run_rows;
        return true;
    }

    set_err(err, "iqr v2: unsupported encoding scheme");
    return false;
}

}  // namespace

size_t logits_vocab_scratch_bytes(int M, int K) noexcept {
    if (M <= 0 || K <= 0) return 0;
    const size_t x_bytes = align256(static_cast<size_t>(M) * static_cast<size_t>(K));
    const size_t s_bytes = align256(static_cast<size_t>(M) * static_cast<size_t>(K / kBlockK) * sizeof(float));
    return 2u * x_bytes + s_bytes;
}

bool classify_encoding(const rad::RadEncoding& enc, Form& out_form, rad::ContainerFamily family,
                       std::string* err) noexcept {
    if (family == rad::ContainerFamily::MixV2) {
        return classify_encoding_mix_v2(enc, out_form, err);
    }
    out_form = Form{};
    out_form.family = family;
    out_form.g = 1;
    const int64_t fwht = rad::rad_enc_fwht(enc);
    if (fwht != 0 && fwht != kBlockK) {
        set_err(err, "iqr: only unrotated or fwht128 transforms are supported");
        return false;
    }
    out_form.rotated = (fwht == kBlockK);
    out_form.fwht_block = out_form.rotated ? kBlockK : 0;

    const rad::RadEncPlane& cp = enc.plane[0];
    if (std::strncmp(cp.role, "codes", rad::kRadEncStr) != 0 || cp.kind != rad::kRadPlaneTiled || cp.block[0] != 1 ||
        cp.block[1] != 1) {
        set_err(err, "iqr: unsupported codes plane");
        return false;
    }

    ScaleKind sc = ScaleKind::RowF32;
    if (!classify_scale(enc, sc)) {
        set_err(err, "iqr: unsupported scale plane configuration");
        return false;
    }
    out_form.scale = sc;

    if (rad::rad_enc_is(enc, "trellis")) {
        const rad::RadEncPlane* tp = rad::rad_enc_plane(enc, "trellis");
        const rad::RadEncPlane* mp = rad::rad_enc_plane(enc, "trellis.mad");
        const int b = unsigned_bits(cp.dtype);
        if (!tp || b < 2 || b > 7) {
            set_err(err, "iqr: trellis codes must be u2..u7");
            return false;
        }
        if (mp && (mp->kind != rad::kRadPlaneTable || mp->dtype != rad::kRadU32 || mp->extent[0] != 2 ||
                   mp->extent[1] != 1)) {
            set_err(err, "iqr: invalid trellis.mad plane");
            return false;
        }
        const int L = log2_exact(tp->extent[0]);
        const int lrun = log2_exact(tp->block[0]);
        if (tp->kind != rad::kRadPlaneTable || tp->dtype != rad::kRadI8 || tp->extent[1] != 1 || L <= b ||
            L > (mp ? 16 : 14) || lrun < 4 || tp->block[1] > 1) {
            set_err(err, "iqr: unsupported trellis parameters");
            return false;
        }
        out_form.kind = mp ? Kind::TrellisMad : Kind::TrellisLut;
        out_form.bits = b;
        out_form.state_bits = L;
        out_form.run_rows = static_cast<int>(tp->block[0]);
        if (trellis_span(L, b) > kTileRows) {
            set_err(err, "iqr: trellis span exceeds 16-row tile");
            return false;
        }
        return true;
    }

    if (rad::rad_enc_is(enc, "mix.mad1")) {
        const rad::RadEncPlane* mp = rad::rad_enc_plane(enc, "trellis.madg");
        const int b = unsigned_bits(cp.dtype);
        if (!out_form.rotated) {
            set_err(err, "iqr: mix.mad1 requires fwht128 transform");
            return false;
        }
        if (!mp || b < 2 || b > 6) {
            set_err(err, "iqr: mix.mad1 requires u2..u6 codes and trellis.madg plane");
            return false;
        }
        if (mp->kind != rad::kRadPlaneTable || mp->dtype != rad::kRadU32 || mp->extent[0] != 1 || mp->extent[1] != 2) {
            set_err(err, "iqr: invalid trellis.madg plane for mix.mad1");
            return false;
        }
        const int run_rows = static_cast<int>(mp->block[0]);
        const int L = static_cast<int>(mp->block[1]);
        const int lrun = log2_exact(run_rows);
        if (lrun < 4 || run_rows > 256 || L <= b || L > 16 || b * run_rows < L) {
            set_err(err, "iqr: unsupported mix.mad1 trellis parameters");
            return false;
        }
        out_form.kind = Kind::TrellisMad;
        out_form.bits = b;
        out_form.state_bits = L;
        out_form.run_rows = run_rows;
        if (trellis_span(L, b) > kTileRows) {
            set_err(err, "iqr: mix.mad1 trellis span exceeds 16-row tile");
            return false;
        }
        return true;
    }

    if (rad::rad_enc_is(enc, "i8")) {
        if (cp.dtype != rad::kRadI8 || sc != ScaleKind::Bf16Group128) {
            set_err(err, "iqr: mix i8 weights require i8 codes and bf16[1x128] scales");
            return false;
        }
        out_form.kind = Kind::SignedI8;
        out_form.bits = 8;
        out_form.state_bits = 0;
        out_form.run_rows = 0;
        return true;
    }

    if (!rad::rad_enc_is(enc, "affine")) {
        set_err(err, "iqr: unsupported encoding scheme");
        return false;
    }

    if (cp.dtype == rad::kRadI8) {
        if (sc != ScaleKind::Bf16Group128 && sc != ScaleKind::U8Group256RowBf16) {
            set_err(err, "iqr: i8 weights require bf16[1x128] or u8[1x256]*bf16[1x*] scales");
            return false;
        }
        out_form.kind = Kind::SignedI8;
        out_form.bits = 8;
        out_form.state_bits = 0;
        out_form.run_rows = 0;
        return true;
    }

    const int b = unsigned_bits(cp.dtype);
    if (b < 2 || b > 8) {
        set_err(err, "iqr: unsupported affine code width");
        return false;
    }
    if (const rad::RadEncPlane* zp = rad::rad_enc_plane(enc, "zero")) {
        if (sc != ScaleKind::Bf16Group128 || unsigned_bits(zp->dtype) == 0 || zp->block[0] != 1 ||
            zp->block[1] != kBlockK) {
            set_err(err, "iqr: unsupported zero plane");
            return false;
        }
        out_form.kind = Kind::Zero;
        out_form.bits = b;
        out_form.state_bits = 0;
        out_form.run_rows = 0;
        return true;
    }
    if (const rad::RadEncPlane* tp = rad::rad_enc_plane(enc, "table")) {
        if (sc != ScaleKind::Bf16Group128 || b > 7 || tp->kind != rad::kRadPlaneTable || tp->dtype != rad::kRadI8 ||
            tp->extent[0] != 1 || tp->extent[1] < 2 || tp->extent[1] > (int64_t{1} << b)) {
            set_err(err, "iqr: unsupported scalar table plane");
            return false;
        }
        out_form.kind = Kind::ScalarTable;
        out_form.bits = b;
        out_form.state_bits = 0;
        out_form.run_rows = 0;
        return true;
    }

    set_err(err, "iqr: unrecognized affine encoding");
    return false;
}

bool extract_canonical_planes(const rad::RadReader& reader, const rad::RadFileEntry& entry, Form& out_form,
                              int& out_rows, int& out_cols, CanonicalPlanes& out_planes, std::string* err) {
    out_planes = CanonicalPlanes{};
    const rad::RadEncoding& enc = reader.encoding(entry);
    if (!classify_encoding(enc, out_form, reader.family(), err)) return false;

    int64_t r64 = 0, c64 = 0;
    rad::rad_enc_view(entry.rank, entry.shape, r64, c64);
    if (r64 <= 0 || c64 <= 0 || r64 > (1ll << 30) || c64 > (1ll << 30)) {
        set_err(err, "iqr: weight dimensions out of range");
        return false;
    }
    out_rows = static_cast<int>(r64);
    out_cols = static_cast<int>(c64);

    const rad::RadFilePlane* p = nullptr;
    const rad::RadEncPlane* ep = nullptr;
    out_planes.codes = reader.find_plane(entry, "codes", &p, &ep);
    if (!out_planes.codes || !p) {
        set_err(err, "iqr: missing codes plane");
        return false;
    }
    out_planes.codes_bytes = static_cast<size_t>(p->bytes);

    out_planes.scale = reader.find_plane(entry, "scale", &p, &ep);
    if (!out_planes.scale || !p) {
        set_err(err, "iqr: missing scale plane");
        return false;
    }
    out_planes.scale_bytes = static_cast<size_t>(p->bytes);

    if (const uint8_t* s2 = reader.find_plane(entry, "scale.1", &p, &ep)) {
        out_planes.scale2 = s2;
        out_planes.scale2_bytes = static_cast<size_t>(p->bytes);
        out_planes.scale2_is_bf16 = (ep && ep->dtype == rad::kRadBf16);
    }
    if (const uint8_t* cf = reader.find_plane(entry, "scale.col", &p, &ep)) {
        out_planes.col_factor = reinterpret_cast<const float*>(cf);
        out_planes.col_factor_count = static_cast<size_t>(p->bytes) / sizeof(float);
    }
    if (const uint8_t* tr = reader.find_plane(entry, "trellis", &p, &ep)) {
        out_planes.table = reinterpret_cast<const int8_t*>(tr);
        out_planes.table_entries = static_cast<size_t>(p->bytes);
    } else if (const uint8_t* tb = reader.find_plane(entry, "table", &p, &ep)) {
        out_planes.table = reinterpret_cast<const int8_t*>(tb);
        out_planes.table_entries = static_cast<size_t>(p->bytes);
    }
    if (const uint8_t* mp = reader.find_plane(entry, "trellis.mad", &p, &ep)) {
        out_planes.mad = reinterpret_cast<const uint32_t*>(mp);
        uint32_t ab[2] = {};
        std::memcpy(ab, mp, sizeof(ab));
        out_form.mad_a = ab[0];
        out_form.mad_b = ab[1];
    } else if (const uint8_t* mg = reader.find_plane(entry, "trellis.madg", &p, &ep)) {
        const int g = (out_form.kind == Kind::TrellisMadG) ? out_form.g : 1;
        const size_t need_mad_bytes = static_cast<size_t>(g) * 2u * sizeof(uint32_t);
        if (!p || p->bytes < need_mad_bytes || (out_form.kind == Kind::TrellisMadG && p->bytes != need_mad_bytes)) {
            set_err(err, "iqr: trellis.madg plane size mismatch");
            return false;
        }
        out_planes.mad = reinterpret_cast<const uint32_t*>(mg);
        uint32_t ab[8] = {};
        std::memcpy(ab, mg, need_mad_bytes);
        out_form.mad_a = ab[0];
        out_form.mad_b = ab[1];
        for (size_t j = 0; j < 4; ++j) {
            const bool live = j < static_cast<size_t>(g);
            out_form.mad_a_g[j] = live ? ab[2u * j] : 0u;
            out_form.mad_b_g[j] = live ? ab[2u * j + 1u] : 0u;
        }
        if (out_form.is_mix_v2() && out_form.kind == Kind::TrellisMad && out_form.g == 1) {
            if (out_form.mad_a != kDefaultMadA || out_form.mad_b != kDefaultMadB) {
                set_err(err, "iqr v2: mix.mad1 requires default (A, B) constants");
                return false;
            }
        }
        if (out_form.kind == Kind::TrellisMadG) {
            const uint32_t n_states = 1u << static_cast<unsigned>(out_form.state_bits);
            for (int j = 0; j < g; ++j) {
                bool nonzero = false;
                for (uint32_t st = 0; st < n_states; ++st) {
                    if (mad_value(st, out_form.mad_a_g[j], out_form.mad_b_g[j]) != 0) {
                        nonzero = true;
                        break;
                    }
                }
                if (!nonzero) {
                    set_err(err, "iqr v2: mix.madg lane codebook cannot be all-zero");
                    return false;
                }
            }
        }
    }
    if (const uint8_t* zp = reader.find_plane(entry, "zero", &p, &ep)) {
        out_planes.zero = zp;
        out_planes.zero_bytes = static_cast<size_t>(p->bytes);
        out_planes.zero_bits = ep ? unsigned_bits(ep->dtype) : 8;
    }
    return true;
}

bool repack_weight(const Form& f, int rows, int cols, const CanonicalPlanes& src, uint8_t* dst_codes,
                   size_t dst_codes_bytes, uint8_t* dst_scale, size_t dst_scale_bytes, uint8_t* dst_scale2,
                   size_t dst_scale2_bytes, uint8_t* dst_aux, size_t dst_aux_bytes, std::string* err) {
    if (rows <= 0 || cols <= 0 || (cols % kBlockK) != 0 || !src.codes || !src.scale || !dst_codes || !dst_scale) {
        set_err(err, "iqr repack: invalid arguments or shape");
        return false;
    }
    if (f.kind != Kind::SignedI8 && (rows % kTileRows) != 0) {
        set_err(err, "iqr repack: sub-byte weight rows must be a multiple of 16");
        return false;
    }
    if (is_trellis(f.kind) && (f.run_rows < kTileRows || (rows % f.run_rows) != 0)) {
        set_err(err, "iqr repack: trellis rows must be a multiple of run_rows");
        return false;
    }
    if (f.scale == ScaleKind::U8Group256RowBf16 && (cols % 256) != 0) {
        set_err(err, "iqr repack: group=256 requires cols % 256 == 0");
        return false;
    }
    if (f.is_mix_v2()) {
        if (f.fwht_block > 0 && (cols % f.fwht_block) != 0) {
            set_err(err, "iqr v2 repack: cols must be divisible by fwht_block");
            return false;
        }
        if (f.kind == Kind::SignedI8 && (rows % kTileRows) != 0) {
            set_err(err, "iqr v2 repack: quantized weight rows must be a multiple of 16");
            return false;
        }
    }

    const size_t need_codes = repacked_codes_bytes(f, rows, cols);
    const size_t need_scale = repacked_scale_bytes(f, rows, cols);
    const size_t need_scale2 = repacked_scale2_bytes(f, rows, cols);
    const size_t need_aux = repacked_aux_bytes(f, rows, cols);
    if (dst_codes_bytes < need_codes || dst_scale_bytes < need_scale) {
        set_err(err, "iqr repack: destination buffer too small");
        return false;
    }
    if (need_scale2 > 0 && dst_scale2 != nullptr && dst_scale2_bytes < need_scale2) {
        set_err(err, "iqr repack: scale2 buffer too small");
        return false;
    }
    if (need_aux > 0 && (!dst_aux || dst_aux_bytes < need_aux)) {
        set_err(err, "iqr repack: aux buffer missing or too small");
        return false;
    }

    std::memset(dst_codes, 0, need_codes);
    std::memset(dst_scale, 0, need_scale);
    if (dst_scale2 && need_scale2 > 0) std::memset(dst_scale2, 0, need_scale2);
    if (dst_aux && need_aux > 0) std::memset(dst_aux, 0, need_aux);

    const int nkb = cols / kBlockK;

    if (f.kind == Kind::SignedI8) {
        const size_t nbytes = static_cast<size_t>(rows) * static_cast<size_t>(cols);
        if (src.codes_bytes < nbytes) {
            set_err(err, "iqr repack: i8 codes buffer too short");
            return false;
        }
        if (f.is_mix_v2()) {
            const auto* qsrc = reinterpret_cast<const int8_t*>(src.codes);
            for (size_t i = 0; i < nbytes; ++i) {
                if (qsrc[i] == -128) {
                    set_err(err, "iqr v2 repack: i8 codes must lie in [-127, 127]");
                    return false;
                }
            }
        }
        std::memcpy(dst_codes, src.codes, nbytes);
    } else if (f.kind == Kind::TrellisMadG) {
        if (!madg_recipe_valid(f.g, f.bits, f.state_bits, f.run_rows)) {
            set_err(err, "iqr v2 repack: unsupported mix.madg tuple");
            return false;
        }
        const uint32_t n_states = 1u << static_cast<unsigned>(f.state_bits);
        for (int j = 0; j < f.g; ++j) {
            bool nonzero = false;
            for (uint32_t st = 0; st < n_states; ++st) {
                if (mad_value(st, f.mad_a_g[j], f.mad_b_g[j]) != 0) {
                    nonzero = true;
                    break;
                }
            }
            if (!nonzero) {
                set_err(err, "iqr v2 repack: mix.madg lane codebook cannot be all-zero");
                return false;
            }
        }
        const int g = f.g;
        const int k = f.bits;
        const int steps_per_tile = kTileRows / g;
        const size_t step_block_bytes = static_cast<size_t>(kBlockK / 8) * static_cast<size_t>(k);  // 16 * k
        const size_t tile_stride = madg_tile_bytes(g, k);
        const size_t code_row_bytes = static_cast<size_t>(nkb) * step_block_bytes;
        const int n_steps = rows / g;
        if (src.codes_bytes < static_cast<size_t>(n_steps) * code_row_bytes) {
            set_err(err, "iqr v2 repack: mix.madg canonical codes buffer too short");
            return false;
        }
        const int ntiles = rows / kTileRows;
        for (int rt = 0; rt < ntiles; ++rt) {
            for (int kb = 0; kb < nkb; ++kb) {
                uint8_t* dst_tile =
                    dst_codes + (static_cast<size_t>(rt) * static_cast<size_t>(nkb) + static_cast<size_t>(kb)) *
                                    tile_stride;
                for (int s = 0; s < steps_per_tile; ++s) {
                    const size_t step_idx =
                        static_cast<size_t>(rt) * static_cast<size_t>(steps_per_tile) + static_cast<size_t>(s);
                    const uint8_t* src_step =
                        src.codes + step_idx * code_row_bytes + static_cast<size_t>(kb) * step_block_bytes;
                    std::memcpy(dst_tile + static_cast<size_t>(s) * step_block_bytes, src_step, step_block_bytes);
                }
            }
        }
    } else {
        const int B = f.bits;
        const int64_t code_row_bytes = (static_cast<int64_t>(cols) * B + 7) / 8;
        if (src.codes_bytes < static_cast<size_t>(rows) * static_cast<size_t>(code_row_bytes)) {
            set_err(err, "iqr repack: canonical codes buffer too short");
            return false;
        }
        const int ntiles = rows / kTileRows;
        const int nd = 2 * B;
        auto* dst_u32 = reinterpret_cast<uint32_t*>(dst_codes);
        const int udw = unit_dwords(B);

        for (int rt = 0; rt < ntiles; ++rt) {
            for (int kb = 0; kb < nkb; ++kb) {
                uint32_t* unit = dst_u32 + (static_cast<size_t>(rt) * static_cast<size_t>(nkb) +
                                            static_cast<size_t>(kb)) *
                                               static_cast<size_t>(udw);
                for (int lane = 0; lane < kLanesPerUnit; ++lane) {
                    uint32_t d[16] = {};
                    const int k0 = kb * kBlockK + 4 * lane;
                    if (is_trellis(f.kind)) {
                        for (int e = 0; e < 4; ++e) {
                            for (int q = 0; q < kTileRows; ++q) {
                                const int r = rt * kTileRows + (kTileRows - 1 - q);
                                const uint32_t code =
                                    get_bits(src.codes + static_cast<size_t>(r) * static_cast<size_t>(code_row_bytes),
                                             static_cast<int64_t>(k0 + e) * B, B);
                                const int bit = (e * kTileRows + q) * B;
                                const int wi = bit >> 5;
                                const int sh = bit & 31;
                                d[wi] |= code << sh;
                                if (sh > 0 && sh + B > 32) d[wi + 1] |= code >> (32 - sh);
                            }
                        }
                    } else {
                        for (int q = 0; q < kTileRows; ++q) {
                            const int r = rt * kTileRows + q;
                            for (int e = 0; e < 4; ++e) {
                                const uint32_t code =
                                    get_bits(src.codes + static_cast<size_t>(r) * static_cast<size_t>(code_row_bytes),
                                             static_cast<int64_t>(k0 + e) * B, B);
                                const int bit = (q * 4 + e) * B;
                                const int wi = bit >> 5;
                                const int sh = bit & 31;
                                d[wi] |= code << sh;
                                if (sh > 0 && sh + B > 32) d[wi + 1] |= code >> (32 - sh);
                            }
                        }
                    }
                    for (int dw = 0; dw < nd; ++dw) {
                        unit[unit_dword_index(B, lane, dw)] = d[dw];
                    }
                }
            }
        }
    }

    // Repack scales
    if (f.scale == ScaleKind::RowF32) {
        if (src.scale_bytes < static_cast<size_t>(rows) * sizeof(float)) {
            set_err(err, "iqr repack: RowF32 scale buffer too short");
            return false;
        }
        if (f.is_mix_v2()) {
            const auto* rs = reinterpret_cast<const float*>(src.scale);
            for (int r = 0; r < rows; ++r) {
                const float v = rs[r];
                if (!std::isfinite(v) || v < 0.0f || !std::isfinite(127.0f * v)) {
                    set_err(err, "iqr v2 repack: RowF32 scale must be finite, nonnegative, and 127*s finite");
                    return false;
                }
            }
        }
        std::memcpy(dst_scale, src.scale, static_cast<size_t>(rows) * sizeof(float));
        if (dst_scale2 && need_scale2 > 0) {
            auto* cf = reinterpret_cast<float*>(dst_scale2);
            for (int kb = 0; kb < nkb; ++kb) {
                cf[kb] = (src.col_factor && static_cast<size_t>(kb) < src.col_factor_count) ? src.col_factor[kb] : 1.0f;
            }
        }
    } else if (f.scale == ScaleKind::Bf16Group128) {
        const size_t nbytes = static_cast<size_t>(rows) * static_cast<size_t>(nkb) * sizeof(uint16_t);
        if (src.scale_bytes < nbytes) {
            set_err(err, "iqr repack: bf16 scale buffer too short");
            return false;
        }
        if (f.is_mix_v2()) {
            const auto* s_in = reinterpret_cast<const uint16_t*>(src.scale);
            const size_t n_el = static_cast<size_t>(rows) * static_cast<size_t>(nkb);
            for (size_t i = 0; i < n_el; ++i) {
                const float sw = f32_from_bf16(s_in[i]);
                if (!std::isfinite(sw) || sw < 0.0f || !std::isfinite(127.0f * sw)) {
                    set_err(err, "iqr v2 repack: bf16 scale must be finite, nonnegative, and 127*s finite");
                    return false;
                }
            }
        }
        if (f.kind == Kind::SignedI8) {
            std::memcpy(dst_scale, src.scale, nbytes);
        } else {
            const auto* s_in = reinterpret_cast<const uint16_t*>(src.scale);
            auto* s_out = reinterpret_cast<uint16_t*>(dst_scale);
            for (int r = 0; r < rows; ++r) {
                for (int kb = 0; kb < nkb; ++kb) {
                    s_out[tile_major_index(r, kb, nkb)] =
                        s_in[static_cast<size_t>(r) * static_cast<size_t>(nkb) + static_cast<size_t>(kb)];
                }
            }
        }
    } else if (f.scale == ScaleKind::E4m3Group128TensorF32 || f.scale == ScaleKind::E4m3Group128RowF32) {
        const size_t nbytes = static_cast<size_t>(rows) * static_cast<size_t>(nkb);
        if (src.scale_bytes < nbytes || !src.scale2) {
            set_err(err, "iqr repack: e4m3 scale or scale.1 missing");
            return false;
        }
        const int n2 = (f.scale == ScaleKind::E4m3Group128RowF32) ? rows : 1;
        if (f.is_mix_v2()) {
            if (src.scale2_is_bf16 || src.scale2_bytes < static_cast<size_t>(n2) * sizeof(float)) {
                set_err(err, "iqr v2 repack: e4m3 scale.1 must be f32[N]");
                return false;
            }
            for (int r = 0; r < rows; ++r) {
                const float row_s = load_scale2_f32(src.scale2, false, (f.scale == ScaleKind::E4m3Group128RowF32) ? r : 0);
                if (!std::isfinite(row_s) || row_s < 0.0f) {
                    set_err(err, "iqr v2 repack: e4m3 row scale must be finite and nonnegative");
                    return false;
                }
                for (int kb = 0; kb < nkb; ++kb) {
                    const uint8_t eb = src.scale[static_cast<size_t>(r) * static_cast<size_t>(nkb) + static_cast<size_t>(kb)];
                    if ((eb & 0x80u) != 0u || eb == 0x7Fu) {
                        set_err(err, "iqr v2 repack: e4m3 byte must be unsigned non-NaN (0x00..0x7E)");
                        return false;
                    }
                    const float eff = f32_from_bf16(bf16_from_f32(row_s * f32_from_fp8_e4m3(eb)));
                    if (!std::isfinite(eff) || eff < 0.0f || !std::isfinite(127.0f * eff)) {
                        set_err(err, "iqr v2 repack: effective e4m3 scale overflows or is non-finite");
                        return false;
                    }
                }
            }
        }
        for (int r = 0; r < rows; ++r) {
            for (int kb = 0; kb < nkb; ++kb) {
                dst_scale[tile_major_index(r, kb, nkb)] =
                    src.scale[static_cast<size_t>(r) * static_cast<size_t>(nkb) + static_cast<size_t>(kb)];
            }
        }
        if (dst_scale2) {
            auto* s2 = reinterpret_cast<float*>(dst_scale2);
            for (int r = 0; r < n2; ++r) s2[r] = load_scale2_f32(src.scale2, src.scale2_is_bf16, r);
        }
    } else if (f.scale == ScaleKind::U8Group256RowBf16) {
        const size_t nbytes = static_cast<size_t>(rows) * static_cast<size_t>(cols / 256);
        if (src.scale_bytes < nbytes || !src.scale2 || src.scale2_bytes < static_cast<size_t>(rows) * sizeof(uint16_t)) {
            set_err(err, "iqr repack: u8 group=256 scale or scale.1 missing");
            return false;
        }
        std::memcpy(dst_scale, src.scale, nbytes);
        if (dst_scale2) std::memcpy(dst_scale2, src.scale2, static_cast<size_t>(rows) * sizeof(uint16_t));
    }

    // Validate trellis.mad consistency if table is provided
    if (f.kind == Kind::TrellisMad && src.table != nullptr) {
        const size_t states = size_t{1} << static_cast<unsigned>(f.state_bits);
        if (src.table_entries < states) {
            set_err(err, "iqr repack: trellis table shorter than 2^L");
            return false;
        }
        for (size_t st = 0; st < states; ++st) {
            if (mad_value(static_cast<uint32_t>(st), f.mad_a, f.mad_b) != src.table[st]) {
                set_err(err, "iqr repack: trellis table disagrees with trellis.mad constants");
                return false;
            }
        }
    }

    // Repack aux (LUT / zero)
    if (f.kind == Kind::TrellisLut || f.kind == Kind::ScalarTable) {
        if (!src.table || src.table_entries == 0) {
            set_err(err, "iqr repack: missing codebook table");
            return false;
        }
        if (f.is_mix_v2() && f.kind == Kind::TrellisLut) {
            const size_t states = size_t{1} << static_cast<unsigned>(f.state_bits);
            if (src.table_entries < states) {
                set_err(err, "iqr v2 repack: trellis LUT table shorter than 2^L");
                return false;
            }
            bool any_nonzero = false;
            for (size_t st = 0; st < states; ++st) {
                if (src.table[st] == -128) {
                    set_err(err, "iqr v2 repack: trellis LUT entries must lie in [-127, 127]");
                    return false;
                }
                if (src.table[st] != 0) any_nonzero = true;
            }
            if (!any_nonzero) {
                set_err(err, "iqr v2 repack: trellis LUT cannot be all-zero");
                return false;
            }
        }
        const size_t copy_n = std::min(src.table_entries, need_aux);
        std::memcpy(dst_aux, src.table, copy_n);
    } else if (f.kind == Kind::Zero) {
        if (!dst_aux || !src.zero || src.zero_bits <= 0) {
            set_err(err, "iqr repack: missing zero plane");
            return false;
        }
        const int64_t zrb = (static_cast<int64_t>(nkb) * src.zero_bits + 7) / 8;
        for (int r = 0; r < rows; ++r) {
            const uint8_t* zrow = src.zero + static_cast<size_t>(r) * static_cast<size_t>(zrb);
            for (int kb = 0; kb < nkb; ++kb) {
                dst_aux[tile_major_index(r, kb, nkb)] =
                    static_cast<uint8_t>(get_bits(zrow, static_cast<int64_t>(kb) * src.zero_bits, src.zero_bits));
            }
        }
    }
    return true;
}

bool unrepack_weight(const Form& f, int rows, int cols, const uint8_t* src_codes, size_t src_codes_bytes,
                     const uint8_t* src_scale, size_t src_scale_bytes, const uint8_t* src_scale2,
                     size_t src_scale2_bytes, const uint8_t* src_aux, size_t src_aux_bytes, uint8_t* dst_codes,
                     size_t dst_codes_bytes, uint8_t* dst_scale, size_t dst_scale_bytes, uint8_t* dst_scale2,
                     size_t dst_scale2_bytes, bool dst_scale2_is_bf16, uint8_t* dst_aux, size_t dst_aux_bytes,
                     int dst_zero_bits, std::string* err) {
    if (rows <= 0 || cols <= 0 || (cols % kBlockK) != 0 || !src_codes || !src_scale || !dst_codes || !dst_scale) {
        set_err(err, "iqr unrepack: invalid arguments");
        return false;
    }
    if (src_codes_bytes < repacked_codes_bytes(f, rows, cols) ||
        src_scale_bytes < repacked_scale_bytes(f, rows, cols)) {
        set_err(err, "iqr unrepack: source buffer too small");
        return false;
    }
    const int nkb = cols / kBlockK;

    if (f.kind == Kind::SignedI8) {
        const size_t nbytes = static_cast<size_t>(rows) * static_cast<size_t>(cols);
        if (dst_codes_bytes < nbytes) {
            set_err(err, "iqr unrepack: dst_codes too small");
            return false;
        }
        std::memcpy(dst_codes, src_codes, nbytes);
    } else if (f.kind == Kind::TrellisMadG) {
        if (!madg_recipe_valid(f.g, f.bits, f.state_bits, f.run_rows)) {
            set_err(err, "iqr unrepack: unsupported mix.madg tuple");
            return false;
        }
        const int g = f.g;
        const int k = f.bits;
        const int steps_per_tile = kTileRows / g;
        const size_t step_block_bytes = static_cast<size_t>(kBlockK / 8) * static_cast<size_t>(k);
        const size_t tile_stride = madg_tile_bytes(g, k);
        const size_t code_row_bytes = static_cast<size_t>(nkb) * step_block_bytes;
        const size_t need_dst = static_cast<size_t>(rows / g) * code_row_bytes;
        if (dst_codes_bytes < need_dst) {
            set_err(err, "iqr unrepack: dst_codes too small for mix.madg");
            return false;
        }
        const int ntiles = rows / kTileRows;
        for (int rt = 0; rt < ntiles; ++rt) {
            for (int kb = 0; kb < nkb; ++kb) {
                const uint8_t* src_tile =
                    src_codes + (static_cast<size_t>(rt) * static_cast<size_t>(nkb) + static_cast<size_t>(kb)) *
                                    tile_stride;
                for (int s = 0; s < steps_per_tile; ++s) {
                    const size_t step_idx =
                        static_cast<size_t>(rt) * static_cast<size_t>(steps_per_tile) + static_cast<size_t>(s);
                    uint8_t* dst_step =
                        dst_codes + step_idx * code_row_bytes + static_cast<size_t>(kb) * step_block_bytes;
                    std::memcpy(dst_step, src_tile + static_cast<size_t>(s) * step_block_bytes, step_block_bytes);
                }
            }
        }
    } else {
        const int B = f.bits;
        const int64_t code_row_bytes = (static_cast<int64_t>(cols) * B + 7) / 8;
        const size_t need_dst = static_cast<size_t>(rows) * static_cast<size_t>(code_row_bytes);
        if (dst_codes_bytes < need_dst) {
            set_err(err, "iqr unrepack: dst_codes too small");
            return false;
        }
        std::memset(dst_codes, 0, need_dst);
        const int ntiles = rows / kTileRows;
        const int nd = 2 * B;
        const auto* src_u32 = reinterpret_cast<const uint32_t*>(src_codes);
        const int udw = unit_dwords(B);

        for (int rt = 0; rt < ntiles; ++rt) {
            for (int kb = 0; kb < nkb; ++kb) {
                const uint32_t* unit = src_u32 + (static_cast<size_t>(rt) * static_cast<size_t>(nkb) +
                                                  static_cast<size_t>(kb)) *
                                                     static_cast<size_t>(udw);
                for (int lane = 0; lane < kLanesPerUnit; ++lane) {
                    uint32_t d[16] = {};
                    for (int dw = 0; dw < nd; ++dw) d[dw] = unit[unit_dword_index(B, lane, dw)];
                    const int k0 = kb * kBlockK + 4 * lane;
                    if (is_trellis(f.kind)) {
                        for (int e = 0; e < 4; ++e) {
                            for (int q = 0; q < kTileRows; ++q) {
                                const int r = rt * kTileRows + (kTileRows - 1 - q);
                                const uint32_t code = read_stream_bits(d, nd, (e * kTileRows + q) * B, B);
                                put_bits(dst_codes + static_cast<size_t>(r) * static_cast<size_t>(code_row_bytes),
                                         static_cast<int64_t>(k0 + e) * B, code, B);
                            }
                        }
                    } else {
                        for (int q = 0; q < kTileRows; ++q) {
                            const int r = rt * kTileRows + q;
                            for (int e = 0; e < 4; ++e) {
                                const uint32_t code = read_stream_bits(d, nd, (q * 4 + e) * B, B);
                                put_bits(dst_codes + static_cast<size_t>(r) * static_cast<size_t>(code_row_bytes),
                                         static_cast<int64_t>(k0 + e) * B, code, B);
                            }
                        }
                    }
                }
            }
        }
    }

    if (f.scale == ScaleKind::RowF32) {
        const size_t nbytes = static_cast<size_t>(rows) * sizeof(float);
        if (dst_scale_bytes < nbytes) return false;
        std::memcpy(dst_scale, src_scale, nbytes);
        if (dst_scale2 && src_scale2 && src_scale2_bytes >= static_cast<size_t>(nkb) * sizeof(float) &&
            dst_scale2_bytes >= static_cast<size_t>(nkb) * sizeof(float)) {
            std::memcpy(dst_scale2, src_scale2, static_cast<size_t>(nkb) * sizeof(float));
        }
    } else if (f.scale == ScaleKind::Bf16Group128) {
        const size_t nbytes = static_cast<size_t>(rows) * static_cast<size_t>(nkb) * sizeof(uint16_t);
        if (dst_scale_bytes < nbytes) return false;
        if (f.kind == Kind::SignedI8) {
            std::memcpy(dst_scale, src_scale, nbytes);
        } else {
            const auto* s_in = reinterpret_cast<const uint16_t*>(src_scale);
            auto* s_out = reinterpret_cast<uint16_t*>(dst_scale);
            for (int r = 0; r < rows; ++r) {
                for (int kb = 0; kb < nkb; ++kb) {
                    s_out[static_cast<size_t>(r) * static_cast<size_t>(nkb) + static_cast<size_t>(kb)] =
                        s_in[tile_major_index(r, kb, nkb)];
                }
            }
        }
    } else if (f.scale == ScaleKind::E4m3Group128TensorF32 || f.scale == ScaleKind::E4m3Group128RowF32) {
        const size_t nbytes = static_cast<size_t>(rows) * static_cast<size_t>(nkb);
        if (dst_scale_bytes < nbytes) return false;
        for (int r = 0; r < rows; ++r) {
            for (int kb = 0; kb < nkb; ++kb) {
                dst_scale[static_cast<size_t>(r) * static_cast<size_t>(nkb) + static_cast<size_t>(kb)] =
                    src_scale[tile_major_index(r, kb, nkb)];
            }
        }
        if (dst_scale2 && src_scale2) {
            const int n2 = (f.scale == ScaleKind::E4m3Group128RowF32) ? rows : 1;
            const auto* s2 = reinterpret_cast<const float*>(src_scale2);
            if (dst_scale2_is_bf16) {
                if (dst_scale2_bytes < static_cast<size_t>(n2) * sizeof(uint16_t)) return false;
                auto* out = reinterpret_cast<uint16_t*>(dst_scale2);
                for (int r = 0; r < n2; ++r) out[r] = bf16_from_f32(s2[r]);
            } else {
                if (dst_scale2_bytes < static_cast<size_t>(n2) * sizeof(float)) return false;
                std::memcpy(dst_scale2, s2, static_cast<size_t>(n2) * sizeof(float));
            }
        }
    } else if (f.scale == ScaleKind::U8Group256RowBf16) {
        const size_t nbytes = static_cast<size_t>(rows) * static_cast<size_t>(cols / 256);
        if (dst_scale_bytes < nbytes) return false;
        std::memcpy(dst_scale, src_scale, nbytes);
        if (dst_scale2 && src_scale2 && dst_scale2_bytes >= static_cast<size_t>(rows) * sizeof(uint16_t)) {
            std::memcpy(dst_scale2, src_scale2, static_cast<size_t>(rows) * sizeof(uint16_t));
        }
    }

    if (dst_aux) {
        if (f.kind == Kind::TrellisMad) {
            const size_t states = size_t{1} << static_cast<unsigned>(f.state_bits);
            if (dst_aux_bytes < states) return false;
            auto* out = reinterpret_cast<int8_t*>(dst_aux);
            for (size_t st = 0; st < states; ++st) {
                out[st] = mad_value(static_cast<uint32_t>(st), f.mad_a, f.mad_b);
            }
        } else if ((f.kind == Kind::TrellisLut || f.kind == Kind::ScalarTable) && src_aux) {
            const size_t copy_n = std::min(dst_aux_bytes, src_aux_bytes);
            std::memcpy(dst_aux, src_aux, copy_n);
        } else if (f.kind == Kind::Zero && src_aux) {
            const int64_t zrb = (static_cast<int64_t>(nkb) * dst_zero_bits + 7) / 8;
            if (dst_aux_bytes < static_cast<size_t>(rows) * static_cast<size_t>(zrb)) return false;
            std::memset(dst_aux, 0, static_cast<size_t>(rows) * static_cast<size_t>(zrb));
            for (int r = 0; r < rows; ++r) {
                uint8_t* zrow = dst_aux + static_cast<size_t>(r) * static_cast<size_t>(zrb);
                for (int kb = 0; kb < nkb; ++kb) {
                    put_bits(zrow, static_cast<int64_t>(kb) * dst_zero_bits, src_aux[tile_major_index(r, kb, nkb)],
                             dst_zero_bits);
                }
            }
        }
    }
    return true;
}

namespace cpu {

#if STRATA_IQR_X86_SIMD
namespace {

STRATA_IQR_AVX2_FN inline void fwht128_regs_avx2(__m256 (&v)[16]) noexcept {
    const __m256 sign_odd = _mm256_setr_ps(0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f);
    const __m256 sign_hi2 = _mm256_setr_ps(0.0f, 0.0f, -0.0f, -0.0f, 0.0f, 0.0f, -0.0f, -0.0f);
    const __m256 sign_hi4 = _mm256_setr_ps(0.0f, 0.0f, 0.0f, 0.0f, -0.0f, -0.0f, -0.0f, -0.0f);
    for (int i = 0; i < 16; ++i) {
        __m256 x = v[i];
        // h = 1
        x = _mm256_add_ps(_mm256_moveldup_ps(x), _mm256_xor_ps(_mm256_movehdup_ps(x), sign_odd));
        // h = 2
        x = _mm256_add_ps(_mm256_shuffle_ps(x, x, 0x44), _mm256_xor_ps(_mm256_shuffle_ps(x, x, 0xEE), sign_hi2));
        // h = 4
        x = _mm256_add_ps(_mm256_permute2f128_ps(x, x, 0x00),
                          _mm256_xor_ps(_mm256_permute2f128_ps(x, x, 0x11), sign_hi4));
        v[i] = x;
    }
    // h = 8
    for (int i = 0; i < 16; i += 2) {
        const __m256 a = v[i];
        const __m256 b = v[i + 1];
        v[i] = _mm256_add_ps(a, b);
        v[i + 1] = _mm256_sub_ps(a, b);
    }
    // h = 16
    for (int i = 0; i < 16; i += 4) {
        for (int j = 0; j < 2; ++j) {
            const __m256 a = v[i + j];
            const __m256 b = v[i + j + 2];
            v[i + j] = _mm256_add_ps(a, b);
            v[i + j + 2] = _mm256_sub_ps(a, b);
        }
    }
    // h = 32
    for (int i = 0; i < 16; i += 8) {
        for (int j = 0; j < 4; ++j) {
            const __m256 a = v[i + j];
            const __m256 b = v[i + j + 4];
            v[i + j] = _mm256_add_ps(a, b);
            v[i + j + 4] = _mm256_sub_ps(a, b);
        }
    }
    // h = 64
    for (int j = 0; j < 8; ++j) {
        const __m256 a = v[j];
        const __m256 b = v[j + 8];
        v[j] = _mm256_add_ps(a, b);
        v[j + 8] = _mm256_sub_ps(a, b);
    }
}

STRATA_IQR_AVX2_FN void fwht128_inplace_avx2(float* x) noexcept {
    __m256 v[16];
    for (int i = 0; i < 16; ++i) v[i] = _mm256_loadu_ps(x + static_cast<size_t>(i) * 8);
    fwht128_regs_avx2(v);
    for (int i = 0; i < 16; ++i) _mm256_storeu_ps(x + static_cast<size_t>(i) * 8, v[i]);
}

STRATA_IQR_AVX2_FN inline float hmax_ymm_ps(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 m = _mm_max_ps(lo, hi);
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 0x55));
    return _mm_cvtss_f32(m);
}

STRATA_IQR_AVX2_FN inline __m128i quant16_f32_to_i8_avx2(__m256 a, __m256 b, __m256 vinv) noexcept {
    const __m256i vmin = _mm256_set1_epi32(-127);
    const __m256i vmax = _mm256_set1_epi32(127);
    const __m256i qa = _mm256_max_epi32(_mm256_min_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(a, vinv)), vmax), vmin);
    const __m256i qb = _mm256_max_epi32(_mm256_min_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(b, vinv)), vmax), vmin);
    __m256i p16 = _mm256_packs_epi32(qa, qb);
    p16 = _mm256_permute4x64_epi64(p16, 0xD8);
    const __m256i p8 = _mm256_packs_epi16(p16, p16);
    return _mm_unpacklo_epi64(_mm256_castsi256_si128(p8), _mm256_extracti128_si256(p8, 1));
}

template<bool BF16_IN>
STRATA_IQR_AVX2_FN inline void load_block128_avx2(const void* x, int64_t ldx, int m, int off,
                                                  __m256 (&dst)[16]) noexcept {
    if constexpr (BF16_IN) {
        const auto* xp = static_cast<const uint16_t*>(x) + static_cast<size_t>(m) * static_cast<size_t>(ldx) + off;
        for (int i = 0; i < 16; ++i) {
            const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xp + static_cast<size_t>(i) * 8));
            dst[i] = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16));
        }
    } else {
        const auto* xp = static_cast<const float*>(x) + static_cast<size_t>(m) * static_cast<size_t>(ldx) + off;
        for (int i = 0; i < 16; ++i) dst[i] = _mm256_loadu_ps(xp + static_cast<size_t>(i) * 8);
    }
}

template<bool BF16_IN>
STRATA_IQR_AVX2_FN void had_quant_act_i8_grouped_avx2(const void* x, int64_t ldx, int M, int K, int8_t* q, float* s,
                                                      bool g256) noexcept {
    const int grp = g256 ? 256 : kBlockK;
    const int ngrp = K / grp;
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    for (int m = 0; m < M; ++m) {
        int8_t* qr = q + static_cast<size_t>(m) * static_cast<size_t>(K);
        float* sr = s + static_cast<size_t>(m) * static_cast<size_t>(ngrp);
        for (int g = 0; g < ngrp; ++g) {
            const int base = g * grp;
            __m256 v0[16];
            __m256 v1[16];
            load_block128_avx2<BF16_IN>(x, ldx, m, base, v0);
            fwht128_regs_avx2(v0);
            __m256 am = _mm256_setzero_ps();
            for (int i = 0; i < 16; ++i) am = _mm256_max_ps(am, _mm256_and_ps(v0[i], abs_mask));
            if (g256) {
                load_block128_avx2<BF16_IN>(x, ldx, m, base + kBlockK, v1);
                fwht128_regs_avx2(v1);
                for (int i = 0; i < 16; ++i) am = _mm256_max_ps(am, _mm256_and_ps(v1[i], abs_mask));
            }
            const float amax = hmax_ymm_ps(am);
            const float sc = amax > 0.0f ? amax * (1.0f / 127.0f) : 1.0f;
            const float inv = amax > 0.0f ? 1.0f / sc : 0.0f;
            sr[g] = sc;
            const __m256 vinv = _mm256_set1_ps(inv);
            for (int i = 0; i < 16; i += 2) {
                _mm_storeu_si128(reinterpret_cast<__m128i*>(qr + base + static_cast<size_t>(i) * 8),
                                 quant16_f32_to_i8_avx2(v0[i], v0[i + 1], vinv));
            }
            if (g256) {
                for (int i = 0; i < 16; i += 2) {
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(qr + base + kBlockK + static_cast<size_t>(i) * 8),
                                     quant16_f32_to_i8_avx2(v1[i], v1[i + 1], vinv));
                }
            }
        }
    }
}

STRATA_IQR_AVX2_FN void fwht_inplace_avx2(float* x, int B) noexcept {
    for (int base = 0; base < B; base += kBlockK) {
        fwht128_inplace_avx2(x + base);
    }
    for (int h = kBlockK; h < B; h <<= 1) {
        for (int i = 0; i < B; i += 2 * h) {
            for (int j = 0; j < h; j += 8) {
                const __m256 a = _mm256_loadu_ps(x + i + j);
                const __m256 b = _mm256_loadu_ps(x + i + j + h);
                _mm256_storeu_ps(x + i + j, _mm256_add_ps(a, b));
                _mm256_storeu_ps(x + i + j + h, _mm256_sub_ps(a, b));
            }
        }
    }
}

STRATA_IQR_AVX2_FN inline __m128i quant16_f32_div_to_i8_avx2(__m256 a, __m256 b, __m256 vsx) noexcept {
    const __m256i vmin = _mm256_set1_epi32(-127);
    const __m256i vmax = _mm256_set1_epi32(127);
    const __m256i qa = _mm256_max_epi32(_mm256_min_epi32(_mm256_cvtps_epi32(_mm256_div_ps(a, vsx)), vmax), vmin);
    const __m256i qb = _mm256_max_epi32(_mm256_min_epi32(_mm256_cvtps_epi32(_mm256_div_ps(b, vsx)), vmax), vmin);
    __m256i p16 = _mm256_packs_epi32(qa, qb);
    p16 = _mm256_permute4x64_epi64(p16, 0xD8);
    const __m256i p8 = _mm256_packs_epi16(p16, p16);
    return _mm_unpacklo_epi64(_mm256_castsi256_si128(p8), _mm256_extracti128_si256(p8, 1));
}

template<bool BF16_IN>
STRATA_IQR_AVX2_FN inline __m256 load8_f32_avx2(const void* xr, int col) noexcept {
    if constexpr (BF16_IN) {
        const auto* xp = static_cast<const uint16_t*>(xr) + col;
        return _mm256_castsi256_ps(
            _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xp))), 16));
    } else {
        return _mm256_loadu_ps(static_cast<const float*>(xr) + col);
    }
}

template<bool BF16_IN>
STRATA_IQR_AVX2_FN void had_quant_act_v2_i8_avx2(const void* x, int64_t ldx, int M, int K, int fwht_block,
                                                 const float* smooth_inv, const uint8_t* sign_u8, int8_t* q,
                                                 float* s) {
    constexpr float kInv127 = 1.0f / 127.0f;
    if (fwht_block != 0 && fwht_block != 128 && fwht_block != 256 && fwht_block != 512) {
        throw std::invalid_argument("iqr::cpu::had_quant_act_v2_i8: unsupported fwht_block");
    }
    if (K <= 0 || (K % kBlockK) != 0 || (fwht_block > 0 && (K % fwht_block) != 0)) {
        throw std::invalid_argument("iqr::cpu::had_quant_act_v2_i8: invalid K for fwht_block");
    }
    const int ngrp = K / kBlockK;
    const __m256i exp_mask = _mm256_set1_epi32(0x7F800000);
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256i vbits = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    const size_t row_bytes = static_cast<size_t>(ldx) * (BF16_IN ? sizeof(uint16_t) : sizeof(float));

    if (fwht_block == 0) {
        alignas(32) float buf[kBlockK];
        for (int m = 0; m < M; ++m) {
            const void* xr = static_cast<const uint8_t*>(x) + static_cast<size_t>(m) * row_bytes;
            int8_t* qr = q + static_cast<size_t>(m) * static_cast<size_t>(K);
            float* sr = s + static_cast<size_t>(m) * static_cast<size_t>(ngrp);
            for (int g = 0; g < ngrp; ++g) {
                const int base = g * kBlockK;
                __m256 am = _mm256_setzero_ps();
                __m256i nonfin = _mm256_setzero_si256();
                for (int i = 0; i < kBlockK; i += 8) {
                    const __m256 v = load8_f32_avx2<BF16_IN>(xr, base + i);
                    nonfin = _mm256_or_si256(
                        nonfin, _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(v), exp_mask), exp_mask));
                    am = _mm256_max_ps(am, _mm256_and_ps(v, abs_mask));
                    _mm256_store_ps(buf + i, v);
                }
                if (!_mm256_testz_si256(nonfin, nonfin)) {
                    throw std::runtime_error("iqr::cpu::had_quant_act_v2_i8: non-finite input");
                }
                const float sx = hmax_ymm_ps(am) * kInv127;
                if (sx == 0.0f) {
                    sr[g] = 0.0f;
                    std::memset(qr + base, 0, kBlockK);
                } else {
                    sr[g] = sx;
                    const __m256 vsx = _mm256_set1_ps(sx);
                    for (int i = 0; i < kBlockK; i += 16) {
                        _mm_storeu_si128(
                            reinterpret_cast<__m128i*>(qr + base + i),
                            quant16_f32_div_to_i8_avx2(_mm256_load_ps(buf + i), _mm256_load_ps(buf + i + 8), vsx));
                    }
                }
            }
        }
        return;
    }

    const float inv_sqrt_b = 1.0f / std::sqrt(static_cast<float>(fwht_block));
    const __m256 vinv_sqrt = _mm256_set1_ps(inv_sqrt_b);
    const int nblk = K / fwht_block;
    const int grps_per_blk = fwht_block / kBlockK;
    alignas(32) float buf[512];
    for (int m = 0; m < M; ++m) {
        const void* xr = static_cast<const uint8_t*>(x) + static_cast<size_t>(m) * row_bytes;
        int8_t* qr = q + static_cast<size_t>(m) * static_cast<size_t>(K);
        float* sr = s + static_cast<size_t>(m) * static_cast<size_t>(ngrp);
        for (int blk = 0; blk < nblk; ++blk) {
            const int bbase = blk * fwht_block;
            __m256i nonfin = _mm256_setzero_si256();
            for (int i = 0; i < fwht_block; i += 8) {
                const int col = bbase + i;
                __m256 v = load8_f32_avx2<BF16_IN>(xr, col);
                nonfin = _mm256_or_si256(
                    nonfin, _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(v), exp_mask), exp_mask));
                if (smooth_inv != nullptr) v = _mm256_mul_ps(v, _mm256_loadu_ps(smooth_inv + col));
                if (sign_u8 != nullptr) {
                    const uint8_t sb = sign_u8[col >> 3];
                    const __m256i sm = _mm256_slli_epi32(
                        _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32(static_cast<int>(sb)), vbits), vbits),
                        31);
                    v = _mm256_xor_ps(v, _mm256_castsi256_ps(sm));
                }
                _mm256_store_ps(buf + i, v);
            }
            if (!_mm256_testz_si256(nonfin, nonfin)) {
                throw std::runtime_error("iqr::cpu::had_quant_act_v2_i8: non-finite input");
            }
            fwht_inplace_avx2(buf, fwht_block);
            __m256i out_nonfin = _mm256_setzero_si256();
            for (int sg = 0; sg < grps_per_blk; ++sg) {
                const int g = blk * grps_per_blk + sg;
                const int off = sg * kBlockK;
                const int col0 = bbase + off;
                __m256 am = _mm256_setzero_ps();
                for (int i = 0; i < kBlockK; i += 8) {
                    const __m256 v = _mm256_mul_ps(_mm256_load_ps(buf + off + i), vinv_sqrt);
                    out_nonfin = _mm256_or_si256(
                        out_nonfin, _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(v), exp_mask), exp_mask));
                    am = _mm256_max_ps(am, _mm256_and_ps(v, abs_mask));
                    _mm256_store_ps(buf + off + i, v);
                }
                if (!_mm256_testz_si256(out_nonfin, out_nonfin)) {
                    throw std::runtime_error("iqr::cpu::had_quant_act_v2_i8: non-finite transform output");
                }
                const float sx = hmax_ymm_ps(am) * kInv127;
                if (sx == 0.0f) {
                    sr[g] = 0.0f;
                    std::memset(qr + col0, 0, kBlockK);
                } else {
                    sr[g] = sx;
                    const __m256 vsx = _mm256_set1_ps(sx);
                    for (int i = 0; i < kBlockK; i += 16) {
                        _mm_storeu_si128(
                            reinterpret_cast<__m128i*>(qr + col0 + i),
                            quant16_f32_div_to_i8_avx2(_mm256_load_ps(buf + off + i),
                                                       _mm256_load_ps(buf + off + i + 8), vsx));
                    }
                }
            }
        }
    }
}

}  // namespace
#endif

void fwht128_inplace(float* x) noexcept {
#if STRATA_IQR_X86_SIMD
    if (strata::kernels::cpu::cpu_avx2_ok()) {
        fwht128_inplace_avx2(x);
        return;
    }
#endif
    for (int h = 1; h < kBlockK; h <<= 1) {
        for (int i = 0; i < kBlockK; i += 2 * h) {
            for (int j = 0; j < h; ++j) {
                const float a = x[i + j];
                const float b = x[i + j + h];
                x[i + j] = a + b;
                x[i + j + h] = a - b;
            }
        }
    }
}

void fwht_inplace(float* x, int B) noexcept {
#if STRATA_IQR_X86_SIMD
    if ((B == 128 || B == 256 || B == 512) && strata::kernels::cpu::cpu_avx2_ok()) {
        fwht_inplace_avx2(x, B);
        return;
    }
#endif
    for (int h = 1; h < B; h <<= 1) {
        for (int i = 0; i < B; i += 2 * h) {
            for (int j = 0; j < h; ++j) {
                const float a = x[i + j];
                const float b = x[i + j + h];
                x[i + j] = a + b;
                x[i + j + h] = a - b;
            }
        }
    }
}

namespace {

template<typename LoadFn>
void had_quant_row_v2_impl(LoadFn load_fn, int K, int fwht_block, const float* smooth_inv, const uint8_t* sign_u8,
                           int8_t* q_row, float* s_row) {
    constexpr float kInv127 = 1.0f / 127.0f;
    if (fwht_block != 0 && fwht_block != 128 && fwht_block != 256 && fwht_block != 512) {
        throw std::invalid_argument("iqr::cpu::had_quant_act_v2_i8: unsupported fwht_block");
    }
    if (K <= 0 || (K % kBlockK) != 0 || (fwht_block > 0 && (K % fwht_block) != 0)) {
        throw std::invalid_argument("iqr::cpu::had_quant_act_v2_i8: invalid K for fwht_block");
    }
    if (fwht_block == 0) {
        const int ngrp = K / kBlockK;
        float buf[kBlockK];
        for (int g = 0; g < ngrp; ++g) {
            const int base = g * kBlockK;
            float amax = 0.0f;
            for (int i = 0; i < kBlockK; ++i) {
                const float v = load_fn(base + i);
                if (!std::isfinite(v)) throw std::runtime_error("iqr::cpu::had_quant_act_v2_i8: non-finite input");
                buf[i] = v;
                amax = std::max(amax, std::fabs(v));
            }
            const float sx = amax * kInv127;
            if (sx == 0.0f) {
                s_row[g] = 0.0f;
                for (int i = 0; i < kBlockK; ++i) q_row[base + i] = 0;
            } else {
                s_row[g] = sx;
                for (int i = 0; i < kBlockK; ++i) q_row[base + i] = quant_i8_rne(buf[i] / sx);
            }
        }
        return;
    }

    const float inv_sqrt_b = 1.0f / std::sqrt(static_cast<float>(fwht_block));
    const int nblk = K / fwht_block;
    const int grps_per_blk = fwht_block / kBlockK;
    float buf[512];
    for (int blk = 0; blk < nblk; ++blk) {
        const int bbase = blk * fwht_block;
        for (int i = 0; i < fwht_block; ++i) {
            const int col = bbase + i;
            float v = load_fn(col);
            if (!std::isfinite(v)) throw std::runtime_error("iqr::cpu::had_quant_act_v2_i8: non-finite input");
            if (smooth_inv != nullptr) v = v * smooth_inv[col];
            if (sign_u8 != nullptr) {
                const bool neg = ((sign_u8[col >> 3] >> (col & 7)) & 1u) != 0u;
                if (neg) v = -v;
            }
            buf[i] = v;
        }
        fwht_inplace(buf, fwht_block);
        for (int i = 0; i < fwht_block; ++i) {
            buf[i] = buf[i] * inv_sqrt_b;
            if (!std::isfinite(buf[i])) {
                throw std::runtime_error("iqr::cpu::had_quant_act_v2_i8: non-finite transform output");
            }
        }
        for (int sg = 0; sg < grps_per_blk; ++sg) {
            const int g = blk * grps_per_blk + sg;
            const int off = sg * kBlockK;
            const int col0 = bbase + off;
            float amax = 0.0f;
            for (int i = 0; i < kBlockK; ++i) amax = std::max(amax, std::fabs(buf[off + i]));
            const float sx = amax * kInv127;
            if (sx == 0.0f) {
                s_row[g] = 0.0f;
                for (int i = 0; i < kBlockK; ++i) q_row[col0 + i] = 0;
            } else {
                s_row[g] = sx;
                for (int i = 0; i < kBlockK; ++i) q_row[col0 + i] = quant_i8_rne(buf[off + i] / sx);
            }
        }
    }
}

}  // namespace

void had_quant_act_v2_i8(const float* x, int64_t ldx, int M, int K, int fwht_block, const float* smooth_inv,
                         const uint8_t* sign_u8, int8_t* q, float* s) {
    if (M <= 0) return;
#if STRATA_IQR_X86_SIMD
    if (strata::kernels::cpu::cpu_avx2_ok()) {
        had_quant_act_v2_i8_avx2<false>(x, ldx, M, K, fwht_block, smooth_inv, sign_u8, q, s);
        return;
    }
#endif
    const int ngrp = K / kBlockK;
    for (int m = 0; m < M; ++m) {
        const float* xr = x + static_cast<size_t>(m) * static_cast<size_t>(ldx);
        had_quant_row_v2_impl([&](int i) { return xr[i]; }, K, fwht_block, smooth_inv, sign_u8,
                              q + static_cast<size_t>(m) * static_cast<size_t>(K),
                              s + static_cast<size_t>(m) * static_cast<size_t>(ngrp));
    }
}

void had_quant_act_v2_i8_bf16(const uint16_t* x, int64_t ldx, int M, int K, int fwht_block, const float* smooth_inv,
                              const uint8_t* sign_u8, int8_t* q, float* s) {
    if (M <= 0) return;
#if STRATA_IQR_X86_SIMD
    if (strata::kernels::cpu::cpu_avx2_ok()) {
        had_quant_act_v2_i8_avx2<true>(x, ldx, M, K, fwht_block, smooth_inv, sign_u8, q, s);
        return;
    }
#endif
    const int ngrp = K / kBlockK;
    for (int m = 0; m < M; ++m) {
        const uint16_t* xr = x + static_cast<size_t>(m) * static_cast<size_t>(ldx);
        had_quant_row_v2_impl([&](int i) { return f32_from_bf16(xr[i]); }, K, fwht_block, smooth_inv, sign_u8,
                              q + static_cast<size_t>(m) * static_cast<size_t>(K),
                              s + static_cast<size_t>(m) * static_cast<size_t>(ngrp));
    }
}

void had_quant_act_i8(const float* x, int64_t ldx, int M, int K, int8_t* q, float* s, ActScaleMode mode) {
#if STRATA_IQR_X86_SIMD
    if (mode != ActScaleMode::PerRow && strata::kernels::cpu::cpu_avx2_ok()) {
        had_quant_act_i8_grouped_avx2<false>(x, ldx, M, K, q, s, mode == ActScaleMode::Group256);
        return;
    }
#endif
    const int ngrp = (mode == ActScaleMode::PerRow) ? 1 : (mode == ActScaleMode::Group256 ? K / 256 : K / kBlockK);
    for (int m = 0; m < M; ++m) {
        const float* xr = x + static_cast<size_t>(m) * static_cast<size_t>(ldx);
        had_quant_row_impl([&](int i) { return xr[i]; }, K, q + static_cast<size_t>(m) * static_cast<size_t>(K),
                           s + static_cast<size_t>(m) * static_cast<size_t>(ngrp), mode);
    }
}

void had_quant_act_i8_bf16(const uint16_t* x, int64_t ldx, int M, int K, int8_t* q, float* s, ActScaleMode mode) {
#if STRATA_IQR_X86_SIMD
    if (mode != ActScaleMode::PerRow && strata::kernels::cpu::cpu_avx2_ok()) {
        had_quant_act_i8_grouped_avx2<true>(x, ldx, M, K, q, s, mode == ActScaleMode::Group256);
        return;
    }
#endif
    const int ngrp = (mode == ActScaleMode::PerRow) ? 1 : (mode == ActScaleMode::Group256 ? K / 256 : K / kBlockK);
    for (int m = 0; m < M; ++m) {
        const uint16_t* xr = x + static_cast<size_t>(m) * static_cast<size_t>(ldx);
        had_quant_row_impl([&](int i) { return f32_from_bf16(xr[i]); }, K,
                           q + static_cast<size_t>(m) * static_cast<size_t>(K),
                           s + static_cast<size_t>(m) * static_cast<size_t>(ngrp), mode);
    }
}

void rmsnorm_had_quant_i8(const float* x, float* residual_inout, const float* norm_w, int M, int K, float eps,
                          float wadd, int8_t* q, float* s, float* out_norm_opt, ActScaleMode mode) {
    const int ngrp = (mode == ActScaleMode::PerRow) ? 1 : (mode == ActScaleMode::Group256 ? K / 256 : K / kBlockK);
    std::vector<float> normed(static_cast<size_t>(K));
    for (int m = 0; m < M; ++m) {
        const float* xr = x + static_cast<size_t>(m) * static_cast<size_t>(K);
        float* rr = residual_inout ? residual_inout + static_cast<size_t>(m) * static_cast<size_t>(K) : nullptr;
        float ss = 0.0f;
        for (int i = 0; i < K; ++i) {
            const float v = rr ? (xr[i] + rr[i]) : xr[i];
            if (rr) rr[i] = v;
            ss += v * v;
        }
        const float inv = 1.0f / std::sqrt(ss / static_cast<float>(K) + eps);
        for (int i = 0; i < K; ++i) {
            const float src = rr ? rr[i] : xr[i];
            const float nv = src * inv * (norm_w[i] + wadd);
            normed[static_cast<size_t>(i)] = nv;
            if (out_norm_opt) out_norm_opt[static_cast<size_t>(m) * static_cast<size_t>(K) + static_cast<size_t>(i)] = nv;
        }
        had_quant_row_impl([&](int i) { return normed[static_cast<size_t>(i)]; }, K,
                           q + static_cast<size_t>(m) * static_cast<size_t>(K),
                           s + static_cast<size_t>(m) * static_cast<size_t>(ngrp), mode);
    }
}

void rmsnorm_had_quant_i8_bf16(const uint16_t* x, uint16_t* residual_inout, const uint16_t* norm_w, int M, int K,
                               float eps, float wadd, int8_t* q, float* s, uint16_t* out_norm_opt, ActScaleMode mode) {
    const int ngrp = (mode == ActScaleMode::PerRow) ? 1 : (mode == ActScaleMode::Group256 ? K / 256 : K / kBlockK);
    std::vector<float> normed(static_cast<size_t>(K));
    for (int m = 0; m < M; ++m) {
        const uint16_t* xr = x + static_cast<size_t>(m) * static_cast<size_t>(K);
        uint16_t* rr = residual_inout ? residual_inout + static_cast<size_t>(m) * static_cast<size_t>(K) : nullptr;
        if (rr) {
            for (int i = 0; i < K; ++i) rr[i] = bf16_from_f32(f32_from_bf16(xr[i]) + f32_from_bf16(rr[i]));
        }
        float ss = 0.0f;
        for (int i = 0; i < K; ++i) {
            const float v = f32_from_bf16(rr ? rr[i] : xr[i]);
            ss += v * v;
        }
        const float inv = 1.0f / std::sqrt(ss / static_cast<float>(K) + eps);
        for (int i = 0; i < K; ++i) {
            const float src = f32_from_bf16(rr ? rr[i] : xr[i]);
            const uint16_t h = bf16_from_f32(src * inv * (f32_from_bf16(norm_w[i]) + wadd));
            if (out_norm_opt) out_norm_opt[static_cast<size_t>(m) * static_cast<size_t>(K) + static_cast<size_t>(i)] = h;
            normed[static_cast<size_t>(i)] = f32_from_bf16(h);
        }
        had_quant_row_impl([&](int i) { return normed[static_cast<size_t>(i)]; }, K,
                           q + static_cast<size_t>(m) * static_cast<size_t>(K),
                           s + static_cast<size_t>(m) * static_cast<size_t>(ngrp), mode);
    }
}

void gated_had_quant_i8(const float* gate_up, const float* up_opt, int M, int K, ActMode act, int8_t* q, float* s,
                        float* out_gated_opt, ActScaleMode mode, bool rotated) {
    const int ngrp = (mode == ActScaleMode::PerRow) ? 1 : (mode == ActScaleMode::Group256 ? K / 256 : K / kBlockK);
    std::vector<float> gated(static_cast<size_t>(K));
    const size_t g_stride = static_cast<size_t>(up_opt ? K : 2 * K);
    for (int m = 0; m < M; ++m) {
        const float* gr = gate_up + static_cast<size_t>(m) * g_stride;
        const float* ur = up_opt ? (up_opt + static_cast<size_t>(m) * static_cast<size_t>(K)) : (gr + K);
        for (int i = 0; i < K; ++i) {
            const float g = gr[i];
            const float sig = 1.0f / (1.0f + std::exp(-g));
            const float v = (act == ActMode::SiLU ? g * sig : sig) * ur[i];
            gated[static_cast<size_t>(i)] = v;
            if (out_gated_opt) out_gated_opt[static_cast<size_t>(m) * static_cast<size_t>(K) + static_cast<size_t>(i)] = v;
        }
        had_quant_row_impl([&](int i) { return gated[static_cast<size_t>(i)]; }, K,
                           q + static_cast<size_t>(m) * static_cast<size_t>(K),
                           s + static_cast<size_t>(m) * static_cast<size_t>(ngrp), mode, rotated);
    }
}

void gated_had_quant_i8_bf16(const uint16_t* gate_up, const uint16_t* up_opt, int M, int K, ActMode act, int8_t* q,
                             float* s, uint16_t* out_gated_opt, ActScaleMode mode, bool rotated) {
    const int ngrp = (mode == ActScaleMode::PerRow) ? 1 : (mode == ActScaleMode::Group256 ? K / 256 : K / kBlockK);
    std::vector<float> gated(static_cast<size_t>(K));
    const size_t g_stride = static_cast<size_t>(up_opt ? K : 2 * K);
    for (int m = 0; m < M; ++m) {
        const uint16_t* gr = gate_up + static_cast<size_t>(m) * g_stride;
        const uint16_t* ur = up_opt ? (up_opt + static_cast<size_t>(m) * static_cast<size_t>(K)) : (gr + K);
        for (int i = 0; i < K; ++i) {
            const float g = f32_from_bf16(gr[i]);
            const float u = f32_from_bf16(ur[i]);
            const float sig = 1.0f / (1.0f + std::exp(-g));
            const uint16_t h = bf16_from_f32((act == ActMode::SiLU ? g * sig : sig) * u);
            if (out_gated_opt) out_gated_opt[static_cast<size_t>(m) * static_cast<size_t>(K) + static_cast<size_t>(i)] = h;
            gated[static_cast<size_t>(i)] = f32_from_bf16(h);
        }
        had_quant_row_impl([&](int i) { return gated[static_cast<size_t>(i)]; }, K,
                           q + static_cast<size_t>(m) * static_cast<size_t>(K),
                           s + static_cast<size_t>(m) * static_cast<size_t>(ngrp), mode, rotated);
    }
}

void dequant_row_i8(const WeightDev& w, int row, int8_t* out_i8) {
    if (w.form.kind == Kind::SignedI8) {
        std::memcpy(out_i8, w.codes + static_cast<size_t>(row) * static_cast<size_t>(w.cols),
                    static_cast<size_t>(w.cols));
        return;
    }
    if (w.form.kind == Kind::TrellisMadG) {
        const int g = w.form.g;
        const int k = w.form.bits;
        const int L = w.form.state_bits;
        const int run_rows = w.form.run_rows;
        const int U = run_rows / g;
        const int S = kTileRows / g;
        const int run_tiles = run_rows / kTileRows;
        const int span = trellis_span(L, k);
        const uint32_t st_mask = (1u << static_cast<unsigned>(L)) - 1u;
        const int nkb = w.cols / kBlockK;
        const size_t step_block_bytes = static_cast<size_t>(kBlockK / 8) * static_cast<size_t>(k);
        const size_t tile_stride = madg_tile_bytes(g, k);

        const int run_idx = row / run_rows;
        const int row_in_run = row % run_rows;
        const int t_step = row_in_run / g;
        const int lane_j = row_in_run % g;
        const uint32_t a_j = w.form.mad_a_g[lane_j];
        const uint32_t b_j = w.form.mad_b_g[lane_j];

        // Precompute predecessor step bases once per row (independent of kb and c_loc).
        const uint8_t* prev_bases[16];
        for (int m = 0; m < span; ++m) {
            const int prev_t = (t_step - m + U) % U;
            const int prev_rt_loc = prev_t / S;
            const int prev_s = prev_t % S;
            const size_t tile_row_base =
                (static_cast<size_t>(run_idx) * static_cast<size_t>(run_tiles) + static_cast<size_t>(prev_rt_loc)) *
                static_cast<size_t>(nkb);
            prev_bases[m] =
                w.codes + tile_row_base * tile_stride + static_cast<size_t>(prev_s) * step_block_bytes;
        }

        for (int kb = 0; kb < nkb; ++kb) {
            const size_t kb_off = static_cast<size_t>(kb) * tile_stride;
            for (int c_loc = 0; c_loc < kBlockK; ++c_loc) {
                uint32_t st = 0;
                const int64_t bit_off = static_cast<int64_t>(c_loc) * k;
                for (int m = 0; m < span; ++m) {
                    const uint32_t code = get_bits(prev_bases[m] + kb_off, bit_off, k);
                    st |= code << static_cast<unsigned>(m * k);
                }
                st &= st_mask;
                out_i8[static_cast<size_t>(kb) * kBlockK + static_cast<size_t>(c_loc)] = mad_value(st, a_j, b_j);
            }
        }
        return;
    }
    const int B = w.form.bits;
    const int nd = 2 * B;
    const int udw = unit_dwords(B);
    const int nkb = w.cols / kBlockK;
    const int rt = row / kTileRows;
    const int r_in_tile = row % kTileRows;
    const int run_tiles = is_trellis(w.form.kind) ? (w.form.run_rows / kTileRows) : 1;
    const int rp = (rt % run_tiles == 0) ? (rt + run_tiles - 1) : (rt - 1);
    const auto* w_u32 = reinterpret_cast<const uint32_t*>(w.codes);

    for (int kb = 0; kb < nkb; ++kb) {
        const uint32_t* unit =
            w_u32 + (static_cast<size_t>(rt) * static_cast<size_t>(nkb) + static_cast<size_t>(kb)) *
                        static_cast<size_t>(udw);
        const uint32_t* up_unit =
            w_u32 + (static_cast<size_t>(rp) * static_cast<size_t>(nkb) + static_cast<size_t>(kb)) *
                        static_cast<size_t>(udw);
        const int z = (w.form.kind == Kind::Zero) ? static_cast<int>(w.zeros[tile_major_index(row, kb, nkb)]) : 0;

        for (int lane = 0; lane < kLanesPerUnit; ++lane) {
            uint32_t d[16] = {};
            for (int dw = 0; dw < nd; ++dw) d[dw] = unit[unit_dword_index(B, lane, dw)];
            const int k0 = kb * kBlockK + 4 * lane;

            if (is_trellis(w.form.kind)) {
                const int q = kTileRows - 1 - r_in_tile;
                const int cb = kTileRows * B;
                const int L = w.form.state_bits;
                for (int e = 0; e < 4; ++e) {
                    const int pos = e * cb + q * B;
                    const int own = cb - q * B;
                    uint32_t st = 0;
                    if (L <= own) {
                        st = read_stream_bits(d, nd, pos, L);
                    } else {
                        const int need_p = L - own;
                        const int pdw = (e * cb) >> 5;
                        const int pbit = (e * cb) & 31;
                        const uint32_t pword = up_unit[unit_dword_index(B, lane, pdw)];
                        const uint32_t cont = (pword >> pbit) & ((1u << need_p) - 1u);
                        const uint32_t hi_bits = (own < 32) ? (cont << own) : 0u;
                        st = read_stream_bits(d, nd, pos, own) | hi_bits;
                    }
                    out_i8[k0 + e] = (w.form.kind == Kind::TrellisMad)
                                         ? mad_value(st, w.form.mad_a, w.form.mad_b)
                                         : w.lut[st];
                }
            } else {
                for (int e = 0; e < 4; ++e) {
                    const uint32_t code = read_stream_bits(d, nd, (r_in_tile * 4 + e) * B, B);
                    if (w.form.kind == Kind::ScalarTable) out_i8[k0 + e] = w.lut[code];
                    else out_i8[k0 + e] = static_cast<int8_t>(static_cast<int>(code) - z);
                }
            }
        }
    }
}

namespace {

enum class CpuDotIsa {
    Scalar = 0,
    Avx2 = 1,
    AvxVnni = 2,
    AvxVnniInt8 = 3,
    Avx512Vnni = 4,
};

CpuDotIsa pick_cpu_dot_isa() noexcept {
    static const CpuDotIsa cached = []() noexcept -> CpuDotIsa {
#if STRATA_IQR_X86_SIMD
        const bool ok_avx2 = strata::kernels::cpu::cpu_avx2_ok();
#if STRATA_AVXVNNI
        const bool ok_vnni = strata::kernels::cpu::cpu_avxvnni_ok();
#else
        const bool ok_vnni = false;
#endif
#if STRATA_AVXVNNIINT8
        const bool ok_vnni_i8 = strata::kernels::cpu::cpu_avxvnniint8_ok();
#else
        const bool ok_vnni_i8 = false;
#endif
        const bool ok_512 = strata::kernels::cpu::cpu_avx512vnni_ok();

        if (const char* env = strata::env_get("IQR_CPU_ISA"); env != nullptr && env[0] != '\0') {
            if (std::strcmp(env, "scalar") == 0) return CpuDotIsa::Scalar;
            if (std::strcmp(env, "avx2") == 0) return ok_avx2 ? CpuDotIsa::Avx2 : CpuDotIsa::Scalar;
            if (std::strcmp(env, "avxvnni") == 0) {
                if (ok_vnni) return CpuDotIsa::AvxVnni;
                return ok_avx2 ? CpuDotIsa::Avx2 : CpuDotIsa::Scalar;
            }
            if (std::strcmp(env, "avxvnniint8") == 0) {
                if (ok_vnni_i8) return CpuDotIsa::AvxVnniInt8;
                if (ok_vnni) return CpuDotIsa::AvxVnni;
                return ok_avx2 ? CpuDotIsa::Avx2 : CpuDotIsa::Scalar;
            }
            if (std::strcmp(env, "avx512vnni") == 0) {
                if (ok_512) return CpuDotIsa::Avx512Vnni;
                if (ok_vnni_i8) return CpuDotIsa::AvxVnniInt8;
                if (ok_vnni) return CpuDotIsa::AvxVnni;
                return ok_avx2 ? CpuDotIsa::Avx2 : CpuDotIsa::Scalar;
            }
        }
        if (ok_512) return CpuDotIsa::Avx512Vnni;
        if (ok_vnni_i8) return CpuDotIsa::AvxVnniInt8;
        if (ok_vnni) return CpuDotIsa::AvxVnni;
        if (ok_avx2) return CpuDotIsa::Avx2;
#endif
        return CpuDotIsa::Scalar;
    }();
    return cached;
}

int32_t dot128_i8_scalar(const int8_t* a, const int8_t* b) noexcept {
    int32_t dot = 0;
    for (int i = 0; i < kBlockK; ++i) dot += static_cast<int32_t>(a[i]) * static_cast<int32_t>(b[i]);
    return dot;
}

inline int next_mb_vnni(int rem) noexcept {
    if (rem >= 11 || rem == 6) return 6;
    if (rem >= 9) return 5;
    if (rem >= 7) return 4;
    return rem;
}

inline int next_mb_256_vnni(int rem) noexcept {
    if (rem >= 12) return 12;
    if (rem >= 8) return 8;
    if (rem >= 4) return 4;
    if (rem >= 2) return 2;
    return 1;
}

inline int next_mb_avx2(int rem) noexcept {
    if (rem >= 8) return 8;
    if (rem >= 4) return 4;
    if (rem >= 2) return 2;
    return 1;
}

enum class I8ScaleTag {
    RowF32 = 0,
    Bf16Group128 = 1,
    U8Group256RowBf16 = 2,
};

template<int B>
inline void load_chunk16_cw(const uint32_t* unit, const uint32_t* up_unit, int l0, int L,
                            uint32_t (&cw)[4][16]) noexcept {
    if constexpr (B == 2) {
        const int base = l0 * 4;
        std::memcpy(cw[0], unit + base, 16 * sizeof(uint32_t));
        std::memcpy(cw[1], up_unit + base, 16 * sizeof(uint32_t));
    } else if constexpr (B == 3) {
        for (int l = 0; l < 4; ++l) {
            const size_t lane = static_cast<size_t>(l0) + static_cast<size_t>(l);
            const uint32_t* u0 = unit + lane * 4;
            const uint32_t* u1 = unit + 128 + lane * 2;
            const uint32_t* p0 = up_unit + lane * 4;
            const uint32_t* p1 = up_unit + 128 + lane * 2;
            const int c = l * 4;
            cw[0][c + 0] = u0[0];
            cw[1][c + 0] = (u0[1] & 0xFFFFu) | (p0[0] << 16);
            cw[0][c + 1] = (u0[1] >> 16) | (u0[2] << 16);
            cw[1][c + 1] = (u0[2] >> 16) | (p0[1] & 0xFFFF0000u);
            cw[0][c + 2] = u0[3];
            cw[1][c + 2] = (u1[0] & 0xFFFFu) | (p0[3] << 16);
            cw[0][c + 3] = (u1[0] >> 16) | (u1[1] << 16);
            cw[1][c + 3] = (u1[1] >> 16) | (p1[0] & 0xFFFF0000u);
        }
    } else if constexpr (B == 4) {
        for (int l = 0; l < 4; ++l) {
            const size_t lane = static_cast<size_t>(l0) + static_cast<size_t>(l);
            const uint32_t* u0 = unit + lane * 4;
            const uint32_t* u1 = unit + 128 + lane * 4;
            const uint32_t* p0 = up_unit + lane * 4;
            const uint32_t* p1 = up_unit + 128 + lane * 4;
            const int c = l * 4;
            cw[0][c + 0] = u0[0]; cw[1][c + 0] = u0[1]; cw[2][c + 0] = p0[0];
            cw[0][c + 1] = u0[2]; cw[1][c + 1] = u0[3]; cw[2][c + 1] = p0[2];
            cw[0][c + 2] = u1[0]; cw[1][c + 2] = u1[1]; cw[2][c + 2] = p1[0];
            cw[0][c + 3] = u1[2]; cw[1][c + 3] = u1[3]; cw[2][c + 3] = p1[2];
        }
    } else if constexpr (B == 5) {
        for (int l = 0; l < 4; ++l) {
            const size_t lane = static_cast<size_t>(l0) + static_cast<size_t>(l);
            const uint32_t* u0 = unit + lane * 4;
            const uint32_t* u1 = unit + 128 + lane * 4;
            const uint32_t* u2 = unit + 256 + lane * 2;
            const uint32_t* p0 = up_unit + lane * 4;
            const uint32_t* p1 = up_unit + 128 + lane * 4;
            const int c = l * 4;
            cw[0][c + 0] = u0[0];
            cw[1][c + 0] = u0[1];
            cw[2][c + 0] = (u0[2] & 0xFFFFu) | (p0[0] << 16);
            cw[0][c + 1] = (u0[2] >> 16) | (u0[3] << 16);
            cw[1][c + 1] = (u0[3] >> 16) | (u1[0] << 16);
            cw[2][c + 1] = (u1[0] >> 16) | (p0[2] & 0xFFFF0000u);
            cw[0][c + 2] = u1[1];
            cw[1][c + 2] = u1[2];
            cw[2][c + 2] = (u1[3] & 0xFFFFu) | (p1[1] << 16);
            cw[0][c + 3] = (u1[3] >> 16) | (u2[0] << 16);
            cw[1][c + 3] = (u2[0] >> 16) | (u2[1] << 16);
            cw[2][c + 3] = (u2[1] >> 16) | (p1[3] & 0xFFFF0000u);
        }
    } else if constexpr (B == 6) {
        for (int l = 0; l < 4; ++l) {
            const size_t lane = static_cast<size_t>(l0) + static_cast<size_t>(l);
            const uint32_t* u0 = unit + lane * 4;
            const uint32_t* u1 = unit + 128 + lane * 4;
            const uint32_t* u2 = unit + 256 + lane * 4;
            const uint32_t* p0 = up_unit + lane * 4;
            const uint32_t* p1 = up_unit + 128 + lane * 4;
            const uint32_t* p2 = up_unit + 256 + lane * 4;
            const int c = l * 4;
            cw[0][c + 0] = u0[0]; cw[1][c + 0] = u0[1]; cw[2][c + 0] = u0[2]; cw[3][c + 0] = p0[0];
            cw[0][c + 1] = u0[3]; cw[1][c + 1] = u1[0]; cw[2][c + 1] = u1[1]; cw[3][c + 1] = p0[3];
            cw[0][c + 2] = u1[2]; cw[1][c + 2] = u1[3]; cw[2][c + 2] = u2[0]; cw[3][c + 2] = p1[2];
            cw[0][c + 3] = u2[1]; cw[1][c + 3] = u2[2]; cw[2][c + 3] = u2[3]; cw[3][c + 3] = p2[1];
        }
    } else {
        constexpr int cb = kTileRows * B;
        constexpr int nd = 2 * B;
        const int nw = (cb + L + 31) >> 5;
        for (int l = 0; l < 4; ++l) {
            const int lane = l0 + l;
            uint32_t d[16] = {};
            for (int dw = 0; dw < nd; ++dw) d[dw] = unit[unit_dword_index(B, lane, dw)];
            for (int e = 0; e < 4; ++e) {
                const int pdw = (e * cb) >> 5;
                const int pbit = (e * cb) & 31;
                const uint32_t pword = up_unit[unit_dword_index(B, lane, pdw)] >> static_cast<unsigned>(pbit);
                const int c = l * 4 + e;
                for (int wi = 0; wi < 4; ++wi) cw[wi][c] = 0u;
                for (int wi = 0; wi < nw && wi < 4; ++wi) {
                    const int a = e * cb + 32 * wi;
                    const int oe = e * cb + cb;
                    if (a + 32 <= oe) {
                        cw[wi][c] = read_stream_bits(d, nd, a, 32);
                    } else if (a >= oe) {
                        const int sh = a - oe;
                        cw[wi][c] = (sh < 32) ? (pword >> static_cast<unsigned>(sh)) : 0u;
                    } else {
                        const int n0 = oe - a;
                        cw[wi][c] = read_stream_bits(d, nd, a, n0) | (pword << static_cast<unsigned>(n0));
                    }
                }
            }
        }
    }
}

#if STRATA_IQR_X86_SIMD

STRATA_IQR_AVX2_FN inline int32_t hsum_ymm_epi32(__m256i v) noexcept {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
}

STRATA_IQR_AVX2_FN inline __m128i hsum4_ymm_epi32(__m256i a0, __m256i a1, __m256i a2, __m256i a3) noexcept {
    const __m256i t01 = _mm256_add_epi32(_mm256_unpacklo_epi32(a0, a1), _mm256_unpackhi_epi32(a0, a1));
    const __m256i t23 = _mm256_add_epi32(_mm256_unpacklo_epi32(a2, a3), _mm256_unpackhi_epi32(a2, a3));
    const __m256i u = _mm256_add_epi32(_mm256_unpacklo_epi64(t01, t23), _mm256_unpackhi_epi64(t01, t23));
    return _mm_add_epi32(_mm256_castsi256_si128(u), _mm256_extracti128_si256(u, 1));
}

STRATA_IQR_AVX2_FN inline __m128i pack16_epi32_to_i8_avx2(__m256i r0, __m256i r1) noexcept {
    __m256i p16 = _mm256_packs_epi32(r0, r1);
    p16 = _mm256_permute4x64_epi64(p16, 0xD8);
    const __m256i p8 = _mm256_packs_epi16(p16, p16);
    return _mm_unpacklo_epi64(_mm256_castsi256_si128(p8), _mm256_extracti128_si256(p8, 1));
}

STRATA_IQR_AVX2_FN inline __m128i pack16_epi32_to_u8_avx2(__m256i r0, __m256i r1) noexcept {
    __m256i p16 = _mm256_packus_epi32(r0, r1);
    p16 = _mm256_permute4x64_epi64(p16, 0xD8);
    const __m256i p8 = _mm256_packus_epi16(p16, p16);
    return _mm_unpacklo_epi64(_mm256_castsi256_si128(p8), _mm256_extracti128_si256(p8, 1));
}

STRATA_IQR_AVX2_FN inline void load_tile16_scales_avx2(const WeightDev& w, int rt, int kb, int nkb, const float* cf,
                                                       __m256& ws_lo, __m256& ws_hi) noexcept {
    if (w.form.scale == ScaleKind::RowF32) {
        const __m256 c = _mm256_set1_ps(cf ? cf[kb] : 1.0f);
        ws_lo = c;
        ws_hi = c;
    } else if (w.form.scale == ScaleKind::Bf16Group128) {
        const size_t tbase = (static_cast<size_t>(rt) * static_cast<size_t>(nkb) + static_cast<size_t>(kb)) *
                             static_cast<size_t>(kTileRows);
        const auto* sp = static_cast<const uint16_t*>(w.scale) + tbase;
        ws_lo = _mm256_castsi256_ps(
            _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sp))), 16));
        ws_hi = _mm256_castsi256_ps(
            _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 8))), 16));
    } else {
        alignas(32) float tmp[kTileRows];
        const int row0 = rt * kTileRows;
        for (int q = 0; q < kTileRows; ++q) tmp[q] = eval_scale_dev(w, row0 + q, kb);
        ws_lo = _mm256_load_ps(tmp);
        ws_hi = _mm256_load_ps(tmp + 8);
    }
}

STRATA_IQR_AVX2_FN inline void store_tile16_row_avx2(float* ym, __m256 lo, __m256 hi, bool is_row_f32, __m256 rs_lo,
                                                     __m256 rs_hi, bool add) noexcept {
    if (is_row_f32) {
        lo = _mm256_mul_ps(lo, rs_lo);
        hi = _mm256_mul_ps(hi, rs_hi);
    }
    if (add) {
        lo = _mm256_add_ps(lo, _mm256_loadu_ps(ym));
        hi = _mm256_add_ps(hi, _mm256_loadu_ps(ym + 8));
    }
    _mm256_storeu_ps(ym, lo);
    _mm256_storeu_ps(ym + 8, hi);
}

// =================================================================================================
// Pure AVX2 + FMA kernels (works on all AVX2 CPUs including non-VNNI Zen 2/3, Haswell..Comet Lake)
// =================================================================================================

STRATA_IQR_AVX2_FN bool any_x_neg128_avx2(const int8_t* xq, size_t total_bytes) noexcept {
    const __m256i vneg = _mm256_set1_epi8(static_cast<char>(0x80));
    __m256i hit = _mm256_setzero_si256();
    size_t i = 0;
    for (; i + 128 <= total_bytes; i += 128) {
        const __m256i c0 = _mm256_cmpeq_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + i)), vneg);
        const __m256i c1 = _mm256_cmpeq_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + i + 32)), vneg);
        const __m256i c2 = _mm256_cmpeq_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + i + 64)), vneg);
        const __m256i c3 = _mm256_cmpeq_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + i + 96)), vneg);
        hit = _mm256_or_si256(hit, _mm256_or_si256(_mm256_or_si256(c0, c1), _mm256_or_si256(c2, c3)));
    }
    for (; i + 32 <= total_bytes; i += 32) {
        hit = _mm256_or_si256(hit, _mm256_cmpeq_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + i)), vneg));
    }
    if (!_mm256_testz_si256(hit, hit)) return true;
    for (; i < total_bytes; ++i) {
        if (xq[i] == static_cast<int8_t>(-128)) return true;
    }
    return false;
}

STRATA_IQR_AVX2_FN int32_t dot128_i8_exact_avx2(const int8_t* a, const int8_t* b) noexcept {
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();
    for (int k = 0; k < kBlockK; k += 32) {
        const __m256i va0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + k)));
        const __m256i vb0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + k)));
        const __m256i va1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + k + 16)));
        const __m256i vb1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + k + 16)));
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(va0, vb0));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(va1, vb1));
    }
    return hsum_ymm_epi32(_mm256_add_epi32(acc0, acc1));
}

// Fast bit-exact AVX2 dot product for NR weight rows x MB tokens over GRP (128 or 256) bytes.
// Requires |x_i| <= 127 (checked once per gemm_rows via any_x_neg128_avx2):
//   abs(w) in [0, 128], sign(x, w) in [-127, 127], pair sum <= 2 * 128 * 127 = 32512 <= 32767 (zero saturation).
template<int GRP, I8ScaleTag TAG>
STRATA_IQR_AVX2_FN void signed_i8_row_m8_fast_avx2(const WeightDev& w, const int8_t* xq, const float* xs,
                                                   const float (*xs_tile)[8], int m0, int r, int K, int ngrp,
                                                   float* y, int64_t ldy, bool add) noexcept {
    constexpr int N_CHUNKS = GRP / 32;
    const __m256i ones16 = _mm256_set1_epi16(1);
    const int8_t* wp = reinterpret_cast<const int8_t*>(w.codes) + static_cast<size_t>(r) * static_cast<size_t>(K);
    const size_t k1 = static_cast<size_t>(K);
    const size_t k3 = k1 * 3;
    const int8_t* x0 = xq + static_cast<size_t>(m0) * k1;
    const int8_t* x4 = x0 + k1 * 4;
    const auto* cf = (TAG == I8ScaleTag::RowF32) ? static_cast<const float*>(w.scale2) : nullptr;
    const auto* sp16 = (TAG == I8ScaleTag::Bf16Group128)
                           ? (static_cast<const uint16_t*>(w.scale) + static_cast<size_t>(r) * static_cast<size_t>(ngrp))
                           : nullptr;
    const auto* sp8 = (TAG == I8ScaleTag::U8Group256RowBf16)
                          ? (static_cast<const uint8_t*>(w.scale) + static_cast<size_t>(r) * static_cast<size_t>(ngrp))
                          : nullptr;
    const float s2r = (TAG == I8ScaleTag::U8Group256RowBf16)
                          ? f32_from_bf16(static_cast<const uint16_t*>(w.scale2)[r])
                          : 1.0f;

    __m256 acc = _mm256_setzero_ps();
    for (int g = 0; g < ngrp; ++g) {
        __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256(), a2 = _mm256_setzero_si256(),
                a3 = _mm256_setzero_si256();
        __m256i a4 = _mm256_setzero_si256(), a5 = _mm256_setzero_si256(), a6 = _mm256_setzero_si256(),
                a7 = _mm256_setzero_si256();
        for (int c = 0; c < N_CHUNKS; ++c) {
            const int off = c * 32;
            const __m256i wv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + off));
            const __m256i aw = _mm256_abs_epi8(wv);
            a0 = _mm256_add_epi32(
                a0, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + off)), wv)), ones16));
            a1 = _mm256_add_epi32(
                a1, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + k1 + off)), wv)), ones16));
            a2 = _mm256_add_epi32(
                a2, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + 2 * k1 + off)), wv)), ones16));
            a3 = _mm256_add_epi32(
                a3, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + k3 + off)), wv)), ones16));
            a4 = _mm256_add_epi32(
                a4, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x4 + off)), wv)), ones16));
            a5 = _mm256_add_epi32(
                a5, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x4 + k1 + off)), wv)), ones16));
            a6 = _mm256_add_epi32(
                a6, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x4 + 2 * k1 + off)), wv)), ones16));
            a7 = _mm256_add_epi32(
                a7, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x4 + k3 + off)), wv)), ones16));
        }
        wp += GRP;
        x0 += GRP;
        x4 += GRP;
        const __m128i d0 = hsum4_ymm_epi32(a0, a1, a2, a3);
        const __m128i d1 = hsum4_ymm_epi32(a4, a5, a6, a7);
        const __m256 df = _mm256_cvtepi32_ps(_mm256_inserti128_si256(_mm256_castsi128_si256(d0), d1, 1));
        float ws = 1.0f;
        if constexpr (TAG == I8ScaleTag::RowF32) ws = cf ? cf[g] : 1.0f;
        else if constexpr (TAG == I8ScaleTag::Bf16Group128) ws = f32_from_bf16(sp16[g]);
        else ws = static_cast<float>(sp8[g]) * s2r;
        __m256 vxs;
        if (xs_tile != nullptr) {
            vxs = _mm256_loadu_ps(xs_tile[g]);
        } else {
            const size_t ng = static_cast<size_t>(ngrp);
            const float* xb = xs + static_cast<size_t>(m0) * ng + static_cast<size_t>(g);
            vxs = _mm256_setr_ps(xb[0], xb[ng], xb[2 * ng], xb[3 * ng], xb[4 * ng], xb[5 * ng], xb[6 * ng], xb[7 * ng]);
        }
        acc = _mm256_fmadd_ps(df, _mm256_mul_ps(_mm256_set1_ps(ws), vxs), acc);
    }
    if constexpr (TAG == I8ScaleTag::RowF32) {
        acc = _mm256_mul_ps(acc, _mm256_set1_ps(static_cast<const float*>(w.scale)[r]));
    }
    alignas(32) float out8[8];
    _mm256_store_ps(out8, acc);
    for (int m = 0; m < 8; ++m) {
        float& dst = y[static_cast<size_t>(m0 + m) * static_cast<size_t>(ldy) + static_cast<size_t>(r)];
        dst = add ? (dst + out8[m]) : out8[m];
    }
}

template<int GRP, I8ScaleTag TAG>
STRATA_IQR_AVX2_FN void signed_i8_row_m4_fast_avx2(const WeightDev& w, const int8_t* xq, const float* xs,
                                                   const float (*xs_tile)[8], int m0, int r, int K, int ngrp,
                                                   float* y, int64_t ldy, bool add) noexcept {
    constexpr int N_CHUNKS = GRP / 32;
    const __m256i ones16 = _mm256_set1_epi16(1);
    const int8_t* wp = reinterpret_cast<const int8_t*>(w.codes) + static_cast<size_t>(r) * static_cast<size_t>(K);
    const size_t k1 = static_cast<size_t>(K);
    const size_t k3 = k1 * 3;
    const int8_t* x0 = xq + static_cast<size_t>(m0) * k1;
    const auto* cf = (TAG == I8ScaleTag::RowF32) ? static_cast<const float*>(w.scale2) : nullptr;
    const auto* sp16 = (TAG == I8ScaleTag::Bf16Group128)
                           ? (static_cast<const uint16_t*>(w.scale) + static_cast<size_t>(r) * static_cast<size_t>(ngrp))
                           : nullptr;
    const auto* sp8 = (TAG == I8ScaleTag::U8Group256RowBf16)
                          ? (static_cast<const uint8_t*>(w.scale) + static_cast<size_t>(r) * static_cast<size_t>(ngrp))
                          : nullptr;
    const float s2r = (TAG == I8ScaleTag::U8Group256RowBf16)
                          ? f32_from_bf16(static_cast<const uint16_t*>(w.scale2)[r])
                          : 1.0f;

    __m128 acc = _mm_setzero_ps();
    for (int g = 0; g < ngrp; ++g) {
        __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256(), a2 = _mm256_setzero_si256(),
                a3 = _mm256_setzero_si256();
        for (int c = 0; c < N_CHUNKS; ++c) {
            const int off = c * 32;
            const __m256i wv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + off));
            const __m256i aw = _mm256_abs_epi8(wv);
            a0 = _mm256_add_epi32(
                a0, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + off)), wv)), ones16));
            a1 = _mm256_add_epi32(
                a1, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + k1 + off)), wv)), ones16));
            a2 = _mm256_add_epi32(
                a2, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + 2 * k1 + off)), wv)), ones16));
            a3 = _mm256_add_epi32(
                a3, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + k3 + off)), wv)), ones16));
        }
        wp += GRP;
        x0 += GRP;
        const __m128 df = _mm_cvtepi32_ps(hsum4_ymm_epi32(a0, a1, a2, a3));
        float ws = 1.0f;
        if constexpr (TAG == I8ScaleTag::RowF32) ws = cf ? cf[g] : 1.0f;
        else if constexpr (TAG == I8ScaleTag::Bf16Group128) ws = f32_from_bf16(sp16[g]);
        else ws = static_cast<float>(sp8[g]) * s2r;
        __m128 vxs;
        if (xs_tile != nullptr) {
            vxs = _mm_loadu_ps(xs_tile[g]);
        } else {
            const size_t ng = static_cast<size_t>(ngrp);
            const float* xb = xs + static_cast<size_t>(m0) * ng + static_cast<size_t>(g);
            vxs = _mm_setr_ps(xb[0], xb[ng], xb[2 * ng], xb[3 * ng]);
        }
        acc = _mm_fmadd_ps(df, _mm_mul_ps(_mm_set1_ps(ws), vxs), acc);
    }
    if constexpr (TAG == I8ScaleTag::RowF32) {
        acc = _mm_mul_ps(acc, _mm_set1_ps(static_cast<const float*>(w.scale)[r]));
    }
    alignas(16) float out4[4];
    _mm_store_ps(out4, acc);
    for (int m = 0; m < 4; ++m) {
        float& dst = y[static_cast<size_t>(m0 + m) * static_cast<size_t>(ldy) + static_cast<size_t>(r)];
        dst = add ? (dst + out4[m]) : out4[m];
    }
}

template<int NR, int MB, int GRP>
STRATA_IQR_AVX2_FN inline void dot_grp_i8_fast_avx2(const int8_t* const (&w_ptrs)[NR], const int8_t* const (&x_ptrs)[MB],
                                                    int32_t (&out)[NR][MB]) noexcept {
    constexpr int N_CHUNKS = GRP / 32;
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256i a[NR][MB];
    for (int r = 0; r < NR; ++r) {
        for (int m = 0; m < MB; ++m) a[r][m] = _mm256_setzero_si256();
    }
    for (int c = 0; c < N_CHUNKS; ++c) {
        const int off = c * 32;
        if constexpr (MB == 1) {
            const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_ptrs[0] + off));
            for (int r = 0; r < NR; ++r) {
                const __m256i wv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_ptrs[r] + off));
                const __m256i aw = _mm256_abs_epi8(wv);
                const __m256i sx = _mm256_sign_epi8(xv, wv);
                a[r][0] = _mm256_add_epi32(a[r][0], _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones16));
            }
        } else {
            for (int r = 0; r < NR; ++r) {
                const __m256i wv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_ptrs[r] + off));
                const __m256i aw = _mm256_abs_epi8(wv);
                for (int m = 0; m < MB; ++m) {
                    const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_ptrs[m] + off));
                    const __m256i sx = _mm256_sign_epi8(xv, wv);
                    a[r][m] = _mm256_add_epi32(a[r][m], _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones16));
                }
            }
        }
    }
    if constexpr (NR == 4 && MB == 1) {
        constexpr int r1 = (NR >= 4) ? 1 : 0;
        constexpr int r2 = (NR >= 4) ? 2 : 0;
        constexpr int r3 = (NR >= 4) ? 3 : 0;
        alignas(16) int32_t tmp[4];
        _mm_store_si128(reinterpret_cast<__m128i*>(tmp), hsum4_ymm_epi32(a[0][0], a[r1][0], a[r2][0], a[r3][0]));
        for (int r = 0; r < 4; ++r) out[r][0] = tmp[r];
    } else {
        for (int r = 0; r < NR; ++r) {
            for (int m = 0; m < MB; ++m) out[r][m] = hsum_ymm_epi32(a[r][m]);
        }
    }
}

template<int NR, int MB, int GRP>
STRATA_IQR_AVX2_FN inline void dot_grp_i8_exact_avx2(const int8_t* const (&w_ptrs)[NR],
                                                     const int8_t* const (&x_ptrs)[MB],
                                                     int32_t (&out)[NR][MB]) noexcept {
    constexpr int N_HALVES = GRP / 16;
    __m256i a[NR][MB];
    for (int r = 0; r < NR; ++r) {
        for (int m = 0; m < MB; ++m) a[r][m] = _mm256_setzero_si256();
    }
    for (int c = 0; c < N_HALVES; ++c) {
        const int off = c * 16;
        for (int r = 0; r < NR; ++r) {
            const __m256i wv = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w_ptrs[r] + off)));
            for (int m = 0; m < MB; ++m) {
                const __m256i xv =
                    _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x_ptrs[m] + off)));
                a[r][m] = _mm256_add_epi32(a[r][m], _mm256_madd_epi16(wv, xv));
            }
        }
    }
    for (int r = 0; r < NR; ++r) {
        for (int m = 0; m < MB; ++m) out[r][m] = hsum_ymm_epi32(a[r][m]);
    }
}

template<int NR, int MB, int GRP>
STRATA_IQR_AVX2_FN void signed_i8_block_avx2(const WeightDev& w, const int8_t* xq, const float* xs, int m0, int r0,
                                             int K, int ngrp, bool x_has_n128, float* y, int64_t ldy, bool add) noexcept {
    const auto* w8 = reinterpret_cast<const int8_t*>(w.codes);
    const int8_t* wr[NR];
    for (int j = 0; j < NR; ++j) wr[j] = w8 + static_cast<size_t>(r0 + j) * static_cast<size_t>(K);
    const int8_t* xr[MB];
    const float* xsr[MB];
    for (int m = 0; m < MB; ++m) {
        xr[m] = xq + static_cast<size_t>(m0 + m) * static_cast<size_t>(K);
        xsr[m] = xs + static_cast<size_t>(m0 + m) * static_cast<size_t>(ngrp);
    }

    float acc[NR][MB] = {};
    if (w.form.scale == ScaleKind::RowF32) {
        const auto* cf = static_cast<const float*>(w.scale2);
        for (int g = 0; g < ngrp; ++g) {
            const int k0 = g * GRP;
            const int8_t* wp[NR];
            const int8_t* xp[MB];
            for (int j = 0; j < NR; ++j) wp[j] = wr[j] + k0;
            for (int m = 0; m < MB; ++m) xp[m] = xr[m] + k0;
            int32_t d[NR][MB];
            if (!x_has_n128) dot_grp_i8_fast_avx2<NR, MB, GRP>(wp, xp, d);
            else dot_grp_i8_exact_avx2<NR, MB, GRP>(wp, xp, d);
            const float c = cf ? cf[g] : 1.0f;
            for (int m = 0; m < MB; ++m) {
                const float f = c * xsr[m][g];
                for (int j = 0; j < NR; ++j) acc[j][m] = std::fma(static_cast<float>(d[j][m]), f, acc[j][m]);
            }
        }
        const auto* rs = static_cast<const float*>(w.scale) + r0;
        for (int j = 0; j < NR; ++j) {
            const float rsv = rs[j];
            for (int m = 0; m < MB; ++m) acc[j][m] *= rsv;
        }
    } else if constexpr (GRP == 256) {
        const auto* sp = static_cast<const uint8_t*>(w.scale);
        const auto* s2 = static_cast<const uint16_t*>(w.scale2);
        float s2r[NR];
        const uint8_t* spr[NR];
        for (int j = 0; j < NR; ++j) {
            s2r[j] = f32_from_bf16(s2[r0 + j]);
            spr[j] = sp + static_cast<size_t>(r0 + j) * static_cast<size_t>(ngrp);
        }
        for (int g = 0; g < ngrp; ++g) {
            const int k0 = g * 256;
            const int8_t* wp[NR];
            const int8_t* xp[MB];
            for (int j = 0; j < NR; ++j) wp[j] = wr[j] + k0;
            for (int m = 0; m < MB; ++m) xp[m] = xr[m] + k0;
            int32_t d[NR][MB];
            if (!x_has_n128) dot_grp_i8_fast_avx2<NR, MB, 256>(wp, xp, d);
            else dot_grp_i8_exact_avx2<NR, MB, 256>(wp, xp, d);
            for (int j = 0; j < NR; ++j) {
                const float ws = static_cast<float>(spr[j][g]) * s2r[j];
                for (int m = 0; m < MB; ++m) acc[j][m] = std::fma(static_cast<float>(d[j][m]), ws * xsr[m][g], acc[j][m]);
            }
        }
    } else if (w.form.scale == ScaleKind::Bf16Group128) {
        const auto* sp16 = static_cast<const uint16_t*>(w.scale);
        const uint16_t* spr[NR];
        for (int j = 0; j < NR; ++j) spr[j] = sp16 + static_cast<size_t>(r0 + j) * static_cast<size_t>(ngrp);
        for (int g = 0; g < ngrp; ++g) {
            const int k0 = g * kBlockK;
            const int8_t* wp[NR];
            const int8_t* xp[MB];
            for (int j = 0; j < NR; ++j) wp[j] = wr[j] + k0;
            for (int m = 0; m < MB; ++m) xp[m] = xr[m] + k0;
            int32_t d[NR][MB];
            if (!x_has_n128) dot_grp_i8_fast_avx2<NR, MB, kBlockK>(wp, xp, d);
            else dot_grp_i8_exact_avx2<NR, MB, kBlockK>(wp, xp, d);
            for (int j = 0; j < NR; ++j) {
                const float ws = f32_from_bf16(spr[j][g]);
                for (int m = 0; m < MB; ++m) acc[j][m] = std::fma(static_cast<float>(d[j][m]), ws * xsr[m][g], acc[j][m]);
            }
        }
    }

    for (int m = 0; m < MB; ++m) {
        float* ym = y + static_cast<size_t>(m0 + m) * static_cast<size_t>(ldy) + r0;
        for (int j = 0; j < NR; ++j) ym[j] = add ? (ym[j] + acc[j][m]) : acc[j][m];
    }
}

template<int GRP, I8ScaleTag TAG>
STRATA_IQR_AVX2_FN void gemm_rows_signed_i8_avx2_fast_tag(const WeightDev& w, const int8_t* xq, const float* xs, int M,
                                                          int r0, int r1, float* y, int64_t ldy, bool add) noexcept {
    const int K = w.cols;
    const int ngrp = K / GRP;
    constexpr int kMaxPackGrp = 256;
    alignas(32) float xs_tile[kMaxPackGrp][8];
    const bool can_pack = (ngrp <= kMaxPackGrp);
    constexpr int kRowBand = 64;
    for (int rb = r0; rb < r1; rb += kRowBand) {
        const int re = (rb + kRowBand < r1) ? (rb + kRowBand) : r1;
        for (int m0 = 0; m0 < M;) {
            const int mb = next_mb_avx2(M - m0);
            if (mb == 8) {
                if (can_pack) {
                    for (int g = 0; g < ngrp; ++g) {
                        for (int m = 0; m < 8; ++m) {
                            xs_tile[g][m] = xs[static_cast<size_t>(m0 + m) * static_cast<size_t>(ngrp) + static_cast<size_t>(g)];
                        }
                    }
                }
                for (int r = rb; r < re; ++r) {
                    signed_i8_row_m8_fast_avx2<GRP, TAG>(w, xq, xs, can_pack ? xs_tile : nullptr, m0, r, K, ngrp, y, ldy, add);
                }
            } else if (mb == 4) {
                if (can_pack) {
                    for (int g = 0; g < ngrp; ++g) {
                        for (int m = 0; m < 4; ++m) {
                            xs_tile[g][m] = xs[static_cast<size_t>(m0 + m) * static_cast<size_t>(ngrp) + static_cast<size_t>(g)];
                        }
                    }
                }
                for (int r = rb; r < re; ++r) {
                    signed_i8_row_m4_fast_avx2<GRP, TAG>(w, xq, xs, can_pack ? xs_tile : nullptr, m0, r, K, ngrp, y, ldy, add);
                }
            } else if (mb == 2) {
                int r = rb;
                for (; r + 2 <= re; r += 2) signed_i8_block_avx2<2, 2, GRP>(w, xq, xs, m0, r, K, ngrp, false, y, ldy, add);
                for (; r < re; ++r) signed_i8_block_avx2<1, 2, GRP>(w, xq, xs, m0, r, K, ngrp, false, y, ldy, add);
            } else {
                int r = rb;
                for (; r + 4 <= re; r += 4) signed_i8_block_avx2<4, 1, GRP>(w, xq, xs, m0, r, K, ngrp, false, y, ldy, add);
                for (; r < re; ++r) signed_i8_block_avx2<1, 1, GRP>(w, xq, xs, m0, r, K, ngrp, false, y, ldy, add);
            }
            m0 += mb;
        }
    }
}

template<int GRP>
STRATA_IQR_AVX2_FN void gemm_rows_signed_i8_avx2_grp(const WeightDev& w, const int8_t* xq, const float* xs, int M,
                                                     int r0, int r1, float* y, int64_t ldy, bool add) noexcept {
    const int K = w.cols;
    const int ngrp = K / GRP;
    const bool x_has_n128 = any_x_neg128_avx2(xq, static_cast<size_t>(M) * static_cast<size_t>(K));

    if (M == 1) {
        int r = r0;
        for (; r + 4 <= r1; r += 4) signed_i8_block_avx2<4, 1, GRP>(w, xq, xs, 0, r, K, ngrp, x_has_n128, y, ldy, add);
        for (; r < r1; ++r) signed_i8_block_avx2<1, 1, GRP>(w, xq, xs, 0, r, K, ngrp, x_has_n128, y, ldy, add);
        return;
    }

    if (!x_has_n128) {
        if constexpr (GRP == 256) {
            gemm_rows_signed_i8_avx2_fast_tag<256, I8ScaleTag::U8Group256RowBf16>(w, xq, xs, M, r0, r1, y, ldy, add);
        } else if (w.form.scale == ScaleKind::Bf16Group128) {
            gemm_rows_signed_i8_avx2_fast_tag<kBlockK, I8ScaleTag::Bf16Group128>(w, xq, xs, M, r0, r1, y, ldy, add);
        } else {
            gemm_rows_signed_i8_avx2_fast_tag<kBlockK, I8ScaleTag::RowF32>(w, xq, xs, M, r0, r1, y, ldy, add);
        }
        return;
    }

    // Exact fallback when input contains -128.
    constexpr int kRowBand = 32;
    for (int rb = r0; rb < r1; rb += kRowBand) {
        const int re = (rb + kRowBand < r1) ? (rb + kRowBand) : r1;
        for (int m0 = 0; m0 < M;) {
            const int mb = (M - m0 >= 2) ? 2 : 1;
            int r = rb;
            if (mb == 2) {
                for (; r + 2 <= re; r += 2) signed_i8_block_avx2<2, 2, GRP>(w, xq, xs, m0, r, K, ngrp, true, y, ldy, add);
                for (; r < re; ++r) signed_i8_block_avx2<1, 2, GRP>(w, xq, xs, m0, r, K, ngrp, true, y, ldy, add);
            } else {
                for (; r + 4 <= re; r += 4) signed_i8_block_avx2<4, 1, GRP>(w, xq, xs, m0, r, K, ngrp, true, y, ldy, add);
                for (; r < re; ++r) signed_i8_block_avx2<1, 1, GRP>(w, xq, xs, m0, r, K, ngrp, true, y, ldy, add);
            }
            m0 += mb;
        }
    }
}

STRATA_IQR_AVX2_FN void gemm_rows_signed_i8_avx2(const WeightDev& w, const int8_t* xq, const float* xs, int M, int r0,
                                                 int r1, float* y, int64_t ldy, bool add) noexcept {
    if (w.form.scale == ScaleKind::U8Group256RowBf16) {
        gemm_rows_signed_i8_avx2_grp<256>(w, xq, xs, M, r0, r1, y, ldy, add);
    } else {
        gemm_rows_signed_i8_avx2_grp<kBlockK>(w, xq, xs, M, r0, r1, y, ldy, add);
    }
}

template<int B, int L_CONST>
STRATA_IQR_AVX2_FN inline void decode_chunk16_mad_avx2(const uint32_t (&cw)[4][16], int L_rt, uint32_t st_mask,
                                                       uint32_t a24, uint32_t mb, int8_t* wtile_col,
                                                       int stride) noexcept {
    const __m256i va = _mm256_set1_epi32(static_cast<int>(a24));
    const __m256i vb = _mm256_set1_epi32(static_cast<int>(mb));
    const __m256i vmask = _mm256_set1_epi32(0x3F3F3F3F);
    const __m256i vones = _mm256_set1_epi32(0x01010101);
    const __m256i vones16 = _mm256_set1_epi16(1);
    const __m256i voff = _mm256_set1_epi32(126);
    const __m256i vst_mask = _mm256_set1_epi32(static_cast<int>(L_CONST == 16 ? 0xFFFFu : st_mask));
    const __m256i c0a = _mm256_load_si256(reinterpret_cast<const __m256i*>(cw[0]));
    const __m256i c0b = _mm256_load_si256(reinterpret_cast<const __m256i*>(cw[0] + 8));
    const __m256i c1a = _mm256_load_si256(reinterpret_cast<const __m256i*>(cw[1]));
    const __m256i c1b = _mm256_load_si256(reinterpret_cast<const __m256i*>(cw[1] + 8));
    const __m256i c2a = (B >= 4) ? _mm256_load_si256(reinterpret_cast<const __m256i*>(cw[2])) : _mm256_setzero_si256();
    const __m256i c2b = (B >= 4) ? _mm256_load_si256(reinterpret_cast<const __m256i*>(cw[2] + 8)) : _mm256_setzero_si256();
    const __m256i c3a = (B >= 6) ? _mm256_load_si256(reinterpret_cast<const __m256i*>(cw[3])) : _mm256_setzero_si256();
    const __m256i c3b = (B >= 6) ? _mm256_load_si256(reinterpret_cast<const __m256i*>(cw[3] + 8)) : _mm256_setzero_si256();
    const int L = (L_CONST > 0) ? L_CONST : L_rt;

    for (int q = 0; q < kTileRows; ++q) {
        const int bo = q * B;
        const int qi = bo >> 5;
        const int sh = bo & 31;
        __m256i wa = (qi == 0) ? c0a : ((qi == 1) ? c1a : ((qi == 2) ? c2a : c3a));
        __m256i wb = (qi == 0) ? c0b : ((qi == 1) ? c1b : ((qi == 2) ? c2b : c3b));
        __m256i s0 = _mm256_srli_epi32(wa, sh);
        __m256i s1 = _mm256_srli_epi32(wb, sh);
        if (sh + L > 32) {
            const __m256i na = (qi == 0) ? c1a : ((qi == 1) ? c2a : c3a);
            const __m256i nb = (qi == 0) ? c1b : ((qi == 1) ? c2b : c3b);
            s0 = _mm256_or_si256(s0, _mm256_slli_epi32(na, 32 - sh));
            s1 = _mm256_or_si256(s1, _mm256_slli_epi32(nb, 32 - sh));
        }
        s0 = _mm256_and_si256(s0, vst_mask);
        s1 = _mm256_and_si256(s1, vst_mask);
        const __m256i h0 = _mm256_and_si256(_mm256_add_epi32(_mm256_mullo_epi32(s0, va), vb), vmask);
        const __m256i h1 = _mm256_and_si256(_mm256_add_epi32(_mm256_mullo_epi32(s1, va), vb), vmask);
        // Byte-sum of 4 unsigned bytes in [0, 63] via vpmaddubsw + vpmaddwd (avoids a second port-0 vpmulld).
        const __m256i r0 = _mm256_sub_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(h0, vones), vones16), voff);
        const __m256i r1 = _mm256_sub_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(h1, vones), vones16), voff);
        _mm_store_si128(reinterpret_cast<__m128i*>(wtile_col + static_cast<size_t>(15 - q) * static_cast<size_t>(stride)), pack16_epi32_to_i8_avx2(r0, r1));
    }
}

template<int B>
STRATA_IQR_AVX2_FN inline void decode_trellis_tile16_b_avx2(const uint32_t* unit, const uint32_t* up_unit, int L,
                                                            uint32_t st_mask, uint32_t a24, uint32_t mb,
                                                            const int8_t* lut,
                                                            int8_t (&wtile)[kTileRows][kBlockK]) noexcept {
    alignas(64) uint32_t cw[4][16];
    for (int l0 = 0; l0 < kLanesPerUnit; l0 += 4) {
        const int col0 = 4 * l0;
        load_chunk16_cw<B>(unit, up_unit, l0, L, cw);
        if (lut != nullptr) {
            for (int q = 0; q < kTileRows; ++q) {
                const int bo = q * B;
                const int qi = bo >> 5;
                const int sh = bo & 31;
                const int r = kTileRows - 1 - q;
                for (int c = 0; c < 16; ++c) {
                    uint32_t st = cw[qi][c] >> static_cast<unsigned>(sh);
                    if (sh + L > 32) st |= cw[qi + 1][c] << static_cast<unsigned>(32 - sh);
                    wtile[r][col0 + c] = lut[st & st_mask];
                }
            }
        } else if (L == 16) {
            decode_chunk16_mad_avx2<B, 16>(cw, 16, st_mask, a24, mb, &wtile[0][col0], kBlockK);
        } else {
            decode_chunk16_mad_avx2<B, 0>(cw, L, st_mask, a24, mb, &wtile[0][col0], kBlockK);
        }
    }
}

template<int K>
STRATA_IQR_AVX2_FN inline void make_madg_unpack_tables_avx2(__m256i& shuf_lo, __m256i& shuf_hi, __m256i& shift_lo,
                                                            __m256i& shift_hi) noexcept {
    alignas(32) uint8_t sl[32];
    alignas(32) uint8_t sh[32];
    alignas(32) uint32_t vl[8];
    alignas(32) uint32_t vh[8];
    for (int c = 0; c < 8; ++c) {
        const int bit0 = c * K;
        const int b0 = bit0 >> 3;
        const int s0 = bit0 & 7;
        sl[c * 4 + 0] = static_cast<uint8_t>(b0);
        sl[c * 4 + 1] = static_cast<uint8_t>((s0 + K > 8) ? (b0 + 1) : 0x80);
        sl[c * 4 + 2] = 0x80u;
        sl[c * 4 + 3] = 0x80u;
        vl[c] = static_cast<uint32_t>(s0);

        const int bit1 = (c + 8) * K;
        const int b1 = bit1 >> 3;
        const int s1 = bit1 & 7;
        sh[c * 4 + 0] = static_cast<uint8_t>(b1);
        sh[c * 4 + 1] = static_cast<uint8_t>((s1 + K > 8) ? (b1 + 1) : 0x80);
        sh[c * 4 + 2] = 0x80u;
        sh[c * 4 + 3] = 0x80u;
        vh[c] = static_cast<uint32_t>(s1);
    }
    shuf_lo = _mm256_load_si256(reinterpret_cast<const __m256i*>(sl));
    shuf_hi = _mm256_load_si256(reinterpret_cast<const __m256i*>(sh));
    shift_lo = _mm256_load_si256(reinterpret_cast<const __m256i*>(vl));
    shift_hi = _mm256_load_si256(reinterpret_cast<const __m256i*>(vh));
}

template<int K>
STRATA_IQR_AVX2_FN inline void unpack16_madg_codes_avx2(const uint8_t* ptr, __m256i shuf_lo, __m256i shuf_hi,
                                                        __m256i shift_lo, __m256i shift_hi, __m256i vk_mask,
                                                        __m256i& c0, __m256i& c1) noexcept {
    const __m256i raw = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr)));
    c0 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_shuffle_epi8(raw, shuf_lo), shift_lo), vk_mask);
    c1 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_shuffle_epi8(raw, shuf_hi), shift_hi), vk_mask);
}

template<int G, int K>
STRATA_IQR_AVX2_FN inline void decode_madg_tile16_gk_avx2(const uint8_t* cur_tile, const uint8_t* prev_tile,
                                                          const Form& form,
                                                          int8_t (&wtile)[kTileRows][kBlockK]) noexcept {
    constexpr int S = kTileRows / G;
    constexpr int SPAN = (12 + K - 1) / K;
    constexpr size_t STEP_BYTES = static_cast<size_t>(kBlockK / 8) * static_cast<size_t>(K);
    constexpr int MAX_LOAD_OFF = static_cast<int>(STEP_BYTES) - 16;
    const __m256i vk_mask = _mm256_set1_epi32((1 << K) - 1);
    const __m256i vst_mask = _mm256_set1_epi32(0xFFF);
    const __m256i vmask = _mm256_set1_epi32(0x3F3F3F3F);
    const __m256i vones = _mm256_set1_epi32(0x01010101);
    const __m256i vones16 = _mm256_set1_epi16(1);
    const __m256i voff = _mm256_set1_epi32(126);
    __m256i va[G];
    __m256i vb[G];
    for (int j = 0; j < G; ++j) {
        va[j] = _mm256_set1_epi32(static_cast<int>(form.mad_a_g[j] & 0xFFFFFFu));
        vb[j] = _mm256_set1_epi32(static_cast<int>(form.mad_b_g[j]));
    }
    __m256i shuf_lo_base, shuf_hi_base, shift_lo, shift_hi;
    make_madg_unpack_tables_avx2<K>(shuf_lo_base, shuf_hi_base, shift_lo, shift_hi);

    for (int cg = 0; cg < 8; ++cg) {
        const int col0 = cg * 16;
        const int byte0 = cg * 2 * K;
        const int load_off = (byte0 <= MAX_LOAD_OFF) ? byte0 : MAX_LOAD_OFF;
        const int delta = byte0 - load_off;
        const __m256i vdelta = _mm256_set1_epi8(static_cast<char>(delta));
        const __m256i shuf_lo = (delta == 0) ? shuf_lo_base : _mm256_add_epi8(shuf_lo_base, vdelta);
        const __m256i shuf_hi = (delta == 0) ? shuf_hi_base : _mm256_add_epi8(shuf_hi_base, vdelta);

        __m256i st0 = _mm256_setzero_si256();
        __m256i st1 = _mm256_setzero_si256();
        for (int seed = SPAN - 1; seed >= 1; --seed) {
            __m256i c0, c1;
            unpack16_madg_codes_avx2<K>(prev_tile + static_cast<size_t>(S - seed) * STEP_BYTES + load_off, shuf_lo,
                                        shuf_hi, shift_lo, shift_hi, vk_mask, c0, c1);
            st0 = _mm256_or_si256(_mm256_slli_epi32(st0, K), c0);
            st1 = _mm256_or_si256(_mm256_slli_epi32(st1, K), c1);
        }
        for (int s = 0; s < S; ++s) {
            __m256i c0, c1;
            unpack16_madg_codes_avx2<K>(cur_tile + static_cast<size_t>(s) * STEP_BYTES + load_off, shuf_lo, shuf_hi,
                                        shift_lo, shift_hi, vk_mask, c0, c1);
            st0 = _mm256_and_si256(_mm256_or_si256(_mm256_slli_epi32(st0, K), c0), vst_mask);
            st1 = _mm256_and_si256(_mm256_or_si256(_mm256_slli_epi32(st1, K), c1), vst_mask);
            for (int j = 0; j < G; ++j) {
                const __m256i h0 = _mm256_and_si256(_mm256_add_epi32(_mm256_mullo_epi32(st0, va[j]), vb[j]), vmask);
                const __m256i h1 = _mm256_and_si256(_mm256_add_epi32(_mm256_mullo_epi32(st1, va[j]), vb[j]), vmask);
                const __m256i r0 = _mm256_sub_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(h0, vones), vones16), voff);
                const __m256i r1 = _mm256_sub_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(h1, vones), vones16), voff);
                _mm_store_si128(reinterpret_cast<__m128i*>(&wtile[s * G + j][col0]), pack16_epi32_to_i8_avx2(r0, r1));
            }
        }
    }
}

STRATA_IQR_AVX2_FN inline void decode_madg_tile16_avx2(const WeightDev& w, int rt, int kb,
                                                       int8_t (&wtile)[kTileRows][kBlockK]) noexcept {
    const int nkb = w.cols / kBlockK;
    const int run_tiles = w.form.run_rows / kTileRows;
    const int rp = (rt % run_tiles == 0) ? (rt + run_tiles - 1) : (rt - 1);
    const size_t tile_stride = madg_tile_bytes(w.form.g, w.form.bits);
    const uint8_t* cur_tile =
        w.codes + (static_cast<size_t>(rt) * static_cast<size_t>(nkb) + static_cast<size_t>(kb)) * tile_stride;
    const uint8_t* prev_tile =
        w.codes + (static_cast<size_t>(rp) * static_cast<size_t>(nkb) + static_cast<size_t>(kb)) * tile_stride;
    if (w.form.g == 2 && w.form.bits == 5) decode_madg_tile16_gk_avx2<2, 5>(cur_tile, prev_tile, w.form, wtile);
    else if (w.form.g == 2 && w.form.bits == 3) decode_madg_tile16_gk_avx2<2, 3>(cur_tile, prev_tile, w.form, wtile);
    else if (w.form.g == 4 && w.form.bits == 5) decode_madg_tile16_gk_avx2<4, 5>(cur_tile, prev_tile, w.form, wtile);
    else decode_madg_tile16_gk_avx2<4, 7>(cur_tile, prev_tile, w.form, wtile);
}

STRATA_IQR_AVX2_FN inline void decode_trellis_tile16_avx2(const WeightDev& w, int rt, int kb, const int8_t* lut,
                                                          int8_t (&wtile)[kTileRows][kBlockK]) noexcept {
    if (w.form.kind == Kind::TrellisMadG) {
        decode_madg_tile16_avx2(w, rt, kb, wtile);
        return;
    }
    const int B = w.form.bits;
    const int udw = unit_dwords(B);
    const int nkb = w.cols / kBlockK;
    const int run_tiles = w.form.run_rows / kTileRows;
    const int rp = (rt % run_tiles == 0) ? (rt + run_tiles - 1) : (rt - 1);
    const auto* w_u32 = reinterpret_cast<const uint32_t*>(w.codes);
    const uint32_t* unit =
        w_u32 + (static_cast<size_t>(rt) * static_cast<size_t>(nkb) + static_cast<size_t>(kb)) * static_cast<size_t>(udw);
    const uint32_t* up_unit =
        w_u32 + (static_cast<size_t>(rp) * static_cast<size_t>(nkb) + static_cast<size_t>(kb)) * static_cast<size_t>(udw);
    const int L = w.form.state_bits;
    const uint32_t st_mask = (1u << static_cast<unsigned>(L)) - 1u;
    const uint32_t a24 = w.form.mad_a & 0xFFFFFFu;
    const uint32_t mb = w.form.mad_b;
    switch (B) {
        case 2: decode_trellis_tile16_b_avx2<2>(unit, up_unit, L, st_mask, a24, mb, lut, wtile); break;
        case 3: decode_trellis_tile16_b_avx2<3>(unit, up_unit, L, st_mask, a24, mb, lut, wtile); break;
        case 4: decode_trellis_tile16_b_avx2<4>(unit, up_unit, L, st_mask, a24, mb, lut, wtile); break;
        case 5: decode_trellis_tile16_b_avx2<5>(unit, up_unit, L, st_mask, a24, mb, lut, wtile); break;
        case 6: decode_trellis_tile16_b_avx2<6>(unit, up_unit, L, st_mask, a24, mb, lut, wtile); break;
        default: decode_trellis_tile16_b_avx2<7>(unit, up_unit, L, st_mask, a24, mb, lut, wtile); break;
    }
}

// Single-token 16-row tile dot on pure AVX2: for TrellisMad (|w| <= 126), abs(x) is computed ONCE and shared across
// all 16 rows (bit-exact for ALL int8_t x including -128 since 2 * 128 * 126 = 32256 <= 32767).
STRATA_IQR_AVX2_FN inline void dot128_tile16_m1_mad_avx2(const int8_t (&wtile)[kTileRows][kBlockK], const int8_t* xb,
                                                         int32_t (&dots)[kTileRows]) noexcept {
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb));
    const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb + 32));
    const __m256i x2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb + 64));
    const __m256i x3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb + 96));
    const __m256i ax0 = _mm256_abs_epi8(x0);
    const __m256i ax1 = _mm256_abs_epi8(x1);
    const __m256i ax2 = _mm256_abs_epi8(x2);
    const __m256i ax3 = _mm256_abs_epi8(x3);
    for (int q = 0; q < kTileRows; q += 4) {
        __m256i a0 = _mm256_madd_epi16(
            _mm256_maddubs_epi16(ax0, _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(wtile[q + 0])), x0)),
            ones16);
        __m256i a1 = _mm256_madd_epi16(
            _mm256_maddubs_epi16(ax0, _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(wtile[q + 1])), x0)),
            ones16);
        __m256i a2 = _mm256_madd_epi16(
            _mm256_maddubs_epi16(ax0, _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(wtile[q + 2])), x0)),
            ones16);
        __m256i a3 = _mm256_madd_epi16(
            _mm256_maddubs_epi16(ax0, _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(wtile[q + 3])), x0)),
            ones16);

        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(
            _mm256_maddubs_epi16(ax1, _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(wtile[q + 0] + 32)), x1)),
            ones16));
        a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(
            _mm256_maddubs_epi16(ax1, _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(wtile[q + 1] + 32)), x1)),
            ones16));
        a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(
            _mm256_maddubs_epi16(ax1, _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(wtile[q + 2] + 32)), x1)),
            ones16));
        a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(
            _mm256_maddubs_epi16(ax1, _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(wtile[q + 3] + 32)), x1)),
            ones16));

        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(
            _mm256_maddubs_epi16(ax2, _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(wtile[q + 0] + 64)), x2)),
            ones16));
        a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(
            _mm256_maddubs_epi16(ax2, _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(wtile[q + 1] + 64)), x2)),
            ones16));
        a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(
            _mm256_maddubs_epi16(ax2, _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(wtile[q + 2] + 64)), x2)),
            ones16));
        a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(
            _mm256_maddubs_epi16(ax2, _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(wtile[q + 3] + 64)), x2)),
            ones16));

        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(
            _mm256_maddubs_epi16(ax3, _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(wtile[q + 0] + 96)), x3)),
            ones16));
        a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(
            _mm256_maddubs_epi16(ax3, _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(wtile[q + 1] + 96)), x3)),
            ones16));
        a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(
            _mm256_maddubs_epi16(ax3, _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(wtile[q + 2] + 96)), x3)),
            ones16));
        a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(
            _mm256_maddubs_epi16(ax3, _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(wtile[q + 3] + 96)), x3)),
            ones16));

        _mm_storeu_si128(reinterpret_cast<__m128i*>(dots + q), hsum4_ymm_epi32(a0, a1, a2, a3));
    }
}

template<int MB>
STRATA_IQR_AVX2_FN inline void dot128_tile16_mN_avx2(const int8_t (&wtile)[kTileRows][kBlockK], const int8_t* xq_base,
                                                     size_t k_stride, bool use_fast_abs_w,
                                                     int32_t (&dots)[MB][kTileRows]) noexcept {
    if (use_fast_abs_w) {
        const __m256i ones16 = _mm256_set1_epi16(1);
        if constexpr (MB == 8) {
            const size_t k3 = k_stride * 3;
            const int8_t* x0 = xq_base;
            const int8_t* x4 = xq_base + k_stride * 4;
            for (int q = 0; q < kTileRows; ++q) {
                __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256(), a2 = _mm256_setzero_si256(),
                        a3 = _mm256_setzero_si256();
                __m256i a4 = _mm256_setzero_si256(), a5 = _mm256_setzero_si256(), a6 = _mm256_setzero_si256(),
                        a7 = _mm256_setzero_si256();
                for (int off = 0; off < kBlockK; off += 32) {
                    const __m256i wv = _mm256_load_si256(reinterpret_cast<const __m256i*>(wtile[q] + off));
                    const __m256i aw = _mm256_abs_epi8(wv);
                    a0 = _mm256_add_epi32(
                        a0, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + off)), wv)), ones16));
                    a1 = _mm256_add_epi32(
                        a1, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + k_stride + off)), wv)), ones16));
                    a2 = _mm256_add_epi32(
                        a2, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + 2 * k_stride + off)), wv)), ones16));
                    a3 = _mm256_add_epi32(
                        a3, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + k3 + off)), wv)), ones16));
                    a4 = _mm256_add_epi32(
                        a4, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x4 + off)), wv)), ones16));
                    a5 = _mm256_add_epi32(
                        a5, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x4 + k_stride + off)), wv)), ones16));
                    a6 = _mm256_add_epi32(
                        a6, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x4 + 2 * k_stride + off)), wv)), ones16));
                    a7 = _mm256_add_epi32(
                        a7, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x4 + k3 + off)), wv)), ones16));
                }
                alignas(16) int32_t t0[4], t1[4];
                _mm_store_si128(reinterpret_cast<__m128i*>(t0), hsum4_ymm_epi32(a0, a1, a2, a3));
                _mm_store_si128(reinterpret_cast<__m128i*>(t1), hsum4_ymm_epi32(a4, a5, a6, a7));
                for (int m = 0; m < 4; ++m) {
                    dots[m][q] = t0[m];
                    dots[m + 4][q] = t1[m];
                }
            }
            return;
        } else if constexpr (MB == 4) {
            const size_t k3 = k_stride * 3;
            const int8_t* x0 = xq_base;
            for (int q = 0; q < kTileRows; ++q) {
                __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256(), a2 = _mm256_setzero_si256(),
                        a3 = _mm256_setzero_si256();
                for (int off = 0; off < kBlockK; off += 32) {
                    const __m256i wv = _mm256_load_si256(reinterpret_cast<const __m256i*>(wtile[q] + off));
                    const __m256i aw = _mm256_abs_epi8(wv);
                    a0 = _mm256_add_epi32(
                        a0, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + off)), wv)), ones16));
                    a1 = _mm256_add_epi32(
                        a1, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + k_stride + off)), wv)), ones16));
                    a2 = _mm256_add_epi32(
                        a2, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + 2 * k_stride + off)), wv)), ones16));
                    a3 = _mm256_add_epi32(
                        a3, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + k3 + off)), wv)), ones16));
                }
                alignas(16) int32_t t0[4];
                _mm_store_si128(reinterpret_cast<__m128i*>(t0), hsum4_ymm_epi32(a0, a1, a2, a3));
                for (int m = 0; m < 4; ++m) dots[m][q] = t0[m];
            }
            return;
        } else {
            for (int q = 0; q < kTileRows; q += 2) {
                __m256i a0[MB], a1[MB];
                for (int m = 0; m < MB; ++m) {
                    a0[m] = _mm256_setzero_si256();
                    a1[m] = _mm256_setzero_si256();
                }
                for (int off = 0; off < kBlockK; off += 32) {
                    const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(wtile[q + 0] + off));
                    const __m256i aw0 = _mm256_abs_epi8(w0);
                    const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(wtile[q + 1] + off));
                    const __m256i aw1 = _mm256_abs_epi8(w1);
                    for (int m = 0; m < MB; ++m) {
                        const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq_base + m * k_stride + off));
                        a0[m] = _mm256_add_epi32(a0[m], _mm256_madd_epi16(_mm256_maddubs_epi16(aw0, _mm256_sign_epi8(xv, w0)), ones16));
                        a1[m] = _mm256_add_epi32(a1[m], _mm256_madd_epi16(_mm256_maddubs_epi16(aw1, _mm256_sign_epi8(xv, w1)), ones16));
                    }
                }
                for (int m = 0; m < MB; ++m) {
                    dots[m][q + 0] = hsum_ymm_epi32(a0[m]);
                    dots[m][q + 1] = hsum_ymm_epi32(a1[m]);
                }
            }
            return;
        }
    }
    for (int m = 0; m < MB; ++m) {
        const int8_t* xm = xq_base + static_cast<size_t>(m) * k_stride;
        for (int q = 0; q < kTileRows; ++q) dots[m][q] = dot128_i8_exact_avx2(wtile[q], xm);
    }
}

template<int MB>
STRATA_IQR_AVX2_FN inline void trellis_accum_mb_avx2(const int8_t (&wtile)[kTileRows][kBlockK], const int8_t* xq,
                                                     const float* xs, int m0, int kb, int K, int nkb, const int8_t* lut,
                                                     bool use_fast_abs_w, __m256 ws_lo, __m256 ws_hi,
                                                     float* acc_buf) noexcept {
    const int8_t* xq_base = xq + static_cast<size_t>(m0) * static_cast<size_t>(K) + static_cast<size_t>(kb) * kBlockK;
    alignas(32) int32_t dots[MB][kTileRows];
    if constexpr (MB == 1) {
        if (lut == nullptr) dot128_tile16_m1_mad_avx2(wtile, xq_base, dots[0]);
        else dot128_tile16_mN_avx2<1>(wtile, xq_base, static_cast<size_t>(K), use_fast_abs_w, dots);
    } else {
        dot128_tile16_mN_avx2<MB>(wtile, xq_base, static_cast<size_t>(K), use_fast_abs_w, dots);
    }
    for (int j = 0; j < MB; ++j) {
        const __m256 vx = _mm256_set1_ps(xs[static_cast<size_t>(m0 + j) * static_cast<size_t>(nkb) + static_cast<size_t>(kb)]);
        float* am = acc_buf + static_cast<size_t>(m0 + j) * kTileRows;
        const __m256 acc_lo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(dots[j]))),
                                              _mm256_mul_ps(ws_lo, vx), _mm256_loadu_ps(am));
        const __m256 acc_hi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(dots[j] + 8))),
                                              _mm256_mul_ps(ws_hi, vx), _mm256_loadu_ps(am + 8));
        _mm256_storeu_ps(am, acc_lo);
        _mm256_storeu_ps(am + 8, acc_hi);
    }
}

STRATA_IQR_AVX2_FN void gemm_rows_trellis_avx2(const WeightDev& w, const int8_t* xq, const float* xs, int M, int r0,
                                               int r1, float* y, int64_t ldy, bool add, float* acc_buf) noexcept {
    const int K = w.cols;
    const int nkb = K / kBlockK;
    const int8_t* lut = (w.form.kind == Kind::TrellisLut) ? w.lut : nullptr;
    const auto* cf = (w.form.scale == ScaleKind::RowF32) ? static_cast<const float*>(w.scale2) : nullptr;
    const bool is_row_f32 = (w.form.scale == ScaleKind::RowF32);
    const bool x_has_n128 = any_x_neg128_avx2(xq, static_cast<size_t>(M) * static_cast<size_t>(K));
    const bool use_fast_abs_w = !x_has_n128;
    alignas(64) int8_t wtile[kTileRows][kBlockK];
    const int rt0 = r0 / kTileRows;
    const int rt1 = r1 / kTileRows;

    for (int rt = rt0; rt < rt1; ++rt) {
        const int row0 = rt * kTileRows;
        __m256 rs_lo = _mm256_setzero_ps();
        __m256 rs_hi = _mm256_setzero_ps();
        if (is_row_f32) {
            const auto* rs = static_cast<const float*>(w.scale) + row0;
            rs_lo = _mm256_loadu_ps(rs);
            rs_hi = _mm256_loadu_ps(rs + 8);
        }
        if (M == 1) {
            __m256 acc_lo = _mm256_setzero_ps();
            __m256 acc_hi = _mm256_setzero_ps();
            for (int kb = 0; kb < nkb; ++kb) {
                decode_trellis_tile16_avx2(w, rt, kb, lut, wtile);
                const int8_t* xb = xq + static_cast<size_t>(kb) * kBlockK;
                alignas(32) int32_t dots[kTileRows];
                if (lut == nullptr) {
                    dot128_tile16_m1_mad_avx2(wtile, xb, dots);
                } else {
                    int32_t d1[1][kTileRows];
                    dot128_tile16_mN_avx2<1>(wtile, xb, static_cast<size_t>(K), use_fast_abs_w, d1);
                    std::memcpy(dots, d1[0], sizeof(dots));
                }
                __m256 ws_lo, ws_hi;
                load_tile16_scales_avx2(w, rt, kb, nkb, cf, ws_lo, ws_hi);
                const __m256 vx = _mm256_set1_ps(xs[kb]);
                acc_lo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(dots))),
                                         _mm256_mul_ps(ws_lo, vx), acc_lo);
                acc_hi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(dots + 8))),
                                         _mm256_mul_ps(ws_hi, vx), acc_hi);
            }
            store_tile16_row_avx2(y + row0, acc_lo, acc_hi, is_row_f32, rs_lo, rs_hi, add);
            continue;
        }

        std::memset(acc_buf, 0, static_cast<size_t>(M) * kTileRows * sizeof(float));
        for (int kb = 0; kb < nkb; ++kb) {
            decode_trellis_tile16_avx2(w, rt, kb, lut, wtile);
            __m256 ws_lo, ws_hi;
            load_tile16_scales_avx2(w, rt, kb, nkb, cf, ws_lo, ws_hi);
            for (int m0 = 0; m0 < M;) {
                const int mb = next_mb_avx2(M - m0);
                if (mb == 8) trellis_accum_mb_avx2<8>(wtile, xq, xs, m0, kb, K, nkb, lut, use_fast_abs_w, ws_lo, ws_hi, acc_buf);
                else if (mb == 4) trellis_accum_mb_avx2<4>(wtile, xq, xs, m0, kb, K, nkb, lut, use_fast_abs_w, ws_lo, ws_hi, acc_buf);
                else if (mb == 2) trellis_accum_mb_avx2<2>(wtile, xq, xs, m0, kb, K, nkb, lut, use_fast_abs_w, ws_lo, ws_hi, acc_buf);
                else trellis_accum_mb_avx2<1>(wtile, xq, xs, m0, kb, K, nkb, lut, use_fast_abs_w, ws_lo, ws_hi, acc_buf);
                m0 += mb;
            }
        }
        for (int m = 0; m < M; ++m) {
            const float* am = acc_buf + static_cast<size_t>(m) * kTileRows;
            float* ym = y + static_cast<size_t>(m) * static_cast<size_t>(ldy) + row0;
            store_tile16_row_avx2(ym, _mm256_loadu_ps(am), _mm256_loadu_ps(am + 8), is_row_f32, rs_lo, rs_hi, add);
        }
    }
}

// =================================================================================================
// AVX-VNNI + FMA kernels (VEX vpdpbusd: Alder Lake / Raptor Lake / Core Ultra / Meteor Lake)
// =================================================================================================

#if STRATA_AVXVNNI

STRATA_IQR_AVXVNNI_FN int32_t dot128_i8_avxvnni(const int8_t* w, const int8_t* xb) noexcept {
    const __m256i flip = _mm256_set1_epi8(static_cast<char>(0x80));
    const __m256i ones = _mm256_set1_epi32(0x01010101);
    const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb));
    const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb + 32));
    const __m256i x2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb + 64));
    const __m256i x3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb + 96));
    __m256i sx = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), ones, x0);
    sx = _mm256_dpbusd_avx_epi32(sx, ones, x1);
    sx = _mm256_dpbusd_avx_epi32(sx, ones, x2);
    sx = _mm256_dpbusd_avx_epi32(sx, ones, x3);
    __m256i acc = _mm256_dpbusd_avx_epi32(
        _mm256_setzero_si256(), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w)), flip), x0);
    acc = _mm256_dpbusd_avx_epi32(
        acc, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 32)), flip), x1);
    acc = _mm256_dpbusd_avx_epi32(
        acc, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 64)), flip), x2);
    acc = _mm256_dpbusd_avx_epi32(
        acc, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 96)), flip), x3);
    return hsum_ymm_epi32(acc) - (hsum_ymm_epi32(sx) << 7);
}

// Computes transposed x_bias_t[g * M + m] = sum(xq[m][g*GRP .. (g+1)*GRP-1]) * 128 so any contiguous token tile
// [m0 .. m0 + MB) at group g can be loaded with a single SIMD vector load.
template<int GRP>
STRATA_IQR_AVXVNNI_FN void compute_x_bias_avxvnni(const int8_t* xq, int M, int K, int32_t* x_bias_t) noexcept {
    constexpr int N_CHUNKS = GRP / 32;
    const int ngrp = K / GRP;
    const __m256i ones = _mm256_set1_epi32(0x01010101);
    for (int m = 0; m < M; ++m) {
        const int8_t* xm = xq + static_cast<size_t>(m) * static_cast<size_t>(K);
        for (int g = 0; g < ngrp; ++g) {
            const int8_t* xg = xm + static_cast<size_t>(g) * GRP;
            __m256i sx = _mm256_setzero_si256();
            for (int c = 0; c < N_CHUNKS; ++c) {
                sx = _mm256_dpbusd_avx_epi32(sx, ones, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xg + static_cast<size_t>(c) * 32)));
            }
            x_bias_t[static_cast<size_t>(g) * static_cast<size_t>(M) + static_cast<size_t>(m)] = hsum_ymm_epi32(sx) << 7;
        }
    }
}

template<int GRP, I8ScaleTag TAG>
STRATA_IQR_AVXVNNI_FN void signed_i8_row_m12_avxvnni(const WeightDev& w, const int8_t* xq, const float* xs,
                                                     const float (*xs_tile)[16], const int32_t* x_bias_t, int M,
                                                     int m0, int r, int K, int ngrp, float* y, int64_t ldy,
                                                     bool add) noexcept {
    constexpr int N_CHUNKS = GRP / 32;
    const __m256i flip = _mm256_set1_epi8(static_cast<char>(0x80));
    const int8_t* wp = reinterpret_cast<const int8_t*>(w.codes) + static_cast<size_t>(r) * static_cast<size_t>(K);
    const size_t k1 = static_cast<size_t>(K);
    const size_t k3 = k1 * 3;
    const int8_t* x0 = xq + static_cast<size_t>(m0) * k1;
    const int8_t* x4 = x0 + k1 * 4;
    const int8_t* x8 = x0 + k1 * 8;
    const auto* cf = (TAG == I8ScaleTag::RowF32) ? static_cast<const float*>(w.scale2) : nullptr;
    const auto* sp16 = (TAG == I8ScaleTag::Bf16Group128)
                           ? (static_cast<const uint16_t*>(w.scale) + static_cast<size_t>(r) * static_cast<size_t>(ngrp))
                           : nullptr;
    const auto* sp8 = (TAG == I8ScaleTag::U8Group256RowBf16)
                          ? (static_cast<const uint8_t*>(w.scale) + static_cast<size_t>(r) * static_cast<size_t>(ngrp))
                          : nullptr;
    const float s2r = (TAG == I8ScaleTag::U8Group256RowBf16)
                          ? f32_from_bf16(static_cast<const uint16_t*>(w.scale2)[r])
                          : 1.0f;

    __m256 acc01 = _mm256_setzero_ps();
    __m128 acc2 = _mm_setzero_ps();
    for (int g = 0; g < ngrp; ++g) {
        __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256(), a2 = _mm256_setzero_si256(),
                a3 = _mm256_setzero_si256();
        __m256i a4 = _mm256_setzero_si256(), a5 = _mm256_setzero_si256(), a6 = _mm256_setzero_si256(),
                a7 = _mm256_setzero_si256();
        __m256i a8 = _mm256_setzero_si256(), a9 = _mm256_setzero_si256(), a10 = _mm256_setzero_si256(),
                a11 = _mm256_setzero_si256();
        for (int c = 0; c < N_CHUNKS; ++c) {
            const int off = c * 32;
            const __m256i wv = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + off)), flip);
            a0 = _mm256_dpbusd_avx_epi32(a0, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + off)));
            a1 = _mm256_dpbusd_avx_epi32(a1, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + k1 + off)));
            a2 = _mm256_dpbusd_avx_epi32(a2, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + 2 * k1 + off)));
            a3 = _mm256_dpbusd_avx_epi32(a3, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + k3 + off)));
            a4 = _mm256_dpbusd_avx_epi32(a4, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x4 + off)));
            a5 = _mm256_dpbusd_avx_epi32(a5, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x4 + k1 + off)));
            a6 = _mm256_dpbusd_avx_epi32(a6, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x4 + 2 * k1 + off)));
            a7 = _mm256_dpbusd_avx_epi32(a7, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x4 + k3 + off)));
            a8 = _mm256_dpbusd_avx_epi32(a8, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x8 + off)));
            a9 = _mm256_dpbusd_avx_epi32(a9, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x8 + k1 + off)));
            a10 = _mm256_dpbusd_avx_epi32(a10, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x8 + 2 * k1 + off)));
            a11 = _mm256_dpbusd_avx_epi32(a11, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x8 + k3 + off)));
        }
        wp += GRP;
        x0 += GRP;
        x4 += GRP;
        x8 += GRP;
        const int32_t* xb = x_bias_t + static_cast<size_t>(g) * static_cast<size_t>(M) + static_cast<size_t>(m0);
        const __m128i d0 = _mm_sub_epi32(hsum4_ymm_epi32(a0, a1, a2, a3), _mm_loadu_si128(reinterpret_cast<const __m128i*>(xb)));
        const __m128i d1 = _mm_sub_epi32(hsum4_ymm_epi32(a4, a5, a6, a7), _mm_loadu_si128(reinterpret_cast<const __m128i*>(xb + 4)));
        const __m128i d2 = _mm_sub_epi32(hsum4_ymm_epi32(a8, a9, a10, a11), _mm_loadu_si128(reinterpret_cast<const __m128i*>(xb + 8)));
        const __m256 df01 = _mm256_cvtepi32_ps(_mm256_inserti128_si256(_mm256_castsi128_si256(d0), d1, 1));
        const __m128 df2 = _mm_cvtepi32_ps(d2);
        float ws = 1.0f;
        if constexpr (TAG == I8ScaleTag::RowF32) ws = cf ? cf[g] : 1.0f;
        else if constexpr (TAG == I8ScaleTag::Bf16Group128) ws = f32_from_bf16(sp16[g]);
        else ws = static_cast<float>(sp8[g]) * s2r;
        __m256 vxs01;
        __m128 vxs2;
        if (xs_tile != nullptr) {
            vxs01 = _mm256_loadu_ps(xs_tile[g]);
            vxs2 = _mm_loadu_ps(xs_tile[g] + 8);
        } else {
            const size_t ng = static_cast<size_t>(ngrp);
            const float* xp = xs + static_cast<size_t>(m0) * ng + static_cast<size_t>(g);
            vxs01 = _mm256_setr_ps(xp[0], xp[ng], xp[2 * ng], xp[3 * ng], xp[4 * ng], xp[5 * ng], xp[6 * ng], xp[7 * ng]);
            vxs2 = _mm_setr_ps(xp[8 * ng], xp[9 * ng], xp[10 * ng], xp[11 * ng]);
        }
        acc01 = _mm256_fmadd_ps(df01, _mm256_mul_ps(_mm256_set1_ps(ws), vxs01), acc01);
        acc2 = _mm_fmadd_ps(df2, _mm_mul_ps(_mm_set1_ps(ws), vxs2), acc2);
    }
    if constexpr (TAG == I8ScaleTag::RowF32) {
        const float rsv = static_cast<const float*>(w.scale)[r];
        acc01 = _mm256_mul_ps(acc01, _mm256_set1_ps(rsv));
        acc2 = _mm_mul_ps(acc2, _mm_set1_ps(rsv));
    }
    alignas(32) float out12[12];
    _mm256_store_ps(out12, acc01);
    _mm_store_ps(out12 + 8, acc2);
    for (int m = 0; m < 12; ++m) {
        float& dst = y[static_cast<size_t>(m0 + m) * static_cast<size_t>(ldy) + static_cast<size_t>(r)];
        dst = add ? (dst + out12[m]) : out12[m];
    }
}

template<int GRP, I8ScaleTag TAG>
STRATA_IQR_AVXVNNI_FN void signed_i8_row_m8_avxvnni(const WeightDev& w, const int8_t* xq, const float* xs,
                                                    const float (*xs_tile)[16], const int32_t* x_bias_t, int M,
                                                    int m0, int r, int K, int ngrp, float* y, int64_t ldy,
                                                    bool add) noexcept {
    constexpr int N_CHUNKS = GRP / 32;
    const __m256i flip = _mm256_set1_epi8(static_cast<char>(0x80));
    const int8_t* wp = reinterpret_cast<const int8_t*>(w.codes) + static_cast<size_t>(r) * static_cast<size_t>(K);
    const size_t k1 = static_cast<size_t>(K);
    const size_t k3 = k1 * 3;
    const int8_t* x0 = xq + static_cast<size_t>(m0) * k1;
    const int8_t* x4 = x0 + k1 * 4;
    const auto* cf = (TAG == I8ScaleTag::RowF32) ? static_cast<const float*>(w.scale2) : nullptr;
    const auto* sp16 = (TAG == I8ScaleTag::Bf16Group128)
                           ? (static_cast<const uint16_t*>(w.scale) + static_cast<size_t>(r) * static_cast<size_t>(ngrp))
                           : nullptr;
    const auto* sp8 = (TAG == I8ScaleTag::U8Group256RowBf16)
                          ? (static_cast<const uint8_t*>(w.scale) + static_cast<size_t>(r) * static_cast<size_t>(ngrp))
                          : nullptr;
    const float s2r = (TAG == I8ScaleTag::U8Group256RowBf16)
                          ? f32_from_bf16(static_cast<const uint16_t*>(w.scale2)[r])
                          : 1.0f;

    __m256 acc = _mm256_setzero_ps();
    for (int g = 0; g < ngrp; ++g) {
        __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256(), a2 = _mm256_setzero_si256(),
                a3 = _mm256_setzero_si256();
        __m256i a4 = _mm256_setzero_si256(), a5 = _mm256_setzero_si256(), a6 = _mm256_setzero_si256(),
                a7 = _mm256_setzero_si256();
        for (int c = 0; c < N_CHUNKS; ++c) {
            const int off = c * 32;
            const __m256i wv = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + off)), flip);
            a0 = _mm256_dpbusd_avx_epi32(a0, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + off)));
            a1 = _mm256_dpbusd_avx_epi32(a1, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + k1 + off)));
            a2 = _mm256_dpbusd_avx_epi32(a2, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + 2 * k1 + off)));
            a3 = _mm256_dpbusd_avx_epi32(a3, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + k3 + off)));
            a4 = _mm256_dpbusd_avx_epi32(a4, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x4 + off)));
            a5 = _mm256_dpbusd_avx_epi32(a5, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x4 + k1 + off)));
            a6 = _mm256_dpbusd_avx_epi32(a6, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x4 + 2 * k1 + off)));
            a7 = _mm256_dpbusd_avx_epi32(a7, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x4 + k3 + off)));
        }
        wp += GRP;
        x0 += GRP;
        x4 += GRP;
        const int32_t* xb = x_bias_t + static_cast<size_t>(g) * static_cast<size_t>(M) + static_cast<size_t>(m0);
        const __m128i d0 = _mm_sub_epi32(hsum4_ymm_epi32(a0, a1, a2, a3), _mm_loadu_si128(reinterpret_cast<const __m128i*>(xb)));
        const __m128i d1 = _mm_sub_epi32(hsum4_ymm_epi32(a4, a5, a6, a7), _mm_loadu_si128(reinterpret_cast<const __m128i*>(xb + 4)));
        const __m256 df = _mm256_cvtepi32_ps(_mm256_inserti128_si256(_mm256_castsi128_si256(d0), d1, 1));
        float ws = 1.0f;
        if constexpr (TAG == I8ScaleTag::RowF32) ws = cf ? cf[g] : 1.0f;
        else if constexpr (TAG == I8ScaleTag::Bf16Group128) ws = f32_from_bf16(sp16[g]);
        else ws = static_cast<float>(sp8[g]) * s2r;
        __m256 vxs;
        if (xs_tile != nullptr) {
            vxs = _mm256_loadu_ps(xs_tile[g]);
        } else {
            const size_t ng = static_cast<size_t>(ngrp);
            const float* xp = xs + static_cast<size_t>(m0) * ng + static_cast<size_t>(g);
            vxs = _mm256_setr_ps(xp[0], xp[ng], xp[2 * ng], xp[3 * ng], xp[4 * ng], xp[5 * ng], xp[6 * ng], xp[7 * ng]);
        }
        acc = _mm256_fmadd_ps(df, _mm256_mul_ps(_mm256_set1_ps(ws), vxs), acc);
    }
    if constexpr (TAG == I8ScaleTag::RowF32) {
        acc = _mm256_mul_ps(acc, _mm256_set1_ps(static_cast<const float*>(w.scale)[r]));
    }
    alignas(32) float out8[8];
    _mm256_store_ps(out8, acc);
    for (int m = 0; m < 8; ++m) {
        float& dst = y[static_cast<size_t>(m0 + m) * static_cast<size_t>(ldy) + static_cast<size_t>(r)];
        dst = add ? (dst + out8[m]) : out8[m];
    }
}

template<int NR, int GRP, I8ScaleTag TAG>
STRATA_IQR_AVXVNNI_FN void signed_i8_rows_m4_avxvnni(const WeightDev& w, const int8_t* xq, const float* xs,
                                                     const float (*xs_tile)[16], const int32_t* x_bias_t, int M,
                                                     int m0, int r0, int K, int ngrp, float* y, int64_t ldy,
                                                     bool add) noexcept {
    constexpr int N_CHUNKS = GRP / 32;
    const __m256i flip = _mm256_set1_epi8(static_cast<char>(0x80));
    const auto* w8 = reinterpret_cast<const int8_t*>(w.codes);
    const size_t k1 = static_cast<size_t>(K);
    const size_t k3 = k1 * 3;
    const int8_t* wp[NR];
    for (int j = 0; j < NR; ++j) wp[j] = w8 + static_cast<size_t>(r0 + j) * k1;
    const int8_t* x0 = xq + static_cast<size_t>(m0) * k1;
    const auto* cf = (TAG == I8ScaleTag::RowF32) ? static_cast<const float*>(w.scale2) : nullptr;
    const uint16_t* sp16[NR] = {};
    const uint8_t* sp8[NR] = {};
    float s2r[NR] = {};
    for (int j = 0; j < NR; ++j) {
        if constexpr (TAG == I8ScaleTag::Bf16Group128) {
            sp16[j] = static_cast<const uint16_t*>(w.scale) + static_cast<size_t>(r0 + j) * static_cast<size_t>(ngrp);
        } else if constexpr (TAG == I8ScaleTag::U8Group256RowBf16) {
            sp8[j] = static_cast<const uint8_t*>(w.scale) + static_cast<size_t>(r0 + j) * static_cast<size_t>(ngrp);
            s2r[j] = f32_from_bf16(static_cast<const uint16_t*>(w.scale2)[r0 + j]);
        }
    }

    __m128 acc[NR];
    for (int j = 0; j < NR; ++j) acc[j] = _mm_setzero_ps();
    for (int g = 0; g < ngrp; ++g) {
        __m256i a[NR][4];
        for (int j = 0; j < NR; ++j) {
            for (int m = 0; m < 4; ++m) a[j][m] = _mm256_setzero_si256();
        }
        for (int c = 0; c < N_CHUNKS; ++c) {
            const int off = c * 32;
            const __m256i xv0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + off));
            const __m256i xv1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + k1 + off));
            const __m256i xv2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + 2 * k1 + off));
            const __m256i xv3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + k3 + off));
            for (int j = 0; j < NR; ++j) {
                const __m256i wv = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp[j] + off)), flip);
                a[j][0] = _mm256_dpbusd_avx_epi32(a[j][0], wv, xv0);
                a[j][1] = _mm256_dpbusd_avx_epi32(a[j][1], wv, xv1);
                a[j][2] = _mm256_dpbusd_avx_epi32(a[j][2], wv, xv2);
                a[j][3] = _mm256_dpbusd_avx_epi32(a[j][3], wv, xv3);
            }
        }
        for (int j = 0; j < NR; ++j) wp[j] += GRP;
        x0 += GRP;
        const int32_t* xb = x_bias_t + static_cast<size_t>(g) * static_cast<size_t>(M) + static_cast<size_t>(m0);
        const __m128i vb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xb));
        __m128 vxs;
        if (xs_tile != nullptr) {
            vxs = _mm_loadu_ps(xs_tile[g]);
        } else {
            const size_t ng = static_cast<size_t>(ngrp);
            const float* xp = xs + static_cast<size_t>(m0) * ng + static_cast<size_t>(g);
            vxs = _mm_setr_ps(xp[0], xp[ng], xp[2 * ng], xp[3 * ng]);
        }
        for (int j = 0; j < NR; ++j) {
            const __m128 df = _mm_cvtepi32_ps(_mm_sub_epi32(hsum4_ymm_epi32(a[j][0], a[j][1], a[j][2], a[j][3]), vb));
            float ws = 1.0f;
            if constexpr (TAG == I8ScaleTag::RowF32) ws = cf ? cf[g] : 1.0f;
            else if constexpr (TAG == I8ScaleTag::Bf16Group128) ws = f32_from_bf16(sp16[j][g]);
            else ws = static_cast<float>(sp8[j][g]) * s2r[j];
            acc[j] = _mm_fmadd_ps(df, _mm_mul_ps(_mm_set1_ps(ws), vxs), acc[j]);
        }
    }
    for (int j = 0; j < NR; ++j) {
        if constexpr (TAG == I8ScaleTag::RowF32) {
            acc[j] = _mm_mul_ps(acc[j], _mm_set1_ps(static_cast<const float*>(w.scale)[r0 + j]));
        }
        alignas(16) float out4[4];
        _mm_store_ps(out4, acc[j]);
        for (int m = 0; m < 4; ++m) {
            float& dst = y[static_cast<size_t>(m0 + m) * static_cast<size_t>(ldy) + static_cast<size_t>(r0 + j)];
            dst = add ? (dst + out4[m]) : out4[m];
        }
    }
}

template<int NR, int MB, int GRP>
STRATA_IQR_AVXVNNI_FN inline void dot_grp_i8_avxvnni(const int8_t* const (&w_ptrs)[NR],
                                                     const int8_t* const (&x_ptrs)[MB], const int32_t (&bias_m)[MB],
                                                     int32_t (&out)[NR][MB]) noexcept {
    constexpr int N_CHUNKS = GRP / 32;
    const __m256i flip = _mm256_set1_epi8(static_cast<char>(0x80));
    __m256i a[NR][MB];
    for (int r = 0; r < NR; ++r) {
        for (int m = 0; m < MB; ++m) a[r][m] = _mm256_setzero_si256();
    }
    for (int c = 0; c < N_CHUNKS; ++c) {
        const int off = c * 32;
        if constexpr (MB == 1) {
            const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_ptrs[0] + off));
            for (int r = 0; r < NR; ++r) {
                const __m256i wv =
                    _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_ptrs[r] + off)), flip);
                a[r][0] = _mm256_dpbusd_avx_epi32(a[r][0], wv, xv);
            }
        } else {
            for (int r = 0; r < NR; ++r) {
                const __m256i wv =
                    _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_ptrs[r] + off)), flip);
                for (int m = 0; m < MB; ++m) {
                    a[r][m] = _mm256_dpbusd_avx_epi32(
                        a[r][m], wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_ptrs[m] + off)));
                }
            }
        }
    }
    if constexpr (MB == 1 && (NR == 4 || NR == 8)) {
        constexpr int r1 = (NR >= 4) ? 1 : 0;
        constexpr int r2 = (NR >= 4) ? 2 : 0;
        constexpr int r3 = (NR >= 4) ? 3 : 0;
        const __m128i vb = _mm_set1_epi32(bias_m[0]);
        for (int r = 0; r < NR; r += 4) {
            alignas(16) int32_t tmp[4];
            _mm_store_si128(reinterpret_cast<__m128i*>(tmp),
                            _mm_sub_epi32(hsum4_ymm_epi32(a[r + 0][0], a[r + r1][0], a[r + r2][0], a[r + r3][0]), vb));
            for (int j = 0; j < 4; ++j) out[r + j][0] = tmp[j];
        }
    } else if constexpr (NR == 4) {
        constexpr int r1 = (NR >= 4) ? 1 : 0;
        constexpr int r2 = (NR >= 4) ? 2 : 0;
        constexpr int r3 = (NR >= 4) ? 3 : 0;
        for (int m = 0; m < MB; ++m) {
            alignas(16) int32_t tmp[4];
            _mm_store_si128(reinterpret_cast<__m128i*>(tmp),
                            _mm_sub_epi32(hsum4_ymm_epi32(a[0][m], a[r1][m], a[r2][m], a[r3][m]), _mm_set1_epi32(bias_m[m])));
            for (int r = 0; r < 4; ++r) out[r][m] = tmp[r];
        }
    } else {
        for (int r = 0; r < NR; ++r) {
            for (int m = 0; m < MB; ++m) out[r][m] = hsum_ymm_epi32(a[r][m]) - bias_m[m];
        }
    }
}

template<int NR, int MB, int GRP>
STRATA_IQR_AVXVNNI_FN void signed_i8_block_avxvnni(const WeightDev& w, const int8_t* xq, const float* xs,
                                                   const int32_t* x_bias_t, int M, int m0, int r0, int K, int ngrp,
                                                   float* y, int64_t ldy, bool add) noexcept {
    const auto* w8 = reinterpret_cast<const int8_t*>(w.codes);
    const int8_t* wr[NR];
    for (int j = 0; j < NR; ++j) wr[j] = w8 + static_cast<size_t>(r0 + j) * static_cast<size_t>(K);
    const int8_t* xr[MB];
    const float* xsr[MB];
    for (int m = 0; m < MB; ++m) {
        xr[m] = xq + static_cast<size_t>(m0 + m) * static_cast<size_t>(K);
        xsr[m] = xs + static_cast<size_t>(m0 + m) * static_cast<size_t>(ngrp);
    }

    float acc[NR][MB] = {};
    if (w.form.scale == ScaleKind::RowF32) {
        const auto* cf = static_cast<const float*>(w.scale2);
        for (int g = 0; g < ngrp; ++g) {
            const int k0 = g * GRP;
            const int8_t* wp[NR];
            const int8_t* xp[MB];
            int32_t bm[MB];
            const int32_t* xbg = x_bias_t + static_cast<size_t>(g) * static_cast<size_t>(M) + static_cast<size_t>(m0);
            for (int j = 0; j < NR; ++j) wp[j] = wr[j] + k0;
            for (int m = 0; m < MB; ++m) {
                xp[m] = xr[m] + k0;
                bm[m] = xbg[m];
            }
            int32_t d[NR][MB];
            dot_grp_i8_avxvnni<NR, MB, GRP>(wp, xp, bm, d);
            const float c = cf ? cf[g] : 1.0f;
            for (int m = 0; m < MB; ++m) {
                const float f = c * xsr[m][g];
                for (int j = 0; j < NR; ++j) acc[j][m] = std::fma(static_cast<float>(d[j][m]), f, acc[j][m]);
            }
        }
        const auto* rs = static_cast<const float*>(w.scale) + r0;
        for (int j = 0; j < NR; ++j) {
            const float rsv = rs[j];
            for (int m = 0; m < MB; ++m) acc[j][m] *= rsv;
        }
    } else if constexpr (GRP == 256) {
        const auto* sp = static_cast<const uint8_t*>(w.scale);
        const auto* s2 = static_cast<const uint16_t*>(w.scale2);
        float s2r[NR];
        const uint8_t* spr[NR];
        for (int j = 0; j < NR; ++j) {
            s2r[j] = f32_from_bf16(s2[r0 + j]);
            spr[j] = sp + static_cast<size_t>(r0 + j) * static_cast<size_t>(ngrp);
        }
        for (int g = 0; g < ngrp; ++g) {
            const int k0 = g * 256;
            const int8_t* wp[NR];
            const int8_t* xp[MB];
            int32_t bm[MB];
            const int32_t* xbg = x_bias_t + static_cast<size_t>(g) * static_cast<size_t>(M) + static_cast<size_t>(m0);
            for (int j = 0; j < NR; ++j) wp[j] = wr[j] + k0;
            for (int m = 0; m < MB; ++m) {
                xp[m] = xr[m] + k0;
                bm[m] = xbg[m];
            }
            int32_t d[NR][MB];
            dot_grp_i8_avxvnni<NR, MB, 256>(wp, xp, bm, d);
            for (int j = 0; j < NR; ++j) {
                const float ws = static_cast<float>(spr[j][g]) * s2r[j];
                for (int m = 0; m < MB; ++m) acc[j][m] = std::fma(static_cast<float>(d[j][m]), ws * xsr[m][g], acc[j][m]);
            }
        }
    } else if (w.form.scale == ScaleKind::Bf16Group128) {
        const auto* sp16 = static_cast<const uint16_t*>(w.scale);
        const uint16_t* spr[NR];
        for (int j = 0; j < NR; ++j) spr[j] = sp16 + static_cast<size_t>(r0 + j) * static_cast<size_t>(ngrp);
        for (int g = 0; g < ngrp; ++g) {
            const int k0 = g * kBlockK;
            const int8_t* wp[NR];
            const int8_t* xp[MB];
            int32_t bm[MB];
            const int32_t* xbg = x_bias_t + static_cast<size_t>(g) * static_cast<size_t>(M) + static_cast<size_t>(m0);
            for (int j = 0; j < NR; ++j) wp[j] = wr[j] + k0;
            for (int m = 0; m < MB; ++m) {
                xp[m] = xr[m] + k0;
                bm[m] = xbg[m];
            }
            int32_t d[NR][MB];
            dot_grp_i8_avxvnni<NR, MB, kBlockK>(wp, xp, bm, d);
            for (int j = 0; j < NR; ++j) {
                const float ws = f32_from_bf16(spr[j][g]);
                for (int m = 0; m < MB; ++m) acc[j][m] = std::fma(static_cast<float>(d[j][m]), ws * xsr[m][g], acc[j][m]);
            }
        }
    }

    for (int m = 0; m < MB; ++m) {
        float* ym = y + static_cast<size_t>(m0 + m) * static_cast<size_t>(ldy) + r0;
        for (int j = 0; j < NR; ++j) ym[j] = add ? (ym[j] + acc[j][m]) : acc[j][m];
    }
}

template<int GRP, I8ScaleTag TAG>
STRATA_IQR_AVXVNNI_FN void gemm_rows_signed_i8_avxvnni_tag(const WeightDev& w, const int8_t* xq, const float* xs, int M,
                                                           int r0, int r1, float* y, int64_t ldy, bool add,
                                                           const int32_t* x_bias_t) noexcept {
    const int K = w.cols;
    const int ngrp = K / GRP;
    constexpr int kMaxPackGrp = 256;
    alignas(32) float xs_tile[kMaxPackGrp][16];
    const bool can_pack = (ngrp <= kMaxPackGrp);
    constexpr int kRowBand = 64;
    for (int rb = r0; rb < r1; rb += kRowBand) {
        const int re = (rb + kRowBand < r1) ? (rb + kRowBand) : r1;
        for (int m0 = 0; m0 < M;) {
            const int mb = next_mb_256_vnni(M - m0);
            if (mb == 12) {
                if (can_pack) {
                    for (int g = 0; g < ngrp; ++g) {
                        for (int m = 0; m < 12; ++m) {
                            xs_tile[g][m] = xs[static_cast<size_t>(m0 + m) * static_cast<size_t>(ngrp) + static_cast<size_t>(g)];
                        }
                    }
                }
                for (int r = rb; r < re; ++r) {
                    signed_i8_row_m12_avxvnni<GRP, TAG>(w, xq, xs, can_pack ? xs_tile : nullptr, x_bias_t, M, m0, r, K, ngrp, y, ldy, add);
                }
            } else if (mb == 8) {
                if (can_pack) {
                    for (int g = 0; g < ngrp; ++g) {
                        for (int m = 0; m < 8; ++m) {
                            xs_tile[g][m] = xs[static_cast<size_t>(m0 + m) * static_cast<size_t>(ngrp) + static_cast<size_t>(g)];
                        }
                    }
                }
                for (int r = rb; r < re; ++r) {
                    signed_i8_row_m8_avxvnni<GRP, TAG>(w, xq, xs, can_pack ? xs_tile : nullptr, x_bias_t, M, m0, r, K, ngrp, y, ldy, add);
                }
            } else if (mb == 4) {
                if (can_pack) {
                    for (int g = 0; g < ngrp; ++g) {
                        for (int m = 0; m < 4; ++m) {
                            xs_tile[g][m] = xs[static_cast<size_t>(m0 + m) * static_cast<size_t>(ngrp) + static_cast<size_t>(g)];
                        }
                    }
                }
                int r = rb;
                for (; r + 2 <= re; r += 2) {
                    signed_i8_rows_m4_avxvnni<2, GRP, TAG>(w, xq, xs, can_pack ? xs_tile : nullptr, x_bias_t, M, m0, r, K, ngrp, y, ldy, add);
                }
                for (; r < re; ++r) {
                    signed_i8_rows_m4_avxvnni<1, GRP, TAG>(w, xq, xs, can_pack ? xs_tile : nullptr, x_bias_t, M, m0, r, K, ngrp, y, ldy, add);
                }
            } else if (mb == 2) {
                int r = rb;
                for (; r + 4 <= re; r += 4) signed_i8_block_avxvnni<4, 2, GRP>(w, xq, xs, x_bias_t, M, m0, r, K, ngrp, y, ldy, add);
                for (; r + 2 <= re; r += 2) signed_i8_block_avxvnni<2, 2, GRP>(w, xq, xs, x_bias_t, M, m0, r, K, ngrp, y, ldy, add);
                for (; r < re; ++r) signed_i8_block_avxvnni<1, 2, GRP>(w, xq, xs, x_bias_t, M, m0, r, K, ngrp, y, ldy, add);
            } else {
                int r = rb;
                for (; r + 8 <= re; r += 8) signed_i8_block_avxvnni<8, 1, GRP>(w, xq, xs, x_bias_t, M, m0, r, K, ngrp, y, ldy, add);
                for (; r + 4 <= re; r += 4) signed_i8_block_avxvnni<4, 1, GRP>(w, xq, xs, x_bias_t, M, m0, r, K, ngrp, y, ldy, add);
                for (; r < re; ++r) signed_i8_block_avxvnni<1, 1, GRP>(w, xq, xs, x_bias_t, M, m0, r, K, ngrp, y, ldy, add);
            }
            m0 += mb;
        }
    }
}

template<int GRP>
STRATA_IQR_AVXVNNI_FN void gemm_rows_signed_i8_avxvnni_grp(const WeightDev& w, const int8_t* xq, const float* xs, int M,
                                                           int r0, int r1, float* y, int64_t ldy, bool add,
                                                           int32_t* x_bias_t) noexcept {
    const int K = w.cols;
    const int ngrp = K / GRP;
    compute_x_bias_avxvnni<GRP>(xq, M, K, x_bias_t);

    if (M == 1) {
        int r = r0;
        for (; r + 8 <= r1; r += 8) signed_i8_block_avxvnni<8, 1, GRP>(w, xq, xs, x_bias_t, 1, 0, r, K, ngrp, y, ldy, add);
        for (; r + 4 <= r1; r += 4) signed_i8_block_avxvnni<4, 1, GRP>(w, xq, xs, x_bias_t, 1, 0, r, K, ngrp, y, ldy, add);
        for (; r < r1; ++r) signed_i8_block_avxvnni<1, 1, GRP>(w, xq, xs, x_bias_t, 1, 0, r, K, ngrp, y, ldy, add);
        return;
    }

    if constexpr (GRP == 256) {
        gemm_rows_signed_i8_avxvnni_tag<256, I8ScaleTag::U8Group256RowBf16>(w, xq, xs, M, r0, r1, y, ldy, add, x_bias_t);
    } else if (w.form.scale == ScaleKind::Bf16Group128) {
        gemm_rows_signed_i8_avxvnni_tag<kBlockK, I8ScaleTag::Bf16Group128>(w, xq, xs, M, r0, r1, y, ldy, add, x_bias_t);
    } else {
        gemm_rows_signed_i8_avxvnni_tag<kBlockK, I8ScaleTag::RowF32>(w, xq, xs, M, r0, r1, y, ldy, add, x_bias_t);
    }
}

STRATA_IQR_AVXVNNI_FN void gemm_rows_signed_i8_avxvnni(const WeightDev& w, const int8_t* xq, const float* xs, int M,
                                                       int r0, int r1, float* y, int64_t ldy, bool add,
                                                       int32_t* x_bias) noexcept {
    if (w.form.scale == ScaleKind::U8Group256RowBf16) {
        gemm_rows_signed_i8_avxvnni_grp<256>(w, xq, xs, M, r0, r1, y, ldy, add, x_bias);
    } else {
        gemm_rows_signed_i8_avxvnni_grp<kBlockK>(w, xq, xs, M, r0, r1, y, ldy, add, x_bias);
    }
}

template<int B, int L_CONST>
STRATA_IQR_AVXVNNI_FN inline void decode_chunk16_mad_u8_avxvnni(const uint32_t (&cw)[4][16], int L_rt, uint32_t st_mask,
                                                                uint32_t a24, uint32_t mb, uint8_t* wtile_col,
                                                                int stride) noexcept {
    const __m256i va = _mm256_set1_epi32(static_cast<int>(a24));
    const __m256i vb = _mm256_set1_epi32(static_cast<int>(mb));
    const __m256i vmask = _mm256_set1_epi32(0x3F3F3F3F);
    const __m256i vones = _mm256_set1_epi32(0x01010101);
    const __m256i vtwo = _mm256_set1_epi32(2);  // -126 + 128 = +2
    const __m256i vst_mask = _mm256_set1_epi32(static_cast<int>(L_CONST == 16 ? 0xFFFFu : st_mask));
    const __m256i c0a = _mm256_load_si256(reinterpret_cast<const __m256i*>(cw[0]));
    const __m256i c0b = _mm256_load_si256(reinterpret_cast<const __m256i*>(cw[0] + 8));
    const __m256i c1a = _mm256_load_si256(reinterpret_cast<const __m256i*>(cw[1]));
    const __m256i c1b = _mm256_load_si256(reinterpret_cast<const __m256i*>(cw[1] + 8));
    const __m256i c2a = (B >= 4) ? _mm256_load_si256(reinterpret_cast<const __m256i*>(cw[2])) : _mm256_setzero_si256();
    const __m256i c2b = (B >= 4) ? _mm256_load_si256(reinterpret_cast<const __m256i*>(cw[2] + 8)) : _mm256_setzero_si256();
    const __m256i c3a = (B >= 6) ? _mm256_load_si256(reinterpret_cast<const __m256i*>(cw[3])) : _mm256_setzero_si256();
    const __m256i c3b = (B >= 6) ? _mm256_load_si256(reinterpret_cast<const __m256i*>(cw[3] + 8)) : _mm256_setzero_si256();
    const int L = (L_CONST > 0) ? L_CONST : L_rt;

    for (int q = 0; q < kTileRows; ++q) {
        const int bo = q * B;
        const int qi = bo >> 5;
        const int sh = bo & 31;
        __m256i wa = (qi == 0) ? c0a : ((qi == 1) ? c1a : ((qi == 2) ? c2a : c3a));
        __m256i wb = (qi == 0) ? c0b : ((qi == 1) ? c1b : ((qi == 2) ? c2b : c3b));
        __m256i s0 = _mm256_srli_epi32(wa, sh);
        __m256i s1 = _mm256_srli_epi32(wb, sh);
        if (sh + L > 32) {
            const __m256i na = (qi == 0) ? c1a : ((qi == 1) ? c2a : c3a);
            const __m256i nb = (qi == 0) ? c1b : ((qi == 1) ? c2b : c3b);
            s0 = _mm256_or_si256(s0, _mm256_slli_epi32(na, 32 - sh));
            s1 = _mm256_or_si256(s1, _mm256_slli_epi32(nb, 32 - sh));
        }
        s0 = _mm256_and_si256(s0, vst_mask);
        s1 = _mm256_and_si256(s1, vst_mask);
        const __m256i h0 = _mm256_and_si256(_mm256_add_epi32(_mm256_mullo_epi32(s0, va), vb), vmask);
        const __m256i h1 = _mm256_and_si256(_mm256_add_epi32(_mm256_mullo_epi32(s1, va), vb), vmask);
        const __m256i r0 = _mm256_dpbusd_avx_epi32(vtwo, h0, vones);
        const __m256i r1 = _mm256_dpbusd_avx_epi32(vtwo, h1, vones);
        _mm_store_si128(reinterpret_cast<__m128i*>(wtile_col + static_cast<size_t>(15 - q) * static_cast<size_t>(stride)), pack16_epi32_to_u8_avx2(r0, r1));
    }
}

template<int B>
STRATA_IQR_AVXVNNI_FN inline void decode_trellis_tile16_b_avxvnni(const uint32_t* unit, const uint32_t* up_unit, int L,
                                                                  uint32_t st_mask, uint32_t a24, uint32_t mb,
                                                                  const int8_t* lut,
                                                                  uint8_t (&wtile)[kTileRows][kBlockK]) noexcept {
    alignas(64) uint32_t cw[4][16];
    for (int l0 = 0; l0 < kLanesPerUnit; l0 += 4) {
        const int col0 = 4 * l0;
        load_chunk16_cw<B>(unit, up_unit, l0, L, cw);
        if (lut != nullptr) {
            for (int q = 0; q < kTileRows; ++q) {
                const int bo = q * B;
                const int qi = bo >> 5;
                const int sh = bo & 31;
                const int r = kTileRows - 1 - q;
                for (int c = 0; c < 16; ++c) {
                    uint32_t st = cw[qi][c] >> static_cast<unsigned>(sh);
                    if (sh + L > 32) st |= cw[qi + 1][c] << static_cast<unsigned>(32 - sh);
                    wtile[r][col0 + c] = static_cast<uint8_t>(static_cast<uint8_t>(lut[st & st_mask]) ^ 0x80u);
                }
            }
        } else if (L == 16) {
            decode_chunk16_mad_u8_avxvnni<B, 16>(cw, 16, st_mask, a24, mb, &wtile[0][col0], kBlockK);
        } else {
            decode_chunk16_mad_u8_avxvnni<B, 0>(cw, L, st_mask, a24, mb, &wtile[0][col0], kBlockK);
        }
    }
}

template<int G, int K>
STRATA_IQR_AVXVNNI_FN inline void decode_madg_tile16_gk_avxvnni(const uint8_t* cur_tile, const uint8_t* prev_tile,
                                                                const Form& form,
                                                                uint8_t (&wtile)[kTileRows][kBlockK]) noexcept {
    constexpr int S = kTileRows / G;
    constexpr int SPAN = (12 + K - 1) / K;
    constexpr size_t STEP_BYTES = static_cast<size_t>(kBlockK / 8) * static_cast<size_t>(K);
    constexpr int MAX_LOAD_OFF = static_cast<int>(STEP_BYTES) - 16;
    const __m256i vk_mask = _mm256_set1_epi32((1 << K) - 1);
    const __m256i vst_mask = _mm256_set1_epi32(0xFFF);
    const __m256i vmask = _mm256_set1_epi32(0x3F3F3F3F);
    const __m256i vones = _mm256_set1_epi32(0x01010101);
    const __m256i vtwo = _mm256_set1_epi32(2);  // -126 + 128 = +2
    __m256i va[G];
    __m256i vb[G];
    for (int j = 0; j < G; ++j) {
        va[j] = _mm256_set1_epi32(static_cast<int>(form.mad_a_g[j] & 0xFFFFFFu));
        vb[j] = _mm256_set1_epi32(static_cast<int>(form.mad_b_g[j]));
    }
    __m256i shuf_lo_base, shuf_hi_base, shift_lo, shift_hi;
    make_madg_unpack_tables_avx2<K>(shuf_lo_base, shuf_hi_base, shift_lo, shift_hi);

    for (int cg = 0; cg < 8; ++cg) {
        const int col0 = cg * 16;
        const int byte0 = cg * 2 * K;
        const int load_off = (byte0 <= MAX_LOAD_OFF) ? byte0 : MAX_LOAD_OFF;
        const int delta = byte0 - load_off;
        const __m256i vdelta = _mm256_set1_epi8(static_cast<char>(delta));
        const __m256i shuf_lo = (delta == 0) ? shuf_lo_base : _mm256_add_epi8(shuf_lo_base, vdelta);
        const __m256i shuf_hi = (delta == 0) ? shuf_hi_base : _mm256_add_epi8(shuf_hi_base, vdelta);

        __m256i st0 = _mm256_setzero_si256();
        __m256i st1 = _mm256_setzero_si256();
        for (int seed = SPAN - 1; seed >= 1; --seed) {
            __m256i c0, c1;
            unpack16_madg_codes_avx2<K>(prev_tile + static_cast<size_t>(S - seed) * STEP_BYTES + load_off, shuf_lo,
                                        shuf_hi, shift_lo, shift_hi, vk_mask, c0, c1);
            st0 = _mm256_or_si256(_mm256_slli_epi32(st0, K), c0);
            st1 = _mm256_or_si256(_mm256_slli_epi32(st1, K), c1);
        }
        for (int s = 0; s < S; ++s) {
            __m256i c0, c1;
            unpack16_madg_codes_avx2<K>(cur_tile + static_cast<size_t>(s) * STEP_BYTES + load_off, shuf_lo, shuf_hi,
                                        shift_lo, shift_hi, vk_mask, c0, c1);
            st0 = _mm256_and_si256(_mm256_or_si256(_mm256_slli_epi32(st0, K), c0), vst_mask);
            st1 = _mm256_and_si256(_mm256_or_si256(_mm256_slli_epi32(st1, K), c1), vst_mask);
            for (int j = 0; j < G; ++j) {
                const __m256i h0 = _mm256_and_si256(_mm256_add_epi32(_mm256_mullo_epi32(st0, va[j]), vb[j]), vmask);
                const __m256i h1 = _mm256_and_si256(_mm256_add_epi32(_mm256_mullo_epi32(st1, va[j]), vb[j]), vmask);
                const __m256i r0 = _mm256_dpbusd_avx_epi32(vtwo, h0, vones);
                const __m256i r1 = _mm256_dpbusd_avx_epi32(vtwo, h1, vones);
                _mm_store_si128(reinterpret_cast<__m128i*>(&wtile[s * G + j][col0]), pack16_epi32_to_u8_avx2(r0, r1));
            }
        }
    }
}

STRATA_IQR_AVXVNNI_FN inline void decode_madg_tile16_avxvnni(const WeightDev& w, int rt, int kb,
                                                             uint8_t (&wtile)[kTileRows][kBlockK]) noexcept {
    const int nkb = w.cols / kBlockK;
    const int run_tiles = w.form.run_rows / kTileRows;
    const int rp = (rt % run_tiles == 0) ? (rt + run_tiles - 1) : (rt - 1);
    const size_t tile_stride = madg_tile_bytes(w.form.g, w.form.bits);
    const uint8_t* cur_tile =
        w.codes + (static_cast<size_t>(rt) * static_cast<size_t>(nkb) + static_cast<size_t>(kb)) * tile_stride;
    const uint8_t* prev_tile =
        w.codes + (static_cast<size_t>(rp) * static_cast<size_t>(nkb) + static_cast<size_t>(kb)) * tile_stride;
    if (w.form.g == 2 && w.form.bits == 5) decode_madg_tile16_gk_avxvnni<2, 5>(cur_tile, prev_tile, w.form, wtile);
    else if (w.form.g == 2 && w.form.bits == 3) decode_madg_tile16_gk_avxvnni<2, 3>(cur_tile, prev_tile, w.form, wtile);
    else if (w.form.g == 4 && w.form.bits == 5) decode_madg_tile16_gk_avxvnni<4, 5>(cur_tile, prev_tile, w.form, wtile);
    else decode_madg_tile16_gk_avxvnni<4, 7>(cur_tile, prev_tile, w.form, wtile);
}

STRATA_IQR_AVXVNNI_FN inline void decode_trellis_tile16_avxvnni(const WeightDev& w, int rt, int kb, const int8_t* lut,
                                                                uint8_t (&wtile)[kTileRows][kBlockK]) noexcept {
    if (w.form.kind == Kind::TrellisMadG) {
        decode_madg_tile16_avxvnni(w, rt, kb, wtile);
        return;
    }
    const int B = w.form.bits;
    const int udw = unit_dwords(B);
    const int nkb = w.cols / kBlockK;
    const int run_tiles = w.form.run_rows / kTileRows;
    const int rp = (rt % run_tiles == 0) ? (rt + run_tiles - 1) : (rt - 1);
    const auto* w_u32 = reinterpret_cast<const uint32_t*>(w.codes);
    const uint32_t* unit =
        w_u32 + (static_cast<size_t>(rt) * static_cast<size_t>(nkb) + static_cast<size_t>(kb)) * static_cast<size_t>(udw);
    const uint32_t* up_unit =
        w_u32 + (static_cast<size_t>(rp) * static_cast<size_t>(nkb) + static_cast<size_t>(kb)) * static_cast<size_t>(udw);
    const int L = w.form.state_bits;
    const uint32_t st_mask = (1u << static_cast<unsigned>(L)) - 1u;
    const uint32_t a24 = w.form.mad_a & 0xFFFFFFu;
    const uint32_t mb = w.form.mad_b;
    switch (B) {
        case 2: decode_trellis_tile16_b_avxvnni<2>(unit, up_unit, L, st_mask, a24, mb, lut, wtile); break;
        case 3: decode_trellis_tile16_b_avxvnni<3>(unit, up_unit, L, st_mask, a24, mb, lut, wtile); break;
        case 4: decode_trellis_tile16_b_avxvnni<4>(unit, up_unit, L, st_mask, a24, mb, lut, wtile); break;
        case 5: decode_trellis_tile16_b_avxvnni<5>(unit, up_unit, L, st_mask, a24, mb, lut, wtile); break;
        case 6: decode_trellis_tile16_b_avxvnni<6>(unit, up_unit, L, st_mask, a24, mb, lut, wtile); break;
        default: decode_trellis_tile16_b_avxvnni<7>(unit, up_unit, L, st_mask, a24, mb, lut, wtile); break;
    }
}

STRATA_IQR_AVXVNNI_FN inline void dot128_tile16_u8_m1_avxvnni(const uint8_t (&wtile)[kTileRows][kBlockK],
                                                              const int8_t* xb, int32_t x_bias_val,
                                                              int32_t (&dots)[kTileRows]) noexcept {
    const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb));
    const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb + 32));
    const __m256i x2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb + 64));
    const __m256i x3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb + 96));
    const __m128i bias = _mm_set1_epi32(x_bias_val);

    for (int q = 0; q < kTileRows; q += 8) {
        __m256i a0 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), _mm256_load_si256(reinterpret_cast<const __m256i*>(wtile[q + 0])), x0);
        __m256i a1 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), _mm256_load_si256(reinterpret_cast<const __m256i*>(wtile[q + 1])), x0);
        __m256i a2 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), _mm256_load_si256(reinterpret_cast<const __m256i*>(wtile[q + 2])), x0);
        __m256i a3 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), _mm256_load_si256(reinterpret_cast<const __m256i*>(wtile[q + 3])), x0);
        __m256i a4 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), _mm256_load_si256(reinterpret_cast<const __m256i*>(wtile[q + 4])), x0);
        __m256i a5 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), _mm256_load_si256(reinterpret_cast<const __m256i*>(wtile[q + 5])), x0);
        __m256i a6 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), _mm256_load_si256(reinterpret_cast<const __m256i*>(wtile[q + 6])), x0);
        __m256i a7 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), _mm256_load_si256(reinterpret_cast<const __m256i*>(wtile[q + 7])), x0);

        a0 = _mm256_dpbusd_avx_epi32(a0, _mm256_load_si256(reinterpret_cast<const __m256i*>(wtile[q + 0] + 32)), x1);
        a1 = _mm256_dpbusd_avx_epi32(a1, _mm256_load_si256(reinterpret_cast<const __m256i*>(wtile[q + 1] + 32)), x1);
        a2 = _mm256_dpbusd_avx_epi32(a2, _mm256_load_si256(reinterpret_cast<const __m256i*>(wtile[q + 2] + 32)), x1);
        a3 = _mm256_dpbusd_avx_epi32(a3, _mm256_load_si256(reinterpret_cast<const __m256i*>(wtile[q + 3] + 32)), x1);
        a4 = _mm256_dpbusd_avx_epi32(a4, _mm256_load_si256(reinterpret_cast<const __m256i*>(wtile[q + 4] + 32)), x1);
        a5 = _mm256_dpbusd_avx_epi32(a5, _mm256_load_si256(reinterpret_cast<const __m256i*>(wtile[q + 5] + 32)), x1);
        a6 = _mm256_dpbusd_avx_epi32(a6, _mm256_load_si256(reinterpret_cast<const __m256i*>(wtile[q + 6] + 32)), x1);
        a7 = _mm256_dpbusd_avx_epi32(a7, _mm256_load_si256(reinterpret_cast<const __m256i*>(wtile[q + 7] + 32)), x1);

        a0 = _mm256_dpbusd_avx_epi32(a0, _mm256_load_si256(reinterpret_cast<const __m256i*>(wtile[q + 0] + 64)), x2);
        a1 = _mm256_dpbusd_avx_epi32(a1, _mm256_load_si256(reinterpret_cast<const __m256i*>(wtile[q + 1] + 64)), x2);
        a2 = _mm256_dpbusd_avx_epi32(a2, _mm256_load_si256(reinterpret_cast<const __m256i*>(wtile[q + 2] + 64)), x2);
        a3 = _mm256_dpbusd_avx_epi32(a3, _mm256_load_si256(reinterpret_cast<const __m256i*>(wtile[q + 3] + 64)), x2);
        a4 = _mm256_dpbusd_avx_epi32(a4, _mm256_load_si256(reinterpret_cast<const __m256i*>(wtile[q + 4] + 64)), x2);
        a5 = _mm256_dpbusd_avx_epi32(a5, _mm256_load_si256(reinterpret_cast<const __m256i*>(wtile[q + 5] + 64)), x2);
        a6 = _mm256_dpbusd_avx_epi32(a6, _mm256_load_si256(reinterpret_cast<const __m256i*>(wtile[q + 6] + 64)), x2);
        a7 = _mm256_dpbusd_avx_epi32(a7, _mm256_load_si256(reinterpret_cast<const __m256i*>(wtile[q + 7] + 64)), x2);

        a0 = _mm256_dpbusd_avx_epi32(a0, _mm256_load_si256(reinterpret_cast<const __m256i*>(wtile[q + 0] + 96)), x3);
        a1 = _mm256_dpbusd_avx_epi32(a1, _mm256_load_si256(reinterpret_cast<const __m256i*>(wtile[q + 1] + 96)), x3);
        a2 = _mm256_dpbusd_avx_epi32(a2, _mm256_load_si256(reinterpret_cast<const __m256i*>(wtile[q + 2] + 96)), x3);
        a3 = _mm256_dpbusd_avx_epi32(a3, _mm256_load_si256(reinterpret_cast<const __m256i*>(wtile[q + 3] + 96)), x3);
        a4 = _mm256_dpbusd_avx_epi32(a4, _mm256_load_si256(reinterpret_cast<const __m256i*>(wtile[q + 4] + 96)), x3);
        a5 = _mm256_dpbusd_avx_epi32(a5, _mm256_load_si256(reinterpret_cast<const __m256i*>(wtile[q + 5] + 96)), x3);
        a6 = _mm256_dpbusd_avx_epi32(a6, _mm256_load_si256(reinterpret_cast<const __m256i*>(wtile[q + 6] + 96)), x3);
        a7 = _mm256_dpbusd_avx_epi32(a7, _mm256_load_si256(reinterpret_cast<const __m256i*>(wtile[q + 7] + 96)), x3);

        _mm_storeu_si128(reinterpret_cast<__m128i*>(dots + q), _mm_sub_epi32(hsum4_ymm_epi32(a0, a1, a2, a3), bias));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dots + q + 4), _mm_sub_epi32(hsum4_ymm_epi32(a4, a5, a6, a7), bias));
    }
}

template<int MB>
STRATA_IQR_AVXVNNI_FN inline void dot128_tile16_u8_mN_avxvnni(const uint8_t (&wtile)[kTileRows][kBlockK],
                                                              const int8_t* xq_base, size_t k_stride,
                                                              const int32_t* xb_contig,
                                                              int32_t (&dots)[MB][kTileRows]) noexcept {
    if constexpr (MB == 1) {
        dot128_tile16_u8_m1_avxvnni(wtile, xq_base, xb_contig[0], dots[0]);
    } else if constexpr (MB == 12) {
        const size_t k3 = k_stride * 3;
        const int8_t* x0 = xq_base;
        const int8_t* x4 = xq_base + k_stride * 4;
        const int8_t* x8 = xq_base + k_stride * 8;
        const __m128i vb0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xb_contig));
        const __m128i vb1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xb_contig + 4));
        const __m128i vb2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xb_contig + 8));
        for (int q = 0; q < kTileRows; ++q) {
            __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256(), a2 = _mm256_setzero_si256(),
                    a3 = _mm256_setzero_si256();
            __m256i a4 = _mm256_setzero_si256(), a5 = _mm256_setzero_si256(), a6 = _mm256_setzero_si256(),
                    a7 = _mm256_setzero_si256();
            __m256i a8 = _mm256_setzero_si256(), a9 = _mm256_setzero_si256(), a10 = _mm256_setzero_si256(),
                    a11 = _mm256_setzero_si256();
            for (int off = 0; off < kBlockK; off += 32) {
                const __m256i wv = _mm256_load_si256(reinterpret_cast<const __m256i*>(wtile[q] + off));
                a0 = _mm256_dpbusd_avx_epi32(a0, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + off)));
                a1 = _mm256_dpbusd_avx_epi32(a1, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + k_stride + off)));
                a2 = _mm256_dpbusd_avx_epi32(a2, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + 2 * k_stride + off)));
                a3 = _mm256_dpbusd_avx_epi32(a3, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + k3 + off)));
                a4 = _mm256_dpbusd_avx_epi32(a4, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x4 + off)));
                a5 = _mm256_dpbusd_avx_epi32(a5, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x4 + k_stride + off)));
                a6 = _mm256_dpbusd_avx_epi32(a6, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x4 + 2 * k_stride + off)));
                a7 = _mm256_dpbusd_avx_epi32(a7, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x4 + k3 + off)));
                a8 = _mm256_dpbusd_avx_epi32(a8, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x8 + off)));
                a9 = _mm256_dpbusd_avx_epi32(a9, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x8 + k_stride + off)));
                a10 = _mm256_dpbusd_avx_epi32(a10, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x8 + 2 * k_stride + off)));
                a11 = _mm256_dpbusd_avx_epi32(a11, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x8 + k3 + off)));
            }
            alignas(16) int32_t t0[4], t1[4], t2[4];
            _mm_store_si128(reinterpret_cast<__m128i*>(t0), _mm_sub_epi32(hsum4_ymm_epi32(a0, a1, a2, a3), vb0));
            _mm_store_si128(reinterpret_cast<__m128i*>(t1), _mm_sub_epi32(hsum4_ymm_epi32(a4, a5, a6, a7), vb1));
            _mm_store_si128(reinterpret_cast<__m128i*>(t2), _mm_sub_epi32(hsum4_ymm_epi32(a8, a9, a10, a11), vb2));
            for (int m = 0; m < 4; ++m) {
                dots[m][q] = t0[m];
                dots[m + 4][q] = t1[m];
                dots[m + 8][q] = t2[m];
            }
        }
    } else if constexpr (MB == 8) {
        const size_t k3 = k_stride * 3;
        const int8_t* x0 = xq_base;
        const int8_t* x4 = xq_base + k_stride * 4;
        const __m128i vb0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xb_contig));
        const __m128i vb1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xb_contig + 4));
        for (int q = 0; q < kTileRows; ++q) {
            __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256(), a2 = _mm256_setzero_si256(),
                    a3 = _mm256_setzero_si256();
            __m256i a4 = _mm256_setzero_si256(), a5 = _mm256_setzero_si256(), a6 = _mm256_setzero_si256(),
                    a7 = _mm256_setzero_si256();
            for (int off = 0; off < kBlockK; off += 32) {
                const __m256i wv = _mm256_load_si256(reinterpret_cast<const __m256i*>(wtile[q] + off));
                a0 = _mm256_dpbusd_avx_epi32(a0, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + off)));
                a1 = _mm256_dpbusd_avx_epi32(a1, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + k_stride + off)));
                a2 = _mm256_dpbusd_avx_epi32(a2, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + 2 * k_stride + off)));
                a3 = _mm256_dpbusd_avx_epi32(a3, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + k3 + off)));
                a4 = _mm256_dpbusd_avx_epi32(a4, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x4 + off)));
                a5 = _mm256_dpbusd_avx_epi32(a5, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x4 + k_stride + off)));
                a6 = _mm256_dpbusd_avx_epi32(a6, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x4 + 2 * k_stride + off)));
                a7 = _mm256_dpbusd_avx_epi32(a7, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x4 + k3 + off)));
            }
            alignas(16) int32_t t0[4], t1[4];
            _mm_store_si128(reinterpret_cast<__m128i*>(t0), _mm_sub_epi32(hsum4_ymm_epi32(a0, a1, a2, a3), vb0));
            _mm_store_si128(reinterpret_cast<__m128i*>(t1), _mm_sub_epi32(hsum4_ymm_epi32(a4, a5, a6, a7), vb1));
            for (int m = 0; m < 4; ++m) {
                dots[m][q] = t0[m];
                dots[m + 4][q] = t1[m];
            }
        }
    } else if constexpr (MB == 4) {
        const size_t k3 = k_stride * 3;
        const int8_t* x0 = xq_base;
        const __m128i vb0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xb_contig));
        for (int q = 0; q < kTileRows; q += 2) {
            __m256i a00 = _mm256_setzero_si256(), a01 = _mm256_setzero_si256(), a02 = _mm256_setzero_si256(),
                    a03 = _mm256_setzero_si256();
            __m256i a10 = _mm256_setzero_si256(), a11 = _mm256_setzero_si256(), a12 = _mm256_setzero_si256(),
                    a13 = _mm256_setzero_si256();
            for (int off = 0; off < kBlockK; off += 32) {
                const __m256i xv0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + off));
                const __m256i xv1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + k_stride + off));
                const __m256i xv2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + 2 * k_stride + off));
                const __m256i xv3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + k3 + off));
                const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(wtile[q + 0] + off));
                a00 = _mm256_dpbusd_avx_epi32(a00, w0, xv0);
                a01 = _mm256_dpbusd_avx_epi32(a01, w0, xv1);
                a02 = _mm256_dpbusd_avx_epi32(a02, w0, xv2);
                a03 = _mm256_dpbusd_avx_epi32(a03, w0, xv3);
                const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(wtile[q + 1] + off));
                a10 = _mm256_dpbusd_avx_epi32(a10, w1, xv0);
                a11 = _mm256_dpbusd_avx_epi32(a11, w1, xv1);
                a12 = _mm256_dpbusd_avx_epi32(a12, w1, xv2);
                a13 = _mm256_dpbusd_avx_epi32(a13, w1, xv3);
            }
            alignas(16) int32_t t0[4], t1[4];
            _mm_store_si128(reinterpret_cast<__m128i*>(t0), _mm_sub_epi32(hsum4_ymm_epi32(a00, a01, a02, a03), vb0));
            _mm_store_si128(reinterpret_cast<__m128i*>(t1), _mm_sub_epi32(hsum4_ymm_epi32(a10, a11, a12, a13), vb0));
            for (int m = 0; m < 4; ++m) {
                dots[m][q + 0] = t0[m];
                dots[m][q + 1] = t1[m];
            }
        }
    } else {
        // MB == 2: 4 rows x 2 tokens = 8 chains, 11 YMMs total (zero spills).
        const int8_t* x0 = xq_base;
        const int8_t* x1 = xq_base + k_stride;
        const __m128i vb0 = _mm_set1_epi32(xb_contig[0]);
        const __m128i vb1 = _mm_set1_epi32(xb_contig[1]);
        for (int q = 0; q < kTileRows; q += 4) {
            __m256i a00 = _mm256_setzero_si256(), a10 = _mm256_setzero_si256(), a20 = _mm256_setzero_si256(),
                    a30 = _mm256_setzero_si256();
            __m256i a01 = _mm256_setzero_si256(), a11 = _mm256_setzero_si256(), a21 = _mm256_setzero_si256(),
                    a31 = _mm256_setzero_si256();
            for (int off = 0; off < kBlockK; off += 32) {
                const __m256i xv0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + off));
                const __m256i xv1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x1 + off));
                const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(wtile[q + 0] + off));
                a00 = _mm256_dpbusd_avx_epi32(a00, w0, xv0);
                a01 = _mm256_dpbusd_avx_epi32(a01, w0, xv1);
                const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(wtile[q + 1] + off));
                a10 = _mm256_dpbusd_avx_epi32(a10, w1, xv0);
                a11 = _mm256_dpbusd_avx_epi32(a11, w1, xv1);
                const __m256i w2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(wtile[q + 2] + off));
                a20 = _mm256_dpbusd_avx_epi32(a20, w2, xv0);
                a21 = _mm256_dpbusd_avx_epi32(a21, w2, xv1);
                const __m256i w3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(wtile[q + 3] + off));
                a30 = _mm256_dpbusd_avx_epi32(a30, w3, xv0);
                a31 = _mm256_dpbusd_avx_epi32(a31, w3, xv1);
            }
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dots[0] + q), _mm_sub_epi32(hsum4_ymm_epi32(a00, a10, a20, a30), vb0));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dots[1] + q), _mm_sub_epi32(hsum4_ymm_epi32(a01, a11, a21, a31), vb1));
        }
    }
}

template<int MB>
STRATA_IQR_AVXVNNI_FN inline void trellis_accum_mb_avxvnni(const uint8_t (&wtile)[kTileRows][kBlockK], const int8_t* xq,
                                                           const float* xs, const int32_t* x_bias_t, int M, int m0,
                                                           int kb, int K, int nkb, __m256 ws_lo, __m256 ws_hi,
                                                           float* acc_buf) noexcept {
    const int8_t* xq_base = xq + static_cast<size_t>(m0) * static_cast<size_t>(K) + static_cast<size_t>(kb) * kBlockK;
    const int32_t* xb_contig = x_bias_t + static_cast<size_t>(kb) * static_cast<size_t>(M) + static_cast<size_t>(m0);
    alignas(32) int32_t dots[MB][kTileRows];
    dot128_tile16_u8_mN_avxvnni<MB>(wtile, xq_base, static_cast<size_t>(K), xb_contig, dots);
    for (int j = 0; j < MB; ++j) {
        const __m256 vx = _mm256_set1_ps(xs[static_cast<size_t>(m0 + j) * static_cast<size_t>(nkb) + static_cast<size_t>(kb)]);
        float* am = acc_buf + static_cast<size_t>(m0 + j) * kTileRows;
        const __m256 acc_lo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(dots[j]))),
                                              _mm256_mul_ps(ws_lo, vx), _mm256_loadu_ps(am));
        const __m256 acc_hi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(dots[j] + 8))),
                                              _mm256_mul_ps(ws_hi, vx), _mm256_loadu_ps(am + 8));
        _mm256_storeu_ps(am, acc_lo);
        _mm256_storeu_ps(am + 8, acc_hi);
    }
}

STRATA_IQR_AVXVNNI_FN void gemm_rows_trellis_avxvnni(const WeightDev& w, const int8_t* xq, const float* xs, int M,
                                                     int r0, int r1, float* y, int64_t ldy, bool add, float* acc_buf,
                                                     int32_t* x_bias_t) noexcept {
    const int K = w.cols;
    const int nkb = K / kBlockK;
    compute_x_bias_avxvnni<kBlockK>(xq, M, K, x_bias_t);
    const int8_t* lut = (w.form.kind == Kind::TrellisLut) ? w.lut : nullptr;
    const auto* cf = (w.form.scale == ScaleKind::RowF32) ? static_cast<const float*>(w.scale2) : nullptr;
    const bool is_row_f32 = (w.form.scale == ScaleKind::RowF32);
    alignas(64) uint8_t wtile[kTileRows][kBlockK];
    const int rt0 = r0 / kTileRows;
    const int rt1 = r1 / kTileRows;

    for (int rt = rt0; rt < rt1; ++rt) {
        const int row0 = rt * kTileRows;
        __m256 rs_lo = _mm256_setzero_ps();
        __m256 rs_hi = _mm256_setzero_ps();
        if (is_row_f32) {
            const auto* rs = static_cast<const float*>(w.scale) + row0;
            rs_lo = _mm256_loadu_ps(rs);
            rs_hi = _mm256_loadu_ps(rs + 8);
        }
        if (M == 1) {
            __m256 acc_lo = _mm256_setzero_ps();
            __m256 acc_hi = _mm256_setzero_ps();
            for (int kb = 0; kb < nkb; ++kb) {
                decode_trellis_tile16_avxvnni(w, rt, kb, lut, wtile);
                alignas(32) int32_t dots[kTileRows];
                dot128_tile16_u8_m1_avxvnni(wtile, xq + static_cast<size_t>(kb) * kBlockK, x_bias_t[kb], dots);
                __m256 ws_lo, ws_hi;
                load_tile16_scales_avx2(w, rt, kb, nkb, cf, ws_lo, ws_hi);
                const __m256 vx = _mm256_set1_ps(xs[kb]);
                acc_lo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(dots))),
                                         _mm256_mul_ps(ws_lo, vx), acc_lo);
                acc_hi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(dots + 8))),
                                         _mm256_mul_ps(ws_hi, vx), acc_hi);
            }
            store_tile16_row_avx2(y + row0, acc_lo, acc_hi, is_row_f32, rs_lo, rs_hi, add);
            continue;
        }

        std::memset(acc_buf, 0, static_cast<size_t>(M) * kTileRows * sizeof(float));
        for (int kb = 0; kb < nkb; ++kb) {
            decode_trellis_tile16_avxvnni(w, rt, kb, lut, wtile);
            __m256 ws_lo, ws_hi;
            load_tile16_scales_avx2(w, rt, kb, nkb, cf, ws_lo, ws_hi);
            for (int m0 = 0; m0 < M;) {
                const int mb = next_mb_256_vnni(M - m0);
                if (mb == 12) trellis_accum_mb_avxvnni<12>(wtile, xq, xs, x_bias_t, M, m0, kb, K, nkb, ws_lo, ws_hi, acc_buf);
                else if (mb == 8) trellis_accum_mb_avxvnni<8>(wtile, xq, xs, x_bias_t, M, m0, kb, K, nkb, ws_lo, ws_hi, acc_buf);
                else if (mb == 4) trellis_accum_mb_avxvnni<4>(wtile, xq, xs, x_bias_t, M, m0, kb, K, nkb, ws_lo, ws_hi, acc_buf);
                else if (mb == 2) trellis_accum_mb_avxvnni<2>(wtile, xq, xs, x_bias_t, M, m0, kb, K, nkb, ws_lo, ws_hi, acc_buf);
                else trellis_accum_mb_avxvnni<1>(wtile, xq, xs, x_bias_t, M, m0, kb, K, nkb, ws_lo, ws_hi, acc_buf);
                m0 += mb;
            }
        }
        for (int m = 0; m < M; ++m) {
            const float* am = acc_buf + static_cast<size_t>(m) * kTileRows;
            float* ym = y + static_cast<size_t>(m) * static_cast<size_t>(ldy) + row0;
            store_tile16_row_avx2(ym, _mm256_loadu_ps(am), _mm256_loadu_ps(am + 8), is_row_f32, rs_lo, rs_hi, add);
        }
    }
}

#endif  // STRATA_AVXVNNI

// =================================================================================================
// AVX-VNNI-INT8 + FMA kernels (Arrow Lake / Lunar Lake: signed vpdpbssd, zero bias)
// =================================================================================================

#if STRATA_AVXVNNIINT8

STRATA_IQR_AVXVNNIINT8_FN int32_t dot128_i8_avxvnniint8(const int8_t* w, const int8_t* xb) noexcept {
    __m256i acc = _mm256_dpbssd_epi32(_mm256_setzero_si256(),
                                      _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w)),
                                      _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb)));
    acc = _mm256_dpbssd_epi32(acc, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 32)),
                              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb + 32)));
    acc = _mm256_dpbssd_epi32(acc, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 64)),
                              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb + 64)));
    acc = _mm256_dpbssd_epi32(acc, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 96)),
                              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb + 96)));
    return hsum_ymm_epi32(acc);
}

template<int NR, int MB, int GRP>
STRATA_IQR_AVXVNNIINT8_FN inline void dot_grp_i8_avxvnniint8(const int8_t* const (&w_ptrs)[NR],
                                                             const int8_t* const (&x_ptrs)[MB],
                                                             int32_t (&out)[NR][MB]) noexcept {
    constexpr int N_CHUNKS = GRP / 32;
    __m256i a[NR][MB];
    for (int r = 0; r < NR; ++r) {
        for (int m = 0; m < MB; ++m) a[r][m] = _mm256_setzero_si256();
    }
    for (int c = 0; c < N_CHUNKS; ++c) {
        const int off = c * 32;
        if constexpr (MB == 1) {
            const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_ptrs[0] + off));
            for (int r = 0; r < NR; ++r) {
                a[r][0] = _mm256_dpbssd_epi32(a[r][0], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_ptrs[r] + off)), xv);
            }
        } else {
            for (int r = 0; r < NR; ++r) {
                const __m256i wv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_ptrs[r] + off));
                for (int m = 0; m < MB; ++m) {
                    a[r][m] = _mm256_dpbssd_epi32(
                        a[r][m], wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_ptrs[m] + off)));
                }
            }
        }
    }
    if constexpr (MB == 1 && (NR == 4 || NR == 8)) {
        constexpr int r1 = (NR >= 4) ? 1 : 0;
        constexpr int r2 = (NR >= 4) ? 2 : 0;
        constexpr int r3 = (NR >= 4) ? 3 : 0;
        for (int r = 0; r < NR; r += 4) {
            alignas(16) int32_t tmp[4];
            _mm_store_si128(reinterpret_cast<__m128i*>(tmp), hsum4_ymm_epi32(a[r + 0][0], a[r + r1][0], a[r + r2][0], a[r + r3][0]));
            for (int j = 0; j < 4; ++j) out[r + j][0] = tmp[j];
        }
    } else if constexpr (MB >= 4) {
        constexpr int m1 = (MB >= 4) ? 1 : 0;
        constexpr int m2 = (MB >= 4) ? 2 : 0;
        constexpr int m3 = (MB >= 4) ? 3 : 0;
        for (int r = 0; r < NR; ++r) {
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out[r]), hsum4_ymm_epi32(a[r][0], a[r][m1], a[r][m2], a[r][m3]));
            for (int m = 4; m < MB; ++m) out[r][m] = hsum_ymm_epi32(a[r][m]);
        }
    } else {
        for (int r = 0; r < NR; ++r) {
            for (int m = 0; m < MB; ++m) out[r][m] = hsum_ymm_epi32(a[r][m]);
        }
    }
}

template<int NR, int MB, int GRP>
STRATA_IQR_AVXVNNIINT8_FN void signed_i8_block_avxvnniint8(const WeightDev& w, const int8_t* xq, const float* xs, int m0,
                                                           int r0, int K, int ngrp, float* y, int64_t ldy,
                                                           bool add) noexcept {
    const auto* w8 = reinterpret_cast<const int8_t*>(w.codes);
    const int8_t* wr[NR];
    for (int j = 0; j < NR; ++j) wr[j] = w8 + static_cast<size_t>(r0 + j) * static_cast<size_t>(K);
    const int8_t* xr[MB];
    const float* xsr[MB];
    for (int m = 0; m < MB; ++m) {
        xr[m] = xq + static_cast<size_t>(m0 + m) * static_cast<size_t>(K);
        xsr[m] = xs + static_cast<size_t>(m0 + m) * static_cast<size_t>(ngrp);
    }

    float acc[NR][MB] = {};
    if (w.form.scale == ScaleKind::RowF32) {
        const auto* cf = static_cast<const float*>(w.scale2);
        for (int g = 0; g < ngrp; ++g) {
            const int k0 = g * GRP;
            const int8_t* wp[NR];
            const int8_t* xp[MB];
            for (int j = 0; j < NR; ++j) wp[j] = wr[j] + k0;
            for (int m = 0; m < MB; ++m) xp[m] = xr[m] + k0;
            int32_t d[NR][MB];
            dot_grp_i8_avxvnniint8<NR, MB, GRP>(wp, xp, d);
            const float c = cf ? cf[g] : 1.0f;
            for (int m = 0; m < MB; ++m) {
                const float f = c * xsr[m][g];
                for (int j = 0; j < NR; ++j) acc[j][m] = std::fma(static_cast<float>(d[j][m]), f, acc[j][m]);
            }
        }
        const auto* rs = static_cast<const float*>(w.scale) + r0;
        for (int j = 0; j < NR; ++j) {
            const float rsv = rs[j];
            for (int m = 0; m < MB; ++m) acc[j][m] *= rsv;
        }
    } else if constexpr (GRP == 256) {
        const auto* sp = static_cast<const uint8_t*>(w.scale);
        const auto* s2 = static_cast<const uint16_t*>(w.scale2);
        float s2r[NR];
        const uint8_t* spr[NR];
        for (int j = 0; j < NR; ++j) {
            s2r[j] = f32_from_bf16(s2[r0 + j]);
            spr[j] = sp + static_cast<size_t>(r0 + j) * static_cast<size_t>(ngrp);
        }
        for (int g = 0; g < ngrp; ++g) {
            const int k0 = g * 256;
            const int8_t* wp[NR];
            const int8_t* xp[MB];
            for (int j = 0; j < NR; ++j) wp[j] = wr[j] + k0;
            for (int m = 0; m < MB; ++m) xp[m] = xr[m] + k0;
            int32_t d[NR][MB];
            dot_grp_i8_avxvnniint8<NR, MB, 256>(wp, xp, d);
            for (int j = 0; j < NR; ++j) {
                const float ws = static_cast<float>(spr[j][g]) * s2r[j];
                for (int m = 0; m < MB; ++m) acc[j][m] = std::fma(static_cast<float>(d[j][m]), ws * xsr[m][g], acc[j][m]);
            }
        }
    } else if (w.form.scale == ScaleKind::Bf16Group128) {
        const auto* sp16 = static_cast<const uint16_t*>(w.scale);
        const uint16_t* spr[NR];
        for (int j = 0; j < NR; ++j) spr[j] = sp16 + static_cast<size_t>(r0 + j) * static_cast<size_t>(ngrp);
        for (int g = 0; g < ngrp; ++g) {
            const int k0 = g * kBlockK;
            const int8_t* wp[NR];
            const int8_t* xp[MB];
            for (int j = 0; j < NR; ++j) wp[j] = wr[j] + k0;
            for (int m = 0; m < MB; ++m) xp[m] = xr[m] + k0;
            int32_t d[NR][MB];
            dot_grp_i8_avxvnniint8<NR, MB, kBlockK>(wp, xp, d);
            for (int j = 0; j < NR; ++j) {
                const float ws = f32_from_bf16(spr[j][g]);
                for (int m = 0; m < MB; ++m) acc[j][m] = std::fma(static_cast<float>(d[j][m]), ws * xsr[m][g], acc[j][m]);
            }
        }
    }

    for (int m = 0; m < MB; ++m) {
        float* ym = y + static_cast<size_t>(m0 + m) * static_cast<size_t>(ldy) + r0;
        for (int j = 0; j < NR; ++j) ym[j] = add ? (ym[j] + acc[j][m]) : acc[j][m];
    }
}

template<int GRP, I8ScaleTag TAG>
STRATA_IQR_AVXVNNIINT8_FN void signed_i8_row_m12_avxvnniint8(const WeightDev& w, const int8_t* xq, const float* xs,
                                                             const float (*xs_tile)[16], int m0, int r, int K, int ngrp,
                                                             float* y, int64_t ldy, bool add) noexcept {
    constexpr int N_CHUNKS = GRP / 32;
    const int8_t* wp = reinterpret_cast<const int8_t*>(w.codes) + static_cast<size_t>(r) * static_cast<size_t>(K);
    const size_t k1 = static_cast<size_t>(K);
    const size_t k3 = k1 * 3;
    const int8_t* x0 = xq + static_cast<size_t>(m0) * k1;
    const int8_t* x4 = x0 + k1 * 4;
    const int8_t* x8 = x0 + k1 * 8;
    const auto* cf = (TAG == I8ScaleTag::RowF32) ? static_cast<const float*>(w.scale2) : nullptr;
    const auto* sp16 = (TAG == I8ScaleTag::Bf16Group128)
                           ? (static_cast<const uint16_t*>(w.scale) + static_cast<size_t>(r) * static_cast<size_t>(ngrp))
                           : nullptr;
    const auto* sp8 = (TAG == I8ScaleTag::U8Group256RowBf16)
                          ? (static_cast<const uint8_t*>(w.scale) + static_cast<size_t>(r) * static_cast<size_t>(ngrp))
                          : nullptr;
    const float s2r = (TAG == I8ScaleTag::U8Group256RowBf16)
                          ? f32_from_bf16(static_cast<const uint16_t*>(w.scale2)[r])
                          : 1.0f;

    __m256 acc01 = _mm256_setzero_ps();
    __m128 acc2 = _mm_setzero_ps();
    for (int g = 0; g < ngrp; ++g) {
        __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256(), a2 = _mm256_setzero_si256(),
                a3 = _mm256_setzero_si256();
        __m256i a4 = _mm256_setzero_si256(), a5 = _mm256_setzero_si256(), a6 = _mm256_setzero_si256(),
                a7 = _mm256_setzero_si256();
        __m256i a8 = _mm256_setzero_si256(), a9 = _mm256_setzero_si256(), a10 = _mm256_setzero_si256(),
                a11 = _mm256_setzero_si256();
        for (int c = 0; c < N_CHUNKS; ++c) {
            const int off = c * 32;
            const __m256i wv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + off));
            a0 = _mm256_dpbssd_epi32(a0, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + off)));
            a1 = _mm256_dpbssd_epi32(a1, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + k1 + off)));
            a2 = _mm256_dpbssd_epi32(a2, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + 2 * k1 + off)));
            a3 = _mm256_dpbssd_epi32(a3, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + k3 + off)));
            a4 = _mm256_dpbssd_epi32(a4, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x4 + off)));
            a5 = _mm256_dpbssd_epi32(a5, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x4 + k1 + off)));
            a6 = _mm256_dpbssd_epi32(a6, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x4 + 2 * k1 + off)));
            a7 = _mm256_dpbssd_epi32(a7, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x4 + k3 + off)));
            a8 = _mm256_dpbssd_epi32(a8, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x8 + off)));
            a9 = _mm256_dpbssd_epi32(a9, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x8 + k1 + off)));
            a10 = _mm256_dpbssd_epi32(a10, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x8 + 2 * k1 + off)));
            a11 = _mm256_dpbssd_epi32(a11, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x8 + k3 + off)));
        }
        wp += GRP;
        x0 += GRP;
        x4 += GRP;
        x8 += GRP;
        const __m128i d0 = hsum4_ymm_epi32(a0, a1, a2, a3);
        const __m128i d1 = hsum4_ymm_epi32(a4, a5, a6, a7);
        const __m128i d2 = hsum4_ymm_epi32(a8, a9, a10, a11);
        const __m256 df01 = _mm256_cvtepi32_ps(_mm256_inserti128_si256(_mm256_castsi128_si256(d0), d1, 1));
        const __m128 df2 = _mm_cvtepi32_ps(d2);
        float ws = 1.0f;
        if constexpr (TAG == I8ScaleTag::RowF32) ws = cf ? cf[g] : 1.0f;
        else if constexpr (TAG == I8ScaleTag::Bf16Group128) ws = f32_from_bf16(sp16[g]);
        else ws = static_cast<float>(sp8[g]) * s2r;
        __m256 vxs01;
        __m128 vxs2;
        if (xs_tile != nullptr) {
            vxs01 = _mm256_loadu_ps(xs_tile[g]);
            vxs2 = _mm_loadu_ps(xs_tile[g] + 8);
        } else {
            const size_t ng = static_cast<size_t>(ngrp);
            const float* xp = xs + static_cast<size_t>(m0) * ng + static_cast<size_t>(g);
            vxs01 = _mm256_setr_ps(xp[0], xp[ng], xp[2 * ng], xp[3 * ng], xp[4 * ng], xp[5 * ng], xp[6 * ng], xp[7 * ng]);
            vxs2 = _mm_setr_ps(xp[8 * ng], xp[9 * ng], xp[10 * ng], xp[11 * ng]);
        }
        acc01 = _mm256_fmadd_ps(df01, _mm256_mul_ps(_mm256_set1_ps(ws), vxs01), acc01);
        acc2 = _mm_fmadd_ps(df2, _mm_mul_ps(_mm_set1_ps(ws), vxs2), acc2);
    }
    if constexpr (TAG == I8ScaleTag::RowF32) {
        const float rsv = static_cast<const float*>(w.scale)[r];
        acc01 = _mm256_mul_ps(acc01, _mm256_set1_ps(rsv));
        acc2 = _mm_mul_ps(acc2, _mm_set1_ps(rsv));
    }
    alignas(32) float out12[12];
    _mm256_store_ps(out12, acc01);
    _mm_store_ps(out12 + 8, acc2);
    for (int m = 0; m < 12; ++m) {
        float& dst = y[static_cast<size_t>(m0 + m) * static_cast<size_t>(ldy) + static_cast<size_t>(r)];
        dst = add ? (dst + out12[m]) : out12[m];
    }
}

template<int GRP, I8ScaleTag TAG>
STRATA_IQR_AVXVNNIINT8_FN void signed_i8_row_m8_avxvnniint8(const WeightDev& w, const int8_t* xq, const float* xs,
                                                            const float (*xs_tile)[16], int m0, int r, int K, int ngrp,
                                                            float* y, int64_t ldy, bool add) noexcept {
    constexpr int N_CHUNKS = GRP / 32;
    const int8_t* wp = reinterpret_cast<const int8_t*>(w.codes) + static_cast<size_t>(r) * static_cast<size_t>(K);
    const size_t k1 = static_cast<size_t>(K);
    const size_t k3 = k1 * 3;
    const int8_t* x0 = xq + static_cast<size_t>(m0) * k1;
    const int8_t* x4 = x0 + k1 * 4;
    const auto* cf = (TAG == I8ScaleTag::RowF32) ? static_cast<const float*>(w.scale2) : nullptr;
    const auto* sp16 = (TAG == I8ScaleTag::Bf16Group128)
                           ? (static_cast<const uint16_t*>(w.scale) + static_cast<size_t>(r) * static_cast<size_t>(ngrp))
                           : nullptr;
    const auto* sp8 = (TAG == I8ScaleTag::U8Group256RowBf16)
                          ? (static_cast<const uint8_t*>(w.scale) + static_cast<size_t>(r) * static_cast<size_t>(ngrp))
                          : nullptr;
    const float s2r = (TAG == I8ScaleTag::U8Group256RowBf16)
                          ? f32_from_bf16(static_cast<const uint16_t*>(w.scale2)[r])
                          : 1.0f;

    __m256 acc = _mm256_setzero_ps();
    for (int g = 0; g < ngrp; ++g) {
        __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256(), a2 = _mm256_setzero_si256(),
                a3 = _mm256_setzero_si256();
        __m256i a4 = _mm256_setzero_si256(), a5 = _mm256_setzero_si256(), a6 = _mm256_setzero_si256(),
                a7 = _mm256_setzero_si256();
        for (int c = 0; c < N_CHUNKS; ++c) {
            const int off = c * 32;
            const __m256i wv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + off));
            a0 = _mm256_dpbssd_epi32(a0, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + off)));
            a1 = _mm256_dpbssd_epi32(a1, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + k1 + off)));
            a2 = _mm256_dpbssd_epi32(a2, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + 2 * k1 + off)));
            a3 = _mm256_dpbssd_epi32(a3, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + k3 + off)));
            a4 = _mm256_dpbssd_epi32(a4, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x4 + off)));
            a5 = _mm256_dpbssd_epi32(a5, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x4 + k1 + off)));
            a6 = _mm256_dpbssd_epi32(a6, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x4 + 2 * k1 + off)));
            a7 = _mm256_dpbssd_epi32(a7, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x4 + k3 + off)));
        }
        wp += GRP;
        x0 += GRP;
        x4 += GRP;
        const __m128i d0 = hsum4_ymm_epi32(a0, a1, a2, a3);
        const __m128i d1 = hsum4_ymm_epi32(a4, a5, a6, a7);
        const __m256 df = _mm256_cvtepi32_ps(_mm256_inserti128_si256(_mm256_castsi128_si256(d0), d1, 1));
        float ws = 1.0f;
        if constexpr (TAG == I8ScaleTag::RowF32) ws = cf ? cf[g] : 1.0f;
        else if constexpr (TAG == I8ScaleTag::Bf16Group128) ws = f32_from_bf16(sp16[g]);
        else ws = static_cast<float>(sp8[g]) * s2r;
        __m256 vxs;
        if (xs_tile != nullptr) {
            vxs = _mm256_loadu_ps(xs_tile[g]);
        } else {
            const size_t ng = static_cast<size_t>(ngrp);
            const float* xp = xs + static_cast<size_t>(m0) * ng + static_cast<size_t>(g);
            vxs = _mm256_setr_ps(xp[0], xp[ng], xp[2 * ng], xp[3 * ng], xp[4 * ng], xp[5 * ng], xp[6 * ng], xp[7 * ng]);
        }
        acc = _mm256_fmadd_ps(df, _mm256_mul_ps(_mm256_set1_ps(ws), vxs), acc);
    }
    if constexpr (TAG == I8ScaleTag::RowF32) {
        acc = _mm256_mul_ps(acc, _mm256_set1_ps(static_cast<const float*>(w.scale)[r]));
    }
    alignas(32) float out8[8];
    _mm256_store_ps(out8, acc);
    for (int m = 0; m < 8; ++m) {
        float& dst = y[static_cast<size_t>(m0 + m) * static_cast<size_t>(ldy) + static_cast<size_t>(r)];
        dst = add ? (dst + out8[m]) : out8[m];
    }
}

template<int NR, int GRP, I8ScaleTag TAG>
STRATA_IQR_AVXVNNIINT8_FN void signed_i8_rows_m4_avxvnniint8(const WeightDev& w, const int8_t* xq, const float* xs,
                                                             const float (*xs_tile)[16], int m0, int r0, int K,
                                                             int ngrp, float* y, int64_t ldy, bool add) noexcept {
    constexpr int N_CHUNKS = GRP / 32;
    const auto* w8 = reinterpret_cast<const int8_t*>(w.codes);
    const size_t k1 = static_cast<size_t>(K);
    const size_t k3 = k1 * 3;
    const int8_t* wp[NR];
    for (int j = 0; j < NR; ++j) wp[j] = w8 + static_cast<size_t>(r0 + j) * k1;
    const int8_t* x0 = xq + static_cast<size_t>(m0) * k1;
    const auto* cf = (TAG == I8ScaleTag::RowF32) ? static_cast<const float*>(w.scale2) : nullptr;
    const uint16_t* sp16[NR] = {};
    const uint8_t* sp8[NR] = {};
    float s2r[NR] = {};
    for (int j = 0; j < NR; ++j) {
        if constexpr (TAG == I8ScaleTag::Bf16Group128) {
            sp16[j] = static_cast<const uint16_t*>(w.scale) + static_cast<size_t>(r0 + j) * static_cast<size_t>(ngrp);
        } else if constexpr (TAG == I8ScaleTag::U8Group256RowBf16) {
            sp8[j] = static_cast<const uint8_t*>(w.scale) + static_cast<size_t>(r0 + j) * static_cast<size_t>(ngrp);
            s2r[j] = f32_from_bf16(static_cast<const uint16_t*>(w.scale2)[r0 + j]);
        }
    }
    __m128 acc[NR];
    for (int j = 0; j < NR; ++j) acc[j] = _mm_setzero_ps();
    for (int g = 0; g < ngrp; ++g) {
        __m256i a[NR][4];
        for (int j = 0; j < NR; ++j) {
            for (int m = 0; m < 4; ++m) a[j][m] = _mm256_setzero_si256();
        }
        for (int c = 0; c < N_CHUNKS; ++c) {
            const int off = c * 32;
            const __m256i xv0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + off));
            const __m256i xv1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + k1 + off));
            const __m256i xv2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + 2 * k1 + off));
            const __m256i xv3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + k3 + off));
            for (int j = 0; j < NR; ++j) {
                const __m256i wv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp[j] + off));
                a[j][0] = _mm256_dpbssd_epi32(a[j][0], wv, xv0);
                a[j][1] = _mm256_dpbssd_epi32(a[j][1], wv, xv1);
                a[j][2] = _mm256_dpbssd_epi32(a[j][2], wv, xv2);
                a[j][3] = _mm256_dpbssd_epi32(a[j][3], wv, xv3);
            }
        }
        for (int j = 0; j < NR; ++j) wp[j] += GRP;
        x0 += GRP;
        __m128 vxs;
        if (xs_tile != nullptr) {
            vxs = _mm_loadu_ps(xs_tile[g]);
        } else {
            const size_t ng = static_cast<size_t>(ngrp);
            const float* xp = xs + static_cast<size_t>(m0) * ng + static_cast<size_t>(g);
            vxs = _mm_setr_ps(xp[0], xp[ng], xp[2 * ng], xp[3 * ng]);
        }
        for (int j = 0; j < NR; ++j) {
            const __m128 df = _mm_cvtepi32_ps(hsum4_ymm_epi32(a[j][0], a[j][1], a[j][2], a[j][3]));
            float ws = 1.0f;
            if constexpr (TAG == I8ScaleTag::RowF32) ws = cf ? cf[g] : 1.0f;
            else if constexpr (TAG == I8ScaleTag::Bf16Group128) ws = f32_from_bf16(sp16[j][g]);
            else ws = static_cast<float>(sp8[j][g]) * s2r[j];
            acc[j] = _mm_fmadd_ps(df, _mm_mul_ps(_mm_set1_ps(ws), vxs), acc[j]);
        }
    }
    for (int j = 0; j < NR; ++j) {
        if constexpr (TAG == I8ScaleTag::RowF32) {
            acc[j] = _mm_mul_ps(acc[j], _mm_set1_ps(static_cast<const float*>(w.scale)[r0 + j]));
        }
        alignas(16) float out4[4];
        _mm_store_ps(out4, acc[j]);
        for (int m = 0; m < 4; ++m) {
            float& dst = y[static_cast<size_t>(m0 + m) * static_cast<size_t>(ldy) + static_cast<size_t>(r0 + j)];
            dst = add ? (dst + out4[m]) : out4[m];
        }
    }
}

template<int GRP, I8ScaleTag TAG>
STRATA_IQR_AVXVNNIINT8_FN void gemm_rows_signed_i8_avxvnniint8_tag(const WeightDev& w, const int8_t* xq, const float* xs,
                                                                   int M, int r0, int r1, float* y, int64_t ldy,
                                                                   bool add) noexcept {
    const int K = w.cols;
    const int ngrp = K / GRP;
    constexpr int kMaxPackGrp = 256;
    alignas(32) float xs_tile[kMaxPackGrp][16];
    const bool can_pack = (ngrp <= kMaxPackGrp);
    constexpr int kRowBand = 64;
    for (int rb = r0; rb < r1; rb += kRowBand) {
        const int re = (rb + kRowBand < r1) ? (rb + kRowBand) : r1;
        for (int m0 = 0; m0 < M;) {
            const int mb = next_mb_256_vnni(M - m0);
            if (mb == 12) {
                if (can_pack) {
                    for (int g = 0; g < ngrp; ++g) {
                        for (int m = 0; m < 12; ++m) {
                            xs_tile[g][m] = xs[static_cast<size_t>(m0 + m) * static_cast<size_t>(ngrp) + static_cast<size_t>(g)];
                        }
                    }
                }
                for (int r = rb; r < re; ++r) {
                    signed_i8_row_m12_avxvnniint8<GRP, TAG>(w, xq, xs, can_pack ? xs_tile : nullptr, m0, r, K, ngrp, y, ldy, add);
                }
            } else if (mb == 8) {
                if (can_pack) {
                    for (int g = 0; g < ngrp; ++g) {
                        for (int m = 0; m < 8; ++m) {
                            xs_tile[g][m] = xs[static_cast<size_t>(m0 + m) * static_cast<size_t>(ngrp) + static_cast<size_t>(g)];
                        }
                    }
                }
                for (int r = rb; r < re; ++r) {
                    signed_i8_row_m8_avxvnniint8<GRP, TAG>(w, xq, xs, can_pack ? xs_tile : nullptr, m0, r, K, ngrp, y, ldy, add);
                }
            } else if (mb == 4) {
                if (can_pack) {
                    for (int g = 0; g < ngrp; ++g) {
                        for (int m = 0; m < 4; ++m) {
                            xs_tile[g][m] = xs[static_cast<size_t>(m0 + m) * static_cast<size_t>(ngrp) + static_cast<size_t>(g)];
                        }
                    }
                }
                int r = rb;
                for (; r + 2 <= re; r += 2) {
                    signed_i8_rows_m4_avxvnniint8<2, GRP, TAG>(w, xq, xs, can_pack ? xs_tile : nullptr, m0, r, K, ngrp, y, ldy, add);
                }
                for (; r < re; ++r) {
                    signed_i8_rows_m4_avxvnniint8<1, GRP, TAG>(w, xq, xs, can_pack ? xs_tile : nullptr, m0, r, K, ngrp, y, ldy, add);
                }
            } else if (mb == 2) {
                int r = rb;
                for (; r + 4 <= re; r += 4) signed_i8_block_avxvnniint8<4, 2, GRP>(w, xq, xs, m0, r, K, ngrp, y, ldy, add);
                for (; r + 2 <= re; r += 2) signed_i8_block_avxvnniint8<2, 2, GRP>(w, xq, xs, m0, r, K, ngrp, y, ldy, add);
                for (; r < re; ++r) signed_i8_block_avxvnniint8<1, 2, GRP>(w, xq, xs, m0, r, K, ngrp, y, ldy, add);
            } else {
                int r = rb;
                for (; r + 8 <= re; r += 8) signed_i8_block_avxvnniint8<8, 1, GRP>(w, xq, xs, m0, r, K, ngrp, y, ldy, add);
                for (; r + 4 <= re; r += 4) signed_i8_block_avxvnniint8<4, 1, GRP>(w, xq, xs, m0, r, K, ngrp, y, ldy, add);
                for (; r < re; ++r) signed_i8_block_avxvnniint8<1, 1, GRP>(w, xq, xs, m0, r, K, ngrp, y, ldy, add);
            }
            m0 += mb;
        }
    }
}

template<int GRP>
STRATA_IQR_AVXVNNIINT8_FN void gemm_rows_signed_i8_avxvnniint8_grp(const WeightDev& w, const int8_t* xq, const float* xs,
                                                                   int M, int r0, int r1, float* y, int64_t ldy,
                                                                   bool add) noexcept {
    const int K = w.cols;
    const int ngrp = K / GRP;
    if (M == 1) {
        int r = r0;
        for (; r + 8 <= r1; r += 8) signed_i8_block_avxvnniint8<8, 1, GRP>(w, xq, xs, 0, r, K, ngrp, y, ldy, add);
        for (; r + 4 <= r1; r += 4) signed_i8_block_avxvnniint8<4, 1, GRP>(w, xq, xs, 0, r, K, ngrp, y, ldy, add);
        for (; r < r1; ++r) signed_i8_block_avxvnniint8<1, 1, GRP>(w, xq, xs, 0, r, K, ngrp, y, ldy, add);
        return;
    }
    if constexpr (GRP == 256) {
        gemm_rows_signed_i8_avxvnniint8_tag<256, I8ScaleTag::U8Group256RowBf16>(w, xq, xs, M, r0, r1, y, ldy, add);
    } else if (w.form.scale == ScaleKind::Bf16Group128) {
        gemm_rows_signed_i8_avxvnniint8_tag<kBlockK, I8ScaleTag::Bf16Group128>(w, xq, xs, M, r0, r1, y, ldy, add);
    } else {
        gemm_rows_signed_i8_avxvnniint8_tag<kBlockK, I8ScaleTag::RowF32>(w, xq, xs, M, r0, r1, y, ldy, add);
    }
}

STRATA_IQR_AVXVNNIINT8_FN void gemm_rows_signed_i8_avxvnniint8(const WeightDev& w, const int8_t* xq, const float* xs,
                                                               int M, int r0, int r1, float* y, int64_t ldy,
                                                               bool add) noexcept {
    if (w.form.scale == ScaleKind::U8Group256RowBf16) {
        gemm_rows_signed_i8_avxvnniint8_grp<256>(w, xq, xs, M, r0, r1, y, ldy, add);
    } else {
        gemm_rows_signed_i8_avxvnniint8_grp<kBlockK>(w, xq, xs, M, r0, r1, y, ldy, add);
    }
}

template<int B, int L_CONST>
STRATA_IQR_AVXVNNIINT8_FN inline void decode_chunk16_mad_s8_avxvnniint8(const uint32_t (&cw)[4][16], int L_rt,
                                                                        uint32_t st_mask, uint32_t a24, uint32_t mb,
                                                                        int8_t* wtile_col, int stride) noexcept {
    const __m256i va = _mm256_set1_epi32(static_cast<int>(a24));
    const __m256i vb = _mm256_set1_epi32(static_cast<int>(mb));
    const __m256i vmask = _mm256_set1_epi32(0x3F3F3F3F);
    const __m256i vones = _mm256_set1_epi32(0x01010101);
    const __m256i vneg = _mm256_set1_epi32(-126);
    const __m256i vst_mask = _mm256_set1_epi32(static_cast<int>(L_CONST == 16 ? 0xFFFFu : st_mask));
    const __m256i c0a = _mm256_load_si256(reinterpret_cast<const __m256i*>(cw[0]));
    const __m256i c0b = _mm256_load_si256(reinterpret_cast<const __m256i*>(cw[0] + 8));
    const __m256i c1a = _mm256_load_si256(reinterpret_cast<const __m256i*>(cw[1]));
    const __m256i c1b = _mm256_load_si256(reinterpret_cast<const __m256i*>(cw[1] + 8));
    const __m256i c2a = (B >= 4) ? _mm256_load_si256(reinterpret_cast<const __m256i*>(cw[2])) : _mm256_setzero_si256();
    const __m256i c2b = (B >= 4) ? _mm256_load_si256(reinterpret_cast<const __m256i*>(cw[2] + 8)) : _mm256_setzero_si256();
    const __m256i c3a = (B >= 6) ? _mm256_load_si256(reinterpret_cast<const __m256i*>(cw[3])) : _mm256_setzero_si256();
    const __m256i c3b = (B >= 6) ? _mm256_load_si256(reinterpret_cast<const __m256i*>(cw[3] + 8)) : _mm256_setzero_si256();
    const int L = (L_CONST > 0) ? L_CONST : L_rt;

    for (int q = 0; q < kTileRows; ++q) {
        const int bo = q * B;
        const int qi = bo >> 5;
        const int sh = bo & 31;
        __m256i wa = (qi == 0) ? c0a : ((qi == 1) ? c1a : ((qi == 2) ? c2a : c3a));
        __m256i wb = (qi == 0) ? c0b : ((qi == 1) ? c1b : ((qi == 2) ? c2b : c3b));
        __m256i s0 = _mm256_srli_epi32(wa, sh);
        __m256i s1 = _mm256_srli_epi32(wb, sh);
        if (sh + L > 32) {
            const __m256i na = (qi == 0) ? c1a : ((qi == 1) ? c2a : c3a);
            const __m256i nb = (qi == 0) ? c1b : ((qi == 1) ? c2b : c3b);
            s0 = _mm256_or_si256(s0, _mm256_slli_epi32(na, 32 - sh));
            s1 = _mm256_or_si256(s1, _mm256_slli_epi32(nb, 32 - sh));
        }
        s0 = _mm256_and_si256(s0, vst_mask);
        s1 = _mm256_and_si256(s1, vst_mask);
        const __m256i h0 = _mm256_and_si256(_mm256_add_epi32(_mm256_mullo_epi32(s0, va), vb), vmask);
        const __m256i h1 = _mm256_and_si256(_mm256_add_epi32(_mm256_mullo_epi32(s1, va), vb), vmask);
        const __m256i r0 = _mm256_dpbssd_epi32(vneg, h0, vones);
        const __m256i r1 = _mm256_dpbssd_epi32(vneg, h1, vones);
        _mm_store_si128(reinterpret_cast<__m128i*>(wtile_col + static_cast<size_t>(15 - q) * static_cast<size_t>(stride)), pack16_epi32_to_i8_avx2(r0, r1));
    }
}

template<int B>
STRATA_IQR_AVXVNNIINT8_FN inline void decode_trellis_tile16_b_avxvnniint8(const uint32_t* unit, const uint32_t* up_unit,
                                                                          int L, uint32_t st_mask, uint32_t a24,
                                                                          uint32_t mb, const int8_t* lut,
                                                                          int8_t (&wtile)[kTileRows][kBlockK]) noexcept {
    alignas(64) uint32_t cw[4][16];
    for (int l0 = 0; l0 < kLanesPerUnit; l0 += 4) {
        const int col0 = 4 * l0;
        load_chunk16_cw<B>(unit, up_unit, l0, L, cw);
        if (lut != nullptr) {
            for (int q = 0; q < kTileRows; ++q) {
                const int bo = q * B;
                const int qi = bo >> 5;
                const int sh = bo & 31;
                const int r = kTileRows - 1 - q;
                for (int c = 0; c < 16; ++c) {
                    uint32_t st = cw[qi][c] >> static_cast<unsigned>(sh);
                    if (sh + L > 32) st |= cw[qi + 1][c] << static_cast<unsigned>(32 - sh);
                    wtile[r][col0 + c] = lut[st & st_mask];
                }
            }
        } else if (L == 16) {
            decode_chunk16_mad_s8_avxvnniint8<B, 16>(cw, 16, st_mask, a24, mb, &wtile[0][col0], kBlockK);
        } else {
            decode_chunk16_mad_s8_avxvnniint8<B, 0>(cw, L, st_mask, a24, mb, &wtile[0][col0], kBlockK);
        }
    }
}

template<int G, int K>
STRATA_IQR_AVXVNNIINT8_FN inline void decode_madg_tile16_gk_avxvnniint8(const uint8_t* cur_tile,
                                                                        const uint8_t* prev_tile, const Form& form,
                                                                        int8_t (&wtile)[kTileRows][kBlockK]) noexcept {
    constexpr int S = kTileRows / G;
    constexpr int SPAN = (12 + K - 1) / K;
    constexpr size_t STEP_BYTES = static_cast<size_t>(kBlockK / 8) * static_cast<size_t>(K);
    constexpr int MAX_LOAD_OFF = static_cast<int>(STEP_BYTES) - 16;
    const __m256i vk_mask = _mm256_set1_epi32((1 << K) - 1);
    const __m256i vst_mask = _mm256_set1_epi32(0xFFF);
    const __m256i vmask = _mm256_set1_epi32(0x3F3F3F3F);
    const __m256i vones = _mm256_set1_epi32(0x01010101);
    const __m256i vneg = _mm256_set1_epi32(-126);
    __m256i va[G];
    __m256i vb[G];
    for (int j = 0; j < G; ++j) {
        va[j] = _mm256_set1_epi32(static_cast<int>(form.mad_a_g[j] & 0xFFFFFFu));
        vb[j] = _mm256_set1_epi32(static_cast<int>(form.mad_b_g[j]));
    }
    __m256i shuf_lo_base, shuf_hi_base, shift_lo, shift_hi;
    make_madg_unpack_tables_avx2<K>(shuf_lo_base, shuf_hi_base, shift_lo, shift_hi);

    for (int cg = 0; cg < 8; ++cg) {
        const int col0 = cg * 16;
        const int byte0 = cg * 2 * K;
        const int load_off = (byte0 <= MAX_LOAD_OFF) ? byte0 : MAX_LOAD_OFF;
        const int delta = byte0 - load_off;
        const __m256i vdelta = _mm256_set1_epi8(static_cast<char>(delta));
        const __m256i shuf_lo = (delta == 0) ? shuf_lo_base : _mm256_add_epi8(shuf_lo_base, vdelta);
        const __m256i shuf_hi = (delta == 0) ? shuf_hi_base : _mm256_add_epi8(shuf_hi_base, vdelta);

        __m256i st0 = _mm256_setzero_si256();
        __m256i st1 = _mm256_setzero_si256();
        for (int seed = SPAN - 1; seed >= 1; --seed) {
            __m256i c0, c1;
            unpack16_madg_codes_avx2<K>(prev_tile + static_cast<size_t>(S - seed) * STEP_BYTES + load_off, shuf_lo,
                                        shuf_hi, shift_lo, shift_hi, vk_mask, c0, c1);
            st0 = _mm256_or_si256(_mm256_slli_epi32(st0, K), c0);
            st1 = _mm256_or_si256(_mm256_slli_epi32(st1, K), c1);
        }
        for (int s = 0; s < S; ++s) {
            __m256i c0, c1;
            unpack16_madg_codes_avx2<K>(cur_tile + static_cast<size_t>(s) * STEP_BYTES + load_off, shuf_lo, shuf_hi,
                                        shift_lo, shift_hi, vk_mask, c0, c1);
            st0 = _mm256_and_si256(_mm256_or_si256(_mm256_slli_epi32(st0, K), c0), vst_mask);
            st1 = _mm256_and_si256(_mm256_or_si256(_mm256_slli_epi32(st1, K), c1), vst_mask);
            for (int j = 0; j < G; ++j) {
                const __m256i h0 = _mm256_and_si256(_mm256_add_epi32(_mm256_mullo_epi32(st0, va[j]), vb[j]), vmask);
                const __m256i h1 = _mm256_and_si256(_mm256_add_epi32(_mm256_mullo_epi32(st1, va[j]), vb[j]), vmask);
                const __m256i r0 = _mm256_dpbssd_epi32(vneg, h0, vones);
                const __m256i r1 = _mm256_dpbssd_epi32(vneg, h1, vones);
                _mm_store_si128(reinterpret_cast<__m128i*>(&wtile[s * G + j][col0]), pack16_epi32_to_i8_avx2(r0, r1));
            }
        }
    }
}

STRATA_IQR_AVXVNNIINT8_FN inline void decode_madg_tile16_avxvnniint8(const WeightDev& w, int rt, int kb,
                                                                     int8_t (&wtile)[kTileRows][kBlockK]) noexcept {
    const int nkb = w.cols / kBlockK;
    const int run_tiles = w.form.run_rows / kTileRows;
    const int rp = (rt % run_tiles == 0) ? (rt + run_tiles - 1) : (rt - 1);
    const size_t tile_stride = madg_tile_bytes(w.form.g, w.form.bits);
    const uint8_t* cur_tile =
        w.codes + (static_cast<size_t>(rt) * static_cast<size_t>(nkb) + static_cast<size_t>(kb)) * tile_stride;
    const uint8_t* prev_tile =
        w.codes + (static_cast<size_t>(rp) * static_cast<size_t>(nkb) + static_cast<size_t>(kb)) * tile_stride;
    if (w.form.g == 2 && w.form.bits == 5) {
        decode_madg_tile16_gk_avxvnniint8<2, 5>(cur_tile, prev_tile, w.form, wtile);
    } else if (w.form.g == 2 && w.form.bits == 3) {
        decode_madg_tile16_gk_avxvnniint8<2, 3>(cur_tile, prev_tile, w.form, wtile);
    } else if (w.form.g == 4 && w.form.bits == 5) {
        decode_madg_tile16_gk_avxvnniint8<4, 5>(cur_tile, prev_tile, w.form, wtile);
    } else {
        decode_madg_tile16_gk_avxvnniint8<4, 7>(cur_tile, prev_tile, w.form, wtile);
    }
}

STRATA_IQR_AVXVNNIINT8_FN inline void decode_trellis_tile16_avxvnniint8(const WeightDev& w, int rt, int kb,
                                                                        const int8_t* lut,
                                                                        int8_t (&wtile)[kTileRows][kBlockK]) noexcept {
    if (w.form.kind == Kind::TrellisMadG) {
        decode_madg_tile16_avxvnniint8(w, rt, kb, wtile);
        return;
    }
    const int B = w.form.bits;
    const int udw = unit_dwords(B);
    const int nkb = w.cols / kBlockK;
    const int run_tiles = w.form.run_rows / kTileRows;
    const int rp = (rt % run_tiles == 0) ? (rt + run_tiles - 1) : (rt - 1);
    const auto* w_u32 = reinterpret_cast<const uint32_t*>(w.codes);
    const uint32_t* unit =
        w_u32 + (static_cast<size_t>(rt) * static_cast<size_t>(nkb) + static_cast<size_t>(kb)) * static_cast<size_t>(udw);
    const uint32_t* up_unit =
        w_u32 + (static_cast<size_t>(rp) * static_cast<size_t>(nkb) + static_cast<size_t>(kb)) * static_cast<size_t>(udw);
    const int L = w.form.state_bits;
    const uint32_t st_mask = (1u << static_cast<unsigned>(L)) - 1u;
    const uint32_t a24 = w.form.mad_a & 0xFFFFFFu;
    const uint32_t mb = w.form.mad_b;
    switch (B) {
        case 2: decode_trellis_tile16_b_avxvnniint8<2>(unit, up_unit, L, st_mask, a24, mb, lut, wtile); break;
        case 3: decode_trellis_tile16_b_avxvnniint8<3>(unit, up_unit, L, st_mask, a24, mb, lut, wtile); break;
        case 4: decode_trellis_tile16_b_avxvnniint8<4>(unit, up_unit, L, st_mask, a24, mb, lut, wtile); break;
        case 5: decode_trellis_tile16_b_avxvnniint8<5>(unit, up_unit, L, st_mask, a24, mb, lut, wtile); break;
        case 6: decode_trellis_tile16_b_avxvnniint8<6>(unit, up_unit, L, st_mask, a24, mb, lut, wtile); break;
        default: decode_trellis_tile16_b_avxvnniint8<7>(unit, up_unit, L, st_mask, a24, mb, lut, wtile); break;
    }
}

template<int NR, int MB>
STRATA_IQR_AVXVNNIINT8_FN inline void dot128_tile_rows_s8_avxvnniint8(const int8_t (&wtile)[kTileRows][kBlockK], int q0,
                                                                      const int8_t* const (&x_ptrs)[MB],
                                                                      int32_t (&dots)[MB][kTileRows]) noexcept {
    __m256i a[NR][MB];
    for (int r = 0; r < NR; ++r) {
        for (int m = 0; m < MB; ++m) a[r][m] = _mm256_setzero_si256();
    }
    for (int off = 0; off < kBlockK; off += 32) {
        if constexpr (MB == 1) {
            const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_ptrs[0] + off));
            for (int r = 0; r < NR; ++r) {
                a[r][0] = _mm256_dpbssd_epi32(a[r][0], _mm256_load_si256(reinterpret_cast<const __m256i*>(wtile[q0 + r] + off)), xv);
            }
        } else {
            for (int r = 0; r < NR; ++r) {
                const __m256i wv = _mm256_load_si256(reinterpret_cast<const __m256i*>(wtile[q0 + r] + off));
                for (int m = 0; m < MB; ++m) {
                    a[r][m] = _mm256_dpbssd_epi32(
                        a[r][m], wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_ptrs[m] + off)));
                }
            }
        }
    }
    if constexpr (MB == 1 && (NR == 4 || NR == 8)) {
        constexpr int r1 = (NR >= 4) ? 1 : 0;
        constexpr int r2 = (NR >= 4) ? 2 : 0;
        constexpr int r3 = (NR >= 4) ? 3 : 0;
        for (int r = 0; r < NR; r += 4) {
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dots[0] + q0 + r),
                             hsum4_ymm_epi32(a[r + 0][0], a[r + r1][0], a[r + r2][0], a[r + r3][0]));
        }
    } else if constexpr (MB >= 4) {
        constexpr int m1 = (MB >= 4) ? 1 : 0;
        constexpr int m2 = (MB >= 4) ? 2 : 0;
        constexpr int m3 = (MB >= 4) ? 3 : 0;
        for (int r = 0; r < NR; ++r) {
            alignas(16) int32_t tmp[4];
            _mm_store_si128(reinterpret_cast<__m128i*>(tmp), hsum4_ymm_epi32(a[r][0], a[r][m1], a[r][m2], a[r][m3]));
            for (int m = 0; m < 4; ++m) dots[m][q0 + r] = tmp[m];
            for (int m = 4; m < MB; ++m) dots[m][q0 + r] = hsum_ymm_epi32(a[r][m]);
        }
    } else {
        for (int r = 0; r < NR; ++r) {
            for (int m = 0; m < MB; ++m) dots[m][q0 + r] = hsum_ymm_epi32(a[r][m]);
        }
    }
}

template<int MB>
STRATA_IQR_AVXVNNIINT8_FN inline void dot128_tile16_s8_mN_avxvnniint8(const int8_t (&wtile)[kTileRows][kBlockK],
                                                                      const int8_t* xq_base, size_t k_stride,
                                                                      int32_t (&dots)[MB][kTileRows]) noexcept {
    if constexpr (MB == 1) {
        const int8_t* xp1[1] = {xq_base};
        dot128_tile_rows_s8_avxvnniint8<8, 1>(wtile, 0, xp1, dots);
        dot128_tile_rows_s8_avxvnniint8<8, 1>(wtile, 8, xp1, dots);
    } else if constexpr (MB == 12) {
        const size_t k3 = k_stride * 3;
        const int8_t* x0 = xq_base;
        const int8_t* x4 = xq_base + k_stride * 4;
        const int8_t* x8 = xq_base + k_stride * 8;
        for (int q = 0; q < kTileRows; ++q) {
            __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256(), a2 = _mm256_setzero_si256(),
                    a3 = _mm256_setzero_si256();
            __m256i a4 = _mm256_setzero_si256(), a5 = _mm256_setzero_si256(), a6 = _mm256_setzero_si256(),
                    a7 = _mm256_setzero_si256();
            __m256i a8 = _mm256_setzero_si256(), a9 = _mm256_setzero_si256(), a10 = _mm256_setzero_si256(),
                    a11 = _mm256_setzero_si256();
            for (int off = 0; off < kBlockK; off += 32) {
                const __m256i wv = _mm256_load_si256(reinterpret_cast<const __m256i*>(wtile[q] + off));
                a0 = _mm256_dpbssd_epi32(a0, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + off)));
                a1 = _mm256_dpbssd_epi32(a1, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + k_stride + off)));
                a2 = _mm256_dpbssd_epi32(a2, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + 2 * k_stride + off)));
                a3 = _mm256_dpbssd_epi32(a3, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + k3 + off)));
                a4 = _mm256_dpbssd_epi32(a4, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x4 + off)));
                a5 = _mm256_dpbssd_epi32(a5, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x4 + k_stride + off)));
                a6 = _mm256_dpbssd_epi32(a6, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x4 + 2 * k_stride + off)));
                a7 = _mm256_dpbssd_epi32(a7, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x4 + k3 + off)));
                a8 = _mm256_dpbssd_epi32(a8, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x8 + off)));
                a9 = _mm256_dpbssd_epi32(a9, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x8 + k_stride + off)));
                a10 = _mm256_dpbssd_epi32(a10, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x8 + 2 * k_stride + off)));
                a11 = _mm256_dpbssd_epi32(a11, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x8 + k3 + off)));
            }
            alignas(16) int32_t t0[4], t1[4], t2[4];
            _mm_store_si128(reinterpret_cast<__m128i*>(t0), hsum4_ymm_epi32(a0, a1, a2, a3));
            _mm_store_si128(reinterpret_cast<__m128i*>(t1), hsum4_ymm_epi32(a4, a5, a6, a7));
            _mm_store_si128(reinterpret_cast<__m128i*>(t2), hsum4_ymm_epi32(a8, a9, a10, a11));
            for (int m = 0; m < 4; ++m) {
                dots[m][q] = t0[m];
                dots[m + 4][q] = t1[m];
                dots[m + 8][q] = t2[m];
            }
        }
    } else if constexpr (MB == 8) {
        const size_t k3 = k_stride * 3;
        const int8_t* x0 = xq_base;
        const int8_t* x4 = xq_base + k_stride * 4;
        for (int q = 0; q < kTileRows; ++q) {
            __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256(), a2 = _mm256_setzero_si256(),
                    a3 = _mm256_setzero_si256();
            __m256i a4 = _mm256_setzero_si256(), a5 = _mm256_setzero_si256(), a6 = _mm256_setzero_si256(),
                    a7 = _mm256_setzero_si256();
            for (int off = 0; off < kBlockK; off += 32) {
                const __m256i wv = _mm256_load_si256(reinterpret_cast<const __m256i*>(wtile[q] + off));
                a0 = _mm256_dpbssd_epi32(a0, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + off)));
                a1 = _mm256_dpbssd_epi32(a1, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + k_stride + off)));
                a2 = _mm256_dpbssd_epi32(a2, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + 2 * k_stride + off)));
                a3 = _mm256_dpbssd_epi32(a3, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + k3 + off)));
                a4 = _mm256_dpbssd_epi32(a4, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x4 + off)));
                a5 = _mm256_dpbssd_epi32(a5, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x4 + k_stride + off)));
                a6 = _mm256_dpbssd_epi32(a6, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x4 + 2 * k_stride + off)));
                a7 = _mm256_dpbssd_epi32(a7, wv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x4 + k3 + off)));
            }
            alignas(16) int32_t t0[4], t1[4];
            _mm_store_si128(reinterpret_cast<__m128i*>(t0), hsum4_ymm_epi32(a0, a1, a2, a3));
            _mm_store_si128(reinterpret_cast<__m128i*>(t1), hsum4_ymm_epi32(a4, a5, a6, a7));
            for (int m = 0; m < 4; ++m) {
                dots[m][q] = t0[m];
                dots[m + 4][q] = t1[m];
            }
        }
    } else if constexpr (MB == 4) {
        const int8_t* xp[4] = {xq_base, xq_base + k_stride, xq_base + 2 * k_stride, xq_base + 3 * k_stride};
        for (int q = 0; q < kTileRows; q += 2) dot128_tile_rows_s8_avxvnniint8<2, 4>(wtile, q, xp, dots);
    } else {
        const int8_t* xp[2] = {xq_base, xq_base + k_stride};
        for (int q = 0; q < kTileRows; q += 4) dot128_tile_rows_s8_avxvnniint8<4, 2>(wtile, q, xp, dots);
    }
}

template<int MB>
STRATA_IQR_AVXVNNIINT8_FN inline void trellis_accum_mb_avxvnniint8(const int8_t (&wtile)[kTileRows][kBlockK],
                                                                   const int8_t* xq, const float* xs, int m0, int kb,
                                                                   int K, int nkb, __m256 ws_lo, __m256 ws_hi,
                                                                   float* acc_buf) noexcept {
    const int8_t* xq_base = xq + static_cast<size_t>(m0) * static_cast<size_t>(K) + static_cast<size_t>(kb) * kBlockK;
    alignas(32) int32_t dots[MB][kTileRows];
    dot128_tile16_s8_mN_avxvnniint8<MB>(wtile, xq_base, static_cast<size_t>(K), dots);
    for (int j = 0; j < MB; ++j) {
        const __m256 vx = _mm256_set1_ps(xs[static_cast<size_t>(m0 + j) * static_cast<size_t>(nkb) + static_cast<size_t>(kb)]);
        float* am = acc_buf + static_cast<size_t>(m0 + j) * kTileRows;
        const __m256 acc_lo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(dots[j]))),
                                              _mm256_mul_ps(ws_lo, vx), _mm256_loadu_ps(am));
        const __m256 acc_hi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(dots[j] + 8))),
                                              _mm256_mul_ps(ws_hi, vx), _mm256_loadu_ps(am + 8));
        _mm256_storeu_ps(am, acc_lo);
        _mm256_storeu_ps(am + 8, acc_hi);
    }
}

STRATA_IQR_AVXVNNIINT8_FN void gemm_rows_trellis_avxvnniint8(const WeightDev& w, const int8_t* xq, const float* xs,
                                                             int M, int r0, int r1, float* y, int64_t ldy, bool add,
                                                             float* acc_buf) noexcept {
    const int K = w.cols;
    const int nkb = K / kBlockK;
    const int8_t* lut = (w.form.kind == Kind::TrellisLut) ? w.lut : nullptr;
    const auto* cf = (w.form.scale == ScaleKind::RowF32) ? static_cast<const float*>(w.scale2) : nullptr;
    const bool is_row_f32 = (w.form.scale == ScaleKind::RowF32);
    alignas(64) int8_t wtile[kTileRows][kBlockK];
    const int rt0 = r0 / kTileRows;
    const int rt1 = r1 / kTileRows;

    for (int rt = rt0; rt < rt1; ++rt) {
        const int row0 = rt * kTileRows;
        __m256 rs_lo = _mm256_setzero_ps();
        __m256 rs_hi = _mm256_setzero_ps();
        if (is_row_f32) {
            const auto* rs = static_cast<const float*>(w.scale) + row0;
            rs_lo = _mm256_loadu_ps(rs);
            rs_hi = _mm256_loadu_ps(rs + 8);
        }
        if (M == 1) {
            __m256 acc_lo = _mm256_setzero_ps();
            __m256 acc_hi = _mm256_setzero_ps();
            for (int kb = 0; kb < nkb; ++kb) {
                decode_trellis_tile16_avxvnniint8(w, rt, kb, lut, wtile);
                alignas(32) int32_t dots[1][kTileRows];
                dot128_tile16_s8_mN_avxvnniint8<1>(wtile, xq + static_cast<size_t>(kb) * kBlockK, static_cast<size_t>(K), dots);
                __m256 ws_lo, ws_hi;
                load_tile16_scales_avx2(w, rt, kb, nkb, cf, ws_lo, ws_hi);
                const __m256 vx = _mm256_set1_ps(xs[kb]);
                acc_lo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(dots[0]))),
                                         _mm256_mul_ps(ws_lo, vx), acc_lo);
                acc_hi = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(dots[0] + 8))),
                    _mm256_mul_ps(ws_hi, vx), acc_hi);
            }
            store_tile16_row_avx2(y + row0, acc_lo, acc_hi, is_row_f32, rs_lo, rs_hi, add);
            continue;
        }
        std::memset(acc_buf, 0, static_cast<size_t>(M) * kTileRows * sizeof(float));
        for (int kb = 0; kb < nkb; ++kb) {
            decode_trellis_tile16_avxvnniint8(w, rt, kb, lut, wtile);
            __m256 ws_lo, ws_hi;
            load_tile16_scales_avx2(w, rt, kb, nkb, cf, ws_lo, ws_hi);
            for (int m0 = 0; m0 < M;) {
                const int mb = next_mb_256_vnni(M - m0);
                if (mb == 12) trellis_accum_mb_avxvnniint8<12>(wtile, xq, xs, m0, kb, K, nkb, ws_lo, ws_hi, acc_buf);
                else if (mb == 8) trellis_accum_mb_avxvnniint8<8>(wtile, xq, xs, m0, kb, K, nkb, ws_lo, ws_hi, acc_buf);
                else if (mb == 4) trellis_accum_mb_avxvnniint8<4>(wtile, xq, xs, m0, kb, K, nkb, ws_lo, ws_hi, acc_buf);
                else if (mb == 2) trellis_accum_mb_avxvnniint8<2>(wtile, xq, xs, m0, kb, K, nkb, ws_lo, ws_hi, acc_buf);
                else trellis_accum_mb_avxvnniint8<1>(wtile, xq, xs, m0, kb, K, nkb, ws_lo, ws_hi, acc_buf);
                m0 += mb;
            }
        }
        for (int m = 0; m < M; ++m) {
            const float* am = acc_buf + static_cast<size_t>(m) * kTileRows;
            float* ym = y + static_cast<size_t>(m) * static_cast<size_t>(ldy) + row0;
            store_tile16_row_avx2(ym, _mm256_loadu_ps(am), _mm256_loadu_ps(am + 8), is_row_f32, rs_lo, rs_hi, add);
        }
    }
}

#endif  // STRATA_AVXVNNIINT8

// =================================================================================================
// AVX-512 VNNI + FMA kernels (Ice Lake / Sapphire Rapids / Zen 4+)
// =================================================================================================

STRATA_IQR_AVX512VNNI_FN inline __m128i hsum4_zmm_epi32(__m512i a0, __m512i a1, __m512i a2, __m512i a3) noexcept {
    const __m512i t01 = _mm512_add_epi32(_mm512_unpacklo_epi32(a0, a1), _mm512_unpackhi_epi32(a0, a1));
    const __m512i t23 = _mm512_add_epi32(_mm512_unpacklo_epi32(a2, a3), _mm512_unpackhi_epi32(a2, a3));
    const __m512i u = _mm512_add_epi32(_mm512_unpacklo_epi64(t01, t23), _mm512_unpackhi_epi64(t01, t23));
    const __m128i q0 = _mm512_castsi512_si128(u);
    const __m128i q1 = _mm512_extracti32x4_epi32(u, 1);
    const __m128i q2 = _mm512_extracti32x4_epi32(u, 2);
    const __m128i q3 = _mm512_extracti32x4_epi32(u, 3);
    return _mm_add_epi32(_mm_add_epi32(q0, q1), _mm_add_epi32(q2, q3));
}

STRATA_IQR_AVX512VNNI_FN int32_t dot128_i8_avx512vnni(const int8_t* w, const int8_t* xb) noexcept {
    const __m512i flip = _mm512_set1_epi32(static_cast<int>(0x80808080u));
    const __m512i ones = _mm512_set1_epi32(0x01010101);
    const __m512i x0 = _mm512_loadu_si512(xb);
    const __m512i x1 = _mm512_loadu_si512(xb + 64);
    __m512i sx = _mm512_dpbusd_epi32(_mm512_setzero_si512(), ones, x0);
    sx = _mm512_dpbusd_epi32(sx, ones, x1);
    __m512i acc = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_xor_si512(_mm512_loadu_si512(w), flip), x0);
    acc = _mm512_dpbusd_epi32(acc, _mm512_xor_si512(_mm512_loadu_si512(w + 64), flip), x1);
    return _mm512_reduce_add_epi32(acc) - (_mm512_reduce_add_epi32(sx) << 7);
}

template<int GRP>
STRATA_IQR_AVX512VNNI_FN void compute_x_bias_avx512vnni(const int8_t* xq, int M, int K, int32_t* x_bias) noexcept {
    constexpr int N_CHUNKS = GRP / 64;
    const int ngrp = K / GRP;
    const __m512i ones = _mm512_set1_epi32(0x01010101);
    for (int m = 0; m < M; ++m) {
        const int8_t* xm = xq + static_cast<size_t>(m) * static_cast<size_t>(K);
        int32_t* bm = x_bias + static_cast<size_t>(m) * static_cast<size_t>(ngrp);
        for (int g = 0; g < ngrp; ++g) {
            const int8_t* xg = xm + static_cast<size_t>(g) * GRP;
            __m512i sx = _mm512_setzero_si512();
            for (int c = 0; c < N_CHUNKS; ++c) sx = _mm512_dpbusd_epi32(sx, ones, _mm512_loadu_si512(xg + static_cast<size_t>(c) * 64));
            bm[g] = _mm512_reduce_add_epi32(sx) << 7;
        }
    }
}

template<int NR, int MB, int GRP>
STRATA_IQR_AVX512VNNI_FN inline void dot_grp_i8_avx512vnni(const int8_t* const (&w_ptrs)[NR],
                                                           const int8_t* const (&x_ptrs)[MB],
                                                           const int32_t (&bias_m)[MB],
                                                           int32_t (&out)[NR][MB]) noexcept {
    constexpr int N_CHUNKS = GRP / 64;
    const __m512i flip = _mm512_set1_epi32(static_cast<int>(0x80808080u));
    __m512i a[NR][MB];
    for (int r = 0; r < NR; ++r) {
        for (int m = 0; m < MB; ++m) a[r][m] = _mm512_setzero_si512();
    }
    for (int c = 0; c < N_CHUNKS; ++c) {
        const int off = c * 64;
        if constexpr (MB == 1) {
            const __m512i xv = _mm512_loadu_si512(x_ptrs[0] + off);
            for (int r = 0; r < NR; ++r) {
                a[r][0] = _mm512_dpbusd_epi32(a[r][0], _mm512_xor_si512(_mm512_loadu_si512(w_ptrs[r] + off), flip), xv);
            }
        } else {
            for (int r = 0; r < NR; ++r) {
                const __m512i wv = _mm512_xor_si512(_mm512_loadu_si512(w_ptrs[r] + off), flip);
                for (int m = 0; m < MB; ++m) a[r][m] = _mm512_dpbusd_epi32(a[r][m], wv, _mm512_loadu_si512(x_ptrs[m] + off));
            }
        }
    }
    if constexpr (MB == 1 && (NR == 4 || NR == 8)) {
        constexpr int r1 = (NR >= 4) ? 1 : 0;
        constexpr int r2 = (NR >= 4) ? 2 : 0;
        constexpr int r3 = (NR >= 4) ? 3 : 0;
        const __m128i vb = _mm_set1_epi32(bias_m[0]);
        for (int r = 0; r < NR; r += 4) {
            alignas(16) int32_t tmp[4];
            _mm_store_si128(reinterpret_cast<__m128i*>(tmp),
                            _mm_sub_epi32(hsum4_zmm_epi32(a[r + 0][0], a[r + r1][0], a[r + r2][0], a[r + r3][0]), vb));
            for (int j = 0; j < 4; ++j) out[r + j][0] = tmp[j];
        }
    } else if constexpr (MB >= 4) {
        constexpr int m1 = (MB >= 4) ? 1 : 0;
        constexpr int m2 = (MB >= 4) ? 2 : 0;
        constexpr int m3 = (MB >= 4) ? 3 : 0;
        const __m128i vb0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bias_m));
        for (int r = 0; r < NR; ++r) {
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out[r]),
                             _mm_sub_epi32(hsum4_zmm_epi32(a[r][0], a[r][m1], a[r][m2], a[r][m3]), vb0));
            for (int m = 4; m < MB; ++m) out[r][m] = _mm512_reduce_add_epi32(a[r][m]) - bias_m[m];
        }
    } else {
        for (int r = 0; r < NR; ++r) {
            for (int m = 0; m < MB; ++m) out[r][m] = _mm512_reduce_add_epi32(a[r][m]) - bias_m[m];
        }
    }
}

template<int NR, int MB, int GRP>
STRATA_IQR_AVX512VNNI_FN void signed_i8_block_avx512vnni(const WeightDev& w, const int8_t* xq, const float* xs,
                                                         const int32_t* x_bias, int m0, int r0, int K, int ngrp,
                                                         float* y, int64_t ldy, bool add) noexcept {
    const auto* w8 = reinterpret_cast<const int8_t*>(w.codes);
    const int8_t* wr[NR];
    for (int j = 0; j < NR; ++j) wr[j] = w8 + static_cast<size_t>(r0 + j) * static_cast<size_t>(K);
    const int8_t* xr[MB];
    const float* xsr[MB];
    const int32_t* xbr[MB];
    for (int m = 0; m < MB; ++m) {
        xr[m] = xq + static_cast<size_t>(m0 + m) * static_cast<size_t>(K);
        xsr[m] = xs + static_cast<size_t>(m0 + m) * static_cast<size_t>(ngrp);
        xbr[m] = x_bias + static_cast<size_t>(m0 + m) * static_cast<size_t>(ngrp);
    }

    float acc[NR][MB] = {};
    if (w.form.scale == ScaleKind::RowF32) {
        const auto* cf = static_cast<const float*>(w.scale2);
        for (int g = 0; g < ngrp; ++g) {
            const int k0 = g * GRP;
            const int8_t* wp[NR];
            const int8_t* xp[MB];
            int32_t bm[MB];
            for (int j = 0; j < NR; ++j) wp[j] = wr[j] + k0;
            for (int m = 0; m < MB; ++m) {
                xp[m] = xr[m] + k0;
                bm[m] = xbr[m][g];
            }
            int32_t d[NR][MB];
            dot_grp_i8_avx512vnni<NR, MB, GRP>(wp, xp, bm, d);
            const float c = cf ? cf[g] : 1.0f;
            for (int m = 0; m < MB; ++m) {
                const float f = c * xsr[m][g];
                for (int j = 0; j < NR; ++j) acc[j][m] = std::fma(static_cast<float>(d[j][m]), f, acc[j][m]);
            }
        }
        const auto* rs = static_cast<const float*>(w.scale) + r0;
        for (int j = 0; j < NR; ++j) {
            const float rsv = rs[j];
            for (int m = 0; m < MB; ++m) acc[j][m] *= rsv;
        }
    } else if constexpr (GRP == 256) {
        const auto* sp = static_cast<const uint8_t*>(w.scale);
        const auto* s2 = static_cast<const uint16_t*>(w.scale2);
        float s2r[NR];
        const uint8_t* spr[NR];
        for (int j = 0; j < NR; ++j) {
            s2r[j] = f32_from_bf16(s2[r0 + j]);
            spr[j] = sp + static_cast<size_t>(r0 + j) * static_cast<size_t>(ngrp);
        }
        for (int g = 0; g < ngrp; ++g) {
            const int k0 = g * 256;
            const int8_t* wp[NR];
            const int8_t* xp[MB];
            int32_t bm[MB];
            for (int j = 0; j < NR; ++j) wp[j] = wr[j] + k0;
            for (int m = 0; m < MB; ++m) {
                xp[m] = xr[m] + k0;
                bm[m] = xbr[m][g];
            }
            int32_t d[NR][MB];
            dot_grp_i8_avx512vnni<NR, MB, 256>(wp, xp, bm, d);
            for (int j = 0; j < NR; ++j) {
                const float ws = static_cast<float>(spr[j][g]) * s2r[j];
                for (int m = 0; m < MB; ++m) acc[j][m] = std::fma(static_cast<float>(d[j][m]), ws * xsr[m][g], acc[j][m]);
            }
        }
    } else if (w.form.scale == ScaleKind::Bf16Group128) {
        const auto* sp16 = static_cast<const uint16_t*>(w.scale);
        const uint16_t* spr[NR];
        for (int j = 0; j < NR; ++j) spr[j] = sp16 + static_cast<size_t>(r0 + j) * static_cast<size_t>(ngrp);
        for (int g = 0; g < ngrp; ++g) {
            const int k0 = g * kBlockK;
            const int8_t* wp[NR];
            const int8_t* xp[MB];
            int32_t bm[MB];
            for (int j = 0; j < NR; ++j) wp[j] = wr[j] + k0;
            for (int m = 0; m < MB; ++m) {
                xp[m] = xr[m] + k0;
                bm[m] = xbr[m][g];
            }
            int32_t d[NR][MB];
            dot_grp_i8_avx512vnni<NR, MB, kBlockK>(wp, xp, bm, d);
            for (int j = 0; j < NR; ++j) {
                const float ws = f32_from_bf16(spr[j][g]);
                for (int m = 0; m < MB; ++m) acc[j][m] = std::fma(static_cast<float>(d[j][m]), ws * xsr[m][g], acc[j][m]);
            }
        }
    }

    for (int m = 0; m < MB; ++m) {
        float* ym = y + static_cast<size_t>(m0 + m) * static_cast<size_t>(ldy) + r0;
        for (int j = 0; j < NR; ++j) ym[j] = add ? (ym[j] + acc[j][m]) : acc[j][m];
    }
}

template<int MB, int GRP>
STRATA_IQR_AVX512VNNI_FN inline void signed_i8_band_mb_avx512vnni(const WeightDev& w, const int8_t* xq, const float* xs,
                                                                  const int32_t* x_bias, int m0, int rb, int re, int K,
                                                                  int ngrp, float* y, int64_t ldy, bool add) noexcept {
    int r = rb;
    for (; r + 4 <= re; r += 4) {
        signed_i8_block_avx512vnni<4, MB, GRP>(w, xq, xs, x_bias, m0, r, K, ngrp, y, ldy, add);
    }
    for (; r < re; ++r) {
        signed_i8_block_avx512vnni<1, MB, GRP>(w, xq, xs, x_bias, m0, r, K, ngrp, y, ldy, add);
    }
}

template<int GRP>
STRATA_IQR_AVX512VNNI_FN void gemm_rows_signed_i8_avx512vnni_grp(const WeightDev& w, const int8_t* xq, const float* xs,
                                                                 int M, int r0, int r1, float* y, int64_t ldy, bool add,
                                                                 int32_t* x_bias) noexcept {
    const int K = w.cols;
    const int ngrp = K / GRP;
    compute_x_bias_avx512vnni<GRP>(xq, M, K, x_bias);
    if (M == 1) {
        int r = r0;
        for (; r + 8 <= r1; r += 8) signed_i8_block_avx512vnni<8, 1, GRP>(w, xq, xs, x_bias, 0, r, K, ngrp, y, ldy, add);
        for (; r + 4 <= r1; r += 4) signed_i8_block_avx512vnni<4, 1, GRP>(w, xq, xs, x_bias, 0, r, K, ngrp, y, ldy, add);
        for (; r < r1; ++r) signed_i8_block_avx512vnni<1, 1, GRP>(w, xq, xs, x_bias, 0, r, K, ngrp, y, ldy, add);
        return;
    }
    constexpr int kRowBand = 32;
    for (int rb = r0; rb < r1; rb += kRowBand) {
        const int re = (rb + kRowBand < r1) ? (rb + kRowBand) : r1;
        for (int m0 = 0; m0 < M;) {
            const int mb = next_mb_vnni(M - m0);
            if (mb == 6) signed_i8_band_mb_avx512vnni<6, GRP>(w, xq, xs, x_bias, m0, rb, re, K, ngrp, y, ldy, add);
            else if (mb == 5) signed_i8_band_mb_avx512vnni<5, GRP>(w, xq, xs, x_bias, m0, rb, re, K, ngrp, y, ldy, add);
            else if (mb == 4) signed_i8_band_mb_avx512vnni<4, GRP>(w, xq, xs, x_bias, m0, rb, re, K, ngrp, y, ldy, add);
            else if (mb == 3) signed_i8_band_mb_avx512vnni<3, GRP>(w, xq, xs, x_bias, m0, rb, re, K, ngrp, y, ldy, add);
            else if (mb == 2) signed_i8_band_mb_avx512vnni<2, GRP>(w, xq, xs, x_bias, m0, rb, re, K, ngrp, y, ldy, add);
            else signed_i8_band_mb_avx512vnni<1, GRP>(w, xq, xs, x_bias, m0, rb, re, K, ngrp, y, ldy, add);
            m0 += mb;
        }
    }
}

STRATA_IQR_AVX512VNNI_FN void gemm_rows_signed_i8_avx512vnni(const WeightDev& w, const int8_t* xq, const float* xs,
                                                             int M, int r0, int r1, float* y, int64_t ldy, bool add,
                                                             int32_t* x_bias) noexcept {
    if (w.form.scale == ScaleKind::U8Group256RowBf16) {
        gemm_rows_signed_i8_avx512vnni_grp<256>(w, xq, xs, M, r0, r1, y, ldy, add, x_bias);
    } else {
        gemm_rows_signed_i8_avx512vnni_grp<kBlockK>(w, xq, xs, M, r0, r1, y, ldy, add, x_bias);
    }
}

template<int B, int L_CONST>
STRATA_IQR_AVX512VNNI_FN inline void decode_chunk16_mad_u8_avx512vnni(const uint32_t (&cw)[4][16], int L_rt,
                                                                      uint32_t st_mask, uint32_t a24, uint32_t mb,
                                                                      uint8_t* wtile_col, int stride) noexcept {
    const __m512i va = _mm512_set1_epi32(static_cast<int>(a24));
    const __m512i vb = _mm512_set1_epi32(static_cast<int>(mb));
    const __m512i vmask = _mm512_set1_epi32(0x3F3F3F3F);
    const __m512i vones = _mm512_set1_epi32(0x01010101);
    const __m512i vtwo = _mm512_set1_epi32(2);
    const __m512i vst_mask = _mm512_set1_epi32(static_cast<int>(L_CONST == 16 ? 0xFFFFu : st_mask));
    const __m512i c0 = _mm512_load_si512(cw[0]);
    const __m512i c1 = _mm512_load_si512(cw[1]);
    const __m512i c2 = (B >= 4) ? _mm512_load_si512(cw[2]) : _mm512_setzero_si512();
    const __m512i c3 = (B >= 6) ? _mm512_load_si512(cw[3]) : _mm512_setzero_si512();
    const int L = (L_CONST > 0) ? L_CONST : L_rt;

    for (int q = 0; q < kTileRows; ++q) {
        const int bo = q * B;
        const int qi = bo >> 5;
        const int sh = bo & 31;
        __m512i w = (qi == 0) ? c0 : ((qi == 1) ? c1 : ((qi == 2) ? c2 : c3));
        __m512i sv = _mm512_srli_epi32(w, sh);
        if (sh + L > 32) {
            const __m512i nxt = (qi == 0) ? c1 : ((qi == 1) ? c2 : c3);
            sv = _mm512_or_si512(sv, _mm512_slli_epi32(nxt, 32 - sh));
        }
        sv = _mm512_and_si512(sv, vst_mask);
        const __m512i hv = _mm512_and_si512(_mm512_add_epi32(_mm512_mullo_epi32(sv, va), vb), vmask);
        const __m512i rv = _mm512_dpbusd_epi32(vtwo, hv, vones);
        _mm_store_si128(reinterpret_cast<__m128i*>(wtile_col + static_cast<size_t>(15 - q) * static_cast<size_t>(stride)), _mm512_cvtepi32_epi8(rv));
    }
}

template<int B>
STRATA_IQR_AVX512VNNI_FN inline void decode_trellis_tile16_b_avx512vnni(const uint32_t* unit, const uint32_t* up_unit,
                                                                        int L, uint32_t st_mask, uint32_t a24,
                                                                        uint32_t mb, const int8_t* lut,
                                                                        uint8_t (&wtile)[kTileRows][kBlockK]) noexcept {
    alignas(64) uint32_t cw[4][16];
    for (int l0 = 0; l0 < kLanesPerUnit; l0 += 4) {
        const int col0 = 4 * l0;
        load_chunk16_cw<B>(unit, up_unit, l0, L, cw);
        if (lut != nullptr) {
            for (int q = 0; q < kTileRows; ++q) {
                const int bo = q * B;
                const int qi = bo >> 5;
                const int sh = bo & 31;
                const int r = kTileRows - 1 - q;
                for (int c = 0; c < 16; ++c) {
                    uint32_t st = cw[qi][c] >> static_cast<unsigned>(sh);
                    if (sh + L > 32) st |= cw[qi + 1][c] << static_cast<unsigned>(32 - sh);
                    wtile[r][col0 + c] = static_cast<uint8_t>(static_cast<uint8_t>(lut[st & st_mask]) ^ 0x80u);
                }
            }
        } else if (L == 16) {
            decode_chunk16_mad_u8_avx512vnni<B, 16>(cw, 16, st_mask, a24, mb, &wtile[0][col0], kBlockK);
        } else {
            decode_chunk16_mad_u8_avx512vnni<B, 0>(cw, L, st_mask, a24, mb, &wtile[0][col0], kBlockK);
        }
    }
}

template<int G, int K>
STRATA_IQR_AVX512VNNI_FN inline void decode_madg_tile16_gk_avx512vnni(const uint8_t* cur_tile, const uint8_t* prev_tile,
                                                                      const Form& form,
                                                                      uint8_t (&wtile)[kTileRows][kBlockK]) noexcept {
    constexpr int S = kTileRows / G;
    constexpr int SPAN = (12 + K - 1) / K;
    constexpr size_t STEP_BYTES = static_cast<size_t>(kBlockK / 8) * static_cast<size_t>(K);
    constexpr int MAX_LOAD_OFF = static_cast<int>(STEP_BYTES) - 16;
    const __m256i vk_mask = _mm256_set1_epi32((1 << K) - 1);
    const __m256i vst_mask = _mm256_set1_epi32(0xFFF);
    const __m512i vmask = _mm512_set1_epi32(0x3F3F3F3F);
    const __m512i vones = _mm512_set1_epi32(0x01010101);
    const __m512i vtwo = _mm512_set1_epi32(2);
    __m512i va[G];
    __m512i vb[G];
    for (int j = 0; j < G; ++j) {
        va[j] = _mm512_set1_epi32(static_cast<int>(form.mad_a_g[j] & 0xFFFFFFu));
        vb[j] = _mm512_set1_epi32(static_cast<int>(form.mad_b_g[j]));
    }
    __m256i shuf_lo_base, shuf_hi_base, shift_lo, shift_hi;
    make_madg_unpack_tables_avx2<K>(shuf_lo_base, shuf_hi_base, shift_lo, shift_hi);

    for (int cg = 0; cg < 8; ++cg) {
        const int col0 = cg * 16;
        const int byte0 = cg * 2 * K;
        const int load_off = (byte0 <= MAX_LOAD_OFF) ? byte0 : MAX_LOAD_OFF;
        const int delta = byte0 - load_off;
        const __m256i vdelta = _mm256_set1_epi8(static_cast<char>(delta));
        const __m256i shuf_lo = (delta == 0) ? shuf_lo_base : _mm256_add_epi8(shuf_lo_base, vdelta);
        const __m256i shuf_hi = (delta == 0) ? shuf_hi_base : _mm256_add_epi8(shuf_hi_base, vdelta);

        __m256i st0 = _mm256_setzero_si256();
        __m256i st1 = _mm256_setzero_si256();
        for (int seed = SPAN - 1; seed >= 1; --seed) {
            __m256i c0, c1;
            unpack16_madg_codes_avx2<K>(prev_tile + static_cast<size_t>(S - seed) * STEP_BYTES + load_off, shuf_lo,
                                        shuf_hi, shift_lo, shift_hi, vk_mask, c0, c1);
            st0 = _mm256_or_si256(_mm256_slli_epi32(st0, K), c0);
            st1 = _mm256_or_si256(_mm256_slli_epi32(st1, K), c1);
        }
        for (int s = 0; s < S; ++s) {
            __m256i c0, c1;
            unpack16_madg_codes_avx2<K>(cur_tile + static_cast<size_t>(s) * STEP_BYTES + load_off, shuf_lo, shuf_hi,
                                        shift_lo, shift_hi, vk_mask, c0, c1);
            st0 = _mm256_and_si256(_mm256_or_si256(_mm256_slli_epi32(st0, K), c0), vst_mask);
            st1 = _mm256_and_si256(_mm256_or_si256(_mm256_slli_epi32(st1, K), c1), vst_mask);
            const __m512i sv = _mm512_inserti64x4(_mm512_castsi256_si512(st0), st1, 1);
            for (int j = 0; j < G; ++j) {
                const __m512i hv = _mm512_and_si512(_mm512_add_epi32(_mm512_mullo_epi32(sv, va[j]), vb[j]), vmask);
                const __m512i rv = _mm512_dpbusd_epi32(vtwo, hv, vones);
                _mm_store_si128(reinterpret_cast<__m128i*>(&wtile[s * G + j][col0]), _mm512_cvtepi32_epi8(rv));
            }
        }
    }
}

STRATA_IQR_AVX512VNNI_FN inline void decode_madg_tile16_avx512vnni(const WeightDev& w, int rt, int kb,
                                                                   uint8_t (&wtile)[kTileRows][kBlockK]) noexcept {
    const int nkb = w.cols / kBlockK;
    const int run_tiles = w.form.run_rows / kTileRows;
    const int rp = (rt % run_tiles == 0) ? (rt + run_tiles - 1) : (rt - 1);
    const size_t tile_stride = madg_tile_bytes(w.form.g, w.form.bits);
    const uint8_t* cur_tile =
        w.codes + (static_cast<size_t>(rt) * static_cast<size_t>(nkb) + static_cast<size_t>(kb)) * tile_stride;
    const uint8_t* prev_tile =
        w.codes + (static_cast<size_t>(rp) * static_cast<size_t>(nkb) + static_cast<size_t>(kb)) * tile_stride;
    if (w.form.g == 2 && w.form.bits == 5) {
        decode_madg_tile16_gk_avx512vnni<2, 5>(cur_tile, prev_tile, w.form, wtile);
    } else if (w.form.g == 2 && w.form.bits == 3) {
        decode_madg_tile16_gk_avx512vnni<2, 3>(cur_tile, prev_tile, w.form, wtile);
    } else if (w.form.g == 4 && w.form.bits == 5) {
        decode_madg_tile16_gk_avx512vnni<4, 5>(cur_tile, prev_tile, w.form, wtile);
    } else {
        decode_madg_tile16_gk_avx512vnni<4, 7>(cur_tile, prev_tile, w.form, wtile);
    }
}

STRATA_IQR_AVX512VNNI_FN inline void decode_trellis_tile16_avx512vnni(const WeightDev& w, int rt, int kb,
                                                                      const int8_t* lut,
                                                                      uint8_t (&wtile)[kTileRows][kBlockK]) noexcept {
    if (w.form.kind == Kind::TrellisMadG) {
        decode_madg_tile16_avx512vnni(w, rt, kb, wtile);
        return;
    }
    const int B = w.form.bits;
    const int udw = unit_dwords(B);
    const int nkb = w.cols / kBlockK;
    const int run_tiles = w.form.run_rows / kTileRows;
    const int rp = (rt % run_tiles == 0) ? (rt + run_tiles - 1) : (rt - 1);
    const auto* w_u32 = reinterpret_cast<const uint32_t*>(w.codes);
    const uint32_t* unit =
        w_u32 + (static_cast<size_t>(rt) * static_cast<size_t>(nkb) + static_cast<size_t>(kb)) * static_cast<size_t>(udw);
    const uint32_t* up_unit =
        w_u32 + (static_cast<size_t>(rp) * static_cast<size_t>(nkb) + static_cast<size_t>(kb)) * static_cast<size_t>(udw);
    const int L = w.form.state_bits;
    const uint32_t st_mask = (1u << static_cast<unsigned>(L)) - 1u;
    const uint32_t a24 = w.form.mad_a & 0xFFFFFFu;
    const uint32_t mb = w.form.mad_b;
    switch (B) {
        case 2: decode_trellis_tile16_b_avx512vnni<2>(unit, up_unit, L, st_mask, a24, mb, lut, wtile); break;
        case 3: decode_trellis_tile16_b_avx512vnni<3>(unit, up_unit, L, st_mask, a24, mb, lut, wtile); break;
        case 4: decode_trellis_tile16_b_avx512vnni<4>(unit, up_unit, L, st_mask, a24, mb, lut, wtile); break;
        case 5: decode_trellis_tile16_b_avx512vnni<5>(unit, up_unit, L, st_mask, a24, mb, lut, wtile); break;
        case 6: decode_trellis_tile16_b_avx512vnni<6>(unit, up_unit, L, st_mask, a24, mb, lut, wtile); break;
        default: decode_trellis_tile16_b_avx512vnni<7>(unit, up_unit, L, st_mask, a24, mb, lut, wtile); break;
    }
}

template<int MB>
STRATA_IQR_AVX512VNNI_FN inline void dot128_tile16_u8_mN_avx512vnni(const uint8_t (&wtile)[kTileRows][kBlockK],
                                                                    const int8_t* const (&x_ptrs)[MB],
                                                                    const int32_t (&bias_m)[MB],
                                                                    int32_t (&dots)[MB][kTileRows]) noexcept {
    if constexpr (MB == 1) {
        const __m512i x0 = _mm512_loadu_si512(x_ptrs[0]);
        const __m512i x1 = _mm512_loadu_si512(x_ptrs[0] + 64);
        const __m128i bias = _mm_set1_epi32(bias_m[0]);
        for (int q = 0; q < kTileRows; q += 8) {
            __m512i a0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_load_si512(wtile[q + 0]), x0);
            __m512i a1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_load_si512(wtile[q + 1]), x0);
            __m512i a2 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_load_si512(wtile[q + 2]), x0);
            __m512i a3 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_load_si512(wtile[q + 3]), x0);
            __m512i a4 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_load_si512(wtile[q + 4]), x0);
            __m512i a5 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_load_si512(wtile[q + 5]), x0);
            __m512i a6 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_load_si512(wtile[q + 6]), x0);
            __m512i a7 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_load_si512(wtile[q + 7]), x0);
            a0 = _mm512_dpbusd_epi32(a0, _mm512_load_si512(wtile[q + 0] + 64), x1);
            a1 = _mm512_dpbusd_epi32(a1, _mm512_load_si512(wtile[q + 1] + 64), x1);
            a2 = _mm512_dpbusd_epi32(a2, _mm512_load_si512(wtile[q + 2] + 64), x1);
            a3 = _mm512_dpbusd_epi32(a3, _mm512_load_si512(wtile[q + 3] + 64), x1);
            a4 = _mm512_dpbusd_epi32(a4, _mm512_load_si512(wtile[q + 4] + 64), x1);
            a5 = _mm512_dpbusd_epi32(a5, _mm512_load_si512(wtile[q + 5] + 64), x1);
            a6 = _mm512_dpbusd_epi32(a6, _mm512_load_si512(wtile[q + 6] + 64), x1);
            a7 = _mm512_dpbusd_epi32(a7, _mm512_load_si512(wtile[q + 7] + 64), x1);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dots[0] + q), _mm_sub_epi32(hsum4_zmm_epi32(a0, a1, a2, a3), bias));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dots[0] + q + 4), _mm_sub_epi32(hsum4_zmm_epi32(a4, a5, a6, a7), bias));
        }
        return;
    }
    for (int q = 0; q < kTileRows; q += 4) {
        __m512i a[4][MB];
        for (int r = 0; r < 4; ++r) {
            const __m512i w0 = _mm512_load_si512(wtile[q + r]);
            for (int m = 0; m < MB; ++m) a[r][m] = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w0, _mm512_loadu_si512(x_ptrs[m]));
        }
        for (int r = 0; r < 4; ++r) {
            const __m512i w1 = _mm512_load_si512(wtile[q + r] + 64);
            for (int m = 0; m < MB; ++m) a[r][m] = _mm512_dpbusd_epi32(a[r][m], w1, _mm512_loadu_si512(x_ptrs[m] + 64));
        }
        for (int m = 0; m < MB; ++m) {
            _mm_storeu_si128(
                reinterpret_cast<__m128i*>(dots[m] + q),
                _mm_sub_epi32(hsum4_zmm_epi32(a[0][m], a[1][m], a[2][m], a[3][m]), _mm_set1_epi32(bias_m[m])));
        }
    }
}

template<int MB>
STRATA_IQR_AVX512VNNI_FN inline void trellis_accum_mb_avx512vnni(const uint8_t (&wtile)[kTileRows][kBlockK],
                                                                 const int8_t* xq, const float* xs,
                                                                 const int32_t* x_bias, int m0, int kb, int K, int nkb,
                                                                 __m256 ws_lo, __m256 ws_hi, float* acc_buf) noexcept {
    const int8_t* xp[MB];
    int32_t bm[MB];
    for (int j = 0; j < MB; ++j) {
        xp[j] = xq + static_cast<size_t>(m0 + j) * static_cast<size_t>(K) + static_cast<size_t>(kb) * kBlockK;
        bm[j] = x_bias[static_cast<size_t>(m0 + j) * static_cast<size_t>(nkb) + static_cast<size_t>(kb)];
    }
    alignas(32) int32_t dots[MB][kTileRows];
    dot128_tile16_u8_mN_avx512vnni<MB>(wtile, xp, bm, dots);
    for (int j = 0; j < MB; ++j) {
        const __m256 vx = _mm256_set1_ps(xs[static_cast<size_t>(m0 + j) * static_cast<size_t>(nkb) + static_cast<size_t>(kb)]);
        float* am = acc_buf + static_cast<size_t>(m0 + j) * kTileRows;
        const __m256 acc_lo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(dots[j]))),
                                              _mm256_mul_ps(ws_lo, vx), _mm256_loadu_ps(am));
        const __m256 acc_hi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(dots[j] + 8))),
                                              _mm256_mul_ps(ws_hi, vx), _mm256_loadu_ps(am + 8));
        _mm256_storeu_ps(am, acc_lo);
        _mm256_storeu_ps(am + 8, acc_hi);
    }
}

STRATA_IQR_AVX512VNNI_FN void gemm_rows_trellis_avx512vnni(const WeightDev& w, const int8_t* xq, const float* xs, int M,
                                                           int r0, int r1, float* y, int64_t ldy, bool add,
                                                           float* acc_buf, int32_t* x_bias) noexcept {
    const int K = w.cols;
    const int nkb = K / kBlockK;
    compute_x_bias_avx512vnni<kBlockK>(xq, M, K, x_bias);
    const int8_t* lut = (w.form.kind == Kind::TrellisLut) ? w.lut : nullptr;
    const auto* cf = (w.form.scale == ScaleKind::RowF32) ? static_cast<const float*>(w.scale2) : nullptr;
    const bool is_row_f32 = (w.form.scale == ScaleKind::RowF32);
    alignas(64) uint8_t wtile[kTileRows][kBlockK];
    const int rt0 = r0 / kTileRows;
    const int rt1 = r1 / kTileRows;

    for (int rt = rt0; rt < rt1; ++rt) {
        const int row0 = rt * kTileRows;
        __m256 rs_lo = _mm256_setzero_ps();
        __m256 rs_hi = _mm256_setzero_ps();
        if (is_row_f32) {
            const auto* rs = static_cast<const float*>(w.scale) + row0;
            rs_lo = _mm256_loadu_ps(rs);
            rs_hi = _mm256_loadu_ps(rs + 8);
        }
        if (M == 1) {
            __m256 acc_lo = _mm256_setzero_ps();
            __m256 acc_hi = _mm256_setzero_ps();
            for (int kb = 0; kb < nkb; ++kb) {
                decode_trellis_tile16_avx512vnni(w, rt, kb, lut, wtile);
                const int8_t* xp1[1] = {xq + static_cast<size_t>(kb) * kBlockK};
                const int32_t bm1[1] = {x_bias[kb]};
                alignas(32) int32_t dots[1][kTileRows];
                dot128_tile16_u8_mN_avx512vnni<1>(wtile, xp1, bm1, dots);
                __m256 ws_lo, ws_hi;
                load_tile16_scales_avx2(w, rt, kb, nkb, cf, ws_lo, ws_hi);
                const __m256 vx = _mm256_set1_ps(xs[kb]);
                acc_lo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(dots[0]))),
                                         _mm256_mul_ps(ws_lo, vx), acc_lo);
                acc_hi = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(dots[0] + 8))),
                    _mm256_mul_ps(ws_hi, vx), acc_hi);
            }
            store_tile16_row_avx2(y + row0, acc_lo, acc_hi, is_row_f32, rs_lo, rs_hi, add);
            continue;
        }
        std::memset(acc_buf, 0, static_cast<size_t>(M) * kTileRows * sizeof(float));
        for (int kb = 0; kb < nkb; ++kb) {
            decode_trellis_tile16_avx512vnni(w, rt, kb, lut, wtile);
            __m256 ws_lo, ws_hi;
            load_tile16_scales_avx2(w, rt, kb, nkb, cf, ws_lo, ws_hi);
            for (int m0 = 0; m0 < M;) {
                const int mb = next_mb_vnni(M - m0);
                if (mb == 6) trellis_accum_mb_avx512vnni<6>(wtile, xq, xs, x_bias, m0, kb, K, nkb, ws_lo, ws_hi, acc_buf);
                else if (mb == 5) trellis_accum_mb_avx512vnni<5>(wtile, xq, xs, x_bias, m0, kb, K, nkb, ws_lo, ws_hi, acc_buf);
                else if (mb == 4) trellis_accum_mb_avx512vnni<4>(wtile, xq, xs, x_bias, m0, kb, K, nkb, ws_lo, ws_hi, acc_buf);
                else if (mb == 3) trellis_accum_mb_avx512vnni<3>(wtile, xq, xs, x_bias, m0, kb, K, nkb, ws_lo, ws_hi, acc_buf);
                else if (mb == 2) trellis_accum_mb_avx512vnni<2>(wtile, xq, xs, x_bias, m0, kb, K, nkb, ws_lo, ws_hi, acc_buf);
                else trellis_accum_mb_avx512vnni<1>(wtile, xq, xs, x_bias, m0, kb, K, nkb, ws_lo, ws_hi, acc_buf);
                m0 += mb;
            }
        }
        for (int m = 0; m < M; ++m) {
            const float* am = acc_buf + static_cast<size_t>(m) * kTileRows;
            float* ym = y + static_cast<size_t>(m) * static_cast<size_t>(ldy) + row0;
            store_tile16_row_avx2(ym, _mm256_loadu_ps(am), _mm256_loadu_ps(am + 8), is_row_f32, rs_lo, rs_hi, add);
        }
    }
}

#endif  // STRATA_IQR_X86_SIMD

inline int32_t dot128_i8(const int8_t* a, const int8_t* b, CpuDotIsa isa) noexcept {
#if STRATA_IQR_X86_SIMD
    switch (isa) {
        case CpuDotIsa::Avx512Vnni: return dot128_i8_avx512vnni(a, b);
#if STRATA_AVXVNNIINT8
        case CpuDotIsa::AvxVnniInt8: return dot128_i8_avxvnniint8(a, b);
#endif
#if STRATA_AVXVNNI
        case CpuDotIsa::AvxVnni: return dot128_i8_avxvnni(a, b);
#endif
        case CpuDotIsa::Avx2: return dot128_i8_exact_avx2(a, b);
        default: break;
    }
#else
    (void) isa;
#endif
    return dot128_i8_scalar(a, b);
}

}  // namespace

void gemm_rows(const WeightDev& w, const int8_t* xq, const float* xs, int M, int r0, int r1, float* y, int64_t ldy,
               bool add) {
    const int N = w.rows;
    const int K = w.cols;
    r0 = std::max(0, r0);
    r1 = std::min(N, r1);
    if (r0 >= r1 || M <= 0) return;
    const bool g256 = (w.form.scale == ScaleKind::U8Group256RowBf16);
    const int grp = g256 ? 256 : kBlockK;
    const int ngrp = K / grp;
    const int nkb = K / kBlockK;
    const CpuDotIsa isa = pick_cpu_dot_isa();

    // Fast path 1: SignedI8 directly without row copy, register-blocked across rows and tokens.
    if (w.form.kind == Kind::SignedI8) {
#if STRATA_IQR_X86_SIMD
        if (isa == CpuDotIsa::Avx512Vnni) {
            thread_local std::vector<int32_t> tl_xbias;
            tl_xbias.resize(static_cast<size_t>(M) * static_cast<size_t>(ngrp));
            gemm_rows_signed_i8_avx512vnni(w, xq, xs, M, r0, r1, y, ldy, add, tl_xbias.data());
            return;
        }
#if STRATA_AVXVNNIINT8
        if (isa == CpuDotIsa::AvxVnniInt8) {
            gemm_rows_signed_i8_avxvnniint8(w, xq, xs, M, r0, r1, y, ldy, add);
            return;
        }
#endif
#if STRATA_AVXVNNI
        if (isa == CpuDotIsa::AvxVnni) {
            thread_local std::vector<int32_t> tl_xbias;
            tl_xbias.resize(static_cast<size_t>(M) * static_cast<size_t>(ngrp));
            gemm_rows_signed_i8_avxvnni(w, xq, xs, M, r0, r1, y, ldy, add, tl_xbias.data());
            return;
        }
#endif
        if (isa == CpuDotIsa::Avx2) {
            gemm_rows_signed_i8_avx2(w, xq, xs, M, r0, r1, y, ldy, add);
            return;
        }
#endif
        const auto* w8 = reinterpret_cast<const int8_t*>(w.codes);
        const auto* cf = (w.form.scale == ScaleKind::RowF32) ? static_cast<const float*>(w.scale2) : nullptr;
        for (int r = r0; r < r1; ++r) {
            const int8_t* wr = w8 + static_cast<size_t>(r) * static_cast<size_t>(K);
            for (int m = 0; m < M; ++m) {
                const int8_t* xr = xq + static_cast<size_t>(m) * static_cast<size_t>(K);
                const float* xsr = xs + static_cast<size_t>(m) * static_cast<size_t>(ngrp);
                float acc = 0.0f;
                if (w.form.scale == ScaleKind::RowF32) {
                    for (int kb = 0; kb < nkb; ++kb) {
                        const size_t koff = static_cast<size_t>(kb) * kBlockK;
                        const int32_t dot = dot128_i8_scalar(wr + koff, xr + koff);
                        acc = std::fma(static_cast<float>(dot), (cf ? cf[kb] : 1.0f) * xsr[kb], acc);
                    }
                    acc *= static_cast<const float*>(w.scale)[r];
                } else if (!g256) {
                    for (int kb = 0; kb < nkb; ++kb) {
                        const size_t koff = static_cast<size_t>(kb) * kBlockK;
                        const int32_t dot = dot128_i8_scalar(wr + koff, xr + koff);
                        acc = std::fma(static_cast<float>(dot), eval_scale_dev(w, r, kb) * xsr[kb], acc);
                    }
                } else {
                    for (int g = 0; g < ngrp; ++g) {
                        const int k0 = g * 256;
                        const int32_t dot = dot128_i8_scalar(wr + k0, xr + k0) +
                                            dot128_i8_scalar(wr + k0 + 128, xr + k0 + 128);
                        acc = std::fma(static_cast<float>(dot), eval_scale_dev(w, r, g * 2) * xsr[g], acc);
                    }
                }
                float& dst = y[static_cast<size_t>(m) * static_cast<size_t>(ldy) + static_cast<size_t>(r)];
                dst = add ? (dst + acc) : acc;
            }
        }
        return;
    }

    // Fast path 2: TrellisMad / TrellisLut / TrellisMadG tile-at-a-time (16 rows per unit fetch, decoded once for all M tokens).
    if ((w.form.kind == Kind::TrellisMad || w.form.kind == Kind::TrellisLut ||
         (w.form.kind == Kind::TrellisMadG &&
          madg_recipe_valid(w.form.g, w.form.bits, w.form.state_bits, w.form.run_rows))) &&
        (r0 % kTileRows) == 0 && (r1 % kTileRows) == 0 && !g256) {
#if STRATA_IQR_X86_SIMD
        thread_local std::vector<float> tl_acc;
        if (M > 1) tl_acc.resize(static_cast<size_t>(M) * kTileRows);
        if (isa == CpuDotIsa::Avx512Vnni) {
            thread_local std::vector<int32_t> tl_xbias;
            tl_xbias.resize(static_cast<size_t>(M) * static_cast<size_t>(nkb));
            gemm_rows_trellis_avx512vnni(w, xq, xs, M, r0, r1, y, ldy, add, M > 1 ? tl_acc.data() : nullptr,
                                         tl_xbias.data());
            return;
        }
#if STRATA_AVXVNNIINT8
        if (isa == CpuDotIsa::AvxVnniInt8) {
            gemm_rows_trellis_avxvnniint8(w, xq, xs, M, r0, r1, y, ldy, add, M > 1 ? tl_acc.data() : nullptr);
            return;
        }
#endif
#if STRATA_AVXVNNI
        if (isa == CpuDotIsa::AvxVnni) {
            thread_local std::vector<int32_t> tl_xbias;
            tl_xbias.resize(static_cast<size_t>(M) * static_cast<size_t>(nkb));
            gemm_rows_trellis_avxvnni(w, xq, xs, M, r0, r1, y, ldy, add, M > 1 ? tl_acc.data() : nullptr,
                                      tl_xbias.data());
            return;
        }
#endif
        if (isa == CpuDotIsa::Avx2) {
            gemm_rows_trellis_avx2(w, xq, xs, M, r0, r1, y, ldy, add, M > 1 ? tl_acc.data() : nullptr);
            return;
        }
#endif
    }

    thread_local std::vector<int8_t> wrow;
    wrow.resize(static_cast<size_t>(K));

    for (int r = r0; r < r1; ++r) {
        dequant_row_i8(w, r, wrow.data());
        for (int m = 0; m < M; ++m) {
            const int8_t* xr = xq + static_cast<size_t>(m) * static_cast<size_t>(K);
            const float* xsr = xs + static_cast<size_t>(m) * static_cast<size_t>(ngrp);
            float acc = 0.0f;
            if (w.form.scale == ScaleKind::RowF32) {
                const auto* cf = static_cast<const float*>(w.scale2);
                for (int kb = 0; kb < nkb; ++kb) {
                    const size_t koff = static_cast<size_t>(kb) * kBlockK;
                    const int32_t dot = dot128_i8(wrow.data() + koff, xr + koff, isa);
                    acc = std::fma(static_cast<float>(dot), (cf ? cf[kb] : 1.0f) * xsr[kb], acc);
                }
                acc *= static_cast<const float*>(w.scale)[r];
            } else {
                for (int g = 0; g < ngrp; ++g) {
                    int32_t dot = 0;
                    const int k0 = g * grp;
                    if (!g256) {
                        dot = dot128_i8(wrow.data() + k0, xr + k0, isa);
                    } else {
                        dot = dot128_i8(wrow.data() + k0, xr + k0, isa) +
                              dot128_i8(wrow.data() + k0 + 128, xr + k0 + 128, isa);
                    }
                    const float ws = eval_scale_dev(w, r, g256 ? g * 2 : g);
                    acc = std::fma(static_cast<float>(dot), ws * xsr[g], acc);
                }
            }
            float& dst = y[static_cast<size_t>(m) * static_cast<size_t>(ldy) + static_cast<size_t>(r)];
            dst = add ? (dst + acc) : acc;
        }
    }
}

void gemm(const WeightDev& w, const int8_t* xq, const float* xs, int M, float* y, int64_t ldy, bool add) {
    gemm_rows(w, xq, xs, M, 0, w.rows, y, ldy, add);
}

void dot_group128_s32(const WeightDev& w, const int8_t* xq, int M, int32_t* out_s32) {
    if (M <= 0 || w.rows <= 0 || w.cols <= 0 || (w.cols % kBlockK) != 0 || !xq || !out_s32) return;
    const int nkb = w.cols / kBlockK;
    std::vector<int8_t> wrow(static_cast<size_t>(w.cols));
    for (int r = 0; r < w.rows; ++r) {
        dequant_row_i8(w, r, wrow.data());
        for (int m = 0; m < M; ++m) {
            const int8_t* xr = xq + static_cast<size_t>(m) * static_cast<size_t>(w.cols);
            int32_t* dst = out_s32 + (static_cast<size_t>(m) * static_cast<size_t>(w.rows) + static_cast<size_t>(r)) *
                                         static_cast<size_t>(nkb);
            for (int kb = 0; kb < nkb; ++kb) {
                int32_t acc = 0;
                const int k0 = kb * kBlockK;
                for (int i = 0; i < kBlockK; ++i) {
                    const size_t k = static_cast<size_t>(k0) + static_cast<size_t>(i);
                    acc += static_cast<int32_t>(wrow[k]) * static_cast<int32_t>(xr[k]);
                }
                dst[kb] = acc;
            }
        }
    }
}

void gemm_bf16(const WeightDev& w, const int8_t* xq, const float* xs, int M, uint16_t* y, int64_t ldy) {
    thread_local std::vector<float> tl_tmp;
    tl_tmp.resize(static_cast<size_t>(M) * static_cast<size_t>(w.rows));
    gemm(w, xq, xs, M, tl_tmp.data(), w.rows, false);
    for (int m = 0; m < M; ++m) {
        for (int r = 0; r < w.rows; ++r) {
            y[static_cast<size_t>(m) * static_cast<size_t>(ldy) + static_cast<size_t>(r)] =
                bf16_from_f32(tl_tmp[static_cast<size_t>(m) * static_cast<size_t>(w.rows) + static_cast<size_t>(r)]);
        }
    }
}

void gemm_pair_ex(const WeightDev& w0, const WeightDev& w1, const int8_t* xq, const float* xs, int M,
                  void* y0, int64_t ldy0, int out_kind0, void* y1, int64_t ldy1, int out_kind1) {
    auto run_one = [&](const WeightDev& w, void* y, int64_t ldy, int out_kind) {
        const int64_t ld = ldy > 0 ? ldy : w.rows;
        if (out_kind == 0) {
            gemm(w, xq, xs, M, static_cast<float*>(y), ld, false);
        } else if (out_kind == 1) {
            gemm_bf16(w, xq, xs, M, static_cast<uint16_t*>(y), ld);
        } else {
            std::vector<float> tmp(static_cast<size_t>(M) * static_cast<size_t>(w.rows));
            gemm(w, xq, xs, M, tmp.data(), w.rows, false);
            auto* y16 = static_cast<uint16_t*>(y);
            for (int m = 0; m < M; ++m) {
                for (int r = 0; r < w.rows; ++r) {
                    const float v = tmp[static_cast<size_t>(m) * static_cast<size_t>(w.rows) + static_cast<size_t>(r)];
                    const float cl = std::isnan(v) ? v : std::min(std::max(v, -65504.0f), 65504.0f);
                    y16[static_cast<size_t>(m) * static_cast<size_t>(ld) + static_cast<size_t>(r)] = f16_from_f32(cl);
                }
            }
        }
    };
    run_one(w0, y0, ldy0, out_kind0);
    run_one(w1, y1, ldy1, out_kind1);
}

void gemm_canonical(const Form& f, int rows, int cols, const CanonicalPlanes& planes, const int8_t* xq, const float* xs,
                    int M, float* y, int64_t ldy) {
    const int nkb = cols / kBlockK;
    const bool g256 = (f.scale == ScaleKind::U8Group256RowBf16);
    const int grp = g256 ? 256 : kBlockK;
    const int ngrp = cols / grp;
    const int B = f.bits;
    const int64_t code_row_bytes =
        (f.kind == Kind::SignedI8) ? static_cast<int64_t>(cols) : (static_cast<int64_t>(cols) * B + 7) / 8;
    const int64_t zrb = (f.kind == Kind::Zero) ? (static_cast<int64_t>(nkb) * planes.zero_bits + 7) / 8 : 0;

    std::vector<int8_t> wrow(static_cast<size_t>(cols));
    for (int r = 0; r < rows; ++r) {
        if (f.kind == Kind::SignedI8) {
            std::memcpy(wrow.data(), planes.codes + static_cast<size_t>(r) * static_cast<size_t>(cols),
                        static_cast<size_t>(cols));
        } else if (f.kind == Kind::TrellisMadG) {
            const int g = f.g;
            const int U = f.run_rows / g;
            const int run_idx = r / f.run_rows;
            const int r_in_run = r - run_idx * f.run_rows;
            const int t_step = r_in_run / g;
            const int lane_j = r_in_run % g;
            const int span = trellis_span(f.state_bits, B);
            const uint32_t st_mask = (1u << static_cast<unsigned>(f.state_bits)) - 1u;
            const uint32_t a_j = f.mad_a_g[lane_j];
            const uint32_t b_j = f.mad_b_g[lane_j];
            for (int k = 0; k < cols; ++k) {
                uint32_t st = 0;
                for (int m = 0; m < span; ++m) {
                    const int prev_step = run_idx * U + ((t_step - m + U) % U);
                    const uint32_t c =
                        get_bits(planes.codes + static_cast<size_t>(prev_step) * static_cast<size_t>(code_row_bytes),
                                 static_cast<int64_t>(k) * B, B);
                    st |= c << static_cast<unsigned>(m * B);
                }
                st &= st_mask;
                wrow[static_cast<size_t>(k)] = mad_value(st, a_j, b_j);
            }
        } else if (is_trellis(f.kind)) {
            const int run0 = (r / f.run_rows) * f.run_rows;
            const int r_in_run = r - run0;
            const int span = trellis_span(f.state_bits, B);
            const uint32_t st_mask = (1u << f.state_bits) - 1u;
            for (int k = 0; k < cols; ++k) {
                uint32_t st = 0;
                for (int s = 0; s < span; ++s) {
                    const int rp = run0 + ((r_in_run - s + f.run_rows) % f.run_rows);
                    const uint32_t c =
                        get_bits(planes.codes + static_cast<size_t>(rp) * static_cast<size_t>(code_row_bytes),
                                 static_cast<int64_t>(k) * B, B);
                    st |= c << (s * B);
                }
                st &= st_mask;
                wrow[static_cast<size_t>(k)] =
                    (f.kind == Kind::TrellisMad) ? mad_value(st, f.mad_a, f.mad_b) : planes.table[st];
            }
        } else {
            const uint8_t* crow = planes.codes + static_cast<size_t>(r) * static_cast<size_t>(code_row_bytes);
            const uint8_t* zrow =
                (f.kind == Kind::Zero) ? (planes.zero + static_cast<size_t>(r) * static_cast<size_t>(zrb)) : nullptr;
            for (int k = 0; k < cols; ++k) {
                const uint32_t c = get_bits(crow, static_cast<int64_t>(k) * B, B);
                if (f.kind == Kind::ScalarTable) {
                    wrow[static_cast<size_t>(k)] = planes.table[c];
                } else {
                    const int z = static_cast<int>(
                        get_bits(zrow, static_cast<int64_t>(k / kBlockK) * planes.zero_bits, planes.zero_bits));
                    wrow[static_cast<size_t>(k)] = static_cast<int8_t>(static_cast<int>(c) - z);
                }
            }
        }

        for (int m = 0; m < M; ++m) {
            const int8_t* xr = xq + static_cast<size_t>(m) * static_cast<size_t>(cols);
            const float* xsr = xs + static_cast<size_t>(m) * static_cast<size_t>(ngrp);
            float acc = 0.0f;
            if (f.scale == ScaleKind::RowF32) {
                float rs = 0.0f;
                std::memcpy(&rs, planes.scale + static_cast<size_t>(r) * sizeof(float), sizeof(rs));
                for (int kb = 0; kb < nkb; ++kb) {
                    int32_t dot = 0;
                    const int k0 = kb * kBlockK;
                    for (int i = 0; i < kBlockK; ++i) {
                        dot += static_cast<int32_t>(wrow[static_cast<size_t>(k0) + static_cast<size_t>(i)]) *
                               static_cast<int32_t>(xr[k0 + i]);
                    }
                    const float cf = (planes.col_factor && static_cast<size_t>(kb) < planes.col_factor_count)
                                         ? planes.col_factor[kb]
                                         : 1.0f;
                    acc = std::fma(static_cast<float>(dot), cf * xsr[kb], acc);
                }
                acc *= rs;
            } else {
                for (int g = 0; g < ngrp; ++g) {
                    int32_t dot = 0;
                    const int k0 = g * grp;
                    for (int i = 0; i < grp; ++i) {
                        dot += static_cast<int32_t>(wrow[static_cast<size_t>(k0) + static_cast<size_t>(i)]) *
                               static_cast<int32_t>(xr[k0 + i]);
                    }
                    float ws = 1.0f;
                    if (f.scale == ScaleKind::Bf16Group128) {
                        uint16_t h = 0;
                        std::memcpy(&h,
                                    planes.scale +
                                        (static_cast<size_t>(r) * static_cast<size_t>(nkb) + static_cast<size_t>(g)) *
                                            sizeof(uint16_t),
                                    sizeof(h));
                        ws = f32_from_bf16(h);
                    } else if (f.scale == ScaleKind::E4m3Group128TensorF32 ||
                               f.scale == ScaleKind::E4m3Group128RowF32) {
                        const uint8_t e =
                            planes.scale[static_cast<size_t>(r) * static_cast<size_t>(nkb) + static_cast<size_t>(g)];
                        const float s2 = load_scale2_f32(planes.scale2, planes.scale2_is_bf16,
                                                         f.scale == ScaleKind::E4m3Group128RowF32 ? r : 0);
                        ws = f32_from_bf16(bf16_from_f32(s2 * f32_from_fp8_e4m3(e)));
                    } else if (f.scale == ScaleKind::U8Group256RowBf16) {
                        const uint8_t s1 =
                            planes.scale[static_cast<size_t>(r) * static_cast<size_t>(ngrp) + static_cast<size_t>(g)];
                        const float s2 = load_scale2_f32(planes.scale2, true, r);
                        ws = static_cast<float>(s1) * s2;
                    }
                    acc = std::fma(static_cast<float>(dot), ws * xsr[g], acc);
                }
            }
            y[static_cast<size_t>(m) * static_cast<size_t>(ldy) + static_cast<size_t>(r)] = acc;
        }
    }
}

void logits_vocab(const VheadDev& head, const float* x, int64_t ldx, int M, float* logits, int64_t ld_logits) {
    logits_vocab_impl(
        head, [&](int m, int k) { return x[static_cast<size_t>(m) * static_cast<size_t>(ldx) + static_cast<size_t>(k)]; },
        M, logits, ld_logits);
}

void logits_vocab_bf16(const VheadDev& head, const uint16_t* x, int64_t ldx, int M, float* logits, int64_t ld_logits) {
    logits_vocab_impl(
        head,
        [&](int m, int k) {
            return f32_from_bf16(x[static_cast<size_t>(m) * static_cast<size_t>(ldx) + static_cast<size_t>(k)]);
        },
        M, logits, ld_logits);
}

void logits_i8(const WeightDev& head_i8, const float* x, int64_t ldx, int M, float* logits, int64_t ld_logits) {
    const int N = head_i8.rows;
    const int K = head_i8.cols;
    const bool g256 = (head_i8.form.scale == ScaleKind::U8Group256RowBf16);
    const int grp = g256 ? 256 : kBlockK;
    const int ngrp = K / grp;
    const auto* w8 = reinterpret_cast<const int8_t*>(head_i8.codes);
    for (int m = 0; m < M; ++m) {
        const float* xr = x + static_cast<size_t>(m) * static_cast<size_t>(ldx);
        float* yr = logits + static_cast<size_t>(m) * static_cast<size_t>(ld_logits);
        for (int r = 0; r < N; ++r) {
            const int8_t* wr = w8 + static_cast<size_t>(r) * static_cast<size_t>(K);
            float acc = 0.0f;
            for (int g = 0; g < ngrp; ++g) {
                float sub = 0.0f;
                const int k0 = g * grp;
                for (int i = 0; i < grp; ++i) sub = std::fma(xr[k0 + i], static_cast<float>(wr[k0 + i]), sub);
                acc = std::fma(sub, eval_scale_dev(head_i8, r, g256 ? g * 2 : g), acc);
            }
            yr[r] = acc;
        }
    }
}

void embed_lookup(const WeightDev& embed_canonical, const int32_t* token_ids, int M, float* out, int64_t ld_out) {
    embed_lookup_impl(embed_canonical, token_ids, M, [&](int m, int k, float v) {
        out[static_cast<size_t>(m) * static_cast<size_t>(ld_out) + static_cast<size_t>(k)] = v;
    });
}

void embed_lookup_bf16(const WeightDev& embed_canonical, const int32_t* token_ids, int M, uint16_t* out,
                       int64_t ld_out) {
    embed_lookup_impl(embed_canonical, token_ids, M, [&](int m, int k, float v) {
        out[static_cast<size_t>(m) * static_cast<size_t>(ld_out) + static_cast<size_t>(k)] = bf16_from_f32(v);
    });
}

}  // namespace cpu
}  // namespace strata::kernels::iqr

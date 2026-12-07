// SPDX-FileCopyrightText: 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND Apache-2.0
// src/kernels/cpu/iqr_cpu.cpp - IQR-V4 encoding classifier, load-time repacker/unrepacker, and CPU reference/fallback
// kernels (written after radiance's libr4d/r4d_iqr_layout.cpp and libref/ref_{quant,gemm}.cpp).

#include "strata/kernels/iqr.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#if !defined(STRATA_AVXVNNI)
#define STRATA_AVXVNNI 0
#endif
#if !defined(STRATA_AVXVNNIINT8)
#define STRATA_AVXVNNIINT8 0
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

}  // namespace

size_t logits_vocab_scratch_bytes(int M, int K) noexcept {
    if (M <= 0 || K <= 0) return 0;
    const size_t x_bytes = align256(static_cast<size_t>(M) * static_cast<size_t>(K));
    const size_t s_bytes = align256(static_cast<size_t>(M) * static_cast<size_t>(K / kBlockK) * sizeof(float));
    return 2u * x_bytes + s_bytes;
}

bool classify_encoding(const rad::RadEncoding& enc, Form& out_form, std::string* err) noexcept {
    out_form = Form{};
    const int64_t fwht = rad::rad_enc_fwht(enc);
    if (fwht != 0 && fwht != kBlockK) {
        set_err(err, "iqr: only unrotated or fwht128 transforms are supported");
        return false;
    }
    out_form.rotated = (fwht == kBlockK);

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
    if (!classify_encoding(enc, out_form, err)) return false;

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
        if (!p || p->bytes < 2 * sizeof(uint32_t)) {
            set_err(err, "iqr: trellis.madg plane too short");
            return false;
        }
        out_planes.mad = reinterpret_cast<const uint32_t*>(mg);
        uint32_t ab[2] = {};
        std::memcpy(ab, mg, sizeof(ab));
        out_form.mad_a = ab[0];
        out_form.mad_b = ab[1];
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
        std::memcpy(dst_codes, src.codes, nbytes);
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
        for (int r = 0; r < rows; ++r) {
            for (int kb = 0; kb < nkb; ++kb) {
                dst_scale[tile_major_index(r, kb, nkb)] =
                    src.scale[static_cast<size_t>(r) * static_cast<size_t>(nkb) + static_cast<size_t>(kb)];
            }
        }
        if (dst_scale2) {
            auto* s2 = reinterpret_cast<float*>(dst_scale2);
            const int n2 = (f.scale == ScaleKind::E4m3Group128RowF32) ? rows : 1;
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

void fwht128_inplace(float* x) noexcept {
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

void had_quant_act_i8(const float* x, int64_t ldx, int M, int K, int8_t* q, float* s, ActScaleMode mode) {
    const int ngrp = (mode == ActScaleMode::PerRow) ? 1 : (mode == ActScaleMode::Group256 ? K / 256 : K / kBlockK);
    for (int m = 0; m < M; ++m) {
        const float* xr = x + static_cast<size_t>(m) * static_cast<size_t>(ldx);
        had_quant_row_impl([&](int i) { return xr[i]; }, K, q + static_cast<size_t>(m) * static_cast<size_t>(K),
                           s + static_cast<size_t>(m) * static_cast<size_t>(ngrp), mode);
    }
}

void had_quant_act_i8_bf16(const uint16_t* x, int64_t ldx, int M, int K, int8_t* q, float* s, ActScaleMode mode) {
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
#if defined(__x86_64__) || defined(_M_X64)
    if (strata::kernels::cpu::cpu_avx512vnni_ok()) return CpuDotIsa::Avx512Vnni;
#if STRATA_AVXVNNIINT8
    if (strata::kernels::cpu::cpu_avxvnniint8_ok()) return CpuDotIsa::AvxVnniInt8;
#endif
#if STRATA_AVXVNNI
    if (strata::kernels::cpu::cpu_avxvnni_ok()) return CpuDotIsa::AvxVnni;
#endif
    if (strata::kernels::cpu::cpu_avx2_ok()) return CpuDotIsa::Avx2;
#endif
    return CpuDotIsa::Scalar;
}

int32_t dot128_i8_scalar(const int8_t* a, const int8_t* b) noexcept {
    int32_t dot = 0;
    for (int i = 0; i < kBlockK; ++i) dot += static_cast<int32_t>(a[i]) * static_cast<int32_t>(b[i]);
    return dot;
}

#if defined(__x86_64__) || defined(_M_X64)

__attribute__((target("avx2")))
inline int32_t hsum_ymm_epi32(__m256i v) noexcept {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
}

__attribute__((target("avx2")))
inline __m128i hsum4_ymm_epi32(__m256i a0, __m256i a1, __m256i a2, __m256i a3) noexcept {
    const __m256i t01 = _mm256_add_epi32(_mm256_unpacklo_epi32(a0, a1), _mm256_unpackhi_epi32(a0, a1));
    const __m256i t23 = _mm256_add_epi32(_mm256_unpacklo_epi32(a2, a3), _mm256_unpackhi_epi32(a2, a3));
    const __m256i u = _mm256_add_epi32(_mm256_unpacklo_epi64(t01, t23), _mm256_unpackhi_epi64(t01, t23));
    return _mm_add_epi32(_mm256_castsi256_si128(u), _mm256_extracti128_si256(u, 1));
}

__attribute__((target("avx2")))
int32_t dot128_i8_avx2(const int8_t* a, const int8_t* b) noexcept {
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

__attribute__((target("avx2")))
void dot128_i8_x4_avx2(const int8_t* w0, const int8_t* w1, const int8_t* w2, const int8_t* w3, const int8_t* xb,
                       int32_t* out4) noexcept {
    __m256i a0 = _mm256_setzero_si256();
    __m256i a1 = _mm256_setzero_si256();
    __m256i a2 = _mm256_setzero_si256();
    __m256i a3 = _mm256_setzero_si256();
    const int8_t* ws[4] = {w0, w1, w2, w3};
    for (int half = 0; half < kBlockK; half += 64) {
        const __m256i x0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xb + half)));
        const __m256i x1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xb + half + 16)));
        const __m256i x2 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xb + half + 32)));
        const __m256i x3 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xb + half + 48)));
        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ws[0] + half))), x0));
        a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ws[1] + half))), x0));
        a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ws[2] + half))), x0));
        a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ws[3] + half))), x0));
        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ws[0] + half + 16))), x1));
        a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ws[1] + half + 16))), x1));
        a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ws[2] + half + 16))), x1));
        a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ws[3] + half + 16))), x1));
        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ws[0] + half + 32))), x2));
        a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ws[1] + half + 32))), x2));
        a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ws[2] + half + 32))), x2));
        a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ws[3] + half + 32))), x2));
        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ws[0] + half + 48))), x3));
        a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ws[1] + half + 48))), x3));
        a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ws[2] + half + 48))), x3));
        a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ws[3] + half + 48))), x3));
    }
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out4), hsum4_ymm_epi32(a0, a1, a2, a3));
}

__attribute__((target("avx2")))
void dot128_tile16_avx2(const int8_t (&wtile)[kTileRows][kBlockK], const int8_t* xb, int32_t (&dots)[kTileRows]) noexcept {
    for (int q = 0; q < kTileRows; q += 4) {
        dot128_i8_x4_avx2(wtile[q], wtile[q + 1], wtile[q + 2], wtile[q + 3], xb, dots + q);
    }
}

__attribute__((target("avx2")))
inline __m128i pack16_epi32_to_i8_avx2(__m256i r0, __m256i r1) noexcept {
    __m256i p16 = _mm256_packs_epi32(r0, r1);
    p16 = _mm256_permute4x64_epi64(p16, 0xD8);
    const __m256i p8 = _mm256_packs_epi16(p16, p16);
    return _mm_unpacklo_epi64(_mm256_castsi256_si128(p8), _mm256_extracti128_si256(p8, 1));
}

__attribute__((target("avx2")))
inline __m128i pack16_epi32_to_u8_avx2(__m256i r0, __m256i r1) noexcept {
    __m256i p16 = _mm256_packus_epi32(r0, r1);
    p16 = _mm256_permute4x64_epi64(p16, 0xD8);
    const __m256i p8 = _mm256_packus_epi16(p16, p16);
    return _mm_unpacklo_epi64(_mm256_castsi256_si128(p8), _mm256_extracti128_si256(p8, 1));
}

template<int B>
__attribute__((target("avx2")))
void decode_chunk16_mad_avx2(const uint32_t (&cw)[4][16], int L, uint32_t st_mask, uint32_t a24, uint32_t mb,
                             int8_t* wtile_col, int stride) noexcept {
    const __m256i va = _mm256_set1_epi32(static_cast<int>(a24));
    const __m256i vb = _mm256_set1_epi32(static_cast<int>(mb));
    const __m256i vmask = _mm256_set1_epi32(0x3F3F3F3F);
    const __m256i vones = _mm256_set1_epi32(0x01010101);
    const __m256i voff = _mm256_set1_epi32(126);
    const __m256i vst_mask = _mm256_set1_epi32(static_cast<int>(st_mask));
    const __m256i c0a = _mm256_load_si256(reinterpret_cast<const __m256i*>(cw[0]));
    const __m256i c0b = _mm256_load_si256(reinterpret_cast<const __m256i*>(cw[0] + 8));
    const __m256i c1a = _mm256_load_si256(reinterpret_cast<const __m256i*>(cw[1]));
    const __m256i c1b = _mm256_load_si256(reinterpret_cast<const __m256i*>(cw[1] + 8));
    const __m256i c2a = (B >= 4) ? _mm256_load_si256(reinterpret_cast<const __m256i*>(cw[2])) : _mm256_setzero_si256();
    const __m256i c2b = (B >= 4) ? _mm256_load_si256(reinterpret_cast<const __m256i*>(cw[2] + 8)) : _mm256_setzero_si256();
    const __m256i c3a = (B >= 6) ? _mm256_load_si256(reinterpret_cast<const __m256i*>(cw[3])) : _mm256_setzero_si256();
    const __m256i c3b = (B >= 6) ? _mm256_load_si256(reinterpret_cast<const __m256i*>(cw[3] + 8)) : _mm256_setzero_si256();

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
        const __m256i r0 = _mm256_sub_epi32(_mm256_srli_epi32(_mm256_mullo_epi32(h0, vones), 24), voff);
        const __m256i r1 = _mm256_sub_epi32(_mm256_srli_epi32(_mm256_mullo_epi32(h1, vones), 24), voff);
        _mm_store_si128(reinterpret_cast<__m128i*>(wtile_col + (15 - q) * stride), pack16_epi32_to_i8_avx2(r0, r1));
    }
}

#if STRATA_AVXVNNI
__attribute__((target("avx2,avxvnni")))
int32_t dot128_i8_avxvnni(const int8_t* w, const int8_t* xb) noexcept {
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
    __m256i acc = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(),
                                          _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w)), flip),
                                          x0);
    acc = _mm256_dpbusd_avx_epi32(acc, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 32)), flip), x1);
    acc = _mm256_dpbusd_avx_epi32(acc, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 64)), flip), x2);
    acc = _mm256_dpbusd_avx_epi32(acc, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 96)), flip), x3);
    return hsum_ymm_epi32(acc) - (hsum_ymm_epi32(sx) << 7);
}

__attribute__((target("avx2,avxvnni")))
void dot128_i8_x4_avxvnni(const int8_t* w0, const int8_t* w1, const int8_t* w2, const int8_t* w3, const int8_t* xb,
                          int32_t* out4) noexcept {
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
    const __m128i bias = _mm_set1_epi32(hsum_ymm_epi32(sx) << 7);

    __m256i a0 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0)), flip), x0);
    __m256i a1 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1)), flip), x0);
    __m256i a2 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w2)), flip), x0);
    __m256i a3 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w3)), flip), x0);
    a0 = _mm256_dpbusd_avx_epi32(a0, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + 32)), flip), x1);
    a1 = _mm256_dpbusd_avx_epi32(a1, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + 32)), flip), x1);
    a2 = _mm256_dpbusd_avx_epi32(a2, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w2 + 32)), flip), x1);
    a3 = _mm256_dpbusd_avx_epi32(a3, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w3 + 32)), flip), x1);
    a0 = _mm256_dpbusd_avx_epi32(a0, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + 64)), flip), x2);
    a1 = _mm256_dpbusd_avx_epi32(a1, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + 64)), flip), x2);
    a2 = _mm256_dpbusd_avx_epi32(a2, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w2 + 64)), flip), x2);
    a3 = _mm256_dpbusd_avx_epi32(a3, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w3 + 64)), flip), x2);
    a0 = _mm256_dpbusd_avx_epi32(a0, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + 96)), flip), x3);
    a1 = _mm256_dpbusd_avx_epi32(a1, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + 96)), flip), x3);
    a2 = _mm256_dpbusd_avx_epi32(a2, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w2 + 96)), flip), x3);
    a3 = _mm256_dpbusd_avx_epi32(a3, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w3 + 96)), flip), x3);
    const __m128i s = hsum4_ymm_epi32(a0, a1, a2, a3);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out4), _mm_sub_epi32(s, bias));
}

__attribute__((target("avx2,avxvnni")))
void dot128_tile16_u8_avxvnni(const uint8_t (&wtile)[kTileRows][kBlockK], const int8_t* xb,
                              int32_t (&dots)[kTileRows]) noexcept {
    const __m256i ones = _mm256_set1_epi32(0x01010101);
    const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb));
    const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb + 32));
    const __m256i x2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb + 64));
    const __m256i x3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb + 96));
    __m256i sx = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), ones, x0);
    sx = _mm256_dpbusd_avx_epi32(sx, ones, x1);
    sx = _mm256_dpbusd_avx_epi32(sx, ones, x2);
    sx = _mm256_dpbusd_avx_epi32(sx, ones, x3);
    const __m128i bias = _mm_set1_epi32(hsum_ymm_epi32(sx) << 7);

    // Process 8 rows at a time (8 independent accumulator chains) to hide the 5-cycle vpdpbusd latency across
    // 2 issue ports without exceeding the 16 YMM registers (4 x + 8 acc + 1 bias + 3 scratch).
    for (int q = 0; q < kTileRows; q += 8) {
        const uint8_t* p0 = wtile[q + 0];
        const uint8_t* p1 = wtile[q + 1];
        const uint8_t* p2 = wtile[q + 2];
        const uint8_t* p3 = wtile[q + 3];
        const uint8_t* p4 = wtile[q + 4];
        const uint8_t* p5 = wtile[q + 5];
        const uint8_t* p6 = wtile[q + 6];
        const uint8_t* p7 = wtile[q + 7];
        __m256i a0 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), _mm256_load_si256(reinterpret_cast<const __m256i*>(p0)), x0);
        __m256i a1 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), _mm256_load_si256(reinterpret_cast<const __m256i*>(p1)), x0);
        __m256i a2 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), _mm256_load_si256(reinterpret_cast<const __m256i*>(p2)), x0);
        __m256i a3 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), _mm256_load_si256(reinterpret_cast<const __m256i*>(p3)), x0);
        __m256i a4 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), _mm256_load_si256(reinterpret_cast<const __m256i*>(p4)), x0);
        __m256i a5 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), _mm256_load_si256(reinterpret_cast<const __m256i*>(p5)), x0);
        __m256i a6 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), _mm256_load_si256(reinterpret_cast<const __m256i*>(p6)), x0);
        __m256i a7 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), _mm256_load_si256(reinterpret_cast<const __m256i*>(p7)), x0);

        a0 = _mm256_dpbusd_avx_epi32(a0, _mm256_load_si256(reinterpret_cast<const __m256i*>(p0 + 32)), x1);
        a1 = _mm256_dpbusd_avx_epi32(a1, _mm256_load_si256(reinterpret_cast<const __m256i*>(p1 + 32)), x1);
        a2 = _mm256_dpbusd_avx_epi32(a2, _mm256_load_si256(reinterpret_cast<const __m256i*>(p2 + 32)), x1);
        a3 = _mm256_dpbusd_avx_epi32(a3, _mm256_load_si256(reinterpret_cast<const __m256i*>(p3 + 32)), x1);
        a4 = _mm256_dpbusd_avx_epi32(a4, _mm256_load_si256(reinterpret_cast<const __m256i*>(p4 + 32)), x1);
        a5 = _mm256_dpbusd_avx_epi32(a5, _mm256_load_si256(reinterpret_cast<const __m256i*>(p5 + 32)), x1);
        a6 = _mm256_dpbusd_avx_epi32(a6, _mm256_load_si256(reinterpret_cast<const __m256i*>(p6 + 32)), x1);
        a7 = _mm256_dpbusd_avx_epi32(a7, _mm256_load_si256(reinterpret_cast<const __m256i*>(p7 + 32)), x1);

        a0 = _mm256_dpbusd_avx_epi32(a0, _mm256_load_si256(reinterpret_cast<const __m256i*>(p0 + 64)), x2);
        a1 = _mm256_dpbusd_avx_epi32(a1, _mm256_load_si256(reinterpret_cast<const __m256i*>(p1 + 64)), x2);
        a2 = _mm256_dpbusd_avx_epi32(a2, _mm256_load_si256(reinterpret_cast<const __m256i*>(p2 + 64)), x2);
        a3 = _mm256_dpbusd_avx_epi32(a3, _mm256_load_si256(reinterpret_cast<const __m256i*>(p3 + 64)), x2);
        a4 = _mm256_dpbusd_avx_epi32(a4, _mm256_load_si256(reinterpret_cast<const __m256i*>(p4 + 64)), x2);
        a5 = _mm256_dpbusd_avx_epi32(a5, _mm256_load_si256(reinterpret_cast<const __m256i*>(p5 + 64)), x2);
        a6 = _mm256_dpbusd_avx_epi32(a6, _mm256_load_si256(reinterpret_cast<const __m256i*>(p6 + 64)), x2);
        a7 = _mm256_dpbusd_avx_epi32(a7, _mm256_load_si256(reinterpret_cast<const __m256i*>(p7 + 64)), x2);

        a0 = _mm256_dpbusd_avx_epi32(a0, _mm256_load_si256(reinterpret_cast<const __m256i*>(p0 + 96)), x3);
        a1 = _mm256_dpbusd_avx_epi32(a1, _mm256_load_si256(reinterpret_cast<const __m256i*>(p1 + 96)), x3);
        a2 = _mm256_dpbusd_avx_epi32(a2, _mm256_load_si256(reinterpret_cast<const __m256i*>(p2 + 96)), x3);
        a3 = _mm256_dpbusd_avx_epi32(a3, _mm256_load_si256(reinterpret_cast<const __m256i*>(p3 + 96)), x3);
        a4 = _mm256_dpbusd_avx_epi32(a4, _mm256_load_si256(reinterpret_cast<const __m256i*>(p4 + 96)), x3);
        a5 = _mm256_dpbusd_avx_epi32(a5, _mm256_load_si256(reinterpret_cast<const __m256i*>(p5 + 96)), x3);
        a6 = _mm256_dpbusd_avx_epi32(a6, _mm256_load_si256(reinterpret_cast<const __m256i*>(p6 + 96)), x3);
        a7 = _mm256_dpbusd_avx_epi32(a7, _mm256_load_si256(reinterpret_cast<const __m256i*>(p7 + 96)), x3);

        _mm_storeu_si128(reinterpret_cast<__m128i*>(dots + q), _mm_sub_epi32(hsum4_ymm_epi32(a0, a1, a2, a3), bias));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dots + q + 4), _mm_sub_epi32(hsum4_ymm_epi32(a4, a5, a6, a7), bias));
    }
}

template<int B>
__attribute__((target("avx2,avxvnni")))
void decode_chunk16_mad_u8_avxvnni(const uint32_t (&cw)[4][16], int L, uint32_t st_mask, uint32_t a24, uint32_t mb,
                                   uint8_t* wtile_col, int stride) noexcept {
    const __m256i va = _mm256_set1_epi32(static_cast<int>(a24));
    const __m256i vb = _mm256_set1_epi32(static_cast<int>(mb));
    const __m256i vmask = _mm256_set1_epi32(0x3F3F3F3F);
    const __m256i vones = _mm256_set1_epi32(0x01010101);
    const __m256i vtwo = _mm256_set1_epi32(2);  // -126 + 128 = +2
    const __m256i vst_mask = _mm256_set1_epi32(static_cast<int>(st_mask));
    const __m256i c0a = _mm256_load_si256(reinterpret_cast<const __m256i*>(cw[0]));
    const __m256i c0b = _mm256_load_si256(reinterpret_cast<const __m256i*>(cw[0] + 8));
    const __m256i c1a = _mm256_load_si256(reinterpret_cast<const __m256i*>(cw[1]));
    const __m256i c1b = _mm256_load_si256(reinterpret_cast<const __m256i*>(cw[1] + 8));
    const __m256i c2a = (B >= 4) ? _mm256_load_si256(reinterpret_cast<const __m256i*>(cw[2])) : _mm256_setzero_si256();
    const __m256i c2b = (B >= 4) ? _mm256_load_si256(reinterpret_cast<const __m256i*>(cw[2] + 8)) : _mm256_setzero_si256();
    const __m256i c3a = (B >= 6) ? _mm256_load_si256(reinterpret_cast<const __m256i*>(cw[3])) : _mm256_setzero_si256();
    const __m256i c3b = (B >= 6) ? _mm256_load_si256(reinterpret_cast<const __m256i*>(cw[3] + 8)) : _mm256_setzero_si256();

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
        _mm_store_si128(reinterpret_cast<__m128i*>(wtile_col + (15 - q) * stride), pack16_epi32_to_u8_avx2(r0, r1));
    }
}
#endif

#if STRATA_AVXVNNIINT8
__attribute__((target("avx2,avxvnniint8")))
int32_t dot128_i8_avxvnniint8(const int8_t* w, const int8_t* xb) noexcept {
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

__attribute__((target("avx2,avxvnniint8")))
void dot128_i8_x4_avxvnniint8(const int8_t* w0, const int8_t* w1, const int8_t* w2, const int8_t* w3,
                              const int8_t* xb, int32_t* out4) noexcept {
    const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb));
    const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb + 32));
    const __m256i x2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb + 64));
    const __m256i x3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb + 96));
    __m256i a0 = _mm256_dpbssd_epi32(_mm256_setzero_si256(), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0)), x0);
    __m256i a1 = _mm256_dpbssd_epi32(_mm256_setzero_si256(), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1)), x0);
    __m256i a2 = _mm256_dpbssd_epi32(_mm256_setzero_si256(), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w2)), x0);
    __m256i a3 = _mm256_dpbssd_epi32(_mm256_setzero_si256(), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w3)), x0);
    a0 = _mm256_dpbssd_epi32(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + 32)), x1);
    a1 = _mm256_dpbssd_epi32(a1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + 32)), x1);
    a2 = _mm256_dpbssd_epi32(a2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w2 + 32)), x1);
    a3 = _mm256_dpbssd_epi32(a3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w3 + 32)), x1);
    a0 = _mm256_dpbssd_epi32(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + 64)), x2);
    a1 = _mm256_dpbssd_epi32(a1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + 64)), x2);
    a2 = _mm256_dpbssd_epi32(a2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w2 + 64)), x2);
    a3 = _mm256_dpbssd_epi32(a3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w3 + 64)), x2);
    a0 = _mm256_dpbssd_epi32(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + 96)), x3);
    a1 = _mm256_dpbssd_epi32(a1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + 96)), x3);
    a2 = _mm256_dpbssd_epi32(a2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w2 + 96)), x3);
    a3 = _mm256_dpbssd_epi32(a3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w3 + 96)), x3);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out4), hsum4_ymm_epi32(a0, a1, a2, a3));
}

__attribute__((target("avx2,avxvnniint8")))
void dot128_tile16_s8_avxvnniint8(const int8_t (&wtile)[kTileRows][kBlockK], const int8_t* xb,
                                  int32_t (&dots)[kTileRows]) noexcept {
    const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb));
    const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb + 32));
    const __m256i x2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb + 64));
    const __m256i x3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb + 96));
    // Process 8 rows at a time (8 independent accumulators) to hide the 5-cycle vpdpbssd latency across 2 ports.
    for (int q = 0; q < kTileRows; q += 8) {
        const int8_t* p0 = wtile[q + 0];
        const int8_t* p1 = wtile[q + 1];
        const int8_t* p2 = wtile[q + 2];
        const int8_t* p3 = wtile[q + 3];
        const int8_t* p4 = wtile[q + 4];
        const int8_t* p5 = wtile[q + 5];
        const int8_t* p6 = wtile[q + 6];
        const int8_t* p7 = wtile[q + 7];
        __m256i a0 = _mm256_dpbssd_epi32(_mm256_setzero_si256(), _mm256_load_si256(reinterpret_cast<const __m256i*>(p0)), x0);
        __m256i a1 = _mm256_dpbssd_epi32(_mm256_setzero_si256(), _mm256_load_si256(reinterpret_cast<const __m256i*>(p1)), x0);
        __m256i a2 = _mm256_dpbssd_epi32(_mm256_setzero_si256(), _mm256_load_si256(reinterpret_cast<const __m256i*>(p2)), x0);
        __m256i a3 = _mm256_dpbssd_epi32(_mm256_setzero_si256(), _mm256_load_si256(reinterpret_cast<const __m256i*>(p3)), x0);
        __m256i a4 = _mm256_dpbssd_epi32(_mm256_setzero_si256(), _mm256_load_si256(reinterpret_cast<const __m256i*>(p4)), x0);
        __m256i a5 = _mm256_dpbssd_epi32(_mm256_setzero_si256(), _mm256_load_si256(reinterpret_cast<const __m256i*>(p5)), x0);
        __m256i a6 = _mm256_dpbssd_epi32(_mm256_setzero_si256(), _mm256_load_si256(reinterpret_cast<const __m256i*>(p6)), x0);
        __m256i a7 = _mm256_dpbssd_epi32(_mm256_setzero_si256(), _mm256_load_si256(reinterpret_cast<const __m256i*>(p7)), x0);

        a0 = _mm256_dpbssd_epi32(a0, _mm256_load_si256(reinterpret_cast<const __m256i*>(p0 + 32)), x1);
        a1 = _mm256_dpbssd_epi32(a1, _mm256_load_si256(reinterpret_cast<const __m256i*>(p1 + 32)), x1);
        a2 = _mm256_dpbssd_epi32(a2, _mm256_load_si256(reinterpret_cast<const __m256i*>(p2 + 32)), x1);
        a3 = _mm256_dpbssd_epi32(a3, _mm256_load_si256(reinterpret_cast<const __m256i*>(p3 + 32)), x1);
        a4 = _mm256_dpbssd_epi32(a4, _mm256_load_si256(reinterpret_cast<const __m256i*>(p4 + 32)), x1);
        a5 = _mm256_dpbssd_epi32(a5, _mm256_load_si256(reinterpret_cast<const __m256i*>(p5 + 32)), x1);
        a6 = _mm256_dpbssd_epi32(a6, _mm256_load_si256(reinterpret_cast<const __m256i*>(p6 + 32)), x1);
        a7 = _mm256_dpbssd_epi32(a7, _mm256_load_si256(reinterpret_cast<const __m256i*>(p7 + 32)), x1);

        a0 = _mm256_dpbssd_epi32(a0, _mm256_load_si256(reinterpret_cast<const __m256i*>(p0 + 64)), x2);
        a1 = _mm256_dpbssd_epi32(a1, _mm256_load_si256(reinterpret_cast<const __m256i*>(p1 + 64)), x2);
        a2 = _mm256_dpbssd_epi32(a2, _mm256_load_si256(reinterpret_cast<const __m256i*>(p2 + 64)), x2);
        a3 = _mm256_dpbssd_epi32(a3, _mm256_load_si256(reinterpret_cast<const __m256i*>(p3 + 64)), x2);
        a4 = _mm256_dpbssd_epi32(a4, _mm256_load_si256(reinterpret_cast<const __m256i*>(p4 + 64)), x2);
        a5 = _mm256_dpbssd_epi32(a5, _mm256_load_si256(reinterpret_cast<const __m256i*>(p5 + 64)), x2);
        a6 = _mm256_dpbssd_epi32(a6, _mm256_load_si256(reinterpret_cast<const __m256i*>(p6 + 64)), x2);
        a7 = _mm256_dpbssd_epi32(a7, _mm256_load_si256(reinterpret_cast<const __m256i*>(p7 + 64)), x2);

        a0 = _mm256_dpbssd_epi32(a0, _mm256_load_si256(reinterpret_cast<const __m256i*>(p0 + 96)), x3);
        a1 = _mm256_dpbssd_epi32(a1, _mm256_load_si256(reinterpret_cast<const __m256i*>(p1 + 96)), x3);
        a2 = _mm256_dpbssd_epi32(a2, _mm256_load_si256(reinterpret_cast<const __m256i*>(p2 + 96)), x3);
        a3 = _mm256_dpbssd_epi32(a3, _mm256_load_si256(reinterpret_cast<const __m256i*>(p3 + 96)), x3);
        a4 = _mm256_dpbssd_epi32(a4, _mm256_load_si256(reinterpret_cast<const __m256i*>(p4 + 96)), x3);
        a5 = _mm256_dpbssd_epi32(a5, _mm256_load_si256(reinterpret_cast<const __m256i*>(p5 + 96)), x3);
        a6 = _mm256_dpbssd_epi32(a6, _mm256_load_si256(reinterpret_cast<const __m256i*>(p6 + 96)), x3);
        a7 = _mm256_dpbssd_epi32(a7, _mm256_load_si256(reinterpret_cast<const __m256i*>(p7 + 96)), x3);

        _mm_storeu_si128(reinterpret_cast<__m128i*>(dots + q), hsum4_ymm_epi32(a0, a1, a2, a3));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dots + q + 4), hsum4_ymm_epi32(a4, a5, a6, a7));
    }
}

template<int B>
__attribute__((target("avx2,avxvnniint8")))
void decode_chunk16_mad_s8_avxvnniint8(const uint32_t (&cw)[4][16], int L, uint32_t st_mask, uint32_t a24, uint32_t mb,
                                       int8_t* wtile_col, int stride) noexcept {
    const __m256i va = _mm256_set1_epi32(static_cast<int>(a24));
    const __m256i vb = _mm256_set1_epi32(static_cast<int>(mb));
    const __m256i vmask = _mm256_set1_epi32(0x3F3F3F3F);
    const __m256i vones = _mm256_set1_epi32(0x01010101);
    const __m256i vneg = _mm256_set1_epi32(-126);
    const __m256i vst_mask = _mm256_set1_epi32(static_cast<int>(st_mask));
    const __m256i c0a = _mm256_load_si256(reinterpret_cast<const __m256i*>(cw[0]));
    const __m256i c0b = _mm256_load_si256(reinterpret_cast<const __m256i*>(cw[0] + 8));
    const __m256i c1a = _mm256_load_si256(reinterpret_cast<const __m256i*>(cw[1]));
    const __m256i c1b = _mm256_load_si256(reinterpret_cast<const __m256i*>(cw[1] + 8));
    const __m256i c2a = (B >= 4) ? _mm256_load_si256(reinterpret_cast<const __m256i*>(cw[2])) : _mm256_setzero_si256();
    const __m256i c2b = (B >= 4) ? _mm256_load_si256(reinterpret_cast<const __m256i*>(cw[2] + 8)) : _mm256_setzero_si256();
    const __m256i c3a = (B >= 6) ? _mm256_load_si256(reinterpret_cast<const __m256i*>(cw[3])) : _mm256_setzero_si256();
    const __m256i c3b = (B >= 6) ? _mm256_load_si256(reinterpret_cast<const __m256i*>(cw[3] + 8)) : _mm256_setzero_si256();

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
        _mm_store_si128(reinterpret_cast<__m128i*>(wtile_col + (15 - q) * stride), pack16_epi32_to_i8_avx2(r0, r1));
    }
}
#endif

__attribute__((target("avx512f,avx512vnni")))
inline __m128i hsum4_zmm_epi32(__m512i a0, __m512i a1, __m512i a2, __m512i a3) noexcept {
    const __m512i t01 = _mm512_add_epi32(_mm512_unpacklo_epi32(a0, a1), _mm512_unpackhi_epi32(a0, a1));
    const __m512i t23 = _mm512_add_epi32(_mm512_unpacklo_epi32(a2, a3), _mm512_unpackhi_epi32(a2, a3));
    const __m512i u = _mm512_add_epi32(_mm512_unpacklo_epi64(t01, t23), _mm512_unpackhi_epi64(t01, t23));
    const __m128i q0 = _mm512_castsi512_si128(u);
    const __m128i q1 = _mm512_extracti32x4_epi32(u, 1);
    const __m128i q2 = _mm512_extracti32x4_epi32(u, 2);
    const __m128i q3 = _mm512_extracti32x4_epi32(u, 3);
    return _mm_add_epi32(_mm_add_epi32(q0, q1), _mm_add_epi32(q2, q3));
}

__attribute__((target("avx512f,avx512vnni")))
int32_t dot128_i8_avx512vnni(const int8_t* w, const int8_t* xb) noexcept {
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

__attribute__((target("avx512f,avx512vnni")))
void dot128_i8_x4_avx512vnni(const int8_t* w0, const int8_t* w1, const int8_t* w2, const int8_t* w3, const int8_t* xb,
                             int32_t* out4) noexcept {
    const __m512i flip = _mm512_set1_epi32(static_cast<int>(0x80808080u));
    const __m512i ones = _mm512_set1_epi32(0x01010101);
    const __m512i x0 = _mm512_loadu_si512(xb);
    const __m512i x1 = _mm512_loadu_si512(xb + 64);
    __m512i sx = _mm512_dpbusd_epi32(_mm512_setzero_si512(), ones, x0);
    sx = _mm512_dpbusd_epi32(sx, ones, x1);
    const __m128i bias = _mm_set1_epi32(_mm512_reduce_add_epi32(sx) << 7);

    __m512i a0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_xor_si512(_mm512_loadu_si512(w0), flip), x0);
    __m512i a1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_xor_si512(_mm512_loadu_si512(w1), flip), x0);
    __m512i a2 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_xor_si512(_mm512_loadu_si512(w2), flip), x0);
    __m512i a3 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_xor_si512(_mm512_loadu_si512(w3), flip), x0);
    a0 = _mm512_dpbusd_epi32(a0, _mm512_xor_si512(_mm512_loadu_si512(w0 + 64), flip), x1);
    a1 = _mm512_dpbusd_epi32(a1, _mm512_xor_si512(_mm512_loadu_si512(w1 + 64), flip), x1);
    a2 = _mm512_dpbusd_epi32(a2, _mm512_xor_si512(_mm512_loadu_si512(w2 + 64), flip), x1);
    a3 = _mm512_dpbusd_epi32(a3, _mm512_xor_si512(_mm512_loadu_si512(w3 + 64), flip), x1);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out4), _mm_sub_epi32(hsum4_zmm_epi32(a0, a1, a2, a3), bias));
}

__attribute__((target("avx512f,avx512vnni")))
void dot128_tile16_u8_avx512vnni(const uint8_t (&wtile)[kTileRows][kBlockK], const int8_t* xb,
                                 int32_t (&dots)[kTileRows]) noexcept {
    const __m512i ones = _mm512_set1_epi32(0x01010101);
    const __m512i x0 = _mm512_loadu_si512(xb);
    const __m512i x1 = _mm512_loadu_si512(xb + 64);
    __m512i sx = _mm512_dpbusd_epi32(_mm512_setzero_si512(), ones, x0);
    sx = _mm512_dpbusd_epi32(sx, ones, x1);
    const __m128i bias = _mm_set1_epi32(_mm512_reduce_add_epi32(sx) << 7);

    // Process 8 rows at a time (8 ZMM accumulators out of 32) to overlap vpdpbusd latency with 4-way reductions.
    for (int q = 0; q < kTileRows; q += 8) {
        const uint8_t* p0 = wtile[q + 0];
        const uint8_t* p1 = wtile[q + 1];
        const uint8_t* p2 = wtile[q + 2];
        const uint8_t* p3 = wtile[q + 3];
        const uint8_t* p4 = wtile[q + 4];
        const uint8_t* p5 = wtile[q + 5];
        const uint8_t* p6 = wtile[q + 6];
        const uint8_t* p7 = wtile[q + 7];
        __m512i a0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_load_si512(p0), x0);
        __m512i a1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_load_si512(p1), x0);
        __m512i a2 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_load_si512(p2), x0);
        __m512i a3 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_load_si512(p3), x0);
        __m512i a4 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_load_si512(p4), x0);
        __m512i a5 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_load_si512(p5), x0);
        __m512i a6 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_load_si512(p6), x0);
        __m512i a7 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_load_si512(p7), x0);

        a0 = _mm512_dpbusd_epi32(a0, _mm512_load_si512(p0 + 64), x1);
        a1 = _mm512_dpbusd_epi32(a1, _mm512_load_si512(p1 + 64), x1);
        a2 = _mm512_dpbusd_epi32(a2, _mm512_load_si512(p2 + 64), x1);
        a3 = _mm512_dpbusd_epi32(a3, _mm512_load_si512(p3 + 64), x1);
        a4 = _mm512_dpbusd_epi32(a4, _mm512_load_si512(p4 + 64), x1);
        a5 = _mm512_dpbusd_epi32(a5, _mm512_load_si512(p5 + 64), x1);
        a6 = _mm512_dpbusd_epi32(a6, _mm512_load_si512(p6 + 64), x1);
        a7 = _mm512_dpbusd_epi32(a7, _mm512_load_si512(p7 + 64), x1);

        _mm_storeu_si128(reinterpret_cast<__m128i*>(dots + q), _mm_sub_epi32(hsum4_zmm_epi32(a0, a1, a2, a3), bias));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dots + q + 4), _mm_sub_epi32(hsum4_zmm_epi32(a4, a5, a6, a7), bias));
    }
}

template<int B>
__attribute__((target("avx512f,avx512vnni")))
void decode_chunk16_mad_u8_avx512vnni(const uint32_t (&cw)[4][16], int L, uint32_t st_mask, uint32_t a24, uint32_t mb,
                                      uint8_t* wtile_col, int stride) noexcept {
    const __m512i va = _mm512_set1_epi32(static_cast<int>(a24));
    const __m512i vb = _mm512_set1_epi32(static_cast<int>(mb));
    const __m512i vmask = _mm512_set1_epi32(0x3F3F3F3F);
    const __m512i vones = _mm512_set1_epi32(0x01010101);
    const __m512i vtwo = _mm512_set1_epi32(2);  // -126 + 128 = +2
    const __m512i vst_mask = _mm512_set1_epi32(static_cast<int>(st_mask));
    const __m512i c0 = _mm512_load_si512(cw[0]);
    const __m512i c1 = _mm512_load_si512(cw[1]);
    const __m512i c2 = (B >= 4) ? _mm512_load_si512(cw[2]) : _mm512_setzero_si512();
    const __m512i c3 = (B >= 6) ? _mm512_load_si512(cw[3]) : _mm512_setzero_si512();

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
        _mm_store_si128(reinterpret_cast<__m128i*>(wtile_col + (15 - q) * stride), _mm512_cvtepi32_epi8(rv));
    }
}
#endif

inline int32_t dot128_i8(const int8_t* a, const int8_t* b, CpuDotIsa isa) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    switch (isa) {
        case CpuDotIsa::Avx512Vnni: return dot128_i8_avx512vnni(a, b);
#if STRATA_AVXVNNIINT8
        case CpuDotIsa::AvxVnniInt8: return dot128_i8_avxvnniint8(a, b);
#endif
#if STRATA_AVXVNNI
        case CpuDotIsa::AvxVnni: return dot128_i8_avxvnni(a, b);
#endif
        case CpuDotIsa::Avx2: return dot128_i8_avx2(a, b);
        default: break;
    }
#else
    (void) isa;
#endif
    return dot128_i8_scalar(a, b);
}

inline void dot128_i8_x4(const int8_t* w0, const int8_t* w1, const int8_t* w2, const int8_t* w3, const int8_t* xb,
                         int32_t* out4, CpuDotIsa isa) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    switch (isa) {
        case CpuDotIsa::Avx512Vnni: dot128_i8_x4_avx512vnni(w0, w1, w2, w3, xb, out4); return;
#if STRATA_AVXVNNIINT8
        case CpuDotIsa::AvxVnniInt8: dot128_i8_x4_avxvnniint8(w0, w1, w2, w3, xb, out4); return;
#endif
#if STRATA_AVXVNNI
        case CpuDotIsa::AvxVnni: dot128_i8_x4_avxvnni(w0, w1, w2, w3, xb, out4); return;
#endif
        case CpuDotIsa::Avx2: dot128_i8_x4_avx2(w0, w1, w2, w3, xb, out4); return;
        default: break;
    }
#else
    (void) isa;
#endif
    out4[0] = dot128_i8_scalar(w0, xb);
    out4[1] = dot128_i8_scalar(w1, xb);
    out4[2] = dot128_i8_scalar(w2, xb);
    out4[3] = dot128_i8_scalar(w3, xb);
}

inline bool isa_uses_u8_tile(CpuDotIsa isa) noexcept {
    return isa == CpuDotIsa::Avx512Vnni || isa == CpuDotIsa::AvxVnni;
}

template<int B>
inline void load_chunk16_cw(const uint32_t* unit, const uint32_t* up_unit, int l0, int L,
                            uint32_t (&cw)[4][16]) noexcept {
    if constexpr (B == 2) {
        const int base = l0 * 4;
        std::memcpy(cw[0], unit + base, 16 * sizeof(uint32_t));
        std::memcpy(cw[1], up_unit + base, 16 * sizeof(uint32_t));
    } else if constexpr (B == 3) {
        for (int l = 0; l < 4; ++l) {
            const int lane = l0 + l;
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
            const int lane = l0 + l;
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
            const int lane = l0 + l;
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
            const int lane = l0 + l;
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

template<int B>
void decode_trellis_tile16_b(const uint32_t* unit, const uint32_t* up_unit, int L, uint32_t st_mask, uint32_t a24,
                             uint32_t mb, const int8_t* lut, CpuDotIsa isa,
                             int8_t (&wtile)[kTileRows][kBlockK]) noexcept {
    const bool u8_bias = isa_uses_u8_tile(isa);
    auto* wtile_u8 = reinterpret_cast<uint8_t(*)[kBlockK]>(wtile);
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
                if (u8_bias) {
                    for (int c = 0; c < 16; ++c) {
                        uint32_t st = cw[qi][c] >> static_cast<unsigned>(sh);
                        if (sh + L > 32) st |= cw[qi + 1][c] << static_cast<unsigned>(32 - sh);
                        wtile_u8[r][col0 + c] = static_cast<uint8_t>(static_cast<uint8_t>(lut[st & st_mask]) ^ 0x80u);
                    }
                } else {
                    for (int c = 0; c < 16; ++c) {
                        uint32_t st = cw[qi][c] >> static_cast<unsigned>(sh);
                        if (sh + L > 32) st |= cw[qi + 1][c] << static_cast<unsigned>(32 - sh);
                        wtile[r][col0 + c] = lut[st & st_mask];
                    }
                }
            }
            continue;
        }
#if defined(__x86_64__) || defined(_M_X64)
        if (isa == CpuDotIsa::Avx512Vnni) {
            decode_chunk16_mad_u8_avx512vnni<B>(cw, L, st_mask, a24, mb, &wtile_u8[0][col0], kBlockK);
            continue;
        }
#if STRATA_AVXVNNIINT8
        if (isa == CpuDotIsa::AvxVnniInt8) {
            decode_chunk16_mad_s8_avxvnniint8<B>(cw, L, st_mask, a24, mb, &wtile[0][col0], kBlockK);
            continue;
        }
#endif
#if STRATA_AVXVNNI
        if (isa == CpuDotIsa::AvxVnni) {
            decode_chunk16_mad_u8_avxvnni<B>(cw, L, st_mask, a24, mb, &wtile_u8[0][col0], kBlockK);
            continue;
        }
#endif
        if (isa == CpuDotIsa::Avx2) {
            decode_chunk16_mad_avx2<B>(cw, L, st_mask, a24, mb, &wtile[0][col0], kBlockK);
            continue;
        }
#endif
        for (int q = 0; q < kTileRows; ++q) {
            const int bo = q * B;
            const int qi = bo >> 5;
            const int sh = bo & 31;
            const int r = kTileRows - 1 - q;
            for (int c = 0; c < 16; ++c) {
                uint32_t st = cw[qi][c] >> static_cast<unsigned>(sh);
                if (sh + L > 32) st |= cw[qi + 1][c] << static_cast<unsigned>(32 - sh);
                wtile[r][col0 + c] = mad_value(st & st_mask, a24, mb);
            }
        }
    }
}

void decode_trellis_tile16(const WeightDev& w, int rt, int kb, const int8_t* lut, CpuDotIsa isa,
                           int8_t (&wtile)[kTileRows][kBlockK]) noexcept {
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
        case 2: decode_trellis_tile16_b<2>(unit, up_unit, L, st_mask, a24, mb, lut, isa, wtile); break;
        case 3: decode_trellis_tile16_b<3>(unit, up_unit, L, st_mask, a24, mb, lut, isa, wtile); break;
        case 4: decode_trellis_tile16_b<4>(unit, up_unit, L, st_mask, a24, mb, lut, isa, wtile); break;
        case 5: decode_trellis_tile16_b<5>(unit, up_unit, L, st_mask, a24, mb, lut, isa, wtile); break;
        case 6: decode_trellis_tile16_b<6>(unit, up_unit, L, st_mask, a24, mb, lut, isa, wtile); break;
        default: decode_trellis_tile16_b<7>(unit, up_unit, L, st_mask, a24, mb, lut, isa, wtile); break;
    }
}

inline void dot128_tile16(const int8_t (&wtile)[kTileRows][kBlockK], const int8_t* xb, CpuDotIsa isa,
                          int32_t (&dots)[kTileRows]) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    switch (isa) {
        case CpuDotIsa::Avx512Vnni:
            dot128_tile16_u8_avx512vnni(reinterpret_cast<const uint8_t(&)[kTileRows][kBlockK]>(wtile), xb, dots);
            return;
#if STRATA_AVXVNNIINT8
        case CpuDotIsa::AvxVnniInt8:
            dot128_tile16_s8_avxvnniint8(wtile, xb, dots);
            return;
#endif
#if STRATA_AVXVNNI
        case CpuDotIsa::AvxVnni:
            dot128_tile16_u8_avxvnni(reinterpret_cast<const uint8_t(&)[kTileRows][kBlockK]>(wtile), xb, dots);
            return;
#endif
        case CpuDotIsa::Avx2:
            dot128_tile16_avx2(wtile, xb, dots);
            return;
        default: break;
    }
#else
    (void) isa;
#endif
    for (int q = 0; q < kTileRows; ++q) dots[q] = dot128_i8_scalar(wtile[q], xb);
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

    // Fast path 1: SignedI8 directly without row copy, 4 rows at a time sharing xb loads & VNNI bias.
    if (w.form.kind == Kind::SignedI8) {
        const auto* w8 = reinterpret_cast<const int8_t*>(w.codes);
        const auto* cf = (w.form.scale == ScaleKind::RowF32) ? static_cast<const float*>(w.scale2) : nullptr;
        int r = r0;
        for (; r + 4 <= r1; r += 4) {
            const int8_t* wr0 = w8 + static_cast<size_t>(r) * static_cast<size_t>(K);
            const int8_t* wr1 = wr0 + K;
            const int8_t* wr2 = wr1 + K;
            const int8_t* wr3 = wr2 + K;
            for (int m = 0; m < M; ++m) {
                const int8_t* xr = xq + static_cast<size_t>(m) * static_cast<size_t>(K);
                const float* xsr = xs + static_cast<size_t>(m) * static_cast<size_t>(ngrp);
                float acc[4] = {};
                if (w.form.scale == ScaleKind::RowF32) {
                    for (int kb = 0; kb < nkb; ++kb) {
                        int32_t d[4];
                        dot128_i8_x4(wr0 + kb * kBlockK, wr1 + kb * kBlockK, wr2 + kb * kBlockK, wr3 + kb * kBlockK,
                                     xr + kb * kBlockK, d, isa);
                        const float f = (cf ? cf[kb] : 1.0f) * xsr[kb];
                        for (int j = 0; j < 4; ++j) acc[j] = std::fma(static_cast<float>(d[j]), f, acc[j]);
                    }
                    const auto* rs = static_cast<const float*>(w.scale) + r;
                    for (int j = 0; j < 4; ++j) acc[j] *= rs[j];
                } else if (!g256) {
                    for (int kb = 0; kb < nkb; ++kb) {
                        int32_t d[4];
                        dot128_i8_x4(wr0 + kb * kBlockK, wr1 + kb * kBlockK, wr2 + kb * kBlockK, wr3 + kb * kBlockK,
                                     xr + kb * kBlockK, d, isa);
                        const float xsv = xsr[kb];
                        for (int j = 0; j < 4; ++j) {
                            acc[j] = std::fma(static_cast<float>(d[j]), eval_scale_dev(w, r + j, kb) * xsv, acc[j]);
                        }
                    }
                } else {
                    for (int g = 0; g < ngrp; ++g) {
                        const int k0 = g * 256;
                        int32_t d0[4], d1[4];
                        dot128_i8_x4(wr0 + k0, wr1 + k0, wr2 + k0, wr3 + k0, xr + k0, d0, isa);
                        dot128_i8_x4(wr0 + k0 + 128, wr1 + k0 + 128, wr2 + k0 + 128, wr3 + k0 + 128, xr + k0 + 128, d1, isa);
                        const float xsv = xsr[g];
                        for (int j = 0; j < 4; ++j) {
                            acc[j] = std::fma(static_cast<float>(d0[j] + d1[j]),
                                              eval_scale_dev(w, r + j, g * 2) * xsv, acc[j]);
                        }
                    }
                }
                float* ym = y + static_cast<size_t>(m) * static_cast<size_t>(ldy) + r;
                for (int j = 0; j < 4; ++j) ym[j] = add ? (ym[j] + acc[j]) : acc[j];
            }
        }
        for (; r < r1; ++r) {
            const int8_t* wr = w8 + static_cast<size_t>(r) * static_cast<size_t>(K);
            for (int m = 0; m < M; ++m) {
                const int8_t* xr = xq + static_cast<size_t>(m) * static_cast<size_t>(K);
                const float* xsr = xs + static_cast<size_t>(m) * static_cast<size_t>(ngrp);
                float acc = 0.0f;
                if (w.form.scale == ScaleKind::RowF32) {
                    for (int kb = 0; kb < nkb; ++kb) {
                        const int32_t dot = dot128_i8(wr + kb * kBlockK, xr + kb * kBlockK, isa);
                        acc = std::fma(static_cast<float>(dot), (cf ? cf[kb] : 1.0f) * xsr[kb], acc);
                    }
                    acc *= static_cast<const float*>(w.scale)[r];
                } else if (!g256) {
                    for (int kb = 0; kb < nkb; ++kb) {
                        const int32_t dot = dot128_i8(wr + kb * kBlockK, xr + kb * kBlockK, isa);
                        acc = std::fma(static_cast<float>(dot), eval_scale_dev(w, r, kb) * xsr[kb], acc);
                    }
                } else {
                    for (int g = 0; g < ngrp; ++g) {
                        const int k0 = g * 256;
                        const int32_t dot = dot128_i8(wr + k0, xr + k0, isa) +
                                            dot128_i8(wr + k0 + 128, xr + k0 + 128, isa);
                        acc = std::fma(static_cast<float>(dot), eval_scale_dev(w, r, g * 2) * xsr[g], acc);
                    }
                }
                float& dst = y[static_cast<size_t>(m) * static_cast<size_t>(ldy) + static_cast<size_t>(r)];
                dst = add ? (dst + acc) : acc;
            }
        }
        return;
    }

    // Fast path 2: TrellisMad / TrellisLut tile-at-a-time (16 rows per unit fetch, vectorized MAD hash, 4-ISA dot128).
    if (is_trellis(w.form.kind) && (r0 % kTileRows) == 0 && (r1 % kTileRows) == 0 && !g256) {
        const int8_t* lut = (w.form.kind == Kind::TrellisLut) ? w.lut : nullptr;
        const auto* cf = (w.form.scale == ScaleKind::RowF32) ? static_cast<const float*>(w.scale2) : nullptr;
        alignas(64) int8_t wtile[kTileRows][kBlockK];
        const int rt0 = r0 / kTileRows;
        const int rt1 = r1 / kTileRows;
        thread_local std::vector<float> tl_acc;
        if (M > 1) tl_acc.resize(static_cast<size_t>(M) * kTileRows);
        for (int rt = rt0; rt < rt1; ++rt) {
            const int row0 = rt * kTileRows;
            if (M == 1) {
                float acc[kTileRows] = {};
                for (int kb = 0; kb < nkb; ++kb) {
                    decode_trellis_tile16(w, rt, kb, lut, isa, wtile);
                    const int8_t* xb = xq + static_cast<size_t>(kb) * kBlockK;
                    int32_t dots[kTileRows];
                    dot128_tile16(wtile, xb, isa, dots);
                    const float xsv = xs[kb];
                    if (w.form.scale == ScaleKind::RowF32) {
                        const float f = (cf ? cf[kb] : 1.0f) * xsv;
                        for (int q = 0; q < kTileRows; ++q) {
                            acc[q] = std::fma(static_cast<float>(dots[q]), f, acc[q]);
                        }
                    } else {
                        for (int q = 0; q < kTileRows; ++q) {
                            const float ws = eval_scale_dev(w, row0 + q, kb);
                            acc[q] = std::fma(static_cast<float>(dots[q]), ws * xsv, acc[q]);
                        }
                    }
                }
                for (int q = 0; q < kTileRows; ++q) {
                    const float v = (w.form.scale == ScaleKind::RowF32)
                                        ? (acc[q] * static_cast<const float*>(w.scale)[row0 + q])
                                        : acc[q];
                    float& dst = y[row0 + q];
                    dst = add ? (dst + v) : v;
                }
            } else {
                std::fill(tl_acc.begin(), tl_acc.end(), 0.0f);
                for (int kb = 0; kb < nkb; ++kb) {
                    decode_trellis_tile16(w, rt, kb, lut, isa, wtile);
                    float ws_tile[kTileRows];
                    if (w.form.scale == ScaleKind::RowF32) {
                        const float c = cf ? cf[kb] : 1.0f;
                        for (int q = 0; q < kTileRows; ++q) ws_tile[q] = c;
                    } else {
                        for (int q = 0; q < kTileRows; ++q) ws_tile[q] = eval_scale_dev(w, row0 + q, kb);
                    }
                    for (int m = 0; m < M; ++m) {
                        const int8_t* xb =
                            xq + static_cast<size_t>(m) * static_cast<size_t>(K) + static_cast<size_t>(kb) * kBlockK;
                        const float xsv = xs[static_cast<size_t>(m) * static_cast<size_t>(nkb) + static_cast<size_t>(kb)];
                        int32_t dots[kTileRows];
                        dot128_tile16(wtile, xb, isa, dots);
                        float* am = tl_acc.data() + static_cast<size_t>(m) * kTileRows;
                        for (int q = 0; q < kTileRows; ++q) {
                            am[q] = std::fma(static_cast<float>(dots[q]), ws_tile[q] * xsv, am[q]);
                        }
                    }
                }
                for (int m = 0; m < M; ++m) {
                    const float* am = tl_acc.data() + static_cast<size_t>(m) * kTileRows;
                    float* ym = y + static_cast<size_t>(m) * static_cast<size_t>(ldy) + row0;
                    for (int q = 0; q < kTileRows; ++q) {
                        const float v = (w.form.scale == ScaleKind::RowF32)
                                            ? (am[q] * static_cast<const float*>(w.scale)[row0 + q])
                                            : am[q];
                        ym[q] = add ? (ym[q] + v) : v;
                    }
                }
            }
        }
        return;
    }

    std::vector<int8_t> wrow(static_cast<size_t>(K));

    for (int r = r0; r < r1; ++r) {
        dequant_row_i8(w, r, wrow.data());
        for (int m = 0; m < M; ++m) {
            const int8_t* xr = xq + static_cast<size_t>(m) * static_cast<size_t>(K);
            const float* xsr = xs + static_cast<size_t>(m) * static_cast<size_t>(ngrp);
            float acc = 0.0f;
            if (w.form.scale == ScaleKind::RowF32) {
                const auto* cf = static_cast<const float*>(w.scale2);
                for (int kb = 0; kb < nkb; ++kb) {
                    const int32_t dot = dot128_i8(wrow.data() + kb * kBlockK, xr + kb * kBlockK, isa);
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

void gemm_bf16(const WeightDev& w, const int8_t* xq, const float* xs, int M, uint16_t* y, int64_t ldy) {
    std::vector<float> tmp(static_cast<size_t>(M) * static_cast<size_t>(w.rows));
    gemm(w, xq, xs, M, tmp.data(), w.rows, false);
    for (int m = 0; m < M; ++m) {
        for (int r = 0; r < w.rows; ++r) {
            y[static_cast<size_t>(m) * static_cast<size_t>(ldy) + static_cast<size_t>(r)] =
                bf16_from_f32(tmp[static_cast<size_t>(m) * static_cast<size_t>(w.rows) + static_cast<size_t>(r)]);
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

// SPDX-FileCopyrightText: 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND Apache-2.0
// src/kernels/cpu/iqr_cpu.cpp - IQR-V4 encoding classifier, load-time repacker/unrepacker, and CPU reference/fallback
// kernels (written after radiance's libr4d/r4d_iqr_layout.cpp and libref/ref_{quant,gemm}.cpp).

#include "strata/kernels/iqr.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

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
void had_quant_row_impl(LoadFn load_fn, int K, int8_t* q_row, float* s_row, ActScaleMode mode) {
    if (mode == ActScaleMode::PerRow) {
        std::vector<float> tmp(static_cast<size_t>(K));
        float amax = 0.0f;
        for (int b = 0; b < K; b += kBlockK) {
            for (int i = 0; i < kBlockK; ++i) tmp[static_cast<size_t>(b) + static_cast<size_t>(i)] = load_fn(b + i);
            cpu::fwht128_inplace(tmp.data() + b);
            for (int i = 0; i < kBlockK; ++i) {
                amax = std::max(amax, std::fabs(tmp[static_cast<size_t>(b) + static_cast<size_t>(i)]));
            }
        }
        const float m = std::max(amax, 1e-8f);
        const float inv = 127.0f / m;
        s_row[0] = m / (127.0f * std::sqrt(static_cast<float>(kBlockK)));
        for (int i = 0; i < K; ++i) q_row[i] = quant_i8_rne(tmp[static_cast<size_t>(i)] * inv);
        return;
    }

    const int grp = (mode == ActScaleMode::Group256) ? 256 : kBlockK;
    const int ngrp = K / grp;
    float buf[256];
    for (int g = 0; g < ngrp; ++g) {
        const int base = g * grp;
        for (int i = 0; i < grp; ++i) buf[i] = load_fn(base + i);
        for (int b = 0; b < grp; b += kBlockK) cpu::fwht128_inplace(buf + b);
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
                        float* out_gated_opt, ActScaleMode mode) {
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
                           s + static_cast<size_t>(m) * static_cast<size_t>(ngrp), mode);
    }
}

void gated_had_quant_i8_bf16(const uint16_t* gate_up, const uint16_t* up_opt, int M, int K, ActMode act, int8_t* q,
                             float* s, uint16_t* out_gated_opt, ActScaleMode mode) {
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
                           s + static_cast<size_t>(m) * static_cast<size_t>(ngrp), mode);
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

void gemm(const WeightDev& w, const int8_t* xq, const float* xs, int M, float* y, int64_t ldy, bool add) {
    const int N = w.rows;
    const int K = w.cols;
    const bool g256 = (w.form.scale == ScaleKind::U8Group256RowBf16);
    const int grp = g256 ? 256 : kBlockK;
    const int ngrp = K / grp;
    const int nkb = K / kBlockK;
    std::vector<int8_t> wrow(static_cast<size_t>(K));

    for (int r = 0; r < N; ++r) {
        dequant_row_i8(w, r, wrow.data());
        for (int m = 0; m < M; ++m) {
            const int8_t* xr = xq + static_cast<size_t>(m) * static_cast<size_t>(K);
            const float* xsr = xs + static_cast<size_t>(m) * static_cast<size_t>(ngrp);
            float acc = 0.0f;
            if (w.form.scale == ScaleKind::RowF32) {
                const auto* cf = static_cast<const float*>(w.scale2);
                for (int kb = 0; kb < nkb; ++kb) {
                    int32_t dot = 0;
                    const int k0 = kb * kBlockK;
                    for (int i = 0; i < kBlockK; ++i) {
                        dot += static_cast<int32_t>(wrow[static_cast<size_t>(k0) + static_cast<size_t>(i)]) *
                               static_cast<int32_t>(xr[k0 + i]);
                    }
                    acc = std::fma(static_cast<float>(dot), (cf ? cf[kb] : 1.0f) * xsr[kb], acc);
                }
                acc *= static_cast<const float*>(w.scale)[r];
            } else {
                for (int g = 0; g < ngrp; ++g) {
                    int32_t dot = 0;
                    const int k0 = g * grp;
                    for (int i = 0; i < grp; ++i) {
                        dot += static_cast<int32_t>(wrow[static_cast<size_t>(k0) + static_cast<size_t>(i)]) *
                               static_cast<int32_t>(xr[k0 + i]);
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

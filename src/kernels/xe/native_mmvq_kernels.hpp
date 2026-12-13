// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-FileCopyrightText: 2026 ruc1j
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/kernels/xe/native_mmvq_kernels.hpp - the native MMVQ's kernels and its formats' dot-product traits, shared
// by native_mmvq.cpp (1..8 columns) and native_mmvq_wide.cpp and native_mmvq_wide2.cpp (9..16), the Xe port of
// Strata's native_mmvq.cu.
//
// Adapted from llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d:
// ggml/src/ggml-cuda/{quantize.cu,vecdotq.cuh,mmvq.cu,common.cuh}
// and ggml/src/ggml-common.h, through the CUDA version.
//
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
//
// Two sources, so a window of up to 8 rows loads the device code it always loaded: the 9..16-column kernels are a
// device image of their own (native_mmvq_wide.cpp), loaded only when a wide window first runs (in one source they
// took 10 to 14 MiB of VRAM at the start from the expert cache, on the RTX 4070 and the B70).
#pragma once

#include "strata/kernels/verify_kernels.hpp"
#include "xe_shuffle.hpp"
#include "strata/kernels/xe/streaming_load.hpp"
#include "cuda_intrinsics.hpp"
#include "device_caps.hpp"
#include "device_target.hpp"
#include "iq_bits.hpp"

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace strata::kernels::mmvq_xe {
/// Columns 9..16 of a wide window for the format numbered `fmt` (kWideFmt), as native_mmvq.cpp's launch_n takes 1..8
/// (`row`: a sub-group a row; `exact`: the exact layouts, native_mmvq_set_multi_exact): native_mmvq_wide.cpp.
void mmvq_wide(int fmt, sycl::queue& q, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out,
               int ncols, bool row, bool exact);
/// The formats mmvq_wide hands on: native_mmvq_wide2.cpp.
void mmvq_wide2(int fmt, sycl::queue& q, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out,
                int ncols, bool row, bool exact);
}  // namespace strata::kernels::mmvq_xe

// Internal to each source that includes this (as they were in native_mmvq.cpp alone): the device compiler keeps a
// source's kernels and their helpers its own, and each source instantiates its own column counts.
namespace strata::kernels {
namespace {   // NOLINT(google-build-namespaces,cert-dcl59-cpp,misc-anonymous-namespace-in-header)

constexpr int QK = 256;
constexpr int Q8K = 32;
constexpr int QI = 32;
constexpr int VDR = 2;
constexpr int WARPS = 4;
constexpr int WARP = 32;
// Columns one launch takes: a window has one column a row, so the window's most (kVerifyMaxT, 16).  Up to 8 columns
// run the instances they always ran; 9..16 have their own, reached only by a window wider than 8 rows (they read every
// weight once for all their columns: two 8-column passes read the dense weights twice, upstream 9d3c8c366).
constexpr int MAX_NCOLS = kVerifyMaxT;

using half = sycl::half;
using half2 = sycl::half2;

struct Q5KBlock { half2 dm; uint8_t scales[12]; uint8_t qh[32]; uint8_t qs[128]; };
struct Q81Block { half2 ds; int8_t qs[32]; };
struct Q20Block { half d; uint8_t qs[16]; };
struct PQ20Block { half d; uint8_t qs[32]; };
struct Q3KBlock { uint8_t hmask[32]; uint8_t qs[64]; uint8_t scales[12]; half d; };
struct Q2KBlock { uint8_t scales[16]; uint8_t qs[64]; half2 dm; };
struct IQ4XSBlock { half d; uint16_t scales_h; uint8_t scales_l[4]; uint8_t qs[128]; };
struct Q4KBlock { half2 dm; uint8_t scales[12]; uint8_t qs[128]; };
struct Q6KBlock { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; half d; };
struct Q40Block { half d; uint8_t qs[16]; };
struct Q41Block { half2 dm; uint8_t qs[16]{}; };
struct Q50Block { half d; uint8_t qh[4]; uint8_t qs[16]; };
struct Q80Block { half d; int8_t qs[32]; };
struct IQ4NLBlock { half d; uint8_t qs[16]; };
static_assert(sizeof(Q5KBlock) == 176 && alignof(Q5KBlock) == 4);
static_assert(sizeof(Q81Block) == 36 && alignof(Q81Block) == 4);
static_assert(sizeof(Q20Block) == 18 && alignof(Q20Block) == 2 && offsetof(Q20Block, qs) == 2);
static_assert(sizeof(PQ20Block) == 34 && alignof(PQ20Block) == 2 && offsetof(PQ20Block, qs) == 2);
static_assert(sizeof(Q3KBlock) == 110 && alignof(Q3KBlock) == 2 && offsetof(Q3KBlock, qs) == 32 &&
              offsetof(Q3KBlock, scales) == 96 && offsetof(Q3KBlock, d) == 108);
static_assert(sizeof(Q2KBlock) == 84 && alignof(Q2KBlock) == 4 && offsetof(Q2KBlock, qs) == 16 &&
              offsetof(Q2KBlock, dm) == 80);
static_assert(sizeof(IQ4XSBlock) == 136 && alignof(IQ4XSBlock) == 2 &&
              offsetof(IQ4XSBlock, scales_h) == 2 && offsetof(IQ4XSBlock, scales_l) == 4 &&
              offsetof(IQ4XSBlock, qs) == 8);
static_assert(offsetof(Q5KBlock, scales) == 4 && offsetof(Q5KBlock, qh) == 16 &&
              offsetof(Q5KBlock, qs) == 48 && offsetof(Q81Block, qs) == 4);
static_assert(sizeof(Q4KBlock) == 144 && alignof(Q4KBlock) == 4 &&
              offsetof(Q4KBlock, scales) == 4 && offsetof(Q4KBlock, qs) == 16);
static_assert(sizeof(Q6KBlock) == 210 && alignof(Q6KBlock) == 2 &&
              offsetof(Q6KBlock, qh) == 128 && offsetof(Q6KBlock, scales) == 192 &&
              offsetof(Q6KBlock, d) == 208);
static_assert(sizeof(Q40Block) == 18 && alignof(Q40Block) == 2 && offsetof(Q40Block, qs) == 2);
static_assert(sizeof(Q41Block) == 20 && alignof(Q41Block) == 4 && offsetof(Q41Block, qs) == 4);
static_assert(sizeof(Q50Block) == 22 && alignof(Q50Block) == 2 &&
              offsetof(Q50Block, qh) == 2 && offsetof(Q50Block, qs) == 6);
static_assert(sizeof(Q80Block) == 34 && alignof(Q80Block) == 2 && offsetof(Q80Block, qs) == 2);
static_assert(sizeof(IQ4NLBlock) == 18 && alignof(IQ4NLBlock) == 2 && offsetof(IQ4NLBlock, qs) == 2);

inline int dp4a(int a, int b, int c) { return xe::dp4a(a, b, c); }
inline int byte_perm(uint32_t x, uint32_t y, uint32_t s) { return (int) xe::byte_perm(x, y, s); }
using xe::vsubss4;
inline float low(const half2& v) { return (float) v[0]; }
inline float high(const half2& v) { return (float) v[1]; }
struct Int2 { int x, y; };

template <bool Stream = false>
inline int load_int(const void* p, int i) { return xe::load_weight<Stream>(static_cast<const int*>(p) + i); }

// Unaligned 32-bit load from a 2-byte aligned address (Q3_K 110 B, Q6_K 210 B, Q4_0 18 B, Q8_0 34 B):
// two 16-bit loads so NVPTX/SPIR-V never decompose memcpy(void*) into four 1-byte loads, while RDNA/Xe merge them.
template <bool Stream = false>
inline int load_int_b2(const void* ptr, int i32) {
    const auto* p = static_cast<const uint16_t*>(ptr) + (size_t) 2 * i32;
    const uint32_t lo = xe::load_weight<Stream>(p);
    const uint32_t hi = xe::load_weight<Stream>(p + 1);
    return (int) (lo | (hi << 16));
}

// 4-byte aligned 64-bit load (Q4_K, Q5_K, IQ4_XS, Q8_1, Q6_K_ROWS, Q8_0_ROWS): emits two 32-bit loads instead of
// eight 1-byte loads from std::memcpy(void*) on NVPTX/SPIR-V.
template <bool Stream = false>
inline Int2 ld64_a4(const void* ptr) {
    const auto* p = static_cast<const int*>(ptr);
    return {xe::load_weight<Stream>(p), xe::load_weight<Stream>(p + 1)};
}

// 2-byte aligned 64-bit load (Q6_K 210 B, Q8_0 34 B): four 16-bit loads on strict-alignment targets instead of eight
// 1-byte loads from std::memcpy(void*).
template <bool Stream = false>
inline Int2 ld64_a2(const void* ptr) {
    const auto* p = static_cast<const uint16_t*>(ptr);
    const uint32_t w0 = xe::load_weight<Stream>(p);
    const uint32_t w1 = xe::load_weight<Stream>(p + 1);
    const uint32_t w2 = xe::load_weight<Stream>(p + 2);
    const uint32_t w3 = xe::load_weight<Stream>(p + 3);
    return {(int) (w0 | (w1 << 16)), (int) (w2 | (w3 << 16))};
}

// The pinned nonlinear IQ4 codebook and its CUDA two-stage byte lookup.
alignas(4) const int8_t iq4nl_values[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};
inline Int2 iq4_table_lookup(int q4) {
    const uint32_t* table32 = reinterpret_cast<const uint32_t*>(iq4nl_values);
    uint32_t tmp[2];
    const uint32_t low_high_selection_indices = 0x32103210 | (((uint32_t) q4 & 0x88888888) >> 1);
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t shift = 16 * i;
        const uint32_t lo = (uint32_t) byte_perm(table32[0], table32[1], (uint32_t) q4 >> shift);
        const uint32_t hi = (uint32_t) byte_perm(table32[2], table32[3], (uint32_t) q4 >> shift);
        tmp[i] = (uint32_t) byte_perm(lo, hi, low_high_selection_indices >> shift);
    }
    return {byte_perm(tmp[0], tmp[1], 0x6420), byte_perm(tmp[0], tmp[1], 0x7531)};
}

// ---------------------------------------------------------------- the pinned dot expressions
// vec_dot_q2_K_q8_1_impl_mmvq: a 4-bit scale and a 4-bit min a 16 values, the min against the Q8_1 values' sum by
// DP4A with the min in every byte
inline float q2_q8_dot_impl(int v, const int* u, const uint8_t* scales, const half2& dm2, const float* d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
    for (int i = 0; i < 4; ++i) {
        const int sc = scales[2 * (ptrdiff_t) i];
        const int vi = (v >> (2 * i)) & 0x03030303;
        sumf_d += d8[i] * (float) (dp4a(vi, u[i], 0) * (sc & 0xF));
        int m = sc >> 4;
        m |= m << 8;
        m |= m << 16;
        sumf_m += d8[i] * (float) dp4a(m, u[i], 0);
    }
    return low(dm2) * sumf_d - high(dm2) * sumf_m;
}

// The four 32-element formats use native two-byte loads and VDR=2.  Q4_0 and Q5_0 take their offset (8, 16) from the
// activations' own int8 codes, as iq_kernels.cpp's vec_dot_q4_0_q8_1 / vec_dot_q5_0_q8_1 and ggml-cpu do: each call's
// sum is exact.  llama.cpp's CUDA chain (uncentred codes minus the offset times the q8_1 block's fp16 sum of the
// float inputs, `ds.y`) was 1.3e-2 / 2.0e-2 against the product of the quantized activations on the B70 and the
// RTX 4070, the integer form 9e-8 (KERNEL-STAGE1, mmvq_duel --parity).  Q4_0 takes sum((q - 8) u) as
// sum(q u) - 8 sum(u), the activations' sum a dp4a with ones: the same integer as iq_kernels.cpp's centred codes, and
// on the B70 as fast as the CUDA chain at one column (centring each word was 2.5% slower there, -1.6% in the decode).
template <bool Stream = false>
inline float small_q8_dot(const Q40Block* w, const Q81Block* x, int iqs) {
    int sumi = 0, sumu = 0;
    for (int i = 0; i < 2; ++i) {
        const int v = load_int_b2<Stream>(w->qs, iqs + i);
        const int u0 = load_int(x->qs, iqs + i), u1 = load_int(x->qs, iqs + i + 4);
        sumi = dp4a((v >> 0) & 0x0f0f0f0f, u0, sumi);
        sumi = dp4a((v >> 4) & 0x0f0f0f0f, u1, sumi);
        sumu = dp4a(0x01010101, u1, dp4a(0x01010101, u0, sumu));
    }
    return (float) xe::load_weight<Stream>(&w->d) * low(x->ds) * (float) (sumi - 8 * sumu);
}
template <bool Stream = false>
inline float small_q8_dot(const Q50Block* w, const Q81Block* x, int iqs) {
    int sumi = 0, sumu = 0;
    for (int i = 0; i < 2; ++i) {
        const int vl = load_int_b2<Stream>(w->qs, iqs + i);
        const int vh = load_int_b2<Stream>(w->qh, 0) >> (4 * (iqs + i));
        int vi0 = (vl >> 0) & 0x0f0f0f0f;
        vi0 |= (vh << 4) & 0x00000010;
        vi0 |= (vh << 11) & 0x00001000;
        vi0 |= (vh << 18) & 0x00100000;
        vi0 |= (vh << 25) & 0x10000000;
        sumi = dp4a(vi0, load_int(x->qs, iqs + i), sumi);
        int vi1 = (vl >> 4) & 0x0f0f0f0f;
        vi1 |= (vh >> 12) & 0x00000010;
        vi1 |= (vh >> 5) & 0x00001000;
        vi1 |= (vh << 2) & 0x00100000;
        vi1 |= (vh << 9) & 0x10000000;
        sumi = dp4a(vi1, load_int(x->qs, iqs + i + 4), sumi);
        sumu = dp4a(0x01010101, load_int(x->qs, iqs + i + 4), dp4a(0x01010101, load_int(x->qs, iqs + i), sumu));
    }
    return (float) xe::load_weight<Stream>(&w->d) * low(x->ds) * (float) (sumi - 16 * sumu);
}
template <bool Stream = false>
inline float small_q8_dot(const Q80Block* w, const Q81Block* x, int iqs) {
    int sumi = 0;
    for (int i = 0; i < 2; ++i) sumi = dp4a(load_int_b2<Stream>(w->qs, iqs + i), load_int(x->qs, iqs + i), sumi);
    const float d0 = (float) xe::load_weight<Stream>(&w->d);
    const float d1 = low(x->ds);
    return d0 * d1 * float(sumi);
}
template <bool Stream = false>
inline float small_q8_dot(const IQ4NLBlock* w, const Q81Block* x, int iqs) {
    int sumi = 0;
    for (int i = 0; i < 2; ++i) {
        const Int2 v = iq4_table_lookup(load_int_b2<Stream>(w->qs, iqs + i));
        sumi = dp4a(v.x, load_int(x->qs, iqs + i), sumi);
        sumi = dp4a(v.y, load_int(x->qs, iqs + i + 4), sumi);
    }
    return (float) xe::load_weight<Stream>(&w->d) * low(x->ds) * (float) sumi;
}

// ---------------------------------------------------------------- per-format iteration traits
// `load` is everything that depends only on the weight block; `apply` is the activation loads and the pinned
// expression, once per column.  Thread-to-block mapping, blocks per iteration and the small-K rule are the
// CUDA ncols = 1 kernels'.
template <bool Stream = false>
inline void unpack_k_scales(const uint8_t* scales8, int bq8_offset, uint16_t aux[2]) {
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(scales8);
    const int j = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = xe::load_weight<Stream>(scales + jm);
    const uint32_t s2 = xe::load_weight<Stream>(scales + jm + 2);
    const uint32_t s4 = xe::load_weight<Stream>(scales + jm + 4);
    const uint32_t hi = uint32_t(-int32_t(j >= 2));
    aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
}

// Shared activation bundle for Q4_K / Q5_K (8 lanes/block, 64-bit loads): activation codes u0/u1, scales d8, and
// the min-term activation sums s2 are computed once per (block, column) and reused across 2 rows in launch_row2.
struct Q45KX {
    Int2 u0[2], u1[2];
    int s2[2];
    float d8[2];
};
inline Q45KX load_q45k_x(const Q81Block* bq8, int iqs) {
    Q45KX xv;
    const int bq8_offset = 2 * (iqs / 2);
    const int sub = iqs & 1;
    for (int i = 0; i < 2; ++i) {
        const Q81Block* bq8i = bq8 + bq8_offset + i;
        xv.d8[i] = low(bq8i->ds);
        xv.u0[i] = ld64_a4(bq8i->qs + (size_t) 8 * sub);
        xv.u1[i] = ld64_a4(bq8i->qs + 16 + (size_t) 8 * sub);
        int s2 = dp4a(0x01010101, xv.u0[i].x, 0);
        s2 = dp4a(0x01010101, xv.u0[i].y, s2);
        s2 = dp4a(0x01010101, xv.u1[i].x, s2);
        xv.s2[i] = dp4a(0x01010101, xv.u1[i].y, s2);
    }
    return xv;
}

struct Q5KTraits {
    using Block = Q5KBlock;
    using X = Q45KX;
    static constexpr int DIV = QK, T = 8, KBY = QK / Q8K, BPI = WARPS * WARP / 8;
    static int kqs(int tid) { return tid % 8; }
    struct W { Int2 vl0, vl1, vh0, vh1; uint8_t sc[4]; half2 dm; };
    template <bool Stream = false>
    static W load(const Block* bq5, int iqs) {
        W r;
        const int bq8_offset = 2 * (iqs / 2);
        const int sub = iqs & 1;
        const uint8_t* ql = bq5->qs + (size_t) 16 * bq8_offset + (size_t) 8 * sub;
        const uint8_t* qh = bq5->qh + (size_t) 8 * sub;
        r.vl0 = ld64_a4<Stream>(ql);
        r.vl1 = ld64_a4<Stream>(ql + 16);
        const Int2 h0 = ld64_a4<Stream>(qh);
        const Int2 h1 = ld64_a4<Stream>(qh + 16);
        r.vh0 = {static_cast<int>(static_cast<uint32_t>(h0.x) >> bq8_offset),
                 static_cast<int>(static_cast<uint32_t>(h0.y) >> bq8_offset)};
        r.vh1 = {static_cast<int>(static_cast<uint32_t>(h1.x) >> bq8_offset),
                 static_cast<int>(static_cast<uint32_t>(h1.y) >> bq8_offset)};
        uint16_t aux[2];
        unpack_k_scales<Stream>(bq5->scales, bq8_offset, aux);
        for (int k = 0; k < 4; ++k) r.sc[k] = (uint8_t) (aux[k / 2] >> (8 * (k % 2)));
        r.dm = xe::load_weight<Stream>(&bq5->dm);
        return r;
    }
    static X load_x(const Q81Block* bq8, int iqs) { return load_q45k_x(bq8, iqs); }
    static float apply_x(const W& r, const X& xv) {
        float sumf_d = 0.0f;
        float sumf_m = 0.0f;
        for (int i = 0; i < 2; ++i) {
            const int v00 = ((r.vl0.x >> (4 * i)) & 0x0f0f0f0f) | (((r.vh0.x >> i) << 4) & 0x10101010);
            const int v01 = ((r.vl0.y >> (4 * i)) & 0x0f0f0f0f) | (((r.vh0.y >> i) << 4) & 0x10101010);
            const int v10 = ((r.vl1.x >> (4 * i)) & 0x0f0f0f0f) | (((r.vh1.x >> i) << 4) & 0x10101010);
            const int v11 = ((r.vl1.y >> (4 * i)) & 0x0f0f0f0f) | (((r.vh1.y >> i) << 4) & 0x10101010);
            int dot1 = dp4a(v00, xv.u0[i].x, 0);
            dot1 = dp4a(v01, xv.u0[i].y, dot1);
            dot1 = dp4a(v10, xv.u1[i].x, dot1);
            dot1 = dp4a(v11, xv.u1[i].y, dot1);
            sumf_d += xv.d8[i] * (float) (dot1 * r.sc[i]);
            sumf_m += xv.d8[i] * (float) (xv.s2[i] * r.sc[i + 2]);
        }
        return low(r.dm) * sumf_d - high(r.dm) * sumf_m;
    }
    static float apply(const W& r, const Q81Block* bq8, int iqs) { return apply_x(r, load_x(bq8, iqs)); }
};
struct Q4KTraits {
    using Block = Q4KBlock;
    using X = Q45KX;
    static constexpr int DIV = QK, T = 8, KBY = QK / Q8K, BPI = WARPS * WARP / 8;
    static int kqs(int tid) { return tid % 8; }
    struct W { Int2 v0, v1; uint8_t sc[4]; half2 dm; };
    template <bool Stream = false>
    static W load(const Block* bq4, int iqs) {
        W r;
        const int bq8_offset = 2 * (iqs / 2);
        const int sub = iqs & 1;
        const uint8_t* ql = bq4->qs + (size_t) 16 * bq8_offset + (size_t) 8 * sub;
        r.v0 = ld64_a4<Stream>(ql);
        r.v1 = ld64_a4<Stream>(ql + 16);
        uint16_t aux[2];
        unpack_k_scales<Stream>(bq4->scales, bq8_offset, aux);
        for (int k = 0; k < 4; ++k) r.sc[k] = (uint8_t) (aux[k / 2] >> (8 * (k % 2)));
        r.dm = xe::load_weight<Stream>(&bq4->dm);
        return r;
    }
    static X load_x(const Q81Block* bq8, int iqs) { return load_q45k_x(bq8, iqs); }
    static float apply_x(const W& r, const X& xv) {
        float sumf_d = 0.0f;
        float sumf_m = 0.0f;
        for (int i = 0; i < 2; ++i) {
            const int v00 = (r.v0.x >> (4 * i)) & 0x0f0f0f0f;
            const int v01 = (r.v0.y >> (4 * i)) & 0x0f0f0f0f;
            const int v10 = (r.v1.x >> (4 * i)) & 0x0f0f0f0f;
            const int v11 = (r.v1.y >> (4 * i)) & 0x0f0f0f0f;
            int dot1 = dp4a(v00, xv.u0[i].x, 0);
            dot1 = dp4a(v01, xv.u0[i].y, dot1);
            dot1 = dp4a(v10, xv.u1[i].x, dot1);
            dot1 = dp4a(v11, xv.u1[i].y, dot1);
            sumf_d += xv.d8[i] * (float) (dot1 * r.sc[i]);
            sumf_m += xv.d8[i] * (float) (xv.s2[i] * r.sc[i + 2]);
        }
        return low(r.dm) * sumf_d - high(r.dm) * sumf_m;
    }
    static float apply(const W& r, const Q81Block* bq8, int iqs) { return apply_x(r, load_x(bq8, iqs)); }
};
// Exact pinned vec_dot_q2_0_q8_1: each thread handles one 32-element chunk.  The weight block is only 2-byte
// aligned, so qs is loaded as uint16_t, unlike the naturally 4-byte aligned activation codes.  The codes are spread
// to bytes by iq_bits.hpp's q2_0_bytes (the same bytes as the pinned __byte_perm table 0x020100ff): on Xe a
// __byte_perm is about 30 integer instructions, and the B70's decode of Q2_0 rows was 15% slower than iq_kernels.cpp's
// body with q2_0_bytes (KERNEL-STAGE1, DUEL.md).
struct Q20Traits {
    using Block = Q20Block;
    static constexpr int DIV = 64, T = 2, KBY = 2, BPI = WARPS * WARP / 2;
    static int kqs(int tid) { return tid % 2; }
    struct W { int qx[4], qy[4]; float d2; };
    template <bool Stream = false>
    static W load(const Block* w, int iqs) {
        W r;
        r.d2 = (float) xe::load_weight<Stream>(&w->d);
        const uint16_t* qs = reinterpret_cast<const uint16_t*>(w->qs) + (size_t) iqs * 4;
        for (int j = 0; j < 4; ++j) {   // eight codes, the lowest bits first: codes 0..3 to qx, 4..7 to qy
            const uint32_t q = xe::load_weight<Stream>(qs + j);
            r.qx[j] = (int) iq_bits::q2_0_bytes(q & 0xFFu);
            r.qy[j] = (int) iq_bits::q2_0_bytes(q >> 8);
        }
        return r;
    }
    static float apply(const W& r, const Q81Block* x, int iqs) {
        const Q81Block* chunk = x + iqs;
        int sumi = 0;
        for (int j = 0; j < 4; ++j) {
            sumi = dp4a(load_int(chunk->qs, j * 2), r.qx[j], sumi);
            sumi = dp4a(load_int(chunk->qs, j * 2 + 1), r.qy[j], sumi);
        }
        return r.d2 * low(chunk->ds) * (float) sumi;
    }
};
// Prism PQ2_0 (GGML type 142, group size 128): same 2-bit encoding as Q2_0 (code - 1), 4 lanes per 128-element block
// (each lane handles one 32-element chunk against one Q8_1 block).
struct PQ20Traits {
    using Block = PQ20Block;
    static constexpr int DIV = 128, T = 4, KBY = 4, BPI = WARPS * WARP / 4;
    static int kqs(int tid) { return tid % 4; }
    struct W { int qx[4], qy[4]; float d2; };
    template <bool Stream = false>
    static W load(const Block* w, int iqs) {
        W r;
        r.d2 = (float) xe::load_weight<Stream>(&w->d);
        const uint16_t* qs = reinterpret_cast<const uint16_t*>(w->qs) + (size_t) iqs * 4;
        for (int j = 0; j < 4; ++j) {
            const uint32_t q = xe::load_weight<Stream>(qs + j);
            r.qx[j] = (int) iq_bits::q2_0_bytes(q & 0xFFu);
            r.qy[j] = (int) iq_bits::q2_0_bytes(q >> 8);
        }
        return r;
    }
    static float apply(const W& r, const Q81Block* x, int iqs) {
        const Q81Block* chunk = x + iqs;
        int sumi = 0;
        for (int j = 0; j < 4; ++j) {
            sumi = dp4a(load_int(chunk->qs, j * 2), r.qx[j], sumi);
            sumi = dp4a(load_int(chunk->qs, j * 2 + 1), r.qy[j], sumi);
        }
        return r.d2 * low(chunk->ds) * (float) sumi;
    }
};
// The signed values and the scales of a lane's Q3_K chunk are worked out once in load() and reused for every column
// (upstream 195d3791: the multi-column Q3_K kernels were 14% of an RTX A4000's GPU time on the Q2_0 pack); apply() is
// the arithmetic of pinned vec_dot_q3_K_q8_1 in its order, so the output is the same bits.
struct Q3KTraits {
    using Block = Q3KBlock;
    static constexpr int DIV = 256, T = 16, KBY = 8, BPI = WARPS * WARP / 16;
    static int kqs(int tid) { return tid % 16; }
    struct W { int vi[4], sc[4]; float d; int bq8_offset; };
    template <bool Stream = false>
    static W load(const Block* w, int iqs) {
        W r;
        r.bq8_offset = 4 * (iqs / 8);
        const int scale_offset = iqs - iqs % 8 + (iqs % 8) / 4;
        r.d = (float) xe::load_weight<Stream>(&w->d);
        const int vl = load_int_b2<Stream>(w->qs, iqs);
        const int vh = ~load_int_b2<Stream>(w->hmask, iqs % 8) >> r.bq8_offset;
        for (int i = 0; i < 4; ++i) {
            const int isc = scale_offset + 2 * i;
            const int sc_low = (xe::load_weight<Stream>(w->scales + (isc % 8)) >> (4 * (isc / 8))) & 0xf;
            const int sc_high = ((xe::load_weight<Stream>(w->scales + 8 + (isc % 4)) >> (2 * (isc / 4))) & 3) << 4;
            r.sc[i] = (sc_low | sc_high) - 32;
            r.vi[i] = vsubss4((vl >> (2 * i)) & 0x03030303, ((vh >> i) << 2) & 0x04040404);
        }
        return r;
    }
    static float apply(const W& r, const Q81Block* x, int iqs) {
        float sumf = 0.0f;
        for (int i = 0; i < 4; ++i) {
            const int u = load_int(x[r.bq8_offset + i].qs, iqs % 8);
            sumf += low(x[r.bq8_offset + i].ds) * (float) (dp4a(r.vi[i], u, 0) * r.sc[i]);
        }
        return r.d * sumf;
    }
};
// vec_dot_q2_K_q8_1: QI2_K = 16 lanes a block, each one 32-bit word of qs against four Q8_1 blocks
struct Q2KTraits {
    using Block = Q2KBlock;
    static constexpr int DIV = 256, T = 16, KBY = 8, BPI = WARPS * WARP / 16;
    static int kqs(int tid) { return tid % 16; }
    struct W { int v; half2 dm; const uint8_t* scales; int bq8_offset; };
    template <bool Stream = false>
    static W load(const Block* w, int iqs) {
        W r;
        r.bq8_offset = 4 * (iqs / 8);
        r.scales = w->scales + (iqs - iqs % 8 + (iqs % 8) / 4);
        r.v = load_int<Stream>(w->qs, iqs);
        r.dm = xe::load_weight<Stream>(&w->dm);
        return r;
    }
    static float apply(const W& r, const Q81Block* x, int iqs) {
        int u[4];
        float d8[4];
        for (int i = 0; i < 4; ++i) {
            u[i] = load_int(x[r.bq8_offset + i].qs, iqs % 8);
            d8[i] = low(x[r.bq8_offset + i].ds);
        }
        return q2_q8_dot_impl(r.v, u, r.scales, r.dm, d8);
    }
};
// Q6_K (16 lanes/block, 64-bit loads for ql, qh, and Q8_1 qs): each lane consumes two consecutive 32-bit slices
// sharing identical scales, d, and Q8_1 block scales, cutting scale/activation loads in half and sharing X across 2
// rows in launch_row2.
struct Q6KTraits {
    using Block = Q6KBlock;
    static constexpr int DIV = 256, T = 16, KBY = 8, BPI = WARPS * WARP / 16;
    static int kqs(int tid) { return tid % 16; }
    struct W { Int2 vl, vh; float d; int8_t sc[2]; };
    struct X { Int2 u[2]; float d8[2]; };
    template <bool Stream = false>
    static W load(const Block* w, int iqs) {
        W r;
        const int scale_offset = 8 * (iqs / 8) + (iqs % 8) / 2;
        const int vh_shift = 2 * ((iqs % 8) / 4);
        r.vl = ld64_a2<Stream>(w->ql + (size_t) 8 * iqs);
        const Int2 qh = ld64_a2<Stream>(w->qh + (size_t) 32 * (iqs / 8) + (size_t) 8 * (iqs % 4));
        r.vh = {static_cast<int>(static_cast<uint32_t>(qh.x) >> vh_shift),
                static_cast<int>(static_cast<uint32_t>(qh.y) >> vh_shift)};
        const int8_t* sp = w->scales + scale_offset;
        r.sc[0] = xe::load_weight<Stream>(sp);
        r.sc[1] = xe::load_weight<Stream>(sp + 4);
        r.d = (float) xe::load_weight<Stream>(&w->d);
        return r;
    }
    static X load_x(const Q81Block* x, int iqs) {
        X xv;
        const int bq8_offset = 4 * (iqs / 8) + (iqs % 8) / 4;
        const int q8_byte = 8 * (iqs % 4);
        for (int i = 0; i < 2; ++i) {
            const Q81Block& bx = x[bq8_offset + 2 * i];
            xv.u[i] = ld64_a4(bx.qs + q8_byte);
            xv.d8[i] = low(bx.ds);
        }
        return xv;
    }
    static float apply_x(const W& r, const X& xv) {
        float sumf = 0.0f;
        for (int i = 0; i < 2; ++i) {
            const int s = r.sc[i];  // NOLINT(bugprone-signed-char-misuse): Q6_K scales are signed
            const int vil0 = (r.vl.x >> (4 * i)) & 0x0f0f0f0f;
            const int vih0 = ((r.vh.x >> (4 * i)) << 4) & 0x30303030;
            const int vi0 = vsubss4(vil0 | vih0, 0x20202020);
            const int vil1 = (r.vl.y >> (4 * i)) & 0x0f0f0f0f;
            const int vih1 = ((r.vh.y >> (4 * i)) << 4) & 0x30303030;
            const int vi1 = vsubss4(vil1 | vih1, 0x20202020);
            const int dot = dp4a(vi1, xv.u[i].y, dp4a(vi0, xv.u[i].x, 0));
            sumf += xv.d8[i] * (float) (dot * s);
        }
        return r.d * sumf;
    }
    static float apply(const W& r, const Q81Block* x, int iqs) { return apply_x(r, load_x(x, iqs)); }
};
// kNativeQ6KRows: Q6KTraits' loads from the row's split arrays, every 64-bit load aligned; the same values reach
// the same dot, so the results are Q6KTraits' bit for bit.
struct Q6KRowTraits : Q6KTraits {
    template <bool Stream = false>
    static W load_row(const uint8_t* weights, int row, int kbx, int bpr, int iqs) {
        const uint8_t* base = weights + std::size_t(row) * bpr * sizeof(Q6KBlock);
        const uint8_t* ql = base + std::size_t(kbx) * 128;
        const uint8_t* qh = base + std::size_t(bpr) * 128 + std::size_t(kbx) * 64;
        W r;
        const int scale_offset = 8 * (iqs / 8) + (iqs % 8) / 2;
        const int vh_shift = 2 * ((iqs % 8) / 4);
        r.vl = ld64_a4<Stream>(ql + (size_t) 8 * iqs);
        const Int2 qhv = ld64_a4<Stream>(qh + (size_t) 32 * (iqs / 8) + (size_t) 8 * (iqs % 4));
        r.vh = {static_cast<int>(static_cast<uint32_t>(qhv.x) >> vh_shift),
                static_cast<int>(static_cast<uint32_t>(qhv.y) >> vh_shift)};
        const int8_t* sp = reinterpret_cast<const int8_t*>(base + std::size_t(bpr) * 192 + std::size_t(kbx) * 16) + scale_offset;
        r.sc[0] = xe::load_weight<Stream>(sp);
        r.sc[1] = xe::load_weight<Stream>(sp + 4);
        r.d = (float) xe::load_weight<Stream>(reinterpret_cast<const half*>(base + std::size_t(bpr) * 208 + std::size_t(kbx) * 2));
        return r;
    }
};
// Exact pinned vec_dot_iq4_xs_q8_1: a lane consumes one 32-element subblock with 64-bit weight/activation loads,
// computes integer dot products, applies the signed scale in the integer domain, then multiplies the two half scales
// and integer sum in the original order.
struct IQ4XSTraits {
    using Block = IQ4XSBlock;
    static constexpr int DIV = 256, T = 8, KBY = 8, BPI = 4 * WARPS * WARP / 32;
    static int kqs(int tid) { return 4 * (tid % 8); }
    struct W { Int2 v[4]; int ls; float dw; };
    struct X { Int2 u0[2], u1[2]; float d8; };
    template <bool Stream = false>
    static W load(const Block* w, int iqs) {
        W r;
        const uint8_t* qp = w->qs + (size_t) 4 * iqs;
        const Int2 q0 = ld64_a4<Stream>(qp);
        const Int2 q1 = ld64_a4<Stream>(qp + 8);
        r.v[0] = iq4_table_lookup(q0.x);
        r.v[1] = iq4_table_lookup(q0.y);
        r.v[2] = iq4_table_lookup(q1.x);
        r.v[3] = iq4_table_lookup(q1.y);
        const uint8_t sl = xe::load_weight<Stream>(w->scales_l + iqs / 8);
        const uint16_t sh = xe::load_weight<Stream>(&w->scales_h);
        r.ls = ((sl >> (iqs & 0x04)) & 0x0f) | (((sh >> (iqs / 2)) & 0x03) << 4);
        r.dw = (float) xe::load_weight<Stream>(&w->d);
        return r;
    }
    static X load_x(const Q81Block* x, int iqs) {
        X xv;
        const Q81Block& bx = x[iqs / 4];
        xv.u0[0] = ld64_a4(bx.qs);
        xv.u0[1] = ld64_a4(bx.qs + 8);
        xv.u1[0] = ld64_a4(bx.qs + 16);
        xv.u1[1] = ld64_a4(bx.qs + 24);
        xv.d8 = low(bx.ds);
        return xv;
    }
    static float apply_x(const W& r, const X& xv) {
        int sumi = 0;
        sumi = dp4a(r.v[0].x, xv.u0[0].x, sumi);
        sumi = dp4a(r.v[0].y, xv.u1[0].x, sumi);
        sumi = dp4a(r.v[1].x, xv.u0[0].y, sumi);
        sumi = dp4a(r.v[1].y, xv.u1[0].y, sumi);
        sumi = dp4a(r.v[2].x, xv.u0[1].x, sumi);
        sumi = dp4a(r.v[2].y, xv.u1[1].x, sumi);
        sumi = dp4a(r.v[3].x, xv.u0[1].y, sumi);
        sumi = dp4a(r.v[3].y, xv.u1[1].y, sumi);
        sumi *= r.ls - 32;
        return r.dw * xv.d8 * (float) sumi;
    }
    static float apply(const W& r, const Q81Block* x, int iqs) { return apply_x(r, load_x(x, iqs)); }
};
// QI=4 for Q4_0/Q5_0/IQ4_NL and QI=8 for Q8_0. With VDR=2 this preserves the pinned 64/32-block iteration and
// 2048/1024-element small-K thresholds.
template<typename Weight, int Qi>
struct SmallTraits {
    using Block = Weight;
    static constexpr int DIV = 32, T = Qi / 2, KBY = 1, BPI = 2 * WARPS * WARP / Qi;
    static int kqs(int tid) { return 2 * (tid % (Qi / 2)); }
    struct W { const Weight* w; };
    template <bool Stream = false>
    static W load(const Block* w, int) { return W{w}; }
    template <bool Stream = false>
    static float apply(const W& r, const Q81Block* x, int k) { return small_q8_dot<Stream>(r.w, x, k); }
};
// Preload Q8_0 weights once per block in load() instead of reloading per column in apply():
// identical dot arithmetic with fewer live pointers across NCOLS.
template<>
struct SmallTraits<Q80Block, 8> {
    using Block = Q80Block;
    static constexpr int DIV = 32, T = 4, KBY = 1, BPI = 2 * WARPS * WARP / 8;
    static int kqs(int tid) { return 2 * (tid % 4); }
    struct W { Int2 q; float d; };
    struct X { Int2 u; float d1; };
    template <bool Stream = false>
    static W load(const Block* w, int iqs) {
        return W{ld64_a2<Stream>(w->qs + (size_t) 4 * iqs), (float) xe::load_weight<Stream>(&w->d)};
    }
    static X load_x(const Q81Block* x, int iqs) {
        return X{ld64_a4(x->qs + (size_t) 4 * iqs), low(x->ds)};
    }
    static float apply_x(const W& r, const X& xv) {
        int sumi = dp4a(r.q.x, xv.u.x, 0);
        sumi = dp4a(r.q.y, xv.u.y, sumi);
        return r.d * xv.d1 * float(sumi);
    }
    static float apply(const W& r, const Q81Block* x, int iqs) { return apply_x(r, load_x(x, iqs)); }
};

// ---------------------------------------------------------------- the kernel
inline float warp_sum(const sycl::sub_group& sg, float x) {
    for (int offset = WARP / 2; offset > 0; offset >>= 1) x += strata_shfl_xor(sg, x, offset);
    return x;
}

template<typename F, int NCOLS, int NW, int ROWS>
sycl::event launch_kernel(sycl::queue& q, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out,
                          size_t groups) {
    const auto* w = static_cast<const typename F::Block*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    constexpr int PW = NW - 1 > 0 ? NW - 1 : 1;
    constexpr bool SPLIT_ROWS = (ROWS > 1) && (NCOLS >= 9) && !(ROWS == 2 && NCOLS == 9) &&
                                !(ROWS == 2 && NCOLS <= 12 && std::is_same_v<F, IQ4XSTraits>) &&
                                !(std::is_same_v<typename F::Block, IQ4NLBlock> && NCOLS >= 15);
    constexpr int PARTIAL_ROWS = SPLIT_ROWS ? 1 : ROWS;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> partial(sycl::range<1>(PW * NCOLS * PARTIAL_ROWS * WARP), h);
        h.parallel_for(sycl::nd_range<1>(groups * NW * WARP, (size_t) NW * WARP),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(NW * WARP), sycl::reqd_sub_group_size(WARP)]] {
            constexpr int BPI = F::BPI * NW / WARPS;           // blocks per iteration scale with the warp count
            const sycl::sub_group sg = it.get_sub_group();
            const int ty = (int) sg.get_group_linear_id(), tx = (int) sg.get_local_linear_id();
            const int tid = WARP * ty + tx;
            const int row0 = ROWS * (int) it.get_group(0);
            const int blocks_per_row = n_in / F::DIV;
            const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
            if constexpr (!SPLIT_ROWS) {
                constexpr bool kStreamW = (NCOLS == 1);
                float tmp[NCOLS][ROWS] = {};
                for (int kbx = tid / F::T; kbx < blocks_per_row; kbx += BPI) {
                    const int kby = kbx * F::KBY;
                    const int kqs = F::kqs(tid);
                    #pragma unroll
                    for (int i = 0; i < ROWS; ++i) {
                        if (row0 + i < n_out) {
                            typename F::W wv;
                            if constexpr (requires { F::template load_row<kStreamW>; })
                                wv = F::template load_row<kStreamW>(static_cast<const uint8_t*>(weights), row0 + i, kbx, blocks_per_row, kqs);
                            else
                                wv = F::template load<kStreamW>(w + std::size_t(row0 + i) * blocks_per_row + kbx, kqs);
                            #pragma unroll
                            for (int j = 0; j < NCOLS; ++j) {
                                if constexpr (requires { F::template apply<kStreamW>; })
                                    tmp[j][i] += F::template apply<kStreamW>(wv, x + std::size_t(j) * x_stride + kby, kqs);
                                else
                                    tmp[j][i] += F::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
                            }
                        }
                    }
                }
                auto at = [&](int l, int j, int i, int lane) -> float& {
                    return partial[((l * NCOLS + j) * ROWS + i) * WARP + lane];
                };
                if (ty > 0) {
                    #pragma unroll
                    for (int j = 0; j < NCOLS; ++j)
                        #pragma unroll
                        for (int i = 0; i < ROWS; ++i) at(ty - 1, j, i, tx) = tmp[j][i];
                }
                sycl::group_barrier(it.get_group());
                if (ty > 0) return;
                #pragma unroll
                for (int j = 0; j < NCOLS; ++j) {
                    #pragma unroll
                    for (int i = 0; i < ROWS; ++i) {
                        for (int l = 0; l < NW - 1; ++l) tmp[j][i] += at(l, j, i, tx);
                        tmp[j][i] = warp_sum(sg, tmp[j][i]);
                        if (tx == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
                    }
                }
            } else {
                auto at = [&](int l, int j, int lane) -> float& {
                    return partial[(l * NCOLS + j) * WARP + lane];
                };
                // Process one output row at a time so only NCOLS accumulators and one weight block are live
                // (cuts register pressure and local memory by ROWS x with identical per-row arithmetic).
#pragma clang loop unroll(disable)
                for (int i = 0; i < ROWS; ++i) {
                    if (row0 + i >= n_out) break;              // uniform across the work-group
                    float tmp[NCOLS] = {};
                    const int kqs = F::kqs(tid);
                    for (int kbx = tid / F::T; kbx < blocks_per_row; kbx += BPI) {
                        const int kby = kbx * F::KBY;
                        typename F::W wv;
                        if constexpr (requires { F::template load_row<false>; })
                            wv = F::template load_row<false>(static_cast<const uint8_t*>(weights), row0 + i, kbx, blocks_per_row, kqs);
                        else
                            wv = F::template load<false>(w + std::size_t(row0 + i) * blocks_per_row + kbx, kqs);
                        const Q81Block* xk = x + kby;
                        #pragma unroll
                        for (int j = 0; j < NCOLS; ++j, xk += x_stride)
                            tmp[j] += F::apply(wv, xk, kqs);
                    }
                    if (ty > 0) {
                        #pragma unroll
                        for (int j = 0; j < NCOLS; ++j) at(ty - 1, j, tx) = tmp[j];
                    }
                    sycl::group_barrier(it.get_group());
                    if (ty == 0) {
                        float* yk = y + row0 + i;
                        #pragma unroll
                        for (int j = 0; j < NCOLS; ++j, yk += n_out) {
                            for (int l = 0; l < NW - 1; ++l) tmp[j] += at(l, j, tx);
                            tmp[j] = warp_sum(sg, tmp[j]);
                            if (tx == 0) *yk = tmp[j];
                        }
                    }
                    if (i + 1 < ROWS) sycl::group_barrier(it.get_group());
                }
            }
        });
    });
}

template<int SG>
inline float mmvq_sg_sum(sycl::sub_group sg, float v) {
    static_assert(SG == 16 || SG == 32, "mmvq sub-group width");
    if constexpr (SG == 32) v += strata_shfl_xor(sg, v, 16u);
    v += strata_shfl_xor(sg, v, 8u);
    v += strata_shfl_xor(sg, v, 4u);
    v += strata_shfl_xor(sg, v, 2u);
    v += strata_shfl_xor(sg, v, 1u);
    return v;
}

// The Xe layout: one sub-group a row, RPG rows a work-group.  The sub-group walks the row's blocks (SG / T at a
// time, T lanes a block, as the traits split one), applies each loaded block to every column, and reduces by xor
// within the sub-group: no local memory and no barrier.  SG=16 on Intel GPUs (native SIMD16), SG=32 on NVIDIA/AMD.
// A column's arithmetic does not depend on NCOLS, so every column is bitwise its single-column call.
// With `weights2` (a second matrix of the same type and shape, upstream b08cf3e1's pair), rows n_out .. 2 n_out - 1
// are its rows, written to y2: two products of the same activations in one launch, each row's arithmetic unchanged.
template<typename F, int NCOLS, int RPG, int SG>
struct MmvqRowKernel {
    static_assert(SG == 16 || SG == 32, "mmvq sub-group width");
    static_assert(SG % F::T == 0, "a block's lanes must divide the sub-group");
    const void* weights;
    const Q81Block* x;
    float* y;
    int n_in;
    int n_out;
    const void* weights2;
    float* y2;
    int m2;
    int rows_all;

    [[sycl::reqd_work_group_size(RPG * SG), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(SG))]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (SG != 32 && STRATA_DEVICE_NOT_INTEL) {
            (void) it;
            return;
        } else {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = (int) sg.get_local_linear_id();
        int row = (int) it.get_group(0) * RPG + (int) sg.get_group_linear_id();
        if (row >= rows_all) return;                        // whole sub-groups only, and no barrier follows
        const void* wsrc = weights;
        float* ydst = y;
        int y_stride = n_out;
        if (row >= n_out) {   // the second matrix
            row -= n_out;
            wsrc = weights2;
            ydst = y2;
            y_stride = m2;
        }
        const auto* w = static_cast<const typename F::Block*>(wsrc);
        const int blocks_per_row = n_in / F::DIV;
        const int x_stride = n_in / Q8K;
        const int kqs = F::kqs(lane);
        constexpr bool kStreamW = (NCOLS == 1);
        float tmp[NCOLS] = {};
        for (int kbx = lane / F::T; kbx < blocks_per_row; kbx += SG / F::T) {
            typename F::W wv;
            if constexpr (requires { F::template load_row<kStreamW>; })
                wv = F::template load_row<kStreamW>(static_cast<const uint8_t*>(wsrc), row, kbx, blocks_per_row, kqs);
            else
                wv = F::template load<kStreamW>(w + std::size_t(row) * blocks_per_row + kbx, kqs);
            #pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                if constexpr (requires { F::template apply<kStreamW>; })
                    tmp[j] += F::template apply<kStreamW>(wv, x + std::size_t(j) * x_stride + std::size_t(kbx) * F::KBY, kqs);
                else
                    tmp[j] += F::apply(wv, x + std::size_t(j) * x_stride + std::size_t(kbx) * F::KBY, kqs);
            }
        }
        #pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            const float s = mmvq_sg_sum<SG>(sg, tmp[j]);
            if (lane == 0) ydst[std::size_t(j) * y_stride + row] = s;
        }
        }
    }
};

template<typename F, int NCOLS, int RPG, int SG = WARP>
sycl::event launch_row(sycl::queue& q, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out,
                       const void* weights2 = nullptr, float* y2 = nullptr, int n_out2 = 0) {
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const int m2 = weights2 ? (n_out2 > 0 ? n_out2 : n_out) : 0;
    const int rows_all = n_out + m2;
    const std::size_t groups = (std::size_t(rows_all) + RPG - 1) / RPG;
    return q.parallel_for(
        sycl::nd_range<1>(groups * RPG * SG, std::size_t(RPG) * SG),
        MmvqRowKernel<F, NCOLS, RPG, SG>{weights, x, y, n_in, n_out, weights2, y2, m2, rows_all});
}

// Multi-column SLM activation-staged row kernel (NCOLS >= 4): all RPG sub-groups in the work-group cooperatively stage
// each K-tile of Q8_1 blocks (SG / F::T * F::KBY blocks x NCOLS columns) into local memory once via coalesced 32-bit
// loads, sharing them across all RPG output rows. Every lane visits the exact same block sequence and XOR reduction as
// launch_row<F, NCOLS, RPG, SG> (bit-for-bit identical to NCOLS=1).
template<typename F, int NCOLS, int RPG, int SG = WARP>
constexpr std::size_t mmvq_row_slm_bytes() {
    return std::size_t(NCOLS) * std::size_t((SG / F::T) * F::KBY) * sizeof(Q81Block);
}

template<typename F, int NCOLS, int RPG, int SG>
struct MmvqRowSlmKernel {
    static_assert(SG == 16 || SG == 32, "mmvq sub-group width");
    static_assert(SG % F::T == 0, "a block's lanes must divide the sub-group");
    static_assert(sizeof(Q81Block) == 36, "Q81Block must be 9 x uint32_t");
    static constexpr int kBlocksPerStep = SG / F::T;
    static constexpr int kTileQ8 = kBlocksPerStep * F::KBY;
    static constexpr int kQ8Words = sizeof(Q81Block) / sizeof(uint32_t);
    static constexpr int kTileWords = kTileQ8 * kQ8Words;
    static constexpr int kWgThreads = RPG * SG;
    const void* weights;
    const uint32_t* x_u32;
    float* y;
    int n_in;
    int n_out;
    const void* weights2;
    float* y2;
    int m2;
    int rows_all;
    sycl::local_accessor<uint32_t, 1> x_slm_u32;

    [[sycl::reqd_work_group_size(kWgThreads), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(SG))]]
    void operator()(sycl::nd_item<1> it) const {
            if constexpr (SG != 32 && STRATA_DEVICE_NOT_INTEL) {
                (void) it;
                return;
            } else {
            const auto grp = it.get_group();
            const sycl::sub_group sg = it.get_sub_group();
            const int tid = (int) it.get_local_id(0);
            const int lane = (int) sg.get_local_linear_id();
            int row = (int) it.get_group(0) * RPG + (int) sg.get_group_linear_id();
            const bool active = row < rows_all;
            const void* wsrc = weights;
            float* ydst = y;
            int y_stride = n_out;
            if (active && row >= n_out) {
                row -= n_out;
                wsrc = weights2;
                ydst = y2;
                y_stride = m2;
            }
            const auto* w = static_cast<const typename F::Block*>(wsrc);
            const int blocks_per_row = n_in / F::DIV;
            const int x_stride_words = (n_in / Q8K) * kQ8Words;
            const int kqs = F::kqs(lane);
            const int lane_blk = lane / F::T;
            const int lane_q8 = lane_blk * F::KBY;
            auto* sm_u32 = x_slm_u32.template get_multi_ptr<sycl::access::decorated::no>().get();
            const auto* x_slm = reinterpret_cast<const Q81Block*>(sm_u32);
            float tmp[NCOLS] = {};
            for (int kbx0 = 0; kbx0 < blocks_per_row; kbx0 += kBlocksPerStep) {
                const int rem_blocks = sycl::min<int>(kBlocksPerStep, blocks_per_row - kbx0);
                const int rem_words = rem_blocks * F::KBY * kQ8Words;
                const int total_words = NCOLS * rem_words;
                const std::size_t base_words = std::size_t(kbx0) * F::KBY * kQ8Words;
                for (int idx = tid; idx < total_words; idx += kWgThreads) {
                    const int j = idx / rem_words;
                    const int off = idx - j * rem_words;
                    sm_u32[j * kTileWords + off] = x_u32[std::size_t(j) * std::size_t(x_stride_words) + base_words + std::size_t(off)];
                }
                sycl::group_barrier(grp);
                const int kbx = kbx0 + lane_blk;
                if (active && kbx < blocks_per_row) {
                    typename F::W wv;
                    if constexpr (requires { F::template load_row<false>; })
                        wv = F::template load_row<false>(static_cast<const uint8_t*>(wsrc), row, kbx, blocks_per_row, kqs);
                    else
                        wv = F::template load<false>(w + std::size_t(row) * blocks_per_row + kbx, kqs);
                    #pragma unroll
                    for (int j = 0; j < NCOLS; ++j) {
                        if constexpr (requires { F::template apply<false>; })
                            tmp[j] += F::template apply<false>(wv, x_slm + std::size_t(j) * kTileQ8 + lane_q8, kqs);
                        else
                            tmp[j] += F::apply(wv, x_slm + std::size_t(j) * kTileQ8 + lane_q8, kqs);
                    }
                }
                sycl::group_barrier(grp);
            }
            if (active) {
                #pragma unroll
                for (int j = 0; j < NCOLS; ++j) {
                    const float s = mmvq_sg_sum<SG>(sg, tmp[j]);
                    if (lane == 0) ydst[std::size_t(j) * y_stride + row] = s;
                }
            }
            }
    }
};

template<typename F, int NCOLS, int RPG, int SG = WARP>
sycl::event launch_row_slm(sycl::queue& q, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out,
                           const void* weights2 = nullptr, float* y2 = nullptr, int n_out2 = 0) {
    using K = MmvqRowSlmKernel<F, NCOLS, RPG, SG>;
    const auto* x_u32 = static_cast<const uint32_t*>(x_q8_1);
    const int m2 = weights2 ? (n_out2 > 0 ? n_out2 : n_out) : 0;
    const int rows_all = n_out + m2;
    const std::size_t groups = (std::size_t(rows_all) + RPG - 1) / RPG;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> x_slm_u32(sycl::range<1>(std::size_t(NCOLS) * std::size_t(K::kTileWords)), h);
        h.parallel_for(
            sycl::nd_range<1>(groups * K::kWgThreads, K::kWgThreads),
            K{weights, x_u32, y, n_in, n_out, weights2, y2, m2, rows_all, x_slm_u32});
    });
}

// Heterogeneous-format pair row kernel: rows [0, n_out1) run F1 on w1 -> y1, rows [n_out1, n_out1 + m2) run F2 on
// w2 -> y2 in one launch sharing x_q8_1.  The branch is uniform per sub-group (zero intra-warp divergence) and every
// row's arithmetic is bitwise identical to launch_row.
template<typename F1, typename F2, int NCOLS, int RPG, int SG>
struct MmvqRowPair2Kernel {
    static_assert(SG == 16 || SG == 32, "mmvq sub-group width");
    static_assert(SG % F1::T == 0 && SG % F2::T == 0, "a block's lanes must divide the sub-group");
    const void* w1;
    const void* w2;
    const Q81Block* x;
    float* y1;
    float* y2;
    int n_in;
    int n_out1;
    int m2;
    int rows_all;

    [[sycl::reqd_work_group_size(RPG * SG), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(SG))]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (SG != 32 && STRATA_DEVICE_NOT_INTEL) {
            (void) it;
            return;
        } else {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = (int) sg.get_local_linear_id();
        const int row = (int) it.get_group(0) * RPG + (int) sg.get_group_linear_id();
        if (row >= rows_all) return;
        const int x_stride = n_in / Q8K;
        constexpr bool kStreamW = (NCOLS == 1);
        auto run_one = [&](auto tag, const void* wsrc, float* ydst, int r, int y_stride) {
            using F = typename decltype(tag)::type;
            const auto* w = static_cast<const typename F::Block*>(wsrc);
            const int blocks_per_row = n_in / F::DIV;
            const int kqs = F::kqs(lane);
            float tmp[NCOLS] = {};
            for (int kbx = lane / F::T; kbx < blocks_per_row; kbx += SG / F::T) {
                typename F::W wv;
                if constexpr (requires { F::template load_row<kStreamW>; })
                    wv = F::template load_row<kStreamW>(static_cast<const uint8_t*>(wsrc), r, kbx, blocks_per_row, kqs);
                else
                    wv = F::template load<kStreamW>(w + std::size_t(r) * blocks_per_row + kbx, kqs);
                #pragma unroll
                for (int j = 0; j < NCOLS; ++j) {
                    if constexpr (requires { F::template apply<kStreamW>; })
                        tmp[j] += F::template apply<kStreamW>(wv, x + std::size_t(j) * x_stride + std::size_t(kbx) * F::KBY, kqs);
                    else
                        tmp[j] += F::apply(wv, x + std::size_t(j) * x_stride + std::size_t(kbx) * F::KBY, kqs);
                }
            }
            #pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                const float s = mmvq_sg_sum<SG>(sg, tmp[j]);
                if (lane == 0) ydst[std::size_t(j) * y_stride + r] = s;
            }
        };
        if (row < n_out1) run_one(std::type_identity<F1>{}, w1, y1, row, n_out1);
        else run_one(std::type_identity<F2>{}, w2, y2, row - n_out1, m2);
        }
    }
};

template<typename F1, typename F2, int NCOLS, int RPG, int SG = WARP>
sycl::event launch_row_pair2(sycl::queue& q, const void* w1, const void* w2, const void* x_q8_1, float* y1, float* y2,
                             int n_in, int n_out1, int n_out2) {
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const int m2 = n_out2 > 0 ? n_out2 : n_out1;
    const int rows_all = n_out1 + m2;
    const std::size_t groups = (std::size_t(rows_all) + RPG - 1) / RPG;
    return q.parallel_for(
        sycl::nd_range<1>(groups * RPG * SG, std::size_t(RPG) * SG),
        MmvqRowPair2Kernel<F1, F2, NCOLS, RPG, SG>{w1, w2, x, y1, y2, n_in, n_out1, m2, rows_all});
}

// Indexed row MMVQ (1..8 columns): reads candidate rows directly from the full weight table via `cand` (and optional
// `vocab_map`), eliminating the intermediate `gather_rows` copy for 2-stage exact sketch LM heads.
template<typename F, int NCOLS, int RPG, int SG>
struct MmvqRowIndexedKernel {
    static_assert(SG == 16 || SG == 32, "mmvq sub-group width");
    static_assert(SG % F::T == 0, "a block's lanes must divide the sub-group");
    const void* weights;
    const Q81Block* x;
    float* y;
    int n_in;
    int n_cand;
    const int32_t* cand;
    const int32_t* vocab_map;

    [[sycl::reqd_work_group_size(RPG * SG), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(SG))]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (SG != 32 && STRATA_DEVICE_NOT_INTEL) {
            (void) it;
            return;
        } else {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = (int) sg.get_local_linear_id();
        const int out_row = (int) it.get_group(0) * RPG + (int) sg.get_group_linear_id();
        if (out_row >= n_cand) return;
        const int cid = cand[out_row];
        const int src_row = cid >= 0 ? (vocab_map != nullptr ? vocab_map[cid] : cid) : -1;
        if (src_row < 0) {
            if (lane == 0) {
                #pragma unroll
                for (int j = 0; j < NCOLS; ++j) y[std::size_t(j) * n_cand + out_row] = 0.0f;
            }
            return;
        }
        const auto* w = static_cast<const typename F::Block*>(weights);
        const int blocks_per_row = n_in / F::DIV;
        const int x_stride = n_in / Q8K;
        const int kqs = F::kqs(lane);
        constexpr bool kStreamW = (NCOLS == 1);
        float tmp[NCOLS] = {};
        for (int kbx = lane / F::T; kbx < blocks_per_row; kbx += SG / F::T) {
            typename F::W wv{};
            if constexpr (requires { F::template load_row<kStreamW>; })
                wv = F::template load_row<kStreamW>(static_cast<const uint8_t*>(weights), src_row, kbx, blocks_per_row, kqs);
            else
                wv = F::template load<kStreamW>(w + std::size_t(src_row) * blocks_per_row + kbx, kqs);
            #pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                const Q81Block* xj = x + std::size_t(j) * x_stride + std::size_t(kbx) * F::KBY;
                if constexpr (requires { F::load_x; })
                    tmp[j] += F::apply_x(wv, F::load_x(xj, kqs));
                else if constexpr (requires { F::template apply<kStreamW>; })
                    tmp[j] += F::template apply<kStreamW>(wv, xj, kqs);
                else
                    tmp[j] += F::apply(wv, xj, kqs);
            }
        }
        #pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            const float s = mmvq_sg_sum<SG>(sg, tmp[j]);
            if (lane == 0) y[std::size_t(j) * n_cand + out_row] = s;
        }
        }
    }
};

template<typename F, int NCOLS, int RPG, int SG = WARP>
sycl::event launch_row_indexed(sycl::queue& q, const void* weights, const void* x_q8_1, float* y, int n_in, int n_cand,
                               const int32_t* cand, const int32_t* vocab_map) {
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const std::size_t groups = (std::size_t(n_cand) + RPG - 1) / RPG;
    return q.parallel_for(
        sycl::nd_range<1>(groups * RPG * SG, std::size_t(RPG) * SG),
        MmvqRowIndexedKernel<F, NCOLS, RPG, SG>{weights, x, y, n_in, n_cand, cand, vocab_map});
}

// SLM-staged multi-column indexed row MMVQ: stages Q8_1 K-tiles once per work-group across RPG=8 candidate rows,
// bitwise identical to MmvqRowIndexedKernel while avoiding repeated activation reads on Q8_0/Q6_K/K-quant heads.
template<typename F, int NCOLS, int RPG, int SG>
struct MmvqRowSlmIndexedKernel {
    static_assert(SG == 16 || SG == 32, "mmvq sub-group width");
    static_assert(SG % F::T == 0, "a block's lanes must divide the sub-group");
    static_assert(sizeof(Q81Block) == 36, "Q81Block must be 9 x uint32_t");
    static constexpr int kBlocksPerStep = SG / F::T;
    static constexpr int kTileQ8 = kBlocksPerStep * F::KBY;
    static constexpr int kQ8Words = sizeof(Q81Block) / sizeof(uint32_t);
    static constexpr int kTileWords = kTileQ8 * kQ8Words;
    static constexpr int kWgThreads = RPG * SG;
    const void* weights = nullptr;
    const uint32_t* x_u32 = nullptr;
    float* y = nullptr;
    int n_in = 0;
    int n_cand = 0;
    const int32_t* cand = nullptr;
    const int32_t* vocab_map = nullptr;
    sycl::local_accessor<uint32_t, 1> x_slm_u32;

    [[sycl::reqd_work_group_size(kWgThreads), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(SG))]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (SG != 32 && STRATA_DEVICE_NOT_INTEL) {
            (void) it;
            return;
        } else {
        const auto grp = it.get_group();
        const sycl::sub_group sg = it.get_sub_group();
        const int tid = (int) it.get_local_id(0);
        const int lane = (int) sg.get_local_linear_id();
        const int out_row = (int) it.get_group(0) * RPG + (int) sg.get_group_linear_id();
        const bool active = out_row < n_cand;
        const int cid = active ? cand[out_row] : -1;
        const int src_row = cid >= 0 ? (vocab_map != nullptr ? vocab_map[cid] : cid) : -1;
        const bool valid = src_row >= 0;
        const auto* w = static_cast<const typename F::Block*>(weights);
        const int blocks_per_row = n_in / F::DIV;
        const std::size_t x_stride_words = std::size_t(n_in / Q8K) * std::size_t(kQ8Words);
        const int kqs = F::kqs(lane);
        const int lane_blk = lane / F::T;
        const int lane_q8 = lane_blk * F::KBY;
        auto* sm_u32 = x_slm_u32.template get_multi_ptr<sycl::access::decorated::no>().get();
        const auto* x_slm = reinterpret_cast<const Q81Block*>(sm_u32);
        float tmp[NCOLS] = {};
        for (int kbx0 = 0; kbx0 < blocks_per_row; kbx0 += kBlocksPerStep) {
            const int rem_blocks = sycl::min<int>(kBlocksPerStep, blocks_per_row - kbx0);
            const int rem_words = rem_blocks * F::KBY * kQ8Words;
            const int total_words = NCOLS * rem_words;
            const std::size_t base_words = std::size_t(kbx0) * std::size_t(F::KBY) * std::size_t(kQ8Words);
            for (int idx = tid; idx < total_words; idx += kWgThreads) {
                const int j = idx / rem_words;
                const int off = idx - j * rem_words;
                sm_u32[std::size_t(j) * std::size_t(kTileWords) + std::size_t(off)] =
                    x_u32[std::size_t(j) * x_stride_words + base_words + std::size_t(off)];
            }
            sycl::group_barrier(grp);
            const int kbx = kbx0 + lane_blk;
            if (valid && kbx < blocks_per_row) {
                typename F::W wv{};
                if constexpr (requires { F::template load_row<false>; })
                    wv = F::template load_row<false>(static_cast<const uint8_t*>(weights), src_row, kbx, blocks_per_row,
                                                     kqs);
                else
                    wv = F::template load<false>(w + std::size_t(src_row) * std::size_t(blocks_per_row) + kbx, kqs);
                #pragma unroll
                for (int j = 0; j < NCOLS; ++j) {
                    const Q81Block* xj = x_slm + std::size_t(j) * std::size_t(kTileQ8) + lane_q8;
                    if constexpr (requires { F::load_x; })
                        tmp[j] += F::apply_x(wv, F::load_x(xj, kqs));
                    else if constexpr (requires { F::template apply<false>; })
                        tmp[j] += F::template apply<false>(wv, xj, kqs);
                    else
                        tmp[j] += F::apply(wv, xj, kqs);
                }
            }
            sycl::group_barrier(grp);
        }
        if (active) {
            #pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                const float s = valid ? mmvq_sg_sum<SG>(sg, tmp[j]) : 0.0f;
                if (lane == 0) y[std::size_t(j) * std::size_t(n_cand) + std::size_t(out_row)] = s;
            }
        }
        }
    }
};

template<typename F, int NCOLS, int RPG, int SG = WARP>
sycl::event launch_row_slm_indexed(sycl::queue& q, const void* weights, const void* x_q8_1, float* y, int n_in,
                                   int n_cand, const int32_t* cand, const int32_t* vocab_map) {
    using K = MmvqRowSlmIndexedKernel<F, NCOLS, RPG, SG>;
    const auto* x_u32 = static_cast<const uint32_t*>(x_q8_1);
    const std::size_t groups = (std::size_t(n_cand) + RPG - 1) / RPG;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> x_slm_u32(sycl::range<1>(std::size_t(NCOLS) * std::size_t(K::kTileWords)), h);
        h.parallel_for(
            sycl::nd_range<1>(groups * K::kWgThreads, K::kWgThreads),
            K{weights, x_u32, y, n_in, n_cand, cand, vocab_map, x_slm_u32});
    });
}

// Interleaved 2-row per sub-group layout (G1): each sub-group computes two consecutive output rows in a single K
// pass, loading the activation x (and Q4_K/Q5_K min-term sum s2) once per block and sharing it across both rows.
// Each row accumulates the exact same block sequence and xor reduction as launch_row (bit-exact with 1-row/SG).
template<typename F, int NCOLS, int RPG, int SG>
struct MmvqRow2Kernel {
    static_assert(SG == 16 || SG == 32, "mmvq sub-group width");
    static_assert(SG % F::T == 0, "a block's lanes must divide the sub-group");
    const void* weights;
    const Q81Block* x;
    float* y;
    int n_in;
    int n_out;
    const void* weights2;
    float* y2;
    int m2;
    int sg1;
    int sg_total;

    [[sycl::reqd_work_group_size(RPG * SG), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(SG))]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (SG != 32 && STRATA_DEVICE_NOT_INTEL) {
            (void) it;
            return;
        } else {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = (int) sg.get_local_linear_id();
        int sg_idx = (int) it.get_group(0) * RPG + (int) sg.get_group_linear_id();
        if (sg_idx >= sg_total) return;
        const void* wsrc = weights;
        float* ydst = y;
        int m_lim = n_out;
        if (sg_idx >= sg1) {
            sg_idx -= sg1;
            wsrc = weights2;
            ydst = y2;
            m_lim = m2;
        }
        const auto* w = static_cast<const typename F::Block*>(wsrc);
        const int row0 = sg_idx * 2;
        const bool has1 = (row0 + 1) < m_lim;
        const int blocks_per_row = n_in / F::DIV;
        const int x_stride = n_in / Q8K;
        const int kqs = F::kqs(lane);
        constexpr bool kStreamW = (NCOLS == 1);
        float tmp0[NCOLS] = {};
        float tmp1[NCOLS] = {};
        for (int kbx = lane / F::T; kbx < blocks_per_row; kbx += SG / F::T) {
            typename F::W w0{}, w1{};
            if constexpr (requires { F::template load_row<kStreamW>; }) {
                w0 = F::template load_row<kStreamW>(static_cast<const uint8_t*>(wsrc), row0, kbx, blocks_per_row, kqs);
                if (has1) w1 = F::template load_row<kStreamW>(static_cast<const uint8_t*>(wsrc), row0 + 1, kbx, blocks_per_row, kqs);
            } else {
                w0 = F::template load<kStreamW>(w + std::size_t(row0) * blocks_per_row + kbx, kqs);
                if (has1) w1 = F::template load<kStreamW>(w + std::size_t(row0 + 1) * blocks_per_row + kbx, kqs);
            }
            #pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                const Q81Block* xj = x + std::size_t(j) * x_stride + std::size_t(kbx) * F::KBY;
                if constexpr (requires { F::load_x; }) {
                    const typename F::X xv = F::load_x(xj, kqs);
                    tmp0[j] += F::apply_x(w0, xv);
                    if (has1) tmp1[j] += F::apply_x(w1, xv);
                } else if constexpr (requires { F::template apply<kStreamW>; }) {
                    tmp0[j] += F::template apply<kStreamW>(w0, xj, kqs);
                    if (has1) tmp1[j] += F::template apply<kStreamW>(w1, xj, kqs);
                } else {
                    tmp0[j] += F::apply(w0, xj, kqs);
                    if (has1) tmp1[j] += F::apply(w1, xj, kqs);
                }
            }
        }
        #pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            const float s0 = mmvq_sg_sum<SG>(sg, tmp0[j]);
            const float s1 = mmvq_sg_sum<SG>(sg, tmp1[j]);
            if (lane == 0) {
                ydst[std::size_t(j) * m_lim + row0] = s0;
                if (has1) ydst[std::size_t(j) * m_lim + row0 + 1] = s1;
            }
        }
        }
    }
};

template<typename F, int NCOLS, int RPG, int SG = WARP>
sycl::event launch_row2(sycl::queue& q, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out,
                        const void* weights2 = nullptr, float* y2 = nullptr, int n_out2 = 0) {
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const int m2 = weights2 ? (n_out2 > 0 ? n_out2 : n_out) : 0;
    const int sg1 = (n_out + 1) / 2;
    const int sg_total = sg1 + (weights2 ? (m2 + 1) / 2 : 0);
    const std::size_t groups = (std::size_t(sg_total) + RPG - 1) / RPG;
    return q.parallel_for(
        sycl::nd_range<1>(groups * RPG * SG, std::size_t(RPG) * SG),
        MmvqRow2Kernel<F, NCOLS, RPG, SG>{weights, x, y, n_in, n_out, weights2, y2, m2, sg1, sg_total});
}

// Multi-row sub-group layout (kept distinct from launch_row so the 1-row/SG hot loop retains zero extra live state):
// each sub-group processes `rows_per_sg` consecutive output rows with identical per-row arithmetic (bitwise equal to
// launch_row), reducing tail-wave underutilization on large GPUs when selected by the out-of-cache autotuner.
template<typename F, int NCOLS, int RPG, int SG>
struct MmvqRowMultiKernel {
    static_assert(SG == 16 || SG == 32, "mmvq sub-group width");
    static_assert(SG % F::T == 0, "a block's lanes must divide the sub-group");
    const void* weights;
    const typename F::Block* w;
    const Q81Block* x;
    float* y;
    int n_in;
    int n_out;
    int rows_per_sg;

    [[sycl::reqd_work_group_size(RPG * SG), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(SG))]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (SG != 32 && STRATA_DEVICE_NOT_INTEL) {
            (void) it;
            return;
        } else {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = (int) sg.get_local_linear_id();
        const int row_base = ((int) it.get_group(0) * RPG + (int) sg.get_group_linear_id()) * rows_per_sg;
        if (row_base >= n_out) return;
        const int row_end = row_base + rows_per_sg < n_out ? row_base + rows_per_sg : n_out;
        const int blocks_per_row = n_in / F::DIV;
        const int x_stride = n_in / Q8K;
        const int kqs = F::kqs(lane);
        constexpr bool kStreamW = (NCOLS == 1);
        for (int row = row_base; row < row_end; ++row) {
            float tmp[NCOLS] = {};
            for (int kbx = lane / F::T; kbx < blocks_per_row; kbx += SG / F::T) {
                typename F::W wv;
                if constexpr (requires { F::template load_row<kStreamW>; })
                    wv = F::template load_row<kStreamW>(static_cast<const uint8_t*>(weights), row, kbx, blocks_per_row, kqs);
                else
                    wv = F::template load<kStreamW>(w + std::size_t(row) * blocks_per_row + kbx, kqs);
                #pragma unroll
                for (int j = 0; j < NCOLS; ++j) {
                    if constexpr (requires { F::template apply<kStreamW>; })
                        tmp[j] += F::template apply<kStreamW>(wv, x + std::size_t(j) * x_stride + std::size_t(kbx) * F::KBY, kqs);
                    else
                        tmp[j] += F::apply(wv, x + std::size_t(j) * x_stride + std::size_t(kbx) * F::KBY, kqs);
                }
            }
            #pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                const float s = mmvq_sg_sum<SG>(sg, tmp[j]);
                if (lane == 0) y[std::size_t(j) * n_out + row] = s;
            }
        }
        }
    }
};

template<typename F, int NCOLS, int RPG, int SG = WARP>
sycl::event launch_row_multi(sycl::queue& q, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out,
                             int rows_per_sg) {
    const auto* w = static_cast<const typename F::Block*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const int sg_total = (n_out + rows_per_sg - 1) / rows_per_sg;
    const std::size_t groups = (std::size_t(sg_total) + RPG - 1) / RPG;
    return q.parallel_for(
        sycl::nd_range<1>(groups * RPG * SG, std::size_t(RPG) * SG),
        MmvqRowMultiKernel<F, NCOLS, RPG, SG>{weights, w, x, y, n_in, n_out, rows_per_sg});
}

// the work-group layout: four sub-groups a row (or a row each, for rows of fewer blocks than an iteration takes)
template<typename F, int NCOLS>
sycl::event launch_group(sycl::queue& q, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out) {
    if (n_in / F::DIV < F::BPI)
        return launch_kernel<F, NCOLS, WARPS, WARPS>(q, weights, x_q8_1, y, n_in, n_out,
                                                     (std::size_t(n_out) + WARPS - 1) / WARPS);
    return launch_kernel<F, NCOLS, WARPS, 1>(q, weights, x_q8_1, y, n_in, n_out, std::size_t(n_out));
}

using Q40Traits = SmallTraits<Q40Block, 4>;
// Q4_1 (type 3, 20 B / 32 elems, 4-byte aligned): 2 lanes per block (T = 2), 64-bit aligned loads,
// preloaded once per block for multi-column calls; exact integer activation sum as Q40Traits.
struct Q41Traits {
    using Block = Q41Block;
    static constexpr int DIV = 32, T = 2, KBY = 1, BPI = WARPS * WARP / 2;
    static int kqs(int tid) { return 2 * (tid % 2); }
    struct W { Int2 q; float d, m; };
    struct X { Int2 u0, u1; float d1; int sumu; };
    template <bool Stream = false>
    static W load(const Block* w, int iqs) {
        const half2 dm = xe::load_weight<Stream>(&w->dm);
        return W{ld64_a4<Stream>(w->qs + (size_t) 4 * iqs), low(dm), high(dm)};
    }
    static X load_x(const Q81Block* x, int iqs) {
        const Int2 u0 = ld64_a4(x->qs + (size_t) 4 * iqs);
        const Int2 u1 = ld64_a4(x->qs + 16 + (size_t) 4 * iqs);
        int su = dp4a(0x01010101, u0.x, 0);
        su = dp4a(0x01010101, u0.y, su);
        su = dp4a(0x01010101, u1.x, su);
        su = dp4a(0x01010101, u1.y, su);
        return X{u0, u1, low(x->ds), su};
    }
    static float apply_x(const W& r, const X& xv) {
        const uint32_t qx = (uint32_t) r.q.x, qy = (uint32_t) r.q.y;
        int sumi = dp4a((int) (qx & 0x0f0f0f0fu), xv.u0.x, 0);
        sumi = dp4a((int) ((qx >> 4u) & 0x0f0f0f0fu), xv.u1.x, sumi);
        sumi = dp4a((int) (qy & 0x0f0f0f0fu), xv.u0.y, sumi);
        sumi = dp4a((int) ((qy >> 4u) & 0x0f0f0f0fu), xv.u1.y, sumi);
        return xv.d1 * sycl::fma(r.d, (float) sumi, r.m * (float) xv.sumu);
    }
    static float apply(const W& r, const Q81Block* x, int iqs) { return apply_x(r, load_x(x, iqs)); }
};
using Q50Traits = SmallTraits<Q50Block, 4>;
using Q80Traits = SmallTraits<Q80Block, 8>;
// kNativeQ8Rows: Q80Traits' dot with the qs from the row's split arrays, every 32-bit load aligned; the same values
// reach the same dot in the same order, so the results are Q80Traits' bit for bit.
struct Q80RowTraits {
    using Block = Q80Block;
    static constexpr int DIV = Q80Traits::DIV, T = Q80Traits::T, KBY = Q80Traits::KBY, BPI = Q80Traits::BPI;
    static int kqs(int tid) { return Q80Traits::kqs(tid); }
    struct W { Int2 q; float d; };
    using X = Q80Traits::X;
    template <bool Stream = false>
    static W load_row(const uint8_t* weights, int row, int kbx, int bpr, int iqs) {
        const uint8_t* base = weights + std::size_t(row) * bpr * sizeof(Q80Block);
        const uint8_t* qs = base + std::size_t(kbx) * 32;
        return W{ld64_a4<Stream>(qs + (size_t) 4 * iqs),
                 (float) xe::load_weight<Stream>(reinterpret_cast<const half*>(base + std::size_t(bpr) * 32 + std::size_t(kbx) * 2))};
    }
    static X load_x(const Q81Block* x, int iqs) { return Q80Traits::load_x(x, iqs); }
    static float apply_x(const W& r, const X& xv) {
        int sumi = dp4a(r.q.x, xv.u.x, 0);
        sumi = dp4a(r.q.y, xv.u.y, sumi);
        return r.d * xv.d1 * float(sumi);
    }
    static float apply(const W& r, const Q81Block* x, int iqs) { return apply_x(r, load_x(x, iqs)); }
};
using IQ4NLTraits = SmallTraits<IQ4NLBlock, 4>;

// the formats' numbers for mmvq_wide
template <typename F> inline constexpr int kWideFmt = -1;
template <> inline constexpr int kWideFmt<Q5KTraits> = 0;
template <> inline constexpr int kWideFmt<Q4KTraits> = 1;
template <> inline constexpr int kWideFmt<Q20Traits> = 2;
template <> inline constexpr int kWideFmt<Q3KTraits> = 3;
template <> inline constexpr int kWideFmt<Q2KTraits> = 4;
template <> inline constexpr int kWideFmt<Q6KTraits> = 5;
template <> inline constexpr int kWideFmt<Q6KRowTraits> = 6;
template <> inline constexpr int kWideFmt<IQ4XSTraits> = 7;
template <> inline constexpr int kWideFmt<Q40Traits> = 8;
template <> inline constexpr int kWideFmt<Q50Traits> = 9;
template <> inline constexpr int kWideFmt<Q80Traits> = 10;
template <> inline constexpr int kWideFmt<Q80RowTraits> = 11;
template <> inline constexpr int kWideFmt<IQ4NLTraits> = 12;
template <> inline constexpr int kWideFmt<PQ20Traits> = 13;
template <> inline constexpr int kWideFmt<Q41Traits> = 14;

}  // namespace
}  // namespace strata::kernels

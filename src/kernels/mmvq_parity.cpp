// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/kernels/mmvq_parity.cpp - native_mmvq, the decode's one quantized matrix-vector entry, for every type it takes,
// against the host (synthetic, no model):
//
//   * coverage: the types native_mmvq_supported names are exactly kTypes below, and every other id 0..63 and the
//     trellis ids 144..149 throw from native_mmvq (no type falls through to another body unnoticed);
//   * each type's product against ggml's to_float of the same blocks times the activations the GPU quantized (both
//     q8_1 rules, quantize_q8_1's Decode and Canon), in double: the body's own arithmetic, within kTol;
//   * past 16 columns (the latent D stage's prompt rows) every column bit for bit as the same column in a call of its
//     own, and the row layouts (kNativeQ6KRows, kNativeQ8Rows) bit for bit as the GGUF-order Q6_K and Q8_0.
//
// The weights are ggml's quantizer's (a flat importance matrix where the type needs one) on normal values; x is
// normal with one large value a column.
#include "strata/artifact/dequant.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "parity_device.hpp"

#include "ggml.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <random>
#include <string>
#include <vector>

namespace {

namespace K = strata::kernels;
namespace P = strata::parity;

// every type native_mmvq takes, by ggml id
const int kTypes[] = {2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 42};
// the body's arithmetic against double on the same int8 activations (measured 1.6e-7 at most, B70 and RTX 4070)
constexpr double kTol = 1e-5;
// IQ1_S (ggml-cuda's vec_dot_iq1_s_q8_1) takes its delta term from the q8_1 block's fp16 sum of the FLOAT inputs, so
// its product is held against W . x (the float input) instead: measured 2.3e-2 (Decode) and 1.1e-1 (Canon, a scale a
// 256 with one large value in it) at most on the B70 and RTX 4070
constexpr double kIq1sTolDecode = 0.05, kIq1sTolCanon = 0.15;
constexpr int kRows = 300, kCols = 2048;   // 300: not a multiple of the rows a work-group takes

struct XorShift32 {
    using result_type = uint32_t;
    uint32_t state;
    static constexpr result_type min() { return 1; }
    static constexpr result_type max() { return 0xFFFFFFFFu; }
    result_type operator()() {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return state;
    }
};
XorShift32& rng() {
    static XorShift32 g{20261125u};
    return g;
}

std::vector<uint8_t> weights(int t, int rows, int cols) {
    const auto gt = (ggml_type) t;
    std::vector<uint8_t> w(ggml_row_size(gt, cols) * (size_t) rows);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> f((size_t) rows * cols), im((size_t) cols, 1.0f);
    for (float& v : f) v = nd(rng());
    const float* imatrix = ggml_quantize_requires_imatrix(gt) ? im.data() : nullptr;
    ggml_quantize_chunk(gt, f.data(), w.data(), 0, rows, cols, imatrix);
    return w;
}

std::vector<float> to_float(int t, const std::vector<uint8_t>& w, int rows, int cols) {
    std::vector<float> f((size_t) rows * cols);
    const size_t rb = ggml_row_size((ggml_type) t, cols);
    for (int r = 0; r < rows; ++r)
        ggml_get_type_traits((ggml_type) t)->to_float(w.data() + (size_t) r * rb, &f[(size_t) r * cols], cols);
    return f;
}

// q8_1 blocks (fp16 d, fp16 sum, 32 int8) back to floats
std::vector<float> dequant_q8_1(const std::vector<uint8_t>& q, size_t n) {
    std::vector<float> x(n);
    for (size_t b = 0; b < n / 32; ++b) {
        ggml_fp16_t h;
        std::memcpy(&h, &q[b * 36], 2);
        const float d = ggml_fp16_to_fp32(h);
        for (int j = 0; j < 32; ++j) x[b * 32 + j] = d * (float) (int8_t) q[b * 36 + 4 + j];
    }
    return x;
}

int g_fail = 0;
void report(const std::string& what, bool ok) {
    std::printf("  %-64s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

void coverage() {
    bool exact = true;
    std::vector<int> ids;
    ids.reserve(70);
    for (int t = 0; t < 64; ++t) ids.push_back(t);
    ids.push_back(142);   // Prism PQ2_0: supported
    ids.push_back(143);   // Prism PTQ1_0: not yet in native_mmvq
    for (int t = 144; t <= 149; ++t) ids.push_back(t);   // the trellis types: iq_kernels.cpp's experts, not GEMV
    for (int t : ids) {
        bool listed = (t == 142);
        for (int u : kTypes) listed = listed || u == t;
        if (K::native_mmvq_supported(t) != listed) {
            std::printf("    type %d: supported %d, listed %d\n", t, (int) K::native_mmvq_supported(t), (int) listed);
            exact = false;
        }
        if (listed) continue;
        bool threw = false;
        try {
            K::native_mmvq(t, &exact, &exact, nullptr, 256, 1, 1, P::stream());   // never launched: it must throw
        } catch (const std::exception&) {
            threw = true;
        }
        if (!threw) {
            std::printf("    type %d: native_mmvq did not throw\n", t);
            exact = false;
        }
    }
    report("coverage: the supported types are the listed ones, others throw", exact);
}

void product(P::Device& dev, int t) {
    const auto w = weights(t, kRows, kCols);
    const auto wf = to_float(t, w, kRows, kCols);
    const uint8_t* dw = dev.upload(w);
    for (int ncols : {1, 3, 16, 20}) {
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> x((size_t) ncols * kCols);
        for (float& v : x) v = nd(rng());
        for (int c = 0; c < ncols; ++c) x[(size_t) c * kCols + (size_t) (17 * (c + 1))] = 40.0f;
        const float* dx = dev.upload(x);
        uint8_t* dxq = dev.alloc<uint8_t>((size_t) ncols * kCols / 32 * 36);
        float* dy = dev.alloc<float>((size_t) ncols * kRows);
        for (const auto rule : {K::Q81Rule::Decode, K::Q81Rule::Canon}) {
            K::quantize_q8_1(dx, dxq, kCols, ncols, rule, P::stream());
            K::native_mmvq(t, dw, dxq, dy, kCols, kRows, ncols, P::stream());
            P::sync();
            std::vector<uint8_t> q((size_t) ncols * kCols / 32 * 36);
            P::copy_out(q.data(), dxq, q.size());
            std::vector<float> y((size_t) ncols * kRows);
            P::copy_out(y.data(), dy, y.size());
            const auto xq = dequant_q8_1(q, x.size());
            const bool iq1s = t == GGML_TYPE_IQ1_S;
            const std::vector<float>& xr = iq1s ? x : xq;
            const double tol = !iq1s ? kTol : rule == K::Q81Rule::Decode ? kIq1sTolDecode : kIq1sTolCanon;
            double num = 0, den = 0;
            bool finite = true;
            for (int c = 0; c < ncols; ++c)
                for (int r = 0; r < kRows; ++r) {
                    double ref = 0;
                    const float* wr = &wf[(size_t) r * kCols];
                    const float* xc = &xr[(size_t) c * kCols];
                    for (int k = 0; k < kCols; ++k) ref += (double) wr[k] * xc[k];
                    const float got = y[(size_t) c * kRows + r];
                    finite = finite && std::isfinite(got);
                    num += std::fabs(got - ref);
                    den += std::fabs(ref);
                }
            const double rel = num / (den + 1e-300);
            char what[96];
            std::snprintf(what, sizeof what, "%-8s %2d columns, %-6s q8_1: rel %.2e", ggml_type_name((ggml_type) t),
                          ncols, rule == K::Q81Rule::Decode ? "Decode" : "Canon", rel);
            report(what, finite && rel < tol);
            if (ncols == 20 && rule == K::Q81Rule::Decode) {   // the columns past 16: each as its own call
                std::vector<float> one((size_t) ncols * kRows);
                for (int c = 0; c < ncols; ++c)
                    K::native_mmvq(t, dw, dxq + (size_t) c * kCols / 32 * 36, dy + (size_t) c * kRows, kCols, kRows, 1,
                                   P::stream());
                P::sync();
                P::copy_out(one.data(), dy, one.size());
                const bool same = std::memcmp(one.data(), y.data(), one.size() * 4) == 0;
                std::snprintf(what, sizeof what, "%-8s 20 columns = 20 calls of 1, bit for bit",
                              ggml_type_name((ggml_type) t));
                report(what, same);
            }
        }
    }
}

// a row layout against its GGUF-order type, bit for bit
void layout(P::Device& dev, int gguf, int rows_type, const char* name) {
    const auto w = weights(gguf, kRows, kCols);
    uint8_t* dw = dev.upload(w);
    std::vector<float> x((size_t) 3 * kCols);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (float& v : x) v = nd(rng());
    const float* dx = dev.upload(x);
    uint8_t* dxq = dev.alloc<uint8_t>((size_t) 3 * kCols / 32 * 36);
    float *da = dev.alloc<float>((size_t) 3 * kRows), *db = dev.alloc<float>((size_t) 3 * kRows);
    K::quantize_q8_1(dx, dxq, kCols, 3, K::Q81Rule::Decode, P::stream());
    K::native_mmvq(gguf, dw, dxq, da, kCols, kRows, 3, P::stream());
    if (rows_type == K::kNativeQ6KRows) K::native_q6_k_to_rows(dw, kCols, kRows, P::stream());
    else K::native_q8_0_to_rows(dw, kCols, kRows, P::stream());
    K::native_mmvq(rows_type, dw, dxq, db, kCols, kRows, 3, P::stream());
    P::sync();
    std::vector<float> a((size_t) 3 * kRows), b((size_t) 3 * kRows);
    P::copy_out(a.data(), da, a.size());
    P::copy_out(b.data(), db, b.size());
    report(std::string(name) + " = GGUF order, bit for bit", std::memcmp(a.data(), b.data(), a.size() * 4) == 0);
}

// Synthetic PQ2_0 (type 142, group size 128, 34 B/block) against strata::dequantize_pq2_0 in double,
// covering Decode/Canon q8_1, 20-column bitwise equality, and native_mmvq_pair.
void product_pq2_0(P::Device& dev) {
    constexpr int kType = 142;
    constexpr int kQk = 128;
    constexpr size_t kBlockBytes = 34;
    const size_t bpr = (size_t) (kCols / kQk);
    const size_t rb = bpr * kBlockBytes;
    std::vector<uint8_t> w((size_t) kRows * rb);
    std::vector<float> wf((size_t) kRows * kCols);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int r = 0; r < kRows; ++r) {
        for (size_t b = 0; b < bpr; ++b) {
            uint8_t* blk = &w[(size_t) r * rb + b * kBlockBytes];
            const float scale = 0.05f + 0.25f * std::fabs(nd(rng()));
            const ggml_fp16_t d16 = ggml_fp32_to_fp16(scale);
            std::memcpy(blk, &d16, 2);
            for (int i = 0; i < 32; ++i) {
                uint8_t packed = 0;
                for (int s = 0; s < 4; ++s) {
                    const uint32_t rv = rng()();
                    // Mix ternary {0,1,2} with occasional code 3 (+2) to cover the full 2-bit codec
                    const uint8_t code = (uint8_t) ((rv % 10u == 0u) ? 3u : (rv % 3u));
                    packed |= (uint8_t) (code << (2 * s));
                }
                blk[2 + i] = packed;
            }
            strata::dequantize_pq2_0(blk, &wf[(size_t) r * kCols + b * kQk]);
        }
    }
    const uint8_t* dw = dev.upload(w);
    for (int ncols : {1, 3, 16, 20}) {
        std::vector<float> x((size_t) ncols * kCols);
        for (float& v : x) v = nd(rng());
        for (int c = 0; c < ncols; ++c) x[(size_t) c * kCols + (size_t) (17 * (c + 1))] = 40.0f;
        const float* dx = dev.upload(x);
        uint8_t* dxq = dev.alloc<uint8_t>((size_t) ncols * kCols / 32 * 36);
        float* dy = dev.alloc<float>((size_t) ncols * kRows);
        for (const auto rule : {K::Q81Rule::Decode, K::Q81Rule::Canon}) {
            K::quantize_q8_1(dx, dxq, kCols, ncols, rule, P::stream());
            K::native_mmvq(kType, dw, dxq, dy, kCols, kRows, ncols, P::stream());
            P::sync();
            std::vector<uint8_t> q((size_t) ncols * kCols / 32 * 36);
            P::copy_out(q.data(), dxq, q.size());
            std::vector<float> y((size_t) ncols * kRows);
            P::copy_out(y.data(), dy, y.size());
            const auto xq = dequant_q8_1(q, x.size());
            double num = 0, den = 0;
            bool finite = true;
            for (int c = 0; c < ncols; ++c)
                for (int r = 0; r < kRows; ++r) {
                    double ref = 0;
                    const float* wr = &wf[(size_t) r * kCols];
                    const float* xc = &xq[(size_t) c * kCols];
                    for (int k = 0; k < kCols; ++k) ref += (double) wr[k] * xc[k];
                    const float got = y[(size_t) c * kRows + r];
                    finite = finite && std::isfinite(got);
                    num += std::fabs(got - ref);
                    den += std::fabs(ref);
                }
            const double rel = num / (den + 1e-300);
            char what[96];
            std::snprintf(what, sizeof what, "%-8s %2d columns, %-6s q8_1: rel %.2e", "pq2_0",
                          ncols, rule == K::Q81Rule::Decode ? "Decode" : "Canon", rel);
            report(what, finite && rel < kTol);
            if (ncols == 20 && rule == K::Q81Rule::Decode) {
                std::vector<float> one((size_t) ncols * kRows);
                for (int c = 0; c < ncols; ++c)
                    K::native_mmvq(kType, dw, dxq + (size_t) c * kCols / 32 * 36, dy + (size_t) c * kRows, kCols, kRows,
                                   1, P::stream());
                P::sync();
                P::copy_out(one.data(), dy, one.size());
                report("pq2_0    20 columns = 20 calls of 1, bit for bit",
                       std::memcmp(one.data(), y.data(), one.size() * 4) == 0);
            }
        }
    }
    // Verify native_mmvq_pair(142, ...) matches two single calls bit for bit when row layout applies.
    std::vector<uint8_t> w2 = w;
    for (size_t i = 0; i < w2.size(); i += 34) w2[i + 2] ^= 0x55u;
    const uint8_t* dw2 = dev.upload(w2);
    std::vector<float> x((size_t) 3 * kCols);
    for (float& v : x) v = nd(rng());
    const float* dx = dev.upload(x);
    uint8_t* dxq = dev.alloc<uint8_t>((size_t) 3 * kCols / 32 * 36);
    float* dy1 = dev.alloc<float>((size_t) 3 * kRows);
    float* dy2 = dev.alloc<float>((size_t) 3 * kRows);
    float* dp1 = dev.alloc<float>((size_t) 3 * kRows);
    float* dp2 = dev.alloc<float>((size_t) 3 * kRows);
    K::quantize_q8_1(dx, dxq, kCols, 3, K::Q81Rule::Decode, P::stream());
    K::native_mmvq(kType, dw, dxq, dy1, kCols, kRows, 3, P::stream());
    K::native_mmvq(kType, dw2, dxq, dy2, kCols, kRows, 3, P::stream());
    const bool paired = K::native_mmvq_pair(kType, dw, dw2, dxq, dp1, dp2, kCols, kRows, 3, P::stream());
    P::sync();
    bool pair_ok = true;
    if (paired) {
        std::vector<float> a1((size_t) 3 * kRows), a2((size_t) 3 * kRows), b1((size_t) 3 * kRows), b2((size_t) 3 * kRows);
        P::copy_out(a1.data(), dy1, a1.size());
        P::copy_out(a2.data(), dy2, a2.size());
        P::copy_out(b1.data(), dp1, b1.size());
        P::copy_out(b2.data(), dp2, b2.size());
        pair_ok = std::memcmp(a1.data(), b1.data(), a1.size() * 4) == 0 &&
                  std::memcmp(a2.data(), b2.data(), a2.size() * 4) == 0;
    }
    report(paired ? "pq2_0    native_mmvq_pair = two calls, bit for bit"
                  : "pq2_0    native_mmvq_pair skipped (work-group layout)", pair_ok);
}

}  // namespace

int main() try {
    P::Device dev;
    coverage();
    for (int t : kTypes) product(dev, t);
    product_pq2_0(dev);
    layout(dev, 14, K::kNativeQ6KRows, "kNativeQ6KRows");
    layout(dev, 8, K::kNativeQ8Rows, "kNativeQ8Rows");
    std::printf("mmvq_parity: %d failures\n", g_fail);
    return g_fail ? 1 : 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "mmvq_parity: %s\n", e.what());
    return 1;
}

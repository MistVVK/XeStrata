// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/kernels/iq_mmq_parity.cpp - the prompt's int8 expert products (iq_mmq.hpp) in the form this GPU takes (Intel's
// XMX, NVIDIA's tensor cores, AMD's WMMA, or dp4a) against the host: the activations as the device quantized them,
// the weights dequantized by ggml (to_float), multiplied in double.
//
//     build/iq_mmq_parity --selftest
//     build/iq_mmq_parity --bench      the int8 and the FP16 form of a layer's experts, timed (not in CTest)
//     build/iq_mmq_parity --forms      the products alone: int8 and RDNA's FP16 form, the SwiGLU in the kernel or not
//
// A type for each way the products read scales: a scale per 32 (Q8_0, at a K with a tail past the step; IQ3_XXS), a
// scale per 16 (IQ2_XS) and a min term (Q4_K); each over three experts of 5, 40 and 17 rows and one of 70 (the tile
// shapes of 16, 32 and 64 rows).  The weights are random block bytes with a sane d: every bit pattern of the grid
// indices and signs is a valid block.  Exit 77 (skipped) where the GPU runs neither form.
//
// The fixed-point forms (iq_mmq_fx: the gate/up's i-quants and Q2_0, the down's IQ4_NL and Q2_0) against the CPU's
// canonical rows (canon_expert.hpp, iq256_canon_rows), every bit: the activations' int8 values and fp16 scales the two
// quantized, and each output.  The rows' 256s at scales 2^-6 to 2^6, a row of zeros among them, so the rows' tops and
// the blocks' shifts both ways are taken.
#include "strata/kernels/canon_math.hpp"
#include "strata/kernels/cpu/canon_expert.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/iq_avx2.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/kernels/iq_mmq.hpp"
#include "strata/kernels/swiglu_clamp.hpp"
#include "strata/kernels/expert_act.hpp"
#include "strata/quant/sk_codecs.hpp"
#include "strata/kernels/xmx_gemm.hpp"
#include "parity_device.hpp"

#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <exception>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace {

namespace P = strata::parity;

// A fixed sequence (a std engine seeded with a constant draws a lint warning).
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
    static XorShift32 g{20261013u};
    return g;
}

// Rows of `cols` values of type t: ggml's quantizer where it needs no importance matrix, else random block bytes whose
// fp16 scales (the block's first two bytes, and Q4_K's next two) are set to small positive values.
std::vector<uint8_t> weights(ggml_type t, int64_t rows, int64_t cols) {
    const size_t rb = ggml_row_size(t, cols);
    std::vector<uint8_t> w(rb * (size_t) rows);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    if (!ggml_quantize_requires_imatrix(t) && t != GGML_TYPE_IQ3_XXS) {
        std::vector<float> f((size_t) (rows * cols));
        for (float& v : f) v = u(rng());
        ggml_quantize_chunk(t, f.data(), w.data(), 0, rows, cols, nullptr);
        return w;
    }
    std::uniform_int_distribution<int> byte(0, 255);
    for (uint8_t& b : w) b = (uint8_t) byte(rng());
    const size_t bs = ggml_type_size(t);
    std::uniform_real_distribution<float> d(0.002f, 0.02f);
    for (size_t at = 0; at < w.size(); at += bs) {
        const ggml_fp16_t h = ggml_fp32_to_fp16(d(rng()));
        std::memcpy(&w[at], &h, 2);
    }
    return w;
}

// A reader of other weights (.strata's): its type `mt`, an expert's bytes (`make`) and their values on the host (`deq`,
// N x K floats), `name` for the line.
struct Reader {
    int mt = -1;
    std::function<std::vector<uint8_t>()> make;
    std::function<void(const uint8_t*, float*)> deq;
    const char* name = nullptr;
};

int check(ggml_type t, int64_t N, int64_t K, const std::vector<int32_t>& counts, const Reader& rd = {}) {
    const int mt = rd.mt >= 0 ? rd.mt : (int) t;
    const char* name = rd.name != nullptr ? rd.name : ggml_type_name(t);
    sycl::queue& q = strata::core::Runtime::get().compute();
    const int n = (int) counts.size();
    std::vector<int32_t> bounds(1, 0);
    int64_t max_rows = 0;
    for (int32_t c : counts) {
        bounds.push_back(bounds.back() + c);
        max_rows = std::max<int64_t>(max_rows, c);
    }
    const int64_t R = bounds.back();
    std::vector<std::vector<uint8_t>> w;
    std::vector<uint8_t> all;
    for (int e = 0; e < n; ++e) {
        w.push_back(rd.make ? rd.make() : weights(t, N, K));
        all.insert(all.end(), w.back().begin(), w.back().end());
    }
    std::vector<float> x((size_t) (R * K));
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (float& v : x) v = nd(rng());
    std::vector<int32_t> ids((size_t) R);
    for (int64_t i = 0; i < R; ++i) ids[(size_t) i] = (int32_t) i;

    P::Device dev;
    const size_t xq_bytes = strata::kernels::iq_mmq_act_bytes(R, K);
    float* dx = dev.upload(x);
    uint8_t* dw = dev.upload(all);
    int32_t* db = dev.upload(bounds);
    int32_t* di = dev.upload(ids);
    uint8_t* dxq = dev.alloc<uint8_t>(xq_bytes);
    float* dy = dev.alloc<float>((size_t) (R * N));
    strata::kernels::iq_mmq_quantize(q, dx, nullptr, dxq, K, K, R, strata::kernels::iq_mmq_type_sums(mt)).wait();
    strata::kernels::iq_mmq_grouped(q, mt, dw, w[0].size(), N, K, n, dxq, R, db, max_rows, di, dy, N).wait();
    std::vector<uint8_t> xq(xq_bytes);
    std::vector<float> y((size_t) (R * N));
    P::copy_out(xq.data(), dxq, xq_bytes);
    P::copy_out(y.data(), dy, y.size());
    const auto* x8 = reinterpret_cast<const int8_t*>(xq.data());
    const auto* xs = reinterpret_cast<const float*>(xq.data() + R * K);

    // The Mul rule's int8 values must be ggml's, bit for bit.  The product check below reads the device's own
    // activations, so it cannot see the int8 values change: IGC contracting x * id into round's add would still pass
    // it.  Take d from the device (Mul::scale's output) and apply Mul::inv to it: 1 / d is computed on the host, but
    // -foffload-fp32-prec-div on strata_sycl and the device link gives the device's 1 / d the same rounded value.
    // Only round(x * id) is compared: the host transcription of ggml's rule, round away from zero.
    long long qbad = 0;
    for (int64_t r = 0; r < R; ++r)
        for (int64_t b = 0; b < K / 32; ++b) {
            const float d = xs[(size_t) (r * (K / 32) + b)], id = d != 0.0f ? 1.0f / d : 0.0f;
            for (int j = 0; j < 32; ++j) {
                const int8_t q = (int8_t) (int) std::round(x[(size_t) (r * K + b * 32 + j)] * id);
                if (x8[(size_t) (r * K + b * 32 + j)] != q) ++qbad;
            }
        }
    if (qbad) {
        std::printf("  %-8s K %4lld: Mul int8 values: %lld differ  *** FAIL ***\n", name,
                    (long long) K, qbad);
        return 1;
    }

    // the reference: the device's int8 activations times their scales, the weights through ggml's dequantizer
    const ggml_type_traits* tr = ggml_get_type_traits(t);
    std::vector<float> wf((size_t) (N * K));
    double worst = 0.0, scale = 0.0;
    for (int e = 0; e < n; ++e) {
        if (rd.deq) rd.deq(w[(size_t) e].data(), wf.data());
        else
            for (int64_t o = 0; o < N; ++o) tr->to_float(w[(size_t) e].data() + (size_t) o * ggml_row_size(t, K), &wf[(size_t) (o * K)], K);
        for (int64_t r = bounds[(size_t) e]; r < bounds[(size_t) e + 1]; ++r)
            for (int64_t o = 0; o < N; ++o) {
                double s = 0.0;
                for (int64_t k = 0; k < K; ++k)
                    s += (double) x8[r * K + k] * xs[r * (K / 32) + k / 32] * wf[(size_t) (o * K + k)];
                worst = std::max(worst, std::fabs(s - y[(size_t) (r * N + o)]));
                scale = std::max(scale, std::fabs(s));
            }
    }
    const double rel = worst / std::max(scale, 1e-30);
    const bool ok = rel < 1e-4 && std::isfinite(rel);
    std::printf("  %-8s K %4lld, %d experts of up to %3lld rows: rel %.2e  %s\n", name, (long long) K, n,
                (long long) max_rows, rel, ok ? "ok" : "*** FAIL ***");
    return ok ? 0 : 1;
}

// The fixed-point products of type t (iq_mmq_fx) on canonical activations against the CPU's canonical rows, bit for
// bit: K a multiple of 512 (canon_layer's), the rows one at a time and eight at a time on the CPU
int check_fx(ggml_type t, int64_t N, int64_t K, const std::vector<int32_t>& counts) {
    namespace k = strata::kernels;
    namespace cpu = strata::kernels::cpu;
    sycl::queue& q = strata::core::Runtime::get().compute();
    const int n = (int) counts.size();
    std::vector<int32_t> bounds(1, 0);
    int64_t max_rows = 0;
    for (int32_t c : counts) {
        bounds.push_back(bounds.back() + c);
        max_rows = std::max<int64_t>(max_rows, c);
    }
    const int64_t R = bounds.back();
    std::vector<std::vector<uint8_t>> w;
    std::vector<uint8_t> all;
    for (int e = 0; e < n; ++e) {
        w.push_back(weights(t, N, K));
        all.insert(all.end(), w.back().begin(), w.back().end());
    }
    std::vector<float> x((size_t) (R * K));
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int64_t r = 0; r < R; ++r)
        for (int64_t i = 0; i < K; ++i) {
            const int g = (int) ((r + i / 256) % 5) * 3 - 6;   // each 256 at 2^-6 .. 2^6 (its scale an fp16 normal)
            x[(size_t) (r * K + i)] = r == 3 ? 0.0f : std::ldexp(nd(rng()), g);
        }
    std::vector<int32_t> ids((size_t) R);
    for (int64_t i = 0; i < R; ++i) ids[(size_t) i] = (int32_t) i;

    P::Device dev;
    const size_t xq_bytes = k::iq_mmq_act_bytes(R, K);
    float* dx = dev.upload(x);
    uint8_t* dw = dev.upload(all);
    int32_t* db = dev.upload(bounds);
    int32_t* di = dev.upload(ids);
    uint8_t* dxq = dev.alloc<uint8_t>(xq_bytes);
    float* dy = dev.alloc<float>((size_t) (R * N));
    k::iq_mmq_quantize(q, dx, nullptr, dxq, K, K, R, false, false, 256).wait();
    k::iq_mmq_grouped(q, k::iq_mmq_fx((int) t), dw, w[0].size(), N, K, n, dxq, R, db, max_rows, di, dy, N).wait();
    std::vector<uint8_t> xq(xq_bytes);
    std::vector<float> y((size_t) (R * N));
    P::copy_out(xq.data(), dxq, xq_bytes);
    P::copy_out(y.data(), dy, y.size());

    // the CPU's: canon_quant's form (the scales of the 256s, the sums of the 32s, the values from a 64-byte boundary)
    const size_t qs_off = (size_t) (((K / 256) * 4 + (K / 32) * 4 + 63) / 64 * 64);
    std::vector<std::vector<uint8_t>> act((size_t) R, std::vector<uint8_t>(qs_off + (size_t) K + 64));
    const auto* gx8 = reinterpret_cast<const int8_t*>(xq.data());
    const auto* gxs = reinterpret_cast<const float*>(xq.data() + R * K);
    size_t act_diff = 0;
    for (int64_t r = 0; r < R; ++r) {
        uint8_t* a = act[(size_t) r].data();
        cpu::canon_quant(x.data() + r * K, K, 256, a);
        const auto* ds = reinterpret_cast<const float*>(a);
        const auto* v = reinterpret_cast<const int8_t*>(a + qs_off);
        for (int64_t i = 0; i < K; ++i) act_diff += v[i] != gx8[r * K + i];
        for (int64_t b = 0; b < K / 32; ++b) act_diff += std::memcmp(&ds[b / 8], &gxs[r * (K / 32) + b], 4) != 0;  // NOLINT(bugprone-suspicious-memory-comparison): bit-exact
    }
    size_t diff1 = 0, diff8 = 0;
    std::vector<float> yc((size_t) N), yc8((size_t) (8 * N));
    for (int e = 0; e < n; ++e) {
        const uint8_t* we = w[(size_t) e].data();
        const size_t rb = ggml_row_size(t, K);
        for (int64_t r0 = bounds[(size_t) e]; r0 < bounds[(size_t) e + 1]; r0 += 8) {
            const int nt = (int) std::min<int64_t>(8, bounds[(size_t) e + 1] - r0);
            const int8_t* xv[8];
            const float* xd[8];
            float* out8[8];
            for (int j = 0; j < nt; ++j) {
                const uint8_t* a = act[(size_t) (r0 + j)].data();
                xv[j] = reinterpret_cast<const int8_t*>(a + qs_off);
                xd[j] = reinterpret_cast<const float*>(a);
                out8[j] = yc8.data() + (size_t) j * (size_t) N;
            }
            cpu::iq256_canon_rows((int) t, we, rb, (int) K, xv, xd, nt, out8, 0, (int) N);
            for (int j = 0; j < nt; ++j) {
                float* out1[1] = {yc.data()};
                cpu::iq256_canon_rows((int) t, we, rb, (int) K, &xv[j], &xd[j], 1, out1, 0, (int) N);
                const float* g = y.data() + (r0 + j) * N;
                for (int64_t o = 0; o < N; ++o) {
                    diff1 += std::memcmp(&yc[(size_t) o], &g[o], 4) != 0;  // NOLINT(bugprone-suspicious-memory-comparison): bit-exact
                    diff8 += std::memcmp(&yc8[(size_t) j * (size_t) N + (size_t) o], &g[o], 4) != 0;  // NOLINT(bugprone-suspicious-memory-comparison): bit-exact
                }
            }
        }
    }
    const bool ok = act_diff == 0 && diff1 == 0 && diff8 == 0;
    std::printf("  %-8s fixed-point, K %4lld, %d experts of up to %3lld rows: activations %zu differ, outputs %zu (1 a "
                "call) and %zu (8 a call) of %lld differ  %s\n",
                ggml_type_name(t), (long long) K, n, (long long) max_rows, act_diff, diff1, diff8, (long long) R * N,
                ok ? "ok" : "*** FAIL ***");
    return ok ? 0 : 1;
}

// The fixed-point down products of type t (IQ4_NL, Q2_0: a scale for each 32 of the activations) against the CPU's
// canonical down rows (native_down_rows on a canonical layer's blob), bit for bit: the activations' scales and each
// output
int check_fx_down(ggml_type t, int64_t N, int64_t K, const std::vector<int32_t>& counts) {
    namespace k = strata::kernels;
    namespace cpu = strata::kernels::cpu;
    sycl::queue& q = strata::core::Runtime::get().compute();
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt((int) GGML_TYPE_IQ3_XXS, (int) t, N, K, f, err) || !cpu::canon_layer(f)) {
        std::printf("  %-8s fixed-point down: no canonical layer of %lld x %lld (%s)  *** FAIL ***\n",
                    ggml_type_name(t), (long long) N, (long long) K, err.c_str());
        return 1;
    }
    const int n = (int) counts.size();
    std::vector<int32_t> bounds(1, 0);
    int64_t max_rows = 0;
    for (int32_t c : counts) {
        bounds.push_back(bounds.back() + c);
        max_rows = std::max<int64_t>(max_rows, c);
    }
    const int64_t R = bounds.back();
    std::vector<std::vector<uint8_t>> w;
    std::vector<uint8_t> all;
    for (int e = 0; e < n; ++e) {
        w.push_back(weights(t, N, K));
        all.insert(all.end(), w.back().begin(), w.back().end());
    }
    std::vector<float> h((size_t) (R * K));
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int64_t r = 0; r < R; ++r)
        for (int64_t i = 0; i < K; ++i) {
            const int g = (int) ((r + i / 32) % 5) * 3 - 6;   // each 32 at 2^-6 .. 2^6 (its scale an fp16 normal)
            h[(size_t) (r * K + i)] = r == 3 ? 0.0f : std::ldexp(nd(rng()), g);
        }
    std::vector<int32_t> ids((size_t) R);
    for (int64_t i = 0; i < R; ++i) ids[(size_t) i] = (int32_t) i;

    P::Device dev;
    const size_t xq_bytes = k::iq_mmq_act_bytes(R, K);
    float* dh = dev.upload(h);
    uint8_t* dw = dev.upload(all);
    int32_t* db = dev.upload(bounds);
    int32_t* di = dev.upload(ids);
    uint8_t* dxq = dev.alloc<uint8_t>(xq_bytes);
    float* dy = dev.alloc<float>((size_t) (R * N));
    k::iq_mmq_quantize(q, dh, nullptr, dxq, K, K, R, false, false, 32).wait();
    k::iq_mmq_grouped(q, k::iq_mmq_fx((int) t), dw, w[0].size(), N, K, n, dxq, R, db, max_rows, di, dy, N).wait();
    std::vector<uint8_t> xq(xq_bytes);
    std::vector<float> y((size_t) (R * N));
    P::copy_out(xq.data(), dxq, xq_bytes);
    P::copy_out(y.data(), dy, y.size());

    struct alignas(64) HBuf { uint8_t bytes[cpu::kNativeHBytes]; };
    std::vector<HBuf> act((size_t) R);
    const auto* gxs = reinterpret_cast<const float*>(xq.data() + R * K);
    size_t scale_diff = 0;
    for (int64_t r = 0; r < R; ++r) {
        cpu::native_quant_h(f, h.data() + r * K, act[(size_t) r].bytes);
        const auto* ds = reinterpret_cast<const float*>(act[(size_t) r].bytes);   // canon_quant's: the scales first
        for (int64_t b = 0; b < K / 32; ++b) scale_diff += std::memcmp(&ds[b], &gxs[r * (K / 32) + b], 4) != 0;  // NOLINT(bugprone-suspicious-memory-comparison): bit-exact
    }
    std::vector<uint8_t> blob(f.bytes, 0);
    size_t diff = 0;
    std::vector<float> yc((size_t) (8 * N));
    for (int e = 0; e < n; ++e) {
        std::memcpy(blob.data() + f.down_off, w[(size_t) e].data(), w[(size_t) e].size());
        for (int64_t r0 = bounds[(size_t) e]; r0 < bounds[(size_t) e + 1]; r0 += 8) {
            const int nt = (int) std::min<int64_t>(8, bounds[(size_t) e + 1] - r0);
            const void* hq[8];
            float* out[8];
            for (int j = 0; j < nt; ++j) {
                hq[j] = act[(size_t) (r0 + j)].bytes;
                out[j] = yc.data() + (size_t) j * (size_t) N;
            }
            cpu::native_down_rows(f, blob.data(), hq, nt, out, 0, (int) N);
            for (int j = 0; j < nt; ++j)
                for (int64_t o = 0; o < N; ++o)
                    diff += std::memcmp(&yc[(size_t) j * (size_t) N + (size_t) o], &y[(size_t) ((r0 + j) * N + o)],  // NOLINT(bugprone-suspicious-memory-comparison): bit-exact
                                        4) != 0;
        }
    }
    const bool ok = scale_diff == 0 && diff == 0;
    std::printf("  %-8s fixed-point down, K %4lld, %d experts of up to %3lld rows: scales %zu differ, outputs %zu of "
                "%lld differ  %s\n",
                ggml_type_name(t), (long long) K, n, (long long) max_rows, scale_diff, diff, (long long) R * N,
                ok ? "ok" : "*** FAIL ***");
    return ok ? 0 : 1;
}

// Q2_0's fixed-point gate and up products against the CPU's canonical gate/up rows (native_gu_rows, which give their
// SwiGLU): the GPU's two products through canon_math.hpp's SwiGLU on the host, every bit
int check_fx_q20_gu(int64_t N, int64_t FF, const std::vector<int32_t>& counts) {
    namespace k = strata::kernels;
    namespace cpu = strata::kernels::cpu;
    const ggml_type t = (ggml_type) 42;
    sycl::queue& q = strata::core::Runtime::get().compute();
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(42, (int) GGML_TYPE_IQ4_NL, N, FF, f, err) || !cpu::canon_layer(f)) {
        std::printf("  q2_0 fixed-point gate/up: no canonical layer (%s)  *** FAIL ***\n", err.c_str());
        return 1;
    }
    const int n = (int) counts.size();
    std::vector<int32_t> bounds(1, 0);
    int64_t max_rows = 0;
    for (int32_t c : counts) {
        bounds.push_back(bounds.back() + c);
        max_rows = std::max<int64_t>(max_rows, c);
    }
    const int64_t R = bounds.back();
    std::vector<std::vector<uint8_t>> blobs;   // each expert's gate rows then up rows (FF each), then zeros
    std::vector<uint8_t> all;
    for (int e = 0; e < n; ++e) {
        std::vector<uint8_t> g = weights(t, 2 * FF, N), b(f.bytes, 0);
        std::memcpy(b.data(), g.data(), g.size());
        blobs.push_back(b);
        all.insert(all.end(), g.begin(), g.end());
    }
    std::vector<float> x((size_t) (R * N));
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int64_t r = 0; r < R; ++r)
        for (int64_t i = 0; i < N; ++i) {
            const int g = (int) ((r + i / 256) % 5) * 3 - 6;
            x[(size_t) (r * N + i)] = r == 3 ? 0.0f : std::ldexp(nd(rng()), g);
        }
    std::vector<int32_t> ids((size_t) R);
    for (int64_t i = 0; i < R; ++i) ids[(size_t) i] = (int32_t) i;
    P::Device dev;
    const size_t xq_bytes = k::iq_mmq_act_bytes(R, N);
    float* dx = dev.upload(x);
    uint8_t* dw = dev.upload(all);
    int32_t* db = dev.upload(bounds);
    int32_t* di = dev.upload(ids);
    uint8_t* dxq = dev.alloc<uint8_t>(xq_bytes);
    float* dy = dev.alloc<float>((size_t) (R * 2 * FF));
    k::iq_mmq_quantize(q, dx, nullptr, dxq, N, N, R, false, false, 256).wait();
    k::iq_mmq_grouped(q, k::iq_mmq_fx(42), dw, all.size() / (size_t) n, 2 * FF, N, n, dxq, R, db, max_rows, di, dy,
                      2 * FF).wait();
    std::vector<float> y((size_t) (R * 2 * FF));
    P::copy_out(y.data(), dy, y.size());

    std::vector<cpu::NativeAct> act((size_t) R);
    for (int64_t r = 0; r < R; ++r) cpu::native_quant_act(f, x.data() + r * N, act[(size_t) r].bytes);
    size_t diff = 0;
    std::vector<float> ff((size_t) (8 * FF));
    for (int e = 0; e < n; ++e)
        for (int64_t r0 = bounds[(size_t) e]; r0 < bounds[(size_t) e + 1]; r0 += 8) {
            const int nt = (int) std::min<int64_t>(8, bounds[(size_t) e + 1] - r0);
            const void* a[8];
            float* out[8];
            for (int j = 0; j < nt; ++j) {
                a[j] = act[(size_t) (r0 + j)].bytes;
                out[j] = ff.data() + (size_t) j * (size_t) FF;
            }
            cpu::native_gu_rows(f, blobs[(size_t) e].data(), a, nt, out, 0, (int) FF);
            for (int j = 0; j < nt; ++j)
                for (int64_t o = 0; o < FF; ++o) {
                    const float* g = y.data() + (r0 + j) * 2 * FF;
                    const float h = strata::kernels::canon::silu_mul(g[o], g[FF + o]);
                    diff += std::memcmp(&ff[(size_t) j * (size_t) FF + (size_t) o], &h, 4) != 0;  // NOLINT(bugprone-suspicious-memory-comparison): bit-exact
                }
        }
    const bool ok = diff == 0;
    std::printf("  q2_0     fixed-point gate/up, K %4lld, %d experts of up to %3lld rows: SwiGLU %zu of %lld differ"
                "  %s\n",
                (long long) N, n, (long long) max_rows, diff, (long long) R * FF, ok ? "ok" : "*** FAIL ***");
    return ok ? 0 : 1;
}

// One expert's few rows with K in parts (the parts' buffer reserved, as the plain models' prompt reserves it): each
// part's sums and the pass adding them, against the same reference
int split_parts(ggml_type t, int64_t N, int64_t K, int32_t rows) {
    sycl::queue& q = strata::core::Runtime::get().compute();
    if (!strata::kernels::iq_mmq_split_reserve(q, strata::kernels::iq_mmq_split_floats(rows, N))) {
        std::printf("  %-8s the parts' buffer: no room (skipped)\n", ggml_type_name(t));
        return 0;
    }
    std::printf("  K in parts:\n");
    return check(t, N, K, {rows});
}

// .strata's readers (U6) against quant/sk_codecs.cpp's host decode: S_K rows (random codes, D and the sub-groups' u
// set), the same in pairs (K % 256 == 128, rows 2r and 2r + 1 one stream), and Q8_ROW rows (random int8, a scale each).
int check_strata(int code, bool paired, int64_t N, int64_t K, const std::vector<int32_t>& counts) {
    namespace sk = strata::quant::sk;
    namespace k = strata::kernels;
    const auto c = (sk::SkCode) code;
    const size_t sbb = sk::superblock_bytes(c), bytes = (size_t) N * K / 256 * sbb;
    Reader rd;
    rd.mt = (paired ? k::kStrataSkPaired : k::kStrataSk) + code;
    static char name[32];
    std::snprintf(name, sizeof name, "S%d_K%s", code, paired ? " pairs" : "");
    rd.name = name;
    rd.make = [=] {
        std::vector<uint8_t> w(bytes);
        std::uniform_int_distribution<int> byte(0, 255);
        std::uniform_real_distribution<float> d(0.002f, 0.02f);
        for (uint8_t& b : w) b = (uint8_t) byte(rng());
        for (size_t at = 0; at < w.size(); at += sbb) {
            const ggml_fp16_t h = ggml_fp32_to_fp16(d(rng()));
            std::memcpy(&w[at], &h, 2);
        }
        return w;
    };
    rd.deq = [=](const uint8_t* w, float* out) {
        const size_t rb = (size_t) K / 256 * sbb, pb = (size_t) (2 * K / 256) * sbb;   // a row's bytes, a pair's
        for (int64_t r = 0; r < N; r += paired ? 2 : 1) {
            if (paired) sk::dequant_paired2_sk_rows(w + (size_t) r / 2 * pb, c, out + r * K, out + (r + 1) * K, (size_t) K);
            else sk::dequant_sk_row(w + (size_t) r * rb, c, out + r * K, (size_t) K);
        }
    };
    return check(GGML_TYPE_Q8_0, N, K, counts, rd);
}
int check_q8row(int64_t N, int64_t K, const std::vector<int32_t>& counts) {
    Reader rd;
    rd.mt = strata::kernels::kStrataQ8Row;
    rd.name = "Q8_ROW";
    rd.make = [=] {
        std::vector<uint8_t> w((size_t) N * (K + 4));
        std::uniform_int_distribution<int> v(-127, 127);
        std::uniform_real_distribution<float> d(0.002f, 0.02f);
        for (int64_t r = 0; r < N; ++r) {
            uint8_t* row = &w[(size_t) r * (K + 4)];
            for (int64_t j = 0; j < K; ++j) row[j] = (uint8_t) (int8_t) v(rng());
            const float sc = d(rng());
            std::memcpy(row + K, &sc, 4);
        }
        return w;
    };
    rd.deq = [=](const uint8_t* w, float* out) {
        for (int64_t r = 0; r < N; ++r) {
            const uint8_t* row = w + (size_t) r * (K + 4);
            float sc;
            std::memcpy(&sc, row + K, 4);
            for (int64_t j = 0; j < K; ++j) out[r * K + j] = (float) (int8_t) row[j] * sc;
        }
    };
    return check(GGML_TYPE_Q8_0, N, K, counts, rd);
}

int check_pq20(int64_t N, int64_t K, const std::vector<int32_t>& counts) {
    Reader rd;
    rd.mt = 142;
    rd.name = "PQ2_0";
    const size_t rb = (size_t) (K / 128) * 34;
    rd.make = [=]() {
        std::vector<uint8_t> w((size_t) N * rb);
        std::uniform_int_distribution<int> byte(0, 255);
        for (uint8_t& b : w) b = (uint8_t) byte(rng());
        std::uniform_real_distribution<float> d(0.002f, 0.02f);
        for (size_t at = 0; at < w.size(); at += 34) {
            const ggml_fp16_t h = ggml_fp32_to_fp16(d(rng()));
            std::memcpy(&w[at], &h, 2);
        }
        return w;
    };
    rd.deq = [=](const uint8_t* w, float* out) {
        for (int64_t r = 0; r < N; ++r)
            strata::kernels::cpu::native_row_to_float(142, w + (size_t) r * rb, out + r * K, K);
    };
    return check(GGML_TYPE_Q8_0, N, K, counts, rd);
}

// The gate/up product with its SwiGLU and rounding in the kernel (iq_mmq_grouped_swiglu) against the three steps
// (iq_mmq_grouped into FP32 rows, the SwiGLU by mmq::swiglu's formula, iq_mmq_quantize for the down's type), every
// byte of the down's activations: the gate/up pairs interleaved and split, the rows reached through a reversed ids
// table less h_row0, a down type with sums (Q4_K) and one with every block twice (Q2_K), and the clamp.
int check_swiglu(ggml_type gt, ggml_type dt, int64_t ff, int64_t K, const std::vector<int32_t>& counts,
                 bool interleaved, float lim, int act = 0) {
    namespace k = strata::kernels;
    sycl::queue& q = strata::core::Runtime::get().compute();
    const int n = (int) counts.size(), N = (int) (2 * ff);
    std::vector<int32_t> bounds(1, 0);
    int64_t max_rows = 0;
    for (int32_t c : counts) {
        bounds.push_back(bounds.back() + c);
        max_rows = std::max<int64_t>(max_rows, c);
    }
    const int64_t R = bounds.back(), h0 = 3;   // h's rows: ids[row] - h0
    std::vector<uint8_t> all;
    for (int e = 0; e < n; ++e) {
        const auto w = weights(gt, N, K);
        all.insert(all.end(), w.begin(), w.end());
    }
    std::vector<float> x((size_t) (R * K));
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (float& v : x) v = nd(rng());
    std::vector<int32_t> ids((size_t) R);
    for (int64_t i = 0; i < R; ++i) ids[(size_t) i] = (int32_t) (h0 + R - 1 - i);
    const bool sums = k::iq_mmq_type_sums((int) dt), dup = k::iq_mmq_type_dup((int) dt);
    const int64_t oc = dup ? 2 * ff : ff;
    const size_t hq_bytes = k::iq_mmq_act_bytes(R, oc);

    P::Device dev;
    float* dx = dev.upload(x);
    uint8_t* dw = dev.upload(all);
    int32_t* db = dev.upload(bounds);
    int32_t* di = dev.upload(ids);
    uint8_t* dxq = dev.alloc<uint8_t>(k::iq_mmq_act_bytes(R, K));
    float* dy = dev.alloc<float>((size_t) ((h0 + R) * N));
    float* dh = dev.alloc<float>((size_t) (R * ff));
    uint8_t* ref = dev.alloc<uint8_t>(hq_bytes);
    uint8_t* fused = dev.alloc<uint8_t>(hq_bytes);
    q.memset(ref, 0, hq_bytes);
    q.memset(fused, 0, hq_bytes).wait();
    k::iq_mmq_quantize(q, dx, nullptr, dxq, K, K, R, k::iq_mmq_type_sums((int) gt)).wait();
    const size_t eb = all.size() / (size_t) n;
    k::IqMmqSwiglu e;
    e.x8 = reinterpret_cast<int8_t*>(fused);
    e.xs = reinterpret_cast<float*>(fused + R * oc);
    e.xu = e.xs + R * (oc / 32);
    e.oc = oc;
    e.rep = dup ? 2 : 1;
    e.sums = sums;
    e.ff = ff;
    e.interleaved = interleaved;
    e.h_row0 = h0;
    e.lim = lim;
    e.act = act;
    const bool took = k::iq_mmq_grouped_swiglu(q, (int) gt, dw, eb, N, K, n, dxq, R, db, max_rows, di, nullptr, 0, R, e);
    q.wait();
    const char* form = act == k::kActSitu ? (interleaved ? "SiTU il." : "SiTU split") : interleaved ? "interleaved" : "split";
    if (!took) {
        std::printf("  SwiGLU %-8s -> %-5s %-11s: the kernel declined (skipped)\n", ggml_type_name(gt), ggml_type_name(dt), form);
        return 0;
    }
    k::iq_mmq_grouped(q, (int) gt, dw, eb, N, K, n, dxq, R, db, max_rows, di, dy, N).wait();
    q.parallel_for(sycl::range<1>((size_t) (R * ff)), [=](sycl::id<1> id) {   // mmq::swiglu's
        const int64_t i = (int64_t) id[0], r = i / ff, c = i % ff;
        const float* row = dy + (h0 + r) * N;
        float g = interleaved ? row[2 * c] : row[c], u = interleaved ? row[2 * c + 1] : row[ff + c];
        if (act == k::kActSitu) {
            dh[i] = k::situ(g, u);
            return;
        }
        k::swiglu_clamp(g, u, lim);
        dh[i] = g / (1.0f + sycl::exp(-g)) * u;
    }).wait();
    k::iq_mmq_quantize(q, dh, nullptr, ref, ff, ff, R, sums, dup).wait();
    std::vector<uint8_t> a(hq_bytes), b(hq_bytes);
    P::copy_out(a.data(), ref, hq_bytes);
    P::copy_out(b.data(), fused, hq_bytes);
    size_t bad = 0;
    for (size_t i = 0; i < hq_bytes; ++i) bad += a[i] != b[i];
    std::printf("  SwiGLU %-8s -> %-5s %-11s ff %4lld, %d experts of up to %3lld rows: %zu of %zu bytes differ  %s\n",
                ggml_type_name(gt), ggml_type_name(dt), form, (long long) ff, n, (long long) max_rows, bad, hq_bytes,
                bad ? "*** FAIL ***" : "ok");
    return bad ? 1 : 0;
}

// --bench: a layer's experts as PlainModel's prompt takes them, 16 experts of r rows each, in the two forms the
// prompt chooses between: int8 (gate and up products, down product: iq_mmq_grouped) and FP16 (the weights
// dequantized, then grouped products: dequant_f16, xmx_gemm_grouped).  The steps both forms share (the routed rows'
// input, the SwiGLU, the down product's input) are left out.  Synthetic weights (any bits time alike), the shapes and
// types of Ornith-1.5 (Q4_K_M, GSQ-RCO 3bit), llm-jp-4.1 Q4_K_M and Qwen3.8's IQ3_XXS pack.
struct Combo {
    const char* name;
    ggml_type gate, up, down;
    int64_t N, FF;
};

double time_us(sycl::queue& q, const std::function<void()>& f) {
    f();
    q.wait();
    f();
    q.wait();
    constexpr int reps = 10, trials = 5;   // the best of 5 means of 10: the GPU's clock and the host's moves
    double best = 1e30;
    for (int t = 0; t < trials; ++t) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; ++i) f();
        q.wait();
        best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps);
    }
    return best;
}

int bench() {
    namespace k = strata::kernels;
    sycl::queue& q = strata::core::Runtime::get().compute();
    void* s = P::stream();
    const bool matrix = k::iq_mmq_usable(q);
    std::printf("iq_mmq_parity --bench: int8 %s, FP16 products %s\n", matrix ? "on the matrix engines" : "by dp4a",
                k::gemm_path(k::XmxType::f16));
    const Combo combos[] = {{"ornith-q4_k_m", GGML_TYPE_Q4_K, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, 2048, 512},
                            {"ornith-3bit", GGML_TYPE_Q3_K, GGML_TYPE_Q2_K, GGML_TYPE_Q2_K, 2048, 512},
                            {"llmjp-q4_k_m", GGML_TYPE_Q4_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_0, 2560, 960},
                            {"qwen-iq2_xs", GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_XS, 2560, 640},
                            {"qwen-iq3_xxs", GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ4_NL, 2560, 640},
                            {"qwen-iq2_xs-q2_0", GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_XS, (ggml_type) 42, 2560, 640}};
    constexpr int G = 16;
    for (const Combo& c : combos) {
        const int64_t N = c.N, FF = c.FF;
        const bool one = c.gate == c.up;   // gate and up as one matrix of 2 FF rows (one product)
        const size_t gb = ggml_row_size(c.gate, N) * (size_t) FF, ub = ggml_row_size(c.up, N) * (size_t) FF;
        const size_t db = ggml_row_size(c.down, FF) * (size_t) N;
        P::Device dev;
        uint8_t* wg = dev.alloc<uint8_t>((gb + ub) * G);   // per expert: gate's rows, then up's
        uint8_t* wd = dev.alloc<uint8_t>(db * G);
        q.memset(wg, 0x11, (gb + ub) * G).wait();
        q.memset(wd, 0x11, db * G).wait();
        uint16_t* dq_gu = dev.alloc<uint16_t>((size_t) G * 2 * (size_t) (FF * N));
        uint16_t* dq_d = dev.alloc<uint16_t>((size_t) (G * N * FF));
        // the fixed-point forms of the gate/up and the down, where they have them
        const int fx = one ? k::iq_mmq_fx((int) c.gate) : 0, fxd = fx != 0 ? k::iq_mmq_fx((int) c.down) : 0;
        if (one) {   // the forms the engine's warming chooses (iq_mmq_choose_forms)
            k::iq_mmq_choose_forms(q, (int) c.gate, 2 * FF, N, G);
            if (fx != 0) k::iq_mmq_choose_forms(q, fx, 2 * FF, N, G);
            if (fxd != 0) k::iq_mmq_choose_forms(q, fxd, N, FF, G);
        } else {
            k::iq_mmq_choose_forms(q, (int) c.gate, FF, N, G);
            k::iq_mmq_choose_forms(q, (int) c.up, FF, N, G);
        }
        k::iq_mmq_choose_forms(q, (int) c.down, N, FF, G);
        for (int64_t r : {8, 16, 32, 64, 128, 256}) {
            const int64_t R = G * r;
            std::vector<int32_t> bounds(G + 1), ids((size_t) R);
            for (int e = 0; e <= G; ++e) bounds[(size_t) e] = (int32_t) (e * r);
            for (int64_t i = 0; i < R; ++i) ids[(size_t) i] = (int32_t) i;
            P::Device io;
            int32_t* db_ = io.upload(bounds);
            int32_t* di = io.upload(ids);
            auto xq_of = [&](ggml_type t, int64_t cols) {   // quantized rows of zeros for type t's products
                const bool dup = k::iq_mmq_type_dup((int) t);
                uint8_t* p = io.alloc<uint8_t>(k::iq_mmq_act_bytes(R, dup ? 2 * cols : cols));
                float* z = io.alloc<float>((size_t) (R * cols));
                q.memset(z, 0, (size_t) (R * cols) * 4).wait();
                k::iq_mmq_quantize(q, z, nullptr, p, cols, cols, R, k::iq_mmq_type_sums((int) t), dup).wait();
                return p;
            };
            const uint8_t *xg = xq_of(c.gate, N), *xu = one ? xg : xq_of(c.up, N), *xh = xq_of(c.down, FF);
            uint8_t *xc = nullptr, *hc = nullptr;   // the fixed-point forms' canonical rows (of zeros)
            if (fx != 0) {
                xc = io.alloc<uint8_t>(k::iq_mmq_act_bytes(R, N));
                hc = io.alloc<uint8_t>(k::iq_mmq_act_bytes(R, FF));
                float* z = io.alloc<float>((size_t) (R * N));
                q.memset(z, 0, (size_t) (R * N) * 4).wait();
                k::iq_mmq_quantize(q, z, nullptr, xc, N, N, R, false, false, 256).wait();
                k::iq_mmq_quantize(q, z, nullptr, hc, FF, FF, R, false, false, 32).wait();
            }
            float* gu = io.alloc<float>((size_t) (R * 2 * FF));
            float* dn = io.alloc<float>((size_t) (R * N));
            uint16_t* x16 = io.alloc<uint16_t>((size_t) (R * N));
            uint16_t* h16 = io.alloc<uint16_t>((size_t) (R * FF));
            q.memset(x16, 0, (size_t) (R * N) * 2).wait();
            q.memset(h16, 0, (size_t) (R * FF) * 2).wait();
            auto cols = [&](ggml_type t, int64_t n) { return k::iq_mmq_type_dup((int) t) ? 2 * n : n; };
            const double us8 = time_us(q, [&] {
                if (one) {
                    k::iq_mmq_grouped(q, (int) c.gate, wg, gb + ub, 2 * FF, cols(c.gate, N), G, xg, R, db_, r, di, gu,
                                      2 * FF);
                } else {
                    k::iq_mmq_grouped(q, (int) c.gate, wg, gb + ub, FF, cols(c.gate, N), G, xg, R, db_, r, di, gu, 2 * FF);
                    k::iq_mmq_grouped(q, (int) c.up, wg + gb, gb + ub, FF, cols(c.up, N), G, xu, R, db_, r, di, gu + FF,
                                      2 * FF);
                }
                k::iq_mmq_grouped(q, (int) c.down, wd, db, N, cols(c.down, FF), G, xh, R, db_, r, di, dn, N);
            });
            const double us16 = time_us(q, [&] {
                for (int e = 0; e < G; ++e) {
                    const uint8_t* b = wg + (size_t) e * (gb + ub);
                    uint16_t* o = dq_gu + (size_t) e * (size_t) (2 * FF * N);
                    k::dequant_f16((int) c.gate, b, 0, FF, N, o, s);
                    k::dequant_f16((int) c.up, b + gb, 0, FF, N, o + FF * N, s);
                    k::dequant_f16((int) c.down, wd + (size_t) e * db, 0, N, FF, dq_d + (size_t) e * (size_t) (N * FF), s);
                }
                k::xmx_gemm_grouped(x16, dq_gu, 2 * FF * N, gu, db_, G, r, 2 * FF, N, s);
                k::xmx_gemm_grouped(h16, dq_d, N * FF, dn, db_, G, r, N, FF, s);
            });
            std::printf("  %-16s %3lld rows an expert: int8 %8.1f us  FP16 %8.1f us  %s", c.name, (long long) r, us8,
                        us16, us8 < us16 ? "int8" : "FP16");
            if (fx != 0) {   // the gate/up and the down apart, int8 against the fixed-point forms
                const double gu8 = time_us(q, [&] {
                    k::iq_mmq_grouped(q, (int) c.gate, wg, gb + ub, 2 * FF, cols(c.gate, N), G, xg, R, db_, r, di, gu,
                                      2 * FF);
                });
                const double gufx = time_us(q, [&] {
                    k::iq_mmq_grouped(q, fx, wg, gb + ub, 2 * FF, N, G, xc, R, db_, r, di, gu, 2 * FF);
                });
                const double d8 = time_us(q, [&] {
                    k::iq_mmq_grouped(q, (int) c.down, wd, db, N, cols(c.down, FF), G, xh, R, db_, r, di, dn, N);
                });
                const double dfx = fxd == 0 ? d8 : time_us(q, [&] {
                    k::iq_mmq_grouped(q, fxd, wd, db, N, FF, G, hc, R, db_, r, di, dn, N);
                });
                std::printf("  fixed-point: gate/up %.1f / %.1f us (%+.1f%%), down %.1f / %.1f us (%+.1f%%)", gufx, gu8,
                            100.0 * (gufx / gu8 - 1.0), dfx, d8, 100.0 * (dfx / d8 - 1.0));
            }
            std::printf("\n");
        }
    }
    return 0;
}

// --forms: a layer's experts (16 of r rows, gate and up one matrix), the products alone, in the forms the prompt
// may take: the int8 kernel (XESTRATA_IQ_MMQ_F16=0 for the run), RDNA's FP16 form (iq_mmq_f16_grouped, where it runs),
// and the gate/up's last step: the three steps (the product into FP32 rows, mmq::swiglu's formula, iq_mmq_quantize)
// against the kernel's own (iq_mmq_grouped_swiglu).  Not in CTest.
int forms() {
    namespace k = strata::kernels;
    sycl::queue& q = strata::core::Runtime::get().compute();
    std::printf("iq_mmq_parity --forms: int8 %s (%s)\n", k::iq_mmq_usable(q) ? "on the matrix engines" : "by dp4a",
                k::iq_mmq_path(q) != nullptr ? k::iq_mmq_path(q) : "-");
    const Combo combos[] = {{"qwen-iq3_xxs", GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ4_NL, 2560, 640},
                            {"qwen-iq2_xs", GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_XS, 2560, 640},
                            {"q36-q4_k", GGML_TYPE_Q4_K, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, 2048, 512}};
    constexpr int G = 16;
    for (const Combo& c : combos) {
        const int64_t N = c.N, FF = c.FF;
        const size_t gub = ggml_row_size(c.gate, N) * (size_t) (2 * FF), db = ggml_row_size(c.down, FF) * (size_t) N;
        P::Device dev;
        uint8_t* wg = dev.alloc<uint8_t>(gub * G);
        uint8_t* wd = dev.alloc<uint8_t>(db * G);
        {   // real blocks, so that the activations' blocks and h are not all zeros
            const auto a = weights(c.gate, 2 * FF, N), b = weights(c.down, N, FF);
            for (int e = 0; e < G; ++e) {
                q.memcpy(wg + (size_t) e * gub, a.data(), gub);
                q.memcpy(wd + (size_t) e * db, b.data(), db);
            }
            q.wait();
        }
        const bool sums = k::iq_mmq_type_sums((int) c.down), dup = k::iq_mmq_type_dup((int) c.down);
        const int64_t oc = dup ? 2 * FF : FF;
        k::iq_mmq_choose_forms(q, (int) c.gate, 2 * FF, N, G);   // the forms the engine's warming chooses
        k::iq_mmq_choose_forms(q, (int) c.down, N, FF, G);
        for (int64_t r : {64, 256, 512, 1024}) {
            const int64_t R = G * r;
            std::vector<int32_t> bounds(G + 1), ids((size_t) R);
            for (int e = 0; e <= G; ++e) bounds[(size_t) e] = (int32_t) (e * r);
            for (int64_t i = 0; i < R; ++i) ids[(size_t) i] = (int32_t) i;
            std::vector<float> x((size_t) (R * N));
            std::normal_distribution<float> nd(0.0f, 1.0f);
            for (float& v : x) v = nd(rng());
            P::Device io;
            int32_t* db_ = io.upload(bounds);
            int32_t* di = io.upload(ids);
            float* dx = io.upload(x);
            uint8_t* xq = io.alloc<uint8_t>(k::iq_mmq_act_bytes(R, N));
            uint8_t* hq = io.alloc<uint8_t>(k::iq_mmq_act_bytes(R, oc));
            float* gu = io.alloc<float>((size_t) (R * 2 * FF));
            float* h = io.alloc<float>((size_t) (R * FF));
            float* dn = io.alloc<float>((size_t) (R * N));
            k::iq_mmq_quantize(q, dx, nullptr, xq, N, N, R, k::iq_mmq_type_sums((int) c.gate)).wait();
            k::IqMmqSwiglu e;
            e.x8 = reinterpret_cast<int8_t*>(hq);
            e.xs = reinterpret_cast<float*>(hq + R * oc);
            e.xu = e.xs + R * (oc / 32);
            e.oc = oc;
            e.rep = dup ? 2 : 1;
            e.sums = sums;
            e.ff = FF;
            const auto three = [&] {
                k::iq_mmq_grouped(q, (int) c.gate, wg, gub, 2 * FF, N, G, xq, R, db_, r, di, gu, 2 * FF);
                const int64_t ff = FF;
                q.parallel_for(sycl::range<1>((size_t) (R * FF)), [=](sycl::id<1> id) {
                    const int64_t i = (int64_t) id[0], rr = i / ff, cc = i % ff;
                    const float g = gu[rr * 2 * ff + cc], u = gu[rr * 2 * ff + ff + cc];
                    h[i] = g / (1.0f + sycl::exp(-g)) * u;
                });
                k::iq_mmq_quantize(q, h, nullptr, hq, FF, FF, R, sums, dup);
            };
            three();
            q.wait();
            const double t3 = time_us(q, three);
            bool took = true;
            const double tf = time_us(q, [&] {
                took = took && k::iq_mmq_grouped_swiglu(q, (int) c.gate, wg, gub, 2 * FF, N, G, xq, R, db_, r, di,
                                                        nullptr, 0, R, e);
            });
            const double g8 = time_us(q, [&] {
                k::iq_mmq_grouped(q, (int) c.gate, wg, gub, 2 * FF, N, G, xq, R, db_, r, di, gu, 2 * FF);
            });
            const double d8 = time_us(q, [&] {
                k::iq_mmq_grouped(q, (int) c.down, wd, db, N, dup ? 2 * FF : FF, G, hq, R, db_, r, di, dn, N);
            });
            double g16 = -1.0, d16 = -1.0;
            if (k::iq_mmq_f16_ok(q, (int) c.gate, 2 * FF, N))
                g16 = time_us(q, [&] {
                    k::iq_mmq_f16_grouped(q, (int) c.gate, wg, gub, 2 * FF, N, G, xq, R, db_, r, di, gu, 2 * FF,
                                          nullptr, 0);
                });
            if (!dup && k::iq_mmq_f16_ok(q, (int) c.down, N, FF))
                d16 = time_us(q, [&] {
                    k::iq_mmq_f16_grouped(q, (int) c.down, wd, db, N, FF, G, hq, R, db_, r, di, dn, N, nullptr, 0);
                });
            std::printf("  %-12s %4lld rows: gate/up int8 %8.1f FP16 %8.1f | down int8 %8.1f FP16 %8.1f | gate/up+SwiGLU+"
                        "rounding 3 steps %8.1f, in the kernel %8.1f us (%+.1f%%)%s\n",
                        c.name, (long long) r, g8, g16, d8, d16, t3, tf, (tf / t3 - 1.0) * 100.0,
                        took ? "" : " (declined)");
        }
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) try {
    // the fixed-point forms' checks and timings compare against the CPU's rows in the fixed-point sums (exact.hpp)
#if defined(_WIN32)
    _putenv_s("XESTRATA_EXACT", "1");
#else
    setenv("XESTRATA_EXACT", "1", 1);
#endif
    if (argc > 1 && std::string(argv[1]) == "--bench") return bench();
    if (argc > 1 && std::string(argv[1]) == "--forms") {
#if defined(_WIN32)
        _putenv_s("XESTRATA_IQ_MMQ_F16", "0");
#else
        setenv("XESTRATA_IQ_MMQ_F16", "0", 1);
#endif
        return forms();
    }
    sycl::queue& q = strata::core::Runtime::get().compute();
    const bool matrix = strata::kernels::iq_mmq_usable(q), dp4a = strata::kernels::iq_mmq_dp4a_usable(q);
    std::printf("iq_mmq_parity: the int8 expert products %s\n",
                matrix ? "on the matrix engines" : dp4a ? "by dp4a" : "(neither form runs here: skipped)");
    if (!matrix && !dp4a) return 77;
    const std::vector<int32_t> three = {5, 40, 17}, one = {70};
    int bad = 0;
    for (const auto& c : {three, one}) {
        bad += check(GGML_TYPE_Q8_0, 128, 160, c);
        bad += check(GGML_TYPE_Q4_0, 128, 160, c);
        bad += check(GGML_TYPE_IQ3_XXS, 128, 512, c);
        bad += check(GGML_TYPE_IQ2_XS, 128, 512, c);
        bad += check(GGML_TYPE_Q4_K, 128, 512, c);
        bad += check(GGML_TYPE_NVFP4, 128, 512, c);   // Edge0's NVFP4 experts: a scale for each 16 values
        if (strata::kernels::cpu::cpu_avx2_ok()) {   // the CPU's rows are AVX2's
            for (const ggml_type t : {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,
                                      GGML_TYPE_IQ2_S})
                bad += check_fx(t, 256, 2560, c);
            bad += check_fx_q20_gu(2560, 640, c);
            for (const ggml_type t : {GGML_TYPE_IQ4_NL, (ggml_type) 42}) bad += check_fx_down(t, 512, 640, c);
        }
    }
    // the latent D/U shapes (Q4_0): U is [N, ELL] a group, D is [G*ELL, N] — large, unlike the small checks above
    bad += check(GGML_TYPE_Q4_0, 2560, 1280, one);
    bad += check(GGML_TYPE_Q4_0, 10240, 2560, one);
    for (const auto& c : {three, one, std::vector<int32_t>{300, 9}})
        for (const bool il : {false, true}) {
            bad += check_swiglu(GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ4_NL, 128, 512, c, il, 0.0f);
            bad += check_swiglu(GGML_TYPE_IQ2_XS, GGML_TYPE_Q4_K, 192, 512, c, il, 0.0f);
            bad += check_swiglu(GGML_TYPE_Q4_K, GGML_TYPE_Q2_K, 128, 256, c, il, 0.0f);
            bad += check_swiglu(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 64, 160, c, il, 2.0f);
            bad += check_swiglu(GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ4_NL, 128, 512, c, il, 0.0f, strata::kernels::kActSitu);
        }
    // .strata's readers (U6): S_K rows of 256s, the same in pairs (Inkling-2-Mini's w2: K 1152), Q8_ROW (K with a tail)
    for (const auto& c : {three, one}) {
        for (const int code : {2, 3, 4, 5, 6, 8}) {
            bad += check_strata(code, false, 128, 512, c);
            bad += check_strata(code, true, 128, 1152, c);
        }
        bad += check_q8row(128, 160, c);
        bad += check_q8row(128, 512, c);
        bad += check_pq20(128, 512, c);
        bad += check_pq20(256, 1024, c);
    }
    // last: the parts' buffer it reserves stays with the queue
    for (const int32_t rows : {16, 64}) {
        bad += split_parts(GGML_TYPE_Q8_0, 256, 2048, rows);
        bad += split_parts(GGML_TYPE_Q4_0, 256, 2048, rows);
        bad += split_parts(GGML_TYPE_Q4_K, 256, 2048, rows);
        bad += split_parts(GGML_TYPE_IQ3_XXS, 256, 2048, rows);
    }
    std::printf(bad ? "FAIL\n" : "PASS\n");
    return bad ? 1 : 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "iq_mmq_parity: %s\n", e.what());
    return 1;
}

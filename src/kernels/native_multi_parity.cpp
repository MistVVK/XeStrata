// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 ruc1j
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/kernels/native_multi_parity.cpp - the multi-token router and the combine, bitwise against their single-token
// contracts (#783 PR-c).
//
//   * native_router_top10_multi against native_router_top10 token by token, for n = 1..19, on plain logits, on
//     logits with exact ties and on logits with NaN (the router maps NaN to -FLT_MAX): ids and weights are compared
//     with memcmp;
//   * native_moe_combine / native_moe_combine_multi (k = 10 and 9, with and without a shared row, an aligned and a
//     misaligned output; upstream's float4 k = 10 kernel measured slower on the B70 and is not here) against a host
//     replay of the documented contract (src/kernels/xe/native_moe.cpp, not CUDA's FMA): every product rounds to
//     F32 and is added in expert order, the shared row once: memcmp.
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/router_top10.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include "parity_device.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

namespace P = strata::parity;

template <typename T> T* up(const std::vector<T>& h) {
    T* p = static_cast<T*>(P::alloc_bytes(h.size() * sizeof(T) + 64));
    P::copy_bytes_in(p, h.data(), h.size() * sizeof(T));
    return p;
}
template <typename T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    P::copy_bytes_out(h.data(), d, n * sizeof(T));
    return h;
}
template <typename T> bool same(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() &&
           std::memcmp(static_cast<const void*>(a.data()), static_cast<const void*>(b.data()), a.size() * sizeof(T)) == 0;
}

}  // namespace

int main() {
    using namespace strata::kernels;
    std::mt19937 rng(783);  // NOLINT(bugprone-random-generator-seed): reproducible fixtures.
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    int bad = 0;
    void* st = P::stream();

    // ---- the multi-token router
    for (int mode = 0; mode < 3; ++mode) {
        const char* names[] = {"random logits", "exact ties", "NaN logits"};
        int mode_bad = 0, cases = 0;
        for (int n = 1; n <= 19; ++n) {
            std::vector<float> lg((size_t) n * 512);
            for (auto& v : lg) v = gauss(rng) * 2.0f;
            if (mode == 1)
                for (float& v : lg) v = (float) (int) (v * 2.0f) * 0.5f;   // coarse: many exact ties
            if (mode == 2)
                for (int t = 0; t < n; ++t) lg[(size_t) t * 512 + (size_t) (rng() % 512)] = std::nanf("");
            float* d_l = up(lg);
            auto* d_i = static_cast<int32_t*>(P::alloc_bytes((size_t) n * 10 * 4));
            auto* d_ir = static_cast<int32_t*>(P::alloc_bytes((size_t) n * 10 * 4));
            auto* d_w = static_cast<float*>(P::alloc_bytes((size_t) n * 10 * 4));
            auto* d_wr = static_cast<float*>(P::alloc_bytes((size_t) n * 10 * 4));
            native_router_top10_multi(d_l, d_i, d_w, n, st);
            for (int t = 0; t < n; ++t) native_router_top10(d_l + (size_t) t * 512, d_ir + (ptrdiff_t) t * 10, d_wr + (ptrdiff_t) t * 10, st);
            P::sync();
            ++cases;
            if (!same(down(d_i, (size_t) n * 10), down(d_ir, (size_t) n * 10)) ||
                !same(down(d_w, (size_t) n * 10), down(d_wr, (size_t) n * 10))) {
                std::printf("    *** native_router_top10_multi n=%d (%s) differs from native_router_top10 ***\n", n, names[mode]);
                ++mode_bad;
            }
        }
        std::printf("  %-52s %s (%d cases)\n", (std::string("router multi == single, ") + names[mode]).c_str(),
                    mode_bad ? "*** NO ***" : "bitwise", cases);
        bad += mode_bad;
    }

    // ---- upstream #1357: a model that does not have 512 experts takes the generic router (the native one reads 512
    // floats a row, so mtp.cpp's per-token call is guarded by n_expert == 512 like its siblings): router_top10 on
    // 256-wide rows picks the host reference's ids in order, with its renormalised softmax weights
    {
        const int n = 3, NE = 256, K = 10;
        std::vector<float> lg((size_t) n * NE);
        for (auto& v : lg) v = gauss(rng) * 2.0f;
        float* d_l = up(lg);
        auto* d_i = static_cast<int32_t*>(P::alloc_bytes((size_t) n * K * 4));
        auto* d_w = static_cast<float*>(P::alloc_bytes((size_t) n * K * 4));
        router_top10(d_l, n, NE, K, d_i, d_w, st);
        P::sync();
        const auto gi = down(d_i, (size_t) n * K);
        const auto gw = down(d_w, (size_t) n * K);
        int rbad = 0;
        for (int t = 0; t < n; ++t) {
            std::vector<int> ord(NE);
            for (int i = 0; i < NE; ++i) ord[i] = i;
            const float* row = lg.data() + (size_t) t * NE;
            std::sort(ord.begin(), ord.end(), [&](int a, int b) { return row[a] != row[b] ? row[a] > row[b] : a < b; });
            double sum = 0;
            for (int j = 0; j < K; ++j) sum += std::exp((double) row[ord[j]] - row[ord[0]]);
            for (int j = 0; j < K; ++j) {
                const double want = std::exp((double) row[ord[j]] - row[ord[0]]) / sum;
                if (gi[(size_t) t * K + j] != ord[j] || std::fabs(gw[(size_t) t * K + j] - want) > 1e-5) ++rbad;
            }
        }
        std::printf("  %-52s %s\n", "router_top10 on 256 experts (non-512 fallback)",
                    rbad ? "*** NO ***" : "matches the host reference");
        bad += rbad;
    }

    // ---- the combine
    struct Cfg { const char* name; int k; bool shared; int out_off; };
    const Cfg cfgs[] = {{"k=10 + shared", 10, true, 0}, {"k=10 + shared, output misaligned", 10, true, 1},
                        {"k=10 without shared", 10, false, 0}, {"k=9 + shared", 9, true, 0}};
    const int N = 2048;
    for (const Cfg& c : cfgs) {
        int cfg_bad = 0, cases = 0;
        for (int n = 1; n <= kVerifyMaxT; ++n) {   // (a window's rows, a wide window's included)
            std::vector<float> parts((size_t) n * c.k * N), w((size_t) n * c.k), sh((size_t) n * N);
            for (auto& v : parts) v = gauss(rng);
            for (auto& v : w) v = (float) (rng() % 1000) / 1000.0f;
            for (auto& v : sh) v = gauss(rng);
            float* d_p = up(parts);
            float* d_w = up(w);
            float* d_s = up(sh);
            auto* d_o = static_cast<float*>(P::alloc_bytes((size_t) n * N * 4 + 64));
            float* out = d_o + c.out_off;
            native_moe_combine_multi(d_p, d_w, c.shared ? d_s : nullptr, out, N, c.k, n, st);
            P::sync();
            const auto got = down(out, (size_t) n * N);
            std::vector<float> want((size_t) n * N);
            for (int t = 0; t < n; ++t)
                for (int col = 0; col < N; ++col) {
                    float s = parts[((size_t) t * c.k) * N + col] * w[(size_t) t * c.k];
                    for (int e = 1; e < c.k; ++e) {
                        const float product = parts[((size_t) t * c.k + e) * N + col] * w[(size_t) t * c.k + e];
                        s = s + product;
                    }
                    if (c.shared) s += sh[(size_t) t * N + col];
                    want[(size_t) t * N + col] = s;
                }
            ++cases;
            if (!same(got, want)) {
                std::printf("    *** native_moe_combine_multi n=%d (%s) differs from the contract's host replay ***\n", n, c.name);
                ++cfg_bad;
            }
            if (n == 1) {   // the single-token call is the same arithmetic
                const std::vector<float> zero((size_t) N + 16, 0.0f);
                P::copy_bytes_in(d_o, zero.data(), zero.size() * 4);
                native_moe_combine(d_p, d_w, c.shared ? d_s : nullptr, out, N, c.k, st);
                P::sync();
                ++cases;
                if (!same(down(out, (size_t) N), want)) {
                    std::printf("    *** native_moe_combine (%s) differs from the contract's host replay ***\n", c.name);
                    ++cfg_bad;
                }
            }
        }
        std::printf("  %-52s %s (%d cases)\n", (std::string("combine ") + c.name).c_str(), cfg_bad ? "*** NO ***" : "bitwise", cases);
        bad += cfg_bad;
    }

    // ---- native_moe_combine_multi_hits: with parts and without parts (nullptr: zero parts, none read)
    for (const Cfg& c : cfgs) {
        int cfg_bad = 0, cases = 0;
        for (int n = 1; n <= 8; ++n) {
            const int cap = n * c.k;
            std::vector<float> parts((size_t) cap * N), hits((size_t) cap * N), w((size_t) cap), sh((size_t) n * N);
            for (auto& v : parts) v = gauss(rng);
            for (auto& v : hits) v = gauss(rng);
            for (auto& v : w) v = (float) (rng() % 1000) / 1000.0f;
            for (auto& v : sh) v = gauss(rng);
            std::vector<int32_t> dst;
            std::vector<uint8_t> is_hit((size_t) cap, 0);
            for (int e = 0; e < cap; ++e)
                if (rng() % 3 != 0) { dst.push_back(e); is_hit[(size_t) e] = 1; }
            std::shuffle(dst.begin(), dst.end(), rng);
            dst.push_back(-1);
            dst.push_back(cap);
            const std::vector<int32_t> count{(int32_t) dst.size()};
            float* d_p = up(parts);
            float* d_h = up(hits);
            float* d_w = up(w);
            float* d_s = up(sh);
            int32_t* d_dst = up(dst);
            int32_t* d_n = up(count);
            auto* d_o = static_cast<float*>(P::alloc_bytes((size_t) n * N * 4 + 64));
            float* out = d_o + c.out_off;
            for (int with_parts = 1; with_parts >= 0; --with_parts) {
                native_moe_combine_multi_hits(with_parts ? d_p : nullptr, d_h, d_dst, d_n, d_w, c.shared ? d_s : nullptr,
                                              out, N, c.k, n, st);
                P::sync();
                const auto got = down(out, (size_t) n * N);
                std::vector<float> want((size_t) n * N);
                for (int t = 0; t < n; ++t)
                    for (int col = 0; col < N; ++col) {
                        auto entry = [&](int e) {
                            const size_t o = ((size_t) t * c.k + e) * N + col;
                            const float part = with_parts ? parts[o] : 0.0f;
                            return is_hit[(size_t) t * c.k + e] ? part + hits[o] : part;
                        };
                        float s = entry(0) * w[(size_t) t * c.k];
                        for (int e = 1; e < c.k; ++e) {
                            const float product = entry(e) * w[(size_t) t * c.k + e];
                            s = s + product;
                        }
                        if (c.shared) s += sh[(size_t) t * N + col];
                        want[(size_t) t * N + col] = s;
                    }
                ++cases;
                if (!same(got, want)) {
                    std::printf("    *** native_moe_combine_multi_hits n=%d (%s, %s) differs from host replay ***\n", n,
                                c.name, with_parts ? "with parts" : "no parts");
                    ++cfg_bad;
                }
            }
        }
        std::printf("  %-52s %s (%d cases)\n", (std::string("combine + hits ") + c.name).c_str(),
                    cfg_bad ? "*** NO ***" : "bitwise", cases);
        bad += cfg_bad;
    }

    // ---- unequal-row IQ4_XS native_mmvq_pair (including ncols 3..8 where launch_iq4xs_lds runs)
    {
        auto synth_weights = [&](int type, int rows, int cols) {
            const int be = (type == 8) ? 32 : 256;
            const int bb = (type == 8) ? 34 : (type == 14 ? 210 : 136);
            const int bpr = cols / be;
            std::vector<uint8_t> w((size_t) rows * (size_t) bpr * (size_t) bb);
            for (uint8_t& b : w) b = (uint8_t) (rng() & 0xffu);
            for (int r = 0; r < rows; ++r) {
                for (int b = 0; b < bpr; ++b) {
                    uint8_t* blk = w.data() + ((size_t) r * (size_t) bpr + (size_t) b) * (size_t) bb;
                    const uint16_t h = (uint16_t) (0x3000u | (rng() & 0x03ffu));
                    const size_t doff = (type == 14) ? 208u : 0u;
                    blk[doff] = (uint8_t) (h & 0xffu);
                    blk[doff + 1] = (uint8_t) (h >> 8u);
                }
            }
            return w;
        };

        constexpr int kCols = 512, kR1 = 192, kR2 = 148;
        const uint8_t* dw1 = up(synth_weights(23, kR1, kCols));
        const uint8_t* dw2 = up(synth_weights(23, kR2, kCols));
        int pbad = 0, pcases = 0;
        for (int dir = 0; dir < 2; ++dir) {
            const int r1 = dir == 0 ? kR1 : kR2;
            const int r2 = dir == 0 ? kR2 : kR1;
            const uint8_t* a = dir == 0 ? dw1 : dw2;
            const uint8_t* b = dir == 0 ? dw2 : dw1;
            for (int ncols : {1, 2, 3, 4, 5, 8}) {
                std::vector<float> x((size_t) ncols * kCols);
                for (float& v : x) v = gauss(rng);
                float* dx = up(x);
                auto* dxq = static_cast<uint8_t*>(P::alloc_bytes(native_q8_1_bytes(kCols, ncols)));
                auto* dy1 = static_cast<float*>(P::alloc_bytes((size_t) ncols * (size_t) r1 * 4));
                auto* dy2 = static_cast<float*>(P::alloc_bytes((size_t) ncols * (size_t) r2 * 4));
                auto* dp1 = static_cast<float*>(P::alloc_bytes((size_t) ncols * (size_t) r1 * 4));
                auto* dp2 = static_cast<float*>(P::alloc_bytes((size_t) ncols * (size_t) r2 * 4));
                quantize_q8_1(dx, dxq, kCols, ncols, Q81Rule::Decode, st);
                native_mmvq(23, a, dxq, dy1, kCols, r1, ncols, st);
                native_mmvq(23, b, dxq, dy2, kCols, r2, ncols, st);
                const bool paired = native_mmvq_pair(23, a, b, dxq, dp1, dp2, kCols, r1, ncols, st, r2);
                P::sync();
                ++pcases;
                if (paired && (!same(down(dy1, (size_t) ncols * (size_t) r1), down(dp1, (size_t) ncols * (size_t) r1)) ||
                               !same(down(dy2, (size_t) ncols * (size_t) r2), down(dp2, (size_t) ncols * (size_t) r2)))) {
                    ++pbad;
                }
            }
        }
        std::printf("  %-52s %s (%d cases)\n", "IQ4_XS unequal native_mmvq_pair == 2 singles",
                    pbad ? "*** NO ***" : "bitwise", pcases);
        bad += pbad;

        // ---- multi-column native_mmvq_indexed + native_q8_0_to_q4_1 + Q41Traits / dequant_bf16(3)
        constexpr int kRows = 192, kCand = 96;
        std::vector<int32_t> cand(kCand), vmap(kRows);
        for (int i = 0; i < kRows; ++i) vmap[(size_t) i] = kRows - 1 - i;
        for (int i = 0; i < kCand; ++i) cand[(size_t) i] = (i % 19 == 0) ? -1 : ((i * 7 + 3) % kRows);
        const int32_t* dcand = up(cand);
        const int32_t* dvmap = up(vmap);
        int ibad = 0, icases = 0;
        auto check_indexed = [&](int raw_type, int run_type) {
            uint8_t* dw = up(synth_weights(raw_type, kRows, kCols));
            if (run_type == kNativeQ8Rows) native_q8_0_to_rows(dw, kCols, kRows, st);
            else if (run_type == kNativeQ6KRows) native_q6_k_to_rows(dw, kCols, kRows, st);
            for (int ncols : {1, 2, 3, 4, 8}) {
                std::vector<float> x((size_t) ncols * kCols);
                for (float& v : x) v = gauss(rng);
                float* dx = up(x);
                auto* dxq = static_cast<uint8_t*>(P::alloc_bytes(native_q8_1_bytes(kCols, ncols)));
                auto* dfull = static_cast<float*>(P::alloc_bytes((size_t) ncols * kRows * 4));
                auto* didx = static_cast<float*>(P::alloc_bytes((size_t) ncols * kCand * 4));
                quantize_q8_1(dx, dxq, kCols, ncols, Q81Rule::Decode, st);
                native_mmvq(run_type, dw, dxq, dfull, kCols, kRows, ncols, st);
                const bool ok_l = native_mmvq_indexed(run_type, dw, dxq, didx, kCols, kCand, dcand, dvmap, st, ncols);
                P::sync();
                const auto full = down(dfull, (size_t) ncols * kRows);
                const auto got = down(didx, (size_t) ncols * kCand);
                bool ok = ok_l;
                for (int c = 0; ok && c < ncols; ++c) {
                    for (int i = 0; i < kCand; ++i) {
                        const float want = cand[(size_t) i] < 0
                                               ? 0.0f
                                               : full[(size_t) c * kRows + (size_t) vmap[(size_t) cand[(size_t) i]]];
                        if (std::bit_cast<uint32_t>(want) != std::bit_cast<uint32_t>(got[(size_t) c * kCand + (size_t) i])) {
                            ok = false;
                            break;
                        }
                    }
                }
                ++icases;
                if (!ok) ++ibad;
            }
        };
        check_indexed(23, 23);
        check_indexed(8, kNativeQ8Rows);
        check_indexed(14, kNativeQ6KRows);
        std::printf("  %-52s %s (%d cases)\n", "multi-col native_mmvq_indexed == full gather",
                    ibad ? "*** NO ***" : "bitwise", icases);
        bad += ibad;

        const uint8_t* dw8 = up(synth_weights(8, 64, kCols));
        auto* dw41 = static_cast<uint8_t*>(P::alloc_bytes((size_t) 64 * (kCols / 32) * 20));
        native_q8_0_to_q4_1(dw8, dw41, (int64_t) 64 * (kCols / 32), st);
        std::vector<float> x((size_t) 3 * kCols);
        for (float& v : x) v = gauss(rng);
        float* dx = up(x);
        auto* dxq = static_cast<uint8_t*>(P::alloc_bytes(native_q8_1_bytes(kCols, 3)));
        auto* dy8 = static_cast<float*>(P::alloc_bytes((size_t) 3 * 64 * 4));
        auto* dy41 = static_cast<float*>(P::alloc_bytes((size_t) 3 * 64 * 4));
        auto* ddq = static_cast<float*>(P::alloc_bytes((size_t) 64 * kCols * 4));
        quantize_q8_1(dx, dxq, kCols, 3, Q81Rule::Decode, st);
        native_mmvq(8, dw8, dxq, dy8, kCols, 64, 3, st);
        native_mmvq(3, dw41, dxq, dy41, kCols, 64, 3, st);
        dequant_f32(3, dw41, 0, 64, kCols, ddq, st);
        P::sync();
        const auto y8 = down(dy8, (size_t) 3 * 64), y41 = down(dy41, (size_t) 3 * 64);
        double err = 0.0, ref = 0.0;
        for (size_t i = 0; i < y8.size(); ++i) {
            err += std::fabs((double) y8[i] - (double) y41[i]);
            ref += std::fabs((double) y8[i]);
        }
        const bool q41_ok = ref > 0.0 && err / ref < 0.12;
        std::printf("  %-52s %s (rel %.3f)\n", "Q8_0->Q4_1 GPU convert + Q41Traits + dequant(3)",
                    q41_ok ? "pass" : "*** NO ***", ref > 0.0 ? err / ref : 1.0);
        if (!q41_ok) ++bad;
    }

    std::printf("\nnative_multi: %d failures\n", bad);
    if (bad) return 1;
    std::printf("native_multi_parity OK\n");
    return 0;
}

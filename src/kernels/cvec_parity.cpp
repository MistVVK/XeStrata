// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/kernels/cvec_parity.cpp - the control vector kernel (strata/kernels/cvec.hpp) against a host reference.
//   1. project: h - s (h.v) v per stream and token, against double precision; the steered component is gone.
//   2. add: h + d.
//   3. switched off: R unchanged without a pending write; with one, R is BITWISE the write the fused read folds
//      (fused_gr_read with apply), which is what keeps a loaded-but-off vector identical to the stock engine.
//   4. a layer without a direction is untouched.
//   5. block-project: bo - s (bo.v) v on block_out (layer 0 and scaled layer), bitwise unchanged when off or unsteered.

#include "strata/kernels/cvec.hpp"
#include "strata/kernels/fused_gr.hpp"

#include "parity_device.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {

int g_fail = 0;

template <typename T>
T* dalloc(size_t n) {
    T* p = nullptr;
    p = static_cast<decltype(p)>(strata::parity::alloc_bytes(n * sizeof(T)));
    return p;
}

template <typename T>
void up(T* d, const std::vector<T>& h) { strata::parity::copy_bytes_in(d, h.data(), h.size() * sizeof(T)); }
template <typename T>
std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    strata::parity::copy_bytes_out(h.data(), d, n * sizeof(T));
    return h;
}

void check(bool ok, const char* what) {
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

}  // namespace

int main() {
    constexpr int64_t L = 48, N = 2560, HC = 4, LR = 320, T = 5, D = HC * N;
    constexpr int64_t kLayer = 7, kOff = 3;   // steered / not steered
    std::mt19937 rng(1234);  // NOLINT(bugprone-random-generator-seed): reproducible inputs
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // a unit direction at kLayer with a norm-2 scaled one's s = 2; nothing at kOff
    std::vector<float> dir((size_t) (L * N), 0.0f), s((size_t) L, 0.0f);
    {
        double nrm = 0.0;
        std::vector<float> v((size_t) N);
        for (auto& x : v) { x = nd(rng); nrm += (double) x * x; }
        nrm = std::sqrt(nrm);
        for (int64_t j = 0; j < N; ++j) dir[(size_t) (kLayer * N + j)] = (float) (v[(size_t) j] / nrm);
        s[(size_t) kLayer] = 2.0f;
    }
    std::string err;
    if (!k::cvec_upload(dir, s, /*project*/ 0, 4, 44, N, HC, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 2; }
    check(k::cvec().covers(kLayer) && !k::cvec().covers(kOff) && !k::cvec().covers(45), "covers(): steered layers only");

    std::vector<float> R((size_t) (T * D)), bo((size_t) (T * N)), inj((size_t) (T * HC));
    for (auto& x : R) x = nd(rng) * 3.0f;
    for (auto& x : bo) x = nd(rng);
    for (auto& x : inj) x = nd(rng);
    float* dR = dalloc<float>(R.size());
    float* dbo = dalloc<float>(bo.size());
    float* dinj = dalloc<float>(inj.size());
    up(dbo, bo);
    up(dinj, inj);

    // ---- 1. project, no pending write
    std::printf("project\n");
    up(dR, R);
    k::cvec_apply(dR, kLayer, T, D, nullptr, 0, nullptr, 0, false, nullptr);
    strata::parity::sync();
    {
        const auto got = down(dR, R.size());
        double worst = 0.0, worst_dot = 0.0;
        for (int64_t t = 0; t < T; ++t)
            for (int64_t c = 0; c < HC; ++c) {
                const float* h = R.data() + t * D + c * N;
                const float* v = dir.data() + kLayer * N;
                double dot = 0.0;
                for (int64_t j = 0; j < N; ++j) dot += (double) h[j] * v[j];
                double after = 0.0;
                for (int64_t j = 0; j < N; ++j) {
                    const double want = h[j] - 2.0 * dot * v[j];
                    const double g = got[(size_t) (t * D + c * N + j)];
                    worst = std::fmax(worst, std::fabs(g - want));
                    after += g * v[j];
                }
                // s = 2 reflects the component: h.v -> -h.v
                worst_dot = std::fmax(worst_dot, std::fabs(after + dot));
            }
        std::printf("    max |err| %.3g, max |h'.v + h.v| %.3g\n", worst, worst_dot);
        check(worst < 1e-4, "project matches h - s (h.v) v (s = 2)");
        check(worst_dot < 1e-3, "the component along v is reflected (s = 2)");
    }
    // s = 1 removes it
    s[(size_t) kLayer] = 1.0f;
    if (!k::cvec_upload(dir, s, 0, 4, 44, N, HC, err)) return 2;
    up(dR, R);
    k::cvec_apply(dR, kLayer, T, D, nullptr, 0, nullptr, 0, false, nullptr);
    strata::parity::sync();
    {
        const auto got = down(dR, R.size());
        double worst = 0.0;
        for (int64_t t = 0; t < T; ++t)
            for (int64_t c = 0; c < HC; ++c) {
                double after = 0.0;
                for (int64_t j = 0; j < N; ++j) after += (double) got[(size_t) (t * D + c * N + j)] * dir[(size_t) (kLayer * N + j)];
                worst = std::fmax(worst, std::fabs(after));
            }
        std::printf("    max |h'.v| %.3g\n", worst);
        check(worst < 1e-3, "s = 1 projects the direction out");
    }

    // ---- 4. a layer without a direction
    up(dR, R);
    k::cvec_apply(dR, kOff, T, D, nullptr, 0, nullptr, 0, false, nullptr);
    strata::parity::sync();
    check(std::memcmp(down(dR, R.size()).data(), R.data(), R.size() * 4) == 0, "a layer without a direction is untouched");

    // ---- 3. switched off
    std::printf("switched off\n");
    k::cvec_set_enabled(false);
    check(!k::cvec_enabled(), "cvec_enabled() follows the switch");
    up(dR, R);
    k::cvec_apply(dR, kLayer, T, D, nullptr, 0, nullptr, 0, false, nullptr);
    strata::parity::sync();
    check(std::memcmp(down(dR, R.size()).data(), R.data(), R.size() * 4) == 0, "off, no pending write: R unchanged");
    {
        // the fused read's folded write, one token at a time, against the kernel's write-only pass
        std::vector<uint16_t> wd((size_t) (LR * D)), wu((size_t) (D * LR)), wi((size_t) (HC * D));
        std::vector<float> wn((size_t) D);
        auto bf = [&](float x) { uint32_t u; std::memcpy(&u, &x, 4); return (uint16_t) (u >> 16); };
        for (auto& x : wd) x = bf(nd(rng) * 0.02f);
        for (auto& x : wu) x = bf(nd(rng) * 0.02f);
        for (auto& x : wi) x = bf(nd(rng) * 0.02f);
        for (auto& x : wn) x = 1.0f + 0.1f * nd(rng);
        uint16_t* dwd = dalloc<uint16_t>(wd.size());
        uint16_t* dwu = dalloc<uint16_t>(wu.size());
        uint16_t* dwi = dalloc<uint16_t>(wi.size());
        float* dwn = dalloc<float>(wn.size());
        up(dwd, wd); up(dwu, wu); up(dwi, wi); up(dwn, wn);
        float* lo = dalloc<float>(LR);
        float* rs = dalloc<float>(HC);
        float* inj_out = dalloc<float>(HC);
        float* mixed = dalloc<float>(N);
        float* dF = dalloc<float>(R.size());
        up(dF, R);
        for (int64_t t = 0; t < T; ++t) {
            k::FusedGrArgs a;
            a.R = dF + t * D; a.R_out = dF + t * D; a.apply = true;
            a.bo_prev = dbo + t * N; a.inj_prev = dinj + t * HC;
            a.w_norm = dwn; a.w_down = dwd; a.w_up = dwu; a.w_inject = dwi;
            a.lo = lo; a.rs = rs; a.inject_out = inj_out; a.mixed = mixed;
            k::fused_gr_read(a, nullptr);
        }
        up(dR, R);
        k::cvec_apply(dR, kLayer, T, D, dbo, N, dinj, HC, true, nullptr);
        strata::parity::sync();
        const auto fused = down(dF, R.size()), mine = down(dR, R.size());
        check(std::memcmp(fused.data(), mine.data(), R.size() * 4) == 0,
              "off, pending write: bitwise the fused read's folded write");
        k::cvec_set_enabled(true);
        // on, with the write: the write, then the projection (reference from the fused result)
        up(dR, R);
        k::cvec_apply(dR, kLayer, T, D, dbo, N, dinj, HC, true, nullptr);
        strata::parity::sync();
        const auto both = down(dR, R.size());
        double worst = 0.0;
        for (int64_t t = 0; t < T; ++t)
            for (int64_t c = 0; c < HC; ++c) {
                const float* h = fused.data() + t * D + c * N;
                const float* v = dir.data() + kLayer * N;
                double dot = 0.0;
                for (int64_t j = 0; j < N; ++j) dot += (double) h[j] * v[j];
                for (int64_t j = 0; j < N; ++j)
                    worst = std::fmax(worst, std::fabs(both[(size_t) (t * D + c * N + j)] - (h[j] - dot * v[j])));
            }
        std::printf("    write + project: max |err| %.3g\n", worst);
        check(worst < 1e-4, "on, pending write: the write, then the projection");
    }

    // ---- 2. add
    std::printf("add\n");
    for (int64_t j = 0; j < N; ++j) dir[(size_t) (kLayer * N + j)] *= 0.1f;   // d = 0.1 v, s = 1
    s[(size_t) kLayer] = 1.0f;
    if (!k::cvec_upload(dir, s, /*add*/ 1, 4, 44, N, HC, err)) return 2;
    up(dR, R);
    k::cvec_apply(dR, kLayer, T, D, nullptr, 0, nullptr, 0, false, nullptr);
    strata::parity::sync();
    {
        const auto got = down(dR, R.size());
        bool same = true;
        for (int64_t t = 0; t < T; ++t)
            for (int64_t c = 0; c < HC; ++c)
                for (int64_t j = 0; j < N; ++j) {
                    const size_t i = (size_t) (t * D + c * N + j);
                    same = same && got[i] == R[i] + dir[(size_t) (kLayer * N + j)];
                }
        check(same, "add is h + d in every stream (bitwise)");
    }

    // ---- 5. block-project (layer 0 + scaled layer + unsteered + switched off)
    std::printf("block-project\n");
    {
        std::vector<float> bdir((size_t) (L * N), 0.0f), bs((size_t) L, 0.0f);
        auto fill_unit = [&](int64_t l, float scale) {
            double nrm = 0.0;
            std::vector<float> v((size_t) N);
            for (auto& x : v) { x = nd(rng); nrm += (double) x * x; }
            nrm = std::sqrt(nrm);
            for (int64_t j = 0; j < N; ++j) bdir[(size_t) (l * N + j)] = (float) (v[(size_t) j] / nrm);
            bs[(size_t) l] = scale;
        };
        fill_unit(0, 1.0f);
        fill_unit(kLayer, 2.0f);
        if (!k::cvec_upload(bdir, bs, /*block-project*/ 2, 0, 47, N, HC, err)) {
            std::fprintf(stderr, "%s\n", err.c_str());
            return 2;
        }
        check(!k::cvec().covers(0) && !k::cvec().covers(kLayer) && k::cvec().covers_block_out(0) &&
                  k::cvec().covers_block_out(kLayer) && !k::cvec().covers_block_out(kOff),
              "block-project: covers() false, covers_block_out() steered only");
        up(dbo, bo);
        k::cvec_apply_block_out(dbo, 0, T, N, nullptr);
        strata::parity::sync();
        {
            const auto got = down(dbo, bo.size());
            double worst = 0.0, worst_dot = 0.0;
            for (int64_t t = 0; t < T; ++t) {
                const float* h = bo.data() + t * N;
                const float* v = bdir.data();
                double dot = 0.0;
                for (int64_t j = 0; j < N; ++j) dot += (double) h[j] * v[j];
                double after = 0.0;
                for (int64_t j = 0; j < N; ++j) {
                    const double g = got[(size_t) (t * N + j)];
                    worst = std::fmax(worst, std::fabs(g - (h[j] - dot * v[j])));
                    after += g * v[j];
                }
                worst_dot = std::fmax(worst_dot, std::fabs(after));
            }
            std::printf("    layer 0 (s = 1): max |err| %.3g, max |bo'.v| %.3g\n", worst, worst_dot);
            check(worst < 1e-4, "block-project layer 0 matches bo - (bo.v) v");
            check(worst_dot < 1e-3, "block-project layer 0 removes the direction");
        }
        up(dbo, bo);
        k::cvec_apply_block_out(dbo, kLayer, T, N, nullptr);
        strata::parity::sync();
        {
            const auto got = down(dbo, bo.size());
            double worst = 0.0;
            for (int64_t t = 0; t < T; ++t) {
                const float* h = bo.data() + t * N;
                const float* v = bdir.data() + kLayer * N;
                double dot = 0.0;
                for (int64_t j = 0; j < N; ++j) dot += (double) h[j] * v[j];
                for (int64_t j = 0; j < N; ++j)
                    worst = std::fmax(worst, std::fabs((double) got[(size_t) (t * N + j)] - (h[j] - 2.0 * dot * v[j])));
            }
            std::printf("    layer %lld (s = 2): max |err| %.3g\n", (long long) kLayer, worst);
            check(worst < 1e-4, "block-project matches bo - s (bo.v) v (s = 2)");
        }
        up(dbo, bo);
        k::cvec_apply_block_out(dbo, kOff, T, N, nullptr);
        strata::parity::sync();
        check(std::memcmp(down(dbo, bo.size()).data(), bo.data(), bo.size() * 4) == 0,
              "block-project: unsteered layer is untouched");
        k::cvec_set_enabled(false);
        up(dbo, bo);
        k::cvec_apply_block_out(dbo, 0, T, N, nullptr);
        strata::parity::sync();
        check(std::memcmp(down(dbo, bo.size()).data(), bo.data(), bo.size() * 4) == 0,
              "block-project off: bo is bitwise unchanged");
    }

    // ---- 6. rank-2 split attn/ffn block-project (independent orthonormal bases per subblock)
    std::printf("block-project (rank-2 split)\n");
    {
        constexpr int kRank = 2, kSubs = 2;
        const size_t n_slots = (size_t) (L * kSubs);
        std::vector<float> rdir(n_slots * kRank * (size_t) N, 0.0f);
        std::vector<float> rs(n_slots * kRank, 0.0f);
        auto fill_ortho_pair = [&](int64_t layer, int sub, float s0, float s1) {
            std::vector<double> u0((size_t) N), u1((size_t) N);
            double n0 = 0.0;
            for (int64_t j = 0; j < N; ++j) { u0[(size_t) j] = nd(rng); n0 += u0[(size_t) j] * u0[(size_t) j]; }
            n0 = std::sqrt(n0);
            for (int64_t j = 0; j < N; ++j) u0[(size_t) j] /= n0;
            double dot01 = 0.0;
            for (int64_t j = 0; j < N; ++j) { u1[(size_t) j] = nd(rng); dot01 += u1[(size_t) j] * u0[(size_t) j]; }
            double n1 = 0.0;
            for (int64_t j = 0; j < N; ++j) { u1[(size_t) j] -= dot01 * u0[(size_t) j]; n1 += u1[(size_t) j] * u1[(size_t) j]; }
            n1 = std::sqrt(n1);
            for (int64_t j = 0; j < N; ++j) u1[(size_t) j] /= n1;
            const size_t sl = (size_t) (layer * kSubs + sub);
            for (int64_t j = 0; j < N; ++j) {
                rdir[(sl * kRank + 0) * (size_t) N + (size_t) j] = (float) u0[(size_t) j];
                rdir[(sl * kRank + 1) * (size_t) N + (size_t) j] = (float) u1[(size_t) j];
            }
            rs[sl * kRank + 0] = s0;
            rs[sl * kRank + 1] = s1;
        };
        fill_ortho_pair(kLayer, 0, 1.75f, 1.50f);
        fill_ortho_pair(kLayer, 1, 1.25f, 0.75f);
        if (!k::cvec_upload(rdir, rs, /*block-project*/ 2, 4, 44, N, HC, err, kRank, kSubs)) {
            std::fprintf(stderr, "%s\n", err.c_str());
            return 2;
        }
        check(k::cvec().covers_block_out(kLayer, 0) && k::cvec().covers_block_out(kLayer, 1) &&
                  !k::cvec().covers_block_out(kOff, 0) && !k::cvec().covers_block_out(kOff, 1),
              "rank-2 split: covers_block_out(l, sub) steered only");
        for (int sub = 0; sub < kSubs; ++sub) {
            up(dbo, bo);
            k::cvec_apply_block_out(dbo, kLayer, T, N, nullptr, sub);
            strata::parity::sync();
            const auto got = down(dbo, bo.size());
            const size_t sl = (size_t) (kLayer * kSubs + sub);
            const float* v0 = rdir.data() + (sl * kRank + 0) * (size_t) N;
            const float* v1 = rdir.data() + (sl * kRank + 1) * (size_t) N;
            const double s0 = rs[sl * kRank + 0], s1 = rs[sl * kRank + 1];
            double worst = 0.0;
            for (int64_t t = 0; t < T; ++t) {
                const float* h = bo.data() + t * N;
                double d0 = 0.0, d1 = 0.0;
                for (int64_t j = 0; j < N; ++j) {
                    d0 += (double) h[j] * v0[j];
                    d1 += (double) h[j] * v1[j];
                }
                for (int64_t j = 0; j < N; ++j) {
                    const double want = h[j] - s0 * d0 * v0[j] - s1 * d1 * v1[j];
                    worst = std::fmax(worst, std::fabs((double) got[(size_t) (t * N + j)] - want));
                }
            }
            std::printf("    subblock %d (s = %.2f, %.2f): max |err| %.3g\n", sub, s0, s1, worst);
            check(worst < 1e-4, sub == 0 ? "rank-2 split subblock 0 (attn) matches reference"
                                         : "rank-2 split subblock 1 (ffn) matches reference");
        }
        up(dbo, bo);
        k::cvec_apply_block_out(dbo, kOff, T, N, nullptr, 1);
        strata::parity::sync();
        check(std::memcmp(down(dbo, bo.size()).data(), bo.data(), bo.size() * 4) == 0,
              "rank-2 split: unsteered layer is untouched");
        k::cvec_set_enabled(false);
        up(dbo, bo);
        k::cvec_apply_block_out(dbo, kLayer, T, N, nullptr, 0);
        strata::parity::sync();
        check(std::memcmp(down(dbo, bo.size()).data(), bo.data(), bo.size() * 4) == 0,
              "rank-2 split off: bo is bitwise unchanged");
    }

    std::printf(g_fail ? "cvec_parity: %d FAILED\n" : "cvec_parity: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}

// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 ruc1j
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/kernels/sampler_parity.cpp - P2.S2's test for the sampler chain.
//
// THE CHECK THAT MATTERS IS THAT THE ORDER IS OBSERVABLE.  A sampler in the wrong order still returns a valid
// token, so "it produced a token" proves nothing; and because temperature is MONOTONIC it does not change which
// tokens `top_k` keeps, so a top-k-only fixture cannot see the order either.  What it changes is `top_p`'s CUT:
// at T < 1 the distribution sharpens, the cumulative mass reaches p sooner, and fewer tokens survive.
//
// So this builds a fixture where that happens, computes the greedy pick under BOTH orders, and requires them to
// DIFFER - then requires the kernel to agree with the specified one.  Without the first half, the test would
// pass against either order.
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/sampler_host.hpp"
#include "strata/kernels/exact.hpp"

#include "parity_device.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <cstdio>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

// The host reference for the specified order: top_k -> top_p -> temperature -> argmax.
// `temp_first` swaps the first and last stages, which is the intuitive-but-wrong order.
int reference_pick(const std::vector<float>& l, const strata::kernels::SamplerParams& p, bool temp_first) {
    const int nv = (int) l.size();
    const float inv_t = p.temperature > 0.0f ? 1.0f / p.temperature : 0.0f;
    auto val = [&](int v) { return temp_first ? l[(size_t) v] * inv_t : l[(size_t) v]; };

    std::vector<int> ids;
    const int k = p.top_k > 0 ? p.top_k : nv;
    std::vector<char> taken((size_t) nv, 0);
    for (int i = 0; i < k; ++i) {
        int best = -1;
        float bv = 0;
        for (int v = 0; v < nv; ++v) {
            if (taken[(size_t) v]) continue;
            if (best < 0 || val(v) > bv) { best = v; bv = val(v); }
        }
        taken[(size_t) best] = 1;
        ids.push_back(best);
    }
    if (p.top_p < 1.0f) {
        float mx = val(ids[0]);
        for (int v : ids) mx = std::fmax(mx, val(v));
        double sum = 0;
        for (int v : ids) sum += std::exp((double) val(v) - (double) mx);
        double cum = 0;
        int cut = (int) ids.size();
        for (size_t i = 0; i < ids.size(); ++i) {
            cum += std::exp((double) val(ids[i]) - (double) mx) / sum;
            if (cum >= (double) p.top_p) { cut = (int) i + 1; break; }
        }
        if (cut < p.min_keep) cut = p.min_keep < (int) ids.size() ? p.min_keep : (int) ids.size();
        ids.resize((size_t) cut);
    }
    return ids[0];      // greedy: the largest SURVIVING logit, and `ids` is in descending order
}

// The number of survivors AFTER top_p, in the given order - the quantity the order actually changes.
int reference_cut(const std::vector<float>& l, const strata::kernels::SamplerParams& p, bool temp_first) {
    const int nv = (int) l.size();
    const float inv_t = p.temperature > 0.0f ? 1.0f / p.temperature : 0.0f;
    auto val = [&](int v) { return temp_first ? l[(size_t) v] * inv_t : l[(size_t) v]; };
    const int k = p.top_k > 0 ? p.top_k : nv;
    std::vector<int> ids;
    std::vector<char> taken((size_t) nv, 0);
    for (int i = 0; i < k; ++i) {
        int best = -1; float bv = 0;
        for (int v = 0; v < nv; ++v) {
            if (taken[(size_t) v]) continue;
            if (best < 0 || val(v) > bv) { best = v; bv = val(v); }
        }
        taken[(size_t) best] = 1; ids.push_back(best);
    }
    if (p.top_p < 1.0f) {
        float mx = val(ids[0]);
        for (int v : ids) mx = std::fmax(mx, val(v));
        double sum = 0;
        for (int v : ids) sum += std::exp((double) val(v) - (double) mx);
        double cum = 0;
        int cut = (int) ids.size();
        for (size_t i = 0; i < ids.size(); ++i) {
            cum += std::exp((double) val(ids[i]) - (double) mx) / sum;
            if (cum >= (double) p.top_p) { cut = (int) i + 1; break; }
        }
        if (cut < p.min_keep) cut = p.min_keep < (int) ids.size() ? p.min_keep : (int) ids.size();
        return cut;
    }
    return (int) ids.size();
}

int run(const char* name, const std::vector<float>& logits, int n_tokens, const strata::kernels::SamplerParams& p,
        const std::vector<int>& want, const std::vector<int>& hist = {}, int hist_len = 0) {
    float* d_l = nullptr;
    int* d_o = nullptr;
    d_l = static_cast<decltype(d_l)>(strata::parity::alloc_bytes(logits.size() * sizeof(float)));
    d_o = static_cast<decltype(d_o)>(strata::parity::alloc_bytes((size_t) n_tokens * sizeof(int)));
    strata::parity::copy_bytes_in(d_l, logits.data(), logits.size() * sizeof(float));
    // -1 in every output slot first: a row the kernel leaves unwritten can never match (a verify window reads
    // every row, so "no output" is a wrong answer, not a skipped one)
    { std::vector<unsigned char> z_((size_t) n_tokens * sizeof(int), (unsigned char) (0xFF)); strata::parity::copy_bytes_in(d_o, z_.data(), (size_t) n_tokens * sizeof(int)); }
    int* d_h = nullptr;
    if (hist_len > 0) {
        d_h = static_cast<decltype(d_h)>(strata::parity::alloc_bytes(hist.size() * sizeof(int)));
        strata::parity::copy_bytes_in(d_h, hist.data(), hist.size() * sizeof(int));
    }
    strata::kernels::sample_tokens(d_l, n_tokens, (int) (logits.size() / n_tokens), d_h, hist_len, p, d_o,
                                   nullptr);
    std::vector<int> got((size_t) n_tokens);
    strata::parity::copy_bytes_out(got.data(), d_o, got.size() * sizeof(int));
    int bad = 0;
    for (int t = 0; t < n_tokens; ++t) if (got[(size_t) t] != want[(size_t) t]) ++bad;
    std::printf("  %-34s %s (%d of %d differ)", name, bad ? "*** WRONG ***" : "matches", bad, n_tokens);
    if (bad) std::printf("   first: want %d got %d", want[0], got[0]);
    std::printf("\n");
    return bad;
}

// The full SAMPLED chain, host side: sampler_host.hpp's, which a forward on the CPU picks with - so this test holds
// the GPU kernel and the CPU's picks to the same tokens.  `hist` is the row's whole penalty window, `row` its draw's
// offset from p.counter; the bias and the mask are the GPU's arrays in `p`, not read here.
int sampled_reference(const std::vector<float>& l, const std::vector<int>& hist,
                      const strata::kernels::SamplerParams& p, int row) {
    strata::kernels::SamplerParams h = p;
    h.counter = p.counter + (uint64_t) row;
    h.penalty_last_n = (int) hist.size();
    h.logit_bias = nullptr;
    h.allowed = nullptr;
    h.greedy = false;
    int out = 0;
    strata::kernels::sample_tokens_host(l.data(), 1, (int) l.size(), hist.empty() ? nullptr : hist.data(),
                                        (int) hist.size(), h, &out);
    return out;
}

// Survivors after the min_p + top_p cuts, in the sampled chain - the quantity an order or a threshold
// actually changes, used to assert a fixture can SEE the feature before asserting the kernel matches.
int sampled_cut(const std::vector<float>& l, const std::vector<int>& hist, const strata::kernels::SamplerParams& p) {
    auto penal = [&](float logit, int count) {
        if (count <= 0) return logit;
        if (logit <= 0.0f) logit *= p.penalty_repeat; else logit /= p.penalty_repeat;
        logit -= (float) count * p.penalty_freq + (count > 0 ? 1.0f : 0.0f) * p.penalty_present;
        return logit;
    };
    auto count = [&](int v) { int c = 0; for (int h : hist) if (h == v) ++c; return c; };
    const int nv = (int) l.size();
    const int KMAX = 64;
    const int k = std::min(nv, (p.top_k > 0 && p.top_k < KMAX) ? p.top_k : KMAX);
    std::vector<float> sel;
    std::vector<char> taken((size_t) nv, 0);
    for (int i = 0; i < k; ++i) {
        int best = -1; float bv = 0;
        for (int v = 0; v < nv; ++v) {
            if (taken[(size_t) v]) continue;
            const float s = penal(l[(size_t) v], count(v));
            if (best < 0 || s > bv) { best = v; bv = s; }
        }
        taken[(size_t) best] = 1; sel.push_back(bv);
    }
    int n_minp = (int) sel.size();
    if (p.min_p > 0.0f) {
        const float thresh = sel[0] + std::log(p.min_p);
        for (int i = 0; i < (int) sel.size(); ++i)
            if (sel[(size_t) i] < thresh) { n_minp = i; break; }
    }
    if (p.top_p >= 1.0f) return n_minp;
    double sum = 0.0;
    for (int i = 0; i < n_minp; ++i) sum += std::exp((double) sel[(size_t) i] - (double) sel[0]);
    double cum = 0.0;
    int cut = n_minp;
    for (int i = 0; i < n_minp; ++i) {
        cum += std::exp((double) sel[(size_t) i] - (double) sel[0]) / sum;
        if (cum >= (double) p.top_p) { cut = i + 1; break; }
    }
    if (cut < p.min_keep) cut = p.min_keep < n_minp ? p.min_keep : n_minp;
    return cut;
}

}  // namespace

int main(int argc, char** argv) {
    bool selftest = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--selftest") selftest = true;
        else { std::fprintf(stderr, "usage: sampler_parity [--selftest]\n"); return 2; }
    }
    int bad = 0;
    const int NV = 512, NT = 4;

    // Request bias (upstream dcc6f756) affects every target row, including greedy; without it the logits and the pick
    // stay as they were.  Compared against an independently pre-biased input through the same sampler.
    {
        namespace P = strata::parity;
        // the picks of n rows of `rows` (each `vocab` wide) with `hist_len` history slots a row, all 7
        auto picks = [](const std::vector<float>& rows, int n, int vocab, int hist_len,
                        const strata::kernels::SamplerParams& p, float** keep = nullptr) {
            auto* d_l = static_cast<float*>(P::alloc_bytes(rows.size() * sizeof(float)));
            auto* d_o = static_cast<int*>(P::alloc_bytes((size_t) n * sizeof(int)));
            P::copy_bytes_in(d_l, rows.data(), rows.size() * sizeof(float));
            int* d_h = nullptr;
            if (hist_len > 0) {
                const std::vector<int> hist((size_t) n * hist_len, 7);
                d_h = static_cast<int*>(P::alloc_bytes(hist.size() * sizeof(int)));
                P::copy_bytes_in(d_h, hist.data(), hist.size() * sizeof(int));
            }
            strata::kernels::sample_tokens(d_l, n, vocab, d_h, hist_len, p, d_o, nullptr);
            std::vector<int> got((size_t) n);
            P::copy_bytes_out(got.data(), d_o, got.size() * sizeof(int));
            if (keep != nullptr) *keep = d_l;
            return got;
        };
        std::vector<float> l((size_t) NV * NT), bias(NV, 0.0f), adjusted;
        for (int t = 0; t < NT; ++t)
            for (int v = 0; v < NV; ++v) l[t * NV + v] = float(v % 17) / 4;
        l[0] = 50;
        bias[0] = -std::numeric_limits<float>::infinity();
        bias[7] = 20;
        bias[16] = -9;
        adjusted = l;
        for (int t = 0; t < NT; ++t)
            for (int v = 0; v < NV; ++v) adjusted[t * NV + v] += bias[v];
        auto* db = static_cast<float*>(P::alloc_bytes(NV * sizeof(float)));
        P::copy_bytes_in(db, bias.data(), NV * sizeof(float));
        int bbad = 0;
        float* raw_l = nullptr;
        for (bool greedy : {true, false}) for (bool penalty : {false, true}) {
            strata::kernels::SamplerParams p;
            p.greedy = greedy; p.temperature = greedy ? 0 : 0.8f; p.seed = 71; p.top_k = 16;
            if (penalty) { p.penalty_last_n = 4; p.penalty_freq = 3; p.penalty_repeat = 1.1f; }
            const auto want = picks(adjusted, NT, NV, 4, p);
            p.logit_bias = db;
            const auto got = picks(l, NT, NV, 4, p, &raw_l);
            if (got != want || std::find(got.begin(), got.end(), 0) != got.end()) ++bbad;
            p.logit_bias = nullptr;
            if (picks(l, NT, NV, 4, p) != picks(l, NT, NV, 4, p)) ++bbad;
        }
        std::vector<float> unchanged(l.size());
        P::copy_bytes_out(unchanged.data(), raw_l, l.size() * sizeof(float));
        if (unchanged != l) ++bbad;   // the bias is added on the way in, the logits stay as they were
        // the reporter's vocabulary size, with one permitted token: the masked entries cannot win the top-k tail
        const int vocab = 248320;
        std::vector<float> large(vocab, 100), bans(vocab, -std::numeric_limits<float>::infinity());
        bans[109266] = 0;
        large[109266] = -50;
        auto* dbig = static_cast<float*>(P::alloc_bytes((size_t) vocab * sizeof(float)));
        P::copy_bytes_in(dbig, bans.data(), bans.size() * sizeof(float));
        for (bool greedy : {true, false}) {
            strata::kernels::SamplerParams p;
            p.greedy = greedy;
            p.logit_bias = dbig;
            if (picks(large, 1, vocab, 0, p) != std::vector<int>{109266}) ++bbad;
        }
        std::printf("  %-34s %s\n", "logit_bias (request bias)", bbad ? "*** WRONG ***" : "matches");
        bad += bbad;
    }

    // ---- fixture 1: plain greedy.  top_k = 0 (disabled), top_p = 1 (disabled), T = 1 -> argmax.
    {
        strata::kernels::SamplerParams p; p.top_k = 0; p.top_p = 1.0f; p.temperature = 1.0f; p.greedy = true;
        std::mt19937 rng(3); std::normal_distribution<float> g(0.0f, 1.0f);  // NOLINT(bugprone-random-generator-seed): reproducible inputs
        std::vector<float> l((size_t) NV * NT);
        for (auto& v : l) v = g(rng);
        std::vector<int> want((size_t) NT);
        for (int t = 0; t < NT; ++t) want[(size_t) t] = reference_pick({l.begin() + (std::ptrdiff_t) t * NV, l.begin() + (std::ptrdiff_t) (t + 1) * NV}, p, false);
        bad += run("greedy argmax", l, NT, p, want);
    }

    // ---- fixture 2: THE ORDER FIXTURE.  T = 0.5 sharpens the distribution enough that top_p = 0.5 cuts
    // differently before and after the scaling, and the two orders then pick DIFFERENT tokens.
    {
        strata::kernels::SamplerParams p; p.top_k = 0; p.top_p = 0.5f; p.temperature = 0.5f;
        p.min_keep = 1; p.greedy = true;
        std::vector<float> l((size_t) NV * NT, -1000.0f);
        for (int t = 0; t < NT; ++t) {
            // a flat-ish head so the cumulative mass crosses 0.5 inside it, and one clear leader
            l[(size_t) t * NV + 0] = 3.0f;
            for (int v = 1; v < 8; ++v) l[(size_t) t * NV + v] = 2.6f - 0.05f * (float) v;
        }
        std::vector<int> want((size_t) NT), other((size_t) NT);
        for (int t = 0; t < NT; ++t) {
            const std::vector<float> row(l.begin() + (std::ptrdiff_t) t * NV, l.begin() + (std::ptrdiff_t) (t + 1) * NV);
            want[(size_t) t] = reference_pick(row, p, false);      // the SPECIFIED order
            other[(size_t) t] = reference_pick(row, p, true);      // temperature first
        }
        // If the two orders agree on this fixture the test cannot see the order, and saying "the kernel
        // matches the spec" would be vacuous.
        // GREEDY CANNOT SEE THE ORDER, and saying otherwise would be a vacuous check: no filter removes the
        // global argmax, and temperature is monotonic, so the greedy pick is order-independent by
        // construction.  What the order changes is the top_p CUT, so the fixture is asserted to be
        // order-SENSITIVE at the cut, which is a property of the fixture rather than of the kernel.
        int cut_spec = 0, cut_alt = 0;
        for (int t = 0; t < NT; ++t) {
            const std::vector<float> row(l.begin() + (std::ptrdiff_t) t * NV, l.begin() + (std::ptrdiff_t) (t + 1) * NV);
            cut_spec += reference_cut(row, p, false);
            cut_alt += reference_cut(row, p, true);
        }
        const bool distinguishable = (cut_spec != cut_alt);
        std::printf("  %-34s %s (survivors: spec %d, temp-first %d)\n", "order is observable on this fixture",
                    distinguishable ? "yes" : "*** NO - THE FIXTURE CANNOT SEE THE ORDER ***", cut_spec,
                    cut_alt);
        if (!distinguishable) ++bad;
        // greedy is still checked here, but as an ARGMAX check, not an order check
        bad += run("greedy over this fixture", l, NT, p, want);
    }

    // ---- fixture 3: greedy consumes NO random number.  Two runs with different seeds must agree, or the
    // seeded streams diverge between greedy and sampled runs - which docs/sampling.md §3 calls out.
    {
        strata::kernels::SamplerParams a; a.top_k = 20; a.top_p = 0.95f; a.temperature = 1.0f; a.greedy = true; a.seed = 1;
        strata::kernels::SamplerParams b = a; b.seed = 999999;
        std::mt19937 rng(5); std::normal_distribution<float> g(0.0f, 1.0f);  // NOLINT(bugprone-random-generator-seed): reproducible inputs
        std::vector<float> l((size_t) NV * NT);
        for (auto& v : l) v = g(rng);
        std::vector<int> wa((size_t) NT);
        for (int t = 0; t < NT; ++t) wa[(size_t) t] = reference_pick({l.begin() + (std::ptrdiff_t) t * NV, l.begin() + (std::ptrdiff_t) (t + 1) * NV}, a, false);
        float* d_l = nullptr; int *d_a = nullptr, *d_b = nullptr;
        d_l = static_cast<decltype(d_l)>(strata::parity::alloc_bytes(l.size() * sizeof(float)));
        d_a = static_cast<decltype(d_a)>(strata::parity::alloc_bytes((size_t) NT * sizeof(int)));
        d_b = static_cast<decltype(d_b)>(strata::parity::alloc_bytes((size_t) NT * sizeof(int)));
        strata::parity::copy_bytes_in(d_l, l.data(), l.size() * sizeof(float));
        strata::kernels::sample_tokens(d_l, NT, NV, nullptr, 0, a, d_a, nullptr);
        strata::kernels::sample_tokens(d_l, NT, NV, nullptr, 0, b, d_b, nullptr);
        std::vector<int> ga((size_t) NT), gb((size_t) NT);
        strata::parity::copy_bytes_out(ga.data(), d_a, ga.size() * sizeof(int));
        strata::parity::copy_bytes_out(gb.data(), d_b, gb.size() * sizeof(int));
        int mismatch = 0, wrong = 0;
        for (int t = 0; t < NT; ++t) {
            if (ga[(size_t) t] != gb[(size_t) t]) ++mismatch;
            if (ga[(size_t) t] != wa[(size_t) t]) ++wrong;
        }
        std::printf("  %-34s %s (seed-independent: %d differ; vs reference: %d wrong)\n",
                    "greedy ignores the seed", (!mismatch && !wrong) ? "matches" : "*** WRONG ***", mismatch,
                    wrong);
        bad += mismatch + wrong;
        }


    // ---- fixture 4: PENALTIES.  Two sub-cases, each built so the rule it tests decides the answer.
    {
        // host reference for the penalty stage, transcribed from llama_sampler_penalties_apply
        auto penal = [](float logit, int count, const strata::kernels::SamplerParams& p) {
            if (count <= 0) return logit;
            if (logit <= 0.0f) logit *= p.penalty_repeat; else logit /= p.penalty_repeat;
            logit -= (float) count * p.penalty_freq + (count > 0 ? 1.0f : 0.0f) * p.penalty_present;
            return logit;
        };
        auto pick = [&](const std::vector<float>& l, const std::vector<int>& hist,
                        const strata::kernels::SamplerParams& p, bool divide_unconditionally) {
            int best = 0; float bv = 0; bool first = true;
            for (int v = 0; v < (int) l.size(); ++v) {
                int c = 0; for (int h : hist) if (h == v) ++c;
                float s;
                if (divide_unconditionally && c > 0) {
                    s = l[(size_t) v] / p.penalty_repeat
                        - (float) c * p.penalty_freq - (c > 0 ? 1.0f : 0.0f) * p.penalty_present;
                } else {
                    s = penal(l[(size_t) v], c, p);
                }
                if (first || s > bv) { bv = s; best = v; first = false; }
            }
            return best;
        };

        const int NV2 = 8, NT2 = 2;
        strata::kernels::SamplerParams p; p.top_k = 0; p.top_p = 1.0f; p.temperature = 1.0f;
        p.greedy = true; p.penalty_last_n = 4; p.penalty_repeat = 2.0f;

        // A: ALL logits negative, so the multiply-or-divide rule decides the argmax
        std::vector<float> la((size_t) NV2 * NT2, -8.0f);
        for (int t = 0; t < NT2; ++t) {
            la[(size_t) t * NV2 + 0] = -1.0f;      // in the history -> penalised
            la[(size_t) t * NV2 + 1] = -1.2f;      // not penalised -> should win
        }
        std::vector<int> hist_a((size_t) NT2 * 4, -1);
        for (int t = 0; t < NT2; ++t) hist_a[(size_t) t * 4 + 0] = 0;
        std::vector<int> want_a((size_t) NT2), alt_a((size_t) NT2);
        for (int t = 0; t < NT2; ++t) {
            const std::vector<float> row(la.begin() + (std::ptrdiff_t) t * NV2, la.begin() + (std::ptrdiff_t) (t + 1) * NV2);
            const std::vector<int> h(hist_a.begin() + (std::ptrdiff_t) t * 4, hist_a.begin() + (std::ptrdiff_t) (t + 1) * 4);
            want_a[(size_t) t] = pick(row, h, p, false);
            alt_a[(size_t) t] = pick(row, h, p, true);      // divide unconditionally
        }
        const bool A_visible = want_a[0] != alt_a[0];
        std::printf("  %-34s %s (multiply-rule %d, divide-always %d)\n",
                    "multiply-or-divide is observable", A_visible ? "yes" : "*** NO ***", want_a[0],
                    alt_a[0]);
        if (!A_visible) ++bad;
        else bad += run("penalties: repeat on negatives", la, NT2, p, want_a, hist_a, 4);

        // B: the PRESENCE penalty is a boolean, so two occurrences cost the same as one.  The runner's margin
        // is inside the difference between one and two applications.
        std::vector<float> lb((size_t) NV2 * NT2, -8.0f);
        for (int t = 0; t < NT2; ++t) {
            lb[(size_t) t * NV2 + 0] = 5.0f;       // seen twice -> penalised ONCE (presence) + freq*2
            lb[(size_t) t * NV2 + 1] = 3.4f;       // unseen
        }
        std::vector<int> hist_b((size_t) NT2 * 4, -1);
        for (int t = 0; t < NT2; ++t) {
            hist_b[(size_t) t * 4 + 0] = 0;
            hist_b[(size_t) t * 4 + 1] = 0;        // twice
        }
        strata::kernels::SamplerParams q = p; q.penalty_present = 1.5f; q.penalty_freq = 0.0f;
        std::vector<int> want_b((size_t) NT2);
        for (int t = 0; t < NT2; ++t) {
            const std::vector<float> row(lb.begin() + (std::ptrdiff_t) t * NV2, lb.begin() + (std::ptrdiff_t) (t + 1) * NV2);
            const std::vector<int> h(hist_b.begin() + (std::ptrdiff_t) t * 4, hist_b.begin() + (std::ptrdiff_t) (t + 1) * 4);
            want_b[(size_t) t] = pick(row, h, q, false);
        }
        std::printf("  %-34s want token %d (with present=1.5, token 0 goes 5.0/2 - 1.5 = 1.0 vs token 1 at "
                    "3.4)\n", "presence penalty is a boolean", want_b[0]);
        bad += run("penalties: presence is boolean", lb, NT2, q, want_b, hist_b, 4);
    }

    // ---- fixture 5: TEMPERATURE 0 MUST STILL RETURN THE ARGMAX.  Regression test for a real bug.
    //
    // The greedy branch used to read `apply_penalties(l[v] * inv_t, ...)`.  `inv_t` is 0.0f whenever
    // temperature <= 0, so at temperature 0 EVERY logit became 0.0f and the argmax returned index 0 - the
    // sampler emitted token 0 forever, whatever the model predicted.  OpenAI clients send `temperature: 0`
    // for greedy decoding, so this was reachable from any ordinary client.
    //
    // It survived because EVERY other greedy fixture in this file sets temperature = 1.0f, where inv_t = 1.0
    // and the extra multiply is harmless.  The bug needs temperature <= 0 to appear, and no fixture used it.
    // The fixture below makes token 0 the WORST token in every row, so returning 0 is unambiguously wrong.
    {
        const int NV3 = 512, NT3 = 4;
        std::vector<float> l((size_t) NV3 * NT3, -5.0f);
        std::vector<int> want((size_t) NT3);
        for (int t = 0; t < NT3; ++t) {
            const int best = 100 + t;                    // the argmax is never token 0
            l[(size_t) t * NV3 + best] = 3.0f;
            l[(size_t) t * NV3 + 0] = -9.0f;             // token 0 is the worst in the row
            want[(size_t) t] = best;
        }
        strata::kernels::SamplerParams p0;
        p0.top_k = 0; p0.top_p = 1.0f; p0.temperature = 0.0f; p0.greedy = false;
        bad += run("T=0 greedy=false is the argmax", l, NT3, p0, want);

        strata::kernels::SamplerParams p1 = p0; p1.greedy = true;
        bad += run("T=0 greedy=true  is the argmax", l, NT3, p1, want);

        strata::kernels::SamplerParams p2 = p0; p2.greedy = true; p2.temperature = 1.0f;
        bad += run("T=1 greedy=true  is the argmax", l, NT3, p2, want);
    }

    // ---- fixture 6: PENALTIES IN THE SAMPLED CHAIN.  Fixture 4 pins the greedy (argmax) path; the sampled
    // chain gets its own reference (the full chain with the host Philox) and its own observability check: with
    // the penalties on, the history row's favourite must LOSE a pick it would win penalty-free.
    {
        const int NV2 = 8, NT2 = 2;
        strata::kernels::SamplerParams p;
        p.top_k = 5; p.top_p = 0.9f; p.temperature = 0.8f; p.seed = 9; p.counter = 0;
        p.penalty_last_n = 4; p.penalty_repeat = 3.0f; p.penalty_freq = 0.2f; p.penalty_present = 0.6f;

        std::vector<float> l((size_t) NV2 * NT2, -8.0f);
        std::vector<int> hist((size_t) NT2 * 4, -1);
        for (int t = 0; t < NT2; ++t) {
            float* row = l.data() + (size_t) t * NV2;
            row[0] = 9.0f; row[1] = 4.5f; row[2] = 4.4f; row[3] = 4.3f;   // token 0 leads clean (9 vs 4.5)
            hist[(size_t) t * 4 + 0] = 0;                                  // and falls to 2.2/2.0 penalised
            hist[(size_t) t * 4 + 1] = t == 1 ? 0 : -1;                    // (repeat 3, freq, presence)
        }
        std::vector<int> want((size_t) NT2), clean((size_t) NT2);
        strata::kernels::SamplerParams clean_p = p;
        clean_p.penalty_last_n = 0; clean_p.penalty_repeat = 1.0f;
        clean_p.penalty_freq = 0.0f; clean_p.penalty_present = 0.0f;
        for (int t = 0; t < NT2; ++t) {
            const std::vector<float> row(l.begin() + (std::ptrdiff_t) t * NV2, l.begin() + (std::ptrdiff_t) (t + 1) * NV2);
            const std::vector<int> h(hist.begin() + (std::ptrdiff_t) t * 4, hist.begin() + (std::ptrdiff_t) (t + 1) * 4);
            want[(size_t) t] = sampled_reference(row, h, p, t);
            clean[(size_t) t] = sampled_reference(row, h, clean_p, t);
        }
        const bool visible = want[0] != clean[0] || want[1] != clean[1];
        std::printf("  %-34s %s (penalised picks %d/%d, clean %d/%d)\n",
                    "sampled penalties are observable", visible ? "yes" : "*** NO ***", want[0], want[1],
                    clean[0], clean[1]);
        if (!visible) ++bad;
        else bad += run("sampled chain: penalties + top_k/p", l, NT2, p, want, hist, 4);
    }

    // ---- fixture 7: MIN_P.  The cut is a PREFIX of the descending top_k list (logit >= max + log(min_p)),
    // so the fixture asserts the survivor count moves with the threshold (the observability half) and that
    // the kernel's pick equals the reference's through the full sampled chain (the correctness half).
    {
        const int NV3 = 8, NT3 = 2;
        std::vector<float> l((size_t) NV3 * NT3, -8.0f);
        for (int t = 0; t < NT3; ++t) {
            float* row = l.data() + (size_t) t * NV3;
            row[0] = 4.0f; row[1] = 3.5f; row[2] = 3.2f; row[3] = 3.1f;   // gaps keep the cut off the
            row[4] = 2.0f;                                                // logf/rounding knife edge
        }
        strata::kernels::SamplerParams base;
        base.top_k = 6; base.top_p = 1.0f; base.temperature = 0.9f; base.seed = 77;

        int c0 = 0, c05 = 0, c09 = 0;
        for (int t = 0; t < NT3; ++t) {
            const std::vector<float> row(l.begin() + (std::ptrdiff_t) t * NV3, l.begin() + (std::ptrdiff_t) (t + 1) * NV3);
            strata::kernels::SamplerParams q = base; q.min_p = 0.0f;
            c0 += sampled_cut(row, {}, q);
            q.min_p = 0.5f; c05 += sampled_cut(row, {}, q);
            q.min_p = 0.9f; c09 += sampled_cut(row, {}, q);
        }
        const bool visible = c0 > c05 && c05 > c09 && c09 >= NT3;
        std::printf("  %-34s %s (survivors: min_p 0 -> %d, 0.5 -> %d, 0.9 -> %d)\n",
                    "min_p cut is observable", visible ? "yes" : "*** NO ***", c0, c05, c09);
        if (!visible) ++bad;

        for (float mp : {0.0f, 0.5f, 0.9f}) {
            strata::kernels::SamplerParams q = base; q.min_p = mp;
            std::vector<int> want((size_t) NT3);
            for (int t = 0; t < NT3; ++t) {
                const std::vector<float> row(l.begin() + (std::ptrdiff_t) t * NV3, l.begin() + (std::ptrdiff_t) (t + 1) * NV3);
                want[(size_t) t] = sampled_reference(row, {}, q, t);
            }
            char name[64];
            std::snprintf(name, sizeof name, "sampled chain: min_p=%.1f", (double) mp);
            bad += run(name, l, NT3, q, want);
        }
    }

    // ---- fixture 8: THE PENALTY WINDOW IS THE TAIL.  With an 8-entry history and penalty_last_n = 4, only
    // the LAST four entries count: a token punished in the old half must come back to full strength, and one
    // punished in the tail half stays down.  The reference counts the same tail; the observability check runs
    // the reference once more WITHOUT the clamp (counting all 8) and requires the picks to differ.
    {
        const int NV4 = 8;
        strata::kernels::SamplerParams p;
        p.top_k = 0; p.top_p = 1.0f; p.temperature = 1.0f; p.greedy = true;
        p.penalty_last_n = 4; p.penalty_repeat = 3.0f; p.penalty_freq = 0.3f; p.penalty_present = 0.5f;

        std::vector<float> l((size_t) NV4, -8.0f);
        l[0] = 6.0f; l[3] = 6.5f;                       // token 0 leads clean; token 3 is the tail offender
        std::vector<int> hist = {0, 0, 0, 0, 3, 3, 3, 3};   // token 0 old (out), token 3 in the tail

        auto pick_clamped = [&](bool clamp) {
            int best = 0; float bv = 0; bool first = true;
            for (int v = 0; v < NV4; ++v) {
                int c = 0;
                for (int i = 0; i < (clamp ? 4 : 8); ++i) if (hist[(size_t) (8 - (clamp ? 4 : 8)) + (size_t) i] == v) ++c;
                float logit = l[(size_t) v];
                if (c > 0) { logit = logit <= 0.0f ? logit * p.penalty_repeat : logit / p.penalty_repeat;
                             logit -= (float) c * p.penalty_freq + p.penalty_present; }
                if (first || logit > bv) { bv = logit; best = v; first = false; }
            }
            return best;
        };
        const int want = pick_clamped(true), unclamped = pick_clamped(false);
        const bool visible = want != unclamped;
        std::printf("  %-34s %s (clamped pick %d, full-history pick %d)\n",
                    "penalty window clamp is observable", visible ? "yes" : "*** NO ***", want, unclamped);
        if (!visible) ++bad;
        else bad += run("penalty window: tail only", {l.begin(), l.end()}, 1, p, {want}, hist, 8);
    }

    // ---- fixture 9: ONE PENALTIES STAGE (issue #53), against an independently computed distribution, not the
    // reference above (which had copied the kernel's mistake).  Two tokens with equal logits, token 0 in the
    // history, presence penalty 1.5, temperature 0.7: llama.cpp's chain gives token 0 the logit (0 - 1.5) / 0.7,
    // P = 1 / (1 + exp(1.5 / 0.7)) = 0.1050; a second penalty after the temperature made it 0.0255.  Over 8,000
    // draws the kernel's share of token 0 must be near 0.105 (4 sigma = 0.014), and its picks must equal the
    // reference's draw for draw.
    {
        const int NT9 = 8000;
        strata::kernels::SamplerParams p;
        p.top_k = 2; p.top_p = 1.0f; p.min_p = 0.0f; p.temperature = 0.7f; p.seed = 53; p.counter = 0;
        p.penalty_last_n = 1; p.penalty_repeat = 1.0f; p.penalty_freq = 0.0f; p.penalty_present = 1.5f;
        std::vector<float> l((size_t) 2 * NT9, 0.0f);
        std::vector<int> hist((size_t) NT9, 0);
        std::vector<int> want((size_t) NT9);
        int zeros = 0;
        for (int t = 0; t < NT9; ++t) {
            want[(size_t) t] = sampled_reference({0.0f, 0.0f}, {0}, p, t);
            zeros += want[(size_t) t] == 0;
        }
        const double expect = 1.0 / (1.0 + std::exp(1.5 / 0.7)), share = (double) zeros / NT9;
        const bool near = std::fabs(share - expect) < 0.014;
        std::printf("  %-34s %s (token 0 drawn %.4f of %d, expected %.4f; twice-penalised would be 0.0255)\n",
                    "one penalties stage (#53)", near ? "yes" : "*** NO ***", share, NT9, expect);
        if (!near) ++bad;
        bad += run("sampled chain: #53's example", l, NT9, p, want, hist, 1);
    }

    // ---- fixture 10: TOP_P BEFORE MIN_P (llama.cpp's order).  Probabilities 0.4 / 0.3 / 0.2 / 0.1, top_p 0.75,
    // min_p 0.3 (keeps p >= 0.12): top_p over all four keeps three (0.4 + 0.3 < 0.75 <= 0.9) and min_p keeps them;
    // min_p first would drop 0.1, renormalise, and top_p would then stop at two (0.444 + 0.333 >= 0.75).  So token
    // 2 must be drawn sometimes - never in the old order - and every pick must equal the reference's.
    {
        const int NT10 = 256;
        strata::kernels::SamplerParams p;
        p.top_k = 4; p.top_p = 0.75f; p.min_p = 0.3f; p.temperature = 1.0f; p.seed = 10; p.counter = 0;
        const float lp[4] = {std::log(0.4f), std::log(0.3f), std::log(0.2f), std::log(0.1f)};
        std::vector<float> row = {lp[0], lp[1], lp[2], lp[3], -30.0f, -30.0f, -30.0f, -30.0f};
        std::vector<float> l;
        for (int t = 0; t < NT10; ++t) l.insert(l.end(), row.begin(), row.end());
        std::vector<int> want((size_t) NT10);
        int twos = 0;
        for (int t = 0; t < NT10; ++t) {
            want[(size_t) t] = sampled_reference(row, {}, p, t);
            twos += want[(size_t) t] == 2;
        }
        std::printf("  %-34s %s (token 2 drawn %d of %d times)\n", "top_p before min_p is observable",
                    twos > 0 ? "yes" : "*** NO ***", twos, NT10);
        if (twos == 0) ++bad;
        bad += run("sampled chain: top_p then min_p", l, NT10, p, want);
    }

    // ---- fixture 11: A STALE HISTORY WITH last_n = 0 IS INERT (PR #59).  A caller can hand over a history buffer
    // from a previous penalised request while this request disables the penalties - the run must equal the
    // no-history run in both kernels, and the bitmap the launch did not size must stay untouched.
    {
        std::mt19937 rng(11); std::normal_distribution<float> g(0.0f, 1.0f);  // NOLINT(bugprone-random-generator-seed): reproducible inputs
        std::vector<float> l((size_t) NV * NT);
        for (auto& v : l) v = g(rng);
        std::vector<int> hist((size_t) NT * 8, -1);
        for (int t = 0; t < NT; ++t) hist[(size_t) t * 8] = 3;

        strata::kernels::SamplerParams p;
        p.top_k = 20; p.top_p = 0.95f; p.temperature = 0.8f; p.seed = 5;
        std::vector<int> want((size_t) NT);
        for (int t = 0; t < NT; ++t)
            want[(size_t) t] = sampled_reference({l.begin() + (std::ptrdiff_t) t * NV,
                                                  l.begin() + (std::ptrdiff_t) (t + 1) * NV}, {}, p, t);
        bad += run("stale history, last_n=0 (sampled)", l, NT, p, want, hist, 8);

        strata::kernels::SamplerParams gp = p; gp.greedy = true; gp.top_k = 0; gp.top_p = 1.0f;
        std::vector<int> gwant((size_t) NT);
        for (int t = 0; t < NT; ++t)
            gwant[(size_t) t] = reference_pick({l.begin() + (std::ptrdiff_t) t * NV,
                                                l.begin() + (std::ptrdiff_t) (t + 1) * NV}, gp, false);
        bad += run("stale history, last_n=0 (greedy)", l, NT, gp, gwant, hist, 8);
    }

    // ---- fixture 12: ONE HISTORY PER ROW (engine 0.1.19).  A verify window samples T rows, and row t's pick
    // follows the drafts 1..t: its penalties must count them.  The engine used to stage row 0 alone, so rows
    // 1..T-1 read slots nobody wrote.  Here every row gets `penalty_rows`' history and is pinned against a
    // per-row scalar reference; the fixture first asserts it can SEE the difference - with row 0's history
    // copied to every row (the nearest well-defined stand-in for the old staging) some row must pick differently.
    // Row t's own newest token (window[t]) is its favourite by a margin the presence penalty overturns.
    {
        auto greedy_pen = [](const std::vector<float>& l, const std::vector<int>& hist,
                             const strata::kernels::SamplerParams& p) {
            int best = 0; float bv = 0; bool first = true;
            for (int v = 0; v < (int) l.size(); ++v) {
                int c = 0; for (int h : hist) if (h == v) ++c;
                float s = l[(size_t) v];
                if (c > 0) {
                    if (s <= 0.0f) s *= p.penalty_repeat; else s /= p.penalty_repeat;
                    s -= (float) c * p.penalty_freq + p.penalty_present;
                }
                if (first || s > bv) { bv = s; best = v; first = false; }
            }
            return best;
        };
        std::mt19937 rng(12); std::normal_distribution<float> g(0.0f, 1.0f);  // NOLINT(bugprone-random-generator-seed): reproducible inputs
        const int TAIL = 5000;                           // longer than the widest window below
        std::vector<int32_t> tail((size_t) TAIL);
        for (auto& v : tail) v = (int32_t) (rng() % NV);
        int observable = 0, rows_checked = 0;
        for (int T : {1, 2, 4, 8}) {
            for (int H : {1, 64, 1024, 4096}) {
                std::vector<int32_t> window((size_t) T);
                for (int t = 0; t < T; ++t) window[(size_t) t] = (int32_t) (100 + 37 * t);   // distinct, in range
                std::vector<int32_t> rows((size_t) T * H);
                strata::kernels::penalty_rows(tail.data(), TAIL, window.data(), T, H, rows.data());
                std::vector<float> l((size_t) T * NV);
                for (auto& v : l) v = g(rng);
                for (int t = 0; t < T; ++t) l[(size_t) t * NV + window[(size_t) t]] = 5.0f;
                strata::kernels::SamplerParams gp;
                gp.greedy = true; gp.temperature = 0.0f; gp.top_k = 0; gp.top_p = 1.0f;
                gp.penalty_last_n = H; gp.penalty_present = 4.0f;
                strata::kernels::SamplerParams sp2;
                sp2.top_k = 20; sp2.top_p = 0.9f; sp2.temperature = 0.7f; sp2.seed = 1000 + (uint64_t) H;
                sp2.counter = 77; sp2.penalty_last_n = H; sp2.penalty_present = 4.0f; sp2.penalty_repeat = 1.1f;
                std::vector<int> gwant((size_t) T), swant((size_t) T), rows_int(rows.begin(), rows.end());
                for (int t = 0; t < T; ++t) {
                    const std::vector<float> lr(l.begin() + (std::ptrdiff_t) t * NV, l.begin() + (std::ptrdiff_t) (t + 1) * NV);
                    const std::vector<int> own(rows.begin() + (std::ptrdiff_t) t * H, rows.begin() + (std::ptrdiff_t) (t + 1) * H);
                    const std::vector<int> row0(rows.begin(), rows.begin() + H);
                    gwant[(size_t) t] = greedy_pen(lr, own, gp);
                    swant[(size_t) t] = sampled_reference(lr, own, sp2, t);
                    if (t > 0 && greedy_pen(lr, row0, gp) != gwant[(size_t) t]) ++observable;
                    ++rows_checked;
                }
                char name[64];
                std::snprintf(name, sizeof name, "per-row history T=%d H=%d greedy", T, H);
                bad += run(name, l, T, gp, gwant, rows_int, H);
                std::snprintf(name, sizeof name, "per-row history T=%d H=%d sampled", T, H);
                bad += run(name, l, T, sp2, swant, rows_int, H);
            }
        }
        std::printf("  %-34s %s (%d drafted rows pick differently with row 0's history, of %d rows)\n",
                    "per-row histories are observable", observable > 0 ? "yes" : "*** NO ***", observable,
                    rows_checked);
        if (observable == 0) ++bad;
    }

    // ---- fixture 13: HISTORY IDS OUTSIDE THE VOCABULARY ARE IGNORED.  The bitmap is sized for n_vocab bits;
    // an id >= n_vocab used to set a bit past its end (a shared-memory write out of bounds - compute-sanitizer
    // memcheck reports it).  They can never be a candidate, so the result equals the reference without them.
    {
        std::mt19937 rng(13); std::normal_distribution<float> g(0.0f, 1.0f);  // NOLINT(bugprone-random-generator-seed): reproducible inputs
        const int H = 16;
        std::vector<float> l((size_t) NV * NT);
        for (auto& v : l) v = g(rng);
        std::vector<int> hist((size_t) NT * H, -1), valid_only((size_t) NT * H, -1);
        const int junk[] = {NV, NV + 1000, 0x7fffffff, -5, 1 << 20};
        for (int t = 0; t < NT; ++t) {
            for (int j = 0; j < H; ++j) {
                const bool bogus = j % 3 == 0;
                const int v = bogus ? junk[(size_t) (j / 3) % 5] : (int) (rng() % NV);
                hist[(size_t) t * H + j] = v;
                if (!bogus) valid_only[(size_t) t * H + j] = v;
            }
            l[(size_t) t * NV + hist[(size_t) t * H + 1]] = 4.0f;     // a penalised favourite, so penalties matter
        }
        strata::kernels::SamplerParams gp;
        gp.greedy = true; gp.temperature = 0.0f; gp.top_k = 0; gp.top_p = 1.0f;
        gp.penalty_last_n = H; gp.penalty_present = 3.0f;
        strata::kernels::SamplerParams sp2 = gp;
        sp2.greedy = false; sp2.temperature = 0.8f; sp2.top_k = 20; sp2.top_p = 0.95f; sp2.seed = 13;
        std::vector<int> gwant((size_t) NT), swant((size_t) NT);
        for (int t = 0; t < NT; ++t) {
            const std::vector<float> lr(l.begin() + (std::ptrdiff_t) t * NV, l.begin() + (std::ptrdiff_t) (t + 1) * NV);
            const std::vector<int> ok(valid_only.begin() + (std::ptrdiff_t) t * H, valid_only.begin() + (std::ptrdiff_t) (t + 1) * H);
            {   // the greedy reference with the penalty (reference_pick has none)
                int best = 0; float bv = 0; bool first = true;
                for (int v = 0; v < NV; ++v) {
                    int c = 0; for (int h : ok) if (h == v) ++c;
                    float s = lr[(size_t) v];
                    if (c > 0) { if (s <= 0.0f) s *= gp.penalty_repeat; else s /= gp.penalty_repeat; s -= gp.penalty_present; }
                    if (first || s > bv) { bv = s; best = v; first = false; }
                }
                gwant[(size_t) t] = best;
            }
            swant[(size_t) t] = sampled_reference(lr, ok, sp2, t);
        }
        bad += run("out-of-vocab history ids (greedy)", l, NT, gp, gwant, hist, H);
        bad += run("out-of-vocab history ids (sampled)", l, NT, sp2, swant, hist, H);
    }

    // ---- fixture 14: THE top_k CONTRACT.  1..64 as given; 0 ("off") and anything wider use the widest list the
    // kernel keeps, 64 - and every row is written (the sampled kernel used to print an error for 0 and leave the
    // row unwritten, which a verify window then read as a token; `run` pre-fills -1 so that fails here).
    {
        std::mt19937 rng(14); std::normal_distribution<float> g(0.0f, 1.0f);  // NOLINT(bugprone-random-generator-seed): reproducible inputs
        std::vector<float> l((size_t) NV * NT);
        for (auto& v : l) v = g(rng) * 0.3f;             // flat: the 64-wide list matters to the draw
        strata::kernels::SamplerParams p64;
        p64.top_k = 64; p64.top_p = 1.0f; p64.temperature = 1.5f; p64.seed = 14;
        std::vector<int> want((size_t) NT);
        for (int t = 0; t < NT; ++t)
            want[(size_t) t] = sampled_reference({l.begin() + (std::ptrdiff_t) t * NV, l.begin() + (std::ptrdiff_t) (t + 1) * NV},
                                                 {}, p64, t);
        bad += run("sampled top_k=64", l, NT, p64, want);
        strata::kernels::SamplerParams p0 = p64; p0.top_k = 0;
        bad += run("sampled top_k=0 means 64", l, NT, p0, want);
        strata::kernels::SamplerParams p100 = p64; p100.top_k = 100;
        bad += run("sampled top_k=100 means 64", l, NT, p100, want);
        strata::kernels::SamplerParams pneg = p64; pneg.top_k = -3;
        bad += run("sampled top_k=-3 means 64", l, NT, pneg, want);
    }

    // ---- fixture 15: `penalty_rows`, host only, against the plain definition: row t = the last h tokens of
    // tail + window[0..t], -1 padded in front.  Covers a tail shorter than, equal to and longer than h, and row 0
    // equal to the single row the engine staged before 0.1.19.
    {
        int wrong = 0, cases = 0;
        for (int n_tail : {0, 1, 5, 63, 64, 65, 300}) {
            for (int T : {1, 3, 8}) {
                for (int h : {1, 4, 64, 100}) {
                    std::vector<int32_t> tail((size_t) n_tail), window((size_t) T);
                    for (int i = 0; i < n_tail; ++i) tail[(size_t) i] = 1000 + i;
                    for (int i = 0; i < T; ++i) window[(size_t) i] = 5000 + i;
                    std::vector<int32_t> rows((size_t) T * h, 12345);
                    strata::kernels::penalty_rows(tail.data(), n_tail, window.data(), T, h, rows.data());
                    for (int t = 0; t < T; ++t) {
                        std::vector<int32_t> seq(tail);
                        seq.insert(seq.end(), window.begin(), window.begin() + t + 1);
                        std::vector<int32_t> expect((size_t) h, -1);
                        const int take = (int) std::min<size_t>((size_t) h, seq.size());
                        for (int j = 0; j < take; ++j) expect[(size_t) (h - take) + (size_t) j] = seq[seq.size() - take + j];
                        if (!std::equal(expect.begin(), expect.end(), rows.begin() + (std::ptrdiff_t) t * h)) ++wrong;
                        ++cases;
                    }
                    // row 0 = the old single-row staging: consumed tail, then the fed-back head last
                    std::vector<int32_t> old((size_t) h, -1);
                    const int take0 = (int) std::min<int64_t>(h, (int64_t) n_tail + 1);
                    for (int j = 0; j < take0 - 1; ++j) old[(size_t) (h - take0) + (size_t) j] = tail[(size_t) (n_tail - (take0 - 1)) + (size_t) j];
                    old[(size_t) (h - 1)] = window[0];
                    if (!std::equal(old.begin(), old.end(), rows.begin())) ++wrong;
                    ++cases;
                }
            }
        }
        std::printf("  %-34s %s (%d of %d rows differ)\n", "penalty_rows layout", wrong ? "*** WRONG ***" : "matches",
                    wrong, cases);
        bad += wrong;
    }

    // A continuous stream and individual decode calls consume the same draw counters.
    {
        constexpr int count = 32, vocab = 16;
        std::vector<float> uniform((size_t) count * vocab, 0.0f);
        float* input = nullptr;
        int* output = nullptr;
        input = static_cast<decltype(input)>(strata::parity::alloc_bytes(uniform.size() * sizeof(float)));
        output = static_cast<decltype(output)>(strata::parity::alloc_bytes(count * sizeof(int)));
        strata::parity::copy_bytes_in(input, uniform.data(), uniform.size() * sizeof(float));
        strata::kernels::SamplerParams p;
        p.top_k = vocab; p.top_p = 1.0f; p.seed = 123; p.counter = (uint64_t(1) << 32) + 7;
        strata::kernels::sample_tokens(input, count, vocab, nullptr, 0, p, output, nullptr);
        std::vector<int> batch(count), singles(count), repeated(count);
        strata::parity::copy_bytes_out(batch.data(), output, count * sizeof(int));
        for (int i = 0; i < count; ++i) {
            auto one = p; one.counter += i;
            strata::kernels::sample_tokens(input, 1, vocab, nullptr, 0, one, output + i, nullptr);
        }
        strata::parity::copy_bytes_out(singles.data(), output, count * sizeof(int));
        strata::kernels::sample_tokens(input, count, vocab, nullptr, 0, p, output, nullptr);
        strata::parity::copy_bytes_out(repeated.data(), output, count * sizeof(int));
        bool varies = false;
        for (int i = 1; i < count; ++i) varies |= batch[i] != batch[0];
        const bool valid = batch == singles && batch == repeated && varies;
        std::printf("  sampler draw counter segmentation/repeat: %s\n", valid ? "PASS" : "FAIL");
        bad += !valid;
    }

    // Mixed request parameters in one launch must match separate sampler calls, including untouched rows.
    {
        constexpr int T = 6, V = 257, H = 8;
        std::vector<float> logits((size_t) T * V), bias((size_t) T * V, 0.0f);
        std::vector<int> history((size_t) T * H), initial(T, -123), want(T), got(T);
        std::vector<uint32_t> masks((size_t) T * ((V + 31) / 32), ~uint32_t(0));
        for (int t = 0; t < T; ++t) {
            for (int v = 0; v < V; ++v) logits[t * V + v] = float((v * 31 + t * 7) % 193) / 31.0f;
            for (int j = 0; j < H; ++j) history[t * H + j] = (t * 19 + j / 2) % V;
            bias[t * V + (t * 19) % V] = -100.0f;
            masks[(size_t) t * ((V + 31) / 32)] &= ~(1u << t);
        }
        auto* dl = static_cast<float*>(strata::parity::alloc_bytes(logits.size() * sizeof(float)));
        auto* db = static_cast<float*>(strata::parity::alloc_bytes(bias.size() * sizeof(float)));
        auto* dh = static_cast<int*>(strata::parity::alloc_bytes(history.size() * sizeof(int)));
        auto* dm = static_cast<uint32_t*>(strata::parity::alloc_bytes(masks.size() * sizeof(uint32_t)));
        auto* out = static_cast<int*>(strata::parity::alloc_bytes(T * sizeof(int)));
        auto* dp = static_cast<strata::kernels::SamplerParams*>(strata::parity::alloc_bytes(T * sizeof(strata::kernels::SamplerParams)));
        strata::parity::copy_bytes_in(dl, logits.data(), logits.size() * sizeof(float));
        strata::parity::copy_bytes_in(db, bias.data(), bias.size() * sizeof(float));
        strata::parity::copy_bytes_in(dh, history.data(), history.size() * sizeof(int));
        strata::parity::copy_bytes_in(dm, masks.data(), masks.size() * sizeof(uint32_t));
        std::vector<strata::kernels::SamplerParams> params(T);
        for (int t = 0; t < T; ++t) {
            auto& p = params[t];
            p.greedy = t % 2 == 0; p.temperature = p.greedy ? 0.0f : 0.7f;
            p.top_k = 5 + t; p.top_p = 0.9f; p.min_p = 0.05f;
            p.seed = 23 + t; p.counter = (uint64_t(1) << 32) + t;
            p.penalty_last_n = t + 1; p.penalty_repeat = 1.2f; p.penalty_freq = 0.2f; p.penalty_present = 0.3f;
            p.logit_bias = db + (size_t) t * V; p.allowed = dm + (size_t) t * ((V + 31) / 32);
            p.gumbel = t == 3;
            strata::kernels::sample_tokens(dl + (size_t) t * V, 1, V, dh + (size_t) t * H, H, p, out + t, nullptr);
        }
        strata::parity::copy_bytes_out(want.data(), out, T * sizeof(int));
        params[4].penalty_last_n = -1;
        want[4] = initial[4];
        strata::parity::copy_bytes_in(dp, params.data(), T * sizeof(params[0]));
        strata::parity::copy_bytes_in(out, initial.data(), T * sizeof(int));
        strata::kernels::sample_token_rows(dl, T, V, dh, H, dp, out, nullptr);
        strata::parity::copy_bytes_out(got.data(), out, T * sizeof(int));
        const bool valid = got == want;
        std::printf("  sampler mixed rows vs individual: %s\n", valid ? "PASS" : "FAIL");
        bad += !valid;
    }

    // ---- GUMBEL-MAX (XESTRATA_SPEC_GUMBEL, p.gumbel; upstream 6381df34).  (a) The kernel's pick equals the host
    // reference's, draw for draw, under the chains the server uses (top_k / top_p / min_p / temperature) - on a GPU with
    // FP64 (one without sums and hashes in float).  (b) It is an exact sample: over many counters the picks' frequencies
    // match the softmax of the surviving logits.  (c) It is a different stream from the inverse-CDF draw (the flag is
    // really read), and greedy rows ignore it.
    {
        auto sample_rows = [](const std::vector<float>& l, int T, const strata::kernels::SamplerParams& p) {
            float* d_l = static_cast<float*>(strata::parity::alloc_bytes(l.size() * sizeof(float)));
            int* d_o = static_cast<int*>(strata::parity::alloc_bytes((size_t) T * sizeof(int)));
            strata::parity::copy_bytes_in(d_l, l.data(), l.size() * sizeof(float));
            strata::kernels::sample_tokens(d_l, T, (int) (l.size() / (size_t) T), nullptr, 0, p, d_o, nullptr);
            std::vector<int> got((size_t) T);
            strata::parity::copy_bytes_out(got.data(), d_o, got.size() * sizeof(int));
            return got;
        };
        const int nv = 512, T = 16;
        std::vector<float> l((size_t) nv * T);
        {
            std::mt19937 rng(4242u);   // NOLINT(bugprone-random-generator-seed): a fixed fixture
            std::normal_distribution<float> gd(0.0f, 2.0f);
            for (auto& v : l) v = gd(rng);
        }
        if (strata::core::Runtime::get().compute().get_device().has(sycl::aspect::fp64)) {
            int wrong = 0, draws = 0;
            struct Chain { int top_k; float top_p, min_p, temp; };
            for (const Chain c : {Chain{20, 0.95f, 0.0f, 1.0f}, Chain{0, 1.0f, 0.0f, 0.7f}, Chain{40, 0.9f, 0.05f, 1.3f}}) {
                strata::kernels::SamplerParams p;
                p.top_k = c.top_k; p.top_p = c.top_p; p.min_p = c.min_p; p.temperature = c.temp;
                p.seed = 77; p.counter = 1000; p.gumbel = true;
                std::vector<int> want((size_t) T);
                for (int t = 0; t < T; ++t)
                    want[(size_t) t] = sampled_reference({l.begin() + (ptrdiff_t) t * nv, l.begin() + (ptrdiff_t) (t + 1) * nv},
                                                         {}, p, t);
                const std::vector<int> got = sample_rows(l, T, p);
                for (int t = 0; t < T; ++t) wrong += got[(size_t) t] != want[(size_t) t];
                draws += T;
            }
            std::printf("  %-34s %s (%d of %d draws differ)\n", "gumbel: kernel vs reference",
                        wrong ? "*** WRONG ***" : "matches", wrong, draws);
            bad += wrong;
        } else {
            std::printf("  %-34s skipped (no FP64: the kernel hashes and sums in float)\n", "gumbel: kernel vs reference");
        }

        // (b) frequencies: one 12-logit row, every row of a launch the same logits at its own counter
        const int nv2 = 12, R = 64, launches = 160;          // 10,240 draws
        const std::vector<float> row = {2.0f, 1.5f, 1.2f, 1.0f, 0.5f, 0.3f, 0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f};
        std::vector<float> lr;
        for (int r = 0; r < R; ++r) lr.insert(lr.end(), row.begin(), row.end());
        strata::kernels::SamplerParams g;
        g.top_k = 0; g.top_p = 1.0f; g.temperature = 1.0f; g.seed = 5; g.gumbel = true;
        std::vector<double> freq((size_t) nv2, 0.0);
        for (int k2 = 0; k2 < launches; ++k2) {
            g.counter = (uint64_t) k2 * R;
            for (int id : sample_rows(lr, R, g)) freq[(size_t) id] += 1.0;
        }
        double z = 0.0, tv = 0.0;
        for (float v : row) z += std::exp((double) v);
        for (int i = 0; i < nv2; ++i) tv += std::fabs(freq[(size_t) i] / (R * launches) - std::exp((double) row[(size_t) i]) / z);
        tv *= 0.5;
        const bool freq_bad = tv > 0.02;                     // 10,240 draws: total variation ~0.01 by chance
        std::printf("  %-34s %s (total variation %.4f over %d draws)\n", "gumbel: frequencies = softmax",
                    freq_bad ? "*** WRONG ***" : "matches", tv, R * launches);
        bad += freq_bad;

        // (c) the flag is read (a different stream than the inverse-CDF draw), and greedy ignores it
        strata::kernels::SamplerParams a; a.top_k = 20; a.top_p = 0.95f; a.temperature = 1.0f; a.seed = 9; a.counter = 3;
        strata::kernels::SamplerParams b = a; b.gumbel = true;
        const std::vector<int> ga = sample_rows(l, T, a), gb = sample_rows(l, T, b);
        int same = 0;
        for (int t = 0; t < T; ++t) same += ga[(size_t) t] == gb[(size_t) t];
        strata::kernels::SamplerParams ga2; ga2.greedy = true; ga2.temperature = 0.0f;
        strata::kernels::SamplerParams gb2 = ga2; gb2.gumbel = true;
        const bool greedy_same = sample_rows(l, T, ga2) == sample_rows(l, T, gb2);
        const bool flag_bad = same == T || !greedy_same;
        std::printf("  %-34s %s (%d of %d sampled picks equal the inverse-CDF ones; greedy %s)\n",
                    "gumbel: flag read, greedy unchanged", flag_bad ? "*** WRONG ***" : "matches", same, T,
                    greedy_same ? "unchanged" : "CHANGED");
        bad += flag_bad;

        // (d) the form's top-k cut (YASAKANI's Q35_SMP_K): 64 equal logits, top_k off - a draw is made only for the
        // first kGumbelK by (value, id), so the ids after them are never picked
        {
            const int nv3 = 64, R3 = 64, launches3 = 160;   // 10,240 draws
            const std::vector<float> l3((size_t) nv3 * R3, 0.0f);
            strata::kernels::SamplerParams g3;
            g3.top_k = 0; g3.top_p = 1.0f; g3.temperature = 1.0f; g3.seed = 11; g3.gumbel = true;
            int outside = 0;
            for (int k3 = 0; k3 < launches3; ++k3) {
                g3.counter = (uint64_t) k3 * R3;
                for (int id : sample_rows(l3, R3, g3)) outside += id >= strata::kernels::kGumbelK;
            }
            std::printf("  %-34s %s (%d of %d picks beyond the cut)\n", "gumbel: top-k cut",
                        outside ? "*** WRONG ***" : "matches", outside, R3 * launches3);
            bad += outside != 0;
        }

        // (e) the auto arm (XESTRATA_SPEC_GUMBEL=auto): set_gumbel_auto(true) makes a sampled request draw Gumbel with
        // p.gumbel clear - the arm the serve loop's measurement sets - and (false) takes it back off
        if (strata::kernels::gumbel_mode() == strata::kernels::GumbelMode::kAuto && !strata::kernels::exact_sums()) {
            strata::kernels::SamplerParams off;
            off.top_k = 20; off.top_p = 0.95f; off.temperature = 1.0f; off.seed = 21; off.counter = 5;
            strata::kernels::SamplerParams on = off; on.gumbel = true;
            const std::vector<int> a_off = sample_rows(l, T, off), a_on = sample_rows(l, T, on);
            strata::kernels::set_gumbel_auto(true);
            const std::vector<int> auto_on = sample_rows(l, T, off);
            strata::kernels::set_gumbel_auto(false);
            const std::vector<int> auto_off = sample_rows(l, T, off);
            const bool auto_bad = auto_on != a_on || auto_off != a_off;
            std::printf("  %-34s %s (the auto arm on/off matches the flag)\n", "gumbel: auto arm",
                        auto_bad ? "*** WRONG ***" : "matches");
            bad += auto_bad;
        }
    }

    // ---- FIXED-REFERENCE ENTROPY DYNAMIC TEMPERATURE (EDT): post-(top_k -> top_p -> min_p) Shannon entropy maps
    // sharp distributions (n_fin == 1 or H -> 0) to edt_min and K_ref-uniform distributions (H >= ln K_ref) to
    // edt_max, matching both the serial host reference and fixed-temperature runs at the endpoints.
    {
        const int nv_e = 64, nt_e = 32;
        std::vector<float> flat((size_t) nv_e * nt_e, -30.0f);
        std::vector<float> sharp((size_t) nv_e * nt_e, -30.0f);
        std::vector<float> mixed((size_t) nv_e * nt_e);
        std::mt19937 rng_e(202612u);   // NOLINT(bugprone-random-generator-seed): reproducible fixture
        std::normal_distribution<float> gd_e(0.0f, 1.4f);
        for (int t = 0; t < nt_e; ++t) {
            for (int v = 0; v < 8; ++v) flat[(size_t) t * nv_e + v] = 2.0f;   // 8 uniform survivors -> H = ln 8 -> edt_max
            sharp[(size_t) t * nv_e + 0] = 10.0f;                             // 1 min_p survivor -> alpha = 0 -> edt_min
            sharp[(size_t) t * nv_e + 1] = 2.0f;
            for (int v = 0; v < nv_e; ++v) mixed[(size_t) t * nv_e + v] = gd_e(rng_e);
        }
        strata::kernels::SamplerParams pe;
        pe.top_k = 20; pe.top_p = 0.95f; pe.min_p = 0.05f; pe.temperature = 0.6f;
        pe.edt = true; pe.edt_min = 0.30f; pe.edt_max = 0.80f; pe.edt_kref = 8.0f;
        pe.seed = 91; pe.counter = 500;

        strata::kernels::SamplerParams p_hi = pe; p_hi.edt = false; p_hi.temperature = 0.80f; p_hi.top_p = 1.0f;
        strata::kernels::SamplerParams p_flat = pe; p_flat.top_p = 1.0f;
        std::vector<int> want_flat((size_t) nt_e), want_hi((size_t) nt_e), want_mixed((size_t) nt_e);
        for (int t = 0; t < nt_e; ++t) {
            const std::vector<float> rf(flat.begin() + (ptrdiff_t) t * nv_e, flat.begin() + (ptrdiff_t) (t + 1) * nv_e);
            const std::vector<float> rm(mixed.begin() + (ptrdiff_t) t * nv_e, mixed.begin() + (ptrdiff_t) (t + 1) * nv_e);
            want_flat[(size_t) t] = sampled_reference(rf, {}, p_flat, t);
            want_hi[(size_t) t] = sampled_reference(rf, {}, p_hi, t);
            want_mixed[(size_t) t] = sampled_reference(rm, {}, pe, t);
        }
        const bool flat_matches_tmax = (want_flat == want_hi);
        std::printf("  %-34s %s\n", "edt: 8-uniform hits edt_max", flat_matches_tmax ? "yes" : "*** NO ***");
        if (!flat_matches_tmax) ++bad;
        bad += run("edt: flat kernel vs tmax", flat, nt_e, p_flat, want_hi);
        bad += run("edt: mixed kernel vs reference", mixed, nt_e, pe, want_mixed);

        std::vector<int> want_sharp((size_t) nt_e, 0);
        bad += run("edt: n_fin=1 survivor -> top id", sharp, nt_e, pe, want_sharp);
    }

    // ---- XeStrata-890M: the greedy pick that writes the rows' non-finite flags from its own pass
    // (sample_tokens_nonfinite) against sample_tokens and logits_nonfinite_rows: the picks and the 16 flags a row.
    // Clean rows, a NaN or an infinity in each slice in turn, in the last value of the row and in several slices at
    // once; the head's width and one that the slices do not divide.
    {
        namespace P = strata::parity;
        namespace K = strata::kernels;
        int wrong = 0, cases = 0;
        std::mt19937 rng(879u);   // NOLINT(bugprone-random-generator-seed): a fixed fixture
        std::normal_distribution<float> gd(0.0f, 2.0f);
        for (const int nv : {248320, 1000, 37}) {
            const int T = 8, NB = K::kNonfiniteBlocks, per = (nv + NB - 1) / NB;
            std::vector<float> l((size_t) nv * T);
            auto* d_l = static_cast<float*>(P::alloc_bytes(l.size() * sizeof(float)));
            auto* d_a = static_cast<int*>(P::alloc_bytes((size_t) T * sizeof(int)));
            auto* d_b = static_cast<int*>(P::alloc_bytes((size_t) T * sizeof(int)));
            auto* f_a = static_cast<uint32_t*>(P::alloc_bytes((size_t) T * NB * sizeof(uint32_t)));
            auto* f_b = static_cast<uint32_t*>(P::alloc_bytes((size_t) T * NB * sizeof(uint32_t)));
            for (int round = 0; round < NB + 3; ++round) {
                for (auto& v : l) v = gd(rng);
                for (int t = 0; t < T; ++t) {
                    float* row = l.data() + (size_t) t * nv;
                    const float poison = t % 2 == 1 ? std::numeric_limits<float>::quiet_NaN()
                                                    : t % 4 == 2 ? -std::numeric_limits<float>::infinity()
                                                                 : std::numeric_limits<float>::infinity();
                    if (round < NB) {            // one value in slice `round` (rows 0..5; rows 6 and 7 stay clean)
                        const int lo = round * per, hi = std::min(nv, lo + per);
                        if (t < 6 && lo < hi) row[lo + (int) (rng() % (unsigned) (hi - lo))] = poison;
                    } else if (round == NB) {    // the row's last value
                        if (t < 4) row[nv - 1] = poison;
                    } else if (round == NB + 1) {   // several slices
                        for (int i = 0; i < 5; ++i) row[(int) (rng() % (unsigned) nv)] = poison;
                    }                            // round NB + 2: every row clean
                }
                P::copy_bytes_in(d_l, l.data(), l.size() * sizeof(float));
                K::SamplerParams p; p.greedy = true; p.temperature = 0.0f;
                K::sample_tokens_nonfinite(d_l, T, nv, p, d_a, f_a, NB, nullptr);
                K::sample_tokens(d_l, T, nv, nullptr, 0, p, d_b, nullptr);
                K::logits_nonfinite_rows(d_l, T, nv, f_b, nullptr);
                std::vector<int> ga((size_t) T), gb((size_t) T);
                std::vector<uint32_t> fa((size_t) T * NB), fb((size_t) T * NB);
                P::copy_bytes_out(ga.data(), d_a, ga.size() * sizeof(int));
                P::copy_bytes_out(gb.data(), d_b, gb.size() * sizeof(int));
                P::copy_bytes_out(fa.data(), f_a, fa.size() * sizeof(uint32_t));
                P::copy_bytes_out(fb.data(), f_b, fb.size() * sizeof(uint32_t));
                ++cases;
                wrong += ga != gb || fa != fb;
            }
        }
        std::printf("  %-34s %s (%d of %d cases differ)\n", "greedy pick with non-finite flags",
                    wrong ? "*** WRONG ***" : "matches", wrong, cases);
        bad += wrong != 0;
    }

    std::printf("\nsampler: %d failures\n", bad);
    if (bad) return 1;
    if (selftest) std::printf("sampler_parity OK\n");
    return 0;
}

// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 the YASAKANI authors
// SPDX-FileCopyrightText: 2026 ruc1j
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT AND Apache-2.0
// Modified by the XeStrata contributors: adapted YASAKANI's Gumbel pick to draw
// from at most 20 candidates in the first work-item of each row.
// src/kernels/xe/sampler.cpp - the Xe port of Strata's src/kernels/cuda/sampler.cu: the sampler chain in llama.cpp's order
// (penalties -> top_k -> top_p -> min_p -> temperature -> pick), one work-group of 1024 per token over the
// vocabulary.  See the CUDA source for the order, the tie rule and the cost notes.
//
// The (value, index) argmax reductions are xor butterflies.  Their comparison is a total order (larger value, then
// smaller index), and lane 0 of a butterfly combines the same lanes in the same order as CUDA's shuffle-down tree.
#include "strata/kernels/sampler.hpp"
#include "xe_shuffle.hpp"
#include "strata/core/gpu.hpp"
#include "strata/core/runtime.hpp"
#include "strata/core/coupled_draft.hpp"
#include "strata/kernels/exact.hpp"
#include "device_caps.hpp"
#define STRATA_DEVICE_ARCH_TAG_TU xe_sampler
#include "strata/kernels/device_arch_tag.hpp"
#include "strata/platform/env.hpp"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <vector>

namespace strata::kernels {

// NF: the greedy pick that also writes the rows' non-finite flags (sample_tokens_nonfinite)
template <int THREADS, typename D, bool NF = false> class SampleKernel;   // asked for its work-group (work_group_upto_1024)
template <int THREADS> using SampleKernelDouble = SampleKernel<THREADS, double>;
template <int THREADS> using SampleKernelFloat = SampleKernel<THREADS, float>;

namespace {

constexpr int WARP = 32;
constexpr int KMAX = 64;

// Philox 4x32-10, counter-based on (seed, position)
inline void philox4x32_round(uint32_t& c0, uint32_t& c1, uint32_t& c2, uint32_t& c3, uint32_t k0, uint32_t k1) {
    const uint32_t hi0 = sycl::mul_hi(0x9E3779B9u, c0);
    const uint32_t hi1 = sycl::mul_hi(0xBB67AE85u, c2);
    const uint32_t lo0 = 0x9E3779B9u * c0;
    const uint32_t lo1 = 0xBB67AE85u * c2;
    const uint32_t n0 = hi1 ^ c1 ^ k0;
    const uint32_t n1 = lo1;
    const uint32_t n2 = hi0 ^ c3 ^ k1;
    const uint32_t n3 = lo0;
    c0 = n0; c1 = n1; c2 = n2; c3 = n3;
}

inline float philox_uniform(uint64_t seed, uint64_t counter) {
    uint32_t c0 = (uint32_t) counter, c1 = (uint32_t) (counter >> 32);
    uint32_t c2 = (uint32_t) seed, c3 = (uint32_t) (seed >> 32);
    for (int i = 0; i < 10; ++i) philox4x32_round(c0, c1, c2, c3, (uint32_t) i, 0u);
    return (float) (c0 >> 8) * (1.0f / 16777216.0f);   // 24 bits: uniform in [0,1), never 1.0
}

// GUMBEL-MAX COUPLING (XESTRATA_SPEC_GUMBEL=auto|0|1, upstream 6381df34, from llama.cpp-lab's --spec-coupled; the
// hash and the top-k cut are YASAKANI's smp_hash.cuh `kh_gumbel` and q35_sample.cu's version-3 pick).  The pick is
// argmax_i z_i + G_i with G_i a Gumbel noise hashed from (seed, counter, TOKEN ID) and z_i the temperature-scaled
// logit - exactly argmax(log p_i + Gumbel_i), an exact sample of p.  Unlike the inverse-CDF pick over a
// probability-sorted list, the noise a token gets does not depend on which other tokens survived the cut, so a
// drafter whose candidate set differs from the target's still agrees with it on the tokens they share.  The MTP
// drafter keys on the draft's token id (via sub_to_id), the target on its row's token id.
//
// Only the first kGumbelK (20) entries of the surviving list take a draw: the list comes in descending order, so
// they are its most likely tokens, and the tail's mass is the part a draw almost never reaches.  A draw is one
// 64-bit mix and two logs - and only the work-item that writes the row's answer makes it (the argument is the same
// for every work-item, and computing it 256 or 1024 times is what made this cost more than it saved on the B70).
// D float (a GPU without FP64): u from the hash's top 23 bits, still in (0, 1).
inline uint64_t kh_mix(uint64_t z) {
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

template <typename D>
inline D gumbel_noise(uint64_t seed, uint64_t counter, uint32_t token) {
    const uint64_t h = kh_mix(kh_mix(kh_mix(seed) ^ counter) ^ ((uint64_t) token * 0xD6E8FEB86659FD93ull));
    if constexpr (sizeof(D) == 8) {
        const D u = ((D) (h >> 12) + 0.5) * (1.0 / 4503599627370496.0);   // (0, 1), never 0 or 1
        return -sycl::log(-sycl::log(u));
    } else {
        // Exact 64-bit dyadic uniform v = 1 - u in [2^-64, 1 - 2^-24] via 64-bit clz so the upper Gumbel tail
        // -log(-log1p(-v)) retains full FP32 mantissa precision down to v = 2^-64 (G up to ~44.36) without FP64.
        const uint64_t nz = h | 1ull;
        const uint32_t lz = (uint32_t) sycl::clz(nz);
        const uint32_t mant = (uint32_t) ((nz << lz) >> 40) & 0x7FFFFFu;
        const float v = sycl::bit_cast<float>(((126u - lz) << 23) | mant);
        return -sycl::log(-sycl::log1p(-v));
    }
}

inline int history_count(const int* h, int n, int v) {
    int c = 0;
    for (int i = 0; i < n; ++i) if (h[i] == v) ++c;
    return c;
}

// row t's logit of token v with the request's logit_bias added, -inf where the grammar's mask bans v
inline float biased(const SamplerParams& p, const float* l, int v, int t, int n_vocab) {
    if (p.allowed != nullptr &&
        !((p.allowed[(size_t) t * (size_t) ((n_vocab + 31) / 32) + (size_t) (v >> 5)] >> (v & 31)) & 1u))
        return -std::numeric_limits<float>::infinity();
    const float* lb = (p.logit_bias_alt != nullptr && t >= 0 && t < 64 && ((p.logit_bias_alt_mask >> t) & 1ull))
                          ? p.logit_bias_alt
                          : p.logit_bias;
    return lb ? l[v] + lb[v] : l[v];
}

// llama_sampler_penalties_apply: the repeat penalty multiplies non-positive logits and divides positive ones; the
// presence penalty is a boolean
inline float apply_penalties(float logit, int count, const SamplerParams& p) {
    if (count <= 0) return logit;
    if (logit <= 0.0f) logit *= p.penalty_repeat;
    else               logit /= p.penalty_repeat;
    logit -= (float) count * p.penalty_freq + (count > 0 ? 1.0f : 0.0f) * p.penalty_present;
    return logit;
}

inline void argmax_step(const sycl::sub_group& sg, float& bv, int& best) {
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = strata_shfl_xor(sg, bv, off);
        const int oi = strata_shfl_xor(sg, best, off);
        if (ov > bv || (ov == bv && oi < best)) { bv = ov; best = oi; }
    }
}

// The penalty window's tail and its membership bitmap in local memory.  The bitmap is sized only when penalties
// are on, so it is used only for a non-empty window.
struct Window {
    const int* hrow = nullptr;
    int hlen = 0;
    bool use_bits = false;
};

template <int THREADS>
inline Window load_window(const sycl::nd_item<1>& it, const int* history, int history_len, int last_n, int n_vocab,
                          int t, unsigned* bits) {
    Window w;
    w.hrow = history ? history + (size_t) t * history_len : nullptr;
    if (w.hrow) {
        w.hlen = last_n < history_len ? last_n : history_len;
        if (w.hlen < 0) w.hlen = 0;
        w.hrow += history_len - w.hlen;          // the window is the TAIL
    }
    const int bits_words = (n_vocab + 31) / 32;
    w.use_bits = w.hrow != nullptr && w.hlen > 0 && bits_words > 0;
    if (w.use_bits) {
        const int tid = (int) it.get_local_id(0);
        for (int i = tid; i < bits_words; i += THREADS) bits[i] = 0u;
        sycl::group_barrier(it.get_group());
        for (int i = tid; i < w.hlen; i += THREADS) {
            const int v = w.hrow[i];
            if (v >= 0 && v < n_vocab) {   // an id outside the vocabulary is never a candidate
                sycl::atomic_ref<unsigned, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                 sycl::access::address_space::local_space>(bits[v >> 5]).fetch_or(1u << (v & 31));
            }
        }
        sycl::group_barrier(it.get_group());
    }
    return w;
}

inline int hit_count(const Window& w, const unsigned* bits, int v) {
    if (!w.use_bits || !(bits[v >> 5] & (1u << (v & 31)))) return 0;
    return history_count(w.hrow, w.hlen, v);
}

// The block argmax: per-lane strided scan (lowest index wins a tie), warp reduce, then warp 0 over the warp winners.
// Returns the winner in every work-item of warp 0; others get their own partial.
template <int THREADS, class Score>
inline void block_argmax(const sycl::nd_item<1>& it, int n_vocab, float* sv, int* si, Score score, float& wv, int& wi) {
    const sycl::sub_group sg = it.get_sub_group();
    const int tid = (int) it.get_local_id(0);
    float bv = -std::numeric_limits<float>::infinity();
    int best = n_vocab;   // "no candidate": loses every comparison to a real one
    for (int v = tid; v < n_vocab; v += THREADS) {
        float s;
        if (!score(v, s)) continue;
        if (s > bv) { bv = s; best = v; }
    }
    argmax_step(sg, bv, best);
    constexpr int NW = THREADS / WARP;
    const int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) { sv[warp] = bv; si[warp] = best; }
    sycl::group_barrier(it.get_group());
    wv = -std::numeric_limits<float>::infinity();
    wi = n_vocab;
    if (warp == 0) {
        wv = lane < NW ? sv[lane] : -std::numeric_limits<float>::infinity();
        wi = lane < NW ? si[lane] : n_vocab;
        argmax_step(sg, wv, wi);
    }
}

template <typename D>
inline D trav_uniform_dev(uint64_t seed, uint64_t pos, uint64_t key) {
    uint64_t z = (seed ^ key) * 0x9e3779b97f4a7c15ull + pos + 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    z ^= z >> 31;
    if constexpr (sizeof(D) == 8) {
        return (D) (z >> 11) * (D) (1.0 / 9007199254740992.0);
    } else {
        return (D) (uint32_t) (z >> 40) * (1.0f / 16777216.0f);
    }
}

// top_p, min_p, temperature and the pick over a row's top_k list (ids, logits in the selection order).  The inverse-CDF
// pick is computed redundantly by every work-item; the Gumbel pick is drawn by the row's first warp, one candidate a
// lane, and the warp's (value, index) argmax gives the row's pick (see below).
template <typename D>
inline int pick_from_list(const int* sel_ids, const float* sel_logit, int k, const SamplerParams& pp, int t,
                          const sycl::sub_group& sg, int tid, float* probability = nullptr,
                          const int32_t* sub_to_id = nullptr, SampleCandidates* out_cands = nullptr,
                          bool need_pick = true, spec::DraftDeviceOut* out_dist = nullptr, bool traversal_draw = false,
                          int draft_j = 0, bool gate_qmax = false) {
    float inv_t = pp.temperature > 0.0f ? 1.0f / pp.temperature : 0.0f;
    int n_keep = k;
    float mx = sel_logit[0];
    for (int i = 1; i < k; ++i) mx = sycl::fmax(mx, sel_logit[i]);
    if (pp.top_p < 1.0f) {
        D sum = 0;
        for (int i = 0; i < k; ++i) sum += sycl::exp((D) sel_logit[i] - (D) mx);
        D cum = 0;
        int cut = k;
        for (int i = 0; i < k; ++i) {
            cum += sycl::exp((D) sel_logit[i] - (D) mx) / sum;
            if (cum >= (D) pp.top_p) { cut = i + 1; break; }
        }
        if (cut < pp.min_keep) cut = pp.min_keep < k ? pp.min_keep : k;
        n_keep = cut;
    }
    if (pp.min_p > 0.0f) {
        const float thresh = sel_logit[0] + sycl::log(pp.min_p);
        for (int i = 0; i < n_keep; ++i)
            if (sel_logit[i] < thresh) { n_keep = i; break; }
    }
    if (n_keep < 1) n_keep = 1;
    if (pp.edt && pp.temperature > 0.0f && !pp.greedy) {
        const float neg_inf = -std::numeric_limits<float>::infinity();
        const float pos_inf = std::numeric_limits<float>::infinity();
        auto is_fin = [&](float x) { return x > neg_inf && x < pos_inf && x == x; };
        int n_fin = 0;
        D z_max = (D) 0;
        for (int i = 0; i < n_keep; ++i) {
            const float raw = sel_logit[i];
            if (is_fin(raw)) {
                const D z = (D) raw;
                z_max = (n_fin == 0) ? z : sycl::fmax(z_max, z);
                ++n_fin;
            }
        }
        D alpha = (D) 0;
        if (n_fin >= 2) {
            D sum_w = (D) 0;
            for (int i = 0; i < n_keep; ++i) {
                const float raw = sel_logit[i];
                if (is_fin(raw)) sum_w += sycl::exp((D) raw - z_max);
            }
            if (sum_w > (D) 0) {
                const D inv_sum = (D) 1 / sum_w;
                D entropy = (D) 0;
                for (int i = 0; i < n_keep; ++i) {
                    const float raw = sel_logit[i];
                    if (is_fin(raw)) {
                        const D p_i = sycl::exp((D) raw - z_max) * inv_sum;
                        if (p_i > (D) 0) entropy -= p_i * sycl::log(p_i);
                    }
                }
                const D kref = sycl::fmax((D) pp.edt_kref, (D) 1.000001);
                alpha = sycl::clamp(entropy / sycl::log(kref), (D) 0, (D) 1);
            }
        }
        const float raw_t = (float) ((D) pp.edt_min + ((D) pp.edt_max - (D) pp.edt_min) * alpha);
        inv_t = 1.0f / sycl::fmax(raw_t, 1.0e-6f);
    }
    if (out_cands != nullptr && tid == 0) {
        const float neg_inf = -std::numeric_limits<float>::infinity();
        int cnt = 0;
        for (int i = 0; i < n_keep && cnt < SampleCandidates::kMaxCand; ++i) {
            const float lv = sel_logit[i];
            if (lv > neg_inf && lv == lv) {
                out_cands[t].ids[cnt] = sub_to_id != nullptr ? sub_to_id[sel_ids[i]] : sel_ids[i];
                out_cands[t].val[cnt] = lv * inv_t;
                ++cnt;
            }
        }
        if (cnt == 0) {
            out_cands[t].ids[0] = sub_to_id != nullptr ? sub_to_id[sel_ids[0]] : sel_ids[0];
            out_cands[t].val[0] = 0.0f;
            cnt = 1;
        }
        out_cands[t].count = cnt;
    }
    if (!need_pick && !traversal_draw) return sel_ids[0];
    if (out_dist != nullptr && traversal_draw) {
        if (tid != 0) return sel_ids[0];
        const float neg_inf = -std::numeric_limits<float>::infinity();
        int32_t cand_sub[spec::kTravMaxK];
        int32_t cand_id[spec::kTravMaxK];
        float cand_val[spec::kTravMaxK];
        int n = 0;
        for (int i = 0; i < n_keep && n < spec::kTravMaxK; ++i) {
            const float lv = sel_logit[i];
            if (!(lv > neg_inf) || lv != lv) continue;
            cand_sub[n] = sel_ids[i];
            cand_id[n] = sub_to_id != nullptr ? sub_to_id[sel_ids[i]] : sel_ids[i];
            cand_val[n] = lv * inv_t;
            ++n;
        }
        if (n == 0) {
            cand_sub[0] = sel_ids[0];
            cand_id[0] = sub_to_id != nullptr ? sub_to_id[sel_ids[0]] : sel_ids[0];
            cand_val[0] = 0.0f;
            n = 1;
        }
        float top = cand_val[0];
        for (int i = 1; i < n; ++i) top = sycl::fmax(top, cand_val[i]);
        D w[spec::kTravMaxK];
        D sum = (D) 0;
        for (int i = 0; i < n; ++i) {
            w[i] = sycl::exp((D) cand_val[i] - (D) top);
            sum += w[i];
        }
        D q[spec::kTravMaxK];
        int32_t q_sub[spec::kTravMaxK];
        int32_t q_id[spec::kTravMaxK];
        int cnt = 0;
        D qsum = (D) 0;
        if (sum > (D) 0) {
            for (int i = 0; i < n; ++i) {
                const D qi = w[i] / sum;
                if (qi > (D) 0) {
                    q_sub[cnt] = cand_sub[i];
                    q_id[cnt] = cand_id[i];
                    q[cnt] = qi;
                    qsum += qi;
                    ++cnt;
                }
            }
        }
        if (cnt == 0) {
            q_sub[0] = cand_sub[0];
            q_id[0] = cand_id[0];
            q[0] = (D) 1;
            qsum = (D) 1;
            cnt = 1;
        } else if (qsum > (D) 0 && qsum != (D) 1) {
            for (int i = 0; i < cnt; ++i) q[i] /= qsum;
        }
        const uint64_t pos = pp.counter + (uint64_t) t;
        const uint64_t base = pos - (uint64_t) draft_j;
        const int32_t round = draft_j + 1;
        const D u = trav_uniform_dev<D>(pp.seed, base, spec::kTravKeyDraft + (uint64_t) round);
        D total = (D) 0;
        for (int i = 0; i < cnt; ++i) total += q[i];
        D c = u * total;
        int sel = cnt - 1;
        for (int i = 0; i < cnt; ++i) {
            c -= q[i];
            if (c < (D) 0) { sel = i; break; }
        }
        out_dist->seed = pp.seed;
        out_dist->base = base;
        out_dist->pos = pos;
        out_dist->status = 1;
        out_dist->round = round;
        out_dist->x = q_id[sel];
        out_dist->count = cnt;
        out_dist->q_is_fp64 = (sizeof(D) == 8) ? 1 : 0;
        out_dist->pad = 0;
        for (int i = 0; i < spec::kTravMaxK; ++i) {
            out_dist->ids[i] = i < cnt ? q_id[i] : -1;
            if (i < cnt) {
                if constexpr (sizeof(D) == 8) {
                    out_dist->q_bits[i] = sycl::bit_cast<uint64_t>(q[i]);
                } else {
                    out_dist->q_bits[i] = (uint64_t) sycl::bit_cast<uint32_t>(q[i]);
                }
            } else {
                out_dist->q_bits[i] = 0;
            }
        }
        if (probability != nullptr) {
            D confidence = q[sel];
            if (gate_qmax) {
                confidence = 0;
                for (int i = 0; i < cnt; ++i) confidence = sycl::fmax(confidence, q[i]);
            }
            *probability = (float) confidence;
        }
        return q_sub[sel];
    }
    // a Gumbel pick draws over the top kGumbelK of the survivors only (the list is descending, so its first entries
    // are the most likely); every other pick walks the whole surviving list
    const int nb = pp.gumbel && n_keep > kGumbelK ? kGumbelK : n_keep;
    auto scaled = [&](int i) { return sel_logit[i] * inv_t; };
    float smx = scaled(0);
    for (int i = 1; i < nb; ++i) smx = sycl::fmax(smx, scaled(i));
    D sum = 0;
    if (!pp.gumbel || probability != nullptr)   // a Gumbel pick only needs the sums of the exp for `probability`
        for (int i = 0; i < nb; ++i) sum += sycl::exp((D) scaled(i) - (D) smx);
    int selected = nb - 1;
    int pick = sel_ids[selected];
    if (pp.gumbel) {
        // the row's first warp draws: lane i takes candidate i (one 64-bit mix and two logs a lane, in parallel), and
        // the warp's (value, index) argmax gives the pick; the other warps' work-items have nothing to draw
        if (tid >= WARP) return pick;
        D best = -std::numeric_limits<D>::infinity();
        int bi = nb;
        if (tid < nb) {
            const int id = sub_to_id != nullptr ? sub_to_id[sel_ids[tid]] : sel_ids[tid];
            best = (D) scaled(tid) - (D) smx + gumbel_noise<D>(pp.seed, pp.counter + (uint64_t) t, (uint32_t) id);
            bi = tid;
        }
        for (int off = WARP / 2; off > 0; off >>= 1) {   // the same total order as argmax_step: larger value, then lower index
            const D ov = strata_shfl_xor(sg, best, off);
            const int oi = strata_shfl_xor(sg, bi, off);
            if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
        }
        if (tid == 0 && bi < nb) { pick = sel_ids[bi]; selected = bi; }
    } else {
        const float u = philox_uniform(pp.seed, pp.counter + (uint64_t) t);
        D cum = 0;
        for (int i = 0; i < n_keep; ++i) {
            cum += sycl::exp((D) scaled(i) - (D) smx) / sum;
            if ((D) u < cum) { pick = sel_ids[i]; selected = i; break; }
        }
    }
    if (probability) *probability = (float) ((gate_qmax ? (D) 1 : sycl::exp((D) scaled(selected) - (D) smx)) / sum);
    return pick;
}

}  // namespace

namespace {
// The sampler's kernel with THREADS work-items a token (1024 where the device takes it: the argmax and the top-k are
// the same with any count, ties going to the lowest id); D sums the kept probabilities, double where the device has
// FP64 and float elsewhere (device_caps.hpp)
template <int THREADS, typename D, bool NF = false>
sycl::event sample_launch(sycl::queue& q, const float* logits, int n_tokens, int n_vocab, const int* history,
                          int history_len, SamplerParams pp, bool greedy, size_t words, int* out,
                          const SamplerParams* rows = nullptr, bool gumbel = false,
                          SampleCandidates* out_cands = nullptr, uint32_t* nf = nullptr, int nf_blocks = 0) {
    // NF: the row in nf_blocks slices of per_block logits, a flag each (logits_nonfinite_rows' layout)
    const int per_block = NF ? (n_vocab + nf_blocks - 1) / nf_blocks : n_vocab;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<unsigned, 1> bits(sycl::range<1>(words), h);
        sycl::local_accessor<float, 1> sv(sycl::range<1>(THREADS / WARP), h);
        sycl::local_accessor<int, 1> si(sycl::range<1>(THREADS / WARP), h);
        sycl::local_accessor<int, 1> sel_ids(sycl::range<1>(KMAX), h);
        sycl::local_accessor<float, 1> sel_logit(sycl::range<1>(KMAX), h);
        h.parallel_for<SampleKernel<THREADS, D, NF>>(sycl::nd_range<1>((size_t) n_tokens * THREADS, THREADS),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(THREADS), sycl::reqd_sub_group_size(WARP)]] {
            const int t = (int) it.get_group(0);
            const int tid = (int) it.get_local_id(0);
            const sycl::sub_group sg = it.get_sub_group();
            SamplerParams row = rows ? rows[t] : pp;
            if (rows && row.penalty_last_n < 0) return;
            row.gumbel = row.gumbel || gumbel;
            const int draw_row = rows ? 0 : t;
            const float* l = logits + (size_t) t * n_vocab;
            unsigned* b = &bits[0];
            const Window w = load_window<THREADS>(it, history, history_len, row.penalty_last_n, n_vocab, t, b);

            if (rows ? (row.greedy || row.temperature <= 0.0f) : greedy) {
                float wv;
                int wi;
                // NF: the slices in which this item met a non-finite logit, a bit each.  The item's values go up, so
                // the slice of a value is found by stepping, not dividing; the test is on the bits (exponent all
                // ones), so a fast-math build cannot fold it away.
                uint32_t bad = 0;
                unsigned blk = 0;
                int blk_end = 0;
                if constexpr (NF) blk_end = per_block;
                block_argmax<THREADS>(it, n_vocab, &sv[0], &si[0], [&](int v, float& s) {
                    if constexpr (NF) {
                        while (v >= blk_end) { ++blk; blk_end += per_block; }
                        bad |= (uint32_t) ((sycl::bit_cast<uint32_t>(l[v]) & 0x7f800000u) == 0x7f800000u) << blk;
                    }
                    s = apply_penalties(biased(row, l, v, draw_row, n_vocab), hit_count(w, b, v), row);
                    return true;
                }, wv, wi);
                if constexpr (NF) {
                    bad = sycl::reduce_over_group(it.get_group(), bad, sycl::bit_or<uint32_t>());
                    if (tid < nf_blocks) nf[(size_t) t * (size_t) nf_blocks + (size_t) tid] = (bad >> (unsigned) tid) & 1u;
                }
                // a tie between two -inf candidates leaves wi == n_vocab, and the serial version answered 0
                if (tid == 0) {
                    const int id = (wi < n_vocab) ? wi : 0;
                    if (out != nullptr) out[t] = id;
                    if (out_cands != nullptr) {
                        out_cands[t].count = 1;
                        out_cands[t].ids[0] = id;
                        out_cands[t].val[0] = 0.0f;
                    }
                }
                return;
            }

            int k = (row.top_k > 0 && row.top_k < KMAX) ? row.top_k : KMAX;
            if (k > n_vocab) k = n_vocab;

            // top_k: k rounds of a block argmax over the not-yet-taken
            for (int i = 0; i < k; ++i) {
                float wv;
                int wi;
                block_argmax<THREADS>(it, n_vocab, &sv[0], &si[0], [&](int v, float& s) {
                    for (int j = 0; j < i; ++j) if (sel_ids[j] == v) return false;
                    s = apply_penalties(biased(row, l, v, draw_row, n_vocab), hit_count(w, b, v), row);
                    return true;
                }, wv, wi);
                if (tid == 0) { sel_ids[i] = (wi < n_vocab) ? wi : 0; sel_logit[i] = wv; }
                sycl::group_barrier(it.get_group());
            }

            const int pick = pick_from_list<D>(&sel_ids[0], &sel_logit[0], k, row, draw_row, sg, tid, nullptr, nullptr,
                                               out_cands, out != nullptr);
            if (tid == 0 && out != nullptr) out[t] = pick;
        });
    });
}

// The sampled path split over the GPU (upstream 47d6894): the top_k list is the first k logits in the selection
// order - the penalised value descending, the id ascending; NaN and -inf are never taken - which the kernel above
// builds with k argmaxes over the whole row on one work-group.  The first k of the row lie within the first k of
// each block of SPLIT_BL logits, and lists of blocks taken in id order, concatenated, keep equal values in id order:
// stage 1 takes each block's first k on a work-group of its own, stage 2 the row's first k from the blocks' lists,
// then the same pick.  The same list, so the same token.
constexpr int SPLIT_BL = 4096;   // logits a block
constexpr int SPLIT_T = 256;     // work-items a group, both stages
constexpr int SPLIT_MAX = 4096;  // the most list entries a row's stage 2 takes (blocks x k)

// one round of an argmax over a work-group's `n` local values (index order is the id order): the winning index, or
// `n` for none
inline void group_argmax_local(const sycl::nd_item<2>& it, const float* val, const uint8_t* taken, int n, float* sv,
                               int* si, float& wv, int& wi) {
    const sycl::sub_group sg = it.get_sub_group();
    const int tid = (int) it.get_local_id(1);
    float bv = -std::numeric_limits<float>::infinity();
    int best = n;
    for (int c = tid; c < n; c += SPLIT_T) {
        if (taken[c]) continue;
        const float x = val[c];
        if (x > bv) { bv = x; best = c; }
    }
    argmax_step(sg, bv, best);
    const int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) { sv[warp] = bv; si[warp] = best; }
    sycl::group_barrier(it.get_group());
    wv = -std::numeric_limits<float>::infinity();
    wi = n;
    if (warp == 0) {
        constexpr int nw = SPLIT_T / WARP;
        wv = lane < nw ? sv[lane] : -std::numeric_limits<float>::infinity();
        wi = lane < nw ? si[lane] : n;
        argmax_step(sg, wv, wi);
    }
}

sycl::event split_stage1(sycl::queue& q, const float* logits, int n_tokens, int n_vocab, const int* history,
                         int history_len, SamplerParams pp, int k, int nb, float* lv, int* li) {
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sc(sycl::range<1>(SPLIT_BL), h);
        sycl::local_accessor<uint8_t, 1> taken(sycl::range<1>(SPLIT_BL), h);
        sycl::local_accessor<unsigned, 1> bits(sycl::range<1>(SPLIT_BL / 32), h);
        sycl::local_accessor<float, 1> sv(sycl::range<1>(SPLIT_T / WARP), h);
        sycl::local_accessor<int, 1> si(sycl::range<1>(SPLIT_T / WARP + 1), h);
        h.parallel_for(sycl::nd_range<2>({(size_t) n_tokens, (size_t) nb * SPLIT_T}, {1, (size_t) SPLIT_T}),
                       [=](sycl::nd_item<2> it) [[sycl::reqd_work_group_size(1, SPLIT_T), sycl::reqd_sub_group_size(WARP)]] {
            const int t = (int) it.get_group(0), j = (int) it.get_group(1), tid = (int) it.get_local_id(1);
            const int base = j * SPLIT_BL, n = sycl::min(SPLIT_BL, n_vocab - base);
            const float* l = logits + (size_t) t * n_vocab;
            // the penalty window, as load_window takes it, as a bitmap of this block's ids
            const int* hrow = history ? history + (size_t) t * history_len : nullptr;
            int hlen = 0;
            if (hrow) {
                hlen = pp.penalty_last_n < history_len ? pp.penalty_last_n : history_len;
                if (hlen < 0) hlen = 0;
                hrow += history_len - hlen;
            }
            const bool use_bits = hrow != nullptr && hlen > 0;
            if (use_bits) {
                for (int i = tid; i < SPLIT_BL / 32; i += SPLIT_T) bits[i] = 0u;
                sycl::group_barrier(it.get_group());
                for (int i = tid; i < hlen; i += SPLIT_T) {
                    const int v = hrow[i] - base;
                    if (v >= 0 && v < n)
                        sycl::atomic_ref<unsigned, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                         sycl::access::address_space::local_space>(bits[v >> 5]).fetch_or(1u << (v & 31));
                }
                sycl::group_barrier(it.get_group());
            }
            for (int c = tid; c < n; c += SPLIT_T) {
                const int cnt = use_bits && (bits[c >> 5] & (1u << (c & 31))) ? history_count(hrow, hlen, base + c) : 0;
                sc[c] = apply_penalties(biased(pp, l, base + c, t, n_vocab), cnt, pp);
                taken[c] = 0;
            }
            sycl::group_barrier(it.get_group());
            float* ov = lv + ((size_t) t * nb + j) * k;
            int* oi = li + ((size_t) t * nb + j) * k;
            for (int i = 0; i < k; ++i) {
                float wv;
                int wi;
                group_argmax_local(it, &sc[0], &taken[0], n, &sv[0], &si[0], wv, wi);
                if (tid == 0) {
                    ov[i] = wv;
                    oi[i] = wi < n ? base + wi : n_vocab;   // n_vocab: no candidate left
                    if (wi < n) taken[wi] = 1;
                    si[SPLIT_T / WARP] = wi < n;
                }
                sycl::group_barrier(it.get_group());
                if (!si[SPLIT_T / WARP]) {   // none left: the rest of the list is empty
                    for (int r = i + 1 + tid; r < k; r += SPLIT_T) {
                        ov[r] = -std::numeric_limits<float>::infinity();
                        oi[r] = n_vocab;
                    }
                    break;
                }
            }
        });
    });
}

template <typename D>
sycl::event split_stage2(sycl::queue& q, int n_tokens, int n_vocab, SamplerParams pp, int k, int nb, const float* lv,
                         const int* li, int* out, const SamplerParams* device_params = nullptr,
                         const int32_t* step_rec = nullptr, const int32_t* sub_to_id = nullptr,
                         int32_t* ring_out = nullptr, float* probability = nullptr,
                         SampleCandidates* out_cands = nullptr, spec::DraftDeviceOut* out_dist = nullptr,
                         bool traversal_draw = false, int draft_j = 0, bool gate_qmax = false) {
    const int m = nb * k;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> cv(sycl::range<1>((size_t) m), h);
        sycl::local_accessor<int, 1> ci(sycl::range<1>((size_t) m), h);
        sycl::local_accessor<uint8_t, 1> taken(sycl::range<1>((size_t) m), h);
        sycl::local_accessor<float, 1> sv(sycl::range<1>(SPLIT_T / WARP), h);
        sycl::local_accessor<int, 1> si(sycl::range<1>(SPLIT_T / WARP), h);
        sycl::local_accessor<int, 1> sel_ids(sycl::range<1>(KMAX), h);
        sycl::local_accessor<float, 1> sel_logit(sycl::range<1>(KMAX), h);
        h.parallel_for(sycl::nd_range<2>({(size_t) n_tokens, (size_t) SPLIT_T}, {1, (size_t) SPLIT_T}),
                       [=](sycl::nd_item<2> it) [[sycl::reqd_work_group_size(1, SPLIT_T), sycl::reqd_sub_group_size(WARP)]] {
            const int t = (int) it.get_group(0), tid = (int) it.get_local_id(1);
            const sycl::sub_group sg = it.get_sub_group();
            for (int c = tid; c < m; c += SPLIT_T) {
                const int id = li[(size_t) t * m + c];
                // an empty entry is never a candidate (the stage-1 sentinel)
                cv[c] = id < n_vocab ? lv[(size_t) t * m + c] : -std::numeric_limits<float>::infinity();
                ci[c] = id;
                taken[c] = 0;
            }
            sycl::group_barrier(it.get_group());
            for (int i = 0; i < k; ++i) {
                float wv;
                int wi;
                group_argmax_local(it, &cv[0], &taken[0], m, &sv[0], &si[0], wv, wi);
                if (tid == 0) {
                    sel_ids[i] = wi < m ? ci[wi] : 0;   // as the one-group kernel: no candidate answers id 0
                    sel_logit[i] = wv;
                    if (wi < m) taken[wi] = 1;
                }
                sycl::group_barrier(it.get_group());
            }
            SamplerParams chain = device_params ? *device_params : pp;
            int keep = device_params ? ((chain.top_k > 0 && chain.top_k < KMAX) ? chain.top_k : KMAX) : k;
            keep = sycl::min(keep, n_vocab);
            if (step_rec) chain.counter = core::coupled_draft_counter(step_rec[0]);
            float prob = 0;
            const bool need_pick = out != nullptr || ring_out != nullptr || probability != nullptr;
            const int pick = pick_from_list<D>(&sel_ids[0], &sel_logit[0], keep, chain, t, sg, tid, &prob, sub_to_id,
                                               out_cands, need_pick, out_dist, traversal_draw, draft_j, gate_qmax);
            if (tid == 0) {
                const int id = sub_to_id ? sub_to_id[pick] : pick;
                if (out != nullptr) out[t] = id;
                if (ring_out) *ring_out = id;
                if (probability) *probability = prob;
            }
        });
    });
}

// the lists' scratch: grown on demand, never freed while the process runs (an event may still read the old one)
struct SplitScratch {
    std::mutex mu;
    void* p = nullptr;
    size_t bytes = 0;
    std::vector<void*> retired;
};
void* split_scratch(sycl::queue& q, size_t bytes) {
    static SplitScratch sc;
    std::lock_guard<std::mutex> lock(sc.mu);
    if (sc.bytes < bytes) {
        void* p = sycl::malloc_device(bytes, q);
        if (p == nullptr) return nullptr;
        if (sc.p) sc.retired.push_back(sc.p);
        sc.p = p;
        sc.bytes = bytes;
    }
    return sc.p;
}

std::atomic<bool> g_gumbel_arm{false};   // the auto arm for the request now decoding

}  // namespace

GumbelMode gumbel_mode() {
    static const GumbelMode m = [] {
        const char* e = strata::env_get("SPEC_GUMBEL");
        if (e == nullptr || e[0] == '\0' || std::strcmp(e, "auto") == 0) return GumbelMode::kAuto;
        return std::strcmp(e, "0") == 0 ? GumbelMode::kOff : GumbelMode::kOn;
    }();
    return m;
}

void set_gumbel_auto(bool on) { g_gumbel_arm.store(on, std::memory_order_relaxed); }

bool gumbel_active() {
    switch (gumbel_mode()) {
        case GumbelMode::kOn: return true;
        case GumbelMode::kOff: return false;
        case GumbelMode::kAuto: break;
    }
    return !exact_sums() && g_gumbel_arm.load(std::memory_order_relaxed);
}

void sample_tokens_nonfinite(const float* logits, int n_tokens, int n_vocab, const SamplerParams& p, int* out,
                             uint32_t* flags, int n_blocks, void* stream) {
    if (n_tokens <= 0 || n_vocab <= 0) return;
    if (!(p.greedy || p.temperature <= 0.0f) || flags == nullptr || n_blocks < 1 || n_blocks > 32)
        throw core::DeviceError("sample_tokens_nonfinite: a greedy pick and 1..32 slices a row");
    auto& q = core::Runtime::get().stream(stream);
    static const bool old_sampler = strata::env_get("OLD_SAMPLER") != nullptr;
    // Multi-block parallel greedy argmax + non-finite slice bitmask on large vocabularies when no bias/mask is active:
    // keeps full GPU bandwidth at T=1..8 (64 work-groups per token) while fusing logits_nonfinite_rows into the same
    // pass over `logits`.
    constexpr int kGreedyBlocks = 64;
    constexpr int kGreedyWg = 256;
    if (!old_sampler && n_vocab >= 4096 && p.logit_bias == nullptr && p.allowed == nullptr) {
        const size_t need = (size_t) n_tokens * kGreedyBlocks * (sizeof(float) + sizeof(int) + sizeof(uint32_t));
        if (void* scratch = split_scratch(q, need)) {
            auto* bv = static_cast<float*>(scratch);
            auto* bi = reinterpret_cast<int*>(bv + (size_t) n_tokens * kGreedyBlocks);
            auto* bf = reinterpret_cast<uint32_t*>(bi + (size_t) n_tokens * kGreedyBlocks);
            const int per_block = (n_vocab + n_blocks - 1) / n_blocks;
            q.submit([&](sycl::handler& h) {
                constexpr int kNw = kGreedyWg / WARP;
                sycl::local_accessor<float, 1> sv(sycl::range<1>(kNw), h);
                sycl::local_accessor<int, 1> si(sycl::range<1>(kNw), h);
                h.parallel_for(
                    sycl::nd_range<2>({(size_t) n_tokens, (size_t) kGreedyBlocks * kGreedyWg}, {1, kGreedyWg}),
                    [=](sycl::nd_item<2> it) [[sycl::reqd_work_group_size(1, kGreedyWg), sycl::reqd_sub_group_size(WARP)]] {
                        const int t = (int) it.get_group(0);
                        const int blk = (int) it.get_group(1);
                        const int tid = (int) it.get_local_id(1);
                        const int gid = blk * kGreedyWg + tid;
                        const int stride = kGreedyBlocks * kGreedyWg;
                        const float* row = logits + (size_t) t * (size_t) n_vocab;
                        float best_v = -std::numeric_limits<float>::infinity();
                        int best_i = n_vocab;
                        uint32_t bad = 0;
                        unsigned sl = gid < n_vocab ? (unsigned) (gid / per_block) : 0u;
                        int sl_end = (int) (sl + 1u) * per_block;
                        for (int v = gid; v < n_vocab; v += stride) {
                            while (v >= sl_end) { ++sl; sl_end += per_block; }
                            const float s = row[v];
                            bad |= (uint32_t) ((sycl::bit_cast<uint32_t>(s) & 0x7f800000u) == 0x7f800000u) << sl;
                            if (s > best_v || (s == best_v && v < best_i)) { best_v = s; best_i = v; }
                        }
                        const sycl::sub_group sg = it.get_sub_group();
                        argmax_step(sg, best_v, best_i);
                        const uint32_t wg_bad = sycl::reduce_over_group(it.get_group(), bad, sycl::bit_or<uint32_t>());
                        const int warp = tid >> 5, lane = tid & 31;
                        if (lane == 0) { sv[warp] = best_v; si[warp] = best_i; }
                        sycl::group_barrier(it.get_group());
                        if (warp == 0) {
                            float wv = lane < kNw ? sv[lane] : -std::numeric_limits<float>::infinity();
                            int wi = lane < kNw ? si[lane] : n_vocab;
                            argmax_step(sg, wv, wi);
                            if (lane == 0) {
                                bv[(size_t) t * kGreedyBlocks + (size_t) blk] = wv;
                                bi[(size_t) t * kGreedyBlocks + (size_t) blk] = wi;
                                bf[(size_t) t * kGreedyBlocks + (size_t) blk] = wg_bad;
                            }
                        }
                    });
            });
            const auto e = q.submit([&](sycl::handler& h) {
                constexpr int kNw = kGreedyBlocks / WARP;
                sycl::local_accessor<float, 1> sv(sycl::range<1>(kNw), h);
                sycl::local_accessor<int, 1> si(sycl::range<1>(kNw), h);
                h.parallel_for(
                    sycl::nd_range<2>({(size_t) n_tokens, kGreedyBlocks}, {1, kGreedyBlocks}),
                    [=](sycl::nd_item<2> it) [[sycl::reqd_work_group_size(1, kGreedyBlocks), sycl::reqd_sub_group_size(WARP)]] {
                        const int t = (int) it.get_group(0);
                        const int tid = (int) it.get_local_id(1);
                        float wv = bv[(size_t) t * kGreedyBlocks + (size_t) tid];
                        int wi = bi[(size_t) t * kGreedyBlocks + (size_t) tid];
                        const uint32_t all_bad = sycl::reduce_over_group(
                            it.get_group(), bf[(size_t) t * kGreedyBlocks + (size_t) tid], sycl::bit_or<uint32_t>());
                        if (tid < n_blocks)
                            flags[(size_t) t * (size_t) n_blocks + (size_t) tid] = (all_bad >> (unsigned) tid) & 1u;
                        const sycl::sub_group sg = it.get_sub_group();
                        argmax_step(sg, wv, wi);
                        const int warp = tid >> 5, lane = tid & 31;
                        if (lane == 0) { sv[warp] = wv; si[warp] = wi; }
                        sycl::group_barrier(it.get_group());
                        if (warp == 0) {
                            float fv = lane < kNw ? sv[lane] : -std::numeric_limits<float>::infinity();
                            int fi = lane < kNw ? si[lane] : n_vocab;
                            argmax_step(sg, fv, fi);
                            if (lane == 0) out[t] = fi < n_vocab ? fi : 0;
                        }
                    });
            });
            if (!stream) core::Runtime::get().wait(e, "sample_tokens_nonfinite");
            return;
        }
    }
    const int wg = xe::has_fp64(q) ? xe::work_group_upto_1024<SampleKernelDouble>(q)
                                   : xe::work_group_upto_1024<SampleKernelFloat>(q);
    if (wg < n_blocks) throw core::DeviceError("sample_tokens_nonfinite: the work-group is smaller than the slices");
    // (the greedy branch sums nothing: one kernel for every device, in sample_tokens' work-group)
    const auto e = wg == 1024  ? sample_launch<1024, float, true>(q, logits, n_tokens, n_vocab, nullptr, 0, p, true, 1, out, nullptr, false, nullptr, flags, n_blocks)
                   : wg == 512 ? sample_launch<512, float, true>(q, logits, n_tokens, n_vocab, nullptr, 0, p, true, 1, out, nullptr, false, nullptr, flags, n_blocks)
                               : sample_launch<256, float, true>(q, logits, n_tokens, n_vocab, nullptr, 0, p, true, 1, out, nullptr, false, nullptr, flags, n_blocks);
    if (!stream) core::Runtime::get().wait(e, "sample_tokens_nonfinite");
}

void sample_tokens(const float* logits, int n_tokens, int n_vocab, const int* history, int history_len,
                   const SamplerParams& p_in, int* out, void* stream) {
    SamplerParams p = p_in;
    p.gumbel = p_in.gumbel || gumbel_active();   // the target's pick; greedy rows never read it
    if (n_tokens <= 0 || n_vocab <= 0) return;
    if (p.penalty_last_n > 0 && (history == nullptr || history_len <= 0))
        throw core::DeviceError("sample_tokens: penalty_last_n " + std::to_string(p.penalty_last_n) +
                                " needs a history (len " + std::to_string(history_len) + ")");
    auto& q = core::Runtime::get().stream(stream);
    const size_t words = (history != nullptr && history_len > 0 && p.penalty_last_n > 0)
                             ? (size_t) ((n_vocab + 31) / 32) : 1;   // the penalty bitmap
    const SamplerParams pp = p;
    const bool greedy = p.greedy || p.temperature <= 0.0f;
    const int wg = xe::has_fp64(q) ? xe::work_group_upto_1024<SampleKernelDouble>(q)
                                   : xe::work_group_upto_1024<SampleKernelFloat>(q);
    auto launch = xe::has_fp64(q)
                      ? (wg == 1024 ? sample_launch<1024, double> : wg == 512 ? sample_launch<512, double>
                                                                       : sample_launch<256, double>)
                      : (wg == 1024 ? sample_launch<1024, float> : wg == 512 ? sample_launch<512, float>
                                                                      : sample_launch<256, float>);
    // the sampled path split over the GPU; STRATA_OLD_SAMPLER=1: the one-group kernel (A/B and reference)
    static const bool old_sampler = strata::env_get("OLD_SAMPLER") != nullptr;
    // Multi-block parallel greedy argmax when there are no penalties/biases/masks: saturates all compute units
    // instead of scanning 100K+ vocab logits on a single work-group. Lowest index wins ties (matching argmax_step).
    constexpr int kGreedyBlocks = 64;
    constexpr int kGreedyWg = 256;
    if (greedy && !old_sampler && n_vocab >= 4096 && history == nullptr && pp.logit_bias == nullptr &&
        (pp.logit_bias_alt == nullptr || pp.logit_bias_alt_mask == 0) && pp.allowed == nullptr) {
        const size_t need = (size_t) n_tokens * kGreedyBlocks * (sizeof(float) + sizeof(int));
        if (void* scratch = split_scratch(q, need)) {
            auto* bv = static_cast<float*>(scratch);
            auto* bi = reinterpret_cast<int*>(bv + (size_t) n_tokens * kGreedyBlocks);
            q.submit([&](sycl::handler& h) {
                constexpr int kNw = kGreedyWg / WARP;
                sycl::local_accessor<float, 1> sv(sycl::range<1>(kNw), h);
                sycl::local_accessor<int, 1> si(sycl::range<1>(kNw), h);
                h.parallel_for(
                    sycl::nd_range<2>({(size_t) n_tokens, (size_t) kGreedyBlocks * kGreedyWg}, {1, kGreedyWg}),
                    [=](sycl::nd_item<2> it) [[sycl::reqd_work_group_size(1, kGreedyWg), sycl::reqd_sub_group_size(WARP)]] {
                        const int t = (int) it.get_group(0);
                        const int blk = (int) it.get_group(1);
                        const int tid = (int) it.get_local_id(1);
                        const int gid = blk * kGreedyWg + tid;
                        const int stride = kGreedyBlocks * kGreedyWg;
                        const float* row = logits + (size_t) t * (size_t) n_vocab;
                        float best_v = -std::numeric_limits<float>::infinity();
                        int best_i = n_vocab;
                        for (int v = gid; v < n_vocab; v += stride) {
                            const float s = row[v];
                            if (s > best_v || (s == best_v && v < best_i)) { best_v = s; best_i = v; }
                        }
                        const sycl::sub_group sg = it.get_sub_group();
                        argmax_step(sg, best_v, best_i);
                        const int warp = tid >> 5, lane = tid & 31;
                        if (lane == 0) { sv[warp] = best_v; si[warp] = best_i; }
                        sycl::group_barrier(it.get_group());
                        if (warp == 0) {
                            float wv = lane < kNw ? sv[lane] : -std::numeric_limits<float>::infinity();
                            int wi = lane < kNw ? si[lane] : n_vocab;
                            argmax_step(sg, wv, wi);
                            if (lane == 0) {
                                bv[(size_t) t * kGreedyBlocks + (size_t) blk] = wv;
                                bi[(size_t) t * kGreedyBlocks + (size_t) blk] = wi;
                            }
                        }
                    });
            });
            const auto e = q.submit([&](sycl::handler& h) {
                constexpr int kNw = kGreedyBlocks / WARP;
                sycl::local_accessor<float, 1> sv(sycl::range<1>(kNw), h);
                sycl::local_accessor<int, 1> si(sycl::range<1>(kNw), h);
                h.parallel_for(
                    sycl::nd_range<2>({(size_t) n_tokens, kGreedyBlocks}, {1, kGreedyBlocks}),
                    [=](sycl::nd_item<2> it) [[sycl::reqd_work_group_size(1, kGreedyBlocks), sycl::reqd_sub_group_size(WARP)]] {
                        const int t = (int) it.get_group(0);
                        const int tid = (int) it.get_local_id(1);
                        float wv = bv[(size_t) t * kGreedyBlocks + (size_t) tid];
                        int wi = bi[(size_t) t * kGreedyBlocks + (size_t) tid];
                        const sycl::sub_group sg = it.get_sub_group();
                        argmax_step(sg, wv, wi);
                        const int warp = tid >> 5, lane = tid & 31;
                        if (lane == 0) { sv[warp] = wv; si[warp] = wi; }
                        sycl::group_barrier(it.get_group());
                        if (warp == 0) {
                            float fv = lane < kNw ? sv[lane] : -std::numeric_limits<float>::infinity();
                            int fi = lane < kNw ? si[lane] : n_vocab;
                            argmax_step(sg, fv, fi);
                            if (lane == 0) out[t] = fi < n_vocab ? fi : 0;
                        }
                    });
            });
            if (!stream) core::Runtime::get().wait(e, "sample_tokens");
            return;
        }
    }
    int k = (pp.top_k > 0 && pp.top_k < KMAX) ? pp.top_k : KMAX;
    if (k > n_vocab) k = n_vocab;
    const int nb = (n_vocab + SPLIT_BL - 1) / SPLIT_BL;
    if (!greedy && !old_sampler && nb * k <= SPLIT_MAX) {
        const size_t lists = (size_t) n_tokens * nb * k;
        if (void* scratch = split_scratch(q, lists * 8)) {
            auto* lv = static_cast<float*>(scratch);
            auto* li = reinterpret_cast<int*>(lv + lists);
            split_stage1(q, logits, n_tokens, n_vocab, history, history_len, pp, k, nb, lv, li);
            const auto e = xe::has_fp64(q) ? split_stage2<double>(q, n_tokens, n_vocab, pp, k, nb, lv, li, out)
                                           : split_stage2<float>(q, n_tokens, n_vocab, pp, k, nb, lv, li, out);
            if (!stream) core::Runtime::get().wait(e, "sample_tokens");
            return;
        }
    }
    const auto e = launch(q, logits, n_tokens, n_vocab, history, history_len, pp, greedy, words, out, nullptr, false,
                          nullptr, nullptr, 0);
    if (!stream) core::Runtime::get().wait(e, "sample_tokens");
}


void sample_token_rows(const float* logits, int n_tokens, int n_vocab, const int* history, int history_len,
                       const SamplerParams* params, int* out, void* stream) {
    if (n_tokens <= 0 || n_vocab <= 0) return;
    auto& q = core::Runtime::get().stream(stream);
    const size_t words = history && history_len > 0 ? (size_t) ((n_vocab + 31) / 32) : 1;
    const int wg = xe::has_fp64(q) ? xe::work_group_upto_1024<SampleKernelDouble>(q)
                                   : xe::work_group_upto_1024<SampleKernelFloat>(q);
    auto launch = xe::has_fp64(q)
                      ? (wg == 1024 ? sample_launch<1024, double> : wg == 512 ? sample_launch<512, double>
                                                                       : sample_launch<256, double>)
                      : (wg == 1024 ? sample_launch<1024, float> : wg == 512 ? sample_launch<512, float>
                                                                      : sample_launch<256, float>);
    const auto e = launch(q, logits, n_tokens, n_vocab, history, history_len, SamplerParams{}, false, words, out,
                          params, gumbel_active(), nullptr, nullptr, 0);
    if (!stream) core::Runtime::get().wait(e, "sample_token_rows");
}


void sample_candidates(const float* logits, int n_tokens, int n_vocab, const int* history, int history_len,
                       const SamplerParams& p_in, SampleCandidates* out_cands, int* out, void* stream) {
    if (n_tokens <= 0 || n_vocab <= 0 || out_cands == nullptr) return;
    SamplerParams p = p_in;
    p.gumbel = false;   // traversal verification operates over the full surviving top-k/top-p/min-p target law
    if (p.penalty_last_n > 0 && (history == nullptr || history_len <= 0))
        throw core::DeviceError("sample_candidates: penalty_last_n " + std::to_string(p.penalty_last_n) +
                                " needs a history (len " + std::to_string(history_len) + ")");
    auto& q = core::Runtime::get().stream(stream);
    const size_t words = (history != nullptr && history_len > 0 && p.penalty_last_n > 0)
                             ? (size_t) ((n_vocab + 31) / 32) : 1;
    const bool greedy = p.greedy || p.temperature <= 0.0f;
    static const bool old_sampler = strata::env_get("OLD_SAMPLER") != nullptr;
    int k = (p.top_k > 0 && p.top_k < KMAX) ? p.top_k : KMAX;
    if (k > n_vocab) k = n_vocab;
    const int nb = (n_vocab + SPLIT_BL - 1) / SPLIT_BL;
    if (!greedy && !old_sampler && nb * k <= SPLIT_MAX) {
        const size_t lists = (size_t) n_tokens * nb * k;
        if (void* scratch = split_scratch(q, lists * 8)) {
            auto* lv = static_cast<float*>(scratch);
            auto* li = reinterpret_cast<int*>(lv + lists);
            split_stage1(q, logits, n_tokens, n_vocab, history, history_len, p, k, nb, lv, li);
            const auto e = xe::has_fp64(q)
                               ? split_stage2<double>(q, n_tokens, n_vocab, p, k, nb, lv, li, out, nullptr, nullptr,
                                                      nullptr, nullptr, nullptr, out_cands)
                               : split_stage2<float>(q, n_tokens, n_vocab, p, k, nb, lv, li, out, nullptr, nullptr,
                                                     nullptr, nullptr, nullptr, out_cands);
            if (!stream) core::Runtime::get().wait(e, "sample_candidates");
            return;
        }
    }
    const int wg = xe::has_fp64(q) ? xe::work_group_upto_1024<SampleKernelDouble>(q)
                                   : xe::work_group_upto_1024<SampleKernelFloat>(q);
    auto launch = xe::has_fp64(q)
                      ? (wg == 1024 ? sample_launch<1024, double> : wg == 512 ? sample_launch<512, double>
                                                                       : sample_launch<256, double>)
                      : (wg == 1024 ? sample_launch<1024, float> : wg == 512 ? sample_launch<512, float>
                                                                      : sample_launch<256, float>);
    const auto e = launch(q, logits, n_tokens, n_vocab, history, history_len, p, greedy, words, out, nullptr, false,
                          out_cands, nullptr, 0);
    if (!stream) core::Runtime::get().wait(e, "sample_candidates");
}


size_t coupled_draft_scratch_bytes(int nv) {
    if (nv <= 0) return 0;
    const size_t nb = ((size_t) nv + SPLIT_BL - 1) / SPLIT_BL;
    if (nb * KMAX > SPLIT_MAX) return 0;
    return nb * KMAX * 8 + (size_t) nv * sizeof(int32_t);
}

void coupled_draft_stage(const SamplerParams* mapped_params, const int32_t* mapped_hist, SamplerParams* params,
                         int32_t* ring, int cap, void* stream) {
    auto& q = core::Runtime::get().stream(stream);
    // `gumbel` comes in mapped_params too: the serve loop writes the request's arm there (set_draft_sampling) and the
    // stage runs inside the round's captured graph, so it must not bake in a value read when the graph was captured
    q.single_task([=] {
        *params = *mapped_params;
    });
    q.parallel_for(sycl::range<1>((size_t) cap), [=](sycl::id<1> i) {
        ring[i] = mapped_hist[i];
    });
}

void coupled_draft_sample(float* logits, int nv, const int32_t* sub_to_id, const int32_t* id_to_sub, int id_vocab,
                          const SamplerParams* params, int32_t* ring, int cap, int j, const int32_t* step_rec,
                          void* scratch, int32_t* out_id, float* out_prob, void* stream,
                          spec::DraftDeviceOut* out_dist, bool traversal_draw, bool gate_qmax) {
    auto& q = core::Runtime::get().stream(stream);
    const int nb = (nv + SPLIT_BL - 1) / SPLIT_BL;
    const int k = sycl::min(nv, KMAX);
    auto* lv = static_cast<float*>(scratch);
    auto* li = reinterpret_cast<int32_t*>(lv + (size_t) nb * KMAX);
    auto* counts = li + (size_t) nb * KMAX;
    if (!strata::gpu::memset_async(counts, 0, (size_t) nv * sizeof(int32_t), stream)) {
        throw core::DeviceError("coupled_draft_sample: zero counts: " + std::string(strata::gpu::last_error()));
    }
    q.parallel_for(sycl::range<1>((size_t) cap), [=](sycl::id<1> i) {
        const int h = core::coupled_hist_len(params->penalty_last_n, cap);
        if ((int) i[0] >= h) return;
        const int id = ring[core::coupled_hist_start(cap, j, h) + i[0]];
        if (id < 0 || id >= id_vocab) return;
        const int sub = id_to_sub ? id_to_sub[id] : id;
        if (sub >= 0 && sub < nv)
            sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                             sycl::access::address_space::global_space>(counts[sub]).fetch_add(1);
    });
    q.parallel_for(sycl::range<1>((size_t) nv), [=](sycl::id<1> i) {
        logits[i] = apply_penalties(logits[i], counts[i], *params);
    });
    SamplerParams unpenalized;
    split_stage1(q, logits, 1, nv, nullptr, 0, unpenalized, k, nb, lv, li);
    const auto launch = xe::has_fp64(q) ? split_stage2<double> : split_stage2<float>;
    launch(q, 1, nv, unpenalized, k, nb, lv, li, out_id, params, step_rec, sub_to_id, ring + cap + j, out_prob,
           nullptr, out_dist, traversal_draw, j, gate_qmax);
}

}  // namespace strata::kernels

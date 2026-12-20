// SPDX-FileCopyrightText: 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND Apache-2.0
// XeStrata adapted radiance's verification algorithms for a shared host and device header.
// include/strata/spec/traversal_verify.hpp - Traversal Verification (Weng et al., arXiv:2505.12398) and
// Recursive Rejection Sampling (Sequoia, Chen et al. 2024) for exact speculative sampling.
//
// Pure header-only C++ shared by host and device paths across all LLM engines (Verifier and PlainModel).
// For a linear draft chain this reduces to exact Block Verification; on a speculative tree (SpecTree)
// with Gumbel-top-k (Plackett-Luce without replacement) or RheoSampling sibling drafts it decides an
// entire root-to-leaf path bottom-up while preserving the exact target distribution P with zero distortion.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_TRAV_HD __host__ __device__
#else
#define STRATA_TRAV_HD
#endif

#if defined(__GNUC__) && !defined(__clang__)
#define STRATA_TRAV_STRICT __attribute__((optimize("fp-contract=off")))
#else
#define STRATA_TRAV_STRICT
#endif

namespace strata::spec {

inline constexpr int kTravMaxK = 8;          ///< maximum tracked draft support size per node
inline constexpr int kTravMaxDepth = 16;     ///< maximum traversal tree depth
inline constexpr int kTravMaxRows = 64;      ///< maximum nodes in a single traversal verify tree
inline constexpr int kTravMaxRheoM = 7;      ///< maximum deterministic top-m children in RheoSampling
inline constexpr int kTravQBits = 40;        ///< fixed-point mass unit: 2^-40 of row top weight

inline constexpr uint64_t kTravKeyDraft  = 0x4d5450434f55504cull;   ///< independent draft sampling stream
inline constexpr uint64_t kTravKeyTree   = 0x4d54524545474d42ull;   ///< Gumbel-top-k / Rheo sibling stream
inline constexpr uint64_t kTravKeyAccept = 0x41435054ull;           ///< RRS acceptance stream
inline constexpr uint64_t kTravKeyResid  = 0x524553494455414cull;   ///< residual token draw stream
inline constexpr uint64_t kTravKeyWalk   = 0x54524156ull;           ///< traversal leaf test stream
inline constexpr int      kTravKeyTailC  = 8;                       ///< candidate index for Rheo tail draw

/// Compact top-K (K <= 8) draft distribution for one speculative node.
struct DraftDist {
    uint64_t seed = 0;
    uint64_t base = 0;      ///< pre-commit window base position (unique draft stream coordinate)
    uint64_t pos = 0;       ///< verify row output position this draft is bound to
    int32_t status = 0;     ///< 1 = valid sampled Q; 0 = greedy / inactive; -1 = malformed
    int32_t round = 0;      ///< 1-based draft step index within the chain/window
    int32_t x = -1;         ///< primary proposed token (ids[0] when nkids >= 2 or scheme > 0)
    int32_t count = 0;      ///< number of active entries in ids[0..count) and q[0..count)
    int32_t nkids = 0;      ///< sibling drafts drawn without replacement (<= 1 for linear chain)
    int32_t scheme = 0;     ///< 0 = Gumbel-top-k (Plackett-Luce); m + 1 = RheoSampling top-m + tail
    int32_t ids[kTravMaxK] = {-1, -1, -1, -1, -1, -1, -1, -1};
    double  q[kTravMaxK] = {};
};

/// FP64-free device-to-host wire record for GPU draft sampling (safe on GPUs lacking cl_khr_fp64).
/// When q_is_fp64 == 1, q_bits[k] holds exact IEEE-754 double bits; when 0, low 32 bits hold float bits.
struct DraftDeviceOut {
    uint64_t seed = 0;
    uint64_t base = 0;
    uint64_t pos = 0;
    int32_t status = 0;
    int32_t round = 0;
    int32_t x = -1;
    int32_t count = 0;
    int32_t ids[kTravMaxK] = {-1, -1, -1, -1, -1, -1, -1, -1};
    uint64_t q_bits[kTravMaxK] = {};
    int32_t q_is_fp64 = 0;
    int32_t pad = 0;
};

/// Unpacks a device draft record into a host FP64 DraftDist.
inline void draft_dist_from_device(const DraftDeviceOut& raw, DraftDist& dst) {
    dst = DraftDist{};
    dst.seed = raw.seed;
    dst.base = raw.base;
    dst.pos = raw.pos;
    dst.status = raw.status;
    dst.round = raw.round;
    dst.x = raw.x;
    dst.count = raw.count;
    dst.nkids = 0;
    dst.scheme = 0;
    if (raw.status != 1 || raw.count < 1 || raw.count > kTravMaxK) {
        dst.status = raw.status == 1 ? -1 : raw.status;
        dst.count = 0;
        return;
    }
    double sum = 0.0;
    for (int k = 0; k < raw.count; ++k) {
        dst.ids[k] = raw.ids[k];
        if (raw.q_is_fp64 != 0) {
            double qv = 0.0;
            std::memcpy(&qv, &raw.q_bits[k], sizeof(double));
            dst.q[k] = qv;
        } else {
            const uint32_t fb = (uint32_t) raw.q_bits[k];
            float qf = 0.0f;
            std::memcpy(&qf, &fb, sizeof(float));
            dst.q[k] = (double) qf;
        }
        sum += dst.q[k];
    }
    if (raw.q_is_fp64 == 0 && sum > 0.0) {
        for (int k = 0; k < raw.count; ++k) dst.q[k] /= sum;
    }
}

/// Non-owning view of one target row's filtered candidate logits (already scaled by 1 / temperature).
struct TargetRowView {
    const int32_t* ids = nullptr;
    const float* val = nullptr;
    int64_t n = 0;
};

// ================================================================== basic arithmetic & SplitMix64 PRNG

STRATA_TRAV_HD inline double trav_positive(double a) { return a > 0.0 ? a : 0.0; }

STRATA_TRAV_HD inline bool trav_finite(double x) {
    return std::isfinite(x);
}

STRATA_TRAV_HD inline uint64_t trav_mix(uint64_t z) {
    z += 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

/// 53-bit uniform in [0, 1): SplitMix64 over (seed ^ key, pos).
STRATA_TRAV_HD inline double trav_uniform(uint64_t seed, uint64_t pos, uint64_t key) {
    uint64_t z = (seed ^ key) * 0x9e3779b97f4a7c15ull + pos + 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    z ^= z >> 31;
    return (double) (z >> 11) * (1.0 / 9007199254740992.0);
}

/// 53-bit open-interval uniform in (0, 1) for candidate `c` of draft node `node`.
STRATA_TRAV_HD inline double trav_open_uniform(uint64_t seed, uint64_t base, uint64_t node, int c) {
    uint64_t z = trav_mix(seed ^ kTravKeyTree);
    z = trav_mix(z ^ base);
    z = trav_mix(z + node * 16u + (uint64_t) c);
    return ((double) (z >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}

// ================================================================== DraftDist validation & construction

STRATA_TRAV_HD inline bool draft_dist_valid(const DraftDist& s, int64_t vocab) {
    if (s.status != 1 || s.count < 1 || s.count > kTravMaxK || s.round < 1 || s.round > kTravMaxRows)
        return false;
    double sum = 0.0;
    bool has_x = false;
    for (int i = 0; i < kTravMaxK; ++i) {
        if (i >= s.count) {
            if (s.ids[i] != -1 || s.q[i] != 0.0) return false;
            continue;
        }
        if (s.ids[i] < 0 || s.ids[i] >= vocab || !trav_finite(s.q[i]) || !(s.q[i] > 0.0) || s.q[i] > 1.0)
            return false;
        for (int j = 0; j < i; ++j)
            if (s.ids[j] == s.ids[i]) return false;
        sum += s.q[i];
        has_x = has_x || (s.ids[i] == s.x);
    }
    if (s.nkids < 0 || s.nkids > s.count || (s.nkids >= 2 && s.ids[0] != s.x)) return false;
    if (s.scheme < 0 || s.scheme > kTravMaxRheoM + 1 || (s.scheme != 0 && s.nkids >= 1 && s.ids[0] != s.x))
        return false;
    return has_x && (sum - 1.0) <= 1e-12 && (1.0 - sum) <= 1e-12;
}

STRATA_TRAV_HD inline bool draft_dist_binds(const DraftDist& s, uint64_t seed, uint64_t pos, int32_t draft_x,
                                            int64_t vocab) {
    return s.status == 1 && s.seed == seed && s.pos == pos && s.x == draft_x && draft_dist_valid(s, vocab);
}

/// Build an FP64 normalized top-K (K <= 8) draft distribution from up to `n_in` candidate (id, score) pairs.
/// When `n_in > kTravMaxK`, selects the top 8 finite candidates in descending score order (ties to lower index).
/// Drops entries whose FP64 weight/probability underflows to 0. Returns false on invalid/empty input.
STRATA_TRAV_HD inline bool build_draft_dist(const int32_t* ids, const float* val, int n_in, int64_t vocab,
                                            DraftDist* s) {
    s->count = 0;
    s->nkids = 0;
    s->scheme = 0;
    for (int i = 0; i < kTravMaxK; ++i) {
        s->ids[i] = -1;
        s->q[i] = 0.0;
    }
    if (ids == nullptr || val == nullptr || n_in <= 0) return false;
    int32_t kid[kTravMaxK];
    float kv[kTravMaxK];
    int n = 0;
    const float pos_inf = std::numeric_limits<float>::infinity();
    const float neg_inf = -pos_inf;
    if (n_in <= kTravMaxK) {
        for (int i = 0; i < n_in; ++i) {
            if (ids[i] < 0) continue;
            if (ids[i] >= vocab || val[i] != val[i] || val[i] == pos_inf) return false;
            if (val[i] == neg_inf) continue;
            for (int j = 0; j < n; ++j)
                if (kid[j] == ids[i]) return false;
            kid[n] = ids[i];
            kv[n++] = val[i];
        }
    } else {
        for (int pick = 0; pick < kTravMaxK; ++pick) {
            int best = -1;
            for (int c = 0; c < n_in; ++c) {
                if (ids[c] < 0) continue;
                if (ids[c] >= vocab || val[c] != val[c] || val[c] == pos_inf) return false;
                if (val[c] == neg_inf) continue;
                bool dup = false;
                for (int j = 0; j < n; ++j)
                    if (kid[j] == ids[c]) { dup = true; break; }
                if (dup) continue;
                if (best < 0 || val[c] > val[best]) best = c;
            }
            if (best < 0) break;
            kid[n] = ids[best];
            kv[n++] = val[best];
        }
    }
    if (n == 0) return false;
    float top = kv[0];
    for (int j = 1; j < n; ++j)
        if (kv[j] > top) top = kv[j];
    double w[kTravMaxK];
    double sum = 0.0;
    for (int j = 0; j < n; ++j) {
        w[j] = std::exp((double) kv[j] - (double) top);
        sum += w[j];
    }
    if (!(sum > 0.0) || !trav_finite(sum)) return false;
    double qsum = 0.0;
    for (int j = 0; j < n; ++j) {
        const double q = w[j] / sum;
        if (q > 0.0) {
            s->ids[s->count] = kid[j];
            s->q[s->count++] = q;
            qsum += q;
        }
    }
    if (s->count == 0) return false;
    if (qsum != 1.0 && qsum > 0.0) {
        for (int j = 0; j < s->count; ++j) s->q[j] /= qsum;
    }
    return true;
}

/// Inverse-CDF pick over `s.q[0..s.count)` with uniform `u` in [0, 1); returns slot index in [0..s.count).
STRATA_TRAV_HD inline int draft_dist_pick(const DraftDist& s, double u) {
    double total = 0.0;
    for (int i = 0; i < s.count; ++i) total += s.q[i];
    double c = u * total;
    for (int i = 0; i < s.count; ++i) {
        c -= s.q[i];
        if (c < 0.0) return i;
    }
    return s.count - 1;
}

/// Build `DraftDist` and sample a single chain token x ~ Q from an independent draft RNG stream.
STRATA_TRAV_HD inline bool draft_dist_sample_chain(const int32_t* ids, const float* val, int n_in, int64_t vocab,
                                                   uint64_t seed, uint64_t base, uint64_t pos, int round,
                                                   DraftDist* s, float* picked_prob = nullptr) {
    *s = DraftDist{};
    s->seed = seed;
    s->base = base;
    s->pos = pos;
    s->round = round;
    if (!build_draft_dist(ids, val, n_in, vocab, s)) {
        s->status = -1;
        return false;
    }
    const double u = trav_uniform(seed, base, kTravKeyDraft + (uint64_t) round);
    const int idx = draft_dist_pick(*s, u);
    if (idx < 0 || idx >= kTravMaxK) {
        s->status = -1;
        return false;
    }
    s->x = s->ids[idx];
    s->status = 1;
    if (picked_prob != nullptr) *picked_prob = (float) s->q[idx];
    return true;
}

// ================================================================== Plackett-Luce / Gumbel-top-k & RheoSampling

/// Gumbel-top-k ordering of Q's support (Plackett-Luce sampling without replacement).
STRATA_TRAV_HD inline void rrs_gumbel_order(const DraftDist& s, uint64_t node, int* order) {
    double key[kTravMaxK];
    for (int i = 0; i < s.count; ++i) {
        const double u = trav_open_uniform(s.seed, s.base, node, i);
        key[i] = std::log(s.q[i]) - std::log(-std::log(u));
        order[i] = i;
    }
    for (int i = 1; i < s.count; ++i) {
        const int o = order[i];
        int j = i;
        while (j > 0 && key[order[j - 1]] < key[o]) {
            order[j] = order[j - 1];
            --j;
        }
        order[j] = o;
    }
}

/// Reorder Q's support into without-replacement draft order and record `nkids` sibling children.
STRATA_TRAV_HD inline void rrs_draw_siblings(DraftDist* s, uint64_t node, int nkids) {
    int order[kTravMaxK];
    rrs_gumbel_order(*s, node, order);
    int32_t ids[kTravMaxK];
    double q[kTravMaxK];
    for (int i = 0; i < s->count; ++i) {
        ids[i] = s->ids[order[i]];
        q[i] = s->q[order[i]];
    }
    for (int i = 0; i < s->count; ++i) {
        s->ids[i] = ids[i];
        s->q[i] = q[i];
    }
    s->x = s->ids[0];
    s->scheme = 0;
    s->nkids = nkids < s->count ? nkids : s->count;
}

/// Slot priorities (log of j-th largest q of Q): independent of which tokens were drawn into which slots.
STRATA_TRAV_HD inline void rrs_slot_logq(const DraftDist& s, float* ov) {
    double qs[kTravMaxK];
    const int n = s.count < kTravMaxK ? s.count : kTravMaxK;
    for (int i = 0; i < n; ++i) qs[i] = s.q[i];
    for (int i = 1; i < n; ++i) {
        const double v = qs[i];
        int j = i;
        while (j > 0 && qs[j - 1] < v) {
            qs[j] = qs[j - 1];
            --j;
        }
        qs[j] = v;
    }
    const float neg_inf = -std::numeric_limits<float>::infinity();
    for (int c = 0; c < kTravMaxK; ++c) ov[c] = c < n ? (float) std::log(qs[c]) : neg_inf;
}

/// Longest prefix of `s`'s drafted children matching `kid[0..n)`.
STRATA_TRAV_HD inline int rrs_prefix(const DraftDist& s, const int32_t* kid, int n) {
    const int have = s.nkids >= 1 ? s.nkids : 1;
    int m = 0;
    while (m < have && m < n && m < s.count && s.ids[m] == kid[m]) ++m;
    return s.nkids >= 2 ? m : (n >= 1 && s.x == kid[0] ? 1 : 0);
}

/// RheoSampling slot priorities: top-m deterministic log q + tail proxy log min(q_(m-1), z).
STRATA_TRAV_HD inline void rrs_slot_logq_rheo(const DraftDist& s, int m, float* ov) {
    double qs[kTravMaxK];
    const int n = s.count < kTravMaxK ? s.count : kTravMaxK;
    for (int i = 0; i < n; ++i) qs[i] = s.q[i];
    for (int i = 1; i < n; ++i) {
        const double v = qs[i];
        int j = i;
        while (j > 0 && qs[j - 1] < v) {
            qs[j] = qs[j - 1];
            --j;
        }
        qs[j] = v;
    }
    const int nt = m < n ? m : n;
    const float neg_inf = -std::numeric_limits<float>::infinity();
    for (int c = 0; c < kTravMaxK; ++c) ov[c] = c < nt ? (float) std::log(qs[c]) : neg_inf;
    if (n > nt) {
        double z = 0.0;
        for (int i = nt; i < n; ++i) z += qs[i];
        if (z > 1.0) z = 1.0;
        const double ref = nt > 0 ? qs[nt - 1] : 1.0;
        ov[nt] = (float) std::log(z < ref ? z : ref);
    }
}

/// Draw RheoSampling siblings: top-m deterministic tokens + 1 tail sample from Qt with uniform `ut`.
STRATA_TRAV_HD inline void rrs_draw_rheo_u(DraftDist* s, double ut, int nkids, int m) {
    int ord[kTravMaxK];
    const int n = s->count;
    for (int i = 0; i < n; ++i) ord[i] = i;
    for (int i = 1; i < n; ++i) {
        const int o = ord[i];
        int j = i;
        while (j > 0 && s->q[ord[j - 1]] < s->q[o]) {
            ord[j] = ord[j - 1];
            --j;
        }
        ord[j] = o;
    }
    const int nt = m < n ? m : n;
    if (n > nt) {
        double z = 0.0;
        for (int i = nt; i < n; ++i) z += s->q[ord[i]];
        double c = ut * z;
        int pick = n - 1;
        for (int i = nt; i < n; ++i) {
            c -= s->q[ord[i]];
            if (c < 0.0) { pick = i; break; }
        }
        const int o = ord[pick];
        for (int i = pick; i > nt; --i) ord[i] = ord[i - 1];
        ord[nt] = o;
    }
    int32_t ids[kTravMaxK];
    double q[kTravMaxK];
    for (int i = 0; i < n; ++i) {
        ids[i] = s->ids[ord[i]];
        q[i] = s->q[ord[i]];
    }
    for (int i = 0; i < n; ++i) {
        s->ids[i] = ids[i];
        s->q[i] = q[i];
    }
    const int cap = nt + (n > nt ? 1 : 0);
    s->x = s->ids[0];
    s->scheme = m + 1;
    s->nkids = nkids < cap ? nkids : cap;
}

STRATA_TRAV_HD inline void rrs_draw_rheo(DraftDist* s, uint64_t node, int nkids, int m) {
    const double ut = trav_open_uniform(s->seed, s->base, node, kTravKeyTailC);
    rrs_draw_rheo_u(s, ut, nkids, m);
}

// ================================================================== RRS (Recursive Rejection Sampling)

STRATA_TRAV_HD inline double rrs_uaccept(uint64_t seed, uint64_t pos, int i) {
    return trav_uniform(seed, pos, i == 0 ? kTravKeyAccept : (kTravKeyAccept ^ trav_mix((uint64_t) i)));
}

STRATA_TRAV_HD inline double maximal_couple_mass(const DraftDist& s, const double* pq, int32_t id, float v, float top,
                                                 double sum, unsigned* seen) {
    const float neg_inf = -std::numeric_limits<float>::infinity();
    if (id < 0 || v == neg_inf) return 0.0;
    for (int k = 0; k < s.count; ++k) {
        if (s.ids[k] == id) {
            if ((*seen & (1u << (unsigned) k)) != 0u) return 0.0;
            *seen |= 1u << (unsigned) k;
            return trav_positive(pq[k] - s.q[k]);
        }
    }
    return std::exp((double) v - (double) top) / sum;
}

/// Exact single-draft maximal coupling of target P (FP64 softmax over ids/val) with draft Q.
STRATA_TRAV_HD inline bool maximal_couple_decide(const DraftDist& s, const int32_t* ids, const float* val, int64_t n,
                                                 int64_t vocab, double u_accept, double u_resid, int32_t* out) {
    const float pos_inf = std::numeric_limits<float>::infinity();
    const float neg_inf = -pos_inf;
    float top = neg_inf;
    for (int64_t j = 0; j < n; ++j) {
        if (ids[j] < 0) continue;
        if (ids[j] >= vocab || val[j] != val[j] || val[j] == pos_inf) return false;
        if (val[j] > top) top = val[j];
    }
    if (top == neg_inf) return false;
    double sum = 0.0;
    double pq[kTravMaxK] = {};
    for (int64_t j = 0; j < n; ++j) {
        if (ids[j] < 0 || val[j] == neg_inf) continue;
        const double w = std::exp((double) val[j] - (double) top);
        sum += w;
        for (int k = 0; k < s.count; ++k) {
            if (ids[j] == s.ids[k]) { pq[k] += w; break; }
        }
    }
    if (!(sum > 0.0) || !trav_finite(sum)) return false;
    int ix = -1;
    bool dominated = true;
    for (int k = 0; k < s.count; ++k) {
        pq[k] /= sum;
        dominated = dominated && (pq[k] >= s.q[k]);
        if (s.ids[k] == s.x) ix = k;
    }
    if (ix < 0) return false;
    unsigned seen = 0;
    double resid = 0.0;
    for (int64_t j = 0; j < n; ++j) resid += maximal_couple_mass(s, pq, ids[j], val[j], top, sum, &seen);
    if (!dominated && !(resid > 0.0 && trav_finite(resid))) {
        double c = u_resid * sum;
        int32_t last = -1;
        for (int64_t j = 0; j < n; ++j) {
            if (ids[j] >= 0 && val[j] != neg_inf) {
                const double w = std::exp((double) val[j] - (double) top);
                if (w > 0.0) {
                    last = ids[j];
                    c -= w;
                    if (c < 0.0) { *out = last; return true; }
                }
            }
        }
        *out = last;
        return last >= 0;
    }
    if (pq[ix] >= s.q[ix] || u_accept * s.q[ix] < pq[ix]) {
        *out = s.x;
        return true;
    }
    double c = u_resid * resid;
    int32_t last = -1;
    seen = 0;
    for (int64_t j = 0; j < n; ++j) {
        if (ids[j] == s.x) continue;
        const double m = maximal_couple_mass(s, pq, ids[j], val[j], top, sum, &seen);
        if (m > 0.0) {
            last = ids[j];
            c -= m;
            if (c < 0.0) { *out = last; return true; }
        }
    }
    *out = last;
    return last >= 0;
}

/// RRS verification over sibling drafts x_0 .. x_{nkids-1} drawn without replacement from Q.
template <class C>
STRATA_TRAV_HD inline bool rrs_decide_over(const DraftDist& s, const C& cs, uint64_t seed, uint64_t pos, int32_t* out,
                                           double* pq_out = nullptr, double* sum_out = nullptr) {
    double sum = 0.0;
    double pq[kTravMaxK] = {};
    double wout = 0.0;
    cs.each([&](int32_t, double w, int k) {
        sum += w;
        if (k < s.count) pq[k] += w;
        else wout += w;
        return true;
    });
    if (!(sum > 0.0) || !trav_finite(sum)) return false;
    if (pq_out != nullptr) {
        for (int k = 0; k < kTravMaxK; ++k) pq_out[k] = pq[k];
    }
    if (sum_out != nullptr) *sum_out = sum;
    double r[kTravMaxK] = {};
    double qr[kTravMaxK] = {};
    double so = 1.0;
    for (int k = 0; k < s.count; ++k) {
        r[k] = pq[k] / sum;
        qr[k] = s.q[k];
    }
    const double pout = wout / sum;
    const int nkids = s.nkids >= 1 ? (s.nkids < s.count ? s.nkids : s.count) : 1;
    bool direct = false;
    for (int i = 0; i < nkids && !direct; ++i) {
        double sq = 0.0;
        for (int k = 0; k < s.count; ++k) sq += qr[k];
        if (!(sq > 0.0)) break;
        const double qx = qr[i] / sq;
        if (r[i] >= qx || rrs_uaccept(seed, pos, i) * qx < r[i]) {
            *out = s.ids[i];
            return true;
        }
        double z = so * pout;
        for (int k = 0; k < s.count; ++k) {
            const double d = r[k] - qr[k] / sq;
            r[k] = d > 0.0 ? d : 0.0;
            z += r[k];
        }
        if (!(z > 0.0) || !trav_finite(z)) {
            direct = true;
            break;
        }
        for (int k = 0; k < s.count; ++k) r[k] /= z;
        so /= z;
        qr[i] = 0.0;
    }
    const double u = trav_uniform(seed, pos, kTravKeyResid);
    int32_t last = -1;
    if (direct) {
        double c = u * sum;
        cs.each([&](int32_t id, double w, int) {
            if (w > 0.0) {
                last = id;
                c -= w;
                if (c < 0.0) return false;
            }
            return true;
        });
        *out = last;
        return last >= 0;
    }
    double total = so * pout;
    for (int k = 0; k < s.count; ++k) total += r[k];
    double c = u * total;
    unsigned seen = 0;
    cs.each([&](int32_t id, double w, int k) {
        double m = 0.0;
        if (k < s.count) {
            if ((seen & (1u << (unsigned) k)) != 0u) return true;
            seen |= 1u << (unsigned) k;
            m = r[k];
        } else {
            m = so * (w / sum);
        }
        if (m > 0.0) {
            last = id;
            c -= m;
            if (c < 0.0) return false;
        }
        return true;
    });
    *out = last;
    return last >= 0;
}

struct RrsHostCands {
    const DraftDist& s;
    const int32_t* ids;
    const float* val;
    int64_t n;
    float top;

    template <class F>
    STRATA_TRAV_HD void each(F&& f) const {
        const float neg_inf = -std::numeric_limits<float>::infinity();
        for (int64_t j = 0; j < n; ++j) {
            if (ids[j] < 0 || val[j] == neg_inf) continue;
            int k = 0;
            while (k < s.count && ids[j] != s.ids[k]) ++k;
            if (!f(ids[j], std::exp((double) val[j] - (double) top), k)) return;
        }
    }
};

/// RheoSampling single-node verification with explicit uniforms.
STRATA_TRAV_HD inline bool rrs_decide_rheo_u(const DraftDist& s, const int32_t* ids, const float* val, int64_t n,
                                             int64_t vocab, double u_accept, double u_resid, int32_t* out) {
    const float pos_inf = std::numeric_limits<float>::infinity();
    const float neg_inf = -pos_inf;
    float top = neg_inf;
    for (int64_t j = 0; j < n; ++j) {
        if (ids[j] < 0) continue;
        if (ids[j] >= vocab || val[j] != val[j] || val[j] == pos_inf) return false;
        if (val[j] > top) top = val[j];
    }
    if (top == neg_inf) return false;
    double sum = 0.0;
    double pq[kTravMaxK] = {};
    for (int64_t j = 0; j < n; ++j) {
        if (ids[j] < 0 || val[j] == neg_inf) continue;
        const double w = std::exp((double) val[j] - (double) top);
        sum += w;
        for (int k = 0; k < s.count; ++k) {
            if (ids[j] == s.ids[k]) { pq[k] += w; break; }
        }
    }
    if (!(sum > 0.0) || !trav_finite(sum)) return false;
    const int m = s.scheme - 1;
    const int nt = m < s.count ? m : s.count;
    const bool tail = m >= 0 && s.count > nt && s.nkids > nt;
    double qt[kTravMaxK] = {};
    double r[kTravMaxK] = {};
    bool dominated = true;
    for (int k = 0; k < s.count; ++k) pq[k] /= sum;
    if (tail) {
        double z = 0.0;
        for (int k = nt; k < s.count; ++k) z += s.q[k];
        for (int k = nt; k < s.count; ++k) {
            const double v = nt == 0 ? s.q[k] : s.q[k] / z;
            qt[k] = v > 1.0 ? 1.0 : v;
            dominated = dominated && (pq[k] >= qt[k]);
        }
        for (int k = 0; k < s.count; ++k) r[k] = k < nt ? pq[k] : trav_positive(pq[k] - qt[k]);
    }
    unsigned seen = 0;
    auto mass = [&](int64_t j) -> double {
        if (ids[j] < 0 || val[j] == neg_inf) return 0.0;
        for (int k = 0; k < s.count; ++k) {
            if (s.ids[k] == ids[j]) {
                if ((seen & (1u << (unsigned) k)) != 0u) return 0.0;
                seen |= 1u << (unsigned) k;
                return tail ? r[k] : pq[k];
            }
        }
        return std::exp((double) val[j] - (double) top) / sum;
    };
    double resid = 0.0;
    if (tail) {
        for (int64_t j = 0; j < n; ++j) resid += mass(j);
        seen = 0;
    }
    if (!tail || (!dominated && !(resid > 0.0 && trav_finite(resid)))) {
        double c = u_resid * sum;
        int32_t last = -1;
        for (int64_t j = 0; j < n; ++j) {
            if (ids[j] >= 0 && val[j] != neg_inf) {
                const double w = std::exp((double) val[j] - (double) top);
                if (w > 0.0) {
                    last = ids[j];
                    c -= w;
                    if (c < 0.0) { *out = last; return true; }
                }
            }
        }
        *out = last;
        return last >= 0;
    }
    const int iu = nt;
    if (pq[iu] >= qt[iu] || u_accept * qt[iu] < pq[iu]) {
        *out = s.ids[iu];
        return true;
    }
    double c = u_resid * resid;
    int32_t last = -1;
    for (int64_t j = 0; j < n; ++j) {
        if (ids[j] == s.ids[iu]) continue;
        const double mm = mass(j);
        if (mm > 0.0) {
            last = ids[j];
            c -= mm;
            if (c < 0.0) { *out = last; return true; }
        }
    }
    *out = last;
    return last >= 0;
}

STRATA_TRAV_HD inline bool rrs_decide_rheo(const DraftDist& s, const int32_t* ids, const float* val, int64_t n,
                                           int64_t vocab, uint64_t seed, uint64_t pos, int32_t* out) {
    return rrs_decide_rheo_u(s, ids, val, n, vocab, trav_uniform(seed, pos, kTravKeyAccept),
                             trav_uniform(seed, pos, kTravKeyResid), out);
}

/// Unified single-node verification: dispatches RheoSampling, Gumbel-top-k RRS (nkids >= 2), or maximal coupling.
STRATA_TRAV_HD inline bool rrs_decide(const DraftDist& s, const int32_t* ids, const float* val, int64_t n,
                                      int64_t vocab, uint64_t seed, uint64_t pos, int32_t* out) {
    if (s.scheme > 0) return rrs_decide_rheo(s, ids, val, n, vocab, seed, pos, out);
    if (s.nkids <= 1) {
        return maximal_couple_decide(s, ids, val, n, vocab, trav_uniform(seed, pos, kTravKeyAccept),
                                     trav_uniform(seed, pos, kTravKeyResid), out);
    }
    const float pos_inf = std::numeric_limits<float>::infinity();
    const float neg_inf = -pos_inf;
    float top = neg_inf;
    for (int64_t j = 0; j < n; ++j) {
        if (ids[j] < 0) continue;
        if (ids[j] >= vocab || val[j] != val[j] || val[j] == pos_inf) return false;
        if (val[j] > top) top = val[j];
    }
    if (top == neg_inf) return false;
    return rrs_decide_over(s, RrsHostCands{s, ids, val, n, top}, seed, pos, out);
}

// ================================================================== target law (exact FP64 & fixed-point)

STRATA_TRAV_HD inline int trav_qbits(int64_t n) {
    int q = kTravQBits;
    for (int64_t c = 4096; c < n && q > 20; c <<= 1) --q;
    return q;
}

/// Fixed-point candidate weight floor(2^qbits * exp(v - top)) using strict non-contracted FP32 arithmetic
/// so host and device workgroup reductions sum identical integers regardless of reduction order.
STRATA_TRAV_STRICT STRATA_TRAV_HD inline uint64_t trav_mass(float v, float top, int qbits) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const float x = v - top;
    if (!(x > -28.5f)) return 0;
    const int n = (int) (x * 1.44269504088896341f - 0.5f);
    const float fn = (float) n;
    float r = x - fn * 0.693359375f;
    r = r - fn * -2.12194440e-4f;
    const float z = r * r;
    float y = 1.9875691500e-4f;
    y = y * r + 1.3981999507e-3f;
    y = y * r + 8.3334519073e-3f;
    y = y * r + 4.1665795894e-2f;
    y = y * r + 1.6666665459e-1f;
    y = y * r + 5.0000001201e-1f;
    y = y * z + r;
    y = y + 1.0f;
    const uint32_t mant = (uint32_t) (y * 8388608.0f);
    const int sh = qbits + n - 23;
    if (sh >= 0) return (uint64_t) mant << sh;
    return sh > -32 ? (uint64_t) (mant >> -sh) : 0;
}

STRATA_TRAV_HD inline double trav_u2d(uint64_t x) {
    return (double) (uint32_t) (x >> 32) * 4294967296.0 + (double) (uint32_t) x;
}

STRATA_TRAV_HD inline uint64_t trav_d2u(double d) {
    const uint32_t hi = (uint32_t) (d * (1.0 / 4294967296.0));
    const double lo = d - (double) hi * 4294967296.0;
    return ((uint64_t) hi << 32) + (uint64_t) (uint32_t) lo;
}

STRATA_TRAV_HD inline int trav_slot(const int32_t* sid, int cnt, int32_t id) {
    int k = 0;
    while (k < cnt && id != sid[k]) ++k;
    return k;
}

STRATA_TRAV_HD inline bool trav_row_top(const int32_t* ids, const float* val, int64_t n, int64_t vocab,
                                        float* top_out) {
    const float pos_inf = std::numeric_limits<float>::infinity();
    const float neg_inf = -pos_inf;
    float top = neg_inf;
    for (int64_t j = 0; j < n; ++j) {
        if (ids[j] < 0) continue;
        if (ids[j] >= vocab || val[j] != val[j] || val[j] == pos_inf) return false;
        if (val[j] > top) top = val[j];
    }
    *top_out = top;
    return top != neg_inf;
}

struct TravLawFixed {
    uint64_t pq[kTravMaxK] = {};
    uint64_t off = 0;
    uint64_t sum = 0;
};

STRATA_TRAV_HD inline void trav_row_law_fixed(const int32_t* ids, const float* val, int64_t n, float top,
                                              const int32_t* sid, int cnt, TravLawFixed* o) {
    const int qb = trav_qbits(n);
    const float neg_inf = -std::numeric_limits<float>::infinity();
    for (int k = 0; k < kTravMaxK; ++k) o->pq[k] = 0;
    o->off = 0;
    o->sum = 0;
    for (int64_t j = 0; j < n; ++j) {
        if (ids[j] < 0 || val[j] == neg_inf) continue;
        const uint64_t m = trav_mass(val[j], top, qb);
        o->sum += m;
        const int k = trav_slot(sid, cnt, ids[j]);
        if (k < cnt) o->pq[k] += m;
        else o->off += m;
    }
}

STRATA_TRAV_HD inline int32_t trav_off_token_fixed(const int32_t* ids, const float* val, int64_t n, float top,
                                                   const int32_t* sid, int cnt, uint64_t t) {
    const int qb = trav_qbits(n);
    const float neg_inf = -std::numeric_limits<float>::infinity();
    for (int64_t j = 0; j < n; ++j) {
        if (ids[j] < 0 || val[j] == neg_inf) continue;
        if (trav_slot(sid, cnt, ids[j]) < cnt) continue;
        const uint64_t m = trav_mass(val[j], top, qb);
        if (t < m) return ids[j];
        t -= m;
    }
    return -1;
}

struct TravLawFp64 {
    double pq[kTravMaxK] = {};
    double off = 0.0;
    double sum = 0.0;
};

STRATA_TRAV_HD inline void trav_row_law_fp64(const int32_t* ids, const float* val, int64_t n, float top,
                                             const int32_t* sid, int cnt, TravLawFp64* o) {
    const float neg_inf = -std::numeric_limits<float>::infinity();
    for (int k = 0; k < kTravMaxK; ++k) o->pq[k] = 0.0;
    o->off = 0.0;
    o->sum = 0.0;
    for (int64_t j = 0; j < n; ++j) {
        if (ids[j] < 0 || val[j] == neg_inf) continue;
        const double w = std::exp((double) val[j] - (double) top);
        o->sum += w;
        const int k = trav_slot(sid, cnt, ids[j]);
        if (k < cnt) o->pq[k] += w;
        else o->off += w;
    }
}

STRATA_TRAV_HD inline int32_t trav_off_token_fp64(const int32_t* ids, const float* val, int64_t n, float top,
                                                  const int32_t* sid, int cnt, double target_w) {
    const float neg_inf = -std::numeric_limits<float>::infinity();
    int32_t last = -1;
    double c = target_w;
    for (int64_t j = 0; j < n; ++j) {
        if (ids[j] < 0 || val[j] == neg_inf) continue;
        if (trav_slot(sid, cnt, ids[j]) < cnt) continue;
        const double w = std::exp((double) val[j] - (double) top);
        if (w > 0.0) {
            last = ids[j];
            c -= w;
            if (c < 0.0) return last;
        }
    }
    return last;
}

/// Direct exact FP64 softmax sample from a target row (used for leaf/unpaired rows).
STRATA_TRAV_HD inline bool trav_sample_row_fp64(const int32_t* ids, const float* val, int64_t n, int64_t vocab,
                                                double u, int32_t* out) {
    float top = -std::numeric_limits<float>::infinity();
    if (!trav_row_top(ids, val, n, vocab, &top)) return false;
    const float neg_inf = -std::numeric_limits<float>::infinity();
    double sum = 0.0;
    for (int64_t j = 0; j < n; ++j) {
        if (ids[j] < 0 || val[j] == neg_inf) continue;
        sum += std::exp((double) val[j] - (double) top);
    }
    if (!(sum > 0.0) || !trav_finite(sum)) return false;
    double c = u * sum;
    int32_t last = -1;
    for (int64_t j = 0; j < n; ++j) {
        if (ids[j] < 0 || val[j] == neg_inf) continue;
        const double w = std::exp((double) val[j] - (double) top);
        if (w > 0.0) {
            last = ids[j];
            c -= w;
            if (c < 0.0) { *out = last; return true; }
        }
    }
    *out = last;
    return last >= 0;
}

// ================================================================== Traversal Verification (arXiv:2505.12398)

/// Optional verification / enumeration switches (zero-initialized for production engine runs).
struct TravOpt {
    int ctl = 0;             ///< diagnostic negative controls (0 = exact)
    int accept_at = -1;      ///< >= 0: deterministic enumeration test index (1-based)
    double* p_test = nullptr;
    int* n_tests = nullptr;
    int max_tests = 0;
    double u_final = -1.0;   ///< >= 0: override final token draw uniform
    bool use_fixed_point = false;   ///< false = exact FP64 target law; true = 40-bit integer fixed-point law
};

struct TravOut {
    int n = 0;                           ///< nodes on accepted path, root first
    int node[kTravMaxDepth + 2] = {};
    int32_t y = -1;                      ///< emitted final token at node[n - 1]
    bool has_y = false;
};

STRATA_TRAV_HD inline double trav_sum8(const double* v) {
    return ((v[0] + v[4]) + (v[2] + v[6])) + ((v[1] + v[5]) + (v[3] + v[7]));
}

/// Canonicalize a node's draft support so its tried children come first in draft order.
STRATA_TRAV_HD inline bool trav_canon(const DraftDist& s, int ctl, int32_t* ids, double* q, int* nk, int* nt,
                                      int* tail, int* swap) {
    *swap = 0;
    *tail = 0;
    if (s.scheme > 0 && ctl != 4) {
        for (int k = 0; k < kTravMaxK; ++k) {
            ids[k] = k < s.count ? s.ids[k] : -1;
            q[k] = k < s.count ? s.q[k] : 0.0;
        }
        const int m = s.scheme - 1;
        const int t = m < s.count ? m : s.count;
        const int cap = t + (s.count > t ? 1 : 0);
        *nt = t;
        *nk = s.nkids < cap ? (s.nkids > 0 ? s.nkids : 0) : cap;
        *tail = *nk > t ? 1 : 0;
        return true;
    }
    *nt = -1;
    *nk = s.nkids >= 2 ? (s.nkids < s.count ? s.nkids : s.count) : 1;
    int kx = 0;
    if (s.nkids < 2) {
        kx = kTravMaxK;
        for (int k = kTravMaxK - 1; k >= 0; --k)
            if (k < s.count && s.ids[k] == s.x) kx = k;
    }
    const bool found = kx < kTravMaxK;
    int32_t idx = -1;
    double qx = 0.0;
    for (int k = 0; k < kTravMaxK; ++k) {
        if (k == kx) {
            idx = s.ids[k];
            qx = s.q[k];
        }
    }
    for (int k = 0; k < kTravMaxK; ++k) {
        const bool in = found && k < s.count;
        const int32_t idk = k == 0 ? idx : (k == kx ? s.ids[0] : s.ids[k]);
        const double qk = k == 0 ? qx : (k == kx ? s.q[0] : s.q[k]);
        ids[k] = in ? idk : -1;
        q[k] = in ? qk : 0.0;
    }
    *swap = found ? kx : 0;
    return found;
}

struct TravTree {
    int n = 0;
    int ok[kTravMaxRows] = {};
    int nk[kTravMaxRows] = {};
    int nt[kTravMaxRows] = {};
    int tail[kTravMaxRows] = {};
    int ci[kTravMaxRows] = {};
    int child[kTravMaxRows][kTravMaxK] = {};
    int32_t ids[kTravMaxRows][kTravMaxK] = {};
    double qr[kTravMaxRows][kTravMaxK] = {};
    double m[kTravMaxRows][kTravMaxK] = {};
    double moff[kTravMaxRows] = {};
    double sc[kTravMaxRows] = {};
    double p[kTravMaxRows] = {};
    uint64_t off_fixed[kTravMaxRows] = {};
    double off_fp64[kTravMaxRows] = {};
    float top[kTravMaxRows] = {};
    int stack[kTravMaxDepth + 1] = {};
};

STRATA_TRAV_HD inline void trav_set_law_fixed(TravTree* t, int v, bool valid, float top, const TravLawFixed& w) {
    const bool ok = valid && w.sum > 0;
    const double sum = ok ? trav_u2d(w.sum) : 1.0;
    for (int k = 0; k < kTravMaxK; ++k) t->m[v][k] = ok ? trav_u2d(w.pq[k]) / sum : 0.0;
    t->moff[v] = ok ? trav_u2d(w.off) / sum : 0.0;
    t->off_fixed[v] = ok ? w.off : 0;
    t->off_fp64[v] = 0.0;
    t->top[v] = top;
    t->ci[v] = 0;
    t->ok[v] = ok ? 1 : 0;
}

STRATA_TRAV_HD inline void trav_set_law_fp64(TravTree* t, int v, bool valid, float top, const TravLawFp64& w) {
    const bool ok = valid && w.sum > 0.0 && trav_finite(w.sum);
    const double sum = ok ? w.sum : 1.0;
    for (int k = 0; k < kTravMaxK; ++k) t->m[v][k] = ok ? w.pq[k] / sum : 0.0;
    t->moff[v] = ok ? w.off / sum : 0.0;
    t->off_fixed[v] = 0;
    t->off_fp64[v] = ok ? w.off : 0.0;
    t->top[v] = top;
    t->ci[v] = 0;
    t->ok[v] = ok ? 1 : 0;
}

STRATA_TRAV_HD inline int trav_try_slot(const TravTree& t, int v, int j) {
    const int nt = t.nt[v];
    if (nt < 0) return j;
    return t.tail[v] != 0 ? (j == 0 ? nt : j - 1) : j;
}

STRATA_TRAV_HD inline double trav_try_norm(const TravTree& t, int v) {
    const int nt = t.nt[v];
    if (nt < 0) return trav_sum8(t.qr[v]);
    double tail[kTravMaxK];
    for (int k = 0; k < kTravMaxK; ++k) tail[k] = k >= nt ? t.qr[v][k] : 0.0;
    return trav_sum8(tail);
}

STRATA_TRAV_HD inline double trav_try_q(const TravTree& t, int v, int j, double isq, int k) {
    const int nt = t.nt[v];
    if (nt < 0) return t.qr[v][k] * isq;
    const int slot = trav_try_slot(t, v, j);
    if (slot != nt) return k == slot ? 1.0 : 0.0;
    if (k < nt) return 0.0;
    const double q = nt == 0 ? t.qr[v][k] : t.qr[v][k] * isq;
    return q > 1.0 ? 1.0 : q;
}

STRATA_TRAV_HD inline double trav_try_ratio(const TravTree& t, int v, int i, double m) {
    const int nt = t.nt[v];
    const double q = t.qr[v][i];
    if (nt >= 0 && i != nt) return m;
    if (!(q > 0.0)) return -1.0;
    if (nt == 0) return q < 1.0 ? m / q : m;
    const double sq = trav_try_norm(t, v);
    return q < sq ? m * sq / q : m;
}

/// Bottom-up traversal verification walk over a prepared `TravTree`.
STRATA_TRAV_HD inline bool trav_walk_tree(TravTree& t, uint64_t seed, uint64_t pos0, int* path, int* n_path,
                                          const TravOpt& opt = TravOpt{}) {
    int top = 0;
    int tests = 0;
    t.stack[0] = 0;
    t.p[0] = 1.0;
    t.sc[0] = 1.0;
    *n_path = 0;
    if (t.ok[0] == 0) return false;
    for (;;) {
        const int v = t.stack[top];
        if (t.ok[v] != 0 && t.ci[v] < t.nk[v]) {
            const int j = t.ci[v];
            const int i = trav_try_slot(t, v, j);
            const double f = opt.ctl == 1 ? (t.p[v] > 0.0 ? t.sc[v] / t.p[v] : 0.0) : t.sc[v];
            const double ratio = trav_try_ratio(t, v, i, f * t.m[v][i]);
            const int c = top < kTravMaxDepth && ratio >= 0.0 ? t.child[v][i] : -1;
            if (c < 0) {
                t.nk[v] = j;
                continue;
            }
            const double pc = ratio < 1.0 ? ratio : 1.0;
            t.p[c] = pc;
            t.sc[c] = pc;
            t.stack[++top] = c;
            continue;
        }
        ++tests;
        bool accept = false;
        if (opt.accept_at >= 0) {
            if (opt.p_test != nullptr && tests <= opt.max_tests) opt.p_test[tests - 1] = t.p[v];
            if (opt.n_tests != nullptr) *opt.n_tests = tests;
            accept = (tests == opt.accept_at);
        } else {
            const double u = trav_uniform(seed, pos0, kTravKeyWalk ^ trav_mix((uint64_t) tests));
            accept = (u < t.p[v]);
        }
        if (accept) {
            *n_path = top + 1;
            for (int i = 0; i <= top; ++i) path[i] = t.stack[i];
            return true;
        }
        if (top == 0) return false;
        --top;
        const int g = t.stack[top];
        const int j = t.ci[g];
        const double isq = 1.0 / trav_try_norm(t, g);
        const double pold = t.p[g];
        const double sc = t.sc[g];
        double d[kTravMaxK];
        for (int k = 0; k < kTravMaxK; ++k) {
            const double x = sc * t.m[g][k] - trav_try_q(t, g, j, isq, k);
            d[k] = x > 0.0 ? x : 0.0;
        }
        const double moff = sc * t.moff[g];
        const double S = moff + trav_sum8(d);
        if (!(S > 0.0) || !trav_finite(S)) {
            t.p[g] = 0.0;
            t.sc[g] = 0.0;
        } else {
            const double den = opt.ctl == 2 ? S : (S + 1.0 - pold);
            const double inv = 1.0 / den;
            const double pn = S * inv;
            t.p[g] = pn < 1.0 ? pn : 1.0;
            for (int k = 0; k < kTravMaxK; ++k) t.m[g][k] = d[k] * inv;
            t.moff[g] = moff * inv;
            t.sc[g] = 1.0;
        }
        if (t.nt[g] < 0 && opt.ctl != 3) t.qr[g][j] = 0.0;
        ++t.ci[g];
    }
}

struct TravPick {
    int kind = 0;        ///< 0: none; 1: support slot; 2: off-support candidate
    int slot = -1;
    uint64_t t_fixed = 0;
    double t_fp64 = 0.0;
};

STRATA_TRAV_HD inline TravPick trav_final_pick(const TravTree& t, int v, double u, bool use_fixed_point) {
    TravPick o;
    const double woff = t.moff[v];
    const double total = trav_sum8(t.m[v]) + woff;
    if (!(total > 0.0) || !trav_finite(total)) return o;
    double c = u * total;
    int last = -1;
    for (int k = 0; k < kTravMaxK; ++k) {
        const double m = t.m[v][k];
        if (m > 0.0) {
            last = k;
            c -= m;
            if (c < 0.0) {
                o.kind = 1;
                o.slot = k;
                return o;
            }
        }
    }
    if (use_fixed_point) {
        const uint64_t off = t.off_fixed[v];
        if (woff > 0.0 && off > 0) {
            const double frac = c / woff;
            uint64_t tt = frac < 1.0 ? trav_d2u(frac * trav_u2d(off)) : off - 1;
            if (tt >= off) tt = off - 1;
            o.kind = 2;
            o.t_fixed = tt;
            return o;
        }
    } else {
        const double off = t.off_fp64[v];
        if (woff > 0.0 && off > 0.0) {
            const double frac = c / woff;
            o.kind = 2;
            o.t_fp64 = frac < 1.0 ? (frac * off) : off;
            return o;
        }
    }
    if (last >= 0) {
        o.kind = 1;
        o.slot = last;
    }
    return o;
}

/// Full traversal verification over any tree interface providing:
///   const DraftDist* state(int v)                                 (null => leaf node)
///   bool cand(int v, const int32_t** ids, const float** val, int64_t* n)
///   int  child(int v, int32_t token)                              (-1 => absent)
///   int64_t vocab()
template <class Tree>
STRATA_TRAV_HD inline bool trav_walk(const Tree& T, int root, uint64_t seed, uint64_t pos0, TravOut* out,
                                     TravOpt opt = TravOpt{}, TravTree* keep = nullptr, int* ids_out = nullptr) {
    TravTree local;
    TravTree& t = keep != nullptr ? *keep : local;
    int id[kTravMaxRows];
    TargetRowView rows[kTravMaxRows];
    t.n = 1;
    id[0] = root;
    const float neg_inf = -std::numeric_limits<float>::infinity();
    for (int a = 0; a < t.n; ++a) {
        const int v = id[a];
        t.ok[a] = 0;
        t.nk[a] = 0;
        t.nt[a] = -1;
        t.tail[a] = 0;
        t.ci[a] = 0;
        t.moff[a] = 0.0;
        t.sc[a] = 1.0;
        t.p[a] = 0.0;
        t.off_fixed[a] = 0;
        t.off_fp64[a] = 0.0;
        t.top[a] = neg_inf;
        for (int k = 0; k < kTravMaxK; ++k) {
            t.child[a][k] = -1;
            t.ids[a][k] = -1;
            t.qr[a][k] = 0.0;
            t.m[a][k] = 0.0;
        }
        rows[a] = TargetRowView{};
        const DraftDist* sp = T.state(v);
        int support_cnt = 0;
        if (sp == nullptr) {
            // Root must carry a valid draft distribution; non-root leaves draw directly from their target law.
            if (a == 0) continue;
        } else {
            int swap = 0;
            if (!trav_canon(*sp, opt.ctl, t.ids[a], t.qr[a], &t.nk[a], &t.nt[a], &t.tail[a], &swap)) continue;
            support_cnt = sp->count;
        }
        const int32_t* cids = nullptr;
        const float* cval = nullptr;
        int64_t cn = 0;
        if (!T.cand(v, &cids, &cval, &cn)) continue;
        rows[a] = TargetRowView{cids, cval, cn};
        float top = neg_inf;
        const bool valid = trav_row_top(cids, cval, cn, T.vocab(), &top);
        if (opt.use_fixed_point) {
            TravLawFixed w;
            if (valid) trav_row_law_fixed(cids, cval, cn, top, t.ids[a], support_cnt, &w);
            trav_set_law_fixed(&t, a, valid, top, w);
        } else {
            TravLawFp64 w;
            if (valid) trav_row_law_fp64(cids, cval, cn, top, t.ids[a], support_cnt, &w);
            trav_set_law_fp64(&t, a, valid, top, w);
        }
        if (t.ok[a] == 0) continue;
        for (int k = 0; k < t.nk[a]; ++k) {
            const int c = T.child(v, t.ids[a][k]);
            if (c < 0 || t.n >= kTravMaxRows) continue;
            t.child[a][k] = t.n;
            id[t.n++] = c;
        }
    }
    int path[kTravMaxDepth + 1] = {};
    int np = 0;
    if (ids_out != nullptr) {
        for (int a = 0; a < t.n; ++a) ids_out[a] = id[a];
    }
    if (!trav_walk_tree(t, seed, pos0, path, &np, opt)) return false;
    out->n = np;
    for (int i = 0; i < np; ++i) out->node[i] = id[path[i]];
    out->has_y = false;
    out->y = -1;
    const int f = path[np - 1];
    if (t.ok[f] != 0) {
        const double ur = opt.u_final >= 0.0
                              ? opt.u_final
                              : trav_uniform(seed, pos0 + (uint64_t) (np - 1), kTravKeyResid);
        const TravPick pk = trav_final_pick(t, f, ur, opt.use_fixed_point);
        if (pk.kind == 1) {
            out->y = t.ids[f][pk.slot];
            out->has_y = true;
        } else if (pk.kind == 2) {
            int cnt = 0;
            while (cnt < kTravMaxK && t.ids[f][cnt] >= 0) ++cnt;
            out->y = opt.use_fixed_point
                         ? trav_off_token_fixed(rows[f].ids, rows[f].val, rows[f].n, t.top[f], t.ids[f], cnt,
                                                pk.t_fixed)
                         : trav_off_token_fp64(rows[f].ids, rows[f].val, rows[f].n, t.top[f], t.ids[f], cnt,
                                               pk.t_fp64);
            out->has_y = out->y >= 0;
        }
    }
    return true;
}

/// Verify a linear chain `tokens[0..T-1]` (root = tokens[0], drafts = tokens[1..T-1]) with draft states
/// `states[0..valid_nd-1]` and target candidate rows `rows[0..T-1]`.
/// Writes `out[0..T-1]` so `while (a < T - 1 && tokens[a + 1] == out[a]) ++a` yields the exact accepted prefix
/// and `out[a]` is the exact final (residual or bonus) token. Returns false if traversal cannot apply.
STRATA_TRAV_HD inline bool trav_verify_chain(const int32_t* tokens, int T, const DraftDist* states, int valid_nd,
                                             const TargetRowView* rows, int64_t vocab, uint64_t seed, uint64_t pos0,
                                             int32_t* out, const TravOpt& opt = TravOpt{}) {
    if (tokens == nullptr || states == nullptr || rows == nullptr || out == nullptr || T < 2 || valid_nd < 1)
        return false;
    const int n_chain = valid_nd < (T - 1) ? valid_nd : (T - 1);
    struct ChainAdapter {
        const int32_t* tokens;
        const DraftDist* states;
        const TargetRowView* rows;
        int n_chain;
        int T;
        int64_t v_size;

        STRATA_TRAV_HD const DraftDist* state(int v) const {
            return (v >= 0 && v < n_chain) ? &states[v] : nullptr;
        }
        STRATA_TRAV_HD bool cand(int v, const int32_t** ids, const float** val, int64_t* n) const {
            if (v < 0 || v >= T || rows[v].ids == nullptr || rows[v].val == nullptr || rows[v].n <= 0) return false;
            *ids = rows[v].ids;
            *val = rows[v].val;
            *n = rows[v].n;
            return true;
        }
        STRATA_TRAV_HD int child(int v, int32_t tok) const {
            return (v >= 0 && v < n_chain && tokens[v + 1] == tok) ? (v + 1) : -1;
        }
        STRATA_TRAV_HD int64_t vocab() const { return v_size; }
    };
    ChainAdapter adapter{tokens, states, rows, n_chain, T, vocab};
    TravOut res;
    if (!trav_walk(adapter, 0, seed, pos0, &res, opt) || res.n < 1 || !res.has_y) return false;
    const int accepted = res.n - 1;   // number of accepted drafts in [0..n_chain]
    for (int i = 0; i < accepted; ++i) out[i] = tokens[i + 1];
    out[accepted] = res.y;
    // Fill any unvisited tail rows independently from their target laws (preserves exactness for hybrid chains).
    for (int r = accepted + 1; r < T; ++r) {
        const double u = trav_uniform(seed, pos0 + (uint64_t) r, kTravKeyResid);
        int32_t tok = -1;
        if (trav_sample_row_fp64(rows[r].ids, rows[r].val, rows[r].n, vocab, u, &tok)) {
            out[r] = tok;
        } else {
            out[r] = rows[r].n > 0 && rows[r].ids[0] >= 0 ? rows[r].ids[0] : 0;
        }
    }
    return true;
}

}  // namespace strata::spec

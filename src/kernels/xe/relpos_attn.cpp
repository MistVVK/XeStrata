// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/kernels/xe/relpos_attn.cpp - shared parameterized relative-position + sink + sigmoid-gated GQA attention
// (Stage 3 B9).  Runs 8 logical 16-lane sub-groups (128 threads/WG) on both 16-wide (Intel) and 32-wide (NVIDIA/AMD)
// sub-groups without crossing 16-lane halves.
#include "strata/kernels/relpos_attn.hpp"
#include "strata/kernels/matrix_report.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/core/runtime.hpp"
#include "strata/platform/env.hpp"
#include "strata/prefill/act_contract.hpp"
#include "attn_parts.hpp"
#include "amd_wmma.hpp"
#include "nv_mma.hpp"
#define STRATA_DEVICE_ARCH_TAG_TU xe_relpos_attn
#include "strata/kernels/device_arch_tag.hpp"

#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>

#if defined(__SYCL_DEVICE_ONLY__) && (defined(__NVPTX__) || defined(__AMDGCN__))
#define RELPOS_REQD_SG [[sycl::reqd_sub_group_size(32)]]
#else
#define RELPOS_REQD_SG [[sycl::reqd_sub_group_size(16)]]
#endif

namespace strata::kernels {
namespace {

constexpr int kMaxDRel = 32;
constexpr int kMaxSplits = 16;

bool ab_relpos_sweep_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        if (const char* v = strata::env_get("AB_RELPOS_SWEEP"); v != nullptr && v[0] != '\0')
            return std::strcmp(v, "0") != 0;
        if (const char* all = strata::env_get("AB_ALL"); all != nullptr && all[0] != '\0')
            return std::strcmp(all, "0") != 0;
        return true;
    }();
    return enabled;
}

template <int HD>
void launch_relpos_split_merge(sycl::queue& q, const float* part_m, const float* part_l, const float* part_o,
                               const float* gate_buf, float* attn_out, int M, int n_head, int n_splits, void* stream) {
    const auto ev = q.parallel_for(
        sycl::nd_range<2>(sycl::range<2>((size_t) M, (size_t) n_head * (size_t) HD), sycl::range<2>(1, (size_t) HD)),
        [=](sycl::nd_item<2> it) [[sycl::reqd_work_group_size(1, HD)]] RELPOS_REQD_SG {
            const int m = (int) it.get_group(0);
            const int head = (int) it.get_group(1);
            const int d = (int) it.get_local_id(1);
            const size_t base = ((size_t) m * (size_t) n_head + (size_t) head) * (size_t) n_splits;
            float gm = -1e30f;
            for (int sp = 0; sp < n_splits; ++sp) {
                if (part_l[base + (size_t) sp] > 0.0f) gm = sycl::fmax(gm, part_m[base + (size_t) sp]);
            }
            float gl = 0.0f, go = 0.0f;
            for (int sp = 0; sp < n_splits; ++sp) {
                const float pl = part_l[base + (size_t) sp];
                if (pl <= 0.0f) continue;
                const float w = sycl::native::exp(part_m[base + (size_t) sp] - gm);
                gl = sycl::fma(pl, w, gl);
                go = sycl::fma(part_o[(base + (size_t) sp) * HD + (size_t) d], w, go);
            }
            const size_t oidx = ((size_t) m * (size_t) n_head + (size_t) head) * HD + (size_t) d;
            const float val = gl > 0.0f ? (go / gl) : 0.0f;
            attn_out[oidx] = val / (1.0f + sycl::native::exp(-gate_buf[oidx]));
        });
    if (!stream) core::Runtime::get().wait(ev, "relpos_sink_gqa_attn");
}

struct SplitScratch {
    sycl::queue q_;
    float* buf = nullptr;
    size_t cap_floats = 0;

    explicit SplitScratch(sycl::queue& q) : q_(q) {}
    ~SplitScratch() {
        if (buf != nullptr) sycl::free(buf, q_);
    }

    void ensure(size_t need) {
        if (need <= cap_floats) return;
        if (buf != nullptr) sycl::free(buf, q_);
        buf = sycl::malloc_device<float>(need, q_);
        if (buf == nullptr) throw core::DeviceError("relpos_attn: no VRAM for split-K scratch");
        cap_floats = need;
    }
};

inline float lane16_sum(const sycl::sub_group& sg, float v) {
    v += sycl::permute_group_by_xor(sg, v, 8);
    v += sycl::permute_group_by_xor(sg, v, 4);
    v += sycl::permute_group_by_xor(sg, v, 2);
    v += sycl::permute_group_by_xor(sg, v, 1);
    return v;
}

[[maybe_unused]] inline float lane16_max(const sycl::sub_group& sg, float v) {
    v = sycl::fmax(v, sycl::permute_group_by_xor(sg, v, 8));
    v = sycl::fmax(v, sycl::permute_group_by_xor(sg, v, 4));
    v = sycl::fmax(v, sycl::permute_group_by_xor(sg, v, 2));
    v = sycl::fmax(v, sycl::permute_group_by_xor(sg, v, 1));
    return v;
}

// Decode Split-K + Shared-KV GQA FlashDecoding (M <= 8, d_rel <= 16, gqa <= 4, dense/SWA KV).
template <int HD, int GQA, bool SWA_POW2>
void launch_relpos_split_decode(sycl::queue& q, const float* q_buf, const float* r_buf, const float* rel_proj_pad,
                                const float* sinks_buf, const float* gate_buf, const sycl::half* k_cache,
                                const sycl::half* v_cache, const int32_t* slot_ids, const int32_t* pos_buf,
                                float* attn_out, int M, const RelPosAttnShape& sh, int n_splits, void* stream) {
    constexpr int DPL = HD / 16;
    const int n_head = sh.n_head;
    const int n_head_kv = sh.n_head_kv;
    const int d_rel = sh.d_rel;
    const int rel_extent = sh.rel_extent;
    const int rel_stride = rel_extent + 1;
    const int is_swa = sh.is_swa;
    const int swa_win = sh.swa_win;
    const int kv_stride = sh.kv_stride;
    const int swa_mask = kv_stride - 1;
    const size_t kv_row_stride = (size_t) n_head_kv * HD;
    const float scale = 1.0f / std::sqrt((float) HD);

    const size_t n_slots_ml = (size_t) M * (size_t) n_head * (size_t) n_splits;
    const size_t need = n_slots_ml * (size_t) (2 + HD);
    auto& scratch = core::Runtime::of_queue(q).queue_item<SplitScratch>(q);
    scratch.ensure(need);
    float* part_m = scratch.buf;
    float* part_l = part_m + n_slots_ml;
    float* part_o = part_l + n_slots_ml;

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh_m(8, h);
        sycl::local_accessor<float, 1> sh_l(8, h);
        sycl::local_accessor<float, 1> sh_o((size_t) 8 * HD, h);
        const sycl::nd_range<2> nr(sycl::range<2>((size_t) M * (size_t) n_head_kv, (size_t) n_splits * 128u),
                                   sycl::range<2>(1, 128u));
        h.parallel_for(nr, [=](sycl::nd_item<2> it) [[sycl::reqd_work_group_size(1, 128)]] RELPOS_REQD_SG {
            const int g0 = (int) it.get_group(0);
            const int m = g0 / n_head_kv;
            const int kh = g0 - m * n_head_kv;
            const int sp = (int) it.get_group(1);
            const int tid = (int) it.get_local_id(1);
            const int sg_idx = tid >> 4;
            const int lane = tid & 15;
            const sycl::sub_group sg = it.get_sub_group();
            const int slot = slot_ids[m];
            const int qpos = pos_buf[m];
            const int k_start = is_swa ? sycl::max(0, qpos - swa_win + 1) : 0;
            const int k_end = qpos + 1;
            const int len = k_end - k_start;

            int sp_start = k_start;
            int sp_end = k_end;
            if (len <= 64) {
                if (sp > 0) sp_start = k_end;
            } else {
                const int chunk = (len + n_splits - 1) / n_splits;
                sp_start = k_start + sp * chunk;
                sp_end = sycl::min(k_end, sp_start + chunk);
            }

            const int h_base = kh * GQA;
            if (sp > 0 && sp_start >= sp_end) {
                if (tid < GQA) {
                    const size_t pidx = ((size_t) m * (size_t) n_head + (size_t) (h_base + tid)) * (size_t) n_splits +
                                        (size_t) sp;
                    part_m[pidx] = -1e30f;
                    part_l[pidx] = 0.0f;
                }
                return;
            }

            const size_t lane_off = (size_t) lane * DPL;
            float qv[GQA][DPL], o_acc[GQA][DPL];
            float r_lane[GQA], m_max[GQA], l_sum[GQA];
#pragma unroll
            for (int g = 0; g < GQA; ++g) {
                const int head = h_base + g;
                r_lane[g] = (lane < d_rel) ? r_buf[((size_t) m * (size_t) n_head + (size_t) head) * (size_t) d_rel +
                                                   (size_t) lane]
                                           : 0.0f;
                const float* qp = q_buf + ((size_t) m * (size_t) n_head + (size_t) head) * HD + lane_off;
#pragma unroll
                for (int u = 0; u < DPL; ++u) {
                    qv[g][u] = qp[u] * scale;
                    o_acc[g][u] = 0.0f;
                }
                const bool fold_sink = (sp == 0 && sg_idx == 0);
                m_max[g] = fold_sink ? sinks_buf[(size_t) m * (size_t) n_head + (size_t) head] : -1e30f;
                l_sum[g] = fold_sink ? 1.0f : 0.0f;
            }

            const size_t slot_base = (size_t) slot * (size_t) kv_stride;
            const size_t kh_off = (size_t) kh * HD + lane_off;
            const sycl::half* k_slot = k_cache + slot_base * kv_row_stride + kh_off;
            const sycl::half* v_slot = v_cache + slot_base * kv_row_stride + kh_off;
            const float* rel_row = rel_proj_pad + ((lane < d_rel) ? (size_t) lane * (size_t) rel_stride : 0u);

            for (int k0 = sp_start; k0 < sp_end; k0 += 8) {
                const int kk = sycl::min(k0 + sg_idx, sp_end - 1);
                const bool live = (k0 + sg_idx) < sp_end;
                int kidx = kk;
                if (is_swa) {
                    if constexpr (SWA_POW2) kidx = kk & swa_mask;
                    else kidx = kk % kv_stride;
                }
                const size_t kv_off = (size_t) kidx * kv_row_stride;
                const sycl::half* kp = k_slot + kv_off;
                float kreg[DPL];
#pragma unroll
                for (int u = 0; u < DPL; u += 4) {
                    const auto kv4 = *reinterpret_cast<const sycl::vec<sycl::half, 4>*>(kp + u);
                    kreg[u + 0] = (float) kv4[0];
                    kreg[u + 1] = (float) kv4[1];
                    kreg[u + 2] = (float) kv4[2];
                    kreg[u + 3] = (float) kv4[3];
                }
                float sc[GQA];
#pragma unroll
                for (int g = 0; g < GQA; ++g) {
                    float dt = 0.0f;
#pragma unroll
                    for (int u = 0; u < DPL; ++u) dt = sycl::fma(qv[g][u], kreg[u], dt);
                    sc[g] = lane16_sum(sg, dt);
                }
                // Work-group uniform test skips rel_proj_pad loads & shuffles when all 8 keys exceed rel_extent.
                if (qpos - k0 < rel_extent + 8) {
                    const int dist = sycl::min(sycl::max(0, qpos - kk), rel_extent);
                    const float rv = rel_row[dist];
#pragma unroll
                    for (int g = 0; g < GQA; ++g) sc[g] += lane16_sum(sg, r_lane[g] * rv);
                }
                if (live) {
                    const sycl::half* vp = v_slot + kv_off;
                    float vreg[DPL];
#pragma unroll
                    for (int u = 0; u < DPL; u += 4) {
                        const auto vv4 = *reinterpret_cast<const sycl::vec<sycl::half, 4>*>(vp + u);
                        vreg[u + 0] = (float) vv4[0];
                        vreg[u + 1] = (float) vv4[1];
                        vreg[u + 2] = (float) vv4[2];
                        vreg[u + 3] = (float) vv4[3];
                    }
#pragma unroll
                    for (int g = 0; g < GQA; ++g) {
                        const float mn = sycl::fmax(m_max[g], sc[g]);
                        const float corr = l_sum[g] > 0.0f ? sycl::native::exp(m_max[g] - mn) : 0.0f;
                        const float p = sycl::native::exp(sc[g] - mn);
                        l_sum[g] = sycl::fma(l_sum[g], corr, p);
                        m_max[g] = mn;
#pragma unroll
                        for (int u = 0; u < DPL; ++u) o_acc[g][u] = sycl::fma(p, vreg[u], o_acc[g][u] * corr);
                    }
                }
            }

#pragma unroll
            for (int g = 0; g < GQA; ++g) {
                if (lane == 0) {
                    sh_m[sg_idx] = m_max[g];
                    sh_l[sg_idx] = l_sum[g];
                }
#pragma unroll
                for (int u = 0; u < DPL; ++u) sh_o[(size_t) sg_idx * HD + lane_off + u] = o_acc[g][u];
                sycl::group_barrier(it.get_group());
                if (sg_idx == 0) {
                    float gm = -1e30f;
                    for (int s = 0; s < 8; ++s)
                        if (sh_l[s] > 0.0f) gm = sycl::fmax(gm, sh_m[s]);
                    float gl = 0.0f, go[DPL] = {};
                    for (int s = 0; s < 8; ++s) {
                        if (sh_l[s] <= 0.0f) continue;
                        const float w = sycl::native::exp(sh_m[s] - gm);
                        gl = sycl::fma(sh_l[s], w, gl);
#pragma unroll
                        for (int u = 0; u < DPL; ++u) go[u] = sycl::fma(sh_o[(size_t) s * HD + lane_off + u], w, go[u]);
                    }
                    const size_t pidx = ((size_t) m * (size_t) n_head + (size_t) (h_base + g)) * (size_t) n_splits +
                                        (size_t) sp;
                    if (lane == 0) {
                        part_m[pidx] = gm;
                        part_l[pidx] = gl;
                    }
                    float* dst = part_o + pidx * HD + lane_off;
#pragma unroll
                    for (int u = 0; u < DPL; ++u) dst[u] = go[u];
                }
                if constexpr (GQA > 1) {
                    if (g + 1 < GQA) sycl::group_barrier(it.get_group());
                }
            }
        });
    });

    launch_relpos_split_merge<HD>(q, part_m, part_l, part_o, gate_buf, attn_out, M, n_head, n_splits, stream);
}

// Single-KV-Sweep Split-K Verify FlashDecoding (M = 2..31, d_rel <= 16, gqa <= 4, dense/SWA KV).
// BQ (8 or 16) logical 16-lane sub-groups hold one query token each and cooperatively stage BK=16 FP16 K/V tiles in
// SLM so every KV entry is loaded once across all BQ tokens and GQA heads while Split-K saturates the GPU.
template <int HD, int GQA, bool SWA_POW2, int BQ>
void launch_relpos_split_verify(sycl::queue& q, const float* q_buf, const float* r_buf, const float* rel_proj_pad,
                                const float* sinks_buf, const float* gate_buf, const sycl::half* k_cache,
                                const sycl::half* v_cache, const int32_t* slot_ids, const int32_t* pos_buf,
                                float* attn_out, int M, const RelPosAttnShape& sh, int n_splits, void* stream) {
    constexpr int kWg = BQ * 16;
    constexpr int kBk = 16;
    constexpr int DPL = HD / 16;
    constexpr int kHd4 = HD / 4;
    const int n_head = sh.n_head;
    const int n_head_kv = sh.n_head_kv;
    const int d_rel = sh.d_rel;
    const int rel_extent = sh.rel_extent;
    const int rel_stride = rel_extent + 1;
    const int is_swa = sh.is_swa;
    const int swa_win = sh.swa_win;
    const int kv_stride = sh.kv_stride;
    const int swa_mask = kv_stride - 1;
    const size_t kv_row_stride = (size_t) n_head_kv * HD;
    const float scale = 1.0f / std::sqrt((float) HD);
    const size_t m_tiles = (size_t) ((M + BQ - 1) / BQ);

    float* part_m = nullptr;
    float* part_l = nullptr;
    float* part_o = nullptr;
    if (n_splits > 1) {
        const size_t n_slots_ml = (size_t) M * (size_t) n_head * (size_t) n_splits;
        const size_t need = n_slots_ml * (size_t) (2 + HD);
        auto& scratch = core::Runtime::of_queue(q).queue_item<SplitScratch>(q);
        scratch.ensure(need);
        part_m = scratch.buf;
        part_l = part_m + n_slots_ml;
        part_o = part_l + n_slots_ml;
    }

    const auto ev = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::vec<sycl::half, 4>, 1> sh_k((size_t) kBk * kHd4, h);
        sycl::local_accessor<sycl::vec<sycl::half, 4>, 1> sh_v((size_t) kBk * kHd4, h);
        sycl::local_accessor<int32_t, 1> sh_meta(6, h);  // [slot0, unif, k_min, k_max, pmin, max_len]
        const sycl::nd_range<2> nr(sycl::range<2>(m_tiles * (size_t) n_head_kv, (size_t) n_splits * (size_t) kWg),
                                   sycl::range<2>(1, (size_t) kWg));
        h.parallel_for(nr, [=](sycl::nd_item<2> it) [[sycl::reqd_work_group_size(1, kWg)]] RELPOS_REQD_SG {
            const int g0 = (int) it.get_group(0);
            const int mt = g0 / n_head_kv;
            const int kh = g0 - mt * n_head_kv;
            const int m0 = mt * BQ;
            const int mm = sycl::min(BQ, M - m0);
            const int sp = (int) it.get_group(1);
            const int tid = (int) it.get_local_id(1);
            const int sg_idx = tid >> 4;
            const int lane = tid & 15;
            const sycl::sub_group sg = it.get_sub_group();
            const bool m_live = sg_idx < mm;
            const int m = m0 + (m_live ? sg_idx : 0);
            const int my_slot = slot_ids[m];
            const int my_qpos = pos_buf[m];

            if (tid == 0) {
                const int s0 = slot_ids[m0];
                int unif = 1;
                int pmin = pos_buf[m0], pmax = pos_buf[m0];
                int max_len = (pmax + 1) - (is_swa ? sycl::max(0, pmax - swa_win + 1) : 0);
                for (int i = 1; i < mm; ++i) {
                    if (slot_ids[m0 + i] != s0) unif = 0;
                    const int p = pos_buf[m0 + i];
                    if (p < pmin) pmin = p;
                    if (p > pmax) pmax = p;
                    const int l = (p + 1) - (is_swa ? sycl::max(0, p - swa_win + 1) : 0);
                    if (l > max_len) max_len = l;
                }
                sh_meta[0] = s0;
                sh_meta[1] = unif;
                sh_meta[2] = is_swa ? sycl::max(0, pmin - swa_win + 1) : 0;
                sh_meta[3] = pmax + 1;
                sh_meta[4] = pmin;
                sh_meta[5] = max_len;
            }
            sycl::group_barrier(it.get_group());

            const int h_base = kh * GQA;
            const bool unif_slot = sh_meta[1] != 0;
            int sp_start = sh_meta[2];
            int sp_end = sh_meta[3];
            if (unif_slot) {
                const int len = sp_end - sp_start;
                if (len <= 64) {
                    if (sp > 0) sp_start = sp_end;
                } else {
                    const int chunk = (len + n_splits - 1) / n_splits;
                    sp_start = sh_meta[2] + sp * chunk;
                    sp_end = sycl::min(sh_meta[3], sp_start + chunk);
                }
                if (sp > 0 && sp_start >= sp_end) {
                    if (m_live && lane < GQA) {
                        const size_t pidx = ((size_t) m * (size_t) n_head + (size_t) (h_base + lane)) *
                                                (size_t) n_splits +
                                            (size_t) sp;
                        part_m[pidx] = -1e30f;
                        part_l[pidx] = 0.0f;
                    }
                    return;
                }
            }

            const size_t lane_off = (size_t) lane * DPL;
            const size_t lane_v4 = (size_t) lane * (DPL / 4);
            float qv[GQA][DPL], o_acc[GQA][DPL];
            float r_lane[GQA], m_max[GQA], l_sum[GQA];
            const bool fold_sink = (sp == 0);
#pragma unroll
            for (int g = 0; g < GQA; ++g) {
                const int head = h_base + g;
                r_lane[g] = (lane < d_rel) ? r_buf[((size_t) m * (size_t) n_head + (size_t) head) * (size_t) d_rel +
                                                   (size_t) lane]
                                           : 0.0f;
                const float* qp = q_buf + ((size_t) m * (size_t) n_head + (size_t) head) * HD + lane_off;
#pragma unroll
                for (int u = 0; u < DPL; ++u) {
                    qv[g][u] = qp[u] * scale;
                    o_acc[g][u] = 0.0f;
                }
                m_max[g] = fold_sink ? sinks_buf[(size_t) m * (size_t) n_head + (size_t) head] : -1e30f;
                l_sum[g] = fold_sink ? 1.0f : 0.0f;
            }
            const float* rel_row = rel_proj_pad + ((lane < d_rel) ? (size_t) lane * (size_t) rel_stride : 0u);

            if (unif_slot) {
                const int slot0 = sh_meta[0];
                const int pmin_tile = sh_meta[4];
                const size_t slot_base = (size_t) slot0 * (size_t) kv_stride;
                const sycl::half* k_base = k_cache + slot_base * kv_row_stride + (size_t) kh * HD;
                const sycl::half* v_base = v_cache + slot_base * kv_row_stride + (size_t) kh * HD;

                for (int k0 = sp_start; k0 < sp_end; k0 += kBk) {
                    const int bk_cur = sycl::min(kBk, sp_end - k0);
                    const int tot_v4 = bk_cur * kHd4;
                    for (int idx = tid; idx < tot_v4; idx += kWg) {
                        const int j = idx / kHd4;
                        const int c4 = idx & (kHd4 - 1);
                        const int kk = k0 + j;
                        int kidx = kk;
                        if (is_swa) {
                            if constexpr (SWA_POW2) kidx = kk & swa_mask;
                            else kidx = kk % kv_stride;
                        }
                        const size_t off = (size_t) kidx * kv_row_stride + (size_t) c4 * 4u;
                        sh_k[idx] = *reinterpret_cast<const sycl::vec<sycl::half, 4>*>(k_base + off);
                        sh_v[idx] = *reinterpret_cast<const sycl::vec<sycl::half, 4>*>(v_base + off);
                    }
                    sycl::group_barrier(it.get_group());

                    const bool rel_active = (pmin_tile - (k0 + bk_cur - 1)) < rel_extent;
                    for (int j = 0; j < bk_cur; ++j) {
                        const int kk = k0 + j;
                        const bool valid = m_live && (kk <= my_qpos) && (!is_swa || (my_qpos - kk < swa_win));
                        const size_t row_v4 = (size_t) j * kHd4 + lane_v4;
                        float kreg[DPL];
#pragma unroll
                        for (int u4 = 0; u4 < DPL / 4; ++u4) {
                            const auto kv4 = sh_k[row_v4 + (size_t) u4];
                            kreg[u4 * 4 + 0] = (float) kv4[0];
                            kreg[u4 * 4 + 1] = (float) kv4[1];
                            kreg[u4 * 4 + 2] = (float) kv4[2];
                            kreg[u4 * 4 + 3] = (float) kv4[3];
                        }
                        float sc[GQA];
#pragma unroll
                        for (int g = 0; g < GQA; ++g) {
                            float dt = 0.0f;
#pragma unroll
                            for (int u = 0; u < DPL; ++u) dt = sycl::fma(qv[g][u], kreg[u], dt);
                            sc[g] = lane16_sum(sg, dt);
                        }
                        if (rel_active) {
                            const int dist = sycl::min(sycl::max(0, my_qpos - kk), rel_extent);
                            const float rv = rel_row[dist];
#pragma unroll
                            for (int g = 0; g < GQA; ++g) sc[g] += lane16_sum(sg, r_lane[g] * rv);
                        }
                        if (valid) {
                            float vreg[DPL];
#pragma unroll
                            for (int u4 = 0; u4 < DPL / 4; ++u4) {
                                const auto vv4 = sh_v[row_v4 + (size_t) u4];
                                vreg[u4 * 4 + 0] = (float) vv4[0];
                                vreg[u4 * 4 + 1] = (float) vv4[1];
                                vreg[u4 * 4 + 2] = (float) vv4[2];
                                vreg[u4 * 4 + 3] = (float) vv4[3];
                            }
#pragma unroll
                            for (int g = 0; g < GQA; ++g) {
                                const float mn = sycl::fmax(m_max[g], sc[g]);
                                const float corr = l_sum[g] > 0.0f ? sycl::native::exp(m_max[g] - mn) : 0.0f;
                                const float p = sycl::native::exp(sc[g] - mn);
                                l_sum[g] = sycl::fma(l_sum[g], corr, p);
                                m_max[g] = mn;
#pragma unroll
                                for (int u = 0; u < DPL; ++u) o_acc[g][u] = sycl::fma(p, vreg[u], o_acc[g][u] * corr);
                            }
                        }
                    }
                    sycl::group_barrier(it.get_group());
                }
            } else {
                const int my_k_start = is_swa ? sycl::max(0, my_qpos - swa_win + 1) : 0;
                const int my_k_end = my_qpos + 1;
                const int my_len = my_k_end - my_k_start;
                int my_sp_start = my_k_start;
                int my_sp_end = my_k_end;
                if (my_len <= 64) {
                    if (sp > 0) my_sp_start = my_k_end;
                } else {
                    const int chunk = (my_len + n_splits - 1) / n_splits;
                    my_sp_start = my_k_start + sp * chunk;
                    my_sp_end = sycl::min(my_k_end, my_sp_start + chunk);
                }
                const int tile_max_len = sh_meta[5];
                const int max_steps =
                    (tile_max_len <= 64) ? (sp == 0 ? tile_max_len : 0) : ((tile_max_len + n_splits - 1) / n_splits);
                const size_t slot_base = (size_t) my_slot * (size_t) kv_stride;
                const sycl::half* k_slot = k_cache + slot_base * kv_row_stride + (size_t) kh * HD + lane_off;
                const sycl::half* v_slot = v_cache + slot_base * kv_row_stride + (size_t) kh * HD + lane_off;
                for (int step = 0; step < max_steps; ++step) {
                    const int kk = sycl::min(my_sp_start + step, sycl::max(my_k_start, my_sp_end - 1));
                    const bool valid = m_live && (my_sp_start + step < my_sp_end);
                    int kidx = kk;
                    if (is_swa) {
                        if constexpr (SWA_POW2) kidx = kk & swa_mask;
                        else kidx = kk % kv_stride;
                    }
                    const size_t kv_off = (size_t) kidx * kv_row_stride;
                    const sycl::half* kp = k_slot + kv_off;
                    float kreg[DPL];
#pragma unroll
                    for (int u = 0; u < DPL; u += 4) {
                        const auto kv4 = *reinterpret_cast<const sycl::vec<sycl::half, 4>*>(kp + u);
                        kreg[u + 0] = (float) kv4[0];
                        kreg[u + 1] = (float) kv4[1];
                        kreg[u + 2] = (float) kv4[2];
                        kreg[u + 3] = (float) kv4[3];
                    }
                    const int dist = sycl::min(sycl::max(0, my_qpos - kk), rel_extent);
                    const float rv = rel_row[dist];
                    float sc[GQA];
#pragma unroll
                    for (int g = 0; g < GQA; ++g) {
                        float dt = 0.0f;
#pragma unroll
                        for (int u = 0; u < DPL; ++u) dt = sycl::fma(qv[g][u], kreg[u], dt);
                        sc[g] = lane16_sum(sg, dt) + lane16_sum(sg, r_lane[g] * rv);
                    }
                    if (valid) {
                        const sycl::half* vp = v_slot + kv_off;
                        float vreg[DPL];
#pragma unroll
                        for (int u = 0; u < DPL; u += 4) {
                            const auto vv4 = *reinterpret_cast<const sycl::vec<sycl::half, 4>*>(vp + u);
                            vreg[u + 0] = (float) vv4[0];
                            vreg[u + 1] = (float) vv4[1];
                            vreg[u + 2] = (float) vv4[2];
                            vreg[u + 3] = (float) vv4[3];
                        }
#pragma unroll
                        for (int g = 0; g < GQA; ++g) {
                            const float mn = sycl::fmax(m_max[g], sc[g]);
                            const float corr = l_sum[g] > 0.0f ? sycl::native::exp(m_max[g] - mn) : 0.0f;
                            const float p = sycl::native::exp(sc[g] - mn);
                            l_sum[g] = sycl::fma(l_sum[g], corr, p);
                            m_max[g] = mn;
#pragma unroll
                            for (int u = 0; u < DPL; ++u) o_acc[g][u] = sycl::fma(p, vreg[u], o_acc[g][u] * corr);
                        }
                    }
                }
            }

            if (m_live) {
                if (n_splits == 1) {
#pragma unroll
                    for (int g = 0; g < GQA; ++g) {
                        const int head = h_base + g;
                        const float il = l_sum[g] > 0.0f ? (1.0f / l_sum[g]) : 0.0f;
                        const float* gp = gate_buf + ((size_t) m * (size_t) n_head + (size_t) head) * HD + lane_off;
                        float* op = attn_out + ((size_t) m * (size_t) n_head + (size_t) head) * HD + lane_off;
#pragma unroll
                        for (int u = 0; u < DPL; ++u) op[u] = (o_acc[g][u] * il) / (1.0f + sycl::native::exp(-gp[u]));
                    }
                } else {
#pragma unroll
                    for (int g = 0; g < GQA; ++g) {
                        const size_t pidx = ((size_t) m * (size_t) n_head + (size_t) (h_base + g)) * (size_t) n_splits +
                                            (size_t) sp;
                        if (lane == 0) {
                            part_m[pidx] = m_max[g];
                            part_l[pidx] = l_sum[g];
                        }
                        float* dst = part_o + pidx * HD + lane_off;
#pragma unroll
                        for (int u = 0; u < DPL; ++u) dst[u] = o_acc[g][u];
                    }
                }
            }
        });
    });

    if (n_splits > 1) {
        launch_relpos_split_merge<HD>(q, part_m, part_l, part_o, gate_buf, attn_out, M, n_head, n_splits, stream);
    } else if (!stream) {
        core::Runtime::get().wait(ev, "relpos_sink_gqa_attn");
    }
}

// Prefill Shared-KV Multi-Query Tiled FlashAttention: 8 query tokens x GQA heads share BK=16 FP16 K/V tiles in SLM.
template <int HD, int GQA, bool SWA_POW2>
void launch_relpos_prefill_tiled(sycl::queue& q, const float* q_buf, const float* r_buf, const float* rel_proj_pad,
                                 const float* sinks_buf, const float* gate_buf, const sycl::half* k_cache,
                                 const sycl::half* v_cache, const int32_t* slot_ids, const int32_t* pos_buf,
                                 float* attn_out, int M, const RelPosAttnShape& sh, void* stream) {
    constexpr int kBq = 8;
    constexpr int kBk = 16;
    constexpr int DPL = HD / 16;
    constexpr int kHd4 = HD / 4;
    const int n_head = sh.n_head;
    const int n_head_kv = sh.n_head_kv;
    const int d_rel = sh.d_rel;
    const int rel_extent = sh.rel_extent;
    const int rel_stride = rel_extent + 1;
    const int is_swa = sh.is_swa;
    const int swa_win = sh.swa_win;
    const int kv_stride = sh.kv_stride;
    const int swa_mask = kv_stride - 1;
    const size_t kv_row_stride = (size_t) n_head_kv * HD;
    const float scale = 1.0f / std::sqrt((float) HD);
    const size_t m_tiles = (size_t) ((M + kBq - 1) / kBq);

    const auto ev = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::vec<sycl::half, 4>, 1> sh_k((size_t) kBk * kHd4, h);
        sycl::local_accessor<sycl::vec<sycl::half, 4>, 1> sh_v((size_t) kBk * kHd4, h);
        sycl::local_accessor<int32_t, 1> sh_meta(5, h);  // [slot0, uniform_slot, k_min, k_max, pmin]
        const sycl::nd_range<2> nr(sycl::range<2>(m_tiles, (size_t) n_head_kv * 128u), sycl::range<2>(1, 128u));
        h.parallel_for(nr, [=](sycl::nd_item<2> it) [[sycl::reqd_work_group_size(1, 128)]] RELPOS_REQD_SG {
            const int m0 = (int) it.get_group(0) * kBq;
            const int mm = sycl::min(kBq, M - m0);
            const int kh = (int) it.get_group(1);
            const int tid = (int) it.get_local_id(1);
            const int sg_idx = tid >> 4;
            const int lane = tid & 15;
            const sycl::sub_group sg = it.get_sub_group();
            const bool m_live = sg_idx < mm;
            const int m = m0 + (m_live ? sg_idx : 0);
            const int my_slot = slot_ids[m];
            const int my_qpos = pos_buf[m];

            if (tid == 0) {
                const int s0 = slot_ids[m0];
                int unif = 1;
                int pmin = pos_buf[m0], pmax = pos_buf[m0];
                for (int i = 1; i < mm; ++i) {
                    if (slot_ids[m0 + i] != s0) unif = 0;
                    const int p = pos_buf[m0 + i];
                    if (p < pmin) pmin = p;
                    if (p > pmax) pmax = p;
                }
                sh_meta[0] = s0;
                sh_meta[1] = unif;
                sh_meta[2] = is_swa ? sycl::max(0, pmin - swa_win + 1) : 0;
                sh_meta[3] = pmax + 1;
                sh_meta[4] = pmin;
            }
            sycl::group_barrier(it.get_group());

            const size_t lane_off = (size_t) lane * DPL;
            const size_t lane_v4 = (size_t) lane * (DPL / 4);
            const int h_base = kh * GQA;
            float qv[GQA][DPL], o_acc[GQA][DPL];
            float r_lane[GQA], m_max[GQA], l_sum[GQA];
#pragma unroll
            for (int g = 0; g < GQA; ++g) {
                const int head = h_base + g;
                r_lane[g] = (lane < d_rel) ? r_buf[((size_t) m * (size_t) n_head + (size_t) head) * (size_t) d_rel +
                                                   (size_t) lane]
                                           : 0.0f;
                const float* qp = q_buf + ((size_t) m * (size_t) n_head + (size_t) head) * HD + lane_off;
#pragma unroll
                for (int u = 0; u < DPL; ++u) {
                    qv[g][u] = qp[u] * scale;
                    o_acc[g][u] = 0.0f;
                }
                m_max[g] = sinks_buf[(size_t) m * (size_t) n_head + (size_t) head];
                l_sum[g] = 1.0f;
            }
            const float* rel_row = rel_proj_pad + ((lane < d_rel) ? (size_t) lane * (size_t) rel_stride : 0u);

            if (sh_meta[1] != 0) {
                const int slot0 = sh_meta[0];
                const int k_min = sh_meta[2];
                const int k_max = sh_meta[3];
                const int pmin_tile = sh_meta[4];
                const size_t slot_base = (size_t) slot0 * (size_t) kv_stride;
                const sycl::half* k_base = k_cache + slot_base * kv_row_stride + (size_t) kh * HD;
                const sycl::half* v_base = v_cache + slot_base * kv_row_stride + (size_t) kh * HD;

                for (int k0 = k_min; k0 < k_max; k0 += kBk) {
                    const int bk_cur = sycl::min(kBk, k_max - k0);
                    const int tot_v4 = bk_cur * kHd4;
                    for (int idx = tid; idx < tot_v4; idx += 128) {
                        const int j = idx / kHd4;
                        const int c4 = idx & (kHd4 - 1);
                        const int kk = k0 + j;
                        int kidx = kk;
                        if (is_swa) {
                            if constexpr (SWA_POW2) kidx = kk & swa_mask;
                            else kidx = kk % kv_stride;
                        }
                        const size_t off = (size_t) kidx * kv_row_stride + (size_t) c4 * 4u;
                        sh_k[idx] = *reinterpret_cast<const sycl::vec<sycl::half, 4>*>(k_base + off);
                        sh_v[idx] = *reinterpret_cast<const sycl::vec<sycl::half, 4>*>(v_base + off);
                    }
                    sycl::group_barrier(it.get_group());

                    const bool rel_active = (pmin_tile - (k0 + bk_cur - 1)) < rel_extent;
                    for (int j = 0; j < bk_cur; ++j) {
                        const int kk = k0 + j;
                        const bool valid = m_live && (kk <= my_qpos) && (!is_swa || (my_qpos - kk < swa_win));
                        const size_t row_v4 = (size_t) j * kHd4 + lane_v4;
                        float kreg[DPL];
#pragma unroll
                        for (int u4 = 0; u4 < DPL / 4; ++u4) {
                            const auto kv4 = sh_k[row_v4 + (size_t) u4];
                            kreg[u4 * 4 + 0] = (float) kv4[0];
                            kreg[u4 * 4 + 1] = (float) kv4[1];
                            kreg[u4 * 4 + 2] = (float) kv4[2];
                            kreg[u4 * 4 + 3] = (float) kv4[3];
                        }
                        float sc[GQA];
#pragma unroll
                        for (int g = 0; g < GQA; ++g) {
                            float dt = 0.0f;
#pragma unroll
                            for (int u = 0; u < DPL; ++u) dt = sycl::fma(qv[g][u], kreg[u], dt);
                            sc[g] = lane16_sum(sg, dt);
                        }
                        if (rel_active) {
                            const int dist = sycl::min(sycl::max(0, my_qpos - kk), rel_extent);
                            const float rv = rel_row[dist];
#pragma unroll
                            for (int g = 0; g < GQA; ++g) sc[g] += lane16_sum(sg, r_lane[g] * rv);
                        }
                        if (valid) {
                            float vreg[DPL];
#pragma unroll
                            for (int u4 = 0; u4 < DPL / 4; ++u4) {
                                const auto vv4 = sh_v[row_v4 + (size_t) u4];
                                vreg[u4 * 4 + 0] = (float) vv4[0];
                                vreg[u4 * 4 + 1] = (float) vv4[1];
                                vreg[u4 * 4 + 2] = (float) vv4[2];
                                vreg[u4 * 4 + 3] = (float) vv4[3];
                            }
#pragma unroll
                            for (int g = 0; g < GQA; ++g) {
                                const float mn = sycl::fmax(m_max[g], sc[g]);
                                const float corr = sycl::native::exp(m_max[g] - mn);
                                const float p = sycl::native::exp(sc[g] - mn);
                                l_sum[g] = sycl::fma(l_sum[g], corr, p);
                                m_max[g] = mn;
#pragma unroll
                                for (int u = 0; u < DPL; ++u) o_acc[g][u] = sycl::fma(p, vreg[u], o_acc[g][u] * corr);
                            }
                        }
                    }
                    sycl::group_barrier(it.get_group());
                }
            } else {
                // Rare mixed-slot batch fallback inside tile: each sub-group attends its own slot directly.
                const int k_start = is_swa ? sycl::max(0, my_qpos - swa_win + 1) : 0;
                const int k_end = my_qpos + 1;
                const int max_len = sh_meta[3];
                const size_t slot_base = (size_t) my_slot * (size_t) kv_stride;
                const sycl::half* k_slot = k_cache + slot_base * kv_row_stride + (size_t) kh * HD + lane_off;
                const sycl::half* v_slot = v_cache + slot_base * kv_row_stride + (size_t) kh * HD + lane_off;
                for (int step = 0; step < max_len; ++step) {
                    const int kk = sycl::min(k_start + step, k_end - 1);
                    const bool valid = m_live && (k_start + step < k_end);
                    int kidx = kk;
                    if (is_swa) {
                        if constexpr (SWA_POW2) kidx = kk & swa_mask;
                        else kidx = kk % kv_stride;
                    }
                    const size_t kv_off = (size_t) kidx * kv_row_stride;
                    const sycl::half* kp = k_slot + kv_off;
                    float kreg[DPL];
#pragma unroll
                    for (int u = 0; u < DPL; u += 4) {
                        const auto kv4 = *reinterpret_cast<const sycl::vec<sycl::half, 4>*>(kp + u);
                        kreg[u + 0] = (float) kv4[0];
                        kreg[u + 1] = (float) kv4[1];
                        kreg[u + 2] = (float) kv4[2];
                        kreg[u + 3] = (float) kv4[3];
                    }
                    const int dist = sycl::min(sycl::max(0, my_qpos - kk), rel_extent);
                    const float rv = rel_row[dist];
                    float sc[GQA];
#pragma unroll
                    for (int g = 0; g < GQA; ++g) {
                        float dt = 0.0f;
#pragma unroll
                        for (int u = 0; u < DPL; ++u) dt = sycl::fma(qv[g][u], kreg[u], dt);
                        sc[g] = lane16_sum(sg, dt) + lane16_sum(sg, r_lane[g] * rv);
                    }
                    if (valid) {
                        const sycl::half* vp = v_slot + kv_off;
                        float vreg[DPL];
#pragma unroll
                        for (int u = 0; u < DPL; u += 4) {
                            const auto vv4 = *reinterpret_cast<const sycl::vec<sycl::half, 4>*>(vp + u);
                            vreg[u + 0] = (float) vv4[0];
                            vreg[u + 1] = (float) vv4[1];
                            vreg[u + 2] = (float) vv4[2];
                            vreg[u + 3] = (float) vv4[3];
                        }
#pragma unroll
                        for (int g = 0; g < GQA; ++g) {
                            const float mn = sycl::fmax(m_max[g], sc[g]);
                            const float corr = sycl::native::exp(m_max[g] - mn);
                            const float p = sycl::native::exp(sc[g] - mn);
                            l_sum[g] = sycl::fma(l_sum[g], corr, p);
                            m_max[g] = mn;
#pragma unroll
                            for (int u = 0; u < DPL; ++u) o_acc[g][u] = sycl::fma(p, vreg[u], o_acc[g][u] * corr);
                        }
                    }
                }
            }

            if (m_live) {
#pragma unroll
                for (int g = 0; g < GQA; ++g) {
                    const int head = h_base + g;
                    const float il = 1.0f / l_sum[g];
                    const float* gp = gate_buf + ((size_t) m * (size_t) n_head + (size_t) head) * HD + lane_off;
                    float* op = attn_out + ((size_t) m * (size_t) n_head + (size_t) head) * HD + lane_off;
#pragma unroll
                    for (int u = 0; u < DPL; ++u) op[u] = (o_acc[g][u] * il) / (1.0f + sycl::native::exp(-gp[u]));
                }
            }
        });
    });
    if (!stream) core::Runtime::get().wait(ev, "relpos_sink_gqa_attn");
}

template <int HD, bool DREL_LE16, bool SWA_POW2>
void launch_relpos_attn(sycl::queue& q, const float* q_buf, const float* r_buf, const float* rel_proj_pad,
                        const float* sinks_buf, const float* gate_buf, const sycl::half* k_cache,
                        const sycl::half* v_cache, const int32_t* slot_ids, const int32_t* pos_buf, float* attn_out,
                        int M, const RelPosAttnShape& sh, void* stream, const int32_t* sel_ids,
                        const int32_t* sel_steps, const uint8_t* sel_use, int sel_cap) {
    constexpr int DPL = HD / 16;
    constexpr size_t kShO = (size_t) 8 * HD;
    constexpr size_t kShR = DREL_LE16 ? 16 : kMaxDRel;
    const int n_head = sh.n_head;
    const int n_head_kv = sh.n_head_kv;
    const int gqa = n_head / n_head_kv;
    const int d_rel = sh.d_rel;
    const int rel_extent = sh.rel_extent;
    const int rel_stride = rel_extent + 1;
    const int is_swa = sh.is_swa;
    const int swa_win = sh.swa_win;
    const int kv_stride = sh.kv_stride;
    const int swa_mask = kv_stride - 1;
    const size_t kv_row_stride = (size_t) n_head_kv * HD;
    const float scale = 1.0f / std::sqrt((float) HD);

    const auto ev = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh_m(8, h);
        sycl::local_accessor<float, 1> sh_l(8, h);
        sycl::local_accessor<float, 1> sh_o(kShO, h);
        sycl::local_accessor<float, 1> sh_r(kShR, h);
        const sycl::nd_range<2> nr(sycl::range<2>((size_t) M, (size_t) n_head * 128), sycl::range<2>(1, 128));
        h.parallel_for(nr, [=](sycl::nd_item<2> it) [[sycl::reqd_work_group_size(1, 128)]] RELPOS_REQD_SG {
            const int m = (int) it.get_group(0), head = (int) it.get_group(1);
            const int tid = (int) it.get_local_id(1);
            const int sg_idx = tid >> 4, lane = tid & 15;
            const sycl::sub_group sg = it.get_sub_group();
            const int kh = head / gqa;
            const int slot = slot_ids[m], qpos = pos_buf[m];
            const size_t lane_off = (size_t) lane * DPL;

            float r_lane = 0.0f;
            if constexpr (DREL_LE16) {
                if (lane < d_rel) r_lane = r_buf[((size_t) m * n_head + head) * d_rel + lane];
            } else {
                if (tid < d_rel) sh_r[tid] = r_buf[((size_t) m * n_head + head) * d_rel + tid];
                sycl::group_barrier(it.get_group());
            }

            float qv[DPL], o_acc[DPL];
            const float* qp = q_buf + ((size_t) m * n_head + head) * HD + lane_off;
#pragma unroll
            for (int u = 0; u < DPL; ++u) {
                qv[u] = qp[u] * scale;
                o_acc[u] = 0.0f;
            }

            const bool sel = sel_ids != nullptr && sel_use != nullptr && sel_use[m] != 0;
            const int32_t* ids = sel ? sel_ids + (size_t) m * sel_cap : nullptr;
            const int k_start = sel ? 0 : (is_swa ? sycl::max(0, qpos - swa_win + 1) : 0);
            const int k_end = sel ? sel_steps[(size_t) m * kStepCount + kStepWidth] : (qpos + 1);
            float m_max = (sg_idx == 0) ? sinks_buf[(size_t) m * n_head + head] : -1e30f;
            float l_sum = (sg_idx == 0) ? 1.0f : 0.0f;
            const size_t slot_base = (size_t) slot * kv_stride;
            const size_t kh_off = (size_t) kh * HD + lane_off;
            const sycl::half* k_slot = k_cache + slot_base * kv_row_stride + kh_off;
            const sycl::half* v_slot = v_cache + slot_base * kv_row_stride + kh_off;
            const float* rel_row = rel_proj_pad + ((lane < d_rel) ? (size_t) lane * rel_stride : 0);

            // Both 16-lane halves of a 32-wide sub-group run identical loop iterations so lane16_sum stays converged.
            for (int k0 = k_start; k0 < k_end; k0 += 8) {
                const int kk = sycl::min(k0 + sg_idx, k_end - 1);
                const int k = sel ? ids[kk] : kk;
                const bool live = k0 + sg_idx < k_end;
                int kidx = k;
                if (is_swa) {
                    if constexpr (SWA_POW2) kidx = k & swa_mask;
                    else kidx = k % kv_stride;
                }
                const size_t kv_off = (size_t) kidx * kv_row_stride;
                const sycl::half* kp = k_slot + kv_off;
                float dt = 0.0f;
#pragma unroll
                for (int u = 0; u < DPL; u += 4) {
                    const auto kv4 = *reinterpret_cast<const sycl::vec<sycl::half, 4>*>(kp + u);
                    dt = sycl::fma(qv[u + 0], (float) kv4[0], dt);
                    dt = sycl::fma(qv[u + 1], (float) kv4[1], dt);
                    dt = sycl::fma(qv[u + 2], (float) kv4[2], dt);
                    dt = sycl::fma(qv[u + 3], (float) kv4[3], dt);
                }
                float sc = lane16_sum(sg, dt);

                if (sel || (qpos - k0 < rel_extent + 8)) {
                    const int dist = sycl::min(sycl::max(0, qpos - k), rel_extent);
                    if constexpr (DREL_LE16) {
                        sc += lane16_sum(sg, r_lane * rel_row[dist]);
                    } else {
                        float rel_dt = 0.0f;
                        for (int dr = lane; dr < d_rel; dr += 16)
                            rel_dt = sycl::fma(sh_r[dr], rel_proj_pad[(size_t) dr * rel_stride + dist], rel_dt);
                        sc += lane16_sum(sg, rel_dt);
                    }
                }

                if (live) {
                    const float mn = sycl::fmax(m_max, sc);
                    const float corr = sycl::native::exp(m_max - mn);
                    const float p = sycl::native::exp(sc - mn);
                    l_sum = sycl::fma(l_sum, corr, p);
                    m_max = mn;
                    const sycl::half* vp = v_slot + kv_off;
#pragma unroll
                    for (int u = 0; u < DPL; u += 4) {
                        const auto vv4 = *reinterpret_cast<const sycl::vec<sycl::half, 4>*>(vp + u);
                        o_acc[u + 0] = sycl::fma(p, (float) vv4[0], o_acc[u + 0] * corr);
                        o_acc[u + 1] = sycl::fma(p, (float) vv4[1], o_acc[u + 1] * corr);
                        o_acc[u + 2] = sycl::fma(p, (float) vv4[2], o_acc[u + 2] * corr);
                        o_acc[u + 3] = sycl::fma(p, (float) vv4[3], o_acc[u + 3] * corr);
                    }
                }
            }

            if (lane == 0) {
                sh_m[sg_idx] = m_max;
                sh_l[sg_idx] = l_sum;
            }
#pragma unroll
            for (int u = 0; u < DPL; ++u) sh_o[(size_t) sg_idx * HD + lane_off + u] = o_acc[u];
            sycl::group_barrier(it.get_group());

            if (sg_idx == 0) {
                float gm = -1e30f;
                for (int s = 0; s < 8; ++s) gm = sycl::fmax(gm, sh_m[s]);
                float gl = 0.0f, go[DPL] = {};
                for (int s = 0; s < 8; ++s) {
                    const float w = sycl::native::exp(sh_m[s] - gm);
                    gl = sycl::fma(sh_l[s], w, gl);
#pragma unroll
                    for (int u = 0; u < DPL; ++u) go[u] = sycl::fma(sh_o[(size_t) s * HD + lane_off + u], w, go[u]);
                }
                const float il = 1.0f / gl;
                const float* gp = gate_buf + ((size_t) m * n_head + head) * HD + lane_off;
                float* op = attn_out + ((size_t) m * n_head + head) * HD + lane_off;
#pragma unroll
                for (int u = 0; u < DPL; ++u) op[u] = (go[u] * il) / (1.0f + sycl::native::exp(-gp[u]));
            }
        });
    });
    if (!stream) core::Runtime::get().wait(ev, "relpos_sink_gqa_attn");
}

template <int HD, int GQA>
void dispatch_relpos_gqa_fast(sycl::queue& q, const float* q_buf, const float* r_buf, const float* rel_proj_pad,
                              const float* sinks_buf, const float* gate_buf, const sycl::half* k_cache,
                              const sycl::half* v_cache, const int32_t* slot_ids, const int32_t* pos_buf,
                              float* attn_out, int M, const RelPosAttnShape& sh, bool pow2, void* stream) {
    if (M >= 32) {
        if (pow2) {
            launch_relpos_prefill_tiled<HD, GQA, true>(q, q_buf, r_buf, rel_proj_pad, sinks_buf, gate_buf, k_cache,
                                                       v_cache, slot_ids, pos_buf, attn_out, M, sh, stream);
        } else {
            launch_relpos_prefill_tiled<HD, GQA, false>(q, q_buf, r_buf, rel_proj_pad, sinks_buf, gate_buf, k_cache,
                                                        v_cache, slot_ids, pos_buf, attn_out, M, sh, stream);
        }
        return;
    }
    const int n_cu = std::max(1, (int) q.get_device().get_info<sycl::info::device::max_compute_units>());
    const int target_wgs = std::clamp(n_cu * 2, 64, 128);
    if (M >= 2 && ab_relpos_sweep_enabled()) {
        if (M <= 8) {
            const int m_tiles = (M + 7) / 8;
            const int n_splits = std::clamp(target_wgs / std::max(1, m_tiles * sh.n_head_kv), 1, kMaxSplits);
            if (pow2) {
                launch_relpos_split_verify<HD, GQA, true, 8>(q, q_buf, r_buf, rel_proj_pad, sinks_buf, gate_buf,
                                                             k_cache, v_cache, slot_ids, pos_buf, attn_out, M, sh,
                                                             n_splits, stream);
            } else {
                launch_relpos_split_verify<HD, GQA, false, 8>(q, q_buf, r_buf, rel_proj_pad, sinks_buf, gate_buf,
                                                              k_cache, v_cache, slot_ids, pos_buf, attn_out, M, sh,
                                                              n_splits, stream);
            }
        } else {
            const int m_tiles = (M + 15) / 16;
            const int n_splits = std::clamp(target_wgs / std::max(1, m_tiles * sh.n_head_kv), 1, kMaxSplits);
            if (pow2) {
                launch_relpos_split_verify<HD, GQA, true, 16>(q, q_buf, r_buf, rel_proj_pad, sinks_buf, gate_buf,
                                                              k_cache, v_cache, slot_ids, pos_buf, attn_out, M, sh,
                                                              n_splits, stream);
            } else {
                launch_relpos_split_verify<HD, GQA, false, 16>(q, q_buf, r_buf, rel_proj_pad, sinks_buf, gate_buf,
                                                               k_cache, v_cache, slot_ids, pos_buf, attn_out, M, sh,
                                                               n_splits, stream);
            }
        }
        return;
    }
    const int n_splits = std::clamp(target_wgs / std::max(1, M * sh.n_head_kv), 1, kMaxSplits);
    if (pow2) {
        launch_relpos_split_decode<HD, GQA, true>(q, q_buf, r_buf, rel_proj_pad, sinks_buf, gate_buf, k_cache, v_cache,
                                                  slot_ids, pos_buf, attn_out, M, sh, n_splits, stream);
    } else {
        launch_relpos_split_decode<HD, GQA, false>(q, q_buf, r_buf, rel_proj_pad, sinks_buf, gate_buf, k_cache, v_cache,
                                                   slot_ids, pos_buf, attn_out, M, sh, n_splits, stream);
    }
}

// Matrix-engine FP16 tiled prefill FlashAttention (HD=128, d_rel<=16, BQ=64, BK=16, 4 warps of 32 lanes).
// Uses NVIDIA mma.m16n8k16.f16 or AMD WMMA 16x16x16.f16 with FP32 accumulation and exact FP32 online softmax +
// relative-position bias; total SLM is ~30.9 KiB so 2 WGs/CU fit on 64 KiB LDS devices.
template <bool SWA_POW2>
struct RelPosPrefillTcKernel {
    static constexpr int kHd = 128;
    static constexpr int kBq = 64;
    static constexpr int kBk = 16;
    static constexpr int kLd = 136;
    static constexpr float kPScale = 256.0f;
    static constexpr float kInvPScale = 1.0f / 256.0f;

    const float* q_buf;
    const float* r_buf;
    const float* rel_proj_pad;
    const float* sinks_buf;
    const float* gate_buf;
    const sycl::half* k_cache;
    const sycl::half* v_cache;
    const int32_t* slot_ids;
    const int32_t* pos_buf;
    float* attn_out;
    int M;
    int n_head;
    int n_head_kv;
    int gqa;
    int d_rel;
    int rel_extent;
    int rel_stride;
    int is_swa;
    int swa_win;
    int kv_stride;
    int swa_mask;
    size_t kv_row_stride;
    float scale;
    sycl::local_accessor<sycl::vec<uint32_t, 4>, 1> smem;
    sycl::local_accessor<int32_t, 1> s_qpos_acc;
    sycl::local_accessor<int32_t, 1> s_meta_acc;
    sycl::local_accessor<float, 1> s_state_acc;

    [[sycl::reqd_work_group_size(1, 128), sycl::reqd_sub_group_size(32)]] void operator()(sycl::nd_item<2> it) const {
#if STRATA_NV_MMA || STRATA_AMD_WMMA
        const int m0 = (int) it.get_group(0) * kBq;
        const int mm = sycl::min(kBq, M - m0);
        const int head = (int) it.get_group(1);
        const int kh = head / gqa;
        const int tid = (int) it.get_local_id(1);
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const auto grp = it.get_group();
        const auto sg = it.get_sub_group();

        auto* sm_bytes = reinterpret_cast<uint8_t*>(
            smem.template get_multi_ptr<sycl::access::decorated::no>().get());
        auto* s_q = reinterpret_cast<sycl::half*>(sm_bytes);                                // [64][136] = 17408 B
        auto* s_kv = reinterpret_cast<sycl::half*>(sm_bytes + (size_t) kBq * kLd * 2u);     // [16][136] =  4352 B
        auto* s_s = reinterpret_cast<float*>(sm_bytes + (size_t) (kBq + kBk) * kLd * 2u);   // [4][16][16] = 4096 B
        auto* s_r = reinterpret_cast<float*>(sm_bytes + (size_t) (kBq + kBk) * kLd * 2u + 4096u);  // [64][16] = 4096 B
        int32_t* s_qpos = s_qpos_acc.template get_multi_ptr<sycl::access::decorated::no>().get();
        int32_t* s_meta = s_meta_acc.template get_multi_ptr<sycl::access::decorated::no>().get();
        float* s_m_max = s_state_acc.template get_multi_ptr<sycl::access::decorated::no>().get();
        float* s_l_sum = s_m_max + kBq;
        float* s_corr = s_l_sum + kBq;

        if (tid < kBq) {
            const int m = (tid < mm) ? (m0 + tid) : m0;
            s_qpos[tid] = pos_buf[m];
            s_m_max[tid] = (tid < mm) ? sinks_buf[(size_t) m * (size_t) n_head + (size_t) head] : -1e30f;
            s_l_sum[tid] = 1.0f;
            s_corr[tid] = 1.0f;
        }
        if (tid == 0) {
            const int s0 = slot_ids[m0];
            int unif = 1;
            int pmin = pos_buf[m0], pmax = pos_buf[m0];
            for (int i = 1; i < mm; ++i) {
                if (slot_ids[m0 + i] != s0) unif = 0;
                const int p = pos_buf[m0 + i];
                if (p < pmin) pmin = p;
                if (p > pmax) pmax = p;
            }
            s_meta[0] = s0;
            s_meta[1] = unif;
            s_meta[2] = is_swa ? sycl::max(0, pmin - swa_win + 1) : 0;
            s_meta[3] = pmax + 1;
            s_meta[4] = pmin;
        }
        // Load Q [64][128] scaled into FP16 SLM (16 float4 loads per thread).
        for (int idx = tid; idx < kBq * 32; idx += 128) {
            const int r = idx >> 5;
            const int c4 = idx & 31;
            sycl::half* dst = s_q + (size_t) r * kLd + (size_t) (c4 * 4);
            if (r < mm) {
                const float* qp = q_buf + ((size_t) (m0 + r) * (size_t) n_head + (size_t) head) * kHd + (size_t) (c4 * 4);
                const auto q4 = *reinterpret_cast<const sycl::vec<float, 4>*>(qp);
                dst[0] = (sycl::half) (q4[0] * scale);
                dst[1] = (sycl::half) (q4[1] * scale);
                dst[2] = (sycl::half) (q4[2] * scale);
                dst[3] = (sycl::half) (q4[3] * scale);
            } else {
                dst[0] = (sycl::half) 0.0f;
                dst[1] = (sycl::half) 0.0f;
                dst[2] = (sycl::half) 0.0f;
                dst[3] = (sycl::half) 0.0f;
            }
        }
        // Load R [64][16] into SLM.
        for (int idx = tid; idx < kBq * 16; idx += 128) {
            const int r = idx >> 4;
            const int dr = idx & 15;
            s_r[idx] = (r < mm && dr < d_rel)
                           ? r_buf[((size_t) (m0 + r) * (size_t) n_head + (size_t) head) * (size_t) d_rel + (size_t) dr]
                           : 0.0f;
        }
        sycl::group_barrier(grp);

        if (s_meta[1] == 0) {
            // Rare mixed-slot batch fallback inside a 64-token tile: 16-lane scalar attention per query.
            const int half_w = lane >> 4;
            const int l16 = lane & 15;
            for (int r_pair = 0; r_pair < 8; ++r_pair) {
                const int qr = warp * 16 + r_pair * 2 + half_w;
                if (qr >= mm) continue;
                const int m = m0 + qr;
                const int my_slot = slot_ids[m];
                const int my_qpos = s_qpos[qr];
                const int k_start = is_swa ? sycl::max(0, my_qpos - swa_win + 1) : 0;
                const int k_end = my_qpos + 1;
                const size_t slot_base = (size_t) my_slot * (size_t) kv_stride;
                const sycl::half* k_slot = k_cache + slot_base * kv_row_stride + (size_t) kh * kHd + (size_t) (l16 * 8);
                const sycl::half* v_slot = v_cache + slot_base * kv_row_stride + (size_t) kh * kHd + (size_t) (l16 * 8);
                const float* qp = q_buf + ((size_t) m * (size_t) n_head + (size_t) head) * kHd + (size_t) (l16 * 8);
                float qv[8], oa[8];
#pragma unroll
                for (int u = 0; u < 8; ++u) { qv[u] = qp[u] * scale; oa[u] = 0.0f; }
                const float r_l = (l16 < d_rel) ? s_r[qr * 16 + l16] : 0.0f;
                const float* rel_row = rel_proj_pad + ((l16 < d_rel) ? (size_t) l16 * (size_t) rel_stride : 0u);
                float mx = s_m_max[qr], ls = 1.0f;
                for (int kk = k_start; kk < k_end; ++kk) {
                    int kidx = kk;
                    if (is_swa) {
                        if constexpr (SWA_POW2) kidx = kk & swa_mask;
                        else kidx = kk % kv_stride;
                    }
                    const sycl::half* kp = k_slot + (size_t) kidx * kv_row_stride;
                    const sycl::half* vp = v_slot + (size_t) kidx * kv_row_stride;
                    float dt = 0.0f;
#pragma unroll
                    for (int u = 0; u < 8; ++u) dt = sycl::fma(qv[u], (float) kp[u], dt);
                    const int dist = sycl::min(sycl::max(0, my_qpos - kk), rel_extent);
                    const float sc = lane16_sum(sg, dt) + lane16_sum(sg, r_l * rel_row[dist]);
                    const float mn = sycl::fmax(mx, sc);
                    const float corr = sycl::native::exp(mx - mn);
                    const float p = sycl::native::exp(sc - mn);
                    ls = sycl::fma(ls, corr, p);
                    mx = mn;
#pragma unroll
                    for (int u = 0; u < 8; ++u) oa[u] = sycl::fma(p, (float) vp[u], oa[u] * corr);
                }
                const float inv_l = 1.0f / ls;
                const size_t obase = ((size_t) m * (size_t) n_head + (size_t) head) * kHd + (size_t) (l16 * 8);
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const float gv = gate_buf[obase + (size_t) u];
                    attn_out[obase + (size_t) u] = (oa[u] * inv_l) / (1.0f + sycl::native::exp(-gv));
                }
            }
            return;
        }

        const int slot0 = s_meta[0];
        const int k_min = s_meta[2];
        const int k_max = s_meta[3];
        const int pmin_tile = s_meta[4];
        const size_t slot_base = (size_t) slot0 * (size_t) kv_stride;
        const sycl::half* k_base = k_cache + slot_base * kv_row_stride + (size_t) kh * kHd;
        const sycl::half* v_base = v_cache + slot_base * kv_row_stride + (size_t) kh * kHd;

#if STRATA_NV_MMA
        const int g = lane >> 2;
        const int tig = lane & 3;
        float o_acc[16][4];
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            o_acc[nt][0] = o_acc[nt][1] = o_acc[nt][2] = o_acc[nt][3] = 0.0f;
        }
#elif STRATA_AMD_WMMA
        const int lo = lane & 15;
        const int hi = lane >> 4;
        xe::wmma::C o_acc[8];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) xe::wmma::fill(sg, o_acc[nt], 0.0f);
#endif
        float* s_sw = s_s + (size_t) warp * 256u;
        sycl::half* s_pw = reinterpret_cast<sycl::half*>(s_sw);

        for (int k0 = k_min; k0 < k_max; k0 += kBk) {
            const int bk_cur = sycl::min(kBk, k_max - k0);
            // 1. Load K tile [16][128] FP16 into s_kv (4 vec<half,4> loads per thread).
            for (int idx = tid; idx < kBk * 32; idx += 128) {
                const int j = idx >> 5;
                const int c4 = idx & 31;
                auto* dst = reinterpret_cast<sycl::vec<sycl::half, 4>*>(s_kv + (size_t) j * kLd + (size_t) (c4 * 4));
                if (j < bk_cur) {
                    const int kk = k0 + j;
                    int kidx = kk;
                    if (is_swa) {
                        if constexpr (SWA_POW2) kidx = kk & swa_mask;
                        else kidx = kk % kv_stride;
                    }
                    *dst = *reinterpret_cast<const sycl::vec<sycl::half, 4>*>(
                        k_base + (size_t) kidx * kv_row_stride + (size_t) (c4 * 4));
                } else {
                    *dst = sycl::vec<sycl::half, 4>((sycl::half) 0.0f);
                }
            }
            sycl::group_barrier(grp);

            // 2. S = Q[16, 128] @ K[16, 128]^T -> s_sw[16][16] (FP32).
#if STRATA_NV_MMA
            float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const sycl::half* q_r0 = s_q + (size_t) (warp * 16 + g) * kLd;
            const sycl::half* q_r1 = s_q + (size_t) (warp * 16 + g + 8) * kLd;
            const sycl::half* k_r0 = s_kv + (size_t) g * kLd;
            const sycl::half* k_r1 = s_kv + (size_t) (g + 8) * kLd;
#pragma unroll
            for (int kd = 0; kd < kHd; kd += 16) {
                const ptrdiff_t k2t = (ptrdiff_t) kd + 2 * (ptrdiff_t) tig;
                uint32_t a[4] = {
                    *reinterpret_cast<const uint32_t*>(q_r0 + k2t),
                    *reinterpret_cast<const uint32_t*>(q_r1 + k2t),
                    *reinterpret_cast<const uint32_t*>(q_r0 + k2t + 8),
                    *reinterpret_cast<const uint32_t*>(q_r1 + k2t + 8),
                };
                const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(k_r0 + k2t);
                const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(k_r0 + k2t + 8);
                const uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(k_r1 + k2t);
                const uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(k_r1 + k2t + 8);
                xe::nv::mma_f16<false>(s0, a, b0_0, b0_1);
                xe::nv::mma_f16<false>(s1, a, b1_0, b1_1);
            }
            s_sw[g * 16 + 2 * tig + 0] = s0[0];
            s_sw[g * 16 + 2 * tig + 1] = s0[1];
            s_sw[(g + 8) * 16 + 2 * tig + 0] = s0[2];
            s_sw[(g + 8) * 16 + 2 * tig + 1] = s0[3];
            s_sw[g * 16 + 8 + 2 * tig + 0] = s1[0];
            s_sw[g * 16 + 8 + 2 * tig + 1] = s1[1];
            s_sw[(g + 8) * 16 + 8 + 2 * tig + 0] = s1[2];
            s_sw[(g + 8) * 16 + 8 + 2 * tig + 1] = s1[3];
#elif STRATA_AMD_WMMA
            xe::wmma::C s_c;
            xe::wmma::fill(sg, s_c, 0.0f);
#pragma unroll
            for (int kd = 0; kd < kHd; kd += 16) {
                xe::wmma::A<sycl::half> af;
                xe::wmma::Bc<sycl::half> bf;
                xe::wmma::load(sg, af, s_q + (size_t) (warp * 16) * kLd + (size_t) kd, kLd);
                xe::wmma::load(sg, bf, s_kv + (size_t) kd, kLd);
                xe::wmma::mad(sg, s_c, af, bf, s_c);
            }
            xe::wmma::store(sg, s_c, s_sw, 16);
#endif
            sycl::group_barrier(sg);

            // 3. Exact FP32 online softmax + rel_bias + in-place FP16 probability packing (2 rows/iter, 16 lanes/row).
            const bool rel_active = (pmin_tile - (k0 + bk_cur - 1)) < rel_extent;
            const int half_w = lane >> 4;
            const int j = lane & 15;
            const int kk = k0 + j;
            for (int r_pair = 0; r_pair < 8; ++r_pair) {
                const int r = r_pair * 2 + half_w;
                const int qr = warp * 16 + r;
                const int qpos = s_qpos[qr];
                const bool valid = (qr < mm) && (j < bk_cur) && (kk <= qpos) && (!is_swa || (qpos - kk < swa_win));
                float sc = valid ? s_sw[r * 16 + j] : -1e30f;
                if (valid && rel_active) {
                    const int dist = sycl::min(sycl::max(0, qpos - kk), rel_extent);
                    const float* rrow = s_r + (size_t) qr * 16u;
                    float rb = 0.0f;
                    for (int dr = 0; dr < d_rel; ++dr) {
                        rb = sycl::fma(rrow[dr], rel_proj_pad[(size_t) dr * (size_t) rel_stride + (size_t) dist], rb);
                    }
                    sc += rb;
                }
                const float rmax = lane16_max(sg, sc);
                const float old_m = s_m_max[qr];
                const float new_m = sycl::fmax(old_m, rmax);
                const bool any_v = rmax > -1e29f;
                const float corr = any_v ? sycl::native::exp(old_m - new_m) : 1.0f;
                const float p = (valid && any_v) ? sycl::native::exp(sc - new_m) : 0.0f;
                const float psum = lane16_sum(sg, p);
                if (j == 0) {
                    s_m_max[qr] = new_m;
                    s_l_sum[qr] = sycl::fma(s_l_sum[qr], corr, psum);
                    s_corr[qr] = corr;
                }
                sycl::group_barrier(sg);
                s_pw[r * 16 + j] = (sycl::half) (p * kPScale);
            }
            sycl::group_barrier(sg);

            // Rescale O accumulators by corr.
#if STRATA_NV_MMA
            const float c0 = s_corr[warp * 16 + g];
            const float c1 = s_corr[warp * 16 + g + 8];
#pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                o_acc[nt][0] *= c0;
                o_acc[nt][1] *= c0;
                o_acc[nt][2] *= c1;
                o_acc[nt][3] *= c1;
            }
#elif STRATA_AMD_WMMA
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float ce = s_corr[warp * 16 + xe::wmma::row_of(hi, e)];
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) o_acc[nt].v[e] *= ce;
            }
#endif
            sycl::group_barrier(grp);

            // 4. Load V tile [16][128] FP16 into s_kv.
            for (int idx = tid; idx < kBk * 32; idx += 128) {
                const int jj = idx >> 5;
                const int c4 = idx & 31;
                auto* dst = reinterpret_cast<sycl::vec<sycl::half, 4>*>(s_kv + (size_t) jj * kLd + (size_t) (c4 * 4));
                if (jj < bk_cur) {
                    const int kv_k = k0 + jj;
                    int kidx = kv_k;
                    if (is_swa) {
                        if constexpr (SWA_POW2) kidx = kv_k & swa_mask;
                        else kidx = kv_k % kv_stride;
                    }
                    *dst = *reinterpret_cast<const sycl::vec<sycl::half, 4>*>(
                        v_base + (size_t) kidx * kv_row_stride + (size_t) (c4 * 4));
                } else {
                    *dst = sycl::vec<sycl::half, 4>((sycl::half) 0.0f);
                }
            }
            sycl::group_barrier(grp);

            // 5. O += (P * kPScale)[16, 16] @ V[16, 128].
#if STRATA_NV_MMA
            const ptrdiff_t p0 = (ptrdiff_t) g * 16 + 2 * (ptrdiff_t) tig;
            const ptrdiff_t p1 = (ptrdiff_t) (g + 8) * 16 + 2 * (ptrdiff_t) tig;
            uint32_t pa[4] = {
                *reinterpret_cast<const uint32_t*>(s_pw + p0),
                *reinterpret_cast<const uint32_t*>(s_pw + p1),
                *reinterpret_cast<const uint32_t*>(s_pw + p0 + 8),
                *reinterpret_cast<const uint32_t*>(s_pw + p1 + 8),
            };
#pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                const int col = nt * 8 + g;
                const uint32_t v00 = (uint32_t) sycl::bit_cast<uint16_t>(s_kv[(size_t) (2 * tig + 0) * kLd + (size_t) col]);
                const uint32_t v01 = (uint32_t) sycl::bit_cast<uint16_t>(s_kv[(size_t) (2 * tig + 1) * kLd + (size_t) col]);
                const uint32_t v10 = (uint32_t) sycl::bit_cast<uint16_t>(s_kv[(size_t) (8 + 2 * tig + 0) * kLd + (size_t) col]);
                const uint32_t v11 = (uint32_t) sycl::bit_cast<uint16_t>(s_kv[(size_t) (8 + 2 * tig + 1) * kLd + (size_t) col]);
                xe::nv::mma_f16<false>(o_acc[nt], pa, v00 | (v01 << 16), v10 | (v11 << 16));
            }
#elif STRATA_AMD_WMMA
            xe::wmma::A<sycl::half> pf;
            xe::wmma::load(sg, pf, s_pw, 16);
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                xe::wmma::Br<sycl::half> vf;
                xe::wmma::load(sg, vf, s_kv + (size_t) (nt * 16), kLd);
                xe::wmma::mad(sg, o_acc[nt], pf, vf, o_acc[nt]);
            }
#endif
            sycl::group_barrier(grp);
        }

        // Epilogue: normalize by (kPScale * l_sum), apply sigmoid gate, write attn_out.
#if STRATA_NV_MMA
        const int qr0 = warp * 16 + g;
        const int qr1 = qr0 + 8;
        const float inv0 = (qr0 < mm) ? (kInvPScale / s_l_sum[qr0]) : 0.0f;
        const float inv1 = (qr1 < mm) ? (kInvPScale / s_l_sum[qr1]) : 0.0f;
        const size_t base0 = ((size_t) (m0 + qr0) * (size_t) n_head + (size_t) head) * kHd;
        const size_t base1 = ((size_t) (m0 + qr1) * (size_t) n_head + (size_t) head) * kHd;
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            const size_t c0 = (size_t) nt * 8u + (size_t) tig * 2u;
            if (qr0 < mm) {
                attn_out[base0 + c0 + 0] = (o_acc[nt][0] * inv0) / (1.0f + sycl::native::exp(-gate_buf[base0 + c0 + 0]));
                attn_out[base0 + c0 + 1] = (o_acc[nt][1] * inv0) / (1.0f + sycl::native::exp(-gate_buf[base0 + c0 + 1]));
            }
            if (qr1 < mm) {
                attn_out[base1 + c0 + 0] = (o_acc[nt][2] * inv1) / (1.0f + sycl::native::exp(-gate_buf[base1 + c0 + 0]));
                attn_out[base1 + c0 + 1] = (o_acc[nt][3] * inv1) / (1.0f + sycl::native::exp(-gate_buf[base1 + c0 + 1]));
            }
        }
#elif STRATA_AMD_WMMA
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int qr = warp * 16 + xe::wmma::row_of(hi, e);
            if (qr >= mm) continue;
            const float inv = kInvPScale / s_l_sum[qr];
            const size_t base = ((size_t) (m0 + qr) * (size_t) n_head + (size_t) head) * kHd;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const size_t col = (size_t) (nt * 16 + lo);
                attn_out[base + col] = (o_acc[nt].v[e] * inv) / (1.0f + sycl::native::exp(-gate_buf[base + col]));
            }
        }
#endif
#else
        (void) it;
#endif
    }
};

template <bool SWA_POW2>
void launch_relpos_prefill_tc(sycl::queue& q, const float* q_buf, const float* r_buf, const float* rel_proj_pad,
                              const float* sinks_buf, const float* gate_buf, const sycl::half* k_cache,
                              const sycl::half* v_cache, const int32_t* slot_ids, const int32_t* pos_buf,
                              float* attn_out, int M, const RelPosAttnShape& sh, void* stream) {
    constexpr int kBq = 64;
    constexpr int kBk = 16;
    constexpr int kLd = 136;
    constexpr size_t kSmemBytes = (size_t) (kBq + kBk) * kLd * 2u + 4096u + 4096u;
    constexpr size_t kSmemV4 = (kSmemBytes + 15u) / 16u;
    const size_t m_tiles = (size_t) ((M + kBq - 1) / kBq);
    const int n_head = sh.n_head;
    const int n_head_kv = sh.n_head_kv;
    const int gqa = n_head / n_head_kv;
    const size_t kv_row_stride = (size_t) n_head_kv * 128u;
    const float scale = 1.0f / std::sqrt(128.0f);
    const auto ev = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::vec<uint32_t, 4>, 1> smem(sycl::range<1>(kSmemV4), h);
        sycl::local_accessor<int32_t, 1> s_qpos(sycl::range<1>(kBq), h);
        sycl::local_accessor<int32_t, 1> s_meta(sycl::range<1>(5), h);
        sycl::local_accessor<float, 1> s_state(sycl::range<1>(3u * (size_t) kBq), h);
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(m_tiles, (size_t) n_head * 128u), sycl::range<2>(1, 128u)),
            RelPosPrefillTcKernel<SWA_POW2>{q_buf, r_buf, rel_proj_pad, sinks_buf, gate_buf, k_cache, v_cache, slot_ids,
                                            pos_buf, attn_out, M, n_head, n_head_kv, gqa, sh.d_rel, sh.rel_extent,
                                            sh.rel_extent + 1, sh.is_swa, sh.swa_win, sh.kv_stride, sh.kv_stride - 1,
                                            kv_row_stride, scale, smem, s_qpos, s_meta, s_state});
    });
    if (!stream) core::Runtime::get().wait(ev, "relpos_sink_gqa_attn");
}

namespace syclex = sycl::ext::oneapi::experimental;

inline bool relpos_flash_enabled() noexcept {
    static const bool on = strata::env_auto("RELPOS_FLASH") != 0;
    return on;
}

// Unified matrix-engine FlashAttention for relative-position + learned-sink + sigmoid-gated GQA (E3b).
// Runs across Intel XMX (Path 0: Xe2 8x16x16 with 256 GRFs; Path 1: Alchemist 8x8x16), NVIDIA Tensor Cores
// (Path 2: 16x16x16), and AMD RDNA3/4 WMMA (Path 3: 16x16x16) via attn_parts.hpp.
// Each work-group packs BQ=64 (query, head) rows of one KV head (sharing K/V tiles across GQA heads and queries in
// SLM), keeps Q tiles and FP32 O accumulators in registers, applies exact FP32 online softmax with lazy TAU=6.0
// rescaling and relative-position bias, and keeps total SLM <= 32 KiB (2 WGs/CU on 64 KiB LDS, < 48 KiB on CUDA).
template <int P, int HD, bool DREL_LE16, bool SWA_POW2>
struct RelPosFlashKernel {
    using Ops = typename xe::attn::Path<P>::Ops;
    static constexpr int TM = Ops::TM;
    static constexpr int TN = Ops::TN;
    static constexpr int TK = Ops::TK;
    static constexpr int SG = Ops::SG;
    static constexpr int NSG = 64 / TM;
    static constexpr int BQ = NSG * TM;          // 64 (query, head) rows per work-group
    static constexpr int WG = NSG * SG;          // 128 threads (64 on Alchemist SG=8)
    static constexpr int CH = 32;                // keys per SLM tile
    static constexpr int L = SG / TM;            // lanes per softmax row (2 on P=0,2,3; 1 on P=1)
    static constexpr int CW = CH / L;            // contiguous keys per lane (16 or 32)
    static constexpr int NT = HD / TN;           // output column tiles
    static constexpr int KD = HD / TK;           // Q.K^T reduction tiles
    static constexpr bool DUAL_KV = (HD <= 128); // keep K and V side-by-side in SLM when HD <= 128
    static constexpr int KLD = HD + 8;           // 16-byte aligned SLM row stride (bank-conflict padded)
    static constexpr int SLD = CH + 4;           // 36 floats per S row
    static constexpr int PLD = CH + 8;           // 40 halves per P row (16-byte aligned)
    static constexpr int SREG = TM * SLD;        // >= TM * TN and >= TM * 32 floats (TM * 64 halves for Q staging)
    static constexpr float kTau = 6.0f;          // lazy rescaling threshold: exp(6) ~= 403 fits cleanly in FP16

    static_assert(64 % TM == 0 && SG % TM == 0 && CH % L == 0 && CW % 8 == 0 && HD % 64 == 0);

    const float* q_buf;
    const float* r_buf;
    const float* rel_proj_pad;
    const float* sinks_buf;
    const float* gate_buf;
    const sycl::half* k_cache;
    const sycl::half* v_cache;
    const int32_t* slot_ids;
    const int32_t* pos_buf;
    float* attn_out;
    int M;
    int n_head;
    int n_head_kv;
    int gqa;
    int d_rel;
    int rel_extent;
    int rel_stride;
    int is_swa;
    int swa_win;
    int kv_stride;
    int swa_mask;
    size_t kv_row_stride;
    float scale;
    sycl::local_accessor<sycl::half, 1> kv;
    sycl::local_accessor<float, 1> st;
    sycl::local_accessor<sycl::half, 1> ps;
    sycl::local_accessor<float, 1> rows;
    sycl::local_accessor<int32_t, 1> s_qpos;
    sycl::local_accessor<int32_t, 1> s_meta;

    auto get(syclex::properties_tag) const {
        if constexpr (P == 0)
            return syclex::properties{sycl::ext::intel::experimental::grf_size<256>,
                                      syclex::work_group_size<1, WG>,
                                      syclex::sub_group_size<STRATA_SUB_GROUP(SG)>};
        else
            return syclex::properties{syclex::work_group_size<1, WG>,
                                      syclex::sub_group_size<STRATA_SUB_GROUP(SG)>};
    }

    void operator()(sycl::nd_item<2> it) const {
#if defined(__SYCL_DEVICE_ONLY__)
        if constexpr (!xe::attn::built(P)) {
            (void) it;
            return;
        } else {
        const auto grp = it.get_group();
        const auto sg = it.get_sub_group();
        // LPT causal scheduling: launch longest tail query tiles first so short prefix tiles fill the final wave.
        const int64_t n_tiles = (int64_t) it.get_group_range(0);
        const int64_t tile_r = (n_tiles - 1) - (int64_t) it.get_group(0);
        const int64_t kvh = (int64_t) it.get_group(1);
        const int tid = (int) it.get_local_id(1);
        const int sg_id = (int) sg.get_group_linear_id();
        const int lane = (int) sg.get_local_linear_id();

        const int64_t total_rows = (int64_t) M * (int64_t) gqa;
        const int64_t wg0 = tile_r * BQ;
        const int64_t my0 = wg0 + (int64_t) sg_id * TM;
        const bool active = my0 < total_rows;
        const int mm_rows = (int) sycl::min((int64_t) BQ, total_rows - wg0);
        const int m_first = (int) (wg0 / gqa);
        const int m_last = (int) ((wg0 + mm_rows - 1) / gqa);

        if (tid < BQ) {
            const int64_t row = wg0 + tid;
            const int m = (row < total_rows) ? (int) (row / gqa) : m_first;
            s_qpos[tid] = pos_buf[m];
        }
        if (tid == 0) {
            const int s0 = slot_ids[m_first];
            int unif = 1;
            int pmin = pos_buf[m_first], pmax = pos_buf[m_first];
            for (int m = m_first + 1; m <= m_last; ++m) {
                if (slot_ids[m] != s0) unif = 0;
                const int p = pos_buf[m];
                if (p < pmin) pmin = p;
                if (p > pmax) pmax = p;
            }
            s_meta[0] = s0;
            s_meta[1] = unif;
            s_meta[2] = is_swa ? sycl::max(0, pmin - swa_win + 1) : 0;
            s_meta[3] = pmax + 1;
            s_meta[4] = pmin;
        }
        sycl::group_barrier(grp);

        if (s_meta[1] == 0) {
            // Rare mixed-slot batch fallback inside a 64-row tile: sub-group cooperative FP32 attention per row.
            constexpr int DPL = HD / SG;
            for (int rr = 0; rr < TM; ++rr) {
                const int64_t row = my0 + rr;
                if (row >= total_rows) break;
                const int m = (int) (row / gqa);
                const int head = (int) (kvh * gqa + (row - (int64_t) m * gqa));
                const int my_slot = slot_ids[m];
                const int my_qpos = pos_buf[m];
                const int k_start = is_swa ? sycl::max(0, my_qpos - swa_win + 1) : 0;
                const int k_end = my_qpos + 1;
                const size_t lane_off = (size_t) lane * DPL;
                const float* qp = q_buf + ((size_t) m * (size_t) n_head + (size_t) head) * HD + lane_off;
                float qv[DPL], oa[DPL];
#pragma unroll
                for (int u = 0; u < DPL; ++u) {
                    qv[u] = qp[u] * scale;
                    oa[u] = 0.0f;
                }
                float mx = sinks_buf[(size_t) m * (size_t) n_head + (size_t) head];
                float ls = 1.0f;
                const size_t slot_base = (size_t) my_slot * (size_t) kv_stride;
                const sycl::half* k_slot = k_cache + slot_base * kv_row_stride + (size_t) kvh * HD + lane_off;
                const sycl::half* v_slot = v_cache + slot_base * kv_row_stride + (size_t) kvh * HD + lane_off;
                for (int kk = k_start; kk < k_end; ++kk) {
                    int kidx = kk;
                    if (is_swa) {
                        if constexpr (SWA_POW2) kidx = kk & swa_mask;
                        else kidx = kk % kv_stride;
                    }
                    const sycl::half* kp = k_slot + (size_t) kidx * kv_row_stride;
                    const sycl::half* vp = v_slot + (size_t) kidx * kv_row_stride;
                    float dt = 0.0f;
#pragma unroll
                    for (int u = 0; u < DPL; ++u) dt = sycl::fma(qv[u], (float) kp[u], dt);
                    float sc = sycl::reduce_over_group(sg, dt, sycl::plus<float>());
                    const int dist = sycl::min(sycl::max(0, my_qpos - kk), rel_extent);
                    if (dist < rel_extent) {
                        float rdt = 0.0f;
                        for (int dr = lane; dr < d_rel; dr += SG) {
                            const float rv =
                                r_buf[((size_t) m * (size_t) n_head + (size_t) head) * (size_t) d_rel + (size_t) dr];
                            rdt = sycl::fma(rv, rel_proj_pad[(size_t) dr * (size_t) rel_stride + (size_t) dist], rdt);
                        }
                        sc += sycl::reduce_over_group(sg, rdt, sycl::plus<float>());
                    }
                    const float mn = sycl::fmax(mx, sc);
                    const float corr = sycl::native::exp(mx - mn);
                    const float p = sycl::native::exp(sc - mn);
                    ls = sycl::fma(ls, corr, p);
                    mx = mn;
#pragma unroll
                    for (int u = 0; u < DPL; ++u) oa[u] = sycl::fma(p, (float) vp[u], oa[u] * corr);
                }
                const float inv_l = 1.0f / ls;
                const size_t obase = ((size_t) m * (size_t) n_head + (size_t) head) * HD + lane_off;
#pragma unroll
                for (int u = 0; u < DPL; ++u) {
                    attn_out[obase + (size_t) u] =
                        (oa[u] * inv_l) / (1.0f + sycl::native::exp(-gate_buf[obase + (size_t) u]));
                }
            }
            return;
        }

        const size_t soff = (size_t) sg_id * SREG;
        const size_t poff = (size_t) sg_id * TM * PLD;
        const size_t roff = (size_t) sg_id * 2 * TM;

        for (int e = lane; e < TM; e += SG) {
            const int64_t row = my0 + e;
            if (row < total_rows) {
                const int m = (int) (row / gqa);
                const int head = (int) (kvh * gqa + (row - (int64_t) m * gqa));
                rows[roff + (size_t) e] = sinks_buf[(size_t) m * (size_t) n_head + (size_t) head];
            } else {
                rows[roff + (size_t) e] = -INFINITY;
            }
            rows[roff + (size_t) (TM + e)] = 1.0f;
        }

        // Stage Q into register tiles in 64-col strips via st[soff] (unscaled FP16; scale applied in FP32 after Q.K^T).
        typename Ops::A qa[KD];
        if (active) {
            sycl::half* qh = reinterpret_cast<sycl::half*>(xe::attn::at(st, soff).get());
            for (int c0 = 0; c0 < HD; c0 += 64) {
                for (int e = lane; e < TM * 64; e += SG) {
                    const int rr = e >> 6;
                    const int cc = e & 63;
                    const int64_t row = my0 + rr;
                    float x = 0.0f;
                    if (row < total_rows) {
                        const int m = (int) (row / gqa);
                        const int head = (int) (kvh * gqa + (row - (int64_t) m * gqa));
                        x = q_buf[((size_t) m * (size_t) n_head + (size_t) head) * HD + (size_t) (c0 + cc)];
                        x = sycl::fmin(sycl::fmax(x, -65504.0f), 65504.0f);
                    }
                    qh[e] = sycl::half(x);
                }
                sycl::group_barrier(sg);
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    Ops::load(sg, qa[(c0 / TK) + kk],
                              sycl::address_space_cast<sycl::access::address_space::local_space,
                                                       sycl::access::decorated::no>(qh + (size_t) kk * TK),
                              64);
                }
                sycl::group_barrier(sg);
            }
        }

        // Cache each lane's relative-position vector R[row, 0..d_rel-1] in registers once before the K-loop.
        constexpr int kRReg = DREL_LE16 ? 16 : kMaxDRel;
        float r_vec[kRReg];
        const int r = lane / L;
        const int part = lane % L;
        const int64_t my_row = my0 + r;
        const bool row_live = my_row < total_rows;
        const int my_qpos = s_qpos[sg_id * TM + r];
        {
            const int m = row_live ? (int) (my_row / gqa) : 0;
            const int head = row_live ? (int) (kvh * gqa + (my_row - (int64_t) m * gqa)) : 0;
            const float* rp = r_buf + ((size_t) m * (size_t) n_head + (size_t) head) * (size_t) d_rel;
            for (int dr = 0; dr < d_rel; ++dr) r_vec[dr] = row_live ? rp[dr] : 0.0f;
        }

        typename Ops::C o[NT];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) Ops::zero(sg, o[nt]);

        const int slot0 = s_meta[0];
        const int k_min = s_meta[2];
        const int k_max = s_meta[3];
        const int pmin_tile = s_meta[4];
        const size_t slot_base = (size_t) slot0 * (size_t) kv_stride;
        const sycl::half* k_base = k_cache + slot_base * kv_row_stride + (size_t) kvh * HD;
        const sycl::half* v_base = v_cache + slot_base * kv_row_stride + (size_t) kvh * HD;
        constexpr int kHd8 = HD / 8;
        constexpr size_t kVOff = DUAL_KV ? (size_t) CH * KLD : 0u;
        sycl::half* kv_ptr = xe::attn::at(kv, 0).get();

        for (int k0 = k_min; k0 < k_max; k0 += CH) {
            const int bk_cur = sycl::min(CH, k_max - k0);
            // 1. Gather K (and V when DUAL_KV) into SLM in 16-byte vector loads.
            for (int idx = tid; idx < CH * kHd8; idx += WG) {
                const int j = idx / kHd8;
                const int c8 = idx - j * kHd8;
                auto* k_dst = reinterpret_cast<sycl::vec<sycl::half, 8>*>(kv_ptr + (size_t) j * KLD + (size_t) c8 * 8u);
                if (j < bk_cur) {
                    const int kk = k0 + j;
                    int kidx = kk;
                    if (is_swa) {
                        if constexpr (SWA_POW2) kidx = kk & swa_mask;
                        else kidx = kk % kv_stride;
                    }
                    const size_t g_off = (size_t) kidx * kv_row_stride + (size_t) c8 * 8u;
                    *k_dst = *reinterpret_cast<const sycl::vec<sycl::half, 8>*>(k_base + g_off);
                    if constexpr (DUAL_KV) {
                        auto* v_dst = reinterpret_cast<sycl::vec<sycl::half, 8>*>(
                            kv_ptr + kVOff + (size_t) j * KLD + (size_t) c8 * 8u);
                        *v_dst = *reinterpret_cast<const sycl::vec<sycl::half, 8>*>(v_base + g_off);
                    }
                } else {
                    const sycl::vec<sycl::half, 8> zero8((sycl::half) 0.0f);
                    *k_dst = zero8;
                    if constexpr (DUAL_KV) {
                        *reinterpret_cast<sycl::vec<sycl::half, 8>*>(
                            kv_ptr + kVOff + (size_t) j * KLD + (size_t) c8 * 8u) = zero8;
                    }
                }
            }
            sycl::group_barrier(grp);

            // 2. S = Q[TM, HD] @ K[CH, HD]^T -> st[soff][TM, SLD] (FP32).
            if (active) {
                for (int nt = 0; nt < CH / TN; ++nt) {
                    typename Ops::C c;
                    Ops::zero(sg, c);
#pragma unroll
                    for (int kk = 0; kk < KD; ++kk) {
                        typename Ops::Bc bk;
                        Ops::load(sg, bk, xe::attn::at(kv, (size_t) nt * TN * KLD + (size_t) kk * TK), KLD);
                        Ops::mad(sg, c, qa[kk], bk);
                    }
                    Ops::store(sg, c, xe::attn::at(st, soff + (size_t) nt * TN), SLD);
                }
                sycl::group_barrier(sg);
            }

            if constexpr (!DUAL_KV) {
                sycl::group_barrier(grp);
                for (int idx = tid; idx < CH * kHd8; idx += WG) {
                    const int j = idx / kHd8;
                    const int c8 = idx - j * kHd8;
                    auto* v_dst = reinterpret_cast<sycl::vec<sycl::half, 8>*>(kv_ptr + (size_t) j * KLD + (size_t) c8 * 8u);
                    if (j < bk_cur) {
                        const int kk = k0 + j;
                        int kidx = kk;
                        if (is_swa) {
                            if constexpr (SWA_POW2) kidx = kk & swa_mask;
                            else kidx = kk % kv_stride;
                        }
                        *v_dst = *reinterpret_cast<const sycl::vec<sycl::half, 8>*>(
                            v_base + (size_t) kidx * kv_row_stride + (size_t) c8 * 8u);
                    } else {
                        *v_dst = sycl::vec<sycl::half, 8>((sycl::half) 0.0f);
                    }
                }
                sycl::group_barrier(grp);
            }

            // 3. Exact FP32 online softmax + relative-position bias + lazy O rescaling + P @ V.
            if (active) {
                const bool rel_active = (pmin_tile - (k0 + bk_cur - 1)) < rel_extent;
                float s[CW];
                uint32_t valid_mask = 0u;
                const int col0 = part * CW;
                for (int i = 0; i < CW; i += 4) {
                    const auto v = *reinterpret_cast<const sycl::vec<float, 4>*>(
                        &st[soff + (size_t) r * SLD + (size_t) (col0 + i)]);
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        const int j = col0 + i + u;
                        const int kk = k0 + j;
                        const bool ok =
                            row_live && (j < bk_cur) && (kk <= my_qpos) && (!is_swa || (my_qpos - kk < swa_win));
                        if (ok) {
                            valid_mask |= (1u << (i + u));
                            s[i + u] = v[u] * scale;
                        } else {
                            s[i + u] = -INFINITY;
                        }
                    }
                }
                if (rel_active && valid_mask != 0u) {
                    for (int dr = 0; dr < d_rel; ++dr) {
                        const float rv = r_vec[dr];
                        const float* rprow = rel_proj_pad + (size_t) dr * (size_t) rel_stride;
                        for (int i = 0; i < CW; ++i) {
                            if (valid_mask & (1u << i)) {
                                const int dist = sycl::min(sycl::max(0, my_qpos - (k0 + col0 + i)), rel_extent);
                                s[i] = sycl::fma(rv, rprow[dist], s[i]);
                            }
                        }
                    }
                }
                float mx_ = -INFINITY;
                for (int i = 0; i < CW; ++i) mx_ = sycl::fmax(mx_, s[i]);
                for (int off = 1; off < L; off <<= 1) mx_ = sycl::fmax(mx_, sycl::permute_group_by_xor(sg, mx_, off));

                const float m_old = rows[roff + (size_t) r];
                const bool move = row_live && (mx_ > m_old + kTau);
                const float m_new = move ? mx_ : m_old;
                if (sycl::any_of_group(sg, move)) {
                    const float corr = move ? sycl::native::exp(m_old - m_new) : 1.0f;
                    sycl::group_barrier(sg);
                    if (part == 0) rows[roff + (size_t) (TM + r)] *= corr;
                    float f[TM];
#pragma unroll
                    for (int i = 0; i < TM; ++i) f[i] = sycl::select_from_group(sg, corr, (size_t) i * L);
                    for (int nt = 0; nt < NT; ++nt) {
                        Ops::store(sg, o[nt], xe::attn::at(st, soff), TN);
                        sycl::group_barrier(sg);
                        for (int e = lane; e < TM * TN; e += SG) st[soff + (size_t) e] *= f[e / TN];
                        sycl::group_barrier(sg);
                        Ops::load_acc(sg, o[nt], xe::attn::at(st, soff), TN);
                        sycl::group_barrier(sg);
                    }
                }
                float sum = 0.0f;
                for (int i = 0; i < CW; i += 8) {
                    sycl::vec<sycl::half, 8> pv;
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        const float p = (valid_mask & (1u << (i + u))) ? sycl::native::exp(s[i + u] - m_new) : 0.0f;
                        sum += p;
                        pv[u] = sycl::half(p);
                    }
                    *reinterpret_cast<sycl::vec<sycl::half, 8>*>(&ps[poff + (size_t) r * PLD + (size_t) (col0 + i)]) = pv;
                }
                for (int off = 1; off < L; off <<= 1) sum += sycl::permute_group_by_xor(sg, sum, off);
                if (part == 0 && row_live) {
                    rows[roff + (size_t) r] = m_new;
                    rows[roff + (size_t) (TM + r)] += sum;
                }
                sycl::group_barrier(sg);

                // 4. O += P[TM, CH] @ V[CH, HD] (FP32 accumulation).
                if constexpr (P == 0 || P == 1) {
                    for (int kc = 0; kc < CH / TK; ++kc) {
                        typename Ops::A pa;
                        Ops::load(sg, pa, xe::attn::at(ps, poff + (size_t) kc * TK), PLD);
#pragma unroll
                        for (int nt = 0; nt < NT; ++nt) {
                            typename Ops::Br bv;
                            Ops::load(sg, bv, xe::attn::at(kv, kVOff + (size_t) kc * TK * KLD + (size_t) nt * TN), KLD);
                            Ops::mad(sg, o[nt], pa, bv);
                        }
                    }
                } else {
                    for (int nt = 0; nt < NT; ++nt) {
                        for (int kc = 0; kc < CH / TK; ++kc) {
                            typename Ops::A pa;
                            typename Ops::Br bv;
                            Ops::load(sg, pa, xe::attn::at(ps, poff + (size_t) kc * TK), PLD);
                            Ops::load(sg, bv, xe::attn::at(kv, kVOff + (size_t) kc * TK * KLD + (size_t) nt * TN), KLD);
                            Ops::mad(sg, o[nt], pa, bv);
                        }
                    }
                }
            }
            sycl::group_barrier(grp);
        }

        if (!active) return;
        for (int nt = 0; nt < NT; ++nt) {
            Ops::store(sg, o[nt], xe::attn::at(st, soff), TN);
            sycl::group_barrier(sg);
            for (int e = lane; e < TM * TN; e += SG) {
                const int rr = e / TN;
                const int cc = e % TN;
                const int64_t row = my0 + rr;
                if (row < total_rows) {
                    const int m = (int) (row / gqa);
                    const int head = (int) (kvh * gqa + (row - (int64_t) m * gqa));
                    const float inv_l = 1.0f / rows[roff + (size_t) (TM + rr)];
                    const size_t oidx = ((size_t) m * (size_t) n_head + (size_t) head) * HD + (size_t) (nt * TN + cc);
                    attn_out[oidx] = (st[soff + (size_t) e] * inv_l) / (1.0f + sycl::native::exp(-gate_buf[oidx]));
                }
            }
            sycl::group_barrier(sg);
        }
        }
#else
        (void) it;
#endif
    }
};

template <int P, int HD, bool DREL_LE16, bool SWA_POW2>
void launch_relpos_flash(sycl::queue& q, const float* q_buf, const float* r_buf, const float* rel_proj_pad,
                         const float* sinks_buf, const float* gate_buf, const sycl::half* k_cache,
                         const sycl::half* v_cache, const int32_t* slot_ids, const int32_t* pos_buf, float* attn_out,
                         int M, const RelPosAttnShape& sh, void* stream) {
    using K = RelPosFlashKernel<P, HD, DREL_LE16, SWA_POW2>;
    const int n_head = sh.n_head;
    const int n_head_kv = sh.n_head_kv;
    const int gqa = n_head / n_head_kv;
    const size_t total_rows = (size_t) M * (size_t) gqa;
    const size_t r_tiles = (total_rows + (size_t) K::BQ - 1u) / (size_t) K::BQ;
    const size_t kv_row_stride = (size_t) n_head_kv * HD;
    const float scale = 1.0f / std::sqrt((float) HD);
    const size_t kv_elems = (K::DUAL_KV ? 2u : 1u) * (size_t) K::CH * (size_t) K::KLD;

    const auto ev = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::half, 1> kv(sycl::range<1>(kv_elems), h);
        sycl::local_accessor<float, 1> st(sycl::range<1>((size_t) K::NSG * (size_t) K::SREG), h);
        sycl::local_accessor<sycl::half, 1> ps(sycl::range<1>((size_t) K::NSG * (size_t) K::TM * (size_t) K::PLD), h);
        sycl::local_accessor<float, 1> rows(sycl::range<1>((size_t) K::NSG * 2u * (size_t) K::TM), h);
        sycl::local_accessor<int32_t, 1> s_qpos(sycl::range<1>((size_t) K::BQ), h);
        sycl::local_accessor<int32_t, 1> s_meta(sycl::range<1>(5), h);
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(r_tiles, (size_t) n_head_kv * (size_t) K::WG),
                              sycl::range<2>(1, (size_t) K::WG)),
            K{q_buf, r_buf, rel_proj_pad, sinks_buf, gate_buf, k_cache, v_cache, slot_ids, pos_buf, attn_out, M,
              n_head, n_head_kv, gqa, sh.d_rel, sh.rel_extent, sh.rel_extent + 1, sh.is_swa, sh.swa_win, sh.kv_stride,
              sh.kv_stride - 1, kv_row_stride, scale, kv, st, ps, rows, s_qpos, s_meta});
    });
    if (!stream) core::Runtime::get().wait(ev, "relpos_sink_gqa_attn");
}

template <int P, int HD>
void dispatch_relpos_flash_path(sycl::queue& q, const float* q_buf, const float* r_buf, const float* rel_proj_pad,
                                const float* sinks_buf, const float* gate_buf, const sycl::half* k_cache,
                                const sycl::half* v_cache, const int32_t* slot_ids, const int32_t* pos_buf,
                                float* attn_out, int M, const RelPosAttnShape& sh, bool le16, bool pow2, void* stream) {
    if (le16 && pow2) {
        launch_relpos_flash<P, HD, true, true>(q, q_buf, r_buf, rel_proj_pad, sinks_buf, gate_buf, k_cache, v_cache,
                                               slot_ids, pos_buf, attn_out, M, sh, stream);
    } else if (le16) {
        launch_relpos_flash<P, HD, true, false>(q, q_buf, r_buf, rel_proj_pad, sinks_buf, gate_buf, k_cache, v_cache,
                                                slot_ids, pos_buf, attn_out, M, sh, stream);
    } else if (pow2) {
        launch_relpos_flash<P, HD, false, true>(q, q_buf, r_buf, rel_proj_pad, sinks_buf, gate_buf, k_cache, v_cache,
                                                slot_ids, pos_buf, attn_out, M, sh, stream);
    } else {
        launch_relpos_flash<P, HD, false, false>(q, q_buf, r_buf, rel_proj_pad, sinks_buf, gate_buf, k_cache, v_cache,
                                                 slot_ids, pos_buf, attn_out, M, sh, stream);
    }
}

template <int HD>
void dispatch_relpos_attn(sycl::queue& q, const float* q_buf, const float* r_buf, const float* rel_proj_pad,
                          const float* sinks_buf, const float* gate_buf, const sycl::half* k_cache,
                          const sycl::half* v_cache, const int32_t* slot_ids, const int32_t* pos_buf, float* attn_out,
                          int M, const RelPosAttnShape& sh, void* stream, const int32_t* sel_ids,
                          const int32_t* sel_steps, const uint8_t* sel_use, int sel_cap) {
    const bool le16 = sh.d_rel <= 16;
    const bool pow2 = !sh.is_swa || (sh.kv_stride > 0 && (sh.kv_stride & (sh.kv_stride - 1)) == 0);
    const bool fp32_ref = prefill::prefill_fp32_ref_enabled();
    const int gqa = sh.n_head / sh.n_head_kv;
    if constexpr (HD == 128) {
        if (!fp32_ref && sel_ids == nullptr && le16 && M >= 64) {
            const auto& dev = q.get_device();
            if (has_form(dev, MatrixForm::mma_s8) || has_form(dev, MatrixForm::wmma)) {
                if (pow2) {
                    launch_relpos_prefill_tc<true>(q, q_buf, r_buf, rel_proj_pad, sinks_buf, gate_buf, k_cache, v_cache,
                                                   slot_ids, pos_buf, attn_out, M, sh, stream);
                } else {
                    launch_relpos_prefill_tc<false>(q, q_buf, r_buf, rel_proj_pad, sinks_buf, gate_buf, k_cache, v_cache,
                                                    slot_ids, pos_buf, attn_out, M, sh, stream);
                }
                return;
            }
        }
    }
    // E3b: Matrix-engine FlashAttention for Intel XMX (Path 0/1, where RelPosPrefillTcKernel does not apply).
    // Measured on Arc Pro B70 (Inkling-2-Mini): RelPosGqaFast is faster for M <= 256 (229.9 vs 242.0 ms), while
    // RelPosFlashKernel wins from M >= 512 onward (T=1017: 767.5 -> 738.3 ms, T=3562: 2757.9 -> 2578.1 ms, +6.5%)
    // with exact FP32_REF top-1 parity.
    if (!fp32_ref && relpos_flash_enabled() && sel_ids == nullptr && M >= 512 && (int64_t) M * (int64_t) gqa >= 32) {
        const int p = xe::attn::path(q.get_device());
        if (p == 0) {
            dispatch_relpos_flash_path<0, HD>(q, q_buf, r_buf, rel_proj_pad, sinks_buf, gate_buf, k_cache, v_cache,
                                              slot_ids, pos_buf, attn_out, M, sh, le16, pow2, stream);
            return;
        }
        if (p == 1) {
            dispatch_relpos_flash_path<1, HD>(q, q_buf, r_buf, rel_proj_pad, sinks_buf, gate_buf, k_cache, v_cache,
                                              slot_ids, pos_buf, attn_out, M, sh, le16, pow2, stream);
            return;
        }
    }
    if (sel_ids == nullptr && le16 && (ab_relpos_sweep_enabled() || M <= 8 || M >= 32) && gqa >= 1 && gqa <= 4) {
        if (gqa == 1) {
            dispatch_relpos_gqa_fast<HD, 1>(q, q_buf, r_buf, rel_proj_pad, sinks_buf, gate_buf, k_cache, v_cache,
                                            slot_ids, pos_buf, attn_out, M, sh, pow2, stream);
            return;
        }
        if (gqa == 2) {
            dispatch_relpos_gqa_fast<HD, 2>(q, q_buf, r_buf, rel_proj_pad, sinks_buf, gate_buf, k_cache, v_cache,
                                            slot_ids, pos_buf, attn_out, M, sh, pow2, stream);
            return;
        }
        if (gqa == 3) {
            dispatch_relpos_gqa_fast<HD, 3>(q, q_buf, r_buf, rel_proj_pad, sinks_buf, gate_buf, k_cache, v_cache,
                                            slot_ids, pos_buf, attn_out, M, sh, pow2, stream);
            return;
        }
        dispatch_relpos_gqa_fast<HD, 4>(q, q_buf, r_buf, rel_proj_pad, sinks_buf, gate_buf, k_cache, v_cache,
                                        slot_ids, pos_buf, attn_out, M, sh, pow2, stream);
        return;
    }
    if (le16 && pow2) {
        launch_relpos_attn<HD, true, true>(q, q_buf, r_buf, rel_proj_pad, sinks_buf, gate_buf, k_cache, v_cache,
                                           slot_ids, pos_buf, attn_out, M, sh, stream, sel_ids, sel_steps, sel_use,
                                           sel_cap);
    } else if (le16) {
        launch_relpos_attn<HD, true, false>(q, q_buf, r_buf, rel_proj_pad, sinks_buf, gate_buf, k_cache, v_cache,
                                            slot_ids, pos_buf, attn_out, M, sh, stream, sel_ids, sel_steps, sel_use,
                                            sel_cap);
    } else if (pow2) {
        launch_relpos_attn<HD, false, true>(q, q_buf, r_buf, rel_proj_pad, sinks_buf, gate_buf, k_cache, v_cache,
                                            slot_ids, pos_buf, attn_out, M, sh, stream, sel_ids, sel_steps, sel_use,
                                            sel_cap);
    } else {
        launch_relpos_attn<HD, false, false>(q, q_buf, r_buf, rel_proj_pad, sinks_buf, gate_buf, k_cache, v_cache,
                                             slot_ids, pos_buf, attn_out, M, sh, stream, sel_ids, sel_steps, sel_use,
                                             sel_cap);
    }
}

template <int HD, bool DREL_LE16>
void launch_relpos_attn_partial(sycl::queue& q, const float* q_buf, const float* r_buf, const float* rel_proj_pad,
                                const float* sinks_buf, const sycl::half* k_cache, const sycl::half* v_cache,
                                const int32_t* slot_ids, const int32_t* pos_buf, float* run_m, float* run_l,
                                float* run_o, int M, const RelPosAttnShape& sh, int range_start, int range_end,
                                bool include_sink, bool accumulate, void* stream) {
    constexpr int DPL = HD / 16;
    constexpr size_t kShO = (size_t) 8 * HD;
    constexpr size_t kShR = DREL_LE16 ? 16 : kMaxDRel;
    const int n_head = sh.n_head;
    const int n_head_kv = sh.n_head_kv;
    const int gqa = n_head / n_head_kv;
    const int d_rel = sh.d_rel;
    const int rel_extent = sh.rel_extent;
    const int rel_stride = rel_extent + 1;
    const int kv_stride = sh.kv_stride;
    const size_t kv_row_stride = (size_t) n_head_kv * HD;
    const float scale = 1.0f / std::sqrt((float) HD);

    const auto ev = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh_m(8, h);
        sycl::local_accessor<float, 1> sh_l(8, h);
        sycl::local_accessor<float, 1> sh_o(kShO, h);
        sycl::local_accessor<float, 1> sh_r(kShR, h);
        const sycl::nd_range<2> nr(sycl::range<2>((size_t) M, (size_t) n_head * 128), sycl::range<2>(1, 128));
        h.parallel_for(nr, [=](sycl::nd_item<2> it) [[sycl::reqd_work_group_size(1, 128)]] RELPOS_REQD_SG {
            const int m = (int) it.get_group(0), head = (int) it.get_group(1);
            const int tid = (int) it.get_local_id(1);
            const int sg_idx = tid >> 4, lane = tid & 15;
            const sycl::sub_group sg = it.get_sub_group();
            const int kh = head / gqa;
            const int slot = slot_ids[m], qpos = pos_buf[m];
            const size_t lane_off = (size_t) lane * DPL;

            float r_lane = 0.0f;
            if constexpr (DREL_LE16) {
                if (lane < d_rel) r_lane = r_buf[((size_t) m * n_head + head) * d_rel + lane];
            } else {
                if (tid < d_rel) sh_r[tid] = r_buf[((size_t) m * n_head + head) * d_rel + tid];
                sycl::group_barrier(it.get_group());
            }

            float qv[DPL], o_acc[DPL];
            const float* qp = q_buf + ((size_t) m * n_head + head) * HD + lane_off;
#pragma unroll
            for (int u = 0; u < DPL; ++u) {
                qv[u] = qp[u] * scale;
                o_acc[u] = 0.0f;
            }

            const int k_start = sycl::max(0, range_start);
            const int k_end = sycl::min(range_end, qpos + 1);
            const bool fold_sink = include_sink && (sg_idx == 0) && sinks_buf != nullptr;
            float m_max = fold_sink ? sinks_buf[(size_t) m * n_head + head] : -1e30f;
            float l_sum = fold_sink ? 1.0f : 0.0f;
            const size_t slot_base = (size_t) slot * (size_t) kv_stride;
            const size_t kh_off = (size_t) kh * HD + lane_off;
            const sycl::half* k_slot = k_cache + slot_base * kv_row_stride + kh_off;
            const sycl::half* v_slot = v_cache + slot_base * kv_row_stride + kh_off;
            const float* rel_row = rel_proj_pad + ((lane < d_rel) ? (size_t) lane * rel_stride : 0);

            if (k_cache != nullptr && v_cache != nullptr && k_start < k_end) {
                for (int k0 = k_start; k0 < k_end; k0 += 8) {
                    const int k = sycl::min(k0 + sg_idx, k_end - 1);
                    const bool live = k0 + sg_idx < k_end;
                    const int kidx = k - range_start;
                    const size_t kv_off = (size_t) kidx * kv_row_stride;
                    const sycl::half* kp = k_slot + kv_off;
                    float dt = 0.0f;
#pragma unroll
                    for (int u = 0; u < DPL; u += 4) {
                        const auto kv4 = *reinterpret_cast<const sycl::vec<sycl::half, 4>*>(kp + u);
                        dt = sycl::fma(qv[u + 0], (float) kv4[0], dt);
                        dt = sycl::fma(qv[u + 1], (float) kv4[1], dt);
                        dt = sycl::fma(qv[u + 2], (float) kv4[2], dt);
                        dt = sycl::fma(qv[u + 3], (float) kv4[3], dt);
                    }
                    float sc = lane16_sum(sg, dt);

                    const int dist = sycl::min(sycl::max(0, qpos - k), rel_extent);
                    if constexpr (DREL_LE16) {
                        sc += lane16_sum(sg, r_lane * rel_row[dist]);
                    } else {
                        float rel_dt = 0.0f;
                        for (int dr = lane; dr < d_rel; dr += 16)
                            rel_dt = sycl::fma(sh_r[dr], rel_proj_pad[(size_t) dr * rel_stride + dist], rel_dt);
                        sc += lane16_sum(sg, rel_dt);
                    }

                    if (live) {
                        const float mn = sycl::fmax(m_max, sc);
                        const float corr = l_sum > 0.0f ? sycl::native::exp(m_max - mn) : 0.0f;
                        const float p = sycl::native::exp(sc - mn);
                        l_sum = sycl::fma(l_sum, corr, p);
                        m_max = mn;
                        const sycl::half* vp = v_slot + kv_off;
#pragma unroll
                        for (int u = 0; u < DPL; u += 4) {
                            const auto vv4 = *reinterpret_cast<const sycl::vec<sycl::half, 4>*>(vp + u);
                            o_acc[u + 0] = sycl::fma(p, (float) vv4[0], o_acc[u + 0] * corr);
                            o_acc[u + 1] = sycl::fma(p, (float) vv4[1], o_acc[u + 1] * corr);
                            o_acc[u + 2] = sycl::fma(p, (float) vv4[2], o_acc[u + 2] * corr);
                            o_acc[u + 3] = sycl::fma(p, (float) vv4[3], o_acc[u + 3] * corr);
                        }
                    }
                }
            }

            if (lane == 0) {
                sh_m[sg_idx] = m_max;
                sh_l[sg_idx] = l_sum;
            }
#pragma unroll
            for (int u = 0; u < DPL; ++u) sh_o[(size_t) sg_idx * HD + lane_off + u] = o_acc[u];
            sycl::group_barrier(it.get_group());

            if (sg_idx == 0) {
                float gm = -1e30f;
                for (int s = 0; s < 8; ++s)
                    if (sh_l[s] > 0.0f) gm = sycl::fmax(gm, sh_m[s]);
                float gl = 0.0f, go[DPL] = {};
                for (int s = 0; s < 8; ++s) {
                    if (sh_l[s] <= 0.0f) continue;
                    const float w = sycl::native::exp(sh_m[s] - gm);
                    gl = sycl::fma(sh_l[s], w, gl);
#pragma unroll
                    for (int u = 0; u < DPL; ++u) go[u] = sycl::fma(sh_o[(size_t) s * HD + lane_off + u], w, go[u]);
                }
                const size_t ridx = (size_t) m * (size_t) n_head + (size_t) head;
                float* ro = run_o + ridx * HD + lane_off;
                if (!accumulate) {
                    if (lane == 0) {
                        run_m[ridx] = gm;
                        run_l[ridx] = gl;
                    }
#pragma unroll
                    for (int u = 0; u < DPL; ++u) ro[u] = go[u];
                } else if (gl > 0.0f) {
                    const float om = run_m[ridx];
                    const float ol = run_l[ridx];
                    const float mn = ol > 0.0f ? sycl::fmax(om, gm) : gm;
                    const float wo = ol > 0.0f ? sycl::native::exp(om - mn) : 0.0f;
                    const float wn = sycl::native::exp(gm - mn);
#pragma unroll
                    for (int u = 0; u < DPL; ++u) ro[u] = sycl::fma(go[u], wn, ro[u] * wo);
                    if (lane == 0) {
                        run_m[ridx] = mn;
                        run_l[ridx] = sycl::fma(ol, wo, gl * wn);
                    }
                }
            }
        });
    });
    if (!stream) core::Runtime::get().wait(ev, "relpos_sink_gqa_attn_partial");
}

template <int HD>
void dispatch_relpos_attn_partial(sycl::queue& q, const float* q_buf, const float* r_buf, const float* rel_proj_pad,
                                  const float* sinks_buf, const sycl::half* k_cache, const sycl::half* v_cache,
                                  const int32_t* slot_ids, const int32_t* pos_buf, float* run_m, float* run_l,
                                  float* run_o, int M, const RelPosAttnShape& sh, int range_start, int range_end,
                                  bool include_sink, bool accumulate, void* stream) {
    if (sh.d_rel <= 16) {
        launch_relpos_attn_partial<HD, true>(q, q_buf, r_buf, rel_proj_pad, sinks_buf, k_cache, v_cache, slot_ids,
                                             pos_buf, run_m, run_l, run_o, M, sh, range_start, range_end, include_sink,
                                             accumulate, stream);
    } else {
        launch_relpos_attn_partial<HD, false>(q, q_buf, r_buf, rel_proj_pad, sinks_buf, k_cache, v_cache, slot_ids,
                                              pos_buf, run_m, run_l, run_o, M, sh, range_start, range_end, include_sink,
                                              accumulate, stream);
    }
}

}  // namespace

void relpos_sink_gqa_attn(const float* q_buf, const float* r_buf, const float* rel_proj_pad, const float* sinks_buf,
                          const float* gate_buf, const uint16_t* k_cache, const uint16_t* v_cache,
                          const int32_t* slot_ids, const int32_t* pos_buf, float* attn_out, int M,
                          const RelPosAttnShape& shape, void* stream, const int32_t* sel_ids,
                          const int32_t* sel_steps, const uint8_t* sel_use, int sel_cap) {
    if (M <= 0) return;
    if (shape.n_head <= 0 || shape.n_head_kv <= 0 || shape.n_head % shape.n_head_kv != 0)
        throw core::DeviceError("relpos_sink_gqa_attn: n_head must be a positive multiple of n_head_kv");
    if (shape.d_rel <= 0 || shape.d_rel > kMaxDRel || shape.rel_extent < 0 || shape.kv_stride <= 0)
        throw core::DeviceError("relpos_sink_gqa_attn: invalid d_rel, rel_extent, or kv_stride");
    if (shape.is_swa && shape.swa_win <= 0)
        throw core::DeviceError("relpos_sink_gqa_attn: is_swa requires swa_win > 0");
    auto& q = core::Runtime::get().stream(stream);
    const auto* kc = reinterpret_cast<const sycl::half*>(k_cache);
    const auto* vc = reinterpret_cast<const sycl::half*>(v_cache);
    if (shape.head_dim == 64) {
        dispatch_relpos_attn<64>(q, q_buf, r_buf, rel_proj_pad, sinks_buf, gate_buf, kc, vc, slot_ids, pos_buf,
                                 attn_out, M, shape, stream, sel_ids, sel_steps, sel_use, sel_cap);
    } else if (shape.head_dim == 128) {
        dispatch_relpos_attn<128>(q, q_buf, r_buf, rel_proj_pad, sinks_buf, gate_buf, kc, vc, slot_ids, pos_buf,
                                  attn_out, M, shape, stream, sel_ids, sel_steps, sel_use, sel_cap);
    } else if (shape.head_dim == 256) {
        dispatch_relpos_attn<256>(q, q_buf, r_buf, rel_proj_pad, sinks_buf, gate_buf, kc, vc, slot_ids, pos_buf,
                                  attn_out, M, shape, stream, sel_ids, sel_steps, sel_use, sel_cap);
    } else {
        throw core::DeviceError("relpos_sink_gqa_attn: unsupported head_dim " + std::to_string(shape.head_dim));
    }
}

void relpos_sink_gqa_attn_partial(const float* q_buf, const float* r_buf, const float* rel_proj_pad,
                                  const float* sinks_buf, const uint16_t* k_cache, const uint16_t* v_cache,
                                  const int32_t* slot_ids, const int32_t* pos_buf, float* run_m, float* run_l,
                                  float* run_o, int M, const RelPosAttnShape& shape, int range_start, int range_end,
                                  bool include_sink, bool accumulate, void* stream) {
    if (M <= 0) return;
    if (shape.n_head <= 0 || shape.n_head_kv <= 0 || shape.n_head % shape.n_head_kv != 0)
        throw core::DeviceError("relpos_sink_gqa_attn_partial: n_head must be a positive multiple of n_head_kv");
    if (shape.d_rel <= 0 || shape.d_rel > kMaxDRel || shape.rel_extent < 0 || shape.kv_stride < 0)
        throw core::DeviceError("relpos_sink_gqa_attn_partial: invalid d_rel, rel_extent, or kv_stride");
    auto& q = core::Runtime::get().stream(stream);
    const auto* kc = reinterpret_cast<const sycl::half*>(k_cache);
    const auto* vc = reinterpret_cast<const sycl::half*>(v_cache);
    if (shape.head_dim == 64) {
        dispatch_relpos_attn_partial<64>(q, q_buf, r_buf, rel_proj_pad, sinks_buf, kc, vc, slot_ids, pos_buf, run_m,
                                         run_l, run_o, M, shape, range_start, range_end, include_sink, accumulate,
                                         stream);
    } else if (shape.head_dim == 128) {
        dispatch_relpos_attn_partial<128>(q, q_buf, r_buf, rel_proj_pad, sinks_buf, kc, vc, slot_ids, pos_buf, run_m,
                                          run_l, run_o, M, shape, range_start, range_end, include_sink, accumulate,
                                          stream);
    } else if (shape.head_dim == 256) {
        dispatch_relpos_attn_partial<256>(q, q_buf, r_buf, rel_proj_pad, sinks_buf, kc, vc, slot_ids, pos_buf, run_m,
                                          run_l, run_o, M, shape, range_start, range_end, include_sink, accumulate,
                                          stream);
    } else {
        throw core::DeviceError("relpos_sink_gqa_attn_partial: unsupported head_dim " + std::to_string(shape.head_dim));
    }
}

void relpos_sink_gqa_attn_finalize(const float* run_l, const float* run_o, const float* gate_buf, float* attn_out,
                                   int M, int n_head, int head_dim, void* stream) {
    if (M <= 0 || n_head <= 0 || head_dim <= 0) return;
    auto& q = core::Runtime::get().stream(stream);
    const size_t total = (size_t) M * (size_t) n_head * (size_t) head_dim;
    const auto ev = q.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx) {
        const size_t i = idx[0];
        const size_t ridx = i / (size_t) head_dim;
        const float rl = run_l[ridx];
        float v = rl > 0.0f ? (run_o[i] / rl) : 0.0f;
        if (gate_buf != nullptr) v /= (1.0f + sycl::native::exp(-gate_buf[i]));
        attn_out[i] = v;
    });
    if (!stream) core::Runtime::get().wait(ev, "relpos_sink_gqa_attn_finalize");
}

}  // namespace strata::kernels

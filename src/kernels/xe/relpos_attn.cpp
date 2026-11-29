// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/kernels/xe/relpos_attn.cpp - shared parameterized relative-position + sink + sigmoid-gated GQA attention
// (Stage 3 B9).  Runs 8 logical 16-lane sub-groups (128 threads/WG) on both 16-wide (Intel) and 32-wide (NVIDIA/AMD)
// sub-groups without crossing 16-lane halves.
#include "strata/kernels/relpos_attn.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/core/runtime.hpp"
#define STRATA_DEVICE_ARCH_TAG_TU xe_relpos_attn
#include "strata/kernels/device_arch_tag.hpp"

#include <cmath>
#include <string>

#if defined(__SYCL_DEVICE_ONLY__) && (defined(__NVPTX__) || defined(__AMDGCN__))
#define RELPOS_REQD_SG [[sycl::reqd_sub_group_size(32)]]
#else
#define RELPOS_REQD_SG [[sycl::reqd_sub_group_size(16)]]
#endif

namespace strata::kernels {
namespace {

constexpr int kMaxDRel = 32;

inline float lane16_sum(const sycl::sub_group& sg, float v) {
    v += sycl::permute_group_by_xor(sg, v, 8);
    v += sycl::permute_group_by_xor(sg, v, 4);
    v += sycl::permute_group_by_xor(sg, v, 2);
    v += sycl::permute_group_by_xor(sg, v, 1);
    return v;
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
    const int swa_mask = swa_win - 1;
    const int kv_stride = sh.kv_stride;
    const size_t kv_row_stride = (size_t) n_head_kv * HD;
    const float scale = 1.0f / std::sqrt((float) HD);

    const auto ev = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh_m(8, h);
        sycl::local_accessor<float, 1> sh_l(8, h);
        sycl::local_accessor<float, 1> sh_o(kShO, h);
        sycl::local_accessor<float, 1> sh_r(kShR, h);
        const sycl::nd_range<2> nr(sycl::range<2>((size_t) M, (size_t) n_head * 128), sycl::range<2>(1, 128));
        h.parallel_for(nr, [=](sycl::nd_item<2> it) RELPOS_REQD_SG {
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
                    else kidx = k % swa_win;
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
                    const float corr = sycl::exp(m_max - mn);
                    const float p = sycl::exp(sc - mn);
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
                    const float w = sycl::exp(sh_m[s] - gm);
                    gl = sycl::fma(sh_l[s], w, gl);
#pragma unroll
                    for (int u = 0; u < DPL; ++u) go[u] = sycl::fma(sh_o[(size_t) s * HD + lane_off + u], w, go[u]);
                }
                const float il = 1.0f / gl;
                const float* gp = gate_buf + ((size_t) m * n_head + head) * HD + lane_off;
                float* op = attn_out + ((size_t) m * n_head + head) * HD + lane_off;
#pragma unroll
                for (int u = 0; u < DPL; ++u) op[u] = (go[u] * il) / (1.0f + sycl::exp(-gp[u]));
            }
        });
    });
    if (!stream) core::Runtime::get().wait(ev, "relpos_sink_gqa_attn");
}

template <int HD>
void dispatch_relpos_attn(sycl::queue& q, const float* q_buf, const float* r_buf, const float* rel_proj_pad,
                          const float* sinks_buf, const float* gate_buf, const sycl::half* k_cache,
                          const sycl::half* v_cache, const int32_t* slot_ids, const int32_t* pos_buf, float* attn_out,
                          int M, const RelPosAttnShape& sh, void* stream, const int32_t* sel_ids,
                          const int32_t* sel_steps, const uint8_t* sel_use, int sel_cap) {
    const bool le16 = sh.d_rel <= 16;
    const bool pow2 = !sh.is_swa || (sh.swa_win > 0 && (sh.swa_win & (sh.swa_win - 1)) == 0);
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
        h.parallel_for(nr, [=](sycl::nd_item<2> it) RELPOS_REQD_SG {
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
                        const float corr = l_sum > 0.0f ? sycl::exp(m_max - mn) : 0.0f;
                        const float p = sycl::exp(sc - mn);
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
                    const float w = sycl::exp(sh_m[s] - gm);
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
                    const float wo = ol > 0.0f ? sycl::exp(om - mn) : 0.0f;
                    const float wn = sycl::exp(gm - mn);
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
        if (gate_buf != nullptr) v /= (1.0f + sycl::exp(-gate_buf[i]));
        attn_out[i] = v;
    });
    if (!stream) core::Runtime::get().wait(ev, "relpos_sink_gqa_attn_finalize");
}

}  // namespace strata::kernels

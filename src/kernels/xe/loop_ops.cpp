// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/kernels/xe/loop_ops.cpp - shared parameterized device-side kernels (Stage 3c: B1, B3, B4, B6, B7, B12, B14).
// Uses explicit sycl::fma and 16-lane butterfly/SLM reductions (works cleanly on both 16- and 32-wide sub-groups)
// because strata_kernels builds with -fno-fast-math -ffp-contract=off.
#include "strata/kernels/loop_ops.hpp"
#include "strata/core/runtime.hpp"
#include "strata/kernels/expert_act.hpp"
#define STRATA_DEVICE_ARCH_TAG_TU xe_loop_ops
#include "strata/kernels/device_arch_tag.hpp"

#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdint>
#include <string>

#if defined(__SYCL_DEVICE_ONLY__) && (defined(__NVPTX__) || defined(__AMDGCN__))
#define LOOP_OPS_REQD_SG [[sycl::reqd_sub_group_size(32)]]
#else
#define LOOP_OPS_REQD_SG [[sycl::reqd_sub_group_size(16)]]
#endif

namespace strata::kernels {
namespace {

constexpr int kMaxAttnResSources = 16;
constexpr int kMaxAttnResQueries = 8;
constexpr int kMaxCtrlRank = 256;
constexpr int kMaxRouterExperts = 512;
constexpr int kMaxRouterTopK = 16;

sycl::queue& queue_for(void* stream) { return core::Runtime::get().stream(stream); }

void finish(void* stream, const sycl::event& e, const char* what) {
    if (!stream) core::Runtime::get().wait(e, what);
}

inline float lane16_sum(const sycl::sub_group& sg, float v) {
    v += sycl::permute_group_by_xor(sg, v, 8);
    v += sycl::permute_group_by_xor(sg, v, 4);
    v += sycl::permute_group_by_xor(sg, v, 2);
    v += sycl::permute_group_by_xor(sg, v, 1);
    return v;
}

template <int kWg, int kDim, class Sh>
inline float wg_sum16(const sycl::nd_item<kDim>& it, float v, Sh& sh) {
    static_assert(kWg == 128 || kWg == 256);
    constexpr int n_sg = kWg / 16;
    const auto sg = it.get_sub_group();
    const int tid = (int) it.get_local_linear_id();
    const int w = tid >> 4;
    const int l = tid & 15;
    v = lane16_sum(sg, v);
    sycl::group_barrier(it.get_group());
    if (l == 0) sh[w] = v;
    sycl::group_barrier(it.get_group());
    float r = (l < n_sg) ? (float) sh[l] : 0.0f;
    return lane16_sum(sg, r);
}

}  // namespace

void embed_norm_rows(const float* raw_emb, const float* norm_w, const uint8_t* is_img, const float* img_emb, float* out,
                     int M, int D, float eps, void* stream) {
    if (M <= 0 || D <= 0) return;
    constexpr int kWg = 256;
    auto& q = queue_for(stream);
    const auto ev = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh(16, h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) M * kWg), sycl::range<1>(kWg)),
                       [=](sycl::nd_item<1> it) LOOP_OPS_REQD_SG {
                           const int m = (int) it.get_group(0);
                           const int tid = (int) it.get_local_id(0);
                           float* dst = out + (size_t) m * (size_t) D;
                           if (is_img != nullptr && is_img[m] != 0) {
                               const float* src = img_emb + (size_t) m * (size_t) D;
                               for (int d = tid; d < D; d += kWg) dst[d] = src[d];
                               return;
                           }
                           const float* src = raw_emb + (size_t) m * (size_t) D;
                           float ss = 0.0f;
                           for (int d = tid; d < D; d += kWg) ss = sycl::fma(src[d], src[d], ss);
                           const float tot = wg_sum16<kWg>(it, ss, sh);
                           const float inv = sycl::rsqrt(tot / (float) D + eps);
                           for (int d = tid; d < D; d += kWg) dst[d] = src[d] * inv * norm_w[d];
                       });
    });
    finish(stream, ev, "embed_norm_rows");
}

void attn_res_mix(const float* blocks_buf, const float* cur_buf, const float* queries, float* out_buf, int n_blocks,
                  int block_stride, int M, int D, int n_queries, float eps, void* stream) {
    if (M <= 0 || D <= 0 || n_queries <= 0) return;
    const int S = n_blocks + 1;
    if (n_blocks < 0 || S > kMaxAttnResSources || n_queries > kMaxAttnResQueries)
        throw core::DeviceError("attn_res_mix: unsupported n_blocks or n_queries");
    constexpr int kWg = 256;
    const size_t m_stride = (size_t) M * (size_t) D;
    const float inv_sqrt_d = 1.0f / std::sqrt((float) D);
    auto& q = queue_for(stream);
    const auto ev = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh(16, h);
        sycl::local_accessor<float, 1> inv_s((size_t) S, h);
        sycl::local_accessor<float, 1> probs((size_t) n_queries * (size_t) S, h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) M * kWg), sycl::range<1>(kWg)),
                       [=](sycl::nd_item<1> it) LOOP_OPS_REQD_SG {
                           const int m = (int) it.get_group(0);
                           const int tid = (int) it.get_local_id(0);
                           const auto grp = it.get_group();
                           for (int s = 0; s < S; ++s) {
                               const float* sp = (s < n_blocks)
                                                     ? (blocks_buf + (size_t) s * (size_t) block_stride +
                                                        (size_t) m * (size_t) D)
                                                     : (cur_buf + (size_t) m * (size_t) D);
                               float ss = 0.0f;
                               for (int d = tid; d < D; d += kWg) ss = sycl::fma(sp[d], sp[d], ss);
                               const float tot = wg_sum16<kWg>(it, ss, sh);
                               if (tid == 0) inv_s[s] = sycl::rsqrt(tot / (float) D + eps);
                           }
                           sycl::group_barrier(grp);
                           for (int qi = 0; qi < n_queries; ++qi) {
                               const float* qv = queries + (size_t) qi * (size_t) D;
                               for (int s = 0; s < S; ++s) {
                                   const float* sp = (s < n_blocks)
                                                         ? (blocks_buf + (size_t) s * (size_t) block_stride +
                                                            (size_t) m * (size_t) D)
                                                         : (cur_buf + (size_t) m * (size_t) D);
                                   float dt = 0.0f;
                                   for (int d = tid; d < D; d += kWg) dt = sycl::fma(sp[d], qv[d], dt);
                                   const float sc = wg_sum16<kWg>(it, dt, sh) * inv_s[s] * inv_sqrt_d;
                                   if (tid == 0) probs[(size_t) qi * (size_t) S + (size_t) s] = sc;
                               }
                               sycl::group_barrier(grp);
                               if (tid == 0) {
                                   float mx = -1e30f;
                                   for (int s = 0; s < S; ++s)
                                       mx = sycl::fmax(mx, probs[(size_t) qi * (size_t) S + (size_t) s]);
                                   float sum = 0.0f;
                                   for (int s = 0; s < S; ++s) {
                                       const float p =
                                           sycl::exp(probs[(size_t) qi * (size_t) S + (size_t) s] - mx);
                                       probs[(size_t) qi * (size_t) S + (size_t) s] = p;
                                       sum += p;
                                   }
                                   const float isum = 1.0f / sum;
                                   for (int s = 0; s < S; ++s)
                                       probs[(size_t) qi * (size_t) S + (size_t) s] *= isum * inv_s[s];
                               }
                               sycl::group_barrier(grp);
                               float* dst = out_buf + (size_t) qi * m_stride + (size_t) m * (size_t) D;
                               for (int d = tid; d < D; d += kWg) {
                                   float acc = 0.0f;
                                   for (int s = 0; s < S; ++s) {
                                       const float* sp = (s < n_blocks)
                                                             ? (blocks_buf + (size_t) s * (size_t) block_stride +
                                                                (size_t) m * (size_t) D)
                                                             : (cur_buf + (size_t) m * (size_t) D);
                                       acc = sycl::fma(probs[(size_t) qi * (size_t) S + (size_t) s], sp[d], acc);
                                   }
                                   dst[d] = acc;
                               }
                           }
                       });
    });
    finish(stream, ev, "attn_res_mix");
}

void loop_ctrl_cat_rms(const float* cur_buf, const float* msg_buf, float* cat_out, int M, int D, float eps,
                       void* stream) {
    if (M <= 0 || D <= 0) return;
    constexpr int kWg = 256;
    auto& q = queue_for(stream);
    const auto ev = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh(16, h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) M * kWg), sycl::range<1>(kWg)),
                       [=](sycl::nd_item<1> it) LOOP_OPS_REQD_SG {
                           const int m = (int) it.get_group(0);
                           const int tid = (int) it.get_local_id(0);
                           const float* cp = cur_buf + (size_t) m * (size_t) D;
                           const float* mp = msg_buf + (size_t) m * (size_t) D;
                           float ssc = 0.0f, ssm = 0.0f;
                           for (int d = tid; d < D; d += kWg) {
                               ssc = sycl::fma(cp[d], cp[d], ssc);
                               ssm = sycl::fma(mp[d], mp[d], ssm);
                           }
                           const float invc = sycl::rsqrt(wg_sum16<kWg>(it, ssc, sh) / (float) D + eps);
                           const float invm = sycl::rsqrt(wg_sum16<kWg>(it, ssm, sh) / (float) D + eps);
                           float* dst = cat_out + (size_t) m * (size_t) (2 * D);
                           for (int d = tid; d < D; d += kWg) {
                               dst[d] = cp[d] * invc;
                               dst[D + d] = mp[d] * invm;
                           }
                       });
    });
    finish(stream, ev, "loop_ctrl_cat_rms");
}

namespace {

template <bool Vec4>
sycl::event launch_loop_ctrl_apply(sycl::queue& q, const float* cur_buf, const float* msg_buf, const float* gate_buf,
                                   const float* w_gain, const float* w_forget, const float* norm_w, float* out_buf,
                                   int M, int D, int rank, float eps, bool do_norm) {
    constexpr int kWg = 256;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> g_sh((size_t) rank, h);
        sycl::local_accessor<float, 1> sh(16, h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) M * kWg), sycl::range<1>(kWg)),
                       [=](sycl::nd_item<1> it) LOOP_OPS_REQD_SG {
                           const int m = (int) it.get_group(0);
                           const int tid = (int) it.get_local_id(0);
                           if (tid < rank) g_sh[tid] = gate_buf[(size_t) m * (size_t) rank + (size_t) tid];
                           sycl::group_barrier(it.get_group());
                           const float* cp = cur_buf + (size_t) m * (size_t) D;
                           const float* mp = msg_buf + (size_t) m * (size_t) D;
                           float* dst = out_buf + (size_t) m * (size_t) D;
                           float ss = 0.0f;
                           for (int d = tid; d < D; d += kWg) {
                               const float* wg = w_gain + (size_t) d * (size_t) rank;
                               const float* wf = w_forget + (size_t) d * (size_t) rank;
                               float sg = 0.0f, sf = 0.0f;
                               if constexpr (Vec4) {
                                   const int r4 = rank >> 2;
                                   const auto* wg4 = reinterpret_cast<const sycl::vec<float, 4>*>(wg);
                                   const auto* wf4 = reinterpret_cast<const sycl::vec<float, 4>*>(wf);
                                   for (int i = 0; i < r4; ++i) {
                                       const auto gv4 = wg4[i];
                                       const auto fv4 = wf4[i];
                                       const int r0 = i * 4;
                                       sg = sycl::fma(gv4[0], g_sh[r0 + 0], sg);
                                       sg = sycl::fma(gv4[1], g_sh[r0 + 1], sg);
                                       sg = sycl::fma(gv4[2], g_sh[r0 + 2], sg);
                                       sg = sycl::fma(gv4[3], g_sh[r0 + 3], sg);
                                       sf = sycl::fma(fv4[0], g_sh[r0 + 0], sf);
                                       sf = sycl::fma(fv4[1], g_sh[r0 + 1], sf);
                                       sf = sycl::fma(fv4[2], g_sh[r0 + 2], sf);
                                       sf = sycl::fma(fv4[3], g_sh[r0 + 3], sf);
                                   }
                               } else {
                                   for (int r = 0; r < rank; ++r) {
                                       sg = sycl::fma(wg[r], g_sh[r], sg);
                                       sf = sycl::fma(wf[r], g_sh[r], sf);
                                   }
                               }
                               const float v = (1.0f - sycl::tanh(sycl::clamp(sf, -15.0f, 15.0f))) * cp[d] +
                                               sycl::tanh(sycl::clamp(sg, -15.0f, 15.0f)) * mp[d];
                               dst[d] = v;
                               ss = sycl::fma(v, v, ss);
                           }
                           if (do_norm) {
                               const float inv = sycl::rsqrt(wg_sum16<kWg>(it, ss, sh) / (float) D + eps);
                               for (int d = tid; d < D; d += kWg) dst[d] = dst[d] * inv * norm_w[d];
                           }
                       });
    });
}

}  // namespace

void loop_ctrl_apply_norm(const float* cur_buf, const float* msg_buf, const float* gate_buf, const float* w_gain,
                          const float* w_forget, const float* norm_w, float* out_buf, int M, int D, int rank, float eps,
                          bool do_norm, void* stream) {
    if (M <= 0 || D <= 0) return;
    if (rank <= 0 || rank > kMaxCtrlRank)
        throw core::DeviceError("loop_ctrl_apply_norm: unsupported rank " + std::to_string(rank));
    auto& q = queue_for(stream);
    const bool vec4 = (rank & 3) == 0 && (reinterpret_cast<uintptr_t>(w_gain) & 15u) == 0 &&
                      (reinterpret_cast<uintptr_t>(w_forget) & 15u) == 0;
    const auto ev = vec4
        ? launch_loop_ctrl_apply<true>(q, cur_buf, msg_buf, gate_buf, w_gain, w_forget, norm_w, out_buf, M, D, rank, eps, do_norm)
        : launch_loop_ctrl_apply<false>(q, cur_buf, msg_buf, gate_buf, w_gain, w_forget, norm_w, out_buf, M, D, rank, eps, do_norm);
    finish(stream, ev, "loop_ctrl_apply_norm");
}

void shortconv4_multi(const float* x_in, const float* static_w, const float* dyn_taps, float* hist_pool,
                      const int32_t* active_slots, const int32_t* slot_tok_off, const int32_t* slot_tok_cnt,
                      const int32_t* slot_tok_idx, float* y_out, int n_active_slots, int C, int n_dyn_heads,
                      int head_dim, void* stream, float* ring_out, int ring_cap) {
    if (n_active_slots <= 0 || C <= 0) return;
    const bool has_dyn = dyn_taps != nullptr && n_dyn_heads > 0 && head_dim > 0;
    const float scale = has_dyn ? (1.0f / 3.0f) : 0.4472135954999579f;
    const bool save_ring = ring_out != nullptr && ring_cap > 0;
    constexpr int kWg = 256;
    const size_t c_blocks = (size_t) ((C + kWg - 1) / kWg);
    auto& q = queue_for(stream);
    const auto ev = q.parallel_for(
        sycl::nd_range<2>(sycl::range<2>((size_t) n_active_slots, c_blocks * kWg), sycl::range<2>(1, kWg)),
        [=](sycl::nd_item<2> it) LOOP_OPS_REQD_SG {
            const int si = (int) it.get_group(0);
            const int c = (int) it.get_group(1) * kWg + (int) it.get_local_id(1);
            if (c >= C) return;
            const int slot = active_slots[si], off = slot_tok_off[si], cnt = slot_tok_cnt[si];
            float* h = hist_pool + (size_t) slot * 3 * (size_t) C;
            float h0 = h[c], h1 = h[(size_t) C + c], h2 = h[(size_t) 2 * (size_t) C + c];
            const float* sw = static_w + (size_t) c * 4;
            const float sw0 = sw[0], sw1 = sw[1], sw2 = sw[2], sw3 = sw[3];
            const int hd_idx = has_dyn ? (c / head_dim) : 0;
            for (int k = 0; k < cnt; ++k) {
                const int m = slot_tok_idx[off + k];
                const float cur = x_in[(size_t) m * (size_t) C + c];
                float acc = sycl::fma(h0, sw0, sycl::fma(h1, sw1, sycl::fma(h2, sw2, cur * sw3)));
                if (has_dyn) {
                    const float* dt = dyn_taps + ((size_t) m * (size_t) n_dyn_heads + (size_t) hd_idx) * 4;
                    acc = sycl::fma(cur, dt[0], sycl::fma(h2, dt[1], sycl::fma(h1, dt[2], sycl::fma(h0, dt[3], acc))));
                }
                y_out[(size_t) m * (size_t) C + c] = (cur + acc) * scale;
                h0 = h1;
                h1 = h2;
                h2 = cur;
                if (save_ring && si == 0 && k < ring_cap) {
                    float* rdst = ring_out + (size_t) k * 3 * (size_t) C;
                    rdst[c] = h0;
                    rdst[(size_t) C + c] = h1;
                    rdst[(size_t) 2 * (size_t) C + c] = h2;
                }
            }
            h[c] = h0;
            h[(size_t) C + c] = h1;
            h[(size_t) 2 * (size_t) C + c] = h2;
        });
    finish(stream, ev, "shortconv4_multi");
}

void qr_l2_clip_tau(float* q_buf, const float* q_scale, float* r_buf, const float* r_scale, const int32_t* pos_buf,
                    int M, int n_head, int head_dim, int d_rel, float qk_clip, float rel_clip, int log_scale_floor,
                    float log_scale_alpha, bool is_swa, void* stream) {
    if (M <= 0 || n_head <= 0 || head_dim <= 0) return;
    constexpr int kWg = 128;
    const bool use_tau = !is_swa && log_scale_floor > 0 && log_scale_alpha != 0.0f;
    const float inv_floor = use_tau ? (1.0f / (float) log_scale_floor) : 0.0f;
    const bool has_r = r_buf != nullptr && d_rel > 0;
    const bool small_r = has_r && d_rel <= 16;
    auto& q = queue_for(stream);
    const auto ev = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh(8, h);
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t) M, (size_t) n_head * kWg), sycl::range<2>(1, kWg)),
                       [=](sycl::nd_item<2> it) LOOP_OPS_REQD_SG {
                           const int m = (int) it.get_group(0), h = (int) it.get_group(1), tid = (int) it.get_local_id(1);
                           const float tau = use_tau
                                                 ? (1.0f + log_scale_alpha *
                                                               sycl::log(sycl::fmax(1.0f, (float) (pos_buf[m] + 1) * inv_floor)))
                                                 : 1.0f;

                           float* qp = q_buf + ((size_t) m * (size_t) n_head + (size_t) h) * (size_t) head_dim;
                           const float* qs = q_scale != nullptr ? (q_scale + (size_t) h * (size_t) head_dim) : nullptr;
                           float qss = 0.0f;
                           for (int d = tid; d < head_dim; d += kWg) {
                               const float v = qs != nullptr ? (qp[d] * qs[d]) : qp[d];
                               qss = sycl::fma(v, v, qss);
                           }
                           const float qtot = wg_sum16<kWg>(it, qss, sh);
                           const float qfac = sycl::fmin(1.0f, qk_clip / (sycl::sqrt(qtot) + 1e-6f)) * tau;
                           for (int d = tid; d < head_dim; d += kWg) {
                               const float v = qs != nullptr ? (qp[d] * qs[d]) : qp[d];
                               qp[d] = v * qfac;
                           }

                           if (small_r) {
                               const int sgi = tid >> 4;
                               const int lane = tid & 15;
                               const bool rl = (sgi == 0) && (lane < d_rel);
                               float* rp = r_buf + ((size_t) m * (size_t) n_head + (size_t) h) * (size_t) d_rel;
                               const float* rs = r_scale != nullptr ? (r_scale + (size_t) h * (size_t) d_rel) : nullptr;
                               const float rv = rl ? (rs != nullptr ? (rp[lane] * rs[lane]) : rp[lane]) : 0.0f;
                               const float rtot = lane16_sum(it.get_sub_group(), rv * rv);
                               const float rfac = sycl::fmin(1.0f, rel_clip / (sycl::sqrt(rtot) + 1e-6f)) * tau;
                               if (rl) rp[lane] = rv * rfac;
                           } else if (has_r) {
                               float* rp = r_buf + ((size_t) m * (size_t) n_head + (size_t) h) * (size_t) d_rel;
                               const float* rs = r_scale != nullptr ? (r_scale + (size_t) h * (size_t) d_rel) : nullptr;
                               float rss = 0.0f;
                               for (int d = tid; d < d_rel; d += kWg) {
                                   const float v = rs != nullptr ? (rp[d] * rs[d]) : rp[d];
                                   rss = sycl::fma(v, v, rss);
                               }
                               const float rtot = wg_sum16<kWg>(it, rss, sh);
                               const float rfac = sycl::fmin(1.0f, rel_clip / (sycl::sqrt(rtot) + 1e-6f)) * tau;
                               for (int d = tid; d < d_rel; d += kWg) {
                                   const float v = rs != nullptr ? (rp[d] * rs[d]) : rp[d];
                                   rp[d] = v * rfac;
                               }
                           }
                       });
    });
    finish(stream, ev, "qr_l2_clip_tau");
}

void kv_clip_rms_store_f16(const float* k_in, const float* v_in, uint16_t* k_cache, uint16_t* v_cache,
                           const int32_t* slot_ids, const int32_t* pos_buf, int M, int n_head_kv, int head_dim,
                           float qk_clip, float eps, bool is_swa, int swa_win, int kv_stride, void* stream) {
    if (M <= 0 || n_head_kv <= 0 || head_dim <= 0) return;
    constexpr int kWg = 128;
    const bool pow2 = is_swa && swa_win > 0 && (swa_win & (swa_win - 1)) == 0;
    const int swa_mask = swa_win - 1;
    auto* kc = reinterpret_cast<sycl::half*>(k_cache);
    auto* vc = reinterpret_cast<sycl::half*>(v_cache);
    auto& q = queue_for(stream);
    const auto ev = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh(8, h);
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t) M, (size_t) n_head_kv * kWg), sycl::range<2>(1, kWg)),
                       [=](sycl::nd_item<2> it) LOOP_OPS_REQD_SG {
                           const int m = (int) it.get_group(0), kh = (int) it.get_group(1), tid = (int) it.get_local_id(1);
                           const int slot = slot_ids[m], pos = pos_buf[m];
                           const int kpos = is_swa ? (pow2 ? (pos & swa_mask) : (pos % swa_win)) : pos;
                           const size_t in_base = ((size_t) m * (size_t) n_head_kv + (size_t) kh) * (size_t) head_dim;
                           const size_t dst_base =
                               (((size_t) slot * (size_t) kv_stride + (size_t) kpos) * (size_t) n_head_kv +
                                (size_t) kh) *
                               (size_t) head_dim;

                           float kss = 0.0f, vss = 0.0f;
                           for (int d = tid; d < head_dim; d += kWg) {
                               const float kv = k_in[in_base + d];
                               const float vv = v_in[in_base + d];
                               kss = sycl::fma(kv, kv, kss);
                               vss = sycl::fma(vv, vv, vss);
                           }
                           const float ktot = wg_sum16<kWg>(it, kss, sh);
                           const float vtot = wg_sum16<kWg>(it, vss, sh);
                           const float kfac = sycl::fmin(1.0f, qk_clip / (sycl::sqrt(ktot) + 1e-6f));
                           const float vfac = sycl::rsqrt(vtot / (float) head_dim + eps);
                           for (int d = tid; d < head_dim; d += kWg) {
                               kc[dst_base + d] = (sycl::half) (k_in[in_base + d] * kfac);
                               vc[dst_base + d] = (sycl::half) (v_in[in_base + d] * vfac);
                           }
                       });
    });
    finish(stream, ev, "kv_clip_rms_store_f16");
}

void kv_clip_rms_store_f16_range(const float* k_in, const float* v_in, uint16_t* k_cache, uint16_t* v_cache,
                                 const int32_t* slot_ids, const int32_t* pos_buf, int M, int n_head_kv, int head_dim,
                                 float qk_clip, float eps, int range_start, int range_len, void* stream) {
    if (M <= 0 || n_head_kv <= 0 || head_dim <= 0 || range_len <= 0) return;
    constexpr int kWg = 128;
    const int range_end = range_start + range_len;
    auto* kc = reinterpret_cast<sycl::half*>(k_cache);
    auto* vc = reinterpret_cast<sycl::half*>(v_cache);
    auto& q = queue_for(stream);
    const auto ev = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh(8, h);
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t) M, (size_t) n_head_kv * kWg), sycl::range<2>(1, kWg)),
                       [=](sycl::nd_item<2> it) LOOP_OPS_REQD_SG {
                           const int m = (int) it.get_group(0), kh = (int) it.get_group(1), tid = (int) it.get_local_id(1);
                           const int pos = pos_buf[m];
                           if (pos < range_start || pos >= range_end) return;
                           const int slot = slot_ids[m];
                           const int kpos = pos - range_start;
                           const size_t in_base = ((size_t) m * (size_t) n_head_kv + (size_t) kh) * (size_t) head_dim;
                           const size_t dst_base =
                               (((size_t) slot * (size_t) range_len + (size_t) kpos) * (size_t) n_head_kv +
                                (size_t) kh) *
                               (size_t) head_dim;

                           float kss = 0.0f, vss = 0.0f;
                           for (int d = tid; d < head_dim; d += kWg) {
                               const float kv = k_in[in_base + d];
                               const float vv = v_in[in_base + d];
                               kss = sycl::fma(kv, kv, kss);
                               vss = sycl::fma(vv, vv, vss);
                           }
                           const float ktot = wg_sum16<kWg>(it, kss, sh);
                           const float vtot = wg_sum16<kWg>(it, vss, sh);
                           const float kfac = sycl::fmin(1.0f, qk_clip / (sycl::sqrt(ktot) + 1e-6f));
                           const float vfac = sycl::rsqrt(vtot / (float) head_dim + eps);
                           for (int d = tid; d < head_dim; d += kWg) {
                               kc[dst_base + d] = (sycl::half) (k_in[in_base + d] * kfac);
                               vc[dst_base + d] = (sycl::half) (v_in[in_base + d] * vfac);
                           }
                       });
    });
    finish(stream, ev, "kv_clip_rms_store_f16_range");
}

void situ_f32(const float* gate, const float* up, float* out, int64_t n, float beta, float linear_beta, void* stream) {
    if (n <= 0) return;
    auto& q = queue_for(stream);
    const auto ev = q.parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> i) {
        out[i] = situ(gate[i], up[i], beta, linear_beta);
    });
    finish(stream, ev, "situ_f32");
}

void logit_softcap(float* logits, int64_t total, float cap, void* stream) {
    if (total <= 0 || cap <= 0.0f) return;
    const float inv = 1.0f / cap;
    auto& q = queue_for(stream);
    const auto ev = q.parallel_for(sycl::range<1>((size_t) total), [=](sycl::id<1> i) {
        logits[i] = cap * sycl::tanh(sycl::clamp(logits[i] * inv, -15.0f, 15.0f));
    });
    finish(stream, ev, "logit_softcap");
}

void router_sigmoid_bias_topk(const float* r_logits, const float* r_bias, int32_t* topk_idx, float* topk_w, int M,
                              int n_experts, int k_used, float route_scale, void* stream) {
    if (M <= 0) return;
    if (n_experts <= 0 || n_experts > kMaxRouterExperts || k_used <= 0 || k_used > kMaxRouterTopK ||
        k_used > n_experts)
        throw core::DeviceError("router_sigmoid_bias_topk: unsupported n_experts or k_used");
    constexpr int kWg = 128;
    auto& q = queue_for(stream);
    const auto ev = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh_p((size_t) n_experts, h);
        sycl::local_accessor<float, 1> sh_s((size_t) n_experts, h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) M * kWg), sycl::range<1>(kWg)),
                       [=](sycl::nd_item<1> it) LOOP_OPS_REQD_SG {
                           const int m = (int) it.get_group(0), tid = (int) it.get_local_id(0);
                           const float* row = r_logits + (size_t) m * (size_t) n_experts;
                           for (int e = tid; e < n_experts; e += kWg) {
                               const float p = 1.0f / (1.0f + sycl::exp(-row[e]));
                               sh_p[e] = p;
                               sh_s[e] = r_bias != nullptr ? (p + r_bias[e]) : p;
                           }
                           sycl::group_barrier(it.get_group());
                           if (tid == 0) {
                               int32_t sel[kMaxRouterTopK];
                               float pw[kMaxRouterTopK];
                               float sum = 0.0f;
                               for (int k = 0; k < k_used; ++k) {
                                   int bi = 0;
                                   float bs = sh_s[0];
                                   for (int e = 1; e < n_experts; ++e) {
                                       if (sh_s[e] > bs) {
                                           bs = sh_s[e];
                                           bi = e;
                                       }
                                   }
                                   sel[k] = bi;
                                   pw[k] = sh_p[bi];
                                   sum += pw[k];
                                   sh_s[bi] = -1e30f;
                               }
                               const float inv = route_scale / (sum + 1e-20f);
                               for (int k = 0; k < k_used; ++k) {
                                   topk_idx[(size_t) m * (size_t) k_used + (size_t) k] = sel[k];
                                   topk_w[(size_t) m * (size_t) k_used + (size_t) k] = pw[k] * inv;
                               }
                           }
                       });
    });
    finish(stream, ev, "router_sigmoid_bias_topk");
}

}  // namespace strata::kernels

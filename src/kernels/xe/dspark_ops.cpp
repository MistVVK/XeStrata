// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/kernels/xe/dspark_ops.cpp - shared parameterized device-side kernels for the DSpark Block-N recurrent Markov
// drafter (Stage 3d, U3).  Uses explicit sycl::fma / sycl::native::exp because strata_kernels builds with
// -fno-fast-math -ffp-contract=off.
#include "strata/kernels/dspark_ops.hpp"
#include "strata/core/runtime.hpp"
#include "strata/kernels/bf16_bits.hpp"
#define STRATA_DEVICE_ARCH_TAG_TU xe_dspark_ops
#include "strata/kernels/device_arch_tag.hpp"

#include <sycl/sycl.hpp>

#include <cmath>
#include <string>

#if defined(__SYCL_DEVICE_ONLY__) && (defined(__NVPTX__) || defined(__AMDGCN__))
#define DSPARK_REQD_SG [[sycl::reqd_sub_group_size(32)]]
#else
#define DSPARK_REQD_SG [[sycl::reqd_sub_group_size(16)]]
#endif

namespace strata::kernels {
namespace {

constexpr int kMaxTaps = 8;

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

template <int HD>
void launch_dspark_block_attn(sycl::queue& q, const float* q_buf, const float* kd_buf, const float* vd_buf,
                              const sycl::half* ctx_k, const sycl::half* ctx_v, float* out_buf, int block_rows,
                              int n_head, int n_head_kv, int slot, int anchor_pos, bool is_swa, int swa_win,
                              int kv_stride, void* stream) {
    constexpr int DPL = HD / 16;
    const int gqa = n_head / n_head_kv;
    const float scale = 1.0f / std::sqrt((float) HD);
    const size_t kv_row_stride = (size_t) n_head_kv * HD;
    const size_t sbase = (size_t) slot * (size_t) kv_stride;
    const int c0 = (is_swa && swa_win > 0) ? std::max(0, anchor_pos - swa_win + 1) : 0;
    const int n_ctx = std::max(0, anchor_pos - c0);
    const int total_k = n_ctx + block_rows;

    const auto ev = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh_m(8, h);
        sycl::local_accessor<float, 1> sh_l(8, h);
        sycl::local_accessor<float, 1> sh_o((size_t) 8 * HD, h);
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>((size_t) block_rows, (size_t) n_head * 128), sycl::range<2>(1, 128)),
            [=](sycl::nd_item<2> it) DSPARK_REQD_SG {
                const int b = (int) it.get_group(0), hh = (int) it.get_group(1), tid = (int) it.get_local_id(1);
                const int sg_idx = tid >> 4, lane = tid & 15;
                const sycl::sub_group sg = it.get_sub_group();
                const int kh = hh / gqa;
                const size_t lane_off = (size_t) lane * DPL;

                float qv[DPL], o_acc[DPL];
                const float* qp = q_buf + ((size_t) b * (size_t) n_head + (size_t) hh) * HD + lane_off;
#pragma unroll
                for (int u = 0; u < DPL; ++u) {
                    qv[u] = qp[u] * scale;
                    o_acc[u] = 0.0f;
                }

                float m_max = -1e30f, l_sum = 0.0f;
                const size_t kh_off = (size_t) kh * HD + lane_off;
                const sycl::half* k_slot = ctx_k + sbase * kv_row_stride + kh_off;
                const sycl::half* v_slot = ctx_v + sbase * kv_row_stride + kh_off;

                for (int i0 = 0; i0 < total_k; i0 += 8) {
                    const bool live = i0 + sg_idx < total_k;
                    const int idx = live ? (i0 + sg_idx) : (total_k - 1);
                    float kv[DPL], vv[DPL];
                    if (idx < n_ctx) {
                        const int pos = c0 + idx;
                        const size_t off = (size_t) pos * kv_row_stride;
                        const sycl::half* kp = k_slot + off;
                        const sycl::half* vp = v_slot + off;
#pragma unroll
                        for (int u = 0; u < DPL; u += 4) {
                            const auto k4 = *reinterpret_cast<const sycl::vec<sycl::half, 4>*>(kp + u);
                            const auto v4 = *reinterpret_cast<const sycl::vec<sycl::half, 4>*>(vp + u);
                            kv[u + 0] = (float) k4[0]; kv[u + 1] = (float) k4[1];
                            kv[u + 2] = (float) k4[2]; kv[u + 3] = (float) k4[3];
                            vv[u + 0] = (float) v4[0]; vv[u + 1] = (float) v4[1];
                            vv[u + 2] = (float) v4[2]; vv[u + 3] = (float) v4[3];
                        }
                    } else {
                        const int db = idx - n_ctx;
                        const size_t off = (size_t) db * kv_row_stride + kh_off;
#pragma unroll
                        for (int u = 0; u < DPL; ++u) {
                            kv[u] = kd_buf[off + u];
                            vv[u] = vd_buf[off + u];
                        }
                    }
                    float dt = 0.0f;
#pragma unroll
                    for (int u = 0; u < DPL; ++u) dt = sycl::fma(qv[u], kv[u], dt);
                    const float sc = lane16_sum(sg, dt);
                    if (live) {
                        const float mn = sycl::fmax(m_max, sc);
                        const float corr = sycl::native::exp(m_max - mn);
                        const float p = sycl::native::exp(sc - mn);
                        l_sum = sycl::fma(l_sum, corr, p);
                        m_max = mn;
#pragma unroll
                        for (int u = 0; u < DPL; ++u) o_acc[u] = sycl::fma(p, vv[u], o_acc[u] * corr);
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
                        for (int u = 0; u < DPL; ++u)
                            go[u] = sycl::fma(sh_o[(size_t) s * HD + lane_off + u], w, go[u]);
                    }
                    const float il = 1.0f / gl;
                    float* op = out_buf + ((size_t) b * (size_t) n_head + (size_t) hh) * HD + lane_off;
#pragma unroll
                    for (int u = 0; u < DPL; ++u) op[u] = go[u] * il;
                }
            });
    });
    finish(stream, ev, "dspark_block_attn");
}

}  // namespace

void dspark_mix_taps(const float* taps, const float* fuse_w, const float* norm_w, float* out, int n_taps, int row,
                     int M, int tap_m_stride, int D, float eps, void* stream) {
    if (M <= 0 || D <= 0) return;
    if (n_taps <= 0 || n_taps > kMaxTaps)
        throw core::DeviceError("dspark_mix_taps: unsupported n_taps " + std::to_string(n_taps));
    constexpr int kWg = 256;
    auto& q = queue_for(stream);
    const auto ev = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> fw((size_t) n_taps, h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) M * kWg), sycl::range<1>(kWg)),
                       [=](sycl::nd_item<1> it) DSPARK_REQD_SG {
                           const int m = (int) it.get_group(0), tid = (int) it.get_local_id(0);
                           if (tid == 0) {
                               float mx = -1e30f;
                               for (int t = 0; t < n_taps; ++t)
                                   mx = sycl::fmax(mx, fuse_w[(size_t) row * (size_t) n_taps + (size_t) t]);
                               float sum = 0.0f;
                               for (int t = 0; t < n_taps; ++t) {
                                   const float w =
                                       sycl::native::exp(fuse_w[(size_t) row * (size_t) n_taps + (size_t) t] - mx);
                                   fw[t] = w;
                                   sum += w;
                               }
                               const float is = 1.0f / sum;
                               for (int t = 0; t < n_taps; ++t) fw[t] *= is;
                           }
                           sycl::group_barrier(it.get_group());
                           float* dst = out + (size_t) m * (size_t) D;
                           float ss = 0.0f;
                           for (int d = tid; d < D; d += kWg) {
                               float v = 0.0f;
                               for (int t = 0; t < n_taps; ++t)
                                   v = sycl::fma(fw[t],
                                                 taps[((size_t) t * (size_t) tap_m_stride + (size_t) m) * (size_t) D +
                                                      (size_t) d],
                                                 v);
                               dst[d] = v;
                               ss = sycl::fma(v, v, ss);
                           }
                           const float inv = sycl::rsqrt(
                               sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>()) / (float) D + eps);
                           sycl::group_barrier(it.get_group());
                           for (int d = tid; d < D; d += kWg) dst[d] = dst[d] * inv * norm_w[d];
                       });
    });
    finish(stream, ev, "dspark_mix_taps");
}

void dspark_ctx_kv_store_f16(const float* k_in, const float* v_in, const float* k_nw, uint16_t* k_cache,
                             uint16_t* v_cache, const int32_t* slot_ids, const int32_t* pos_buf, int M, int n_head_kv,
                             int head_dim, int kv_stride, float theta, float eps, void* stream) {
    if (M <= 0 || n_head_kv <= 0 || head_dim <= 0) return;
    constexpr int kWg = 128;
    const int half = head_dim / 2;
    auto* kc = reinterpret_cast<sycl::half*>(k_cache);
    auto* vc = reinterpret_cast<sycl::half*>(v_cache);
    auto& q = queue_for(stream);
    const auto ev = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> kn((size_t) head_dim, h);
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>((size_t) M, (size_t) n_head_kv * kWg), sycl::range<2>(1, kWg)),
            [=](sycl::nd_item<2> it) DSPARK_REQD_SG {
                const int m = (int) it.get_group(0), kh = (int) it.get_group(1), tid = (int) it.get_local_id(1);
                const int slot = slot_ids[m], pos = pos_buf[m];
                const size_t in_base = ((size_t) m * (size_t) n_head_kv + (size_t) kh) * (size_t) head_dim;
                float ss = 0.0f;
                for (int d = tid; d < head_dim; d += kWg) {
                    const float kv = k_in[in_base + d];
                    ss = sycl::fma(kv, kv, ss);
                }
                const float inv = sycl::rsqrt(
                    sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>()) / (float) head_dim + eps);
                for (int d = tid; d < head_dim; d += kWg) kn[d] = k_in[in_base + d] * inv * k_nw[d];
                sycl::group_barrier(it.get_group());
                const size_t dst =
                    (((size_t) slot * (size_t) kv_stride + (size_t) pos) * (size_t) n_head_kv + (size_t) kh) *
                    (size_t) head_dim;
                for (int d = tid; d < half; d += kWg) {
                    const float freq = 1.0f / sycl::pow(theta, (float) (2 * d) / (float) head_dim);
                    const float ang = (float) pos * freq;
                    const float cs = sycl::cos(ang), sn = sycl::sin(ang);
                    const float x0 = kn[d], x1 = kn[d + half];
                    kc[dst + d] = (sycl::half) (x0 * cs - x1 * sn);
                    kc[dst + d + half] = (sycl::half) (x0 * sn + x1 * cs);
                }
                for (int d = tid; d < head_dim; d += kWg) vc[dst + d] = (sycl::half) v_in[in_base + d];
            });
    });
    finish(stream, ev, "dspark_ctx_kv_store_f16");
}

void dspark_qk_norm_rope(float* x_buf, const float* nw, int block_rows, int n_head, int head_dim, int anchor_pos,
                         float theta, float eps, void* stream) {
    if (block_rows <= 0 || n_head <= 0 || head_dim <= 0) return;
    constexpr int kWg = 128;
    const int half = head_dim / 2;
    auto& q = queue_for(stream);
    const auto ev = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> xn((size_t) head_dim, h);
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>((size_t) block_rows, (size_t) n_head * kWg), sycl::range<2>(1, kWg)),
            [=](sycl::nd_item<2> it) DSPARK_REQD_SG {
                const int b = (int) it.get_group(0), hh = (int) it.get_group(1), tid = (int) it.get_local_id(1);
                float* xp = x_buf + ((size_t) b * (size_t) n_head + (size_t) hh) * (size_t) head_dim;
                float ss = 0.0f;
                for (int d = tid; d < head_dim; d += kWg) ss = sycl::fma(xp[d], xp[d], ss);
                const float inv = sycl::rsqrt(
                    sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>()) / (float) head_dim + eps);
                for (int d = tid; d < head_dim; d += kWg) xn[d] = xp[d] * inv * nw[d];
                sycl::group_barrier(it.get_group());
                for (int d = tid; d < half; d += kWg) {
                    const float freq = 1.0f / sycl::pow(theta, (float) (2 * d) / (float) head_dim);
                    const float ang = (float) (anchor_pos + b) * freq;
                    const float cs = sycl::cos(ang), sn = sycl::sin(ang);
                    const float x0 = xn[d], x1 = xn[d + half];
                    xp[d] = x0 * cs - x1 * sn;
                    xp[d + half] = x0 * sn + x1 * cs;
                }
            });
    });
    finish(stream, ev, "dspark_qk_norm_rope");
}

void dspark_block_attn(const float* q_buf, const float* kd_buf, const float* vd_buf, const uint16_t* ctx_k,
                       const uint16_t* ctx_v, float* out_buf, int block_rows, int n_head, int n_head_kv, int head_dim,
                       int slot, int anchor_pos, bool is_swa, int swa_win, int kv_stride, void* stream) {
    if (block_rows <= 0 || n_head <= 0 || n_head_kv <= 0) return;
    if (n_head % n_head_kv != 0) throw core::DeviceError("dspark_block_attn: n_head must be a multiple of n_head_kv");
    auto& q = queue_for(stream);
    const auto* kc = reinterpret_cast<const sycl::half*>(ctx_k);
    const auto* vc = reinterpret_cast<const sycl::half*>(ctx_v);
    if (head_dim == 64) {
        launch_dspark_block_attn<64>(q, q_buf, kd_buf, vd_buf, kc, vc, out_buf, block_rows, n_head, n_head_kv, slot,
                                     anchor_pos, is_swa, swa_win, kv_stride, stream);
    } else if (head_dim == 128) {
        launch_dspark_block_attn<128>(q, q_buf, kd_buf, vd_buf, kc, vc, out_buf, block_rows, n_head, n_head_kv, slot,
                                      anchor_pos, is_swa, swa_win, kv_stride, stream);
    } else if (head_dim == 256) {
        launch_dspark_block_attn<256>(q, q_buf, kd_buf, vd_buf, kc, vc, out_buf, block_rows, n_head, n_head_kv, slot,
                                      anchor_pos, is_swa, swa_win, kv_stride, stream);
    } else {
        throw core::DeviceError("dspark_block_attn: unsupported head_dim " + std::to_string(head_dim));
    }
}

void dspark_markov_joint(const float* state_buf, const float* prev_emb_f32, const uint16_t* prev_emb_bf16,
                         const float* cur_all, const float* ctx_vec, const int32_t* tok_chain, float* joint_out,
                         int slot_i, int rank, int D, void* stream) {
    const int total = 2 * rank + 2 * D;
    if (total <= 0) return;
    constexpr int kWg = 256;
    const size_t n_groups = (size_t) ((total + kWg - 1) / kWg);
    auto& q = queue_for(stream);
    const auto ev = q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(n_groups * kWg), sycl::range<1>(kWg)),
        [=](sycl::nd_item<1> it) DSPARK_REQD_SG {
            const int g = (int) it.get_global_id(0);
            if (g >= total) return;
            if (g < rank) {
                joint_out[g] = state_buf[g];
            } else if (g < 2 * rank) {
                const int prev_tok = tok_chain[slot_i - 1];
                const size_t off = (size_t) prev_tok * (size_t) rank + (size_t) (g - rank);
                joint_out[g] = prev_emb_f32 != nullptr ? prev_emb_f32[off] : f32_from_bf16(prev_emb_bf16[off]);
            } else if (g < 2 * rank + D) {
                joint_out[g] = cur_all[(size_t) slot_i * (size_t) D + (size_t) (g - 2 * rank)];
            } else {
                joint_out[g] = ctx_vec[g - (2 * rank + D)];
            }
        });
    finish(stream, ev, "dspark_markov_joint");
}

void dspark_markov_rnn_update(const float* proj, const float* proj_b, float* state_buf, float* latent_out, int rank,
                              void* stream) {
    if (rank <= 0) return;
    constexpr int kWg = 256;
    const size_t n_groups = (size_t) ((rank + kWg - 1) / kWg);
    auto& q = queue_for(stream);
    const auto ev = q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(n_groups * kWg), sycl::range<1>(kWg)),
        [=](sycl::nd_item<1> it) DSPARK_REQD_SG {
            const int r = (int) it.get_global_id(0);
            if (r >= rank) return;
            const float p0 = proj[r] + (proj_b != nullptr ? proj_b[r] : 0.0f);
            const float p1 = proj[(size_t) rank + r] + (proj_b != nullptr ? proj_b[(size_t) rank + r] : 0.0f);
            const float p2 = proj[(size_t) 2 * (size_t) rank + r] +
                             (proj_b != nullptr ? proj_b[(size_t) 2 * (size_t) rank + r] : 0.0f);
            const float gate = 1.0f / (1.0f + sycl::native::exp(-p0));
            const float cand = sycl::tanh(sycl::clamp(p1, -15.0f, 15.0f));
            state_buf[r] = sycl::fma(gate, state_buf[r] - cand, cand);
            latent_out[r] = sycl::tanh(sycl::clamp(p2, -15.0f, 15.0f));
        });
    finish(stream, ev, "dspark_markov_rnn_update");
}

void dspark_add_bias(float* x, const float* bias, int64_t n, void* stream) {
    if (n <= 0 || bias == nullptr) return;
    auto& q = queue_for(stream);
    const auto ev = q.parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> i) { x[i] += bias[i]; });
    finish(stream, ev, "dspark_add_bias");
}

void dspark_add(const float* a, const float* b, float* out, int64_t n, void* stream) {
    if (n <= 0) return;
    auto& q = queue_for(stream);
    const auto ev = q.parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> i) { out[i] = a[i] + b[i]; });
    finish(stream, ev, "dspark_add");
}

void dspark_argmax_row(const float* logits, float* part_val, int32_t* part_idx, int32_t* out_tok, int V, void* stream) {
    if (V <= 0) return;
    constexpr int kWg = 256;
    auto& q = queue_for(stream);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh_v(kWg, h);
        sycl::local_accessor<int32_t, 1> sh_i(kWg, h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) kWg * kWg), sycl::range<1>(kWg)),
                       [=](sycl::nd_item<1> it) DSPARK_REQD_SG {
                           const int tg = (int) it.get_group(0), tid = (int) it.get_local_id(0);
                           float bv = -1e30f;
                           int32_t bi = 0;
                           for (int v = tg * kWg + tid; v < V; v += kWg * kWg) {
                               const float val = logits[v];
                               if (val > bv || (val == bv && v < bi)) {
                                   bv = val;
                                   bi = v;
                               }
                           }
                           sh_v[tid] = bv;
                           sh_i[tid] = bi;
                           sycl::group_barrier(it.get_group());
                           for (int s = kWg / 2; s > 0; s >>= 1) {
                               if (tid < s) {
                                   const float v1 = sh_v[tid + s];
                                   const int32_t i1 = sh_i[tid + s];
                                   if (v1 > sh_v[tid] || (v1 == sh_v[tid] && i1 < sh_i[tid])) {
                                       sh_v[tid] = v1;
                                       sh_i[tid] = i1;
                                   }
                               }
                               sycl::group_barrier(it.get_group());
                           }
                           if (tid == 0) {
                               part_val[tg] = sh_v[0];
                               part_idx[tg] = sh_i[0];
                           }
                       });
    });
    const auto ev = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh_v(kWg, h);
        sycl::local_accessor<int32_t, 1> sh_i(kWg, h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>(kWg), sycl::range<1>(kWg)),
                       [=](sycl::nd_item<1> it) DSPARK_REQD_SG {
                           const int tid = (int) it.get_local_id(0);
                           sh_v[tid] = part_val[tid];
                           sh_i[tid] = part_idx[tid];
                           sycl::group_barrier(it.get_group());
                           for (int s = kWg / 2; s > 0; s >>= 1) {
                               if (tid < s) {
                                   const float v1 = sh_v[tid + s];
                                   const int32_t i1 = sh_i[tid + s];
                                   if (v1 > sh_v[tid] || (v1 == sh_v[tid] && i1 < sh_i[tid])) {
                                       sh_v[tid] = v1;
                                       sh_i[tid] = i1;
                                   }
                               }
                               sycl::group_barrier(it.get_group());
                           }
                           if (tid == 0) *out_tok = sh_i[0];
                       });
    });
    finish(stream, ev, "dspark_argmax_row");
}

void dspark_argmax_prob_row(const float* logits, float* part_val, int32_t* part_idx, int32_t* out_tok, float* out_prob,
                            int V, float softcap, void* stream) {
    if (V <= 0) return;
    constexpr int kWg = 256;
    const float inv_sc = softcap > 0.0f ? (1.0f / softcap) : 0.0f;
    auto& q = queue_for(stream);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh_v(kWg, h);
        sycl::local_accessor<int32_t, 1> sh_i(kWg, h);
        sycl::local_accessor<float, 1> sh_s(kWg, h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) kWg * kWg), sycl::range<1>(kWg)),
                       [=](sycl::nd_item<1> it) DSPARK_REQD_SG {
                           const int tg = (int) it.get_group(0), tid = (int) it.get_local_id(0);
                           float bv = -1e30f;
                           int32_t bi = 0;
                           for (int v = tg * kWg + tid; v < V; v += kWg * kWg) {
                               float val = logits[v];
                               if (softcap > 0.0f) val = softcap * sycl::tanh(val * inv_sc);
                               if (val > bv || (val == bv && v < bi)) {
                                   bv = val;
                                   bi = v;
                               }
                           }
                           sh_v[tid] = bv;
                           sh_i[tid] = bi;
                           sycl::group_barrier(it.get_group());
                           for (int s = kWg / 2; s > 0; s >>= 1) {
                               if (tid < s) {
                                   const float v1 = sh_v[tid + s];
                                   const int32_t i1 = sh_i[tid + s];
                                   if (v1 > sh_v[tid] || (v1 == sh_v[tid] && i1 < sh_i[tid])) {
                                       sh_v[tid] = v1;
                                       sh_i[tid] = i1;
                                   }
                               }
                               sycl::group_barrier(it.get_group());
                           }
                           const float gmax = sh_v[0];
                           float ls = 0.0f;
                           if (gmax > -1e29f) {
                               for (int v = tg * kWg + tid; v < V; v += kWg * kWg) {
                                   float val = logits[v];
                                   if (softcap > 0.0f) val = softcap * sycl::tanh(val * inv_sc);
                                   ls += sycl::native::exp(val - gmax);
                               }
                           }
                           sh_s[tid] = ls;
                           sycl::group_barrier(it.get_group());
                           for (int s = kWg / 2; s > 0; s >>= 1) {
                               if (tid < s) sh_s[tid] += sh_s[tid + s];
                               sycl::group_barrier(it.get_group());
                           }
                           if (tid == 0) {
                               part_val[tg] = gmax;
                               part_idx[tg] = sh_i[0];
                               part_val[kWg + tg] = sh_s[0];
                           }
                       });
    });
    const auto ev = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh_v(kWg, h);
        sycl::local_accessor<int32_t, 1> sh_i(kWg, h);
        sycl::local_accessor<float, 1> sh_s(kWg, h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>(kWg), sycl::range<1>(kWg)),
                       [=](sycl::nd_item<1> it) DSPARK_REQD_SG {
                           const int tid = (int) it.get_local_id(0);
                           const float my_v = part_val[tid];
                           const int32_t my_i = part_idx[tid];
                           const float my_s = part_val[kWg + tid];
                           sh_v[tid] = my_v;
                           sh_i[tid] = my_i;
                           sycl::group_barrier(it.get_group());
                           for (int s = kWg / 2; s > 0; s >>= 1) {
                               if (tid < s) {
                                   const float v1 = sh_v[tid + s];
                                   const int32_t i1 = sh_i[tid + s];
                                   if (v1 > sh_v[tid] || (v1 == sh_v[tid] && i1 < sh_i[tid])) {
                                       sh_v[tid] = v1;
                                       sh_i[tid] = i1;
                                   }
                               }
                               sycl::group_barrier(it.get_group());
                           }
                           const float gm = sh_v[0];
                           sh_s[tid] = (my_v > -1e29f) ? (my_s * sycl::native::exp(my_v - gm)) : 0.0f;
                           sycl::group_barrier(it.get_group());
                           for (int s = kWg / 2; s > 0; s >>= 1) {
                               if (tid < s) sh_s[tid] += sh_s[tid + s];
                               sycl::group_barrier(it.get_group());
                           }
                           if (tid == 0) {
                               *out_tok = sh_i[0];
                               if (out_prob != nullptr) *out_prob = sh_s[0] > 0.0f ? (1.0f / sh_s[0]) : 0.0f;
                           }
                       });
    });
    finish(stream, ev, "dspark_argmax_prob_row");
}

}  // namespace strata::kernels

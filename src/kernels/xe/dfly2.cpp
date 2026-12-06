// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/kernels/xe/dfly2.cpp - see include/strata/kernels/dfly2.hpp.
#define STRATA_DEVICE_ARCH_TAG_TU xe_dfly2
#include "strata/kernels/dfly2.hpp"

#include "strata/core/runtime.hpp"
#include "strata/kernels/device_arch_tag.hpp"
#include "strata/kernels/q8_act.hpp"
#include "strata/kernels/qsa.hpp"

#include <sycl/sycl.hpp>

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace strata::kernels {
namespace {

sycl::queue& Q(void* stream) { return core::Runtime::get().stream(stream); }

}  // namespace

void dfly2_rope_table_cpu(const int32_t* pos, int rows, int rotary_dim, double theta, float* table) {
    if (rows <= 0 || rotary_dim <= 0 || (rotary_dim & 1) != 0 || !pos || !table)
        throw std::invalid_argument("dfly2_rope_table_cpu: invalid arguments");
    const int half = rotary_dim / 2;
    for (int r = 0; r < rows; ++r) {
        const double p = (double) pos[r];
        float* c = table + (size_t) r * 2 * half;
        float* s = c + half;
        for (int i = 0; i < half; ++i) {
            const double inv = std::pow(theta, -2.0 * (double) i / (double) rotary_dim);
            const double ang = p * inv;
            c[i] = (float) std::cos(ang);
            s[i] = (float) std::sin(ang);
        }
    }
}

void dfly2_init_block(const float* anchor_emb, const float* fused, const float* gate, const float* mask_emb,
                      float* h, int hidden, int block_size, void* stream) {
    if (!anchor_emb || !fused || !gate || !mask_emb || !h || hidden <= 0 || block_size < 1)
        throw std::invalid_argument("dfly2_init_block: invalid arguments");
    auto& q = Q(stream);
    const size_t n = (size_t) block_size * (size_t) hidden;
    const size_t wg = 256;
    const size_t global = ((n + wg - 1) / wg) * wg;
    auto e = q.parallel_for(sycl::nd_range<1>(global, wg), [=](sycl::nd_item<1> it) {
        const size_t idx = it.get_global_id(0);
        if (idx >= n) return;
        const int r = (int) (idx / (size_t) hidden);
        const int d = (int) (idx % (size_t) hidden);
        if (r == 0) {
            h[idx] = sycl::fma(fused[d], gate[d], anchor_emb[d]);
        } else {
            h[idx] = mask_emb[d];
        }
    });
    if (!stream) core::Runtime::get().wait(e, "dfly2_init_block");
}

void dfly2_init_block_rms_quant(const float* anchor_emb, const float* fused, const float* gate, const float* mask_emb,
                                const float* gamma, float* h, float* out_f32, void* xq, float* xd,
                                int block_size, int hidden, float eps, void* stream) {
    if (!anchor_emb || !fused || !gate || !mask_emb || !gamma || !h || block_size < 1 || hidden <= 0 ||
        (hidden % 32) != 0)
        throw std::invalid_argument("dfly2_init_block_rms_quant: invalid arguments");
    auto& q = Q(stream);
    int8_t* xqi = static_cast<int8_t*>(xq);
    const int n_blks = hidden / 32;
    auto e = q.submit([&](sycl::handler& hd) {
        sycl::local_accessor<float, 1> red(8, hd);
        hd.parallel_for(
            sycl::nd_range<1>((size_t) block_size * 256, 256),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                const sycl::sub_group sg = it.get_sub_group();
                const int col = (int) it.get_group(0);
                const int tid = (int) it.get_local_id(0);
                const int warp = tid >> 5;
                const int lane = tid & 31;
                float* hr = h + (size_t) col * (size_t) hidden;
                float ss = 0.0f;
                for (int i = tid; i < hidden; i += 256) {
                    const float v = (col == 0) ? sycl::fma(fused[i], gate[i], anchor_emb[i]) : mask_emb[i];
                    hr[i] = v;
                    ss += v * v;
                }
                for (int o = 16; o > 0; o >>= 1) ss += sycl::permute_group_by_xor(sg, ss, (unsigned) o);
                if (lane == 0) red[warp] = ss;
                sycl::group_barrier(it.get_group());
                float tot = 0.0f;
#pragma unroll
                for (int w = 0; w < 8; ++w) tot += red[w];
                const float scale = sycl::rsqrt(tot / (float) hidden + eps);
                for (int blk = warp; blk < n_blks; blk += 8) {
                    const int i = blk * 32 + lane;
                    const float nv = hr[i] * scale * gamma[i];
                    if (out_f32 != nullptr) out_f32[(size_t) col * (size_t) hidden + (size_t) i] = nv;
                    if (xqi != nullptr && xd != nullptr) {
                        float amax = sycl::fabs(nv);
                        for (int o = 16; o > 0; o >>= 1)
                            amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, (unsigned) o));
                        const float sc = amax / 127.0f;
                        const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
                        xqi[(size_t) col * (size_t) hidden + (size_t) blk * 32 + (size_t) lane] =
                            (int8_t) (int) sycl::rint(nv * inv);
                        if (lane == 0) xd[(size_t) col * (size_t) n_blks + (size_t) blk] = sc;
                    }
                }
            });
    });
    if (!stream) core::Runtime::get().wait(e, "dfly2_init_block_rms_quant");
}

void dfly2_head_norm_rope(const float* x, const float* gamma, const float* rope_table, float* out,
                          int rows, int n_heads, int head_dim, int rotary_dim, float eps, void* stream) {
    if (!x || !gamma || !rope_table || !out || rows <= 0 || n_heads <= 0 || head_dim <= 0 ||
        head_dim > 256 || (head_dim & 1) != 0 || rotary_dim <= 0 || rotary_dim > head_dim || (rotary_dim & 1) != 0)
        throw std::invalid_argument("dfly2_head_norm_rope: invalid arguments");
    auto& q = Q(stream);
    const int half = rotary_dim / 2;
    const size_t total_heads = (size_t) rows * (size_t) n_heads;
    const size_t wg = (size_t) head_dim;
    auto e = q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> smem(sycl::range<1>((size_t) head_dim), cgh);
        cgh.parallel_for(sycl::nd_range<2>({total_heads, wg}, {1, wg}), [=](sycl::nd_item<2> it) {
            const size_t rh = it.get_group(0);
            const int d = (int) it.get_local_id(1);
            const int r = (int) (rh / (size_t) n_heads);
            const size_t base = rh * (size_t) head_dim;
            const float xv = x[base + (size_t) d];
            const float ss = sycl::reduce_over_group(it.get_group(), xv * xv, sycl::plus<float>());
            const float inv = sycl::rsqrt(ss / (float) head_dim + eps);
            const float nv = xv * inv * gamma[d];
            smem[d] = nv;
            sycl::group_barrier(it.get_group());
            if (d < rotary_dim) {
                const float* cos_r = rope_table + (size_t) r * (size_t) rotary_dim;
                const float* sin_r = cos_r + half;
                const int j = d < half ? d : d - half;
                const float c = cos_r[j];
                const float s = sin_r[j];
                const float a = smem[j];
                const float b = smem[j + half];
                out[base + (size_t) d] = d < half ? (a * c - b * s) : (b * c + a * s);
            } else {
                out[base + (size_t) d] = nv;
            }
        });
    });
    if (!stream) core::Runtime::get().wait(e, "dfly2_head_norm_rope");
}

void dfly2_qk_norm_rope_split(const float* q_src, int q_head_stride, const float* q_gamma, float* q_out,
                              const float* k_in, const float* k_gamma, float* k_out,
                              const float* rope_table, int rows, int n_head, int n_kv,
                              int head_dim, int rotary_dim, float eps, void* stream) {
    if (!q_src || !q_gamma || !q_out || !k_in || !k_gamma || !k_out || !rope_table || rows <= 0 || n_head <= 0 ||
        n_kv <= 0 || q_head_stride < head_dim || head_dim <= 0 || head_dim > 256 || (head_dim & 1) != 0 ||
        rotary_dim <= 0 || rotary_dim > head_dim || (rotary_dim & 1) != 0)
        throw std::invalid_argument("dfly2_qk_norm_rope_split: invalid arguments");
    auto& q = Q(stream);
    const int half = rotary_dim / 2;
    const int tot_h = n_head + n_kv;
    const size_t total_groups = (size_t) rows * (size_t) tot_h;
    const size_t wg = (size_t) head_dim;
    auto e = q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> smem(sycl::range<1>((size_t) head_dim), cgh);
        cgh.parallel_for(sycl::nd_range<2>({total_groups, wg}, {1, wg}), [=](sycl::nd_item<2> it) {
            const size_t gid = it.get_group(0);
            const int d = (int) it.get_local_id(1);
            const int r = (int) (gid / (size_t) tot_h);
            const int h = (int) (gid % (size_t) tot_h);
            const bool is_q = h < n_head;
            const int hi = is_q ? h : (h - n_head);
            const float* src = is_q
                                   ? q_src + ((size_t) r * (size_t) n_head + (size_t) hi) * (size_t) q_head_stride
                                   : k_in + ((size_t) r * (size_t) n_kv + (size_t) hi) * (size_t) head_dim;
            float* dst = is_q
                             ? q_out + ((size_t) r * (size_t) n_head + (size_t) hi) * (size_t) head_dim
                             : k_out + ((size_t) r * (size_t) n_kv + (size_t) hi) * (size_t) head_dim;
            const float* gamma = is_q ? q_gamma : k_gamma;
            const float xv = src[d];
            const float ss = sycl::reduce_over_group(it.get_group(), xv * xv, sycl::plus<float>());
            const float inv = sycl::rsqrt(ss / (float) head_dim + eps);
            const float nv = xv * inv * gamma[d];
            smem[d] = nv;
            sycl::group_barrier(it.get_group());
            if (d < rotary_dim) {
                const float* cos_r = rope_table + (size_t) r * (size_t) rotary_dim;
                const float* sin_r = cos_r + half;
                const int j = d < half ? d : d - half;
                const float c = cos_r[j];
                const float s = sin_r[j];
                const float a = smem[j];
                const float b = smem[j + half];
                dst[d] = d < half ? (a * c - b * s) : (b * c + a * s);
            } else {
                dst[d] = nv;
            }
        });
    });
    if (!stream) core::Runtime::get().wait(e, "dfly2_qk_norm_rope_split");
}

void dfly2_dual_rms_quant(const float* a, const float* gamma_a, const float* b, const float* gamma_b,
                          float* cat, void* xq, float* xd, int n, float eps, void* stream) {
    if (!a || !gamma_a || !b || !gamma_b || !cat || n <= 0 || (n % 32) != 0)
        throw std::invalid_argument("dfly2_dual_rms_quant: invalid arguments");
    auto& q = Q(stream);
    int8_t* xqi = static_cast<int8_t*>(xq);
    const int n_blks = n / 32;
    auto e = q.submit([&](sycl::handler& hd) {
        sycl::local_accessor<float, 1> red(8, hd);
        hd.parallel_for(sycl::nd_range<1>((size_t) 2 * 256, 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int half_id = (int) it.get_group(0);   // 0 = a -> cat[0..n), 1 = b -> cat[n..2n)
            const int tid = (int) it.get_local_id(0);
            const int warp = tid >> 5;
            const int lane = tid & 31;
            const float* src = half_id == 0 ? a : b;
            const float* gam = half_id == 0 ? gamma_a : gamma_b;
            const int base = half_id * n;
            const int blk_base = half_id * n_blks;

            float ss = 0.0f;
            for (int i = tid; i < n; i += 256) {
                const float v = src[i];
                ss += v * v;
            }
            for (int o = 16; o > 0; o >>= 1) ss += sycl::permute_group_by_xor(sg, ss, (unsigned) o);
            if (lane == 0) red[warp] = ss;
            sycl::group_barrier(it.get_group());
            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) tot += red[w];
            const float scale = sycl::rsqrt(tot / (float) n + eps);

            for (int blk = warp; blk < n_blks; blk += 8) {
                const int i = blk * 32 + lane;
                const float v = src[i] * scale * gam[i];
                cat[base + i] = v;
                if (xqi != nullptr && xd != nullptr) {
                    float amax = sycl::fabs(v);
                    for (int o = 16; o > 0; o >>= 1)
                        amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, (unsigned) o));
                    const float d = amax / 127.0f;
                    const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
                    xqi[(size_t) (blk_base + blk) * 32 + (size_t) lane] = (int8_t) (int) sycl::rint(v * inv);
                    if (lane == 0) xd[blk_base + blk] = d;
                }
            }
        });
    });
    if (!stream) core::Runtime::get().wait(e, "dfly2_dual_rms_quant");
}

void dfly2_add3_q8_1(float* dst, const float* a, const float* b, void* x_q8_1, int64_t n, void* stream) {
    if (n <= 0) return;
    if (!dst || !a || !b || (x_q8_1 != nullptr && (n % 32) != 0))
        throw std::invalid_argument("dfly2_add3_q8_1: invalid arguments");
    auto& q = Q(stream);
    if (x_q8_1 == nullptr) {
        const size_t count = (size_t) n;
        const size_t wg = 256;
        const size_t global = ((count + wg - 1) / wg) * wg;
        auto e = q.parallel_for(sycl::nd_range<1>(global, wg), [=](sycl::nd_item<1> it) {
            const size_t i = it.get_global_id(0);
            if (i >= count) return;
            dst[i] = dst[i] + a[i] + b[i];
        });
        if (!stream) core::Runtime::get().wait(e, "dfly2_add3_q8_1");
        return;
    }
    auto* xq = static_cast<uint8_t*>(x_q8_1);
    const size_t n_blks = (size_t) (n / 32);
    const size_t wg = 256;
    const size_t groups = (n_blks + 7) / 8;
    auto e = q.parallel_for(
        sycl::nd_range<1>(groups * wg, wg),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const size_t blk = it.get_group(0) * 8 + (size_t) sg.get_group_linear_id();
            if (blk >= n_blks) return;
            const int lane = (int) sg.get_local_linear_id();
            const size_t i = blk * 32 + (size_t) lane;
            const float v = dst[i] + a[i] + b[i];
            dst[i] = v;
            q8act::q8_1_block<q8act::Ggml>(sg, v, xq + blk * 36, lane);
        });
    if (!stream) core::Runtime::get().wait(e, "dfly2_add3_q8_1");
}

void dfly2_block_attn_merge_gate_quant(const float* q_in, const float* k_d, const float* v_d,
                                       const float* o_ctx, const float* m_ctx, const float* l_ctx,
                                       const float* q_full, float* out_f32, void* xq, float* xd,
                                       int block_size, int n_head, int n_head_kv, int head_dim, float scale,
                                       void* stream) {
    if (!q_in || !k_d || !v_d || !o_ctx || !m_ctx || !l_ctx || !q_full || block_size <= 0 || block_size > 16 ||
        n_head <= 0 || n_head_kv <= 0 || (n_head % n_head_kv) != 0 || head_dim <= 0 || (head_dim % 32) != 0 ||
        head_dim > 256)
        throw std::invalid_argument("dfly2_block_attn_merge_gate_quant: invalid arguments");
    auto& q = Q(stream);
    int8_t* xqi = static_cast<int8_t*>(xq);
    const int kv_group = n_head / n_head_kv;
    const size_t nq = (size_t) block_size;
    const size_t nh = (size_t) n_head;
    const size_t hd = (size_t) head_dim;
    const size_t K = nh * hd;
    const size_t K_blks = K / 32;
    const size_t hd_blks = hd / 32;
    auto e = q.parallel_for(
        sycl::nd_range<2>({nq, nh * hd}, {1, hd}),
        [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
            const size_t y = it.get_group(0);
            const size_t h = it.get_group(1);
            const size_t d = it.get_local_id(1);
            const int kvh = (int) h / kv_group;
            const size_t mh = y * nh + h;
            const size_t off = mh * hd + d;
            const float qv = q_in[off];

            float scores[16];
            float mb = -FLT_MAX;
            for (int j = 0; j < block_size; ++j) {
                const size_t k_off = ((size_t) j * (size_t) n_head_kv + (size_t) kvh) * hd + d;
                const float dot = sycl::reduce_over_group(it.get_group(), qv * k_d[k_off], sycl::plus<float>());
                const float sc = dot * scale;
                scores[j] = sc;
                mb = sycl::fmax(mb, sc);
            }
            float lb = 0.0f;
            float ob = 0.0f;
            for (int j = 0; j < block_size; ++j) {
                const float w = sycl::native::exp(scores[j] - mb);
                lb += w;
                const size_t v_off = ((size_t) j * (size_t) n_head_kv + (size_t) kvh) * hd + d;
                ob = sycl::fma(w, v_d[v_off], ob);
            }

            const float ma = m_ctx[mh];
            const bool va = ma > -FLT_MAX;
            const bool vb = mb > -FLT_MAX;
            float val = 0.0f;
            if (va || vb) {
                const float M = va && vb ? sycl::fmax(ma, mb) : (va ? ma : mb);
                const float wa = va ? sycl::native::exp(ma - M) : 0.0f;
                const float wb = vb ? sycl::native::exp(mb - M) : 0.0f;
                const float L = sycl::fma(l_ctx[mh], wa, lb * wb);
                const float acc = sycl::fma(o_ctx[off], wa, ob * wb);
                const float attn = L > 0.0f ? acc / L : 0.0f;
                const float raw_g = q_full[mh * 2 * hd + hd + d];
                const float sig = 1.0f / (1.0f + sycl::exp(-raw_g));
                val = attn * sig;
            }
            if (out_f32 != nullptr) out_f32[off] = val;
            if (xqi != nullptr && xd != nullptr) {
                const sycl::sub_group sg = it.get_sub_group();
                const int lane = (int) sg.get_local_linear_id();
                float amax = sycl::fabs(val);
                for (int o = 16; o > 0; o >>= 1)
                    amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, (unsigned) o));
                const float sc = amax / 127.0f;
                const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
                const size_t blk = h * hd_blks + (d >> 5);
                xqi[y * K + blk * 32 + (size_t) lane] = (int8_t) (int) sycl::rint(val * inv);
                if (lane == 0) xd[y * K_blks + blk] = sc;
            }
        });
    if (!stream) core::Runtime::get().wait(e, "dfly2_block_attn_merge_gate_quant");
}

void dfly2_add_rms_quant(float* h, const float* delta, const float* gamma, float* out_f32,
                         void* xq, float* xd, int rows, int n, float eps, void* stream) {
    if (!h || !delta || !gamma || rows <= 0 || n <= 0 || (n % 32) != 0)
        throw std::invalid_argument("dfly2_add_rms_quant: invalid arguments");
    auto& q = Q(stream);
    int8_t* xqi = static_cast<int8_t*>(xq);
    const int n_blks = n / 32;
    auto e = q.submit([&](sycl::handler& hd) {
        sycl::local_accessor<float, 1> red(8, hd);
        hd.parallel_for(
            sycl::nd_range<1>((size_t) rows * 256, 256),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                const sycl::sub_group sg = it.get_sub_group();
                const int col = (int) it.get_group(0);
                const int tid = (int) it.get_local_id(0);
                const int warp = tid >> 5;
                const int lane = tid & 31;
                float* hr = h + (size_t) col * (size_t) n;
                const float* dr = delta + (size_t) col * (size_t) n;
                float ss = 0.0f;
                for (int i = tid; i < n; i += 256) {
                    const float v = hr[i] + dr[i];
                    hr[i] = v;
                    ss += v * v;
                }
                for (int o = 16; o > 0; o >>= 1) ss += sycl::permute_group_by_xor(sg, ss, (unsigned) o);
                if (lane == 0) red[warp] = ss;
                sycl::group_barrier(it.get_group());
                float tot = 0.0f;
#pragma unroll
                for (int w = 0; w < 8; ++w) tot += red[w];
                const float scale = sycl::rsqrt(tot / (float) n + eps);
                for (int blk = warp; blk < n_blks; blk += 8) {
                    const int i = blk * 32 + lane;
                    const float nv = hr[i] * scale * gamma[i];
                    if (out_f32 != nullptr) out_f32[(size_t) col * (size_t) n + (size_t) i] = nv;
                    if (xqi != nullptr && xd != nullptr) {
                        float amax = sycl::fabs(nv);
                        for (int o = 16; o > 0; o >>= 1)
                            amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, (unsigned) o));
                        const float sc = amax / 127.0f;
                        const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
                        xqi[(size_t) col * (size_t) n + (size_t) blk * 32 + (size_t) lane] =
                            (int8_t) (int) sycl::rint(nv * inv);
                        if (lane == 0) xd[(size_t) col * (size_t) n_blks + (size_t) blk] = sc;
                    }
                }
            });
    });
    if (!stream) core::Runtime::get().wait(e, "dfly2_add_rms_quant");
}

void dfly2_stage_inputs(const float* prev_hidden_src, float* prev_hidden_dst, int hidden,
                        const int32_t* step_src, int32_t* step_dst,
                        const int32_t* const* sel_srcs, int32_t* sel_dst, int n_layers, int64_t cap,
                        int32_t anchor_tok, int32_t* d_tok0, void* stream,
                        const float* rope_inv_freq, float* rope_dst,
                        int32_t rope_pos0, int block_size, int rotary_dim) {
    if (!prev_hidden_src || !prev_hidden_dst || hidden <= 0 || !step_src || !step_dst || !sel_srcs || !sel_dst ||
        n_layers < 1 || n_layers > 8 || cap <= 0)
        throw std::invalid_argument("dfly2_stage_inputs: invalid arguments");
    struct SelPtrs {
        const int32_t* p[8];
    } sp{};
    for (int i = 0; i < n_layers; ++i) sp.p[i] = sel_srcs[i];
    auto& q = Q(stream);
    const size_t n_h = (size_t) hidden;
    const size_t n_s = (size_t) kStepCount;
    const size_t n_sel = (size_t) n_layers * (size_t) cap;
    const size_t half = (rotary_dim > 0 && (rotary_dim & 1) == 0) ? (size_t) (rotary_dim / 2) : 0;
    const size_t n_rope =
        (rope_inv_freq != nullptr && rope_dst != nullptr && block_size > 0 && half > 0)
            ? (size_t) block_size * half
            : 0;
    const size_t total = n_h + n_s + n_sel + n_rope;
    const size_t wg = 256;
    const size_t global = ((total + wg - 1) / wg) * wg;
    auto e = q.parallel_for(sycl::nd_range<1>(global, wg), [=](sycl::nd_item<1> it) {
        const size_t idx = it.get_global_id(0);
        if (idx >= total) return;
        if (idx == 0 && d_tok0 != nullptr) *d_tok0 = anchor_tok;
        if (idx < n_h) {
            prev_hidden_dst[idx] = prev_hidden_src[idx];
        } else if (idx < n_h + n_s) {
            const size_t j = idx - n_h;
            step_dst[j] = step_src[j];
        } else if (idx < n_h + n_s + n_sel) {
            const size_t k = idx - (n_h + n_s);
            const size_t li = k / (size_t) cap;
            const size_t j = k - li * (size_t) cap;
            sel_dst[k] = sp.p[li][j];
        } else {
            const size_t ridx = idx - (n_h + n_s + n_sel);
            const size_t r = ridx / half;
            const size_t i = ridx - r * half;
            const float ang = (float) (rope_pos0 + (int32_t) r) * rope_inv_freq[i];
            const size_t base = r * (size_t) rotary_dim;
            rope_dst[base + i] = sycl::cos(ang);
            rope_dst[base + half + i] = sycl::sin(ang);
        }
    });
    if (!stream) core::Runtime::get().wait(e, "dfly2_stage_inputs");
}

void dfly2_broadcast_qsa_sel(const int32_t* src_ids, const int32_t* src_step, int32_t* dst_ids, int32_t* dst_steps,
                             int64_t cap, int n_rows, void* stream) {
    if (!src_ids || !src_step || !dst_ids || !dst_steps || cap <= 0 || n_rows <= 0)
        throw std::invalid_argument("dfly2_broadcast_qsa_sel: invalid arguments");
    auto& q = Q(stream);
    const size_t n_ids = (size_t) n_rows * (size_t) cap;
    const size_t n_steps = (size_t) n_rows * (size_t) kStepCount;
    const size_t total = n_ids + n_steps;
    const size_t wg = 256;
    const size_t global = ((total + wg - 1) / wg) * wg;
    auto e = q.parallel_for(sycl::nd_range<1>(global, wg), [=](sycl::nd_item<1> it) {
        const size_t idx = it.get_global_id(0);
        if (idx >= total) return;
        if (idx < n_ids) {
            dst_ids[idx] = src_ids[idx % (size_t) cap];
        } else {
            const size_t sidx = idx - n_ids;
            dst_steps[sidx] = src_step[sidx % (size_t) kStepCount];
        }
    });
    if (!stream) core::Runtime::get().wait(e, "dfly2_broadcast_qsa_sel");
}

void dfly2_attentive_block_gated_quant(const float* q_in, const float* blk_k, const float* blk_v,
                                       const float* block_rel_bias, const float* block_sink,
                                       const float* cat_in, const uint16_t* block_gate_w, int gate_dim,
                                       const float* block_gate_bias, const float* ctx_out,
                                       float* out_f32, void* xq, float* xd,
                                       int slot_idx, int n_head, int n_head_kv, int head_dim,
                                       int max_block_slots, float scale, void* stream,
                                       const float* cat_hi) {
    if (!q_in || !blk_k || !blk_v || !block_rel_bias || !block_sink || !cat_in || !block_gate_w || gate_dim <= 0 ||
        !block_gate_bias || !ctx_out || slot_idx < 0 || slot_idx >= max_block_slots || max_block_slots > 16 ||
        n_head <= 0 || n_head_kv <= 0 || (n_head % n_head_kv) != 0 || head_dim <= 0 || (head_dim % 32) != 0 ||
        head_dim > 256 || (cat_hi != nullptr && (gate_dim & 1) != 0))
        throw std::invalid_argument("dfly2_attentive_block_gated_quant: invalid arguments");
    auto& q = Q(stream);
    int8_t* xqi = static_cast<int8_t*>(xq);
    const int kv_group = n_head / n_head_kv;
    const int half_g = gate_dim / 2;
    const size_t nh = (size_t) n_head;
    const size_t hd = (size_t) head_dim;
    const size_t hd_blks = hd / 32;
    auto e = q.parallel_for(
        sycl::nd_range<1>(nh * hd, hd),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int h = (int) it.get_group(0);
            const int d = (int) it.get_local_id(0);
            const int kvh = h / kv_group;
            const size_t q_base = (size_t) h * hd;
            const float qv = q_in[q_base + (size_t) d];

            // Fused BF16 dot product for block_gate_raw[h] = dot(cat, block_gate_w[h])
            float g_acc = 0.0f;
            const uint16_t* gw = block_gate_w + (size_t) h * (size_t) gate_dim;
            for (int k = d; k < gate_dim; k += head_dim) {
                const float wf = sycl::bit_cast<float>((uint32_t) gw[k] << 16);
                const float cv = (cat_hi != nullptr && k >= half_g) ? cat_hi[k - half_g] : cat_in[k];
                g_acc = sycl::fma(cv, wf, g_acc);
            }
            const float gate_raw = sycl::reduce_over_group(it.get_group(), g_acc, sycl::plus<float>());

            float logits[16];
            const float sink = block_sink[h];
            float m = sink;
            for (int j = 0; j <= slot_idx; ++j) {
                const size_t k_off = ((size_t) j * (size_t) n_head_kv + (size_t) kvh) * hd + (size_t) d;
                const float dot = sycl::reduce_over_group(it.get_group(), qv * blk_k[k_off], sycl::plus<float>());
                const int back = slot_idx - j;
                const float lg = dot * scale + block_rel_bias[(size_t) h * (size_t) max_block_slots + (size_t) back];
                logits[j] = lg;
                m = sycl::fmax(m, lg);
            }

            float denom = sycl::exp(sink - m);
            for (int j = 0; j <= slot_idx; ++j) {
                denom += sycl::exp(logits[j] - m);
            }

            float read = 0.0f;
            const float inv_denom = denom > 0.0f ? 1.0f / denom : 0.0f;
            for (int j = 0; j <= slot_idx; ++j) {
                const float p = sycl::exp(logits[j] - m) * inv_denom;
                const size_t v_off = ((size_t) j * (size_t) n_head_kv + (size_t) kvh) * hd + (size_t) d;
                read = sycl::fma(p, blk_v[v_off], read);
            }

            const float gate =
                sycl::tanh(gate_raw + block_gate_bias[(size_t) h * (size_t) max_block_slots + (size_t) slot_idx]);
            const float val = sycl::fma(read, gate, ctx_out[q_base + (size_t) d]);
            if (out_f32 != nullptr) out_f32[q_base + (size_t) d] = val;
            if (xqi != nullptr && xd != nullptr) {
                const sycl::sub_group sg = it.get_sub_group();
                const int lane = (int) sg.get_local_linear_id();
                float amax = sycl::fabs(val);
                for (int o = 16; o > 0; o >>= 1)
                    amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, (unsigned) o));
                const float sc = amax / 127.0f;
                const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
                const size_t blk = (size_t) h * hd_blks + (size_t) (d >> 5);
                xqi[blk * 32 + (size_t) lane] = (int8_t) (int) sycl::rint(val * inv);
                if (lane == 0) xd[blk] = sc;
            }
        });
    if (!stream) core::Runtime::get().wait(e, "dfly2_attentive_block_gated_quant");
}

void dfly2_hc_combine_slot(const float* gate_h, const float* up_h, const float* q_h, const float* k_h,
                           const float* v_h, float* gate_e, float* up_e, float* q_e, float* k_e, float* v_e,
                           const float* k0_h, const float* v0_h, float* k0_out, float* v0_out,
                           float* glu_out, void* xq, float* xd,
                           int hc_inter, int q_dim, int kv_dim, void* stream) {
    if (!gate_h || !up_h || !q_h || !k_h || !v_h || !gate_e || !up_e || !q_e || !k_e || !v_e ||
        hc_inter <= 0 || (hc_inter % 32) != 0 || q_dim <= 0 || (q_dim % 32) != 0 || kv_dim <= 0 || (kv_dim % 32) != 0)
        throw std::invalid_argument("dfly2_hc_combine_slot: invalid arguments");
    auto& q = Q(stream);
    int8_t* xqi = static_cast<int8_t*>(xq);
    const int n_glu_blks = hc_inter / 32;
    const int n_q_blks = q_dim / 32;
    const int n_kv_blks = kv_dim / 32;
    const int tot_blks = n_glu_blks + n_q_blks + n_kv_blks;
    const size_t groups = (size_t) ((tot_blks + 7) / 8);
    auto e = q.parallel_for(
        sycl::nd_range<1>(groups * 256, 256),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int blk = (int) it.get_group(0) * 8 + (int) (it.get_local_id(0) >> 5);
            const int lane = (int) sg.get_local_linear_id();
            if (blk >= tot_blks) return;
            if (blk < n_glu_blks) {
                const int i = blk * 32 + lane;
                const float g = gate_e[i] + gate_h[i];
                const float u = up_e[i] + up_h[i];
                const float val = (g / (1.0f + sycl::exp(-g))) * u;
                if (glu_out != nullptr) glu_out[i] = val;
                if (xqi != nullptr && xd != nullptr) {
                    float amax = sycl::fabs(val);
                    for (int o = 16; o > 0; o >>= 1)
                        amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, (unsigned) o));
                    const float sc = amax / 127.0f;
                    const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
                    xqi[i] = (int8_t) (int) sycl::rint(val * inv);
                    if (lane == 0) xd[blk] = sc;
                }
            } else if (blk < n_glu_blks + n_q_blks) {
                const int i = (blk - n_glu_blks) * 32 + lane;
                q_e[i] += q_h[i];
            } else {
                const int i = (blk - n_glu_blks - n_q_blks) * 32 + lane;
                const float ke = k_e[i];
                const float ve = v_e[i];
                if (k0_out != nullptr && v0_out != nullptr && k0_h != nullptr && v0_h != nullptr) {
                    k0_out[i] = ke + k0_h[i];
                    v0_out[i] = ve + v0_h[i];
                }
                k_e[i] = ke + k_h[i];
                v_e[i] = ve + v_h[i];
            }
        });
    if (!stream) core::Runtime::get().wait(e, "dfly2_hc_combine_slot");
}

void dfly2_swiglu(const float* gate, const float* up, float* out, int64_t n, void* stream) {
    if (n <= 0) return;
    if (!gate || !up || !out) throw std::invalid_argument("dfly2_swiglu: invalid arguments");
    auto& q = Q(stream);
    const size_t count = (size_t) n;
    const size_t wg = 256;
    const size_t global = ((count + wg - 1) / wg) * wg;
    auto e = q.parallel_for(sycl::nd_range<1>(global, wg), [=](sycl::nd_item<1> it) {
        const size_t i = it.get_global_id(0);
        if (i >= count) return;
        const float g = gate[i];
        const float sig = 1.0f / (1.0f + sycl::native::exp(-g));
        out[i] = (g * sig) * up[i];
    });
    if (!stream) core::Runtime::get().wait(e, "dfly2_swiglu");
}

}  // namespace strata::kernels

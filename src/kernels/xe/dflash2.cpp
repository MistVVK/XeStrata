// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 ruc1j
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/kernels/xe/dflash2.cpp - see include/strata/kernels/dflash2.hpp.  Written for XeStrata's SYCL runtime (the
// upstream CUDA / HIP kernels are not copied): sub-group reductions, local tiles, dp4a through xe::dp4a.  The tiled
// weight layout is the DF2P pack's (df2_q4_tile / df2_q8_tile make it at load): a group of 8 rows is one unit; per
// 512 values of the reduction axis (a "step", 16 blocks) the group stores the 8 rows one after the other, a lane
// (block * 2 + half) takes 16 values.  The fp16 block scales follow in the same tile order.
#define STRATA_DEVICE_ARCH_TAG_TU xe_dflash2
#include "strata/kernels/dflash2.hpp"
#include "xe_shuffle.hpp"

#include "strata/core/per_device.hpp"
#include "strata/core/runtime.hpp"
#include "strata/core/timed_choice.hpp"
#include "strata/kernels/device_arch_tag.hpp"
#include "strata/kernels/matrix_report.hpp"
#include "strata/platform/env.hpp"
#include "amd_wmma.hpp"
#include "cuda_intrinsics.hpp"
#include "device_caps.hpp"
#include "device_target.hpp"
#include "nv_mma.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace strata::kernels {
namespace {

namespace xe = strata::kernels::xe;
using sycl::nd_item;

// DFlash2 has 8 KV heads, 4 queries per head and a 128-wide head.
// Its per-head and per-row tile indices below fit in int.
constexpr int HD = kDf2Hd;
constexpr int WARP = 32;
core::TimedCache<sycl::device, int, bool> g_gemm_warmed;
#define DF2_SG32 [[sycl::reqd_sub_group_size(32)]]

sycl::queue& Q(void* stream) { return core::Runtime::get().stream(stream); }

inline float bf16f(uint16_t h) { return sycl::bit_cast<float>((uint32_t) h << 16); }
inline float xorf(const sycl::sub_group& sg, float v, int o) { return strata_shfl_xor(sg, v, (unsigned) o); }
inline int xori(const sycl::sub_group& sg, int v, int o) { return strata_shfl_xor(sg, v, (unsigned) o); }

// one 32-value block of one row to the planar activation layout (a sub-group: lane = element)
inline void quant_block(const sycl::sub_group& sg, float v, int blk, int col, int K, int8_t* xq, float* xd) {
    const int lane = (int) sg.get_local_linear_id();
    float amax = sycl::fabs(v);
    for (int o = 16; o > 0; o >>= 1) amax = sycl::fmax(amax, xorf(sg, amax, o));
    const float d = amax / 127.0f;
    const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    const int q = (int) sycl::rint(v * inv);
    xq[(size_t) col * K + (size_t) blk * 32 + lane] = (int8_t) q;
    if (lane == 0) xd[(size_t) col * (K / 32) + blk] = d;
}

// the sum of squares of one (row, head)'s 128 values across the 4 sub-groups of a 128-wide work-group
inline float head_ss(const nd_item<2>& it, const sycl::local_accessor<float, 1>& red, float x) {
    const sycl::sub_group sg = it.get_sub_group();
    const int d = (int) it.get_local_id(1);
    float ss = x * x;
    for (int o = 16; o > 0; o >>= 1) ss += xorf(sg, ss, o);
    if ((d & 31) == 0) red[d >> 5] = ss;
    sycl::group_barrier(it.get_group());
    return red[0] + red[1] + red[2] + red[3];
}


}  // namespace

void df2_conv(const float* x, const float* dyn, int dyn_stride, const float* base, const float* resid, float* out,
              int rows, int H, int group, void* stream) {
    const int n = rows * H;
    Q(stream).parallel_for(sycl::nd_range<1>((size_t) ((n + 255) / 256) * 256, 256), [=](nd_item<1> it) {
        const int i = (int) it.get_global_id(0);
        if (i >= n) return;
        const int b = i / H, c = i % H;
        const int groups = H / group;
        float acc = 0.0f;
#pragma unroll
        for (int o = 0; o < 2; ++o) {
            if (b - o < 0) continue;
            const float k = base[o * H + c] + dyn[(size_t) b * dyn_stride + (size_t) o * groups + c / group];
            acc = sycl::fma(k, x[(size_t) (b - o) * H + c], acc);
        }
        out[i] = resid ? resid[i] + acc : acc;
    });
}

void df2_rope_table_cpu(const int32_t* pos, int rows, float theta, float* table) {
    const double two_pi = 6.283185307179586476925286766559;
    for (int i = 0; i < 64; ++i) {
        const double inv = std::pow((double) theta, -(double) (2 * i) / (double) HD);
        for (int r = 0; r < rows; ++r) {
            double ang = (double) pos[r] * inv;
            ang -= two_pi * std::nearbyint(ang / two_pi);   // [-pi, pi]
            table[(r * 2 + 0) * 64 + i] = (float) std::cos((float) ang);
            table[(r * 2 + 1) * 64 + i] = (float) std::sin((float) ang);
        }
    }
}

void df2_norm_rope_qk(const float* q, const float* k, const float* gq, const float* gk, const float* table, float* qo,
                      float* ko, int rows, int q_heads, int k_heads, float eps, void* stream) {
    Q(stream).submit([&](sycl::handler& hd) {
        sycl::local_accessor<float, 1> red(4, hd), y(HD, hd);
        hd.parallel_for(sycl::nd_range<2>({(size_t) (q_heads + k_heads), (size_t) rows * HD}, {1, HD}),
                        [=](nd_item<2> it) DF2_SG32 {
            const int hh = (int) it.get_group(0), r = (int) it.get_group(1), d = (int) it.get_local_id(1);
            const bool isq = hh < q_heads;
            const int h = isq ? hh : hh - q_heads, heads = isq ? q_heads : k_heads;
            const float* in = isq ? q : k;
            const float* gamma = isq ? gq : gk;
            float* out = isq ? qo : ko;
            const float x = in[((size_t) r * heads + h) * HD + d];
            const float tot = head_ss(it, red, x);
            const float v = x * sycl::rsqrt(tot / (float) HD + eps) * gamma[d];
            y[d] = v;
            sycl::group_barrier(it.get_group());
            const int i = d & 63;
            const float c = table[(r * 2 + 0) * 64 + i], sn = table[(r * 2 + 1) * 64 + i];
            out[((size_t) r * heads + h) * HD + d] = d < 64 ? v * c - y[d + 64] * sn : v * c + y[d - 64] * sn;
        });
    });
}

bool df2_kv_f16_enabled() {
    static const bool on = [] {
        const char* v = strata::env_get("DF2_KV_F16");
        return v == nullptr || *v == '\0' || std::strtol(v, nullptr, 10) != 0;
    }();
    return on;
}

namespace {
template <typename KV_T>
void df2_kv_ring_impl(const float* kin, const float* vin, const float* gk, const int32_t* pos, const float* table,
                      KV_T* kring, KV_T* vring, int slots, int rows, int heads, float eps, void* stream,
                      int64_t* tag, const int32_t* epoch_ptr) {
    Q(stream).submit([&](sycl::handler& hd) {
        sycl::local_accessor<float, 1> red(4, hd), y(HD, hd);
        hd.parallel_for(sycl::nd_range<2>({(size_t) heads, (size_t) rows * HD}, {1, HD}),
                        [=](nd_item<2> it) DF2_SG32 {
            const int h = (int) it.get_group(0), r = (int) it.get_group(1), d = (int) it.get_local_id(1);
            const float x = kin[((size_t) r * heads + h) * HD + d];
            const float tot = head_ss(it, red, x);
            const float v = x * sycl::rsqrt(tot / (float) HD + eps) * gk[d];
            y[d] = v;
            sycl::group_barrier(it.get_group());
            const int i = d & 63;
            const float c = table[(r * 2 + 0) * 64 + i], sn = table[(r * 2 + 1) * 64 + i];
            const int slot = (int) (pos[r] % slots);
            const size_t at = ((size_t) h * slots + slot) * HD + d;
            const float kv = d < 64 ? v * c - y[d + 64] * sn : v * c + y[d - 64] * sn;
            const float vv = vin[((size_t) r * heads + h) * HD + d];
            if constexpr (std::is_same_v<KV_T, uint16_t>) {
                kring[at] = sycl::bit_cast<uint16_t>(sycl::half(kv));
                vring[at] = sycl::bit_cast<uint16_t>(sycl::half(vv));
            } else {
                kring[at] = kv;
                vring[at] = vv;
            }
            if (tag != nullptr && h == 0 && d == 0) tag[slot] = ((int64_t) *epoch_ptr << 32) | (int64_t) pos[r];
        });
    });
}

template <typename KV_T>
inline sycl::float4 df2_load_kv_f4(const KV_T* ptr) {
    if constexpr (std::is_same_v<KV_T, uint16_t>) {
        const auto h = *reinterpret_cast<const sycl::vec<uint16_t, 4>*>(ptr);
        return sycl::float4((float) sycl::bit_cast<sycl::half>(h[0]), (float) sycl::bit_cast<sycl::half>(h[1]),
                            (float) sycl::bit_cast<sycl::half>(h[2]), (float) sycl::bit_cast<sycl::half>(h[3]));
    } else {
        return *reinterpret_cast<const sycl::float4*>(ptr);
    }
}
template <typename KV_T>
void df2_kv_ring_multi_impl(const Df2KvRingLayers& layers, const int32_t* pos, const float* table,
                            int slots, int rows, int heads, float eps, void* stream,
                            int64_t* tag, const int32_t* epoch_ptr) {
    Q(stream).submit([&](sycl::handler& hd) {
        sycl::local_accessor<float, 1> red(4, hd), y(HD, hd);
        hd.parallel_for(sycl::nd_range<3>({(size_t) layers.n_layers, (size_t) heads, (size_t) rows * HD}, {1, 1, HD}),
                        [=](sycl::nd_item<3> it) DF2_SG32 {
            const int l = (int) it.get_group(0), h = (int) it.get_group(1), r = (int) it.get_group(2),
                      d = (int) it.get_local_id(2);
            const float* kin = layers.kin[l];
            const float* vin = layers.vin[l];
            const float* gk = layers.gk[l];
            auto* kring = reinterpret_cast<KV_T*>(layers.kring[l]);
            auto* vring = reinterpret_cast<KV_T*>(layers.vring[l]);
            const float x = kin[((size_t) r * heads + h) * HD + d];
            const sycl::sub_group sg = it.get_sub_group();
            float s = x * x;
            for (int o = 16; o > 0; o >>= 1) s += xorf(sg, s, o);
            const int wid = d >> 5, lid = d & 31;
            if (lid == 0) red[wid] = s;
            sycl::group_barrier(it.get_group());
            const float tot = red[0] + red[1] + red[2] + red[3];
            const float v = x * sycl::rsqrt(tot / (float) HD + eps) * gk[d];
            y[d] = v;
            sycl::group_barrier(it.get_group());
            const int i = d & 63;
            const float c = table[(r * 2 + 0) * 64 + i], sn = table[(r * 2 + 1) * 64 + i];
            const int slot = (int) (pos[r] % slots);
            const size_t at = ((size_t) h * slots + slot) * HD + d;
            const float kv = d < 64 ? v * c - y[d + 64] * sn : v * c + y[d - 64] * sn;
            const float vv = vin[((size_t) r * heads + h) * HD + d];
            if constexpr (std::is_same_v<KV_T, uint16_t>) {
                kring[at] = sycl::bit_cast<uint16_t>(sycl::half(kv));
                vring[at] = sycl::bit_cast<uint16_t>(sycl::half(vv));
            } else {
                kring[at] = kv;
                vring[at] = vv;
            }
            if (tag != nullptr && l == 0 && h == 0 && d == 0) tag[slot] = ((int64_t) *epoch_ptr << 32) | (int64_t) pos[r];
        });
    });
}
}  // namespace

void df2_kv_ring(const float* kin, const float* vin, const float* gk, const int32_t* pos, const float* table,
                 float* kring, float* vring, int slots, int rows, int heads, float eps, void* stream,
                 int64_t* tag, const int32_t* epoch_ptr) {
    df2_kv_ring_impl<float>(kin, vin, gk, pos, table, kring, vring, slots, rows, heads, eps, stream, tag, epoch_ptr);
}

void df2_kv_ring(const float* kin, const float* vin, const float* gk, const int32_t* pos, const float* table,
                 uint16_t* kring, uint16_t* vring, int slots, int rows, int heads, float eps, void* stream,
                 int64_t* tag, const int32_t* epoch_ptr) {
    df2_kv_ring_impl<uint16_t>(kin, vin, gk, pos, table, kring, vring, slots, rows, heads, eps, stream, tag, epoch_ptr);
}

void df2_kv_ring_multi(const Df2KvRingLayers& layers, bool kv_f16, const int32_t* pos, const float* table,
                       int slots, int rows, int heads, float eps, void* stream,
                       int64_t* tag, const int32_t* epoch_ptr) {
    if (layers.n_layers <= 0) return;
    if (kv_f16)
        df2_kv_ring_multi_impl<uint16_t>(layers, pos, table, slots, rows, heads, eps, stream, tag, epoch_ptr);
    else
        df2_kv_ring_multi_impl<float>(layers, pos, table, slots, rows, heads, eps, stream, tag, epoch_ptr);
}

// ---- attention: partials over 64-key chunks, then the combine.
// Variant 1: one work-group (one sub-group of 32) per (chunk, K/V head, 8-query group): lane = key of the 32-key
// tile, each lane holds 4 output dims of its 8 queries.  Variant 2 (upstream dc9b2a407): one work-group of 256 per
// (chunk, K/V head): its eight sub-groups take the 32 queries four each, so the K/V tile is read and staged once
// for all of them; each sub-group's 4 queries are one row's four GQA heads.  Every query's dot, softmax and fold are
// variant 1's expressions in the same order, so the partials are its own bits.  Auto times the two on the actual
// shapes (once per device and ring/window) and keeps the faster; DF2_ATTN_256=0|1 fixes it, 2 in df2_attention_variant.
static int g_attn_variant = 0;

void df2_attention_variant(int v) { g_attn_variant = v; }

namespace {

template <int Rows, int KvHeads = kDf2Kv, int Gqa = kDf2Gqa, bool Causal = false, typename KV_T = float>
sycl::event df2_attention_v1(sycl::queue& qu, const float* q, const KV_T* kring, const KV_T* vring, const float* kblk,
                             const float* vblk, const int32_t* anchor_pos, int ring_slots, int window, float* part,
                             void* xq, float* xd, const int64_t* tag, const int32_t* epoch_ptr) {
    constexpr int CK = kDf2Chunk;
    constexpr int NH = KvHeads * Gqa;
    constexpr int QPerKv = Rows * Gqa;
    static_assert((QPerKv % 8) == 0, "QPerKv must be a multiple of 8");
    (void) xq; (void) xd;   // the combine quantizes the rows
    return qu.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 2> Qs({8, HD}, h), Ks({32, HD + 4}, h);
        sycl::local_accessor<float, 2> Ps({32, 8}, h);
        sycl::local_accessor<float, 1> ml(16, h);   // uniform m[0..7], l[8..15] across the sub-group
        h.parallel_for(sycl::nd_range<3>({(size_t) kDf2PartChunks, (size_t) KvHeads, size_t{QPerKv / 8} * WARP}, {1, 1, WARP}),
                       [=](nd_item<3> it) [[sycl::reqd_work_group_size(1, 1, WARP), sycl::reqd_sub_group_size(32)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int chunk = (int) it.get_group(0), kvh = (int) it.get_group(1), qg = (int) it.get_group(2);
            const int lane = (int) it.get_local_id(2);
            const int s = *anchor_pos;
            const int lo = s - (window - 1) > 0 ? s - (window - 1) : 0;
            const int nctx = s - lo;
            const int nkeys = nctx + Rows;
            const int k_begin = chunk * CK;
            const int64_t ep = tag != nullptr ? ((int64_t) *epoch_ptr << 32) : 0;
            float* const pbase = part + (((size_t) chunk * KvHeads + kvh) * (size_t) QPerKv + (size_t) qg * 8) * 130;
            if (k_begin >= nkeys) {
                for (int i = lane; i < 8 * 130; i += WARP) pbase[i] = (i % 130 == 0) ? -INFINITY : 0.0f;
                return;
            }
            const float scale = sycl::rsqrt((float) HD);
            for (int i = lane; i < 8 * HD; i += WARP) {   // the group's 8 queries, scaled once
                const int ql = i / HD, d = i % HD;
                const int qi = qg * 8 + ql, row = qi / Gqa, g = qi % Gqa;
                Qs[ql][d] = q[((size_t) row * NH + static_cast<size_t>(kvh * Gqa) + g) * HD + d] * scale;
            }
            if (lane < 8) { ml[lane] = -INFINITY; ml[8 + lane] = 0.0f; }
            float O[8][4];
#pragma unroll
            for (int qi = 0; qi < 8; ++qi)
#pragma unroll
                for (int j = 0; j < 4; ++j) O[qi][j] = 0.0f;
            const int k_end = sycl::min(k_begin + CK, nkeys);
            auto load_tile = [&](int k0, const KV_T* ring, const float* blk) {
                for (int i = lane; i < 32 * (HD / 4); i += WARP) {
                    const int t = i / (HD / 4), d = (i % (HD / 4)) * 4, k = k0 + t;
                    sycl::float4 v(0.0f);
                    if (k < nctx) {
                        const int64_t pos = lo + k;
                        const int slot = (int) (pos % ring_slots);
                        const bool ok = tag == nullptr || tag[slot] == (ep | pos);
                        if (ok) v = df2_load_kv_f4(ring + ((size_t) kvh * ring_slots + slot) * HD + d);
                    } else if (k < nkeys) {
                        v = *reinterpret_cast<const sycl::float4*>(blk + ((size_t) (k - nctx) * KvHeads + kvh) * HD + d);
                    }
                    Ks[t][d + 0] = v.x();
                    Ks[t][d + 1] = v.y();
                    Ks[t][d + 2] = v.z();
                    Ks[t][d + 3] = v.w();
                }
            };
            for (int k0 = k_begin; k0 < k_end; k0 += 32) {
                sycl::group_barrier(it.get_group());
                load_tile(k0, kring, kblk);
                sycl::group_barrier(it.get_group());
                const int t = lane, k = k0 + t;
                bool ctx_ok = false;
                if (k < nctx) {
                    const int64_t pos = lo + k;
                    ctx_ok = tag == nullptr || tag[(int) (pos % ring_slots)] == (ep | pos);
                }
                // fuse per-query dot, online softmax, and O rescaling to avoid holding sc[8] and corr[8] live
#pragma unroll
                for (int qi = 0; qi < 8; ++qi) {
                    float sc = -INFINITY;
                    const int row = (qg * 8 + qi) / Gqa;
                    const int k_lim = Causal ? (nctx + row + 1) : nkeys;
                    if (k < k_lim) {
                        if (!(k < nctx && (!ctx_ok || lo + k <= s + row - window))) {
                            float acc = 0.0f;
#pragma clang loop unroll(disable)
                            for (int d = 0; d < HD; ++d) acc = sycl::fma(Qs[qi][d], Ks[t][d], acc);
                            sc = acc;
                        }
                    }
                    float tmax = sc;
                    for (int o = 16; o > 0; o >>= 1) tmax = sycl::fmax(tmax, xorf(sg, tmax, o));
                    const float m_old = ml[qi];
                    const float mn = sycl::fmax(m_old, tmax);
                    const float corr = (m_old == -INFINITY) ? 0.0f : sycl::exp(m_old - mn);
                    const float p = sc == -INFINITY ? 0.0f : sycl::exp(sc - mn);
                    float psum = p;
                    for (int o = 16; o > 0; o >>= 1) psum += xorf(sg, psum, o);
                    if (lane == 0) {
                        ml[8 + qi] = ml[8 + qi] * corr + psum;
                        ml[qi] = mn;
                    }
                    Ps[lane][qi] = p;
#pragma unroll
                    for (int j = 0; j < 4; ++j) O[qi][j] *= corr;
                }
                sycl::group_barrier(it.get_group());
                load_tile(k0, vring, vblk);
                sycl::group_barrier(it.get_group());
#pragma clang loop unroll(disable)
                for (int tk = 0; tk < 32; ++tk) {
                    const float v0 = Ks[tk][lane * 4 + 0];
                    const float v1 = Ks[tk][lane * 4 + 1];
                    const float v2 = Ks[tk][lane * 4 + 2];
                    const float v3 = Ks[tk][lane * 4 + 3];
#pragma unroll
                    for (int qi = 0; qi < 8; ++qi) {
                        const float p = Ps[tk][qi];
                        O[qi][0] = sycl::fma(p, v0, O[qi][0]);
                        O[qi][1] = sycl::fma(p, v1, O[qi][1]);
                        O[qi][2] = sycl::fma(p, v2, O[qi][2]);
                        O[qi][3] = sycl::fma(p, v3, O[qi][3]);
                    }
                }
            }
            sycl::group_barrier(it.get_group());
#pragma unroll
            for (int qi = 0; qi < 8; ++qi) {
                if (lane == 0) { pbase[static_cast<size_t>(qi * 130)] = ml[qi]; pbase[static_cast<size_t>(qi * 130) + 1] = ml[8 + qi]; }
#pragma unroll
                for (int j = 0; j < 4; ++j) pbase[qi * 130 + 2 + lane * 4 + j] = O[qi][j];
            }
        });
    });
}

template <int KvHeads = kDf2Kv, int Gqa = kDf2Gqa, bool Causal = false, typename KV_T = float>
sycl::event df2_attention_v2(sycl::queue& qu, const float* q, const KV_T* kring, const KV_T* vring, const float* kblk,
                             const float* vblk, const int32_t* anchor_pos, int ring_slots, int window, float* part,
                             void* xq, float* xd, const int64_t* tag, const int32_t* epoch_ptr) {
    constexpr int CK = kDf2Chunk;
    constexpr int NH = KvHeads * Gqa;
    constexpr int QPerKv = kDf2Rows * Gqa;
    static_assert((QPerKv % 32) == 0, "QPerKv for 8 rows must be a multiple of 32");
    constexpr int GroupsPerKv = QPerKv / 32;
    constexpr int HD4 = HD / 4;
    (void) xq; (void) xd;   // the combine quantizes the rows
    return qu.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::float4, 2> Qs({32, HD4}, h);
        sycl::local_accessor<sycl::float4, 2> Ks({32, HD4 + 1}, h);   // +1 float4 pad avoids 32-bank SLM conflicts
        sycl::local_accessor<sycl::float4, 2> Ps({8, 32}, h);         // per sub-group: its 4 queries' weights
        sycl::local_accessor<uint8_t, 1> s_ctx_ok(sycl::range<1>(32), h);
        h.parallel_for(sycl::nd_range<2>({(size_t) kDf2PartChunks, (size_t) (KvHeads * GroupsPerKv) * 256}, {1, 256}),
                       [=](nd_item<2> it) [[sycl::reqd_work_group_size(1, 256), sycl::reqd_sub_group_size(32)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int chunk = (int) it.get_group(0), kvg = (int) it.get_group(1);
            const int kvh = kvg / GroupsPerKv, qi_base = (kvg % GroupsPerKv) * 32;
            const int tid = (int) it.get_local_id(1);
            const int qg = (int) sg.get_group_linear_id();   // this sub-group's 4 queries
            const int lane = (int) sg.get_local_linear_id();
            const int s = *anchor_pos;
            const int lo = s - (window - 1) > 0 ? s - (window - 1) : 0;
            const int nctx = s - lo;
            const int nkeys = nctx + kDf2Rows;
            const int k_begin = chunk * CK;
            const int64_t ep = tag != nullptr ? ((int64_t) *epoch_ptr << 32) : 0;
            float* const pbase =
                part + (((size_t) chunk * KvHeads + kvh) * (size_t) QPerKv + (size_t) qi_base + (size_t) qg * 4) * 130;
            if (k_begin >= nkeys) {
                for (int i = lane; i < 4 * 130; i += WARP) pbase[i] = (i % 130 == 0) ? -INFINITY : 0.0f;
                return;
            }
            const float scale = sycl::rsqrt((float) HD);
            for (int i = tid; i < 32 * HD4; i += 256) {   // the group's 32 queries, scaled once via float4
                const int ql = i / HD4, d4 = i % HD4;
                const int qi_abs = qi_base + ql;
                const int row = qi_abs / Gqa, g = qi_abs % Gqa;
                const sycl::float4 qv = *reinterpret_cast<const sycl::float4*>(
                    q + ((size_t) row * NH + static_cast<size_t>(kvh * Gqa) + g) * HD + (size_t) d4 * 4);
                Qs[ql][d4] = qv * scale;
            }
            float m_cur[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
            float l_cur[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            sycl::float4 O[4];
#pragma unroll
            for (int qi = 0; qi < 4; ++qi) O[qi] = sycl::float4(0.0f);
            const int k_end = sycl::min(k_begin + CK, nkeys);
            auto load_tile = [&](int k0, const KV_T* ring, const float* blk) {
                for (int i = tid; i < 32 * HD4; i += 256) {
                    const int t = i / HD4, d4 = i % HD4, k = k0 + t;
                    sycl::float4 v(0.0f);
                    if (k < nctx) {
                        if (s_ctx_ok[t] != 0u) {
                            const int slot = (int) ((lo + k) % ring_slots);
                            v = df2_load_kv_f4(ring + ((size_t) kvh * ring_slots + slot) * HD + (size_t) d4 * 4);
                        }
                    } else if (k < nkeys) {
                        v = *reinterpret_cast<const sycl::float4*>(
                            blk + ((size_t) (k - nctx) * KvHeads + kvh) * HD + (size_t) d4 * 4);
                    }
                    Ks[t][d4] = v;
                }
            };
            const int row_q[4] = {(qi_base + qg * 4 + 0) / Gqa, (qi_base + qg * 4 + 1) / Gqa,
                                  (qi_base + qg * 4 + 2) / Gqa, (qi_base + qg * 4 + 3) / Gqa};
            for (int k0 = k_begin; k0 < k_end; k0 += 32) {
                if (tid < 32) {
                    const int k = k0 + tid;
                    uint8_t ok = 0u;
                    if (k < nctx) {
                        const int64_t pos = lo + k;
                        ok = (tag == nullptr || tag[(int) (pos % ring_slots)] == (ep | pos)) ? 1u : 0u;
                    }
                    s_ctx_ok[tid] = ok;
                }
                sycl::group_barrier(it.get_group());
                load_tile(k0, kring, kblk);
                sycl::group_barrier(it.get_group());
                const int t = lane, k = k0 + t;
                const bool ctx_ok = s_ctx_ok[t] != 0u;
                // Compute all 4 queries' Q@K^T simultaneously so each Ks[t][d4] float4 is read from SLM once (16x
                // fewer SLM reads than scalar per-query loop).
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if (k < nkeys && (k >= nctx || ctx_ok)) {
                    const int qbase = qg * 4;
#pragma unroll 4
                    for (int d4 = 0; d4 < HD4; ++d4) {
                        const sycl::float4 kv = Ks[t][d4];
#pragma unroll
                        for (int qi = 0; qi < 4; ++qi) {
                            const sycl::float4 qv = Qs[qbase + qi][d4];
                            acc[qi] = sycl::fma(qv.x(), kv.x(), acc[qi]);
                            acc[qi] = sycl::fma(qv.y(), kv.y(), acc[qi]);
                            acc[qi] = sycl::fma(qv.z(), kv.z(), acc[qi]);
                            acc[qi] = sycl::fma(qv.w(), kv.w(), acc[qi]);
                        }
                    }
                }
                float pv[4];
#pragma unroll
                for (int qi = 0; qi < 4; ++qi) {
                    const int row = row_q[qi];
                    const int k_lim = Causal ? (nctx + row + 1) : nkeys;
                    const float sc =
                        (k < k_lim && !(k < nctx && (!ctx_ok || lo + k <= s + row - window))) ? acc[qi] : -INFINITY;
                    float tmax = sc;
                    for (int o = 16; o > 0; o >>= 1) tmax = sycl::fmax(tmax, xorf(sg, tmax, o));
                    const float m_old = m_cur[qi];
                    const float mn = sycl::fmax(m_old, tmax);
                    const float corr = (m_old == -INFINITY || mn == -INFINITY) ? 0.0f : sycl::exp(m_old - mn);
                    const float p = (sc == -INFINITY) ? 0.0f : sycl::exp(sc - mn);
                    float psum = p;
                    for (int o = 16; o > 0; o >>= 1) psum += xorf(sg, psum, o);
                    m_cur[qi] = mn;
                    l_cur[qi] = l_cur[qi] * corr + psum;
                    pv[qi] = p;
                    O[qi] *= corr;
                }
                Ps[qg][lane] = sycl::float4(pv[0], pv[1], pv[2], pv[3]);
                sycl::group_barrier(it.get_group());
                load_tile(k0, vring, vblk);
                sycl::group_barrier(it.get_group());
#pragma unroll 4
                for (int tk = 0; tk < 32; ++tk) {
                    const sycl::float4 vv = Ks[tk][lane];
                    const sycl::float4 pw = Ps[qg][tk];
                    O[0] = sycl::fma(sycl::float4(pw.x()), vv, O[0]);
                    O[1] = sycl::fma(sycl::float4(pw.y()), vv, O[1]);
                    O[2] = sycl::fma(sycl::float4(pw.z()), vv, O[2]);
                    O[3] = sycl::fma(sycl::float4(pw.w()), vv, O[3]);
                }
            }
#pragma unroll
            for (int qi = 0; qi < 4; ++qi) {
                if (lane == 0) {
                    pbase[static_cast<size_t>(qi * 130)] = m_cur[qi];
                    pbase[static_cast<size_t>(qi * 130) + 1] = l_cur[qi];
                }
                pbase[qi * 130 + 2 + lane * 4 + 0] = O[qi].x();
                pbase[qi * 130 + 2 + lane * 4 + 1] = O[qi].y();
                pbase[qi * 130 + 2 + lane * 4 + 2] = O[qi].z();
                pbase[qi * 130 + 2 + lane * 4 + 3] = O[qi].w();
            }
        });
    });
}

// the combine: one work-group of 128 per (K/V head, query), a sub-group per 32-value output block
template <int Rows, int KvHeads = kDf2Kv, int Gqa = kDf2Gqa>
sycl::event df2_attention_combine(sycl::queue& qu, const float* part, void* xq, float* xd) {
    constexpr int NH = KvHeads * Gqa;
    constexpr int QPerKv = Rows * Gqa;
    return qu.parallel_for(sycl::nd_range<1>((size_t) KvHeads * (size_t) QPerKv * HD, HD), [=](nd_item<1> it) DF2_SG32 {
        const sycl::sub_group sg = it.get_sub_group();
        const int a = (int) it.get_group(0);
        const int kvh = a / QPerKv, qi = a % QPerKv, d = (int) it.get_local_id(0);
        float M = -INFINITY;
        for (int c = 0; c < kDf2PartChunks; ++c) M = sycl::fmax(M, part[(((size_t) c * KvHeads + kvh) * (size_t) QPerKv + qi) * 130]);
        float L = 0.0f, o = 0.0f;
        for (int c = 0; c < kDf2PartChunks; ++c) {
            const float* p = part + (((size_t) c * KvHeads + kvh) * (size_t) QPerKv + qi) * 130;
            const float w = (p[0] == -INFINITY) ? 0.0f : sycl::exp(p[0] - M);
            L += p[1] * w;
            o = sycl::fma(p[2 + d], w, o);
        }
        const int row = qi / Gqa, g = qi % Gqa;
        quant_block(sg, L > 0.0f ? o / L : 0.0f, (kvh * Gqa + g) * (HD / 32) + (d >> 5), row, NH * HD,
                    static_cast<int8_t*>(xq), xd);
    });
}

template <int KvHeads = kDf2Kv, int Gqa = kDf2Gqa, bool Causal = false, typename KV_T = float>
bool df2_attn_256_pays(sycl::queue& qu, const float* q, const KV_T* kring, const KV_T* vring, const float* kblk,
                       const float* vblk, const int32_t* anchor_pos, int ring_slots, int window, float* part,
                       void* xq, float* xd, const int64_t* tag, const int32_t* epoch_ptr) {
    using Key = std::tuple<int, int, int, int, int, int>;
    static core::TimedCache<sycl::device, Key, bool> choices;
    const Key key{ring_slots, window, KvHeads, Gqa, Causal ? 1 : 0, (int) sizeof(KV_T)};
    if (const auto cached = choices.get(qu.get_device(), key)) return *cached;
    if (core::timing_depth != 0) return false;
    // The decode windows first come here while their queue records a graph: the two forms are then timed on a queue
    // of this function's own (in order, as the engine's), on the caller's buffers - the inputs are only read, and the
    // outputs are the ones the recorded launch writes again.
    sycl::queue own(qu.get_context(), qu.get_device(), sycl::property::queue::in_order{});
    const bool recording = qu.ext_oneapi_get_state() == sycl::ext::oneapi::experimental::queue_state::recording;
    sycl::queue& pq = recording ? own : qu;
    constexpr int NH = KvHeads * Gqa;
    constexpr size_t NQ = size_t{NH} * HD;   // the quantized rows: int8 values + their fp32 block scales
    const size_t nxq = NQ, nxd = (size_t) NH * HD / 32;
    std::vector<int8_t> b0(nxq), b1(nxq);
    std::vector<float> d0(nxd), d1(nxd);
    auto trial = [&](bool two) {
        (two ? df2_attention_v2<KvHeads, Gqa, Causal, KV_T>(pq, q, kring, vring, kblk, vblk, anchor_pos, ring_slots,
                                                            window, part, xq, xd, tag, epoch_ptr)
             : df2_attention_v1<8, KvHeads, Gqa, Causal, KV_T>(pq, q, kring, vring, kblk, vblk, anchor_pos, ring_slots,
                                                               window, part, xq, xd, tag, epoch_ptr))
            .wait_and_throw();
        df2_attention_combine<8, KvHeads, Gqa>(pq, part, xq, xd).wait_and_throw();
        return true;
    };
    trial(false);
    pq.memcpy(b0.data(), xq, nxq).wait_and_throw();
    pq.memcpy(d0.data(), xd, nxd * sizeof(float)).wait_and_throw();
    trial(true);
    pq.memcpy(b1.data(), xq, nxq).wait_and_throw();
    pq.memcpy(d1.data(), xd, nxd * sizeof(float)).wait_and_throw();
    // The tuning paths must produce identical bytes, including the FP32 scale representations.
    const bool same = std::memcmp(b0.data(), b1.data(), nxq) == 0 && std::memcmp(d0.data(), d1.data(), nxd * sizeof(float)) == 0; // NOLINT(bugprone-suspicious-memory-comparison)
    bool two = false;
    if (same) {
        static core::TimedCache<sycl::device, int, bool> warmed;
        const bool first = warmed.put_first(qu.get_device(), 0, true, [](int) { return true; }).second;
        const auto measured = core::timed_choice({{[&] { return trial(false); }}, {[&] { return trial(true); }}},
                                                 [&] { pq.wait_and_throw(); }, 5, 1.05, first ? 0.005 : 0.0);
        two = measured.pick == 1;
        std::fprintf(stderr, "xestrata: DFlash2 attention %s (%.1f / %.1f us, %s)\n",
                     two ? "one 256-work-item group" : "an 8-query group", measured.seconds[0] * 1e6,
                     measured.seconds[1] * 1e6, same ? "the same bytes" : "DIFFERENT BYTES");
    } else {
        std::fprintf(stderr, "xestrata: DFlash2 attention keeps an 8-query group (the variants' bytes differ)\n");
    }
    return choices.put(qu.get_device(), key, two);
}

#if STRATA_NV_MMA
inline void df2_ldsm4_trans(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
inline uint32_t df2_pack_h2(float lo, float hi) {
    return sycl::bit_cast<uint32_t>(sycl::vec<sycl::half, 2>(sycl::half(lo), sycl::half(hi)));
}
inline float df2_ex2_ftz(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}
inline int df2_kv_swz16(int row, int col16) { return col16 ^ ((row >> 1) & 3); }
#endif

struct Df2AttnNvProbe {};
bool df2_nv_attn_ok(sycl::queue& qu) {
    static core::PerDevice<bool> cache;
    return cache.get(qu.get_device(), [&] {
        if (strata::env_auto("NO_XMX") == 1) return false;
        sycl::queue probe(qu.get_context(), qu.get_device(), sycl::property::queue::in_order{});
        int* flag = sycl::malloc_device<int>(1, probe);
        if (!flag) return false;
        probe.single_task<Df2AttnNvProbe>([=]() {
#if STRATA_NV_MMA
            *flag = 1;
#else
            *flag = 0;
#endif
        });
        int host = 0;
        probe.memcpy(&host, flag, sizeof(int)).wait_and_throw();
        sycl::free(flag, probe);
        return host == 1;
    });
}

// Matrix-engine attention for Bdraft2 (32 queries = 8 rows x 4 GQA heads, HD=128, 64-key split-K chunks):
// 4 warps (128 threads) split HD (32 dims/warp), read FP32 K/V via coalesced float4 into 4 KiB XOR-swizzled
// per-warp SLM, compute Q@K^T and P@V with mma.sync m16n8k16 + ldmatrix (13.4 KiB SLM -> 4 WGs/SM, zero spills).
template <int KvHeads = kDf2Kv, int Gqa = kDf2Gqa, bool Causal = false, typename KV_T = float>
struct Df2AttnNvKernel {
    static constexpr int NH = KvHeads * Gqa;
    static constexpr int QPerKv = kDf2Rows * Gqa;
    static_assert((QPerKv % 32) == 0, "QPerKv for 8 rows must be a multiple of 32");
    static constexpr int GroupsPerKv = QPerKv / 32;
    static constexpr int WARPS = 4;
    static constexpr int THREADS = WARPS * WARP;
    static constexpr int D_WARP = HD / WARPS;   // 32
    static constexpr int QHM = 32;
    static constexpr int KV_CH = 16;

    const float* q;
    const KV_T* kring;
    const KV_T* vring;
    const float* kblk;
    const float* vblk;
    const int32_t* anchor_pos;
    int ring_slots;
    int window;
    float* part;
    const int64_t* tag;
    const int32_t* epoch_ptr;
    sycl::local_accessor<sycl::half, 1> s_kv;
    sycl::local_accessor<float, 1> s_part;
    sycl::local_accessor<sycl::half, 1> s_p;
    sycl::local_accessor<float, 1> srm;
    sycl::local_accessor<float, 1> srl;
    sycl::local_accessor<float, 1> salpha;

    [[sycl::reqd_sub_group_size(WARP)]] void operator()(nd_item<2> it) const {
#if !STRATA_NV_MMA
        (void) it;
#else
        constexpr int M_TILES = 2;             // 32 queries = 2 x 16
        constexpr int K_STEPS = D_WARP / 16;   // 2
        constexpr int N_TILES = D_WARP / 8;    // 4
        constexpr float kLog2E = 1.4426950408889634f;
        constexpr float kLn2 = 0.6931471805599453f;
        const auto grp = it.get_group();
        const sycl::sub_group sg = it.get_sub_group();
        const int chunk = (int) it.get_group(0), kvg = (int) it.get_group(1);
        const int kvh = kvg / GroupsPerKv, qi_base = (kvg % GroupsPerKv) * 32;
        const int tid = (int) it.get_local_id(1);
        const int lane = tid & 31, warp = tid >> 5;
        const int gid = lane >> 2, tig = lane & 3;
        const int dim0 = warp * D_WARP;
        const int s = *anchor_pos;
        const int lo = s - (window - 1) > 0 ? s - (window - 1) : 0;
        const int nctx = s - lo;
        const int nkeys = nctx + kDf2Rows;
        const int k_begin = chunk * kDf2Chunk;
        const int64_t ep = tag != nullptr ? ((int64_t) *epoch_ptr << 32) : 0;
        float* const pbase = part + (((size_t) chunk * KvHeads + kvh) * (size_t) QPerKv + (size_t) qi_base) * 130;
        if (k_begin >= nkeys) {
            for (int r = tid; r < 32; r += THREADS) {
                pbase[(size_t) r * 130] = -INFINITY;
                pbase[(size_t) r * 130 + 1] = 0.0f;
            }
            return;
        }
        if (tid < QHM) {
            srm[tid] = -INFINITY;
            srl[tid] = 0.0f;
            salpha[tid] = 0.0f;
        }
        const float scale_log2 = sycl::rsqrt((float) HD) * kLog2E;
        uint32_t qa[M_TILES][K_STEPS][4];
#pragma unroll
        for (int m = 0; m < M_TILES; ++m) {
            const int r0 = qi_base + m * 16 + gid, r1 = qi_base + m * 16 + gid + 8;
            const float* q0 = q + ((size_t) (r0 / Gqa) * NH + (size_t) (kvh * Gqa) + (r0 % Gqa)) * HD + dim0;
            const float* q1 = q + ((size_t) (r1 / Gqa) * NH + (size_t) (kvh * Gqa) + (r1 % Gqa)) * HD + dim0;
#pragma unroll
            for (int kk = 0; kk < K_STEPS; ++kk) {
                const int d_lo = kk * 16 + 2 * tig;
                qa[m][kk][0] = df2_pack_h2(q0[d_lo], q0[d_lo + 1]);
                qa[m][kk][2] = df2_pack_h2(q0[d_lo + 8], q0[d_lo + 9]);
                qa[m][kk][1] = df2_pack_h2(q1[d_lo], q1[d_lo + 1]);
                qa[m][kk][3] = df2_pack_h2(q1[d_lo + 8], q1[d_lo + 9]);
            }
        }
        float o_acc[M_TILES][N_TILES][4];
#pragma unroll
        for (int m = 0; m < M_TILES; ++m)
#pragma unroll
            for (int n = 0; n < N_TILES; ++n)
#pragma unroll
                for (int e = 0; e < 4; ++e) o_acc[m][n][e] = 0.0f;

        sycl::half* s_kv_w =
            s_kv.template get_multi_ptr<sycl::access::decorated::no>().get() + (size_t) warp * KV_CH * D_WARP;
        sycl::half* s_p_raw = s_p.template get_multi_ptr<sycl::access::decorated::no>().get();
        float* s_part_raw = s_part.template get_multi_ptr<sycl::access::decorated::no>().get();
        sycl::group_barrier(grp);

        const auto load_warp_kv = [&](const KV_T* ring, const float* blk, int k0) {
            using u32x4 = sycl::vec<uint32_t, 4>;
            // D_WARP = 32 -> 4 lanes per row (each loads 8 values -> 8 halves = u32x4), 8 rows/step
            const int col16 = lane & 3;
            const int row0 = lane >> 2;
            const int d_abs = dim0 + col16 * 8;
#pragma unroll
            for (int ri = 0; ri < KV_CH; ri += 8) {
                const int r = ri + row0;
                const int k = k0 + r;
                u32x4 v4(0u);
                if (k < nctx) {
                    const int64_t pos = lo + k;
                    const int slot = (int) (pos % ring_slots);
                    if (tag == nullptr || tag[slot] == (ep | pos)) {
                        const KV_T* src = ring + ((size_t) kvh * ring_slots + slot) * HD + d_abs;
                        if constexpr (std::is_same_v<KV_T, uint16_t>) {
                            v4 = *reinterpret_cast<const u32x4*>(src);
                        } else {
                            const sycl::float4 f0 = *reinterpret_cast<const sycl::float4*>(src);
                            const sycl::float4 f1 = *reinterpret_cast<const sycl::float4*>(src + 4);
                            v4 = u32x4{df2_pack_h2(f0.x(), f0.y()), df2_pack_h2(f0.z(), f0.w()),
                                       df2_pack_h2(f1.x(), f1.y()), df2_pack_h2(f1.z(), f1.w())};
                        }
                    }
                } else if (k < nkeys) {
                    const float* src = blk + ((size_t) (k - nctx) * KvHeads + kvh) * HD + d_abs;
                    const sycl::float4 f0 = *reinterpret_cast<const sycl::float4*>(src);
                    const sycl::float4 f1 = *reinterpret_cast<const sycl::float4*>(src + 4);
                    v4 = u32x4{df2_pack_h2(f0.x(), f0.y()), df2_pack_h2(f0.z(), f0.w()),
                               df2_pack_h2(f1.x(), f1.y()), df2_pack_h2(f1.z(), f1.w())};
                }
                const int swz = df2_kv_swz16(r, col16);
                *reinterpret_cast<u32x4*>(s_kv_w + (size_t) r * D_WARP + (size_t) swz * 8) = v4;
            }
        };

        const int k_end = sycl::min(k_begin + kDf2Chunk, nkeys);
        const int kr = (lane >> 4) * 8 + (lane & 7);
        const int kc_half = (lane >> 3) & 1;
        const int vr = lane & 15;
        const int vc_half = lane >> 4;
        const int half_w = lane >> 4;
        const int col = lane & 15;

        for (int k0 = k_begin; k0 < k_end; k0 += KV_CH) {
            load_warp_kv(kring, kblk, k0);
            sycl::group_barrier(sg);

#pragma unroll
            for (int m = 0; m < M_TILES; ++m) {
                float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int kk = 0; kk < K_STEPS; ++kk) {
                    uint32_t kf[4];
                    const int swz = df2_kv_swz16(kr, kk * 2 + kc_half);
                    xe::nv::ldsm4(kf, xe::nv::smem_addr(s_kv_w + (size_t) kr * D_WARP + (size_t) swz * 8));
                    xe::nv::mma_f16<false>(s0, qa[m][kk], kf[0], kf[1]);
                    xe::nv::mma_f16<false>(s1, qa[m][kk], kf[2], kf[3]);
                }
                const int r0 = m * 16 + gid, r1 = m * 16 + gid + 8;
                const size_t base0 = (size_t) (warp * QHM + r0) * KV_CH;
                const size_t base1 = (size_t) (warp * QHM + r1) * KV_CH;
                s_part_raw[base0 + (size_t) (2 * tig)] = s0[0];
                s_part_raw[base0 + (size_t) (2 * tig + 1)] = s0[1];
                s_part_raw[base1 + (size_t) (2 * tig)] = s0[2];
                s_part_raw[base1 + (size_t) (2 * tig + 1)] = s0[3];
                s_part_raw[base0 + (size_t) (8 + 2 * tig)] = s1[0];
                s_part_raw[base0 + (size_t) (8 + 2 * tig + 1)] = s1[1];
                s_part_raw[base1 + (size_t) (8 + 2 * tig)] = s1[2];
                s_part_raw[base1 + (size_t) (8 + 2 * tig + 1)] = s1[3];
            }
            sycl::group_barrier(grp);   // Barrier #1: s_part ready

            load_warp_kv(vring, vblk, k0);

            const int k = k0 + col;
            bool ctx_ok = false;
            if (k < nctx) {
                const int64_t pos = lo + k;
                ctx_ok = tag == nullptr || tag[(int) (pos % ring_slots)] == (ep | pos);
            }
            for (int r_base = warp * 2; r_base < QHM; r_base += WARPS * 2) {
                const int r = r_base + half_w;
                const int row = (qi_base + r) / Gqa;
                const int k_lim = Causal ? (nctx + row + 1) : nkeys;
                const bool valid = k < k_lim && !(k < nctx && (!ctx_ok || lo + k <= s + row - window));
                float sc = -INFINITY;
                if (valid) {
                    const float sum = s_part_raw[(size_t) (0 * QHM + r) * KV_CH + col] +
                                      s_part_raw[(size_t) (1 * QHM + r) * KV_CH + col] +
                                      s_part_raw[(size_t) (2 * QHM + r) * KV_CH + col] +
                                      s_part_raw[(size_t) (3 * QHM + r) * KV_CH + col];
                    sc = sum * scale_log2;
                }
                float mx = sc;
                mx = sycl::fmax(mx, xorf(sg, mx, 8));
                mx = sycl::fmax(mx, xorf(sg, mx, 4));
                mx = sycl::fmax(mx, xorf(sg, mx, 2));
                mx = sycl::fmax(mx, xorf(sg, mx, 1));
                const float rm = srm[r];
                const float m2 = sycl::fmax(rm, mx);
                const float alpha_s = (rm == -INFINITY || m2 == -INFINITY) ? 0.0f : df2_ex2_ftz(rm - m2);
                const float e = (valid && mx != -INFINITY) ? df2_ex2_ftz(sc - m2) : 0.0f;
                s_p_raw[(size_t) r * KV_CH + col] = sycl::half(e);
                float l_sub = e;
                l_sub += xorf(sg, l_sub, 8);
                l_sub += xorf(sg, l_sub, 4);
                l_sub += xorf(sg, l_sub, 2);
                l_sub += xorf(sg, l_sub, 1);
                if (col == 0) {
                    srm[r] = m2;
                    srl[r] = srl[r] * alpha_s + l_sub;
                    salpha[r] = alpha_s;
                }
            }
            sycl::group_barrier(grp);   // Barrier #2: s_p, salpha, s_kv[warp] ready

            uint32_t pf[M_TILES][4];
#pragma unroll
            for (int m = 0; m < M_TILES; ++m) {
                const float a0 = salpha[m * 16 + gid], a1 = salpha[m * 16 + gid + 8];
                if (a0 != 1.0f) {
#pragma unroll
                    for (int n = 0; n < N_TILES; ++n) { o_acc[m][n][0] *= a0; o_acc[m][n][1] *= a0; }
                }
                if (a1 != 1.0f) {
#pragma unroll
                    for (int n = 0; n < N_TILES; ++n) { o_acc[m][n][2] *= a1; o_acc[m][n][3] *= a1; }
                }
                xe::nv::ldsm4(pf[m], xe::nv::smem_addr(s_p_raw + (size_t) (m * 16 + (lane & 15)) * KV_CH +
                                                       (size_t) ((lane >> 4) * 8)));
            }
#pragma unroll
            for (int n2 = 0; n2 < N_TILES / 2; ++n2) {
                uint32_t vf[4];
                const int swz = df2_kv_swz16(vr, n2 * 2 + vc_half);
                df2_ldsm4_trans(vf, xe::nv::smem_addr(s_kv_w + (size_t) vr * D_WARP + (size_t) swz * 8));
#pragma unroll
                for (int m = 0; m < M_TILES; ++m) {
                    xe::nv::mma_f16<false>(o_acc[m][static_cast<size_t>(n2) * 2u], pf[m], vf[0], vf[1]);
                    xe::nv::mma_f16<false>(o_acc[m][static_cast<size_t>(n2) * 2u + 1u], pf[m], vf[2], vf[3]);
                }
            }
        }

#pragma unroll
        for (int m = 0; m < M_TILES; ++m) {
            const int r0 = m * 16 + gid, r1 = m * 16 + gid + 8;
            float* d0 = pbase + (size_t) r0 * 130 + 2 + dim0;
            float* d1 = pbase + (size_t) r1 * 130 + 2 + dim0;
#pragma unroll
            for (int n = 0; n < N_TILES; ++n) {
                d0[n * 8 + 2 * tig] = o_acc[m][n][0];
                d0[n * 8 + 2 * tig + 1] = o_acc[m][n][1];
                d1[n * 8 + 2 * tig] = o_acc[m][n][2];
                d1[n * 8 + 2 * tig + 1] = o_acc[m][n][3];
            }
        }
        if (tid < QHM) {
            const float rm = srm[tid];
            pbase[(size_t) tid * 130] = (rm == -INFINITY) ? -INFINITY : rm * kLn2;
            pbase[(size_t) tid * 130 + 1] = srl[tid];
        }
#endif
    }
};

template <int KvHeads = kDf2Kv, int Gqa = kDf2Gqa, bool Causal = false, typename KV_T = float>
sycl::event df2_attention_nv(sycl::queue& qu, const float* q, const KV_T* kring, const KV_T* vring, const float* kblk,
                             const float* vblk, const int32_t* anchor_pos, int ring_slots, int window, float* part,
                             const int64_t* tag, const int32_t* epoch_ptr) {
    using K = Df2AttnNvKernel<KvHeads, Gqa, Causal, KV_T>;
    return qu.submit([&](sycl::handler& h) {
        K kern{
            q, kring, vring, kblk, vring == nullptr ? nullptr : vblk, anchor_pos, ring_slots, window, part, tag, epoch_ptr,
            sycl::local_accessor<sycl::half, 1>(sycl::range<1>((size_t) K::WARPS * K::KV_CH * K::D_WARP), h),
            sycl::local_accessor<float, 1>(sycl::range<1>((size_t) K::WARPS * K::QHM * K::KV_CH), h),
            sycl::local_accessor<sycl::half, 1>(sycl::range<1>((size_t) K::QHM * K::KV_CH), h),
            sycl::local_accessor<float, 1>(sycl::range<1>(K::QHM), h),
            sycl::local_accessor<float, 1>(sycl::range<1>(K::QHM), h),
            sycl::local_accessor<float, 1>(sycl::range<1>(K::QHM), h),
        };
        h.parallel_for(
            sycl::nd_range<2>({(size_t) kDf2PartChunks, (size_t) (KvHeads * K::GroupsPerKv) * K::THREADS}, {1, K::THREADS}),
            kern);
    });
}

template <int KvHeads, int Gqa, bool Causal, typename KV_T>
void df2_attention_impl(sycl::queue& qu, const float* q, const KV_T* kring, const KV_T* vring, const float* kblk,
                        const float* vblk, const int32_t* anchor_pos, int ring_slots, int window, float* part,
                        void* xq, float* xd, const int64_t* tag, const int32_t* epoch_ptr, int rows) {
    if (rows == 16) {
        df2_attention_v1<16, KvHeads, Gqa, Causal, KV_T>(qu, q, kring, vring, kblk, vblk, anchor_pos, ring_slots,
                                                         window, part, xq, xd, tag, epoch_ptr);
        df2_attention_combine<16, KvHeads, Gqa>(qu, part, xq, xd);
        return;
    }
    if (rows != 8) throw std::invalid_argument("df2_attention: rows must be 8 or 16");
    static const int env = [] {
        const char* v = strata::env_get("DF2_ATTN_256");
        if (v == nullptr || *v == '\0' || std::string(v) == "auto") return 0;
        if (v[0] == '1' && v[1] == '\0') return 1;
        if (v[0] == '0' && v[1] == '\0') return -1;
        throw std::runtime_error("xestrata: XESTRATA_DF2_ATTN_256 must be auto, 0 or 1");
    }();
    const int forced = g_attn_variant != 0 ? (g_attn_variant == 2 ? 1 : -1) : env;
    if (forced == 0 && df2_nv_attn_ok(qu)) {
        df2_attention_nv<KvHeads, Gqa, Causal, KV_T>(qu, q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window,
                                                     part, tag, epoch_ptr);
        df2_attention_combine<8, KvHeads, Gqa>(qu, part, xq, xd);
        return;
    }
    const bool two =
        forced == 1 ||
        (forced == 0 && df2_attn_256_pays<KvHeads, Gqa, Causal, KV_T>(qu, q, kring, vring, kblk, vblk, anchor_pos,
                                                                      ring_slots, window, part, xq, xd, tag,
                                                                      epoch_ptr));
    (two ? df2_attention_v2<KvHeads, Gqa, Causal, KV_T>(qu, q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window,
                                                        part, xq, xd, tag, epoch_ptr)
         : df2_attention_v1<8, KvHeads, Gqa, Causal, KV_T>(qu, q, kring, vring, kblk, vblk, anchor_pos, ring_slots,
                                                           window, part, xq, xd, tag, epoch_ptr));
    df2_attention_combine<8, KvHeads, Gqa>(qu, part, xq, xd);
}

template <int KvHeads, int Gqa, bool Causal, typename KV_T>
void df2_attention_f32_impl(sycl::queue& qu, const float* q, const KV_T* kring, const KV_T* vring, const float* kblk,
                            const float* vblk, const int32_t* anchor_pos, int ring_slots, int window, float* part,
                            float* out, const int64_t* tag, const int32_t* epoch) {
    constexpr int NH = KvHeads * Gqa;
    constexpr int QPerKv = kDf2Rows * Gqa;
    if (df2_nv_attn_ok(qu)) {
        df2_attention_nv<KvHeads, Gqa, Causal, KV_T>(qu, q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window,
                                                     part, tag, epoch);
    } else {
        df2_attention_v2<KvHeads, Gqa, Causal, KV_T>(qu, q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window,
                                                     part, nullptr, nullptr, tag, epoch);
    }
    qu.parallel_for(sycl::nd_range<1>((size_t) KvHeads * (size_t) QPerKv * HD, HD), [=](nd_item<1> it) {
        const int a = (int) it.get_group(0), kvh = a / QPerKv, qi = a % QPerKv, d = (int) it.get_local_id(0);
        float maximum = -INFINITY;
        for (int c = 0; c < kDf2PartChunks; ++c)
            maximum = sycl::fmax(maximum, part[(((size_t) c * KvHeads + kvh) * (size_t) QPerKv + qi) * 130]);
        float sum = 0.0f, value = 0.0f;
        for (int c = 0; c < kDf2PartChunks; ++c) {
            const float* p = part + (((size_t) c * KvHeads + kvh) * (size_t) QPerKv + qi) * 130;
            const float weight = p[0] == -INFINITY ? 0.0f : sycl::exp(p[0] - maximum);
            sum += p[1] * weight;
            value = sycl::fma(p[2 + d], weight, value);
        }
        const int row = qi / Gqa, head = kvh * Gqa + (qi % Gqa);
        out[(size_t) row * NH * HD + static_cast<size_t>(head * HD) + d] = sum > 0.0f ? value / sum : 0.0f;
    });
}

template <typename KV_T>
void df2_attention_dispatch(const float* q, const KV_T* kring, const KV_T* vring, const float* kblk, const float* vblk,
                            const int32_t* anchor_pos, int ring_slots, int window, float* part, void* xq, float* xd,
                            void* stream, const int64_t* tag, const int32_t* epoch_ptr, int rows, int kv_heads, int gqa,
                            bool causal) {
    sycl::queue& qu = Q(stream);
    if (kv_heads == 8 && gqa == 4) {
        if (causal)
            df2_attention_impl<8, 4, true, KV_T>(qu, q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window, part,
                                                 xq, xd, tag, epoch_ptr, rows);
        else
            df2_attention_impl<8, 4, false, KV_T>(qu, q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window, part,
                                                  xq, xd, tag, epoch_ptr, rows);
        return;
    }
    if (kv_heads == 2 && gqa == 8) {
        if (causal)
            df2_attention_impl<2, 8, true, KV_T>(qu, q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window, part,
                                                 xq, xd, tag, epoch_ptr, rows);
        else
            df2_attention_impl<2, 8, false, KV_T>(qu, q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window, part,
                                                  xq, xd, tag, epoch_ptr, rows);
        return;
    }
    throw std::invalid_argument("df2_attention: unsupported (kv_heads, gqa) shape");
}

template <typename KV_T>
void df2_attention_f32_dispatch(const float* q, const KV_T* kring, const KV_T* vring, const float* kblk,
                                const float* vblk, const int32_t* anchor_pos, int ring_slots, int window, float* part,
                                float* out, void* stream, const int64_t* tag, const int32_t* epoch, int kv_heads,
                                int gqa, bool causal) {
    sycl::queue& qu = Q(stream);
    if (kv_heads == 8 && gqa == 4) {
        if (causal)
            df2_attention_f32_impl<8, 4, true, KV_T>(qu, q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window,
                                                     part, out, tag, epoch);
        else
            df2_attention_f32_impl<8, 4, false, KV_T>(qu, q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window,
                                                      part, out, tag, epoch);
        return;
    }
    if (kv_heads == 2 && gqa == 8) {
        if (causal)
            df2_attention_f32_impl<2, 8, true, KV_T>(qu, q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window,
                                                     part, out, tag, epoch);
        else
            df2_attention_f32_impl<2, 8, false, KV_T>(qu, q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window,
                                                      part, out, tag, epoch);
        return;
    }
    throw std::invalid_argument("df2_attention_f32: unsupported (kv_heads, gqa) shape");
}

}  // namespace

void df2_attention(const float* q, const float* kring, const float* vring, const float* kblk, const float* vblk,
                   const int32_t* anchor_pos, int ring_slots, int window, float* part, void* xq, float* xd,
                   void* stream, const int64_t* tag, const int32_t* epoch_ptr, int rows,
                   int kv_heads, int gqa, bool causal) {
    df2_attention_dispatch<float>(q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window, part, xq, xd, stream,
                                  tag, epoch_ptr, rows, kv_heads, gqa, causal);
}

void df2_attention(const float* q, const uint16_t* kring, const uint16_t* vring, const float* kblk, const float* vblk,
                   const int32_t* anchor_pos, int ring_slots, int window, float* part, void* xq, float* xd,
                   void* stream, const int64_t* tag, const int32_t* epoch_ptr, int rows,
                   int kv_heads, int gqa, bool causal) {
    df2_attention_dispatch<uint16_t>(q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window, part, xq, xd, stream,
                                     tag, epoch_ptr, rows, kv_heads, gqa, causal);
}

void df2_attention_f32(const float* q, const float* kring, const float* vring, const float* kblk, const float* vblk,
                       const int32_t* anchor_pos, int ring_slots, int window, float* part, float* out, void* stream,
                       const int64_t* tag, const int32_t* epoch, int kv_heads, int gqa, bool causal) {
    df2_attention_f32_dispatch<float>(q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window, part, out, stream,
                                      tag, epoch, kv_heads, gqa, causal);
}

void df2_attention_f32(const float* q, const uint16_t* kring, const uint16_t* vring, const float* kblk,
                       const float* vblk, const int32_t* anchor_pos, int ring_slots, int window, float* part,
                       float* out, void* stream, const int64_t* tag, const int32_t* epoch, int kv_heads, int gqa,
                       bool causal) {
    df2_attention_f32_dispatch<uint16_t>(q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window, part, out, stream,
                                         tag, epoch, kv_heads, gqa, causal);
}

// ---- the drafter's GEMM: fused multi-matrix launch (Df2Segs) with warp row-split variants (R rows per sub-group).
// Constant-index segment dispatch keeps Df2Segs in registers (zero local stack spill). Each variant preserves the
// exact per-lane step order and butterfly reduction so outputs are bitwise identical across variants.
namespace {

struct Df2Seg {
    const void* q;
    const uint16_t* d;
    float* y;
    int n_out;
    int row0;
};

struct Df2Segs {
    Df2Seg s[5];
    int n;
};

// Constant indices only: looping over segs.s[i] forces the by-value parameter struct onto local stack
// (104 bytes on PTXAS); constant-index branches keep Df2Segs in registers (0 stack).
inline Df2Seg df2_pick(const Df2Segs& segs, int row_g) {
    Df2Seg sg = segs.s[0];
    if (segs.n > 1 && row_g >= segs.s[1].row0) sg = segs.s[1];
    if (segs.n > 2 && row_g >= segs.s[2].row0) sg = segs.s[2];
    if (segs.n > 3 && row_g >= segs.s[3].row0) sg = segs.s[3];
    if (segs.n > 4 && row_g >= segs.s[4].row0) sg = segs.s[4];
    return sg;
}

template <int WARPS, int R, int NC, bool Q4>
void gemm_sg32_launch(sycl::queue& qu, const Df2Segs& segs, int total_rows, int n_in, const int8_t* xq,
                      const float* xd, int tiles) {
    constexpr int SUBS = 8 / R;
    const int nb = n_in / 32, steps = nb / 16;
    const size_t total_warps = (size_t) (total_rows / 8) * SUBS;
    const size_t groups = (total_warps + WARPS - 1) / WARPS;
    qu.parallel_for(sycl::nd_range<1>(groups * (size_t) tiles * (size_t) WARPS * WARP, (size_t) WARPS * WARP),
                    [=](nd_item<1> it) [[sycl::reqd_work_group_size(WARPS * WARP), sycl::reqd_sub_group_size(32)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const int tid = (int) it.get_local_id(0);
        const int warp = tid >> 5, lane = tid & 31;
        const size_t group = it.get_group(0);
        const size_t col0 = NC == 8 && tiles > 1 ? group / groups * NC : 0;
        const int wi = (int) (col0 == 0 ? group : group % groups) * WARPS + warp;
        const int row_g = (wi / SUBS) * 8, sub = wi % SUBS;
        if (row_g >= total_rows) return;
        const Df2Seg sgm = df2_pick(segs, row_g);
        const int row0 = row_g - sgm.row0;
        const uint16_t* wd = sgm.d + (size_t) row0 * nb + static_cast<size_t>(sub * R * 16) + (lane >> 1);
        const sycl::int4* xv = reinterpret_cast<const sycl::int4*>(xq);
        float acc[R][NC];
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int c = 0; c < NC; ++c) acc[r][c] = 0.0f;
        if constexpr (Q4) {
            const sycl::uint2* wq =
                reinterpret_cast<const sycl::uint2*>(static_cast<const uint8_t*>(sgm.q) + (size_t) row0 * (n_in / 2)) +
                static_cast<size_t>(sub * R * 32) + lane;
            for (int st = 0; st < steps; ++st) {
                int w[R][4];
                float dw[R];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const sycl::uint2 raw = wq[(size_t) st * 256 + static_cast<size_t>(r * 32)];
                    // bytewise (q - 8) for q = 0..15: ((q | 0x80) - 8) ^ 0x80, no borrow across bytes
                    w[r][0] = (int) ((((raw.x() & 0x0F0F0F0Fu) | 0x80808080u) - 0x08080808u) ^ 0x80808080u);
                    w[r][1] = (int) (((((raw.x() >> 4) & 0x0F0F0F0Fu) | 0x80808080u) - 0x08080808u) ^ 0x80808080u);
                    w[r][2] = (int) ((((raw.y() & 0x0F0F0F0Fu) | 0x80808080u) - 0x08080808u) ^ 0x80808080u);
                    w[r][3] = (int) (((((raw.y() >> 4) & 0x0F0F0F0Fu) | 0x80808080u) - 0x08080808u) ^ 0x80808080u);
                    dw[r] = (float) sycl::bit_cast<sycl::half>(wd[(size_t) st * 128 + static_cast<size_t>(r * 16)]);
                }
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const sycl::int4 x = xv[(col0 + (size_t) c) * (n_in / 16) + static_cast<size_t>(st * 32 + lane)];
                    const float xs = xd[(col0 + (size_t) c) * nb + static_cast<size_t>(st * 16) + (lane >> 1)];
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        int isum = xe::dp4a(w[r][0], x.x(), 0);
                        isum = xe::dp4a(w[r][1], x.y(), isum);
                        isum = xe::dp4a(w[r][2], x.z(), isum);
                        isum = xe::dp4a(w[r][3], x.w(), isum);
                        acc[r][c] = sycl::fma(dw[r] * xs, (float) isum, acc[r][c]);
                    }
                }
            }
        } else {
            const sycl::int4* wq =
                reinterpret_cast<const sycl::int4*>(static_cast<const uint8_t*>(sgm.q) + (size_t) row0 * n_in) +
                static_cast<size_t>(sub * R * 32) + lane;
            for (int st = 0; st < steps; ++st) {
                sycl::int4 w[R];
                float dw[R];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    w[r] = wq[(size_t) st * 256 + static_cast<size_t>(r * 32)];
                    dw[r] = (float) sycl::bit_cast<sycl::half>(wd[(size_t) st * 128 + static_cast<size_t>(r * 16)]);
                }
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const sycl::int4 x = xv[(col0 + (size_t) c) * (n_in / 16) + static_cast<size_t>(st * 32 + lane)];
                    const float xs = xd[(col0 + (size_t) c) * nb + static_cast<size_t>(st * 16) + (lane >> 1)];
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        int isum = xe::dp4a(w[r].x(), x.x(), 0);
                        isum = xe::dp4a(w[r].y(), x.y(), isum);
                        isum = xe::dp4a(w[r].z(), x.z(), isum);
                        isum = xe::dp4a(w[r].w(), x.w(), isum);
                        acc[r][c] = sycl::fma(dw[r] * xs, (float) isum, acc[r][c]);
                    }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                float v = acc[r][c];
                for (int o = 16; o > 0; o >>= 1) v += xorf(sg, v, o);
                if (lane == 0) sgm.y[(col0 + (size_t) c) * sgm.n_out + (size_t) row0 + (size_t) sub * R + r] = v;
            }
    });
}

template <int PAIRS, int R, int NC, bool Q4>
struct Df2Pair16Kernel {
    static constexpr int SUBS = 8 / R;
    static constexpr int WG = PAIRS * WARP;

    Df2Segs segs;
    int total_rows;
    int n_in;
    const int8_t* xq;
    const float* xd;
    int tiles;
    int nb;
    int steps;
    size_t groups;
    sycl::local_accessor<float, 1> halves;

    [[sycl::reqd_work_group_size(WG), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(16))]]
    void operator()(nd_item<1> it) const {
        if constexpr (STRATA_DEVICE_NOT_INTEL) {
            (void) it;
            return;
        } else {
            const sycl::sub_group sg = it.get_sub_group();
            const int tid = (int) it.get_local_id(0);
            const int pair = tid >> 5, lane = tid & 31, half = lane >> 4, l16 = lane & 15;
            const size_t group = it.get_group(0);
            const size_t col0 = NC == 8 && tiles > 1 ? group / groups * NC : 0;
            const int pi = (int) (col0 == 0 ? group : group % groups) * PAIRS + pair;
            const int row_g = (pi / SUBS) * 8, sub = pi % SUBS;
            const bool active = row_g < total_rows;
            float acc[R][NC];
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int c = 0; c < NC; ++c) acc[r][c] = 0.0f;
            Df2Seg sgm{};
            int row0 = 0;
            if (active) {
                sgm = df2_pick(segs, row_g);
                row0 = row_g - sgm.row0;
                const uint16_t* wd = sgm.d + (size_t) row0 * nb + static_cast<size_t>(sub * R * 16) + (lane >> 1);
                const sycl::int4* xv = reinterpret_cast<const sycl::int4*>(xq);
                if constexpr (Q4) {
                    const sycl::uint2* wq =
                        reinterpret_cast<const sycl::uint2*>(static_cast<const uint8_t*>(sgm.q) +
                                                             (size_t) row0 * (n_in / 2)) +
                        static_cast<size_t>(sub * R * 32) + lane;
                    for (int st = 0; st < steps; ++st) {
                        int w[R][4];
                        float dw[R];
#pragma unroll
                        for (int r = 0; r < R; ++r) {
                            const sycl::uint2 raw = wq[(size_t) st * 256 + static_cast<size_t>(r * 32)];
                            w[r][0] = (int) ((((raw.x() & 0x0F0F0F0Fu) | 0x80808080u) - 0x08080808u) ^ 0x80808080u);
                            w[r][1] = (int) (((((raw.x() >> 4) & 0x0F0F0F0Fu) | 0x80808080u) - 0x08080808u) ^ 0x80808080u);
                            w[r][2] = (int) ((((raw.y() & 0x0F0F0F0Fu) | 0x80808080u) - 0x08080808u) ^ 0x80808080u);
                            w[r][3] = (int) (((((raw.y() >> 4) & 0x0F0F0F0Fu) | 0x80808080u) - 0x08080808u) ^ 0x80808080u);
                            dw[r] = (float) sycl::bit_cast<sycl::half>(wd[(size_t) st * 128 + static_cast<size_t>(r * 16)]);
                        }
#pragma unroll
                        for (int c = 0; c < NC; ++c) {
                            const sycl::int4 x = xv[(col0 + (size_t) c) * (n_in / 16) + static_cast<size_t>(st * 32 + lane)];
                            const float xs = xd[(col0 + (size_t) c) * nb + static_cast<size_t>(st * 16) + (lane >> 1)];
#pragma unroll
                            for (int r = 0; r < R; ++r) {
                                int isum = xe::dp4a(w[r][0], x.x(), 0);
                                isum = xe::dp4a(w[r][1], x.y(), isum);
                                isum = xe::dp4a(w[r][2], x.z(), isum);
                                isum = xe::dp4a(w[r][3], x.w(), isum);
                                acc[r][c] = sycl::fma(dw[r] * xs, (float) isum, acc[r][c]);
                            }
                        }
                    }
                } else {
                    const sycl::int4* wq =
                        reinterpret_cast<const sycl::int4*>(static_cast<const uint8_t*>(sgm.q) +
                                                            (size_t) row0 * n_in) +
                        static_cast<size_t>(sub * R * 32) + lane;
                    for (int st = 0; st < steps; ++st) {
                        sycl::int4 w[R];
                        float dw[R];
#pragma unroll
                        for (int r = 0; r < R; ++r) {
                            w[r] = wq[(size_t) st * 256 + static_cast<size_t>(r * 32)];
                            dw[r] = (float) sycl::bit_cast<sycl::half>(wd[(size_t) st * 128 + static_cast<size_t>(r * 16)]);
                        }
#pragma unroll
                        for (int c = 0; c < NC; ++c) {
                            const sycl::int4 x = xv[(col0 + (size_t) c) * (n_in / 16) + static_cast<size_t>(st * 32 + lane)];
                            const float xs = xd[(col0 + (size_t) c) * nb + static_cast<size_t>(st * 16) + (lane >> 1)];
#pragma unroll
                            for (int r = 0; r < R; ++r) {
                                int isum = xe::dp4a(w[r].x(), x.x(), 0);
                                isum = xe::dp4a(w[r].y(), x.y(), isum);
                                isum = xe::dp4a(w[r].z(), x.z(), isum);
                                isum = xe::dp4a(w[r].w(), x.w(), isum);
                                acc[r][c] = sycl::fma(dw[r] * xs, (float) isum, acc[r][c]);
                            }
                        }
                    }
                }
            }
            if (half == 1) {
#pragma unroll
                for (int r = 0; r < R; ++r)
#pragma unroll
                    for (int c = 0; c < NC; ++c) halves[((pair * R + r) * NC + c) * 16 + l16] = acc[r][c];
            }
            sycl::group_barrier(it.get_group());
            if (active && half == 0) {
#pragma unroll
                for (int r = 0; r < R; ++r)
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        float v = acc[r][c] + halves[((pair * R + r) * NC + c) * 16 + l16];
                        for (int o = 8; o > 0; o >>= 1) v += xorf(sg, v, o);
                        if (l16 == 0) sgm.y[(col0 + (size_t) c) * sgm.n_out + (size_t) row0 + (size_t) sub * R + r] = v;
                    }
            }
        }
    }
};

template <int PAIRS, int R, int NC, bool Q4>
void gemm_pair16_launch(sycl::queue& qu, const Df2Segs& segs, int total_rows, int n_in, const int8_t* xq,
                        const float* xd, int tiles) {
    using K = Df2Pair16Kernel<PAIRS, R, NC, Q4>;
    const int nb = n_in / 32, steps = nb / 16;
    const size_t total_pairs = (size_t) (total_rows / 8) * K::SUBS;
    const size_t groups = (total_pairs + PAIRS - 1) / PAIRS;
    qu.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> halves((size_t) PAIRS * R * NC * 16, h);
        h.parallel_for(sycl::nd_range<1>(groups * (size_t) tiles * K::WG, K::WG),
                       K{segs, total_rows, n_in, xq, xd, tiles, nb, steps, groups, halves});
    });
}

template <int WARPS, int R, bool Q4>
void gemm_sg32_nc(sycl::queue& qu, const Df2Segs& segs, int total_rows, int n_in, const int8_t* xq, const float* xd,
                  int ncols, int tiles) {
    switch (ncols) {
        case 1: gemm_sg32_launch<WARPS, R, 1, Q4>(qu, segs, total_rows, n_in, xq, xd, tiles); break;
        case 2: gemm_sg32_launch<WARPS, R, 2, Q4>(qu, segs, total_rows, n_in, xq, xd, tiles); break;
        case 3: gemm_sg32_launch<WARPS, R, 3, Q4>(qu, segs, total_rows, n_in, xq, xd, tiles); break;
        case 4: gemm_sg32_launch<WARPS, R, 4, Q4>(qu, segs, total_rows, n_in, xq, xd, tiles); break;
        case 5: gemm_sg32_launch<WARPS, R, 5, Q4>(qu, segs, total_rows, n_in, xq, xd, tiles); break;
        case 6: gemm_sg32_launch<WARPS, R, 6, Q4>(qu, segs, total_rows, n_in, xq, xd, tiles); break;
        case 7: gemm_sg32_launch<WARPS, R, 7, Q4>(qu, segs, total_rows, n_in, xq, xd, tiles); break;
        default: gemm_sg32_launch<WARPS, R, 8, Q4>(qu, segs, total_rows, n_in, xq, xd, tiles); break;
    }
}

template <int PAIRS, int R, bool Q4>
void gemm_pair16_nc(sycl::queue& qu, const Df2Segs& segs, int total_rows, int n_in, const int8_t* xq,
                    const float* xd, int ncols, int tiles) {
    switch (ncols) {
        case 1: gemm_pair16_launch<PAIRS, R, 1, Q4>(qu, segs, total_rows, n_in, xq, xd, tiles); break;
        case 2: gemm_pair16_launch<PAIRS, R, 2, Q4>(qu, segs, total_rows, n_in, xq, xd, tiles); break;
        case 3: gemm_pair16_launch<PAIRS, R, 3, Q4>(qu, segs, total_rows, n_in, xq, xd, tiles); break;
        case 4: gemm_pair16_launch<PAIRS, R, 4, Q4>(qu, segs, total_rows, n_in, xq, xd, tiles); break;
        case 5: gemm_pair16_launch<PAIRS, R, 5, Q4>(qu, segs, total_rows, n_in, xq, xd, tiles); break;
        case 6: gemm_pair16_launch<PAIRS, R, 6, Q4>(qu, segs, total_rows, n_in, xq, xd, tiles); break;
        case 7: gemm_pair16_launch<PAIRS, R, 7, Q4>(qu, segs, total_rows, n_in, xq, xd, tiles); break;
        default: gemm_pair16_launch<PAIRS, R, 8, Q4>(qu, segs, total_rows, n_in, xq, xd, tiles); break;
    }
}

// 4-vendor INT8 MMA kernel for Q8_0 (NC == 8, tiles >= 1):
//   P = 0: Intel Xe2 (SG=16, 8x16x32 joint_matrix, VNNI B)
//   P = 1: Intel Alchemist (SG=8, 8x8x32 joint_matrix, VNNI B)
//   P = 2: NVIDIA sm_80+ (SG=32, mma.sync m16n8k32 s8/s8 -> s32)
//   P = 3: AMD RDNA3/4 (SG=32, WMMA 16x16x16 iu8 x 2 per block)
using df2_u32x4 = uint32_t __attribute__((ext_vector_type(4)));
using df2_u32x2 = uint32_t __attribute__((ext_vector_type(2)));

template <int N>
struct Df2IntelLayoutCheck {
    sycl::local_accessor<int32_t, 1> pi;
    int* out;

    [[sycl::reqd_sub_group_size(STRATA_SUB_GROUP(N))]]
    void operator()(nd_item<1> it) const {
#if defined(__SYCL_DEVICE_ONLY__) && !defined(__NVPTX__) && !defined(__AMDGCN__)
        namespace mx = sycl::ext::oneapi::experimental::matrix;
        const auto sg = it.get_sub_group();
        const int lid = (int) it.get_local_id(0);
        for (int i = lid; i < 8 * N; i += N) pi[i] = i;
        sycl::group_barrier(it.get_group());
        mx::joint_matrix<sycl::sub_group, int32_t, mx::use::accumulator, 8, N> a;
        mx::joint_matrix_load(sg, a, pi.template get_multi_ptr<sycl::access::decorated::no>(), N, mx::layout::row_major);
        int bad = 0, i = 0;
        mx::joint_matrix_apply(sg, a, [&](int32_t& v) {
            bad |= v != i * N + lid;
            ++i;
        });
        bad |= i != 8;
        bad = sycl::reduce_over_group(sg, bad, sycl::bit_or<int>());
        if (lid == 0) *out = bad ? 0 : 1;
#else
        (void) it;
#endif
    }
};

template <bool Q4>
inline df2_u32x4 df2_load_w16(const void* q_base, size_t row_in_seg, size_t n_in, int st, int bi0, int h8, int rl,
                              int c16) {
    if constexpr (Q4) {
        const size_t row_bytes = n_in / 2;
        const uint8_t* p = static_cast<const uint8_t*>(q_base) + row_in_seg * row_bytes +
                           (size_t) h8 * 8 * row_bytes + (size_t) st * 2048 + (size_t) rl * 256 + (size_t) bi0 * 16 +
                           (size_t) c16 * 8;
        const sycl::uint2 raw = *reinterpret_cast<const sycl::uint2*>(p);
        return df2_u32x4{
            (((raw.x() & 0x0F0F0F0Fu) | 0x80808080u) - 0x08080808u) ^ 0x80808080u,
            ((((raw.x() >> 4) & 0x0F0F0F0Fu) | 0x80808080u) - 0x08080808u) ^ 0x80808080u,
            (((raw.y() & 0x0F0F0F0Fu) | 0x80808080u) - 0x08080808u) ^ 0x80808080u,
            ((((raw.y() >> 4) & 0x0F0F0F0Fu) | 0x80808080u) - 0x08080808u) ^ 0x80808080u,
        };
    } else {
        const uint8_t* p = static_cast<const uint8_t*>(q_base) + row_in_seg * n_in + (size_t) h8 * 8 * n_in +
                           (size_t) st * 4096 + (size_t) rl * 512 + (size_t) bi0 * 32 + (size_t) c16 * 16;
        return *reinterpret_cast<const df2_u32x4*>(p);
    }
}

template <int P, int WGN_M, int RT, int KS_WG, bool USE_SLM_A = true, bool Q4 = false>
struct Df2Q8MmaKernel {
    static constexpr int SG = (P == 0) ? 16 : (P == 1) ? 8 : 32;
    static constexpr int TILE_ROWS = (P == 1) ? 8 : 16;
    static constexpr int NSG = WGN_M * KS_WG;
    static constexpr int WG = NSG * SG;
    static constexpr int WG_ROWS = WGN_M * RT * TILE_ROWS;
    static constexpr int kSaStride = 528;
    static constexpr int kSaU32 = USE_SLM_A ? ((8 * kSaStride) / 4) : 0;   // 1056 or 0
    static constexpr int kSdU32 = USE_SLM_A ? (16 * 8) : 0;                // 128 or 0
    static constexpr int kSubB = (16 / KS_WG >= 4) ? 4 : 2;
    static constexpr int kNvRowStrideU32 = 36;   // 32 u32 (128 B = 4 blocks) + 4 u32 pad -> 16B aligned, 0-conflict LDS
    static constexpr int kSbU32PerSg = (P == 0 || P == 1) ? (4 * 8 * SG)
                                     : (P == 2)          ? (16 * kNvRowStrideU32)
                                     : (P == 3)          ? (16 * kSubB * 32 / 4)
                                                         : 0;
    static constexpr int kMainSmemU32 = kSaU32 + kSdU32 + NSG * kSbU32PerSg;
    static constexpr int kRedSmemU32 = (P == 3 && KS_WG > 1) ? (NSG * 16 * 8) : 0;
    static constexpr int kSmemU32 = kMainSmemU32 > kRedSmemU32 ? kMainSmemU32 : kRedSmemU32;
    static constexpr size_t kSmemBytes = (size_t) kSmemU32 * 4u;

    Df2Segs segs;
    int total_rows;
    int n_in;
    const int8_t* xq;
    const float* xd;
    int tiles;
    int nb;
    int steps;
    size_t groups;
    sycl::local_accessor<uint32_t, 1> smem;

    [[maybe_unused]] void stage_step_a(const sycl::group<1>& grp, int tid, size_t col0, int st, int8_t* s_xq,
                                       float* s_xd) const {
        for (int idx = tid; idx < 256; idx += WG) {
            const int c = idx >> 5, k16 = idx & 31;
            const df2_u32x4 v = *reinterpret_cast<const df2_u32x4*>(
                xq + (col0 + (size_t) c) * (size_t) n_in + (size_t) st * 512 + (size_t) k16 * 16);
            *reinterpret_cast<df2_u32x4*>(s_xq + (size_t) c * kSaStride + (size_t) k16 * 16) = v;
        }
        for (int idx = tid; idx < 128; idx += WG) {
            const int c = idx >> 4, bi = idx & 15;
            s_xd[bi * 8 + c] = xd[(col0 + (size_t) c) * (size_t) nb + (size_t) st * 16 + bi];
        }
        sycl::group_barrier(grp);
    }

#if defined(__SYCL_DEVICE_ONLY__) && !defined(__NVPTX__) && !defined(__AMDGCN__)
    void jm_body(nd_item<1> it) const {
        namespace mx = sycl::ext::oneapi::experimental::matrix;
        constexpr int TN = SG;
        const auto grp = it.get_group();
        const auto sg = it.get_sub_group();
        const int tid = (int) it.get_local_id(0);
        const int sgid = (int) sg.get_group_linear_id();
        const int lane = (int) sg.get_local_linear_id();
        const size_t group_linear = it.get_group(0);
        const size_t tile_idx = tiles > 1 ? group_linear / groups : 0;
        const size_t g_idx = tiles > 1 ? group_linear % groups : group_linear;
        const size_t col0 = tile_idx * 8;
        const int row_sg0 = (int) g_idx * WG_ROWS + sgid * (RT * TILE_ROWS);

        Df2Seg sgm[RT];
        int row_in_seg[RT];
        bool active[RT];
        float acc[RT][8];
#pragma unroll
        for (int rt = 0; rt < RT; ++rt) {
            const int row_g = row_sg0 + rt * TILE_ROWS;
            active[rt] = row_g < total_rows;
            sgm[rt] = active[rt] ? df2_pick(segs, row_g) : Df2Seg{};
            row_in_seg[rt] = active[rt] ? (row_g - sgm[rt].row0) : 0;
#pragma unroll
            for (int c = 0; c < 8; ++c) acc[rt][c] = 0.0f;
        }

        const auto sm_base = smem.template get_multi_ptr<sycl::access::decorated::no>();
        const auto sm_void = sycl::multi_ptr<void, sycl::access::address_space::local_space,
                                             sycl::access::decorated::no>(sm_base);
        const auto ap_base = static_cast<sycl::multi_ptr<int8_t, sycl::access::address_space::local_space,
                                                         sycl::access::decorated::no>>(sm_void);
        int8_t* s_xq = reinterpret_cast<int8_t*>(sm_base.get());
        float* s_xd = reinterpret_cast<float*>(sm_base.get() + kSaU32);
        uint32_t* bw_sg = sm_base.get() + kSaU32 + kSdU32 + (size_t) sgid * kSbU32PerSg;
        const auto bp_sg = ap_base + (ptrdiff_t) ((kSaU32 + kSdU32 + (size_t) sgid * kSbU32PerSg) * 4u);

        const int half8 = lane >> 3, r8 = lane & 7;
        for (int st = 0; st < steps; ++st) {
            stage_step_a(grp, tid, col0, st, s_xq, s_xd);
            uint32_t dw_pk[RT][8];
#pragma unroll
            for (int rt = 0; rt < RT; ++rt) {
                if (active[rt]) {
                    const uint16_t* dp = sgm[rt].d + (size_t) row_in_seg[rt] * (size_t) nb +
                                         (size_t) half8 * 8 * (size_t) nb + (size_t) st * 128 + (size_t) r8 * 16;
                    const df2_u32x4 d0 = *reinterpret_cast<const df2_u32x4*>(dp);
                    const df2_u32x4 d1 = *reinterpret_cast<const df2_u32x4*>(dp + 8);
                    dw_pk[rt][0] = d0[0];
                    dw_pk[rt][1] = d0[1];
                    dw_pk[rt][2] = d0[2];
                    dw_pk[rt][3] = d0[3];
                    dw_pk[rt][4] = d1[0];
                    dw_pk[rt][5] = d1[1];
                    dw_pk[rt][6] = d1[2];
                    dw_pk[rt][7] = d1[3];
                }
            }
            for (int bi0 = 0; bi0 < 16; bi0 += 4) {
#pragma unroll
                for (int rt = 0; rt < RT; ++rt) {
                    if (!active[rt]) continue;
                    for (int idx = lane; idx < TN * 8; idx += SG) {
                        const int rr = idx >> 3;
                        const int c16 = idx & 7;
                        const int h8 = rr >> 3;
                        const int rl = rr & 7;
                        const df2_u32x4 v =
                            df2_load_w16<Q4>(sgm[rt].q, (size_t) row_in_seg[rt], (size_t) n_in, st, bi0, h8, rl, c16);
                        const int vnni_row = c16 * 4;
                        bw_sg[(vnni_row + 0) * TN + rr] = v[0];
                        bw_sg[(vnni_row + 1) * TN + rr] = v[1];
                        bw_sg[(vnni_row + 2) * TN + rr] = v[2];
                        bw_sg[(vnni_row + 3) * TN + rr] = v[3];
                    }
                    sycl::group_barrier(sg);
#pragma unroll
                    for (int b_sub = 0; b_sub < 4; ++b_sub) {
                        const int bi = bi0 + b_sub;
                        mx::joint_matrix<sycl::sub_group, int8_t, mx::use::b, 32, TN, mx::layout::ext_intel_packed> bm;
                        mx::joint_matrix_load(sg, bm, bp_sg + (ptrdiff_t) b_sub * 8 * TN * 4, size_t{TN} * 4u);
                        mx::joint_matrix<sycl::sub_group, int8_t, mx::use::a, 8, 32, mx::layout::row_major> am;
                        mx::joint_matrix_load(sg, am, ap_base + (ptrdiff_t) bi * 32, size_t{kSaStride});
                        mx::joint_matrix<sycl::sub_group, int32_t, mx::use::accumulator, 8, TN> ci;
                        mx::joint_matrix_fill(sg, ci, 0);
                        mx::joint_matrix_mad(sg, ci, am, bm, ci);
                        const uint32_t pk = dw_pk[rt][bi >> 1];
                        const uint16_t dbits = (bi & 1) ? static_cast<uint16_t>(pk >> 16)
                                                        : static_cast<uint16_t>(pk & 0xFFFFu);
                        const float dw_v = static_cast<float>(sycl::bit_cast<sycl::half>(dbits));
                        const float* xs_p = s_xd + static_cast<ptrdiff_t>(bi) * 8;
                        int idx = 0;
                        mx::joint_matrix_apply(sg, ci, [&](int32_t& v) {
                            acc[rt][idx] = sycl::fma(dw_v * xs_p[idx], static_cast<float>(v), acc[rt][idx]);
                            ++idx;
                        });
                    }
                    sycl::group_barrier(sg);
                }
            }
            if (st + 1 < steps) sycl::group_barrier(grp);
        }

#pragma unroll
        for (int rt = 0; rt < RT; ++rt) {
            if (!active[rt]) continue;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                sgm[rt].y[(col0 + (size_t) c) * (size_t) sgm[rt].n_out + (size_t) row_in_seg[rt] + (size_t) lane] =
                    acc[rt][c];
            }
        }
    }
#endif

#if STRATA_NV_MMA
    void nv_body(nd_item<1> it) const {
        const auto grp = it.get_group();
        const auto sg = it.get_sub_group();
        const int tid = (int) it.get_local_id(0);
        const int sgid = tid >> 5;
        const int lane = tid & 31;
        const int gid = lane >> 2;
        const int tig = lane & 3;
        const size_t group_linear = it.get_group(0);
        const size_t tile_idx = tiles > 1 ? group_linear / groups : 0;
        const size_t g_idx = tiles > 1 ? group_linear % groups : group_linear;
        const size_t col0 = tile_idx * 8;
        const int row_sg0 = (int) g_idx * WG_ROWS + sgid * (RT * 16);

        Df2Seg sgm[RT];
        int row_in_seg[RT];
        bool active[RT];
        float acc[RT][4];
#pragma unroll
        for (int rt = 0; rt < RT; ++rt) {
            const int row_g = row_sg0 + rt * 16;
            active[rt] = row_g < total_rows;
            sgm[rt] = active[rt] ? df2_pick(segs, row_g) : Df2Seg{};
            row_in_seg[rt] = active[rt] ? (row_g - sgm[rt].row0) : 0;
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[rt][e] = 0.0f;
        }

        const auto sm_base = smem.template get_multi_ptr<sycl::access::decorated::no>();
        int8_t* s_xq = reinterpret_cast<int8_t*>(sm_base.get());
        float* s_xd = reinterpret_cast<float*>(sm_base.get() + kSaU32);
        uint32_t* s_w_sg = sm_base.get() + kSaU32 + kSdU32 + (size_t) sgid * kSbU32PerSg;

        for (int st = 0; st < steps; ++st) {
            stage_step_a(grp, tid, col0, st, s_xq, s_xd);
            uint32_t dw0_pk[RT][8], dw1_pk[RT][8];
#pragma unroll
            for (int rt = 0; rt < RT; ++rt) {
                if (active[rt]) {
                    const uint16_t* dp0 = sgm[rt].d + (size_t) row_in_seg[rt] * (size_t) nb + (size_t) st * 128 +
                                          (size_t) gid * 16;
                    const uint16_t* dp1 = dp0 + 8 * (size_t) nb;
                    const df2_u32x4 a0 = *reinterpret_cast<const df2_u32x4*>(dp0);
                    const df2_u32x4 a1 = *reinterpret_cast<const df2_u32x4*>(dp0 + 8);
                    const df2_u32x4 b0 = *reinterpret_cast<const df2_u32x4*>(dp1);
                    const df2_u32x4 b1 = *reinterpret_cast<const df2_u32x4*>(dp1 + 8);
                    dw0_pk[rt][0] = a0[0]; dw0_pk[rt][1] = a0[1]; dw0_pk[rt][2] = a0[2]; dw0_pk[rt][3] = a0[3];
                    dw0_pk[rt][4] = a1[0]; dw0_pk[rt][5] = a1[1]; dw0_pk[rt][6] = a1[2]; dw0_pk[rt][7] = a1[3];
                    dw1_pk[rt][0] = b0[0]; dw1_pk[rt][1] = b0[1]; dw1_pk[rt][2] = b0[2]; dw1_pk[rt][3] = b0[3];
                    dw1_pk[rt][4] = b1[0]; dw1_pk[rt][5] = b1[1]; dw1_pk[rt][6] = b1[2]; dw1_pk[rt][7] = b1[3];
                }
            }
            // Stage 4 blocks (128 B/row x 16 rows) via coalesced 16B vector loads into padded per-warp SLM so cold
            // VRAM reads avoid 8-row strided 16B overfetch and LDS reads stay bank-conflict free.
            for (int bi0 = 0; bi0 < 16; bi0 += 4) {
#pragma unroll
                for (int rt = 0; rt < RT; ++rt) {
                    if (!active[rt]) continue;
#pragma unroll
                    for (int rp = 0; rp < 4; ++rp) {
                        const int idx = rp * 32 + lane;
                        const int rr = idx >> 3;
                        const int c16 = idx & 7;
                        const int h8 = rr >> 3;
                        const int rl = rr & 7;
                        const df2_u32x4 v =
                            df2_load_w16<Q4>(sgm[rt].q, (size_t) row_in_seg[rt], (size_t) n_in, st, bi0, h8, rl, c16);
                        *reinterpret_cast<df2_u32x4*>(
                            s_w_sg + (size_t) rr * kNvRowStrideU32 + (size_t) c16 * 4) = v;
                    }
                    sycl::group_barrier(sg);
#pragma unroll
                    for (int b_sub = 0; b_sub < 4; ++b_sub) {
                        const int bi = bi0 + b_sub;
                        const uint32_t* xp = reinterpret_cast<const uint32_t*>(s_xq + (size_t) gid * kSaStride +
                                                                              (size_t) bi * 32);
                        const uint32_t b0 = xp[tig];
                        const uint32_t b1 = xp[4 + tig];
                        const float xs0 = s_xd[bi * 8 + 2 * tig];
                        const float xs1 = s_xd[bi * 8 + 2 * tig + 1];
                        const uint32_t* w0p = s_w_sg + (size_t) gid * kNvRowStrideU32 + (size_t) b_sub * 8;
                        const uint32_t* w1p = s_w_sg + (size_t) (gid + 8) * kNvRowStrideU32 + (size_t) b_sub * 8;
                        const uint32_t a[4] = {w0p[tig], w1p[tig], w0p[4 + tig], w1p[4 + tig]};
                        int d[4] = {0, 0, 0, 0};
                        xe::nv::mma_s8(d, a, b0, b1);
                        const uint32_t pk0 = dw0_pk[rt][bi >> 1];
                        const uint32_t pk1 = dw1_pk[rt][bi >> 1];
                        const uint16_t db0 = (bi & 1) ? static_cast<uint16_t>(pk0 >> 16)
                                                      : static_cast<uint16_t>(pk0 & 0xFFFFu);
                        const uint16_t db1 = (bi & 1) ? static_cast<uint16_t>(pk1 >> 16)
                                                      : static_cast<uint16_t>(pk1 & 0xFFFFu);
                        const float dw0 = static_cast<float>(sycl::bit_cast<sycl::half>(db0));
                        const float dw1 = static_cast<float>(sycl::bit_cast<sycl::half>(db1));
                        acc[rt][0] = sycl::fma(dw0 * xs0, static_cast<float>(d[0]), acc[rt][0]);
                        acc[rt][1] = sycl::fma(dw0 * xs1, static_cast<float>(d[1]), acc[rt][1]);
                        acc[rt][2] = sycl::fma(dw1 * xs0, static_cast<float>(d[2]), acc[rt][2]);
                        acc[rt][3] = sycl::fma(dw1 * xs1, static_cast<float>(d[3]), acc[rt][3]);
                    }
                    if (RT > 1 || bi0 + 4 < 16) {
                        sycl::group_barrier(sg);
                    }
                }
            }
            if (st + 1 < steps) sycl::group_barrier(grp);
        }

#pragma unroll
        for (int rt = 0; rt < RT; ++rt) {
            if (!active[rt]) continue;
            float* yb = sgm[rt].y;
            const size_t n_out = (size_t) sgm[rt].n_out;
            const size_t r0 = (size_t) row_in_seg[rt] + (size_t) gid;
            yb[(col0 + (size_t) (2 * tig + 0)) * n_out + r0] = acc[rt][0];
            yb[(col0 + (size_t) (2 * tig + 1)) * n_out + r0] = acc[rt][1];
            yb[(col0 + (size_t) (2 * tig + 0)) * n_out + r0 + 8] = acc[rt][2];
            yb[(col0 + (size_t) (2 * tig + 1)) * n_out + r0 + 8] = acc[rt][3];
        }
    }
#endif

#if STRATA_AMD_WMMA
    void wm_body(nd_item<1> it) const {
        constexpr int kBlocksPerWk = 16 / KS_WG;
        constexpr int kDwWords = kBlocksPerWk / 2;
        constexpr int kRowStrideB = kSubB * 32;
        constexpr int kC16Mask = kSubB * 2 - 1;
        constexpr int kC16Shift = (kSubB == 4) ? 3 : 2;
#if defined(__GFX12__)
        constexpr int kAccPerLane = 8;
#else
        constexpr int kAccPerLane = 4;
#endif
        const auto grp = it.get_group();
        const auto sg = it.get_sub_group();
        const int tid = (int) it.get_local_id(0);
        const int sgid = tid >> 5;
        const int lane = tid & 31;
        const int lo = lane & 15;
        const int hi = lane >> 4;
        const int wm = sgid / KS_WG;
        const int wk = sgid % KS_WG;
        const int bi_beg = wk * kBlocksPerWk;
        const int bi_end = bi_beg + kBlocksPerWk;
        const size_t group_linear = it.get_group(0);
        const size_t tile_idx = tiles > 1 ? group_linear / groups : 0;
        const size_t g_idx = tiles > 1 ? group_linear % groups : group_linear;
        const size_t col0 = tile_idx * 8;
        const int row_sg0 = (int) g_idx * WG_ROWS + wm * (RT * 16);

        Df2Seg sgm[RT];
        int row_in_seg[RT];
        bool active[RT];
        float acc[RT][kAccPerLane];
#pragma unroll
        for (int rt = 0; rt < RT; ++rt) {
            const int row_g = row_sg0 + rt * 16;
            active[rt] = row_g < total_rows;
            sgm[rt] = active[rt] ? df2_pick(segs, row_g) : Df2Seg{};
            row_in_seg[rt] = active[rt] ? (row_g - sgm[rt].row0) : 0;
#pragma unroll
            for (int c = 0; c < kAccPerLane; ++c) acc[rt][c] = 0.0f;
        }

        const auto sm_base = smem.template get_multi_ptr<sycl::access::decorated::no>();
        int8_t* s_xq = USE_SLM_A ? reinterpret_cast<int8_t*>(sm_base.get()) : nullptr;
        float* s_xd = USE_SLM_A ? reinterpret_cast<float*>(sm_base.get() + kSaU32) : nullptr;
        uint8_t* s_w_sg = reinterpret_cast<uint8_t*>(sm_base.get() + kSaU32 + kSdU32 + (size_t) sgid * kSbU32PerSg);

        const int half8 = lo >> 3, r8 = lo & 7;
        const int8_t* xq_lo = (!USE_SLM_A && lo < 8) ? (xq + (col0 + (size_t) lo) * (size_t) n_in) : nullptr;
        for (int st = 0; st < steps; ++st) {
            if constexpr (USE_SLM_A) {
                stage_step_a(grp, tid, col0, st, s_xq, s_xd);
            }

            uint32_t dw_pk[RT][kDwWords];
#if defined(__GFX12__)
            const bool need_dw = (hi == 0);
#else
            const bool need_dw = true;
#endif
            if (need_dw) {
#pragma unroll
                for (int rt = 0; rt < RT; ++rt) {
                    if (!active[rt]) continue;
                    const uint16_t* dp = sgm[rt].d + (size_t) row_in_seg[rt] * (size_t) nb +
                                         (size_t) half8 * 8 * (size_t) nb + (size_t) st * 128 +
                                         (size_t) r8 * 16 + (size_t) bi_beg;
                    if constexpr (kDwWords == 8) {
                        const df2_u32x4 d0 = *reinterpret_cast<const df2_u32x4*>(dp);
                        const df2_u32x4 d1 = *reinterpret_cast<const df2_u32x4*>(dp + 8);
                        dw_pk[rt][0] = d0[0]; dw_pk[rt][1] = d0[1]; dw_pk[rt][2] = d0[2]; dw_pk[rt][3] = d0[3];
                        dw_pk[rt][4] = d1[0]; dw_pk[rt][5] = d1[1]; dw_pk[rt][6] = d1[2]; dw_pk[rt][7] = d1[3];
                    } else if constexpr (kDwWords == 4) {
                        const df2_u32x4 d0 = *reinterpret_cast<const df2_u32x4*>(dp);
                        dw_pk[rt][0] = d0[0]; dw_pk[rt][1] = d0[1]; dw_pk[rt][2] = d0[2]; dw_pk[rt][3] = d0[3];
                    } else if constexpr (kDwWords == 2) {
                        const df2_u32x2 d0 = *reinterpret_cast<const df2_u32x2*>(dp);
                        dw_pk[rt][0] = d0[0]; dw_pk[rt][1] = d0[1];
                    } else {
                        dw_pk[rt][0] = *reinterpret_cast<const uint32_t*>(dp);
                    }
                }
            }

            for (int bi0 = bi_beg; bi0 < bi_end; bi0 += kSubB) {
                xe::wmma::s8f a0_v[kSubB], a1_v[kSubB];
                if constexpr (USE_SLM_A) {
#pragma unroll
                    for (int b_sub = 0; b_sub < kSubB; ++b_sub) {
                        const int bi = bi0 + b_sub;
#if defined(__GFX12__)
                        a0_v[b_sub] = (lo < 8)
                                          ? *reinterpret_cast<const xe::wmma::s8f*>(
                                                s_xq + (size_t) lo * kSaStride + (size_t) bi * 32 + (size_t) hi * 8)
                                          : xe::wmma::s8f{0, 0};
                        a1_v[b_sub] = (lo < 8)
                                          ? *reinterpret_cast<const xe::wmma::s8f*>(
                                                s_xq + (size_t) lo * kSaStride + (size_t) bi * 32 + 16 + (size_t) hi * 8)
                                          : xe::wmma::s8f{0, 0};
#else
                        a0_v[b_sub] = (lo < 8)
                                          ? *reinterpret_cast<const xe::wmma::s8f*>(
                                                s_xq + (size_t) lo * kSaStride + (size_t) bi * 32)
                                          : xe::wmma::s8f{0, 0, 0, 0};
                        a1_v[b_sub] = (lo < 8)
                                          ? *reinterpret_cast<const xe::wmma::s8f*>(
                                                s_xq + (size_t) lo * kSaStride + (size_t) bi * 32 + 16)
                                          : xe::wmma::s8f{0, 0, 0, 0};
#endif
                    }
                } else {
#pragma unroll
                    for (int b_sub = 0; b_sub < kSubB; ++b_sub) {
                        const int bi = bi0 + b_sub;
#if defined(__GFX12__)
                        a0_v[b_sub] = xq_lo ? *reinterpret_cast<const xe::wmma::s8f*>(
                                                  xq_lo + (size_t) st * 512 + (size_t) bi * 32 + (size_t) hi * 8)
                                            : xe::wmma::s8f{0, 0};
                        a1_v[b_sub] = xq_lo ? *reinterpret_cast<const xe::wmma::s8f*>(
                                                  xq_lo + (size_t) st * 512 + (size_t) bi * 32 + 16 + (size_t) hi * 8)
                                            : xe::wmma::s8f{0, 0};
#else
                        a0_v[b_sub] = xq_lo ? *reinterpret_cast<const xe::wmma::s8f*>(
                                                  xq_lo + (size_t) st * 512 + (size_t) bi * 32)
                                            : xe::wmma::s8f{0, 0, 0, 0};
                        a1_v[b_sub] = xq_lo ? *reinterpret_cast<const xe::wmma::s8f*>(
                                                  xq_lo + (size_t) st * 512 + (size_t) bi * 32 + 16)
                                            : xe::wmma::s8f{0, 0, 0, 0};
#endif
                    }
                }
#pragma unroll
                for (int rt = 0; rt < RT; ++rt) {
                    if (!active[rt]) continue;
#pragma unroll
                    for (int rp = 0; rp < kSubB; ++rp) {
                        const int idx = rp * 32 + lane;
                        const int rr = idx >> kC16Shift;
                        const int c16 = idx & kC16Mask;
                        const int h8 = rr >> 3;
                        const int rl = rr & 7;
                        const df2_u32x4 v =
                            df2_load_w16<Q4>(sgm[rt].q, (size_t) row_in_seg[rt], (size_t) n_in, st, bi0, h8, rl, c16);
#if defined(__GFX12__)
                        const df2_u32x4 vw = (rr & 8) ? df2_u32x4{v[2], v[3], v[0], v[1]} : v;
                        const int sw = (kSubB == 4) ? (c16 ^ (rr & 7)) : (c16 ^ ((rr >> 1) & 3));
#else
                        const df2_u32x4 vw = v;
                        const int sw = c16 ^ (rr & kC16Mask);
#endif
                        *reinterpret_cast<df2_u32x4*>(s_w_sg + (size_t) rr * kRowStrideB + (size_t) sw * 16) = vw;
                    }
                    sycl::group_barrier(sg);
#pragma unroll
                    for (int b_sub = 0; b_sub < kSubB; ++b_sub) {
                        const int bi = bi0 + b_sub;
#if defined(__GFX12__)
                        const int sw0 = (kSubB == 4) ? ((b_sub * 2) ^ (lo & 7)) : ((b_sub * 2) ^ ((lo >> 1) & 3));
                        const int sw1 = (kSubB == 4) ? ((b_sub * 2 + 1) ^ (lo & 7))
                                                     : ((b_sub * 2 + 1) ^ ((lo >> 1) & 3));
                        const int kh = (hi ^ (lo >> 3)) * 8;
                        const xe::wmma::s8f b0 = *reinterpret_cast<const xe::wmma::s8f*>(
                            s_w_sg + (size_t) lo * kRowStrideB + (size_t) sw0 * 16 + (size_t) kh);
                        const xe::wmma::s8f b1 = *reinterpret_cast<const xe::wmma::s8f*>(
                            s_w_sg + (size_t) lo * kRowStrideB + (size_t) sw1 * 16 + (size_t) kh);
#else
                        const int sw0 = (b_sub * 2) ^ (lo & kC16Mask);
                        const int sw1 = (b_sub * 2 + 1) ^ (lo & kC16Mask);
                        const xe::wmma::s8f b0 = *reinterpret_cast<const xe::wmma::s8f*>(
                            s_w_sg + (size_t) lo * kRowStrideB + (size_t) sw0 * 16);
                        const xe::wmma::s8f b1 = *reinterpret_cast<const xe::wmma::s8f*>(
                            s_w_sg + (size_t) lo * kRowStrideB + (size_t) sw1 * 16);
#endif
                        xe::wmma::iv8 cv{0, 0, 0, 0, 0, 0, 0, 0};
                        cv = xe::wmma::mad_s8(a0_v[b_sub], b0, cv);
                        cv = xe::wmma::mad_s8(a1_v[b_sub], b1, cv);
                        if (need_dw) {
                            const int di = bi - bi_beg;
                            const uint32_t pk = dw_pk[rt][di >> 1];
                            const uint16_t dbits = (di & 1) ? static_cast<uint16_t>(pk >> 16)
                                                            : static_cast<uint16_t>(pk & 0xFFFFu);
                            const float dw_v = static_cast<float>(sycl::bit_cast<sycl::half>(dbits));
                            const size_t xd_off = (size_t) st * 16 + (size_t) bi;
#if defined(__GFX12__)
#pragma unroll
                            for (int c = 0; c < 8; ++c) {
                                const float xs_c = USE_SLM_A ? s_xd[bi * 8 + c]
                                                             : xd[(col0 + (size_t) c) * (size_t) nb + xd_off];
                                acc[rt][c] = sycl::fma(dw_v * xs_c, static_cast<float>(cv[c]), acc[rt][c]);
                            }
#else
#pragma unroll
                            for (int e = 0; e < 4; ++e) {
                                const int c = 2 * e + hi;
                                const float xs_c = USE_SLM_A ? s_xd[bi * 8 + c]
                                                             : xd[(col0 + (size_t) c) * (size_t) nb + xd_off];
                                acc[rt][e] = sycl::fma(dw_v * xs_c, static_cast<float>(cv[e]), acc[rt][e]);
                            }
#endif
                        }
                    }
                    if constexpr (RT > 1) {
                        sycl::group_barrier(sg);
                    } else if (bi0 + kSubB < bi_end || (!USE_SLM_A && st + 1 < steps)) {
                        sycl::group_barrier(sg);
                    }
                }
            }
            if constexpr (USE_SLM_A) {
                if (st + 1 < steps) sycl::group_barrier(grp);
            }
        }

        if constexpr (KS_WG == 1) {
#pragma unroll
            for (int rt = 0; rt < RT; ++rt) {
                if (!active[rt]) continue;
#if defined(__GFX12__)
                if (hi == 0) {
#pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        sgm[rt].y[(col0 + (size_t) c) * (size_t) sgm[rt].n_out + (size_t) row_in_seg[rt] + (size_t) lo] =
                            acc[rt][c];
                    }
                }
#else
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int c = 2 * e + hi;
                    sgm[rt].y[(col0 + (size_t) c) * (size_t) sgm[rt].n_out + (size_t) row_in_seg[rt] + (size_t) lo] =
                        acc[rt][e];
                }
#endif
            }
        } else {
            // s_red aliases sm_base (wave 0's s_w_sg even when !USE_SLM_A), so all waves must finish reading s_w_sg.
            sycl::group_barrier(grp);
            float* s_red = reinterpret_cast<float*>(sm_base.get());
            for (int rt = 0; rt < RT; ++rt) {
#if defined(__GFX12__)
                if (hi == 0) {
#pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        s_red[((wm * KS_WG + wk) * 8 + c) * 16 + lo] = acc[rt][c];
                    }
                }
#else
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int c = 2 * e + hi;
                    s_red[((wm * KS_WG + wk) * 8 + c) * 16 + lo] = acc[rt][e];
                }
#endif
                sycl::group_barrier(grp);
                if (wk == 0 && active[rt]) {
#if defined(__GFX12__)
                    if (hi == 0) {
#pragma unroll
                        for (int c = 0; c < 8; ++c) {
                            float v = 0.0f;
#pragma unroll
                            for (int k = 0; k < KS_WG; ++k) v += s_red[((wm * KS_WG + k) * 8 + c) * 16 + lo];
                            sgm[rt].y[(col0 + (size_t) c) * (size_t) sgm[rt].n_out + (size_t) row_in_seg[rt] +
                                      (size_t) lo] = v;
                        }
                    }
#else
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int c = 2 * e + hi;
                        float v = 0.0f;
#pragma unroll
                        for (int k = 0; k < KS_WG; ++k) v += s_red[((wm * KS_WG + k) * 8 + c) * 16 + lo];
                        sgm[rt].y[(col0 + (size_t) c) * (size_t) sgm[rt].n_out + (size_t) row_in_seg[rt] +
                                  (size_t) lo] = v;
                    }
#endif
                }
                if (rt + 1 < RT) sycl::group_barrier(grp);
            }
        }
    }
#endif

    void run_body(nd_item<1> it) const {
#if defined(__SYCL_DEVICE_ONLY__) && !defined(__NVPTX__) && !defined(__AMDGCN__)
        if constexpr (P == 0 || P == 1) {
            jm_body(it);
            return;
        }
#elif STRATA_NV_MMA
        if constexpr (P == 2) {
            nv_body(it);
            return;
        }
#elif STRATA_AMD_WMMA
        if constexpr (P == 3) {
            wm_body(it);
            return;
        }
#endif
        (void) it;
    }

    [[sycl::reqd_work_group_size(WG), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(SG))]]
    void operator()(nd_item<1> it) const requires(P != 0) {
        run_body(it);
    }
    void operator()(nd_item<1> it) const requires(P == 0) {
        run_body(it);
    }
    // Xe2 XMX16 (P == 0) holds weight/activation/accumulator tiles live across the K-step loop;
    // requesting large-GRF (256) eliminates 128-GRF register spills on Xe2 hardware.
    auto get(sycl::ext::oneapi::experimental::properties_tag) const requires(P == 0) {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>,
            sycl::ext::oneapi::experimental::sub_group_size<STRATA_SUB_GROUP(SG)>};
    }
};

template <int P, int WGN_M, int RT, int KS_WG, bool USE_SLM_A = true, bool Q4 = false>
void gemm_mma_launch(sycl::queue& qu, const Df2Segs& segs, int total_rows, int n_in, const int8_t* xq, const float* xd,
                     int tiles) {
    using K = Df2Q8MmaKernel<P, WGN_M, RT, KS_WG, USE_SLM_A, Q4>;
    const int nb = n_in / 32, steps = nb / 16;
    const size_t groups = ((size_t) total_rows + (size_t) K::WG_ROWS - 1) / (size_t) K::WG_ROWS;
    qu.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> smem(sycl::range<1>(K::kSmemU32), h);
        h.parallel_for(sycl::nd_range<1>(groups * (size_t) tiles * K::WG, K::WG),
                       K{segs, total_rows, n_in, xq, xd, tiles, nb, steps, groups, smem});
    });
}

template <class KT>
bool df2_builds(sycl::queue& q) {
    try {
        (void) sycl::get_kernel_bundle<sycl::bundle_state::executable>(q.get_context(), {q.get_device()},
                                                                       {sycl::get_kernel_id<KT>()});
        return true;
    } catch (const sycl::exception&) {
        return false;
    }
}

template <class KT>
bool df2_mma_fits(const sycl::device& d) {
    return d.get_info<sycl::info::device::local_mem_size>() >= KT::kSmemBytes &&
           d.get_info<sycl::info::device::max_work_group_size>() >= KT::WG;
}

bool df2_reported_i8(const std::vector<sycl::ext::oneapi::experimental::matrix::combination>& combos, size_t m,
                     size_t n, size_t k) {
    namespace mx = sycl::ext::oneapi::experimental::matrix;
    for (const auto& c : combos) {
        const bool mm = c.msize == m || (c.msize == 0 && c.max_msize >= m);
        const bool nn = c.nsize == n || (c.nsize == 0 && c.max_nsize >= n);
        const bool kk = c.ksize == k || (c.ksize == 0 && c.max_ksize >= k);
        if (c.atype == mx::matrix_type::sint8 && c.btype == mx::matrix_type::sint8 &&
            c.ctype == mx::matrix_type::sint32 && c.dtype == mx::matrix_type::sint32 && mm && nn && kk)
            return true;
    }
    return false;
}

template <int N>
bool df2_intel_layout_ok(sycl::queue& q) {
    int* out = sycl::malloc_device<int>(1, q);
    if (out == nullptr) return false;
    int res = 0;
    try {
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<int32_t, 1> pi(sycl::range<1>((size_t) 8 * N), h);
            h.parallel_for(sycl::nd_range<1>(N, N), Df2IntelLayoutCheck<N>{pi, out});
        });
        q.memcpy(&res, out, sizeof(int)).wait();
    } catch (const sycl::exception&) {
        res = 0;
    }
    sycl::free(out, q);
    return res == 1;
}

template <bool Q4>
int detect_df2_mma_path_t(sycl::queue& qu) {
    static core::PerDevice<int> cache;
    return cache.get(qu.get_device(), [&qu] {
        if (no_xmx()) return -1;
        const sycl::device d = qu.get_device();
        if (has_form(d, MatrixForm::wmma)) {
            using K = Df2Q8MmaKernel<3, 2, 1, 2, false, Q4>;
            if (xe::has_sub_group(d, 32) && df2_mma_fits<K>(d) && df2_builds<K>(qu)) return 3;
            return -1;
        }
        if (has_form(d, MatrixForm::mma_s8)) {
            using K = Df2Q8MmaKernel<2, 4, 1, 1, true, Q4>;
            if (xe::has_sub_group(d, 32) && df2_mma_fits<K>(d) && df2_nv_attn_ok(qu) && df2_builds<K>(qu)) return 2;
            return -1;
        }
        const auto combos = matrix_combinations(d);
        if (xe::has_sub_group(d, 16) && df2_reported_i8(combos, 8, 16, 32)) {
            using K = Df2Q8MmaKernel<0, 4, 1, 1, true, Q4>;
            if (df2_mma_fits<K>(d) && df2_builds<K>(qu) && df2_intel_layout_ok<16>(qu)) return 0;
        }
        if (xe::has_sub_group(d, 8) && df2_reported_i8(combos, 8, 8, 32)) {
            using K = Df2Q8MmaKernel<1, 8, 1, 1, true, Q4>;
            if (df2_mma_fits<K>(d) && df2_builds<K>(qu) && df2_intel_layout_ok<8>(qu)) return 1;
        }
        return -1;
    });
}

int detect_df2_mma_path(sycl::queue& qu, bool q4) {
    return q4 ? detect_df2_mma_path_t<true>(qu) : detect_df2_mma_path_t<false>(qu);
}

// Warp row-split & MMA GEMM table:
//   0: SG32 W1 R1    1: SG32 W2 R2    2: SG32 W4 R1    3: SG32 W4 R2
//   4: PAIR16 P1 R1  5: PAIR16 P2 R1  6: PAIR16 P2 R2  (SG16 devices)
//   7..8:   Intel Xe2 XMX16 (w4r1, w4r2)               (Q8, NC==8)
//   9..10:  Intel Alchemist XMX8 (w4r2, w8r1)          (Q8, NC==8)
//   11..13: NVIDIA sm_80+ mma_s8 (w2r1, w4r1, w4r2)    (Q8, NC==8)
//   14..21: AMD RDNA3/4 WMMA (w1r1, w2r1, w4r2, k2, k4, k8, k2 slm, k4 slm) (Q8, NC==8)
const char* gemm_variant_name(int v) {
    switch (v) {
        case 0: return "sg32 w1r1";
        case 1: return "sg32 w2r2";
        case 2: return "sg32 w4r1";
        case 3: return "sg32 w4r2";
        case 4: return "pair16 p1r1";
        case 5: return "pair16 p2r1";
        case 6: return "pair16 p2r2";
        case 7: return "xmx16 w4r1";
        case 8: return "xmx16 w4r2";
        case 9: return "xmx8 w4r2";
        case 10: return "xmx8 w8r1";
        case 11: return "nv mma w2r1";
        case 12: return "nv mma w4r1";
        case 13: return "nv mma w4r2";
        case 14: return "wmma w1r1";
        case 15: return "wmma w2r1";
        case 16: return "wmma w4r2";
        case 17: return "wmma k2";
        case 18: return "wmma k4";
        case 19: return "wmma k8";
        case 20: return "wmma k2 slm";
        case 21: return "wmma k4 slm";
        default: return "sg32";
    }
}

void gemm_dispatch(int v, bool q4, sycl::queue& qu, const Df2Segs& segs, int total_rows, int n_in, const int8_t* xq,
                   const float* xd, int ncols, int tiles) {
    if (q4) {
        switch (v) {
            case 0: gemm_sg32_nc<1, 1, true>(qu, segs, total_rows, n_in, xq, xd, ncols, tiles); break;
            case 1: gemm_sg32_nc<2, 2, true>(qu, segs, total_rows, n_in, xq, xd, ncols, tiles); break;
            case 2: gemm_sg32_nc<4, 1, true>(qu, segs, total_rows, n_in, xq, xd, ncols, tiles); break;
            case 3: gemm_sg32_nc<4, 2, true>(qu, segs, total_rows, n_in, xq, xd, ncols, tiles); break;
            case 4: gemm_pair16_nc<1, 1, true>(qu, segs, total_rows, n_in, xq, xd, ncols, tiles); break;
            case 5: gemm_pair16_nc<2, 1, true>(qu, segs, total_rows, n_in, xq, xd, ncols, tiles); break;
            case 6: gemm_pair16_nc<2, 2, true>(qu, segs, total_rows, n_in, xq, xd, ncols, tiles); break;
            case 7: gemm_mma_launch<0, 4, 1, 1, true, true>(qu, segs, total_rows, n_in, xq, xd, tiles); break;
            case 8: gemm_mma_launch<0, 4, 2, 1, true, true>(qu, segs, total_rows, n_in, xq, xd, tiles); break;
            case 9: gemm_mma_launch<1, 4, 2, 1, true, true>(qu, segs, total_rows, n_in, xq, xd, tiles); break;
            case 10: gemm_mma_launch<1, 8, 1, 1, true, true>(qu, segs, total_rows, n_in, xq, xd, tiles); break;
            case 11: gemm_mma_launch<2, 2, 1, 1, true, true>(qu, segs, total_rows, n_in, xq, xd, tiles); break;
            case 12: gemm_mma_launch<2, 4, 1, 1, true, true>(qu, segs, total_rows, n_in, xq, xd, tiles); break;
            case 13: gemm_mma_launch<2, 4, 2, 1, true, true>(qu, segs, total_rows, n_in, xq, xd, tiles); break;
            case 14: gemm_mma_launch<3, 1, 1, 1, false, true>(qu, segs, total_rows, n_in, xq, xd, tiles); break;
            case 15: gemm_mma_launch<3, 2, 1, 1, false, true>(qu, segs, total_rows, n_in, xq, xd, tiles); break;
            case 16: gemm_mma_launch<3, 4, 2, 1, false, true>(qu, segs, total_rows, n_in, xq, xd, tiles); break;
            case 17: gemm_mma_launch<3, 2, 1, 2, false, true>(qu, segs, total_rows, n_in, xq, xd, tiles); break;
            case 18: gemm_mma_launch<3, 1, 1, 4, false, true>(qu, segs, total_rows, n_in, xq, xd, tiles); break;
            case 19: gemm_mma_launch<3, 1, 1, 8, false, true>(qu, segs, total_rows, n_in, xq, xd, tiles); break;
            case 20: gemm_mma_launch<3, 2, 1, 2, true, true>(qu, segs, total_rows, n_in, xq, xd, tiles); break;
            case 21: gemm_mma_launch<3, 1, 1, 4, true, true>(qu, segs, total_rows, n_in, xq, xd, tiles); break;
            default: gemm_sg32_nc<2, 2, true>(qu, segs, total_rows, n_in, xq, xd, ncols, tiles); break;
        }
    } else {
        switch (v) {
            case 0: gemm_sg32_nc<1, 1, false>(qu, segs, total_rows, n_in, xq, xd, ncols, tiles); break;
            case 1: gemm_sg32_nc<2, 2, false>(qu, segs, total_rows, n_in, xq, xd, ncols, tiles); break;
            case 2: gemm_sg32_nc<4, 1, false>(qu, segs, total_rows, n_in, xq, xd, ncols, tiles); break;
            case 3: gemm_sg32_nc<4, 2, false>(qu, segs, total_rows, n_in, xq, xd, ncols, tiles); break;
            case 4: gemm_pair16_nc<1, 1, false>(qu, segs, total_rows, n_in, xq, xd, ncols, tiles); break;
            case 5: gemm_pair16_nc<2, 1, false>(qu, segs, total_rows, n_in, xq, xd, ncols, tiles); break;
            case 6: gemm_pair16_nc<2, 2, false>(qu, segs, total_rows, n_in, xq, xd, ncols, tiles); break;
            case 7: gemm_mma_launch<0, 4, 1, 1, true>(qu, segs, total_rows, n_in, xq, xd, tiles); break;
            case 8: gemm_mma_launch<0, 4, 2, 1, true>(qu, segs, total_rows, n_in, xq, xd, tiles); break;
            case 9: gemm_mma_launch<1, 4, 2, 1, true>(qu, segs, total_rows, n_in, xq, xd, tiles); break;
            case 10: gemm_mma_launch<1, 8, 1, 1, true>(qu, segs, total_rows, n_in, xq, xd, tiles); break;
            case 11: gemm_mma_launch<2, 2, 1, 1, true>(qu, segs, total_rows, n_in, xq, xd, tiles); break;
            case 12: gemm_mma_launch<2, 4, 1, 1, true>(qu, segs, total_rows, n_in, xq, xd, tiles); break;
            case 13: gemm_mma_launch<2, 4, 2, 1, true>(qu, segs, total_rows, n_in, xq, xd, tiles); break;
            case 14: gemm_mma_launch<3, 1, 1, 1, false>(qu, segs, total_rows, n_in, xq, xd, tiles); break;
            case 15: gemm_mma_launch<3, 2, 1, 1, false>(qu, segs, total_rows, n_in, xq, xd, tiles); break;
            case 16: gemm_mma_launch<3, 4, 2, 1, false>(qu, segs, total_rows, n_in, xq, xd, tiles); break;
            case 17: gemm_mma_launch<3, 2, 1, 2, false>(qu, segs, total_rows, n_in, xq, xd, tiles); break;
            case 18: gemm_mma_launch<3, 1, 1, 4, false>(qu, segs, total_rows, n_in, xq, xd, tiles); break;
            case 19: gemm_mma_launch<3, 1, 1, 8, false>(qu, segs, total_rows, n_in, xq, xd, tiles); break;
            case 20: gemm_mma_launch<3, 2, 1, 2, true>(qu, segs, total_rows, n_in, xq, xd, tiles); break;
            case 21: gemm_mma_launch<3, 1, 1, 4, true>(qu, segs, total_rows, n_in, xq, xd, tiles); break;
            default: gemm_sg32_nc<2, 2, false>(qu, segs, total_rows, n_in, xq, xd, ncols, tiles); break;
        }
    }
}

void gemm_append_mma_cands(const sycl::device& d, int mma_path, std::vector<int>& cands) {
    switch (mma_path) {
        case 0:
            cands.push_back(7);
            if (df2_mma_fits<Df2Q8MmaKernel<0, 4, 2, 1, true>>(d)) cands.push_back(8);
            break;
        case 1:
            cands.push_back(10);
            if (df2_mma_fits<Df2Q8MmaKernel<1, 4, 2, 1, true>>(d)) cands.push_back(9);
            break;
        case 2:
            cands.push_back(12);
            if (df2_mma_fits<Df2Q8MmaKernel<2, 2, 1, 1, true>>(d)) cands.push_back(11);
            if (df2_mma_fits<Df2Q8MmaKernel<2, 4, 2, 1, true>>(d)) cands.push_back(13);
            break;
        case 3:
            cands.push_back(17);
            if (df2_mma_fits<Df2Q8MmaKernel<3, 1, 1, 1, false>>(d)) cands.push_back(14);
            if (df2_mma_fits<Df2Q8MmaKernel<3, 2, 1, 1, false>>(d)) cands.push_back(15);
            if (df2_mma_fits<Df2Q8MmaKernel<3, 4, 2, 1, false>>(d)) cands.push_back(16);
            if (df2_mma_fits<Df2Q8MmaKernel<3, 1, 1, 4, false>>(d)) cands.push_back(18);
            if (df2_mma_fits<Df2Q8MmaKernel<3, 1, 1, 8, false>>(d)) cands.push_back(19);
            if (df2_mma_fits<Df2Q8MmaKernel<3, 2, 1, 2, true>>(d)) cands.push_back(20);
            if (df2_mma_fits<Df2Q8MmaKernel<3, 1, 1, 4, true>>(d)) cands.push_back(21);
            break;
        default: break;
    }
}

void gemm_run_group(sycl::queue& qu, const Df2Segs& segs, int total_rows, bool q4, int n_in, const int8_t* xqp,
                    const float* xd, int ncols, int tiles) {
    const char* mode_env = strata::env_get("DF2_GEMM_PAIR16");
    int pair_mode = 0;   // 0 = auto, -1 = sg32 only, 1 = pair16 only
    if (mode_env && *mode_env && std::string(mode_env) != "auto") {
        if (mode_env[0] == '1' && mode_env[1] == '\0') pair_mode = 1;
        else if (mode_env[0] == '0' && mode_env[1] == '\0') pair_mode = -1;
        else throw std::runtime_error("XESTRATA_DF2_GEMM_PAIR16 must be auto, 0 or 1");
    }
    const char* mma_env = strata::env_get("DF2_GEMM_MMA");
    int mma_mode = 0;    // 0 = auto, -1 = mma off, 1 = mma only (when !q4 && ncols == 8)
    if (mma_env && *mma_env && std::string(mma_env) != "auto") {
        if (mma_env[0] == '1' && mma_env[1] == '\0') mma_mode = 1;
        else if (mma_env[0] == '0' && mma_env[1] == '\0') mma_mode = -1;
        else throw std::runtime_error("XESTRATA_DF2_GEMM_MMA must be auto, 0 or 1");
    }
    bool sg16 = false;
    if (pair_mode >= 0) {
        sg16 = xe::has_sub_group(qu.get_device(), 16);
        if (pair_mode == 1 && !sg16) throw std::runtime_error("XESTRATA_DF2_GEMM_PAIR16 needs subgroup size 16");
    }
    const bool mma_shape = (ncols == 8);
    int mma_path = -1;
    if (mma_shape && mma_mode >= 0) {
        mma_path = detect_df2_mma_path(qu, q4);
        if (mma_mode == 1 && mma_path < 0) throw std::runtime_error("XESTRATA_DF2_GEMM_MMA needs INT8 matrix support");
    }
    if (mma_shape && mma_mode == 1 && pair_mode == 1) {
        throw std::runtime_error("XESTRATA_DF2_GEMM_MMA=1 and XESTRATA_DF2_GEMM_PAIR16=1 conflict");
    }
    const int eff_mma = (mma_shape && mma_path >= 0) ? mma_mode : -1;
    const int eff_mode = (pair_mode + 1) * 4 + (eff_mma + 1);
    std::vector<int> cands;
    if (mma_shape && mma_mode == 1) {
        gemm_append_mma_cands(qu.get_device(), mma_path, cands);
    } else if (pair_mode == 1) {
        cands = {4, 5, 6};
    } else {
        if (mma_shape && mma_mode == 0 && mma_path >= 0) gemm_append_mma_cands(qu.get_device(), mma_path, cands);
        cands.insert(cands.end(), {0, 1, 2, 3});
        if (pair_mode == 0 && sg16) cands.insert(cands.end(), {4, 5, 6});
    }
    using Key = std::tuple<int, int, int, bool, int>;
    static core::TimedCache<sycl::device, Key, int> choices;
    const Key key{total_rows, n_in, ncols, q4, eff_mode};
    int pick = !cands.empty() ? cands[0] : 1;
    if (mma_mode != 1) {
        const bool mma_auto = mma_shape && mma_mode == 0 && mma_path >= 0;
        if (pair_mode == 1 || (sg16 && pair_mode == 0 && !mma_auto)) pick = total_rows <= 1024 ? 5 : 6;
        else if (mma_auto) pick = cands[0];
        else pick = 1;
    }
    if (const auto cached = choices.get(qu.get_device(), key)) {
        pick = *cached;
    } else if (core::timing_depth == 0 &&
               qu.ext_oneapi_get_state() != sycl::ext::oneapi::experimental::queue_state::recording) {
        const bool first = g_gemm_warmed.put_first(qu.get_device(), 0, true, [](int) { return true; }).second;
        std::vector<core::TimedCandidate> trials;
        trials.reserve(cands.size());
        for (int v : cands) {
            trials.push_back({[&, v] {
                for (int r = 0; r < 4; ++r) gemm_dispatch(v, q4, qu, segs, total_rows, n_in, xqp, xd, ncols, 1);
                return true;
            }, 1.0});
        }
        const auto measured = core::timed_choice(trials, [&] { qu.wait_and_throw(); }, 5, 1.03, first ? 0.005 : 0.0);
        pick = choices.put(qu.get_device(), key, cands[(size_t) measured.pick]);
        size_t base_idx = 0;
        for (size_t i = 0; i < cands.size(); ++i) {
            if (cands[i] == 0) {
                base_idx = i;
                break;
            }
        }
        std::fprintf(stderr, "xestrata: DFlash2 %s GEMM %s (%d x %d x %d; %.1f us vs %.1f us baseline)\n",
                     q4 ? "Q4" : "Q8", gemm_variant_name(pick), total_rows, n_in, ncols,
                     measured.seconds[(size_t) measured.pick] * 1e6 / 4, measured.seconds[base_idx] * 1e6 / 4);
    }
    gemm_dispatch(pick, q4, qu, segs, total_rows, n_in, xqp, xd, ncols, tiles);
}

}  // namespace

void df2_gemm(const Df2Mat* mats, int n, const void* xq, const float* xd, int n_in, int ncols, void* stream) {
    if (n < 1 || n > 5 || n_in % 512 != 0 || ncols < 1 || ncols > kDf2ContextRows)
        throw std::invalid_argument("df2_gemm: unsupported shape");
    // A work-group still computes at most 8 columns. Pack the full tiles into one launch per weight format;
    // the remainder uses the existing narrow kernel, with the same reductions and no extra scratch.
    const int tiles = std::max(1, ncols / 8);
    const int width = std::min(ncols, 8);
    sycl::queue& qu = Q(stream);
    const int8_t* xqp = static_cast<const int8_t*>(xq);
    // Fuse contiguous matrices that share the same weight format (q4 vs q8) into one Df2Segs launch.
    for (int i = 0; i < n;) {
        Df2Segs segs{};
        int total_rows = 0;
        const bool q4 = mats[i].q4;
        while (i < n && mats[i].q4 == q4) {
            if (mats[i].n_out % 16 != 0) throw std::invalid_argument("df2_gemm: n_out must be a multiple of 16");
            const uint8_t* w = static_cast<const uint8_t*>(mats[i].w);
            const size_t plane = q4 ? (size_t) mats[i].n_out * n_in / 2 : (size_t) mats[i].n_out * n_in;
            const uint16_t* dpl = reinterpret_cast<const uint16_t*>(w + plane);
            segs.s[segs.n++] = Df2Seg{w, dpl, mats[i].y, mats[i].n_out, total_rows};
            total_rows += mats[i].n_out;
            ++i;
        }
        gemm_run_group(qu, segs, total_rows, q4, n_in, xqp, xd, width, tiles);
    }
    const int done = width * tiles;
    if (done < ncols) {
        Df2Mat tail[5];
        for (int i = 0; i < n; ++i)
            tail[i] = {mats[i].w, mats[i].y + (size_t) done * mats[i].n_out, mats[i].n_out, mats[i].q4};
        df2_gemm(tail, n, xqp + (size_t) done * n_in, xd + (size_t) done * (n_in / 32), n_in, ncols - done, stream);
    }
}


void df2_quant_rows(const float* x, int K, int ncols, void* xq, float* xd, void* stream) {
    int8_t* xqi = static_cast<int8_t*>(xq);
    Q(stream).parallel_for(sycl::nd_range<2>({(size_t) ncols, (size_t) ((K / 32 + 7) / 8) * 256}, {1, 256}),
                           [=](nd_item<2> it) DF2_SG32 {
        const sycl::sub_group sg = it.get_sub_group();
        const int col = (int) it.get_group(0), blk = (int) it.get_group(1) * 8 + (int) (it.get_local_id(1) >> 5);
        const int lane = (int) sg.get_local_linear_id();
        if (blk * 32 >= K) return;
        quant_block(sg, x[(size_t) col * K + (size_t) blk * 32 + lane], blk, col, K, xqi, xd);
    });
}

void df2_rms_quant(const float* h, const float* gamma, float* xn, int rows, int N, float eps, void* xq, float* xd,
                   void* stream) {
    int8_t* xqi = static_cast<int8_t*>(xq);
    Q(stream).submit([&](sycl::handler& hd) {
        sycl::local_accessor<float, 1> red(8, hd);
        hd.parallel_for(sycl::nd_range<1>((size_t) rows * 256, 256), [=](nd_item<1> it) DF2_SG32 {
            const sycl::sub_group sg = it.get_sub_group();
            const int col = (int) it.get_group(0), tid = (int) it.get_local_id(0), warp = tid >> 5, lane = tid & 31;
            float ss = 0.0f;
            for (int i = tid; i < N; i += 256) { const float v = h[(size_t) col * N + i]; ss += v * v; }
            for (int o = 16; o > 0; o >>= 1) ss += xorf(sg, ss, o);
            if (lane == 0) red[warp] = ss;
            sycl::group_barrier(it.get_group());
            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) tot += red[w];
            const float scale = sycl::rsqrt(tot / (float) N + eps);
            for (int blk = warp; blk * 32 < N; blk += 8) {
                const int i = blk * 32 + lane;
                const float v = h[(size_t) col * N + i] * scale * gamma[i];
                if (xn) xn[(size_t) col * N + i] = v;
                quant_block(sg, v, blk, col, N, xqi, xd);
            }
        });
    });
}

void df2_conv_quant(const float* x, const float* dyn, int dyn_stride, const float* base, int rows, int H, int group,
                    void* xq, float* xd, void* stream) {
    int8_t* xqi = static_cast<int8_t*>(xq);
    Q(stream).parallel_for(sycl::nd_range<2>({(size_t) rows, (size_t) ((H / 32 + 7) / 8) * 256}, {1, 256}),
                           [=](nd_item<2> it) DF2_SG32 {
        const sycl::sub_group sg = it.get_sub_group();
        const int b = (int) it.get_group(0), blk = (int) it.get_group(1) * 8 + (int) (it.get_local_id(1) >> 5);
        const int lane = (int) sg.get_local_linear_id();
        if (blk * 32 >= H) return;
        const int c = blk * 32 + lane, groups = H / group;
        float acc = 0.0f;
#pragma unroll
        for (int o = 0; o < 2; ++o) {
            if (b - o < 0) continue;
            const float k = base[o * H + c] + dyn[(size_t) b * dyn_stride + (size_t) o * groups + c / group];
            acc = sycl::fma(k, x[(size_t) (b - o) * H + c], acc);
        }
        quant_block(sg, acc, blk, b, H, xqi, xd);
    });
}

namespace {

// MAXJ blocks of 32 a sub-group, the row's values held in registers between the norm's sum and its scaling: 12 for
// H <= 3072 (Qwen3.8-Flash-Next's drafter, 2560), 16 for H <= 4096 (GLM-5.3-Flash's)
template <int MAXJ>
void conv_rms_quant_launch(const float* x, const float* dyn, int dyn_stride, const float* base, float* h,
                           const float* gamma, float* xn, int rows, int H, int group, float eps, void* xq, float* xd,
                           void* stream) {
    int8_t* xqi = static_cast<int8_t*>(xq);
    Q(stream).submit([&](sycl::handler& hd) {
        sycl::local_accessor<float, 1> red(8, hd);
        hd.parallel_for(sycl::nd_range<1>((size_t) rows * 256, 256), [=](nd_item<1> it) DF2_SG32 {
            const sycl::sub_group sg = it.get_sub_group();
            const int b = (int) it.get_group(0), tid = (int) it.get_local_id(0), warp = tid >> 5, lane = tid & 31;
            const int groups = H / group, nb = H / 32;
            float v[MAXJ];
            float ss = 0.0f;
#pragma unroll
            for (int j = 0; j < MAXJ; ++j) {
                const int blk = warp + j * 8;
                v[j] = 0.0f;
                if (blk < nb) {
                    const int c = blk * 32 + lane;
                    float acc = 0.0f;
#pragma unroll
                    for (int o = 0; o < 2; ++o) {
                        if (b - o < 0) continue;
                        const float k = base[o * H + c] + dyn[(size_t) b * dyn_stride + (size_t) o * groups + c / group];
                        acc = sycl::fma(k, x[(size_t) (b - o) * H + c], acc);
                    }
                    v[j] = h[(size_t) b * H + c] + acc;
                    h[(size_t) b * H + c] = v[j];
                    ss += v[j] * v[j];
                }
            }
            for (int o = 16; o > 0; o >>= 1) ss += xorf(sg, ss, o);
            if (lane == 0) red[warp] = ss;
            sycl::group_barrier(it.get_group());
            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) tot += red[w];
            const float scale = sycl::rsqrt(tot / (float) H + eps);
#pragma unroll
            for (int j = 0; j < MAXJ; ++j) {
                const int blk = warp + j * 8;
                if (blk < nb) {
                    const int c = blk * 32 + lane;
                    const float y = v[j] * scale * gamma[c];
                    if (xn) xn[(size_t) b * H + c] = y;
                    quant_block(sg, y, blk, b, H, xqi, xd);
                }
            }
        });
    });
}

}  // namespace

void df2_conv_rms_quant(const float* x, const float* dyn, int dyn_stride, const float* base, float* h,
                        const float* gamma, float* xn, int rows, int H, int group, float eps, void* xq, float* xd,
                        void* stream) {
    if (H <= 3072) conv_rms_quant_launch<12>(x, dyn, dyn_stride, base, h, gamma, xn, rows, H, group, eps, xq, xd, stream);
    else if (H <= 4096) conv_rms_quant_launch<16>(x, dyn, dyn_stride, base, h, gamma, xn, rows, H, group, eps, xq, xd, stream);
    else throw std::invalid_argument("df2_conv_rms_quant: H too large");
}

void df2_swiglu_quant(const float* gate, const float* up, int rows, int I, void* xq, float* xd, void* stream) {
    int8_t* xqi = static_cast<int8_t*>(xq);
    Q(stream).parallel_for(sycl::nd_range<2>({(size_t) rows, (size_t) ((I / 32 + 7) / 8) * 256}, {1, 256}),
                           [=](nd_item<2> it) DF2_SG32 {
        const sycl::sub_group sg = it.get_sub_group();
        const int b = (int) it.get_group(0), blk = (int) it.get_group(1) * 8 + (int) (it.get_local_id(1) >> 5);
        const int lane = (int) sg.get_local_linear_id();
        if (blk * 32 >= I) return;
        const size_t i = (size_t) b * I + (size_t) blk * 32 + lane;
        const float g = gate[i];
        quant_block(sg, g / (1.0f + sycl::exp(-g)) * up[i], blk, b, I, xqi, xd);
    });
}

void df2_q8_tile(const void* blocks_, void* qs_, void* dpl_, int n_in, int64_t count, void* stream) {
    const uint8_t* blocks = static_cast<const uint8_t*>(blocks_);
    uint8_t* qs = static_cast<uint8_t*>(qs_);
    uint16_t* dpl = static_cast<uint16_t*>(dpl_);
    Q(stream).parallel_for(sycl::nd_range<1>((size_t) ((count + 255) / 256) * 256, 256), [=](nd_item<1> it) {
        const int64_t b = (int64_t) it.get_global_id(0);
        if (b >= count) return;
        const int nb = n_in / 32;
        const int64_t row = b / nb;
        const int blk = (int) (b % nb);
        const int64_t g = row / 8;
        const int r = (int) (row % 8), st = blk / 16, bi = blk % 16;
        const uint8_t* src = blocks + b * 34;
        dpl[(g * 8 * nb) + (int64_t) st * 128 + (int64_t) r * 16 + bi] = (uint16_t) src[0] | ((uint16_t) src[1] << 8);
        uint8_t* o = qs + g * 8 * n_in + (int64_t) st * 4096 + (int64_t) r * 512 + (int64_t) bi * 32;
        for (int i = 0; i < 32; ++i) o[i] = src[2 + i];
    });
}

void df2_q4_tile(const void* blocks_, void* qs_, void* dpl_, int n_in, int64_t count, void* stream) {
    const uint8_t* blocks = static_cast<const uint8_t*>(blocks_);
    uint8_t* qs = static_cast<uint8_t*>(qs_);
    uint16_t* dpl = static_cast<uint16_t*>(dpl_);
    Q(stream).parallel_for(sycl::nd_range<1>((size_t) ((count + 255) / 256) * 256, 256), [=](nd_item<1> it) {
        const int64_t b = (int64_t) it.get_global_id(0);
        if (b >= count) return;
        const int nb = n_in / 32;
        const int64_t row = b / nb;
        const int blk = (int) (b % nb);
        const int64_t g = row / 8;
        const int r = (int) (row % 8), st = blk / 16, bi = blk % 16;
        const uint8_t* src = blocks + b * 18;
        dpl[(g * 8 * nb) + (int64_t) st * 128 + (int64_t) r * 16 + bi] = (uint16_t) src[0] | ((uint16_t) src[1] << 8);
#pragma unroll
        for (int half = 0; half < 2; ++half) {   // values half * 16 .. +15 of the block
            uint32_t wd[2];
#pragma unroll
            for (int w = 0; w < 2; ++w) {   // word w: byte p = (value w*8+p, value w*8+4+p) as (low, high) nibble
                uint32_t v = 0;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const uint8_t b_lo = src[2 + w * 8 + p], b_hi = src[2 + w * 8 + 4 + p];
                    const uint32_t q_lo = half == 0 ? (b_lo & 15u) : (b_lo >> 4), q_hi = half == 0 ? (b_hi & 15u) : (b_hi >> 4);
                    v |= (q_lo | (q_hi << 4)) << (p * 8);
                }
                wd[w] = v;
            }
            uint8_t* o = qs + g * 8 * (n_in / 2) + (int64_t) st * 2048 + (int64_t) r * 256 + (int64_t) (bi * 2 + half) * 8;
            for (int i = 0; i < 4; ++i) { o[i] = (uint8_t) (wd[0] >> (8 * i)); o[4 + i] = (uint8_t) (wd[1] >> (8 * i)); }
        }
    });
}

// ---- top-16: 64 partial blocks a row, then the merge of their 16 each
namespace {
constexpr int TK_CHUNK_MAX = 4096;
inline bool better(float va, int ia, float vb, int ib) { return va > vb || (va == vb && ia < ib); }

template <int kPerThread>
void launch_df2_topk_pass1(sycl::queue& qu, const float* logits, int n, int rows, float* cval, int32_t* cidx) {
    // Keep each thread's chunk slice in registers (eliminating the 16 KiB SLM vals[4096] array) and double-buffer
    // the 8-warp reduction slots so each top-k step needs only a single work-group barrier instead of two.
    qu.submit([&](sycl::handler& hd) {
        sycl::local_accessor<float, 1> wv(16, hd);
        sycl::local_accessor<int, 1> wi(16, hd);
        hd.parallel_for(sycl::nd_range<2>({(size_t) rows, (size_t) kDf2TopBlocks * 256}, {1, 256}),
                        [=](nd_item<2> it) DF2_SG32 {
            const sycl::sub_group sg = it.get_sub_group();
            const int row = (int) it.get_group(0), blk = (int) it.get_group(1), tid = (int) it.get_local_id(1);
            const int cs = (n + kDf2TopBlocks - 1) / kDf2TopBlocks;
            const int c0 = blk * cs, c1 = sycl::min(c0 + cs, n);
            float rv[kPerThread];
            float tbv = -INFINITY;
            int tbi = 0x7fffffff;
#pragma unroll
            for (int j = 0; j < kPerThread; ++j) {
                const int i = tid + j * 256;
                const float x = (i < cs && c0 + i < c1) ? logits[(size_t) row * n + c0 + i] : -INFINITY;
                rv[j] = x;
                if (better(x, i, tbv, tbi)) { tbv = x; tbi = i; }
            }
            for (int k = 0; k < kDf2TopK; ++k) {
                float bv = tbv;
                int bi = tbi;
                for (int o = 16; o > 0; o >>= 1) {
                    const float ov = xorf(sg, bv, o);
                    const int oi = xori(sg, bi, o);
                    if (better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
                }
                const int base = (k & 1) * 8;
                if ((tid & 31) == 0) { wv[base + (tid >> 5)] = bv; wi[base + (tid >> 5)] = bi; }
                sycl::group_barrier(it.get_group());
                float v = wv[base];
                int ix = wi[base];
#pragma unroll
                for (int w = 1; w < 8; ++w) {
                    const float cand_v = wv[base + w];
                    const int cand_i = wi[base + w];
                    if (better(cand_v, cand_i, v, ix)) { v = cand_v; ix = cand_i; }
                }
                if (tid == 0) {
                    const size_t o = ((size_t) row * kDf2TopBlocks + blk) * kDf2TopK + k;
                    cval[o] = v;
                    cidx[o] = v == -INFINITY ? -1 : c0 + ix;
                }
                if (k + 1 < kDf2TopK && v != -INFINITY && (ix & 255) == tid) {
                    rv[ix >> 8] = -INFINITY;
                    tbv = -INFINITY;
                    tbi = 0x7fffffff;
#pragma unroll
                    for (int j = 0; j < kPerThread; ++j) {
                        const float x = rv[j];
                        const int i = tid + j * 256;
                        if (better(x, i, tbv, tbi)) { tbv = x; tbi = i; }
                    }
                }
            }
        });
    });
}
}  // namespace

void df2_topk(const float* logits, int n, const int32_t* idx_map, int rows, uint32_t* scratch, float* val, int32_t* tok,
              void* stream) {
    const int cs = (n + kDf2TopBlocks - 1) / kDf2TopBlocks;
    if (cs > TK_CHUNK_MAX) throw std::invalid_argument("df2_topk: too many logits per row");
    float* cval = reinterpret_cast<float*>(scratch);
    int32_t* cidx = reinterpret_cast<int32_t*>(scratch + (size_t) rows * kDf2TopBlocks * kDf2TopK);
    sycl::queue& qu = Q(stream);
    if (cs <= 2048) {
        launch_df2_topk_pass1<8>(qu, logits, n, rows, cval, cidx);
    } else {
        launch_df2_topk_pass1<16>(qu, logits, n, rows, cval, cidx);
    }
    qu.submit([&](sycl::handler& hd) {
        constexpr int NC = kDf2TopBlocks * kDf2TopK;
        constexpr int kPerThread = (NC + 255) / 256;
        sycl::local_accessor<float, 1> wv(16, hd);
        sycl::local_accessor<int, 1> wi(16, hd), wp(16, hd);
        hd.parallel_for(sycl::nd_range<1>((size_t) rows * 256, 256), [=](nd_item<1> it) DF2_SG32 {
            const sycl::sub_group sg = it.get_sub_group();
            const int row = (int) it.get_group(0), tid = (int) it.get_local_id(0);
            float rv[kPerThread];
            int ri[kPerThread];
            float tbv = -INFINITY;
            int tbi = 0x7fffffff, tbp = -1;
#pragma unroll
            for (int j = 0; j < kPerThread; ++j) {
                const int i = tid + j * 256;
                if (i < NC) {
                    const float x = cval[(size_t) row * NC + i];
                    const int ix = cidx[(size_t) row * NC + i];
                    rv[j] = x;
                    ri[j] = ix;
                    if (ix >= 0 && better(x, ix, tbv, tbi)) { tbv = x; tbi = ix; tbp = i; }
                } else {
                    rv[j] = -INFINITY;
                    ri[j] = -1;
                }
            }
            for (int k = 0; k < kDf2TopK; ++k) {
                float bv = tbv;
                int bi = tbi, bp = tbp;
                for (int o = 16; o > 0; o >>= 1) {
                    const float ov = xorf(sg, bv, o);
                    const int oi = xori(sg, bi, o);
                    const int op = xori(sg, bp, o);
                    if (better(ov, oi, bv, bi)) { bv = ov; bi = oi; bp = op; }
                }
                const int base = (k & 1) * 8;
                if ((tid & 31) == 0) {
                    wv[base + (tid >> 5)] = bv;
                    wi[base + (tid >> 5)] = bi;
                    wp[base + (tid >> 5)] = bp;
                }
                sycl::group_barrier(it.get_group());
                float v = wv[base];
                int ix = wi[base], p = wp[base];
#pragma unroll
                for (int w = 1; w < 8; ++w) {
                    const float cand_v = wv[base + w];
                    const int cand_i = wi[base + w];
                    const int cand_p = wp[base + w];
                    if (better(cand_v, cand_i, v, ix)) { v = cand_v; ix = cand_i; p = cand_p; }
                }
                if (tid == 0) {
                    val[row * kDf2TopK + k] = v;
                    tok[row * kDf2TopK + k] = p >= 0 ? (idx_map ? idx_map[ix] : ix) : 0;
                }
                if (k + 1 < kDf2TopK && p >= 0 && (p & 255) == tid) {
                    ri[p >> 8] = -1;
                    tbv = -INFINITY;
                    tbi = 0x7fffffff;
                    tbp = -1;
#pragma unroll
                    for (int j = 0; j < kPerThread; ++j) {
                        const int ix2 = ri[j];
                        if (ix2 >= 0 && better(rv[j], ix2, tbv, tbi)) {
                            tbv = rv[j];
                            tbi = ix2;
                            tbp = tid + j * 256;
                        }
                    }
                }
            }
        });
    });
}

// ---- the selector's walk: one work-group of 256, the rows left to right
namespace {
// one codebook value: bf16 rows, or Q4_0 rows in block order (rank / 32 blocks of 18 bytes, NOT tiled)
inline float cb_val(const uint16_t* cb, int64_t row, int v, int rank, bool q4) {
    if (!q4) return bf16f(cb[row * rank + v]);
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(cb);
    const int b = v / 32, j = v % 32;
    const uint8_t* blk = bytes + row * (rank / 32) * 18 + (int64_t) b * 18;
    const uint16_t dbits = (uint16_t) ((uint16_t) blk[0] | (uint16_t) ((uint16_t) blk[1] << 8));
    const float d = (float) sycl::bit_cast<sycl::half>(dbits);
    const uint8_t byte = blk[2 + (j & 15)];
    const int q = j < 16 ? (byte & 15) : (byte >> 4);
    return (float) (q - 8) * d;
}
}  // namespace

namespace {
std::atomic<float> g_select_path_min_p{0.0f};
}  // namespace

void df2_select_path_cutoff(float min_p);
void df2_select_path_cutoff(float min_p) {
    if (!std::isfinite(min_p) || min_p <= 0.0f) {
        g_select_path_min_p.store(0.0f, std::memory_order_relaxed);
    } else {
        g_select_path_min_p.store(std::min(min_p, 0.99f), std::memory_order_relaxed);
    }
}

void df2_select(const float* hp, const float* unary, const int32_t* tok, const uint16_t* pred_cb, const uint16_t* succ_cb,
                int rank, int rows, const int32_t* anchor_tok, int32_t* out_tok, float* out_prob, void* stream,
                bool cb_q4, const Df2SelectDraw* draw, strata::spec::DraftDeviceOut* out_dists, int32_t* out_alt_tok,
                float* out_alt_prob, const int32_t* vocab_map) {
    if (rank != 256) throw std::invalid_argument("df2_select: the selector rank must be 256");
    const float path_min_p = g_select_path_min_p.load(std::memory_order_relaxed);
    Q(stream).submit([&](sycl::handler& hd) {
        sycl::local_accessor<float, 1> vp(256, hd), sc(kDf2TopK, hd), path_p(1, hd);
        sycl::local_accessor<int, 1> prev(4, hd);   // [0]=tok, [1]=active, [2]=best_split_pos, [3]=best_split_tok
        sycl::local_accessor<float, 1> best_ev(1, hd);
        hd.parallel_for(sycl::nd_range<1>(256, 256), [=](nd_item<1> it) DF2_SG32 {
            const sycl::sub_group sg = it.get_sub_group();
            const int tid = (int) it.get_local_id(0), w = tid >> 5, lane = tid & 31;
            if (tid == 0) {
                prev[0] = *anchor_tok;
                prev[1] = 1;
                prev[2] = -1;
                prev[3] = -1;
                path_p[0] = 1.0f;
                best_ev[0] = 0.0f;
            }
            sycl::group_barrier(it.get_group());
            const bool has_draw = draw != nullptr && out_dists != nullptr;
            const bool has_alt = out_alt_tok != nullptr && out_alt_prob != nullptr;
            for (int i = 0; i < rows; ++i) {
                if (prev[1] == 0) break;
                vp[tid] = cb_val(pred_cb, prev[0], tid, rank, cb_q4) * hp[(size_t) i * rank + tid];
                sycl::group_barrier(it.get_group());
                for (int j = w * 2; j < w * 2 + 2; ++j) {
                    const int t = tok[i * kDf2TopK + j];
                    float acc = 0.0f;
#pragma unroll
                    for (int e = 0; e < 8; ++e)
                        acc = sycl::fma(cb_val(succ_cb, t, lane * 8 + e, rank, cb_q4), vp[lane * 8 + e], acc);
                    for (int o = 16; o > 0; o >>= 1) acc += xorf(sg, acc, o);
                    if (lane == 0) sc[j] = unary[i * kDf2TopK + j] + acc;
                }
                sycl::group_barrier(it.get_group());
                if (tid == 0) {
                    auto map_tok = [&](int32_t ix) -> int32_t {
                        return (vocab_map != nullptr && ix >= 0) ? vocab_map[ix] : ix;
                    };
                    int bj = 0;
                    float bv = sc[0];
                    for (int j = 1; j < kDf2TopK; ++j)
                        if (sc[j] > bv) { bv = sc[j]; bj = j; }
                    float z = 0.0f;
                    for (int j = 0; j < kDf2TopK; ++j) z += sycl::exp(sc[j] - bv);
                    const float p = 1.0f / z;
                    const float prev_path = path_p[0];
                    const float next_path = prev_path * p;
                    path_p[0] = next_path;
                    const int32_t top_ix = tok[i * kDf2TopK + bj];
                    const int32_t top_t = map_tok(top_ix);
                    if (has_alt) {
                        int bj2 = -1;
                        float bv2 = -INFINITY;
                        for (int j = 0; j < kDf2TopK; ++j) {
                            if (map_tok(tok[i * kDf2TopK + j]) != top_t && sc[j] > bv2) {
                                bv2 = sc[j];
                                bj2 = j;
                            }
                        }
                        if (bj2 >= 0) {
                            const float p2 = sycl::exp(bv2 - bv) / z;
                            const int32_t alt_ix = tok[i * kDf2TopK + bj2];
                            out_alt_tok[i] = map_tok(alt_ix);
                            out_alt_prob[i] = p2;
                            if (i < 4 && i + 1 < rows) {
                                const float ev = prev_path * p2;
                                if (ev > best_ev[0]) {
                                    best_ev[0] = ev;
                                    prev[2] = i;
                                    prev[3] = alt_ix;
                                }
                            }
                        } else {
                            out_alt_tok[i] = -1;
                            out_alt_prob[i] = 0.0f;
                        }
                    }
                    if (path_min_p > 0.0f && i > 0 && next_path < path_min_p) {
                        for (int k = i; k < rows; ++k) {
                            out_tok[k] = -1;
                            out_prob[k] = 0.0f;
                            if (has_alt) {
                                out_alt_tok[k] = -1;
                                out_alt_prob[k] = 0.0f;
                            }
                            if (has_draw) {
                                out_dists[k].status = 0;
                                out_dists[k].count = 0;
                            }
                        }
                        prev[1] = 0;
                    } else if (has_draw && draw->active != 0 && draw->temperature > 0.0f) {
                        const Df2SelectDraw d = *draw;
                        const float neg_inf = -INFINITY;
                        const float pos_inf = INFINITY;
                        int32_t s_ids[kDf2TopK];
                        int32_t s_ix[kDf2TopK];
                        float s_val[kDf2TopK];
                        int nv = 0;
                        for (int j = 0; j < kDf2TopK; ++j) {
                            const int32_t raw_ix = tok[i * kDf2TopK + j];
                            const int32_t id = map_tok(raw_ix);
                            const float sv = sc[j];
                            if (id < 0 || (d.vocab > 0 && id >= d.vocab)) continue;
                            if (!(sv > neg_inf && sv < pos_inf) || sv != sv) continue;
                            bool dup = false;
                            for (int m = 0; m < nv; ++m) {
                                if (s_ids[m] == id) { dup = true; break; }
                            }
                            if (dup) continue;
                            int pos = nv++;
                            while (pos > 0 && s_val[pos - 1] < sv) {
                                s_ids[pos] = s_ids[pos - 1];
                                s_ix[pos] = s_ix[pos - 1];
                                s_val[pos] = s_val[pos - 1];
                                --pos;
                            }
                            s_ids[pos] = id;
                            s_ix[pos] = raw_ix;
                            s_val[pos] = sv;
                        }
                        if (nv == 0) {
                            s_ids[0] = top_t;
                            s_ix[0] = top_ix;
                            s_val[0] = 0.0f;
                            nv = 1;
                        }
                        int n_keep = (d.top_k > 0 && d.top_k < nv) ? d.top_k : nv;
                        if (d.top_p < 1.0f && n_keep > 1) {
                            float psum = 0.0f;
                            for (int m = 0; m < n_keep; ++m) psum += sycl::exp(s_val[m] - s_val[0]);
                            if (psum > 0.0f) {
                                float cum = 0.0f;
                                int cut = n_keep;
                                for (int m = 0; m < n_keep; ++m) {
                                    cum += sycl::exp(s_val[m] - s_val[0]) / psum;
                                    if (cum >= d.top_p) { cut = m + 1; break; }
                                }
                                const int mk = d.min_keep > 0 ? d.min_keep : 1;
                                if (cut < mk) cut = mk < n_keep ? mk : n_keep;
                                n_keep = cut;
                            }
                        }
                        if (d.min_p > 0.0f && n_keep > 1) {
                            const float thresh = s_val[0] + sycl::log(d.min_p);
                            for (int m = 0; m < n_keep; ++m) {
                                if (s_val[m] < thresh) { n_keep = m; break; }
                            }
                        }
                        if (n_keep < 1) n_keep = 1;
                        float inv_t = 1.0f / d.temperature;
                        if (d.edt != 0) {
                            float alpha = 0.0f;
                            if (n_keep >= 2) {
                                float sum_w = 0.0f;
                                for (int m = 0; m < n_keep; ++m) sum_w += sycl::exp(s_val[m] - s_val[0]);
                                if (sum_w > 0.0f) {
                                    const float inv_sum = 1.0f / sum_w;
                                    float entropy = 0.0f;
                                    for (int m = 0; m < n_keep; ++m) {
                                        const float pm = sycl::exp(s_val[m] - s_val[0]) * inv_sum;
                                        if (pm > 0.0f) entropy -= pm * sycl::log(pm);
                                    }
                                    const float kref = sycl::fmax(d.edt_kref, 1.000001f);
                                    alpha = sycl::clamp(entropy / sycl::log(kref), 0.0f, 1.0f);
                                }
                            }
                            const float raw_t = d.edt_min + (d.edt_max - d.edt_min) * alpha;
                            inv_t = 1.0f / sycl::fmax(raw_t, 1.0e-6f);
                        }
                        const int ntop = n_keep < spec::kTravMaxK ? n_keep : spec::kTravMaxK;
                        float cval[spec::kTravMaxK];
                        float ctop = s_val[0] * inv_t;
                        for (int m = 0; m < ntop; ++m) {
                            cval[m] = s_val[m] * inv_t;
                            if (cval[m] > ctop) ctop = cval[m];
                        }
                        float cw[spec::kTravMaxK];
                        float wsum = 0.0f;
                        for (int m = 0; m < ntop; ++m) {
                            cw[m] = sycl::exp(cval[m] - ctop);
                            wsum += cw[m];
                        }
                        int32_t q_id[spec::kTravMaxK];
                        int32_t q_ix[spec::kTravMaxK];
                        float q_val[spec::kTravMaxK];
                        int cnt = 0;
                        float qsum = 0.0f;
                        if (wsum > 0.0f) {
                            for (int m = 0; m < ntop; ++m) {
                                const float qm = cw[m] / wsum;
                                if (qm > 0.0f) {
                                    q_id[cnt] = s_ids[m];
                                    q_ix[cnt] = s_ix[m];
                                    q_val[cnt] = qm;
                                    qsum += qm;
                                    ++cnt;
                                }
                            }
                        }
                        if (cnt == 0) {
                            q_id[0] = s_ids[0];
                            q_ix[0] = s_ix[0];
                            q_val[0] = 1.0f;
                            qsum = 1.0f;
                            cnt = 1;
                        } else if (qsum > 0.0f && qsum != 1.0f) {
                            for (int m = 0; m < cnt; ++m) q_val[m] /= qsum;
                        }
                        const int32_t round = i + 1;
                        const uint64_t key = spec::kTravKeyDraft + (uint64_t) round;
                        uint64_t rz = (d.seed ^ key) * 0x9e3779b97f4a7c15ull + d.base_pos + 0x9e3779b97f4a7c15ull;
                        rz = (rz ^ (rz >> 30)) * 0xbf58476d1ce4e5b9ull;
                        rz = (rz ^ (rz >> 27)) * 0x94d049bb133111ebull;
                        rz ^= rz >> 31;
                        const float u = (float) (uint32_t) (rz >> 40) * (1.0f / 16777216.0f);
                        float total = 0.0f;
                        for (int m = 0; m < cnt; ++m) total += q_val[m];
                        float c = u * total;
                        int sel = cnt - 1;
                        for (int m = 0; m < cnt; ++m) {
                            c -= q_val[m];
                            if (c < 0.0f) { sel = m; break; }
                        }
                        spec::DraftDeviceOut& od = out_dists[i];
                        od.seed = d.seed;
                        od.base = d.base_pos;
                        od.pos = d.base_pos + (uint64_t) i;
                        od.status = 1;
                        od.round = round;
                        od.x = q_id[sel];
                        od.count = cnt;
                        od.q_is_fp64 = 0;
                        od.pad = 0;
                        for (int m = 0; m < spec::kTravMaxK; ++m) {
                            od.ids[m] = m < cnt ? q_id[m] : -1;
                            od.q_bits[m] = m < cnt ? (uint64_t) sycl::bit_cast<uint32_t>(q_val[m]) : 0ull;
                        }
                        out_tok[i] = q_id[sel];
                        out_prob[i] = p;
                        prev[0] = q_ix[sel];
                    } else {
                        if (has_draw) {
                            out_dists[i].status = 0;
                            out_dists[i].count = 0;
                        }
                        out_tok[i] = top_t;
                        out_prob[i] = p;
                        prev[0] = top_ix;
                    }
                }
                sycl::group_barrier(it.get_group());
            }
            // Greedy 2nd-choice continuation chain: extend the highest-EV alternative branch up to 2 steps
            // in-kernel (~3 us) and pack into out_alt_tok[12..14] / out_alt_prob[13..14] when rows <= 11.
            if (has_alt && rows <= 11 && !(has_draw && draw->active != 0 && draw->temperature > 0.0f)) {
                const int sp = prev[2];
                if (tid == 0) {
                    out_alt_tok[12] = sp;
                    out_alt_tok[13] = -1;
                    out_alt_tok[14] = -1;
                    out_alt_prob[13] = 0.0f;
                    out_alt_prob[14] = 0.0f;
                    prev[0] = prev[3];
                }
                sycl::group_barrier(it.get_group());
                if (sp >= 0 && prev[0] >= 0) {
                    for (int step = 1; step <= 2; ++step) {
                        const int row_i = sp + step;
                        if (row_i >= rows) break;
                        vp[tid] = cb_val(pred_cb, prev[0], tid, rank, cb_q4) * hp[(size_t) row_i * rank + tid];
                        sycl::group_barrier(it.get_group());
                        for (int j = w * 2; j < w * 2 + 2; ++j) {
                            const int t = tok[row_i * kDf2TopK + j];
                            float acc = 0.0f;
#pragma unroll
                            for (int e = 0; e < 8; ++e)
                                acc = sycl::fma(cb_val(succ_cb, t, lane * 8 + e, rank, cb_q4), vp[lane * 8 + e], acc);
                            for (int o = 16; o > 0; o >>= 1) acc += xorf(sg, acc, o);
                            if (lane == 0) sc[j] = unary[row_i * kDf2TopK + j] + acc;
                        }
                        sycl::group_barrier(it.get_group());
                        if (tid == 0) {
                            int bj = 0;
                            float bv = sc[0];
                            for (int j = 1; j < kDf2TopK; ++j)
                                if (sc[j] > bv) { bv = sc[j]; bj = j; }
                            float z = 0.0f;
                            for (int j = 0; j < kDf2TopK; ++j) z += sycl::exp(sc[j] - bv);
                            const int32_t pick_ix = tok[row_i * kDf2TopK + bj];
                            out_alt_tok[12 + step] = (vocab_map != nullptr && pick_ix >= 0) ? vocab_map[pick_ix] : pick_ix;
                            out_alt_prob[12 + step] = 1.0f / z;
                            prev[0] = pick_ix;
                        }
                        sycl::group_barrier(it.get_group());
                    }
                }
            }
        });
    });
}

void df2_embed_rows(const float* anchor, const float* mask, float* h, int N, int rows, void* stream) {
    const size_t n = (size_t) rows * N;
    Q(stream).parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
        const size_t r = i[0] / (size_t) N, c = i[0] % (size_t) N;
        h[i[0]] = r == 0 ? anchor[c] : mask[c];
    });
}

void df2_tap_rows(const float* R, float* out, int64_t out_stride, int64_t n_embd, int hc, int rows, void* stream) {
    Q(stream).parallel_for(sycl::nd_range<2>({(size_t) rows, (size_t) ((n_embd + 255) / 256) * 256}, {1, 256}),
                           [=](nd_item<2> it) {
        const int64_t i = (int64_t) it.get_group(1) * 256 + (int64_t) it.get_local_id(1);
        const int r = (int) it.get_group(0);
        if (i >= n_embd) return;
        float s = 0.0f;
        for (int c = 0; c < hc; ++c) s += R[((size_t) r * hc + c) * n_embd + i];
        out[(size_t) r * out_stride + i] = s / (float) hc;
    });
}

void df2_tap_bf16_rows(const uint16_t* hi, const uint16_t* lo, float* out, int64_t out_stride, int64_t n_embd,
                       int rows, void* stream) {
    Q(stream).parallel_for(sycl::nd_range<2>({(size_t) rows, (size_t) ((n_embd + 255) / 256) * 256}, {1, 256}),
                           [=](nd_item<2> it) {
        const int64_t i = (int64_t) it.get_group(1) * 256 + (int64_t) it.get_local_id(1);
        const int r = (int) it.get_group(0);
        if (i >= n_embd) return;
        const size_t idx = (size_t) r * (size_t) n_embd + (size_t) i;
        float v = bf16f(hi[idx]);
        if (lo != nullptr) v += bf16f(lo[idx]);
        out[(size_t) r * (size_t) out_stride + (size_t) i] = v;
    });
}

void df2_tap_gr(const float* R, int64_t R_stride, const float* bo, int64_t bo_stride, const float* inject,
                int64_t inj_stride, float* out, int64_t out_stride, int rows, int64_t n_embd, int hc, void* stream) {
    Q(stream).parallel_for(sycl::nd_range<2>({(size_t) rows, (size_t) ((n_embd + 255) / 256) * 256}, {1, 256}),
                           [=](nd_item<2> it) {
        const int64_t i = (int64_t) it.get_group(1) * 256 + (int64_t) it.get_local_id(1);
        const int r = (int) it.get_group(0);
        if (i >= n_embd) return;
        float wsum = 0.0f, rs = 0.0f;
        for (int c = 0; c < hc; ++c) {
            const float x = inject[(size_t) r * inj_stride + c] / (float) hc;
            wsum += 2.0f / (1.0f + sycl::exp(-x));
            rs += R[(size_t) r * R_stride + (size_t) c * n_embd + i];
        }
        out[(size_t) r * out_stride + i] = (rs + bo[(size_t) r * bo_stride + i] * wsum) / (float) hc;
    });
}

}  // namespace strata::kernels
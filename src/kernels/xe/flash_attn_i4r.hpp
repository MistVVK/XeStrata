// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/kernels/xe/flash_attn_i4r.hpp - native paged rotated low-bit (i4r/i6r) INT8 FlashAttention for NVIDIA sm_80+
// (PTX mma.sync), AMD RDNA3/4 (WMMA iu8), and Intel XMX (joint_matrix s8): reads compressed 4/6-bit K and V rows
// directly from paged pools into local memory as exact signed odd int8 codes (2c + 1) with one row scale
// (0.5 * f16_scale), eliminating gather16, key_stats, prep_i8 and all global K/V scratch buffers while supporting
// GQA KV sharing, causal masking and sliding windows.
#pragma once

#include "strata/kernels/flash_attn.hpp"
#include "strata/kernels/f16_gpu.hpp"
#include "strata/kernels/matrix_report.hpp"
#include "strata/core/per_device.hpp"
#include "amd_wmma.hpp"
#include "attn_parts.hpp"
#include "cuda_intrinsics.hpp"
#include "device_target.hpp"
#include "kv_i4r_parts.hpp"
#include "nv_mma.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace strata::kernels::xe::i4r_attn {

namespace mx = sycl::ext::oneapi::experimental::matrix;
namespace syclex = sycl::ext::oneapi::experimental;

constexpr int CH = 32;
constexpr float LOG2E = 1.4426950408889634f;
constexpr float LAZY_TAU = 8.0f;

#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
#define STRATA_I4R_NV_MINWG(n) [[intel::min_work_groups_per_cu(n)]]
#else
#define STRATA_I4R_NV_MINWG(n)
#endif

#if STRATA_NV_MMA
inline float nv_ex2(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}
#endif

inline int64_t row_lim(const FlashAttnArgs& a, int64_t tq) {
    if (tq >= a.rows) return 0;
    const int64_t lim =
        tq < a.n_causal ? (a.key_lim != nullptr ? (int64_t) a.key_lim[tq] : a.pos0 + tq + 1) : a.keys;
    return lim < a.keys ? lim : a.keys;
}

inline int64_t row_from(const FlashAttnArgs& a, int64_t tq) {
    const int64_t f = a.window > 0 && tq < a.n_causal ? a.pos0 + tq + 1 - a.window : 0;
    return f > 0 ? f : 0;
}

// ---- 1. NVIDIA sm_80+ PTX INT8 Tensor Core (mma.sync m16n8k32 s8/u8s8) ----
// 8 warps (256 threads) = 128 (query, head) rows of one KV head share one CH=32 chunk of unpacked K_s8 and transposed
// V_s8^T in local memory (21 KiB for D=256, 11 KiB for D=128). Zero global K/V scratch.
template<int D, int BITS>
struct NvI4rKernel {
    static constexpr int NW = 8, WG = NW * 32, KLD = D + 16, NVLD = CH + 16;
    static constexpr int RB = D * BITS / 8 + 4;
    static constexpr size_t LOCAL_BYTES = (size_t) (CH * KLD + D * NVLD) + (size_t) (2 * CH) * 4;

    FlashAttnArgs a;
    int64_t row0, row_hi;
    sycl::local_accessor<int8_t, 1> kl, vl;
    sycl::local_accessor<float, 1> skl, svl;

    [[sycl::reqd_work_group_size(1, WG), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(32))]]
    STRATA_I4R_NV_MINWG(D == 128 ? 2 : 1)
    void operator()(sycl::nd_item<2> it) const {
#if !STRATA_NV_MMA
        (void) it;
#else
        namespace nv = strata::kernels::xe::nv;
        constexpr float NEG = -INFINITY;
        constexpr float kMagicF = 12582912.0f;
        const auto grp = it.get_group();
        const auto sg = it.get_sub_group();
        const int lid = (int) it.get_local_id(1);
        const int warp = lid >> 5, lane = lid & 31, g = lane >> 2, t4 = lane & 3;
        const int64_t kvh = (int64_t) it.get_group(0), G = a.n_head / a.n_kv;
        const int64_t tile_m = a.n_causal > 0 ? (int64_t) (it.get_group_range(1) - 1 - it.get_group(1))
                                              : (int64_t) it.get_group(1);
        const int64_t wg0 = row0 + tile_m * (int64_t) (NW * 16);
        const int64_t my0 = wg0 + (int64_t) warp * 16;
        const bool live = my0 < row_hi;

        const int64_t wg_last_tq = (std::min(row_hi, wg0 + (int64_t) (NW * 16)) - 1) / G;
        const int64_t wg_end = wg0 < row_hi ? (a.key_lim != nullptr ? a.keys : row_lim(a, wg_last_tq)) : 0;
        const int64_t wg_begin = wg0 < row_hi ? (a.key_lim != nullptr ? 0 : row_from(a, wg0 / G) / CH * CH) : 0;

        // Load & quantize Q (already Hadamard-rotated) per-row into mma.sync A fragments.
        uint32_t qa[D / 32][4];
        float sql[2], m[2], l[2];
        int64_t lim[2], from[2];
        #pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            const int64_t row = my0 + g + rh * 8;
            const int64_t tq = row / G, head = kvh * G + row % G;
            const bool valid = row < row_hi && tq < a.rows;
            lim[rh] = valid ? row_lim(a, tq) : 0;
            from[rh] = valid ? row_from(a, tq) : 0;
            float qf[D / 32][2][4];
            float mx = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < D / 32; ++ks) {
                #pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    const int dd = ks * 32 + kh * 16 + t4 * 4;
                    if (valid) {
                        const int64_t off = tq * a.q_ld + head * D + dd;
                        if (a.q32 != nullptr) {
                            const sycl::float4 v = *reinterpret_cast<const sycl::float4*>(a.q32 + off);
                            #pragma unroll
                            for (int e = 0; e < 4; ++e) {
                                qf[ks][kh][e] = v[e];
                                mx = sycl::fmax(mx, sycl::fabs(v[e]));
                            }
                        } else {
                            const sycl::vec<uint16_t, 4> v = *reinterpret_cast<const sycl::vec<uint16_t, 4>*>(a.q + off);
                            #pragma unroll
                            for (int e = 0; e < 4; ++e) {
                                qf[ks][kh][e] = f16_gpu::f32_from_f16(v[e]);
                                mx = sycl::fmax(mx, sycl::fabs(qf[ks][kh][e]));
                            }
                        }
                    } else {
                        #pragma unroll
                        for (int e = 0; e < 4; ++e) qf[ks][kh][e] = 0.0f;
                    }
                }
            }
            mx = sycl::fmax(mx, sycl::permute_group_by_xor(sg, mx, 1));
            mx = sycl::fmax(mx, sycl::permute_group_by_xor(sg, mx, 2));
            const float inv = mx > 0.0f ? 127.0f / mx : 0.0f;
            sql[rh] = (mx * (1.0f / 127.0f)) * a.scale * LOG2E;
            m[rh] = NEG;
            l[rh] = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < D / 32; ++ks) {
                #pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    uint32_t w = 0u;
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int qv = (int) sycl::rint(qf[ks][kh][e] * inv);
                        w |= ((uint32_t) (uint8_t) (int8_t) qv) << (8 * e);
                    }
                    qa[ks][kh * 2 + rh] = w;
                }
            }
        }

        float o[D / 8][4];
        #pragma unroll
        for (int nt = 0; nt < D / 8; ++nt) o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.0f;

        int8_t* K0 = kl.get_multi_ptr<sycl::access::decorated::no>().get();
        int8_t* V0 = vl.get_multi_ptr<sycl::access::decorated::no>().get();
        const int lr = lane & 7, lm = lane >> 3;
        const uint32_t kb = nv::smem_addr(K0) + (uint32_t) ((8 * (lm >> 1) + lr) * KLD + 16 * (lm & 1));
        const uint32_t vb = nv::smem_addr(V0) + (uint32_t) ((8 * (lm >> 1) + lr) * NVLD + 16 * (lm & 1));

        const uint8_t* const k_pool = a.pools.k_i4r;
        const uint8_t* const v_pool = a.pools.v_i4r;
        const int32_t* const pt = a.pools.page_table;
        const int64_t ps = a.page_size;
        const int64_t n_kv = a.n_kv;
        const int sub = lane & 3;
        const uint32_t perm_sel = (sub & 1) == 0 ? 0x5140u : 0x7362u;

        for (int64_t c0 = wg_begin; c0 < wg_end; c0 += CH) {
            sycl::group_barrier(grp);
            // 1. Unpack K rows directly into K0[CH][KLD] (100% coalesced across warps).
            #pragma unroll
            for (int i = lid; i < CH * (D / 8); i += WG) {
                const int jj = i / (D / 8), dd = (i - jj * (D / 8)) * 8;
                const int64_t c = c0 + jj;
                uint32_t w0 = 0u, w1 = 0u;
                if (c < wg_end) {
                    const int64_t prow = ((int64_t) pt[c / ps] * n_kv + kvh) * ps + c % ps;
                    i4r::unpack_s8_8<D, BITS>(k_pool + (size_t) prow * (size_t) RB, dd, w0, w1);
                }
                *reinterpret_cast<sycl::vec<uint32_t, 2>*>(K0 + (ptrdiff_t) jj * KLD + dd) =
                    sycl::vec<uint32_t, 2>(w0, w1);
            }
            if (lid < CH) {
                const int64_t c = c0 + lid;
                if (c < wg_end) {
                    const int64_t prow = ((int64_t) pt[c / ps] * n_kv + kvh) * ps + c % ps;
                    skl[lid] = i4r::row_half_scale<D, BITS>(k_pool + (size_t) prow * (size_t) RB);
                    svl[lid] = i4r::row_half_scale<D, BITS>(v_pool + (size_t) prow * (size_t) RB);
                } else {
                    skl[lid] = 0.0f;
                    svl[lid] = 0.0f;
                }
            }
            // 2. Unpack V rows & 4x4 register-transpose into mma_u8s8 key order in V0[D][NVLD] via aligned 32-bit STS.
            constexpr int NV_TILES = (CH / 4) * (D / 8);
            #pragma unroll
            for (int tile = lid >> 2; tile < NV_TILES; tile += WG / 4) {
                const int g4 = tile / (D / 8), dd = (tile - g4 * (D / 8)) * 8;
                const int half16 = (g4 >> 2) * 16, pair = g4 & 3;
                const int jj = half16 + (sub >> 1) * 8 + 2 * pair + (sub & 1);
                const int col = half16 + pair * 4;
                const int64_t c = c0 + jj;
                uint32_t w0 = 0u, w1 = 0u;
                if (c < wg_end) {
                    const int64_t prow = ((int64_t) pt[c / ps] * n_kv + kvh) * ps + c % ps;
                    i4r::unpack_s8_8<D, BITS>(v_pool + (size_t) prow * (size_t) RB, dd, w0, w1);
                }
                const uint32_t t_other = sycl::permute_group_by_xor(sg, sub < 2 ? w1 : w0, 2);
                const uint32_t my_a = sub < 2 ? w0 : t_other;
                const uint32_t my_b = sub < 2 ? t_other : w1;
                const uint32_t ot_a = sycl::permute_group_by_xor(sg, my_a, 1);
                const uint32_t ot_b = sycl::permute_group_by_xor(sg, my_b, 1);
                const uint32_t x0 = (sub & 1) ? ot_a : my_a;
                const uint32_t x1 = (sub & 1) ? my_a : ot_a;
                const uint32_t x2 = (sub & 1) ? ot_b : my_b;
                const uint32_t x3 = (sub & 1) ? my_b : ot_b;
                const uint32_t p01 = xe::byte_perm(x0, x1, perm_sel);
                const uint32_t p23 = xe::byte_perm(x2, x3, perm_sel);
                const uint32_t out_d0 = xe::byte_perm(p01, p23, 0x5410u);
                const uint32_t out_d1 = xe::byte_perm(p01, p23, 0x7632u);
                *reinterpret_cast<uint32_t*>(V0 + (ptrdiff_t) (dd + sub * 2) * NVLD + col) = out_d0;
                *reinterpret_cast<uint32_t*>(V0 + (ptrdiff_t) (dd + sub * 2 + 1) * NVLD + col) = out_d1;
            }
            sycl::group_barrier(grp);
            if (!live) continue;
            if (a.key_lim == nullptr &&
                (c0 >= row_lim(a, (std::min(row_hi, my0 + 16) - 1) / G) || c0 + CH <= row_from(a, my0 / G)))
                continue;

            // 3. S = Q_s8 * K_s8^T on INT8 tensor cores.
            int acc[CH / 8][4];
            #pragma unroll
            for (int j = 0; j < CH / 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0;
            #pragma unroll
            for (int ks = 0; ks < D / 32; ++ks) {
                #pragma unroll
                for (int j = 0; j < CH / 8; j += 2) {
                    uint32_t kf[4];
                    nv::ldsm4(kf, kb + (uint32_t) (j * 8 * KLD + ks * 32));
                    nv::mma_s8(acc[j], qa[ks], kf[0], kf[1]);
                    nv::mma_s8(acc[j + 1], qa[ks], kf[2], kf[3]);
                }
            }

            // 4. Online softmax + fold per-key sv[c] into unsigned uint8 P_u8 (0..255).
            float s[CH / 8][4];
            float cmx[2] = {NEG, NEG};
            #pragma unroll
            for (int j = 0; j < CH / 8; ++j) {
                const int k0 = j * 8 + 2 * t4, k1 = k0 + 1;
                const float sk0 = skl[k0], sk1 = skl[k1];
                const int64_t key0 = c0 + k0, key1 = c0 + k1;
                #pragma unroll
                for (int rh = 0; rh < 2; ++rh) {
                    const int e0 = 2 * rh;
                    const float v0 = key0 < lim[rh] && key0 >= from[rh] ? (float) acc[j][e0] * sk0 : NEG;
                    const float v1 = key1 < lim[rh] && key1 >= from[rh] ? (float) acc[j][e0 + 1] * sk1 : NEG;
                    s[j][e0] = v0;
                    s[j][e0 + 1] = v1;
                    cmx[rh] = sycl::fmax(cmx[rh], sycl::fmax(v0, v1));
                }
            }
            float chunk_scale[2];
            #pragma unroll
            for (int rh = 0; rh < 2; ++rh) {
                cmx[rh] = sycl::fmax(cmx[rh], sycl::permute_group_by_xor(sg, cmx[rh], 1));
                cmx[rh] = sycl::fmax(cmx[rh], sycl::permute_group_by_xor(sg, cmx[rh], 2));
                cmx[rh] = cmx[rh] > NEG ? cmx[rh] * sql[rh] : NEG;
                if (cmx[rh] > m[rh] + LAZY_TAU) {
                    const float corr = m[rh] == NEG ? 0.0f : nv_ex2(m[rh] - cmx[rh]);
                    const int e0 = 2 * rh;
                    #pragma unroll
                    for (int nt = 0; nt < D / 8; ++nt) {
                        o[nt][e0] *= corr;
                        o[nt][e0 + 1] *= corr;
                    }
                    l[rh] *= corr;
                    m[rh] = cmx[rh];
                }
                chunk_scale[rh] = m[rh] == NEG || cmx[rh] == NEG ? 0.0f : nv_ex2(cmx[rh] - m[rh]);
            }

            float pv[CH / 8][4];
            float psum[2] = {0.0f, 0.0f}, vmax[2] = {0.0f, 0.0f};
            #pragma unroll
            for (int j = 0; j < CH / 8; ++j) {
                const int k0 = j * 8 + 2 * t4, k1 = k0 + 1;
                const float sv0 = svl[k0], sv1 = svl[k1];
                #pragma unroll
                for (int rh = 0; rh < 2; ++rh) {
                    const int e0 = 2 * rh;
                    const float p0 = s[j][e0] == NEG ? 0.0f : nv_ex2(sycl::fma(s[j][e0], sql[rh], -cmx[rh]));
                    const float p1 = s[j][e0 + 1] == NEG ? 0.0f : nv_ex2(sycl::fma(s[j][e0 + 1], sql[rh], -cmx[rh]));
                    psum[rh] += p0 + p1;
                    const float w0 = p0 * sv0, w1 = p1 * sv1;
                    pv[j][e0] = w0;
                    pv[j][e0 + 1] = w1;
                    vmax[rh] = sycl::fmax(vmax[rh], sycl::fmax(w0, w1));
                }
            }
            float sp[2], inv_v[2];
            #pragma unroll
            for (int rh = 0; rh < 2; ++rh) {
                psum[rh] += sycl::permute_group_by_xor(sg, psum[rh], 1);
                psum[rh] += sycl::permute_group_by_xor(sg, psum[rh], 2);
                l[rh] = sycl::fma(psum[rh], chunk_scale[rh], l[rh]);
                vmax[rh] = sycl::fmax(vmax[rh], sycl::permute_group_by_xor(sg, vmax[rh], 1));
                vmax[rh] = sycl::fmax(vmax[rh], sycl::permute_group_by_xor(sg, vmax[rh], 2));
                inv_v[rh] = vmax[rh] > 0.0f ? 255.0f / vmax[rh] : 0.0f;
                sp[rh] = vmax[rh] > 0.0f ? chunk_scale[rh] * vmax[rh] * (1.0f / 255.0f) : 0.0f;
            }

            uint32_t w[CH / 8][2];
            #pragma unroll
            for (int j = 0; j < CH / 8; ++j) {
                #pragma unroll
                for (int rh = 0; rh < 2; ++rh) {
                    const int e0 = 2 * rh;
                    const uint32_t u0 = sycl::bit_cast<uint32_t>(sycl::fmin(pv[j][e0] * inv_v[rh], 255.0f) + kMagicF);
                    const uint32_t u1 =
                        sycl::bit_cast<uint32_t>(sycl::fmin(pv[j][e0 + 1] * inv_v[rh], 255.0f) + kMagicF);
                    w[j][rh] = xe::byte_perm(u0, u1, 0x0040u);
                }
            }
            uint32_t pa[4];
            #pragma unroll
            for (int rh = 0; rh < 2; ++rh) {
                pa[rh] = xe::byte_perm(w[0][rh], w[1][rh], 0x5410u);
                pa[2 + rh] = xe::byte_perm(w[2][rh], w[3][rh], 0x5410u);
            }

            // 5. O += P_u8 * V_s8 on INT8 tensor cores.
            #pragma unroll
            for (int nt = 0; nt < D / 8; nt += 2) {
                int c0v[4] = {0, 0, 0, 0}, c1v[4] = {0, 0, 0, 0};
                uint32_t vf[4];
                nv::ldsm4(vf, vb + (uint32_t) (nt * 8 * NVLD));
                nv::mma_u8s8(c0v, pa, vf[0], vf[1]);
                nv::mma_u8s8(c1v, pa, vf[2], vf[3]);
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float sr = sp[e >> 1];
                    o[nt][e] = sycl::fma((float) c0v[e], sr, o[nt][e]);
                    o[nt + 1][e] = sycl::fma((float) c1v[e], sr, o[nt + 1][e]);
                }
            }
        }
        if (!live) return;
        float* const out = static_cast<float*>(a.out);
        #pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            const int64_t row = my0 + g + rh * 8;
            const int64_t tq = row / G, head = kvh * G + row % G;
            if (row >= row_hi || tq < a.first || tq >= a.row_end) continue;
            const float inv = l[rh] > 0.0f ? 1.0f / l[rh] : 0.0f;
            const int e0 = 2 * rh;
            const int64_t base = (tq - a.first) * a.out_ld + head * D + 2 * t4;
            #pragma unroll
            for (int nt = 0; nt < D / 8; ++nt) {
                out[base + (int64_t) nt * 8] = o[nt][e0] * inv;
                out[base + (int64_t) nt * 8 + 1] = o[nt][e0 + 1] * inv;
            }
        }
#endif
    }
};

// ---- 2. AMD RDNA3 / RDNA4 WMMA INT8 (iu8 16x16x16) ----
// NW waves (4 for D=256, 8 for D=128) = NW * 16 (query, head) rows of one KV head share one CH=32 chunk in LDS
// (17 KiB for D=256, 9 KiB for D=128). Zero global K/V scratch, zero VGPR spill.
template<int D, int BITS>
struct WmmaI4rKernel {
    static constexpr int NW = D > 128 ? 4 : 8, WG = NW * 32, KLD = D + 16, VLD = CH;
    static constexpr int RB = D * BITS / 8 + 4;
    static constexpr size_t LOCAL_BYTES = (size_t) (CH * KLD + D * VLD) + (size_t) (2 * CH) * 4;

    FlashAttnArgs a;
    int64_t row0, row_hi;
    sycl::local_accessor<int8_t, 1> kl, vl;
    sycl::local_accessor<float, 1> skl, svl;

    [[sycl::reqd_work_group_size(1, WG), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(32))]]
    void operator()(sycl::nd_item<2> it) const {
#if !STRATA_AMD_WMMA
        (void) it;
#else
        namespace wm = strata::kernels::xe::wmma;
        using frag = wm::s8f;
        using i8v = wm::iv8;
        using fv8 = wm::fv8;
        constexpr int KN = wm::KN, KOFF = wm::KOFF;
        constexpr float NEG = -INFINITY;
        const auto grp = it.get_group();
        const auto sg = it.get_sub_group();
        const int lid = (int) it.get_local_id(1);
        const int wave = lid >> 5, lane = lid & 31, lo = lane & 15, hi = lane >> 4;
        const int64_t kvh = (int64_t) it.get_group(0), G = a.n_head / a.n_kv;
        const int64_t tile_m = a.n_causal > 0 ? (int64_t) (it.get_group_range(1) - 1 - it.get_group(1))
                                              : (int64_t) it.get_group(1);
        const int64_t wg0 = row0 + tile_m * (int64_t) (NW * 16);
        const int64_t my0 = wg0 + (int64_t) wave * 16;
        const bool live = my0 < row_hi;

        const int64_t wg_last_tq = (std::min(row_hi, wg0 + (int64_t) (NW * 16)) - 1) / G;
        const int64_t wg_end = wg0 < row_hi ? (a.key_lim != nullptr ? a.keys : row_lim(a, wg_last_tq)) : 0;
        const int64_t wg_begin = wg0 < row_hi ? (a.key_lim != nullptr ? 0 : row_from(a, wg0 / G) / CH * CH) : 0;

        // Quantize lane's query row `my0 + lo` directly into WMMA B fragments for S^T = K * Q^T.
        const int64_t qrow = my0 + lo, qtq = qrow / G, qhead = kvh * G + qrow % G;
        const bool qvalid = qrow < row_hi && qtq < a.rows;
        const int64_t lim = qvalid ? row_lim(a, qtq) : 0;
        const int64_t from = qvalid ? row_from(a, qtq) : 0;

        frag qb[D / 16];
        float sql = 0.0f;
        {
            float qf[D / 16][KN];
            float mx = 0.0f;
            #pragma unroll
            for (int kk = 0; kk < D / 16; ++kk) {
                const int dd = kk * 16 + hi * KOFF;
                #pragma unroll
                for (int e = 0; e < KN; ++e) {
                    float v = 0.0f;
                    if (qvalid) {
                        const int64_t off = qtq * a.q_ld + qhead * D + dd + e;
                        v = a.q32 != nullptr ? a.q32[off] : f16_gpu::f32_from_f16(a.q[off]);
                    }
                    qf[kk][e] = v;
                    mx = sycl::fmax(mx, sycl::fabs(v));
                }
            }
            if constexpr (KN == 8) mx = sycl::fmax(mx, sycl::permute_group_by_xor(sg, mx, 16));
            const float inv = mx > 0.0f ? 127.0f / mx : 0.0f;
            sql = (mx * (1.0f / 127.0f)) * a.scale * LOG2E;
            #pragma unroll
            for (int kk = 0; kk < D / 16; ++kk) {
                #pragma unroll
                for (int w = 0; w < KN / 4; ++w) {
                    uint32_t wd = 0u;
                    #pragma unroll
                    for (int u = 0; u < 4; ++u)
                        wd |= ((uint32_t) (uint8_t) (int8_t) sycl::rint(qf[kk][4 * w + u] * inv)) << (8 * u);
                    qb[kk][w] = (int) wd;
                }
            }
        }

        float m = NEG, l = 0.0f;
        fv8 o[D / 16];
        #pragma unroll
        for (int nt = 0; nt < D / 16; ++nt) o[nt] = fv8{0, 0, 0, 0, 0, 0, 0, 0};

        int8_t* K0 = kl.get_multi_ptr<sycl::access::decorated::no>().get();
        int8_t* V0 = vl.get_multi_ptr<sycl::access::decorated::no>().get();
        const uint8_t* const k_pool = a.pools.k_i4r;
        const uint8_t* const v_pool = a.pools.v_i4r;
        const int32_t* const pt = a.pools.page_table;
        const int64_t ps = a.page_size;
        const int64_t n_kv = a.n_kv;

        for (int64_t c0 = wg_begin; c0 < wg_end; c0 += CH) {
            sycl::group_barrier(grp);
            // Unpack K into K0[CH][KLD] (coalesced) and V into V0[D][CH] (bank-conflict-free along jj).
            #pragma unroll
            for (int i = lid; i < CH * (D / 8); i += WG) {
                const int jj = i / (D / 8), dd = (i - jj * (D / 8)) * 8;
                const int64_t c = c0 + jj;
                uint32_t w0 = 0u, w1 = 0u;
                if (c < wg_end) {
                    const int64_t prow = ((int64_t) pt[c / ps] * n_kv + kvh) * ps + c % ps;
                    i4r::unpack_s8_8<D, BITS>(k_pool + (size_t) prow * (size_t) RB, dd, w0, w1);
                }
                *reinterpret_cast<sycl::vec<uint32_t, 2>*>(K0 + (ptrdiff_t) jj * KLD + dd) =
                    sycl::vec<uint32_t, 2>(w0, w1);
            }
            #pragma unroll
            for (int i = lid; i < CH * (D / 8); i += WG) {
                const int dd = (i / CH) * 8, jj = i - (i / CH) * CH;
                const int64_t c = c0 + jj;
                uint32_t w0 = 0u, w1 = 0u;
                if (c < wg_end) {
                    const int64_t prow = ((int64_t) pt[c / ps] * n_kv + kvh) * ps + c % ps;
                    i4r::unpack_s8_8<D, BITS>(v_pool + (size_t) prow * (size_t) RB, dd, w0, w1);
                }
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    V0[(ptrdiff_t) (dd + e) * VLD + jj] = (int8_t) (w0 >> (8 * e));
                    V0[(ptrdiff_t) (dd + 4 + e) * VLD + jj] = (int8_t) (w1 >> (8 * e));
                }
            }
            if (lid < CH) {
                const int64_t c = c0 + lid;
                if (c < wg_end) {
                    const int64_t prow = ((int64_t) pt[c / ps] * n_kv + kvh) * ps + c % ps;
                    skl[lid] = i4r::row_half_scale<D, BITS>(k_pool + (size_t) prow * (size_t) RB);
                    svl[lid] = i4r::row_half_scale<D, BITS>(v_pool + (size_t) prow * (size_t) RB);
                } else {
                    skl[lid] = 0.0f;
                    svl[lid] = 0.0f;
                }
            }
            sycl::group_barrier(grp);
            if (!live) continue;
            if (a.key_lim == nullptr &&
                (c0 >= row_lim(a, (std::min(row_hi, my0 + 16) - 1) / G) || c0 + CH <= row_from(a, my0 / G)))
                continue;

            // S^T = K_s8 * Q_s8^T
            float s[CH / 16][8];
            float cmx = NEG;
            #pragma unroll
            for (int nt = 0; nt < CH / 16; ++nt) {
                i8v acc{0, 0, 0, 0, 0, 0, 0, 0};
                #pragma unroll
                for (int kk = 0; kk < D / 16; ++kk) {
                    const frag ka = *reinterpret_cast<const frag*>(K0 + (ptrdiff_t) (nt * 16 + lo) * KLD + kk * 16 +
                                                                   hi * KOFF);
                    acc = wm::mad_s8(ka, qb[kk], acc);
                }
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int kr = nt * 16 + wm::row_of(hi, e);
                    const int64_t key = c0 + kr;
                    const float val = key < lim && key >= from ? (float) acc[e] * skl[kr] : NEG;
                    s[nt][e] = val;
                    cmx = sycl::fmax(cmx, val);
                }
            }
            cmx = sycl::fmax(cmx, sycl::permute_group_by_xor(sg, cmx, 16));
            cmx = cmx > NEG ? cmx * sql : NEG;
            if (cmx > m + LAZY_TAU) {
                const float corr = m == NEG ? 0.0f : sycl::native::exp2(m - cmx);
                #pragma unroll
                for (int nt = 0; nt < D / 16; ++nt) o[nt] *= corr;
                l *= corr;
                m = cmx;
            }
            const float chunk_scale = m == NEG || cmx == NEG ? 0.0f : sycl::native::exp2(cmx - m);
            float pv[CH / 16][8];
            float sum = 0.0f, vmax = 0.0f;
            #pragma unroll
            for (int nt = 0; nt < CH / 16; ++nt) {
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float p = s[nt][e] == NEG ? 0.0f : sycl::native::exp2(sycl::fma(s[nt][e], sql, -cmx));
                    sum += p;
                    const float w = p * svl[nt * 16 + wm::row_of(hi, e)];
                    pv[nt][e] = w;
                    vmax = sycl::fmax(vmax, w);
                }
            }
            sum += sycl::permute_group_by_xor(sg, sum, 16);
            l = sycl::fma(sum, chunk_scale, l);
            vmax = sycl::fmax(vmax, sycl::permute_group_by_xor(sg, vmax, 16));
            const float inv_v = vmax > 0.0f ? 255.0f / vmax : 0.0f;
            const float sp = vmax > 0.0f ? chunk_scale * vmax * (1.0f / 255.0f) : 0.0f;

            frag pb[CH / 16];
            #pragma unroll
            for (int nt = 0; nt < CH / 16; ++nt) {
                uint32_t w0 = 0u, w1 = 0u;
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float qv = sycl::fmin(sycl::rint(pv[nt][e] * inv_v), 255.0f);
                    if (e < 4) w0 = __builtin_amdgcn_cvt_pk_u8_f32(qv, (uint32_t) e, w0);
                    else w1 = __builtin_amdgcn_cvt_pk_u8_f32(qv, (uint32_t) (e - 4), w1);
                }
#if defined(__GFX12__)
                pb[nt] = frag{(int) w0, (int) w1};
#else
                const uint32_t o0 = sycl::permute_group_by_xor(sg, w0, 16);
                const uint32_t o1 = sycl::permute_group_by_xor(sg, w1, 16);
                auto byte = [](uint32_t w, int i) { return (w >> (8 * i)) & 0xffu; };
                const uint32_t a0 = hi ? o0 : w0, b0 = hi ? w0 : o0;
                const uint32_t a1 = hi ? o1 : w1, b1 = hi ? w1 : o1;
                pb[nt] = frag{(int) (byte(a0, 0) | (byte(b0, 0) << 8) | (byte(a0, 1) << 16) | (byte(b0, 1) << 24)),
                              (int) (byte(a0, 2) | (byte(b0, 2) << 8) | (byte(a0, 3) << 16) | (byte(b0, 3) << 24)),
                              (int) (byte(a1, 0) | (byte(b1, 0) << 8) | (byte(a1, 1) << 16) | (byte(b1, 1) << 24)),
                              (int) (byte(a1, 2) | (byte(b1, 2) << 8) | (byte(a1, 3) << 16) | (byte(b1, 3) << 24))};
#endif
            }
            // O^T += V_s8^T * P_u8^T
            #pragma unroll
            for (int nt = 0; nt < D / 16; ++nt) {
                i8v acc{0, 0, 0, 0, 0, 0, 0, 0};
                #pragma unroll
                for (int kc = 0; kc < CH / 16; ++kc) {
                    const frag va = *reinterpret_cast<const frag*>(V0 + (ptrdiff_t) (nt * 16 + lo) * VLD + kc * 16 +
                                                                   hi * KOFF);
                    acc = wm::mad_s8u8(va, pb[kc], acc);
                }
                #pragma unroll
                for (int e = 0; e < 8; ++e) o[nt][e] = sycl::fma((float) acc[e], sp, o[nt][e]);
            }
        }
        if (!live || !qvalid || qtq < a.first || qtq >= a.row_end) return;
        const float inv = l > 0.0f ? 1.0f / l : 0.0f;
        float* const out = static_cast<float*>(a.out);
        const int64_t base = (qtq - a.first) * a.out_ld + qhead * D;
        #pragma unroll
        for (int nt = 0; nt < D / 16; ++nt) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) out[base + (int64_t) nt * 16 + wm::row_of(hi, e)] = o[nt][e] * inv;
        }
#endif
    }
};

// ---- 3. Intel XMX joint_matrix INT8 (8x16x32 on SG=16 Xe2, 8x8x32 on SG=8 Alchemist) ----
template<int SG, class Op>
inline float reduce8_tr(const sycl::sub_group& sg, int lane, const float (&a)[8], Op op) {
    constexpr int S3 = SG / 2, S2 = SG / 4, S1 = SG / 8;
    const bool b3 = (lane & S3) != 0;
    float t4[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float send = b3 ? a[k] : a[4 + k];
        const float keep = b3 ? a[4 + k] : a[k];
        t4[k] = op(keep, sycl::permute_group_by_xor(sg, send, (size_t) S3));
    }
    const bool b2 = (lane & S2) != 0;
    float t2[2];
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const float send = b2 ? t4[k] : t4[2 + k];
        const float keep = b2 ? t4[2 + k] : t4[k];
        t2[k] = op(keep, sycl::permute_group_by_xor(sg, send, (size_t) S2));
    }
    const bool b1 = (lane & S1) != 0;
    const float send1 = b1 ? t2[0] : t2[1];
    const float keep1 = b1 ? t2[1] : t2[0];
    float res = op(keep1, sycl::permute_group_by_xor(sg, send1, (size_t) S1));
    #pragma unroll
    for (int s = S1 >> 1; s >= 1; s >>= 1) res = op(res, sycl::permute_group_by_xor(sg, res, (size_t) s));
    return res;
}

template<int TN_, int SG_, int D, int BITS>
struct JmI4rKernel {
    static constexpr int TN = TN_, SG = SG_, TM = 8, TK = 32, NSG = 8, L = SG / TM;
    static constexpr int PLD = CH + 16, RB = D * BITS / 8 + 4;
    static constexpr size_t LOCAL_BYTES =
        (size_t) (2 * CH * D) + (size_t) (2 * CH) * 4 + (size_t) (NSG * TM * PLD) + (size_t) (NSG * TM * TN) * 4;
    static_assert(SG == TN && SG % TM == 0 && CH == TK && CH % TN == 0 && D % TN == 0);
    using A8 = mx::joint_matrix<sycl::sub_group, int8_t, mx::use::a, TM, TK, mx::layout::row_major>;
    using B8 = mx::joint_matrix<sycl::sub_group, int8_t, mx::use::b, TK, TN, mx::layout::ext_intel_packed>;
    using C32 = mx::joint_matrix<sycl::sub_group, int32_t, mx::use::accumulator, TM, TN>;

    FlashAttnArgs a;
    int64_t row0, row_hi;
    sycl::local_accessor<uint32_t, 1> kl, vl;   // K_vnni [(CH/TN)*(D/4)*TN], V_vnni [(D/TN)*(CH/4)*TN]
    sycl::local_accessor<float, 1> skl, svl;    // sk[CH], sv[CH]
    sycl::local_accessor<int8_t, 1> pl;         // P8[NSG][TM][PLD]
    sycl::local_accessor<float, 1> st;          // per-SG scratch [TM][TN] (also Q staging as int8 [TM][32])

    auto get(syclex::properties_tag) const {
        if constexpr (SG == 16)
            return syclex::properties{sycl::ext::intel::experimental::grf_size<256>,
                                      syclex::sub_group_size<STRATA_SUB_GROUP(SG)>};
        else
            return syclex::properties{syclex::sub_group_size<STRATA_SUB_GROUP(SG)>};
    }

    template<typename T_>
    static auto lp(T_* p) {
        return sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(p);
    }

    void operator()(sycl::nd_item<2> it) const {
#if defined(__SYCL_DEVICE_ONLY__) && !defined(__NVPTX__) && !defined(__AMDGCN__)
        constexpr float NEG = -INFINITY;
        const auto grp = it.get_group();
        const auto sg = it.get_sub_group();
        const int g = (int) sg.get_group_linear_id(), lane = (int) sg.get_local_linear_id();
        const int wid = (int) it.get_local_id(1);
        const int64_t kvh = (int64_t) it.get_group(0), G = a.n_head / a.n_kv;
        const int64_t tile_m = a.n_causal > 0 ? (int64_t) (it.get_group_range(1) - 1 - it.get_group(1))
                                              : (int64_t) it.get_group(1);
        const int64_t wg0 = row0 + tile_m * (int64_t) (NSG * TM);
        const int64_t my0 = wg0 + (int64_t) g * TM;
        const bool active = my0 < row_hi;
        const int r = lane / L, part = lane % L;

        const int64_t wg_last_tq = (std::min(row_hi, wg0 + (int64_t) (NSG * TM)) - 1) / G;
        const int64_t wg_end = wg0 < row_hi ? (a.key_lim != nullptr ? a.keys : row_lim(a, wg_last_tq)) : 0;
        const int64_t wg_begin = wg0 < row_hi ? (a.key_lim != nullptr ? 0 : row_from(a, wg0 / G) / CH * CH) : 0;

        float* const S = &st[(size_t) g * TM * TN];
        int8_t* const Qtmp = reinterpret_cast<int8_t*>(S);
        int8_t* const P8 = &pl[(size_t) g * TM * PLD];

        // Load & quantize Q per row into A8 qa[D / TK], computing row absmax first.
        float q_amax = 0.0f;
        const int64_t r_row = my0 + r, r_tq = r_row / G, r_head = kvh * G + r_row % G;
        const bool r_valid = active && r_row < row_hi && r_tq < a.rows;
        if (r_valid) {
            for (int d = part; d < D; d += L) {
                const int64_t off = r_tq * a.q_ld + r_head * D + d;
                const float v = a.q32 != nullptr ? a.q32[off] : f16_gpu::f32_from_f16(a.q[off]);
                q_amax = sycl::fmax(q_amax, sycl::fabs(v));
            }
        }
        if constexpr (L > 1) q_amax = sycl::fmax(q_amax, sycl::permute_group_by_xor(sg, q_amax, 1));
        const float q_inv = q_amax > 0.0f ? 127.0f / q_amax : 0.0f;
        const float sql = (q_amax * (1.0f / 127.0f)) * a.scale * LOG2E;
        float sql_r[TM];
        int64_t lim_r[TM], from_r[TM];
        #pragma unroll
        for (int i = 0; i < TM; ++i) {
            sql_r[i] = sycl::select_from_group(sg, sql, (size_t) (i * L));
            const int64_t rr = my0 + i, tt = rr / G;
            const bool ok = active && rr < row_hi && tt < a.rows;
            lim_r[i] = ok ? row_lim(a, tt) : 0;
            from_r[i] = ok ? row_from(a, tt) : 0;
        }
        A8 qa[D / TK];
        for (int kk = 0; kk < D / TK; ++kk) {
            for (int d = part; d < TK; d += L) {
                int8_t qv = 0;
                if (r_valid) {
                    const int64_t off = r_tq * a.q_ld + r_head * D + (int64_t) kk * TK + d;
                    const float v = a.q32 != nullptr ? a.q32[off] : f16_gpu::f32_from_f16(a.q[off]);
                    qv = (int8_t) sycl::rint(v * q_inv);
                }
                Qtmp[r * TK + d] = qv;
            }
            sycl::group_barrier(sg);
            mx::joint_matrix_load(sg, qa[kk], lp(Qtmp), TK);
            sycl::group_barrier(sg);
        }

        float o[D / TN][TM];
        #pragma unroll
        for (int nt = 0; nt < D / TN; ++nt)
            #pragma unroll
            for (int i = 0; i < TM; ++i) o[nt][i] = 0.0f;
        float m = NEG, l = 0.0f;

        const uint8_t* const k_pool = a.pools.k_i4r;
        const uint8_t* const v_pool = a.pools.v_i4r;
        const int32_t* const pt = a.pools.page_table;
        const int64_t ps = a.page_size;
        const int64_t n_kv = a.n_kv;
        uint32_t* const K_vnni = kl.get_multi_ptr<sycl::access::decorated::no>().get();
        uint32_t* const V_vnni = vl.get_multi_ptr<sycl::access::decorated::no>().get();

        for (int64_t c0 = wg_begin; c0 < wg_end; c0 += CH) {
            // Unpack K directly into VNNI layout [CH/TN][D/4][TN] (4 consecutive dims per dword).
            for (int i = wid; i < CH * (D / 8); i += NSG * SG) {
                const int jj = i / (D / 8), dd = (i - jj * (D / 8)) * 8;
                const int64_t c = c0 + jj;
                uint32_t w0 = 0u, w1 = 0u;
                if (c < wg_end) {
                    const int64_t prow = ((int64_t) pt[c / ps] * n_kv + kvh) * ps + c % ps;
                    i4r::unpack_s8_8<D, BITS>(k_pool + (size_t) prow * (size_t) RB, dd, w0, w1);
                }
                const int nt = jj / TN, col = jj - nt * TN, d4 = dd >> 2;
                K_vnni[(nt * (D / 4) + d4) * TN + col] = w0;
                K_vnni[(nt * (D / 4) + d4 + 1) * TN + col] = w1;
            }
            // Unpack V directly into VNNI layout [D/TN][CH/4][TN] (4 consecutive keys per dword).
            for (int i = wid; i < (CH / 4) * (D / 8); i += NSG * SG) {
                const int c4 = i / (D / 8), dd = (i - c4 * (D / 8)) * 8;
                uint32_t w0[4], w1[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int64_t c = c0 + (int64_t) c4 * 4 + k;
                    if (c < wg_end) {
                        const int64_t prow = ((int64_t) pt[c / ps] * n_kv + kvh) * ps + c % ps;
                        i4r::unpack_s8_8<D, BITS>(v_pool + (size_t) prow * (size_t) RB, dd, w0[k], w1[k]);
                    } else {
                        w0[k] = w1[k] = 0u;
                    }
                }
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const uint32_t p0 = ((w0[0] >> (8 * e)) & 0xffu) | (((w0[1] >> (8 * e)) & 0xffu) << 8) |
                                        (((w0[2] >> (8 * e)) & 0xffu) << 16) | (((w0[3] >> (8 * e)) & 0xffu) << 24);
                    const uint32_t p1 = ((w1[0] >> (8 * e)) & 0xffu) | (((w1[1] >> (8 * e)) & 0xffu) << 8) |
                                        (((w1[2] >> (8 * e)) & 0xffu) << 16) | (((w1[3] >> (8 * e)) & 0xffu) << 24);
                    const int d0 = dd + e, d1 = dd + 4 + e;
                    V_vnni[((d0 / TN) * (CH / 4) + c4) * TN + (d0 % TN)] = p0;
                    V_vnni[((d1 / TN) * (CH / 4) + c4) * TN + (d1 % TN)] = p1;
                }
            }
            if (wid < CH) {
                const int64_t c = c0 + wid;
                if (c < wg_end) {
                    const int64_t prow = ((int64_t) pt[c / ps] * n_kv + kvh) * ps + c % ps;
                    skl[wid] = i4r::row_half_scale<D, BITS>(k_pool + (size_t) prow * (size_t) RB);
                    svl[wid] = i4r::row_half_scale<D, BITS>(v_pool + (size_t) prow * (size_t) RB);
                } else {
                    skl[wid] = 0.0f;
                    svl[wid] = 0.0f;
                }
            }
            sycl::group_barrier(grp);
            const bool do_chunk =
                active && (a.key_lim != nullptr ||
                           (c0 < row_lim(a, (std::min(row_hi, my0 + TM) - 1) / G) && c0 + CH > row_from(a, my0 / G)));
            if (do_chunk) {
                float sc[CH / TN][TM];
                float rmax[TM];
                #pragma unroll
                for (int i = 0; i < TM; ++i) rmax[i] = NEG;
                #pragma unroll
                for (int nt = 0; nt < CH / TN; ++nt) {
                    C32 s;
                    mx::joint_matrix_fill(sg, s, 0);
                    #pragma unroll
                    for (int kk = 0; kk < D / TK; ++kk) {
                        B8 kb;
                        mx::joint_matrix_load(
                            sg, kb,
                            lp(reinterpret_cast<int8_t*>(K_vnni) +
                               (ptrdiff_t) (nt * (D / 4) + kk * (TK / 4)) * (ptrdiff_t) (TN * 4)),
                            TN * 4);
                        mx::joint_matrix_mad(sg, s, qa[kk], kb, s);
                    }
                    const int64_t key = c0 + (int64_t) nt * TN + lane;
                    const float skv = skl[nt * TN + lane];
                    int i = 0;
                    mx::joint_matrix_apply(sg, s, [&](int32_t& v) {
                        const float val = key < lim_r[i] && key >= from_r[i] ? (float) v * skv : NEG;
                        sc[nt][i] = val;
                        rmax[i] = sycl::fmax(rmax[i], val);
                        ++i;
                    });
                }
                float cmx = reduce8_tr<SG>(sg, lane, rmax, [](float x, float y) { return sycl::fmax(x, y); });
                cmx = cmx > NEG ? cmx * sql : NEG;
                float corr = 1.0f;
                if (cmx > m + LAZY_TAU) {
                    corr = m == NEG ? 0.0f : sycl::native::exp2(m - cmx);
                    l *= corr;
                    m = cmx;
                }
                if (sycl::any_of_group(sg, corr != 1.0f)) {
                    float cf[TM];
                    #pragma unroll
                    for (int i = 0; i < TM; ++i) cf[i] = sycl::select_from_group(sg, corr, (size_t) (i * L));
                    #pragma unroll
                    for (int nt = 0; nt < D / TN; ++nt)
                        #pragma unroll
                        for (int i = 0; i < TM; ++i) o[nt][i] *= cf[i];
                }
                const float chunk_scale = m == NEG || cmx == NEG ? 0.0f : sycl::native::exp2(cmx - m);
                float cmx_r[TM];
                #pragma unroll
                for (int i = 0; i < TM; ++i) cmx_r[i] = sycl::select_from_group(sg, cmx, (size_t) (i * L));

                float pv_w[CH / TN][TM];
                float rsum[TM], rvmax[TM];
                #pragma unroll
                for (int i = 0; i < TM; ++i) { rsum[i] = 0.0f; rvmax[i] = 0.0f; }
                #pragma unroll
                for (int nt = 0; nt < CH / TN; ++nt) {
                    const float sv_col = svl[nt * TN + lane];
                    #pragma unroll
                    for (int i = 0; i < TM; ++i) {
                        const float p = sc[nt][i] == NEG ? 0.0f : sycl::native::exp2(sycl::fma(sc[nt][i], sql_r[i], -cmx_r[i]));
                        rsum[i] += p;
                        const float w = p * sv_col;
                        pv_w[nt][i] = w;
                        rvmax[i] = sycl::fmax(rvmax[i], w);
                    }
                }
                const float sum = reduce8_tr<SG>(sg, lane, rsum, [](float x, float y) { return x + y; });
                l = sycl::fma(sum, chunk_scale, l);
                const float vmax = reduce8_tr<SG>(sg, lane, rvmax, [](float x, float y) { return sycl::fmax(x, y); });
                const float inv_v = vmax > 0.0f ? 127.0f / vmax : 0.0f;
                const float sp = vmax > 0.0f ? chunk_scale * vmax * (1.0f / 127.0f) : 0.0f;
                float inv_r[TM], sp_r[TM];
                #pragma unroll
                for (int i = 0; i < TM; ++i) {
                    inv_r[i] = sycl::select_from_group(sg, inv_v, (size_t) (i * L));
                    sp_r[i] = sycl::select_from_group(sg, sp, (size_t) (i * L));
                }
                #pragma unroll
                for (int nt = 0; nt < CH / TN; ++nt)
                    #pragma unroll
                    for (int i = 0; i < TM; ++i)
                        P8[i * PLD + nt * TN + lane] = (int8_t) sycl::rint(sycl::fmin(pv_w[nt][i] * inv_r[i], 127.0f));
                sycl::group_barrier(sg);

                A8 pa;
                mx::joint_matrix_load(sg, pa, lp(P8), PLD);
                #pragma unroll
                for (int nt = 0; nt < D / TN; ++nt) {
                    C32 c;
                    mx::joint_matrix_fill(sg, c, 0);
                    B8 vb;
                    mx::joint_matrix_load(sg, vb,
                                          lp(reinterpret_cast<int8_t*>(V_vnni) + (ptrdiff_t) nt * (ptrdiff_t) (CH * TN)),
                                          TN * 4);
                    mx::joint_matrix_mad(sg, c, pa, vb, c);
                    int i = 0;
                    mx::joint_matrix_apply(sg, c, [&](int32_t& v) {
                        o[nt][i] = sycl::fma((float) v, sp_r[i], o[nt][i]);
                        ++i;
                    });
                }
            }
            sycl::group_barrier(grp);
        }
        if (!active) return;
        float* const out = static_cast<float*>(a.out);
        const float inv = l > 0.0f ? 1.0f / l : 0.0f;
        const bool write = r_valid && r_tq >= a.first && r_tq < a.row_end;
        const int64_t base = write ? (r_tq - a.first) * a.out_ld + r_head * D : 0;
        for (int nt = 0; nt < D / TN; ++nt) {
            #pragma unroll
            for (int i = 0; i < TM; ++i) S[i * TN + lane] = o[nt][i];
            sycl::group_barrier(sg);
            if (write) {
                for (int d = part; d < TN; d += L) out[base + (int64_t) nt * TN + d] = S[r * TN + d] * inv;
            }
            sycl::group_barrier(sg);
        }
#else
        (void) it;
#endif
    }
};

inline int jm_s8_kind(const sycl::device& d) {
    if (!xe::attn::built(0)) return 0;
    static core::PerDevice<int> per_dev;
    return per_dev.get(d, [&d] {
        for (const mx::combination& c : matrix_combinations(d)) {
            if (c.atype != mx::matrix_type::sint8 || c.btype != mx::matrix_type::sint8 ||
                c.ctype != mx::matrix_type::sint32 || c.ksize != 32 ||
                !(c.msize == 8 || (c.msize == 0 && c.max_msize >= 8)))
                continue;
            const auto sgs = d.get_info<sycl::info::device::sub_group_sizes>();
            auto has = [&](size_t n) { return std::find(sgs.begin(), sgs.end(), n) != sgs.end(); };
            if (c.nsize == 16 && has(16)) return 16;
            if (c.nsize == 8 && has(8)) return 8;
        }
        return 0;
    });
}

template<int D, int BITS>
bool launch_nv(sycl::queue& q, const FlashAttnArgs& a) {
    using K = NvI4rKernel<D, BITS>;
    const size_t slm = q.get_device().get_info<sycl::info::device::local_mem_size>();
    if (slm < K::LOCAL_BYTES) return false;
    const int64_t G = a.n_head / a.n_kv, row0 = a.first * G, row_hi = a.row_end * G;
    const int64_t bq = (int64_t) K::NW * 16;
    const size_t groups = (size_t) ((row_hi - row0 + bq - 1) / bq);
    q.submit([&](sycl::handler& h) {
        K k{a, row0, row_hi,
            sycl::local_accessor<int8_t, 1>(sycl::range<1>((size_t) CH * K::KLD), h),
            sycl::local_accessor<int8_t, 1>(sycl::range<1>((size_t) D * K::NVLD), h),
            sycl::local_accessor<float, 1>(sycl::range<1>(CH), h),
            sycl::local_accessor<float, 1>(sycl::range<1>(CH), h)};
        h.parallel_for(sycl::nd_range<2>({(size_t) a.n_kv, groups * K::WG}, {1, (size_t) K::WG}), k);
    });
    return true;
}

template<int D, int BITS>
bool launch_wmma(sycl::queue& q, const FlashAttnArgs& a) {
    using K = WmmaI4rKernel<D, BITS>;
    const size_t slm = q.get_device().get_info<sycl::info::device::local_mem_size>();
    if (slm < K::LOCAL_BYTES) return false;
    const int64_t G = a.n_head / a.n_kv, row0 = a.first * G, row_hi = a.row_end * G;
    const int64_t bq = (int64_t) K::NW * 16;
    const size_t groups = (size_t) ((row_hi - row0 + bq - 1) / bq);
    q.submit([&](sycl::handler& h) {
        K k{a, row0, row_hi,
            sycl::local_accessor<int8_t, 1>(sycl::range<1>((size_t) CH * K::KLD), h),
            sycl::local_accessor<int8_t, 1>(sycl::range<1>((size_t) D * K::VLD), h),
            sycl::local_accessor<float, 1>(sycl::range<1>(CH), h),
            sycl::local_accessor<float, 1>(sycl::range<1>(CH), h)};
        h.parallel_for(sycl::nd_range<2>({(size_t) a.n_kv, groups * K::WG}, {1, (size_t) K::WG}), k);
    });
    return true;
}

template<int TN, int SG, int D, int BITS>
bool launch_jm(sycl::queue& q, const FlashAttnArgs& a) {
    using K = JmI4rKernel<TN, SG, D, BITS>;
    const size_t slm = q.get_device().get_info<sycl::info::device::local_mem_size>();
    if (slm < K::LOCAL_BYTES) return false;
    const int64_t G = a.n_head / a.n_kv, row0 = a.first * G, row_hi = a.row_end * G;
    const int64_t bq = (int64_t) K::NSG * K::TM;
    const size_t groups = (size_t) ((row_hi - row0 + bq - 1) / bq);
    q.submit([&](sycl::handler& h) {
        K k{a, row0, row_hi,
            sycl::local_accessor<uint32_t, 1>(sycl::range<1>((size_t) (CH * D / 4)), h),
            sycl::local_accessor<uint32_t, 1>(sycl::range<1>((size_t) (CH * D / 4)), h),
            sycl::local_accessor<float, 1>(sycl::range<1>(CH), h),
            sycl::local_accessor<float, 1>(sycl::range<1>(CH), h),
            sycl::local_accessor<int8_t, 1>(sycl::range<1>((size_t) K::NSG * K::TM * K::PLD), h),
            sycl::local_accessor<float, 1>(sycl::range<1>((size_t) K::NSG * K::TM * TN), h)};
        h.parallel_for(sycl::nd_range<2>({(size_t) a.n_kv, groups * (size_t) (K::NSG * SG)},
                                         {1, (size_t) (K::NSG * SG)}),
                       k);
    });
    return true;
}

template<int D>
bool run(sycl::queue& q, const FlashAttnArgs& a, int p, bool ptx_ok) {
    if (!a.out_f32 || a.lse != nullptr || a.pools.k_i4r == nullptr || a.pools.v_i4r == nullptr ||
        a.pools.k_sink != nullptr || a.pools.v_sink != nullptr || !kv_i4r_bits_ok(a.pools.i4r_bits))
        return false;
    const int bits = a.pools.i4r_bits;
    if (p == 2 && ptx_ok) return bits == 6 ? launch_nv<D, 6>(q, a) : launch_nv<D, 4>(q, a);
    if (p == 3 && has_form(q.get_device(), MatrixForm::wmma))
        return bits == 6 ? launch_wmma<D, 6>(q, a) : launch_wmma<D, 4>(q, a);
    if (p == 0 || p == 1) {
        const int jk = jm_s8_kind(q.get_device());
        if (jk == 16) return bits == 6 ? launch_jm<16, 16, D, 6>(q, a) : launch_jm<16, 16, D, 4>(q, a);
        if (jk == 8) return bits == 6 ? launch_jm<8, 8, D, 6>(q, a) : launch_jm<8, 8, D, 4>(q, a);
    }
    return false;
}

}  // namespace strata::kernels::xe::i4r_attn

// SPDX-FileCopyrightText: 2026 the YASAKANI authors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND Apache-2.0
// src/kernels/xe/yskn_mma.cpp - the decode's .yskn product on the int8 matrix units (yskn_mma.hpp,
// strata/kernels/yskn.hpp), written anew in SYCL from YASAKANI's lnord.cu and a8_prologue.cuh as the DP4a form
// (src/kernels/xe/yskn.cpp) is, on the matrix parts the engine already shares: RDNA3's and RDNA4's int8 WMMA
// (amd_wmma.hpp), Intel's XMX (the VNNI-packed B of iq_mmq's intel_reg_body), and joint_matrix's 16x16x16 int8 tiles
// (NVIDIA's tensor cores, shape from the device's report).  The same integer sums as the DP4a form, the same bits:
// each sub-group runs independently over its 512-groups with ZERO work-group barriers inside the K-loop (only one
// barrier after loading the 8 KiB int8 table and 64 B row factors into SLM):
// - AMD WMMA (8.1 KiB SLM): register-direct decode via two sub-group XOR shuffles, zero B/A/C SLM staging.
// - Intel XMX (12.1 KiB Xe2 / 16.1 KiB Xe-HPG): per-sub-group 32-col VNNI micro-tile, skips rows 8..15 when T <= 8.
// - joint_matrix 16x16x16 (12.1 KiB SLM): per-warp 16x32 micro-tiles with aliased C tile (4x SM occupancy vs 30 KiB).
#include "yskn_mma.hpp"

#include "amd_wmma.hpp"
#include "device_caps.hpp"
#include "device_target.hpp"
#include "strata/core/per_device.hpp"
#include "strata/core/runtime.hpp"
#include "strata/kernels/matrix_report.hpp"
#include "strata/kernels/trellis.hpp"
#include "strata/kernels/yskn_sum.hpp"
#include "strata/platform/env.hpp"
#define STRATA_DEVICE_ARCH_TAG_TU xe_yskn_mma
#include "strata/kernels/device_arch_tag.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>

namespace strata::kernels {
namespace {

namespace mx = sycl::ext::oneapi::experimental::matrix;
namespace syclex = sycl::ext::oneapi::experimental;
namespace ys = strata::kernels::yskn;
using u32x4 = uint32_t __attribute__((ext_vector_type(4)));   // one 16-byte access (sycl::uint4 is split on NVPTX)

// AMD's device compile has joint_matrix on CDNA's matrix cores only: RDNA3 and RDNA4 take their int8 WMMA instead
// (STRATA_AMD_WMMA), the other devices joint_matrix (as iq_mmq's guards)
#if defined(__SYCL_DEVICE_ONLY__) && defined(__AMDGCN__)
#define YSKN_MMA_JOINT 0
#define YSKN_MMA_WMMA STRATA_AMD_WMMA
#else
#define YSKN_MMA_JOINT 1
#define YSKN_MMA_WMMA 0
#endif
// Intel's XMX shapes (the VNNI-packed B): Intel's device compile and the host's, never NVIDIA's or AMD's
#define YSKN_MMA_INTEL (YSKN_MMA_JOINT && !STRATA_DEVICE_NOT_INTEL)

constexpr int kGroup = 512;
constexpr int kStates = 4096;
constexpr int WN = 64;             // output rows a work-group (the device order's rows are a multiple of 64)
constexpr int LANES_32 = 128;      // 4 sub-groups of 32 lanes (AMD WMMA, NVIDIA/joint_matrix 16x16x16)
constexpr int LANES_IS = 64;       // 64 / IN sub-groups of IN lanes (Intel XMX: 4x16 Xe2, 8x8 Xe-HPG)
constexpr int KH = 256;            // K a half: one unit
constexpr int up128(int b) { return (b + 127) / 128 * 128; }

// Shared SLM layout per work-group: int8 codebook (8 KiB), row factors (64 B), optional per-sub-group scratch.
constexpr int LUT_OFF = 0;
constexpr int FAC_OFF = up128(LUT_OFF + kStates * 2);
constexpr int SG_OFF = up128(FAC_OFF + kYsknMmaRows * 4);
constexpr int LOCAL_WM = SG_OFF;                         // 8,320 B (register-direct WMMA: zero B/A/C SLM)
constexpr int LOCAL_JM = SG_OFF + 4 * 1024;              // 12,416 B (4 warps x 1 KiB aliased al+bl / cp)
template<int IN> constexpr int LOCAL_IS = SG_OFF + (WN / IN) * 1024;   // 12,416 B (Xe2) / 16,512 B (Xe-HPG)

template<typename T>
inline auto local_as(sycl::multi_ptr<uint8_t, sycl::access::address_space::local_space, sycl::access::decorated::no> p) {
    using V = sycl::multi_ptr<void, sycl::access::address_space::local_space, sycl::access::decorated::no>;
    return static_cast<sycl::multi_ptr<T, sycl::access::address_space::local_space, sycl::access::decorated::no>>(
        static_cast<V>(p));
}

using strata::kernels::trellis::state_half;
using strata::kernels::trellis::state_of;

struct Fields {
    const uint32_t* words;
    const uint16_t* lut8;
    const int8_t* xq;
    const float* alpha;
    int64_t* part;
    int rows, cols, T, nw;
    sycl::local_accessor<uint8_t, 1> lm;
};

// Shared prologue: load the 8 KiB int8 table and compute the T fixed-point row factors once per work-group.
template<int LANES>
inline void load_lut_fac(sycl::nd_item<1> it, const Fields& f,
                         sycl::multi_ptr<uint16_t, sycl::access::address_space::local_space, sycl::access::decorated::no> lut,
                         sycl::multi_ptr<float, sycl::access::address_space::local_space, sycl::access::decorated::no> fac) {
    const int lid = (int) it.get_local_id(0);
    for (int i = lid; i < kStates; i += LANES) lut[i] = f.lut8[i];
    const int G = f.cols / kGroup;
    if (lid < kYsknMmaRows) {
        float m = 0.f;
        if (lid < f.T)
            for (int g = 0; g < G; ++g) m = sycl::fmax(m, f.alpha[lid * G + g]);
        fac[lid] = ys::fixed_factor(m);
    }
    sycl::group_barrier(it.get_group());
}

// ---------------------------------------------------------------- AMD RDNA3 / RDNA4 register-direct WMMA (8.1 KiB SLM)
template<int K>
struct KernelWm {
    static constexpr int kLanes = LANES_32;
    static constexpr int kLocal = LOCAL_WM;
    Fields f;
    [[sycl::reqd_work_group_size(LANES_32), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(32))]]
    void operator()(sycl::nd_item<1> it) const {
#if YSKN_MMA_WMMA
        const auto sg = it.get_sub_group();
        const int sgid = (int) sg.get_group_linear_id(), lane = (int) sg.get_local_linear_id();
        const int gid = (int) it.get_group(0), tile = gid / f.nw, wk = gid % f.nw;
        const int lo = lane & 15, hi = lane >> 4;
        const int r = tile * WN + sgid * 16 + lo;
        const auto base = f.lm.template get_multi_ptr<sycl::access::decorated::no>();
        auto lut = local_as<uint16_t>(base + LUT_OFF);
        auto fac = local_as<float>(base + FAC_OFF);
        load_lut_fac<LANES_32>(it, f, lut, fac);

        const int G = f.cols / kGroup, gpw = G / f.nw;
        int64_t acc[8] = {};
        using s8f = xe::wmma::s8f;
        auto pair_w = [&](uint32_t s0, uint32_t s1) -> uint32_t {
            return (uint32_t) lut[s0] | ((uint32_t) lut[s1] << 16);
        };
        auto mma_step = [&](int kbase, int p, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, xe::wmma::iv8& ci) {
#if defined(__GFX12__)
            const uint32_t s0 = sycl::permute_group_by_xor(sg, hi == 0 ? w2 : w0, 16);
            const uint32_t s1 = sycl::permute_group_by_xor(sg, hi == 0 ? w3 : w1, 16);
            const s8f b0 = hi == 0 ? s8f{(int) w0, (int) w1} : s8f{(int) s0, (int) s1};
            const s8f b1 = hi == 0 ? s8f{(int) s0, (int) s1} : s8f{(int) w2, (int) w3};
            const s8f a0 = lo < f.T ? *reinterpret_cast<const s8f*>(f.xq + (size_t) lo * f.cols + kbase + 16 * p + hi * 8)
                                    : s8f{0, 0};
            ci = xe::wmma::mad_s8(a0, b0, ci);
            const s8f a1 = lo < f.T ? *reinterpret_cast<const s8f*>(f.xq + (size_t) lo * f.cols + kbase + 128 + 16 * p + hi * 8)
                                    : s8f{0, 0};
            ci = xe::wmma::mad_s8(a1, b1, ci);
#else
            const uint32_t w0_p = sycl::permute_group_by_xor(sg, w0, 16);
            const uint32_t w1_p = sycl::permute_group_by_xor(sg, w1, 16);
            const uint32_t w2_p = sycl::permute_group_by_xor(sg, w2, 16);
            const uint32_t w3_p = sycl::permute_group_by_xor(sg, w3, 16);
            const s8f b0 = hi == 0 ? s8f{(int) w0, (int) w1, (int) w2, (int) w3}
                                   : s8f{(int) w0_p, (int) w1_p, (int) w2_p, (int) w3_p};
            const s8f b1 = hi != 0 ? s8f{(int) w0, (int) w1, (int) w2, (int) w3}
                                   : s8f{(int) w0_p, (int) w1_p, (int) w2_p, (int) w3_p};
            const s8f a0 = lo < f.T ? *reinterpret_cast<const s8f*>(f.xq + (size_t) lo * f.cols + kbase + 16 * p)
                                    : s8f{0, 0, 0, 0};
            ci = xe::wmma::mad_s8(a0, b0, ci);
            const s8f a1 = lo < f.T ? *reinterpret_cast<const s8f*>(f.xq + (size_t) lo * f.cols + kbase + 128 + 16 * p)
                                    : s8f{0, 0, 0, 0};
            ci = xe::wmma::mad_s8(a1, b1, ci);
#endif
        };

        for (int g = wk * gpw; g < (wk + 1) * gpw; ++g) {
            xe::wmma::iv8 ci{0, 0, 0, 0, 0, 0, 0, 0};
            for (int h = 0; h < 2; ++h) {
                const int s = 2 * g + h, kbase = g * kGroup + h * KH;
                if constexpr (K % 2 == 0) {
                    constexpr int CH = K / 2;
                    uint32_t u[2 * K + 1];
#pragma unroll
                    for (int c = 0; c < CH; ++c) {
                        const u32x4 v = *reinterpret_cast<const u32x4*>(
                            f.words + (((size_t) s * K + (size_t) (hi * CH + c)) * f.rows + r) * 4);
                        u[1 + 4 * c] = v[0];
                        u[1 + 4 * c + 1] = v[1];
                        u[1 + 4 * c + 2] = v[2];
                        u[1 + 4 * c + 3] = v[3];
                    }
                    const uint32_t carry = sycl::permute_group_by_xor(sg, u[2 * K], 16);
                    u[0] = hi != 0 ? carry : 0u;
#pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        uint32_t w0, w1, w2, w3;
                        if (hi == 0) {
                            w0 = pair_w(state_half<K>(u, 8 * p + 0, 0), state_half<K>(u, 8 * p + 1, 0));
                            w1 = pair_w(state_half<K>(u, 8 * p + 2, 0), state_half<K>(u, 8 * p + 3, 0));
                            w2 = pair_w(state_half<K>(u, 8 * p + 4, 0), state_half<K>(u, 8 * p + 5, 0));
                            w3 = pair_w(state_half<K>(u, 8 * p + 6, 0), state_half<K>(u, 8 * p + 7, 0));
                        } else {
                            w0 = pair_w(state_half<K>(u, 64 + 8 * p + 0, 2 * K), state_half<K>(u, 64 + 8 * p + 1, 2 * K));
                            w1 = pair_w(state_half<K>(u, 64 + 8 * p + 2, 2 * K), state_half<K>(u, 64 + 8 * p + 3, 2 * K));
                            w2 = pair_w(state_half<K>(u, 64 + 8 * p + 4, 2 * K), state_half<K>(u, 64 + 8 * p + 5, 2 * K));
                            w3 = pair_w(state_half<K>(u, 64 + 8 * p + 6, 2 * K), state_half<K>(u, 64 + 8 * p + 7, 2 * K));
                        }
                        mma_step(kbase, p, w0, w1, w2, w3, ci);
                    }
                } else {
                    uint32_t u[4 * K];
#pragma unroll
                    for (int c = 0; c < K; ++c) {
                        const u32x4 v = *reinterpret_cast<const u32x4*>(
                            f.words + (((size_t) s * K + c) * f.rows + r) * 4);
                        u[4 * c] = v[0];
                        u[4 * c + 1] = v[1];
                        u[4 * c + 2] = v[2];
                        u[4 * c + 3] = v[3];
                    }
#pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        uint32_t w0, w1, w2, w3;
                        if (hi == 0) {
                            w0 = pair_w(state_of<K>(u, 8 * p + 0), state_of<K>(u, 8 * p + 1));
                            w1 = pair_w(state_of<K>(u, 8 * p + 2), state_of<K>(u, 8 * p + 3));
                            w2 = pair_w(state_of<K>(u, 8 * p + 4), state_of<K>(u, 8 * p + 5));
                            w3 = pair_w(state_of<K>(u, 8 * p + 6), state_of<K>(u, 8 * p + 7));
                        } else {
                            w0 = pair_w(state_of<K>(u, 64 + 8 * p + 0), state_of<K>(u, 64 + 8 * p + 1));
                            w1 = pair_w(state_of<K>(u, 64 + 8 * p + 2), state_of<K>(u, 64 + 8 * p + 3));
                            w2 = pair_w(state_of<K>(u, 64 + 8 * p + 4), state_of<K>(u, 64 + 8 * p + 5));
                            w3 = pair_w(state_of<K>(u, 64 + 8 * p + 6), state_of<K>(u, 64 + 8 * p + 7));
                        }
                        mma_step(kbase, p, w0, w1, w2, w3, ci);
                    }
                }
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int t = xe::wmma::row_of(hi, e);
                if (t < f.T) acc[e] += ys::group_term(ci[e], ys::fixed_scale(f.alpha[t * G + g], fac[t]));
            }
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int t = xe::wmma::row_of(hi, e);
            if (t < f.T) f.part[((size_t) wk * f.T + t) * f.rows + r] = acc[e];
        }
#else
        (void) it;
#endif
    }
};

// ---------------------------------------------------------------- joint_matrix 16x16x16 per-warp micro-SLM (12.1 KiB)
template<int K>
struct KernelJm {
    static constexpr int kLanes = LANES_32;
    static constexpr int kLocal = LOCAL_JM;
    Fields f;
    [[sycl::reqd_work_group_size(LANES_32), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(32))]]
    void operator()(sycl::nd_item<1> it) const {
#if YSKN_MMA_JOINT
        const auto sg = it.get_sub_group();
        const int sgid = (int) sg.get_group_linear_id(), lane = (int) sg.get_local_linear_id();
        const int gid = (int) it.get_group(0), tile = gid / f.nw, wk = gid % f.nw;
        const int lo = lane & 15, hi = lane >> 4;
        const int r_sg = tile * WN + sgid * 16, r = r_sg + lo;
        const auto base = f.lm.template get_multi_ptr<sycl::access::decorated::no>();
        auto lut = local_as<uint16_t>(base + LUT_OFF);
        auto fac = local_as<float>(base + FAC_OFF);
        auto sg_mem = base + SG_OFF + sgid * 1024;
        auto al = local_as<int8_t>(sg_mem);             // 16 x 32 (512 B): two 16x16 tiles side by side
        auto bl = local_as<int8_t>(sg_mem + 512);       // 16 x 32 (512 B): two 16x16 col-major tiles side by side
        auto cp = local_as<int32_t>(sg_mem);            // 16 x 16 (1024 B): aliases al + bl after both halves finish
        load_lut_fac<LANES_32>(it, f, lut, fac);

        const int G = f.cols / kGroup, gpw = G / f.nw;
        int64_t acc[8] = {};
        auto pair_w = [&](uint32_t s0, uint32_t s1) -> uint32_t {
            return (uint32_t) lut[s0] | ((uint32_t) lut[s1] << 16);
        };
        auto mma_step = [&](int kbase, int p, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
                            mx::joint_matrix<sycl::sub_group, int32_t, mx::use::accumulator, 16, 16>& ci) {
            *reinterpret_cast<u32x4*>(bl.get() + (size_t) lo * 32 + hi * 16) = u32x4{w0, w1, w2, w3};
            const u32x4 av = lo < f.T
                ? *reinterpret_cast<const u32x4*>(f.xq + (size_t) lo * f.cols + kbase + hi * 128 + 16 * p)
                : u32x4{0u, 0u, 0u, 0u};
            *reinterpret_cast<u32x4*>(al.get() + (size_t) lo * 32 + hi * 16) = av;
            sycl::group_barrier(sg);
            mx::joint_matrix<sycl::sub_group, int8_t, mx::use::a, 16, 16, mx::layout::row_major> a;
            mx::joint_matrix<sycl::sub_group, int8_t, mx::use::b, 16, 16, mx::layout::col_major> b;
            mx::joint_matrix_load(sg, a, al, 32);
            mx::joint_matrix_load(sg, b, bl, 32);
            mx::joint_matrix_mad(sg, ci, a, b, ci);
            mx::joint_matrix_load(sg, a, al + 16, 32);
            mx::joint_matrix_load(sg, b, bl + 16, 32);
            mx::joint_matrix_mad(sg, ci, a, b, ci);
            sycl::group_barrier(sg);
        };

        for (int g = wk * gpw; g < (wk + 1) * gpw; ++g) {
            mx::joint_matrix<sycl::sub_group, int32_t, mx::use::accumulator, 16, 16> ci;
            mx::joint_matrix_fill(sg, ci, 0);
            for (int h = 0; h < 2; ++h) {
                const int s = 2 * g + h, kbase = g * kGroup + h * KH;
                if constexpr (K % 2 == 0) {
                    constexpr int CH = K / 2;
                    uint32_t u[2 * K + 1];
#pragma unroll
                    for (int c = 0; c < CH; ++c) {
                        const u32x4 v = *reinterpret_cast<const u32x4*>(
                            f.words + (((size_t) s * K + (size_t) (hi * CH + c)) * f.rows + r) * 4);
                        u[1 + 4 * c] = v[0];
                        u[1 + 4 * c + 1] = v[1];
                        u[1 + 4 * c + 2] = v[2];
                        u[1 + 4 * c + 3] = v[3];
                    }
                    const uint32_t carry = sycl::permute_group_by_xor(sg, u[2 * K], 16);
                    u[0] = hi != 0 ? carry : 0u;
#pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        uint32_t w0, w1, w2, w3;
                        if (hi == 0) {
                            w0 = pair_w(state_half<K>(u, 8 * p + 0, 0), state_half<K>(u, 8 * p + 1, 0));
                            w1 = pair_w(state_half<K>(u, 8 * p + 2, 0), state_half<K>(u, 8 * p + 3, 0));
                            w2 = pair_w(state_half<K>(u, 8 * p + 4, 0), state_half<K>(u, 8 * p + 5, 0));
                            w3 = pair_w(state_half<K>(u, 8 * p + 6, 0), state_half<K>(u, 8 * p + 7, 0));
                        } else {
                            w0 = pair_w(state_half<K>(u, 64 + 8 * p + 0, 2 * K), state_half<K>(u, 64 + 8 * p + 1, 2 * K));
                            w1 = pair_w(state_half<K>(u, 64 + 8 * p + 2, 2 * K), state_half<K>(u, 64 + 8 * p + 3, 2 * K));
                            w2 = pair_w(state_half<K>(u, 64 + 8 * p + 4, 2 * K), state_half<K>(u, 64 + 8 * p + 5, 2 * K));
                            w3 = pair_w(state_half<K>(u, 64 + 8 * p + 6, 2 * K), state_half<K>(u, 64 + 8 * p + 7, 2 * K));
                        }
                        mma_step(kbase, p, w0, w1, w2, w3, ci);
                    }
                } else {
                    uint32_t u[4 * K];
#pragma unroll
                    for (int c = 0; c < K; ++c) {
                        const u32x4 v = *reinterpret_cast<const u32x4*>(
                            f.words + (((size_t) s * K + c) * f.rows + r) * 4);
                        u[4 * c] = v[0];
                        u[4 * c + 1] = v[1];
                        u[4 * c + 2] = v[2];
                        u[4 * c + 3] = v[3];
                    }
#pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        uint32_t w0, w1, w2, w3;
                        if (hi == 0) {
                            w0 = pair_w(state_of<K>(u, 8 * p + 0), state_of<K>(u, 8 * p + 1));
                            w1 = pair_w(state_of<K>(u, 8 * p + 2), state_of<K>(u, 8 * p + 3));
                            w2 = pair_w(state_of<K>(u, 8 * p + 4), state_of<K>(u, 8 * p + 5));
                            w3 = pair_w(state_of<K>(u, 8 * p + 6), state_of<K>(u, 8 * p + 7));
                        } else {
                            w0 = pair_w(state_of<K>(u, 64 + 8 * p + 0), state_of<K>(u, 64 + 8 * p + 1));
                            w1 = pair_w(state_of<K>(u, 64 + 8 * p + 2), state_of<K>(u, 64 + 8 * p + 3));
                            w2 = pair_w(state_of<K>(u, 64 + 8 * p + 4), state_of<K>(u, 64 + 8 * p + 5));
                            w3 = pair_w(state_of<K>(u, 64 + 8 * p + 6), state_of<K>(u, 64 + 8 * p + 7));
                        }
                        mma_step(kbase, p, w0, w1, w2, w3, ci);
                    }
                }
            }
            mx::joint_matrix_store(sg, ci, cp, 16, mx::layout::row_major);
            sycl::group_barrier(sg);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int idx = lane + i * 32, t = idx >> 4;
                if (t < f.T) acc[i] += ys::group_term(cp[idx], ys::fixed_scale(f.alpha[t * G + g], fac[t]));
            }
            sycl::group_barrier(sg);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int idx = lane + i * 32, t = idx >> 4, nn = idx & 15;
            if (t < f.T) f.part[((size_t) wk * f.T + t) * f.rows + r_sg + nn] = acc[i];
        }
#else
        (void) it;
#endif
    }
};

// ---------------------------------------------------------------- Intel XMX per-sub-group VNNI micro-SLM (12.1 KiB)
template<int IN, int K>
struct KernelIs {
    static constexpr int kLanes = LANES_IS;
    static constexpr int kLocal = LOCAL_IS<IN>;
    Fields f;
    void operator()(sycl::nd_item<1> it) const {
#if YSKN_MMA_INTEL
        constexpr int IM = 8, IK = 32;
        const auto sg = it.get_sub_group();
        const int sgid = (int) sg.get_group_linear_id(), lane = (int) sg.get_local_linear_id();
        const int gid = (int) it.get_group(0), tile = gid / f.nw, wk = gid % f.nw;
        const int r = tile * WN + sgid * IN + lane;
        const auto base = f.lm.template get_multi_ptr<sycl::access::decorated::no>();
        auto lut = local_as<uint16_t>(base + LUT_OFF);
        auto fac = local_as<float>(base + FAC_OFF);
        auto sg_mem = base + SG_OFF + sgid * 1024;
        auto bl = local_as<int8_t>(sg_mem);              // 32 x IN VNNI (512 B Xe2 / 256 B Xe-HPG)
        auto bw = local_as<uint32_t>(sg_mem);
        auto al0 = local_as<int8_t>(sg_mem + 512);       // 8 x 32 activations for rows 0..7 (256 B)
        auto al1 = local_as<int8_t>(sg_mem + 768);       // 8 x 32 activations for rows 8..15 (256 B)
        auto cp = local_as<int32_t>(sg_mem);             // 8 x IN accumulators (512 B Xe2 / 256 B Xe-HPG, aliases bl)
        load_lut_fac<LANES_IS>(it, f, lut, fac);

        const int G = f.cols / kGroup, gpw = G / f.nw;
        const bool two_rt = f.T > IM;
        int64_t acc0[IM] = {}, acc1[IM] = {};
        auto load_a = [&](auto dst, int t0, int kbase, int p) {
            constexpr int VECS = (IM * IK) / 16;   // 16 u32x4 vectors (256 B)
#pragma unroll
            for (int v = lane; v < VECS; v += IN) {
                const int rr = v >> 1, cc = (v & 1) * 16, tr = t0 + rr;
                const u32x4 val = tr < f.T
                    ? *reinterpret_cast<const u32x4*>(f.xq + (size_t) tr * f.cols + kbase + p * IK + cc)
                    : u32x4{0u, 0u, 0u, 0u};
                *reinterpret_cast<u32x4*>(dst.get() + (size_t) rr * IK + cc) = val;
            }
        };

        for (int g = wk * gpw; g < (wk + 1) * gpw; ++g) {
            mx::joint_matrix<sycl::sub_group, int32_t, mx::use::accumulator, IM, IN> ci0, ci1;
            mx::joint_matrix_fill(sg, ci0, 0);
            if (two_rt) mx::joint_matrix_fill(sg, ci1, 0);
            for (int h = 0; h < 2; ++h) {
                const int s = 2 * g + h, kbase = g * kGroup + h * KH;
                uint32_t u[4 * K];
#pragma unroll
                for (int c = 0; c < K; ++c) {
                    const u32x4 v = *reinterpret_cast<const u32x4*>(
                        f.words + (((size_t) s * K + c) * f.rows + r) * 4);
                    u[4 * c] = v[0];
                    u[4 * c + 1] = v[1];
                    u[4 * c + 2] = v[2];
                    u[4 * c + 3] = v[3];
                }
#pragma unroll
                for (int p = 0; p < 8; ++p) {
#pragma unroll
                    for (int dj = 0; dj < 8; ++dj) {
                        const int j = 8 * p + dj;
                        bw[(size_t) dj * IN + lane] = (uint32_t) lut[state_of<K>(u, 2 * j)] |
                                                      ((uint32_t) lut[state_of<K>(u, 2 * j + 1)] << 16);
                    }
                    load_a(al0, 0, kbase, p);
                    if (two_rt) load_a(al1, IM, kbase, p);
                    sycl::group_barrier(sg);
                    mx::joint_matrix<sycl::sub_group, int8_t, mx::use::a, IM, IK, mx::layout::row_major> a;
                    mx::joint_matrix<sycl::sub_group, int8_t, mx::use::b, IK, IN, mx::layout::ext_intel_packed> b;
                    mx::joint_matrix_load(sg, b, bl, IN * 4);
                    mx::joint_matrix_load(sg, a, al0, IK);
                    mx::joint_matrix_mad(sg, ci0, a, b, ci0);
                    if (two_rt) {
                        mx::joint_matrix_load(sg, a, al1, IK);
                        mx::joint_matrix_mad(sg, ci1, a, b, ci1);
                    }
                    sycl::group_barrier(sg);
                }
            }
            mx::joint_matrix_store(sg, ci0, cp, IN, mx::layout::row_major);
            sycl::group_barrier(sg);
#pragma unroll
            for (int t = 0; t < IM; ++t)
                if (t < f.T) acc0[t] += ys::group_term(cp[(size_t) t * IN + lane], ys::fixed_scale(f.alpha[t * G + g], fac[t]));
            if (two_rt) {
                sycl::group_barrier(sg);
                mx::joint_matrix_store(sg, ci1, cp, IN, mx::layout::row_major);
                sycl::group_barrier(sg);
#pragma unroll
                for (int t = 0; t < IM; ++t)
                    if (IM + t < f.T)
                        acc1[t] += ys::group_term(cp[(size_t) t * IN + lane],
                                                  ys::fixed_scale(f.alpha[(IM + t) * G + g], fac[IM + t]));
            }
            sycl::group_barrier(sg);
        }
#pragma unroll
        for (int t = 0; t < IM; ++t)
            if (t < f.T) f.part[((size_t) wk * f.T + t) * f.rows + r] = acc0[t];
        if (two_rt) {
#pragma unroll
            for (int t = 0; t < IM; ++t)
                if (IM + t < f.T) f.part[((size_t) wk * f.T + (IM + t)) * f.rows + r] = acc1[t];
        }
#else
        (void) it;
#endif
    }
    auto get(syclex::properties_tag) const { return syclex::properties{syclex::sub_group_size<STRATA_SUB_GROUP(IN)>}; }
};

template<int K> using KernelIs16 = KernelIs<16, K>;
template<int K> using KernelIs8 = KernelIs<8, K>;

sycl::queue& queue_for(void* stream) { return core::Runtime::get().stream(stream); }

template<class KT>
sycl::event launch(sycl::queue& q, const Fields& f) {
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint8_t, 1> lm(sycl::range<1>((size_t) KT::kLocal), h);
        Fields ff = f;
        ff.lm = lm;
        const size_t groups = (size_t) (f.rows / WN) * f.nw;
        h.parallel_for(sycl::nd_range<1>(groups * (size_t) KT::kLanes, (size_t) KT::kLanes), KT{ff});
    });
}

#define YSKN_MMA_K(KT)                                                                  \
    case 4: return launch<KT<4>>(q, f);                                                 \
    case 5: return launch<KT<5>>(q, f);                                                 \
    case 6: return launch<KT<6>>(q, f);                                                 \
    case 7: return launch<KT<7>>(q, f);                                                 \
    case 10: return launch<KT<10>>(q, f);                                               \
    default: return launch<KT<8>>(q, f)

// the form's kernel builds for this device (its registers, its sub-group size), asked once
template<class KT>
bool builds(sycl::queue& q) {
    try {
        (void) sycl::get_kernel_bundle<sycl::bundle_state::executable>(q.get_context(), {q.get_device()},
                                                                       {sycl::get_kernel_id<KT>()});
        return true;
    } catch (const sycl::exception&) {
        return false;
    }
}

// the device's int8 matrix combination (sint8 . sint8 into sint32) of m x n x k
bool reported(const std::vector<mx::combination>& combos, size_t m, size_t n, size_t k) {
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

// the choice kept for the device: the form (yskn_mma_shape) and the row boundary the load times
struct Choice {
    int shape = 0;
    int boundary = kYsknMmaRows + 1;   // the smallest window rows taking the matrix form (past the most: never)
    bool timed = false;
};
Choice& choice_of(sycl::queue& q) {
    static core::PerDevice<std::shared_ptr<Choice>> per_device;
    return *per_device.get(q.get_device(), [&q] {
        auto c = std::make_shared<Choice>();
        c->shape = xe::yskn_mma_shape(q);
        return c;
    });
}
int mma_env() {
    static const int v = [] {
        const char* e = strata::env_get("YSKN_MMA");
        return e == nullptr || e[0] == '\0' ? -1 : (int) (std::strtol(e, nullptr, 10) != 0);
    }();
    return v;
}

}  // namespace

namespace xe {

int yskn_mma_shape(sycl::queue& q) {
    static core::PerDevice<int> per_device;
    return per_device.get(q.get_device(), [&q] {
        if (no_xmx()) return 0;
        const sycl::device d = q.get_device();
        const size_t lmem = d.get_info<sycl::info::device::local_mem_size>();
        const size_t wgm = d.get_info<sycl::info::device::max_work_group_size>();
        if (xe::amd_wmma(d))
            return lmem >= (size_t) LOCAL_WM && wgm >= (size_t) LANES_32 && builds<KernelWm<6>>(q) ? 3 : 0;
        const auto combos = matrix_combinations(d);
        // Intel's XMX (the fast shapes there), then the 16 x 16 x 16 a device reports (NVIDIA's tensor cores)
        if (lmem >= (size_t) LOCAL_IS<16> && wgm >= (size_t) LANES_IS && xe::has_sub_group(d, 16) &&
            reported(combos, 8, 16, 32) && builds<KernelIs16<6>>(q))
            return 1;
        if (lmem >= (size_t) LOCAL_IS<8> && wgm >= (size_t) LANES_IS && xe::has_sub_group(d, 8) &&
            reported(combos, 8, 8, 32) && builds<KernelIs8<6>>(q))
            return 2;
        if (lmem >= (size_t) LOCAL_JM && wgm >= (size_t) LANES_32 && xe::has_sub_group(d, 32) &&
            reported(combos, 16, 16, 16) && builds<KernelJm<6>>(q))
            return 3;
        return 0;
    });
}

sycl::event yskn_mma_gemv(sycl::queue& q, const YsknDev& w, const int8_t* xq, const float* alpha, int T, int64_t* part,
                          int shape) {
    const bool bits_ok = (w.bits >= 4 && w.bits <= 8) || w.bits == 10;
    if (!w.words || !w.lut8 || !xq || !alpha || !part || T <= 0 || T > kYsknMmaRows || w.rows <= 0 ||
        w.rows % WN != 0 || w.cols <= 0 || w.cols % kGroup != 0 || w.n_workers <= 0 ||
        (w.cols / kGroup) % w.n_workers != 0 || !bits_ok)
        throw core::DeviceError("yskn_mma_gemv: invalid .yskn matrix");
    Fields f{w.words, w.lut8, xq, alpha, part, w.rows, w.cols, T, w.n_workers, {}};
    switch (shape) {
        case 1: switch (w.bits) { YSKN_MMA_K(KernelIs16); }
        case 2: switch (w.bits) { YSKN_MMA_K(KernelIs8); }
        default:
            if (xe::amd_wmma(q.get_device())) {
                switch (w.bits) { YSKN_MMA_K(KernelWm); }
            } else {
                switch (w.bits) { YSKN_MMA_K(KernelJm); }
            }
    }
}

}  // namespace xe

bool yskn_mma_usable(void* stream) { return choice_of(queue_for(stream)).shape != 0; }

bool yskn_mma_take(int T, void* stream) {
    Choice& c = choice_of(queue_for(stream));
    if (c.shape == 0) return false;
    const int e = mma_env();
    if (e >= 0) return e == 1;
    return T >= c.boundary;
}

void yskn_mma_proj(const YsknDev& w, const float* x, int64_t ldx, int T, float* y, int64_t ldy, void* scratch,
                   void* stream) {
    if (T <= 0 || T > kYsknMmaRows) throw core::DeviceError("yskn_mma_proj: invalid row count");
    const YsknScratch s = yskn_scratch_parts(w, scratch);
    auto& q = queue_for(stream);
    yskn_act(w, x, ldx, T, s.xq, s.alpha, stream);
    const auto e = xe::yskn_mma_gemv(q, w, s.xq, s.alpha, T, s.part, choice_of(q).shape);
    if (!stream) core::Runtime::get().wait(e, "yskn_mma_gemv");
    yskn_finish(w, s.part, s.alpha, T, y, ldy, stream);
}

void yskn_gemv_auto(const YsknDev& w, const int8_t* xq, const float* alpha, int T, int64_t* part, void* stream) {
    if (T <= 0 || T > kYsknMmaRows) throw core::DeviceError("yskn_gemv_auto: invalid row count");
    if (yskn_mma_take(T, stream)) {
        auto& q = queue_for(stream);
        const auto e = xe::yskn_mma_gemv(q, w, xq, alpha, T, part, choice_of(q).shape);
        if (!stream) core::Runtime::get().wait(e, "yskn_mma_gemv");
        return;
    }
    if (T <= kYsknMaxRows) {
        yskn_gemv(w, xq, alpha, T, part, stream);
        return;
    }
    throw core::DeviceError("yskn_gemv_auto: T > kYsknMaxRows without matrix form");
}

void yskn_mma_tune(const YsknDev& w, void* scratch, void* stream) {
    auto& q = queue_for(stream);
    Choice& c = choice_of(q);
    if (c.shape == 0 || c.timed) return;
    c.timed = true;
    if (mma_env() >= 0) return;   // forced: no boundary to time
    const YsknScratch s = yskn_scratch_parts(w, scratch);
    const size_t act_bytes = (size_t) kYsknMmaRows * w.cols + (size_t) kYsknMmaRows * (w.cols / kGroup) * 4;
    q.memset(s.xq, 0, act_bytes).wait();   // zero activations: zero sums, real times
    using Clock = std::chrono::steady_clock;
    const auto time = [&](const std::function<void()>& f) {
        f();
        q.wait_and_throw();   // the kernel's build
        const auto t0 = Clock::now();
        for (int i = 0; i < 3; ++i) f();
        q.wait_and_throw();
        return std::chrono::duration<double>(Clock::now() - t0).count() / 3;
    };
    try {
        for (int T : {1, 2, 4, 8, 16}) {
            // the DP4a form: a launch of up to 8 rows (16: two, the sums overwritten - timed, not read)
            const double dp = time([&] {
                if (T <= kYsknMaxRows) yskn_gemv(w, s.xq, s.alpha, T, s.part, stream);
                else {
                    yskn_gemv(w, s.xq, s.alpha, kYsknMaxRows, s.part, stream);
                    yskn_gemv(w, s.xq, s.alpha, T - kYsknMaxRows, s.part, stream);
                }
            });
            const double mm = time([&] { (void) xe::yskn_mma_gemv(q, w, s.xq, s.alpha, T, s.part, c.shape); });
            if (mm > 0 && dp > 0 && mm * 1.05 < dp) {
                c.boundary = T;
                break;
            }
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "xestrata: timing the .yskn decode's forms: %s\n", e.what());
    }
    if (c.boundary <= kYsknMmaRows)
        std::fprintf(stderr, "xestrata plain: the .yskn decode takes the matrix form at %d rows and more (timed; "
                             "XESTRATA_YSKN_MMA=0 keeps DP4a)\n", c.boundary);
    else
        std::fprintf(stderr, "xestrata plain: the .yskn decode stays in DP4a (the matrix form timed no faster; "
                             "XESTRATA_YSKN_MMA=1 forces it)\n");
}

}  // namespace strata::kernels

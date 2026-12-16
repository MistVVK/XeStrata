// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 ruc1j
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/kernels/xe/fused_gr.cpp - the Xe port of Strata's src/kernels/cuda/fused_gr.cu (see the header): the gated residual read
// at the model's fixed geometry in two kernels, for one token or a verify window of up to kFusedGrMaxT.
//
// Work-group shapes and reduction orders are the CUDA kernels'; a warp is a sub-group of 32.  CUDA's __expf and
// rsqrtf become the precise exp and SYCL's rsqrt; explicit fmaf calls stay fused.
#include "strata/kernels/fused_gr.hpp"
#include "xe_shuffle.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_gpu.hpp"
#include "strata/kernels/matrix_report.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/core/runtime.hpp"
#include "strata/core/gpu.hpp"
#include "strata/core/per_device.hpp"
#include "strata/core/tune_cache.hpp"
#include "amd_wmma.hpp"
#include "device_caps.hpp"
#include "device_target.hpp"
#include "nv_mma.hpp"
#include "qsa_prompt_attn_esimd.hpp"
#include "cuda_intrinsics.hpp"
#include "strata/kernels/q8_act.hpp"
#define STRATA_DEVICE_ARCH_TAG_TU xe_fused_gr
#include "strata/kernels/device_arch_tag.hpp"
#include "strata/platform/env.hpp"

#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <mutex>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <type_traits>
#include <utility>

namespace strata::kernels {
namespace {

constexpr int HC = 4;           // streams
constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;
constexpr int WARP = 32;
constexpr int UP_COLS = 32;                      // columns d per `up` group (x 4 streams = 128 rows)
constexpr int UPM_COLS = 16;                     // columns per multi `up` group (x 4 streams = 64 rows)
constexpr int Q8_RPW = 4;                        // down rows per sub-group (8 WGs/chunk at LR=256, 10 at LR=320)
constexpr int Q8_CPS = 4;                        // chunks per stream (640 for N=2560, 512 for N=2048)
constexpr int Q8_NKC = HC * Q8_CPS;              // 16 chunks total

using float4 = sycl::float4;
using uint4 = sycl::uint4;

sycl::queue& queue_for(void* stream) {
    auto& queue = core::Runtime::get().stream(stream);
    return queue;
}

template <int SG>
inline float sg_sum(const sycl::sub_group& sg, float v) {
#pragma unroll
    for (int o = SG / 2; o > 0; o >>= 1) v += strata_shfl_xor(sg, v, o);
    return v;
}
inline float warp_sum(const sycl::sub_group& sg, float v) {
    return sg_sum<32>(sg, v);
}
inline float sigmoidf_(float x) { return 1.0f / (1.0f + sycl::exp(-x)); }

// Upstream's latency-hidden norm and up kernels (aaa323fe: gfx906's, which upstream runs on sm_70 too; V100-SXM2: 50.9
// -> 46.7 us a read at T 1, hc-read0's up 1.08 -> 0.96 ms a window, bitwise), on every GPU: Qwen3.8-Flash-Next's
// decode on the RTX 4070 23.75 -> 24.8 tok/s, on the B70 and the RX 9060 XT the same (2026-11-07), the same tokens.
// STRATA_GR_FAST=0 the former kernels.
bool gr_fast(sycl::queue&) {
    static const bool on = [] {
        const char* v = strata::env_get("GR_FAST");
        return v == nullptr || std::strtol(v, nullptr, 10) != 0;
    }();
    return on;
}

// 8 bf16 packed in a uint4 against 8 floats.
inline float dot8(const uint4 w, const float* x) {
    float acc = 0.0f;
    const uint32_t v[4] = {w.x(), w.y(), w.z(), w.w()};
    for (int j = 0; j < 4; ++j) {
        acc = sycl::fma(sycl::bit_cast<float>(v[j] << 16), x[(size_t) 2 * j], acc);
        acc = sycl::fma(sycl::bit_cast<float>(v[j] & 0xffff0000u), x[2 * j + 1], acc);
    }
    return acc;
}
inline float4 load4(const float* p) { return *reinterpret_cast<const float4*>(p); }
[[maybe_unused]] inline float dot4_q8(uint32_t q, const float4 x) {
    float a = (float) (int8_t) (q & 255u) * x.x();
    a = sycl::fma((float) (int8_t) ((q >> 8) & 255u), x.y(), a);
    a = sycl::fma((float) (int8_t) ((q >> 16) & 255u), x.z(), a);
    return sycl::fma((float) (int8_t) ((q >> 24) & 255u), x.w(), a);
}
[[maybe_unused]] inline float dot16_q8(const uint4 q, const float4 x0, const float4 x1, const float4 x2, const float4 x3) {
    return (dot4_q8(q.x(), x0) + dot4_q8(q.y(), x1)) + (dot4_q8(q.z(), x2) + dot4_q8(q.w(), x3));
}
[[maybe_unused]] inline float half_warp_sum(const sycl::sub_group& sg, float v) {
    for (int o = 8; o > 0; o >>= 1) v += strata_shfl_xor(sg, v, o);
    return v;
}
inline uint4 load_u4(const uint16_t* p, size_t chunk) { return reinterpret_cast<const uint4*>(p)[chunk]; }

// Step 1, shared by the single and multi forms: R' = R (+ the folded previous write), xn = R' * w_norm, per-stream
// sums of squares reduced by sub-group then over the eight partials in order, rs = rsqrt(ss/N + eps).
template<int N, class XnStore, class RsStore>
inline void norm_step(const sycl::nd_item<1>& it, const FusedGrArgs& a, float* xn, const sycl::local_accessor<float, 1>& part,
                      const sycl::local_accessor<float, 1>& s_rs, XnStore, RsStore write_rs) {
    constexpr int D = N * HC;
    const sycl::sub_group sg = it.get_sub_group();
    const int t = (int) it.get_local_id(0), lane = (int) sg.get_local_linear_id(), warp = (int) sg.get_group_linear_id();
    float gw[HC];
    for (int c = 0; c < HC; ++c) gw[c] = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
    float ss[HC] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = t * 4; i < D; i += THREADS * 4) {
        const int c = i / N, d = i - c * N;
        float4 r = load4(a.R + i);
        if (a.apply) {
            const float4 b = load4(a.bo_prev + d);
            r.x() = sycl::fma(b.x(), gw[c], r.x()); r.y() = sycl::fma(b.y(), gw[c], r.y());
            r.z() = sycl::fma(b.z(), gw[c], r.z()); r.w() = sycl::fma(b.w(), gw[c], r.w());
        }
        const float4 g = load4(a.w_norm + i);
        const float sq = r.x() * r.x() + r.y() * r.y() + r.z() * r.z() + r.w() * r.w();
        for (int cc = 0; cc < HC; ++cc) if (cc == c) ss[cc] += sq;
        xn[i] = r.x() * g.x(); xn[i + 1] = r.y() * g.y(); xn[i + 2] = r.z() * g.z(); xn[i + 3] = r.w() * g.w();
    }
    for (int c = 0; c < HC; ++c) {
        const float v = warp_sum(sg, ss[c]);
        if (lane == 0) part[warp * HC + c] = v;
    }
    sycl::group_barrier(it.get_group());
    if (t < HC) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += part[w * HC + t];
        s_rs[t] = sycl::rsqrt(s / (float) N + a.eps);
        write_rs(t, (float) s_rs[t]);
    }
    sycl::group_barrier(it.get_group());
    for (int i = t; i < D; i += THREADS) xn[i] *= s_rs[i / N];
}

struct GrMulti {
    FusedGrArgs a[kFusedGrMaxT];
    float* xn;
    int T;
};

// m.a[k] for a run-time k.  Outside Intel, one work-item copies m.a[0..7] into local memory at constant indices and
// the group reads them there: indexed at run time, the by-value kernel argument was copied whole (912 bytes) into
// every work-item's local memory before the kernel's first instruction (RTX 4070: these kernels 145 us -> 53 us),
// and a choice among the eight values in registers was folded back into an indexed address of that copy.  Intel
// indexes the argument directly (a choice in registers slowed the B70's decode by 4%); the table is allocated for
// every target, as the host code that sizes it is the same.
class TokArgs {
public:
    explicit TokArgs(sycl::handler& h) : tab_(sycl::range<1>(kFusedGrMaxT), h) {}
    // every work-item of the group, before the first read
    template <int D, int NT = kFusedGrMaxT>
    void stage(const GrMulti& m, const sycl::nd_item<D>& it) const {
#if STRATA_DEVICE_NOT_INTEL
        if (it.get_local_linear_id() == 0) copy(m, std::make_integer_sequence<int, NT>{});
        sycl::group_barrier(it.get_group());
#else
        (void) m; (void) it;
#endif
    }
    // stage() without its barrier, for a kernel that takes a barrier of its own before its first read of the table
    template <int D, int NT = kFusedGrMaxT>
    void fill(const GrMulti& m, const sycl::nd_item<D>& it) const {
#if STRATA_DEVICE_NOT_INTEL
        if (it.get_local_linear_id() == 0) copy(m, std::make_integer_sequence<int, NT>{});
#else
        (void) m; (void) it;
#endif
    }
    const FusedGrArgs& operator()(const GrMulti& m, int k) const {
#if STRATA_DEVICE_NOT_INTEL
        (void) m;
        return tab_[k];
#else
        return m.a[k];
#endif
    }

private:
    template <int... I>
    void copy(const GrMulti& m, std::integer_sequence<int, I...>) const { (copy_one(m.a[I], tab_[I]), ...); }
    // field by field: a whole-struct copy went a byte at a time
    static void copy_one(const FusedGrArgs& s, FusedGrArgs& d) {
        d.R = s.R; d.R_out = s.R_out; d.apply = s.apply; d.bo_prev = s.bo_prev; d.inj_prev = s.inj_prev;
        d.w_norm = s.w_norm; d.w_down = s.w_down; d.w_up = s.w_up; d.w_inject = s.w_inject; d.eps = s.eps;
        d.lo = s.lo; d.rs = s.rs; d.inject_out = s.inject_out; d.mixed = s.mixed;
        d.q8_down = s.q8_down; d.q8_up = s.q8_up; d.q8_mixed = s.q8_mixed; d.hc_fmt = s.hc_fmt;
    }
    sycl::local_accessor<FusedGrArgs, 1> tab_;
};

struct GrUpTokPtrs {
    const float* R;
    float* R_out;
    const float* bo_prev;
    const float* inj_prev;
    float* mixed;
    void* q8_mixed;
};

template <int T>
struct GrUpArgs {
    const float* w_norm = nullptr;
    const uint8_t* q8_up = nullptr;
    bool apply = false;
    bool has_inject = false;
    bool has_q8_mixed = false;
    float eps = 1e-6f;
    const float* R[T] = {};
    float* R_out[T] = {};
    const float* bo_prev[T] = {};
    const float* inj_prev[T] = {};
    float* rs[T] = {};
    float* inject_out[T] = {};
    float* mixed[T] = {};
    void* q8_mixed[T] = {};
};

template <int T>
GrUpArgs<T> pack_gr_up_args(const GrMulti& m) {
    GrUpArgs<T> a;
    a.w_norm = m.a[0].w_norm;
    a.q8_up = m.a[0].q8_up;
    a.apply = m.a[0].apply;
    a.has_inject = m.a[0].w_inject != nullptr;
    a.has_q8_mixed = m.a[0].q8_mixed != nullptr;
    a.eps = m.a[0].eps;
    for (int k = 0; k < T; ++k) {
        a.R[k] = m.a[k].R;
        a.R_out[k] = m.a[k].R_out;
        a.bo_prev[k] = m.a[k].bo_prev;
        a.inj_prev[k] = m.a[k].inj_prev;
        a.rs[k] = m.a[k].rs;
        a.inject_out[k] = m.a[k].inject_out;
        a.mixed[k] = m.a[k].mixed;
        a.q8_mixed[k] = m.a[k].q8_mixed;
    }
    return a;
}

template <HcQuantFmt FMT>
constexpr size_t hc_row_bytes_ct(int ne0) {
    if constexpr (FMT == HcQuantFmt::Q6_0) return (size_t) (ne0 / 32) * 26u;
    if constexpr (FMT == HcQuantFmt::Q5_0) return (size_t) (ne0 / 32) * 22u;
    if constexpr (FMT == HcQuantFmt::Q4_0) return (size_t) (ne0 / 32) * 18u;
    return (size_t) (ne0 / 32) * 34u;
}

// Unpack 4 quantized weights (lo16 = 4 nibbles in element order, hi = 0 / 4-bit / 8-bit high bits) to 4 signed int8s.
template <HcQuantFmt FMT>
inline uint32_t unpack_hc_4(uint32_t lo16, uint32_t hi) {
    const uint32_t u_lo = (lo16 & 0x000Fu) | ((lo16 & 0x00F0u) << 4u) | ((lo16 & 0x0F00u) << 8u) |
                          ((lo16 & 0xF000u) << 12u);
    if constexpr (FMT == HcQuantFmt::Q4_0) {
        const uint32_t neg = (~u_lo) & 0x08080808u;
        return (u_lo & 0x07070707u) | (neg * 31u);
    } else if constexpr (FMT == HcQuantFmt::Q5_0) {
        const uint32_t u = u_lo | ((hi * 0x02040810u) & 0x10101010u);
        const uint32_t neg = (~u) & 0x10101010u;
        return (u & 0x0F0F0F0Fu) | (neg * 15u);
    } else {   // Q6_0
        const uint32_t u_hi = ((hi & 0x03u) << 4u) | ((hi & 0x0Cu) << 10u) | ((hi & 0x30u) << 16u) |
                              ((hi & 0xC0u) << 22u);
        const uint32_t u = u_lo | u_hi;
        const uint32_t neg = (~u) & 0x20202020u;
        return (u & 0x1F1F1F1Fu) | (neg * 7u);
    }
}

template <HcQuantFmt FMT, int NE0>
inline void load_hc_q16(const uint8_t* qrow, int v0, uint4& q_out, float& s_out) {
    constexpr size_t kRowB = hc_row_bytes_ct<FMT>(NE0);
    if constexpr (FMT == HcQuantFmt::Q8_0) {
        const uint16_t* drow = reinterpret_cast<const uint16_t*>(qrow + NE0);
        if constexpr (kRowB % 16 == 0) {
            q_out = *reinterpret_cast<const uint4*>(qrow + v0);
        } else {
            const uint32_t* qp = reinterpret_cast<const uint32_t*>(qrow + v0);
            q_out = uint4(qp[0], qp[1], qp[2], qp[3]);
        }
        s_out = (float) sycl::bit_cast<sycl::half>(drow[v0 >> 5]);
    } else {
        uint32_t lo0, lo1;
        if constexpr (kRowB % 8 == 0) {
            const sycl::uint2 ql = *reinterpret_cast<const sycl::uint2*>(qrow + (v0 >> 1));
            lo0 = ql.x();
            lo1 = ql.y();
        } else {
            const uint32_t* qp = reinterpret_cast<const uint32_t*>(qrow + (v0 >> 1));
            lo0 = qp[0];
            lo1 = qp[1];
        }
        if constexpr (FMT == HcQuantFmt::Q4_0) {
            const uint16_t* drow = reinterpret_cast<const uint16_t*>(qrow + (NE0 >> 1));
            q_out = uint4(unpack_hc_4<FMT>(lo0 & 0xFFFFu, 0u), unpack_hc_4<FMT>(lo0 >> 16u, 0u),
                          unpack_hc_4<FMT>(lo1 & 0xFFFFu, 0u), unpack_hc_4<FMT>(lo1 >> 16u, 0u));
            s_out = (float) sycl::bit_cast<sycl::half>(drow[v0 >> 5]);
        } else if constexpr (FMT == HcQuantFmt::Q5_0) {
            const uint32_t qh = *reinterpret_cast<const uint16_t*>(qrow + (NE0 >> 1) + (v0 >> 3));
            const uint16_t* drow = reinterpret_cast<const uint16_t*>(qrow + (NE0 >> 1) + (NE0 >> 3));
            q_out = uint4(unpack_hc_4<FMT>(lo0 & 0xFFFFu, qh & 0xFu),
                          unpack_hc_4<FMT>(lo0 >> 16u, (qh >> 4u) & 0xFu),
                          unpack_hc_4<FMT>(lo1 & 0xFFFFu, (qh >> 8u) & 0xFu),
                          unpack_hc_4<FMT>(lo1 >> 16u, (qh >> 12u) & 0xFu));
            s_out = (float) sycl::bit_cast<sycl::half>(drow[v0 >> 5]);
        } else {   // Q6_0
            const uint32_t qh = *reinterpret_cast<const uint32_t*>(qrow + (NE0 >> 1) + (v0 >> 2));
            const uint16_t* drow = reinterpret_cast<const uint16_t*>(qrow + (NE0 >> 1) + (NE0 >> 2));
            q_out = uint4(unpack_hc_4<FMT>(lo0 & 0xFFFFu, qh & 0xFFu),
                          unpack_hc_4<FMT>(lo0 >> 16u, (qh >> 8u) & 0xFFu),
                          unpack_hc_4<FMT>(lo1 & 0xFFFFu, (qh >> 16u) & 0xFFu),
                          unpack_hc_4<FMT>(lo1 >> 16u, (qh >> 24u) & 0xFFu));
            s_out = (float) sycl::bit_cast<sycl::half>(drow[v0 >> 5]);
        }
    }
}

template <HcQuantFmt FMT, int NE0>
inline void load_hc_q8(const uint8_t* qrow, int v0, sycl::uint2& q_out, float& s_out) {
    if constexpr (FMT == HcQuantFmt::Q8_0) {
        const uint16_t* drow = reinterpret_cast<const uint16_t*>(qrow + NE0);
        q_out = *reinterpret_cast<const sycl::uint2*>(qrow + v0);
        s_out = (float) sycl::bit_cast<sycl::half>(drow[v0 >> 5]);
    } else {
        const uint32_t lo = *reinterpret_cast<const uint32_t*>(qrow + (v0 >> 1));
        if constexpr (FMT == HcQuantFmt::Q4_0) {
            const uint16_t* drow = reinterpret_cast<const uint16_t*>(qrow + (NE0 >> 1));
            q_out = sycl::uint2(unpack_hc_4<FMT>(lo & 0xFFFFu, 0u), unpack_hc_4<FMT>(lo >> 16u, 0u));
            s_out = (float) sycl::bit_cast<sycl::half>(drow[v0 >> 5]);
        } else if constexpr (FMT == HcQuantFmt::Q5_0) {
            const uint32_t qh = qrow[(NE0 >> 1) + (v0 >> 3)];
            const uint16_t* drow = reinterpret_cast<const uint16_t*>(qrow + (NE0 >> 1) + (NE0 >> 3));
            q_out = sycl::uint2(unpack_hc_4<FMT>(lo & 0xFFFFu, qh & 0xFu),
                                unpack_hc_4<FMT>(lo >> 16u, (qh >> 4u) & 0xFu));
            s_out = (float) sycl::bit_cast<sycl::half>(drow[v0 >> 5]);
        } else {   // Q6_0
            const uint32_t qh = *reinterpret_cast<const uint16_t*>(qrow + (NE0 >> 1) + (v0 >> 2));
            const uint16_t* drow = reinterpret_cast<const uint16_t*>(qrow + (NE0 >> 1) + (NE0 >> 2));
            q_out = sycl::uint2(unpack_hc_4<FMT>(lo & 0xFFFFu, qh & 0xFFu),
                                unpack_hc_4<FMT>(lo >> 16u, (qh >> 8u) & 0xFFu));
            s_out = (float) sycl::bit_cast<sycl::half>(drow[v0 >> 5]);
        }
    }
}

template <HcQuantFmt FMT, int NE0>
inline void load_hc_q4(const uint8_t* qrow, int v0, uint32_t& q_out, float& s_out) {
    if constexpr (FMT == HcQuantFmt::Q8_0) {
        const uint16_t* drow = reinterpret_cast<const uint16_t*>(qrow + NE0);
        q_out = *reinterpret_cast<const uint32_t*>(qrow + v0);
        s_out = (float) sycl::bit_cast<sycl::half>(drow[v0 >> 5]);
    } else {
        const uint32_t lo16 = *reinterpret_cast<const uint16_t*>(qrow + (v0 >> 1));
        if constexpr (FMT == HcQuantFmt::Q4_0) {
            const uint16_t* drow = reinterpret_cast<const uint16_t*>(qrow + (NE0 >> 1));
            q_out = unpack_hc_4<FMT>(lo16, 0u);
            s_out = (float) sycl::bit_cast<sycl::half>(drow[v0 >> 5]);
        } else if constexpr (FMT == HcQuantFmt::Q5_0) {
            const uint32_t qh = ((uint32_t) qrow[(NE0 >> 1) + (v0 >> 3)] >> ((uint32_t) v0 & 4u)) & 0xFu;
            const uint16_t* drow = reinterpret_cast<const uint16_t*>(qrow + (NE0 >> 1) + (NE0 >> 3));
            q_out = unpack_hc_4<FMT>(lo16, qh);
            s_out = (float) sycl::bit_cast<sycl::half>(drow[v0 >> 5]);
        } else {   // Q6_0
            const uint32_t qh = qrow[(NE0 >> 1) + (v0 >> 2)];
            const uint16_t* drow = reinterpret_cast<const uint16_t*>(qrow + (NE0 >> 1) + (NE0 >> 2));
            q_out = unpack_hc_4<FMT>(lo16, qh);
            s_out = (float) sycl::bit_cast<sycl::half>(drow[v0 >> 5]);
        }
    }
}

template <int N, int LR, int T, int COLS, bool DP4A, int SG, HcQuantFmt FMT = HcQuantFmt::Q8_0>
struct GrUpQ8Kernel {
    static_assert(COLS == 16 || COLS == 32, "a work-group's columns");
    static_assert(SG == 16 || SG == 32, "gr_up_q8 sub-group width");
    static_assert((LR == 256 || LR == 320) && (HC * COLS) % 32 == 0, "gr_up_q8 16-lane geometry");
    static constexpr int kSgs = THREADS / SG;
    static constexpr int PR = LR + HC;
    static constexpr size_t Q8_ROW_U = hc_row_bytes_ct<FMT>(LR);
    static constexpr bool kHasTail64 = (LR == 320);
    static constexpr bool kAligned16 = (Q8_ROW_U % 16 == 0);

    GrUpArgs<T> args;
    const float* part;
    const float* ssg;
    sycl::local_accessor<float4, 1> lo;
    sycl::local_accessor<uint32_t, 1> lo_q;
    sycl::local_accessor<float, 1> lo_d;
    sycl::local_accessor<float, 1> rs_s;
    sycl::local_accessor<float, 1> g;
    sycl::local_accessor<float, 1> mx;
    sycl::local_accessor<GrUpTokPtrs, 1> s_tok;

    [[sycl::reqd_work_group_size(THREADS), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(SG))]]
    void operator()(sycl::nd_item<1> it) const {
            if constexpr (SG != 32 && STRATA_DEVICE_NOT_INTEL) {
                (void) it;
                return;
            } else {
            const sycl::sub_group sg = it.get_sub_group();
            const int t = (int) it.get_local_id(0), lane = (int) sg.get_local_linear_id(), warp = (int) sg.get_group_linear_id();
            const int grp = (int) it.get_group(0);
            const int d0 = grp * COLS;
            float rs_l[HC] = {};
            if constexpr (T == 1) {
                // Compute all HC rms scales directly in registers from L1-resident ssg[HC*Q8_CPS] (64 B):
                // eliminates Barrier 1 across all 81 HC calls/token.
#pragma unroll
                for (int c = 0; c < HC; ++c) {
                    float ss = 0.0f;
#pragma unroll
                    for (int j = 0; j < Q8_CPS; ++j) ss += ssg[c * Q8_CPS + j];
                    rs_l[c] = sycl::rsqrt(ss / (float) N + args.eps);
                }
                if (grp == 0 && t < HC) args.rs[0][t] = rs_l[t];
            } else {
                if (t == 0) {
#pragma unroll
                    for (int k = 0; k < T; ++k) {
                        s_tok[k] = {args.R[k], args.R_out[k], args.bo_prev[k], args.inj_prev[k], args.mixed[k],
                                    args.q8_mixed[k]};
                    }
                }
                if (t < HC) {
                    const int c = t;
#pragma unroll
                    for (int k = 0; k < T; ++k) {
                        float ss = 0.0f;
#pragma unroll
                        for (int j = 0; j < Q8_CPS; ++j) ss += ssg[k * Q8_NKC + c * Q8_CPS + j];
                        const float r = sycl::rsqrt(ss / (float) N + args.eps);
                        rs_s[k * HC + c] = r;
                        if (grp == 0) args.rs[k][c] = r;
                    }
                }
                sycl::group_barrier(it.get_group());
            }
            const bool injects = args.has_inject;
            if constexpr (DP4A) {
                constexpr int NB = LR / 32;
                for (int b = warp; b < T * NB; b += kSgs) {
                    const int k = b / NB;
                    const int blk = b - k * NB;
                    if constexpr (SG == 32) {
                        const int r = blk * 32 + lane;
                        float sum = 0.0f;
#pragma unroll
                        for (int c = 0; c < HC; ++c) {
                            float pp = 0.0f;
#pragma unroll
                            for (int j = 0; j < Q8_CPS; ++j)
                                pp += part[(size_t) (k * Q8_NKC + c * Q8_CPS + j) * PR + r];
                            const float rsc = (T == 1) ? rs_l[c] : rs_s[k * HC + c];
                            sum = sycl::fma(rsc, pp, sum);
                        }
                        const float x_raw = sum / (float) HC;
                        const float x = x_raw / (1.0f + sycl::exp(-x_raw));
                        float am = sycl::fabs(x);
                        for (int o = 16; o > 0; o >>= 1) am = sycl::fmax(am, strata_shfl_xor(sg, am, o));
                        const float d = am / 127.0f;
                        const float id = d > 0.0f ? 1.0f / d : 0.0f;
                        int qv = d > 0.0f ? (int) sycl::rint(x * id) : 0;
                        qv = qv < -127 ? -127 : (qv > 127 ? 127 : qv);
                        const uint32_t b0 = (uint32_t) (uint8_t) (int8_t) qv;
                        const uint32_t b1 = (uint32_t) (uint8_t) (int8_t) sycl::shift_group_left(sg, qv, 1);
                        const uint32_t b2 = (uint32_t) (uint8_t) (int8_t) sycl::shift_group_left(sg, qv, 2);
                        const uint32_t b3 = (uint32_t) (uint8_t) (int8_t) sycl::shift_group_left(sg, qv, 3);
                        if ((lane & 3) == 0)
                            lo_q[(size_t) b * 8 + (size_t) (lane >> 2)] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                        if (lane == 0) lo_d[b] = d;
                    } else {
                        const int r0 = blk * 32 + lane * 2;
                        const int r1 = r0 + 1;
                        float sum0 = 0.0f, sum1 = 0.0f;
#pragma unroll
                        for (int c = 0; c < HC; ++c) {
                            float pp0 = 0.0f, pp1 = 0.0f;
#pragma unroll
                            for (int j = 0; j < Q8_CPS; ++j) {
                                const size_t row_off = (size_t) (k * Q8_NKC + c * Q8_CPS + j) * PR;
                                pp0 += part[row_off + r0];
                                pp1 += part[row_off + r1];
                            }
                            const float rsc = (T == 1) ? rs_l[c] : rs_s[k * HC + c];
                            sum0 = sycl::fma(rsc, pp0, sum0);
                            sum1 = sycl::fma(rsc, pp1, sum1);
                        }
                        const float xr0 = sum0 / (float) HC;
                        const float xr1 = sum1 / (float) HC;
                        const float x0 = xr0 / (1.0f + sycl::exp(-xr0));
                        const float x1 = xr1 / (1.0f + sycl::exp(-xr1));
                        float am = sycl::fmax(sycl::fabs(x0), sycl::fabs(x1));
                        for (int o = 8; o > 0; o >>= 1) am = sycl::fmax(am, strata_shfl_xor(sg, am, o));
                        const float d = am / 127.0f;
                        const float id = d > 0.0f ? 1.0f / d : 0.0f;
                        int qv0 = d > 0.0f ? (int) sycl::rint(x0 * id) : 0;
                        int qv1 = d > 0.0f ? (int) sycl::rint(x1 * id) : 0;
                        qv0 = qv0 < -127 ? -127 : (qv0 > 127 ? 127 : qv0);
                        qv1 = qv1 < -127 ? -127 : (qv1 > 127 ? 127 : qv1);
                        const uint32_t pair =
                            (uint32_t) (uint8_t) (int8_t) qv0 | ((uint32_t) (uint8_t) (int8_t) qv1 << 8);
                        const uint32_t hi_pair = sycl::shift_group_left(sg, pair, 1);
                        if ((lane & 1) == 0) lo_q[(size_t) b * 8 + (size_t) (lane >> 1)] = pair | (hi_pair << 16);
                        if (lane == 0) lo_d[b] = d;
                    }
                }
                if (grp == 0 && injects && t < HC) {
                    const int r_inj = LR + t;
#pragma unroll
                    for (int k = 0; k < T; ++k) {
                        float isum = 0.0f;
#pragma unroll
                        for (int c = 0; c < HC; ++c) {
                            float pp = 0.0f;
#pragma unroll
                            for (int j = 0; j < Q8_CPS; ++j)
                                pp += part[(size_t) (k * Q8_NKC + c * Q8_CPS + j) * PR + r_inj];
                            const float rsc = (T == 1) ? rs_l[c] : rs_s[k * HC + c];
                            isum = sycl::fma(rsc, pp, isum);
                        }
                        args.inject_out[k][t] = isum;
                    }
                }
                sycl::group_barrier(it.get_group());
            } else {
                if constexpr (T == 1 && LR == THREADS) {
                    float sum = 0.0f;
#pragma unroll
                    for (int c = 0; c < HC; ++c) {
                        float pp = 0.0f;
#pragma unroll
                        for (int j = 0; j < Q8_CPS; ++j) pp += part[(size_t) (c * Q8_CPS + j) * PR + t];
                        sum = sycl::fma(rs_l[c], pp, sum);
                    }
                    const float x = sum / (float) HC;
                    reinterpret_cast<float*>(&lo[0])[t] = x / (1.0f + sycl::exp(-x));
                    if (grp == 0 && injects && t < HC) {
                        const int r_inj = LR + t;
                        float isum = 0.0f;
#pragma unroll
                        for (int c = 0; c < HC; ++c) {
                            float pp = 0.0f;
#pragma unroll
                            for (int j = 0; j < Q8_CPS; ++j) pp += part[(size_t) (c * Q8_CPS + j) * PR + r_inj];
                            isum = sycl::fma(rs_l[c], pp, isum);
                        }
                        args.inject_out[0][t] = isum;
                    }
                } else {
                    for (int r = t; r < PR; r += THREADS) {
                        if (r >= LR && (grp != 0 || !injects)) continue;
#pragma unroll
                        for (int k = 0; k < T; ++k) {
                            float sum = 0.0f;
#pragma unroll
                            for (int c = 0; c < HC; ++c) {
                                float pp = 0.0f;
#pragma unroll
                                for (int j = 0; j < Q8_CPS; ++j)
                                    pp += part[(size_t) (k * Q8_NKC + c * Q8_CPS + j) * PR + r];
                                const float rsc = (T == 1) ? rs_l[c] : rs_s[k * HC + c];
                                sum = sycl::fma(rsc, pp, sum);
                            }
                            if (r < LR) {
                                const float x = sum / (float) HC;
                                reinterpret_cast<float*>(&lo[0])[k * LR + r] = x / (1.0f + sycl::exp(-x));
                            } else {
                                args.inject_out[k][r - LR] = sum;
                            }
                        }
                    }
                }
                sycl::group_barrier(it.get_group());
            }
            // 16 lanes per row (16 half-warps per WG), 2-row prefetch for DRAM latency hiding:
            // each lane holds 16 contiguous int8s (half a Q8_0 block, 1 shared fp16 scale) plus 4 tail
            // int8s when LR == 320. All loads are unit-stride coalesced across the 16 lanes, and every
            // token's R/w_norm/bo_prev epilogue runs coalesced below with compile-time m.a[k] indexing
            // (eliminating per-thread private copies and register spills for T >= 2).
            const int j = t & 15;
            const int grp16 = t >> 4;
            for (int base = 0; base < HC * COLS; base += 32) {
                uint4 q0[2];
                float s0[2];
                uint32_t q1[2];
                float s1[2];
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int r = base + grp16 + 16 * p;
                    const int c = r / COLS, dd = r - c * COLS, i = c * N + d0 + dd;
                    const uint8_t* qrow = args.q8_up + (size_t) i * Q8_ROW_U;
                    load_hc_q16<FMT, LR>(qrow, j * 16, q0[p], s0[p]);
                    if constexpr (kHasTail64) {
                        load_hc_q4<FMT, LR>(qrow, 256 + j * 4, q1[p], s1[p]);
                    } else {
                        q1[p] = 0u;
                        s1[p] = 0.0f;
                    }
                }
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int r = base + grp16 + 16 * p;
                    const int c = r / COLS, dd = r - c * COLS;
                    float mine = 0.0f;
#pragma unroll
                    for (int k = 0; k < T; ++k) {
                        float acc;
                        if constexpr (DP4A) {
                            const int qb = k * (LR / 4) + j * 4;
                            int dot = xe::dp4a((int) q0[p].x(), (int) lo_q[qb + 0], 0);
                            dot = xe::dp4a((int) q0[p].y(), (int) lo_q[qb + 1], dot);
                            dot = xe::dp4a((int) q0[p].z(), (int) lo_q[qb + 2], dot);
                            dot = xe::dp4a((int) q0[p].w(), (int) lo_q[qb + 3], dot);
                            acc = (float) dot * (s0[p] * lo_d[k * (LR / 32) + (j >> 1)]);
                            if constexpr (kHasTail64) {
                                const int dt = xe::dp4a((int) q1[p], (int) lo_q[k * (LR / 4) + 64 + j], 0);
                                acc = sycl::fma((float) dt, s1[p] * lo_d[k * (LR / 32) + 8 + (j >> 3)], acc);
                            }
                        } else {
                            const int lb = k * (LR / 4) + j * 4;
                            acc = s0[p] * dot16_q8(q0[p], lo[lb + 0], lo[lb + 1], lo[lb + 2], lo[lb + 3]);
                            if constexpr (kHasTail64) {
                                acc = sycl::fma(s1[p], dot4_q8(q1[p], lo[k * (LR / 4) + 64 + j]), acc);
                            }
                        }
                        acc = half_warp_sum(sg, acc);
                        if (j == k) mine = acc;
                    }
                    if (j < T) g[(j * HC + c) * COLS + dd] = mine;
                }
            }
            sycl::group_barrier(it.get_group());
            // Coalesced parallel epilogue across all T tokens: per-token pointers were staged into SLM with
            // compile-time constant indices above, keeping CUDA .local spills and Intel private copies at zero.
            if constexpr (T == 1) {
                if (t < COLS) {
                    const float bo = args.apply ? args.bo_prev[0][d0 + t] : 0.0f;
                    float sum = 0.0f;
#pragma unroll
                    for (int c = 0; c < HC; ++c) {
                        const int idx = c * N + d0 + t;
                        float rv = args.R[0][idx];
                        if (args.apply) {
                            rv = sycl::fma(bo, 2.0f * sigmoidf_(args.inj_prev[0][c] / (float) HC), rv);
                            args.R_out[0][idx] = rv;
                        }
                        sum = sycl::fma(rv * args.w_norm[idx] * rs_l[c], sigmoidf_(g[c * COLS + t]), sum);
                    }
                    const float mv = sum / (float) HC;
                    args.mixed[0][d0 + t] = mv;
                    if constexpr (COLS == 32) {
                        if (args.has_q8_mixed) mx[t] = mv;
                    }
                }
            } else {
                if (t < T * COLS) {
                    const int k = t / COLS;
                    const int col = t - k * COLS;
                    const GrUpTokPtrs tk = s_tok[k];
                    const bool apply = args.apply;
                    const float bo = apply ? tk.bo_prev[d0 + col] : 0.0f;
                    float sum = 0.0f;
#pragma unroll
                    for (int c = 0; c < HC; ++c) {
                        const int idx = c * N + d0 + col;
                        float rv = tk.R[idx];
                        if (apply) {
                            rv = sycl::fma(bo, 2.0f * sigmoidf_(tk.inj_prev[c] / (float) HC), rv);
                            tk.R_out[idx] = rv;
                        }
                        const float x = rv * args.w_norm[idx] * rs_s[k * HC + c];
                        sum += x * sigmoidf_(g[(k * HC + c) * COLS + col]);
                    }
                    const float mv = sum / (float) HC;
                    tk.mixed[d0 + col] = mv;
                    if constexpr (COLS == 32) {
                        if (args.has_q8_mixed) mx[k * COLS + col] = mv;
                    }
                }
            }
            if constexpr (COLS == 32) {
                // upstream 0a379a1f's 32-column up: the work-group owns its columns' q8_1 group, so mixed's q8_1
                // block is written here, a sub-group a token: quantize_q8_1's (Decode) arithmetic on the same values.
                if (args.has_q8_mixed) {
                    sycl::group_barrier(it.get_group());
                    if (warp < T) {
                        void* dst_q8 = T == 1 ? args.q8_mixed[0] : s_tok[warp].q8_mixed;
                        auto* blk = static_cast<uint8_t*>(dst_q8) + (size_t) (d0 / 32) * 36;
                        if constexpr (SG == 32) {
                            q8act::q8_1_block(sg, mx[warp * COLS + lane], blk, lane);
                        } else {
                            q8act::q8_1_block16(sg, mx[warp * COLS + lane], mx[warp * COLS + lane + 16], blk, lane);
                        }
                    }
                }
            }
            }
    }
};

template <int N, int LR, int T, int COLS, bool DP4A = false, int SG = WARP, HcQuantFmt FMT = HcQuantFmt::Q8_0>
sycl::event gr_up_q8(sycl::queue& q, const GrMulti& m, const float* part, const float* ssg) {
    const GrUpArgs<T> args = pack_gr_up_args<T>(m);
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float4, 1> lo(sycl::range<1>(DP4A ? 1 : (size_t) T * LR / 4), h);
        sycl::local_accessor<uint32_t, 1> lo_q(sycl::range<1>(DP4A ? (size_t) T * LR / 4 : 1), h);
        sycl::local_accessor<float, 1> lo_d(sycl::range<1>(DP4A ? (size_t) T * (LR / 32) : 1), h);
        sycl::local_accessor<float, 1> rs_s(sycl::range<1>((size_t) T * HC), h);
        sycl::local_accessor<float, 1> g(sycl::range<1>((size_t) T * HC * COLS), h);
        sycl::local_accessor<float, 1> mx(sycl::range<1>((size_t) T * COLS), h);
        sycl::local_accessor<GrUpTokPtrs, 1> s_tok(sycl::range<1>(T > 1 ? (size_t) T : 1), h);
        h.parallel_for(sycl::nd_range<1>((size_t) (N / COLS) * THREADS, THREADS),
                       GrUpQ8Kernel<N, LR, T, COLS, DP4A, SG, FMT>{args, part, ssg, lo, lo_q, lo_d, rs_s, g, mx,
                                                                   s_tok});
    });
}

// Compare on live dispatches: replaying the up kernel would be invalid when R_out aliases R.
// Ignore one warm-up per arm and require a margin over the legacy route. Do not wait or profile inside graph capture.
template <int N, int LR, int T, int COLS>
sycl::event gr_up_q8_select(sycl::queue& q, const GrMulti& m, const float* part, const float* ssg) {
    const auto device = q.get_device();
    const int sg_w = xe::native_sg_16_or_32(device);
    const HcQuantFmt fmt = m.a[0].hc_fmt;
    // Keep FP32 activations in gr_up_q8 for sub-Q8 formats: SiLU(lo) is heavily positive-skewed, so symmetric int8
    // quantization loses half its dynamic range and pushes combined down+up error past gr_parity's 5e-3 tolerance.
    constexpr bool kSubQ8UpDp4a = false;
    if (fmt == HcQuantFmt::Q6_0) {
        return sg_w == 16 ? gr_up_q8<N, LR, T, COLS, kSubQ8UpDp4a, 16, HcQuantFmt::Q6_0>(q, m, part, ssg)
                          : gr_up_q8<N, LR, T, COLS, kSubQ8UpDp4a, 32, HcQuantFmt::Q6_0>(q, m, part, ssg);
    }
    if (fmt == HcQuantFmt::Q5_0) {
        return sg_w == 16 ? gr_up_q8<N, LR, T, COLS, kSubQ8UpDp4a, 16, HcQuantFmt::Q5_0>(q, m, part, ssg)
                          : gr_up_q8<N, LR, T, COLS, kSubQ8UpDp4a, 32, HcQuantFmt::Q5_0>(q, m, part, ssg);
    }
    const auto legacy = [&] {
        return sg_w == 16 ? gr_up_q8<N, LR, T, COLS, false, 16>(q, m, part, ssg)
                          : gr_up_q8<N, LR, T, COLS, false, 32>(q, m, part, ssg);
    };
    const auto fast = [&] {
        return sg_w == 16 ? gr_up_q8<N, LR, T, COLS, true, 16>(q, m, part, ssg)
                          : gr_up_q8<N, LR, T, COLS, true, 32>(q, m, part, ssg);
    };
    static const int mode = strata::env_auto("GR_UP_DP4A");
    if (mode == 0) return legacy();
    static core::PerDevice<bool> supported;
    if (!supported.get(device, [&] {
            constexpr size_t slm = kFusedGrMaxT * (sizeof(GrUpTokPtrs) + size_t{LR} +
                                  sizeof(float) * (LR / 32 + HC + (HC + 1) * COLS)) + sizeof(float4);
            return xe::has_sub_group(device, (size_t) sg_w) &&
                   device.get_info<sycl::info::device::max_work_group_size>() >= THREADS &&
                   device.get_info<sycl::info::device::local_mem_size>() >= slm;
        })) return legacy();
    if (mode == 1) return fast();

    struct Sample { sycl::event begin, end; };
    struct Tuning {
        int choice = -1, issued = 0;
        bool loaded = false;
        std::array<Sample, 8> samples;
    };
    const bool capture = gpu::is_capturing(&q);
    const bool injects = m.a[0].w_inject != nullptr;
    const bool applies = m.a[0].apply;
    struct DeviceTuning { mutable std::array<Tuning, 4> states; };
    static core::PerDevice<DeviceTuning> per_device;
    static std::mutex mu;
    std::lock_guard guard(mu);
    auto& state = per_device.get(device, [] { return DeviceTuning{}; }).states[2 * injects + applies];
    constexpr auto domain = "gr.up_q8_16l_dp4a_v3";
    const auto key = [&] { return core::tune_fields({N, LR, T, COLS, injects, applies, sg_w}); };
    if (!state.loaded) {
        state.loaded = true;
        const auto v = core::TuneCache(q).get(domain, key());
        if (v && (*v == "0" || *v == "1")) state.choice = *v == "1";
    }
    if (state.choice >= 0) return state.choice == 1 ? fast() : legacy();
    if (capture) return fast();

    const int i = state.issued;
    if (i < (int) state.samples.size()) {
        namespace sx = sycl::ext::oneapi::experimental;
        try { state.samples[i].begin = sx::submit_profiling_tag(q); }
        catch (const sycl::exception&) { state.choice = 0; state.samples = {}; return legacy(); }
        auto event = (i & 1) ? fast() : legacy();
        try { state.samples[i].end = sx::submit_profiling_tag(q); ++state.issued; }
        catch (const sycl::exception&) { state.choice = 0; state.samples = {}; }
        return event;
    }
    try {
        for (const auto& sample : state.samples)
            if (sample.end.template get_info<sycl::info::event::command_execution_status>() !=
                sycl::info::event_command_status::complete) return legacy();
        uint64_t ns[2][3]{};
        for (int j = 2; j < i; ++j) {
            const auto& sample = state.samples[j];
            using Time = sycl::info::event_profiling::command_end;
            const auto begin = sample.begin.template get_profiling_info<Time>(), end = sample.end.template get_profiling_info<Time>();
            if (end <= begin) { state.choice = 0; state.samples = {}; return legacy(); }
            ns[j & 1][j / 2 - 1] = end - begin;
        }
        for (auto& arm : ns) std::sort(arm, arm + 3);
        state.choice = 100.0 * static_cast<double>(ns[1][1]) < 97.0 * static_cast<double>(ns[0][1]);
        core::TuneCache cache(q);
        cache.put(domain, key(), state.choice ? "1" : "0");
        cache.flush();
    } catch (const sycl::exception&) {
        state.choice = 0;
    }
    state.samples = {};
    return state.choice ? fast() : legacy();
}

// STRATA_HC_Q8: the read from the Q8_0 projections (see Q8_RPW above); `part` holds T * Q8_NKC * PR partial dots
// and then T * Q8_NKC sums of squares.  Supports native SG=16 (Intel Xe/Xe2: 16 SGs x 2 rows = 32 rows/WG) and
// SG=32 (NVIDIA/AMD: 8 SGs x 4 rows = 32 rows/WG), plus optional SLM Q8_0 quantization of `xs` for DP4a reuse across
// rows and tokens (while `inj` rows always read the exact FP32 `xs`).
template <int N, int LR, int T, bool DP4A, int SG, bool SYM_FOLD = false, HcQuantFmt FMT = HcQuantFmt::Q8_0>
struct GrReadQ8DownKernel {
    static_assert(SG == 16 || SG == 32, "gr_read_q8 sub-group width");
    static constexpr int D = N * HC;
    static constexpr int kSgs = THREADS / SG;
    // When SYM_FOLD is enabled (LR=256):
    // - SG=16 (Intel Xe/Xe2): keep kRpw=2 -> Q8_RG=8 (128 WGs x 16 SGs = 2048 waves = 100% occupancy on B70,
    //   halving live Q8 weight registers from 40 -> 20) while folding 1 BF16 inject row on rg in [0..HC).
    // - SG=32 (AMD/NVIDIA where cu <= 32 or cu | 64): kRpw=8 -> Q8_RG=4 == HC (64 WGs, 1 inject row/rg).
    static constexpr bool kSymFold = (SYM_FOLD && LR == 256);
    static constexpr int kRpw = (SG == 16) ? 2 : (kSymFold ? 8 : Q8_RPW);
    static constexpr int Q8_RG = LR / (kSgs * kRpw);
    static constexpr int Q8_KC = N / Q8_CPS;
    static constexpr int NB_KC = Q8_KC / 32;
    static constexpr int Q8_SPB = Q8_KC / 128;
    static constexpr int PR = LR + HC;
    static constexpr size_t Q8_ROW_D = hc_row_bytes_ct<FMT>(D);
    static constexpr bool kHasTail128 = (Q8_KC == 640);
    static_assert((Q8_KC == 512 || Q8_KC == 640) && Q8_ROW_D % 16 == 0 && LR % (kSgs * kRpw) == 0,
                  "gr_read_q8 geometry");
    static_assert(!kSymFold || Q8_RG >= HC, "symmetric inject fold requires Q8_RG >= HC");

    GrMulti m;
    float* part;
    float* ssg;
    sycl::local_accessor<float4, 1> xs;
    sycl::local_accessor<float, 1> red;
    sycl::local_accessor<uint32_t, 1> xs_q;
    sycl::local_accessor<float, 1> xs_d;

    [[sycl::reqd_work_group_size(THREADS, 1), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(SG))]]
    void operator()(sycl::nd_item<2> it) const {
            if constexpr (SG != 32 && STRATA_DEVICE_NOT_INTEL) {
                (void) it;
                return;
            } else {
            const sycl::sub_group sg = it.get_sub_group();
            const int t = (int) it.get_local_id(0), lane = (int) sg.get_local_linear_id();
            const int warp = (int) sg.get_group_linear_id();
            const int rg = (int) it.get_group(0), kc = (int) it.get_group(1), c = kc / Q8_CPS;
            const bool inj = !kSymFold && (rg == Q8_RG);
            const int nrows = inj ? ((m.a[0].w_inject != nullptr && warp < HC) ? 1 : 0) : kRpw;
            const int row0 = inj ? warp : (rg * kSgs + warp) * kRpw;
            // Coalesced 16-byte loads:
            // - SG=32: 32 lanes read 512 int8s in 1 uint4 + optional 128 tail int8s in 1 uint32_t.
            // - SG=16: 16 lanes read 512 int8s in 2 coalesced 256B uint4 passes + optional 128 tail int8s in 1 uint2.
            uint4 qv0a[kRpw], qv0b[kRpw];
            float sv0a[kRpw], sv0b[kRpw];
            sycl::uint2 qv1_16[kRpw];
            uint32_t qv1_32[kRpw];
            float sv1[kRpw];
#pragma unroll
            for (int r = 0; r < kRpw; ++r) {   // the rows' values first, their loads beside the staging below
                if (inj || r >= nrows) continue;
                const uint8_t* qrow = m.a[0].q8_down + (size_t) (row0 + r) * Q8_ROW_D;
                const int v0a = kc * Q8_KC + lane * 16;
                load_hc_q16<FMT, D>(qrow, v0a, qv0a[r], sv0a[r]);
                if constexpr (SG == 16) {
                    const int v0b = kc * Q8_KC + 256 + lane * 16;
                    load_hc_q16<FMT, D>(qrow, v0b, qv0b[r], sv0b[r]);
                }
                if constexpr (kHasTail128) {
                    if constexpr (SG == 32) {
                        const int v1 = kc * Q8_KC + 512 + lane * 4;
                        load_hc_q4<FMT, D>(qrow, v1, qv1_32[r], sv1[r]);
                    } else {
                        const int v1 = kc * Q8_KC + 512 + lane * 8;
                        load_hc_q8<FMT, D>(qrow, v1, qv1_16[r], sv1[r]);
                    }
                }
            }
            float gw[T];
#pragma unroll
            for (int k = 0; k < T; ++k)
                gw[k] = m.a[k].apply ? 2.0f * sigmoidf_(m.a[k].inj_prev[c] / (float) HC) : 0.0f;
            if constexpr (DP4A) {
                if constexpr (!kSymFold) {
                    if (inj) {
                        if (nrows == 0) return;
                        float acc[T];
#pragma unroll
                        for (int k = 0; k < T; ++k) acc[k] = 0.0f;
                        if constexpr (SG == 32) {
                            const int sub = lane & 7, bl = lane >> 3;
#pragma unroll
                            for (int st = 0; st < Q8_SPB; ++st) {
                                const int v = 32 * (4 * st + bl) + 4 * sub;
                                const int col = kc * Q8_KC + v;
                                const float4 g = load4(m.a[0].w_norm + col);
                                const sycl::uint2 b = *reinterpret_cast<const sycl::uint2*>(
                                    m.a[0].w_inject + (size_t) row0 * D + (size_t) col);
                                const float4 w(sycl::bit_cast<float>(b.x() << 16),
                                               sycl::bit_cast<float>(b.x() & 0xffff0000u),
                                               sycl::bit_cast<float>(b.y() << 16),
                                               sycl::bit_cast<float>(b.y() & 0xffff0000u));
#pragma unroll
                                for (int k = 0; k < T; ++k) {
                                    const FusedGrArgs& a = m.a[k];
                                    float4 r = load4(a.R + col);
                                    if (a.apply) {
                                        const float4 bv = load4(a.bo_prev + (col - c * N));
                                        r.x() = sycl::fma(bv.x(), gw[k], r.x());
                                        r.y() = sycl::fma(bv.y(), gw[k], r.y());
                                        r.z() = sycl::fma(bv.z(), gw[k], r.z());
                                        r.w() = sycl::fma(bv.w(), gw[k], r.w());
                                    }
                                    const float4 x = r * g;
                                    acc[k] = sycl::fma(w.x(), x.x(), acc[k]);
                                    acc[k] = sycl::fma(w.y(), x.y(), acc[k]);
                                    acc[k] = sycl::fma(w.z(), x.z(), acc[k]);
                                    acc[k] = sycl::fma(w.w(), x.w(), acc[k]);
                                }
                            }
                        } else {
                            for (int v = lane * 4; v < Q8_KC; v += SG * 4) {
                                const int col = kc * Q8_KC + v;
                                const float4 g = load4(m.a[0].w_norm + col);
                                const sycl::uint2 b = *reinterpret_cast<const sycl::uint2*>(
                                    m.a[0].w_inject + (size_t) row0 * D + (size_t) col);
                                const float4 w(sycl::bit_cast<float>(b.x() << 16),
                                               sycl::bit_cast<float>(b.x() & 0xffff0000u),
                                               sycl::bit_cast<float>(b.y() << 16),
                                               sycl::bit_cast<float>(b.y() & 0xffff0000u));
#pragma unroll
                                for (int k = 0; k < T; ++k) {
                                    const FusedGrArgs& a = m.a[k];
                                    float4 r = load4(a.R + col);
                                    if (a.apply) {
                                        const float4 bv = load4(a.bo_prev + (col - c * N));
                                        r.x() = sycl::fma(bv.x(), gw[k], r.x());
                                        r.y() = sycl::fma(bv.y(), gw[k], r.y());
                                        r.z() = sycl::fma(bv.z(), gw[k], r.z());
                                        r.w() = sycl::fma(bv.w(), gw[k], r.w());
                                    }
                                    const float4 x = r * g;
                                    acc[k] = sycl::fma(w.x(), x.x(), acc[k]);
                                    acc[k] = sycl::fma(w.y(), x.y(), acc[k]);
                                    acc[k] = sycl::fma(w.z(), x.z(), acc[k]);
                                    acc[k] = sycl::fma(w.w(), x.w(), acc[k]);
                                }
                            }
                        }
                        const int prow = LR + warp;
#pragma unroll
                        for (int k = 0; k < T; ++k) {
                            const float v = sg_sum<SG>(sg, acc[k]);
                            if (lane == 0) part[((size_t) k * Q8_NKC + kc) * PR + prow] = v;
                        }
                        return;
                    }
                }
                float ssp[T];
#pragma unroll
                for (int k = 0; k < T; ++k) ssp[k] = 0.0f;
                float inj_acc[kSymFold ? T : 1];
#pragma unroll
                for (int k = 0; k < (kSymFold ? T : 1); ++k) inj_acc[k] = 0.0f;
                const bool do_inj = kSymFold && (rg < HC) && (m.a[0].w_inject != nullptr);
                for (int blk = warp; blk < NB_KC; blk += kSgs) {
                    if constexpr (SG == 32) {
                        const int col = kc * Q8_KC + blk * 32 + lane;
                        const float g = m.a[0].w_norm[col];
                        float wi = 0.0f;
                        if constexpr (kSymFold) {
                            if (do_inj) {
                                const uint16_t b = m.a[0].w_inject[(size_t) rg * D + (size_t) col];
                                wi = sycl::bit_cast<float>(static_cast<uint32_t>(b) << 16);
                            }
                        }
#pragma unroll
                        for (int k = 0; k < T; ++k) {
                            const FusedGrArgs& a = m.a[k];
                            float r = a.R[col];
                            if (a.apply) r = sycl::fma(a.bo_prev[col - c * N], gw[k], r);
                            if (rg == 0) ssp[k] = sycl::fma(r, r, ssp[k]);
                            const float x = r * g;
                            if constexpr (kSymFold) {
                                if (do_inj) inj_acc[k] = sycl::fma(wi, x, inj_acc[k]);
                            }
                            float am = sycl::fabs(x);
                            for (int o = 16; o > 0; o >>= 1) am = sycl::fmax(am, strata_shfl_xor(sg, am, o));
                            const float d = am / 127.0f;
                            const float id = d > 0.0f ? 1.0f / d : 0.0f;
                            int qv = d > 0.0f ? (int) sycl::rint(x * id) : 0;
                            qv = qv < -127 ? -127 : (qv > 127 ? 127 : qv);
                            const uint32_t b0 = (uint32_t) (uint8_t) (int8_t) qv;
                            const uint32_t b1 = (uint32_t) (uint8_t) (int8_t) sycl::shift_group_left(sg, qv, 1);
                            const uint32_t b2 = (uint32_t) (uint8_t) (int8_t) sycl::shift_group_left(sg, qv, 2);
                            const uint32_t b3 = (uint32_t) (uint8_t) (int8_t) sycl::shift_group_left(sg, qv, 3);
                            const int b_idx = k * NB_KC + blk;
                            if ((lane & 3) == 0)
                                xs_q[(size_t) b_idx * 8 + (size_t) (lane >> 2)] =
                                    b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                            if (lane == 0) xs_d[b_idx] = d;
                        }
                    } else {
                        const int col = kc * Q8_KC + blk * 32 + lane * 2;
                        const sycl::float2 g = *reinterpret_cast<const sycl::float2*>(m.a[0].w_norm + col);
                        float wi0 = 0.0f, wi1 = 0.0f;
                        if constexpr (kSymFold) {
                            if (do_inj) {
                                const uint32_t b =
                                    *reinterpret_cast<const uint32_t*>(m.a[0].w_inject + (size_t) rg * D + (size_t) col);
                                wi0 = sycl::bit_cast<float>(b << 16);
                                wi1 = sycl::bit_cast<float>(b & 0xffff0000u);
                            }
                        }
#pragma unroll
                        for (int k = 0; k < T; ++k) {
                            const FusedGrArgs& a = m.a[k];
                            sycl::float2 r = *reinterpret_cast<const sycl::float2*>(a.R + col);
                            if (a.apply) {
                                const sycl::float2 bv = *reinterpret_cast<const sycl::float2*>(a.bo_prev + (col - c * N));
                                r.x() = sycl::fma(bv.x(), gw[k], r.x());
                                r.y() = sycl::fma(bv.y(), gw[k], r.y());
                            }
                            if (rg == 0) {
                                ssp[k] = sycl::fma(r.x(), r.x(), ssp[k]);
                                ssp[k] = sycl::fma(r.y(), r.y(), ssp[k]);
                            }
                            const float x0 = r.x() * g.x();
                            const float x1 = r.y() * g.y();
                            if constexpr (kSymFold) {
                                if (do_inj) {
                                    inj_acc[k] = sycl::fma(wi0, x0, inj_acc[k]);
                                    inj_acc[k] = sycl::fma(wi1, x1, inj_acc[k]);
                                }
                            }
                            float am = sycl::fmax(sycl::fabs(x0), sycl::fabs(x1));
                            for (int o = 8; o > 0; o >>= 1) am = sycl::fmax(am, strata_shfl_xor(sg, am, o));
                            const float d = am / 127.0f;
                            const float id = d > 0.0f ? 1.0f / d : 0.0f;
                            int qv0 = d > 0.0f ? (int) sycl::rint(x0 * id) : 0;
                            int qv1 = d > 0.0f ? (int) sycl::rint(x1 * id) : 0;
                            qv0 = qv0 < -127 ? -127 : (qv0 > 127 ? 127 : qv0);
                            qv1 = qv1 < -127 ? -127 : (qv1 > 127 ? 127 : qv1);
                            const uint32_t pair =
                                (uint32_t) (uint8_t) (int8_t) qv0 | ((uint32_t) (uint8_t) (int8_t) qv1 << 8);
                            const uint32_t hi_pair = sycl::shift_group_left(sg, pair, 1);
                            const int b_idx = k * NB_KC + blk;
                            if ((lane & 1) == 0)
                                xs_q[(size_t) b_idx * 8 + (size_t) (lane >> 1)] = pair | (hi_pair << 16);
                            if (lane == 0) xs_d[b_idx] = d;
                        }
                    }
                }
                if (rg == 0) {
#pragma unroll
                    for (int k = 0; k < T; ++k) {
                        const float v = sg_sum<SG>(sg, ssp[k]);
                        if (lane == 0) red[warp * T + k] = v;
                    }
                }
                if constexpr (kSymFold) {
                    if (do_inj) {
#pragma unroll
                        for (int k = 0; k < T; ++k) {
                            const float v = sg_sum<SG>(sg, inj_acc[k]);
                            if (lane == 0) red[(kSgs + warp) * T + k] = v;
                        }
                    }
                }
                sycl::group_barrier(it.get_group());
                if (rg == 0 && t < T) {
                    float sum = 0.0f;
                    for (int w = 0; w < kSgs; ++w) sum += red[w * T + t];
                    ssg[t * Q8_NKC + kc] = sum;
                }
                if constexpr (kSymFold) {
                    if (do_inj && t < T) {
                        float sum = 0.0f;
                        for (int w = 0; w < kSgs; ++w) sum += red[(kSgs + w) * T + t];
                        part[((size_t) t * Q8_NKC + kc) * PR + (LR + rg)] = sum;
                    }
                }
            } else {
                float ssp[T];
#pragma unroll
                for (int k = 0; k < T; ++k) ssp[k] = 0.0f;
                for (int i = t; i < Q8_KC / 4; i += THREADS) {
                    const int col = kc * Q8_KC + 4 * i;
                    const float4 g = load4(m.a[0].w_norm + col);
#pragma unroll
                    for (int k = 0; k < T; ++k) {
                        const FusedGrArgs& a = m.a[k];
                        float4 r = load4(a.R + col);
                        if (a.apply) {
                            const float4 b = load4(a.bo_prev + (col - c * N));
                            r.x() = sycl::fma(b.x(), gw[k], r.x());
                            r.y() = sycl::fma(b.y(), gw[k], r.y());
                            r.z() = sycl::fma(b.z(), gw[k], r.z());
                            r.w() = sycl::fma(b.w(), gw[k], r.w());
                        }
                        if (rg == 0) ssp[k] += r.x() * r.x() + r.y() * r.y() + r.z() * r.z() + r.w() * r.w();
                        xs[k * Q8_KC / 4 + i] = r * g;
                    }
                }
                if (rg == 0) {
#pragma unroll
                    for (int k = 0; k < T; ++k) {
                        const float v = sg_sum<SG>(sg, ssp[k]);
                        if (lane == 0) red[warp * T + k] = v;
                    }
                }
                sycl::group_barrier(it.get_group());
                if (rg == 0 && t < T) {
                    float sum = 0.0f;
                    for (int w = 0; w < kSgs; ++w) sum += red[w * T + t];
                    ssg[t * Q8_NKC + kc] = sum;
                }
                if constexpr (!kSymFold) {
                    if (inj) {
                        if (nrows == 0) return;
                        float acc[T];
#pragma unroll
                        for (int k = 0; k < T; ++k) acc[k] = 0.0f;
                        if constexpr (SG == 32) {
                            const int sub = lane & 7, bl = lane >> 3;
#pragma unroll
                            for (int st = 0; st < Q8_SPB; ++st) {
                                const int v = 32 * (4 * st + bl) + 4 * sub;
                                const sycl::uint2 b = *reinterpret_cast<const sycl::uint2*>(
                                    m.a[0].w_inject + (size_t) row0 * D + (size_t) kc * Q8_KC + v);
                                const float4 w(sycl::bit_cast<float>(b.x() << 16),
                                               sycl::bit_cast<float>(b.x() & 0xffff0000u),
                                               sycl::bit_cast<float>(b.y() << 16),
                                               sycl::bit_cast<float>(b.y() & 0xffff0000u));
#pragma unroll
                                for (int k = 0; k < T; ++k) {
                                    const float4 x = xs[k * Q8_KC / 4 + v / 4];
                                    acc[k] = sycl::fma(w.x(), x.x(), acc[k]);
                                    acc[k] = sycl::fma(w.y(), x.y(), acc[k]);
                                    acc[k] = sycl::fma(w.z(), x.z(), acc[k]);
                                    acc[k] = sycl::fma(w.w(), x.w(), acc[k]);
                                }
                            }
                        } else {
                            for (int v = lane * 4; v < Q8_KC; v += SG * 4) {
                                const sycl::uint2 b = *reinterpret_cast<const sycl::uint2*>(
                                    m.a[0].w_inject + (size_t) row0 * D + (size_t) kc * Q8_KC + v);
                                const float4 w(sycl::bit_cast<float>(b.x() << 16),
                                               sycl::bit_cast<float>(b.x() & 0xffff0000u),
                                               sycl::bit_cast<float>(b.y() << 16),
                                               sycl::bit_cast<float>(b.y() & 0xffff0000u));
#pragma unroll
                                for (int k = 0; k < T; ++k) {
                                    const float4 x = xs[k * Q8_KC / 4 + v / 4];
                                    acc[k] = sycl::fma(w.x(), x.x(), acc[k]);
                                    acc[k] = sycl::fma(w.y(), x.y(), acc[k]);
                                    acc[k] = sycl::fma(w.z(), x.z(), acc[k]);
                                    acc[k] = sycl::fma(w.w(), x.w(), acc[k]);
                                }
                            }
                        }
                        const int prow = LR + warp;
#pragma unroll
                        for (int k = 0; k < T; ++k) {
                            const float v = sg_sum<SG>(sg, acc[k]);
                            if (lane == 0) part[((size_t) k * Q8_NKC + kc) * PR + prow] = v;
                        }
                        return;
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < kRpw; ++r) {
                float acc[T];
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    float v = 0.0f;
                    if constexpr (DP4A) {
                        if constexpr (SG == 32) {
                            const int qb = k * (Q8_KC / 4) + lane * 4;
                            int dot = xe::dp4a((int) qv0a[r].x(), (int) xs_q[qb + 0], 0);
                            dot = xe::dp4a((int) qv0a[r].y(), (int) xs_q[qb + 1], dot);
                            dot = xe::dp4a((int) qv0a[r].z(), (int) xs_q[qb + 2], dot);
                            dot = xe::dp4a((int) qv0a[r].w(), (int) xs_q[qb + 3], dot);
                            v = (float) dot * (sv0a[r] * xs_d[k * NB_KC + (lane >> 1)]);
                            if constexpr (kHasTail128) {
                                const int dt = xe::dp4a((int) qv1_32[r], (int) xs_q[k * (Q8_KC / 4) + 128 + lane], 0);
                                v = sycl::fma((float) dt, sv1[r] * xs_d[k * NB_KC + 16 + (lane >> 3)], v);
                            }
                        } else {
                            const int qba = k * (Q8_KC / 4) + lane * 4;
                            const int qbb = qba + 64;
                            int da = xe::dp4a((int) qv0a[r].x(), (int) xs_q[qba + 0], 0);
                            da = xe::dp4a((int) qv0a[r].y(), (int) xs_q[qba + 1], da);
                            da = xe::dp4a((int) qv0a[r].z(), (int) xs_q[qba + 2], da);
                            da = xe::dp4a((int) qv0a[r].w(), (int) xs_q[qba + 3], da);
                            int db = xe::dp4a((int) qv0b[r].x(), (int) xs_q[qbb + 0], 0);
                            db = xe::dp4a((int) qv0b[r].y(), (int) xs_q[qbb + 1], db);
                            db = xe::dp4a((int) qv0b[r].z(), (int) xs_q[qbb + 2], db);
                            db = xe::dp4a((int) qv0b[r].w(), (int) xs_q[qbb + 3], db);
                            v = (float) da * (sv0a[r] * xs_d[k * NB_KC + (lane >> 1)]);
                            v = sycl::fma((float) db, sv0b[r] * xs_d[k * NB_KC + 8 + (lane >> 1)], v);
                            if constexpr (kHasTail128) {
                                const int qt = k * (Q8_KC / 4) + 128 + lane * 2;
                                int dt = xe::dp4a((int) qv1_16[r].x(), (int) xs_q[qt + 0], 0);
                                dt = xe::dp4a((int) qv1_16[r].y(), (int) xs_q[qt + 1], dt);
                                v = sycl::fma((float) dt, sv1[r] * xs_d[k * NB_KC + 16 + (lane >> 2)], v);
                            }
                        }
                    } else {
                        if constexpr (SG == 32) {
                            const int xb = k * (Q8_KC / 4) + lane * 4;
                            v = sv0a[r] * dot16_q8(qv0a[r], xs[xb + 0], xs[xb + 1], xs[xb + 2], xs[xb + 3]);
                            if constexpr (kHasTail128) {
                                v = sycl::fma(sv1[r], dot4_q8(qv1_32[r], xs[k * (Q8_KC / 4) + 128 + lane]), v);
                            }
                        } else {
                            const int xba = k * (Q8_KC / 4) + lane * 4;
                            const int xbb = xba + 64;
                            v = sv0a[r] * dot16_q8(qv0a[r], xs[xba + 0], xs[xba + 1], xs[xba + 2], xs[xba + 3]);
                            v = sycl::fma(sv0b[r],
                                          dot16_q8(qv0b[r], xs[xbb + 0], xs[xbb + 1], xs[xbb + 2], xs[xbb + 3]), v);
                            if constexpr (kHasTail128) {
                                const int xt = k * (Q8_KC / 4) + 128 + lane * 2;
                                v = sycl::fma(sv1[r], dot4_q8(qv1_16[r].x(), xs[xt + 0]) + dot4_q8(qv1_16[r].y(), xs[xt + 1]), v);
                            }
                        }
                    }
                    acc[k] = v;
                }
                const int prow = row0 + r;
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    const float v = sg_sum<SG>(sg, acc[k]);
                    if (lane == 0) part[((size_t) k * Q8_NKC + kc) * PR + prow] = v;
                }
            }
            if constexpr (kSymFold && !DP4A) {
                // rg in 0..HC-1 computes one BF16 inject row cooperatively across all 256 threads (zero straggler).
                if (rg < HC && m.a[0].w_inject != nullptr) {
                    float acc[T];
#pragma unroll
                    for (int k = 0; k < T; ++k) acc[k] = 0.0f;
                    for (int i = t; i < Q8_KC / 4; i += THREADS) {
                        const int v = 4 * i;
                        const sycl::uint2 b = *reinterpret_cast<const sycl::uint2*>(
                            m.a[0].w_inject + (size_t) rg * D + (size_t) kc * Q8_KC + v);
                        const float4 w(sycl::bit_cast<float>(b.x() << 16), sycl::bit_cast<float>(b.x() & 0xffff0000u),
                                       sycl::bit_cast<float>(b.y() << 16), sycl::bit_cast<float>(b.y() & 0xffff0000u));
#pragma unroll
                        for (int k = 0; k < T; ++k) {
                            const float4 x = xs[k * Q8_KC / 4 + i];
                            acc[k] = sycl::fma(w.x(), x.x(), acc[k]); acc[k] = sycl::fma(w.y(), x.y(), acc[k]);
                            acc[k] = sycl::fma(w.z(), x.z(), acc[k]); acc[k] = sycl::fma(w.w(), x.w(), acc[k]);
                        }
                    }
                    if constexpr (!DP4A) sycl::group_barrier(it.get_group());
#pragma unroll
                    for (int k = 0; k < T; ++k) {
                        const float v = sg_sum<SG>(sg, acc[k]);
                        if (lane == 0) red[warp * T + k] = v;
                    }
                    sycl::group_barrier(it.get_group());
                    if (t < T) {
                        float sum = 0.0f;
                        for (int w = 0; w < kSgs; ++w) sum += red[w * T + t];
                        part[((size_t) t * Q8_NKC + kc) * PR + (LR + rg)] = sum;
                    }
                }
            }
            }
    }
};

template <int N, int LR, int T, bool DP4A, int SG, bool SYM_FOLD = false, HcQuantFmt FMT = HcQuantFmt::Q8_0>
sycl::event gr_read_q8_down(sycl::queue& q, const GrMulti& m, float* part) {
    using K = GrReadQ8DownKernel<N, LR, T, DP4A, SG, SYM_FOLD, FMT>;
    float* ssg = part + (size_t) T * Q8_NKC * K::PR;
    constexpr int kLaunchRg = K::kSymFold ? K::Q8_RG : (K::Q8_RG + 1);
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float4, 1> xs(sycl::range<1>(DP4A ? 1 : (size_t) T * K::Q8_KC / 4), h);
        sycl::local_accessor<float, 1> red(sycl::range<1>((DP4A && K::kSymFold ? 2 : 1) * (size_t) K::kSgs * T), h);
        sycl::local_accessor<uint32_t, 1> xs_q(sycl::range<1>(DP4A ? (size_t) T * K::Q8_KC / 4 : 1), h);
        sycl::local_accessor<float, 1> xs_d(sycl::range<1>(DP4A ? (size_t) T * K::NB_KC : 1), h);
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>((size_t) kLaunchRg * THREADS, Q8_NKC), sycl::range<2>(THREADS, 1)),
            K{m, part, ssg, xs, red, xs_q, xs_d});
    });
}

// Select FP32 vs SLM-Q8 DP4a for gr_read_q8 on live dispatches (TuneCache per device/shape/SG/FMT; XESTRATA_GR_READ_DP4A=0|1).
template <int N, int LR, int T, HcQuantFmt FMT>
sycl::event gr_read_q8_down_select_fmt(sycl::queue& q, const GrMulti& m, float* part) {
    const auto device = q.get_device();
    const int sg_w = xe::native_sg_16_or_32(device);
    static core::PerDevice<bool> sym_fold_dev;
    const bool use_sym_fold =
        (LR == 256) &&
        ((sg_w == 16) ||
         sym_fold_dev.get(device, [&] {
             const uint32_t cu = device.get_info<sycl::info::device::max_compute_units>();
             // 64 WGs fits with zero tail wave when cu <= 32 or cu divides 64 (e.g. 16/32/64-CU GPUs); avoid 1.39-wave
             // tail penalties on 46-SM GPUs where 144 WGs (3.13 waves) achieves higher SM utilization.
             return cu > 0u && (cu <= 32u || (64u % cu) == 0u);
         }));
    const auto legacy = [&] {
        if (sg_w == 16) {
            return use_sym_fold ? gr_read_q8_down<N, LR, T, false, 16, true, FMT>(q, m, part)
                                : gr_read_q8_down<N, LR, T, false, 16, false, FMT>(q, m, part);
        }
        return use_sym_fold ? gr_read_q8_down<N, LR, T, false, 32, true, FMT>(q, m, part)
                            : gr_read_q8_down<N, LR, T, false, 32, false, FMT>(q, m, part);
    };
    const auto fast = [&] {
        if (sg_w == 16) {
            return use_sym_fold ? gr_read_q8_down<N, LR, T, true, 16, true, FMT>(q, m, part)
                                : gr_read_q8_down<N, LR, T, true, 16, false, FMT>(q, m, part);
        }
        return use_sym_fold ? gr_read_q8_down<N, LR, T, true, 32, true, FMT>(q, m, part)
                            : gr_read_q8_down<N, LR, T, true, 32, false, FMT>(q, m, part);
    };
    static const int mode = strata::env_auto("GR_READ_DP4A");
    if (mode == 0) return legacy();
    static core::PerDevice<bool> supported;
    if (!supported.get(device, [&] {
            constexpr int Q8_KC = N / Q8_CPS;
            constexpr size_t slm =
                (size_t) T * ((size_t) Q8_KC + (size_t) (Q8_KC / 32) * sizeof(float) + 32u * sizeof(float)) +
                sizeof(float4);
            return xe::has_sub_group(device, (size_t) sg_w) &&
                   device.get_info<sycl::info::device::max_work_group_size>() >= THREADS &&
                   device.get_info<sycl::info::device::local_mem_size>() >= slm;
        })) return legacy();
    if (mode == 1) return fast();

    struct Sample { sycl::event begin, end; };
    struct Tuning {
        int choice = -1, issued = 0;
        bool loaded = false;
        std::array<Sample, 8> samples;
    };
    const bool capture = gpu::is_capturing(&q);
    const bool injects = m.a[0].w_inject != nullptr;
    const bool applies = m.a[0].apply;
    struct DeviceTuning { mutable std::array<Tuning, 4> states; };
    static core::PerDevice<DeviceTuning> per_device;
    static std::mutex mu;
    std::lock_guard guard(mu);
    auto& state = per_device.get(device, [] { return DeviceTuning{}; }).states[2 * injects + applies];
    constexpr auto domain = (FMT == HcQuantFmt::Q8_0) ? "gr.read_q8_dp4a_v3" : "gr.read_q8_dp4a_v4";
    const auto key = [&] {
        if constexpr (FMT == HcQuantFmt::Q8_0) return core::tune_fields({N, LR, T, injects, applies, sg_w});
        else return core::tune_fields({N, LR, T, injects, applies, sg_w, (int) FMT});
    };
    if (!state.loaded) {
        state.loaded = true;
        const auto v = core::TuneCache(q).get(domain, key());
        if (v && (*v == "0" || *v == "1")) state.choice = *v == "1";
    }
    if (state.choice >= 0) return state.choice == 1 ? fast() : legacy();
    if (capture) return (sg_w == 16 && T == 1) ? legacy() : fast();

    const int i = state.issued;
    if (i < (int) state.samples.size()) {
        namespace sx = sycl::ext::oneapi::experimental;
        try { state.samples[i].begin = sx::submit_profiling_tag(q); }
        catch (const sycl::exception&) { state.choice = 0; state.samples = {}; return legacy(); }
        auto event = (i & 1) ? fast() : legacy();
        try { state.samples[i].end = sx::submit_profiling_tag(q); ++state.issued; }
        catch (const sycl::exception&) { state.choice = 0; state.samples = {}; }
        return event;
    }
    try {
        for (const auto& sample : state.samples)
            if (sample.end.template get_info<sycl::info::event::command_execution_status>() !=
                sycl::info::event_command_status::complete) return legacy();
        uint64_t ns[2][3]{};
        for (int j = 2; j < i; ++j) {
            const auto& sample = state.samples[j];
            using Time = sycl::info::event_profiling::command_end;
            const auto begin = sample.begin.template get_profiling_info<Time>(),
                       end = sample.end.template get_profiling_info<Time>();
            if (end <= begin) { state.choice = 0; state.samples = {}; return legacy(); }
            ns[j & 1][j / 2 - 1] = end - begin;
        }
        for (auto& arm : ns) std::sort(arm, arm + 3);
        state.choice = 100.0 * static_cast<double>(ns[1][1]) < 97.0 * static_cast<double>(ns[0][1]);
        core::TuneCache cache(q);
        cache.put(domain, key(), state.choice ? "1" : "0");
        cache.flush();
    } catch (const sycl::exception&) {
        state.choice = 0;
    }
    state.samples = {};
    return state.choice == 1 ? fast() : legacy();
}

template <int N, int LR, int T>
sycl::event gr_read_q8_down_select(sycl::queue& q, const GrMulti& m, float* part) {
    const HcQuantFmt fmt = m.a[0].hc_fmt;
    if (fmt == HcQuantFmt::Q6_0) return gr_read_q8_down_select_fmt<N, LR, T, HcQuantFmt::Q6_0>(q, m, part);
    if (fmt == HcQuantFmt::Q5_0) return gr_read_q8_down_select_fmt<N, LR, T, HcQuantFmt::Q5_0>(q, m, part);
    return gr_read_q8_down_select_fmt<N, LR, T, HcQuantFmt::Q8_0>(q, m, part);
}

template <int N, int LR, int T>
sycl::event gr_read_q8(sycl::queue& q, const GrMulti& m, float* part, unsigned long long* stamp_buf, int stamp_i0) {
    constexpr int PR = LR + HC;
    float* ssg = part + (size_t) T * Q8_NKC * PR;
    const int esimd_mode = strata::env_auto("GR_READ_ESIMD");
    sycl::event esimd_ev;
    bool down_esimd = false;
    if constexpr (T == 1) {
        if (esimd_mode != 0)
            down_esimd = xe::gr_read_q8_down_t1_esimd(q, m.a[0].R, m.a[0].bo_prev, m.a[0].inj_prev, m.a[0].w_norm,
                                                      m.a[0].w_inject, m.a[0].q8_down, part, m.a[0].apply, N, LR,
                                                      m.a[0].hc_fmt, esimd_ev);
    }
    if (!down_esimd) (void) gr_read_q8_down_select<N, LR, T>(q, m, part);
    if (stamp_buf) {   // the norm is in `down`: both of the BF16 read's stamps after it
        gpu_stamp(stamp_buf, stamp_i0, &q);
        gpu_stamp(stamp_buf, stamp_i0 + 1, &q);
    }
    if constexpr (T == 1) {
        if (esimd_mode != 0 && m.a[0].q8_mixed == nullptr &&
            xe::gr_up_q8_t1_esimd(q, m.a[0].q8_up, part, m.a[0].R, m.a[0].R_out, m.a[0].bo_prev, m.a[0].inj_prev,
                                  m.a[0].w_norm, m.a[0].eps, m.a[0].rs, m.a[0].inject_out, m.a[0].mixed, m.a[0].apply,
                                  m.a[0].w_inject != nullptr, N, LR, m.a[0].hc_fmt, esimd_ev))
            return esimd_ev;
    }
    if constexpr (N % 32 == 0) {
        if (m.a[0].q8_mixed == nullptr) {
            static const int cols_env = [] {
                const char* v = strata::env_get("GR_UP_COLS");
                return v ? static_cast<int>(std::strtol(v, nullptr, 10)) : 0;
            }();
            static core::PerDevice<bool> prefer_cols16;
            const bool use_cols16 =
                (cols_env == 16) ||
                (cols_env != 32 && prefer_cols16.get(q.get_device(), [&] {
                    const auto dev = q.get_device();
                    const int sg_w = xe::native_sg_16_or_32(dev);
                    const uint32_t cu = dev.get_info<sycl::info::device::max_compute_units>();
                    constexpr uint32_t kWgs32 = static_cast<uint32_t>(N / 32);
                    // When q8_1 block output is unused (MIX2), COLS=16 doubles WG count (64 -> 128 at N=2048)
                    // to fill wide Intel Xe-core arrays (SG=16) and non-power-of-two SM counts across T=1..8.
                    return (sg_w == 16) || (cu > 32u && (kWgs32 % cu) != 0u);
                }));
            if (use_cols16) return gr_up_q8_select<N, LR, T, 16>(q, m, part, ssg);
        }
        return gr_up_q8_select<N, LR, T, 32>(q, m, part, ssg);
    } else {
        return gr_up_q8_select<N, LR, T, 16>(q, m, part, ssg);
    }
}

// Upstream's latency-hidden up projection (gr_fast): 8 lanes a row instead of a sub-group.  Lane j holds the default
// kernel's lanes j, j + 8, j + 16 and j + 24 (and chunk 32 + j when LR == 320): the xor tree's stages 16 and 8 are
// its own adds in the tree's order, stages 4, 2 and 1 are shuffles inside the 8 - bitwise the same sum.
template <int N, int LR>
sycl::event gr_up_fast(sycl::queue& q, const GrMulti& m) {
    static_assert((LR == 320 || LR == 256) && HC * UPM_COLS == 64 && THREADS == 256, "the kernel's geometry");
    constexpr int UPM_BLOCKS = N / UPM_COLS;
    constexpr bool kHasExtra = (LR == 320);
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::float4, 1> lo(sycl::range<1>(kFusedGrMaxT * LR / 4), h);
        sycl::local_accessor<float, 1> g(sycl::range<1>((size_t) kFusedGrMaxT * HC * UPM_COLS), h);
        const TokArgs tok(h);
        h.parallel_for(sycl::nd_range<1>((size_t) UPM_BLOCKS * THREADS, THREADS),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(THREADS), sycl::reqd_sub_group_size(WARP)]] {
            tok.stage(m, it);
            const sycl::sub_group sg = it.get_sub_group();
            const int t = (int) it.get_local_id(0), j = t & 7, grp = t >> 3;
            const int T = m.T;
            const int d0 = (int) it.get_group(0) * UPM_COLS;
            const auto& my = tok(m, j < T ? j : 0);   // this lane's token, for its epilogue
            const bool apply = j < T && my.apply;
            uint4 w[2][kHasExtra ? 5 : 4];
            float rv[2] = {0.0f, 0.0f}, wn[2] = {0.0f, 0.0f}, rsc[2] = {0.0f, 0.0f}, bo[2] = {0.0f, 0.0f};
            float ip[2] = {0.0f, 0.0f};
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int r = grp + 32 * p, c = r / UPM_COLS, dd = r - c * UPM_COLS, i = c * N + d0 + dd;
                const uint16_t* wrow = m.a[0].w_up + (size_t) i * LR;
#pragma unroll
                for (int qq = 0; qq < 4; ++qq) w[p][qq] = load_u4(wrow, (size_t) j + 8 * (size_t) qq);
                if constexpr (kHasExtra) w[p][4] = load_u4(wrow, 32 + (size_t) j);
                if (j < T) {
                    rv[p] = my.R[i];
                    wn[p] = my.w_norm[i];
                    rsc[p] = my.rs[c];
                    if (apply) { bo[p] = my.bo_prev[d0 + dd]; ip[p] = my.inj_prev[c]; }
                }
            }
            for (int k = 0; k < T; ++k) {   // one choice of m.a[k] a token, as the default kernel
                const float* src = tok(m, k).lo;
                for (int jj = t; jj < LR / 4; jj += THREADS) {
                    const float* p = src + (size_t) jj * 4;
                    lo[k * LR / 4 + jj] = sycl::float4(p[0], p[1], p[2], p[3]);
                }
            }
            sycl::group_barrier(it.get_group());
            // the default kernel's lane `ln` chunk against token k's activations
            const auto dot = [&](const uint4& wv, int k, int ln) {
                const sycl::float4 a0 = lo[k * LR / 4 + ln * 2], a1 = lo[k * LR / 4 + ln * 2 + 1];
                const float xa[8] = {a0.x(), a0.y(), a0.z(), a0.w(), a1.x(), a1.y(), a1.z(), a1.w()};
                return dot8(wv, xa);
            };
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int r = grp + 32 * p, c = r / UPM_COLS, dd = r - c * UPM_COLS, i = c * N + d0 + dd;
                float mine = 0.0f;
#pragma unroll
                for (int k = 0; k < kFusedGrMaxT; ++k) {
                    if (k >= T) break;
                    float p0 = dot(w[p][0], k, j);
                    if constexpr (kHasExtra) p0 += dot(w[p][4], k, 32 + j);
                    const float p1 = dot(w[p][1], k, j + 8);
                    const float p2 = dot(w[p][2], k, j + 16);
                    const float p3 = dot(w[p][3], k, j + 24);
                    float s = (p0 + p2) + (p1 + p3);
                    for (int o = 4; o > 0; o >>= 1) s += strata_shfl_xor(sg, s, o);
                    if (j == k) mine = s;
                }
                if (j < T) {
                    float x0 = rv[p];
                    if (apply) {
                        x0 = sycl::fma(bo[p], 2.0f * sigmoidf_(ip[p] / (float) HC), x0);
                        my.R_out[i] = x0;
                    }
                    const float x = x0 * wn[p] * rsc[p];
                    g[(j * HC + c) * UPM_COLS + dd] = x * sigmoidf_(mine);
                }
            }
            sycl::group_barrier(it.get_group());
            for (int i = t; i < T * UPM_COLS; i += THREADS) {
                const int k = i / UPM_COLS, col = i - k * UPM_COLS;
                float s = 0.0f;
                for (int c = 0; c < HC; ++c) s += g[(k * HC + c) * UPM_COLS + col];
                tok(m, k).mixed[d0 + col] = s / (float) HC;
            }
        });
    });
}

constexpr int V2_KC = 512;
template <int T> constexpr int v2_rpw() { return T <= 4 ? 4 : 2; }
template <int LR, int T> constexpr int v2_rg() { return LR / (WARPS * v2_rpw<T>()); }
template <int T> constexpr int v2_gps() { return 2; }
template <int LR, int T> constexpr int v2_nb() { return v2_rg<LR, T>() / v2_gps<T>(); }

constexpr size_t kMaxV2D = size_t{2560} * HC;
constexpr size_t kMaxV2PR = 320 + HC;
constexpr size_t kMaxV2WsLo = (size_t) kFusedGrMaxT * kMaxV2D;
constexpr size_t kMaxV2Ws = kMaxV2WsLo + (size_t) kFusedGrMaxT * kMaxV2PR;
constexpr size_t V2_SYNC = 16;

int hc_v2_mode() {
    static const int mode = strata::env_auto("HC_V2");
    return mode;
}

bool hc_fuse_on() {
    static const bool on = [] {
        const char* v = strata::env_get("HC_FUSE");
        return v != nullptr && *v != '\0' && std::strtol(v, nullptr, 10) != 0;
    }();
    return on;
}

inline void v2_pause() {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__AMDGCN__)
    __builtin_amdgcn_s_sleep(1);
#endif
}

std::mutex& v2_work_mu() {
    static std::mutex mu;
    return mu;
}

std::map<const void*, float*>& v2_work_map() {
    static std::map<const void*, float*> bufs;
    return bufs;
}

bool v2_work_ready(const sycl::queue& q) {
    std::lock_guard<std::mutex> lock(v2_work_mu());
    const auto& bufs = v2_work_map();
    const auto it = bufs.find(&q);
    return it != bufs.end() && it->second != nullptr;
}

float* v2_work(sycl::queue& q) {
    std::lock_guard<std::mutex> lock(v2_work_mu());
    float*& b = v2_work_map()[&q];
    if (b == nullptr) {
        b = sycl::malloc_device<float>(kMaxV2Ws + V2_SYNC, q);
        if (b == nullptr) throw core::DeviceError("fused_gr_read_multi: the v2 work buffer does not fit");
        sycl::queue z(q.get_context(), q.get_device());
        z.memset(b + kMaxV2Ws, 0, V2_SYNC * sizeof(float)).wait();
    }
    return b;
}

template <int N, int LR, int T, int DIM>
inline void v2_norm(const sycl::nd_item<DIM>& it, int grp, const TokArgs& tok, const GrMulti& m,
                    const sycl::local_accessor<float, 1>& red, uint32_t* tickets, float* xw) {
    constexpr int D = N * HC;
    constexpr int RG = v2_rg<LR, T>();
    const sycl::sub_group sg = it.get_sub_group();
    const int k = grp / HC, c = grp % HC;
    const int t = (int) it.get_local_linear_id(), lane = (int) sg.get_local_linear_id();
    const int warp = (int) sg.get_group_linear_id();
    if (grp == 0 && t <= RG) tickets[t] = 0u;
    const auto& a = tok(m, k);
    const float gw = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
    constexpr int NQ = N / (4 * THREADS);
    float4 rr[NQ + 1];
    float ss = 0.0f;
#pragma unroll
    for (int u = 0; u <= NQ; ++u) {
        const int d = 4 * (t + u * THREADS);
        if (d >= N) break;
        const int i = c * N + d;
        float4 r = load4(a.R + i);
        if (a.apply) {
            const float4 b = load4(a.bo_prev + d);
            r.x() = sycl::fma(b.x(), gw, r.x()); r.y() = sycl::fma(b.y(), gw, r.y());
            r.z() = sycl::fma(b.z(), gw, r.z()); r.w() = sycl::fma(b.w(), gw, r.w());
            *reinterpret_cast<float4*>(a.R_out + i) = r;
        }
        rr[u] = r;
        ss += r.x() * r.x() + r.y() * r.y() + r.z() * r.z() + r.w() * r.w();
    }
    const float v = warp_sum(sg, ss);
    if (lane == 0) red[warp] = v;
    sycl::group_barrier(it.get_group());
    if (t == 0) {
        float sum = 0.0f;
        for (int w = 0; w < WARPS; ++w) sum += red[w];
        const float rsv = sycl::rsqrt(sum / (float) N + a.eps);
        red[WARPS] = rsv;
        a.rs[c] = rsv;
    }
    sycl::group_barrier(it.get_group());
    const float rsv = red[WARPS];
#pragma unroll
    for (int u = 0; u <= NQ; ++u) {
        const int d = 4 * (t + u * THREADS);
        if (d >= N) break;
        const int i = c * N + d;
        *reinterpret_cast<float4*>(xw + (size_t) k * D + i) = rr[u] * load4(a.w_norm + i) * rsv;
    }
}

template <int N, int LR, int T, HcQuantFmt FMT, int DIM, class Wait, class Done>
inline void v2_down(const sycl::nd_item<DIM>& it, int blk, int kc, const sycl::local_accessor<float4, 1>& xs,
                    const sycl::local_accessor<uint32_t, 1>& xs_q, const sycl::local_accessor<float, 1>& xs_d,
                    const sycl::local_accessor<int, 1>& last, const uint8_t* qd, const uint16_t* wi, const float* xw,
                    float* part, uint32_t* tickets, float* low, Wait wait, Done done) {
    constexpr int D = N * HC;
    constexpr int PR = LR + HC;
    constexpr int V2_NKC = D / V2_KC;
    static_assert(V2_KC == 32 * 16 && N % V2_KC == 0, "the v2 down's geometry");
    constexpr int RPW = v2_rpw<T>(), GPS = v2_gps<T>(), NB = v2_nb<LR, T>();
    static_assert(v2_rg<LR, T>() % GPS == 0, "whole blocks");
    constexpr size_t Q8_ROW_D = (size_t) D / 32 * 34;
    constexpr size_t ROW_D = FMT == HcQuantFmt::Q4_1   ? (size_t) D / 32 * 20
                             : FMT == HcQuantFmt::Q4_0 ? (size_t) D / 32 * 18
                             : FMT == HcQuantFmt::Q5_0 ? (size_t) D / 32 * 22
                             : FMT == HcQuantFmt::Q6_0 ? (size_t) D / 32 * 26
                                                       : Q8_ROW_D;
    const sycl::sub_group sg = it.get_sub_group();
    const int t = (int) it.get_local_linear_id(), lane = (int) sg.get_local_linear_id();
    const int warp = (int) sg.get_group_linear_id();
    const bool inj = blk == NB;
    const int ng = inj ? 1 : GPS;
    const int nrows = inj ? ((wi != nullptr && warp < HC) ? 1 : 0) : RPW;
    const int col0 = kc * V2_KC + 16 * lane;
    struct Empty {};
    std::conditional_t<FMT == HcQuantFmt::Q8_0, sycl::uint4, Empty> wq8[2][RPW];
    std::conditional_t<FMT != HcQuantFmt::Q8_0, sycl::uint2, Empty> wq4[2][RPW];
    std::conditional_t<FMT == HcQuantFmt::Q5_0, uint16_t, Empty> wqh[2][RPW];
    std::conditional_t<FMT == HcQuantFmt::Q6_0, uint32_t, Empty> wqh6[2][RPW];
    std::conditional_t<FMT != HcQuantFmt::Q4_1, uint16_t, Empty> wd[2][RPW];
    std::conditional_t<FMT == HcQuantFmt::Q4_1, uint32_t, Empty> wdm[2][RPW];
    sycl::uint4 wb[2];
    const auto load = [&](int gi, int slot) {
        const int row0 = ((blk * GPS + gi) * WARPS + warp) * RPW;
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const uint8_t* qrow = qd + (size_t) (row0 + r) * ROW_D;
            if constexpr (FMT == HcQuantFmt::Q8_0) {
                wq8[slot][r] = *reinterpret_cast<const sycl::uint4*>(qrow + col0);
                wd[slot][r] = reinterpret_cast<const uint16_t*>(qrow + D)[col0 / 32];
            } else if constexpr (FMT == HcQuantFmt::Q4_1) {
                wq4[slot][r] = *reinterpret_cast<const sycl::uint2*>(qrow + col0 / 2);
                wdm[slot][r] = reinterpret_cast<const uint32_t*>(qrow + D / 2)[col0 / 32];
            } else if constexpr (FMT == HcQuantFmt::Q4_0) {
                wq4[slot][r] = *reinterpret_cast<const sycl::uint2*>(qrow + col0 / 2);
                wd[slot][r] = reinterpret_cast<const uint16_t*>(qrow + D / 2)[col0 / 32];
            } else if constexpr (FMT == HcQuantFmt::Q5_0) {
                wq4[slot][r] = *reinterpret_cast<const sycl::uint2*>(qrow + col0 / 2);
                wqh[slot][r] = reinterpret_cast<const uint16_t*>(qrow + D / 2)[col0 / 16];
                wd[slot][r] = reinterpret_cast<const uint16_t*>(qrow + D / 2 + D / 8)[col0 / 32];
            } else {   // Q6_0
                wq4[slot][r] = *reinterpret_cast<const sycl::uint2*>(qrow + col0 / 2);
                wqh6[slot][r] = reinterpret_cast<const uint32_t*>(qrow + D / 2)[col0 / 16];
                wd[slot][r] = reinterpret_cast<const uint16_t*>(qrow + D / 2 + D / 4)[col0 / 32];
            }
        }
    };
    if (inj) {
        if (nrows > 0) {
            const sycl::uint4* p = reinterpret_cast<const sycl::uint4*>(wi + (size_t) warp * D + col0);
            wb[0] = p[0];
            wb[1] = p[1];
        }
    } else {
        load(0, 0);
    }
    wait();
    if constexpr (FMT == HcQuantFmt::Q8_0) {
        if (!inj) {
            constexpr int NB_KC = V2_KC / 32;
            for (int b = warp; b < T * NB_KC; b += WARPS) {
                const int k = b / NB_KC, blk32 = b - k * NB_KC;
                const float x = xw[(size_t) k * D + (size_t) kc * V2_KC + (size_t) blk32 * 32 + lane];
                float am = sycl::fabs(x);
                for (int o = 16; o > 0; o >>= 1) am = sycl::fmax(am, strata_shfl_xor(sg, am, o));
                const float d = am / 127.0f;
                const float id = d > 0.0f ? 1.0f / d : 0.0f;
                int qv = d > 0.0f ? (int) sycl::rint(x * id) : 0;
                qv = qv < -127 ? -127 : (qv > 127 ? 127 : qv);
                const uint32_t b0 = (uint32_t) (uint8_t) (int8_t) qv;
                const uint32_t b1 = (uint32_t) (uint8_t) (int8_t) sycl::shift_group_left(sg, qv, 1);
                const uint32_t b2 = (uint32_t) (uint8_t) (int8_t) sycl::shift_group_left(sg, qv, 2);
                const uint32_t b3 = (uint32_t) (uint8_t) (int8_t) sycl::shift_group_left(sg, qv, 3);
                if ((lane & 3) == 0)
                    xs_q[(size_t) b * 8 + (size_t) (lane >> 2)] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                if (lane == 0) xs_d[b] = d;
            }
            sycl::group_barrier(it.get_group());
        }
    } else {
        for (int i = t; i < T * V2_KC / 4; i += THREADS) {
            const int k = i / (V2_KC / 4), j = i - k * (V2_KC / 4);
            xs[k * V2_KC / 4 + (j % 4) * 32 + j / 4] = load4(xw + (size_t) k * D + (size_t) kc * V2_KC + (size_t) 4 * j);
        }
        sycl::group_barrier(it.get_group());
    }
#pragma unroll
    for (int gi = 0; gi < GPS; ++gi) {
        if (gi >= ng) break;
        const int cur = gi % 2;
        if (!inj && gi + 1 < GPS) load(gi + 1, 1 - cur);
        if (nrows > 0) {
            const int row0 = inj ? warp : ((blk * GPS + gi) * WARPS + warp) * RPW;
            float acc[RPW][T];
            if constexpr (FMT == HcQuantFmt::Q8_0) {
                if (inj) {
                    float w[16];
#pragma unroll
                    for (int h2 = 0; h2 < 2; ++h2) {
                        const uint32_t u[4] = {wb[h2].x(), wb[h2].y(), wb[h2].z(), wb[h2].w()};
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            w[8 * h2 + 2 * j] = sycl::bit_cast<float>(u[j] << 16);
                            w[8 * h2 + 2 * j + 1] = sycl::bit_cast<float>(u[j] & 0xffff0000u);
                        }
                    }
#pragma unroll
                    for (int k = 0; k < T; ++k) {
                        const float* xp = xw + (size_t) k * D + (size_t) col0;
                        float sum = 0.0f;
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float4 v = load4(xp + (size_t) 4 * j);
                            sum = sycl::fma(w[4 * j + 0], v.x(), sum);
                            sum = sycl::fma(w[4 * j + 1], v.y(), sum);
                            sum = sycl::fma(w[4 * j + 2], v.z(), sum);
                            sum = sycl::fma(w[4 * j + 3], v.w(), sum);
                        }
                        acc[0][k] = sum;
#pragma unroll
                        for (int r = 1; r < RPW; ++r) acc[r][k] = 0.0f;
                    }
                } else {
                    constexpr int NB_KC = V2_KC / 32;
                    float wd_f[RPW];
#pragma unroll
                    for (int r = 0; r < RPW; ++r) wd_f[r] = (float) sycl::bit_cast<sycl::half>(wd[cur][r]);
#pragma unroll
                    for (int k = 0; k < T; ++k) {
                        const int b = k * NB_KC + (lane >> 1);
                        const int qoff = b * 8 + (lane & 1) * 4;
                        const uint32_t x0 = xs_q[qoff + 0];
                        const uint32_t x1 = xs_q[qoff + 1];
                        const uint32_t x2 = xs_q[qoff + 2];
                        const uint32_t x3 = xs_q[qoff + 3];
                        const float xd = xs_d[b];
#pragma unroll
                        for (int r = 0; r < RPW; ++r) {
                            int dot = xe::dp4a((int) wq8[cur][r].x(), (int) x0, 0);
                            dot = xe::dp4a((int) wq8[cur][r].y(), (int) x1, dot);
                            dot = xe::dp4a((int) wq8[cur][r].z(), (int) x2, dot);
                            dot = xe::dp4a((int) wq8[cur][r].w(), (int) x3, dot);
                            acc[r][k] = (float) dot * (wd_f[r] * xd);
                        }
                    }
                }
            } else {
                float w[RPW][16];
#pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    if (inj) {
#pragma unroll
                        for (int h2 = 0; h2 < 2; ++h2) {
                            const uint32_t u[4] = {wb[h2].x(), wb[h2].y(), wb[h2].z(), wb[h2].w()};
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                w[r][8 * h2 + 2 * j] = sycl::bit_cast<float>(u[j] << 16);
                                w[r][8 * h2 + 2 * j + 1] = sycl::bit_cast<float>(u[j] & 0xffff0000u);
                            }
                        }
                    } else if constexpr (FMT == HcQuantFmt::Q4_1) {
                        const sycl::half2 hdm = sycl::bit_cast<sycl::half2>(wdm[cur][r]);
                        const float sd = (float) hdm.x(), sm = (float) hdm.y();
                        const uint32_t u0 = wq4[cur][r].x(), u1 = wq4[cur][r].y();
#pragma unroll
                        for (unsigned j = 0; j < 4u; ++j) {
                            w[r][2u * j] = sycl::fma(sd, (float) ((u0 >> (8u * j)) & 0xFu), sm);
                            w[r][2u * j + 1u] = sycl::fma(sd, (float) ((u0 >> (8u * j + 4u)) & 0xFu), sm);
                            w[r][8u + 2u * j] = sycl::fma(sd, (float) ((u1 >> (8u * j)) & 0xFu), sm);
                            w[r][8u + 2u * j + 1u] = sycl::fma(sd, (float) ((u1 >> (8u * j + 4u)) & 0xFu), sm);
                        }
                    } else if constexpr (FMT == HcQuantFmt::Q4_0) {
                        const float sc = (float) sycl::bit_cast<sycl::half>(wd[cur][r]);
                        const uint32_t u0 = wq4[cur][r].x(), u1 = wq4[cur][r].y();
#pragma unroll
                        for (unsigned j = 0; j < 4u; ++j) {
                            w[r][2u * j] = sc * (float) ((int) ((u0 >> (8u * j)) & 0xFu) - 8);
                            w[r][2u * j + 1u] = sc * (float) ((int) ((u0 >> (8u * j + 4u)) & 0xFu) - 8);
                            w[r][8u + 2u * j] = sc * (float) ((int) ((u1 >> (8u * j)) & 0xFu) - 8);
                            w[r][8u + 2u * j + 1u] = sc * (float) ((int) ((u1 >> (8u * j + 4u)) & 0xFu) - 8);
                        }
                    } else if constexpr (FMT == HcQuantFmt::Q5_0) {
                        const float sc = (float) sycl::bit_cast<sycl::half>(wd[cur][r]);
                        const uint32_t u0 = wq4[cur][r].x(), u1 = wq4[cur][r].y();
                        const uint32_t qh = (uint32_t) wqh[cur][r];
#pragma unroll
                        for (unsigned j = 0; j < 4u; ++j) {
                            const int q0 = (int) (((u0 >> (8u * j)) & 0xFu) | (((qh >> (2u * j)) & 1u) << 4u)) - 16;
                            const int q1 = (int) (((u0 >> (8u * j + 4u)) & 0xFu) | (((qh >> (2u * j + 1u)) & 1u) << 4u)) - 16;
                            const int q2 = (int) (((u1 >> (8u * j)) & 0xFu) | (((qh >> (8u + 2u * j)) & 1u) << 4u)) - 16;
                            const int q3 = (int) (((u1 >> (8u * j + 4u)) & 0xFu) | (((qh >> (8u + 2u * j + 1u)) & 1u) << 4u)) - 16;
                            w[r][2u * j] = sc * (float) q0;
                            w[r][2u * j + 1u] = sc * (float) q1;
                            w[r][8u + 2u * j] = sc * (float) q2;
                            w[r][8u + 2u * j + 1u] = sc * (float) q3;
                        }
                    } else {   // Q6_0
                        const float sc = (float) sycl::bit_cast<sycl::half>(wd[cur][r]);
                        const uint32_t u0 = wq4[cur][r].x(), u1 = wq4[cur][r].y();
                        const uint32_t qh = wqh6[cur][r];
#pragma unroll
                        for (unsigned j = 0; j < 4u; ++j) {
                            const int q0 = (int) (((u0 >> (8u * j)) & 0xFu) | (((qh >> (4u * j)) & 3u) << 4u)) - 32;
                            const int q1 = (int) (((u0 >> (8u * j + 4u)) & 0xFu) | (((qh >> (4u * j + 2u)) & 3u) << 4u)) - 32;
                            const int q2 = (int) (((u1 >> (8u * j)) & 0xFu) | (((qh >> (16u + 4u * j)) & 3u) << 4u)) - 32;
                            const int q3 = (int) (((u1 >> (8u * j + 4u)) & 0xFu) | (((qh >> (16u + 4u * j + 2u)) & 3u) << 4u)) - 32;
                            w[r][2u * j] = sc * (float) q0;
                            w[r][2u * j + 1u] = sc * (float) q1;
                            w[r][8u + 2u * j] = sc * (float) q2;
                            w[r][8u + 2u * j + 1u] = sc * (float) q3;
                        }
                    }
                }
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    float x[16];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float4 v = xs[k * V2_KC / 4 + j * 32 + lane];
                        const size_t x0 = static_cast<size_t>(j) * 4u;
                        x[x0] = v.x(); x[x0 + 1] = v.y(); x[x0 + 2] = v.z(); x[x0 + 3] = v.w();
                    }
#pragma unroll
                    for (int r = 0; r < RPW; ++r) {
                        float sum = 0.0f;
#pragma unroll
                        for (int j = 0; j < 16; ++j) sum = sycl::fma(w[r][j], x[j], sum);
                        acc[r][k] = sum;
                    }
                }
            }
            constexpr int P = RPW * T <= 4 ? 4 : RPW * T <= 8 ? 8 : 16;
            constexpr int LP = P == 4 ? 2 : P == 8 ? 3 : 4;
            static_assert(RPW * T <= 16, "16 values a sub-group at most");
            float v[P];
#pragma unroll
            for (int i = 0; i < P; ++i) v[i] = i < RPW * T ? acc[i / T][i % T] : 0.0f;
#pragma unroll
            for (int o = 16, cnt = P; o > 0; o >>= 1) {
                if (cnt > 1) {
                    const bool upper = (lane & o) != 0;
#pragma unroll
                    for (int i = 0; i < cnt / 2; ++i) {
                        const float a = v[i], b = v[cnt / 2 + i];
                        const float keep = upper ? b : a;
                        const float send = upper ? a : b;
                        v[i] = keep + strata_shfl_xor(sg, send, o);
                    }
                    cnt /= 2;
                } else {
                    v[0] += strata_shfl_xor(sg, v[0], o);
                }
            }
            const int idx = lane >> (5 - LP), r = idx / T, k = idx - r * T;
            if ((lane & ((1 << (5 - LP)) - 1)) == 0 && idx < RPW * T && r < nrows) {
                const int prow = inj ? LR + warp : row0 + r;
                part[((size_t) k * V2_NKC + kc) * PR + prow] = v[0];
            }
        }
    }
    sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
    sycl::group_barrier(it.get_group());
    if (t == 0) {
        sycl::atomic_ref<uint32_t, sycl::memory_order::acq_rel, sycl::memory_scope::device,
                         sycl::access::address_space::global_space> tk(tickets[blk]);
        last[0] = tk.fetch_add(1u) == (uint32_t) (V2_NKC - 1) ? 1 : 0;
    }
    sycl::group_barrier(it.get_group());
    if (!last[0]) return;
    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);
    const int rows = inj ? (wi != nullptr ? HC : 0) : GPS * WARPS * RPW;
    const int r0 = inj ? LR : blk * GPS * WARPS * RPW;
    for (int i = t; i < T * rows; i += THREADS) {
        const int k = i / rows, r = r0 + (i - k * rows);
        float sum = 0.0f;
        for (int j = 0; j < V2_NKC; ++j) sum += part[((size_t) k * V2_NKC + j) * PR + r];
        if (r < LR) {
            const float x = sum / (float) HC;
            sum = x / (1.0f + sycl::exp(-x));
        }
        low[(size_t) k * PR + r] = sum;
    }
    if (t == 0) tickets[blk] = 0u;
    done();
}

template <int N, int LR, int T, HcQuantFmt FMT, class Wait>
inline void v2_up(const sycl::nd_item<1>& it, int grp, const TokArgs& tok, const GrMulti& m,
                  const sycl::local_accessor<float4, 1>& lo, const sycl::local_accessor<uint32_t, 1>& lo_q,
                  const sycl::local_accessor<float, 1>& lo_d, const sycl::local_accessor<float, 1>& g,
                  const float* low, const float* xw, Wait wait) {
    constexpr int D = N * HC;
    constexpr int PR = LR + HC;
    constexpr int UP_ST = (LR + 127) / 128;
    constexpr size_t Q8_ROW_U = (size_t) LR / 32 * 34;
    constexpr size_t ROW_U = FMT == HcQuantFmt::Q4_1   ? (size_t) LR / 32 * 20
                             : FMT == HcQuantFmt::Q4_0 ? (size_t) LR / 32 * 18
                             : FMT == HcQuantFmt::Q5_0 ? (size_t) LR / 32 * 22
                             : FMT == HcQuantFmt::Q6_0 ? (size_t) LR / 32 * 26
                                                       : Q8_ROW_U;
    const sycl::sub_group sg = it.get_sub_group();
    const int t = (int) it.get_local_id(0);
    const int d0 = grp * UPM_COLS;
    const int j = t & 7, g8 = t >> 3;
    struct Empty {};
    std::conditional_t<FMT == HcQuantFmt::Q8_0, uint32_t, Empty> wq8[2][4][UP_ST];
    std::conditional_t<FMT != HcQuantFmt::Q8_0, uint32_t, Empty> wq4[2][2][UP_ST];
    std::conditional_t<FMT == HcQuantFmt::Q5_0, uint16_t, Empty> wqh[2][UP_ST];
    std::conditional_t<FMT == HcQuantFmt::Q6_0, uint32_t, Empty> wqh6[2][UP_ST];
    std::conditional_t<FMT != HcQuantFmt::Q4_1, uint16_t, Empty> wd[2][4][UP_ST];
    std::conditional_t<FMT == HcQuantFmt::Q4_1, uint32_t, Empty> wdm[2][4][UP_ST];
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int r = g8 + 32 * p, c = r / UPM_COLS, dd = r - c * UPM_COLS, i = c * N + d0 + dd;
        const uint8_t* qrow = m.a[0].q8_up + (size_t) i * ROW_U;
#pragma unroll
        for (int st = 0; st < UP_ST; ++st) {
            if constexpr (FMT == HcQuantFmt::Q5_0) wqh[p][st] = 0u;
            if constexpr (FMT == HcQuantFmt::Q6_0) wqh6[p][st] = 0u;
#pragma unroll
            for (int qq2 = 0; qq2 < 2; ++qq2) {
                const int v0 = 4 * (j + 8 * (2 * qq2)) + 128 * st;
                const int v1 = 4 * (j + 8 * (2 * qq2 + 1)) + 128 * st;
                if constexpr (FMT == HcQuantFmt::Q8_0) {
                    const uint16_t* drow = reinterpret_cast<const uint16_t*>(qrow + LR);
                    wq8[p][2 * qq2][st] = v0 < LR ? *reinterpret_cast<const uint32_t*>(qrow + v0) : 0u;
                    wq8[p][2 * qq2 + 1][st] = v1 < LR ? *reinterpret_cast<const uint32_t*>(qrow + v1) : 0u;
                    wd[p][2 * qq2][st] = v0 < LR ? drow[v0 / 32] : (uint16_t) 0;
                    wd[p][2 * qq2 + 1][st] = v1 < LR ? drow[v1 / 32] : (uint16_t) 0;
                } else if constexpr (FMT == HcQuantFmt::Q4_1) {
                    const uint32_t* dmrow = reinterpret_cast<const uint32_t*>(qrow + LR / 2);
                    const uint32_t q0v = v0 < LR ? (uint32_t) *reinterpret_cast<const uint16_t*>(qrow + v0 / 2) : 0u;
                    const uint32_t q1v = v1 < LR ? (uint32_t) *reinterpret_cast<const uint16_t*>(qrow + v1 / 2) : 0u;
                    wq4[p][qq2][st] = q0v | (q1v << 16u);
                    wdm[p][2 * qq2][st] = v0 < LR ? dmrow[v0 / 32] : 0u;
                    wdm[p][2 * qq2 + 1][st] = v1 < LR ? dmrow[v1 / 32] : 0u;
                } else if constexpr (FMT == HcQuantFmt::Q4_0) {
                    const uint16_t* drow = reinterpret_cast<const uint16_t*>(qrow + LR / 2);
                    const uint32_t q0v = v0 < LR ? (uint32_t) *reinterpret_cast<const uint16_t*>(qrow + v0 / 2) : 0u;
                    const uint32_t q1v = v1 < LR ? (uint32_t) *reinterpret_cast<const uint16_t*>(qrow + v1 / 2) : 0u;
                    wq4[p][qq2][st] = q0v | (q1v << 16u);
                    wd[p][2 * qq2][st] = v0 < LR ? drow[v0 / 32] : (uint16_t) 0;
                    wd[p][2 * qq2 + 1][st] = v1 < LR ? drow[v1 / 32] : (uint16_t) 0;
                } else if constexpr (FMT == HcQuantFmt::Q5_0) {
                    const uint8_t* qhrow = qrow + LR / 2;
                    const uint16_t* drow = reinterpret_cast<const uint16_t*>(qrow + LR / 2 + LR / 8);
                    const uint32_t q0v = v0 < LR ? (uint32_t) *reinterpret_cast<const uint16_t*>(qrow + v0 / 2) : 0u;
                    const uint32_t q1v = v1 < LR ? (uint32_t) *reinterpret_cast<const uint16_t*>(qrow + v1 / 2) : 0u;
                    wq4[p][qq2][st] = q0v | (q1v << 16u);
                    const uint32_t h0v = v0 < LR ? (((uint32_t) qhrow[v0 / 8] >> ((uint32_t) v0 & 4u)) & 0xFu) : 0u;
                    const uint32_t h1v = v1 < LR ? (((uint32_t) qhrow[v1 / 8] >> ((uint32_t) v1 & 4u)) & 0xFu) : 0u;
                    wqh[p][st] |= (uint16_t) ((h0v << (8u * (uint32_t) qq2)) | (h1v << (8u * (uint32_t) qq2 + 4u)));
                    wd[p][2 * qq2][st] = v0 < LR ? drow[v0 / 32] : (uint16_t) 0;
                    wd[p][2 * qq2 + 1][st] = v1 < LR ? drow[v1 / 32] : (uint16_t) 0;
                } else {   // Q6_0
                    const uint8_t* qhrow = qrow + LR / 2;
                    const uint16_t* drow = reinterpret_cast<const uint16_t*>(qrow + LR / 2 + LR / 4);
                    const uint32_t q0v = v0 < LR ? (uint32_t) *reinterpret_cast<const uint16_t*>(qrow + v0 / 2) : 0u;
                    const uint32_t q1v = v1 < LR ? (uint32_t) *reinterpret_cast<const uint16_t*>(qrow + v1 / 2) : 0u;
                    wq4[p][qq2][st] = q0v | (q1v << 16u);
                    const uint32_t h0v = v0 < LR ? (uint32_t) qhrow[v0 / 4] : 0u;
                    const uint32_t h1v = v1 < LR ? (uint32_t) qhrow[v1 / 4] : 0u;
                    wqh6[p][st] |= (h0v << (16u * (uint32_t) qq2)) | (h1v << (16u * (uint32_t) qq2 + 8u));
                    wd[p][2 * qq2][st] = v0 < LR ? drow[v0 / 32] : (uint16_t) 0;
                    wd[p][2 * qq2 + 1][st] = v1 < LR ? drow[v1 / 32] : (uint16_t) 0;
                }
            }
        }
    }
    wait();
    if constexpr (FMT == HcQuantFmt::Q8_0) {
        constexpr int NB_LR = LR / 32;
        const int warp = (int) sg.get_group_linear_id(), lane = (int) sg.get_local_linear_id();
        for (int b = warp; b < T * NB_LR; b += WARPS) {
            const int k = b / NB_LR, blk32 = b - k * NB_LR;
            const float x = low[(size_t) k * PR + (size_t) blk32 * 32 + lane];
            float am = sycl::fabs(x);
            for (int o = 16; o > 0; o >>= 1) am = sycl::fmax(am, strata_shfl_xor(sg, am, o));
            const float d = am / 127.0f;
            const float id = d > 0.0f ? 1.0f / d : 0.0f;
            int qv = d > 0.0f ? (int) sycl::rint(x * id) : 0;
            qv = qv < -127 ? -127 : (qv > 127 ? 127 : qv);
            const uint32_t b0 = (uint32_t) (uint8_t) (int8_t) qv;
            const uint32_t b1 = (uint32_t) (uint8_t) (int8_t) sycl::shift_group_left(sg, qv, 1);
            const uint32_t b2 = (uint32_t) (uint8_t) (int8_t) sycl::shift_group_left(sg, qv, 2);
            const uint32_t b3 = (uint32_t) (uint8_t) (int8_t) sycl::shift_group_left(sg, qv, 3);
            if ((lane & 3) == 0)
                lo_q[(size_t) b * 8 + (size_t) (lane >> 2)] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            if (lane == 0) lo_d[b] = d;
        }
    } else {
        for (int i = t; i < T * LR / 4; i += THREADS) {
            const int k = i / (LR / 4);
            lo[i] = load4(low + (size_t) k * PR + (size_t) 4 * (size_t) (i - k * (LR / 4)));
        }
    }
    if (grp == 0 && t < T * HC && m.a[0].w_inject != nullptr)
        tok(m, t / HC).inject_out[t % HC] = low[(size_t) (t / HC) * PR + LR + t % HC];
    sycl::group_barrier(it.get_group());
    float xv[2], mine[2];
    int gi[2];
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int r = g8 + 32 * p, c = r / UPM_COLS, dd = r - c * UPM_COLS, i = c * N + d0 + dd;
        xv[p] = j < T ? xw[(size_t) j * D + i] : 0.0f;
        mine[p] = 0.0f;
        gi[p] = (j * HC + c) * UPM_COLS + dd;
    }
    if constexpr (FMT == HcQuantFmt::Q8_0) {
        constexpr int NB_LR = LR / 32;
#pragma unroll
        for (int k = 0; k < T; ++k) {
            uint32_t xq_v[4][UP_ST];
            float xd_v[4][UP_ST];
#pragma unroll
            for (int qq = 0; qq < 4; ++qq)
#pragma unroll
                for (int st = 0; st < UP_ST; ++st) {
                    const int v = 4 * (j + 8 * qq) + 128 * st;
                    if (v < LR) {
                        xq_v[qq][st] = lo_q[k * (LR / 4) + v / 4];
                        xd_v[qq][st] = lo_d[k * NB_LR + v / 32];
                    }
                }
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                float aq[4];
#pragma unroll
                for (int qq = 0; qq < 4; ++qq) {
                    float acc = 0.0f;
#pragma unroll
                    for (int st = 0; st < UP_ST; ++st) {
                        const int v = 4 * (j + 8 * qq) + 128 * st;
                        if (v < LR) {
                            const int dot = xe::dp4a((int) wq8[p][qq][st], (int) xq_v[qq][st], 0);
                            const float sc = (float) sycl::bit_cast<sycl::half>(wd[p][qq][st]) * xd_v[qq][st];
                            acc = sycl::fma((float) dot, sc, acc);
                        }
                    }
                    aq[qq] = acc;
                }
                float sum = (aq[0] + aq[2]) + (aq[1] + aq[3]);
                for (unsigned o = 4u; o > 0u; o >>= 1u) sum += strata_shfl_xor(sg, sum, (int) o);
                if (j == k) mine[p] = sum;
            }
        }
    } else if constexpr (FMT == HcQuantFmt::Q4_1) {
#pragma nounroll
        for (int k = 0; k < T; ++k) {
            float aq[2][4];
#pragma unroll
            for (int qq = 0; qq < 4; ++qq) {
                float4 xl[UP_ST];
#pragma unroll
                for (int st = 0; st < UP_ST; ++st) {
                    const int v = 4 * (j + 8 * qq) + 128 * st;
                    if (v < LR) xl[st] = lo[k * LR / 4 + v / 4];
                }
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    float acc = 0.0f;
#pragma unroll
                    for (int st = 0; st < UP_ST; ++st) {
                        const int v = 4 * (j + 8 * qq) + 128 * st;
                        if (v < LR) {
                            const float4 x = xl[st];
                            const sycl::half2 hdm = sycl::bit_cast<sycl::half2>(wdm[p][qq][st]);
                            const uint32_t q = (wq4[p][qq / 2][st] >> (16u * (uint32_t) (qq % 2))) & 0xFFFFu;
                            float d4 = (float) (q & 0xFu) * x.x();
                            d4 = sycl::fma((float) ((q >> 4u) & 0xFu), x.y(), d4);
                            d4 = sycl::fma((float) ((q >> 8u) & 0xFu), x.z(), d4);
                            d4 = sycl::fma((float) ((q >> 12u) & 0xFu), x.w(), d4);
                            const float sx = (x.x() + x.y()) + (x.z() + x.w());
                            acc = sycl::fma((float) hdm.x(), d4, sycl::fma((float) hdm.y(), sx, acc));
                        }
                    }
                    aq[p][qq] = acc;
                }
            }
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                float sum = (aq[p][0] + aq[p][2]) + (aq[p][1] + aq[p][3]);
                for (unsigned o = 4u; o > 0u; o >>= 1u) sum += strata_shfl_xor(sg, sum, (int) o);
                if (j == k) mine[p] = sum;
            }
        }
    } else {
#pragma unroll
        for (int k = 0; k < T; ++k) {
            float4 xl[4][UP_ST];
#pragma unroll
            for (int qq = 0; qq < 4; ++qq)
#pragma unroll
                for (int st = 0; st < UP_ST; ++st) {
                    const int v = 4 * (j + 8 * qq) + 128 * st;
                    if (v < LR) xl[qq][st] = lo[k * LR / 4 + v / 4];
                }
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                float aq[4];
#pragma unroll
                for (int qq = 0; qq < 4; ++qq) {
                    float acc = 0.0f;
#pragma unroll
                    for (int st = 0; st < UP_ST; ++st) {
                        const int v = 4 * (j + 8 * qq) + 128 * st;
                        if (v < LR) {
                            const float4 x = xl[qq][st];
                            if constexpr (FMT == HcQuantFmt::Q8_0) {
                                const float4 w = q8_four(wq8[p][qq][st], wd[p][qq][st]);
                                acc = sycl::fma(w.x(), x.x(), acc); acc = sycl::fma(w.y(), x.y(), acc);
                                acc = sycl::fma(w.z(), x.z(), acc); acc = sycl::fma(w.w(), x.w(), acc);
                            } else if constexpr (FMT == HcQuantFmt::Q4_0) {
                                const float s = (float) sycl::bit_cast<sycl::half>(wd[p][qq][st]);
                                const uint32_t q = (wq4[p][qq / 2][st] >> (16u * (uint32_t) (qq % 2))) & 0xFFFFu;
                                float d4 = (float) ((int) (q & 0xFu) - 8) * x.x();
                                d4 = sycl::fma((float) ((int) ((q >> 4u) & 0xFu) - 8), x.y(), d4);
                                d4 = sycl::fma((float) ((int) ((q >> 8u) & 0xFu) - 8), x.z(), d4);
                                d4 = sycl::fma((float) ((int) ((q >> 12u) & 0xFu) - 8), x.w(), d4);
                                acc = sycl::fma(s, d4, acc);
                            } else if constexpr (FMT == HcQuantFmt::Q5_0) {
                                const float s = (float) sycl::bit_cast<sycl::half>(wd[p][qq][st]);
                                const uint32_t q = (wq4[p][qq / 2][st] >> (16u * (uint32_t) (qq % 2))) & 0xFFFFu;
                                const uint32_t h4 = ((uint32_t) wqh[p][st] >> (4u * (uint32_t) qq)) & 0xFu;
                                float d4 = (float) ((int) ((q & 0xFu) | ((h4 & 1u) << 4u)) - 16) * x.x();
                                d4 = sycl::fma((float) ((int) (((q >> 4u) & 0xFu) | (((h4 >> 1u) & 1u) << 4u)) - 16), x.y(), d4);
                                d4 = sycl::fma((float) ((int) (((q >> 8u) & 0xFu) | (((h4 >> 2u) & 1u) << 4u)) - 16), x.z(), d4);
                                d4 = sycl::fma((float) ((int) (((q >> 12u) & 0xFu) | (((h4 >> 3u) & 1u) << 4u)) - 16), x.w(), d4);
                                acc = sycl::fma(s, d4, acc);
                            } else {   // Q6_0
                                const float s = (float) sycl::bit_cast<sycl::half>(wd[p][qq][st]);
                                const uint32_t q = (wq4[p][qq / 2][st] >> (16u * (uint32_t) (qq % 2))) & 0xFFFFu;
                                const uint32_t h8 = (wqh6[p][st] >> (8u * (uint32_t) qq)) & 0xFFu;
                                float d4 = (float) ((int) ((q & 0xFu) | ((h8 & 3u) << 4u)) - 32) * x.x();
                                d4 = sycl::fma((float) ((int) (((q >> 4u) & 0xFu) | (((h8 >> 2u) & 3u) << 4u)) - 32), x.y(), d4);
                                d4 = sycl::fma((float) ((int) (((q >> 8u) & 0xFu) | (((h8 >> 4u) & 3u) << 4u)) - 32), x.z(), d4);
                                d4 = sycl::fma((float) ((int) (((q >> 12u) & 0xFu) | (((h8 >> 6u) & 3u) << 4u)) - 32), x.w(), d4);
                                acc = sycl::fma(s, d4, acc);
                            }
                        }
                    }
                    aq[qq] = acc;
                }
                float sum = (aq[0] + aq[2]) + (aq[1] + aq[3]);
                for (unsigned o = 4u; o > 0u; o >>= 1u) sum += strata_shfl_xor(sg, sum, (int) o);
                if (j == k) mine[p] = sum;
            }
        }
    }
    if (j < T) {
        g[gi[0]] = xv[0] * sigmoidf_(mine[0]);
        g[gi[1]] = xv[1] * sigmoidf_(mine[1]);
    }
    sycl::group_barrier(it.get_group());
    for (int i = t; i < T * UPM_COLS; i += THREADS) {
        const int k = i / UPM_COLS, col = i - k * UPM_COLS;
        float sum = 0.0f;
        for (int c = 0; c < HC; ++c) sum += g[(k * HC + c) * UPM_COLS + col];
        tok(m, k).mixed[d0 + col] = sum / (float) HC;
    }
}

template <int N, int LR, int T, HcQuantFmt FMT>
sycl::event gr_read_v2(sycl::queue& q, const GrMulti& m, float* scratch) {
    constexpr int D = N * HC;
    constexpr int PR = LR + HC;
    constexpr int V2_NKC = D / V2_KC;
    constexpr int UPM_BLOCKS = N / UPM_COLS;
    float* part = scratch;
    uint32_t* tickets = reinterpret_cast<uint32_t*>(scratch + (size_t) T * V2_NKC * PR);
    float* ws = v2_work(q);
    float* xw = ws;
    float* low = ws + kMaxV2WsLo;
    const uint8_t* qd = m.a[0].q8_down;
    const uint16_t* wi = m.a[0].w_inject;
    constexpr bool kV2Q8 = (FMT == HcQuantFmt::Q8_0);
    if (hc_fuse_on()) {
        constexpr int NNORM = T * HC, NDOWN = (v2_nb<LR, T>() + 1) * V2_NKC, NUP = UPM_BLOCKS;
        uint32_t* sync = reinterpret_cast<uint32_t*>(ws + kMaxV2Ws);
        return q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> red(sycl::range<1>(WARPS + 1), h);
            sycl::local_accessor<float4, 1> xs(sycl::range<1>(kV2Q8 ? 1 : (size_t) T * V2_KC / 4), h);
            sycl::local_accessor<uint32_t, 1> xs_q(sycl::range<1>(kV2Q8 ? (size_t) T * V2_KC / 4 : 1), h);
            sycl::local_accessor<float, 1> xs_d(sycl::range<1>(kV2Q8 ? (size_t) T * (V2_KC / 32) : 1), h);
            sycl::local_accessor<int, 1> last(sycl::range<1>(1), h);
            sycl::local_accessor<float4, 1> lo(sycl::range<1>(kV2Q8 ? 1 : (size_t) T * LR / 4), h);
            sycl::local_accessor<uint32_t, 1> lo_q(sycl::range<1>(kV2Q8 ? (size_t) T * LR / 4 : 1), h);
            sycl::local_accessor<float, 1> lo_d(sycl::range<1>(kV2Q8 ? (size_t) T * (LR / 32) : 1), h);
            sycl::local_accessor<float, 1> g(sycl::range<1>((size_t) T * HC * UPM_COLS), h);
            const TokArgs tok(h);
            h.parallel_for(sycl::nd_range<1>((size_t) (NNORM + NDOWN + NUP) * THREADS, THREADS),
                           [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(THREADS), sycl::reqd_sub_group_size(WARP)]] {
                using Counter = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                                 sycl::access::address_space::global_space>;
                const int grp = (int) it.get_group(0), t = (int) it.get_local_id(0);
                const auto wait = [&](uint32_t* c, uint32_t n) {
                    if (t == 0) {
                        Counter cn(*c);
                        while (cn.load() < n) v2_pause();
                    }
                    sycl::group_barrier(it.get_group());
                    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);
                };
                const auto signal = [&](uint32_t* c) {
                    sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
                    sycl::group_barrier(it.get_group());
                    if (t == 0) Counter(*c).fetch_add(1u);
                };
                if (grp < NNORM) {
                    tok.template stage<1, T>(m, it);
                    v2_norm<N, LR, T>(it, grp, tok, m, red, tickets, xw);
                    signal(sync);
                } else if (grp < NNORM + NDOWN) {
                    const int dg = grp - NNORM;
                    v2_down<N, LR, T, FMT>(it, dg / V2_NKC, dg % V2_NKC, xs, xs_q, xs_d, last, qd, wi, xw, part,
                                           tickets, low, [&] { wait(sync, (uint32_t) NNORM); },
                                           [&] { signal(sync + 1); });
                } else {
                    v2_up<N, LR, T, FMT>(it, grp - NNORM - NDOWN, tok, m, lo, lo_q, lo_d, g, low, xw, [&] {
                        tok.template fill<1, T>(m, it);
                        if (t == 0) {
                            Counter cn(sync[1]);
                            while (cn.load() < (uint32_t) (v2_nb<LR, T>() + 1)) v2_pause();
                            if (Counter(sync[2]).fetch_add(1u) == (uint32_t) (NUP - 1)) {
                                Counter(sync[0]).store(0u);
                                Counter(sync[1]).store(0u);
                                Counter(sync[2]).store(0u);
                            }
                        }
                        sycl::group_barrier(it.get_group());
                        sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);
                    });
                }
            });
        });
    }
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> red(sycl::range<1>(WARPS + 1), h);
        const TokArgs tok(h);
        h.parallel_for(sycl::nd_range<1>((size_t) T * HC * THREADS, THREADS),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(THREADS), sycl::reqd_sub_group_size(WARP)]] {
            tok.template stage<1, T>(m, it);
            v2_norm<N, LR, T>(it, (int) it.get_group(0), tok, m, red, tickets, xw);
        });
    });
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float4, 1> xs(sycl::range<1>(kV2Q8 ? 1 : (size_t) T * V2_KC / 4), h);
        sycl::local_accessor<uint32_t, 1> xs_q(sycl::range<1>(kV2Q8 ? (size_t) T * V2_KC / 4 : 1), h);
        sycl::local_accessor<float, 1> xs_d(sycl::range<1>(kV2Q8 ? (size_t) T * (V2_KC / 32) : 1), h);
        sycl::local_accessor<int, 1> last(sycl::range<1>(1), h);
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t) (v2_nb<LR, T>() + 1) * THREADS, V2_NKC),
                                         sycl::range<2>(THREADS, 1)),
                       [=](sycl::nd_item<2> it) [[sycl::reqd_work_group_size(THREADS, 1), sycl::reqd_sub_group_size(WARP)]] {
            v2_down<N, LR, T, FMT>(it, (int) it.get_group(0), (int) it.get_group(1), xs, xs_q, xs_d, last, qd, wi, xw,
                                   part, tickets, low, [] {}, [] {});
        });
    });
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float4, 1> lo(sycl::range<1>(kV2Q8 ? 1 : (size_t) T * LR / 4), h);
        sycl::local_accessor<uint32_t, 1> lo_q(sycl::range<1>(kV2Q8 ? (size_t) T * LR / 4 : 1), h);
        sycl::local_accessor<float, 1> lo_d(sycl::range<1>(kV2Q8 ? (size_t) T * (LR / 32) : 1), h);
        sycl::local_accessor<float, 1> g(sycl::range<1>((size_t) T * HC * UPM_COLS), h);
        const TokArgs tok(h);
        h.parallel_for(sycl::nd_range<1>((size_t) UPM_BLOCKS * THREADS, THREADS),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(THREADS), sycl::reqd_sub_group_size(WARP)]] {
            tok.template stage<1, T>(m, it);
            v2_up<N, LR, T, FMT>(it, (int) it.get_group(0), tok, m, lo, lo_q, lo_d, g, low, xw, [] {});
        });
    });
}

template <int N, int LR, int T>
sycl::event gr_read_v2_fmt(sycl::queue& q, const GrMulti& m, float* scratch, HcQuantFmt fmt) {
    switch (fmt) {
        case HcQuantFmt::Q4_1: return gr_read_v2<N, LR, T, HcQuantFmt::Q4_1>(q, m, scratch);
        case HcQuantFmt::Q4_0: return gr_read_v2<N, LR, T, HcQuantFmt::Q4_0>(q, m, scratch);
        case HcQuantFmt::Q5_0: return gr_read_v2<N, LR, T, HcQuantFmt::Q5_0>(q, m, scratch);
        case HcQuantFmt::Q6_0: return gr_read_v2<N, LR, T, HcQuantFmt::Q6_0>(q, m, scratch);
        case HcQuantFmt::Q8_0:
        default:               return gr_read_v2<N, LR, T, HcQuantFmt::Q8_0>(q, m, scratch);
    }
}

template <int N, int LR, int T>
sycl::event gr_read_q8_or_v2(sycl::queue& q, const GrMulti& m, float* xn_scratch, unsigned long long* stamp_buf,
                             int stamp_i0) {
    const auto use_q8 = [&] { return gr_read_q8<N, LR, T>(q, m, xn_scratch, stamp_buf, stamp_i0); };
    const auto use_v2 = [&] {
        auto e = gr_read_v2_fmt<N, LR, T>(q, m, xn_scratch, m.a[0].hc_fmt);
        if (stamp_buf != nullptr) {
            gpu_stamp(stamp_buf, stamp_i0, &q);
            gpu_stamp(stamp_buf, stamp_i0 + 1, &q);
        }
        return e;
    };
    const int mode = hc_v2_mode();
    if (m.a[0].hc_fmt == HcQuantFmt::Q4_1 || m.a[0].hc_fmt == HcQuantFmt::Q4_0) return use_v2();
    if (m.a[0].hc_fmt != HcQuantFmt::Q8_0) return use_q8();
    if (mode == 0 || stamp_buf != nullptr) return use_q8();
    if (mode == 1) return (gpu::is_capturing(&q) && !v2_work_ready(q)) ? use_q8() : use_v2();

    // Auto-select between gr_read_v2 and gr_read_q8 per (device, N, LR, T) via device profiling tags.
    // v2's persistent work-stealing kernel only benefits multi-token windows (T >= 3) on warp-32 GPUs.
    if constexpr (T < 3) return use_q8();
    const auto device = q.get_device();
    if (xe::native_sg_16_or_32(device) != 32) return use_q8();

    struct Sample { sycl::event begin, end; };
    struct Tuning {
        int choice = -1, issued = 0;
        bool loaded = false;
        std::array<Sample, 8> samples;
    };
    struct DeviceTuning { mutable Tuning state; };
    static core::PerDevice<DeviceTuning> per_device;
    static std::mutex mu;
    std::lock_guard guard(mu);
    auto& state = per_device.get(device, [] { return DeviceTuning{}; }).state;
    constexpr auto domain = "gr.read_v2_v2";
    const auto key = [&] { return core::tune_fields({N, LR, T}); };
    if (!state.loaded) {
        state.loaded = true;
        const auto v = core::TuneCache(q).get(domain, key());
        if (v && (*v == "0" || *v == "1")) state.choice = *v == "1";
    }
    const bool capture = gpu::is_capturing(&q);
    if (state.choice >= 0) {
        if (state.choice == 1 && (!capture || v2_work_ready(q))) return use_v2();
        return use_q8();
    }
    if (capture) return use_q8();

    const int i = state.issued;
    if (i < (int) state.samples.size()) {
        namespace sx = sycl::ext::oneapi::experimental;
        try { state.samples[i].begin = sx::submit_profiling_tag(q); }
        catch (const sycl::exception&) { state.choice = 0; state.samples = {}; return use_q8(); }
        auto event = (i & 1) ? use_v2() : use_q8();
        try { state.samples[i].end = sx::submit_profiling_tag(q); ++state.issued; }
        catch (const sycl::exception&) { state.choice = 0; state.samples = {}; }
        return event;
    }
    try {
        for (const auto& sample : state.samples)
            if (sample.end.template get_info<sycl::info::event::command_execution_status>() !=
                sycl::info::event_command_status::complete) return use_q8();
        uint64_t ns[2][3]{};
        for (int j = 2; j < i; ++j) {
            const auto& sample = state.samples[j];
            using Time = sycl::info::event_profiling::command_end;
            const auto begin = sample.begin.template get_profiling_info<Time>(),
                       end = sample.end.template get_profiling_info<Time>();
            if (end <= begin) { state.choice = 0; state.samples = {}; return use_q8(); }
            ns[j & 1][j / 2 - 1] = end - begin;
        }
        for (auto& arm : ns) std::sort(arm, arm + 3);
        state.choice = 100.0 * static_cast<double>(ns[1][1]) < 97.0 * static_cast<double>(ns[0][1]);
        core::TuneCache cache(q);
        cache.put(domain, key(), state.choice ? "1" : "0");
        cache.flush();
    } catch (const sycl::exception&) {
        state.choice = 0;
    }
    state.samples = {};
    return state.choice == 1 ? use_v2() : use_q8();
}

template <int N, int LR>
void fused_gr_read_multi_impl(sycl::queue& q, const GrMulti& m, int n_tok, float* xn_scratch, void* stream,
                              unsigned long long* stamp_buf, int stamp_i0) {
    constexpr int D = N * HC;
    constexpr int DOWN_BLOCKS = LR / WARPS;
    constexpr int UPM_BLOCKS = N / UPM_COLS;
    if (m.a[0].q8_down != nullptr) {   // STRATA_HC_Q8: its partials in the scratch
        constexpr int V2_NKC = D / V2_KC;
        constexpr int PR = LR + HC;
        constexpr int V2_RG_MAX = LR / (WARPS * 2);
        constexpr bool V2_FITS = (size_t) kFusedGrMaxT * V2_NKC * PR + V2_RG_MAX + 1 <= (size_t) kFusedGrMaxT * D;
        if (V2_FITS && m.a[0].q8_mixed == nullptr) {
            const auto e = n_tok == 1   ? gr_read_q8_or_v2<N, LR, 1>(q, m, xn_scratch, stamp_buf, stamp_i0)
                           : n_tok == 2 ? gr_read_q8_or_v2<N, LR, 2>(q, m, xn_scratch, stamp_buf, stamp_i0)
                           : n_tok == 3 ? gr_read_q8_or_v2<N, LR, 3>(q, m, xn_scratch, stamp_buf, stamp_i0)
                           : n_tok == 4 ? gr_read_q8_or_v2<N, LR, 4>(q, m, xn_scratch, stamp_buf, stamp_i0)
                           : n_tok == 5 ? gr_read_q8_or_v2<N, LR, 5>(q, m, xn_scratch, stamp_buf, stamp_i0)
                           : n_tok == 6 ? gr_read_q8_or_v2<N, LR, 6>(q, m, xn_scratch, stamp_buf, stamp_i0)
                           : n_tok == 7 ? gr_read_q8_or_v2<N, LR, 7>(q, m, xn_scratch, stamp_buf, stamp_i0)
                                        : gr_read_q8_or_v2<N, LR, 8>(q, m, xn_scratch, stamp_buf, stamp_i0);
            if (!stream) core::Runtime::get().wait(e, "fused_gr_read_multi");
            return;
        }
        const auto e = n_tok == 1   ? gr_read_q8<N, LR, 1>(q, m, xn_scratch, stamp_buf, stamp_i0)
                       : n_tok == 2 ? gr_read_q8<N, LR, 2>(q, m, xn_scratch, stamp_buf, stamp_i0)
                       : n_tok == 3 ? gr_read_q8<N, LR, 3>(q, m, xn_scratch, stamp_buf, stamp_i0)
                       : n_tok == 4 ? gr_read_q8<N, LR, 4>(q, m, xn_scratch, stamp_buf, stamp_i0)
                       : n_tok == 5 ? gr_read_q8<N, LR, 5>(q, m, xn_scratch, stamp_buf, stamp_i0)
                       : n_tok == 6 ? gr_read_q8<N, LR, 6>(q, m, xn_scratch, stamp_buf, stamp_i0)
                       : n_tok == 7 ? gr_read_q8<N, LR, 7>(q, m, xn_scratch, stamp_buf, stamp_i0)
                                    : gr_read_q8<N, LR, 8>(q, m, xn_scratch, stamp_buf, stamp_i0);
        if (!stream) core::Runtime::get().wait(e, "fused_gr_read_multi");
        return;
    }

    const bool fast = gr_fast(q);
    static const bool split = [] {
        const char* v = strata::env_get("HC_SPLIT");
        return v == nullptr || std::strtol(v, nullptr, 10) != 0;
    }();
    if (split) {
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> part(sycl::range<1>(WARPS), h);
            sycl::local_accessor<float, 1> s_rs(sycl::range<1>(1), h);
            const TokArgs tok(h);
            h.parallel_for(sycl::nd_range<1>((size_t) n_tok * HC * THREADS, THREADS),
                           [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(THREADS), sycl::reqd_sub_group_size(WARP)]] {
                tok.stage(m, it);
                const sycl::sub_group sg = it.get_sub_group();
                const int k = (int) it.get_group(0) / HC, c = (int) it.get_group(0) % HC;
                const int t = (int) it.get_local_id(0), lane = (int) sg.get_local_linear_id();
                const int warp = (int) sg.get_group_linear_id();
                const auto& a = tok(m, k);
                float* xn = m.xn + (size_t) k * D;
                const float gw = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
                float ss = 0.0f;
                for (int i = t * 4; i < D; i += THREADS * 4) {
                    if (i / N != c) continue;
                    const int d = i - c * N;
                    float4 r = load4(a.R + i);
                    if (a.apply) {
                        const float4 b = load4(a.bo_prev + d);
                        r.x() = sycl::fma(b.x(), gw, r.x()); r.y() = sycl::fma(b.y(), gw, r.y());
                        r.z() = sycl::fma(b.z(), gw, r.z()); r.w() = sycl::fma(b.w(), gw, r.w());
                    }
                    const float4 g = load4(a.w_norm + i);
                    ss += r.x() * r.x() + r.y() * r.y() + r.z() * r.z() + r.w() * r.w();
                    xn[i] = r.x() * g.x(); xn[i + 1] = r.y() * g.y(); xn[i + 2] = r.z() * g.z(); xn[i + 3] = r.w() * g.w();
                }
                const float v = warp_sum(sg, ss);
                if (lane == 0) part[warp] = v;
                sycl::group_barrier(it.get_group());
                if (t == 0) {
                    float sum = 0.0f;
                    for (int w = 0; w < WARPS; ++w) sum += part[w];
                    s_rs[0] = sycl::rsqrt(sum / (float) N + a.eps);
                    a.rs[c] = s_rs[0];
                }
                sycl::group_barrier(it.get_group());
                const float rs = s_rs[0];
                for (int i = c * N + t; i < (c + 1) * N; i += THREADS) xn[i] *= rs;
            });
        });
    } else if (fast) {
        constexpr int NQ = D / (THREADS * 4);
        static_assert(D % (THREADS * 4) == 0, "whole float4 a work-item");
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> part(sycl::range<1>((size_t) WARPS * HC), h);
            sycl::local_accessor<float, 1> s_rs(sycl::range<1>(HC), h);
            const TokArgs tok(h);
            h.parallel_for(sycl::nd_range<1>((size_t) n_tok * THREADS, THREADS),
                           [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(THREADS), sycl::reqd_sub_group_size(WARP)]] {
                tok.stage(m, it);
                const sycl::sub_group sg = it.get_sub_group();
                const int t = (int) it.get_local_id(0), lane = (int) sg.get_local_linear_id();
                const int warp = (int) sg.get_group_linear_id();
                const size_t k = it.get_group(0);
                const auto& a = tok(m, (int) k);
                float* xn = m.xn + k * D;
                float gw[HC];
                for (int c = 0; c < HC; ++c) gw[c] = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
                float4 r[NQ], g[NQ];
#pragma unroll
                for (int j = 0; j < NQ; ++j) {
                    const int i = t * 4 + j * THREADS * 4;
                    r[j] = load4(a.R + i);
                    g[j] = load4(a.w_norm + i);
                }
                if (a.apply) {
#pragma unroll
                    for (int j = 0; j < NQ; ++j) {
                        const int i = t * 4 + j * THREADS * 4, c = i / N, d = i - c * N;
                        const float4 b = load4(a.bo_prev + d);
                        r[j].x() = sycl::fma(b.x(), gw[c], r[j].x()); r[j].y() = sycl::fma(b.y(), gw[c], r[j].y());
                        r[j].z() = sycl::fma(b.z(), gw[c], r[j].z()); r[j].w() = sycl::fma(b.w(), gw[c], r[j].w());
                    }
                }
                float ss[HC] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int j = 0; j < NQ; ++j) {
                    const int c = (t * 4 + j * THREADS * 4) / N;
                    const float sq = r[j].x() * r[j].x() + r[j].y() * r[j].y() + r[j].z() * r[j].z() + r[j].w() * r[j].w();
                    for (int cc = 0; cc < HC; ++cc) if (cc == c) ss[cc] += sq;
                    r[j] = float4(r[j].x() * g[j].x(), r[j].y() * g[j].y(), r[j].z() * g[j].z(), r[j].w() * g[j].w());
                }
                for (int c = 0; c < HC; ++c) {
                    const float v = warp_sum(sg, ss[c]);
                    if (lane == 0) part[warp * HC + c] = v;
                }
                sycl::group_barrier(it.get_group());
                if (t < HC) {
                    float s = 0.0f;
                    for (int w = 0; w < WARPS; ++w) s += part[w * HC + t];
                    s_rs[t] = sycl::rsqrt(s / (float) N + a.eps);
                    a.rs[t] = s_rs[t];
                }
                sycl::group_barrier(it.get_group());
#pragma unroll
                for (int j = 0; j < NQ; ++j) {
                    const int i = t * 4 + j * THREADS * 4;
                    const float sr = s_rs[i / N];
                    xn[i] = r[j].x() * sr; xn[i + 1] = r[j].y() * sr; xn[i + 2] = r[j].z() * sr; xn[i + 3] = r[j].w() * sr;
                }
            });
        });
    } else {
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> part(sycl::range<1>((size_t) WARPS * HC), h);
            sycl::local_accessor<float, 1> s_rs(sycl::range<1>(HC), h);
            const TokArgs tok(h);
            h.parallel_for(sycl::nd_range<1>((size_t) n_tok * THREADS, THREADS),
                           [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(THREADS), sycl::reqd_sub_group_size(WARP)]] {
                tok.stage(m, it);
                const size_t k = it.get_group(0);
                const auto& ak = tok(m, (int) k);
                norm_step<N>(it, ak, m.xn + k * D, part, s_rs, 0, [&](int t, float v) { ak.rs[t] = v; });
            });
        });
    }
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, &q);

    q.submit([&](sycl::handler& h) {
        const TokArgs tok(h);
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t) (DOWN_BLOCKS + 1) * THREADS, (size_t) n_tok),
                                         sycl::range<2>(THREADS, 1)),
                       [=](sycl::nd_item<2> it) [[sycl::reqd_work_group_size(THREADS, 1), sycl::reqd_sub_group_size(WARP)]] {
            tok.stage(m, it);
            const sycl::sub_group sg = it.get_sub_group();
            const int lane = (int) sg.get_local_linear_id(), warp = (int) sg.get_group_linear_id();
            const int k = (int) it.get_group(1);
            const bool inject_block = (int) it.get_group(0) == DOWN_BLOCKS;
            const int row = inject_block ? warp : (int) it.get_group(0) * WARPS + warp;
            if (inject_block && (m.a[0].w_inject == nullptr || warp >= HC)) return;
            const uint16_t* wrow = (inject_block ? m.a[0].w_inject : m.a[0].w_down) + (size_t) row * D;
            const float* x = m.xn + (size_t) k * D;
            float acc = 0.0f;
#pragma unroll 8
            for (int qq = 0; qq < D / 8 / WARP; ++qq) {
                const int j = lane + WARP * qq;
                const uint4 w = load_u4(wrow, (size_t) j);
                const float4 x0 = load4(x + (size_t) j * 8), x1 = load4(x + (size_t) j * 8 + 4);
                const float xv[8] = {x0.x(), x0.y(), x0.z(), x0.w(), x1.x(), x1.y(), x1.z(), x1.w()};
                acc += dot8(w, xv);
            }
            const float sum = warp_sum(sg, acc);
            if (lane != 0) return;
            if (inject_block) {
                tok(m, k).inject_out[row] = sum;
            } else {
                const float v = sum / (float) HC;
                tok(m, k).lo[row] = v / (1.0f + sycl::exp(-v));
            }
        });
    });
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, &q);

    const auto e = fast ? gr_up_fast<N, LR>(q, m) : q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::float4, 1> lo(sycl::range<1>(kFusedGrMaxT * LR / 4), h);
        sycl::local_accessor<float, 1> g(sycl::range<1>((size_t) kFusedGrMaxT * HC * UPM_COLS), h);
        const TokArgs tok(h);
        h.parallel_for(sycl::nd_range<1>((size_t) UPM_BLOCKS * THREADS, THREADS),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(THREADS), sycl::reqd_sub_group_size(WARP)]] {
            tok.stage(m, it);
            const sycl::sub_group sg = it.get_sub_group();
            const int t = (int) it.get_local_id(0), lane = (int) sg.get_local_linear_id(), warp = (int) sg.get_group_linear_id();
            const int T = m.T;
            const int d0 = (int) it.get_group(0) * UPM_COLS;
            for (int k = 0; k < T; ++k) {
                const float* src = tok(m, k).lo;
                for (int j = t; j < LR / 4; j += THREADS) {
                    const float* p = src + (size_t) j * 4;
                    lo[k * LR / 4 + j] = sycl::float4(p[0], p[1], p[2], p[3]);
                }
            }
            sycl::group_barrier(it.get_group());
            const auto& my = tok(m, lane < T ? lane : 0);
            for (int r = warp; r < HC * UPM_COLS; r += WARPS) {
                const int c = r / UPM_COLS, dd = r - c * UPM_COLS, i = c * N + d0 + dd;
                const uint16_t* wrow = m.a[0].w_up + (size_t) i * LR;
                const uint4 wa = load_u4(wrow, (size_t) lane);
                const uint4 wb = lane < LR / 8 - 32 ? load_u4(wrow, 32 + (size_t) lane) : uint4(0, 0, 0, 0);
                float rv = 0.0f, wn = 0.0f, rsc = 0.0f, bo = 0.0f, ip = 0.0f;
                bool apply = false;
                if (lane < T) {
                    rv = my.R[i];
                    wn = my.w_norm[i];
                    rsc = my.rs[c];
                    apply = my.apply;
                    if (apply) { bo = my.bo_prev[d0 + dd]; ip = my.inj_prev[c]; }
                }
                float mine = 0.0f;
#pragma unroll
                for (int k = 0; k < kFusedGrMaxT; ++k) {
                    if (k >= T) break;
                    const sycl::float4 a0 = lo[k * LR / 4 + lane * 2], a1 = lo[k * LR / 4 + lane * 2 + 1];
                    const float xa[8] = {a0.x(), a0.y(), a0.z(), a0.w(), a1.x(), a1.y(), a1.z(), a1.w()};
                    float acc = dot8(wa, xa);
                    if (lane < LR / 8 - 32) {
                        const sycl::float4 b0 = lo[k * LR / 4 + (32 + lane) * 2], b1 = lo[k * LR / 4 + (32 + lane) * 2 + 1];
                        const float xb[8] = {b0.x(), b0.y(), b0.z(), b0.w(), b1.x(), b1.y(), b1.z(), b1.w()};
                        acc += dot8(wb, xb);
                    }
                    acc = warp_sum(sg, acc);
                    if (lane == k) mine = acc;
                }
                if (lane < T) {
                    if (apply) {
                        rv = sycl::fma(bo, 2.0f * sigmoidf_(ip / (float) HC), rv);
                        my.R_out[i] = rv;
                    }
                    const float x = rv * wn * rsc;
                    g[(lane * HC + c) * UPM_COLS + dd] = x * sigmoidf_(mine);
                }
            }
            sycl::group_barrier(it.get_group());
            for (int i = t; i < T * UPM_COLS; i += THREADS) {
                const int k = i / UPM_COLS, col = i - k * UPM_COLS;
                float s = 0.0f;
                for (int c = 0; c < HC; ++c) s += g[(k * HC + c) * UPM_COLS + col];
                tok(m, k).mixed[d0 + col] = s / (float) HC;
            }
        });
    });
    if (!stream) core::Runtime::get().wait(e, "fused_gr_read_multi");
}

template <int N, int LR>
void fused_gr_read_impl(const FusedGrArgs& a, void* stream) {
    constexpr int D = N * HC;
    constexpr int DOWN_BLOCKS = LR / WARPS;
    constexpr int UP_BLOCKS = N / UP_COLS;
    auto& q = queue_for(stream);
    const FusedGrArgs args = a;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> xn(sycl::range<1>(D), h);
        sycl::local_accessor<float, 1> part(sycl::range<1>((size_t) WARPS * HC), h);
        sycl::local_accessor<float, 1> s_rs(sycl::range<1>(HC), h);
        h.parallel_for(sycl::nd_range<1>((size_t) (DOWN_BLOCKS + 1) * THREADS, THREADS),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(THREADS), sycl::reqd_sub_group_size(WARP)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int lane = (int) sg.get_local_linear_id(), warp = (int) sg.get_group_linear_id();
            const bool first = it.get_group(0) == 0;
            float* xnp = &xn[0];
            norm_step<N>(it, args, xnp, part, s_rs, 0, [&](int t, float v) { if (first) args.rs[t] = v; });
            sycl::group_barrier(it.get_group());
            const bool inject_block = (int) it.get_group(0) == DOWN_BLOCKS;
            const int row = inject_block ? warp : (int) it.get_group(0) * WARPS + warp;
            if (inject_block && (args.w_inject == nullptr || warp >= HC)) return;
            const uint16_t* wrow = (inject_block ? args.w_inject : args.w_down) + (size_t) row * D;
            float acc = 0.0f;
            for (int j = lane; j < D / 8; j += 32) {
                float xv[8];
                for (int e2 = 0; e2 < 8; ++e2) xv[e2] = xn[j * 8 + e2];
                acc += dot8(load_u4(wrow, (size_t) j), xv);
            }
            acc = warp_sum(sg, acc);
            if (lane != 0) return;
            if (inject_block) {
                args.inject_out[row] = acc;
            } else {
                const float x = acc / (float) HC;
                args.lo[row] = x / (1.0f + sycl::exp(-x));
            }
        });
    });
    const auto e = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> lo(sycl::range<1>(LR), h);
        sycl::local_accessor<float, 1> g(sycl::range<1>((size_t) HC * UP_COLS), h);
        h.parallel_for(sycl::nd_range<1>((size_t) UP_BLOCKS * THREADS, THREADS),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(THREADS), sycl::reqd_sub_group_size(WARP)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int t = (int) it.get_local_id(0), lane = (int) sg.get_local_linear_id(), warp = (int) sg.get_group_linear_id();
            const int d0 = (int) it.get_group(0) * UP_COLS;
            for (int k = t; k < LR; k += THREADS) lo[k] = args.lo[k];
            sycl::group_barrier(it.get_group());
            for (int r = warp; r < HC * UP_COLS; r += WARPS) {
                const int c = r / UP_COLS, dd = r - c * UP_COLS, i = c * N + d0 + dd;
                const uint16_t* wrow = args.w_up + (size_t) i * LR;
                float xa[8];
                for (int e2 = 0; e2 < 8; ++e2) xa[e2] = lo[lane * 8 + e2];
                float acc = dot8(load_u4(wrow, (size_t) lane), xa);
                if (lane < LR / 8 - 32) {
                    for (int e2 = 0; e2 < 8; ++e2) xa[e2] = lo[(32 + lane) * 8 + e2];
                    acc += dot8(load_u4(wrow, 32 + (size_t) lane), xa);
                }
                acc = warp_sum(sg, acc);
                if (lane == 0) {
                    float rv = args.R[i];
                    if (args.apply) {
                        rv = sycl::fma(args.bo_prev[d0 + dd], 2.0f * sigmoidf_(args.inj_prev[c] / (float) HC), rv);
                        args.R_out[i] = rv;
                    }
                    const float x = rv * args.w_norm[i] * args.rs[c];
                    g[c * UP_COLS + dd] = x * sigmoidf_(acc);
                }
            }
            sycl::group_barrier(it.get_group());
            if (t < UP_COLS) {
                float s = 0.0f;
                for (int c = 0; c < HC; ++c) s += g[c * UP_COLS + t];
                args.mixed[d0 + t] = s / (float) HC;
            }
        });
    });
    if (!stream) core::Runtime::get().wait(e, "fused_gr_read");
}

}  // namespace

void fused_gr_read_multi(const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream, unsigned long long* stamp_buf,
                         int stamp_i0) {
    if (n_tok < 1 || n_tok > kFusedGrMaxT || xn_scratch == nullptr)
        throw core::DeviceError("fused_gr_read_multi: invalid arguments");
    GrMulti m;
    for (int t = 0; t < n_tok; ++t) {
        m.a[t] = a[t];
        const FusedGrArgs& x = a[t];
        if (!x.R || !x.w_norm || (!(x.w_down && x.w_up) && !x.q8_down) || !x.lo || !x.rs || !x.mixed ||
            (x.w_inject && !x.inject_out) ||
            (x.apply && (!x.bo_prev || !x.inj_prev || !x.R_out)) || x.w_down != a[0].w_down || x.w_up != a[0].w_up ||
            x.w_inject != a[0].w_inject || x.w_norm != a[0].w_norm || x.q8_down != a[0].q8_down ||
            x.q8_up != a[0].q8_up || (x.q8_down == nullptr) != (x.q8_up == nullptr) ||
            (x.q8_mixed != nullptr && x.q8_down == nullptr) || (x.q8_mixed == nullptr) != (a[0].q8_mixed == nullptr))
            throw core::DeviceError("fused_gr_read_multi: invalid arguments for token " + std::to_string(t));
    }
    m.xn = xn_scratch;
    m.T = n_tok;
    auto& q = queue_for(stream);
    const int n_embd = a[0].n_embd > 0 ? a[0].n_embd : 2560;
    const int hc_lr = a[0].hc_lr > 0 ? a[0].hc_lr : 320;
    if (n_embd == 2560 && hc_lr == 320)
        fused_gr_read_multi_impl<2560, 320>(q, m, n_tok, xn_scratch, stream, stamp_buf, stamp_i0);
    else if (n_embd == 2048 && hc_lr == 256)
        fused_gr_read_multi_impl<2048, 256>(q, m, n_tok, xn_scratch, stream, stamp_buf, stamp_i0);
    else
        throw core::DeviceError("fused_gr_read_multi: unsupported geometry (" + std::to_string(n_embd) + ", " +
                                std::to_string(hc_lr) + ")");
}

HcQuantFmt hc_quant_fmt() {
    static const int env_fmt = []() -> int {
        const char* v = strata::env_get("HC_FMT");
        if (v == nullptr || *v == '\0') return -1;
        if (std::strcmp(v, "q4_1") == 0 || std::strcmp(v, "41") == 0 || std::strcmp(v, "4") == 0)
            return static_cast<int>(HcQuantFmt::Q4_1);
        if (std::strcmp(v, "q4_0") == 0 || std::strcmp(v, "40") == 0)
            return static_cast<int>(HcQuantFmt::Q4_0);
        if (std::strcmp(v, "q5_0") == 0 || std::strcmp(v, "5") == 0)
            return static_cast<int>(HcQuantFmt::Q5_0);
        if (std::strcmp(v, "q6_0") == 0 || std::strcmp(v, "6") == 0)
            return static_cast<int>(HcQuantFmt::Q6_0);
        return static_cast<int>(HcQuantFmt::Q8_0);
    }();
    if (env_fmt >= 0) return static_cast<HcQuantFmt>(env_fmt);
    // Default to Q6_0 across all GPUs (preserves Q8_0 Top-1 fidelity while reducing HC read weight traffic by 23.5%;
    // XESTRATA_HC_FMT=q8_0 restores Q8_0).
    return HcQuantFmt::Q6_0;
}

const char* hc_quant_fmt_name(HcQuantFmt fmt) {
    switch (fmt) {
        case HcQuantFmt::Q4_1: return "Q4_1";
        case HcQuantFmt::Q4_0: return "Q4_0";
        case HcQuantFmt::Q5_0: return "Q5_0";
        case HcQuantFmt::Q6_0: return "Q6_0";
        case HcQuantFmt::Q8_0:
        default:               return "Q8_0";
    }
}

void fused_gr_quantize_q8_0(const uint16_t* src, uint8_t* dst, int64_t nb, void* stream) {
    if (nb <= 0) return;
    // ggml's quantize_row_q8_0 of the BF16 values: one sub-group a block
    q8act::quantize<1, q8act::Mul>(queue_for(stream), nb, 0, q8act::FlatBf16{src}, q8act::Q8_0<>{dst});
}

namespace {
template <bool FromQ8, HcQuantFmt FMT>
void launch_quantize_hc(sycl::queue& q, const void* src_v, uint8_t* dst, int64_t ne0, int64_t ne1) {
    const int64_t nb_row = ne0 / 32;
    const int64_t total_blks = nb_row * ne1;
    const size_t row_bytes = (size_t) hc_quant_row_bytes(ne0, FMT);
    const size_t wg = 256;
    const size_t n_wg = ((size_t) total_blks + wg - 1) / wg;
    const auto* src_bf16 = static_cast<const uint16_t*>(src_v);
    const auto* src_q8 = static_cast<const uint8_t*>(src_v);
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(n_wg * wg, wg), [=](sycl::nd_item<1> it) {
            const int64_t bid = (int64_t) it.get_global_id(0);
            if (bid >= total_blks) return;
            const int64_t r = bid / nb_row;
            const int64_t b = bid - r * nb_row;
            float v[32];
            if constexpr (FromQ8) {
                const uint8_t* sb = src_q8 + (size_t) bid * 34;
                const uint16_t d8_bits = (uint16_t) ((uint32_t) sb[0] | ((uint32_t) sb[1] << 8u));
                const float d8 = (float) sycl::bit_cast<sycl::half>(d8_bits);
                const int8_t* qs8 = reinterpret_cast<const int8_t*>(sb + 2);
                for (int j = 0; j < 32; ++j) v[j] = d8 * (float) qs8[j];
            } else {
                const uint16_t* sb = src_bf16 + (size_t) bid * 32;
                for (int j = 0; j < 32; ++j) v[j] = sycl::bit_cast<float>((uint32_t) sb[j] << 16u);
            }
            uint8_t* drow = dst + (size_t) r * row_bytes;
            if constexpr (FMT == HcQuantFmt::Q8_0) {
                float amax = 0.0f;
                for (int j = 0; j < 32; ++j) amax = sycl::fmax(amax, sycl::fabs(v[j]));
                const float d = amax / 127.0f;
                const float id = d != 0.0f ? 1.0f / d : 0.0f;
                int8_t* qdst = reinterpret_cast<int8_t*>(drow + (size_t) b * 32);
                for (int j = 0; j < 32; ++j) {
                    int qv = (int) sycl::round(v[j] * id);
                    qv = qv < -127 ? -127 : (qv > 127 ? 127 : qv);
                    qdst[j] = (int8_t) qv;
                }
                const uint16_t dh = sycl::bit_cast<uint16_t>((sycl::half) d);
                reinterpret_cast<uint16_t*>(drow + (size_t) ne0)[b] = dh;
            } else if constexpr (FMT == HcQuantFmt::Q4_1) {
                float fmin = v[0], fmax = v[0];
                for (int j = 1; j < 32; ++j) {
                    if (v[j] < fmin) fmin = v[j];
                    if (v[j] > fmax) fmax = v[j];
                }
                const float d = (fmax > fmin) ? (fmax - fmin) / 15.0f : 0.0f;
                const float id = d > 0.0f ? 1.0f / d : 0.0f;
                uint8_t* qdst = drow + (size_t) b * 16;
                for (size_t j = 0; j < 16; ++j) {
                    int q0 = d > 0.0f ? (int) sycl::rint((v[2 * j] - fmin) * id) : 0;
                    int q1 = d > 0.0f ? (int) sycl::rint((v[2 * j + 1] - fmin) * id) : 0;
                    q0 = q0 < 0 ? 0 : (q0 > 15 ? 15 : q0);
                    q1 = q1 < 0 ? 0 : (q1 > 15 ? 15 : q1);
                    qdst[j] = (uint8_t) ((uint32_t) q0 | ((uint32_t) q1 << 4u));
                }
                const uint32_t dm = sycl::bit_cast<uint32_t>(sycl::half2((sycl::half) d, (sycl::half) fmin));
                reinterpret_cast<uint32_t*>(drow + (size_t) ne0 / 2)[b] = dm;
            } else if constexpr (FMT == HcQuantFmt::Q4_0) {
                float amax = 0.0f, maxv = 0.0f;
                for (int j = 0; j < 32; ++j) {
                    const float av = sycl::fabs(v[j]);
                    if (av > amax) { amax = av; maxv = v[j]; }
                }
                const float d = maxv / -8.0f;
                const float id = d != 0.0f ? 1.0f / d : 0.0f;
                uint8_t* qdst = drow + (size_t) b * 16;
                for (size_t j = 0; j < 16; ++j) {
                    int q0 = (int) (v[2 * j] * id + 8.5f);
                    int q1 = (int) (v[2 * j + 1] * id + 8.5f);
                    q0 = q0 < 0 ? 0 : (q0 > 15 ? 15 : q0);
                    q1 = q1 < 0 ? 0 : (q1 > 15 ? 15 : q1);
                    qdst[j] = (uint8_t) ((uint32_t) q0 | ((uint32_t) q1 << 4u));
                }
                const uint16_t dh = sycl::bit_cast<uint16_t>((sycl::half) d);
                reinterpret_cast<uint16_t*>(drow + (size_t) ne0 / 2)[b] = dh;
            } else if constexpr (FMT == HcQuantFmt::Q5_0) {
                float amax = 0.0f, maxv = 0.0f;
                for (int j = 0; j < 32; ++j) {
                    const float av = sycl::fabs(v[j]);
                    if (av > amax) { amax = av; maxv = v[j]; }
                }
                const float d = maxv / -16.0f;
                const float id = d != 0.0f ? 1.0f / d : 0.0f;
                uint8_t* qldst = drow + (size_t) b * 16;
                uint32_t qh = 0u;
                for (unsigned j = 0; j < 16u; ++j) {
                    int q0 = (int) (v[(size_t) j * 2] * id + 16.5f);
                    int q1 = (int) (v[(size_t) j * 2 + 1] * id + 16.5f);
                    q0 = q0 < 0 ? 0 : (q0 > 31 ? 31 : q0);
                    q1 = q1 < 0 ? 0 : (q1 > 31 ? 31 : q1);
                    const uint32_t u0 = (uint32_t) q0, u1 = (uint32_t) q1;
                    qldst[j] = (uint8_t) ((u0 & 0xFu) | ((u1 & 0xFu) << 4u));
                    qh |= ((u0 >> 4u) & 1u) << (2u * j);
                    qh |= ((u1 >> 4u) & 1u) << (2u * j + 1u);
                }
                reinterpret_cast<uint32_t*>(drow + (size_t) ne0 / 2)[b] = qh;
                const uint16_t dh = sycl::bit_cast<uint16_t>((sycl::half) d);
                reinterpret_cast<uint16_t*>(drow + (size_t) ne0 / 2 + (size_t) ne0 / 8)[b] = dh;
            } else {   // Q6_0
                float amax = 0.0f, maxv = 0.0f;
                for (int j = 0; j < 32; ++j) {
                    const float av = sycl::fabs(v[j]);
                    if (av > amax) { amax = av; maxv = v[j]; }
                }
                const float d = maxv / -32.0f;
                const float id = d != 0.0f ? 1.0f / d : 0.0f;
                uint8_t* qldst = drow + (size_t) b * 16;
                uint8_t* qhdst = drow + (size_t) ne0 / 2 + (size_t) b * 8;
                for (size_t k = 0; k < 8; ++k) {
                    uint32_t qv[4];
                    for (size_t m = 0; m < 4; ++m) {
                        int qi = (int) (v[k * 4 + m] * id + 32.5f);
                        qv[m] = (uint32_t) (qi < 0 ? 0 : (qi > 63 ? 63 : qi));
                    }
                    qldst[k * 2] = (uint8_t) ((qv[0] & 0xFu) | ((qv[1] & 0xFu) << 4u));
                    qldst[k * 2 + 1] = (uint8_t) ((qv[2] & 0xFu) | ((qv[3] & 0xFu) << 4u));
                    qhdst[k] = (uint8_t) (((qv[0] >> 4u) & 3u) | (((qv[1] >> 4u) & 3u) << 2u) |
                                          (((qv[2] >> 4u) & 3u) << 4u) | (((qv[3] >> 4u) & 3u) << 6u));
                }
                const uint16_t dh = sycl::bit_cast<uint16_t>((sycl::half) d);
                reinterpret_cast<uint16_t*>(drow + (size_t) ne0 / 2 + (size_t) ne0 / 4)[b] = dh;
            }
        });
    });
}
}  // namespace

void fused_gr_quantize_hc_bf16(const uint16_t* src, uint8_t* dst, int64_t ne0, int64_t ne1, HcQuantFmt fmt,
                               void* stream) {
    if (ne0 <= 0 || ne1 <= 0) return;
    if (ne0 % 32 != 0) throw core::DeviceError("fused_gr_quantize_hc_bf16: ne0 not multiple of 32");
    auto& q = queue_for(stream);
    switch (fmt) {
        case HcQuantFmt::Q4_1: launch_quantize_hc<false, HcQuantFmt::Q4_1>(q, src, dst, ne0, ne1); break;
        case HcQuantFmt::Q4_0: launch_quantize_hc<false, HcQuantFmt::Q4_0>(q, src, dst, ne0, ne1); break;
        case HcQuantFmt::Q5_0: launch_quantize_hc<false, HcQuantFmt::Q5_0>(q, src, dst, ne0, ne1); break;
        case HcQuantFmt::Q6_0: launch_quantize_hc<false, HcQuantFmt::Q6_0>(q, src, dst, ne0, ne1); break;
        case HcQuantFmt::Q8_0:
        default:               launch_quantize_hc<false, HcQuantFmt::Q8_0>(q, src, dst, ne0, ne1); break;
    }
}

void fused_gr_quantize_hc_q8_0(const uint8_t* src, uint8_t* dst, int64_t ne0, int64_t ne1, HcQuantFmt fmt,
                               void* stream) {
    if (ne0 <= 0 || ne1 <= 0) return;
    if (ne0 % 32 != 0) throw core::DeviceError("fused_gr_quantize_hc_q8_0: ne0 not multiple of 32");
    auto& q = queue_for(stream);
    switch (fmt) {
        case HcQuantFmt::Q4_1: launch_quantize_hc<true, HcQuantFmt::Q4_1>(q, src, dst, ne0, ne1); break;
        case HcQuantFmt::Q4_0: launch_quantize_hc<true, HcQuantFmt::Q4_0>(q, src, dst, ne0, ne1); break;
        case HcQuantFmt::Q5_0: launch_quantize_hc<true, HcQuantFmt::Q5_0>(q, src, dst, ne0, ne1); break;
        case HcQuantFmt::Q6_0: launch_quantize_hc<true, HcQuantFmt::Q6_0>(q, src, dst, ne0, ne1); break;
        case HcQuantFmt::Q8_0:
        default:               launch_quantize_hc<true, HcQuantFmt::Q8_0>(q, src, dst, ne0, ne1); break;
    }
}

namespace {
bool g_q8_fuse = false;
}
void fused_gr_set_q8_fuse(bool on) { g_q8_fuse = on; }
bool fused_gr_q8_fuse() { return g_q8_fuse; }

void fused_gr_time_q8(const FusedGrArgs& w, int n_tok, int reps, void* stream, double& bf16_us, double& q8_us,
                      double& q8f_us) {
    if (n_tok < 1 || n_tok > kFusedGrMaxT || reps < 1 || w.q8_down == nullptr || w.q8_up == nullptr)
        throw core::DeviceError("fused_gr_time_q8: invalid arguments");
    const int N = w.n_embd > 0 ? w.n_embd : 2560;
    const int LR = w.hc_lr > 0 ? w.hc_lr : 320;
    const int D = N * HC;
    auto& q = queue_for(stream);
    const size_t per = (size_t) D + N + HC + LR + HC + HC + N, q81 = (size_t) N / 32 * 36 / sizeof(float);
    const size_t total = per * (size_t) n_tok + (size_t) n_tok * D + (size_t) n_tok * q81 + N;
    float* buf = sycl::malloc_device<float>(total, q);
    if (buf == nullptr) throw core::DeviceError("fused_gr_time_q8: no device memory for the inputs");
    q.fill(buf, 0.0f, total).wait();
    float* xn = buf + per * (size_t) n_tok;
    float* xq = xn + (size_t) n_tok * D;
    float* mixed = buf + (size_t) n_tok * per;
    FusedGrArgs a[kFusedGrMaxT];
    for (int t = 0; t < n_tok; ++t) {
        float* b = buf + per * (size_t) t;
        a[t] = w;
        a[t].n_embd = N; a[t].hc_lr = LR;
        a[t].R = b; a[t].R_out = b; a[t].apply = true;
        a[t].bo_prev = b + D; a[t].inj_prev = b + D + N; a[t].lo = b + D + N + HC; a[t].rs = b + D + N + HC + LR;
        a[t].inject_out = b + D + N + HC + LR + HC; a[t].mixed = b + D + N + HC + LR + (size_t) 2 * HC;
    }
    auto run = [&](int form) {
        for (int t = 0; t < n_tok; ++t) {
            a[t].q8_down = form > 0 ? w.q8_down : nullptr;
            a[t].q8_up = form > 0 ? w.q8_up : nullptr;
            a[t].q8_mixed = (form == 2 && w.hc_fmt == HcQuantFmt::Q8_0) ? (void*) (xq + q81 * (size_t) t) : nullptr;
        }
        auto once = [&] {
            fused_gr_read_multi(a, n_tok, xn, stream);
            if (form < 2 || w.hc_fmt != HcQuantFmt::Q8_0) quantize_q8_1(mixed, xq, N, n_tok, Q81Rule::Decode, stream);
        };
        for (int i = 0; i < 3; ++i) once();
        q.wait();
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; ++i) once();
        q.wait();
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
    };
    bf16_us = q8_us = q8f_us = 1e30;
    for (int r = 0; r < 3; ++r) {
        bf16_us = std::min(bf16_us, run(0));
        q8_us = std::min(q8_us, run(1));
        q8f_us = std::min(q8f_us, run(2));
    }
    sycl::free(buf, q);
}

void fused_gr_q8_rows_to_bf16(const uint8_t* q8, uint16_t* dst, int64_t ne0, int64_t ne1, void* stream) {
    if (ne0 <= 0 || ne1 <= 0) return;
    if (ne0 % 32 != 0) throw core::DeviceError("fused_gr_q8_rows_to_bf16: a row is not whole Q8_0 blocks");
    const size_t row = (size_t) ne0 + (size_t) ne0 / 32 * 2;
    queue_for(stream).parallel_for(sycl::range<1>((size_t) ne0 * (size_t) ne1), [=](sycl::id<1> id) {
        const size_t r = id[0] / (size_t) ne0, i = id[0] % (size_t) ne0;
        const uint8_t* q = q8 + r * row;
        const uint16_t d = (uint16_t) (q[ne0 + i / 32 * 2] | (q[ne0 + i / 32 * 2 + 1] << 8));
        dst[id[0]] = bf16_from_f32((float) sycl::bit_cast<sycl::half>(d) * (float) (int8_t) q[i]);
    });
}

void fused_gr_hc_rows_to_bf16(const uint8_t* src, uint16_t* dst, int64_t ne0, int64_t ne1, HcQuantFmt fmt,
                              void* stream) {
    if (fmt == HcQuantFmt::Q8_0) {
        fused_gr_q8_rows_to_bf16(src, dst, ne0, ne1, stream);
        return;
    }
    if (ne0 <= 0 || ne1 <= 0) return;
    if (ne0 % 32 != 0) throw core::DeviceError("fused_gr_hc_rows_to_bf16: a row is not whole blocks");
    const size_t row = (size_t) hc_quant_row_bytes(ne0, fmt);
    const size_t total = (size_t) ne0 * (size_t) ne1;
    auto& q = queue_for(stream);
    if (fmt == HcQuantFmt::Q4_1) {
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>(total), [=](sycl::id<1> id) {
                const size_t r = id[0] / (size_t) ne0, i = id[0] % (size_t) ne0;
                const uint8_t* qr = src + r * row;
                const uint8_t b = qr[i / 2];
                const uint32_t nib = (i % 2 != 0) ? ((uint32_t) b >> 4u) : ((uint32_t) b & 0xFu);
                const uint32_t dm = reinterpret_cast<const uint32_t*>(qr + (size_t) ne0 / 2)[i / 32];
                const sycl::half2 hdm = sycl::bit_cast<sycl::half2>(dm);
                dst[id[0]] = bf16_from_f32((float) hdm.x() * (float) nib + (float) hdm.y());
            });
        });
    } else if (fmt == HcQuantFmt::Q4_0) {
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>(total), [=](sycl::id<1> id) {
                const size_t r = id[0] / (size_t) ne0, i = id[0] % (size_t) ne0;
                const uint8_t* qr = src + r * row;
                const uint8_t b = qr[i / 2];
                const int nib = (int) ((i % 2 != 0) ? ((uint32_t) b >> 4u) : ((uint32_t) b & 0xFu)) - 8;
                const uint16_t d = reinterpret_cast<const uint16_t*>(qr + (size_t) ne0 / 2)[i / 32];
                dst[id[0]] = bf16_from_f32((float) sycl::bit_cast<sycl::half>(d) * (float) nib);
            });
        });
    } else if (fmt == HcQuantFmt::Q5_0) {
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>(total), [=](sycl::id<1> id) {
                const size_t r = id[0] / (size_t) ne0, i = id[0] % (size_t) ne0;
                const uint8_t* qr = src + r * row;
                const uint8_t b = qr[i / 2];
                const uint32_t lo = (i % 2 != 0) ? ((uint32_t) b >> 4u) : ((uint32_t) b & 0xFu);
                const uint32_t hi = ((uint32_t) qr[(size_t) ne0 / 2 + i / 8] >> (uint32_t) (i % 8)) & 1u;
                const int q5 = (int) (lo | (hi << 4u)) - 16;
                const uint16_t d = reinterpret_cast<const uint16_t*>(qr + (size_t) ne0 / 2 + (size_t) ne0 / 8)[i / 32];
                dst[id[0]] = bf16_from_f32((float) sycl::bit_cast<sycl::half>(d) * (float) q5);
            });
        });
    } else {   // Q6_0
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>(total), [=](sycl::id<1> id) {
                const size_t r = id[0] / (size_t) ne0, i = id[0] % (size_t) ne0;
                const uint8_t* qr = src + r * row;
                const uint8_t b = qr[i / 2];
                const uint32_t lo = (i % 2 != 0) ? ((uint32_t) b >> 4u) : ((uint32_t) b & 0xFu);
                const uint32_t hi = ((uint32_t) qr[(size_t) ne0 / 2 + i / 4] >> (2u * (uint32_t) (i % 4))) & 3u;
                const int q6 = (int) (lo | (hi << 4u)) - 32;
                const uint16_t d = reinterpret_cast<const uint16_t*>(qr + (size_t) ne0 / 2 + (size_t) ne0 / 4)[i / 32];
                dst[id[0]] = bf16_from_f32((float) sycl::bit_cast<sycl::half>(d) * (float) q6);
            });
        });
    }
}

bool fused_gr_supported(int64_t n_embd, int64_t hc, int64_t hc_lr) {
    return hc == HC && ((n_embd == 2560 && hc_lr == 320) || (n_embd == 2048 && hc_lr == 256));
}

void fused_gr_read(const FusedGrArgs& a, void* stream) {
    if (!a.R || !a.w_norm || !a.w_down || !a.w_up || !a.lo || !a.rs || !a.mixed ||
        (a.w_inject && !a.inject_out) || (a.apply && (!a.bo_prev || !a.inj_prev || !a.R_out)) ||
        (a.apply && a.inj_prev == a.inject_out))
        throw core::DeviceError("fused_gr_read: invalid arguments");
    const int n_embd = a.n_embd > 0 ? a.n_embd : 2560;
    const int hc_lr = a.hc_lr > 0 ? a.hc_lr : 320;
    if (n_embd == 2560 && hc_lr == 320) fused_gr_read_impl<2560, 320>(a, stream);
    else if (n_embd == 2048 && hc_lr == 256) fused_gr_read_impl<2048, 256>(a, stream);
    else throw core::DeviceError("fused_gr_read: unsupported geometry");
}

namespace {

namespace mx = sycl::ext::oneapi::experimental::matrix;
namespace syclex = sycl::ext::oneapi::experimental;
using bf16_t = sycl::ext::oneapi::bfloat16;

// BF16 matrix-engine ops for fused_gr_up_mix_bf16 (E4):
// P=0 Xe2 8x16x16/16 (256 GRFs), P=1 Alchemist 8x8x16/8, P=2 NVIDIA sm_80+ 16x16x16/32, P=3 RDNA3/4 WMMA 16x16x16/32.
template <int TM_, int TN_, int TK_, int SG_>
struct Bf16JmOps {
    static constexpr int TM = TM_, TN = TN_, TK = TK_, SG = SG_;
    using A = mx::joint_matrix<sycl::sub_group, bf16_t, mx::use::a, TM, TK, mx::layout::row_major>;
    using Bc = mx::joint_matrix<sycl::sub_group, bf16_t, mx::use::b, TK, TN, mx::layout::col_major>;
    using C = mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, TM, TN>;
    static void zero(sycl::sub_group sg, C& c) { mx::joint_matrix_fill(sg, c, 0.0f); }
    static void load_a(sycl::sub_group sg, A& a, uint16_t* local_p, size_t ld) {
        auto mp = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
            reinterpret_cast<bf16_t*>(local_p));
        mx::joint_matrix_load(sg, a, mp, ld);
    }
    static void load_b(sycl::sub_group sg, Bc& b, uint16_t* local_p, size_t ld) {
        auto mp = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
            reinterpret_cast<bf16_t*>(local_p));
        mx::joint_matrix_load(sg, b, mp, ld);
    }
    static void mad(sycl::sub_group sg, C& c, A& a, Bc& b) { mx::joint_matrix_mad(sg, c, a, b, c); }
    static void store(sycl::sub_group sg, C& c, float* local_p, size_t ld) {
        auto mp = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
            local_p);
        mx::joint_matrix_store(sg, c, mp, ld, mx::layout::row_major);
    }
};

#if STRATA_AMD_WMMA
struct Bf16WmOps {
    static constexpr int TM = 16, TN = 16, TK = 16, SG = 32;
    using A = xe::wmma::A<uint16_t>;
    using Bc = xe::wmma::Bc<uint16_t>;
    using C = xe::wmma::C;
    static void zero(sycl::sub_group sg, C& c) { xe::wmma::fill(sg, c, 0.0f); }
    static void load_a(sycl::sub_group sg, A& a, uint16_t* local_p, size_t ld) {
        xe::wmma::load<uint16_t>(sg, a, local_p, ld);
    }
    static void load_b(sycl::sub_group sg, Bc& b, uint16_t* local_p, size_t ld) {
        xe::wmma::load<uint16_t>(sg, b, local_p, ld);
    }
    static void mad(sycl::sub_group sg, C& c, A& a, Bc& b) { xe::wmma::mad(sg, c, a, b, c); }
    static void store(sycl::sub_group sg, C& c, float* local_p, size_t ld) { xe::wmma::store(sg, c, local_p, ld); }
};
#else
using Bf16WmOps = Bf16JmOps<16, 16, 16, 32>;
#endif

template <int P> struct Bf16Path;
template <> struct Bf16Path<0> { using Ops = Bf16JmOps<8, 16, 16, 16>; static constexpr int WGM = 4, WGN = 2, SGM = 2; };
template <> struct Bf16Path<1> { using Ops = Bf16JmOps<8, 8, 16, 8>;   static constexpr int WGM = 4, WGN = 2, SGM = 1; };
template <> struct Bf16Path<2> { using Ops = Bf16JmOps<16, 16, 16, 32>; static constexpr int WGM = 2, WGN = 2, SGM = 2; };
template <> struct Bf16Path<3> { using Ops = Bf16WmOps;                 static constexpr int WGM = 2, WGN = 2, SGM = 2; };

#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
[[maybe_unused]] constexpr bool built_bf16_path(int p) { return p == 2 && (STRATA_NV_ARCH == 0 || STRATA_NV_ARCH >= 800); }
#elif defined(__SYCL_DEVICE_ONLY__) && defined(__AMDGCN__)
[[maybe_unused]] constexpr bool built_bf16_path(int p) { return p == 3 && STRATA_AMD_WMMA; }
#else
[[maybe_unused]] constexpr bool built_bf16_path(int p) { return p == 0 || p == 1; }
#endif

inline int detect_bf16_path(const sycl::device& d) {
    if (no_xmx() || no_bf16_mma()) return -1;
    if (has_form(d, MatrixForm::wmma)) return 3;
    struct S { int m, n, k, sg; };
    const S shapes[] = {{8, 16, 16, 16}, {8, 8, 16, 8}, {16, 16, 16, 32}};
    for (int i = 0; i < 3; ++i) {
        const S& s = shapes[i];
        if (!xe::has_sub_group(d, (size_t) s.sg)) continue;
        for (const auto& c : matrix_combinations(d)) {
            const bool m = c.msize == (size_t) s.m || (c.msize == 0 && c.max_msize >= (size_t) s.m);
            const bool n = c.nsize == (size_t) s.n || (c.nsize == 0 && c.max_nsize >= (size_t) s.n);
            const bool k = c.ksize == (size_t) s.k || (c.ksize == 0 && c.max_ksize >= (size_t) s.k);
            if (c.atype == mx::matrix_type::bf16 && c.btype == mx::matrix_type::bf16 &&
                c.ctype == mx::matrix_type::fp32 && c.dtype == mx::matrix_type::fp32 && m && n && k)
                return i;
        }
    }
    return -1;
}

bool fused_gr_nv_mma_built(sycl::queue& q) {
    static core::PerDevice<bool> per_device;
    return per_device.get(q.get_device(), [&q] {
        int* flag = sycl::malloc_device<int>(1, q);
        if (flag == nullptr) return false;
        int got = 0;
        try {
            q.single_task([=] { *flag = STRATA_NV_MMA; });
            q.memcpy(&got, flag, sizeof(int)).wait();
        } catch (const sycl::exception&) { got = 0; }
        sycl::free(flag, q);
        return got == 1;
    });
}

// NVIDIA sm_80+ PTX BF16 MMA fused HC up+mix kernel (BM=64, BN=64, BK=32, 8 warps = 256 threads, 40 KiB SMEM):
// 2-stage cp.async XOR-swizzled sA/sB, ldmatrix.x4 + mma.sync.m16n8k16 BF16, and 0-SMEM direct register epilogue
// (each lane owns contiguous column pair (col0, col0+1) so xn16 loads and mixed/mixed16/mixed_h stores pack directly).
template <int N, int LR>
struct FusedGrUpMixNvKernel {
    static constexpr int D = N * HC;
    static constexpr int BM = 64;
    static constexpr int BN = 32;
    static constexpr int BK = 32;
    static constexpr int WG = 128;
    static constexpr int kRowBytes = BK * 2;                     // 64 B (4 x 16B chunks)
    static constexpr int kSaBytes = BM * kRowBytes;              // 4096 B
    static constexpr int kSbBytes = HC * BN * kRowBytes;         // 8192 B
    static constexpr int kStageBytes = kSaBytes + kSbBytes;      // 12288 B
    static constexpr size_t kSmemBytes = 2u * static_cast<size_t>(kStageBytes);  // 24576 B (<= 32 KiB, 2 CTAs/SM)
    static constexpr size_t kSmemV4 = kSmemBytes / 16u;

    static_assert(LR % BK == 0 && N % BN == 0, "FusedGrUpMixNvKernel requires LR % 32 == 0 and N % 32 == 0");

    const uint16_t* lo16;
    const uint16_t* w_up;
    const uint16_t* xn16;
    float* mixed;
    uint16_t* mixed16;
    uint16_t* mixed_h;
    uint16_t* mixed16_lo;
    int64_t T;
    sycl::local_accessor<sycl::vec<uint32_t, 4>, 1> smem;

    [[sycl::reqd_work_group_size(1, WG), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(32))]]
    void operator()(sycl::nd_item<2> it) const {
#if STRATA_NV_MMA
        const auto grp = it.get_group();
        const int64_t t0 = (int64_t) it.get_group(0) * BM;
        const int64_t d0 = (int64_t) it.get_group(1) * BN;
        const int lid = (int) it.get_local_id(1);
        const int warp = lid >> 5;
        const int lane = lid & 31;
        const int wm = warp >> 1;   // 0..1 (32 tokens)
        const int wn = warp & 1;    // 0..1 (16 cols)
        const int l_row = lane & 15;
        const int l_hi = lane >> 4;
        const int gi = lane >> 2;
        const int tig = lane & 3;

        auto* base_u8 = reinterpret_cast<uint8_t*>(
            smem.template get_multi_ptr<sycl::access::decorated::no>().get());

        // 128 threads load 64x32 sA (2 cp.async/thr) and 4x32x32 sB (4 cp.async/thr).
        const int ld_r = lid >> 2;  // 0..31
        const int ld_c16 = lid & 3;
        const int ld_sw = ld_c16 ^ ((ld_r >> 1) & 3);
        const int64_t ld_tok0 = t0 + ld_r;
        const int64_t ld_tok1 = t0 + ld_r + 32;
        const bool a0_ok = ld_tok0 < T;
        const bool a1_ok = ld_tok1 < T;

        auto issue_stage = [&](int step, int stage) {
            const int64_t k0 = (int64_t) step * BK + (int64_t) ld_c16 * 8;
            uint8_t* st = base_u8 + (size_t) stage * kStageBytes;
            uint8_t* sA = st;
            uint8_t* sB = st + kSaBytes;
            xe::nv::cp_async_cg(sA + (size_t) (ld_r * kRowBytes + ld_sw * 16),
                                a0_ok ? (lo16 + ld_tok0 * LR + k0) : lo16, a0_ok);
            xe::nv::cp_async_cg(sA + (size_t) ((ld_r + 32) * kRowBytes + ld_sw * 16),
                                a1_ok ? (lo16 + ld_tok1 * LR + k0) : lo16, a1_ok);
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                const int br = c * BN + ld_r;
                const int b_sw = ld_c16 ^ ((br >> 1) & 3);
                xe::nv::cp_async_cg(sB + (size_t) (br * kRowBytes + b_sw * 16),
                                    w_up + ((int64_t) c * N + d0 + ld_r) * LR + k0, true);
            }
            xe::nv::cp_async_commit();
        };

        float acc[HC][2][2][4] = {};
        constexpr int kSteps = LR / BK;
        issue_stage(0, 0);

        for (int step = 0; step < kSteps; ++step) {
            const int cur = step & 1;
            const int nxt = cur ^ 1;
            if (step + 1 < kSteps) {
                issue_stage(step + 1, nxt);
                xe::nv::cp_async_wait<1>();
            } else {
                xe::nv::cp_async_wait<0>();
            }
            sycl::group_barrier(grp);

            const uint8_t* st = base_u8 + (size_t) cur * kStageBytes;
            const uint8_t* sA = st;
            const uint8_t* sB = st + kSaBytes;

#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const int col_c = kk * 2 + l_hi;
                uint32_t af[2][4];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    const int ar = wm * 32 + mt * 16 + l_row;
                    const int sw = col_c ^ ((ar >> 1) & 3);
                    xe::nv::ldsm4(af[mt], xe::nv::smem_addr(sA + (size_t) (ar * kRowBytes + sw * 16)));
                }
#pragma unroll
                for (int c = 0; c < HC; ++c) {
                    const int br = c * BN + wn * 16 + l_row;
                    const int sw = col_c ^ ((br >> 1) & 3);
                    uint32_t bf[4];
                    xe::nv::ldsm4(bf, xe::nv::smem_addr(sB + (size_t) (br * kRowBytes + sw * 16)));
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        xe::nv::mma_f16<true>(acc[c][mt][0], af[mt], bf[0], bf[2]);
                        xe::nv::mma_f16<true>(acc[c][mt][1], af[mt], bf[1], bf[3]);
                    }
                }
            }
            if (step + 1 < kSteps) sycl::group_barrier(grp);
        }

#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int64_t r0 = t0 + static_cast<int64_t>(wm) * 32 + static_cast<int64_t>(mt) * 16 + gi;
            const int64_t r1 = r0 + 8;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int64_t col0 =
                    d0 + static_cast<int64_t>(wn) * 16 + static_cast<int64_t>(nt) * 8 + static_cast<int64_t>(tig) * 2;
                auto finish_row = [&](int64_t row, int off) {
                    if (row >= T) return;
                    float s0 = 0.0f, s1 = 0.0f;
                    const uint16_t* xrow = xn16 + row * D + col0;
#pragma unroll
                    for (int c = 0; c < HC; ++c) {
                        const uint32_t pair = *reinterpret_cast<const uint32_t*>(xrow + (int64_t) c * N);
                        const float x0 = sycl::bit_cast<float>(pair << 16);
                        const float x1 = sycl::bit_cast<float>(pair & 0xffff0000u);
                        s0 = sycl::fma(x0, sigmoidf_(acc[c][mt][nt][off + 0]), s0);
                        s1 = sycl::fma(x1, sigmoidf_(acc[c][mt][nt][off + 1]), s1);
                    }
                    const float v0 = s0 * (1.0f / (float) HC);
                    const float v1 = s1 * (1.0f / (float) HC);
                    const int64_t out_i = row * N + col0;
                    if (mixed != nullptr) {
                        *reinterpret_cast<sycl::float2*>(mixed + out_i) = sycl::float2(v0, v1);
                    }
                    if (mixed16 != nullptr) {
                        const uint16_t h0 = bf16_from_f32(v0);
                        const uint16_t h1 = bf16_from_f32(v1);
                        *reinterpret_cast<uint32_t*>(mixed16 + out_i) = (uint32_t) h0 | ((uint32_t) h1 << 16);
                        if (mixed16_lo != nullptr) {
                            const uint16_t l0 = bf16_from_f32(v0 - sycl::bit_cast<float>((uint32_t) h0 << 16));
                            const uint16_t l1 = bf16_from_f32(v1 - sycl::bit_cast<float>((uint32_t) h1 << 16));
                            *reinterpret_cast<uint32_t*>(mixed16_lo + out_i) = (uint32_t) l0 | ((uint32_t) l1 << 16);
                        }
                    }
                    if (mixed_h != nullptr) {
                        const uint16_t h0 = f16_gpu::f16_from_f32(v0);
                        const uint16_t h1 = f16_gpu::f16_from_f32(v1);
                        *reinterpret_cast<uint32_t*>(mixed_h + out_i) = (uint32_t) h0 | ((uint32_t) h1 << 16);
                    }
                };
                finish_row(r0, 0);
                finish_row(r1, 2);
            }
        }
#else
        (void) it;
#endif
    }
};

template <int P, int N, int LR>
struct FusedGrUpMixKernel {
    using Path = Bf16Path<P>;
    using Ops = typename Path::Ops;
    static constexpr int D = N * HC;
    static constexpr int TM = Ops::TM, TN = Ops::TN, TK = Ops::TK, SG = Ops::SG;
    static constexpr int WGM = Path::WGM, WGN = Path::WGN, SGM = Path::SGM;
    static constexpr int NSG = WGM * WGN;
    static constexpr int WG = NSG * SG;
    static constexpr int BM = WGM * SGM * TM;   // 64 (32 on P=1)
    static constexpr int BN = WGN * TN;         // 32 (16 on P=1)
    static constexpr int BK = 32;               // LR=320 (10*BK) or LR=256 (8*BK)
    static constexpr int LD = BK + 8;           // 40 (16-byte aligned, bank-conflict padded)
    static constexpr size_t kABBytes = (size_t) (BM + HC * BN) * (size_t) LD * 2u;
    static constexpr size_t kOutBytes = (size_t) NSG * (size_t) (SGM * TM * TN) * 4u;
    static constexpr size_t kSmemBytes = kABBytes > kOutBytes ? kABBytes : kOutBytes;
    static constexpr size_t kSmemV4 = (kSmemBytes + 15u) / 16u;

    static_assert(LR % BK == 0 && N % BN == 0 && (SGM * TM * TN) % SG == 0);

    const uint16_t* lo16;
    const uint16_t* w_up;
    const uint16_t* xn16;
    float* mixed;
    uint16_t* mixed16;
    uint16_t* mixed_h;
    uint16_t* mixed16_lo;
    int64_t T;
    sycl::local_accessor<sycl::vec<uint32_t, 4>, 1> smem;

    void body(sycl::nd_item<2> it) const {
#if defined(__SYCL_DEVICE_ONLY__)
        if constexpr (!built_bf16_path(P)) {
            (void) it;
            return;
        } else {
        const auto grp = it.get_group();
        const auto sg = it.get_sub_group();
        const int64_t t0 = (int64_t) it.get_group(0) * BM;
        const int64_t d0 = (int64_t) it.get_group(1) * BN;
        const int tid = (int) it.get_local_id(1);
        const int sg_id = (int) sg.get_group_linear_id();
        const int lane = (int) sg.get_local_linear_id();
        const int sg_m = sg_id / WGN;
        const int sg_n = sg_id - sg_m * WGN;

        auto* sm_bytes = reinterpret_cast<uint8_t*>(
            smem.template get_multi_ptr<sycl::access::decorated::no>().get());
        auto* s_a = reinterpret_cast<uint16_t*>(sm_bytes);
        auto* s_b = s_a + (size_t) BM * LD;

        typename Ops::C acc[HC][SGM];
#pragma unroll
        for (int c = 0; c < HC; ++c) {
#pragma unroll
            for (int mt = 0; mt < SGM; ++mt) Ops::zero(sg, acc[c][mt]);
        }

        constexpr int kBk8 = BK / 8;   // 4 vec<uint16_t, 8> per row
        for (int k0 = 0; k0 < LR; k0 += BK) {
            // 1. Load lo16 [BM, BK] once, shared across all 4 streams.
            for (int idx = tid; idx < BM * kBk8; idx += WG) {
                const int r = idx / kBk8;
                const int c8 = idx - r * kBk8;
                auto* dst = reinterpret_cast<sycl::vec<uint16_t, 8>*>(s_a + (size_t) r * LD + (size_t) c8 * 8u);
                const int64_t t = t0 + r;
                if (t < T) {
                    *dst = *reinterpret_cast<const sycl::vec<uint16_t, 8>*>(
                        lo16 + t * LR + (int64_t) (k0 + c8 * 8));
                } else {
                    *dst = sycl::vec<uint16_t, 8>((uint16_t) 0u);
                }
            }
            // 2. Load w_up [4, BN, BK] for all 4 streams at column tile d0..d0+BN-1.
            for (int idx = tid; idx < HC * BN * kBk8; idx += WG) {
                const int row = idx / kBk8;
                const int c8 = idx - row * kBk8;
                const int c = row / BN;
                const int dd = row - c * BN;
                auto* dst = reinterpret_cast<sycl::vec<uint16_t, 8>*>(
                    s_b + (size_t) row * LD + (size_t) c8 * 8u);
                *dst = *reinterpret_cast<const sycl::vec<uint16_t, 8>*>(
                    w_up + ((int64_t) c * N + d0 + dd) * LR + (int64_t) (k0 + c8 * 8));
            }
            sycl::group_barrier(grp);

#pragma unroll
            for (int kk = 0; kk < BK / TK; ++kk) {
                typename Ops::A af[SGM];
#pragma unroll
                for (int mt = 0; mt < SGM; ++mt) {
                    const int row_off = (sg_m * SGM + mt) * TM;
                    Ops::load_a(sg, af[mt], s_a + (size_t) row_off * LD + (size_t) (kk * TK), LD);
                }
#pragma unroll
                for (int c = 0; c < HC; ++c) {
                    typename Ops::Bc bf;
                    const int b_row = c * BN + sg_n * TN;
                    Ops::load_b(sg, bf, s_b + (size_t) b_row * LD + (size_t) (kk * TK), LD);
#pragma unroll
                    for (int mt = 0; mt < SGM; ++mt) Ops::mad(sg, acc[c][mt], af[mt], bf);
                }
            }
            sycl::group_barrier(grp);
        }

        // Epilogue: reuse SLM to reduce all 4 streams in FP32 with xn16 * sigmoid(gated) -> mixed / mixed16 / mixed_h.
        constexpr int kSgElems = SGM * TM * TN;
        constexpr int kPerLane = kSgElems / SG;
        float* s_out = reinterpret_cast<float*>(sm_bytes) + (size_t) sg_id * kSgElems;
        float mix_acc[kPerLane];
#pragma unroll
        for (int i = 0; i < kPerLane; ++i) mix_acc[i] = 0.0f;

        const int64_t t_sg = t0 + (int64_t) (sg_m * SGM * TM);
        const int64_t d_sg = d0 + (int64_t) (sg_n * TN);

#pragma unroll
        for (int c = 0; c < HC; ++c) {
#pragma unroll
            for (int mt = 0; mt < SGM; ++mt) {
                Ops::store(sg, acc[c][mt], s_out + (size_t) mt * static_cast<size_t>(TM) * TN, TN);
            }
            sycl::group_barrier(grp);
#pragma unroll
            for (int i = 0; i < kPerLane; ++i) {
                const int idx = lane + i * SG;
                const int rr = idx / TN;
                const int cc = idx - rr * TN;
                const int64_t t = t_sg + rr;
                if (t < T) {
                    const int64_t d = d_sg + cc;
                    const uint16_t xh = xn16[t * D + (int64_t) c * N + d];
                    const float xf = sycl::bit_cast<float>((uint32_t) xh << 16);
                    mix_acc[i] = sycl::fma(xf, sigmoidf_(s_out[idx]), mix_acc[i]);
                }
            }
            sycl::group_barrier(grp);
        }

#pragma unroll
        for (int i = 0; i < kPerLane; ++i) {
            const int idx = lane + i * SG;
            const int rr = idx / TN;
            const int cc = idx - rr * TN;
            const int64_t t = t_sg + rr;
            if (t < T) {
                const int64_t out_i = t * N + (d_sg + cc);
                const float val = mix_acc[i] * (1.0f / (float) HC);
                if (mixed != nullptr) mixed[out_i] = val;
                if (mixed16 != nullptr) {
                    const uint16_t hb = bf16_from_f32(val);
                    mixed16[out_i] = hb;
                    if (mixed16_lo != nullptr) {
                        mixed16_lo[out_i] = bf16_from_f32(val - sycl::bit_cast<float>((uint32_t) hb << 16));
                    }
                }
                if (mixed_h != nullptr) {
                    mixed_h[out_i] = f16_gpu::f16_from_f32(val);
                }
            }
        }
        }
#else
        (void) it;
#endif
    }

    // Explicit work-group size attribute for non-GRF paths so intel/llvm v7.2.x does not cap AMD WMMA VGPRs at 1024 lanes.
    [[sycl::reqd_work_group_size(1, WG), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(SG))]]
    void operator()(sycl::nd_item<2> it) const requires(P != 0) { body(it); }
    void operator()(sycl::nd_item<2> it) const requires(P == 0) { body(it); }
    auto get(syclex::properties_tag) const requires(P == 0) {
        return syclex::properties{sycl::ext::intel::experimental::grf_size<256>,
                                  syclex::sub_group_size<STRATA_SUB_GROUP(SG)>};
    }
};

template <int P, int N, int LR>
void launch_fused_gr_up_mix(sycl::queue& q, const uint16_t* lo16, const uint16_t* w_up, const uint16_t* xn16,
                            float* mixed, uint16_t* mixed16, int64_t T, void* stream, uint16_t* mixed_h,
                            uint16_t* mixed16_lo) {
    using K = FusedGrUpMixKernel<P, N, LR>;
    const size_t t_tiles = (size_t) ((T + K::BM - 1) / K::BM);
    const size_t d_tiles = (size_t) (N / K::BN);
    const auto ev = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::vec<uint32_t, 4>, 1> smem(sycl::range<1>(K::kSmemV4), h);
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>(t_tiles, d_tiles * (size_t) K::WG),
                                         sycl::range<2>(1, (size_t) K::WG)),
                       K{lo16, w_up, xn16, mixed, mixed16, mixed_h, mixed16_lo, T, smem});
    });
    if (!stream) core::Runtime::get().wait(ev, "fused_gr_up_mix_bf16");
}

// 2-stage double-buffered XOR-swizzled RDNA3/4 WMMA BF16 fused HC up+mix kernel (BM=64, BN=64, BK=32, 8 waves = 256
// threads, 40 KiB LDS, 0 bank conflicts, 1 barrier/step, zero-LDS / zero-barrier register epilogue).
template <int N, int LR>
struct FusedGrUpMixWmKernel {
    static constexpr int D = N * HC;
    static constexpr int BM = 64, BN = 32, BK = 32;
    static constexpr int WGM = 2, WGN = 2, SGM = 2;
    static constexpr int NSG = WGM * WGN;  // 4 waves
    static constexpr int WG = NSG * 32;    // 128 threads
    static constexpr size_t kSaHalves = (size_t) BM * BK;            // 2048 halves (4 KiB)
    static constexpr size_t kSbHalves = (size_t) HC * BN * BK;       // 4096 halves (8 KiB)
    static constexpr size_t kStageHalves = kSaHalves + kSbHalves;    // 6144 halves (12 KiB)
    static constexpr size_t kSmemBytes = 2u * kStageHalves * 2u;     // 24 KiB <= 32 KiB (2 WGs/CU)
    static constexpr size_t kSmemV4 = kSmemBytes / 16u;
    static_assert(LR % BK == 0 && N % BN == 0);

    const uint16_t* lo16;
    const uint16_t* w_up;
    const uint16_t* xn16;
    float* mixed;
    uint16_t* mixed16;
    uint16_t* mixed_h;
    uint16_t* mixed16_lo;
    int64_t T;
    sycl::local_accessor<sycl::vec<uint32_t, 4>, 1> smem;

    [[sycl::reqd_work_group_size(1, WG), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(32))]]
    void operator()(sycl::nd_item<2> it) const {
#if STRATA_AMD_WMMA
        const auto grp = it.get_group();
        const auto sg = it.get_sub_group();
        const int64_t t0 = (int64_t) it.get_group(0) * BM;
        const int64_t d0 = (int64_t) it.get_group(1) * BN;
        const int tid = (int) it.get_local_id(1);
        const int sg_id = (int) sg.get_group_linear_id();
        const int lane = (int) sg.get_local_linear_id();
        const int sg_m = sg_id >> 1;  // 0..1
        const int sg_n = sg_id & 1;   // 0..1
        const int lo = lane & 15;
        const int hi = lane >> 4;

        auto* sm_base = reinterpret_cast<uint16_t*>(
            smem.template get_multi_ptr<sycl::access::decorated::no>().get());

        xe::wmma::C acc[HC][SGM];
#pragma unroll
        for (int c = 0; c < HC; ++c) {
#pragma unroll
            for (int mt = 0; mt < SGM; ++mt) xe::wmma::fill(sg, acc[c][mt], 0.0f);
        }

        // 128 threads load 64x32 s_a (256 vec8 -> 2/thr) and 128x32 s_b (512 vec8 -> 4/thr).
        using V8 = sycl::vec<uint16_t, 8>;
        const int a_r0 = tid >> 2;
        const int a_r1 = a_r0 + 32;
        const int a_c8 = tid & 3;
        const int a_sc0 = xe::wmma::swiz_chunk<BK>(a_r0, a_c8);
        const int a_sc1 = xe::wmma::swiz_chunk<BK>(a_r1, a_c8);
        const int b_c8 = tid & 3;
        const int b_r0 = tid >> 2;  // 0..31 (repeated across 4 streams)

        auto load_regs = [&](int k0, V8 (&av)[2], V8 (&bv)[4]) {
            const int64_t t_last = T - 1;
            const int64_t tr0 = (t0 + a_r0 <= t_last) ? (t0 + a_r0) : t_last;
            const int64_t tr1 = (t0 + a_r1 <= t_last) ? (t0 + a_r1) : t_last;
            const int64_t ak = (int64_t) (k0 + a_c8 * 8);
            av[0] = *reinterpret_cast<const V8*>(lo16 + tr0 * LR + ak);
            av[1] = *reinterpret_cast<const V8*>(lo16 + tr1 * LR + ak);
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                bv[c] = *reinterpret_cast<const V8*>(w_up + ((int64_t) c * N + d0 + b_r0) * LR +
                                                     (int64_t) (k0 + b_c8 * 8));
            }
        };
        auto store_lds = [&](int stage, const V8 (&av)[2], const V8 (&bv)[4]) {
            uint16_t* s_a = sm_base + (size_t) stage * kStageHalves;
            uint16_t* s_b = s_a + kSaHalves;
            *reinterpret_cast<V8*>(s_a + (size_t) a_r0 * BK + (size_t) a_sc0 * 8u) = av[0];
            *reinterpret_cast<V8*>(s_a + (size_t) a_r1 * BK + (size_t) a_sc1 * 8u) = av[1];
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                const int row = c * BN + b_r0;
                const int sc = xe::wmma::swiz_chunk<BK>(row, b_c8);
                *reinterpret_cast<V8*>(s_b + (size_t) row * BK + (size_t) sc * 8u) = bv[c];
            }
        };

        constexpr int kSteps = LR / BK;
        V8 av[2];
        V8 bv[4];
        load_regs(0, av, bv);
        store_lds(0, av, bv);
        sycl::group_barrier(grp);

        for (int step = 0; step < kSteps; ++step) {
            const int cur = step & 1;
            const int nxt = cur ^ 1;
            const bool has_next = (step + 1 < kSteps);
            if (has_next) load_regs((step + 1) * BK, av, bv);

            const uint16_t* s_a = sm_base + (size_t) cur * kStageHalves;
            const uint16_t* s_b = s_a + kSaHalves;
#pragma unroll
            for (int kk = 0; kk < BK / 16; ++kk) {
                xe::wmma::A<uint16_t> af[SGM];
#pragma unroll
                for (int mt = 0; mt < SGM; ++mt) {
                    xe::wmma::load_swiz<uint16_t, BK>(sg, af[mt], s_a, (sg_m * SGM + mt) * 16, kk * 16);
                }
#pragma unroll
                for (int c = 0; c < HC; ++c) {
                    xe::wmma::Bc<uint16_t> bf;
                    xe::wmma::load_swiz<uint16_t, BK>(sg, bf, s_b, c * BN + sg_n * 16, kk * 16);
#pragma unroll
                    for (int mt = 0; mt < SGM; ++mt) xe::wmma::mad(sg, acc[c][mt], af[mt], bf, acc[c][mt]);
                }
            }
            if (has_next) {
                store_lds(nxt, av, bv);
                sycl::group_barrier(grp);
            }
        }

        // Zero-LDS, zero-barrier epilogue: each lane directly owns column d_col and 8 rows per M-tile.
        const int64_t d_col = d0 + (int64_t) (sg_n * 16 + lo);
#pragma unroll
        for (int mt = 0; mt < SGM; ++mt) {
            const int64_t t_base = t0 + (int64_t) ((sg_m * SGM + mt) * 16);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int64_t t = t_base + (int64_t) xe::wmma::row_of(hi, e);
                if (t < T) {
                    float mix_v = 0.0f;
#pragma unroll
                    for (int c = 0; c < HC; ++c) {
                        const uint16_t xh = xn16[t * D + (int64_t) c * N + d_col];
                        const float xf = sycl::bit_cast<float>((uint32_t) xh << 16);
                        mix_v = sycl::fma(xf, sigmoidf_(acc[c][mt].v[e]), mix_v);
                    }
                    const int64_t out_i = t * N + d_col;
                    const float val = mix_v * (1.0f / (float) HC);
                    if (mixed != nullptr) mixed[out_i] = val;
                    if (mixed16 != nullptr) {
                        const uint16_t hb = bf16_from_f32(val);
                        mixed16[out_i] = hb;
                        if (mixed16_lo != nullptr) {
                            mixed16_lo[out_i] = bf16_from_f32(val - sycl::bit_cast<float>((uint32_t) hb << 16));
                        }
                    }
                    if (mixed_h != nullptr) {
                        mixed_h[out_i] = f16_gpu::f16_from_f32(val);
                    }
                }
            }
        }
#else
        (void) it;
#endif
    }
};

// Multi-token Wave32 fused HC norm/write/combine+write+norm+inject kernel (BM=2 tokens/WG, kWg = Nt/8 = 256 or 320
// threads, 8 columns = 16B BF16/FP16 uint4 per thread). Keeping kWg <= 320 (8-10 waves) and ~56 VGPRs allows 3-5
// concurrent WGs per CU/SM across RDNA3/4 and CUDA for high scattered-Dm memory-level parallelism, while 128-bit
// vector loads/stores saturate L2/DRAM bandwidth and share w_norm_next + w_inj_next across tokens and waves.
// MODE: 0=norm+inj, 1=write(f32)+norm+inj, 2=moe_combine(f32/f32)+write+norm+inj,
//       3=moe_combine(bf16/f32)+write+norm+inj, 4=moe_combine(bf16/bf16)+write+norm+inj, 5=write(bf16)+norm+inj.
template <int Nt, int MODE, bool R_F16 = false>
struct HcWriteWmKernel {
    static constexpr int BM = 2;
    static constexpr int kWg = Nt / 8;       // 256 (Nt=2048) or 320 (Nt=2560)
    static constexpr int kWarps = kWg / 32;  // 8 or 10
    static constexpr int kN4 = Nt / 4;
    static constexpr int kN8 = Nt / 8;
    static constexpr int Dt = Nt * HC;
    static constexpr int kMaxK = 16;
    static constexpr size_t kSlmRowOff = 0u;
    static constexpr size_t kSlmRedOff = kSlmRowOff + sizeof(int64_t) * BM * kMaxK;
    static constexpr size_t kSlmInjOff = kSlmRedOff + sizeof(float) * HC * BM * kWarps;
    static constexpr size_t kSlmWOff   = kSlmInjOff + sizeof(float) * BM * HC * kWarps;
    static constexpr size_t kSlmSgOff  = kSlmWOff + sizeof(float) * BM * kMaxK;
    static constexpr size_t kSlmScOff  = kSlmSgOff + sizeof(float) * BM;
    static constexpr size_t kSlmBytes  = (kSlmScOff + sizeof(float) * BM * HC + 63u) & ~size_t{63u};
    static_assert(Nt % 256 == 0);

    const void* Dm;
    const int32_t* slot;
    const float* w_exp;
    const void* shared;
    const float* sg_ptr;
    int k;
    float* R;
    const float* bo;
    const float* inj_prev;
    int64_t inj_ld;
    const float* w_norm_next;
    const uint16_t* w_inj_next;
    float eps;
    float* rs_out;
    uint16_t* xn16;
    float* inj_next;
    int64_t T;
    sycl::local_accessor<uint8_t, 1> sm;

    static inline void unpack_bf16x8(const sycl::uint4& u, float4& lo, float4& hi) {
        lo = float4(sycl::bit_cast<float>(u.x() << 16), sycl::bit_cast<float>(u.x() & 0xFFFF0000u),
                    sycl::bit_cast<float>(u.y() << 16), sycl::bit_cast<float>(u.y() & 0xFFFF0000u));
        hi = float4(sycl::bit_cast<float>(u.z() << 16), sycl::bit_cast<float>(u.z() & 0xFFFF0000u),
                    sycl::bit_cast<float>(u.w() << 16), sycl::bit_cast<float>(u.w() & 0xFFFF0000u));
    }

    static inline uint32_t pack_bf16x2(float f0, float f1) {
#if STRATA_NV_MMA
        uint32_t r;
        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(f1), "f"(f0));
        return r;
#else
        return (uint32_t) bf16_from_f32(f0) | ((uint32_t) bf16_from_f32(f1) << 16);
#endif
    }

    [[sycl::reqd_work_group_size(kWg), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(32))]]
    void operator()(sycl::nd_item<1> it) const {
        const auto grp = it.get_group();
        const auto sg = it.get_sub_group();
        const int64_t t0 = (int64_t) it.get_group(0) * BM;
        const int tid = (int) it.get_local_id(0);
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const int d = tid * 8;
        const int live = (T - t0 < BM) ? (int) (T - t0) : BM;
        if (live <= 0) return;
        const bool do_inj = (w_inj_next != nullptr && inj_next != nullptr);

        uint8_t* sm_ptr = sm.template get_multi_ptr<sycl::access::decorated::no>().get();
        auto* sh_row = reinterpret_cast<int64_t*>(sm_ptr + kSlmRowOff);
        auto* sh_red = reinterpret_cast<float*>(sm_ptr + kSlmRedOff);
        auto* sh_inj = reinterpret_cast<float*>(sm_ptr + kSlmInjOff);
        auto* sh_w   = reinterpret_cast<float*>(sm_ptr + kSlmWOff);
        auto* sh_sg  = reinterpret_cast<float*>(sm_ptr + kSlmSgOff);
        auto* sh_sc  = reinterpret_cast<float*>(sm_ptr + kSlmScOff);

        // Read inj_prev into shared memory before inj_next can be overwritten (callers may alias inj_prev == inj_next).
        if constexpr (MODE != 0) {
            if (tid < BM * HC) {
                const int m = tid / HC;
                const int c = tid - m * HC;
                sh_sc[tid] = (m < live)
                                 ? (2.0f * sigmoidf_(inj_prev[(size_t) (t0 + m) * (size_t) inj_ld + (size_t) c] *
                                                     (1.0f / (float) HC)))
                                 : 0.0f;
            }
            if constexpr (MODE == 1 || MODE == 5) sycl::group_barrier(grp);
        }

        float4 bo_lo[BM], bo_hi[BM];
        if constexpr (MODE == 1) {
#pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (m < live) {
                    const float* p = bo + (size_t) (t0 + m) * Nt + d;
                    bo_lo[m] = *reinterpret_cast<const float4*>(p);
                    bo_hi[m] = *reinterpret_cast<const float4*>(p + 4);
                } else {
                    bo_lo[m] = float4(0.0f);
                    bo_hi[m] = float4(0.0f);
                }
            }
        } else if constexpr (MODE == 5) {
            const auto* bp16 = reinterpret_cast<const uint16_t*>(bo);
#pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (m < live) {
                    const sycl::uint4 u = *reinterpret_cast<const sycl::uint4*>(bp16 + (size_t) (t0 + m) * Nt + d);
                    unpack_bf16x8(u, bo_lo[m], bo_hi[m]);
                } else {
                    bo_lo[m] = float4(0.0f);
                    bo_hi[m] = float4(0.0f);
                }
            }
        } else if constexpr (MODE >= 2 && MODE <= 4) {
            constexpr bool BF16_DM = (MODE == 3 || MODE == 4);
            constexpr bool BF16_SH = (MODE == 4);
            if (tid < BM * k) {
                const int m = tid / k;
                const int e = tid - m * k;
                if (m < live) {
                    const int64_t tok = t0 + m;
                    const float we = w_exp[(size_t) tok * (size_t) k + (size_t) e];
                    sh_w[m * kMaxK + e] = we;
                    sh_row[m * kMaxK + e] =
                        (we != 0.0f) ? (slot ? (int64_t) slot[(size_t) tok * (size_t) k + (size_t) e] : (tok * k + e))
                                     : -1;
                } else {
                    sh_w[m * kMaxK + e] = 0.0f;
                    sh_row[m * kMaxK + e] = -1;
                }
            }
            if (tid < BM) {
                sh_sg[tid] = (tid < live && sg_ptr != nullptr) ? sigmoidf_(sg_ptr[t0 + tid]) : 1.0f;
            }
            sycl::group_barrier(grp);

            auto load_dm8 = [&](int64_t row, float4& lo, float4& hi) {
                if constexpr (BF16_DM) {
                    const sycl::uint4 u = *(reinterpret_cast<const sycl::uint4*>(Dm) + (size_t) row * kN8 + tid);
                    unpack_bf16x8(u, lo, hi);
                } else {
                    const float4* p = reinterpret_cast<const float4*>(Dm) + (size_t) row * kN4 + (size_t) tid * 2u;
                    lo = p[0];
                    hi = p[1];
                }
            };
            auto load_sh8 = [&](int64_t row, float4& lo, float4& hi) {
                if constexpr (BF16_SH) {
                    const sycl::uint4 u = *(reinterpret_cast<const sycl::uint4*>(shared) + (size_t) row * kN8 + tid);
                    unpack_bf16x8(u, lo, hi);
                } else {
                    const float4* p = reinterpret_cast<const float4*>(shared) + (size_t) row * kN4 + (size_t) tid * 2u;
                    lo = p[0];
                    hi = p[1];
                }
            };
#pragma unroll
            for (int m = 0; m < BM; ++m) {
                bo_lo[m] = float4(0.0f);
                bo_hi[m] = float4(0.0f);
            }
            for (int e = 0; e < k; ++e) {
#pragma unroll
                for (int m = 0; m < BM; ++m) {
                    const float we = sh_w[m * kMaxK + e];
                    const int64_t re = sh_row[m * kMaxK + e];
                    if (we != 0.0f && re >= 0) {
#pragma clang fp contract(off)
                        float4 vlo, vhi;
                        load_dm8(re, vlo, vhi);
                        bo_lo[m] = float4(bo_lo[m].x() + vlo.x() * we, bo_lo[m].y() + vlo.y() * we,
                                          bo_lo[m].z() + vlo.z() * we, bo_lo[m].w() + vlo.w() * we);
                        bo_hi[m] = float4(bo_hi[m].x() + vhi.x() * we, bo_hi[m].y() + vhi.y() * we,
                                          bo_hi[m].z() + vhi.z() * we, bo_hi[m].w() + vhi.w() * we);
                    }
                }
            }
            if (shared != nullptr) {
#pragma unroll
                for (int m = 0; m < BM; ++m) {
                    if (m < live) {
#pragma clang fp contract(off)
                        float4 slo, shi;
                        load_sh8(t0 + m, slo, shi);
                        if (sg_ptr != nullptr) {
                            const float sg_s = sh_sg[m];
                            slo = float4(slo.x() * sg_s, slo.y() * sg_s, slo.z() * sg_s, slo.w() * sg_s);
                            shi = float4(shi.x() * sg_s, shi.y() * sg_s, shi.z() * sg_s, shi.w() * sg_s);
                        }
                        bo_lo[m] = float4(bo_lo[m].x() + slo.x(), bo_lo[m].y() + slo.y(), bo_lo[m].z() + slo.z(),
                                          bo_lo[m].w() + slo.w());
                        bo_hi[m] = float4(bo_hi[m].x() + shi.x(), bo_hi[m].y() + shi.y(), bo_hi[m].z() + shi.z(),
                                          bo_hi[m].w() + shi.w());
                    }
                }
            }
        }

        float inj_acc[BM][HC];
#pragma unroll
        for (int m = 0; m < BM; ++m) {
#pragma unroll
            for (int co = 0; co < HC; ++co) inj_acc[m][co] = 0.0f;
        }

        for (int c = 0; c < HC; ++c) {
            const float* wn_p = w_norm_next + (size_t) c * Nt + d;
            const float4 w_lo = *reinterpret_cast<const float4*>(wn_p);
            const float4 w_hi = *reinterpret_cast<const float4*>(wn_p + 4);
            float4 vx_lo[BM], vx_hi[BM];
            float ss[BM];
#pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (m < live) {
                    const int64_t row = (t0 + m) * HC + c;
                    float4 r_lo, r_hi;
                    if constexpr (R_F16) {
                        const sycl::uint4 ru = *reinterpret_cast<const sycl::uint4*>(
                            reinterpret_cast<const uint16_t*>(R) + (size_t) row * Nt + d);
                        r_lo = float4(f16_gpu::f32_from_f16((uint16_t) ru.x()),
                                      f16_gpu::f32_from_f16((uint16_t) (ru.x() >> 16)),
                                      f16_gpu::f32_from_f16((uint16_t) ru.y()),
                                      f16_gpu::f32_from_f16((uint16_t) (ru.y() >> 16)));
                        r_hi = float4(f16_gpu::f32_from_f16((uint16_t) ru.z()),
                                      f16_gpu::f32_from_f16((uint16_t) (ru.z() >> 16)),
                                      f16_gpu::f32_from_f16((uint16_t) ru.w()),
                                      f16_gpu::f32_from_f16((uint16_t) (ru.w() >> 16)));
                    } else {
                        const float* rp = R + (size_t) row * Nt + d;
                        r_lo = *reinterpret_cast<const float4*>(rp);
                        r_hi = *reinterpret_cast<const float4*>(rp + 4);
                    }
                    float4 x_lo, x_hi;
                    if constexpr (MODE == 0) {
                        x_lo = r_lo;
                        x_hi = r_hi;
                    } else {
                        const float scc = sh_sc[m * HC + c];
                        x_lo = float4(sycl::fma(bo_lo[m].x(), scc, r_lo.x()), sycl::fma(bo_lo[m].y(), scc, r_lo.y()),
                                      sycl::fma(bo_lo[m].z(), scc, r_lo.z()), sycl::fma(bo_lo[m].w(), scc, r_lo.w()));
                        x_hi = float4(sycl::fma(bo_hi[m].x(), scc, r_hi.x()), sycl::fma(bo_hi[m].y(), scc, r_hi.y()),
                                      sycl::fma(bo_hi[m].z(), scc, r_hi.z()), sycl::fma(bo_hi[m].w(), scc, r_hi.w()));
                        if constexpr (R_F16) {
                            *reinterpret_cast<sycl::uint4*>(
                                reinterpret_cast<uint16_t*>(R) + (size_t) row * Nt + d) =
                                sycl::uint4((uint32_t) f16_gpu::hf_sat(x_lo.x()) | ((uint32_t) f16_gpu::hf_sat(x_lo.y()) << 16),
                                            (uint32_t) f16_gpu::hf_sat(x_lo.z()) | ((uint32_t) f16_gpu::hf_sat(x_lo.w()) << 16),
                                            (uint32_t) f16_gpu::hf_sat(x_hi.x()) | ((uint32_t) f16_gpu::hf_sat(x_hi.y()) << 16),
                                            (uint32_t) f16_gpu::hf_sat(x_hi.z()) | ((uint32_t) f16_gpu::hf_sat(x_hi.w()) << 16));
                        } else {
                            float* rp = R + (size_t) row * Nt + d;
                            *reinterpret_cast<float4*>(rp) = x_lo;
                            *reinterpret_cast<float4*>(rp + 4) = x_hi;
                        }
                    }
                    vx_lo[m] = x_lo;
                    vx_hi[m] = x_hi;
                    float s = sycl::fma(x_lo.x(), x_lo.x(), 0.0f);
                    s = sycl::fma(x_lo.y(), x_lo.y(), s);
                    s = sycl::fma(x_lo.z(), x_lo.z(), s);
                    s = sycl::fma(x_lo.w(), x_lo.w(), s);
                    s = sycl::fma(x_hi.x(), x_hi.x(), s);
                    s = sycl::fma(x_hi.y(), x_hi.y(), s);
                    s = sycl::fma(x_hi.z(), x_hi.z(), s);
                    ss[m] = sycl::fma(x_hi.w(), x_hi.w(), s);
                } else {
                    vx_lo[m] = float4(0.0f);
                    vx_hi[m] = float4(0.0f);
                    ss[m] = 0.0f;
                }
            }
            float* sh_c = sh_red + (ptrdiff_t) c * BM * kWarps;
#pragma unroll
            for (int m = 0; m < BM; ++m) {
                const float ws = warp_sum(sg, ss[m]);
                if (lane == 0) sh_c[m * kWarps + warp] = ws;
            }
            sycl::group_barrier(grp);

            float rs[BM];
#pragma unroll
            for (int m = 0; m < BM; ++m) {
                float tot = 0.0f;
#pragma unroll
                for (int w = 0; w < kWarps; ++w) tot += sh_c[m * kWarps + w];
                rs[m] = sycl::rsqrt(tot / (float) Nt + eps);
            }
            if (tid == 0 && rs_out != nullptr) {
#pragma unroll
                for (int m = 0; m < BM; ++m) {
                    if (m < live) rs_out[(t0 + m) * HC + c] = rs[m];
                }
            }

            sycl::uint4 xh_u[BM];
#pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (m < live) {
                    const int64_t row = (t0 + m) * HC + c;
                    const float4 vlo = vx_lo[m] * (rs[m] * w_lo);
                    const float4 vhi = vx_hi[m] * (rs[m] * w_hi);
                    const sycl::uint4 pu(pack_bf16x2(vlo.x(), vlo.y()), pack_bf16x2(vlo.z(), vlo.w()),
                                         pack_bf16x2(vhi.x(), vhi.y()), pack_bf16x2(vhi.z(), vhi.w()));
                    *reinterpret_cast<sycl::uint4*>(xn16 + (size_t) row * Nt + d) = pu;
                    xh_u[m] = pu;
                } else {
                    xh_u[m] = sycl::uint4(0u);
                }
            }
            if (do_inj) {
                float4 xrf_lo[BM], xrf_hi[BM];
#pragma unroll
                for (int m = 0; m < BM; ++m) unpack_bf16x8(xh_u[m], xrf_lo[m], xrf_hi[m]);
#pragma unroll
                for (int co = 0; co < HC; ++co) {
                    const sycl::uint4 wiu = *reinterpret_cast<const sycl::uint4*>(
                        w_inj_next + (size_t) co * Dt + (size_t) c * Nt + (size_t) d);
                    float4 wi_lo, wi_hi;
                    unpack_bf16x8(wiu, wi_lo, wi_hi);
#pragma unroll
                    for (int m = 0; m < BM; ++m) {
                        if (m < live) {
                            float acc = inj_acc[m][co];
                            acc = sycl::fma(xrf_lo[m].x(), wi_lo.x(), acc);
                            acc = sycl::fma(xrf_lo[m].y(), wi_lo.y(), acc);
                            acc = sycl::fma(xrf_lo[m].z(), wi_lo.z(), acc);
                            acc = sycl::fma(xrf_lo[m].w(), wi_lo.w(), acc);
                            acc = sycl::fma(xrf_hi[m].x(), wi_hi.x(), acc);
                            acc = sycl::fma(xrf_hi[m].y(), wi_hi.y(), acc);
                            acc = sycl::fma(xrf_hi[m].z(), wi_hi.z(), acc);
                            acc = sycl::fma(xrf_hi[m].w(), wi_hi.w(), acc);
                            inj_acc[m][co] = acc;
                        }
                    }
                }
            }
        }

        if (do_inj) {
#pragma unroll
            for (int m = 0; m < BM; ++m) {
#pragma unroll
                for (int co = 0; co < HC; ++co) {
                    const float wv = warp_sum(sg, inj_acc[m][co]);
                    if (lane == 0) sh_inj[(m * HC + co) * kWarps + warp] = wv;
                }
            }
            sycl::group_barrier(grp);
            if (tid < BM * HC) {
                const int m = tid / HC;
                const int co = tid - m * HC;
                if (m < live) {
                    float tot = 0.0f;
#pragma unroll
                    for (int w = 0; w < kWarps; ++w) tot += sh_inj[tid * kWarps + w];
                    inj_next[(size_t) (t0 + m) * HC + (size_t) co] = tot;
                }
            }
        }
    }
};

template <int Nt, int MODE, bool R_F16 = false>
bool launch_hc_write_wm(sycl::queue& q, const void* Dm, const int32_t* slot, const float* w_exp, const void* shared,
                        const float* sg_ptr, int k, float* R, const float* bo, const float* inj_prev, int64_t inj_ld,
                        const float* w_norm_next, const uint16_t* w_inj_next, float eps, float* rs_out, uint16_t* xn16,
                        float* inj_next, int64_t T, void* stream) {
    using K = HcWriteWmKernel<Nt, MODE, R_F16>;
    const sycl::device d = q.get_device();
    if (!has_form(d, MatrixForm::wmma) && !has_form(d, MatrixForm::mma_s8)) return false;
    if (!xe::has_sub_group(d, 32)) return false;
    if (d.get_info<sycl::info::device::max_work_group_size>() < (size_t) K::kWg) return false;
    if (xe::kernel_work_group<K>(q) < (size_t) K::kWg) return false;
    if ((reinterpret_cast<uintptr_t>(R) & 15u) != 0u) return false;
    if ((reinterpret_cast<uintptr_t>(w_norm_next) & 15u) != 0u) return false;
    if ((reinterpret_cast<uintptr_t>(xn16) & 15u) != 0u) return false;
    if (w_inj_next != nullptr && (reinterpret_cast<uintptr_t>(w_inj_next) & 15u) != 0u) return false;
    if constexpr (MODE == 1 || MODE == 5) {
        if ((reinterpret_cast<uintptr_t>(bo) & 15u) != 0u) return false;
    } else if constexpr (MODE >= 2 && MODE <= 4) {
        if (k <= 0 || k > K::kMaxK) return false;
        if ((reinterpret_cast<uintptr_t>(Dm) & 15u) != 0u) return false;
        if (shared != nullptr && (reinterpret_cast<uintptr_t>(shared) & 15u) != 0u) return false;
    }
    const size_t groups = (size_t) ((T + K::BM - 1) / K::BM);
    const auto ev = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint8_t, 1> sm(sycl::range<1>(K::kSlmBytes), h);
        h.parallel_for(sycl::nd_range<1>(groups * (size_t) K::kWg, (size_t) K::kWg),
                       K{Dm, slot, w_exp, shared, sg_ptr, k, R, bo, inj_prev, inj_ld, w_norm_next, w_inj_next, eps,
                         rs_out, xn16, inj_next, T, sm});
    });
    if (!stream) core::Runtime::get().wait(ev, "hc_write_wm");
    return true;
}

template <int N, int LR>
bool launch_fused_gr_up_mix_wm(sycl::queue& q, const uint16_t* lo16, const uint16_t* w_up, const uint16_t* xn16,
                               float* mixed, uint16_t* mixed16, int64_t T, void* stream, uint16_t* mixed_h,
                               uint16_t* mixed16_lo) {
    if (T <= 0) return true;
    using K = FusedGrUpMixWmKernel<N, LR>;
    const sycl::device d = q.get_device();
    if (d.get_info<sycl::info::device::local_mem_size>() < K::kSmemBytes ||
        d.get_info<sycl::info::device::max_work_group_size>() < (size_t) K::WG)
        return false;
    if (((reinterpret_cast<uintptr_t>(lo16) | reinterpret_cast<uintptr_t>(w_up)) & 15u) != 0u) return false;
    const size_t t_tiles = (size_t) ((T + K::BM - 1) / K::BM);
    const size_t d_tiles = (size_t) (N / K::BN);
    const auto ev = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::vec<uint32_t, 4>, 1> smem(sycl::range<1>(K::kSmemV4), h);
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>(t_tiles, d_tiles * (size_t) K::WG),
                                         sycl::range<2>(1, (size_t) K::WG)),
                       K{lo16, w_up, xn16, mixed, mixed16, mixed_h, mixed16_lo, T, smem});
    });
    if (!stream) core::Runtime::get().wait(ev, "fused_gr_up_mix_wm");
    return true;
}

template <int N, int LR>
bool dispatch_fused_gr_up_mix(sycl::queue& q, int p, const uint16_t* lo16, const uint16_t* w_up, const uint16_t* xn16,
                              float* mixed, uint16_t* mixed16, int64_t T, void* stream, uint16_t* mixed_h,
                              uint16_t* mixed16_lo) {
    if (p == 0) { launch_fused_gr_up_mix<0, N, LR>(q, lo16, w_up, xn16, mixed, mixed16, T, stream, mixed_h, mixed16_lo); return true; }
    if (p == 1) { launch_fused_gr_up_mix<1, N, LR>(q, lo16, w_up, xn16, mixed, mixed16, T, stream, mixed_h, mixed16_lo); return true; }
    if (p == 2) {
        using KNv = FusedGrUpMixNvKernel<N, LR>;
        const bool aligned = ((reinterpret_cast<uintptr_t>(lo16) | reinterpret_cast<uintptr_t>(w_up)) & 15u) == 0u &&
                             (reinterpret_cast<uintptr_t>(xn16) & 3u) == 0u &&
                             (mixed == nullptr || (reinterpret_cast<uintptr_t>(mixed) & 7u) == 0u) &&
                             (mixed16 == nullptr || (reinterpret_cast<uintptr_t>(mixed16) & 3u) == 0u) &&
                             (mixed_h == nullptr || (reinterpret_cast<uintptr_t>(mixed_h) & 3u) == 0u) &&
                             (mixed16_lo == nullptr || (reinterpret_cast<uintptr_t>(mixed16_lo) & 3u) == 0u);
        static const bool nv_ptx_on = strata::env_auto("GR_UP_PTX") != 0;
        if (nv_ptx_on && aligned &&
            q.get_device().get_info<sycl::info::device::local_mem_size>() >= KNv::kSmemBytes &&
            fused_gr_nv_mma_built(q)) {
            const size_t t_tiles = (size_t) ((T + KNv::BM - 1) / KNv::BM);
            const size_t d_tiles = (size_t) (N / KNv::BN);
            const auto ev = q.submit([&](sycl::handler& h) {
                sycl::local_accessor<sycl::vec<uint32_t, 4>, 1> smem(sycl::range<1>(KNv::kSmemV4), h);
                h.parallel_for(sycl::nd_range<2>(sycl::range<2>(t_tiles, d_tiles * (size_t) KNv::WG),
                                                 sycl::range<2>(1, (size_t) KNv::WG)),
                               KNv{lo16, w_up, xn16, mixed, mixed16, mixed_h, mixed16_lo, T, smem});
            });
            if (!stream) core::Runtime::get().wait(ev, "fused_gr_up_mix_bf16");
            return true;
        }
        launch_fused_gr_up_mix<2, N, LR>(q, lo16, w_up, xn16, mixed, mixed16, T, stream, mixed_h, mixed16_lo);
        return true;
    }
    if (p == 3) {
        if (launch_fused_gr_up_mix_wm<N, LR>(q, lo16, w_up, xn16, mixed, mixed16, T, stream, mixed_h, mixed16_lo))
            return true;
        launch_fused_gr_up_mix<3, N, LR>(q, lo16, w_up, xn16, mixed, mixed16, T, stream, mixed_h, mixed16_lo);
        return true;
    }
    return false;
}

// ---- Xe1 (SIMD8 XMX, 128-GRF) BF16 FusedGrDownSiluKernel (BM=64, BN=64, BK=32, 16 KiB SLM, 0 B spill) ----
template <int N, int LR>
struct FusedGrDownSiluXe1Kernel {
    using Ops = Bf16JmOps<8, 8, 16, 8>;
    static constexpr int D = N * HC;
    static constexpr int TM = Ops::TM, TN = Ops::TN, TK = Ops::TK, SG = Ops::SG;
    static constexpr int WGM = 4, WGN = 4, SGM = 2, SGN = 2;
    static constexpr int NSG = WGM * WGN;       // 16
    static constexpr int WG = NSG * SG;         // 128
    static constexpr int BM = WGM * SGM * TM;   // 64
    static constexpr int BN = WGN * SGN * TN;   // 64
    static constexpr int BK = 32;
    static constexpr int LD = BK + 8;           // 40 (16-byte aligned, bank-conflict padded)
    static constexpr size_t kABBytes = (size_t) (BM + BN) * (size_t) LD * 2u;         // 10240 B
    static constexpr size_t kOutBytes = (size_t) NSG * (size_t) (SGM * SGN * TM * TN) * 4u;  // 16384 B
    static constexpr size_t kSmemBytes = kABBytes > kOutBytes ? kABBytes : kOutBytes;
    static constexpr size_t kSmemV4 = (kSmemBytes + 15u) / 16u;
    static_assert(D % BK == 0 && LR % BN == 0);

    const uint16_t* xn16;
    const uint16_t* w_down;
    uint16_t* lo16;
    int64_t T;
    sycl::local_accessor<sycl::vec<uint32_t, 4>, 1> smem;

    [[sycl::reqd_work_group_size(1, WG), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(SG))]]
    void operator()(sycl::nd_item<2> it) const {
#if defined(__SYCL_DEVICE_ONLY__) && !defined(__NVPTX__) && !defined(__AMDGCN__)
        if constexpr (!built_bf16_path(1)) {
            (void) it;
            return;
        } else {
            const auto grp = it.get_group();
            const auto sg = it.get_sub_group();
            const int64_t t0 = (int64_t) it.get_group(0) * BM;
            const int64_t n0 = (int64_t) it.get_group(1) * BN;
            const int tid = (int) it.get_local_id(1);
            const int sg_id = (int) sg.get_group_linear_id();
            const int lane = (int) sg.get_local_linear_id();
            const int sg_m = sg_id / WGN;
            const int sg_n = sg_id - sg_m * WGN;

            auto* sm_bytes = reinterpret_cast<uint8_t*>(
                smem.template get_multi_ptr<sycl::access::decorated::no>().get());
            auto* s_a = reinterpret_cast<uint16_t*>(sm_bytes);
            auto* s_b = s_a + (size_t) BM * LD;

            typename Ops::C acc[SGM][SGN];
#pragma unroll
            for (int mt = 0; mt < SGM; ++mt) {
#pragma unroll
                for (int nt = 0; nt < SGN; ++nt) Ops::zero(sg, acc[mt][nt]);
            }

            constexpr int kBk8 = BK / 8;  // 4 vec<uint16_t, 8> per row
            for (int k0 = 0; k0 < D; k0 += BK) {
                for (int idx = tid; idx < BM * kBk8; idx += WG) {
                    const int r = idx / kBk8;
                    const int c8 = idx - r * kBk8;
                    auto* dst = reinterpret_cast<sycl::vec<uint16_t, 8>*>(s_a + (size_t) r * LD + (size_t) c8 * 8u);
                    const int64_t t = t0 + r;
                    if (t < T) {
                        *dst = *reinterpret_cast<const sycl::vec<uint16_t, 8>*>(
                            xn16 + t * D + (int64_t) (k0 + c8 * 8));
                    } else {
                        *dst = sycl::vec<uint16_t, 8>((uint16_t) 0u);
                    }
                }
                for (int idx = tid; idx < BN * kBk8; idx += WG) {
                    const int r = idx / kBk8;
                    const int c8 = idx - r * kBk8;
                    auto* dst = reinterpret_cast<sycl::vec<uint16_t, 8>*>(s_b + (size_t) r * LD + (size_t) c8 * 8u);
                    *dst = *reinterpret_cast<const sycl::vec<uint16_t, 8>*>(
                        w_down + (n0 + r) * D + (int64_t) (k0 + c8 * 8));
                }
                sycl::group_barrier(grp);

#pragma unroll
                for (int kk = 0; kk < BK / TK; ++kk) {
                    typename Ops::A af[SGM];
#pragma unroll
                    for (int mt = 0; mt < SGM; ++mt) {
                        const int row_off = (sg_m * SGM + mt) * TM;
                        Ops::load_a(sg, af[mt], s_a + (size_t) row_off * LD + (size_t) (kk * TK), LD);
                    }
#pragma unroll
                    for (int nt = 0; nt < SGN; ++nt) {
                        typename Ops::Bc bf;
                        const int b_row = (sg_n * SGN + nt) * TN;
                        Ops::load_b(sg, bf, s_b + (size_t) b_row * LD + (size_t) (kk * TK), LD);
#pragma unroll
                        for (int mt = 0; mt < SGM; ++mt) Ops::mad(sg, acc[mt][nt], af[mt], bf);
                    }
                }
                sycl::group_barrier(grp);
            }

            constexpr int kTileElems = TM * TN;
            constexpr int kSgElems = SGM * SGN * kTileElems;
            float* s_out = reinterpret_cast<float*>(sm_bytes) + (size_t) sg_id * kSgElems;
#pragma unroll
            for (int mt = 0; mt < SGM; ++mt) {
#pragma unroll
                for (int nt = 0; nt < SGN; ++nt) {
                    Ops::store(sg, acc[mt][nt], s_out + (size_t) (mt * SGN + nt) * kTileElems, TN);
                }
            }
            sycl::group_barrier(grp);

            const int64_t t_sg = t0 + (int64_t) (sg_m * SGM * TM);
            const int64_t n_sg = n0 + (int64_t) (sg_n * SGN * TN);
#pragma unroll
            for (int mt = 0; mt < SGM; ++mt) {
#pragma unroll
                for (int nt = 0; nt < SGN; ++nt) {
                    const float* tile = s_out + (size_t) (mt * SGN + nt) * kTileElems;
#pragma unroll
                    for (int i = 0; i < kTileElems / SG; ++i) {
                        const int idx = lane + i * SG;
                        const int rr = idx / TN;
                        const int cc = idx - rr * TN;
                        const int64_t t = t_sg + (int64_t) (mt * TM + rr);
                        if (t < T) {
                            const float x = tile[idx] * (1.0f / (float) HC);
                            const float sv = x / (1.0f + sycl::exp(-x));
                            lo16[t * LR + n_sg + (int64_t) (nt * TN + cc)] = bf16_from_f32(sv);
                        }
                    }
                }
            }
        }
#else
        (void) it;
#endif
    }
};

template <int N, int LR>
void launch_fused_gr_down_silu_xe1(sycl::queue& q, const uint16_t* xn16, const uint16_t* w_down, uint16_t* lo16,
                                   int64_t T, void* stream) {
    using K = FusedGrDownSiluXe1Kernel<N, LR>;
    const size_t t_tiles = (size_t) ((T + K::BM - 1) / K::BM);
    const size_t n_tiles = (size_t) (LR / K::BN);
    const auto ev = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::vec<uint32_t, 4>, 1> smem(sycl::range<1>(K::kSmemV4), h);
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>(t_tiles, n_tiles * (size_t) K::WG),
                                         sycl::range<2>(1, (size_t) K::WG)),
                       K{xn16, w_down, lo16, T, smem});
    });
    if (!stream) core::Runtime::get().wait(ev, "fused_gr_down_silu_xe1");
}

// Model-agnostic 2-stage XOR-swizzled RDNA3/4 WMMA BF16 fused HC down+silu kernel (BM=64, BN=64, BK=64, 4 waves = 128
// threads, 32 KiB LDS -> 2 WGs/CU, 0 bank conflicts, 1 barrier/step, zero-LDS / zero-barrier register epilogue).
struct FusedGrDownSiluWmKernel {
    static constexpr int BM = 64;
    static constexpr int BN = 64;
    static constexpr int BK = 64;
    static constexpr int WGM = 2, WGN = 2;
    [[maybe_unused]] static constexpr int SGM = 2, SGN = 2;
    static constexpr int NSG = WGM * WGN;                         // 4 waves
    static constexpr int WG = NSG * 32;                           // 128 threads
    static constexpr size_t kSaHalves = (size_t) BM * BK;         // 4096 halves (8 KiB)
    static constexpr size_t kSbHalves = (size_t) BN * BK;         // 4096 halves (8 KiB)
    static constexpr size_t kStageHalves = kSaHalves + kSbHalves; // 8192 halves (16 KiB)
    static constexpr size_t kSmemBytes = 2u * kStageHalves * 2u;  // 32 KiB <= 64 KiB (2 WGs/CU)
    static constexpr size_t kSmemV4 = kSmemBytes / 16u;

    const uint16_t* xn16;
    const uint16_t* w_down;
    uint16_t* lo16;
    int64_t T;
    int64_t D;
    int64_t LR;
    sycl::local_accessor<sycl::vec<uint32_t, 4>, 1> smem;

    [[sycl::reqd_work_group_size(1, WG), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(32))]]
    void operator()(sycl::nd_item<2> it) const {
#if STRATA_AMD_WMMA
        const auto grp = it.get_group();
        const auto sg = it.get_sub_group();
        const int64_t t0 = (int64_t) it.get_group(0) * BM;
        const int64_t n0 = (int64_t) it.get_group(1) * BN;
        const int tid = (int) it.get_local_id(1);
        const int sg_id = (int) sg.get_group_linear_id();
        const int lane = (int) sg.get_local_linear_id();
        const int sg_m = sg_id / WGN;  // 0..1
        const int sg_n = sg_id % WGN;  // 0..1
        const int lo = lane & 15;
        const int hi = lane >> 4;

        auto* sm_base = reinterpret_cast<uint16_t*>(
            smem.template get_multi_ptr<sycl::access::decorated::no>().get());

        xe::wmma::C acc[SGM][SGN];
#pragma unroll
        for (int mt = 0; mt < SGM; ++mt) {
#pragma unroll
            for (int nt = 0; nt < SGN; ++nt) xe::wmma::fill(sg, acc[mt][nt], 0.0f);
        }

        // 128 threads load 64x64 s_a (4 vec8/thr) and 64x64 s_b (4 vec8/thr) with clamped unconditional loads.
        using V8 = sycl::vec<uint16_t, 8>;
        const int r0 = tid >> 3;  // 0..15
        const int c8 = tid & 7;   // 0..7
        const int sc = xe::wmma::swiz_chunk<BK>(r0, c8);
        const int64_t t_last = T - 1;

        auto load_a = [&](int64_t k0, V8 (&av)[4]) {
            const int64_t ko = k0 + (int64_t) (c8 * 8);
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const int64_t rt = t0 + r0 + m * 16;
                const int64_t tr = (rt <= t_last) ? rt : t_last;
                av[m] = *reinterpret_cast<const V8*>(xn16 + tr * D + ko);
            }
        };
        auto load_b = [&](int64_t k0, V8 (&bv)[4]) {
            const int64_t ko = k0 + (int64_t) (c8 * 8);
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                bv[m] = *reinterpret_cast<const V8*>(w_down + (n0 + r0 + m * 16) * D + ko);
            }
        };
        auto store_lds = [&](int stage, const V8 (&av)[4], const V8 (&bv)[4]) {
            uint16_t* s_a = sm_base + (size_t) stage * kStageHalves;
            uint16_t* s_b = s_a + kSaHalves;
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const size_t roff = (size_t) (r0 + m * 16) * BK + (size_t) sc * 8u;
                *reinterpret_cast<V8*>(s_a + roff) = av[m];
                *reinterpret_cast<V8*>(s_b + roff) = bv[m];
            }
        };

        const int64_t n_steps = D / BK;
        V8 av[4], bv[4];
        load_a(0, av);
        load_b(0, bv);
        store_lds(0, av, bv);
        sycl::group_barrier(grp);

        for (int64_t step = 0; step < n_steps; ++step) {
            const int cur = (int) (step & 1);
            const int nxt = cur ^ 1;
            const bool has_next = (step + 1 < n_steps);
            // Keep only the activation tile prefetched across the WMMA: the cache-resident weight tile loads after
            // the products (cutting the per-work-item spill 144 -> 80 B).
            if (has_next) load_a((step + 1) * BK, av);

            const uint16_t* s_a = sm_base + (size_t) cur * kStageHalves;
            const uint16_t* s_b = s_a + kSaHalves;
#pragma unroll
            for (int kk = 0; kk < BK / 16; ++kk) {
                xe::wmma::A<uint16_t> af[SGM];
#pragma unroll
                for (int mt = 0; mt < SGM; ++mt) {
                    xe::wmma::load_swiz<uint16_t, BK>(sg, af[mt], s_a, (sg_m * SGM + mt) * 16, kk * 16);
                }
#pragma unroll
                for (int nt = 0; nt < SGN; ++nt) {
                    xe::wmma::Bc<uint16_t> bf;
                    xe::wmma::load_swiz<uint16_t, BK>(sg, bf, s_b, (sg_n * SGN + nt) * 16, kk * 16);
#pragma unroll
                    for (int mt = 0; mt < SGM; ++mt) xe::wmma::mad(sg, acc[mt][nt], af[mt], bf, acc[mt][nt]);
                }
            }
            if (has_next) {
                load_b((step + 1) * BK, bv);
                store_lds(nxt, av, bv);
                sycl::group_barrier(grp);
            }
        }

        constexpr float kInvHc = 1.0f / (float) HC;
#pragma unroll
        for (int mt = 0; mt < SGM; ++mt) {
            const int64_t t_base = t0 + (int64_t) ((sg_m * SGM + mt) * 16);
#pragma unroll
            for (int nt = 0; nt < SGN; ++nt) {
                const int64_t col = n0 + (int64_t) ((sg_n * SGN + nt) * 16 + lo);
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int64_t t = t_base + (int64_t) xe::wmma::row_of(hi, e);
                    if (t < T) {
                        const float x = acc[mt][nt].v[e] * kInvHc;
                        lo16[t * LR + col] = bf16_from_f32(x * sigmoidf_(x));
                    }
                }
            }
        }
#else
        (void) it;
#endif
    }
};

// Model-agnostic 3-stage cp.async + mma.sync BF16 fused HC down+silu kernel for NVIDIA SM80+ (BM=64, BN=64, BK=32,
// 4 warps = 128 threads, 24 KiB SMEM -> 2 WGs/SM and zero wave tail at bt=2048). Works for any D % 32 == 0, LR % 64 == 0.
struct FusedGrDownSiluNvKernel {
    static constexpr int BM = 64;
    static constexpr int BN = 64;
    static constexpr int BK = 32;
    static constexpr int WG = 128;
    static constexpr int kStages = 3;
    static constexpr int kRowBytes = BK * 2;                                      // 64 B
    static constexpr int kSaBytes = BM * kRowBytes;                               // 4096 B
    static constexpr int kSbBytes = BN * kRowBytes;                               // 4096 B
    static constexpr int kStageBytes = kSaBytes + kSbBytes;                       // 8192 B
    static constexpr size_t kSmemBytes = (size_t) kStages * (size_t) kStageBytes; // 24576 B (2 WGs/SM on sm_80+)
    static constexpr size_t kSmemV4 = kSmemBytes / 16u;

    const uint16_t* xn16;
    const uint16_t* w_down;
    uint16_t* lo16;
    int64_t T;
    int64_t D;
    int64_t LR;
    sycl::local_accessor<sycl::vec<uint32_t, 4>, 1> smem;

    [[sycl::reqd_work_group_size(1, WG), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(32))]]
    void operator()(sycl::nd_item<2> it) const {
#if STRATA_NV_MMA
        const auto grp = it.get_group();
        const int64_t t0 = (int64_t) it.get_group(0) * BM;
        const int64_t n0 = (int64_t) it.get_group(1) * BN;
        const int lid = (int) it.get_local_id(1);
        const int warp = lid >> 5;
        const int lane = lid & 31;
        const int wm = warp >> 1;  // 0..1 (32 tokens/warp)
        const int wn = warp & 1;   // 0..1 (32 cols/warp)
        const int l_row = lane & 15;
        const int l_hi = lane >> 4;
        const int gi = lane >> 2;
        const int tig = lane & 3;

        auto* base_u8 = reinterpret_cast<uint8_t*>(
            smem.template get_multi_ptr<sycl::access::decorated::no>().get());

        // 128 threads load 64x32 sA (2 cp.async/thr) and 64x32 sB (2 cp.async/thr).
        const int ld_r = lid >> 2;  // 0..31
        const int ld_c16 = lid & 3;
        const int ld_sw = ld_c16 ^ ((ld_r >> 1) & 3);
        const int64_t ld_tok0 = t0 + ld_r;
        const int64_t ld_tok1 = t0 + ld_r + 32;
        const bool a0_ok = ld_tok0 < T;
        const bool a1_ok = ld_tok1 < T;

        auto issue_stage = [&](int64_t step, int stage) {
            const int64_t k0 = step * BK + (int64_t) ld_c16 * 8;
            uint8_t* st = base_u8 + (size_t) stage * kStageBytes;
            uint8_t* sA = st;
            uint8_t* sB = st + kSaBytes;
            xe::nv::cp_async_cg(sA + (size_t) (ld_r * kRowBytes + ld_sw * 16),
                                a0_ok ? (xn16 + ld_tok0 * D + k0) : xn16, a0_ok);
            xe::nv::cp_async_cg(sA + (size_t) ((ld_r + 32) * kRowBytes + ld_sw * 16),
                                a1_ok ? (xn16 + ld_tok1 * D + k0) : xn16, a1_ok);
            xe::nv::cp_async_cg(sB + (size_t) (ld_r * kRowBytes + ld_sw * 16),
                                w_down + (n0 + ld_r) * D + k0, true);
            xe::nv::cp_async_cg(sB + (size_t) ((ld_r + 32) * kRowBytes + ld_sw * 16),
                                w_down + (n0 + ld_r + 32) * D + k0, true);
            xe::nv::cp_async_commit();
        };

        float acc[2][4][4] = {};
        const int64_t n_steps = D / BK;
        const int preload = (n_steps < kStages - 1) ? (int) n_steps : (kStages - 1);
        for (int s = 0; s < preload; ++s) issue_stage(s, s);

        for (int64_t step = 0; step < n_steps; ++step) {
            const int cur = (int) (step % kStages);
            if (step + 1 < n_steps) xe::nv::cp_async_wait<1>();
            else xe::nv::cp_async_wait<0>();
            sycl::group_barrier(grp);
            if (step + (kStages - 1) < n_steps) {
                issue_stage(step + (kStages - 1), (int) ((step + (kStages - 1)) % kStages));
            }

            const uint8_t* st = base_u8 + (size_t) cur * kStageBytes;
            const uint8_t* sA = st;
            const uint8_t* sB = st + kSaBytes;

#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const int col_c = kk * 2 + l_hi;
                uint32_t af[2][4];
                uint32_t bf[2][4];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    const int ar = wm * 32 + mt * 16 + l_row;
                    const int sw = col_c ^ ((ar >> 1) & 3);
                    xe::nv::ldsm4(af[mt], xe::nv::smem_addr(sA + (size_t) (ar * kRowBytes + sw * 16)));
                }
#pragma unroll
                for (int nb = 0; nb < 2; ++nb) {
                    const int br = wn * 32 + nb * 16 + l_row;
                    const int sw = col_c ^ ((br >> 1) & 3);
                    xe::nv::ldsm4(bf[nb], xe::nv::smem_addr(sB + (size_t) (br * kRowBytes + sw * 16)));
                }
#pragma unroll
                for (int nb = 0; nb < 2; ++nb) {
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        xe::nv::mma_f16<true>(acc[mt][nb * 2 + 0], af[mt], bf[nb][0], bf[nb][2]);
                        xe::nv::mma_f16<true>(acc[mt][nb * 2 + 1], af[mt], bf[nb][1], bf[nb][3]);
                    }
                }
            }
        }

        constexpr float kInvHc = 1.0f / (float) HC;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int64_t r0 = t0 + static_cast<int64_t>(wm) * 32 + static_cast<int64_t>(mt) * 16 + gi;
            const int64_t r1 = r0 + 8;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int64_t col0 =
                    n0 + static_cast<int64_t>(wn) * 32 + static_cast<int64_t>(nt) * 8 + static_cast<int64_t>(tig) * 2;
                auto store_pair = [&](int64_t row, int off) {
                    if (row >= T) return;
                    const float x0 = acc[mt][nt][off + 0] * kInvHc;
                    const float x1 = acc[mt][nt][off + 1] * kInvHc;
                    const uint16_t h0 = bf16_from_f32(x0 * sigmoidf_(x0));
                    const uint16_t h1 = bf16_from_f32(x1 * sigmoidf_(x1));
                    *reinterpret_cast<uint32_t*>(lo16 + row * LR + col0) = (uint32_t) h0 | ((uint32_t) h1 << 16);
                };
                store_pair(r0, 0);
                store_pair(r1, 2);
            }
        }
#else
        (void) it;
#endif
    }
};

// ---- Xe1 (SIMD8, 128-GRF, <1 KiB SLM, 0 B spill) SYCL HC norm / write / MoE-combine + next-half RMSNorm + inj ----
// MODE: 0 = GrNormRsInj (read-only R), 1 = GrWriteNormRsInj (F32 bo), 2 = MoeCombine(F32 Dm, F32 sh),
//       3 = MoeCombine(BF16 Dm, F32 sh), 4 = MoeCombine(BF16 Dm, BF16 sh), 5 = GrWriteNormRsInj (BF16 bo).
struct HcWriteXe1Args {
    const void* Dm;
    const int32_t* slot;
    const float* w_exp;
    const void* shared;
    const float* sg_ptr;
    int k;
    float* R;
    const float* bo;
    const float* inj_prev;
    int64_t inj_ld;
    const float* w_norm_next;
    const uint16_t* w_inj_next;
    float eps;
    float* rs_out;
    uint16_t* xn16;
    float* inj_next;
    int64_t T;
};

[[maybe_unused]] inline float sg_sum8(const sycl::sub_group& sg, float v) {
    v += strata_shfl_xor(sg, v, 4);
    v += strata_shfl_xor(sg, v, 2);
    v += strata_shfl_xor(sg, v, 1);
    return v;
}

[[maybe_unused]] inline float4 load4_bf16_xe1(const uint16_t* p) {
    const sycl::uint2 u = *reinterpret_cast<const sycl::uint2*>(p);
    return float4(sycl::bit_cast<float>(u.x() << 16), sycl::bit_cast<float>(u.x() & 0xFFFF0000u),
                  sycl::bit_cast<float>(u.y() << 16), sycl::bit_cast<float>(u.y() & 0xFFFF0000u));
}

[[maybe_unused]] inline float4 store4_bf16_round_xe1(uint16_t* dst, float4 v) {
    const uint16_t h0 = bf16_from_f32(v.x());
    const uint16_t h1 = bf16_from_f32(v.y());
    const uint16_t h2 = bf16_from_f32(v.z());
    const uint16_t h3 = bf16_from_f32(v.w());
    *reinterpret_cast<sycl::uint2*>(dst) =
        sycl::uint2((uint32_t) h0 | ((uint32_t) h1 << 16), (uint32_t) h2 | ((uint32_t) h3 << 16));
    return float4(sycl::bit_cast<float>((uint32_t) h0 << 16), sycl::bit_cast<float>((uint32_t) h1 << 16),
                  sycl::bit_cast<float>((uint32_t) h2 << 16), sycl::bit_cast<float>((uint32_t) h3 << 16));
}

[[maybe_unused]] inline float dot4_xe1(float4 a, float4 b) {
    return sycl::fma(a.w(), b.w(), sycl::fma(a.z(), b.z(), sycl::fma(a.y(), b.y(), a.x() * b.x())));
}

template <int Nt, int MODE>
struct HcWriteXe1Kernel {
    static constexpr int HC_ = 4;
    static constexpr int BM = 4;
    static constexpr int SG = 8;
    static constexpr int NSG = Nt / 64;   // 32 (Nt=2048) or 40 (Nt=2560)
    static constexpr int WG = NSG * SG;   // 256 (Nt=2048) or 320 (Nt=2560)
    static constexpr int Dt = Nt * HC_;
    static constexpr size_t kSlmFloats = static_cast<size_t>(NSG) * 4u + 4u + 16u;
    static_assert(Nt % 64 == 0 && NSG >= 4);
    HcWriteXe1Args a;
    sycl::local_accessor<float, 1> sm;

    [[sycl::reqd_work_group_size(WG), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(SG))]]
    void operator()(sycl::nd_item<1> it) const {
#if defined(__SYCL_DEVICE_ONLY__) && (defined(__NVPTX__) || defined(__AMDGCN__))
        (void) it;
        return;
#else
        const auto grp = it.get_group();
        const auto sg = it.get_sub_group();
        const int64_t t0 = (int64_t) it.get_group(0) * BM;
        if (t0 >= a.T) return;
        const int live = (a.T - t0 < BM) ? (int) (a.T - t0) : BM;
        const int tid = (int) it.get_local_id(0);
        const int sg_id = (int) sg.get_group_linear_id();
        const int lane = (int) sg.get_local_linear_id();
        const int d_lo = sg_id * 64 + lane * 4;
        const int d_hi = d_lo + 32;
        const bool do_inj = (a.w_inj_next != nullptr && a.inj_next != nullptr);

        float* s_red = sm.template get_multi_ptr<sycl::access::decorated::no>().get();
        float* s_rs = s_red + static_cast<ptrdiff_t>(NSG) * 4;
        float* s_sc = s_rs + 4;

        // Stage inj_prev into SLM before inj_next can be overwritten (callers may alias inj_prev == inj_next).
        if constexpr (MODE != 0) {
            if (tid < BM * HC_) {
                const int m = tid >> 2;
                const int c = tid & 3;
                float v = 0.0f;
                if (m < live) {
                    v = 2.0f * sigmoidf_(a.inj_prev[(size_t) (t0 + m) * (size_t) a.inj_ld + (size_t) c] * 0.25f);
                }
                s_sc[tid] = v;
            }
            sycl::group_barrier(grp);
        }

        float4 bo0[BM];
        float4 bo1[BM];
        if constexpr (MODE != 0) {
#pragma unroll
            for (int m = 0; m < BM; ++m) {
                bo0[m] = float4(0.0f);
                bo1[m] = float4(0.0f);
            }
        }
        if constexpr (MODE == 1) {
#pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (m < live) {
                    const float* p = a.bo + (size_t) (t0 + m) * Nt;
                    bo0[m] = load4(p + d_lo);
                    bo1[m] = load4(p + d_hi);
                }
            }
        } else if constexpr (MODE == 5) {
            const auto* bo16 = reinterpret_cast<const uint16_t*>(a.bo);
#pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (m < live) {
                    const uint16_t* p = bo16 + (size_t) (t0 + m) * Nt;
                    bo0[m] = load4_bf16_xe1(p + d_lo);
                    bo1[m] = load4_bf16_xe1(p + d_hi);
                }
            }
        } else if constexpr (MODE >= 2 && MODE <= 4) {
            constexpr bool BF16_DM = (MODE == 3 || MODE == 4);
            constexpr bool BF16_SH = (MODE == 4);
            for (int e = 0; e < a.k; ++e) {
#pragma unroll
                for (int m = 0; m < BM; ++m) {
                    if (m < live) {
                        const int64_t tok = t0 + m;
                        const float we = a.w_exp[(size_t) tok * (size_t) a.k + (size_t) e];
                        const int64_t re =
                            (we != 0.0f) ? (a.slot ? (int64_t) a.slot[(size_t) tok * (size_t) a.k + (size_t) e]
                                                   : (tok * a.k + e))
                                         : -1;
                        if (re >= 0) {
                            float4 v0, v1;
                            if constexpr (BF16_DM) {
                                const auto* p = reinterpret_cast<const uint16_t*>(a.Dm) + (size_t) re * Nt;
                                v0 = load4_bf16_xe1(p + d_lo);
                                v1 = load4_bf16_xe1(p + d_hi);
                            } else {
                                const auto* p = reinterpret_cast<const float*>(a.Dm) + (size_t) re * Nt;
                                v0 = load4(p + d_lo);
                                v1 = load4(p + d_hi);
                            }
                            bo0[m] = sycl::fma(v0, float4(we), bo0[m]);
                            bo1[m] = sycl::fma(v1, float4(we), bo1[m]);
                        }
                    }
                }
            }
            if (a.shared != nullptr) {
#pragma unroll
                for (int m = 0; m < BM; ++m) {
                    if (m < live) {
                        const int64_t tok = t0 + m;
                        float4 s0, s1;
                        if constexpr (BF16_SH) {
                            const auto* p = reinterpret_cast<const uint16_t*>(a.shared) + (size_t) tok * Nt;
                            s0 = load4_bf16_xe1(p + d_lo);
                            s1 = load4_bf16_xe1(p + d_hi);
                        } else {
                            const auto* p = reinterpret_cast<const float*>(a.shared) + (size_t) tok * Nt;
                            s0 = load4(p + d_lo);
                            s1 = load4(p + d_hi);
                        }
                        if (a.sg_ptr != nullptr) {
                            const float sg_s = sigmoidf_(a.sg_ptr[tok]);
                            s0 *= sg_s;
                            s1 *= sg_s;
                        }
                        bo0[m] += s0;
                        bo1[m] += s1;
                    }
                }
            }
        }

        float inj_acc[BM][HC_];
#pragma unroll
        for (int m = 0; m < BM; ++m) {
#pragma unroll
            for (int co = 0; co < HC_; ++co) inj_acc[m][co] = 0.0f;
        }

        for (int c = 0; c < HC_; ++c) {
            const float* wnp = a.w_norm_next + (size_t) c * Nt;
            const float4 wn0 = load4(wnp + d_lo);
            const float4 wn1 = load4(wnp + d_hi);
            float4 vx0[BM];
            float4 vx1[BM];
            float ss[BM];
#pragma unroll
            for (int m = 0; m < BM; ++m) {
                ss[m] = 0.0f;
                if (m < live) {
                    float* rp = a.R + (size_t) ((t0 + m) * HC_ + c) * Nt;
                    float4 r0 = load4(rp + d_lo);
                    float4 r1 = load4(rp + d_hi);
                    if constexpr (MODE != 0) {
                        const float sc_mc = s_sc[m * HC_ + c];
                        r0 = sycl::fma(bo0[m], float4(sc_mc), r0);
                        r1 = sycl::fma(bo1[m], float4(sc_mc), r1);
                        *reinterpret_cast<float4*>(rp + d_lo) = r0;
                        *reinterpret_cast<float4*>(rp + d_hi) = r1;
                    }
                    vx0[m] = r0;
                    vx1[m] = r1;
                    ss[m] = dot4_xe1(r0, r0) + dot4_xe1(r1, r1);
                }
            }
#pragma unroll
            for (int m = 0; m < BM; ++m) {
                const float sg_s = sg_sum8(sg, ss[m]);
                if (lane == 0) s_red[sg_id * 4 + m] = sg_s;
            }
            sycl::group_barrier(grp);
            if (sg_id < BM) {
                float tot = 0.0f;
                for (int s = lane; s < NSG; s += SG) tot += s_red[s * 4 + sg_id];
                tot = sg_sum8(sg, tot);
                if (lane == 0) {
                    const float rsv = sycl::rsqrt(tot * (1.0f / (float) Nt) + a.eps);
                    s_rs[sg_id] = rsv;
                    if (sg_id < live && a.rs_out != nullptr) a.rs_out[(t0 + sg_id) * HC_ + c] = rsv;
                }
            }
            sycl::group_barrier(grp);

#pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (m < live) {
                    const float rsm = s_rs[m];
                    uint16_t* xp = a.xn16 + (size_t) ((t0 + m) * HC_ + c) * Nt;
                    vx0[m] = store4_bf16_round_xe1(xp + d_lo, vx0[m] * (wn0 * rsm));
                    vx1[m] = store4_bf16_round_xe1(xp + d_hi, vx1[m] * (wn1 * rsm));
                }
            }
            if (do_inj) {
#pragma unroll
                for (int co = 0; co < HC_; ++co) {
                    const uint16_t* wp = a.w_inj_next + (size_t) co * Dt + (size_t) c * Nt;
                    const float4 wi0 = load4_bf16_xe1(wp + d_lo);
                    const float4 wi1 = load4_bf16_xe1(wp + d_hi);
#pragma unroll
                    for (int m = 0; m < BM; ++m) {
                        if (m < live) inj_acc[m][co] += dot4_xe1(vx0[m], wi0) + dot4_xe1(vx1[m], wi1);
                    }
                }
            }
            sycl::group_barrier(grp);
        }

        if (do_inj) {
            for (int m = 0; m < BM; ++m) {
#pragma unroll
                for (int co = 0; co < HC_; ++co) {
                    const float sg_v = sg_sum8(sg, inj_acc[m][co]);
                    if (lane == 0) s_red[sg_id * 4 + co] = sg_v;
                }
                sycl::group_barrier(grp);
                if (sg_id < HC_ && m < live) {
                    float tot = 0.0f;
                    for (int s = lane; s < NSG; s += SG) tot += s_red[s * 4 + sg_id];
                    tot = sg_sum8(sg, tot);
                    if (lane == 0) a.inj_next[(t0 + m) * HC_ + sg_id] = tot;
                }
                sycl::group_barrier(grp);
            }
        }
#endif
    }
};

inline bool hc_write_xe1_ok(const sycl::device& d, int64_t T, int n_embd, uintptr_t align_mask) {
    static const bool on = strata::env_auto("HC_ESIMD") != 0;
    if (!on || T < 16 || (n_embd != 2048 && n_embd != 2560)) return false;
    if ((align_mask & 15u) != 0u) return false;
    if (!xe::int8_dpas8(d) || !xe::has_sub_group(d, 8)) return false;
    return d.get_info<sycl::info::device::local_mem_size>() >= HcWriteXe1Kernel<2560, 0>::kSlmFloats * sizeof(float) &&
           d.get_info<sycl::info::device::max_work_group_size>() >= (size_t) HcWriteXe1Kernel<2560, 0>::WG;
}

template <int MODE>
bool launch_hc_write_xe1(sycl::queue& q, const HcWriteXe1Args& args, int n_embd, void* stream) {
    const size_t ng = (size_t) ((args.T + 3) / 4);
    sycl::event ev;
    if (n_embd == 2048) {
        using K = HcWriteXe1Kernel<2048, MODE>;
        ev = q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sm(sycl::range<1>(K::kSlmFloats), h);
            h.parallel_for(sycl::nd_range<1>(ng * (size_t) K::WG, (size_t) K::WG), K{args, sm});
        });
    } else {
        using K = HcWriteXe1Kernel<2560, MODE>;
        ev = q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sm(sycl::range<1>(K::kSlmFloats), h);
            h.parallel_for(sycl::nd_range<1>(ng * (size_t) K::WG, (size_t) K::WG), K{args, sm});
        });
    }
    if (!stream) core::Runtime::get().wait(ev, "hc_write_xe1");
    return true;
}

}  // namespace

bool fused_gr_up_mix_bf16(const uint16_t* lo16, const uint16_t* w_up, const uint16_t* xn16, float* mixed,
                          uint16_t* mixed16, int64_t T, void* stream, uint16_t* mixed_h, uint16_t* mixed16_lo,
                          int n_embd, int hc_lr) {
    if (T <= 0) return true;
    auto& q = queue_for(stream);
    const int n = n_embd > 0 ? n_embd : 2560;
    const int lr = hc_lr > 0 ? hc_lr : 320;
    sycl::event ev;
    if (xe::fused_gr_up_mix_esimd(q, lo16, w_up, xn16, mixed, mixed16, mixed_h, mixed16_lo, T, n, lr, ev)) {
        if (!stream) core::Runtime::get().wait(ev, "fused_gr_up_mix_esimd");
        return true;
    }
    const int p = detect_bf16_path(q.get_device());
    if (n == 2560 && lr == 320)
        return dispatch_fused_gr_up_mix<2560, 320>(q, p, lo16, w_up, xn16, mixed, mixed16, T, stream, mixed_h, mixed16_lo);
    if (n == 2048 && lr == 256)
        return dispatch_fused_gr_up_mix<2048, 256>(q, p, lo16, w_up, xn16, mixed, mixed16, T, stream, mixed_h, mixed16_lo);
    return false;
}

bool fused_gr_down_silu_bf16(const uint16_t* xn16, const uint16_t* w_down, uint16_t* lo16, int64_t T, void* stream,
                             int n_embd, int hc_lr) {
    if (T <= 0) return true;
    auto& q = queue_for(stream);
    const int n = n_embd > 0 ? n_embd : 2560;
    const int lr = hc_lr > 0 ? hc_lr : 320;
    sycl::event ev;
    if (xe::fused_gr_down_silu_esimd(q, xn16, w_down, lo16, T, (int64_t) HC * n, lr, 1.0f / (float) HC, ev)) {
        if (!stream) core::Runtime::get().wait(ev, "fused_gr_down_silu_esimd");
        return true;
    }
    const sycl::device d = q.get_device();
    const int p = detect_bf16_path(d);
    static const bool down_fuse_on = strata::env_auto("HC_DOWN_FUSE") != 0;
    const int64_t D = (int64_t) HC * n;
    if (down_fuse_on && (D % 32 == 0) && (lr % 64 == 0) &&
        ((reinterpret_cast<uintptr_t>(xn16) | reinterpret_cast<uintptr_t>(w_down)) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(lo16) & 3u) == 0u) {
        if (p == 2 && d.get_info<sycl::info::device::local_mem_size>() >= FusedGrDownSiluNvKernel::kSmemBytes &&
            d.get_info<sycl::info::device::max_work_group_size>() >= (size_t) FusedGrDownSiluNvKernel::WG &&
            fused_gr_nv_mma_built(q)) {
            using K = FusedGrDownSiluNvKernel;
            const size_t t_tiles = (size_t) ((T + K::BM - 1) / K::BM);
            const size_t n_tiles = (size_t) (lr / K::BN);
            const auto ev_nv = q.submit([&](sycl::handler& h) {
                sycl::local_accessor<sycl::vec<uint32_t, 4>, 1> smem(sycl::range<1>(K::kSmemV4), h);
                h.parallel_for(sycl::nd_range<2>(sycl::range<2>(t_tiles, n_tiles * (size_t) K::WG),
                                                 sycl::range<2>(1, (size_t) K::WG)),
                               K{xn16, w_down, lo16, T, D, lr, smem});
            });
            if (!stream) core::Runtime::get().wait(ev_nv, "fused_gr_down_silu_nv");
            return true;
        }
        if (p == 3 && (D % 64) == 0 && d.get_info<sycl::info::device::local_mem_size>() >= FusedGrDownSiluWmKernel::kSmemBytes &&
            d.get_info<sycl::info::device::max_work_group_size>() >= (size_t) FusedGrDownSiluWmKernel::WG) {
            using K = FusedGrDownSiluWmKernel;
            const size_t t_tiles = (size_t) ((T + K::BM - 1) / K::BM);
            const size_t n_tiles = (size_t) (lr / K::BN);
            const auto ev_wm = q.submit([&](sycl::handler& h) {
                sycl::local_accessor<sycl::vec<uint32_t, 4>, 1> smem(sycl::range<1>(K::kSmemV4), h);
                h.parallel_for(sycl::nd_range<2>(sycl::range<2>(t_tiles, n_tiles * (size_t) K::WG),
                                                 sycl::range<2>(1, (size_t) K::WG)),
                               K{xn16, w_down, lo16, T, D, lr, smem});
            });
            if (!stream) core::Runtime::get().wait(ev_wm, "fused_gr_down_silu_wm");
            return true;
        }
    }
    if (p == 1 &&
        d.get_info<sycl::info::device::local_mem_size>() >= FusedGrDownSiluXe1Kernel<2560, 320>::kSmemBytes &&
        d.get_info<sycl::info::device::max_work_group_size>() >= (size_t) FusedGrDownSiluXe1Kernel<2560, 320>::WG) {
        if (n == 2560 && lr == 320) {
            launch_fused_gr_down_silu_xe1<2560, 320>(q, xn16, w_down, lo16, T, stream);
            return true;
        }
        if (n == 2048 && lr == 256) {
            launch_fused_gr_down_silu_xe1<2048, 256>(q, xn16, w_down, lo16, T, stream);
            return true;
        }
    }
    return false;
}

bool hc_norm_rs_inj_fast(const float* R, const float* w_norm, const uint16_t* w_inj, float eps, float* rs_out,
                         uint16_t* xn16, float* inj_out, int64_t T, void* stream, int n_embd) {
    if (T <= 0) return true;
    auto& q = queue_for(stream);
    sycl::event ev;
    if (xe::hc_norm_rs_inj_esimd(q, R, w_norm, w_inj, eps, rs_out, xn16, inj_out, T, n_embd, ev)) {
        if (!stream) core::Runtime::get().wait(ev, "hc_norm_rs_inj_esimd");
        return true;
    }
    if (T >= 16) {
        if (n_embd == 2048 &&
            launch_hc_write_wm<2048, 0>(q, nullptr, nullptr, nullptr, nullptr, nullptr, 0, const_cast<float*>(R),
                                        nullptr, nullptr, 0, w_norm, w_inj, eps, rs_out, xn16, inj_out, T, stream)) {
            return true;
        }
        if (n_embd == 2560 &&
            launch_hc_write_wm<2560, 0>(q, nullptr, nullptr, nullptr, nullptr, nullptr, 0, const_cast<float*>(R),
                                        nullptr, nullptr, 0, w_norm, w_inj, eps, rs_out, xn16, inj_out, T, stream)) {
            return true;
        }
    }
    const uintptr_t am = reinterpret_cast<uintptr_t>(R) | reinterpret_cast<uintptr_t>(w_norm) |
                         reinterpret_cast<uintptr_t>(xn16) | reinterpret_cast<uintptr_t>(w_inj);
    if (hc_write_xe1_ok(q.get_device(), T, n_embd, am)) {
        const HcWriteXe1Args args{nullptr, nullptr, nullptr, nullptr, nullptr, 0, const_cast<float*>(R), nullptr,
                                  nullptr, 0, w_norm, w_inj, eps, rs_out, xn16, inj_out, T};
        return launch_hc_write_xe1<0>(q, args, n_embd, stream);
    }
    return false;
}

bool hc_write_norm_rs_inj_fast(float* R, const float* bo, const float* inj_prev, int64_t inj_ld,
                               const float* w_norm_next, const uint16_t* w_inj_next, float eps, float* rs_out,
                               uint16_t* xn16, float* inj_next, int64_t T, void* stream, int n_embd, bool bo_bf16,
                               bool r_f16) {
    if (T <= 0) return true;
    auto& q = queue_for(stream);
    sycl::event ev;
    if (xe::hc_write_norm_rs_inj_esimd(q, R, bo, inj_prev, inj_ld, w_norm_next, w_inj_next, eps, rs_out, xn16,
                                       inj_next, T, n_embd, ev, bo_bf16, r_f16)) {
        if (!stream) core::Runtime::get().wait(ev, "hc_write_norm_rs_inj_esimd");
        return true;
    }
    if (T >= 16) {
        auto go_wm = [&]<int Nt, bool RF>() -> bool {
            return bo_bf16 ? launch_hc_write_wm<Nt, 5, RF>(q, nullptr, nullptr, nullptr, nullptr, nullptr, 0, R, bo,
                                                           inj_prev, inj_ld, w_norm_next, w_inj_next, eps, rs_out,
                                                           xn16, inj_next, T, stream)
                           : launch_hc_write_wm<Nt, 1, RF>(q, nullptr, nullptr, nullptr, nullptr, nullptr, 0, R, bo,
                                                           inj_prev, inj_ld, w_norm_next, w_inj_next, eps, rs_out,
                                                           xn16, inj_next, T, stream);
        };
        if (n_embd == 2048 && (r_f16 ? go_wm.template operator()<2048, true>()
                                     : go_wm.template operator()<2048, false>()))
            return true;
        if (n_embd == 2560 && (r_f16 ? go_wm.template operator()<2560, true>()
                                     : go_wm.template operator()<2560, false>()))
            return true;
    }
    if (r_f16) return false;
    const uintptr_t am = reinterpret_cast<uintptr_t>(R) | reinterpret_cast<uintptr_t>(bo) |
                         reinterpret_cast<uintptr_t>(w_norm_next) | reinterpret_cast<uintptr_t>(xn16) |
                         reinterpret_cast<uintptr_t>(w_inj_next);
    if (hc_write_xe1_ok(q.get_device(), T, n_embd, am)) {
        const HcWriteXe1Args args{nullptr, nullptr, nullptr, nullptr, nullptr, 0, R, bo, inj_prev, inj_ld, w_norm_next,
                                  w_inj_next, eps, rs_out, xn16, inj_next, T};
        return bo_bf16 ? launch_hc_write_xe1<5>(q, args, n_embd, stream)
                       : launch_hc_write_xe1<1>(q, args, n_embd, stream);
    }
    return false;
}

bool hc_moe_combine_write_norm_rs_inj_fast(const void* Dm, const int32_t* slot, const float* w_exp, const void* shared,
                                           const float* sg_ptr, int k, float* R, const float* inj_prev, int64_t inj_ld,
                                           const float* w_norm_next, const uint16_t* w_inj_next, float eps,
                                           float* rs_out, uint16_t* xn16, float* inj_next, int64_t T, void* stream,
                                           int n_embd, bool dm_bf16, bool shared_bf16, bool r_f16) {
    if (T <= 0) return true;
    auto& q = queue_for(stream);
    sycl::event ev;
    if (xe::hc_moe_combine_write_norm_rs_inj_esimd(q, Dm, slot, w_exp, shared, sg_ptr, k, R, inj_prev, inj_ld,
                                                   w_norm_next, w_inj_next, eps, rs_out, xn16, inj_next, T, n_embd,
                                                   dm_bf16, shared_bf16, ev, r_f16)) {
        if (!stream) core::Runtime::get().wait(ev, "hc_moe_combine_write_norm_rs_inj_esimd");
        return true;
    }
    if (k <= 0 || (!dm_bf16 && shared_bf16)) return false;
    if (T >= 16) {
        auto go_wm = [&]<int Nt, bool RF>() -> bool {
            if (!dm_bf16 && !shared_bf16)
                return launch_hc_write_wm<Nt, 2, RF>(q, Dm, slot, w_exp, shared, sg_ptr, k, R, nullptr, inj_prev,
                                                     inj_ld, w_norm_next, w_inj_next, eps, rs_out, xn16, inj_next, T,
                                                     stream);
            if (dm_bf16 && !shared_bf16)
                return launch_hc_write_wm<Nt, 3, RF>(q, Dm, slot, w_exp, shared, sg_ptr, k, R, nullptr, inj_prev,
                                                     inj_ld, w_norm_next, w_inj_next, eps, rs_out, xn16, inj_next, T,
                                                     stream);
            if (dm_bf16 && shared_bf16)
                return launch_hc_write_wm<Nt, 4, RF>(q, Dm, slot, w_exp, shared, sg_ptr, k, R, nullptr, inj_prev,
                                                     inj_ld, w_norm_next, w_inj_next, eps, rs_out, xn16, inj_next, T,
                                                     stream);
            return false;
        };
        if (n_embd == 2048 && (r_f16 ? go_wm.template operator()<2048, true>()
                                     : go_wm.template operator()<2048, false>()))
            return true;
        if (n_embd == 2560 && (r_f16 ? go_wm.template operator()<2560, true>()
                                     : go_wm.template operator()<2560, false>()))
            return true;
    }
    if (r_f16) return false;
    const uintptr_t am = reinterpret_cast<uintptr_t>(Dm) | reinterpret_cast<uintptr_t>(shared) |
                         reinterpret_cast<uintptr_t>(R) | reinterpret_cast<uintptr_t>(w_norm_next) |
                         reinterpret_cast<uintptr_t>(xn16) | reinterpret_cast<uintptr_t>(w_inj_next);
    if (hc_write_xe1_ok(q.get_device(), T, n_embd, am)) {
        const HcWriteXe1Args args{Dm, slot, w_exp, shared, sg_ptr, k, R, nullptr, inj_prev, inj_ld, w_norm_next,
                                  w_inj_next, eps, rs_out, xn16, inj_next, T};
        if (!dm_bf16) return launch_hc_write_xe1<2>(q, args, n_embd, stream);
        if (!shared_bf16) return launch_hc_write_xe1<3>(q, args, n_embd, stream);
        return launch_hc_write_xe1<4>(q, args, n_embd, stream);
    }
    return false;
}

}  // namespace strata::kernels

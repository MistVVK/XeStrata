// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 ruc1j
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/prefill/kernels.cpp - see include/strata/prefill/kernels.hpp.  The Xe port of Strata's src/prefill/kernels.cu: work
// shapes, explicit fmaf and summation orders are the CUDA kernels'; a warp is a sub-group of 32 and a 2-D CUDA block
// is linearised the way CUDA numbers its threads (x fastest).  __expf, rsqrtf, powf, cosf, sinf and log1pf are the
// precise SYCL functions.
#include "strata/prefill/kernels.hpp"
#include "strata/kernels/xe_shuffle.hpp"
#include "gdn_chunk.hpp"
#include "strata/kernels/cvec.hpp"
#include "strata/kernels/bf16_to_f16.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/f16_gpu.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/gdn.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/matrix_report.hpp"
#include "strata/kernels/moe_route.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/rope.hpp"
#include "strata/kernels/rope_scaling.hpp"
#include "strata/kernels/rows_cols.hpp"
#include "strata/kernels/rows16.hpp"
#include "strata/kernels/router_top10.hpp"
#include "strata/core/device.hpp"
#include "strata/core/gpu.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/runtime.hpp"
#include "strata/core/per_device.hpp"
#include "strata/core/tune_cache.hpp"
#include "strata/prefill/act_contract.hpp"
#define STRATA_DEVICE_ARCH_TAG_TU prefill_kernels
#include "strata/kernels/device_arch_tag.hpp"
#include "strata/platform/env.hpp"

#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>

namespace strata::prefill {
namespace {

constexpr int N = 2560, HC = 4, LR = 320;
constexpr int S = 128;   // a GDN head's width (the shapes: struct Gdn below)
constexpr int WARP = 32;

sycl::queue& Q(void* stream) { return core::Runtime::get().stream(stream); }

inline float warp_sum(const sycl::sub_group& sg, float v) {
    for (int o = 16; o > 0; o >>= 1) v += strata_shfl_xor(sg, v, o);
    return v;
}
inline uint16_t bf(float f) {
    uint32_t u = sycl::bit_cast<uint32_t>(f);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
// The BF16 GEMMs' second operand (STRATA_PREFILL_BF16X2, upstream 61638c1): what the BF16 image `hi` left out of f,
// itself in BF16.  W.hi + W.lo carries ~16 mantissa bits of the activation - decode's FP32 x to within ~1e-5.
inline uint16_t bf_lo(float f, uint16_t hi) { return bf(f - sycl::bit_cast<float>((uint32_t) hi << 16)); }
inline float sigm(float x) { return 1.0f / (1.0f + sycl::exp(-x)); }
inline uint16_t hf(float f) { return kernels::f16_gpu::f16_from_f32(f); }   // the GPU's conversion (f16_gpu.hpp)
using kernels::f16_gpu::hf_sat;

// work-group sum for up to 1024 work-items, the result broadcast (CUDA's block_sum)
inline float block_sum(const sycl::nd_item<1>& it, float v, float* sh) {
    const sycl::sub_group sg = it.get_sub_group();
    const int tid = (int) it.get_local_id(0), lane = tid & 31, w = tid >> 5;
    v = warp_sum(sg, v);
    sycl::group_barrier(it.get_group());
    if (lane == 0) sh[w] = v;
    sycl::group_barrier(it.get_group());
    const int nw = ((int) it.get_local_range(0) + 31) >> 5;
    float t = (tid < nw) ? sh[tid] : 0.0f;
    if (w == 0) t = warp_sum(sg, t);
    if (tid == 0) sh[0] = t;
    sycl::group_barrier(it.get_group());
    return sh[0];
}

constexpr int CONV_TILE = 64;
constexpr int RG = 4, RPG = S / RG;
constexpr int CB = 32, NCB = S / CB;
// Strata blob: gate/up codes [1280][640 B], down codes [2560][160 B], gate/up scales [1280][40] f16, down scales
// [2560][10] f16
template <bool HALF>
void blob_dequant_launch(sycl::queue& q, const uint8_t* blob, uint16_t* gu16, uint16_t* d16, int n_embd, int n_ff) {
    const int64_t h = n_embd > 0 ? n_embd : N;
    const int64_t ff = n_ff > 0 ? n_ff : 640;
    const int64_t row_gu = h / 4, row_d = ff / 4, sc_gu = h / 64, sc_d = ff / 64;
    const size_t o_d_codes = (size_t) (2 * ff) * (size_t) row_gu;
    const size_t o_gu_sc = o_d_codes + (size_t) h * (size_t) row_d;
    const size_t o_d_sc = o_gu_sc + (size_t) (2 * ff) * (size_t) sc_gu * 2;
    const int64_t n_gu = (2 * ff) * row_gu, n_d = h * row_d;
    q.parallel_for(sycl::range<1>((size_t) (n_gu + n_d)), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0];   // one work-item per 4 weights (one code byte)
        auto out = [](float v) -> uint16_t { return HALF ? hf(v) : bf(v); };
        if (i < n_gu) {
            const int64_t row = i / row_gu, byte = i % row_gu;
            const uint8_t c = blob[row * row_gu + byte];
            const uint8_t* sp = blob + o_gu_sc + (size_t) (row * sc_gu + (byte * 4) / 64) * 2;
            const float d = kernels::f32_from_f16((uint16_t) (sp[0] | (sp[1] << 8)));
            uint16_t* o = gu16 + row * h + byte * 4;
            for (int k = 0; k < 4; ++k) o[k] = out((float) (((c >> (2 * k)) & 3) - 1) * d);
        } else {
            const int64_t j = i - n_gu, row = j / row_d, byte = j % row_d;
            const uint8_t c = blob[o_d_codes + row * row_d + byte];
            const uint8_t* sp = blob + o_d_sc + (size_t) (row * sc_d + (byte * 4) / 64) * 2;
            const float d = kernels::f32_from_f16((uint16_t) (sp[0] | (sp[1] << 8)));
            uint16_t* o = d16 + row * ff + byte * 4;
            for (int k = 0; k < 4; ++k) o[k] = out((float) (((c >> (2 * k)) & 3) - 1) * d);
        }
    });
}

}  // namespace

// one work-group per (token, kv head, 64-value group) of 64.  KV streaming: the pool page only if the block is
// resident (table >= 0), and the host copy and the prompt path's staging pool (both identity layout) when given.
void kv_append(const float* K, const float* V, int64_t T, int64_t pos0, const int32_t* page_table, int64_t page_size,
               uint16_t* k_pool, uint16_t* v_pool, int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale,
               void* stream, const strata::kernels::KvHostPools* host, const strata::kernels::KvHostPools* stage) {
    if (T <= 0) return;
    // the K/V cache's one append (kv_q8.hpp), the decode's arithmetic: 2 KV heads of 256
    strata::kernels::QsaShapes s = strata::kernels::qsa_real_shapes();
    s.page_size = page_size;
    strata::kernels::KvAppend a;
    a.pos0 = pos0;
    a.k = K;
    a.v = V;
    a.n_tok = T;
    a.k_pool = k_pool;
    a.v_pool = v_pool;
    a.k_q = k_q;
    a.v_q = v_q;
    a.k_scale = k_scale;
    a.v_scale = v_scale;
    a.page_table = page_table;
    a.host = host;
    a.stage = stage;
    strata::kernels::kv_append_cells(a, s, stream);
}

void bf16_to_f16(const uint16_t* x, uint16_t* y, int64_t n, void* stream) {
    if (n <= 0) return;
    kernels::bf16_to_f16<kernels::F16Range::finite_saturate>(Q(stream), x, y, n);
}
void round_f16(const float* x, float* y, int64_t n, void* stream) {
    if (n <= 0) return;
    Q(stream).parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> i) { y[i] = kernels::f32_from_f16(hf(x[i])); });
}
void from_f16(const uint16_t* x, float* y, int64_t n, void* stream) {
    if (n <= 0) return;
    if ((n & 3) == 0 && ((reinterpret_cast<uintptr_t>(x) & 7u) == 0u) && ((reinterpret_cast<uintptr_t>(y) & 15u) == 0u)) {
        const int64_t n4 = n / 4;
        Q(stream).parallel_for(sycl::range<1>((size_t) n4), [=](sycl::id<1> id) {
            const size_t i = id[0];
            const sycl::ushort4 h = reinterpret_cast<const sycl::ushort4*>(x)[i];
            reinterpret_cast<sycl::float4*>(y)[i] =
                sycl::float4(kernels::f32_from_f16(h.x()), kernels::f32_from_f16(h.y()),
                             kernels::f32_from_f16(h.z()), kernels::f32_from_f16(h.w()));
        });
        return;
    }
    Q(stream).parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) {
        const size_t i = id[0];
        y[i] = kernels::f32_from_f16(x[i]);
    });
}
void to_bf16(const float* x, uint16_t* y, int64_t n, void* stream, uint16_t* ylo) {
    if (n <= 0) return;
    Q(stream).parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> i) {
        const uint16_t h = bf(x[i]);
        y[i] = h;
        if (ylo) ylo[i] = bf_lo(x[i], h);
    });
}

// ---------------------------------------------------------------- hyper-connection
void gr_silu(const float* lo, uint16_t* lo16, int64_t T, void* stream, uint16_t* lo16_lo, int hc_lr) {
    const int64_t lr = hc_lr > 0 ? hc_lr : LR;
    Q(stream).parallel_for(sycl::range<1>((size_t) (T * lr)), [=](sycl::id<1> i) {
        const float x = lo[i] / (float) HC;
        const float v = x / (1.0f + sycl::exp(-x));
        const uint16_t h = bf(v);
        lo16[i] = h;
        if (lo16_lo) lo16_lo[i] = bf_lo(v, h);
    });
}
// F-1: the row scale only (and the BF16 image); gr_mix_r recomputes r * rs * w itself, in the same order, so the FP32
// copy of the normalized rows (T x hc_dim floats) is neither written nor read
void gr_norm_rs(const float* R, const float* w, float eps, float* rs_out, uint16_t* xn16, int64_t T, void* stream,
                uint16_t* xn16_lo, int n_embd) {
    const int ne = n_embd > 0 ? n_embd : N;
    Q(stream).submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh(sycl::range<1>(32), h);
        h.parallel_for(sycl::nd_range<1>((size_t) (T * HC) * 256, 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
            const int64_t row = (int64_t) it.get_group(0);   // t * 4 + c
            const int c = (int) (row % HC);
            const int tid = (int) it.get_local_id(0);
            const float* r = R + row * ne;
            float ss = 0.0f;
            for (int d = tid; d < ne; d += 256) ss += r[d] * r[d];
            const float rs = sycl::rsqrt(block_sum(it, ss, &sh[0]) / (float) ne + eps);
            if (tid == 0) rs_out[row] = rs;
            for (int d = tid; d < ne; d += 256) {
                const float v = r[d] * rs * w[c * ne + d];
                const uint16_t hi = bf(v);
                xn16[row * ne + d] = hi;
                if (xn16_lo) xn16_lo[row * ne + d] = bf_lo(v, hi);
            }
        });
    });
}
void gr_mix_r(const float* R, const float* rs, const float* w, const float* g, float* mixed, uint16_t* mixed16,
              int64_t T, void* stream, uint16_t* mixed_h, uint16_t* mixed16_lo, int n_embd) {
    const int64_t ne = n_embd > 0 ? n_embd : N;
    const int64_t hd = (int64_t) HC * ne;
    Q(stream).parallel_for(sycl::range<1>((size_t) (T * ne)), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0], t = i / ne, d = i % ne;
        float s = 0.0f;
        for (int c = 0; c < HC; ++c) {
            const int64_t j = t * hd + (int64_t) c * ne + d;
            const float x = R[j] * rs[t * HC + c] * w[(int64_t) c * ne + d];   // gr_norm's value, bit for bit
            s = sycl::fma(x, sigm(g[j]), s);
        }
        s /= (float) HC;
        mixed[i] = s;
        if (mixed16) {
            const uint16_t h = bf(s);
            mixed16[i] = h;
            if (mixed16_lo) mixed16_lo[i] = bf_lo(s, h);
        }
        if (mixed_h) mixed_h[i] = hf(s);
    });
}
// F-2: gr_write for one row (t, c), then gr_norm_rs's reduction over it with the next half's norm weights - the same
// work-item to element mapping (256 work-items, stride 256) and block_sum, so rs and the BF16 image are the same bits,
// and R is not read back
void gr_write_norm_rs(float* R, const float* bo, const float* inj, int64_t inj_ld, const float* w, float eps,
                      float* rs_out, uint16_t* xn16, int64_t T, void* stream, uint16_t* xn16_lo, int n_embd,
                      bool bo_bf16) {
    const int ne = n_embd > 0 ? n_embd : N;
    constexpr int MAX_PER = (N + 255) / 256;
    if (ne <= 0 || ne > MAX_PER * 256) throw core::DeviceError("gr_write_norm_rs: unsupported n_embd");
    const auto* bo16 = reinterpret_cast<const uint16_t*>(bo);
    Q(stream).submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh(sycl::range<1>(32), h);
        h.parallel_for(sycl::nd_range<1>((size_t) (T * HC) * 256, 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
            const int64_t row = (int64_t) it.get_group(0);   // t * 4 + c
            const int64_t t = row / HC;
            const int c = (int) (row % HC);
            const int tid = (int) it.get_local_id(0);
            float* r = R + row * ne;
            const float sc = 2.0f * sigm(inj[t * inj_ld + c] / (float) HC);
            float v[MAX_PER];
            float ss = 0.0f;
            int k = 0;
            for (int d = tid; d < ne; d += 256, ++k) {
                const float bv = bo_bf16 ? sycl::bit_cast<float>((uint32_t) bo16[t * ne + d] << 16) : bo[t * ne + d];
                const float x = sycl::fma(bv, sc, r[d]);
                r[d] = x;
                v[k] = x;
                ss += x * x;
            }
            const float rs = sycl::rsqrt(block_sum(it, ss, &sh[0]) / (float) ne + eps);
            if (tid == 0) rs_out[row] = rs;
            k = 0;
            for (int d = tid; d < ne; d += 256, ++k) {
                const float x = v[k] * rs * w[c * ne + d];
                const uint16_t hi = bf(x);
                xn16[row * ne + d] = hi;
                if (xn16_lo) xn16_lo[row * ne + d] = bf_lo(x, hi);
            }
        });
    });
}
namespace {
template <int Nt>
void gr_norm_rs_inj_impl(const float* R, const float* w_norm, const uint16_t* w_inj, float eps, float* rs_out,
                         uint16_t* xn16, float* inj_out, int64_t T, void* stream) {
    constexpr int kWg = 128;
    constexpr int kV4PerThr = (Nt / 4) / kWg;
    constexpr int Dt = Nt * HC;
    static_assert(Nt % (kWg * 4) == 0);
    Q(stream).submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh(sycl::range<1>(32), h);
        h.parallel_for(sycl::nd_range<1>((size_t) T * kWg, kWg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
            const int64_t t = (int64_t) it.get_group(0);
            const int tid = (int) it.get_local_id(0);
            const bool do_inj = (w_inj != nullptr && inj_out != nullptr);
            float inj_acc[HC] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int c = 0; c < HC; ++c) {
                const int64_t row = t * HC + c;
                const float* r = R + row * Nt;
                sycl::float4 vx[kV4PerThr];
                float ss = 0.0f;
#pragma unroll
                for (int k = 0; k < kV4PerThr; ++k) {
                    const int d = (tid + k * kWg) * 4;
                    const sycl::float4 x4 = *reinterpret_cast<const sycl::float4*>(r + d);
                    vx[k] = x4;
                    ss = sycl::fma(x4.x(), x4.x(), ss);
                    ss = sycl::fma(x4.y(), x4.y(), ss);
                    ss = sycl::fma(x4.z(), x4.z(), ss);
                    ss = sycl::fma(x4.w(), x4.w(), ss);
                }
                const float rs = sycl::rsqrt(block_sum(it, ss, &sh[0]) / (float) Nt + eps);
                if (tid == 0 && rs_out != nullptr) rs_out[row] = rs;
                const float* wc = w_norm + (int64_t) c * Nt;
                uint16_t* xd = xn16 + row * Nt;
#pragma unroll
                for (int k = 0; k < kV4PerThr; ++k) {
                    const int d = (tid + k * kWg) * 4;
                    const sycl::float4 w4 = *reinterpret_cast<const sycl::float4*>(wc + d);
                    const sycl::float4 v4 = vx[k] * (rs * w4);
                    const sycl::ushort4 hi4(bf(v4.x()), bf(v4.y()), bf(v4.z()), bf(v4.w()));
                    *reinterpret_cast<sycl::ushort4*>(xd + d) = hi4;
                    if (do_inj) {
                        const float x0 = sycl::bit_cast<float>((uint32_t) hi4.x() << 16);
                        const float x1 = sycl::bit_cast<float>((uint32_t) hi4.y() << 16);
                        const float x2 = sycl::bit_cast<float>((uint32_t) hi4.z() << 16);
                        const float x3 = sycl::bit_cast<float>((uint32_t) hi4.w() << 16);
#pragma unroll
                        for (int co = 0; co < HC; ++co) {
                            const sycl::ushort4 wi4 = *reinterpret_cast<const sycl::ushort4*>(
                                w_inj + (int64_t) co * Dt + (int64_t) c * Nt + d);
                            float acc = inj_acc[co];
                            acc = sycl::fma(x0, sycl::bit_cast<float>((uint32_t) wi4.x() << 16), acc);
                            acc = sycl::fma(x1, sycl::bit_cast<float>((uint32_t) wi4.y() << 16), acc);
                            acc = sycl::fma(x2, sycl::bit_cast<float>((uint32_t) wi4.z() << 16), acc);
                            acc = sycl::fma(x3, sycl::bit_cast<float>((uint32_t) wi4.w() << 16), acc);
                            inj_acc[co] = acc;
                        }
                    }
                }
            }
            if (do_inj) {
#pragma unroll
                for (int co = 0; co < HC; ++co) {
                    const float tot = block_sum(it, inj_acc[co], &sh[0]);
                    if (tid == 0) inj_out[t * HC + co] = tot;
                }
            }
        });
    });
}
template <class K256>
bool hc_large_grf_ok(sycl::queue& q) {
    static const bool on = strata::env_auto("HC_LARGE_GRF") != 0;
    if (!on) return false;
    static core::PerDevice<bool> per_device;
    return per_device.get(q.get_device(), [&] {
        const sycl::device d = q.get_device();
        if (!d.has(sycl::aspect::ext_intel_gpu_eu_simd_width) ||
            d.get_info<sycl::ext::intel::info::device::gpu_eu_simd_width>() < 16)
            return false;
        try {
            (void) sycl::get_kernel_bundle<sycl::bundle_state::executable>(
                q.get_context(), {d}, {sycl::get_kernel_id<K256>()});
            return true;
        } catch (const sycl::exception&) {
            return false;
        }
    });
}

template <int Nt, bool GRF, bool BO_BF16 = false, bool R_F16 = false>
struct GrWriteNormRsInjKernel {
    static constexpr int kWg = 128;
    static constexpr int kV4PerThr = (Nt / 4) / kWg;
    static constexpr int Dt = Nt * HC;
    static constexpr int kWarps = kWg / WARP;
    static_assert(Nt % (kWg * 4) == 0);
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
    sycl::local_accessor<float, 1> sh;

    void body(sycl::nd_item<1> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int64_t t = (int64_t) it.get_group(0);
        const int tid = (int) it.get_local_id(0), lane = tid & (WARP - 1), warp = tid >> 5;
        const bool do_inj = (w_inj_next != nullptr && inj_next != nullptr);
        float sc[HC];
#pragma unroll
        for (int c = 0; c < HC; ++c) sc[c] = 2.0f * sigm(inj_prev[(size_t) t * (size_t) inj_ld + (size_t) c] / (float) HC);
        sycl::float4 bo4[kV4PerThr];
        if constexpr (BO_BF16) {
            const uint16_t* bp16 = reinterpret_cast<const uint16_t*>(bo) + (size_t) t * Nt;
#pragma unroll
            for (int k = 0; k < kV4PerThr; ++k) {
                const int d = (tid + k * kWg) * 4;
                const sycl::ushort4 h4 = *reinterpret_cast<const sycl::ushort4*>(bp16 + d);
                bo4[k] = sycl::float4(sycl::bit_cast<float>((uint32_t) h4.x() << 16),
                                      sycl::bit_cast<float>((uint32_t) h4.y() << 16),
                                      sycl::bit_cast<float>((uint32_t) h4.z() << 16),
                                      sycl::bit_cast<float>((uint32_t) h4.w() << 16));
            }
        } else {
            const float* bp = bo + (size_t) t * Nt;
#pragma unroll
            for (int k = 0; k < kV4PerThr; ++k) {
                const int d = (tid + k * kWg) * 4;
                bo4[k] = *reinterpret_cast<const sycl::float4*>(bp + d);
            }
        }
        float inj_acc[HC] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int c = 0; c < HC; ++c) {
            const int64_t row = t * HC + c;
            float* r = R + (size_t) row * Nt;
            uint16_t* r16 = reinterpret_cast<uint16_t*>(R) + (size_t) row * Nt;
            const float scc = sc[c];
            sycl::float4 vx[kV4PerThr];
            float ss = 0.0f;
#pragma unroll
            for (int k = 0; k < kV4PerThr; ++k) {
                const int d = (tid + k * kWg) * 4;
                sycl::float4 r4;
                if constexpr (R_F16) {
                    const sycl::ushort4 h4 = *reinterpret_cast<const sycl::ushort4*>(r16 + d);
                    r4 = sycl::float4(kernels::f32_from_f16(h4.x()), kernels::f32_from_f16(h4.y()),
                                      kernels::f32_from_f16(h4.z()), kernels::f32_from_f16(h4.w()));
                } else {
                    r4 = *reinterpret_cast<const sycl::float4*>(r + d);
                }
                const sycl::float4 x4(sycl::fma(bo4[k].x(), scc, r4.x()), sycl::fma(bo4[k].y(), scc, r4.y()),
                                      sycl::fma(bo4[k].z(), scc, r4.z()), sycl::fma(bo4[k].w(), scc, r4.w()));
                if constexpr (R_F16) {
                    *reinterpret_cast<sycl::ushort4*>(r16 + d) =
                        sycl::ushort4(hf_sat(x4.x()), hf_sat(x4.y()), hf_sat(x4.z()), hf_sat(x4.w()));
                } else {
                    *reinterpret_cast<sycl::float4*>(r + d) = x4;
                }
                vx[k] = x4;
                ss = sycl::fma(x4.x(), x4.x(), ss);
                ss = sycl::fma(x4.y(), x4.y(), ss);
                ss = sycl::fma(x4.z(), x4.z(), ss);
                ss = sycl::fma(x4.w(), x4.w(), ss);
            }
            const float ws = warp_sum(sg, ss);
            if (lane == 0) sh[c * kWarps + warp] = ws;
            sycl::group_barrier(it.get_group());
            float tot_ss = 0.0f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) tot_ss += sh[c * kWarps + w];
            const float rs = sycl::rsqrt(tot_ss / (float) Nt + eps);
            if (tid == 0 && rs_out != nullptr) rs_out[row] = rs;
            const float* wc = w_norm_next + (size_t) c * Nt;
            uint16_t* xd = xn16 + (size_t) row * Nt;
#pragma unroll
            for (int k = 0; k < kV4PerThr; ++k) {
                const int d = (tid + k * kWg) * 4;
                const sycl::float4 w4 = *reinterpret_cast<const sycl::float4*>(wc + d);
                const sycl::float4 v4 = vx[k] * (rs * w4);
                const sycl::ushort4 hi4(bf(v4.x()), bf(v4.y()), bf(v4.z()), bf(v4.w()));
                *reinterpret_cast<sycl::ushort4*>(xd + d) = hi4;
                if (do_inj) {
                    const float x0 = sycl::bit_cast<float>((uint32_t) hi4.x() << 16);
                    const float x1 = sycl::bit_cast<float>((uint32_t) hi4.y() << 16);
                    const float x2 = sycl::bit_cast<float>((uint32_t) hi4.z() << 16);
                    const float x3 = sycl::bit_cast<float>((uint32_t) hi4.w() << 16);
#pragma unroll
                    for (int co = 0; co < HC; ++co) {
                        const sycl::ushort4 wi4 = *reinterpret_cast<const sycl::ushort4*>(
                            w_inj_next + (size_t) co * Dt + (size_t) c * Nt + (size_t) d);
                        float acc = inj_acc[co];
                        acc = sycl::fma(x0, sycl::bit_cast<float>((uint32_t) wi4.x() << 16), acc);
                        acc = sycl::fma(x1, sycl::bit_cast<float>((uint32_t) wi4.y() << 16), acc);
                        acc = sycl::fma(x2, sycl::bit_cast<float>((uint32_t) wi4.z() << 16), acc);
                        acc = sycl::fma(x3, sycl::bit_cast<float>((uint32_t) wi4.w() << 16), acc);
                        inj_acc[co] = acc;
                    }
                }
            }
        }
        if (do_inj) {
            sycl::group_barrier(it.get_group());
#pragma unroll
            for (int co = 0; co < HC; ++co) {
                const float wv = warp_sum(sg, inj_acc[co]);
                if (lane == 0) sh[co * kWarps + warp] = wv;
            }
            sycl::group_barrier(it.get_group());
            if (tid < HC) {
                float tot = 0.0f;
#pragma unroll
                for (int w = 0; w < kWarps; ++w) tot += sh[tid * kWarps + w];
                inj_next[(size_t) t * HC + (size_t) tid] = tot;
            }
        }
    }

    [[sycl::reqd_work_group_size(kWg), sycl::reqd_sub_group_size(WARP)]]
    void operator()(sycl::nd_item<1> it) const requires(!GRF) { body(it); }
    void operator()(sycl::nd_item<1> it) const requires(GRF) { body(it); }
    auto get(sycl::ext::oneapi::experimental::properties_tag) const requires(GRF) {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>,
            sycl::ext::oneapi::experimental::sub_group_size<WARP>};
    }
};

template <int Nt, bool BO_BF16 = false, bool R_F16 = false>
void gr_write_norm_rs_inj_impl(float* R, const float* bo, const float* inj_prev, int64_t inj_ld,
                               const float* w_norm_next, const uint16_t* w_inj_next, float eps, float* rs_out,
                               uint16_t* xn16, float* inj_next, int64_t T, void* stream) {
    auto& q = Q(stream);
    constexpr int kWg = 128;
    constexpr int kWarps = kWg / WARP;
    if (hc_large_grf_ok<GrWriteNormRsInjKernel<Nt, true, BO_BF16, R_F16>>(q)) {
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sh(sycl::range<1>(static_cast<size_t>(HC) * static_cast<size_t>(kWarps)), h);
            h.parallel_for(sycl::nd_range<1>((size_t) T * kWg, kWg),
                           GrWriteNormRsInjKernel<Nt, true, BO_BF16, R_F16>{R, bo, inj_prev, inj_ld, w_norm_next,
                                                                             w_inj_next, eps, rs_out, xn16, inj_next,
                                                                             sh});
        });
    } else {
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sh(sycl::range<1>(static_cast<size_t>(HC) * static_cast<size_t>(kWarps)), h);
            h.parallel_for(sycl::nd_range<1>((size_t) T * kWg, kWg),
                           GrWriteNormRsInjKernel<Nt, false, BO_BF16, R_F16>{R, bo, inj_prev, inj_ld, w_norm_next,
                                                                              w_inj_next, eps, rs_out, xn16, inj_next,
                                                                              sh});
        });
    }
}
}  // namespace
void gr_norm_rs_inj(const float* R, const float* w_norm, const uint16_t* w_inj, float eps, float* rs_out,
                    uint16_t* xn16, float* inj_out, int64_t T, void* stream, int n_embd) {
    if (T <= 0) return;
    const int ne = n_embd > 0 ? n_embd : N;
    if (kernels::hc_norm_rs_inj_fast(R, w_norm, w_inj, eps, rs_out, xn16, inj_out, T, stream, ne)) return;
    if (ne == 2560) gr_norm_rs_inj_impl<2560>(R, w_norm, w_inj, eps, rs_out, xn16, inj_out, T, stream);
    else if (ne == 2048) gr_norm_rs_inj_impl<2048>(R, w_norm, w_inj, eps, rs_out, xn16, inj_out, T, stream);
    else throw core::DeviceError("gr_norm_rs_inj: unsupported n_embd");
}
void gr_write_norm_rs_inj(float* R, const float* bo, const float* inj_prev, int64_t inj_ld, const float* w_norm_next,
                          const uint16_t* w_inj_next, float eps, float* rs_out, uint16_t* xn16, float* inj_next,
                          int64_t T, void* stream, int n_embd, bool bo_bf16, bool r_f16) {
    if (T <= 0) return;
    const int ne = n_embd > 0 ? n_embd : N;
    if (kernels::hc_write_norm_rs_inj_fast(R, bo, inj_prev, inj_ld, w_norm_next, w_inj_next, eps, rs_out, xn16,
                                           inj_next, T, stream, ne, bo_bf16, r_f16))
        return;
    auto go = [&]<int Nt>() {
        if (bo_bf16 && r_f16)
            gr_write_norm_rs_inj_impl<Nt, true, true>(R, bo, inj_prev, inj_ld, w_norm_next, w_inj_next, eps, rs_out,
                                                      xn16, inj_next, T, stream);
        else if (bo_bf16)
            gr_write_norm_rs_inj_impl<Nt, true, false>(R, bo, inj_prev, inj_ld, w_norm_next, w_inj_next, eps, rs_out,
                                                       xn16, inj_next, T, stream);
        else if (r_f16)
            gr_write_norm_rs_inj_impl<Nt, false, true>(R, bo, inj_prev, inj_ld, w_norm_next, w_inj_next, eps, rs_out,
                                                       xn16, inj_next, T, stream);
        else
            gr_write_norm_rs_inj_impl<Nt, false, false>(R, bo, inj_prev, inj_ld, w_norm_next, w_inj_next, eps, rs_out,
                                                        xn16, inj_next, T, stream);
    };
    if (ne == 2560) go.template operator()<2560>();
    else if (ne == 2048) go.template operator()<2048>();
    else throw core::DeviceError("gr_write_norm_rs_inj: unsupported n_embd");
}
void gr_mix_xn16(const uint16_t* xn16, const float* g, float* mixed, uint16_t* mixed16, int64_t T, void* stream,
                 uint16_t* mixed_h, uint16_t* mixed16_lo, int n_embd) {
    if (T <= 0) return;
    const int64_t ne = n_embd > 0 ? n_embd : N;
    const int64_t hd = (int64_t) HC * ne;
    const int64_t kN4 = ne / 4;
    Q(stream).parallel_for(sycl::range<1>((size_t) (T * kN4)), [=](sycl::id<1> id) {
        const int64_t idx4 = (int64_t) id[0];
        const int64_t t = idx4 / kN4;
        const int64_t d = (idx4 - t * kN4) * 4;
        sycl::float4 s(0.0f);
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            const int64_t j = t * hd + (int64_t) c * ne + d;
            const sycl::ushort4 xh = *reinterpret_cast<const sycl::ushort4*>(xn16 + j);
            const sycl::float4 g4 = *reinterpret_cast<const sycl::float4*>(g + j);
            s.x() = sycl::fma(sycl::bit_cast<float>((uint32_t) xh.x() << 16), sigm(g4.x()), s.x());
            s.y() = sycl::fma(sycl::bit_cast<float>((uint32_t) xh.y() << 16), sigm(g4.y()), s.y());
            s.z() = sycl::fma(sycl::bit_cast<float>((uint32_t) xh.z() << 16), sigm(g4.z()), s.z());
            s.w() = sycl::fma(sycl::bit_cast<float>((uint32_t) xh.w() << 16), sigm(g4.w()), s.w());
        }
        s *= (1.0f / (float) HC);
        const int64_t out = t * ne + d;
        if (mixed) *reinterpret_cast<sycl::float4*>(mixed + out) = s;
        if (mixed16) {
            const sycl::ushort4 h4(bf(s.x()), bf(s.y()), bf(s.z()), bf(s.w()));
            *reinterpret_cast<sycl::ushort4*>(mixed16 + out) = h4;
            if (mixed16_lo) {
                *reinterpret_cast<sycl::ushort4*>(mixed16_lo + out) =
                    sycl::ushort4(bf_lo(s.x(), h4.x()), bf_lo(s.y(), h4.y()), bf_lo(s.z(), h4.z()),
                                  bf_lo(s.w(), h4.w()));
            }
        }
        if (mixed_h) {
            *reinterpret_cast<sycl::ushort4*>(mixed_h + out) =
                sycl::ushort4(hf(s.x()), hf(s.y()), hf(s.z()), hf(s.w()));
        }
    });
}
void gr_mix_xn16_sig_bf16(const uint16_t* xn16, const uint16_t* sig_g16, float* mixed, uint16_t* mixed16, int64_t T,
                          void* stream, uint16_t* mixed_h, uint16_t* mixed16_lo, int n_embd) {
    if (T <= 0) return;
    const int64_t ne = n_embd > 0 ? n_embd : N;
    const int64_t hd = (int64_t) HC * ne;
    const int64_t kN4 = ne / 4;
    Q(stream).parallel_for(sycl::range<1>((size_t) (T * kN4)), [=](sycl::id<1> id) {
        const int64_t idx4 = (int64_t) id[0];
        const int64_t t = idx4 / kN4;
        const int64_t d = (idx4 - t * kN4) * 4;
        sycl::float4 s(0.0f);
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            const int64_t j = t * hd + (int64_t) c * ne + d;
            const sycl::ushort4 xh = *reinterpret_cast<const sycl::ushort4*>(xn16 + j);
            const sycl::ushort4 gh = *reinterpret_cast<const sycl::ushort4*>(sig_g16 + j);
            s.x() = sycl::fma(sycl::bit_cast<float>((uint32_t) xh.x() << 16),
                              sycl::bit_cast<float>((uint32_t) gh.x() << 16), s.x());
            s.y() = sycl::fma(sycl::bit_cast<float>((uint32_t) xh.y() << 16),
                              sycl::bit_cast<float>((uint32_t) gh.y() << 16), s.y());
            s.z() = sycl::fma(sycl::bit_cast<float>((uint32_t) xh.z() << 16),
                              sycl::bit_cast<float>((uint32_t) gh.z() << 16), s.z());
            s.w() = sycl::fma(sycl::bit_cast<float>((uint32_t) xh.w() << 16),
                              sycl::bit_cast<float>((uint32_t) gh.w() << 16), s.w());
        }
        s *= (1.0f / (float) HC);
        const int64_t out = t * ne + d;
        if (mixed) *reinterpret_cast<sycl::float4*>(mixed + out) = s;
        if (mixed16) {
            const sycl::ushort4 h4(bf(s.x()), bf(s.y()), bf(s.z()), bf(s.w()));
            *reinterpret_cast<sycl::ushort4*>(mixed16 + out) = h4;
            if (mixed16_lo) {
                *reinterpret_cast<sycl::ushort4*>(mixed16_lo + out) =
                    sycl::ushort4(bf_lo(s.x(), h4.x()), bf_lo(s.y(), h4.y()), bf_lo(s.z(), h4.z()),
                                  bf_lo(s.w(), h4.w()));
            }
        }
        if (mixed_h) {
            *reinterpret_cast<sycl::ushort4*>(mixed_h + out) =
                sycl::ushort4(hf(s.x()), hf(s.y()), hf(s.z()), hf(s.w()));
        }
    });
}
void gr_write_cvec_norm_rs(float* R, const float* bo, const float* inj, int64_t inj_ld, int64_t layer, const float* w,
                           float eps, float* rs_out, uint16_t* xn16, int64_t T, void* stream, uint16_t* xn16_lo,
                           int n_embd) {
    const int ne = n_embd > 0 ? n_embd : N;
    constexpr int MAX_PER = (N + 255) / 256;
    if (ne <= 0 || ne > MAX_PER * 256) throw core::DeviceError("gr_write_cvec_norm_rs: unsupported n_embd");
    const kernels::Cvec& cv = kernels::cvec();
    const kernels::CvecTables tb = kernels::cvec_tables();
    if (tb.dir == nullptr || cv.n_embd != ne || cv.hc != HC || cv.rank != 1 || cv.subblocks != 1)
        throw core::DeviceError("gr_write_cvec_norm_rs: incompatible control vector");
    const float* dir = tb.dir + layer * ne;
    const float* s_l = tb.s;
    const int* on = tb.on;
    const int mode = cv.mode;
    Q(stream).submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh(sycl::range<1>(32), h);
        sycl::local_accessor<float, 1> part(sycl::range<1>(256 / WARP), h);
        h.parallel_for(sycl::nd_range<1>((size_t) (T * HC) * 256, 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int64_t row = (int64_t) it.get_group(0);   // t * 4 + c
            const int64_t t = row / HC;
            const int c = (int) (row % HC);
            const int tid = (int) it.get_local_id(0);
            float* r = R + row * ne;
            const float sc = 2.0f * sigm(inj[t * inj_ld + c] / (float) HC);
            const float sv = s_l[layer];
            const bool steer = *on != 0 && sv != 0.0f;   // uniform over the group
            float x[MAX_PER];
            float dot = 0.0f;
            int k = 0;
            for (int d = tid; d < ne; d += 256, ++k) {   // gr_write, then cvec_apply's dot
                const float xv = sycl::fma(bo[t * ne + d], sc, r[d]);
                x[k] = xv;
                if (steer && mode == 0) dot = sycl::fma(xv, dir[d], dot);
            }
            if (steer && mode == 0) {   // cvec_apply's two-level sum
                for (int o = 16; o > 0; o >>= 1) dot += strata_shfl_xor(sg, dot, o);
                if ((tid & 31) == 0) part[tid >> 5] = dot;
                sycl::group_barrier(it.get_group());
                if (tid < 32) {
                    float p = tid < 256 / 32 ? part[tid] : 0.0f;
                    for (int o = 16; o > 0; o >>= 1) p += strata_shfl_xor(sg, p, o);
                    if (tid == 0) part[0] = p;
                }
                sycl::group_barrier(it.get_group());
                dot = part[0] * sv;
            }
            float ss = 0.0f;
            k = 0;
            for (int d = tid; d < ne; d += 256, ++k) {   // the update, then gr_norm_rs's sum of squares
                float xv = x[k];
                if (steer) xv = mode == 0 ? sycl::fma(-dot, dir[d], xv) : xv + dir[d];
                r[d] = xv;
                x[k] = xv;
                ss += xv * xv;
            }
            const float rs = sycl::rsqrt(block_sum(it, ss, &sh[0]) / (float) ne + eps);
            if (tid == 0) rs_out[row] = rs;
            k = 0;
            for (int d = tid; d < ne; d += 256, ++k) {
                const float v = x[k] * rs * w[c * ne + d];
                const uint16_t hi = bf(v);
                xn16[row * ne + d] = hi;
                if (xn16_lo) xn16_lo[row * ne + d] = bf_lo(v, hi);
            }
        });
    });
}
void gr_write(float* R, const float* bo, const float* inj, int64_t inj_ld, int64_t T, void* stream, int n_embd,
              bool bo_bf16) {
    const int64_t ne = n_embd > 0 ? n_embd : N;
    const int64_t hd = (int64_t) HC * ne;
    const auto* bo16 = reinterpret_cast<const uint16_t*>(bo);
    Q(stream).parallel_for(sycl::range<1>((size_t) (T * hd)), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0], t = i / hd, c = (i % hd) / ne, d = i % ne;
        const float bv = bo_bf16 ? sycl::bit_cast<float>((uint32_t) bo16[t * ne + d] << 16) : bo[t * ne + d];
        R[i] = sycl::fma(bv, 2.0f * sigm(inj[t * inj_ld + c] / (float) HC), R[i]);
    });
}
void gr_broadcast(const float* e, float* R, int64_t T, void* stream, int n_embd) {
    const int64_t ne = n_embd > 0 ? n_embd : N;
    const int64_t hd = (int64_t) HC * ne;
    Q(stream).parallel_for(sycl::range<1>((size_t) (T * hd)), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0], t = i / hd, d = i % ne;
        R[i] = e[t * ne + d];
    });
}

// ---------------------------------------------------------------- GDN
// The kernels of one GDN shape: HK key heads and HV value heads of S, conv channels C = 2 HK S + HV S.  Qwen3.8 is
// <16, 48>, Ornith-1.5 (qwen35moe) and Qwen3.5-9B <16, 32>, Qwen3.5's 2B and 0.8B <16, 16>; the public functions below
// dispatch on the shape.
template <int HK, int HV>
struct Gdn {
    static constexpr int C = 2 * HK * S + HV * S;
    static constexpr int GDN_TB = 8, VPK = HV / HK;
    // the output gate: sigmoid(z) (Qwen3.8) or silu(z) (qwen35moe)
    static float zgate(float z, bool silu) { return silu ? z * sigm(z) : sigm(z); }
    // the recurrence's shared per-token step for one (head, column); returns the column's output before the norm
    template <int COLS>
    static float rec_step(const sycl::nd_item<1>& it, float* s, const float* ht, const float* gate, const float* beta,
                          int64_t t, int head, int qh, int rg, int c, int col, int tid, float* sk, float* sq, float* red) {
        sycl::group_barrier(it.get_group());
        if (tid < S) { sq[tid] = ht[qh * S + tid]; sk[tid] = ht[HK * S + qh * S + tid]; }
        sycl::group_barrier(it.get_group());
        const float g = sycl::exp(gate[t * HV + head]);
        float kv = 0.0f;
        for (int r = 0; r < RPG; ++r) kv = sycl::fma(s[r], sk[rg * RPG + r], kv);
        red[rg * COLS + c] = kv;
        sycl::group_barrier(it.get_group());
        const float kv_col = red[c] + red[COLS + c] + red[2 * COLS + c] + red[3 * COLS + c];
        const float delta = (ht[2 * HK * S + head * S + col] - g * kv_col) * beta[t * HV + head];
        float o = 0.0f;
        for (int r = 0; r < RPG; ++r) {
            s[r] = sycl::fma(g, s[r], sk[rg * RPG + r] * delta);
            o = sycl::fma(s[r], sq[rg * RPG + r], o);
        }
        sycl::group_barrier(it.get_group());
        red[rg * COLS + c] = o;
        sycl::group_barrier(it.get_group());
        return (red[c] + red[COLS + c] + red[2 * COLS + c] + red[3 * COLS + c]) * sycl::rsqrt((float) S);
    }

    struct Gates {
        const float* ab = nullptr;
        int64_t ld_elems = 2ll * HV;
        const float* dt = nullptr;
        const float* ssm_a = nullptr;
        float* gate = nullptr;
        float* beta = nullptr;

        void write(int64_t i) const {
            const int64_t t = i / HV, head = i % HV;
            const float v = ab[t * ld_elems + head] + dt[head];
            gate[i] = (v > 20.0f ? v : sycl::log1p(sycl::exp(v))) * ssm_a[head];
            beta[i] = sigm(ab[t * ld_elems + HV + head]);
        }
    };

    static void gates(const Gates& g, int64_t T, void* stream) {
        auto ev = Q(stream).parallel_for(sycl::range<1>((size_t) (T * HV)), [=](sycl::id<1> id) {
            g.write((int64_t) id[0]);
        });
        if (stream == nullptr) core::Runtime::get().wait(ev, "gdn_gates");
    }

    template <bool QKV_BF16 = false>
    static void conv_impl(float* hist, const void* qkv_raw, const float* w, float* h, int64_t T, float eps,
                          void* stream, int64_t ld_elems = C, Gates gates_in = {}) {
        if (T <= 0) return;
        auto& q = Q(stream);
        const bool do_gates = gates_in.ab != nullptr;
        const int64_t ng = do_gates ? T * HV : 0;
        const auto* qkv_f32 = static_cast<const float*>(qkv_raw);
        const auto* qkv_b16 = static_cast<const uint16_t*>(qkv_raw);
        auto read_qkv = [=](int64_t idx) -> float {
            if constexpr (QKV_BF16) return sycl::bit_cast<float>((uint32_t) qkv_b16[idx] << 16);
            else return qkv_f32[idx];
        };
        // The convolution's readers of history must finish before this kernel overwrites it. The gate epilogue
        // needs no history and shares the launch, without serializing the gate work per convolution channel.
        auto save_history = [&] {
            q.parallel_for(sycl::range<1>((size_t) std::max<int64_t>(C, ng)), [=](sycl::id<1> id) {
                const int64_t i = (int64_t) id[0];
                if (i < ng) gates_in.write(i);
                if (i < C) {
                    float v[3];
                    for (int k = 0; k < 3; ++k) {
                        const int64_t t = T - 3 + k;
                        v[k] = t >= 0 ? read_qkv(t * ld_elems + i) : hist[i * 3 + t + 3];
                    }
                    for (int k = 0; k < 3; ++k) hist[i * 3 + k] = v[k];
                }
            });
        };
        if (T <= CONV_TILE) {
            // one work-item per channel walks the chunk
            q.parallel_for(sycl::range<1>(C), [=](sycl::id<1> id) {
                const int c = (int) id[0];
                float v0 = hist[(ptrdiff_t) c * 3], v1 = hist[(ptrdiff_t) c * 3 + 1], v2 = hist[(ptrdiff_t) c * 3 + 2];
                const float w0 = w[(ptrdiff_t) c * 4], w1 = w[(ptrdiff_t) c * 4 + 1], w2 = w[(ptrdiff_t) c * 4 + 2], w3 = w[(ptrdiff_t) c * 4 + 3];
                for (int64_t t = 0; t < T; ++t) {
                    const float x = read_qkv(t * ld_elems + c);
                    const float s = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
                    h[t * C + c] = s / (1.0f + sycl::exp(-s));
                    v0 = v1; v1 = v2; v2 = x;
                }
                hist[(ptrdiff_t) c * 3] = v0; hist[(ptrdiff_t) c * 3 + 1] = v1; hist[(ptrdiff_t) c * 3 + 2] = v2;
                if (do_gates && c < HV)
                    for (int64_t t = 0; t < T; ++t) gates_in.write(t * HV + c);
            });
        } else {
            // C-3: tiled over tokens, each tile reading its 3 predecessors from the chunk (or the history before it);
            // the same expression per element, then the history written afterwards
            const size_t tiles = (size_t) ((T + CONV_TILE - 1) / CONV_TILE);
            static const bool fused = [] {   // upstream 9668e324; STRATA_GDN_CONVL2=0: the conv, then the norm kernel
                const char* v = strata::env_get("GDN_CONVL2");
                return v == nullptr || std::strtol(v, nullptr, 10) != 0;
            }();
            if (fused) {
                // a work-group is one head's S channels of one tile: for q/k heads, process 16-token register sub-tiles
                // so conv + SiLU + L2 norm write h once (avoiding 3 redundant global passes over h) with bit-identical
                // warp_sum / four-partial order.
                q.submit([&](sycl::handler& hd) {
                    constexpr int kSub = 16;
                    sycl::local_accessor<float, 1> part(sycl::range<1>((size_t) 4 * kSub), hd);
                    hd.parallel_for(sycl::nd_range<2>({tiles, (size_t) C}, {1, (size_t) S}), [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(WARP)]] {
                        const sycl::sub_group sg = it.get_sub_group();
                        const int c = (int) it.get_global_id(1), tid = (int) it.get_local_id(1);
                        const int64_t t0 = (int64_t) it.get_group(0) * CONV_TILE;
                        const int64_t t1 = t0 + CONV_TILE < T ? t0 + CONV_TILE : T;
                        auto input = [&](int64_t t) -> float { return t >= 0 ? read_qkv(t * ld_elems + c) : hist[c * 3 + (int) (t + 3)]; };
                        float v0 = input(t0 - 3), v1 = input(t0 - 2), v2 = input(t0 - 1);
                        const float* wc = w + (size_t) c * 4;
                        const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
                        if ((int) it.get_group(1) >= 2 * HK) {   // the v channels: no norm (the whole group)
                            for (int64_t t = t0; t < t1; ++t) {
                                const float x = read_qkv(t * ld_elems + c);
                                const float s = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
                                h[t * C + c] = s / (1.0f + sycl::exp(-s));
                                v0 = v1; v1 = v2; v2 = x;
                            }
                            return;
                        }
                        for (int64_t tb = t0; tb < t1; tb += kSub) {
                            const int nsub = (int) (tb + kSub < t1 ? kSub : (t1 - tb));
                            if (nsub == kSub) {
                                // Compile-time unrolled full sub-tile promotes val[kSub] into GRFs (0 B private memory
                                // spill instead of 2 KiB per subgroup) while preserving bit-identical reduction order.
                                float val[kSub];
#pragma unroll
                                for (int k = 0; k < kSub; ++k) {
                                    const float x = read_qkv((tb + k) * ld_elems + c);
                                    const float s = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
                                    const float v = s / (1.0f + sycl::exp(-s));
                                    val[k] = v;
                                    const float sq = warp_sum(sg, v * v);
                                    if ((tid & 31) == 0) part[k * 4 + (tid >> 5)] = sq;
                                    v0 = v1; v1 = v2; v2 = x;
                                }
                                sycl::group_barrier(it.get_group());
#pragma unroll
                                for (int k = 0; k < kSub; ++k) {
                                    const size_t p4 = static_cast<size_t>(k) * 4u;
                                    const float ss = part[p4] + part[p4 + 1] + part[p4 + 2] + part[p4 + 3];
                                    h[(tb + k) * C + c] = val[k] * sycl::rsqrt(ss + eps);
                                }
                            } else {
                                // Tail sub-tile (< kSub tokens): use SLM staging instead of a dynamically-indexed
                                // local array so the kernel stays at 0 B private memory.
                                for (int k = 0; k < nsub; ++k) {
                                    const float x = read_qkv((tb + k) * ld_elems + c);
                                    const float s = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
                                    const float v = s / (1.0f + sycl::exp(-s));
                                    h[(tb + k) * C + c] = v;
                                    const float sq = warp_sum(sg, v * v);
                                    if ((tid & 31) == 0) part[k * 4 + (tid >> 5)] = sq;
                                    v0 = v1; v1 = v2; v2 = x;
                                }
                                sycl::group_barrier(it.get_group());
                                for (int k = 0; k < nsub; ++k) {
                                    const size_t p4 = static_cast<size_t>(k) * 4u;
                                    const float ss = part[p4] + part[p4 + 1] + part[p4 + 2] + part[p4 + 3];
                                    h[(tb + k) * C + c] *= sycl::rsqrt(ss + eps);
                                }
                            }
                            if (tb + kSub < t1) sycl::group_barrier(it.get_group());
                        }
                    });
                });
                save_history();
                if (stream == nullptr) q.wait_and_throw();
                return;
            }
            q.parallel_for(sycl::range<2>(tiles, C), [=](sycl::id<2> id) {
                const int c = (int) id[1];
                const int64_t t0 = (int64_t) id[0] * CONV_TILE;
                const int64_t t1 = t0 + CONV_TILE < T ? t0 + CONV_TILE : T;
                auto input = [&](int64_t t) -> float { return t >= 0 ? read_qkv(t * ld_elems + c) : hist[c * 3 + (int) (t + 3)]; };
                float v0 = input(t0 - 3), v1 = input(t0 - 2), v2 = input(t0 - 1);
                const float w0 = w[(ptrdiff_t) c * 4], w1 = w[(ptrdiff_t) c * 4 + 1], w2 = w[(ptrdiff_t) c * 4 + 2], w3 = w[(ptrdiff_t) c * 4 + 3];
                for (int64_t t = t0; t < t1; ++t) {
                    const float x = read_qkv(t * ld_elems + c);
                    const float s = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
                    h[t * C + c] = s / (1.0f + sycl::exp(-s));
                    v0 = v1; v1 = v2; v2 = x;
                }
            });
            save_history();
        }
        // the L2 norm of the 32 q/k heads per token, 128 work-items each
        q.submit([&](sycl::handler& hd) {
            sycl::local_accessor<float, 1> part(sycl::range<1>(4), hd);
            hd.parallel_for(sycl::nd_range<2>({(size_t) T, (size_t) 2 * HK * S}, {1, S}), [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(WARP)]] {
                const sycl::sub_group sg = it.get_sub_group();
                const int64_t t = (int64_t) it.get_group(0);
                const int head = (int) it.get_group(1), tid = (int) it.get_local_id(1);
                float* x = h + t * C + (int64_t) head * S;
                const float v = x[tid];
                const float sq = warp_sum(sg, v * v);
                if ((tid & 31) == 0) part[tid >> 5] = sq;
                sycl::group_barrier(it.get_group());
                const float ss = part[0] + part[1] + part[2] + part[3];
                x[tid] = v * sycl::rsqrt(ss + eps);
            });
        });
        if (stream == nullptr) q.wait_and_throw();
    }

    static void conv(float* hist, const float* qkv, const float* w, float* h, int64_t T, float eps, void* stream,
                     int64_t ld_elems = C, Gates gates_in = {}) {
        conv_impl<false>(hist, qkv, w, h, T, eps, stream, ld_elems, gates_in);
    }

    // The recurrence with one value column a work-item and all S rows of its state in registers (the large register
    // file): no barrier, no local memory, q and k read once per sub-group and handed out by sub-group broadcasts.  Per
    // column the same arithmetic in the same order as the D-2 kernel below (four row groups of S / 4, summed left to
    // right), so the same bits.  B70, one DeltaNet layer over 26K tokens: 32 ms against D-2's 42.
    template <int SG>
    struct GdnRecLane {
        float* state;
        const float* h;
        const float* gate;
        const float* beta;
        float* y;
        int64_t T;
        bool grouped;
        static constexpr int NJ = S / SG;   // the q and k values a work-item holds
        static constexpr int QR = S / 4;    // the D-2 kernel's rows per row group
        void operator()(sycl::nd_item<1> it) const {
            const sycl::sub_group sg = it.get_sub_group();
            const int lane = (int) sg.get_local_linear_id();
            const int gcol = (int) it.get_global_id(0), head = gcol / S, col = gcol % S;
            const int qh = grouped ? head / VPK : head % HK;
            const size_t rs = (size_t) HV * S;
            float* base = state + (size_t) head * S + col;
            float s[S];
    #pragma unroll
            for (int r = 0; r < S; ++r) s[r] = base[r * rs];
            float nk[NJ], nq[NJ], nv = 0.0f, ng = 0.0f, nb = 0.0f;
            auto fetch = [&](int64_t t) {
                const float* ht = h + t * C;
    #pragma unroll
                for (int j = 0; j < NJ; ++j) {
                    nq[j] = ht[qh * S + j * SG + lane];
                    nk[j] = ht[HK * S + qh * S + j * SG + lane];
                }
                nv = ht[2 * HK * S + head * S + col];
                ng = gate[t * HV + head];
                nb = beta[t * HV + head];
            };
            if (T > 0) fetch(0);
            for (int64_t t = 0; t < T; ++t) {
                float ck[NJ], cq[NJ];
    #pragma unroll
                for (int j = 0; j < NJ; ++j) { ck[j] = nk[j]; cq[j] = nq[j]; }
                const float cv = nv, cg = ng, cbt = nb;
                if (t + 1 < T) fetch(t + 1);
                const float g = sycl::exp(cg);
                // the four row groups' sums interleaved, each still in row order: four independent chains instead of one
                // (1.7x on the B70)
                float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
                for (int i = 0; i < QR; ++i)
    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const int r = k * QR + i;
                        a[k] = sycl::fma(s[r], sycl::select_from_group(sg, ck[r / SG], r % SG), a[k]);
                    }
                const float delta = (cv - g * (a[0] + a[1] + a[2] + a[3])) * cbt;
    #pragma unroll
                for (int r = 0; r < S; ++r)
                    s[r] = sycl::fma(g, s[r], sycl::select_from_group(sg, ck[r / SG], r % SG) * delta);
                float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
                for (int i = 0; i < QR; ++i)
    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const int r = k * QR + i;
                        o[k] = sycl::fma(s[r], sycl::select_from_group(sg, cq[r / SG], r % SG), o[k]);
                    }
                y[t * HV * S + (int64_t) head * S + col] = (o[0] + o[1] + o[2] + o[3]) * sycl::rsqrt((float) S);
            }
    #pragma unroll
            for (int r = 0; r < S; ++r) base[r * rs] = s[r];
        }
        auto get(sycl::ext::oneapi::experimental::properties_tag) const {
            return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>,
                                                               sycl::ext::oneapi::experimental::sub_group_size<SG>};
        }
    };

    // The key-head form (upstream's gdn_rec_kh_kernel): a work-group takes one key head's VPK value heads and CB of their
    // columns, so every q and k value it reads feeds VPK heads, and 64 work-groups walk the chunk instead of 192.  The
    // inputs come in blocks of GDN_TB tokens, read into registers while the block before computes and stored to local
    // memory after it (upstream's cp.async), and a token takes two barriers instead of four.  Per value head and column
    // the same arithmetic in the same order as the D-2 kernel: the same bits.
    struct GdnRecKh {
        static constexpr int NT = CB * RG, QK4 = GDN_TB * 2 * (S / 4), V4 = GDN_TB * VPK * (CB / 4), GB = 2 * GDN_TB * VPK;
        static constexpr int NQK = (QK4 + NT - 1) / NT, NV = (V4 + NT - 1) / NT;
        float* state;
        const float* h;
        const float* gate;
        const float* beta;
        float* y;
        int64_t T;
        bool grouped;
        sycl::local_accessor<float, 1> sq, sk, sv, sgb, rkv, ro;   // [2][TB][S] x2, [2][TB][VPK][CB], [2][2][TB][VPK], ...

        // the work-group as an attribute: without it an AMD GPU's compiler sizes a wave's registers for 1,024 work-items
        // (192 VGPRs on gfx12), and with three value heads a work-item's state spilled
        [[sycl::reqd_work_group_size(NT)]] void operator()(sycl::nd_item<1> it) const {
            const int qh = (int) it.get_group(0) / NCB, cb = (int) it.get_group(0) % NCB;
            const int tid = (int) it.get_local_id(0), c = tid % CB, rg = tid / CB, col = cb * CB + c;
            auto vhead = [&](int j) { return grouped ? qh * VPK + j : qh + j * HK; };
            float s[VPK][RPG];
            const size_t rs = (size_t) HV * S;
    #pragma unroll
            for (int j = 0; j < VPK; ++j) {
                const float* base = state + ((size_t) (rg * RPG) * HV + (size_t) vhead(j)) * S + col;
    #pragma unroll
                for (int r = 0; r < RPG; ++r) s[j][r] = base[r * rs];
            }
            const int64_t nblk = (T + GDN_TB - 1) / GDN_TB;
            sycl::float4 rqk[NQK], rv[NV];
            float rgb = 0.0f;
            auto load = [&](int64_t k) {   // tokens [k * TB, k * TB + TB) into registers
                const int64_t t0 = k * GDN_TB;
    #pragma unroll
                for (int n = 0; n < NQK; ++n) {
                    const int p = tid + n * NT;
                    if (p >= QK4) break;
                    const int i = p / (2 * (S / 4)), w = p % (2 * (S / 4)), isk = w / (S / 4), jj = (w % (S / 4)) * 4;
                    rqk[n] = t0 + i < T ? *reinterpret_cast<const sycl::float4*>(h + (t0 + i) * C + (int64_t) ((isk ? HK * S : 0) + qh * S + jj))
                                        : sycl::float4(0.0f);
                }
    #pragma unroll
                for (int n = 0; n < NV; ++n) {
                    const int p = tid + n * NT;
                    if (p >= V4) break;
                    const int i = p / (VPK * (CB / 4)), w = p % (VPK * (CB / 4)), j = w / (CB / 4), jj = (w % (CB / 4)) * 4;
                    rv[n] = t0 + i < T ? *reinterpret_cast<const sycl::float4*>(h + (t0 + i) * C +
                                                                                 (int64_t) (2 * HK * S + vhead(j) * S + cb * CB + jj))
                                       : sycl::float4(0.0f);
                }
                if (tid < GB) {
                    const int isb = tid / (GDN_TB * VPK), w = tid % (GDN_TB * VPK), i = w / VPK, j = w % VPK;
                    rgb = t0 + i < T ? (isb ? beta : gate)[(t0 + i) * HV + (int64_t) vhead(j)] : 0.0f;
                }
            };
            auto store = [&](int bb) {     // the registers into buffer bb
    #pragma unroll
                for (int n = 0; n < NQK; ++n) {
                    const int p = tid + n * NT;
                    if (p >= QK4) break;
                    const int i = p / (2 * (S / 4)), w = p % (2 * (S / 4)), isk = w / (S / 4), jj = (w % (S / 4)) * 4;
                    const auto& dst = isk ? sk : sq;
                    for (int e = 0; e < 4; ++e) dst[((size_t) bb * GDN_TB + i) * S + jj + e] = rqk[n][e];
                }
    #pragma unroll
                for (int n = 0; n < NV; ++n) {
                    const int p = tid + n * NT;
                    if (p >= V4) break;
                    const int i = p / (VPK * (CB / 4)), w = p % (VPK * (CB / 4)), j = w / (CB / 4), jj = (w % (CB / 4)) * 4;
                    for (int e = 0; e < 4; ++e) sv[(((size_t) bb * GDN_TB + i) * VPK + j) * CB + jj + e] = rv[n][e];
                }
                if (tid < GB) sgb[(size_t) bb * GB + tid] = rgb;   // [bb][gate, beta][i][j]
            };
            if (nblk > 0) {
                load(0);
                store(0);
            }
            sycl::group_barrier(it.get_group());
            for (int64_t k = 0; k < nblk; ++k) {
                if (k + 1 < nblk) load(k + 1);
                const int bb = (int) (k & 1);
                const int n = (int) std::min<int64_t>(GDN_TB, T - k * GDN_TB);
                for (int i = 0; i < n; ++i) {
                    const int64_t t = k * GDN_TB + i;
                    float kc[RPG];
    #pragma unroll
                    for (int r = 0; r < RPG; ++r) kc[r] = sk[((size_t) bb * GDN_TB + i) * S + (size_t) (rg * RPG + r)];
                    float g[VPK], kv[VPK], delta[VPK], o[VPK];
    #pragma unroll
                    for (int j = 0; j < VPK; ++j) {
                        g[j] = sycl::exp(sgb[(size_t) bb * GB + (size_t) (i * VPK + j)]);
                        kv[j] = 0.0f;
                        o[j] = 0.0f;
                    }
    #pragma unroll
                    for (int r = 0; r < RPG; ++r)
    #pragma unroll
                        for (int j = 0; j < VPK; ++j) kv[j] = sycl::fma(s[j][r], kc[r], kv[j]);
    #pragma unroll
                    for (int j = 0; j < VPK; ++j) rkv[(j * RG + rg) * CB + c] = kv[j];
                    sycl::group_barrier(it.get_group());
    #pragma unroll
                    for (int j = 0; j < VPK; ++j) {
                        const float kv_col = rkv[(j * RG + 0) * CB + c] + rkv[(j * RG + 1) * CB + c] +
                                             rkv[(j * RG + 2) * CB + c] + rkv[(j * RG + 3) * CB + c];
                        delta[j] = (sv[(((size_t) bb * GDN_TB + i) * VPK + j) * CB + c] - g[j] * kv_col) *
                                   sgb[(size_t) bb * GB + (size_t) (GDN_TB * VPK + i * VPK + j)];
                    }
    #pragma unroll
                    for (int r = 0; r < RPG; ++r) {
                        const float qr = sq[((size_t) bb * GDN_TB + i) * S + (size_t) (rg * RPG + r)];
    #pragma unroll
                        for (int j = 0; j < VPK; ++j) {
                            s[j][r] = sycl::fma(g[j], s[j][r], kc[r] * delta[j]);
                            o[j] = sycl::fma(s[j][r], qr, o[j]);
                        }
                    }
    #pragma unroll
                    for (int j = 0; j < VPK; ++j) ro[(j * RG + rg) * CB + c] = o[j];
                    sycl::group_barrier(it.get_group());
                    if (rg < VPK)   // row group j writes head j's output
                        y[t * HV * S + (int64_t) vhead(rg) * S + col] =
                            (ro[(rg * RG + 0) * CB + c] + ro[(rg * RG + 1) * CB + c] + ro[(rg * RG + 2) * CB + c] +
                             ro[(rg * RG + 3) * CB + c]) * sycl::rsqrt((float) S);
                }
                // buffer (k + 1) & 1 was read by block k - 1, whose last token's second barrier every work-item passed
                if (k + 1 < nblk) store((int) ((k + 1) & 1));
                sycl::group_barrier(it.get_group());
            }
    #pragma unroll
            for (int j = 0; j < VPK; ++j) {
                float* base = state + ((size_t) (rg * RPG) * HV + (size_t) vhead(j)) * S + col;
    #pragma unroll
                for (int r = 0; r < RPG; ++r) base[r * rs] = s[j][r];
            }
        }
    };
    static_assert(HV % HK == 0 && VPK <= RG && GdnRecKh::GB <= GdnRecKh::NT, "the key-head form's layout");

    // Whether GdnRecLane<16> runs on this device: a GRF holds 16 floats only where the EU is 16 wide (Xe2; the 8-wide
    // EUs of Xe-LP and Xe-HPG would spill the 128 state rows), and the device must build the large register file.
    // STRATA_GDN_REC_LANE=0: the D-2 kernel (A/B).
    static bool gdn_lane_ok(sycl::queue& q) {
        static core::PerDevice<bool> per_device;
        return per_device.get(q.get_device(), [&] {
            const char* v = strata::env_get("GDN_REC_LANE");
            if (v != nullptr && v[0] == '0') return false;
            const sycl::device d = q.get_device();
            if (!d.has(sycl::aspect::ext_intel_gpu_eu_simd_width) ||
                d.get_info<sycl::ext::intel::info::device::gpu_eu_simd_width>() < 16)
                return false;
            try {
                (void) sycl::get_kernel_bundle<sycl::bundle_state::executable>(
                    q.get_context(), {d}, {sycl::get_kernel_id<GdnRecLane<16>>()});
                return true;
            } catch (const sycl::exception& e) {
                std::fprintf(stderr, "xestrata: the GPU does not build the DeltaNet recurrence with the large register file "
                             "(%s): the prompt path keeps the work-group kernel\n", e.what());
                return false;
            }
        });
    }

    // `with_out` false (KVA's state-only layer): the same recurrence kernels without the output normalization, so z,
    // gamma and y16 are not read
    static void recurrence(float* state, const float* h, const float* gate, const float* beta, const float* z,
                           const float* gamma, float eps, float* y, uint16_t* y16, int64_t T, bool silu, void* stream,
                           bool with_out = true, int64_t z_ld_elems = (int64_t) HV * S,
                           const uint16_t* z_bf16 = nullptr) {
        auto& q = Q(stream);
        if (T <= 0) return;
        // D-2: the value columns split over 4 work-groups per head, then the output norm in its own kernel.  The next
        // token's inputs (its q and k rows, v, gate, beta) are loaded into registers while this one computes
        // (upstream ac6aad4, 04f4a53): the same bits.
        // STRATA_GDN_PIPELINE=0: each token's inputs loaded when it starts (rec_step), to compare.
        static const bool pipe_on = [] {
            const char* v = strata::env_get("GDN_PIPELINE");
            return v == nullptr || std::strtol(v, nullptr, 10) != 0;
        }();
        const bool pipe = pipe_on;   // the kernel takes a copy
        static_assert(CB * RG == S, "one q and one k value a work-item");
        // STRATA_GDN_KEYHEAD=0: the D-2 kernel where GdnRecLane does not run (A/B)
        static const bool kh_on = [] {
            const char* v = strata::env_get("GDN_KEYHEAD");
            return v == nullptr || std::strtol(v, nullptr, 10) != 0;
        }();
        const bool grouped = kernels::gdn_grouped_heads();
        auto launch_kh = [&](float* st, float* yy, const int64_t n) {
            q.submit([&](sycl::handler& hd) {
            using L = sycl::local_accessor<float, 1>;
            hd.parallel_for(sycl::nd_range<1>((size_t) HK * NCB * GdnRecKh::NT, GdnRecKh::NT),
                            GdnRecKh{st, h, gate, beta, yy, n, grouped, L(sycl::range<1>((size_t) 2 * GDN_TB * S), hd),
                                     L(sycl::range<1>((size_t) 2 * GDN_TB * S), hd),
                                     L(sycl::range<1>((size_t) 2 * GDN_TB * VPK * CB), hd),
                                     L(sycl::range<1>((size_t) 2 * GdnRecKh::GB), hd),
                                     L(sycl::range<1>((size_t) VPK * RG * CB), hd),
                                     L(sycl::range<1>((size_t) VPK * RG * CB), hd)});
        });
        };
        auto launch_d2 = [&](float* st, float* yy, const int64_t n) {
            q.submit([&](sycl::handler& hd) {
            sycl::local_accessor<float, 1> sk(sycl::range<1>(S), hd), sq(sycl::range<1>(S), hd),
                red(sycl::range<1>((size_t) RG * CB), hd);
            hd.parallel_for(sycl::nd_range<1>((size_t) HV * NCB * CB * RG, (size_t) CB * RG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
                const int head = (int) it.get_group(0) / NCB, cb = (int) it.get_group(0) % NCB;
                const int tid = (int) it.get_local_id(0), c = tid % CB, rg = tid / CB, col = cb * CB + c;
                const int qh = grouped ? head / VPK : head % HK;
                float s[RPG];
                float* base = st + ((size_t) (rg * RPG) * HV + head) * S + col;
                const size_t rs = (size_t) HV * S;
                for (int r = 0; r < RPG; ++r) s[r] = base[r * rs];
                if (!pipe) {
                    for (int64_t t = 0; t < n; ++t) {
                        const float oc = rec_step<CB>(it, s, h + t * C, gate, beta, t, head, qh, rg, c, col, tid, &sk[0],
                                                      &sq[0], &red[0]);
                        if (rg == 0) yy[t * HV * S + (int64_t) head * S + col] = oc;
                    }
                    for (int r = 0; r < RPG; ++r) base[r * rs] = s[r];
                    return;
                }
                float nq = 0.0f, nk = 0.0f, nv = 0.0f, ng = 0.0f, nb = 0.0f;
                auto fetch = [&](int64_t t) {
                    const float* ht = h + t * C;
                    nq = ht[qh * S + tid];
                    nk = ht[HK * S + qh * S + tid];
                    nv = ht[2 * HK * S + head * S + col];
                    ng = gate[t * HV + head];
                    nb = beta[t * HV + head];
                };
                if (n > 0) fetch(0);
                for (int64_t t = 0; t < n; ++t) {
                    const float cq = nq, ck = nk, cv = nv, cg = ng, cbt = nb;
                    sycl::group_barrier(it.get_group());
                    sq[tid] = cq;
                    sk[tid] = ck;
                    sycl::group_barrier(it.get_group());
                    if (t + 1 < n) fetch(t + 1);
                    const float g = sycl::exp(cg);
                    float kv = 0.0f;
                    for (int r = 0; r < RPG; ++r) kv = sycl::fma(s[r], sk[rg * RPG + r], kv);
                    red[rg * CB + c] = kv;
                    sycl::group_barrier(it.get_group());
                    const float kv_col = red[c] + red[CB + c] + red[2 * CB + c] + red[3 * CB + c];
                    const float delta = (cv - g * kv_col) * cbt;
                    float o = 0.0f;
                    for (int r = 0; r < RPG; ++r) {
                        s[r] = sycl::fma(g, s[r], sk[rg * RPG + r] * delta);
                        o = sycl::fma(s[r], sq[rg * RPG + r], o);
                    }
                    sycl::group_barrier(it.get_group());
                    red[rg * CB + c] = o;
                    sycl::group_barrier(it.get_group());
                    if (rg == 0)
                        yy[t * HV * S + (int64_t) head * S + col] =
                            (red[c] + red[CB + c] + red[2 * CB + c] + red[3 * CB + c]) * sycl::rsqrt((float) S);
                }
                for (int r = 0; r < RPG; ++r) base[r * rs] = s[r];
            });
        });
        };
        // D-2 or the key-head form, whichever ran a chunk faster on this device: timed once, on copies of the state, at
        // the first call of at least 64 tokens.  RTX 4070: 2175 -> 459 us for 512 tokens (+2.4% prompt speed); the B70
        // without GdnRecLane: 56 -> 92 ms a prompt (the key-head form keeps 3 x 32 state rows a work-item in registers).
        // Timed on the chunk's first 1024 tokens at most: the ratio does not move with the length (RTX 4070: 5.2x at
        // 1016 tokens, 5.3x at 16384), and the output copy of a 16384-token chunk (256 MiB) did not fit beside a full
        // expert cache, which left the 5x slower D-2 on unmeasured (32K serve prompt 1,943 -> 1,687 tok/s).
        struct GdnPick {
            std::atomic<int> pick{-1};   // 1: the key-head form
            std::atomic<bool> said{false};
        };
        static core::PerDevice<std::shared_ptr<GdnPick>> picks;
        GdnPick& gp = *picks.get(q.get_device(), [] { return std::make_shared<GdnPick>(); });
        if (!gdn_lane_ok(q)) {
            if (gp.pick.load(std::memory_order_relaxed) < 0 && kh_on && T >= 64) {
                const int64_t tn = std::min<int64_t>(T, 1024);
                const size_t ns = (size_t) S * HV * S, ny = (size_t) tn * HV * S;
                float* st = sycl::malloc_device<float>(ns, q);
                float* yy = sycl::malloc_device<float>(ny, q);
                if (st != nullptr && yy != nullptr) {
                    auto time = [&](auto&& launch) {   // the second run: the first may compile the kernel
                        double us = 0;
                        for (int r = 0; r < 2; ++r) {
                            q.copy(state, st, ns).wait();
                            const auto t0 = std::chrono::steady_clock::now();
                            launch(st, yy, tn);
                            q.wait();
                            us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                        }
                        return us;
                    };
                    const double d2 = time(launch_d2), kh = time(launch_kh);
                    const int chosen = kh < d2 ? 1 : 0;
                    gp.pick.store(chosen, std::memory_order_relaxed);
                    std::fprintf(stderr, "xestrata: the DeltaNet recurrence, %lld tokens: D-2 %.0f us, the key-head form %.0f "
                                 "us: %s\n", (long long) tn, d2, kh, chosen ? "the key-head form" : "D-2");
                } else {
                    if (!gp.said.exchange(true, std::memory_order_relaxed))
                        std::fprintf(stderr, "xestrata: the DeltaNet recurrence: no VRAM to time the two forms on %lld "
                                             "tokens, D-2 until it can be timed\n", (long long) tn);
                }
                if (st != nullptr) sycl::free(st, q);
                if (yy != nullptr) sycl::free(yy, q);
            }
        }
        // the token-by-token form this device takes, on `st` and `yy` over n tokens
        auto seq = [&](float* st, float* yy, const int64_t n) {
            if (gdn_lane_ok(q))
                q.parallel_for(sycl::nd_range<1>((size_t) HV * S, 16), GdnRecLane<16>{st, h, gate, beta, yy, n, grouped});
            else if (kh_on && gp.pick.load(std::memory_order_relaxed) == 1) launch_kh(st, yy, n);
            else launch_d2(st, yy, n);
        };
        auto launch_norm = [&](const float* yy, uint16_t* yo, const int64_t n) {
            q.submit([&](sycl::handler& hd) {
                sycl::local_accessor<float, 1> wsum(sycl::range<1>(4), hd);
                hd.parallel_for(sycl::nd_range<2>({(size_t) n, (size_t) HV * S}, {1, S}), [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(WARP)]] {
                    const sycl::sub_group sg = it.get_sub_group();
                    const int64_t t = (int64_t) it.get_group(0);
                    const int head = (int) it.get_group(1), col = (int) it.get_local_id(1);
                    const size_t at = (size_t) t * HV * S + (size_t) head * S + col;
                    const float oc = yy[at];
                    const float sp = warp_sum(sg, oc * oc);
                    if ((col & 31) == 0) wsum[col >> 5] = sp;
                    sycl::group_barrier(it.get_group());
                    const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
                    // FP16 only: the out projection reads y16, nothing reads the normalized value in FP32 (upstream
                    // a7ce31b)
                    const size_t zidx = (size_t) t * z_ld_elems + (size_t) head * S + col;
                    const float zv = z_bf16 != nullptr ? sycl::bit_cast<float>((uint32_t) z_bf16[zidx] << 16) : z[zidx];
                    yo[at] = hf(oc * sycl::rsqrt(ss / (float) S + eps) * gamma[col] * zgate(zv, silu));
                });
            });
        };
        const GdnChunkNorm nm{z, gamma, eps, silu, y16, z_ld_elems, z_bf16};
        if (chunked(q, T, with_out, seq, launch_norm, state, h, gate, beta, z, gamma, eps, silu, z_ld_elems, z_bf16)) {
            if (gdn_chunk_run(q, chunk_pick(q).form, HK, HV, state, h, gate, beta, y, with_out ? &nm : nullptr, T))
                return;   // the scan normalized the outputs itself
        } else {
            seq(state, y, T);
        }
        if (!with_out) return;
        launch_norm(y, y16, T);
    }

    // The chunked scan (gdn_chunk.cpp) or the token-by-token kernels, for each device.  XESTRATA_GDN_CHUNKED=1: the
    // scan, timed once on copies of the state at the first call of kChunkTimeMin tokens or more (each
    // with its output norm), at 256 tokens and at the call's first 2048 at most.  A scan form at least 3% faster at
    // the longer length takes the calls from where the two lines (time = a + b tokens) cross: a device where the scan
    // is slower at both lengths never takes it.  Nothing is written down: every start times again.  =0: never; =1:
    // every call of 64 tokens or more, in the first form that fits.
    struct ChunkPick {
        bool decided = false;
        int form = -1;   // -1: the token-by-token kernels
        int64_t min_t = INT64_MAX;
    };
    static constexpr int64_t kChunkTimeMin = 512;
    static ChunkPick& chunk_pick(sycl::queue& q) {
        static core::PerDevice<std::unique_ptr<ChunkPick>> per_device;
        return *per_device.get(q.get_device(), [] { return std::make_unique<ChunkPick>(); });
    }
    template <class Seq, class Norm>
    static bool chunked(sycl::queue& q, int64_t T, bool with_out, Seq&& seq, Norm&& launch_norm, const float* state,
                        const float* h, const float* gate, const float* beta, const float* z, const float* gamma,
                        float eps, bool silu, int64_t z_ld_elems, const uint16_t* z_bf16 = nullptr) {
        // Timed on RDNA's WMMA, Intel XMX (CK=32 packed B), and NVIDIA sm_80+ Tensor Cores (CK=32 PTX register-A):
        // the state's products on FP16 hi/lo pairs keep it within the contract's 1e-4 floor (gdn_chunk_parity), so the
        // faster of the two runs: the first call of 512 tokens or more times both and keeps the scan from the length
        // where it wins by 3%.  GPUs without a fast path (or when XESTRATA_GDN_CHUNK_TC=0 disables the XMX / PTX TC
        // paths) keep token by token untimed in mode 2 so they pay no first-build overhead.
        // XESTRATA_GDN_CHUNKED=0: token by token; =1: the scan from 64 tokens, untimed, on any GPU it builds on;
        // XESTRATA_GDN_CHUNK_TC=0 or XESTRATA_PREFILL_FP32_REF=1: bypass XMX/PTX TC paths (FP32_REF forces token-by-token)
        if (prefill_fp32_ref_enabled()) return false;
        static const int mode = [] { const int m = strata::env_auto("GDN_CHUNKED"); return m < 0 ? 2 : m; }();
        if (mode == 0 || T < 64) return false;
        ChunkPick& cp = chunk_pick(q);
        if (!cp.decided && mode == 1) {
            const auto& forms = gdn_chunk_forms(q, HK, HV);
            cp.decided = true;
            if (!forms.empty()) {
                cp.form = forms.front();
                cp.min_t = 64;
            }
        }
        if (!cp.decided && mode == 2 && !gdn_chunk_fast_available(q.get_device())) cp.decided = true;
        if (!cp.decided && T >= kChunkTimeMin) {
            const auto& forms = gdn_chunk_forms(q, HK, HV);
            if (forms.empty()) {
                cp.decided = true;
                return false;
            }
            const core::TuneCache tcache(q);
            const std::string tkey = core::tune_fields({HK, HV, with_out ? 1 : 0});
            int64_t saved[2];
            if (const auto val = tcache.get("prefill.gdn_chunk", tkey);
                val && core::parse_tune_fields(*val, saved)) {
                const bool form_ok =
                    (saved[0] < 0) || (std::find(forms.begin(), forms.end(), (int) saved[0]) != forms.end());
                if (form_ok && saved[1] >= 64) {
                    cp.decided = true;
                    cp.form = (int) saved[0];
                    cp.min_t = saved[1];
                    return cp.form >= 0 && T >= cp.min_t && gdn_chunk_prepare(q, HK, HV, T);
                }
            }
            const int64_t n1 = 256, n2 = std::min<int64_t>(T, 2048);
            const size_t ns = (size_t) S * HV * S, ny = (size_t) n2 * HV * S;
            const size_t st_b = ns * sizeof(float), yy_b = ny * sizeof(float), yo_b = ny * sizeof(uint16_t);
            const int ord = core::Runtime::of_queue(q).ordinal();
            float* st = nullptr;
            float* yy = nullptr;
            uint16_t* yo = nullptr;
            {
                const core::OnDevice on(ord);
                const uint64_t max_b = core::max_alloc_bytes();
                if (st_b <= max_b && yy_b <= max_b && (!with_out || yo_b <= max_b) &&
                    gdn_chunk_prepare(q, HK, HV, n2)) {
                    st = static_cast<float*>(gpu::alloc_device(st_b));
                    yy = st != nullptr ? static_cast<float*>(gpu::alloc_device(yy_b)) : nullptr;
                    yo = (with_out && yy != nullptr) ? static_cast<uint16_t*>(gpu::alloc_device(yo_b)) : nullptr;
                }
            }
            if (st != nullptr && yy != nullptr && (yo != nullptr || !with_out)) {
                // the fastest of three runs after one that may compile the kernels: inside a prompt the engine's other
                // streams (the experts' and PLE's copies) still run, and one run each moved the RX 9060 XT's choice
                // from start to start once the dense products' trials got short (token by token 2,596 or 5,555 us on
                // 2,048 tokens, the scan's form 0 or 1: QSAGDN-G3).  Every stream drained first
                core::Runtime::get().finish();
                auto time = [&](auto&& launch, int64_t n) {
                    double best = 0;
                    for (int r = 0; r < 4; ++r) {
                        q.copy(state, st, ns).wait();
                        const auto t0 = std::chrono::steady_clock::now();
                        launch(n);
                        q.wait();
                        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                        if (r == 1 || (r > 1 && us < best)) best = us;
                    }
                    return best;
                };
                auto tok = [&](int64_t n) {
                    seq(st, yy, n);
                    if (with_out) launch_norm(yy, yo, n);
                };
                const GdnChunkNorm nt{z, gamma, eps, silu, yo, z_ld_elems, z_bf16};
                const double s1 = time(tok, n1), s2 = time(tok, n2);
                double c1 = 0, c2 = 0;
                int best = -1;
                for (const int f : forms) {
                    auto chunk = [&](int64_t n) {
                        const bool normed = gdn_chunk_run(q, f, HK, HV, st, h, gate, beta, yy,
                                                          with_out ? &nt : nullptr, n);
                        if (with_out && !normed) launch_norm(yy, yo, n);
                    };
                    const double b2 = time(chunk, n2);
                    if (best < 0 || b2 < c2) {
                        best = f;
                        c2 = b2;
                        c1 = time(chunk, n1);
                    }
                }
                cp.decided = true;
                if (c2 < 0.97 * s2) {
                    cp.form = best;
                    const double bs = (s2 - s1) / (double) (n2 - n1), bc = (c2 - c1) / (double) (n2 - n1);
                    const double cross = c1 <= s1 ? 0.0 : bs > bc ? (double) n1 + (c1 - s1) / (bs - bc) : (double) n2;
                    cp.min_t = std::max<int64_t>(64, std::min<int64_t>(n2, (int64_t) std::ceil(cross)));
                }
                if (cp.form >= 0)
                    std::fprintf(stderr, "xestrata: the DeltaNet recurrence, %lld / %lld tokens: token by token %.0f / "
                                 "%.0f us, the chunked scan (form %d) %.0f / %.0f us: the scan from %lld tokens\n",
                                 (long long) n1, (long long) n2, s1, s2, best, c1, c2, (long long) cp.min_t);
                else
                    std::fprintf(stderr, "xestrata: the DeltaNet recurrence, %lld tokens: token by token %.0f us, the "
                                 "chunked scan %.0f us: token by token\n", (long long) n2, s2, c2);
                tcache.put("prefill.gdn_chunk", tkey, core::tune_fields({cp.form, cp.form >= 0 ? cp.min_t : n2}));
                tcache.flush();
            } else {
                static bool said = false;   // token by token meanwhile; the next call tries again
                if (!said)
                    std::fprintf(stderr, "xestrata: the DeltaNet recurrence: no VRAM to time the chunked scan on %lld "
                                         "tokens, token by token until it can be timed\n", (long long) n2);
                said = true;
            }
            {
                const core::OnDevice on(ord);
                if (st != nullptr) gpu::free(st);
                if (yy != nullptr) gpu::free(yy);
                if (yo != nullptr) gpu::free(yo);
            }
        }
        return cp.decided && cp.form >= 0 && T >= cp.min_t && gdn_chunk_prepare(q, HK, HV, T);
    }
};

namespace {
template <class F> void gdn_dispatch(int64_t h_k, int64_t h_v, const char* what, F&& f) {
    if (h_k == 16 && h_v == 48) f(Gdn<16, 48>{});
    else if (h_k == 16 && h_v == 32) f(Gdn<16, 32>{});
    else if (h_k == 16 && h_v == 16) f(Gdn<16, 16>{});
    else throw core::DeviceError(std::string(what) + ": no kernels for " + std::to_string(h_k) + " key and " +
                                 std::to_string(h_v) + " value heads");
}
}  // namespace

void gdn_gates(const float* ab, const float* dt, const float* ssm_a, float* gate, float* beta, int64_t T, void* stream,
               int64_t h_k, int64_t h_v) {
    gdn_dispatch(h_k, h_v, "gdn_gates", [&](auto g) { decltype(g)::gates({ab, 2 * h_v, dt, ssm_a, gate, beta}, T, stream); });
}

void gdn_conv(float* history, const float* qkv, const float* conv_w, float* h, int64_t T, float eps, void* stream,
              int64_t h_k, int64_t h_v) {
    gdn_dispatch(h_k, h_v, "gdn_conv", [&](auto g) { decltype(g)::conv(history, qkv, conv_w, h, T, eps, stream); });
}

void gdn_pack_ab(ActView x, const float* alpha, const float* beta, ActView x16, ActView w16, void* stream) {
    if (!x.valid() || !x16.valid() || !w16.valid() || x.cols != x16.cols || x.cols != w16.cols ||
        x.rows != x16.rows || w16.rows % 2 != 0 || !alpha || !beta)
        throw core::DeviceError("gdn_pack_ab: incompatible views");
    x.require_rot(RotState::None);
    const float* in = x.as_f32();
    auto* out = x16.as_f16();
    auto* w = w16.as_f16();
    const int64_t k = x.cols, rows = x.rows, hv = w16.rows / 2;
    const int64_t ldx = x.ld_elems, ld_out = x16.ld_elems, ldw = w16.ld_elems;
    const auto e = Q(stream).parallel_for(sycl::range<1>((size_t) ((rows + 2 * hv) * k)), [=](sycl::id<1> id) {
        const int64_t r = (int64_t) id[0] / k, c = (int64_t) id[0] % k;
        if (r < rows) out[r * ld_out + c] = hf_sat(in[r * ldx + c]);
        else if (r < rows + hv) w[(r - rows) * ldw + c] = hf_sat(alpha[(r - rows) * k + c]);
        else w[(r - rows) * ldw + c] = hf_sat(beta[(r - rows - hv) * k + c]);
    });
    if (!stream) core::Runtime::get().wait(e, "gdn_pack_ab");
}

void gdn_prepare(float* history, ActView qkv, const float* conv_w, float* h, ActView ab, const float* dt,
                 const float* ssm_a, float* gate, float* beta, float eps, void* stream, int64_t h_k, int64_t h_v) {
    if (!qkv.valid() || !ab.valid() || qkv.rows != ab.rows || qkv.cols != (2 * h_k + h_v) * 128 ||
        ab.cols != 2 * h_v) throw core::DeviceError("gdn_prepare: incompatible views");
    gdn_dispatch(h_k, h_v, "gdn_prepare", [&](auto g) {
        if (qkv.dtype == ActDtype::BF16) {
            decltype(g)::template conv_impl<true>(history, qkv.as_bf16(), conv_w, h, qkv.rows, eps, stream,
                                                  qkv.ld_elems, {ab.as_f32(), ab.ld_elems, dt, ssm_a, gate, beta});
        } else {
            decltype(g)::template conv_impl<false>(history, qkv.as_f32(), conv_w, h, qkv.rows, eps, stream,
                                                   qkv.ld_elems, {ab.as_f32(), ab.ld_elems, dt, ssm_a, gate, beta});
        }
    });
}

void gdn_recurrence(float* state, const float* h, const float* gate, const float* beta, const float* z,
                    const float* gamma, float eps, float* y, uint16_t* y16, int64_t T, void* stream, int64_t h_k,
                    int64_t h_v, bool silu, int64_t z_ld_elems, const uint16_t* z_bf16) {
    if (z_ld_elems == 0) z_ld_elems = h_v * 128;
    gdn_dispatch(h_k, h_v, "gdn_recurrence", [&](auto g) {
        decltype(g)::recurrence(state, h, gate, beta, z, gamma, eps, y, y16, T, silu, stream, true, z_ld_elems, z_bf16);
    });
}

void gdn_recurrence_state_only(float* state, const float* h, const float* gate, const float* beta, float* y, int64_t T,
                               void* stream, int64_t h_k, int64_t h_v) {
    gdn_dispatch(h_k, h_v, "gdn_recurrence_state_only", [&](auto g) {
        decltype(g)::recurrence(state, h, gate, beta, nullptr, nullptr, 0.0f, y, nullptr, T, false, stream, false);
    });
}

// ---------------------------------------------------------------- MoE
void route(const float* logits, int32_t* ids, float* weights, int64_t T, int64_t n_expert, void* stream, int k) {
    if (T <= 0) return;
    // the decode's router, each row as one token there
    strata::kernels::router_top10(logits, (int) T, (int) n_expert, k, ids, weights, stream);
}
void moe_route_lists(const int32_t* idx, const float* wt, int64_t T, int64_t K, int64_t E, int32_t* bounds,
                     int32_t* rows, float* w, int32_t* cursor, void* stream, int32_t* slot) {
    strata::kernels::moe_route_lists(idx, wt, T, K, E, bounds, rows, w, cursor, stream, slot);
}
void moe_route_dispatch_lists(const float* logits, const float* bias, bool sigmoid, bool norm, float scale, int64_t T,
                              int64_t E, int64_t K, int32_t* idx, float* wt, int32_t* bounds, int32_t* rows, float* w,
                              int32_t* cursor, void* stream, int32_t* slot) {
    strata::kernels::moe_route_dispatch_lists(logits, bias, sigmoid, norm, scale, T, E, K, idx, wt, bounds, rows, w,
                                              cursor, stream, slot);
}
void blob_dequant(const uint8_t* blob, uint16_t* gu16, uint16_t* down16, void* stream, int n_embd, int n_ff) {
    blob_dequant_launch<false>(Q(stream), blob, gu16, down16, n_embd, n_ff);
}
void blob_dequant_f16(const uint8_t* blob, uint16_t* gu16, uint16_t* down16, void* stream, int n_embd, int n_ff) {
    blob_dequant_launch<true>(Q(stream), blob, gu16, down16, n_embd, n_ff);
}
void swiglu_interleaved(const float* gu, uint16_t* h16, int64_t n, void* stream, int64_t width) {
    if (n <= 0) return;
    const int64_t w = width > 0 ? width : 640;
    const int64_t w2 = 2 * w;
    kernels::rows16::saturated(Q(stream), n * w, h16, [=](int64_t i) {
        const int64_t r = i / w, k = i % w;
        return kernels::rows16::swiglu(gu[r * w2 + 2 * k], gu[r * w2 + 2 * k + 1]);
    });
}
void swiglu_interleaved_range(const float* gu, uint16_t* h16, const int32_t* bounds, int G, void* stream,
                              int64_t width) {
    if (G <= 0 || bounds == nullptr) return;
    const int64_t w = width > 0 ? width : 640;
    const int64_t w2 = 2 * w;
    auto& q = Q(stream);
    const int64_t cu = std::max<int64_t>(1, (int64_t) q.get_device().get_info<sycl::info::device::max_compute_units>());
    constexpr int64_t kWg = 256;
    const int64_t n_wgs = std::clamp<int64_t>(cu * 4, 64, 1024);
    const int64_t total_threads = n_wgs * kWg;
    q.parallel_for(sycl::nd_range<1>((size_t) total_threads, (size_t) kWg), [=](sycl::nd_item<1> it) {
        const int64_t r0 = bounds[0], r1 = bounds[G];
        const int64_t n = r1 - r0;
        if (n <= 0) return;
        const int64_t total = n * w;
        for (int64_t idx = (int64_t) it.get_global_linear_id(); idx < total; idx += total_threads) {
            const int64_t r = r0 + idx / w, k = idx % w;
            const float v = kernels::rows16::swiglu(gu[r * w2 + 2 * k], gu[r * w2 + 2 * k + 1]);
            h16[r * w + k] =
                kernels::rows16::f16_from_f32(sycl::isnan(v) ? v : sycl::fmin(sycl::fmax(v, -65504.f), 65504.f));
        }
    });
}
void swiglu_pair(const float* g, const float* u, uint16_t* h16, int64_t n, void* stream, int64_t width, int64_t ld) {
    if (n <= 0) return;
    if (ld <= 0 || ld == width) {   // one run of n x width values (a row index per value cost the shared expert 40%)
        kernels::rows16::saturated(Q(stream), n * width, h16, [=](int64_t i) {
            return kernels::rows16::swiglu(g[i], u[i]);
        });
        return;
    }
    // the rows in the first of two dimensions (no division a value), which takes 65,535: more, one dimension
    if (n > 65535) {
        Q(stream).parallel_for(sycl::range<1>((size_t) (n * width)), [=](sycl::id<1> id) {
            const int64_t i = (int64_t) id[0], r = i / width, at = r * ld + (i - r * width);
            const float a = g[at];
            h16[i] = hf_sat(a / (1.0f + sycl::exp(-a)) * u[at]);
        });
        return;
    }
    Q(stream).parallel_for(sycl::range<2>((size_t) n, (size_t) width), [=](sycl::id<2> id) {
        const int64_t r = (int64_t) id[0], c = (int64_t) id[1], at = r * ld + c;
        const float a = g[at];
        h16[r * width + c] = hf_sat(a / (1.0f + sycl::exp(-a)) * u[at]);
    });
}
void swiglu_pair_h(const uint16_t* g16, const uint16_t* u16, uint16_t* h16, int64_t n, void* stream, int64_t width) {
    if (n <= 0) return;
    Q(stream).parallel_for(sycl::range<1>((size_t) (n * width)), [=](sycl::id<1> i) {
        const float a = kernels::f32_from_f16(g16[i]);
        h16[i] = hf_sat(a / (1.0f + sycl::exp(-a)) * kernels::f32_from_f16(u16[i]));
    });
}
void swiglu_pair_f16(const uint16_t* g_bf16, const uint16_t* u_bf16, uint16_t* h16, bool out_bf16, int64_t n,
                      void* stream, int64_t width) {
    if (n <= 0) return;
    if (out_bf16) {
        Q(stream).parallel_for(sycl::range<1>((size_t) (n * width)), [=](sycl::id<1> i) {
            const float a = sycl::bit_cast<float>(static_cast<uint32_t>(g_bf16[i]) << 16);
            const float b = sycl::bit_cast<float>(static_cast<uint32_t>(u_bf16[i]) << 16);
            h16[i] = bf(a / (1.0f + sycl::exp(-a)) * b);
        });
    } else {
        Q(stream).parallel_for(sycl::range<1>((size_t) (n * width)), [=](sycl::id<1> i) {
            const float a = sycl::bit_cast<float>(static_cast<uint32_t>(g_bf16[i]) << 16);
            const float b = sycl::bit_cast<float>(static_cast<uint32_t>(u_bf16[i]) << 16);
            h16[i] = hf_sat(a / (1.0f + sycl::exp(-a)) * b);
        });
    }
}
void swiglu_pair_16(const ActView& g, const ActView& u, const ActView& out, void* stream) {
    if (out.rows <= 0 || out.cols <= 0) return;
    if (!g.valid() || !out.valid()) throw std::logic_error("swiglu_pair_16: invalid ActView");
    if (out.dtype != ActDtype::FP16 && out.dtype != ActDtype::BF16) {
        throw std::logic_error("swiglu_pair_16: output ActView must be FP16 or BF16");
    }
    const bool packed = (u.data == nullptr);
    const int64_t n = out.rows;
    const int64_t w = out.cols;
    const bool out_bf16 = (out.dtype == ActDtype::BF16);
    if (!packed) {
        if (!u.valid() || u.dtype != g.dtype || u.rows != n || u.cols != w || g.rows != n || g.cols != w) {
            throw std::logic_error("swiglu_pair_16: mismatched gate/up ActView");
        }
        if (g.ld_elems == w && u.ld_elems == w && out.ld_elems == w) {
            if (g.dtype == ActDtype::FP16 && !out_bf16) {
                swiglu_pair_h(g.as_f16(), u.as_f16(), out.as_f16(), n, stream, w);
                return;
            }
            if (g.dtype == ActDtype::BF16) {
                swiglu_pair_f16(g.as_bf16(), u.as_bf16(), out_bf16 ? out.as_bf16() : out.as_f16(), out_bf16, n, stream,
                                 w);
                return;
            }
            if (g.dtype == ActDtype::FP32 && !out_bf16) {
                swiglu_pair(g.as_f32(), u.as_f32(), out.as_f16(), n, stream, w, w);
                return;
            }
        }
    } else if (g.rows != n || g.cols < 2 * w) {
        throw std::logic_error("swiglu_pair_16: packed gate_up view too narrow");
    }
    const int64_t ld_g = g.ld_elems;
    const int64_t ld_u = packed ? ld_g : u.ld_elems;
    const int64_t ld_o = out.ld_elems;
    uint16_t* dst = out_bf16 ? out.as_bf16() : out.as_f16();
    auto run = [&](auto load_g, auto load_u) {
        Q(stream).parallel_for(sycl::range<1>((size_t) (n * w)), [=](sycl::id<1> id) {
            const int64_t idx = (int64_t) id[0], r = idx / w, c = idx - r * w;
            const float gv = load_g(r * ld_g + c);
            const float uv = load_u(r * ld_u + (packed ? (c + w) : c));
            const float y = gv / (1.0f + sycl::exp(-gv)) * uv;
            dst[r * ld_o + c] = out_bf16 ? bf(y) : hf_sat(y);
        });
    };
    if (g.dtype == ActDtype::FP16) {
        const uint16_t* gp = g.as_f16();
        const uint16_t* up = packed ? gp : u.as_f16();
        run([=](int64_t i) { return kernels::f32_from_f16(gp[i]); },
            [=](int64_t i) { return kernels::f32_from_f16(up[i]); });
    } else if (g.dtype == ActDtype::BF16) {
        const uint16_t* gp = g.as_bf16();
        const uint16_t* up = packed ? gp : u.as_bf16();
        run([=](int64_t i) { return sycl::bit_cast<float>(static_cast<uint32_t>(gp[i]) << 16); },
            [=](int64_t i) { return sycl::bit_cast<float>(static_cast<uint32_t>(up[i]) << 16); });
    } else if (g.dtype == ActDtype::FP32) {
        const float* gp = g.as_f32();
        const float* up = packed ? gp : u.as_f32();
        run([=](int64_t i) { return gp[i]; }, [=](int64_t i) { return up[i]; });
    } else {
        throw std::logic_error("swiglu_pair_16: unsupported input ActDtype");
    }
}
void add_h(float* x, const uint16_t* y16, int64_t n, void* stream) {
    if (n <= 0) return;
    Q(stream).parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> i) { x[i] += kernels::f32_from_f16(y16[i]); });
}
void add_bf16(float* x, const uint16_t* y_bf16, int64_t n, void* stream) {
    if (n <= 0) return;
    Q(stream).parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> i) {
        x[i] += sycl::bit_cast<float>(static_cast<uint32_t>(y_bf16[i]) << 16);
    });
}
void add_16(const ActView& residual_f32, const ActView& delta, void* stream) {
    if (residual_f32.rows <= 0 || residual_f32.cols <= 0) return;
    if (!residual_f32.valid() || !delta.valid()) throw std::logic_error("add_16: invalid ActView");
    residual_f32.require(ActDtype::FP32);
    if (residual_f32.rows != delta.rows || residual_f32.cols != delta.cols) {
        throw std::logic_error("add_16: shape mismatch");
    }
    const int64_t n = residual_f32.rows * residual_f32.cols;
    float* dst = residual_f32.as_f32();
    if (residual_f32.ld_elems == residual_f32.cols && delta.ld_elems == delta.cols) {
        if (delta.dtype == ActDtype::FP16) {
            add_h(dst, delta.as_f16(), n, stream);
            return;
        }
        if (delta.dtype == ActDtype::BF16) {
            add_bf16(dst, delta.as_bf16(), n, stream);
            return;
        }
        if (delta.dtype == ActDtype::FP32) {
            const float* src = delta.as_f32();
            Q(stream).parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> i) { dst[i] += src[i]; });
            return;
        }
        throw std::logic_error("add_16: unsupported delta ActDtype");
    }
    const int64_t cols = residual_f32.cols;
    const int64_t ldx = residual_f32.ld_elems;
    const int64_t ldy = delta.ld_elems;
    if (delta.dtype == ActDtype::FP16) {
        const uint16_t* src = delta.as_f16();
        Q(stream).parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) {
            const int64_t i = (int64_t) id[0], r = i / cols, c = i - r * cols;
            dst[r * ldx + c] += kernels::f32_from_f16(src[r * ldy + c]);
        });
    } else if (delta.dtype == ActDtype::BF16) {
        const uint16_t* src = delta.as_bf16();
        Q(stream).parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) {
            const int64_t i = (int64_t) id[0], r = i / cols, c = i - r * cols;
            dst[r * ldx + c] += sycl::bit_cast<float>(static_cast<uint32_t>(src[r * ldy + c]) << 16);
        });
    } else if (delta.dtype == ActDtype::FP32) {
        const float* src = delta.as_f32();
        Q(stream).parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) {
            const int64_t i = (int64_t) id[0], r = i / cols, c = i - r * cols;
            dst[r * ldx + c] += src[r * ldy + c];
        });
    } else {
        throw std::logic_error("add_16: unsupported delta ActDtype");
    }
}
void gather_rows16(const uint16_t* x16, const int32_t* src, uint16_t* dst16, int64_t n, int64_t width, void* stream) {
    if (n <= 0) return;
    const int64_t per = width / 8;   // 16-byte units, 8 values each
    const auto* x = reinterpret_cast<const sycl::uint4*>(x16);
    auto* dst = reinterpret_cast<sycl::uint4*>(dst16);
    static const bool row_wg = strata::env_auto("EXPERT_STREAM_OVERLAP") != 0;
    if (row_wg && per >= 64) {
        // One work-group per row. Keep rows in grid.x: n = T * K can exceed grid.y on CUDA/HIP.
        constexpr int kWg = 128;
        Q(stream).parallel_for(sycl::nd_range<1>((size_t) n * kWg, kWg),
                               [=](sycl::nd_item<1> it) {
                                   const int64_t r = (int64_t) it.get_group(0);
                                   const int64_t s = (int64_t) src[r];
                                   const sycl::uint4* sp = x + s * per;
                                   sycl::uint4* dp = dst + r * per;
                                   for (int64_t j = (int64_t) it.get_local_id(0); j < per; j += kWg) dp[j] = sp[j];
                               });
        return;
    }
    Q(stream).parallel_for(sycl::range<1>((size_t) (n * per)), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0], r = i / per, j = i % per;
        dst[r * per + j] = x[(int64_t) src[r] * per + j];
    });
}
void gather_rows(const float* x, const int32_t* src, float* dst, int64_t n, int64_t width, void* stream) {
    if (n <= 0) return;
    static const bool row_wg = strata::env_auto("EXPERT_STREAM_OVERLAP") != 0;
    const auto a16 = [](const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u; };
    if (row_wg && (width & 3) == 0 && width >= 64 && a16(x) && a16(dst)) {
        constexpr int kWg = 128;
        const int64_t per = width >> 2;
        const auto* x4 = reinterpret_cast<const sycl::float4*>(x);
        auto* d4 = reinterpret_cast<sycl::float4*>(dst);
        Q(stream).parallel_for(sycl::nd_range<1>((size_t) n * kWg, kWg),
                               [=](sycl::nd_item<1> it) {
                                   const int64_t r = (int64_t) it.get_group(0);
                                   const int64_t s = (int64_t) src[r];
                                   const sycl::float4* sp = x4 + s * per;
                                   sycl::float4* dp = d4 + r * per;
                                   for (int64_t j = (int64_t) it.get_local_id(0); j < per; j += kWg) dp[j] = sp[j];
                               });
        return;
    }
    Q(stream).parallel_for(sycl::range<1>((size_t) (n * width)), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0], r = i / width, j = i % width;
        dst[i] = x[(int64_t) src[r] * width + j];
    });
}
void scatter_rows(const float* src, const int32_t* dst_row, float* dst, int64_t n, int64_t width, void* stream) {
    if (n <= 0) return;
    Q(stream).parallel_for(sycl::range<1>((size_t) (n * width)), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0], r = i / width, j = i % width;
        dst[(int64_t) dst_row[r] * width + j] = src[i];
    });
}
void moe_combine(const float* Dm, const int32_t* slot, const float* w, const float* shared, const float* sg, float* bo,
                 int64_t T, void* stream, int k, int n_embd) {
    if (T <= 0) return;
    const int ne = n_embd > 0 ? n_embd : N;
    kernels::native_moe_combine_multi(Dm, w, shared, bo, ne, k, (int) T, stream, sg, slot);
}
namespace {
template <int Nt, bool BF16_DM, bool BF16_SHARED, bool GRF, bool R_F16 = false>
struct MoeCombineGrWriteNormRsInjKernel {
    static constexpr int kWg = 128;
    static constexpr int kV4PerThr = (Nt / 4) / kWg;
    static constexpr int kN4 = Nt / 4;
    static constexpr int Dt = Nt * HC;
    static constexpr int kWarps = kWg / WARP;
    static_assert(Nt % (kWg * 4) == 0);
    const void* Dm;
    const int32_t* slot;
    const float* w_exp;
    const void* shared;
    const float* sg_ptr;
    int k;
    float* R;
    const float* inj_prev;
    int64_t inj_ld;
    const float* w_norm_next;
    const uint16_t* w_inj_next;
    float eps;
    float* rs_out;
    uint16_t* xn16;
    float* inj_next;
    sycl::local_accessor<float, 1> sh;
    sycl::local_accessor<int64_t, 1> sh_row;
    sycl::local_accessor<float, 1> sh_w;
    sycl::local_accessor<float, 1> sh_sg;

    void body(sycl::nd_item<1> it) const {
        const int64_t t = (int64_t) it.get_group(0);
        const int tid = (int) it.get_local_id(0);
        const bool do_inj = (w_inj_next != nullptr && inj_next != nullptr);
        if (tid < k) {
            const float we = w_exp[(size_t) t * (size_t) k + (size_t) tid];
            sh_w[tid] = we;
            sh_row[tid] = (we != 0.0f) ? (slot ? (int64_t) slot[(size_t) t * (size_t) k + (size_t) tid] : (t * k + tid)) : -1;
        }
        if (tid == 0) {
            sh_sg[0] = (sg_ptr != nullptr) ? sigm(sg_ptr[t]) : 1.0f;
        }
        float sc[HC];
#pragma unroll
        for (int c = 0; c < HC; ++c) sc[c] = 2.0f * sigm(inj_prev[(size_t) t * (size_t) inj_ld + (size_t) c] / (float) HC);
        sycl::group_barrier(it.get_group());

        // 1. Fused moe_combine directly into register bo4: iterate experts outer, chunks inner for 4 KiB Dm row bursts.
        const float sg_scale = sh_sg[0];
        auto load_dm4 = [&](int64_t row, int c4) -> sycl::float4 {
            if constexpr (BF16_DM) {
                const auto* p4 = reinterpret_cast<const sycl::ushort4*>(Dm);
                const sycl::ushort4 u = *(p4 + (size_t) row * kN4 + (size_t) c4);
                return sycl::float4(sycl::bit_cast<float>((uint32_t) u.x() << 16),
                                    sycl::bit_cast<float>((uint32_t) u.y() << 16),
                                    sycl::bit_cast<float>((uint32_t) u.z() << 16),
                                    sycl::bit_cast<float>((uint32_t) u.w() << 16));
            } else {
                const auto* p4 = reinterpret_cast<const sycl::float4*>(Dm);
                return *(p4 + (size_t) row * kN4 + (size_t) c4);
            }
        };
        auto load_shared4 = [&](int64_t row, int c4) -> sycl::float4 {
            if constexpr (BF16_SHARED) {
                const auto* p4 = reinterpret_cast<const sycl::ushort4*>(shared);
                const sycl::ushort4 u = *(p4 + (size_t) row * kN4 + (size_t) c4);
                return sycl::float4(sycl::bit_cast<float>((uint32_t) u.x() << 16),
                                    sycl::bit_cast<float>((uint32_t) u.y() << 16),
                                    sycl::bit_cast<float>((uint32_t) u.z() << 16),
                                    sycl::bit_cast<float>((uint32_t) u.w() << 16));
            } else {
                const auto* p4 = reinterpret_cast<const sycl::float4*>(shared);
                return *(p4 + (size_t) row * kN4 + (size_t) c4);
            }
        };
        sycl::float4 bo4[kV4PerThr];
#pragma unroll
        for (int j = 0; j < kV4PerThr; ++j) bo4[j] = sycl::float4(0.0f);
        {
            const float w0 = sh_w[0];
            const int64_t r0 = sh_row[0];
            if (w0 != 0.0f && r0 >= 0) {
#pragma unroll
                for (int j = 0; j < kV4PerThr; ++j) {
                    // Match native_moe's separately rounded multiply and add. The HC update uses explicit fma below.
#pragma clang fp contract(off)
                    const sycl::float4 v0 = load_dm4(r0, tid + j * kWg);
                    bo4[j] = sycl::float4(v0.x() * w0, v0.y() * w0, v0.z() * w0, v0.w() * w0);
                }
            }
        }
        for (int e = 1; e < k; ++e) {
            const float we = sh_w[e];
            const int64_t re = sh_row[e];
            if (we != 0.0f && re >= 0) {
#pragma unroll
                for (int j = 0; j < kV4PerThr; ++j) {
#pragma clang fp contract(off)
                    const sycl::float4 ve = load_dm4(re, tid + j * kWg);
                    bo4[j] = sycl::float4(bo4[j].x() + ve.x() * we, bo4[j].y() + ve.y() * we,
                                          bo4[j].z() + ve.z() * we, bo4[j].w() + ve.w() * we);
                }
            }
        }
        if (shared != nullptr) {
#pragma unroll
            for (int j = 0; j < kV4PerThr; ++j) {
#pragma clang fp contract(off)
                sycl::float4 sv = load_shared4(t, tid + j * kWg);
                if (sg_ptr != nullptr) {
                    sv = sycl::float4(sv.x() * sg_scale, sv.y() * sg_scale, sv.z() * sg_scale, sv.w() * sg_scale);
                }
                bo4[j] = sycl::float4(bo4[j].x() + sv.x(), bo4[j].y() + sv.y(), bo4[j].z() + sv.z(),
                                      bo4[j].w() + sv.w());
            }
        }

        // 2. Fused gr_write + next-half gr_norm_rs + next-half hc_inject directly from bo4 in registers
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = tid & (WARP - 1), warp = tid >> 5;
        float inj_acc[HC] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int c = 0; c < HC; ++c) {
            const int64_t row = t * HC + c;
            float* r = R + (size_t) row * Nt;
            uint16_t* r16 = reinterpret_cast<uint16_t*>(R) + (size_t) row * Nt;
            const float scc = sc[c];
            sycl::float4 vx[kV4PerThr];
            float ss = 0.0f;
#pragma unroll
            for (int j = 0; j < kV4PerThr; ++j) {
                const int d = (tid + j * kWg) * 4;
                sycl::float4 r4;
                if constexpr (R_F16) {
                    const sycl::ushort4 h4 = *reinterpret_cast<const sycl::ushort4*>(r16 + d);
                    r4 = sycl::float4(kernels::f32_from_f16(h4.x()), kernels::f32_from_f16(h4.y()),
                                      kernels::f32_from_f16(h4.z()), kernels::f32_from_f16(h4.w()));
                } else {
                    r4 = *reinterpret_cast<const sycl::float4*>(r + d);
                }
                const sycl::float4 x4(sycl::fma(bo4[j].x(), scc, r4.x()), sycl::fma(bo4[j].y(), scc, r4.y()),
                                      sycl::fma(bo4[j].z(), scc, r4.z()), sycl::fma(bo4[j].w(), scc, r4.w()));
                if constexpr (R_F16) {
                    *reinterpret_cast<sycl::ushort4*>(r16 + d) =
                        sycl::ushort4(hf_sat(x4.x()), hf_sat(x4.y()), hf_sat(x4.z()), hf_sat(x4.w()));
                } else {
                    *reinterpret_cast<sycl::float4*>(r + d) = x4;
                }
                vx[j] = x4;
                ss = sycl::fma(x4.x(), x4.x(), ss);
                ss = sycl::fma(x4.y(), x4.y(), ss);
                ss = sycl::fma(x4.z(), x4.z(), ss);
                ss = sycl::fma(x4.w(), x4.w(), ss);
            }
            const float ws = warp_sum(sg, ss);
            if (lane == 0) sh[c * kWarps + warp] = ws;
            sycl::group_barrier(it.get_group());
            float tot_ss = 0.0f;
#pragma unroll
            for (int w_i = 0; w_i < kWarps; ++w_i) tot_ss += sh[c * kWarps + w_i];
            const float rs = sycl::rsqrt(tot_ss / (float) Nt + eps);
            if (tid == 0 && rs_out != nullptr) rs_out[row] = rs;
            const float* wc = w_norm_next + (size_t) c * Nt;
            uint16_t* xd = xn16 + (size_t) row * Nt;
#pragma unroll
            for (int j = 0; j < kV4PerThr; ++j) {
                const int d = (tid + j * kWg) * 4;
                const sycl::float4 w4 = *reinterpret_cast<const sycl::float4*>(wc + d);
                const sycl::float4 v4 = vx[j] * (rs * w4);
                const sycl::ushort4 hi4(bf(v4.x()), bf(v4.y()), bf(v4.z()), bf(v4.w()));
                *reinterpret_cast<sycl::ushort4*>(xd + d) = hi4;
                if (do_inj) {
                    const float x0 = sycl::bit_cast<float>((uint32_t) hi4.x() << 16);
                    const float x1 = sycl::bit_cast<float>((uint32_t) hi4.y() << 16);
                    const float x2 = sycl::bit_cast<float>((uint32_t) hi4.z() << 16);
                    const float x3 = sycl::bit_cast<float>((uint32_t) hi4.w() << 16);
#pragma unroll
                    for (int co = 0; co < HC; ++co) {
                        const sycl::ushort4 wi4 = *reinterpret_cast<const sycl::ushort4*>(
                            w_inj_next + (size_t) co * Dt + (size_t) c * Nt + (size_t) d);
                        float acc = inj_acc[co];
                        acc = sycl::fma(x0, sycl::bit_cast<float>((uint32_t) wi4.x() << 16), acc);
                        acc = sycl::fma(x1, sycl::bit_cast<float>((uint32_t) wi4.y() << 16), acc);
                        acc = sycl::fma(x2, sycl::bit_cast<float>((uint32_t) wi4.z() << 16), acc);
                        acc = sycl::fma(x3, sycl::bit_cast<float>((uint32_t) wi4.w() << 16), acc);
                        inj_acc[co] = acc;
                    }
                }
            }
        }
        if (do_inj) {
            sycl::group_barrier(it.get_group());
#pragma unroll
            for (int co = 0; co < HC; ++co) {
                const float wv = warp_sum(sg, inj_acc[co]);
                if (lane == 0) sh[co * kWarps + warp] = wv;
            }
            sycl::group_barrier(it.get_group());
            if (tid < HC) {
                float tot = 0.0f;
#pragma unroll
                for (int w_i = 0; w_i < kWarps; ++w_i) tot += sh[tid * kWarps + w_i];
                inj_next[(size_t) t * HC + (size_t) tid] = tot;
            }
        }
    }

    [[sycl::reqd_work_group_size(kWg), sycl::reqd_sub_group_size(WARP)]]
    void operator()(sycl::nd_item<1> it) const requires(!GRF) { body(it); }
    void operator()(sycl::nd_item<1> it) const requires(GRF) { body(it); }
    auto get(sycl::ext::oneapi::experimental::properties_tag) const requires(GRF) {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>,
            sycl::ext::oneapi::experimental::sub_group_size<WARP>};
    }
};

template <int Nt, bool BF16_DM = false, bool BF16_SHARED = false, bool R_F16 = false>
void moe_combine_gr_write_norm_rs_inj_impl(const void* Dm, const int32_t* slot, const float* w, const void* shared,
                                           const float* sg, int k, float* R, const float* inj_prev, int64_t inj_ld,
                                           const float* w_norm_next, const uint16_t* w_inj_next, float eps,
                                           float* rs_out, uint16_t* xn16, float* inj_next, int64_t T, void* stream) {
    auto& q = Q(stream);
    constexpr int kWg = 128;
    using K256 = MoeCombineGrWriteNormRsInjKernel<Nt, BF16_DM, BF16_SHARED, true, R_F16>;
    using K128 = MoeCombineGrWriteNormRsInjKernel<Nt, BF16_DM, BF16_SHARED, false, R_F16>;
    if (hc_large_grf_ok<K256>(q)) {
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sh(sycl::range<1>(32), h);
            sycl::local_accessor<int64_t, 1> sh_row(sycl::range<1>(16), h);
            sycl::local_accessor<float, 1> sh_w(sycl::range<1>(16), h);
            sycl::local_accessor<float, 1> sh_sg(sycl::range<1>(1), h);
            h.parallel_for(sycl::nd_range<1>((size_t) T * kWg, kWg),
                           K256{Dm, slot, w, shared, sg, k, R, inj_prev, inj_ld, w_norm_next, w_inj_next, eps, rs_out,
                                xn16, inj_next, sh, sh_row, sh_w, sh_sg});
        });
    } else {
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sh(sycl::range<1>(32), h);
            sycl::local_accessor<int64_t, 1> sh_row(sycl::range<1>(16), h);
            sycl::local_accessor<float, 1> sh_w(sycl::range<1>(16), h);
            sycl::local_accessor<float, 1> sh_sg(sycl::range<1>(1), h);
            h.parallel_for(sycl::nd_range<1>((size_t) T * kWg, kWg),
                           K128{Dm, slot, w, shared, sg, k, R, inj_prev, inj_ld, w_norm_next, w_inj_next, eps, rs_out,
                                xn16, inj_next, sh, sh_row, sh_w, sh_sg});
        });
    }
}
}  // namespace
void moe_combine_gr_write_norm_rs_inj(const float* Dm, const int32_t* slot, const float* w, const float* shared,
                                      const float* sg, int k, float* R, const float* inj_prev, int64_t inj_ld,
                                      const float* w_norm_next, const uint16_t* w_inj_next, float eps, float* rs_out,
                                      uint16_t* xn16, float* inj_next, int64_t T, void* stream, int n_embd,
                                      bool r_f16) {
    if (T <= 0) return;
    const int ne = n_embd > 0 ? n_embd : N;
    if (kernels::hc_moe_combine_write_norm_rs_inj_fast(Dm, slot, w, shared, sg, k, R, inj_prev, inj_ld, w_norm_next,
                                                       w_inj_next, eps, rs_out, xn16, inj_next, T, stream, ne, false,
                                                       false, r_f16))
        return;
    auto go = [&]<int Nt>() {
        if (r_f16)
            moe_combine_gr_write_norm_rs_inj_impl<Nt, false, false, true>(Dm, slot, w, shared, sg, k, R, inj_prev,
                                                                          inj_ld, w_norm_next, w_inj_next, eps, rs_out,
                                                                          xn16, inj_next, T, stream);
        else
            moe_combine_gr_write_norm_rs_inj_impl<Nt, false, false, false>(Dm, slot, w, shared, sg, k, R, inj_prev,
                                                                           inj_ld, w_norm_next, w_inj_next, eps, rs_out,
                                                                           xn16, inj_next, T, stream);
    };
    if (ne == 2560) go.template operator()<2560>();
    else if (ne == 2048) go.template operator()<2048>();
    else throw core::DeviceError("moe_combine_gr_write_norm_rs_inj: unsupported n_embd");
}
void moe_combine_bf16_gr_write_norm_rs_inj(const uint16_t* Dm, const int32_t* slot, const float* w,
                                           const float* shared, const float* sg, int k, float* R,
                                           const float* inj_prev, int64_t inj_ld, const float* w_norm_next,
                                           const uint16_t* w_inj_next, float eps, float* rs_out, uint16_t* xn16,
                                           float* inj_next, int64_t T, void* stream, int n_embd, bool shared_bf16,
                                           bool r_f16) {
    if (T <= 0) return;
    const int ne = n_embd > 0 ? n_embd : N;
    if (kernels::hc_moe_combine_write_norm_rs_inj_fast(Dm, slot, w, shared, sg, k, R, inj_prev, inj_ld, w_norm_next,
                                                       w_inj_next, eps, rs_out, xn16, inj_next, T, stream, ne, true,
                                                       shared_bf16, r_f16))
        return;
    auto go = [&]<int Nt>() {
        if (shared_bf16 && r_f16)
            moe_combine_gr_write_norm_rs_inj_impl<Nt, true, true, true>(Dm, slot, w, shared, sg, k, R, inj_prev, inj_ld,
                                                                        w_norm_next, w_inj_next, eps, rs_out, xn16,
                                                                        inj_next, T, stream);
        else if (shared_bf16)
            moe_combine_gr_write_norm_rs_inj_impl<Nt, true, true, false>(Dm, slot, w, shared, sg, k, R, inj_prev,
                                                                         inj_ld, w_norm_next, w_inj_next, eps, rs_out,
                                                                         xn16, inj_next, T, stream);
        else if (r_f16)
            moe_combine_gr_write_norm_rs_inj_impl<Nt, true, false, true>(Dm, slot, w, shared, sg, k, R, inj_prev,
                                                                         inj_ld, w_norm_next, w_inj_next, eps, rs_out,
                                                                         xn16, inj_next, T, stream);
        else
            moe_combine_gr_write_norm_rs_inj_impl<Nt, true, false, false>(Dm, slot, w, shared, sg, k, R, inj_prev,
                                                                          inj_ld, w_norm_next, w_inj_next, eps, rs_out,
                                                                          xn16, inj_next, T, stream);
    };
    if (ne == 2560) go.template operator()<2560>();
    else if (ne == 2048) go.template operator()<2048>();
    else throw core::DeviceError("moe_combine_bf16_gr_write_norm_rs_inj: unsupported n_embd");
}
void moe_shared_init(const float* shared, const float* sg, float* acc, int64_t T, void* stream, int64_t width) {
    if (T <= 0) return;
    const int64_t W = width > 0 ? width : N;
    Q(stream).parallel_for(sycl::range<1>((size_t) (T * W)), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0];
        acc[i] = shared[i] * sigm(sg[i / W]);
    });
}
// one work-item per (token of the group, column): the token's rows summed in the group's row order
void moe_scatter_add(const float* Dm, const int32_t* u_tok, const int32_t* u_off, const int32_t* u_rows,
                     const float* u_w, int64_t n_u, float* acc, void* stream, int64_t width) {
    if (n_u <= 0) return;
    const int64_t W = width > 0 ? width : N;
    if (u_off == nullptr) {   // one row a token, the sum's one term (a loop and its bounds cost HunyuanImage 3.0 0.6%)
        strata::kernels::for_rows_cols(Q(stream), n_u, W, [=](int64_t u, int64_t d) {
            acc[(int64_t) u_tok[u] * W + d] += sycl::fma(u_w[u], Dm[u * W + d], 0.0f);
        });
        return;
    }
    strata::kernels::for_rows_cols(Q(stream), n_u, W, [=](int64_t u, int64_t d) {
        float s = 0.0f;
        for (int32_t j = u_off[u]; j < u_off[u + 1]; ++j) s = sycl::fma(u_w[j], Dm[(int64_t) u_rows[j] * W + d], s);
        acc[(int64_t) u_tok[u] * W + d] += s;
    });
}

// ---------------------------------------------------------------- QSA helpers
void rope(float* x, int64_t T, int64_t heads, int64_t dim, int64_t ld, int64_t pos0, const strata::kernels::RopeScaling& scaling, void* stream) {
    strata::kernels::rope_rows(x, x, T, heads, (int) dim, ld, ld, 64, scaling, nullptr, pos0, stream);
}
void split_q(const float* qf, float* q, int64_t T, void* stream, int64_t n_head) {
    const int64_t nh = n_head > 0 ? n_head : 24;
    Q(stream).parallel_for(sycl::range<1>((size_t) (T * nh * 256)), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0], t = i / (nh * 256), h = (i / 256) % nh, d = i % 256;
        q[i] = qf[t * nh * 512 + h * 512 + d];
    });
}

}  // namespace strata::prefill

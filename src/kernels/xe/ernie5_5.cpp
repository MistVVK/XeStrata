// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/kernels/xe/ernie5_5.cpp - see include/strata/kernels/ernie5_5.hpp.
//
// The two attentions keep one sub-group of 32 a run of rows, online softmax in each, and the work-group's eight runs
// joined through local memory with the sink at the end: no row count bounds the local memory, so a 1 M-token HCA
// context (8192 blocks and the window) runs as a 32 K one does.
#include "strata/kernels/ernie5_5.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/qk_norm_rope.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/core/runtime.hpp"
#define STRATA_DEVICE_ARCH_TAG_TU xe_ernie5_5
#include "strata/kernels/device_arch_tag.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>

namespace strata::kernels {
namespace {

constexpr int WARP = 32;

sycl::queue& queue_for(void* stream) { return core::Runtime::get().stream(stream); }
void sync_if_needed(void* stream, const sycl::event& event, const char* what) {
    if (!stream) core::Runtime::get().wait(event, what);
}

inline float sigmoid(float x) { return 1.0f / (1.0f + sycl::exp(-x)); }

inline float situ_dev(float g, float u, float beta, float linear_beta) {
    return beta * sycl::tanh(g / beta) * sigmoid(g) * (linear_beta * sycl::tanh(u / linear_beta));
}

inline float e8m0_dev(uint8_t e) {
    if (e == 0xFFu) return sycl::bit_cast<float>(0x7FC00000u);
    if (e == 0u) return sycl::bit_cast<float>(0x00400000u);
    return sycl::bit_cast<float>((uint32_t) e << 23);
}

// 4-element SWAR unpack for doubled E2M1 codes (0,1,2,3,4,6,8,12 and negatives as signed int8).
inline uint32_t nvfp4_swar4(uint32_t nib4) {
    const uint32_t x = nib4 & 0x07070707u;
    const uint32_t b2 = (x >> 2) & 0x01010101u;
    const uint32_t b1 = (x >> 1) & 0x01010101u;
    const uint32_t b0 = x & 0x01010101u;
    const uint32_t b21 = b2 & b1;
    const uint32_t mag = x + (b2 & b0) + ((b21 + (b21 & b0)) << 1);
    const uint32_t neg = (nib4 >> 3) & (b2 | b1 | b0);
    return (mag ^ (neg * 0xFFu)) + neg;
}

inline float swar_s8_to_f32(uint32_t packed, int shift) {
    const uint32_t b = (packed >> shift) & 0xFFu;
    return (float) (b < 128u ? (int32_t) b : (int32_t) b - 256);
}

inline float e4m3_to_f32_dev(uint8_t b) {
    const uint32_t s = (uint32_t) (b & 0x80u) << 24;
    const uint32_t e = (b >> 3) & 0xFu;
    const uint32_t m = b & 0x7u;
    if (e == 15u && m == 7u) return sycl::bit_cast<float>(s | 0x7FC00000u);
    if (e == 0u) {
        if (m == 0u) return sycl::bit_cast<float>(s);
        const float v = (float) m * (1.0f / 512.0f);
        return s ? -v : v;
    }
    return sycl::bit_cast<float>(s | ((e + 120u) << 23) | (m << 20));
}

/// Branchless register-only E4M3 -> F32 decoder for finite weights and KV entries (exact for all 254 finite E4M3 codes,
/// zero SLM LUT / bank conflicts / group barriers).
inline float e4m3_to_f32_fast(uint8_t b) {
    const uint32_t s = (uint32_t) (b & 0x80u) << 24;
    const uint32_t mag = b & 0x7Fu;
    const float v = sycl::bit_cast<float>(s | ((mag + 960u) << 20));
    const float sub = (v - sycl::bit_cast<float>(s | 0x3C000000u)) * 2.0f;
    return mag < 8u ? sub : v;
}

inline uint8_t f32_to_e4m3_dev(float x) {
    uint32_t bits = sycl::bit_cast<uint32_t>(x);
    const uint8_t sign = (uint8_t) ((bits >> 24) & 0x80u);
    bits &= 0x7FFFFFFFu;
    if (bits >= 0x43E00000u) return (uint8_t) (sign | 0x7Eu);   // >= 448.0 -> 448
    if (bits < 0x3A800000u) return sign;                        // < 2^-10 -> 0
    if (bits < 0x3C800000u) {                                   // subnormal |x| < 2^-6
        const uint32_t r = (uint32_t) sycl::rint(sycl::bit_cast<float>(bits) * 512.0f);
        if (r >= 8u) return (uint8_t) (sign | 0x08u);
        return (uint8_t) (sign | (uint8_t) (r & 0x07u));
    }
    const uint32_t e = (bits >> 23) - 120u;
    const uint32_t m_hi = (bits >> 20) & 0x7u;
    const uint32_t rem = bits & 0xFFFFFu;
    uint32_t rounded = (e << 3) | m_hi;
    if (rem > 0x80000u || (rem == 0x80000u && (rounded & 1u))) ++rounded;
    if (rounded > 0x7Eu) rounded = 0x7Eu;
    return (uint8_t) (sign | (uint8_t) rounded);
}

inline uint8_t ue8m0_byte_from_amax(float amax) {
    const float r = sycl::fmax(amax, 1e-4f) * (1.0f / 448.0f);
    const uint32_t bits = sycl::bit_cast<uint32_t>(r);
    uint32_t exp = (bits >> 23) & 0xFFu;
    if ((bits & 0x7FFFFFu) != 0u && exp < 254u) ++exp;
    if (exp == 0u) exp = 1u;
    return (uint8_t) exp;
}

inline float ue8m0_scale_from_amax(float amax) { return e8m0_dev(ue8m0_byte_from_amax(amax)); }

/// Dot product of 16 MXFP4 values (8 consecutive code bytes = 2 uint32 words) with 16 floats, unscaled.
inline float mxfp4_dot16(const uint8_t* codes8, const float* x16) {
    uint32_t w0 = 0, w1 = 0;
    std::memcpy(&w0, codes8, 4);
    std::memcpy(&w1, codes8 + 4, 4);
    const uint32_t lo0 = nvfp4_swar4(w0);
    const uint32_t hi0 = nvfp4_swar4(w0 >> 4);
    const uint32_t lo1 = nvfp4_swar4(w1);
    const uint32_t hi1 = nvfp4_swar4(w1 >> 4);
    float acc = 0.0f;
#pragma unroll
    for (int64_t i = 0; i < 4; ++i) {
        const int sh = (int) (i * 8);
        acc = sycl::fma(swar_s8_to_f32(lo0, sh), x16[2 * i], acc);
        acc = sycl::fma(swar_s8_to_f32(hi0, sh), x16[2 * i + 1], acc);
    }
#pragma unroll
    for (int64_t i = 0; i < 4; ++i) {
        const int sh = (int) (i * 8);
        acc = sycl::fma(swar_s8_to_f32(lo1, sh), x16[8 + 2 * i], acc);
        acc = sycl::fma(swar_s8_to_f32(hi1, sh), x16[8 + 2 * i + 1], acc);
    }
    return acc * 0.5f;
}

/// FP32 heads [T][H][hd] in place, column d of a head read and written at (d + off) mod hd: the shared kernel rotates
/// a head's first n_rot columns, so off = hd - n_rot puts them at the head's end
struct Shifted {
    float* x;
    int64_t heads, hd, off;
    auto head(int, int64_t t, int64_t h) const {
        const float* p = x + (t * heads + h) * hd;
        const int64_t n = hd, o = off;
        return [p, n, o](int64_t d) { return p[(d + o) % n]; };
    }
    struct Put {
        float* p;
        int64_t n, o;
        void operator()(int64_t d, float v) const { p[(d + o) % n] = v; }
    };
    Put out_head(int, int64_t t, int64_t h) const { return {x + (t * heads + h) * hd, hd, off}; }
};

/// pair j turned by pos[t] inv_freq[j], or back (sin negated)
struct PosFreq {
    static constexpr bool on = true;
    const int32_t* pos;
    const float* inv;
    float sign;
    auto row(int64_t t) const {
        const float p = (float) pos[t], sg = sign;
        const float* f = inv;
        return [p, f, sg](int64_t j, float& c, float& s) {
            const float a = p * f[j];
            c = sycl::cos(a);
            s = sg * sycl::sin(a);
        };
    }
};

/// The online softmax of a run of rows, joined over the work-group's sub-groups with a sink: each sub-group's (max,
/// sum, PER values a lane) into local memory, then every work-item one output column.
template <int D, int NSG>
inline void join_runs(sycl::nd_item<1> it, float m, float l, const float (&acc)[D / WARP], float sink, float* lm,
                      float* ll, float* lacc, float* out) {
    constexpr int PER = D / WARP, WG = NSG * WARP;
    const sycl::sub_group sg = it.get_sub_group();
    const int warp = (int) sg.get_group_linear_id(), lane = (int) sg.get_local_linear_id(), lid = (int) it.get_local_id(0);
    if (lane == 0) lm[warp] = m, ll[warp] = l;
    for (int i = 0; i < PER; ++i) lacc[(int64_t) warp * D + (int64_t) lane * PER + i] = acc[i];
    sycl::group_barrier(it.get_group());
    float mx = sink;
    for (int w = 0; w < NSG; ++w) mx = sycl::fmax(mx, lm[w]);
    float den = sycl::exp(sink - mx);
    for (int w = 0; w < NSG; ++w) den += ll[w] * sycl::exp(lm[w] - mx);
    const float inv = 1.0f / den;
    for (int d = lid; d < D; d += WG) {
        float v = 0.0f;
        for (int w = 0; w < NSG; ++w) v += lacc[w * D + d] * sycl::exp(lm[w] - mx);
        out[d] = v * inv;
    }
}

}  // namespace

void ernie5_5_rope_freqs(double theta, int rope_dim, double factor, double orig_max, double beta_fast,
                         double beta_slow, float* inv_freq) {
    if (rope_dim <= 0 || rope_dim % 2 != 0 || theta <= 1.0)
        throw core::DeviceError("ernie5_5_rope_freqs: rope_dim " + std::to_string(rope_dim));
    const int half = rope_dim / 2;
    constexpr double kPi = 3.14159265358979323846;
    // vLLM's float32 torch: base ** (arange(0, dim, 2) / dim)
    auto correction_dim = [&](double rotations) {
        return (rope_dim * std::log(orig_max / (rotations * 2.0 * kPi))) / (2.0 * std::log(theta));
    };
    double low = std::max(std::floor(correction_dim(beta_fast)), 0.0);
    double high = std::min(std::ceil(correction_dim(beta_slow)), (double) (rope_dim - 1));
    if (low == high) high += 0.001;
    for (int i = 0; i < half; ++i) {
        const float pos_freq = std::pow((float) theta, (float) (2 * i) / (float) rope_dim);
        const float extrap = 1.0f / pos_freq;
        if (factor <= 1.0) {
            inv_freq[i] = extrap;
            continue;
        }
        const float interp = 1.0f / ((float) factor * pos_freq);
        const float ramp = (float) std::clamp(((double) i - low) / (high - low), 0.0, 1.0);
        const float mask = 1.0f - ramp;   // 1: extrapolate (the fast pairs), 0: interpolate
        inv_freq[i] = interp * (1.0f - mask) + extrap * mask;
    }
}

void ernie5_5_rope(float* x, const int32_t* pos, const float* inv_freq, int64_t n_tokens, int n_heads, int head_dim,
                   int rope_dim, Ernie5_5Rope form, bool inverse, const float* norm_w, float norm_eps, void* stream) {
    if (n_tokens <= 0) return;
    if (n_heads <= 0 || rope_dim <= 0 || rope_dim % 2 != 0 || rope_dim > head_dim)
        throw core::DeviceError("ernie5_5_rope: " + std::to_string(rope_dim) + " of " + std::to_string(head_dim));
    qk::Shape sh{};
    sh.T = n_tokens;
    sh.q_heads = n_heads;
    sh.kv_heads = 0;
    sh.head_dim = head_dim;
    sh.n_rot = rope_dim;
    sh.wq = norm_w;
    sh.eps = norm_eps;
    sh.neox = form == Ernie5_5Rope::neox_head;
    sh.values = false;
    sh.tail = norm_w != nullptr;   // without a norm the other columns stay as they are
    const int64_t off = form == Ernie5_5Rope::gptj_tail ? head_dim - rope_dim : 0;
    const Shifted rows{x, n_heads, head_dim, off};
    const auto event = qk::qk_norm_rope(queue_for(stream), sh, rows, PosFreq{pos, inv_freq, inverse ? -1.0f : 1.0f},
                                        rows);
    sync_if_needed(stream, event, "ernie5_5_rope");
}

void ernie5_5_compress(const float* kv, const float* score, const float* ape, const float* norm_w, float eps,
                       int ratio, const int32_t* pos, int64_t n_tokens, int64_t dim, float* out, void* stream) {
    constexpr int WG = 256;
    if (n_tokens <= 0) return;
    if (ratio <= 1 || dim <= 0) throw core::DeviceError("ernie5_5_compress: ratio " + std::to_string(ratio));
    const auto event = queue_for(stream).parallel_for(
        sycl::nd_range<1>((size_t) n_tokens * WG, WG), [=](sycl::nd_item<1> it) {
            const int64_t t = (int64_t) it.get_group(0);
            const int lid = (int) it.get_local_id(0);
            const int32_t p = pos[t];
            if (p < 0 || (p + 1) % ratio != 0) return;   // uniform: the token completes no block
            const int64_t c = p / ratio, base = c * ratio;
            float* oc = out + c * dim;
            float ss = 0.0f;
            for (int64_t d = lid; d < dim; d += WG) {
                float mx = -INFINITY;
                for (int j = 0; j < ratio; ++j) mx = sycl::fmax(mx, score[(base + j) * dim + d] + ape[j * dim + d]);
                float sum = 0.0f, acc = 0.0f;
                for (int j = 0; j < ratio; ++j) {
                    const float e = sycl::exp(score[(base + j) * dim + d] + ape[j * dim + d] - mx);
                    sum += e;
                    acc += e * kv[(base + j) * dim + d];
                }
                const float v = acc / sum;
                oc[d] = v;
                ss += v * v;
            }
            ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
            const float r = 1.0f / sycl::sqrt(ss / (float) dim + eps);
            for (int64_t d = lid; d < dim; d += WG) oc[d] = oc[d] * r * norm_w[d];   // the same item wrote it
        });
    sync_if_needed(stream, event, "ernie5_5_compress");
}

void ernie5_5_hca_attn(const float* q, const float* kv, const float* comp, const float* sink, const int32_t* pos,
                       int64_t n_tokens, int n_heads, int window, int ratio, float scale, float* out, void* stream) {
    constexpr int D = 512, NSG = 8, WG = NSG * WARP, PER = D / WARP;
    if (n_tokens <= 0) return;
    if (n_heads <= 0 || window <= 0 || ratio <= 1 || n_tokens * n_heads > 0x7fffffff)
        throw core::DeviceError("ernie5_5_hca_attn: " + std::to_string(n_heads) + " heads, window " +
                                std::to_string(window) + ", ratio " + std::to_string(ratio));
    const int H = n_heads;
    const auto event = queue_for(stream).submit([&](sycl::handler& hd) {
        sycl::local_accessor<float, 1> lm(sycl::range<1>(NSG), hd), ll(sycl::range<1>(NSG), hd),
            lacc(sycl::range<1>((size_t) NSG * D), hd);
        hd.parallel_for(sycl::nd_range<1>((size_t) (n_tokens * H) * WG, WG),
                        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
            const int64_t th = (int64_t) it.get_group(0), t = th / H, h = th % H;
            const sycl::sub_group sg = it.get_sub_group();
            const int warp = (int) sg.get_group_linear_id(), lane = (int) sg.get_local_linear_id();
            const int64_t p = pos[t];
            const int64_t n_win = std::min<int64_t>(p + 1, window), first = p + 1 - n_win;
            const int64_t n_rows = n_win + (p + 1) / ratio;
            float qr[PER], acc[PER];
            for (int i = 0; i < PER; ++i) qr[i] = q[th * D + (int64_t) lane * PER + i], acc[i] = 0.0f;
            float m = -INFINITY, l = 0.0f;
            for (int64_t j = warp; j < n_rows; j += NSG) {   // a sub-group a row
                const float* row = (j < n_win ? kv + (first + j) * D : comp + (j - n_win) * D) + (int64_t) lane * PER;
                float r[PER], d = 0.0f;
                for (int i = 0; i < PER; ++i) r[i] = row[i], d += qr[i] * r[i];
                const float s = sycl::reduce_over_group(sg, d, sycl::plus<float>()) * scale;
                const float mn = sycl::fmax(m, s), corr = sycl::exp(m - mn), e = sycl::exp(s - mn);
                l = l * corr + e;
                for (int i = 0; i < PER; ++i) acc[i] = acc[i] * corr + e * r[i];
                m = mn;
            }
            join_runs<D, NSG>(it, m, l, acc, sink[h], &lm[0], &ll[0], &lacc[0], out + th * D);
        });
    });
    sync_if_needed(stream, event, "ernie5_5_hca_attn");
}

void ernie5_5_vha_matrix(const float* u, const float* v, int n_heads, int rank, float* m) {
    for (int h = 0; h < n_heads; ++h)
        for (int g = 0; g < n_heads; ++g) {
            double s = h == g ? 1.0 : 0.0;
            for (int r = 0; r < rank; ++r) s += (double) v[h * rank + r] * u[g * rank + r];
            m[h * n_heads + g] = (float) s;
        }
}

void ernie5_5_vha(const float* m, const float* o, float* out, int64_t n_tokens, int n_heads, int64_t dim,
                  void* stream) {
    if (n_tokens <= 0 || dim <= 0) return;
    if (n_heads <= 0) throw core::DeviceError("ernie5_5_vha: no heads");
    const int H = n_heads;
    auto& q = queue_for(stream);
    const size_t local_mem = q.get_device().get_info<sycl::info::device::local_mem_size>();
    constexpr int D_TILE = 32, NSG = 8, WG = NSG * WARP;
    const size_t need_slm = ((size_t) H * (size_t) H + (size_t) H * D_TILE) * sizeof(float);
    if (H <= 64 && local_mem >= need_slm) {
        if (n_tokens <= 2 && H % 2 == 0) {
            // For T = 1..2, split H into 2 half-blocks so 32+ work-groups fill all Xe cores while keeping SLM small.
            const int h_half = H / 2;
            const int64_t n_dt = (dim + D_TILE - 1) / D_TILE;
            const int64_t total_wg = n_tokens * n_dt * 2;
            const auto event = q.submit([&](sycl::handler& hd) {
                sycl::local_accessor<float, 1> sm(sycl::range<1>((size_t) h_half * (size_t) H), hd);
                sycl::local_accessor<float, 1> so(sycl::range<1>((size_t) H * D_TILE), hd);
                hd.parallel_for(sycl::nd_range<1>((size_t) total_wg * WG, WG),
                                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
                    const auto grp = it.get_group();
                    const sycl::sub_group sg = it.get_sub_group();
                    const int lid = (int) it.get_local_id(0);
                    const int warp = (int) sg.get_group_linear_id();
                    const int lane = (int) sg.get_local_linear_id();
                    const int64_t gid = (int64_t) it.get_group(0);
                    const int64_t hb = gid & 1;
                    const int64_t td = gid >> 1;
                    const int64_t t = td / n_dt;
                    const int64_t d0 = (td % n_dt) * D_TILE;
                    const int64_t d = d0 + lane;
                    const int h0 = (int) hb * h_half;
                    const int mh_elems = h_half * H;
                    const float* m_base = m + (int64_t) h0 * H;
                    for (int i = lid; i < mh_elems; i += WG) sm[i] = m_base[i];
                    for (int g = warp; g < H; g += NSG) {
                        so[(size_t) g * D_TILE + (size_t) lane] = d < dim ? o[(t * H + g) * dim + d] : 0.0f;
                    }
                    sycl::group_barrier(grp);
                    if (d < dim) {
                        for (int hi = warp; hi < h_half; hi += NSG) {
                            const float* mh = &sm[(size_t) hi * (size_t) H];
                            float v = 0.0f;
                            for (int g = 0; g < H; ++g)
                                v = sycl::fma(mh[g], so[(size_t) g * D_TILE + (size_t) lane], v);
                            out[(t * H + h0 + hi) * dim + d] = v;
                        }
                    }
                });
            });
            sync_if_needed(stream, event, "ernie5_5_vha");
            return;
        }
        const int64_t n_dt = (dim + D_TILE - 1) / D_TILE;
        const auto event = q.submit([&](sycl::handler& hd) {
            sycl::local_accessor<float, 1> sm(sycl::range<1>((size_t) H * (size_t) H), hd);
            sycl::local_accessor<float, 1> so(sycl::range<1>((size_t) H * D_TILE), hd);
            hd.parallel_for(sycl::nd_range<1>((size_t) (n_tokens * n_dt) * WG, WG),
                            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
                const auto grp = it.get_group();
                const sycl::sub_group sg = it.get_sub_group();
                const int lid = (int) it.get_local_id(0);
                const int warp = (int) sg.get_group_linear_id();
                const int lane = (int) sg.get_local_linear_id();
                const int64_t gid = (int64_t) it.get_group(0);
                const int64_t t = gid / n_dt;
                const int64_t d0 = (gid % n_dt) * D_TILE;
                const int64_t d = d0 + lane;
                const int hh = H * H;
                for (int i = lid; i < hh; i += WG) sm[i] = m[i];
                for (int g = warp; g < H; g += NSG) {
                    so[(size_t) g * D_TILE + (size_t) lane] = d < dim ? o[(t * H + g) * dim + d] : 0.0f;
                }
                sycl::group_barrier(grp);
                if (d < dim) {
                    for (int h = warp; h < H; h += NSG) {
                        const float* mh = &sm[(size_t) h * (size_t) H];
                        float v = 0.0f;
                        for (int g = 0; g < H; ++g) v = sycl::fma(mh[g], so[(size_t) g * D_TILE + (size_t) lane], v);
                        out[(t * H + h) * dim + d] = v;
                    }
                }
            });
        });
        sync_if_needed(stream, event, "ernie5_5_vha");
        return;
    }
    const auto event = q.parallel_for(sycl::range<1>((size_t) (n_tokens * H * dim)), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0], d = i % dim, th = i / dim, t = th / H, h = th % H;
        const float* mh = m + (int64_t) h * H;
        float v = 0.0f;
        for (int g = 0; g < H; ++g) v += mh[g] * o[(t * H + g) * dim + d];
        out[i] = v;
    });
    sync_if_needed(stream, event, "ernie5_5_vha");
}

void ernie5_5_idx_keys(const float* k_raw, const float* ln_w, const float* ln_b, float eps, const float* inv_freq,
                       int rope_dim, const int32_t* pos, int64_t n_tokens, float* keys, void* stream) {
    constexpr int D = 128, PER = D / WARP;
    if (n_tokens <= 0) return;
    if (rope_dim != 2 * WARP) throw core::DeviceError("ernie5_5_idx_keys: rope_dim " + std::to_string(rope_dim));
    const auto event = queue_for(stream).parallel_for(
        sycl::nd_range<1>((size_t) n_tokens * WARP, WARP), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int64_t t = (int64_t) it.get_group(0);
            const int lane = (int) sg.get_local_linear_id();
            const int32_t p = pos[t];
            if (p < 0) return;
            float x[PER], s = 0.0f;
            for (int i = 0; i < PER; ++i) x[i] = k_raw[t * D + lane + (int64_t) i * WARP], s += x[i];   // column lane + 32 i
            const float mean = sycl::reduce_over_group(sg, s, sycl::plus<float>()) / D;
            float v = 0.0f;
            for (int i = 0; i < PER; ++i) x[i] -= mean, v += x[i] * x[i];
            const float r = 1.0f / sycl::sqrt(sycl::reduce_over_group(sg, v, sycl::plus<float>()) / D + eps);
            for (int i = 0; i < PER; ++i) {
                const int c = lane + i * WARP;
                x[i] = x[i] * r * ln_w[c] + ln_b[c];
            }
            // neox over the first 64 columns: pair (lane, lane + 32), the lane's x[0] and x[1]
            const float a = (float) p * inv_freq[lane], cs = sycl::cos(a), sn = sycl::sin(a);
            const float a0 = x[0], b0 = x[1];
            x[0] = a0 * cs - b0 * sn;
            x[1] = a0 * sn + b0 * cs;
            for (int i = 0; i < PER; ++i) keys[(int64_t) p * D + lane + (int64_t) i * WARP] = x[i];
        });
    sync_if_needed(stream, event, "ernie5_5_idx_keys");
}

static void ernie_make_steps(const int32_t* steps_in, int64_t pos0, int64_t n_tokens, int window, int top_k,
                             int ratio, int32_t* steps_out, int32_t* pos, int32_t* block_pos, void* stream) {
    if (n_tokens <= 0) return;
    if (window < 0 || top_k <= 0) throw core::DeviceError("ernie5_5_idx_steps: window and top_k");
    const auto event = queue_for(stream).parallel_for(sycl::range<1>((size_t) n_tokens), [=](sycl::id<1> id) {
        const int64_t t = (int64_t) id[0];
        const int32_t p = steps_in ? steps_in[t * kStepCount + kStepPos] : static_cast<int32_t>(pos0 + t);
        if (pos) pos[t] = p;
        if (block_pos && t < (pos0 % ratio + n_tokens) / ratio)
            block_pos[t] = static_cast<int32_t>((pos0 / ratio + t) * ratio);
        const int32_t n = p >= 0 ? sycl::max(p + 1 - window, 0) : 0;
        int32_t* o = steps_out + t * kStepCount;
        o[kStepPos] = p;
        o[kStepNBid] = n;
        o[kStepNKv] = n;
        o[kStepWidth] = n < top_k ? n : top_k;
    });
    sync_if_needed(stream, event, "ernie5_5_idx_steps");
}

void ernie5_5_idx_steps(const int32_t* steps_in, int64_t n_tokens, int window, int top_k, int32_t* steps_out,
                        void* stream) {
    ernie_make_steps(steps_in, 0, n_tokens, window, top_k, 1, steps_out, nullptr, nullptr, stream);
}

void ernie5_5_prompt_steps(int64_t pos0, int64_t rows, int window, int top_k, int ratio, int32_t* steps,
                            int32_t* pos, int32_t* block_pos, void* stream) {
    ernie_make_steps(nullptr, pos0, rows, window, top_k, ratio, steps, pos, block_pos, stream);
}

void ernie5_5_dsa_ids(const int32_t* topk, int64_t topk_stride, const int32_t* pos, int top_k, int window,
                      int64_t n_tokens, int64_t cap, int32_t* ids, void* stream) {
    if (n_tokens <= 0) return;
    if (cap < (int64_t) top_k + window) throw core::DeviceError("ernie5_5_dsa_ids: cap below top_k + window");
    const auto event = queue_for(stream).parallel_for(sycl::range<1>((size_t) (n_tokens * cap)), [=](sycl::id<1> id) {
        const int64_t t = (int64_t) id[0] / cap, j = (int64_t) id[0] % cap;
        const int64_t seq = (int64_t) pos[t] + 1;
        const int64_t n = std::min<int64_t>(std::max<int64_t>(seq - window, 0), top_k);
        const int64_t w = std::min<int64_t>(seq, window);
        ids[t * cap + j] = j < n ? topk[t * topk_stride + j] : j < n + w ? (int32_t) (seq - w + (j - n)) : -1;
    });
    sync_if_needed(stream, event, "ernie5_5_dsa_ids");
}

void ernie5_5_mla_attn(const float* q_lat, const float* q_pe, const float* latent, const float* k_pe,
                       const int32_t* ids, int64_t cap, const float* sink, int n_heads, float scale, int64_t n_tokens,
                       float* out, void* stream) {
    constexpr int L = 512, R = 64, NSG = 8, WG = NSG * WARP, PER = L / WARP, PR = R / WARP;
    if (n_tokens <= 0) return;
    if (n_heads <= 0 || cap <= 0 || n_tokens * n_heads > 0x7fffffff)
        throw core::DeviceError("ernie5_5_mla_attn: " + std::to_string(n_heads) + " heads, cap " + std::to_string(cap));
    const int H = n_heads;
    const auto event = queue_for(stream).submit([&](sycl::handler& hd) {
        sycl::local_accessor<float, 1> lm(sycl::range<1>(NSG), hd), ll(sycl::range<1>(NSG), hd),
            lacc(sycl::range<1>((size_t) NSG * L), hd);
        hd.parallel_for(sycl::nd_range<1>((size_t) (n_tokens * H) * WG, WG),
                        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
            const int64_t th = (int64_t) it.get_group(0), t = th / H, h = th % H;
            const sycl::sub_group sg = it.get_sub_group();
            const int warp = (int) sg.get_group_linear_id(), lane = (int) sg.get_local_linear_id();
            float ql[PER], qp[PR], acc[PER];
            for (int i = 0; i < PER; ++i) ql[i] = q_lat[th * L + (int64_t) lane * PER + i], acc[i] = 0.0f;
            for (int i = 0; i < PR; ++i) qp[i] = q_pe[th * R + (int64_t) lane * PR + i];
            float m = -INFINITY, l = 0.0f;
            for (int64_t j = warp; j < cap; j += NSG) {   // a sub-group a cell
                const int32_t c = ids[t * cap + j];
                if (c < 0) continue;   // uniform over the sub-group
                const float* row = latent + (int64_t) c * L + (int64_t) lane * PER;
                const float* rp = k_pe + (int64_t) c * R + (int64_t) lane * PR;
                float r[PER], d = 0.0f;
                for (int i = 0; i < PER; ++i) r[i] = row[i], d += ql[i] * r[i];
                for (int i = 0; i < PR; ++i) d += qp[i] * rp[i];
                const float s = sycl::reduce_over_group(sg, d, sycl::plus<float>()) * scale;
                const float mn = sycl::fmax(m, s), corr = sycl::exp(m - mn), e = sycl::exp(s - mn);
                l = l * corr + e;
                for (int i = 0; i < PER; ++i) acc[i] = acc[i] * corr + e * r[i];
                m = mn;
            }
            join_runs<L, NSG>(it, m, l, acc, sink[h], &lm[0], &ll[0], &lacc[0], out + th * L);
        });
    });
    sync_if_needed(stream, event, "ernie5_5_mla_attn");
}

void ernie5_5_router(const float* logits, const float* bias, const float* expert_scale, int n_tokens, int n_expert,
                     int k, int32_t* ids, float* weights, void* stream) {
    if (n_tokens <= 0) return;
    if (n_expert <= 0 || k <= 0 || k > WARP || k > n_expert)
        throw core::DeviceError("ernie5_5_router: " + std::to_string(k) + " of " + std::to_string(n_expert) +
                                " experts (at most 32 picks)");
    if (n_expert <= 1024) {
        // Cache sigmoid(l[e]) + sigmoid(l[E + e]) + bias[e] once in SLM (<= 4 KiB, zero register spill), cutting
        // exp() evaluations by k (10x for ERNIE 5.5) while preserving exact tie-breaking.
        const auto event = queue_for(stream).submit([&](sycl::handler& hd) {
            sycl::local_accessor<float, 1> s_val(sycl::range<1>((size_t) n_expert), hd);
            hd.parallel_for(sycl::nd_range<1>((size_t) n_tokens * WARP, WARP),
                            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
                const sycl::sub_group sg = it.get_sub_group();
                const int t = (int) it.get_group(0), lane = (int) sg.get_local_linear_id();
                const float* l = logits + (size_t) t * 2 * n_expert;
                for (int e = lane; e < n_expert; e += WARP)
                    s_val[e] = sigmoid(l[e]) + sigmoid(l[n_expert + e]) + bias[e];
                sycl::group_barrier(sg);
                float pv = INFINITY, mine = 0.0f;
                int pi = -1;
                for (int i = 0; i < k; ++i) {
                    float bv = -INFINITY;
                    int bi = n_expert;
                    for (int e = lane; e < n_expert; e += WARP) {
                        const float v = s_val[e];
                        if ((v < pv || (v == pv && e > pi)) && (v > bv || (v == bv && e < bi))) {
                            bv = v;
                            bi = e;
                        }
                    }
                    for (int off = WARP / 2; off > 0; off >>= 1) {
                        const float ov = sycl::permute_group_by_xor(sg, bv, off);
                        const int oi = sycl::permute_group_by_xor(sg, bi, off);
                        if (ov > bv || (ov == bv && oi < bi)) {
                            bv = ov;
                            bi = oi;
                        }
                    }
                    if (lane == i) {
                        mine = sigmoid(l[bi]) + sigmoid(l[n_expert + bi]);
                        ids[(size_t) t * k + i] = bi;
                    }
                    pv = bv;
                    pi = bi;
                }
                const float sum = sycl::reduce_over_group(sg, lane < k ? mine : 0.0f, sycl::plus<float>());
                const float div = sycl::fmax(sum, 1e-20f);
                if (lane < k) weights[(size_t) t * k + lane] = mine / div * expert_scale[ids[(size_t) t * k + lane]];
            });
        });
        sync_if_needed(stream, event, "ernie5_5_router");
        return;
    }
    const auto event = queue_for(stream).parallel_for(
        sycl::nd_range<1>((size_t) n_tokens * WARP, WARP), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int t = (int) it.get_group(0), lane = (int) sg.get_local_linear_id();
            const float* l = logits + (size_t) t * 2 * n_expert;
            // pass i: the best below pass i - 1's pick in the order (larger biased score, then lower index)
            float pv = INFINITY, mine = 0.0f;
            int pi = -1;
            for (int i = 0; i < k; ++i) {
                float bv = -INFINITY;
                int bi = n_expert;
                for (int e = lane; e < n_expert; e += WARP) {
                    const float v = sigmoid(l[e]) + sigmoid(l[n_expert + e]) + bias[e];
                    if ((v < pv || (v == pv && e > pi)) && (v > bv || (v == bv && e < bi))) { bv = v; bi = e; }
                }
                for (int off = WARP / 2; off > 0; off >>= 1) {
                    const float ov = sycl::permute_group_by_xor(sg, bv, off);
                    const int oi = sycl::permute_group_by_xor(sg, bi, off);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (lane == i) {
                    mine = sigmoid(l[bi]) + sigmoid(l[n_expert + bi]);
                    ids[(size_t) t * k + i] = bi;
                }
                pv = bv;
                pi = bi;
            }
            const float sum = sycl::reduce_over_group(sg, lane < k ? mine : 0.0f, sycl::plus<float>());
            const float div = sycl::fmax(sum, 1e-20f);
            if (lane < k) weights[(size_t) t * k + lane] = mine / div * expert_scale[ids[(size_t) t * k + lane]];
        });
    sync_if_needed(stream, event, "ernie5_5_router");
}

void ernie5_5_situ_glu(const float* gate_up, float* out, int64_t width, int64_t n_tokens, float beta,
                       float linear_beta, void* stream) {
    if (n_tokens <= 0 || width <= 0) return;
    const auto event = queue_for(stream).parallel_for(sycl::range<1>((size_t) (n_tokens * width)), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0], t = i / width, c = i % width;
        const float g = gate_up[t * 2 * width + c], u = gate_up[t * 2 * width + width + c];
        out[i] = beta * sycl::tanh(g / beta) * sigmoid(g) * (linear_beta * sycl::tanh(u / linear_beta));
    });
    sync_if_needed(stream, event, "ernie5_5_situ_glu");
}

void ernie5_5_hc_head(const float* x, const float* mixes, float scale, const float* base, float rms_eps, float hc_eps,
                      float* y, int64_t n_embd, int64_t n_tokens, void* stream) {
    constexpr int HC = 4, WG = 256;
    if (n_tokens <= 0 || n_embd <= 0) return;
    const int64_t N = n_embd;
    const auto event = queue_for(stream).submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> pre_l(sycl::range<1>(HC), h);
        h.parallel_for(sycl::nd_range<1>((size_t) n_tokens * WG, WG), [=](sycl::nd_item<1> it) {
            const int64_t t = (int64_t) it.get_group(0);
            const int lid = (int) it.get_local_id(0);
            const float* xt = x + t * HC * N;
            float ss = 0.0f;
            for (int64_t i = lid; i < HC * N; i += WG) ss += xt[i] * xt[i];
            ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
            if (lid == 0) {
                const float inv = sycl::rsqrt(ss / (float) (HC * N) + rms_eps);
                for (int s = 0; s < HC; ++s) pre_l[s] = sigmoid(mixes[t * HC + s] * inv * scale + base[s]) + hc_eps;
            }
            sycl::group_barrier(it.get_group());
            const float p0 = pre_l[0], p1 = pre_l[1], p2 = pre_l[2], p3 = pre_l[3];
            for (int64_t n = lid; n < N; n += WG)
                y[t * N + n] = ((xt[n] * p0 + xt[N + n] * p1) + xt[2 * N + n] * p2) + xt[3 * N + n] * p3;
        });
    });
    sync_if_needed(stream, event, "ernie5_5_hc_head");
}

void ernie5_5_multimax(float* logits, int64_t n, const float* ranges, const float* ts, void* stream) {
    if (n <= 0) return;
    const auto event = queue_for(stream).parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) {
        const float x = logits[id[0]];
        const float a = sycl::fmax(ranges[0] - x, 0.0f), b = sycl::fmax(x - ranges[1], 0.0f);
        const float c = sycl::fmax(ranges[2] - x, 0.0f), d = sycl::fmax(x - ranges[3], 0.0f);
        float y = x + ts[0] * a;
        y = y + ts[1] * b;
        y = y + ts[2] * (c * c);
        y = y + ts[3] * (d * d);
        logits[id[0]] = y;
    });
    sync_if_needed(stream, event, "ernie5_5_multimax");
}

void ernie5_5_topk(const float* scores, const int32_t* steps, int64_t n_tokens, int64_t stride, int top_k,
                   int32_t* ids, void* stream) {
    constexpr int WG = 256;
    if (n_tokens <= 0) return;
    if (top_k <= 0 || stride <= 0) throw core::DeviceError("ernie5_5_topk: top_k " + std::to_string(top_k));
    // 4-pass 8-bit radix histogram in SLM (256 bins, one thread per bin): exact same k-th threshold and ascending
    // tie-broken order as a 32-bit binary search, with 8x fewer passes over the score row.
    const auto event = queue_for(stream).submit([&](sycl::handler& hd) {
        sycl::local_accessor<int, 1> hist(sycl::range<1>(WG), hd);
        sycl::local_accessor<uint32_t, 1> shared(sycl::range<1>(2), hd);
        hd.parallel_for(sycl::nd_range<1>((size_t) n_tokens * WG, WG), [=](sycl::nd_item<1> it) {
            const int64_t t = (int64_t) it.get_group(0);
            const int lid = (int) it.get_local_id(0);
            const auto g = it.get_group();
            const int64_t n = steps[t * kStepCount + kStepNBid];
            const int k = (int) (n < top_k ? n : (int64_t) top_k);
            const float* s = scores + t * stride;
            int32_t* out = ids + t * top_k;
            auto key = [&](int64_t i) {
                const uint32_t u = sycl::bit_cast<uint32_t>(s[i]);
                return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
            };
            uint32_t prefix = 0;
            int rem_k = k;
            if (k > 0 && k < n) {
                for (int shift = 24; shift >= 0; shift -= 8) {
                    hist[lid] = 0;
                    sycl::group_barrier(g);
                    const uint32_t mask = (shift == 24) ? 0u : (~0u << (shift + 8));
                    for (int64_t i = lid; i < n; i += WG) {
                        const uint32_t kk = key(i);
                        if ((kk & mask) == prefix) {
                            const uint32_t bin = (kk >> shift) & 0xFFu;
                            sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                             sycl::access::address_space::local_space>(hist[bin])
                                .fetch_add(1);
                        }
                    }
                    sycl::group_barrier(g);
                    if (lid == 0) {
                        int acc = 0;
                        int chosen = 0;
                        for (int b = 255; b >= 0; --b) {
                            if (acc + hist[b] >= rem_k) {
                                chosen = b;
                                rem_k -= acc;
                                break;
                            }
                            acc += hist[b];
                        }
                        shared[0] = prefix | ((uint32_t) chosen << shift);
                        shared[1] = (uint32_t) rem_k;
                    }
                    sycl::group_barrier(g);
                    prefix = shared[0];
                    rem_k = (int) shared[1];
                }
            }
            const uint32_t kth = prefix;
            const int64_t per = (n + WG - 1) / WG, b0 = std::min<int64_t>(lid * per, n),
                          b1 = std::min<int64_t>(b0 + per, n);
            int above = 0, ties = 0;
            if (k > 0)
                for (int64_t i = b0; i < b1; ++i) {
                    const uint32_t kk = key(i);
                    above += kk > kth || k == n;
                    ties += kk == kth && k < n;
                }
            const int above_all = sycl::reduce_over_group(g, above, sycl::plus<int>());
            const int ties_before = sycl::exclusive_scan_over_group(g, ties, sycl::plus<int>());
            const int budget = k - above_all;
            const int take = sycl::clamp(budget - ties_before, 0, ties);
            int at = sycl::exclusive_scan_over_group(g, above + take, sycl::plus<int>());
            if (k > 0) {
                int taken = 0;
                for (int64_t i = b0; i < b1; ++i) {
                    const uint32_t kk = key(i);
                    const bool tie = kk == kth && k < n;
                    if (kk > kth || k == n || (tie && taken++ < take)) out[at++] = (int32_t) i;
                }
            }
            for (int64_t j = k + lid; j < top_k; j += WG) out[j] = -1;
        });
    });
    sync_if_needed(stream, event, "ernie5_5_topk");
}

void ernie5_5_gather_rows(const float* src, const int32_t* rows, int64_t n, int64_t width, float* dst,
                          void* stream) {
    if (n <= 0) return;
    const auto event = queue_for(stream).parallel_for(sycl::range<1>((size_t) (n * width)), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0], r = i / width;
        dst[i] = src[(int64_t) rows[r] * width + i % width];
    });
    sync_if_needed(stream, event, "ernie5_5_gather_rows");
}

void ernie5_5_moe_combine(const float* y, const int32_t* slot, const float* w, int64_t n_tokens, int k,
                          int64_t width, float* out, void* stream) {
    if (n_tokens <= 0) return;
    const auto event = queue_for(stream).parallel_for(sycl::range<1>((size_t) (n_tokens * width)), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0], t = i / width, c = i % width;
        float acc = 0.0f;
        for (int j = 0; j < k; ++j) acc += w[t * k + j] * y[(int64_t) slot[t * k + j] * width + c];
        out[i] = acc;
    });
    sync_if_needed(stream, event, "ernie5_5_moe_combine");
}

void ernie5_5_sigmoid_mul(float* x, const float* gate, int64_t n, void* stream) {
    if (n <= 0) return;
    const auto event = queue_for(stream).parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) {
        x[id[0]] *= sigmoid(gate[id[0]]);
    });
    sync_if_needed(stream, event, "ernie5_5_sigmoid_mul");
}

void ernie5_5_mxfp4_bf16(const uint8_t* codes, const uint8_t* scales, int64_t rows, int64_t k, uint16_t* out,
                         void* stream) {
    if (rows <= 0) return;
    if (k <= 0 || k % 32 != 0) throw core::DeviceError("ernie5_5_mxfp4_bf16: k " + std::to_string(k));
    // two values a byte (even_low: value 2i in the low nibble), the block's E8M0 scale; exact in BF16 (mxfp4.hpp)
    const auto event = queue_for(stream).parallel_for(sycl::range<1>((size_t) (rows * k / 2)), [=](sycl::id<1> id) {
        const int64_t b = (int64_t) id[0], r = b / (k / 2), c = 2 * (b % (k / 2));
        const uint8_t q = codes[b], e = scales[r * (k / 32) + c / 32];
        const float sc = e == 0 ? sycl::bit_cast<float>(0x00400000u) : sycl::bit_cast<float>((uint32_t) e << 23);
        const uint32_t packed = nvfp4_swar4((uint32_t) (q & 0xFu) | ((uint32_t) (q >> 4) << 8));
        const float v0 = (swar_s8_to_f32(packed, 0) * 0.5f) * sc;
        const float v1 = (swar_s8_to_f32(packed, 8) * 0.5f) * sc;
        out[r * k + c] = (uint16_t) (sycl::bit_cast<uint32_t>(v0) >> 16);
        out[r * k + c + 1] = (uint16_t) (sycl::bit_cast<uint32_t>(v1) >> 16);
    });
    sync_if_needed(stream, event, "ernie5_5_mxfp4_bf16");
}

// ---- fast FP8, MXFP4, ring HCA, and FP8 DSA/indexer kernels

void ernie5_5_f32_to_bf16(const float* src, uint16_t* dst, int64_t n, void* stream) {
    if (n <= 0) return;
    const auto event = queue_for(stream).parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) {
        dst[id[0]] = bf16_from_f32(src[id[0]]);
    });
    sync_if_needed(stream, event, "ernie5_5_f32_to_bf16");
}

void ernie5_5_fp8_dequant_bf16(const uint8_t* w_fp8, const float* w_scale, uint16_t* out_bf16, int64_t row_off,
                               int64_t n_rows, int64_t k, int64_t s_cols, void* stream) {
    if (n_rows <= 0 || k <= 0) return;
    if (k % 16 == 0 && ((((uintptr_t) w_fp8) | ((uintptr_t) out_bf16)) & 15u) == 0u) {
        const int64_t k16 = k >> 4;
        const auto event = queue_for(stream).parallel_for(sycl::range<1>((size_t) (n_rows * k16)), [=](sycl::id<1> id) {
            const int64_t idx = (int64_t) id[0], r = idx / k16, c16 = idx % k16;
            const float sc = w_scale[((row_off + r) >> 7) * s_cols + (c16 >> 3)];
            const sycl::uint4 wv = reinterpret_cast<const sycl::uint4*>(w_fp8 + (row_off + r) * k)[c16];
            auto pack2 = [&](uint32_t word) -> uint32_t {
                const uint32_t b0 = bf16_from_f32(e4m3_to_f32_fast((uint8_t) (word & 0xFFu)) * sc);
                const uint32_t b1 = bf16_from_f32(e4m3_to_f32_fast((uint8_t) ((word >> 8) & 0xFFu)) * sc);
                return b0 | (b1 << 16);
            };
            auto pack2_hi = [&](uint32_t word) -> uint32_t {
                const uint32_t b2 = bf16_from_f32(e4m3_to_f32_fast((uint8_t) ((word >> 16) & 0xFFu)) * sc);
                const uint32_t b3 = bf16_from_f32(e4m3_to_f32_fast((uint8_t) (word >> 24)) * sc);
                return b2 | (b3 << 16);
            };
            auto* od = reinterpret_cast<sycl::uint4*>(out_bf16 + r * k);
            od[2 * c16 + 0] = sycl::uint4(pack2(wv.x()), pack2_hi(wv.x()), pack2(wv.y()), pack2_hi(wv.y()));
            od[2 * c16 + 1] = sycl::uint4(pack2(wv.z()), pack2_hi(wv.z()), pack2(wv.w()), pack2_hi(wv.w()));
        });
        sync_if_needed(stream, event, "ernie5_5_fp8_dequant_bf16");
        return;
    }
    if (k % 4 == 0) {
        const int64_t k4 = k / 4;
        const auto event = queue_for(stream).parallel_for(sycl::range<1>((size_t) (n_rows * k4)), [=](sycl::id<1> id) {
            const int64_t idx = (int64_t) id[0], r = idx / k4, c4 = idx % k4, c = c4 * 4;
            const float sc = w_scale[((row_off + r) >> 7) * s_cols + (c >> 7)];
            uint32_t word = 0;
            std::memcpy(&word, w_fp8 + (row_off + r) * k + c, 4);
            uint16_t* o = out_bf16 + r * k + c;
            for (int i = 0; i < 4; ++i)
                o[i] = bf16_from_f32(e4m3_to_f32_fast((uint8_t) ((word >> (i * 8)) & 0xFFu)) * sc);
        });
        sync_if_needed(stream, event, "ernie5_5_fp8_dequant_bf16");
        return;
    }
    const auto event = queue_for(stream).parallel_for(sycl::range<1>((size_t) (n_rows * k)), [=](sycl::id<1> id) {
        const int64_t idx = (int64_t) id[0], r = idx / k, c = idx % k;
        const float sc = w_scale[((row_off + r) >> 7) * s_cols + (c >> 7)];
        out_bf16[idx] = bf16_from_f32(e4m3_to_f32_fast(w_fp8[(row_off + r) * k + c]) * sc);
    });
    sync_if_needed(stream, event, "ernie5_5_fp8_dequant_bf16");
}

namespace {

inline float fp8_vec16_dot(const sycl::uint4& wv, const sycl::float4& x0, const sycl::float4& x1,
                           const sycl::float4& x2, const sycl::float4& x3) {
    const uint32_t w0 = wv.x(), w1 = wv.y(), w2 = wv.z(), w3 = wv.w();
    float s = sycl::fma(e4m3_to_f32_fast((uint8_t) (w0 & 0xFFu)), x0.x(), 0.0f);
    s = sycl::fma(e4m3_to_f32_fast((uint8_t) ((w0 >> 8) & 0xFFu)), x0.y(), s);
    s = sycl::fma(e4m3_to_f32_fast((uint8_t) ((w0 >> 16) & 0xFFu)), x0.z(), s);
    s = sycl::fma(e4m3_to_f32_fast((uint8_t) (w0 >> 24)), x0.w(), s);
    s = sycl::fma(e4m3_to_f32_fast((uint8_t) (w1 & 0xFFu)), x1.x(), s);
    s = sycl::fma(e4m3_to_f32_fast((uint8_t) ((w1 >> 8) & 0xFFu)), x1.y(), s);
    s = sycl::fma(e4m3_to_f32_fast((uint8_t) ((w1 >> 16) & 0xFFu)), x1.z(), s);
    s = sycl::fma(e4m3_to_f32_fast((uint8_t) (w1 >> 24)), x1.w(), s);
    s = sycl::fma(e4m3_to_f32_fast((uint8_t) (w2 & 0xFFu)), x2.x(), s);
    s = sycl::fma(e4m3_to_f32_fast((uint8_t) ((w2 >> 8) & 0xFFu)), x2.y(), s);
    s = sycl::fma(e4m3_to_f32_fast((uint8_t) ((w2 >> 16) & 0xFFu)), x2.z(), s);
    s = sycl::fma(e4m3_to_f32_fast((uint8_t) (w2 >> 24)), x2.w(), s);
    s = sycl::fma(e4m3_to_f32_fast((uint8_t) (w3 & 0xFFu)), x3.x(), s);
    s = sycl::fma(e4m3_to_f32_fast((uint8_t) ((w3 >> 8) & 0xFFu)), x3.y(), s);
    s = sycl::fma(e4m3_to_f32_fast((uint8_t) ((w3 >> 16) & 0xFFu)), x3.z(), s);
    s = sycl::fma(e4m3_to_f32_fast((uint8_t) (w3 >> 24)), x3.w(), s);
    return s;
}

// Single-token vectorized register-only block-FP8 GEMV: R output rows per 32-lane sub-group (R divides 128 so all R
// rows share one 128x128 scale row), 128-bit weight (uint4) and activation (4 x float4) loads, 2x K-unroll, zero SLM,
// zero barriers.  Mode 0: store/accumulate/add_vec; Mode 1: y[r] *= sigmoid(sum).
template <int R, int MODE = 0>
sycl::event launch_fp8_gemv_t1_vec(sycl::queue& q, const float* x, const uint8_t* w_fp8, const float* w_scale, float* y,
                                   int64_t n, int64_t k, bool accumulate, const float* add_vec) {
    static_assert(128 % R == 0, "R must divide 128-row FP8 scale block");
    constexpr int NSG = 4, WG = NSG * WARP;
    const int64_t s_cols = (k + 127) / 128;
    const int64_t n_sg = (n + R - 1) / R;
    const int64_t n_wg = (n_sg + NSG - 1) / NSG;
    const int64_t k16 = k >> 4;
    return q.parallel_for(sycl::nd_range<1>((size_t) n_wg * WG, WG),
                          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const int64_t sg_id = (int64_t) it.get_group(0) * NSG + (int64_t) sg.get_group_linear_id();
        const int64_t row0 = sg_id * R;
        if (row0 >= n) return;
        const int lane = (int) sg.get_local_linear_id();
        const auto* xv = reinterpret_cast<const sycl::float4*>(x);
        const float* srow = w_scale + (row0 >> 7) * s_cols;
        const sycl::uint4* wr[R];
        for (int r = 0; r < R; ++r) {
            const int64_t rr = (row0 + r < n) ? (row0 + r) : row0;
            wr[r] = reinterpret_cast<const sycl::uint4*>(w_fp8 + (size_t) rr * (size_t) k);
        }
        float acc0[R], acc1[R];
        for (int r = 0; r < R; ++r) {
            acc0[r] = 0.0f;
            acc1[r] = 0.0f;
        }
        int64_t c16 = lane;
        for (; c16 + WARP < k16; c16 += (int64_t) WARP * 2) {
            {
                const float sca = srow[c16 >> 3];
                const sycl::float4 x0 = xv[4 * c16 + 0], x1 = xv[4 * c16 + 1];
                const sycl::float4 x2 = xv[4 * c16 + 2], x3 = xv[4 * c16 + 3];
                for (int r = 0; r < R; ++r)
                    acc0[r] = sycl::fma(fp8_vec16_dot(wr[r][c16], x0, x1, x2, x3), sca, acc0[r]);
            }
            {
                const int64_t c16b = c16 + WARP;
                const float scb = srow[c16b >> 3];
                const sycl::float4 x0 = xv[4 * c16b + 0], x1 = xv[4 * c16b + 1];
                const sycl::float4 x2 = xv[4 * c16b + 2], x3 = xv[4 * c16b + 3];
                for (int r = 0; r < R; ++r)
                    acc1[r] = sycl::fma(fp8_vec16_dot(wr[r][c16b], x0, x1, x2, x3), scb, acc1[r]);
            }
        }
        if (c16 < k16) {
            const float sca = srow[c16 >> 3];
            const sycl::float4 xa0 = xv[4 * c16 + 0], xa1 = xv[4 * c16 + 1];
            const sycl::float4 xa2 = xv[4 * c16 + 2], xa3 = xv[4 * c16 + 3];
            for (int r = 0; r < R; ++r) {
                acc0[r] = sycl::fma(fp8_vec16_dot(wr[r][c16], xa0, xa1, xa2, xa3), sca, acc0[r]);
            }
        }
        for (int r = 0; r < R; ++r) acc0[r] = sycl::reduce_over_group(sg, acc0[r] + acc1[r], sycl::plus<float>());
        if (lane == 0) {
            for (int r = 0; r < R; ++r) {
                if (row0 + r >= n) break;
                if constexpr (MODE == 1) {
                    y[row0 + r] *= sigmoid(acc0[r]);
                } else {
                    if (add_vec != nullptr) y[row0 + r] = acc0[r] + add_vec[row0 + r];
                    else if (accumulate) y[row0 + r] += acc0[r];
                    else y[row0 + r] = acc0[r];
                }
            }
        }
    });
}

template <int NT>
sycl::event launch_fp8_gemv(sycl::queue& q, const float* x, int64_t ldx, const uint8_t* w_fp8, const float* w_scale,
                            float* y, int64_t ldy, int64_t n, int64_t k, int nt, bool accumulate) {
    constexpr int NSG = 4, WG = NSG * WARP;
    const int64_t s_cols = (k + 127) / 128;
    const int64_t n_wg = (n + NSG - 1) / NSG;
    const bool wide16 = (k % 16 == 0);
    return q.parallel_for(sycl::nd_range<1>((size_t) n_wg * WG, WG),
                          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const int warp = (int) sg.get_group_linear_id();
        const int lane = (int) sg.get_local_linear_id();
        const int64_t r = (int64_t) it.get_group(0) * NSG + warp;
        if (r >= n) return;
        const uint8_t* wrow = w_fp8 + r * k;
        const float* srow = w_scale + (r >> 7) * s_cols;
        float acc[NT];
        for (int i = 0; i < NT; ++i) acc[i] = 0.0f;
        if (wide16) {
            const int64_t k16 = k / 16;
            const auto* wv = reinterpret_cast<const sycl::uint4*>(wrow);
            for (int64_t c16 = lane; c16 < k16; c16 += WARP) {
                const int64_t c = c16 * 16;
                const float sc = srow[c >> 7];
                const sycl::uint4 words = wv[c16];
                for (int i = 0; i < NT; ++i) {
                    if (i < nt) {
                        const auto* xi = reinterpret_cast<const sycl::float4*>(x + (int64_t) i * ldx + c);
                        acc[i] = sycl::fma(fp8_vec16_dot(words, xi[0], xi[1], xi[2], xi[3]), sc, acc[i]);
                    }
                }
            }
        } else {
            const int64_t k4 = k / 4;
            for (int64_t c4 = lane; c4 < k4; c4 += WARP) {
                const int64_t c = c4 * 4;
                const float sc = srow[c >> 7];
                uint32_t wd = 0;
                std::memcpy(&wd, wrow + c, 4);
                const float w0 = e4m3_to_f32_fast((uint8_t) (wd & 0xFFu));
                const float w1 = e4m3_to_f32_fast((uint8_t) ((wd >> 8) & 0xFFu));
                const float w2 = e4m3_to_f32_fast((uint8_t) ((wd >> 16) & 0xFFu));
                const float w3 = e4m3_to_f32_fast((uint8_t) (wd >> 24));
                for (int i = 0; i < NT; ++i) {
                    if (i < nt) {
                        const float* xi = x + (int64_t) i * ldx + c;
                        float bsum = sycl::fma(w0, xi[0], 0.0f);
                        bsum = sycl::fma(w1, xi[1], bsum);
                        bsum = sycl::fma(w2, xi[2], bsum);
                        bsum = sycl::fma(w3, xi[3], bsum);
                        acc[i] = sycl::fma(bsum, sc, acc[i]);
                    }
                }
            }
        }
        for (int i = 0; i < NT; ++i) {
            if (i < nt) {
                const float s = sycl::reduce_over_group(sg, acc[i], sycl::plus<float>());
                if (lane == 0) {
                    if (accumulate) y[(int64_t) i * ldy + r] += s;
                    else y[(int64_t) i * ldy + r] = s;
                }
            }
        }
    });
}

template <int R>
sycl::event launch_fp8_grouped_gemv_t1_vec(sycl::queue& q, const float* x, int64_t x_g_stride, const uint8_t* w_fp8,
                                           const float* w_scale, float* y, int64_t y_g_stride, int64_t groups,
                                           int64_t n_per_g, int64_t k) {
    static_assert(128 % R == 0, "R must divide 128-row scale block and n_per_g");
    constexpr int NSG = 4, WG = NSG * WARP;
    const int64_t s_cols = (k + 127) / 128;
    const int64_t total_rows = groups * n_per_g;
    const int64_t n_sg = total_rows / R;
    const int64_t n_wg = (n_sg + NSG - 1) / NSG;
    const int64_t k16 = k >> 4;
    return q.parallel_for(sycl::nd_range<1>((size_t) n_wg * WG, WG),
                          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const int64_t sg_id = (int64_t) it.get_group(0) * NSG + (int64_t) sg.get_group_linear_id();
        const int64_t gr0 = sg_id * R;
        if (gr0 >= total_rows) return;
        const int lane = (int) sg.get_local_linear_id();
        const int64_t g = gr0 / n_per_g;
        const int64_t r0 = gr0 % n_per_g;
        const float* srow = w_scale + (gr0 >> 7) * s_cols;
        const auto* xv = reinterpret_cast<const sycl::float4*>(x + g * x_g_stride);
        const sycl::uint4* wr[R];
        for (int r = 0; r < R; ++r) wr[r] = reinterpret_cast<const sycl::uint4*>(w_fp8 + (size_t) (gr0 + r) * (size_t) k);
        float acc0[R], acc1[R];
        for (int r = 0; r < R; ++r) {
            acc0[r] = 0.0f;
            acc1[r] = 0.0f;
        }
        int64_t c16 = lane;
        for (; c16 + WARP < k16; c16 += (int64_t) WARP * 2) {
            {
                const float sca = srow[c16 >> 3];
                const sycl::float4 x0 = xv[4 * c16 + 0], x1 = xv[4 * c16 + 1];
                const sycl::float4 x2 = xv[4 * c16 + 2], x3 = xv[4 * c16 + 3];
                for (int r = 0; r < R; ++r)
                    acc0[r] = sycl::fma(fp8_vec16_dot(wr[r][c16], x0, x1, x2, x3), sca, acc0[r]);
            }
            {
                const int64_t c16b = c16 + WARP;
                const float scb = srow[c16b >> 3];
                const sycl::float4 x0 = xv[4 * c16b + 0], x1 = xv[4 * c16b + 1];
                const sycl::float4 x2 = xv[4 * c16b + 2], x3 = xv[4 * c16b + 3];
                for (int r = 0; r < R; ++r)
                    acc1[r] = sycl::fma(fp8_vec16_dot(wr[r][c16b], x0, x1, x2, x3), scb, acc1[r]);
            }
        }
        if (c16 < k16) {
            const float sca = srow[c16 >> 3];
            const sycl::float4 xa0 = xv[4 * c16 + 0], xa1 = xv[4 * c16 + 1];
            const sycl::float4 xa2 = xv[4 * c16 + 2], xa3 = xv[4 * c16 + 3];
            for (int r = 0; r < R; ++r) {
                acc0[r] = sycl::fma(fp8_vec16_dot(wr[r][c16], xa0, xa1, xa2, xa3), sca, acc0[r]);
            }
        }
        for (int r = 0; r < R; ++r) acc0[r] = sycl::reduce_over_group(sg, acc0[r] + acc1[r], sycl::plus<float>());
        if (lane == 0) {
            float* yd = y + g * y_g_stride + r0;
            for (int r = 0; r < R; ++r) yd[r] = acc0[r];
        }
    });
}

template <int NT>
sycl::event launch_fp8_grouped_gemv(sycl::queue& q, const float* x, int64_t ldx, int64_t x_g_stride,
                                    const uint8_t* w_fp8, const float* w_scale, float* y, int64_t ldy,
                                    int64_t y_g_stride, int64_t groups, int64_t n_per_g, int64_t k, int nt) {
    constexpr int NSG = 4, WG = NSG * WARP;
    const int64_t s_cols = (k + 127) / 128;
    const int64_t total_rows = groups * n_per_g;
    const int64_t n_wg = (total_rows + NSG - 1) / NSG;
    const int64_t k16 = k / 16;
    return q.parallel_for(sycl::nd_range<1>((size_t) n_wg * WG, WG),
                          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const int warp = (int) sg.get_group_linear_id();
        const int lane = (int) sg.get_local_linear_id();
        const int64_t gr = (int64_t) it.get_group(0) * NSG + warp;
        if (gr >= total_rows) return;
        const int64_t g = gr / n_per_g;
        const int64_t r = gr % n_per_g;
        const auto* wv = reinterpret_cast<const sycl::uint4*>(w_fp8 + gr * k);
        const float* srow = w_scale + (gr >> 7) * s_cols;
        const float* xg = x + g * x_g_stride;
        float acc[NT];
        for (int i = 0; i < NT; ++i) acc[i] = 0.0f;
        for (int64_t c16 = lane; c16 < k16; c16 += WARP) {
            const int64_t c = c16 * 16;
            const float sc = srow[c >> 7];
            const sycl::uint4 words = wv[c16];
            for (int i = 0; i < NT; ++i) {
                if (i < nt) {
                    const auto* xi = reinterpret_cast<const sycl::float4*>(xg + (int64_t) i * ldx + c);
                    acc[i] = sycl::fma(fp8_vec16_dot(words, xi[0], xi[1], xi[2], xi[3]), sc, acc[i]);
                }
            }
        }
        for (int i = 0; i < NT; ++i) {
            if (i < nt) {
                const float s = sycl::reduce_over_group(sg, acc[i], sycl::plus<float>());
                if (lane == 0) y[(int64_t) i * ldy + g * y_g_stride + r] = s;
            }
        }
    });
}

template <int NT>
sycl::event launch_bf16_batched_gemv(sycl::queue& q, const float* x, int64_t ldx, int64_t x_b_stride,
                                     const uint16_t* w_bf16, float* y, int64_t ldy, int64_t y_b_stride, int64_t batches,
                                     int64_t n_per_b, int64_t k, int nt) {
    constexpr int NSG = 4, WG = NSG * WARP;
    const int64_t total_rows = batches * n_per_b;
    const int64_t n_wg = (total_rows + NSG - 1) / NSG;
    const int64_t k4 = k / 4;
    return q.parallel_for(sycl::nd_range<1>((size_t) n_wg * WG, WG),
                          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const int warp = (int) sg.get_group_linear_id();
        const int lane = (int) sg.get_local_linear_id();
        const int64_t br = (int64_t) it.get_group(0) * NSG + warp;
        if (br >= total_rows) return;
        const int64_t b = br / n_per_b;
        const int64_t r = br % n_per_b;
        const uint16_t* wrow = w_bf16 + br * k;
        const float* xb = x + b * x_b_stride;
        float acc[NT];
        for (int i = 0; i < NT; ++i) acc[i] = 0.0f;
        for (int64_t c4 = lane; c4 < k4; c4 += WARP) {
            const int64_t c = c4 * 4;
            uint32_t w01 = 0, w23 = 0;
            std::memcpy(&w01, wrow + c, 4);
            std::memcpy(&w23, wrow + c + 2, 4);
            const float f0 = f32_from_bf16((uint16_t) (w01 & 0xFFFFu));
            const float f1 = f32_from_bf16((uint16_t) (w01 >> 16));
            const float f2 = f32_from_bf16((uint16_t) (w23 & 0xFFFFu));
            const float f3 = f32_from_bf16((uint16_t) (w23 >> 16));
            for (int i = 0; i < NT; ++i) {
                if (i < nt) {
                    const float* xi = xb + (int64_t) i * ldx + c;
                    acc[i] = sycl::fma(f0, xi[0], acc[i]);
                    acc[i] = sycl::fma(f1, xi[1], acc[i]);
                    acc[i] = sycl::fma(f2, xi[2], acc[i]);
                    acc[i] = sycl::fma(f3, xi[3], acc[i]);
                }
            }
        }
        for (int i = 0; i < NT; ++i) {
            if (i < nt) {
                const float s = sycl::reduce_over_group(sg, acc[i], sycl::plus<float>());
                if (lane == 0) y[(int64_t) i * ldy + b * y_b_stride + r] = s;
            }
        }
    });
}

template <int NT>
sycl::event launch_mxfp4_situ_gemv(sycl::queue& q, const float* x, int64_t ldx, const uint8_t* w1_c,
                                   const uint8_t* w1_s, const uint8_t* w3_c, const uint8_t* w3_s, float* h_out,
                                   int64_t ldh, int64_t n, int64_t k, int nt, float beta, float linear_beta) {
    constexpr int WG = 128;
    const int64_t nb = k / 32;
    return q.parallel_for(sycl::nd_range<1>((size_t) n * WG, WG),
                          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
        const int64_t r = (int64_t) it.get_group(0);
        const int lid = (int) it.get_local_id(0);
        const auto g = it.get_group();
        const int half = lid & 1;
        const uint8_t* c1 = w1_c + r * (k / 2);
        const uint8_t* s1 = w1_s + r * nb;
        const uint8_t* c3 = w3_c + r * (k / 2);
        const uint8_t* s3 = w3_s + r * nb;
        float ag[NT], au[NT];
        for (int i = 0; i < NT; ++i) ag[i] = au[i] = 0.0f;
        for (int64_t blk = lid >> 1; blk < nb; blk += WG / 2) {
            const float sc1 = e8m0_dev(s1[blk]);
            const float sc3 = e8m0_dev(s3[blk]);
            const int64_t boff = blk * 16 + (int64_t) half * 8;
            const int64_t xoff = blk * 32 + (int64_t) half * 16;
            for (int i = 0; i < NT; ++i) {
                if (i < nt) {
                    const float* xp = x + (int64_t) i * ldx + xoff;
                    ag[i] = sycl::fma(mxfp4_dot16(c1 + boff, xp), sc1, ag[i]);
                    au[i] = sycl::fma(mxfp4_dot16(c3 + boff, xp), sc3, au[i]);
                }
            }
        }
        for (int i = 0; i < NT; ++i) {
            if (i < nt) {
                const float sg = sycl::reduce_over_group(g, ag[i], sycl::plus<float>());
                const float su = sycl::reduce_over_group(g, au[i], sycl::plus<float>());
                if (lid == 0) h_out[(int64_t) i * ldh + r] = situ_dev(sg, su, beta, linear_beta);
            }
        }
    });
}

template <int NT>
sycl::event launch_mxfp4_down_gemv(sycl::queue& q, const float* h, int64_t ldh, const uint8_t* w2_c,
                                   const uint8_t* w2_s, float* y_out, int64_t ldy, int64_t n, int64_t k, int nt,
                                   const float* weights, bool accumulate) {
    constexpr int WG = 128;
    const int64_t nb = k / 32;
    return q.parallel_for(sycl::nd_range<1>((size_t) n * WG, WG),
                          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
        const int64_t r = (int64_t) it.get_group(0);
        const int lid = (int) it.get_local_id(0);
        const auto g = it.get_group();
        const int half = lid & 1;
        const uint8_t* c2 = w2_c + r * (k / 2);
        const uint8_t* s2 = w2_s + r * nb;
        float acc[NT];
        for (int i = 0; i < NT; ++i) acc[i] = 0.0f;
        for (int64_t blk = lid >> 1; blk < nb; blk += WG / 2) {
            const float sc = e8m0_dev(s2[blk]);
            const int64_t boff = blk * 16 + (int64_t) half * 8;
            const int64_t xoff = blk * 32 + (int64_t) half * 16;
            for (int i = 0; i < NT; ++i) {
                if (i < nt) acc[i] = sycl::fma(mxfp4_dot16(c2 + boff, h + (int64_t) i * ldh + xoff), sc, acc[i]);
            }
        }
        for (int i = 0; i < NT; ++i) {
            if (i < nt) {
                float s = sycl::reduce_over_group(g, acc[i], sycl::plus<float>());
                if (lid == 0) {
                    if (weights != nullptr) s *= weights[i];
                    if (accumulate) y_out[(int64_t) i * ldy + r] += s;
                    else y_out[(int64_t) i * ldy + r] = s;
                }
            }
        }
    });
}

struct MoeDecodeArgs {
    uint64_t ptrs[16];
    float weights[16];
};

enum class KvFmt { f32, bf16, fp8 };

template <KvFmt Fmt, class RowT>
sycl::event launch_hca_attn_ring(sycl::queue& q, const float* qp, const RowT* win_ring, const RowT* chunk_rows,
                                 const RowT* comp, const float* sink, int64_t pos0, int64_t n_tokens, int n_heads,
                                 int window, int ratio, float scale, float* out, const int32_t* d_pos = nullptr) {
    constexpr int D = 512, NSG = 8, WG = NSG * WARP, PER = D / WARP;
    constexpr int64_t kRowStride = Fmt == KvFmt::fp8 ? 584 : D;
    const int H = n_heads;
    // MQA 8-head SLM-tiled path for prefill / multi-token windows: all NSG=8 sub-groups cooperatively load & dequantize
    // NSG KV rows into SLM once (16 KiB) and share them across NSG query heads, cutting KV bandwidth and FP8 dequant by 8x.
    const size_t local_mem = q.get_device().get_info<sycl::info::device::local_mem_size>();
    if (n_tokens >= 8 && (H % NSG) == 0 && local_mem >= (size_t) (NSG * D) * sizeof(float)) {
        const int64_t h_groups = H / NSG;
        return q.submit([&](sycl::handler& hd) {
            sycl::local_accessor<float, 1> s_k(sycl::range<1>((size_t) NSG * D), hd);
            hd.parallel_for(sycl::nd_range<1>((size_t) (n_tokens * h_groups) * WG, WG),
                            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
                const auto grp = it.get_group();
                const int64_t tg = (int64_t) it.get_group(0), t = tg / h_groups, hg = tg % h_groups;
                const sycl::sub_group sg = it.get_sub_group();
                const int warp = (int) sg.get_group_linear_id(), lane = (int) sg.get_local_linear_id();
                const int64_t h = hg * NSG + warp;
                const int64_t th = t * H + h;
                const int64_t base_pos = d_pos != nullptr ? (int64_t) d_pos[0] : pos0;
                const int64_t p = base_pos + t;
                const int64_t n_win = std::min<int64_t>(p + 1, window), first = p + 1 - n_win;
                const int64_t n_rows = n_win + (p + 1) / ratio;
                float qr[PER], acc[PER];
                for (int i = 0; i < PER; ++i) qr[i] = qp[th * D + (int64_t) lane * PER + i], acc[i] = 0.0f;
                float m = -INFINITY, l = 0.0f;
                for (int64_t j0 = 0; j0 < n_rows; j0 += NSG) {
                    const int64_t j = j0 + warp;
                    if (j < n_rows) {
                        const RowT* row = nullptr;
                        if (j < n_win) {
                            const int64_t q_pos = first + j;
                            row = q_pos < base_pos ? win_ring + (q_pos % window) * kRowStride
                                                   : chunk_rows + (q_pos - base_pos) * kRowStride;
                        } else {
                            row = comp + (j - n_win) * kRowStride;
                        }
                        float* dst = &s_k[(size_t) warp * D + (size_t) lane * PER];
                        if constexpr (Fmt == KvFmt::f32) {
                            const float* rp = row + (int64_t) lane * PER;
                            for (int i = 0; i < PER; ++i) dst[i] = rp[i];
                        } else if constexpr (Fmt == KvFmt::bf16) {
                            const uint16_t* rp = row + (int64_t) lane * PER;
                            for (int i = 0; i < PER; ++i) dst[i] = f32_from_bf16(rp[i]);
                        } else {
                            if (lane < 28) {
                                const float sc = e8m0_dev(row[576 + (lane >> 2)]);
                                uint32_t words[4];
                                std::memcpy(words, row + (int64_t) lane * PER, 16);
                                for (int u = 0; u < 4; ++u) {
                                    const uint32_t wd = words[u];
                                    dst[4 * u + 0] = e4m3_to_f32_fast((uint8_t) (wd & 0xFFu)) * sc;
                                    dst[4 * u + 1] = e4m3_to_f32_fast((uint8_t) ((wd >> 8) & 0xFFu)) * sc;
                                    dst[4 * u + 2] = e4m3_to_f32_fast((uint8_t) ((wd >> 16) & 0xFFu)) * sc;
                                    dst[4 * u + 3] = e4m3_to_f32_fast((uint8_t) (wd >> 24)) * sc;
                                }
                            } else {
                                const uint8_t* rp = row + 448 + (int64_t) (lane - 28) * PER * 2;
                                for (int64_t i = 0; i < PER; ++i) {
                                    uint16_t bits = 0;
                                    std::memcpy(&bits, rp + i * 2, 2);
                                    dst[i] = f32_from_bf16(bits);
                                }
                            }
                        }
                    }
                    sycl::group_barrier(grp);
                    const int lim = (int) std::min<int64_t>(NSG, n_rows - j0);
                    for (int k = 0; k < lim; ++k) {
                        const float* rp = &s_k[(size_t) k * D + (size_t) lane * PER];
                        float r[PER], d = 0.0f;
                        for (int i = 0; i < PER; ++i) r[i] = rp[i], d = sycl::fma(qr[i], r[i], d);
                        const float s = sycl::reduce_over_group(sg, d, sycl::plus<float>()) * scale;
                        const float mn = sycl::fmax(m, s), corr = sycl::exp(m - mn), e = sycl::exp(s - mn);
                        l = l * corr + e;
                        for (int i = 0; i < PER; ++i) acc[i] = acc[i] * corr + e * r[i];
                        m = mn;
                    }
                    sycl::group_barrier(grp);
                }
                const float mn = sycl::fmax(m, sink[h]);
                const float corr = sycl::exp(m - mn);
                const float denom = l * corr + sycl::exp(sink[h] - mn);
                const float inv = denom > 0.0f ? corr / denom : 0.0f;
                for (int i = 0; i < PER; ++i) out[th * D + (int64_t) lane * PER + i] = acc[i] * inv;
            });
        });
    }
    return q.submit([&](sycl::handler& hd) {
        sycl::local_accessor<float, 1> lm(sycl::range<1>(NSG), hd), ll(sycl::range<1>(NSG), hd),
            lacc(sycl::range<1>((size_t) NSG * D), hd);
        hd.parallel_for(sycl::nd_range<1>((size_t) (n_tokens * H) * WG, WG),
                        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
            const int64_t th = (int64_t) it.get_group(0), t = th / H, h = th % H;
            const sycl::sub_group sg = it.get_sub_group();
            const int warp = (int) sg.get_group_linear_id(), lane = (int) sg.get_local_linear_id();
            const int64_t base_pos = d_pos != nullptr ? (int64_t) d_pos[0] : pos0;
            const int64_t p = base_pos + t;
            const int64_t n_win = std::min<int64_t>(p + 1, window), first = p + 1 - n_win;
            const int64_t n_rows = n_win + (p + 1) / ratio;
            float qr[PER], acc[PER];
            for (int i = 0; i < PER; ++i) qr[i] = qp[th * D + (int64_t) lane * PER + i], acc[i] = 0.0f;
            float m = -INFINITY, l = 0.0f;
            for (int64_t j = warp; j < n_rows; j += NSG) {
                const RowT* row = nullptr;
                if (j < n_win) {
                    const int64_t q_pos = first + j;
                    row = q_pos < base_pos ? win_ring + (q_pos % window) * kRowStride
                                           : chunk_rows + (q_pos - base_pos) * kRowStride;
                } else {
                    row = comp + (j - n_win) * kRowStride;
                }
                float r[PER], d = 0.0f;
                if constexpr (Fmt == KvFmt::f32) {
                    const float* rp = row + (int64_t) lane * PER;
                    for (int i = 0; i < PER; ++i) r[i] = rp[i], d += qr[i] * r[i];
                } else if constexpr (Fmt == KvFmt::bf16) {
                    const uint16_t* rp = row + (int64_t) lane * PER;
                    for (int i = 0; i < PER; ++i) r[i] = f32_from_bf16(rp[i]), d += qr[i] * r[i];
                } else {
                    // 584B fp8_ds_mla: [0..448) 7x64 E4M3 (lanes 0..27), [448..576) 64 BF16 (lanes 28..31), [576..583) 7 UE8M0
                    if (lane < 28) {
                        const float sc = e8m0_dev(row[576 + (lane >> 2)]);
                        uint32_t words[4];
                        std::memcpy(words, row + (int64_t) lane * PER, 16);
                        for (int u = 0; u < 4; ++u) {
                            const uint32_t wd = words[u];
                            r[4 * u + 0] = e4m3_to_f32_fast((uint8_t) (wd & 0xFFu)) * sc;
                            r[4 * u + 1] = e4m3_to_f32_fast((uint8_t) ((wd >> 8) & 0xFFu)) * sc;
                            r[4 * u + 2] = e4m3_to_f32_fast((uint8_t) ((wd >> 16) & 0xFFu)) * sc;
                            r[4 * u + 3] = e4m3_to_f32_fast((uint8_t) (wd >> 24)) * sc;
                        }
                        for (int i = 0; i < PER; ++i) d = sycl::fma(qr[i], r[i], d);
                    } else {
                        const uint8_t* rp = row + 448 + (int64_t) (lane - 28) * PER * 2;
                        for (int64_t i = 0; i < PER; ++i) {
                            uint16_t bits = 0;
                            std::memcpy(&bits, rp + i * 2, 2);
                            r[i] = f32_from_bf16(bits);
                            d = sycl::fma(qr[i], r[i], d);
                        }
                    }
                }
                const float s = sycl::reduce_over_group(sg, d, sycl::plus<float>()) * scale;
                const float mn = sycl::fmax(m, s), corr = sycl::exp(m - mn), e = sycl::exp(s - mn);
                l = l * corr + e;
                for (int i = 0; i < PER; ++i) acc[i] = acc[i] * corr + e * r[i];
                m = mn;
            }
            join_runs<D, NSG>(it, m, l, acc, sink[h], &lm[0], &ll[0], &lacc[0], out + th * D);
        });
    });
}

template <KvFmt Fmt>
sycl::event launch_mla_attn_fmt(sycl::queue& q, const float* q_lat, const float* q_pe, const void* kv_a,
                                const void* kv_b, const int32_t* ids, int64_t cap, const float* sink, int n_heads,
                                float scale, int64_t n_tokens, float* out) {
    constexpr int L = 512, R = 64, NSG = 8, WG = NSG * WARP, PER = L / WARP, PR = R / WARP;
    const int H = n_heads;
    const auto* lat_bf16 = static_cast<const uint16_t*>(kv_a);
    const auto* pe_bf16 = static_cast<const uint16_t*>(kv_b);
    const auto* kv_656 = static_cast<const uint8_t*>(kv_a);
    // MQA 16-head FP32-SLM-tiled path for prefill / multi-token windows (38 KiB SLM): halves KV bandwidth and FP8
    // dequant work compared to the 8-head path while keeping exact FP32 KV values and identical register pressure.
    const size_t local_mem = q.get_device().get_info<sycl::info::device::local_mem_size>();
    const size_t max_wg = q.get_device().get_info<sycl::info::device::max_work_group_size>();
    constexpr int NSG16 = 16, WG16 = NSG16 * WARP;
    const size_t slm16 = (size_t) NSG16 * (L + R) * sizeof(float) + (size_t) NSG16 * sizeof(int32_t);
    if (n_tokens >= 8 && (H % NSG16) == 0 && max_wg >= (size_t) WG16 && local_mem >= slm16) {
        const int64_t h_groups = H / NSG16;
        return q.submit([&](sycl::handler& hd) {
            sycl::local_accessor<float, 1> s_lat(sycl::range<1>((size_t) NSG16 * L), hd),
                s_pe(sycl::range<1>((size_t) NSG16 * R), hd);
            sycl::local_accessor<int32_t, 1> s_valid(sycl::range<1>(NSG16), hd);
            hd.parallel_for(sycl::nd_range<1>((size_t) (n_tokens * h_groups) * WG16, WG16),
                            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
                const auto grp = it.get_group();
                const int64_t tg = (int64_t) it.get_group(0), t = tg / h_groups, hg = tg % h_groups;
                const sycl::sub_group sg = it.get_sub_group();
                const int warp = (int) sg.get_group_linear_id(), lane = (int) sg.get_local_linear_id();
                const int64_t h = hg * NSG16 + warp;
                const int64_t th = t * H + h;
                float ql[PER], qp[PR], acc[PER];
                for (int i = 0; i < PER; ++i) ql[i] = q_lat[th * L + (int64_t) lane * PER + i], acc[i] = 0.0f;
                for (int i = 0; i < PR; ++i) qp[i] = q_pe[th * R + (int64_t) lane * PR + i];
                float m = -INFINITY, l = 0.0f;
                for (int64_t j0 = 0; j0 < cap; j0 += NSG16) {
                    if (ids[t * cap + j0] < 0) break;
                    const int32_t c = (j0 + warp < cap) ? ids[t * cap + j0 + warp] : -1;
                    if (lane == 0) s_valid[warp] = c >= 0 ? 1 : 0;
                    if (c >= 0) {
                        float* dst_l = &s_lat[(size_t) warp * L + (size_t) lane * PER];
                        float* dst_p = &s_pe[(size_t) warp * R + (size_t) lane * PR];
                        if constexpr (Fmt == KvFmt::bf16) {
                            const uint16_t* row = lat_bf16 + (int64_t) c * L + (int64_t) lane * PER;
                            const uint16_t* rp = pe_bf16 + (int64_t) c * R + (int64_t) lane * PR;
                            for (int i = 0; i < PER; ++i) dst_l[i] = f32_from_bf16(row[i]);
                            for (int i = 0; i < PR; ++i) dst_p[i] = f32_from_bf16(rp[i]);
                        } else {
                            const uint8_t* row = kv_656 + (int64_t) c * 656;
                            float sc = 0.0f;
                            std::memcpy(&sc, row + 512 + (int64_t) (lane >> 3) * 4, 4);
                            uint32_t words[4];
                            std::memcpy(words, row + (int64_t) lane * PER, 16);
                            for (int u = 0; u < 4; ++u) {
                                const uint32_t wd = words[u];
                                dst_l[4 * u + 0] = e4m3_to_f32_fast((uint8_t) (wd & 0xFFu)) * sc;
                                dst_l[4 * u + 1] = e4m3_to_f32_fast((uint8_t) ((wd >> 8) & 0xFFu)) * sc;
                                dst_l[4 * u + 2] = e4m3_to_f32_fast((uint8_t) ((wd >> 16) & 0xFFu)) * sc;
                                dst_l[4 * u + 3] = e4m3_to_f32_fast((uint8_t) (wd >> 24)) * sc;
                            }
                            const uint8_t* rp = row + 528 + (int64_t) lane * PR * 2;
                            for (int64_t i = 0; i < PR; ++i) {
                                uint16_t bits = 0;
                                std::memcpy(&bits, rp + i * 2, 2);
                                dst_p[i] = f32_from_bf16(bits);
                            }
                        }
                    }
                    sycl::group_barrier(grp);
                    for (int k = 0; k < NSG16; ++k) {
                        if (!s_valid[k]) break;
                        const float* rl = &s_lat[(size_t) k * L + (size_t) lane * PER];
                        const float* rp = &s_pe[(size_t) k * R + (size_t) lane * PR];
                        float r[PER], d = 0.0f;
                        for (int i = 0; i < PER; ++i) r[i] = rl[i], d = sycl::fma(ql[i], r[i], d);
                        for (int i = 0; i < PR; ++i) d = sycl::fma(qp[i], rp[i], d);
                        const float s = sycl::reduce_over_group(sg, d, sycl::plus<float>()) * scale;
                        const float mn = sycl::fmax(m, s), corr = sycl::exp(m - mn), e = sycl::exp(s - mn);
                        l = l * corr + e;
                        for (int i = 0; i < PER; ++i) acc[i] = acc[i] * corr + e * r[i];
                        m = mn;
                    }
                    sycl::group_barrier(grp);
                }
                const float mn = sycl::fmax(m, sink[h]);
                const float corr = sycl::exp(m - mn);
                const float denom = l * corr + sycl::exp(sink[h] - mn);
                const float inv = denom > 0.0f ? corr / denom : 0.0f;
                for (int i = 0; i < PER; ++i) out[th * L + (int64_t) lane * PER + i] = acc[i] * inv;
            });
        });
    }
    // MQA 8-head SLM-tiled path fallback for devices with smaller max work-group size.
    if (n_tokens >= 8 && (H % NSG) == 0 && local_mem >= (size_t) (NSG * (L + R) + NSG) * sizeof(float)) {
        const int64_t h_groups = H / NSG;
        return q.submit([&](sycl::handler& hd) {
            sycl::local_accessor<float, 1> s_lat(sycl::range<1>((size_t) NSG * L), hd),
                s_pe(sycl::range<1>((size_t) NSG * R), hd);
            sycl::local_accessor<int32_t, 1> s_valid(sycl::range<1>(NSG), hd);
            hd.parallel_for(sycl::nd_range<1>((size_t) (n_tokens * h_groups) * WG, WG),
                            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
                const auto grp = it.get_group();
                const int64_t tg = (int64_t) it.get_group(0), t = tg / h_groups, hg = tg % h_groups;
                const sycl::sub_group sg = it.get_sub_group();
                const int warp = (int) sg.get_group_linear_id(), lane = (int) sg.get_local_linear_id();
                const int64_t h = hg * NSG + warp;
                const int64_t th = t * H + h;
                float ql[PER], qp[PR], acc[PER];
                for (int i = 0; i < PER; ++i) ql[i] = q_lat[th * L + (int64_t) lane * PER + i], acc[i] = 0.0f;
                for (int i = 0; i < PR; ++i) qp[i] = q_pe[th * R + (int64_t) lane * PR + i];
                float m = -INFINITY, l = 0.0f;
                for (int64_t j0 = 0; j0 < cap; j0 += NSG) {
                    if (ids[t * cap + j0] < 0) break;   // valid ids precede -1 padding (ernie5_5_dsa_ids)
                    const int32_t c = (j0 + warp < cap) ? ids[t * cap + j0 + warp] : -1;
                    if (lane == 0) s_valid[warp] = c >= 0 ? 1 : 0;
                    if (c >= 0) {
                        float* dst_l = &s_lat[(size_t) warp * L + (size_t) lane * PER];
                        float* dst_p = &s_pe[(size_t) warp * R + (size_t) lane * PR];
                        if constexpr (Fmt == KvFmt::bf16) {
                            const uint16_t* row = lat_bf16 + (int64_t) c * L + (int64_t) lane * PER;
                            const uint16_t* rp = pe_bf16 + (int64_t) c * R + (int64_t) lane * PR;
                            for (int i = 0; i < PER; ++i) dst_l[i] = f32_from_bf16(row[i]);
                            for (int i = 0; i < PR; ++i) dst_p[i] = f32_from_bf16(rp[i]);
                        } else {
                            const uint8_t* row = kv_656 + (int64_t) c * 656;
                            float sc = 0.0f;
                            std::memcpy(&sc, row + 512 + (int64_t) (lane >> 3) * 4, 4);
                            uint32_t words[4];
                            std::memcpy(words, row + (int64_t) lane * PER, 16);
                            for (int u = 0; u < 4; ++u) {
                                const uint32_t wd = words[u];
                                dst_l[4 * u + 0] = e4m3_to_f32_fast((uint8_t) (wd & 0xFFu)) * sc;
                                dst_l[4 * u + 1] = e4m3_to_f32_fast((uint8_t) ((wd >> 8) & 0xFFu)) * sc;
                                dst_l[4 * u + 2] = e4m3_to_f32_fast((uint8_t) ((wd >> 16) & 0xFFu)) * sc;
                                dst_l[4 * u + 3] = e4m3_to_f32_fast((uint8_t) (wd >> 24)) * sc;
                            }
                            const uint8_t* rp = row + 528 + (int64_t) lane * PR * 2;
                            for (int64_t i = 0; i < PR; ++i) {
                                uint16_t bits = 0;
                                std::memcpy(&bits, rp + i * 2, 2);
                                dst_p[i] = f32_from_bf16(bits);
                            }
                        }
                    }
                    sycl::group_barrier(grp);
                    for (int k = 0; k < NSG; ++k) {
                        if (!s_valid[k]) break;
                        const float* rl = &s_lat[(size_t) k * L + (size_t) lane * PER];
                        const float* rp = &s_pe[(size_t) k * R + (size_t) lane * PR];
                        float r[PER], d = 0.0f;
                        for (int i = 0; i < PER; ++i) r[i] = rl[i], d = sycl::fma(ql[i], r[i], d);
                        for (int i = 0; i < PR; ++i) d = sycl::fma(qp[i], rp[i], d);
                        const float s = sycl::reduce_over_group(sg, d, sycl::plus<float>()) * scale;
                        const float mn = sycl::fmax(m, s), corr = sycl::exp(m - mn), e = sycl::exp(s - mn);
                        l = l * corr + e;
                        for (int i = 0; i < PER; ++i) acc[i] = acc[i] * corr + e * r[i];
                        m = mn;
                    }
                    sycl::group_barrier(grp);
                }
                const float mn = sycl::fmax(m, sink[h]);
                const float corr = sycl::exp(m - mn);
                const float denom = l * corr + sycl::exp(sink[h] - mn);
                const float inv = denom > 0.0f ? corr / denom : 0.0f;
                for (int i = 0; i < PER; ++i) out[th * L + (int64_t) lane * PER + i] = acc[i] * inv;
            });
        });
    }
    return q.submit([&](sycl::handler& hd) {
        sycl::local_accessor<float, 1> lm(sycl::range<1>(NSG), hd), ll(sycl::range<1>(NSG), hd),
            lacc(sycl::range<1>((size_t) NSG * L), hd);
        hd.parallel_for(sycl::nd_range<1>((size_t) (n_tokens * H) * WG, WG),
                        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
            const int64_t th = (int64_t) it.get_group(0), t = th / H, h = th % H;
            const sycl::sub_group sg = it.get_sub_group();
            const int warp = (int) sg.get_group_linear_id(), lane = (int) sg.get_local_linear_id();
            float ql[PER], qp[PR], acc[PER];
            for (int i = 0; i < PER; ++i) ql[i] = q_lat[th * L + (int64_t) lane * PER + i], acc[i] = 0.0f;
            for (int i = 0; i < PR; ++i) qp[i] = q_pe[th * R + (int64_t) lane * PR + i];
            float m = -INFINITY, l = 0.0f;
            for (int64_t j = warp; j < cap; j += NSG) {
                const int32_t c = ids[t * cap + j];
                if (c < 0) break;   // valid ids precede -1 padding (ernie5_5_dsa_ids)
                float r[PER], d = 0.0f;
                if constexpr (Fmt == KvFmt::bf16) {
                    const uint16_t* row = lat_bf16 + (int64_t) c * L + (int64_t) lane * PER;
                    const uint16_t* rp = pe_bf16 + (int64_t) c * R + (int64_t) lane * PR;
                    for (int i = 0; i < PER; ++i) r[i] = f32_from_bf16(row[i]), d += ql[i] * r[i];
                    for (int i = 0; i < PR; ++i) d += qp[i] * f32_from_bf16(rp[i]);
                } else {
                    // 656B fp8_ds_mla: [0..512) 4x128 E4M3, [512..528) 4 F32 scales, [528..656) 64 BF16 k_pe
                    const uint8_t* row = kv_656 + (int64_t) c * 656;
                    float sc = 0.0f;
                    std::memcpy(&sc, row + 512 + (int64_t) (lane >> 3) * 4, 4);
                    uint32_t words[4];
                    std::memcpy(words, row + (int64_t) lane * PER, 16);
                    for (int u = 0; u < 4; ++u) {
                        const uint32_t wd = words[u];
                        r[4 * u + 0] = e4m3_to_f32_fast((uint8_t) (wd & 0xFFu)) * sc;
                        r[4 * u + 1] = e4m3_to_f32_fast((uint8_t) ((wd >> 8) & 0xFFu)) * sc;
                        r[4 * u + 2] = e4m3_to_f32_fast((uint8_t) ((wd >> 16) & 0xFFu)) * sc;
                        r[4 * u + 3] = e4m3_to_f32_fast((uint8_t) (wd >> 24)) * sc;
                    }
                    for (int i = 0; i < PER; ++i) d = sycl::fma(ql[i], r[i], d);
                    const uint8_t* rp = row + 528 + (int64_t) lane * PR * 2;
                    for (int64_t i = 0; i < PR; ++i) {
                        uint16_t bits = 0;
                        std::memcpy(&bits, rp + i * 2, 2);
                        d = sycl::fma(qp[i], f32_from_bf16(bits), d);
                    }
                }
                const float s = sycl::reduce_over_group(sg, d, sycl::plus<float>()) * scale;
                const float mn = sycl::fmax(m, s), corr = sycl::exp(m - mn), e = sycl::exp(s - mn);
                l = l * corr + e;
                for (int i = 0; i < PER; ++i) acc[i] = acc[i] * corr + e * r[i];
                m = mn;
            }
            join_runs<L, NSG>(it, m, l, acc, sink[h], &lm[0], &ll[0], &lacc[0], out + th * L);
        });
    });
}

}  // namespace

void ernie5_5_fp8_gemv(const float* x, int64_t ldx, const uint8_t* w_fp8, const float* w_scale, float* y, int64_t ldy,
                       int64_t n, int64_t k, int64_t t, void* stream, bool accumulate, const float* add_vec) {
    if (t <= 0 || n <= 0 || k <= 0) return;
    if (k % 4 != 0) throw core::DeviceError("ernie5_5_fp8_gemv: k " + std::to_string(k) + " not multiple of 4");
    auto& q = queue_for(stream);
    if (t == 1 && k % 16 == 0 && ((((uintptr_t) x) | ((uintptr_t) w_fp8)) & 15u) == 0u) {
        const sycl::event ev = (n >= 2048)
                                   ? launch_fp8_gemv_t1_vec<4, 0>(q, x, w_fp8, w_scale, y, n, k, accumulate, add_vec)
                                   : launch_fp8_gemv_t1_vec<2, 0>(q, x, w_fp8, w_scale, y, n, k, accumulate, add_vec);
        sync_if_needed(stream, ev, "ernie5_5_fp8_gemv");
        return;
    }
    for (int64_t t0 = 0; t0 < t; t0 += 8) {
        const int nt = (int) std::min<int64_t>(8, t - t0);
        const float* x0 = x + t0 * ldx;
        float* y0 = y + t0 * ldy;
        sycl::event ev;
        if (nt == 1) ev = launch_fp8_gemv<1>(q, x0, ldx, w_fp8, w_scale, y0, ldy, n, k, nt, accumulate);
        else if (nt <= 2) ev = launch_fp8_gemv<2>(q, x0, ldx, w_fp8, w_scale, y0, ldy, n, k, nt, accumulate);
        else if (nt <= 4) ev = launch_fp8_gemv<4>(q, x0, ldx, w_fp8, w_scale, y0, ldy, n, k, nt, accumulate);
        else ev = launch_fp8_gemv<8>(q, x0, ldx, w_fp8, w_scale, y0, ldy, n, k, nt, accumulate);
        sync_if_needed(stream, ev, "ernie5_5_fp8_gemv");
    }
    if (add_vec != nullptr && t == 1) {
        const auto ev_add = q.parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) { y[id[0]] += add_vec[id[0]]; });
        sync_if_needed(stream, ev_add, "ernie5_5_fp8_gemv_add");
    }
}

void ernie5_5_fp8_situ_gemv(const float* x, const uint8_t* w1_fp8, const float* w1_scale, const uint8_t* w3_fp8,
                            const float* w3_scale, float* out, int64_t n, int64_t k, float beta, float linear_beta,
                            void* stream) {
    if (n <= 0 || k <= 0) return;
    if (k % 16 != 0) throw core::DeviceError("ernie5_5_fp8_situ_gemv: k " + std::to_string(k) + " not multiple of 16");
    auto& q = queue_for(stream);
    constexpr int R = 2, NSG = 4, WG = NSG * WARP;
    const int64_t s_cols = (k + 127) / 128;
    const int64_t n_sg = (n + R - 1) / R;
    const int64_t n_wg = (n_sg + NSG - 1) / NSG;
    const int64_t k16 = k >> 4;
    const auto ev = q.parallel_for(sycl::nd_range<1>((size_t) n_wg * WG, WG),
                                   [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const int64_t sg_id = (int64_t) it.get_group(0) * NSG + (int64_t) sg.get_group_linear_id();
        const int64_t row0 = sg_id * R;
        if (row0 >= n) return;
        const int lane = (int) sg.get_local_linear_id();
        const auto* xv = reinterpret_cast<const sycl::float4*>(x);
        const float* s1 = w1_scale + (row0 >> 7) * s_cols;
        const float* s3 = w3_scale + (row0 >> 7) * s_cols;
        const sycl::uint4* g_wr[R];
        const sycl::uint4* u_wr[R];
        for (int r = 0; r < R; ++r) {
            const int64_t rr = (row0 + r < n) ? (row0 + r) : row0;
            g_wr[r] = reinterpret_cast<const sycl::uint4*>(w1_fp8 + (size_t) rr * (size_t) k);
            u_wr[r] = reinterpret_cast<const sycl::uint4*>(w3_fp8 + (size_t) rr * (size_t) k);
        }
        float ag0[R], ag1[R], au0[R], au1[R];
        for (int r = 0; r < R; ++r) ag0[r] = ag1[r] = au0[r] = au1[r] = 0.0f;
        int64_t c16 = lane;
        for (; c16 + WARP < k16; c16 += (int64_t) WARP * 2) {
            {
                const int64_t sb_a = c16 >> 3;
                const float gsa = s1[sb_a], usa = s3[sb_a];
                const sycl::float4 x0 = xv[4 * c16 + 0], x1 = xv[4 * c16 + 1];
                const sycl::float4 x2 = xv[4 * c16 + 2], x3 = xv[4 * c16 + 3];
                for (int r = 0; r < R; ++r) {
                    ag0[r] = sycl::fma(fp8_vec16_dot(g_wr[r][c16], x0, x1, x2, x3), gsa, ag0[r]);
                    au0[r] = sycl::fma(fp8_vec16_dot(u_wr[r][c16], x0, x1, x2, x3), usa, au0[r]);
                }
            }
            {
                const int64_t c16b = c16 + WARP;
                const int64_t sb_b = c16b >> 3;
                const float gsb = s1[sb_b], usb = s3[sb_b];
                const sycl::float4 x0 = xv[4 * c16b + 0], x1 = xv[4 * c16b + 1];
                const sycl::float4 x2 = xv[4 * c16b + 2], x3 = xv[4 * c16b + 3];
                for (int r = 0; r < R; ++r) {
                    ag1[r] = sycl::fma(fp8_vec16_dot(g_wr[r][c16b], x0, x1, x2, x3), gsb, ag1[r]);
                    au1[r] = sycl::fma(fp8_vec16_dot(u_wr[r][c16b], x0, x1, x2, x3), usb, au1[r]);
                }
            }
        }
        if (c16 < k16) {
            const int64_t sb_a = c16 >> 3;
            const float gsa = s1[sb_a], usa = s3[sb_a];
            const sycl::float4 xa0 = xv[4 * c16 + 0], xa1 = xv[4 * c16 + 1];
            const sycl::float4 xa2 = xv[4 * c16 + 2], xa3 = xv[4 * c16 + 3];
            for (int r = 0; r < R; ++r) {
                ag0[r] = sycl::fma(fp8_vec16_dot(g_wr[r][c16], xa0, xa1, xa2, xa3), gsa, ag0[r]);
                au0[r] = sycl::fma(fp8_vec16_dot(u_wr[r][c16], xa0, xa1, xa2, xa3), usa, au0[r]);
            }
        }
        for (int r = 0; r < R; ++r) {
            const float g_sum = sycl::reduce_over_group(sg, ag0[r] + ag1[r], sycl::plus<float>());
            const float u_sum = sycl::reduce_over_group(sg, au0[r] + au1[r], sycl::plus<float>());
            if (lane == 0 && row0 + r < n) out[row0 + r] = situ_dev(g_sum, u_sum, beta, linear_beta);
        }
    });
    sync_if_needed(stream, ev, "ernie5_5_fp8_situ_gemv");
}

void ernie5_5_fp8_gemv_sigmoid_mul(const float* x, const uint8_t* w_fp8, const float* w_scale, float* y_inout,
                                   int64_t n, int64_t k, void* stream) {
    if (n <= 0 || k <= 0) return;
    if (k % 16 != 0)
        throw core::DeviceError("ernie5_5_fp8_gemv_sigmoid_mul: k " + std::to_string(k) + " not multiple of 16");
    auto& q = queue_for(stream);
    const sycl::event ev = (n >= 2048)
                               ? launch_fp8_gemv_t1_vec<4, 1>(q, x, w_fp8, w_scale, y_inout, n, k, false, nullptr)
                               : launch_fp8_gemv_t1_vec<2, 1>(q, x, w_fp8, w_scale, y_inout, n, k, false, nullptr);
    sync_if_needed(stream, ev, "ernie5_5_fp8_gemv_sigmoid_mul");
}

void ernie5_5_hc_pre_rms_t1(const float* hs, const float* hc_fn, const float* scale, const float* base,
                            const float* norm_w, float rms_eps, float hc_eps, int iters, float* partials_buf,
                            float* y_out, float* x_out, float* post_out, float* comb_out, int64_t n_embd,
                            void* stream) {
    if (n_embd <= 0 || n_embd % 128 != 0 || iters < 1)
        throw core::DeviceError("ernie5_5_hc_pre_rms_t1: invalid geometry");
    constexpr int HC = 4, MIX = 24, K_SPLITS = 32, NSG = 8, WG = NSG * WARP, TILE = 512;
    const int64_t K_tot = HC * n_embd;
    const int64_t chunk = K_tot / K_SPLITS;   // multiple of 16 (512 for n_embd=4096)
    auto& q = queue_for(stream);

    // Pass 1: 32-way split-K F32 GEMV for mixes[24] + hs sum-of-squares, saturating all Xe cores with 128-bit loads.
    const auto ev1 = q.submit([&](sycl::handler& hd) {
        sycl::local_accessor<float, 1> s_hs(sycl::range<1>(TILE), hd);
        hd.parallel_for(sycl::nd_range<1>((size_t) K_SPLITS * WG, WG),
                        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
            const auto grp = it.get_group();
            const sycl::sub_group sg = it.get_sub_group();
            const int lid = (int) it.get_local_id(0);
            const int warp = (int) sg.get_group_linear_id();
            const int lane = (int) sg.get_local_linear_id();
            const int64_t sp = (int64_t) it.get_group(0);
            const int64_t k_beg = sp * chunk;
            const int64_t k_end = k_beg + chunk;
            const int r0 = warp * 3;
            const float* w0 = hc_fn + (size_t) r0 * (size_t) K_tot;
            const float* w1 = hc_fn + (size_t) (r0 + 1) * (size_t) K_tot;
            const float* w2 = hc_fn + (size_t) (r0 + 2) * (size_t) K_tot;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, ss = 0.0f;
            for (int64_t kb = k_beg; kb < k_end; kb += TILE) {
                const int64_t lim = std::min<int64_t>(TILE, k_end - kb);
                const int64_t lim4 = lim >> 2;
                if (lid < lim4) {
                    const sycl::float4 v = reinterpret_cast<const sycl::float4*>(hs + kb)[lid];
                    s_hs[(size_t) lid * 4 + 0] = v.x();
                    s_hs[(size_t) lid * 4 + 1] = v.y();
                    s_hs[(size_t) lid * 4 + 2] = v.z();
                    s_hs[(size_t) lid * 4 + 3] = v.w();
                    ss = sycl::fma(v.x(), v.x(), ss);
                    ss = sycl::fma(v.y(), v.y(), ss);
                    ss = sycl::fma(v.z(), v.z(), ss);
                    ss = sycl::fma(v.w(), v.w(), ss);
                }
                sycl::group_barrier(grp);
                const auto* w0v = reinterpret_cast<const sycl::float4*>(w0 + kb);
                const auto* w1v = reinterpret_cast<const sycl::float4*>(w1 + kb);
                const auto* w2v = reinterpret_cast<const sycl::float4*>(w2 + kb);
                for (int64_t i4 = lane; i4 < lim4; i4 += WARP) {
                    const float h0 = s_hs[(size_t) i4 * 4 + 0];
                    const float h1 = s_hs[(size_t) i4 * 4 + 1];
                    const float h2 = s_hs[(size_t) i4 * 4 + 2];
                    const float h3 = s_hs[(size_t) i4 * 4 + 3];
                    const sycl::float4 m0 = w0v[i4];
                    const sycl::float4 m1 = w1v[i4];
                    const sycl::float4 m2 = w2v[i4];
                    a0 = sycl::fma(m0.x(), h0, a0);
                    a0 = sycl::fma(m0.y(), h1, a0);
                    a0 = sycl::fma(m0.z(), h2, a0);
                    a0 = sycl::fma(m0.w(), h3, a0);
                    a1 = sycl::fma(m1.x(), h0, a1);
                    a1 = sycl::fma(m1.y(), h1, a1);
                    a1 = sycl::fma(m1.z(), h2, a1);
                    a1 = sycl::fma(m1.w(), h3, a1);
                    a2 = sycl::fma(m2.x(), h0, a2);
                    a2 = sycl::fma(m2.y(), h1, a2);
                    a2 = sycl::fma(m2.z(), h2, a2);
                    a2 = sycl::fma(m2.w(), h3, a2);
                }
                sycl::group_barrier(grp);
            }
            a0 = sycl::reduce_over_group(sg, a0, sycl::plus<float>());
            a1 = sycl::reduce_over_group(sg, a1, sycl::plus<float>());
            a2 = sycl::reduce_over_group(sg, a2, sycl::plus<float>());
            const float ss_wg = sycl::reduce_over_group(grp, ss, sycl::plus<float>());
            if (lane == 0) {
                partials_buf[sp * 32 + r0 + 0] = a0;
                partials_buf[sp * 32 + r0 + 1] = a1;
                partials_buf[sp * 32 + r0 + 2] = a2;
                if (warp == 0) partials_buf[sp * 32 + MIX] = ss_wg;
            }
        });
    });
    sync_if_needed(stream, ev1, "ernie5_5_hc_pre_rms_p1");

    // Pass 2: sub-group-parallel Sinkhorn (16 lanes in registers) + fused pre-mix y + RMSNorm into x_out.
    const auto ev2 = q.submit([&](sycl::handler& hd) {
        sycl::local_accessor<float, 1> pre_l(sycl::range<1>(HC), hd);
        hd.parallel_for(sycl::nd_range<1>(WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
            const auto grp = it.get_group();
            const sycl::sub_group sg = it.get_sub_group();
            const int lid = (int) it.get_local_id(0);
            const int warp = (int) sg.get_group_linear_id();
            const int lane = (int) sg.get_local_linear_id();
            if (warp == 0) {
                float sum = 0.0f;
                if (lane <= MIX) {
                    for (int sp = 0; sp < K_SPLITS; ++sp) sum += partials_buf[sp * 32 + lane];
                }
                const float ss_hs = sycl::group_broadcast(sg, sum, MIX);
                const float inv = 1.0f / (sycl::sqrt(ss_hs / (float) K_tot) + rms_eps);
                const float mv = sum * inv;
                if (lane < HC) pre_l[lane] = sigmoid(mv * scale[0] + base[lane]) + hc_eps;
                const float m_post = sycl::select_from_group(sg, mv, (uint32_t) (HC + (lane & 3)));
                if (lane < HC) post_out[lane] = 2.0f * sigmoid(m_post * scale[1] + base[HC + lane]);
                // 16-lane parallel Sinkhorn for 4x4 comb (idx = dst + 4 * src = lane for lane < 16)
                const uint32_t c_idx = (uint32_t) (lane & 15);
                float c = sycl::select_from_group(sg, mv, 2u * HC + c_idx) * scale[2] + base[2 * HC + c_idx];
                float mx = sycl::fmax(c, sycl::permute_group_by_xor(sg, c, 1));
                mx = sycl::fmax(mx, sycl::permute_group_by_xor(sg, mx, 2));
                c = sycl::exp(c - mx);
                float rsum = c + sycl::permute_group_by_xor(sg, c, 1);
                rsum += sycl::permute_group_by_xor(sg, rsum, 2);
                c = c / rsum + hc_eps;
                float csum = c + sycl::permute_group_by_xor(sg, c, 4);
                csum += sycl::permute_group_by_xor(sg, csum, 8);
                c /= (csum + hc_eps);
                for (int r = 1; r < iters; ++r) {
                    float rs = c + sycl::permute_group_by_xor(sg, c, 1);
                    rs += sycl::permute_group_by_xor(sg, rs, 2);
                    c /= (rs + hc_eps);
                    float cs = c + sycl::permute_group_by_xor(sg, c, 4);
                    cs += sycl::permute_group_by_xor(sg, cs, 8);
                    c /= (cs + hc_eps);
                }
                if (lane < HC * HC) comb_out[lane] = c;
            }
            sycl::group_barrier(grp);
            const float p0 = pre_l[0], p1 = pre_l[1], p2 = pre_l[2], p3 = pre_l[3];
            // Pointer increments per stream (avoid xt[2*N]/xt[3*N] IGC Xe2 addressing bug, see glm5.cpp).
            const int64_t n4 = n_embd >> 2;
            const auto* s0 = reinterpret_cast<const sycl::float4*>(hs);
            const auto* s1 = s0 + n4;
            const auto* s2 = s1 + n4;
            const auto* s3 = s2 + n4;
            auto* yv = reinterpret_cast<sycl::float4*>(y_out);
            auto* xv = reinterpret_cast<sycl::float4*>(x_out);
            const auto* nw = reinterpret_cast<const sycl::float4*>(norm_w);
            float ss_y = 0.0f;
            if (n4 <= static_cast<int64_t>(WG) * 4) {
                // Keep y in registers across RMSNorm (4 float4 = 16 floats/thread for n_embd = 4096).
                sycl::float4 yr[4];
                int n_loc = 0;
                for (int64_t i4 = lid; i4 < n4; i4 += WG) {
                    const sycl::float4 v0 = s0[i4], v1 = s1[i4], v2 = s2[i4], v3 = s3[i4];
                    const sycl::float4 y4 = ((v0 * p0 + v1 * p1) + v2 * p2) + v3 * p3;
                    yv[i4] = y4;
                    yr[n_loc++] = y4;
                    ss_y = sycl::fma(y4.x(), y4.x(), ss_y);
                    ss_y = sycl::fma(y4.y(), y4.y(), ss_y);
                    ss_y = sycl::fma(y4.z(), y4.z(), ss_y);
                    ss_y = sycl::fma(y4.w(), y4.w(), ss_y);
                }
                ss_y = sycl::reduce_over_group(grp, ss_y, sycl::plus<float>());
                const float inv_y = sycl::rsqrt(ss_y / (float) n_embd + rms_eps);
                int loc = 0;
                for (int64_t i4 = lid; i4 < n4; i4 += WG) xv[i4] = yr[loc++] * inv_y * nw[i4];
            } else {
                for (int64_t i4 = lid; i4 < n4; i4 += WG) {
                    const sycl::float4 y4 = ((s0[i4] * p0 + s1[i4] * p1) + s2[i4] * p2) + s3[i4] * p3;
                    yv[i4] = y4;
                    ss_y = sycl::fma(y4.x(), y4.x(), ss_y);
                    ss_y = sycl::fma(y4.y(), y4.y(), ss_y);
                    ss_y = sycl::fma(y4.z(), y4.z(), ss_y);
                    ss_y = sycl::fma(y4.w(), y4.w(), ss_y);
                }
                ss_y = sycl::reduce_over_group(grp, ss_y, sycl::plus<float>());
                const float inv_y = sycl::rsqrt(ss_y / (float) n_embd + rms_eps);
                for (int64_t i4 = lid; i4 < n4; i4 += WG) xv[i4] = yv[i4] * inv_y * nw[i4];
            }
        });
    });
    sync_if_needed(stream, ev2, "ernie5_5_hc_pre_rms_p2");
}

void ernie5_5_fp8_pair_gemv_t1(const float* x, const uint8_t* w0_fp8, const float* w0_scale, float* y0, int64_t n0,
                               const uint8_t* w1_fp8, const float* w1_scale, float* y1, int64_t n1, int64_t k,
                               void* stream) {
    if (k <= 0 || (n0 <= 0 && n1 <= 0)) return;
    if (k % 16 != 0) throw core::DeviceError("ernie5_5_fp8_pair_gemv_t1: k not multiple of 16");
    constexpr int R = 2, NSG = 4, WG = NSG * WARP;
    const int64_t s_cols = (k + 127) / 128;
    const int64_t sg0 = (n0 + R - 1) / R;
    const int64_t sg1 = (n1 + R - 1) / R;
    const int64_t tot_sg = sg0 + sg1;
    const int64_t n_wg = (tot_sg + NSG - 1) / NSG;
    const int64_t k16 = k >> 4;
    const auto ev = queue_for(stream).parallel_for(
        sycl::nd_range<1>((size_t) n_wg * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int64_t sg_id = (int64_t) it.get_group(0) * NSG + (int64_t) sg.get_group_linear_id();
            if (sg_id >= tot_sg) return;
            const bool second = (sg_id >= sg0);
            const uint8_t* wm = second ? w1_fp8 : w0_fp8;
            const float* sm = second ? w1_scale : w0_scale;
            float* ym = second ? y1 : y0;
            const int64_t nm = second ? n1 : n0;
            const int64_t row0 = (second ? (sg_id - sg0) : sg_id) * R;
            const int lane = (int) sg.get_local_linear_id();
            const auto* xv = reinterpret_cast<const sycl::float4*>(x);
            const float* srow = sm + (row0 >> 7) * s_cols;
            const sycl::uint4* wr[R];
            for (int r = 0; r < R; ++r) {
                const int64_t rr = (row0 + r < nm) ? (row0 + r) : row0;
                wr[r] = reinterpret_cast<const sycl::uint4*>(wm + (size_t) rr * (size_t) k);
            }
            float acc0[R], acc1[R];
            for (int r = 0; r < R; ++r) acc0[r] = acc1[r] = 0.0f;
            int64_t c16 = lane;
            for (; c16 + WARP < k16; c16 += (int64_t) WARP * 2) {
                {
                    const float sca = srow[c16 >> 3];
                    const sycl::float4 x0 = xv[4 * c16 + 0], x1 = xv[4 * c16 + 1];
                    const sycl::float4 x2 = xv[4 * c16 + 2], x3 = xv[4 * c16 + 3];
                    for (int r = 0; r < R; ++r)
                        acc0[r] = sycl::fma(fp8_vec16_dot(wr[r][c16], x0, x1, x2, x3), sca, acc0[r]);
                }
                {
                    const int64_t c16b = c16 + WARP;
                    const float scb = srow[c16b >> 3];
                    const sycl::float4 x0 = xv[4 * c16b + 0], x1 = xv[4 * c16b + 1];
                    const sycl::float4 x2 = xv[4 * c16b + 2], x3 = xv[4 * c16b + 3];
                    for (int r = 0; r < R; ++r)
                        acc1[r] = sycl::fma(fp8_vec16_dot(wr[r][c16b], x0, x1, x2, x3), scb, acc1[r]);
                }
            }
            if (c16 < k16) {
                const float sca = srow[c16 >> 3];
                const sycl::float4 x0 = xv[4 * c16 + 0], x1 = xv[4 * c16 + 1];
                const sycl::float4 x2 = xv[4 * c16 + 2], x3 = xv[4 * c16 + 3];
                for (int r = 0; r < R; ++r)
                    acc0[r] = sycl::fma(fp8_vec16_dot(wr[r][c16], x0, x1, x2, x3), sca, acc0[r]);
            }
            for (int r = 0; r < R; ++r) acc0[r] = sycl::reduce_over_group(sg, acc0[r] + acc1[r], sycl::plus<float>());
            if (lane == 0) {
                for (int r = 0; r < R; ++r)
                    if (row0 + r < nm) ym[row0 + r] = acc0[r];
            }
        });
    sync_if_needed(stream, ev, "ernie5_5_fp8_pair_gemv_t1");
}

void ernie5_5_bf16_pair_gemv_t1(const float* x, const uint16_t* w0, float* y0, int64_t n0, const uint16_t* w1,
                                float* y1, int64_t n1, int64_t k, void* stream) {
    if (k <= 0 || (n0 <= 0 && n1 <= 0)) return;
    if (k % 8 != 0) throw core::DeviceError("ernie5_5_bf16_pair_gemv_t1: k not multiple of 8");
    constexpr int R = 2, NSG = 4, WG = NSG * WARP;
    const int64_t sg0 = (n0 + R - 1) / R;
    const int64_t sg1 = (n1 + R - 1) / R;
    const int64_t tot_sg = sg0 + sg1;
    const int64_t n_wg = (tot_sg + NSG - 1) / NSG;
    const int64_t k8 = k >> 3;
    const auto ev = queue_for(stream).parallel_for(
        sycl::nd_range<1>((size_t) n_wg * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int64_t sg_id = (int64_t) it.get_group(0) * NSG + (int64_t) sg.get_group_linear_id();
            if (sg_id >= tot_sg) return;
            const bool second = (sg_id >= sg0);
            const uint16_t* wm = second ? w1 : w0;
            float* ym = second ? y1 : y0;
            const int64_t nm = second ? n1 : n0;
            const int64_t row0 = (second ? (sg_id - sg0) : sg_id) * R;
            const int lane = (int) sg.get_local_linear_id();
            const auto* xv = reinterpret_cast<const sycl::float4*>(x);
            const sycl::uint4* wr[R];
            for (int r = 0; r < R; ++r) {
                const int64_t rr = (row0 + r < nm) ? (row0 + r) : row0;
                wr[r] = reinterpret_cast<const sycl::uint4*>(wm + (size_t) rr * (size_t) k);
            }
            auto bf16_v8 = [](const sycl::uint4& wv, const sycl::float4& xa, const sycl::float4& xb, float acc) {
                const uint32_t u0 = wv.x(), u1 = wv.y(), u2 = wv.z(), u3 = wv.w();
                acc = sycl::fma(sycl::bit_cast<float>(u0 << 16), xa.x(), acc);
                acc = sycl::fma(sycl::bit_cast<float>(u0 & 0xFFFF0000u), xa.y(), acc);
                acc = sycl::fma(sycl::bit_cast<float>(u1 << 16), xa.z(), acc);
                acc = sycl::fma(sycl::bit_cast<float>(u1 & 0xFFFF0000u), xa.w(), acc);
                acc = sycl::fma(sycl::bit_cast<float>(u2 << 16), xb.x(), acc);
                acc = sycl::fma(sycl::bit_cast<float>(u2 & 0xFFFF0000u), xb.y(), acc);
                acc = sycl::fma(sycl::bit_cast<float>(u3 << 16), xb.z(), acc);
                acc = sycl::fma(sycl::bit_cast<float>(u3 & 0xFFFF0000u), xb.w(), acc);
                return acc;
            };
            float acc0[R], acc1[R];
            for (int r = 0; r < R; ++r) acc0[r] = acc1[r] = 0.0f;
            int64_t v = lane;
            for (; v + WARP < k8; v += (int64_t) WARP * 2) {
                const sycl::float4 xa0 = xv[2 * v + 0], xa1 = xv[2 * v + 1];
                for (int r = 0; r < R; ++r) acc0[r] = bf16_v8(wr[r][v], xa0, xa1, acc0[r]);
                const int64_t vb = v + WARP;
                const sycl::float4 xb0 = xv[2 * vb + 0], xb1 = xv[2 * vb + 1];
                for (int r = 0; r < R; ++r) acc1[r] = bf16_v8(wr[r][vb], xb0, xb1, acc1[r]);
            }
            if (v < k8) {
                const sycl::float4 xa0 = xv[2 * v + 0], xa1 = xv[2 * v + 1];
                for (int r = 0; r < R; ++r) acc0[r] = bf16_v8(wr[r][v], xa0, xa1, acc0[r]);
            }
            for (int r = 0; r < R; ++r) acc0[r] = sycl::reduce_over_group(sg, acc0[r] + acc1[r], sycl::plus<float>());
            if (lane == 0) {
                for (int r = 0; r < R; ++r)
                    if (row0 + r < nm) ym[row0 + r] = acc0[r];
            }
        });
    sync_if_needed(stream, ev, "ernie5_5_bf16_pair_gemv_t1");
}

void ernie5_5_f32_gemv_t1(const float* x, const float* w, float* y, int64_t n, int64_t k, void* stream) {
    if (n <= 0 || k <= 0) return;
    if (k % 16 != 0) throw core::DeviceError("ernie5_5_f32_gemv_t1: k not multiple of 16");
    constexpr int R = 2, NSG = 4, WG = NSG * WARP;
    const int64_t n_sg = (n + R - 1) / R;
    const int64_t n_wg = (n_sg + NSG - 1) / NSG;
    const int64_t k4 = k >> 2;
    const auto ev = queue_for(stream).parallel_for(
        sycl::nd_range<1>((size_t) n_wg * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int64_t sg_id = (int64_t) it.get_group(0) * NSG + (int64_t) sg.get_group_linear_id();
            const int64_t row0 = sg_id * R;
            if (row0 >= n) return;
            const int lane = (int) sg.get_local_linear_id();
            const auto* xv = reinterpret_cast<const sycl::float4*>(x);
            const sycl::float4* wr[R];
            for (int r = 0; r < R; ++r) {
                const int64_t rr = (row0 + r < n) ? (row0 + r) : row0;
                wr[r] = reinterpret_cast<const sycl::float4*>(w + (size_t) rr * (size_t) k);
            }
            float acc0[R], acc1[R];
            for (int r = 0; r < R; ++r) acc0[r] = acc1[r] = 0.0f;
            int64_t c4 = lane;
            for (; c4 + WARP < k4; c4 += (int64_t) WARP * 2) {
                const sycl::float4 xa = xv[c4];
                for (int r = 0; r < R; ++r) {
                    const sycl::float4 wa = wr[r][c4];
                    acc0[r] = sycl::fma(wa.x(), xa.x(), acc0[r]);
                    acc0[r] = sycl::fma(wa.y(), xa.y(), acc0[r]);
                    acc0[r] = sycl::fma(wa.z(), xa.z(), acc0[r]);
                    acc0[r] = sycl::fma(wa.w(), xa.w(), acc0[r]);
                }
                const int64_t c4b = c4 + WARP;
                const sycl::float4 xb = xv[c4b];
                for (int r = 0; r < R; ++r) {
                    const sycl::float4 wb = wr[r][c4b];
                    acc1[r] = sycl::fma(wb.x(), xb.x(), acc1[r]);
                    acc1[r] = sycl::fma(wb.y(), xb.y(), acc1[r]);
                    acc1[r] = sycl::fma(wb.z(), xb.z(), acc1[r]);
                    acc1[r] = sycl::fma(wb.w(), xb.w(), acc1[r]);
                }
            }
            if (c4 < k4) {
                const sycl::float4 xa = xv[c4];
                for (int r = 0; r < R; ++r) {
                    const sycl::float4 wa = wr[r][c4];
                    acc0[r] = sycl::fma(wa.x(), xa.x(), acc0[r]);
                    acc0[r] = sycl::fma(wa.y(), xa.y(), acc0[r]);
                    acc0[r] = sycl::fma(wa.z(), xa.z(), acc0[r]);
                    acc0[r] = sycl::fma(wa.w(), xa.w(), acc0[r]);
                }
            }
            for (int r = 0; r < R; ++r) acc0[r] = sycl::reduce_over_group(sg, acc0[r] + acc1[r], sycl::plus<float>());
            if (lane == 0) {
                for (int r = 0; r < R; ++r)
                    if (row0 + r < n) y[row0 + r] = acc0[r];
            }
        });
    sync_if_needed(stream, ev, "ernie5_5_f32_gemv_t1");
}

void ernie5_5_hc_post_t1(const float* f, const float* residual, const float* post, const float* comb, float* out,
                         int64_t n_embd, void* stream) {
    if (n_embd <= 0 || n_embd % 4 != 0) throw core::DeviceError("ernie5_5_hc_post_t1: invalid n_embd");
    const int64_t n4 = n_embd >> 2;
    const auto ev = queue_for(stream).parallel_for(sycl::range<1>((size_t) n4), [=](sycl::id<1> id) {
        const int64_t i4 = (int64_t) id[0];
        const auto* fv = reinterpret_cast<const sycl::float4*>(f);
        const auto* r0 = reinterpret_cast<const sycl::float4*>(residual);
        const auto* r1 = r0 + n4;
        const auto* r2 = r1 + n4;
        const auto* r3 = r2 + n4;
        auto* o0 = reinterpret_cast<sycl::float4*>(out);
        auto* o1 = o0 + n4;
        auto* o2 = o1 + n4;
        auto* o3 = o2 + n4;
        const sycl::float4 ff = fv[i4];
        const sycl::float4 x0 = r0[i4], x1 = r1[i4], x2 = r2[i4], x3 = r3[i4];
        o0[i4] = ff * post[0] + x0 * comb[0] + x1 * comb[4] + x2 * comb[8] + x3 * comb[12];
        o1[i4] = ff * post[1] + x0 * comb[1] + x1 * comb[5] + x2 * comb[9] + x3 * comb[13];
        o2[i4] = ff * post[2] + x0 * comb[2] + x1 * comb[6] + x2 * comb[10] + x3 * comb[14];
        o3[i4] = ff * post[3] + x0 * comb[3] + x1 * comb[7] + x2 * comb[11] + x3 * comb[15];
    });
    sync_if_needed(stream, ev, "ernie5_5_hc_post_t1");
}

void ernie5_5_gather_exp_ptrs(const int32_t* rid, const uint64_t* layer_ptrs, unsigned long long* out_ptrs, int k,
                              void* stream) {
    if (k <= 0) return;
    const auto ev = queue_for(stream).parallel_for(sycl::range<1>((size_t) k), [=](sycl::id<1> id) {
        const int i = (int) id[0];
        out_ptrs[i] = static_cast<unsigned long long>(layer_ptrs[rid[i]]);
    });
    sync_if_needed(stream, ev, "ernie5_5_gather_exp_ptrs");
}

void ernie5_5_fp8_grouped_gemv(const float* x, int64_t ldx, int64_t x_g_stride, const uint8_t* w_fp8,
                               const float* w_scale, float* y, int64_t ldy, int64_t y_g_stride, int64_t groups,
                               int64_t n_per_g, int64_t k, int64_t t, void* stream) {
    if (t <= 0 || groups <= 0 || n_per_g <= 0 || k <= 0) return;
    if (k % 16 != 0 || n_per_g % 128 != 0)
        throw core::DeviceError("ernie5_5_fp8_grouped_gemv: invalid alignment");
    auto& q = queue_for(stream);
    if (t == 1 && (x_g_stride % 4 == 0) && ((((uintptr_t) x) | ((uintptr_t) w_fp8)) & 15u) == 0u) {
        const sycl::event ev =
            launch_fp8_grouped_gemv_t1_vec<4>(q, x, x_g_stride, w_fp8, w_scale, y, y_g_stride, groups, n_per_g, k);
        sync_if_needed(stream, ev, "ernie5_5_fp8_grouped_gemv");
        return;
    }
    for (int64_t t0 = 0; t0 < t; t0 += 8) {
        const int nt = (int) std::min<int64_t>(8, t - t0);
        const float* x0 = x + t0 * ldx;
        float* y0 = y + t0 * ldy;
        sycl::event ev;
        if (nt == 1)
            ev = launch_fp8_grouped_gemv<1>(q, x0, ldx, x_g_stride, w_fp8, w_scale, y0, ldy, y_g_stride, groups,
                                            n_per_g, k, nt);
        else if (nt <= 2)
            ev = launch_fp8_grouped_gemv<2>(q, x0, ldx, x_g_stride, w_fp8, w_scale, y0, ldy, y_g_stride, groups,
                                            n_per_g, k, nt);
        else if (nt <= 4)
            ev = launch_fp8_grouped_gemv<4>(q, x0, ldx, x_g_stride, w_fp8, w_scale, y0, ldy, y_g_stride, groups,
                                            n_per_g, k, nt);
        else
            ev = launch_fp8_grouped_gemv<8>(q, x0, ldx, x_g_stride, w_fp8, w_scale, y0, ldy, y_g_stride, groups,
                                            n_per_g, k, nt);
        sync_if_needed(stream, ev, "ernie5_5_fp8_grouped_gemv");
    }
}

void ernie5_5_bf16_batched_gemv(const float* x, int64_t ldx, int64_t x_b_stride, const uint16_t* w_bf16, float* y,
                                int64_t ldy, int64_t y_b_stride, int64_t batches, int64_t n_per_b, int64_t k, int64_t t,
                                void* stream) {
    if (t <= 0 || batches <= 0 || n_per_b <= 0 || k <= 0) return;
    if (k % 4 != 0) throw core::DeviceError("ernie5_5_bf16_batched_gemv: k not multiple of 4");
    auto& q = queue_for(stream);
    for (int64_t t0 = 0; t0 < t; t0 += 8) {
        const int nt = (int) std::min<int64_t>(8, t - t0);
        const float* x0 = x + t0 * ldx;
        float* y0 = y + t0 * ldy;
        sycl::event ev;
        if (nt == 1)
            ev = launch_bf16_batched_gemv<1>(q, x0, ldx, x_b_stride, w_bf16, y0, ldy, y_b_stride, batches, n_per_b, k,
                                             nt);
        else if (nt <= 2)
            ev = launch_bf16_batched_gemv<2>(q, x0, ldx, x_b_stride, w_bf16, y0, ldy, y_b_stride, batches, n_per_b, k,
                                             nt);
        else if (nt <= 4)
            ev = launch_bf16_batched_gemv<4>(q, x0, ldx, x_b_stride, w_bf16, y0, ldy, y_b_stride, batches, n_per_b, k,
                                             nt);
        else
            ev = launch_bf16_batched_gemv<8>(q, x0, ldx, x_b_stride, w_bf16, y0, ldy, y_b_stride, batches, n_per_b, k,
                                             nt);
        sync_if_needed(stream, ev, "ernie5_5_bf16_batched_gemv");
    }
}

void ernie5_5_fp8_act_quant_bf16(const float* x, uint16_t* out_bf16, int64_t rows, int64_t k, void* stream) {
    if (rows <= 0 || k <= 0) return;
    if (k % 128 != 0) throw core::DeviceError("ernie5_5_fp8_act_quant_bf16: k " + std::to_string(k));
    const int64_t nb = k / 128;
    const auto event = queue_for(stream).parallel_for(
        sycl::nd_range<1>((size_t) (rows * nb) * WARP, WARP),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int64_t g = (int64_t) it.get_group(0), r = g / nb, b = g % nb;
            const int lane = (int) sg.get_local_linear_id();
            const int64_t off = r * k + b * 128 + (int64_t) lane * 4;
            float v[4], amax = 0.0f;
            for (int i = 0; i < 4; ++i) v[i] = x[off + i], amax = sycl::fmax(amax, sycl::fabs(v[i]));
            amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
            const float sc = ue8m0_scale_from_amax(amax), inv = 1.0f / sc;
            for (int i = 0; i < 4; ++i) out_bf16[off + i] = bf16_from_f32(e4m3_to_f32_dev(f32_to_e4m3_dev(v[i] * inv)) * sc);
        });
    sync_if_needed(stream, event, "ernie5_5_fp8_act_quant_bf16");
}

void ernie5_5_fp8_act_quant_f32(const float* x, float* out_f32, int64_t rows, int64_t k, void* stream) {
    if (rows <= 0 || k <= 0) return;
    if (k % 128 != 0) throw core::DeviceError("ernie5_5_fp8_act_quant_f32: k " + std::to_string(k));
    const int64_t nb = k / 128;
    const auto event = queue_for(stream).parallel_for(
        sycl::nd_range<1>((size_t) (rows * nb) * WARP, WARP),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int64_t g = (int64_t) it.get_group(0), r = g / nb, b = g % nb;
            const int lane = (int) sg.get_local_linear_id();
            const int64_t off = r * k + b * 128 + (int64_t) lane * 4;
            float v[4], amax = 0.0f;
            for (int i = 0; i < 4; ++i) v[i] = x[off + i], amax = sycl::fmax(amax, sycl::fabs(v[i]));
            amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
            const float sc = ue8m0_scale_from_amax(amax), inv = 1.0f / sc;
            for (int i = 0; i < 4; ++i) out_f32[off + i] = e4m3_to_f32_dev(f32_to_e4m3_dev(v[i] * inv)) * sc;
        });
    sync_if_needed(stream, event, "ernie5_5_fp8_act_quant_f32");
}

void ernie5_5_mxfp4_situ_gemv(const float* x, int64_t ldx, const uint8_t* w1_c, const uint8_t* w1_s,
                              const uint8_t* w3_c, const uint8_t* w3_s, float* h_out, int64_t ldh, int64_t n, int64_t k,
                              int64_t t, float beta, float linear_beta, void* stream) {
    if (t <= 0 || n <= 0 || k <= 0) return;
    if (k % 32 != 0) throw core::DeviceError("ernie5_5_mxfp4_situ_gemv: k " + std::to_string(k));
    auto& q = queue_for(stream);
    for (int64_t t0 = 0; t0 < t; t0 += 8) {
        const int nt = (int) std::min<int64_t>(8, t - t0);
        const float* x0 = x + t0 * ldx;
        float* h0 = h_out + t0 * ldh;
        sycl::event ev;
        if (nt == 1) ev = launch_mxfp4_situ_gemv<1>(q, x0, ldx, w1_c, w1_s, w3_c, w3_s, h0, ldh, n, k, nt, beta, linear_beta);
        else if (nt <= 2) ev = launch_mxfp4_situ_gemv<2>(q, x0, ldx, w1_c, w1_s, w3_c, w3_s, h0, ldh, n, k, nt, beta, linear_beta);
        else if (nt <= 4) ev = launch_mxfp4_situ_gemv<4>(q, x0, ldx, w1_c, w1_s, w3_c, w3_s, h0, ldh, n, k, nt, beta, linear_beta);
        else ev = launch_mxfp4_situ_gemv<8>(q, x0, ldx, w1_c, w1_s, w3_c, w3_s, h0, ldh, n, k, nt, beta, linear_beta);
        sync_if_needed(stream, ev, "ernie5_5_mxfp4_situ_gemv");
    }
}

void ernie5_5_mxfp4_down_gemv(const float* h, int64_t ldh, const uint8_t* w2_c, const uint8_t* w2_s, float* y_out,
                              int64_t ldy, int64_t n, int64_t k, int64_t t, const float* weights, bool accumulate,
                              void* stream) {
    if (t <= 0 || n <= 0 || k <= 0) return;
    if (k % 32 != 0) throw core::DeviceError("ernie5_5_mxfp4_down_gemv: k " + std::to_string(k));
    auto& q = queue_for(stream);
    for (int64_t t0 = 0; t0 < t; t0 += 8) {
        const int nt = (int) std::min<int64_t>(8, t - t0);
        const float* h0 = h + t0 * ldh;
        float* y0 = y_out + t0 * ldy;
        const float* w0 = weights ? weights + t0 : nullptr;
        sycl::event ev;
        if (nt == 1) ev = launch_mxfp4_down_gemv<1>(q, h0, ldh, w2_c, w2_s, y0, ldy, n, k, nt, w0, accumulate);
        else if (nt <= 2) ev = launch_mxfp4_down_gemv<2>(q, h0, ldh, w2_c, w2_s, y0, ldy, n, k, nt, w0, accumulate);
        else if (nt <= 4) ev = launch_mxfp4_down_gemv<4>(q, h0, ldh, w2_c, w2_s, y0, ldy, n, k, nt, w0, accumulate);
        else ev = launch_mxfp4_down_gemv<8>(q, h0, ldh, w2_c, w2_s, y0, ldy, n, k, nt, w0, accumulate);
        sync_if_needed(stream, ev, "ernie5_5_mxfp4_down_gemv");
    }
}

void ernie5_5_mxfp4_moe_decode(const float* x_lt, const uint64_t* exp_ptrs, const float* exp_weights, int n_exp,
                               int64_t n_ff, int64_t n_lt, size_t cb, size_t sb, float beta, float linear_beta,
                               float* h_buf, float* y_out, bool accum_y, void* stream, bool quant_h) {
    if (n_exp <= 0) return;
    if (n_exp > 16 || n_ff % 32 != 0 || n_lt % 32 != 0)
        throw core::DeviceError("ernie5_5_mxfp4_moe_decode: invalid geometry");
    MoeDecodeArgs args{};
    for (int i = 0; i < n_exp; ++i) {
        args.ptrs[i] = exp_ptrs[i];
        args.weights[i] = exp_weights[i];
    }
    constexpr int NSG = 4, WG = NSG * WARP;
    const int64_t nb_lt = n_lt / 32;
    const int64_t nb_ff = n_ff / 32;
    const int64_t total_gu = (int64_t) n_exp * n_ff;
    const int64_t wg_gu = (total_gu + NSG - 1) / NSG;
    const int64_t wg_dn = (n_lt + NSG - 1) / NSG;
    auto& q = queue_for(stream);
    const auto ev1 = q.parallel_for(sycl::nd_range<1>((size_t) wg_gu * WG, WG),
                                    [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const int warp = (int) sg.get_group_linear_id(), lane = (int) sg.get_local_linear_id();
        const int64_t grp = (int64_t) it.get_group(0) * NSG + warp;
        if (grp >= total_gu) return;
        const int64_t e = grp / n_ff, r = grp % n_ff;
        const auto* blob = reinterpret_cast<const uint8_t*>((uintptr_t) args.ptrs[e]);
        const uint8_t* c1 = blob + r * (n_lt / 2);
        const uint8_t* c3 = blob + cb + r * (n_lt / 2);
        const uint8_t* s1 = blob + 3 * cb + r * nb_lt;
        const uint8_t* s3 = blob + 3 * cb + sb + r * nb_lt;
        float ag = 0.0f, au = 0.0f;
        for (int64_t blk = lane; blk < nb_lt; blk += WARP) {
            const float* xp = x_lt + blk * 32;
            const int64_t boff = blk * 16;
            const float d1 = mxfp4_dot16(c1 + boff, xp) + mxfp4_dot16(c1 + boff + 8, xp + 16);
            const float d3 = mxfp4_dot16(c3 + boff, xp) + mxfp4_dot16(c3 + boff + 8, xp + 16);
            ag = sycl::fma(d1, e8m0_dev(s1[blk]), ag);
            au = sycl::fma(d3, e8m0_dev(s3[blk]), au);
        }
        const float sum_g = sycl::reduce_over_group(sg, ag, sycl::plus<float>());
        const float sum_u = sycl::reduce_over_group(sg, au, sycl::plus<float>());
        if (lane == 0) h_buf[e * n_ff + r] = situ_dev(sum_g, sum_u, beta, linear_beta);
    });
    sync_if_needed(stream, ev1, "ernie5_5_mxfp4_moe_decode_gu");
    if (quant_h && n_ff % 128 == 0) ernie5_5_fp8_act_quant_f32(h_buf, h_buf, n_exp, n_ff, stream);
    const auto ev2 = q.parallel_for(sycl::nd_range<1>((size_t) wg_dn * WG, WG),
                                    [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const int warp = (int) sg.get_group_linear_id(), lane = (int) sg.get_local_linear_id();
        const int64_t r = (int64_t) it.get_group(0) * NSG + warp;
        if (r >= n_lt) return;
        float total = 0.0f;
        for (int e = 0; e < n_exp; ++e) {
            const auto* blob = reinterpret_cast<const uint8_t*>((uintptr_t) args.ptrs[e]);
            const uint8_t* c2 = blob + 2 * cb + r * (n_ff / 2);
            const uint8_t* s2 = blob + 3 * cb + 2 * sb + r * nb_ff;
            const float* he = h_buf + (int64_t) e * n_ff;
            float acc = 0.0f;
            for (int64_t blk = lane; blk < nb_ff; blk += WARP) {
                const float* hp = he + blk * 32;
                const int64_t boff = blk * 16;
                const float d2 = mxfp4_dot16(c2 + boff, hp) + mxfp4_dot16(c2 + boff + 8, hp + 16);
                acc = sycl::fma(d2, e8m0_dev(s2[blk]), acc);
            }
            total = sycl::fma(args.weights[e], acc, total);
        }
        const float sum = sycl::reduce_over_group(sg, total, sycl::plus<float>());
        if (lane == 0) {
            if (accum_y) y_out[r] += sum;
            else y_out[r] = sum;
        }
    });
    sync_if_needed(stream, ev2, "ernie5_5_mxfp4_moe_decode_down");
}

void ernie5_5_moe_scatter_add(const float* exp_y, const int32_t* tok_idx, const float* weights, int64_t n_rows,
                              int64_t width, float* out, void* stream) {
    if (n_rows <= 0 || width <= 0) return;
    const auto event = queue_for(stream).parallel_for(sycl::range<1>((size_t) (n_rows * width)), [=](sycl::id<1> id) {
        const int64_t idx = (int64_t) id[0], r = idx / width, c = idx % width;
        out[(int64_t) tok_idx[r] * width + c] += weights[r] * exp_y[idx];
    });
    sync_if_needed(stream, event, "ernie5_5_moe_scatter_add");
}

void ernie5_5_hca_quant_584(const float* src, uint8_t* dst_584, int64_t n_rows, void* stream) {
    if (n_rows <= 0) return;
    // 1 warp per row: lanes 0..27 pack 448 NoPE into 7x64 E4M3 + 7 UE8M0 scales; lanes 28..31 pack 64 RoPE BF16.
    const auto event = queue_for(stream).parallel_for(
        sycl::nd_range<1>((size_t) n_rows * WARP, WARP),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int64_t r = (int64_t) it.get_group(0);
            const int lane = (int) sg.get_local_linear_id();
            const float* sp = src + r * 512 + (int64_t) lane * 16;
            uint8_t* dp = dst_584 + r * 584;
            float v[16], amax = 0.0f;
            for (int i = 0; i < 16; ++i) v[i] = sp[i], amax = sycl::fmax(amax, sycl::fabs(v[i]));
            // 4 consecutive lanes share one 64-wide block; reached uniformly by all 32 lanes
            amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, 1));
            amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, 2));
            if (lane < 28) {
                const uint8_t eb = ue8m0_byte_from_amax(amax);
                const float inv = 1.0f / e8m0_dev(eb);
                uint8_t* out = dp + (int64_t) lane * 16;
                for (int i = 0; i < 16; ++i) out[i] = f32_to_e4m3_dev(v[i] * inv);
                if ((lane & 3) == 0) dp[576 + (lane >> 2)] = eb;
            } else {
                uint8_t* out = dp + 448 + (int64_t) (lane - 28) * 32;
                for (int64_t i = 0; i < 16; ++i) {
                    const uint16_t b = bf16_from_f32(v[i]);
                    std::memcpy(out + i * 2, &b, 2);
                }
                if (lane == 31) dp[583] = 0;
            }
        });
    sync_if_needed(stream, event, "ernie5_5_hca_quant_584");
}

void ernie5_5_hca_compress_ring(const float* tail_kv, const float* tail_score, int tail_len, const float* chunk_kv,
                                const float* chunk_score, int64_t n_tokens, const float* ape, const float* norm_w,
                                float eps, int ratio, int64_t head_dim, float* comp_out, void* stream) {
    constexpr int WG = 256;
    const int64_t n_blocks = (tail_len + n_tokens) / ratio;
    if (n_blocks <= 0) return;
    if (ratio <= 0 || head_dim <= 0) throw core::DeviceError("ernie5_5_hca_compress_ring: invalid ratio/head_dim");
    const int64_t dim = head_dim;
    const auto event = queue_for(stream).parallel_for(
        sycl::nd_range<1>((size_t) n_blocks * WG, WG), [=](sycl::nd_item<1> it) {
            const int64_t b = (int64_t) it.get_group(0);
            const int lid = (int) it.get_local_id(0);
            const int64_t base = b * ratio;
            float* oc = comp_out + b * dim;
            float ss = 0.0f;
            for (int64_t d = lid; d < dim; d += WG) {
                float mx = -INFINITY;
                for (int j = 0; j < ratio; ++j) {
                    const int64_t idx = base + j;
                    const float sc = idx < tail_len ? tail_score[idx * dim + d] : chunk_score[(idx - tail_len) * dim + d];
                    mx = sycl::fmax(mx, sc + ape[j * dim + d]);
                }
                float sum = 0.0f, acc = 0.0f;
                for (int j = 0; j < ratio; ++j) {
                    const int64_t idx = base + j;
                    const float sc = idx < tail_len ? tail_score[idx * dim + d] : chunk_score[(idx - tail_len) * dim + d];
                    const float kv = idx < tail_len ? tail_kv[idx * dim + d] : chunk_kv[(idx - tail_len) * dim + d];
                    const float e = sycl::exp(sc + ape[j * dim + d] - mx);
                    sum += e;
                    acc += e * kv;
                }
                const float v = acc / sum;
                oc[d] = v;
                ss += v * v;
            }
            ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
            const float r = 1.0f / sycl::sqrt(ss / (float) dim + eps);
            for (int64_t d = lid; d < dim; d += WG) oc[d] = oc[d] * r * norm_w[d];
        });
    sync_if_needed(stream, event, "ernie5_5_hca_compress_ring");
}

void ernie5_5_hca_ring_update_bytes(const void* chunk_rows, void* win_ring, int64_t pos0, int64_t n_tokens, int window,
                                    size_t row_bytes, void* stream) {
    if (n_tokens <= 0 || window <= 0 || row_bytes == 0) return;
    const int64_t take = std::min<int64_t>(n_tokens, window);
    const int64_t t_start = n_tokens - take;
    const auto* src = static_cast<const uint8_t*>(chunk_rows) + (size_t) t_start * row_bytes;
    auto* dst = static_cast<uint8_t*>(win_ring);
    const int64_t words = (int64_t) (row_bytes / 4);
    const auto event = queue_for(stream).parallel_for(sycl::range<1>((size_t) (take * words)), [=](sycl::id<1> id) {
        const int64_t idx = (int64_t) id[0], r = idx / words, w = idx % words;
        const int64_t slot = (pos0 + t_start + r) % window;
        uint32_t v = 0;
        std::memcpy(&v, src + (size_t) r * row_bytes + (size_t) w * 4, 4);
        std::memcpy(dst + (size_t) slot * row_bytes + (size_t) w * 4, &v, 4);
    });
    sync_if_needed(stream, event, "ernie5_5_hca_ring_update_bytes");
}

void ernie5_5_hca_ring_update_bytes_pos(const void* chunk_rows, void* win_ring, const int32_t* d_pos, int64_t n_tokens,
                                        int window, size_t row_bytes, void* stream) {
    if (n_tokens <= 0 || window <= 0 || row_bytes == 0) return;
    const int64_t take = std::min<int64_t>(n_tokens, window);
    const int64_t t_start = n_tokens - take;
    const auto* src = static_cast<const uint8_t*>(chunk_rows) + (size_t) t_start * row_bytes;
    auto* dst = static_cast<uint8_t*>(win_ring);
    const int64_t words = (int64_t) (row_bytes / 4);
    const auto event = queue_for(stream).parallel_for(sycl::range<1>((size_t) (take * words)), [=](sycl::id<1> id) {
        const int64_t idx = (int64_t) id[0], r = idx / words, w = idx % words;
        const int64_t slot = ((int64_t) d_pos[0] + t_start + r) % window;
        uint32_t v = 0;
        std::memcpy(&v, src + (size_t) r * row_bytes + (size_t) w * 4, 4);
        std::memcpy(dst + (size_t) slot * row_bytes + (size_t) w * 4, &v, 4);
    });
    sync_if_needed(stream, event, "ernie5_5_hca_ring_update_bytes_pos");
}

void ernie5_5_hca_tail_store_t1(const float* chunk_kv, const float* chunk_score, float* tail_kv, float* tail_score,
                                const int32_t* d_pos, int ratio, int64_t dim, void* stream) {
    if (dim <= 0 || ratio <= 0) return;
    const auto event = queue_for(stream).parallel_for(sycl::range<1>((size_t) dim), [=](sycl::id<1> id) {
        const int64_t d = (int64_t) id[0];
        const int64_t slot = (int64_t) d_pos[0] % ratio;
        tail_kv[slot * dim + d] = chunk_kv[d];
        tail_score[slot * dim + d] = chunk_score[d];
    });
    sync_if_needed(stream, event, "ernie5_5_hca_tail_store_t1");
}

void ernie5_5_hca_attn_ring_f32(const float* q, const float* win_ring, const float* chunk_rows, const float* comp,
                                const float* sink, int64_t pos0, int64_t n_tokens, int n_heads, int window, int ratio,
                                float scale, float* out, void* stream) {
    if (n_tokens <= 0) return;
    sync_if_needed(stream,
                   launch_hca_attn_ring<KvFmt::f32>(queue_for(stream), q, win_ring, chunk_rows, comp, sink, pos0,
                                                    n_tokens, n_heads, window, ratio, scale, out),
                   "ernie5_5_hca_attn_ring_f32");
}

void ernie5_5_hca_attn_ring_bf16(const float* q, const uint16_t* win_ring, const uint16_t* chunk_rows,
                                 const uint16_t* comp, const float* sink, int64_t pos0, int64_t n_tokens, int n_heads,
                                 int window, int ratio, float scale, float* out, void* stream) {
    if (n_tokens <= 0) return;
    sync_if_needed(stream,
                   launch_hca_attn_ring<KvFmt::bf16>(queue_for(stream), q, win_ring, chunk_rows, comp, sink, pos0,
                                                     n_tokens, n_heads, window, ratio, scale, out),
                   "ernie5_5_hca_attn_ring_bf16");
}

void ernie5_5_hca_attn_ring_fp8(const float* q, const uint8_t* win_ring_584, const uint8_t* chunk_rows_584,
                                const uint8_t* comp_584, const float* sink, int64_t pos0, int64_t n_tokens, int n_heads,
                                int window, int ratio, float scale, float* out, void* stream) {
    if (n_tokens <= 0) return;
    sync_if_needed(stream,
                   launch_hca_attn_ring<KvFmt::fp8>(queue_for(stream), q, win_ring_584, chunk_rows_584, comp_584, sink,
                                                    pos0, n_tokens, n_heads, window, ratio, scale, out),
                   "ernie5_5_hca_attn_ring_fp8");
}

void ernie5_5_hca_attn_ring_f32_pos(const float* q, const float* win_ring, const float* chunk_rows, const float* comp,
                                    const float* sink, const int32_t* d_pos, int64_t n_tokens, int n_heads, int window,
                                    int ratio, float scale, float* out, void* stream) {
    if (n_tokens <= 0) return;
    sync_if_needed(stream,
                   launch_hca_attn_ring<KvFmt::f32>(queue_for(stream), q, win_ring, chunk_rows, comp, sink, 0, n_tokens,
                                                    n_heads, window, ratio, scale, out, d_pos),
                   "ernie5_5_hca_attn_ring_f32_pos");
}

void ernie5_5_hca_attn_ring_bf16_pos(const float* q, const uint16_t* win_ring, const uint16_t* chunk_rows,
                                     const uint16_t* comp, const float* sink, const int32_t* d_pos, int64_t n_tokens,
                                     int n_heads, int window, int ratio, float scale, float* out, void* stream) {
    if (n_tokens <= 0) return;
    sync_if_needed(stream,
                   launch_hca_attn_ring<KvFmt::bf16>(queue_for(stream), q, win_ring, chunk_rows, comp, sink, 0,
                                                     n_tokens, n_heads, window, ratio, scale, out, d_pos),
                   "ernie5_5_hca_attn_ring_bf16_pos");
}

void ernie5_5_hca_attn_ring_fp8_pos(const float* q, const uint8_t* win_ring_584, const uint8_t* chunk_rows_584,
                                    const uint8_t* comp_584, const float* sink, const int32_t* d_pos, int64_t n_tokens,
                                    int n_heads, int window, int ratio, float scale, float* out, void* stream) {
    if (n_tokens <= 0) return;
    sync_if_needed(stream,
                   launch_hca_attn_ring<KvFmt::fp8>(queue_for(stream), q, win_ring_584, chunk_rows_584, comp_584, sink,
                                                    0, n_tokens, n_heads, window, ratio, scale, out, d_pos),
                   "ernie5_5_hca_attn_ring_fp8_pos");
}

void ernie5_5_dsa_kv_store_bf16(const float* latent, const float* k_pe, uint16_t* dst_latent, uint16_t* dst_kpe,
                                int64_t pos0, int64_t n_tokens, void* stream) {
    if (n_tokens <= 0) return;
    constexpr int L = 512, R = 64, TOT = L + R;
    const auto event = queue_for(stream).parallel_for(sycl::range<1>((size_t) (n_tokens * TOT)), [=](sycl::id<1> id) {
        const int64_t idx = (int64_t) id[0], t = idx / TOT, c = idx % TOT;
        if (c < L) dst_latent[(pos0 + t) * L + c] = bf16_from_f32(latent[t * L + c]);
        else dst_kpe[(pos0 + t) * R + (c - L)] = bf16_from_f32(k_pe[t * R + (c - L)]);
    });
    sync_if_needed(stream, event, "ernie5_5_dsa_kv_store_bf16");
}

void ernie5_5_dsa_kv_store_f32_pos(const float* latent, const float* k_pe, float* dst_latent, float* dst_kpe,
                                   const int32_t* d_pos, int64_t n_tokens, void* stream) {
    if (n_tokens <= 0) return;
    constexpr int L = 512, R = 64, TOT = L + R;
    const auto event = queue_for(stream).parallel_for(sycl::range<1>((size_t) (n_tokens * TOT)), [=](sycl::id<1> id) {
        const int64_t idx = (int64_t) id[0], t = idx / TOT, c = idx % TOT;
        const int64_t p = (int64_t) d_pos[0] + t;
        if (c < L) dst_latent[p * L + c] = latent[t * L + c];
        else dst_kpe[p * R + (c - L)] = k_pe[t * R + (c - L)];
    });
    sync_if_needed(stream, event, "ernie5_5_dsa_kv_store_f32_pos");
}

void ernie5_5_dsa_kv_store_bf16_pos(const float* latent, const float* k_pe, uint16_t* dst_latent, uint16_t* dst_kpe,
                                    const int32_t* d_pos, int64_t n_tokens, void* stream) {
    if (n_tokens <= 0) return;
    constexpr int L = 512, R = 64, TOT = L + R;
    const auto event = queue_for(stream).parallel_for(sycl::range<1>((size_t) (n_tokens * TOT)), [=](sycl::id<1> id) {
        const int64_t idx = (int64_t) id[0], t = idx / TOT, c = idx % TOT;
        const int64_t p = (int64_t) d_pos[0] + t;
        if (c < L) dst_latent[p * L + c] = bf16_from_f32(latent[t * L + c]);
        else dst_kpe[p * R + (c - L)] = bf16_from_f32(k_pe[t * R + (c - L)]);
    });
    sync_if_needed(stream, event, "ernie5_5_dsa_kv_store_bf16_pos");
}

void ernie5_5_dsa_kv_store_fp8(const float* latent, const float* k_pe, uint8_t* dst_656, int64_t pos0, int64_t n_tokens,
                               void* stream) {
    if (n_tokens <= 0) return;
    // 1 warp per token: 4 blocks of 128 E4M3 (8 lanes/block) + 4 F32 scales + 64 BF16 k_pe (2 vals/lane).
    const auto event = queue_for(stream).parallel_for(
        sycl::nd_range<1>((size_t) n_tokens * WARP, WARP),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int64_t t = (int64_t) it.get_group(0);
            const int lane = (int) sg.get_local_linear_id();
            const float* lp = latent + t * 512 + (int64_t) lane * 16;
            uint8_t* dp = dst_656 + (pos0 + t) * 656;
            float v[16], amax = 0.0f;
            for (int i = 0; i < 16; ++i) v[i] = lp[i], amax = sycl::fmax(amax, sycl::fabs(v[i]));
            // 8 consecutive lanes share one 128-wide block
            amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, 1));
            amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, 2));
            amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, 4));
            const float sc = sycl::fmax(amax, 1e-4f) * (1.0f / 448.0f);
            const float inv = 1.0f / sc;
            uint8_t* out = dp + (int64_t) lane * 16;
            for (int i = 0; i < 16; ++i) out[i] = f32_to_e4m3_dev(v[i] * inv);
            if ((lane & 7) == 0) std::memcpy(dp + 512 + (int64_t) (lane >> 3) * 4, &sc, 4);
            const float* pp = k_pe + t * 64 + (int64_t) lane * 2;
            uint16_t b0 = bf16_from_f32(pp[0]), b1 = bf16_from_f32(pp[1]);
            std::memcpy(dp + 528 + (int64_t) lane * 4, &b0, 2);
            std::memcpy(dp + 528 + (int64_t) lane * 4 + 2, &b1, 2);
        });
    sync_if_needed(stream, event, "ernie5_5_dsa_kv_store_fp8");
}

void ernie5_5_dsa_kv_store_fp8_pos(const float* latent, const float* k_pe, uint8_t* dst_656, const int32_t* d_pos,
                                   int64_t n_tokens, void* stream) {
    if (n_tokens <= 0) return;
    const auto event = queue_for(stream).parallel_for(
        sycl::nd_range<1>((size_t) n_tokens * WARP, WARP),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int64_t t = (int64_t) it.get_group(0);
            const int lane = (int) sg.get_local_linear_id();
            const float* lp = latent + t * 512 + (int64_t) lane * 16;
            uint8_t* dp = dst_656 + ((int64_t) d_pos[0] + t) * 656;
            float v[16], amax = 0.0f;
            for (int i = 0; i < 16; ++i) v[i] = lp[i], amax = sycl::fmax(amax, sycl::fabs(v[i]));
            amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, 1));
            amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, 2));
            amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, 4));
            const float sc = sycl::fmax(amax, 1e-4f) * (1.0f / 448.0f);
            const float inv = 1.0f / sc;
            uint8_t* out = dp + (int64_t) lane * 16;
            for (int i = 0; i < 16; ++i) out[i] = f32_to_e4m3_dev(v[i] * inv);
            if ((lane & 7) == 0) std::memcpy(dp + 512 + (int64_t) (lane >> 3) * 4, &sc, 4);
            const float* pp = k_pe + t * 64 + (int64_t) lane * 2;
            uint16_t b0 = bf16_from_f32(pp[0]), b1 = bf16_from_f32(pp[1]);
            std::memcpy(dp + 528 + (int64_t) lane * 4, &b0, 2);
            std::memcpy(dp + 528 + (int64_t) lane * 4 + 2, &b1, 2);
        });
    sync_if_needed(stream, event, "ernie5_5_dsa_kv_store_fp8_pos");
}

void ernie5_5_mla_attn_bf16(const float* q_lat, const float* q_pe, const uint16_t* latent, const uint16_t* k_pe,
                            const int32_t* ids, int64_t cap, const float* sink, int n_heads, float scale,
                            int64_t n_tokens, float* out, void* stream) {
    if (n_tokens <= 0) return;
    sync_if_needed(stream,
                   launch_mla_attn_fmt<KvFmt::bf16>(queue_for(stream), q_lat, q_pe, latent, k_pe, ids, cap, sink,
                                                    n_heads, scale, n_tokens, out),
                   "ernie5_5_mla_attn_bf16");
}

void ernie5_5_mla_attn_fp8(const float* q_lat, const float* q_pe, const uint8_t* kv_656, const int32_t* ids,
                           int64_t cap, const float* sink, int n_heads, float scale, int64_t n_tokens, float* out,
                           void* stream) {
    if (n_tokens <= 0) return;
    sync_if_needed(stream,
                   launch_mla_attn_fmt<KvFmt::fp8>(queue_for(stream), q_lat, q_pe, kv_656, nullptr, ids, cap, sink,
                                                   n_heads, scale, n_tokens, out),
                   "ernie5_5_mla_attn_fp8");
}

void ernie5_5_idx_keys_rows(const float* k_raw, const float* ln_w, const float* ln_b, float eps, const float* inv_freq,
                            int rope_dim, const int32_t* pos, int64_t n_tokens, float* keys_out, void* stream) {
    constexpr int D = 128, PER = D / WARP;
    if (n_tokens <= 0) return;
    if (rope_dim != 2 * WARP) throw core::DeviceError("ernie5_5_idx_keys_rows: rope_dim " + std::to_string(rope_dim));
    const auto event = queue_for(stream).parallel_for(
        sycl::nd_range<1>((size_t) n_tokens * WARP, WARP), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int64_t t = (int64_t) it.get_group(0);
            const int lane = (int) sg.get_local_linear_id();
            const int32_t p = pos[t];
            if (p < 0) return;
            float x[PER], s = 0.0f;
            for (int i = 0; i < PER; ++i) x[i] = k_raw[t * D + lane + (int64_t) i * WARP], s += x[i];
            const float mean = sycl::reduce_over_group(sg, s, sycl::plus<float>()) / D;
            float v = 0.0f;
            for (int i = 0; i < PER; ++i) x[i] -= mean, v += x[i] * x[i];
            const float r = 1.0f / sycl::sqrt(sycl::reduce_over_group(sg, v, sycl::plus<float>()) / D + eps);
            for (int i = 0; i < PER; ++i) {
                const int c = lane + i * WARP;
                x[i] = x[i] * r * ln_w[c] + ln_b[c];
            }
            const float a = (float) p * inv_freq[lane], cs = sycl::cos(a), sn = sycl::sin(a);
            const float a0 = x[0], b0 = x[1];
            x[0] = a0 * cs - b0 * sn;
            x[1] = a0 * sn + b0 * cs;
            for (int i = 0; i < PER; ++i) keys_out[t * D + lane + (int64_t) i * WARP] = x[i];
        });
    sync_if_needed(stream, event, "ernie5_5_idx_keys_rows");
}

void ernie5_5_idx_keys_store_f32(const float* keys_f32, const int32_t* pos, int64_t n_tokens, float* dst_f32,
                                 void* stream) {
    if (n_tokens <= 0) return;
    constexpr int D = 128;
    const auto event = queue_for(stream).parallel_for(sycl::range<1>((size_t) (n_tokens * D)), [=](sycl::id<1> id) {
        const int64_t idx = (int64_t) id[0], t = idx / D, c = idx % D;
        const int32_t p = pos[t];
        if (p >= 0) dst_f32[(int64_t) p * D + c] = keys_f32[idx];
    });
    sync_if_needed(stream, event, "ernie5_5_idx_keys_store_f32");
}

void ernie5_5_idx_keys_store_bf16(const float* keys_f32, const int32_t* pos, int64_t n_tokens, uint16_t* dst_bf16,
                                  void* stream) {
    if (n_tokens <= 0) return;
    constexpr int D = 128;
    const auto event = queue_for(stream).parallel_for(sycl::range<1>((size_t) (n_tokens * D)), [=](sycl::id<1> id) {
        const int64_t idx = (int64_t) id[0], t = idx / D, c = idx % D;
        const int32_t p = pos[t];
        if (p >= 0) dst_bf16[(int64_t) p * D + c] = bf16_from_f32(keys_f32[idx]);
    });
    sync_if_needed(stream, event, "ernie5_5_idx_keys_store_bf16");
}

void ernie5_5_idx_keys_store_fp8(const float* keys_f32, const int32_t* pos, int64_t n_tokens, uint8_t* dst_132,
                                 void* stream) {
    if (n_tokens <= 0) return;
    constexpr int D = 128;
    const auto event = queue_for(stream).parallel_for(
        sycl::nd_range<1>((size_t) n_tokens * WARP, WARP),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int64_t t = (int64_t) it.get_group(0);
            const int lane = (int) sg.get_local_linear_id();
            const int32_t p = pos[t];
            if (p < 0) return;
            const float* sp = keys_f32 + t * D + (int64_t) lane * 4;
            float v[4], amax = 0.0f;
            for (int i = 0; i < 4; ++i) v[i] = sp[i], amax = sycl::fmax(amax, sycl::fabs(v[i]));
            amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
            const float sc = ue8m0_scale_from_amax(amax), inv = 1.0f / sc;
            uint8_t* dp = dst_132 + (int64_t) p * 132;
            for (int i = 0; i < 4; ++i) dp[lane * 4 + i] = f32_to_e4m3_dev(v[i] * inv);
            if (lane == 0) std::memcpy(dp + 128, &sc, 4);
        });
    sync_if_needed(stream, event, "ernie5_5_idx_keys_store_fp8");
}

void ernie5_5_idx_q_quant_fp8(const float* q_f32, const float* w_in, int n_heads, int64_t n_tokens, float norm_scale,
                              uint8_t* q_fp8, float* w_out, void* stream) {
    if (n_tokens <= 0 || n_heads <= 0) return;
    constexpr int D = 128;
    const int64_t total = n_tokens * n_heads;
    const auto event = queue_for(stream).parallel_for(
        sycl::nd_range<1>((size_t) total * WARP, WARP),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int64_t th = (int64_t) it.get_group(0);
            const int lane = (int) sg.get_local_linear_id();
            const float* sp = q_f32 + th * D + (int64_t) lane * 4;
            float v[4], amax = 0.0f;
            for (int i = 0; i < 4; ++i) v[i] = sp[i], amax = sycl::fmax(amax, sycl::fabs(v[i]));
            amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
            const float sc = ue8m0_scale_from_amax(amax), inv = 1.0f / sc;
            uint8_t* dp = q_fp8 + th * D + (int64_t) lane * 4;
            for (int i = 0; i < 4; ++i) dp[i] = f32_to_e4m3_dev(v[i] * inv);
            if (lane == 0) w_out[th] = w_in[th] * sc * norm_scale;
        });
    sync_if_needed(stream, event, "ernie5_5_idx_q_quant_fp8");
}

void ernie5_5_idx_scores_bf16(const uint16_t* keys_bf16, const uint16_t* q_bf16, const float* w, int n_heads,
                              const int32_t* steps, int64_t n_tokens, int64_t max_blocks, float* scores, void* stream) {
    constexpr int D = 128, PER = D / WARP, SG = 8, WG = SG * WARP, K_PER_SG = 4, K_TILE = SG * K_PER_SG;
    if (n_tokens <= 0) return;
    if (n_heads <= 0 || n_heads > 128 || max_blocks <= 0)
        throw core::DeviceError("ernie5_5_idx_scores_bf16: invalid shape");
    const int H = n_heads;
    const int64_t n_tiles = (max_blocks + K_TILE - 1) / K_TILE;
    const int64_t row = n_tiles * WG;
    const int64_t slice = std::max<int64_t>(1, (int64_t) std::numeric_limits<int32_t>::max() / row);
    for (int64_t t0 = 0; t0 < n_tokens; t0 += slice) {
        const int64_t nt = std::min<int64_t>(slice, n_tokens - t0);
        const auto event = queue_for(stream).submit([&](sycl::handler& hd) {
            sycl::local_accessor<uint32_t, 1> lq(sycl::range<1>((size_t) H * (D / 2)), hd);
            sycl::local_accessor<float, 1> lw(sycl::range<1>((size_t) H), hd);
            hd.parallel_for(sycl::nd_range<2>({(size_t) nt, (size_t) row}, {1, (size_t) WG}),
                            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(WARP)]] {
                const sycl::sub_group sg = it.get_sub_group();
                const int64_t t = t0 + (int64_t) it.get_group(0);
                const int64_t n_bid = steps[t * kStepCount + kStepNBid];
                const int64_t tile_base = (int64_t) it.get_group(1) * K_TILE;
                if (tile_base > n_bid) return;
                const int lid = (int) it.get_local_id(1);
                const uint16_t* qt = q_bf16 + t * H * D;
                const int64_t n_words = (int64_t) H * (D / 2);
                for (int64_t i = lid; i < n_words; i += WG) {
                    uint32_t w2 = 0;
                    std::memcpy(&w2, qt + i * 2, 4);
                    lq[i] = w2;
                }
                if (lid < H) lw[lid] = w[t * H + lid];
                sycl::group_barrier(it.get_group());
                const int warp = (int) sg.get_group_linear_id(), lane = (int) sg.get_local_linear_id();
                for (int sub = 0; sub < K_PER_SG; ++sub) {
                    const int64_t b = tile_base + warp + (int64_t) sub * SG;
                    if (b > n_bid || b >= max_blocks) continue;
                    float score = 0.0f;
                    if (b < n_bid) {
                        const uint16_t* kp = keys_bf16 + b * D + (int64_t) lane * PER;
                        const float k0 = f32_from_bf16(kp[0]);
                        const float k1 = f32_from_bf16(kp[1]);
                        const float k2 = f32_from_bf16(kp[2]);
                        const float k3 = f32_from_bf16(kp[3]);
                        for (int h = 0; h < H; ++h) {
                            const int qoff = h * (D / 2) + lane * 2;
                            const uint32_t qa = lq[qoff], qb = lq[qoff + 1];
                            float d = f32_from_bf16((uint16_t) (qa & 0xFFFFu)) * k0;
                            d = sycl::fma(f32_from_bf16((uint16_t) (qa >> 16)), k1, d);
                            d = sycl::fma(f32_from_bf16((uint16_t) (qb & 0xFFFFu)), k2, d);
                            d = sycl::fma(f32_from_bf16((uint16_t) (qb >> 16)), k3, d);
                            d = sycl::reduce_over_group(sg, d, sycl::plus<float>());
                            score += (d > 0.0f ? d : 0.0f) * lw[h];
                        }
                    }
                    if (lane == 0) scores[t * max_blocks + b] = score;
                }
            });
        });
        sync_if_needed(stream, event, "ernie5_5_idx_scores_bf16");
    }
}

void ernie5_5_idx_scores_fp8(const uint8_t* keys_132, const uint8_t* q_fp8, const float* w_scaled, int n_heads,
                             const int32_t* steps, int64_t n_tokens, int64_t max_blocks, float* scores, void* stream) {
    constexpr int D = 128, SG = 8, WG = SG * WARP, K_PER_SG = 4, K_TILE = SG * K_PER_SG;
    if (n_tokens <= 0) return;
    if (n_heads <= 0 || n_heads > 128 || max_blocks <= 0)
        throw core::DeviceError("ernie5_5_idx_scores_fp8: invalid shape");
    const int H = n_heads;
    const int64_t n_tiles = (max_blocks + K_TILE - 1) / K_TILE;
    const int64_t row = n_tiles * WG;
    const int64_t slice = std::max<int64_t>(1, (int64_t) std::numeric_limits<int32_t>::max() / row);
    for (int64_t t0 = 0; t0 < n_tokens; t0 += slice) {
        const int64_t nt = std::min<int64_t>(slice, n_tokens - t0);
        const auto event = queue_for(stream).submit([&](sycl::handler& hd) {
            // Every finite E4M3 value converts to BF16 losslessly (lower 16 bits of F32 are zero). Pre-decoding Q
            // into packed BF16 SLM (16 KiB for H=64) removes all E4M3 bit-unpacking from the inner head loop.
            sycl::local_accessor<uint32_t, 1> lq(sycl::range<1>((size_t) H * (D / 2)), hd);
            sycl::local_accessor<float, 1> lw(sycl::range<1>((size_t) H), hd);
            sycl::local_accessor<float, 1> lut(sycl::range<1>(256), hd);
            hd.parallel_for(sycl::nd_range<2>({(size_t) nt, (size_t) row}, {1, (size_t) WG}),
                            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(WARP)]] {
                const sycl::sub_group sg = it.get_sub_group();
                const int64_t t = t0 + (int64_t) it.get_group(0);
                const int64_t n_bid = steps[t * kStepCount + kStepNBid];
                const int64_t tile_base = (int64_t) it.get_group(1) * K_TILE;
                if (tile_base > n_bid) return;
                const int lid = (int) it.get_local_id(1);
                lut[lid] = e4m3_to_f32_dev((uint8_t) lid);
                sycl::group_barrier(it.get_group());
                const uint8_t* qt = q_fp8 + t * H * D;
                const int64_t n_pairs = (int64_t) H * (D / 2);
                for (int64_t i = lid; i < n_pairs; i += WG) {
                    const uint32_t lo = sycl::bit_cast<uint32_t>(lut[qt[i * 2]]) >> 16;
                    const uint32_t hi = sycl::bit_cast<uint32_t>(lut[qt[i * 2 + 1]]) & 0xFFFF0000u;
                    lq[i] = lo | hi;
                }
                if (lid < H) lw[lid] = w_scaled[t * H + lid];
                sycl::group_barrier(it.get_group());
                const int warp = (int) sg.get_group_linear_id(), lane = (int) sg.get_local_linear_id();
                for (int sub = 0; sub < K_PER_SG; ++sub) {
                    const int64_t b = tile_base + warp + (int64_t) sub * SG;
                    if (b > n_bid || b >= max_blocks) continue;
                    float score = 0.0f;
                    if (b < n_bid) {
                        const uint8_t* kr = keys_132 + b * 132;
                        float ks = 0.0f;
                        std::memcpy(&ks, kr + 128, 4);
                        uint32_t kw = 0;
                        std::memcpy(&kw, kr + (int64_t) lane * 4, 4);
                        const float k0 = lut[kw & 0xFFu];
                        const float k1 = lut[(kw >> 8) & 0xFFu];
                        const float k2 = lut[(kw >> 16) & 0xFFu];
                        const float k3 = lut[(kw >> 24) & 0xFFu];
                        for (int h = 0; h < H; ++h) {
                            const int qoff = h * (D / 2) + lane * 2;
                            const uint32_t qa = lq[qoff], qb = lq[qoff + 1];
                            float d = f32_from_bf16((uint16_t) (qa & 0xFFFFu)) * k0;
                            d = sycl::fma(f32_from_bf16((uint16_t) (qa >> 16)), k1, d);
                            d = sycl::fma(f32_from_bf16((uint16_t) (qb & 0xFFFFu)), k2, d);
                            d = sycl::fma(f32_from_bf16((uint16_t) (qb >> 16)), k3, d);
                            d = sycl::reduce_over_group(sg, d, sycl::plus<float>());
                            score += (d > 0.0f ? d : 0.0f) * lw[h];
                        }
                        score *= ks;
                    }
                    if (lane == 0) scores[t * max_blocks + b] = score;
                }
            });
        });
        sync_if_needed(stream, event, "ernie5_5_idx_scores_fp8");
    }
}

void ernie5_5_e4m3_to_bf16(const uint8_t* src, uint16_t* dst, int64_t n, void* stream) {
    if (n <= 0) return;
    const auto event = queue_for(stream).parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) {
        dst[id[0]] = (uint16_t) (sycl::bit_cast<uint32_t>(e4m3_to_f32_dev(src[id[0]])) >> 16);
    });
    sync_if_needed(stream, event, "ernie5_5_e4m3_to_bf16");
}

void ernie5_5_idx_keys_dequant_fp8(const uint8_t* keys_132, int64_t k0, int64_t nk, uint16_t* out_bf16,
                                   float* out_scales, void* stream) {
    if (nk <= 0) return;
    constexpr int D = 128;
    const auto event = queue_for(stream).parallel_for(
        sycl::nd_range<1>((size_t) nk * WARP, WARP),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
            const int64_t j = (int64_t) it.get_group(0);
            const int lane = (int) it.get_sub_group().get_local_linear_id();
            const uint8_t* kr = keys_132 + (k0 + j) * 132;
            uint32_t kw = 0;
            std::memcpy(&kw, kr + (int64_t) lane * 4, 4);
            uint16_t* dst = out_bf16 + j * D + (int64_t) lane * 4;
            dst[0] = (uint16_t) (sycl::bit_cast<uint32_t>(e4m3_to_f32_dev((uint8_t) (kw & 0xFFu))) >> 16);
            dst[1] = (uint16_t) (sycl::bit_cast<uint32_t>(e4m3_to_f32_dev((uint8_t) ((kw >> 8) & 0xFFu))) >> 16);
            dst[2] = (uint16_t) (sycl::bit_cast<uint32_t>(e4m3_to_f32_dev((uint8_t) ((kw >> 16) & 0xFFu))) >> 16);
            dst[3] = (uint16_t) (sycl::bit_cast<uint32_t>(e4m3_to_f32_dev((uint8_t) ((kw >> 24) & 0xFFu))) >> 16);
            if (lane == 0) {
                float ks = 0.0f;
                std::memcpy(&ks, kr + 128, 4);
                out_scales[j] = ks;
            }
        });
    sync_if_needed(stream, event, "ernie5_5_idx_keys_dequant_fp8");
}

void ernie5_5_idx_reduce_relu(const float* dots, const float* w, const float* k_scales, const int32_t* steps,
                              int64_t ns, int n_heads, int64_t nk, int64_t k0, int64_t sc_stride, float* scores,
                              void* stream) {
    if (ns <= 0 || nk <= 0) return;
    constexpr int WG = 256;
    const int H = n_heads;
    const int64_t n_tiles = (nk + WG - 1) / WG;
    const auto event = queue_for(stream).submit([&](sycl::handler& hd) {
        sycl::local_accessor<float, 1> lw(sycl::range<1>((size_t) H), hd);
        hd.parallel_for(sycl::nd_range<2>({(size_t) ns, (size_t) (n_tiles * WG)}, {1, (size_t) WG}),
                        [=](sycl::nd_item<2> it) {
            const int64_t t = (int64_t) it.get_group(0);
            const int lid = (int) it.get_local_id(1);
            if (lid < H) lw[lid] = w[t * H + lid];
            sycl::group_barrier(it.get_group());
            const int64_t j = (int64_t) it.get_group(1) * WG + lid;
            if (j >= nk) return;
            const int64_t b = k0 + j;
            const int64_t n_bid = steps[t * kStepCount + kStepNBid];
            if (b >= n_bid || b >= sc_stride) return;
            const float* dt = dots + (t * H) * nk + j;
            float acc = 0.0f;
            for (int h = 0; h < H; ++h) {
                const float d = dt[(int64_t) h * nk];
                acc = sycl::fma(d > 0.0f ? d : 0.0f, lw[h], acc);
            }
            if (k_scales != nullptr) acc *= k_scales[j];
            scores[t * sc_stride + b] = acc;
        });
    });
    sync_if_needed(stream, event, "ernie5_5_idx_reduce_relu");
}

void ernie5_5_transpose_01(const float* src, float* dst, int64_t a, int64_t b, int64_t c, void* stream) {
    if (a <= 0 || b <= 0 || c <= 0) return;
    const auto event = queue_for(stream).parallel_for(sycl::range<1>((size_t) (a * b * c)), [=](sycl::id<1> id) {
        const int64_t idx = (int64_t) id[0], col = idx % c, ab = idx / c, i = ab / b, j = ab % b;
        dst[(j * a + i) * c + col] = src[idx];
    });
    sync_if_needed(stream, event, "ernie5_5_transpose_01");
}

void ernie5_5_hca_unpack_kv_tile_fp8(const uint8_t* win_ring_584, const uint8_t* chunk_rows_584,
                                     const uint8_t* comp_584, int64_t pos0, int64_t win_base, int64_t n_win,
                                     int64_t j0, int64_t nk, int64_t pad_nk, int window, uint16_t* k_bf16,
                                     uint16_t* v_t_bf16, void* stream) {
    if (pad_nk <= 0) return;
    constexpr int D = 512, PER = D / WARP, NSG = 8, WG = NSG * WARP;
    const int64_t n_wg = (pad_nk + NSG - 1) / NSG;
    const auto event = queue_for(stream).parallel_for(
        sycl::nd_range<1>((size_t) n_wg * WG, WG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int warp = (int) sg.get_group_linear_id(), lane = (int) sg.get_local_linear_id();
            const int64_t u = (int64_t) it.get_group(0) * NSG + warp;
            if (u >= pad_nk) return;
            uint16_t bv[PER];
            if (u >= nk) {
                for (int i = 0; i < PER; ++i) bv[i] = 0;
            } else {
                const int64_t j = j0 + u;
                const uint8_t* row = nullptr;
                if (j < n_win) {
                    const int64_t q_pos = win_base + j;
                    row = q_pos < pos0 ? win_ring_584 + (q_pos % window) * 584
                                       : chunk_rows_584 + (q_pos - pos0) * 584;
                } else {
                    row = comp_584 + (j - n_win) * 584;
                }
                if (lane < 28) {
                    const float sc = e8m0_dev(row[576 + (lane >> 2)]);
                    uint32_t words[4];
                    std::memcpy(words, row + (int64_t) lane * PER, 16);
                    for (int w = 0; w < 4; ++w) {
                        const uint32_t wd = words[w];
                        bv[4 * w + 0] = f16_from_f32(sycl::clamp(e4m3_to_f32_fast((uint8_t) (wd & 0xFFu)) * sc, -65504.0f, 65504.0f));
                        bv[4 * w + 1] = f16_from_f32(sycl::clamp(e4m3_to_f32_fast((uint8_t) ((wd >> 8) & 0xFFu)) * sc, -65504.0f, 65504.0f));
                        bv[4 * w + 2] = f16_from_f32(sycl::clamp(e4m3_to_f32_fast((uint8_t) ((wd >> 16) & 0xFFu)) * sc, -65504.0f, 65504.0f));
                        bv[4 * w + 3] = f16_from_f32(sycl::clamp(e4m3_to_f32_fast((uint8_t) ((wd >> 24) & 0xFFu)) * sc, -65504.0f, 65504.0f));
                    }
                } else {
                    const uint8_t* rp = row + 448 + (int64_t) (lane - 28) * PER * 2;
                    for (int i = 0; i < PER; ++i) {
                        uint16_t bits = 0;
                        std::memcpy(&bits, rp + (int64_t) i * 2, 2);
                        bv[i] = f16_from_f32(sycl::clamp(f32_from_bf16(bits), -65504.0f, 65504.0f));
                    }
                }
            }
            const int64_t d0 = (int64_t) lane * PER;
            uint16_t* kd = k_bf16 + u * D + d0;
            for (int i = 0; i < PER; ++i) {
                kd[i] = bv[i];
                v_t_bf16[(d0 + i) * pad_nk + u] = bv[i];
            }
        });
    sync_if_needed(stream, event, "ernie5_5_hca_unpack_kv_tile_fp8");
}

void ernie5_5_hca_unpack_kv_tile_bf16(const uint16_t* win_ring, const uint16_t* chunk_rows, const uint16_t* comp,
                                      int64_t pos0, int64_t win_base, int64_t n_win, int64_t j0, int64_t nk,
                                      int64_t pad_nk, int window, uint16_t* k_bf16, uint16_t* v_t_bf16, void* stream) {
    if (pad_nk <= 0) return;
    constexpr int D = 512, PER = D / WARP, NSG = 8, WG = NSG * WARP;
    const int64_t n_wg = (pad_nk + NSG - 1) / NSG;
    const auto event = queue_for(stream).parallel_for(
        sycl::nd_range<1>((size_t) n_wg * WG, WG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int warp = (int) sg.get_group_linear_id(), lane = (int) sg.get_local_linear_id();
            const int64_t u = (int64_t) it.get_group(0) * NSG + warp;
            if (u >= pad_nk) return;
            uint16_t bv[PER];
            if (u >= nk) {
                for (int i = 0; i < PER; ++i) bv[i] = 0;
            } else {
                const int64_t j = j0 + u;
                const uint16_t* row = nullptr;
                if (j < n_win) {
                    const int64_t q_pos = win_base + j;
                    row = q_pos < pos0 ? win_ring + (q_pos % window) * D : chunk_rows + (q_pos - pos0) * D;
                } else {
                    row = comp + (j - n_win) * D;
                }
                const uint16_t* rp = row + (int64_t) lane * PER;
                for (int i = 0; i < PER; ++i)
                    bv[i] = f16_from_f32(sycl::clamp(f32_from_bf16(rp[i]), -65504.0f, 65504.0f));
            }
            const int64_t d0 = (int64_t) lane * PER;
            uint16_t* kd = k_bf16 + u * D + d0;
            for (int i = 0; i < PER; ++i) {
                kd[i] = bv[i];
                v_t_bf16[(d0 + i) * pad_nk + u] = bv[i];
            }
        });
    sync_if_needed(stream, event, "ernie5_5_hca_unpack_kv_tile_bf16");
}

void ernie5_5_hca_tile_softmax(const float* scores, const float* sink, int64_t pos0, int64_t win_base, int64_t n_win,
                               int64_t j0, int64_t nk, int64_t pad_nk, int n_heads, int window, int ratio, float scale,
                               int64_t n_tokens, bool first_tile, float* m_buf, float* l_buf, float* o_acc,
                               uint16_t* p_bf16, void* stream) {
    if (n_tokens <= 0 || n_heads <= 0 || pad_nk <= 0) return;
    constexpr int D = 512, NSG = 4, WG = NSG * WARP;
    const int64_t M = n_tokens * n_heads;
    const int64_t n_wg = (M + NSG - 1) / NSG;
    const auto event = queue_for(stream).parallel_for(
        sycl::nd_range<1>((size_t) n_wg * WG, WG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int warp = (int) sg.get_group_linear_id(), lane = (int) sg.get_local_linear_id();
            const int64_t row = (int64_t) it.get_group(0) * NSG + warp;
            if (row >= M) return;
            const int64_t t = row / n_heads;
            const int64_t h = row % n_heads;
            const int64_t p = pos0 + t;
            const int64_t w_lo = std::max<int64_t>(0, p + 1 - window) - win_base;
            const int64_t w_hi = p - win_base;
            const int64_t c_hi = (p + 1) / ratio;
            const float* srow = scores + row * pad_nk;
            uint16_t* prow = p_bf16 + row * pad_nk;
            float tmax = -INFINITY;
            for (int64_t u = lane; u < nk; u += WARP) {
                const int64_t j = j0 + u;
                const bool valid = (j >= w_lo && j <= w_hi) || (j >= n_win && j < n_win + c_hi);
                if (valid) tmax = sycl::fmax(tmax, srow[u] * scale);
            }
            tmax = sycl::reduce_over_group(sg, tmax, sycl::maximum<float>());
            const float m_prev = first_tile ? sink[h] : m_buf[row];
            const float l_prev = first_tile ? 1.0f : l_buf[row];
            const float m_new = sycl::fmax(m_prev, tmax);
            const float corr = (m_prev > -INFINITY) ? sycl::exp(m_prev - m_new) : 0.0f;
            if (!first_tile && corr < 1.0f) {
                float* orow = o_acc + row * D;
                for (int d = lane; d < D; d += WARP) orow[d] *= corr;
            }
            float lsum = 0.0f;
            for (int64_t u = lane; u < pad_nk; u += WARP) {
                float e = 0.0f;
                if (u < nk) {
                    const int64_t j = j0 + u;
                    const bool valid = (j >= w_lo && j <= w_hi) || (j >= n_win && j < n_win + c_hi);
                    if (valid) {
                        e = sycl::exp(srow[u] * scale - m_new);
                        lsum += e;
                    }
                }
                prow[u] = f16_from_f32(e);
            }
            const float l_new = l_prev * corr + sycl::reduce_over_group(sg, lsum, sycl::plus<float>());
            if (lane == 0) {
                m_buf[row] = m_new;
                l_buf[row] = l_new;
            }
        });
    sync_if_needed(stream, event, "ernie5_5_hca_tile_softmax");
}

void ernie5_5_hca_inv_scale_rows(float* o, const float* l_buf, int64_t rows, int64_t dim, void* stream) {
    if (rows <= 0 || dim <= 0) return;
    const auto event = queue_for(stream).parallel_for(sycl::range<1>((size_t) (rows * dim)), [=](sycl::id<1> id) {
        const int64_t idx = (int64_t) id[0], r = idx / dim;
        const float l = l_buf[r];
        o[idx] *= (l > 0.0f ? 1.0f / l : 0.0f);
    });
    sync_if_needed(stream, event, "ernie5_5_hca_inv_scale_rows");
}

}  // namespace strata::kernels

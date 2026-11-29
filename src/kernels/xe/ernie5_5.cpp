// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/kernels/xe/ernie5_5.cpp - see include/strata/kernels/ernie5_5.hpp.
//
// The two attentions keep one sub-group of 32 a run of rows, online softmax in each, and the work-group's eight runs
// joined through local memory with the sink at the end: no row count bounds the local memory, so a 1 M-token HCA
// context (8192 blocks and the window) runs as a 32 K one does.
#include "strata/kernels/ernie5_5.hpp"
#include "strata/kernels/qk_norm_rope.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/core/runtime.hpp"
#define STRATA_DEVICE_ARCH_TAG_TU xe_ernie5_5
#include "strata/kernels/device_arch_tag.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>

namespace strata::kernels {
namespace {

constexpr int WARP = 32;

sycl::queue& queue_for(void* stream) { return core::Runtime::get().stream(stream); }
void sync_if_needed(void* stream, const sycl::event& event, const char* what) {
    if (!stream) core::Runtime::get().wait(event, what);
}

inline float sigmoid(float x) { return 1.0f / (1.0f + sycl::exp(-x)); }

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
    const auto event = queue_for(stream).parallel_for(sycl::range<1>((size_t) (n_tokens * H * dim)), [=](sycl::id<1> id) {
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

void ernie5_5_idx_steps(const int32_t* steps_in, int64_t n_tokens, int window, int top_k, int32_t* steps_out,
                        void* stream) {
    if (n_tokens <= 0) return;
    if (window < 0 || top_k <= 0) throw core::DeviceError("ernie5_5_idx_steps: window and top_k");
    const auto event = queue_for(stream).parallel_for(sycl::range<1>((size_t) n_tokens), [=](sycl::id<1> id) {
        const int64_t t = (int64_t) id[0];
        const int32_t p = steps_in[t * kStepCount + kStepPos];
        const int32_t n = p >= 0 ? sycl::max(p + 1 - window, 0) : 0;
        int32_t* o = steps_out + t * kStepCount;
        o[kStepPos] = p;
        o[kStepNBid] = n;
        o[kStepNKv] = n;
        o[kStepWidth] = n < top_k ? n : top_k;
    });
    sync_if_needed(stream, event, "ernie5_5_idx_steps");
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
    const auto event = queue_for(stream).parallel_for(
        sycl::nd_range<1>((size_t) n_tokens * WG, WG), [=](sycl::nd_item<1> it) {
            const int64_t t = (int64_t) it.get_group(0);
            const int lid = (int) it.get_local_id(0);
            const auto g = it.get_group();
            const int64_t n = steps[t * kStepCount + kStepNBid];
            const int k = (int) (n < top_k ? n : (int64_t) top_k);
            const float* s = scores + t * stride;
            int32_t* out = ids + t * top_k;
            // the scores as unsigned keys in the floats' order
            auto key = [&](int64_t i) {
                const uint32_t u = sycl::bit_cast<uint32_t>(s[i]);
                return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
            };
            // the k-th largest key, one bit at a time from the top: the largest K with count(key >= K) >= k
            uint32_t kth = 0;
            if (k > 0 && k < n) {
                for (int bit = 31; bit >= 0; --bit) {
                    const uint32_t cand = kth | (1u << bit);
                    int c = 0;
                    for (int64_t i = lid; i < n; i += WG) c += key(i) >= cand;
                    c = sycl::reduce_over_group(g, c, sycl::plus<int>());
                    if (c >= k) kth = cand;
                }
            }
            // each work-item a run of cells: the ones above the k-th, then the ties at it from the lowest cell,
            // written in ascending cell order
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
        constexpr float lut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
        auto val = [&](uint8_t code) { return (code & 8 ? -lut[code & 7] : lut[code & 7]) * sc; };
        out[r * k + c] = (uint16_t) (sycl::bit_cast<uint32_t>(val(q & 15)) >> 16);
        out[r * k + c + 1] = (uint16_t) (sycl::bit_cast<uint32_t>(val(q >> 4)) >> 16);
    });
    sync_if_needed(stream, event, "ernie5_5_mxfp4_bf16");
}

}  // namespace strata::kernels

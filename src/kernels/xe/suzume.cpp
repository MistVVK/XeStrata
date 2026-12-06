// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/kernels/xe/suzume.cpp - hardware-independent SYCL kernels for Suzume-1Bv0 (`suzume.hpp`).
#include "strata/kernels/suzume.hpp"
#include "strata/core/runtime.hpp"
#define STRATA_DEVICE_ARCH_TAG_TU xe_suzume
#include "strata/kernels/device_arch_tag.hpp"

#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdint>

namespace strata::kernels {
namespace {

sycl::queue& queue_for(void* stream) {
    return core::Runtime::get().stream(stream);
}

inline float dev_bf16_round(float x) noexcept {
    uint32_t u = sycl::bit_cast<uint32_t>(x);
    if ((u & 0x7F800000u) == 0x7F800000u) {
        if ((u & 0x007FFFFFu) != 0u) u |= 0x00400000u;
        u &= 0xFFFF0000u;
    } else {
        const uint32_t lsb = (u >> 16) & 1u;
        u += 0x7FFFu + lsb;
        u &= 0xFFFF0000u;
    }
    return sycl::bit_cast<float>(u);
}

inline float dev_sigmoid(float x) noexcept {
    return 1.0f / (1.0f + sycl::exp(-x));
}

}  // namespace

void suzume_reservoir_step(const float* u_raw, const float* input_scale, const float* lam_real, const float* lam_imag,
                           float* s_re, float* s_im, float* feat_out, int64_t T, int64_t R, bool bf16_round_feat,
                           void* stream) {
    if (T <= 0 || R <= 0) return;
    if (!u_raw || !input_scale || !lam_real || !lam_imag || !s_re || !s_im || !feat_out)
        throw core::DeviceError("suzume_reservoir_step: null pointer");
    auto& q = queue_for(stream);
    // All R channels are independent; keeping (re, im) in registers per channel avoids intermediate memory traffic
    // and keeps exact FP32 recurrence parity for both T=1 decode and T=512 prefill chunks.
    const sycl::event e = q.parallel_for(sycl::range<1>(static_cast<size_t>(R)), [=](sycl::id<1> id) {
        const int64_t r = static_cast<int64_t>(id[0]);
        const float sc = input_scale[r];
        const float lr = lam_real[r];
        const float li = lam_imag[r];
        float re = s_re[r];
        float im = s_im[r];
        for (int64_t t = 0; t < T; ++t) {
            const float u = u_raw[t * R + r] * sc;
            const float nre = lr * re - li * im + u;
            const float nim = lr * im + li * re;
            re = nre;
            im = nim;
            const float f = sycl::tanh(re);
            feat_out[t * R + r] = bf16_round_feat ? dev_bf16_round(f) : f;
        }
        s_re[r] = re;
        s_im[r] = im;
    });
    if (!stream) core::Runtime::get().wait(e, "suzume_reservoir_step");
}

void suzume_gated_residual_add(float* h, const float* o, const float* g, int64_t n, void* stream) {
    if (n <= 0) return;
    if (!h || !o || !g) throw core::DeviceError("suzume_gated_residual_add: null pointer");
    auto& q = queue_for(stream);
    const sycl::event e = q.parallel_for(sycl::range<1>(static_cast<size_t>(n)), [=](sycl::id<1> id) {
        const int64_t i = static_cast<int64_t>(id[0]);
        h[i] += o[i] * dev_sigmoid(g[i]);
    });
    if (!stream) core::Runtime::get().wait(e, "suzume_gated_residual_add");
}

void suzume_sda_read(const float* q_raw, const float* gate_raw, float gate_bias, const float* fast, const float* keys,
                     const float* values, int64_t cap_used, float scale, float* mixed_out, int64_t n, int64_t key_dim,
                     int64_t value_dim, bool bf16_round_out, void* stream) {
    if (n <= 0) return;
    if (!q_raw || !gate_raw || !fast || !mixed_out || key_dim <= 0 || value_dim <= 0 ||
        (cap_used > 0 && (!keys || !values)))
        throw core::DeviceError("suzume_sda_read: invalid arguments");
    if (key_dim > 256 || cap_used > 1024)
        throw core::DeviceError("suzume_sda_read: key_dim or cap_used exceeds kernel scratch limit");

    auto& q = queue_for(stream);
    constexpr int kWg = 128;
    const size_t n_groups = static_cast<size_t>(n);
    const sycl::event e = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> q_norm(sycl::range<1>(static_cast<size_t>(key_dim)), h);
        sycl::local_accessor<float, 1> w_key(sycl::range<1>(static_cast<size_t>(key_dim)), h);
        sycl::local_accessor<float, 1> weights(sycl::range<1>(static_cast<size_t>(cap_used > 0 ? cap_used : 1)), h);
        sycl::local_accessor<float, 1> red(sycl::range<1>(kWg), h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>(n_groups * kWg), sycl::range<1>(kWg)),
                       [=](sycl::nd_item<1> it) {
            const int64_t row = static_cast<int64_t>(it.get_group(0));
            const int tid = static_cast<int>(it.get_local_id(0));
            const float* qr = q_raw + row * key_dim;

            // 1. L2-normalize q (eps = 1e-12f, matching torch.nn.functional.normalize default)
            float sum_sq = 0.0f;
            for (int64_t k = tid; k < key_dim; k += kWg) {
                const float v = qr[k];
                sum_sq += v * v;
            }
            red[tid] = sum_sq;
            sycl::group_barrier(it.get_group());
            for (int s = kWg / 2; s > 0; s >>= 1) {
                if (tid < s) red[tid] += red[tid + s];
                sycl::group_barrier(it.get_group());
            }
            const float inv_norm = 1.0f / sycl::fmax(sycl::sqrt(red[0]), 1e-12f);
            for (int64_t k = tid; k < key_dim; k += kWg) q_norm[k] = qr[k] * inv_norm;
            sycl::group_barrier(it.get_group());

            if (cap_used <= 0) {
                for (int64_t v = tid; v < value_dim; v += kWg) {
                    float acc = 0.0f;
                    for (int64_t k = 0; k < key_dim; ++k) acc += q_norm[k] * fast[k * value_dim + v];
                    mixed_out[row * value_dim + v] = bf16_round_out ? dev_bf16_round(acc) : acc;
                }
                return;
            }

            // 2. Softmax attention scores over retained archive entries [0, cap_used)
            float local_max = -1e30f;
            for (int64_t c = tid; c < cap_used; c += kWg) {
                const float* kc = keys + c * key_dim;
                float dot = 0.0f;
                for (int64_t k = 0; k < key_dim; ++k) dot += q_norm[k] * kc[k];
                const float sc = dot * scale;
                weights[c] = sc;
                if (sc > local_max) local_max = sc;
            }
            red[tid] = local_max;
            sycl::group_barrier(it.get_group());
            for (int s = kWg / 2; s > 0; s >>= 1) {
                if (tid < s && red[tid + s] > red[tid]) red[tid] = red[tid + s];
                sycl::group_barrier(it.get_group());
            }
            const float mx = red[0];

            float local_sum = 0.0f;
            for (int64_t c = tid; c < cap_used; c += kWg) {
                const float ex = sycl::exp(weights[c] - mx);
                weights[c] = ex;
                local_sum += ex;
            }
            red[tid] = local_sum;
            sycl::group_barrier(it.get_group());
            for (int s = kWg / 2; s > 0; s >>= 1) {
                if (tid < s) red[tid] += red[tid + s];
                sycl::group_barrier(it.get_group());
            }
            const float inv_sum = 1.0f / red[0];
            for (int64_t c = tid; c < cap_used; c += kWg) weights[c] *= inv_sum;
            sycl::group_barrier(it.get_group());

            // 3. w_key = weights @ keys
            for (int64_t k = tid; k < key_dim; k += kWg) {
                float acc = 0.0f;
                for (int64_t c = 0; c < cap_used; ++c) acc += weights[c] * keys[c * key_dim + k];
                w_key[k] = acc;
            }
            sycl::group_barrier(it.get_group());

            // 4. fast_out = q @ fast, corr = weights @ values - w_key @ fast, mixed = fast_out + gate * corr
            const float gate = dev_sigmoid(gate_raw[row] + gate_bias);
            for (int64_t v = tid; v < value_dim; v += kWg) {
                float f_out = 0.0f;
                float wk_f = 0.0f;
                for (int64_t k = 0; k < key_dim; ++k) {
                    const float fv = fast[k * value_dim + v];
                    f_out += q_norm[k] * fv;
                    wk_f += w_key[k] * fv;
                }
                float w_val = 0.0f;
                for (int64_t c = 0; c < cap_used; ++c) w_val += weights[c] * values[c * value_dim + v];
                const float out = f_out + gate * (w_val - wk_f);
                mixed_out[row * value_dim + v] = bf16_round_out ? dev_bf16_round(out) : out;
            }
        });
    });
    if (!stream) core::Runtime::get().wait(e, "suzume_sda_read");
}

void suzume_sda_pending_add(const float* x, float* pending, float* pooled_out, int64_t n, int64_t D, int64_t block_size,
                            bool finalize, void* stream) {
    if (n <= 0 || D <= 0) return;
    if (!x || !pending || (finalize && !pooled_out))
        throw core::DeviceError("suzume_sda_pending_add: null pointer");
    auto& q = queue_for(stream);
    const float inv_bs = 1.0f / static_cast<float>(block_size);
    const sycl::event e = q.parallel_for(sycl::range<1>(static_cast<size_t>(D)), [=](sycl::id<1> id) {
        const int64_t d = static_cast<int64_t>(id[0]);
        float acc = pending[d];
        for (int64_t t = 0; t < n; ++t) acc += x[t * D + d];
        if (finalize) {
            pooled_out[d] = dev_bf16_round(acc * inv_bs);
            pending[d] = 0.0f;
        } else {
            pending[d] = acc;
        }
    });
    if (!stream) core::Runtime::get().wait(e, "suzume_sda_pending_add");
}

void suzume_sda_write(const float* k_raw, const float* v_raw, float* fast, float* keys, float* values, int64_t slot,
                      int64_t capacity, float beta, int64_t key_dim, int64_t value_dim, void* stream) {
    if (!k_raw || !v_raw || !fast || key_dim <= 0 || value_dim <= 0)
        throw core::DeviceError("suzume_sda_write: invalid arguments");
    if (key_dim > 256 || value_dim > 512)
        throw core::DeviceError("suzume_sda_write: key_dim or value_dim exceeds kernel scratch limit");

    auto& q = queue_for(stream);
    constexpr int kWg = 128;
    const sycl::event e = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> k_norm(sycl::range<1>(static_cast<size_t>(key_dim)), h);
        sycl::local_accessor<float, 1> delta_v(sycl::range<1>(static_cast<size_t>(value_dim)), h);
        sycl::local_accessor<float, 1> red(sycl::range<1>(kWg), h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>(kWg), sycl::range<1>(kWg)), [=](sycl::nd_item<1> it) {
            const int tid = static_cast<int>(it.get_local_id(0));
            // 1. L2-normalize k
            float sum_sq = 0.0f;
            for (int64_t k = tid; k < key_dim; k += kWg) {
                const float x = k_raw[k];
                sum_sq += x * x;
            }
            red[tid] = sum_sq;
            sycl::group_barrier(it.get_group());
            for (int s = kWg / 2; s > 0; s >>= 1) {
                if (tid < s) red[tid] += red[tid + s];
                sycl::group_barrier(it.get_group());
            }
            const float inv_norm = 1.0f / sycl::fmax(sycl::sqrt(red[0]), 1e-12f);
            for (int64_t k = tid; k < key_dim; k += kWg) k_norm[k] = k_raw[k] * inv_norm;
            sycl::group_barrier(it.get_group());

            // 2. delta_v[v] = beta * (v_raw[v] - sum_k k_norm[k] * fast[k, v])
            for (int64_t v = tid; v < value_dim; v += kWg) {
                float pred = 0.0f;
                for (int64_t k = 0; k < key_dim; ++k) pred += k_norm[k] * fast[k * value_dim + v];
                delta_v[v] = beta * (v_raw[v] - pred);
            }
            sycl::group_barrier(it.get_group());

            // 3. fast[k, v] += k_norm[k] * delta_v[v]
            const int64_t total = key_dim * value_dim;
            for (int64_t idx = tid; idx < total; idx += kWg) {
                const int64_t k = idx / value_dim;
                const int64_t v = idx % value_dim;
                fast[idx] += k_norm[k] * delta_v[v];
            }

            // 4. Write archive slot if selected by Algorithm R
            if (slot >= 0 && slot < capacity && keys && values) {
                for (int64_t k = tid; k < key_dim; k += kWg) keys[slot * key_dim + k] = k_norm[k];
                for (int64_t v = tid; v < value_dim; v += kWg) values[slot * value_dim + v] = v_raw[v];
            }
        });
    });
    if (!stream) core::Runtime::get().wait(e, "suzume_sda_write");
}

void suzume_logit_add_one(float* logits, int64_t row, int64_t vocab, int32_t token_id, float delta, void* stream) {
    if (!logits || row < 0 || vocab <= 0 || token_id < 0 || token_id >= vocab || delta == 0.0f) return;
    auto& q = queue_for(stream);
    const int64_t off = row * vocab + static_cast<int64_t>(token_id);
    const sycl::event e = q.single_task([=]() { logits[off] += delta; });
    if (!stream) core::Runtime::get().wait(e, "suzume_logit_add_one");
}

void suzume_logit_add_batch(float* logits, int64_t vocab, const int32_t* rows, const int32_t* token_ids,
                            const float* deltas, int64_t n_boosts, void* stream) {
    if (!logits || vocab <= 0 || !rows || !token_ids || !deltas || n_boosts <= 0) return;
    auto& q = queue_for(stream);
    // TokenBinding produces at most 1 boost per row, so every (row, token_id) target is distinct.
    const sycl::event e = q.parallel_for(sycl::range<1>(static_cast<size_t>(n_boosts)), [=](sycl::id<1> id) {
        const int64_t i = static_cast<int64_t>(id[0]);
        const int64_t r = static_cast<int64_t>(rows[i]);
        const int64_t tok = static_cast<int64_t>(token_ids[i]);
        if (r >= 0 && tok >= 0 && tok < vocab) logits[r * vocab + tok] += deltas[i];
    });
    if (!stream) core::Runtime::get().wait(e, "suzume_logit_add_batch");
}

void suzume_f32_to_bf16(const float* src, uint16_t* dst, int64_t n, void* stream) {
    if (n <= 0) return;
    if (!src || !dst) throw core::DeviceError("suzume_f32_to_bf16: null pointer");
    auto& q = queue_for(stream);
    const sycl::event e = q.parallel_for(sycl::range<1>(static_cast<size_t>(n)), [=](sycl::id<1> id) {
        const int64_t i = static_cast<int64_t>(id[0]);
        const float r = dev_bf16_round(src[i]);
        dst[i] = static_cast<uint16_t>(sycl::bit_cast<uint32_t>(r) >> 16);
    });
    if (!stream) core::Runtime::get().wait(e, "suzume_f32_to_bf16");
}

void suzume_embed_bf16(const uint16_t* table, const int32_t* token_ids, float* out, int64_t T, int64_t D,
                       int64_t vocab, void* stream) {
    if (T <= 0 || D <= 0) return;
    if (!table || !token_ids || !out || vocab <= 0)
        throw core::DeviceError("suzume_embed_bf16: invalid arguments");
    auto& q = queue_for(stream);
    const int64_t total = T * D;
    const sycl::event e = q.parallel_for(sycl::range<1>(static_cast<size_t>(total)), [=](sycl::id<1> id) {
        const int64_t idx = static_cast<int64_t>(id[0]);
        const int64_t t = idx / D;
        const int64_t d = idx % D;
        const int32_t tok = token_ids[t];
        if (tok >= 0 && static_cast<int64_t>(tok) < vocab) {
            const uint32_t bits = static_cast<uint32_t>(table[static_cast<int64_t>(tok) * D + d]) << 16;
            out[idx] = sycl::bit_cast<float>(bits);
        } else {
            out[idx] = 0.0f;
        }
    });
    if (!stream) core::Runtime::get().wait(e, "suzume_embed_bf16");
}

}  // namespace strata::kernels

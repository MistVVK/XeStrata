// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 ruc1j
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/kernels/xe/native_moe.cpp - the Xe port of Strata's src/kernels/cuda/native_moe.cu: the MoE weighted combination with
// the arithmetic of ggml-cuda's moe-weighted-reduction.cu at pinned llama.cpp 3cf03257 (MIT License, Copyright (c)
// 2023-2026 The ggml authors, see third_party/main/ggml/LICENSE): parts[0] * w[0], then each further expert's product
// added in order, then the shared output.
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/shared_expert.hpp"
#include "strata/core/runtime.hpp"
#define STRATA_DEVICE_ARCH_TAG_TU xe_native_moe
#include "strata/kernels/device_arch_tag.hpp"
#include "strata/kernels/rows_cols.hpp"
#include "strata/platform/env.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>

namespace strata::kernels {
namespace {

bool valid_span(const void* p, size_t bytes) {
    const auto address = reinterpret_cast<uintptr_t>(p);
    return p && address % alignof(float) == 0 && bytes <= UINTPTR_MAX - address;
}
bool overlap(const void* a, size_t an, const void* b, size_t bn) {
    const auto ap = reinterpret_cast<uintptr_t>(a), bp = reinterpret_cast<uintptr_t>(b);
    return ap < bp + bn && bp < ap + an;
}

// The one combination of the routed experts' outputs, for the decode, the MTP head and the prompt alike: one output
// element, part(e) expert e's value for it, shared its shared output (or null), gate its raw gate; in FP32 as ggml's,
// parts[0] w[0], then each further expert's product, then the shared output.
template <typename Part>
inline float combine(Part part, const float* w, int k, const float* shared, const float* gate) {
    // Guard w[e] == 0.0f so CED-deferred expert slots (id = -1, weight = 0) never load unwritten parts rows.
    const float w0 = w[0];
    float sum = w0 != 0.0f ? (part(0) * w0) : 0.0f;
    for (int expert = 1; expert < k; ++expert) {
        const float we = w[expert];
        if (we != 0.0f) sum += part(expert) * we;
    }
    if (shared) {
        float sv = *shared;
        if (gate) sv = sv * (1.0f / (1.0f + sycl::native::exp(-*gate)));   // sigmoid_scale_rows, rounded before the add
        sum += sv;
    }
    return sum;
}

// slot: the parts' rows by (token, expert), slot[tk k + e] (Qwen3.8-Flash-Next's prompt: its experts' outputs in
// expert order), else token tk's k rows in turn
sycl::event launch(sycl::queue& queue, const float* parts, const float* weights, const float* shared, float* output,
                   int64_t n_embd, int k, int n_tok, const float* shared_gate = nullptr,
                   const int32_t* slot = nullptr, bool add_out = false) {
    static const bool vec_on = strata::env_auto("EXPERT_STREAM_OVERLAP") != 0;
    const auto a16 = [](const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u; };
    if (vec_on && n_tok >= 1 && (n_embd & 3) == 0 && k <= 16 && a16(parts) && a16(output) &&
        (!shared || a16(shared))) {
        // E5: cache per-token slot/weights/gate in SLM and stream parts/shared/output with 16-byte float4 loads/stores
        // in bit-exact ggml multiply-then-add order.  Small decode windows (n_tok < 32) tile across the n_embd axis
        // (64 threads = 256 elements per WG -> 8 WGs/token at n_embd=2048) so small T fills the GPU; larger prefill
        // batches keep 1 WG/token to load per-token metadata once.
        const int64_t n4 = n_embd >> 2;
        if (n_tok < 32) {
            constexpr int kWg = 64;
            const int64_t n_tiles = (n4 + kWg - 1) / kWg;
            return queue.submit([&](sycl::handler& h) {
                sycl::local_accessor<int64_t, 1> sh_row(sycl::range<1>(16), h);
                sycl::local_accessor<float, 1> sh_w(sycl::range<1>(16), h);
                sycl::local_accessor<float, 1> sh_sg(sycl::range<1>(1), h);
                h.parallel_for(sycl::nd_range<2>({(size_t) n_tok, (size_t) (n_tiles * kWg)}, {1, kWg}),
                               [=](sycl::nd_item<2> it) [[sycl::reqd_work_group_size(1, kWg)]] {
                                   const int64_t tk = (int64_t) it.get_group(0);
                                   const int tid = (int) it.get_local_id(1);
                                   if (tid < k) {
                                       const float we = weights[tk * k + tid];
                                       sh_w[tid] = we;
                                       sh_row[tid] = (we != 0.0f) ? (slot ? (int64_t) slot[tk * k + tid] : (tk * k + tid))
                                                                  : -1;
                                   }
                                   if (tid == 0) {
                                       sh_sg[0] = shared_gate ? (1.0f / (1.0f + sycl::native::exp(-shared_gate[tk]))) : 1.0f;
                                   }
                                   sycl::group_barrier(it.get_group());
                                   const int64_t c4 = (int64_t) it.get_global_id(1);
                                   if (c4 >= n4) return;
                                   const float sg_scale = sh_sg[0];
                                   const auto* p4 = reinterpret_cast<const sycl::float4*>(parts);
                                   const auto* s4 = shared ? reinterpret_cast<const sycl::float4*>(shared) : nullptr;
                                   auto* o4 = reinterpret_cast<sycl::float4*>(output);
                                   const float w0 = sh_w[0];
                                   sycl::float4 sum(0.0f);
                                   if (w0 != 0.0f) {
                                       const sycl::float4 v0 = p4[sh_row[0] * n4 + c4];
                                       sum = sycl::float4(v0.x() * w0, v0.y() * w0, v0.z() * w0, v0.w() * w0);
                                   }
                                   for (int e = 1; e < k; ++e) {
                                       const float we = sh_w[e];
                                       if (we != 0.0f) {
                                           const sycl::float4 ve = p4[sh_row[e] * n4 + c4];
                                           sum = sycl::float4(sum.x() + ve.x() * we, sum.y() + ve.y() * we,
                                                              sum.z() + ve.z() * we, sum.w() + ve.w() * we);
                                       }
                                   }
                                   if (s4 != nullptr) {
                                       sycl::float4 sv = s4[tk * n4 + c4];
                                       if (shared_gate != nullptr) {
                                           sv = sycl::float4(sv.x() * sg_scale, sv.y() * sg_scale, sv.z() * sg_scale,
                                                             sv.w() * sg_scale);
                                       }
                                       sum = sycl::float4(sum.x() + sv.x(), sum.y() + sv.y(), sum.z() + sv.z(),
                                                          sum.w() + sv.w());
                                   }
                                   const int64_t oidx = tk * n4 + c4;
                                   if (add_out) {
                                       const sycl::float4 cur = o4[oidx];
                                       o4[oidx] = sycl::float4(cur.x() + sum.x(), cur.y() + sum.y(), cur.z() + sum.z(),
                                                               cur.w() + sum.w());
                                   } else {
                                       o4[oidx] = sum;
                                   }
                               });
            });
        }
        // Use grid.x for the token dimension, which can exceed 65,535 (grid.y on CUDA/HIP).
        constexpr int kWg = 128;
        return queue.submit([&](sycl::handler& h) {
            sycl::local_accessor<int64_t, 1> sh_row(sycl::range<1>(16), h);
            sycl::local_accessor<float, 1> sh_w(sycl::range<1>(16), h);
            sycl::local_accessor<float, 1> sh_sg(sycl::range<1>(1), h);
            h.parallel_for(sycl::nd_range<1>((size_t) n_tok * kWg, kWg),
                           [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(kWg)]] {
                               const int64_t tk = (int64_t) it.get_group(0);
                               const int tid = (int) it.get_local_id(0);
                               if (tid < k) {
                                   const float we = weights[tk * k + tid];
                                   sh_w[tid] = we;
                                   sh_row[tid] = (we != 0.0f) ? (slot ? (int64_t) slot[tk * k + tid] : (tk * k + tid))
                                                              : -1;
                               }
                               if (tid == 0) {
                                   sh_sg[0] = shared_gate ? (1.0f / (1.0f + sycl::native::exp(-shared_gate[tk]))) : 1.0f;
                               }
                               sycl::group_barrier(it.get_group());
                               const float sg_scale = sh_sg[0];
                               const auto* p4 = reinterpret_cast<const sycl::float4*>(parts);
                               const auto* s4 = shared ? reinterpret_cast<const sycl::float4*>(shared) : nullptr;
                               auto* o4 = reinterpret_cast<sycl::float4*>(output);
                               for (int64_t c4 = tid; c4 < n4; c4 += kWg) {
                                   const float w0 = sh_w[0];
                                   sycl::float4 sum(0.0f);
                                   if (w0 != 0.0f) {
                                       const sycl::float4 v0 = p4[sh_row[0] * n4 + c4];
                                       sum = sycl::float4(v0.x() * w0, v0.y() * w0, v0.z() * w0, v0.w() * w0);
                                   }
                                   for (int e = 1; e < k; ++e) {
                                       const float we = sh_w[e];
                                       if (we != 0.0f) {
                                           const sycl::float4 ve = p4[sh_row[e] * n4 + c4];
                                           sum = sycl::float4(sum.x() + ve.x() * we, sum.y() + ve.y() * we,
                                                              sum.z() + ve.z() * we, sum.w() + ve.w() * we);
                                       }
                                   }
                                   if (s4 != nullptr) {
                                       sycl::float4 sv = s4[tk * n4 + c4];
                                       if (shared_gate != nullptr) {
                                           sv = sycl::float4(sv.x() * sg_scale, sv.y() * sg_scale, sv.z() * sg_scale,
                                                             sv.w() * sg_scale);
                                       }
                                       sum = sycl::float4(sum.x() + sv.x(), sum.y() + sv.y(), sum.z() + sv.z(),
                                                          sum.w() + sv.w());
                                   }
                                   const int64_t oidx = tk * n4 + c4;
                                   if (add_out) {
                                       const sycl::float4 cur = o4[oidx];
                                       o4[oidx] = sycl::float4(cur.x() + sum.x(), cur.y() + sum.y(), cur.z() + sum.z(),
                                                               cur.w() + sum.w());
                                   } else {
                                       o4[oidx] = sum;
                                   }
                               }
                           });
        });
    }
    return for_rows_cols(queue, n_tok, n_embd, [=](int64_t tk, int64_t col) {
        const float val = combine([&](int e) {
            return parts[(slot ? int64_t(slot[tk * k + e]) : tk * k + e) * n_embd + col];
        }, weights + tk * k, k, shared ? shared + tk * n_embd + col : nullptr, shared_gate ? shared_gate + tk : nullptr);
        const int64_t idx = tk * n_embd + col;
        output[idx] = add_out ? (output[idx] + val) : val;
    });
}
sycl::queue& explicit_stream(void* stream) {
    if (!stream) throw core::DeviceError("native MoE combine requires an explicit stream");
    return core::Runtime::get().stream(stream);
}

}  // namespace

bool native_moe_fuse_hits() {
    static const bool on = [] {
        const char* v = strata::env_get("FUSE_HITS");
        return v == nullptr || std::strtol(v, nullptr, 10) != 0;
    }();
    return on;
}

namespace {

// native_moe_combine_multi_hits' launch.  kParts false: no `parts` rows are read, an entry is 0.0f + its hit row or
// 0.0f (matching zero-filled parts bit for bit under -fno-fast-math).
template <bool kParts>
void combine_multi_hits(const float* parts, const float* hits, const int32_t* dst, const int32_t* count,
                        const float* weights, const float* shared, float* output, int64_t n_embd, int64_t k, int n_tok,
                        void* stream, const float* shared_gate) {
    constexpr int WG = 256;
    const int cap = n_tok * (int) k;
    const size_t cols = (size_t) ((n_embd + WG - 1) / WG) * WG;
    core::Runtime::get().stream(stream).submit([&](sycl::handler& h) {
        sycl::local_accessor<uint8_t, 1> hit(sycl::range<1>((size_t) cap), h);   // entry -> its part has a hit row
        h.parallel_for(sycl::nd_range<2>({size_t(n_tok), cols}, {1, WG}),
                       [=](sycl::nd_item<2> it) [[sycl::reqd_work_group_size(1, WG)]] {
            const int lid = (int) it.get_local_id(1);
            for (int i = lid; i < cap; i += WG) hit[i] = 0;
            sycl::group_barrier(it.get_group());
            const int n_hit = *count;
            for (int i = lid; i < n_hit; i += WG)
                if (dst[i] >= 0 && dst[i] < cap) hit[dst[i]] = 1;
            sycl::group_barrier(it.get_group());
            const int64_t tk = int64_t(it.get_group(0)), col = int64_t(it.get_global_id(1));
            if (col >= n_embd) return;
            const float* p = kParts ? parts + tk * k * n_embd : nullptr;
            const float* hp = hits + tk * k * n_embd;
            const uint8_t* ht = &hit[(size_t) (tk * k)];
            output[tk * n_embd + col] = combine([&](int e) {
                const int64_t o = int64_t(e) * n_embd + col;
                if constexpr (kParts) return ht[e] ? p[o] + hp[o] : p[o];   // moe_hit_add's sum, then its product
                else return ht[e] ? 0.0f + hp[o] : 0.0f;
            }, weights + tk * k, int(k), shared ? shared + tk * n_embd + col : nullptr,
               shared_gate ? shared_gate + tk : nullptr);
        });
    });
}

}  // namespace

void native_moe_combine_multi_hits(const float* parts, const float* hits, const int32_t* dst, const int32_t* count,
                                   const float* weights, const float* shared, float* output, int64_t n_embd, int64_t k,
                                   int n_tok, void* stream, const float* shared_gate) {
    if (!stream || n_embd <= 0 || k < 1 || k > 16 || n_tok < 1 || (shared_gate && !shared) || !hits || !dst || !count)
        throw std::invalid_argument("native MoE combine (hits) requires a stream, width, 1..16 experts, tokens, hits");
    if (parts != nullptr)
        combine_multi_hits<true>(parts, hits, dst, count, weights, shared, output, n_embd, k, n_tok, stream, shared_gate);
    else
        combine_multi_hits<false>(parts, hits, dst, count, weights, shared, output, n_embd, k, n_tok, stream, shared_gate);
}

void native_moe_combine(const float* parts, const float* weights, const float* shared,
                        float* output, int64_t n_embd, int64_t k, void* stream) {
    if (!stream || n_embd <= 0 || n_embd > std::numeric_limits<int>::max() || k < 1 || k > 16)
        throw std::invalid_argument("native MoE combine requires a stream, positive width and 1..16 experts");
    const size_t row_bytes = size_t(n_embd) * sizeof(float);
    const size_t part_bytes = row_bytes * size_t(k), weight_bytes = size_t(k) * sizeof(float);
    if (!valid_span(parts, part_bytes) || !valid_span(weights, weight_bytes) || !valid_span(output, row_bytes)
            || (shared && !valid_span(shared, row_bytes))
            || overlap(output, row_bytes, parts, part_bytes)
            || overlap(output, row_bytes, weights, weight_bytes)
            || (shared && overlap(output, row_bytes, shared, row_bytes)))
        throw std::invalid_argument("native MoE combine requires aligned spans and disjoint output");
    launch(explicit_stream(stream), parts, weights, shared, output, n_embd, int(k), 1);
}

void native_moe_combine_multi(const float* parts, const float* weights, const float* shared, float* output,
                              int64_t n_embd, int64_t k, int n_tok, void* stream, const float* shared_gate,
                              const int32_t* slot, bool add_out) {
    if (!stream || n_embd <= 0 || k < 1 || k > 16 || n_tok < 1 || (shared_gate && !shared))
        throw std::invalid_argument("native MoE combine (multi) requires a stream, width, 1..16 experts, tokens");
    launch(explicit_stream(stream), parts, weights, shared, output, n_embd, int(k), n_tok, shared_gate, slot, add_out);
}


}  // namespace strata::kernels

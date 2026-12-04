// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/kernels/xe/native_gdn.cpp - the Xe port of Strata's src/kernels/cuda/native_gdn.cu: one gated delta-net step with the
// arithmetic of ggml-cuda's gated_delta_net.cu at pinned llama.cpp 3cf03257 (MIT License, Copyright (c) 2023-2026
// The ggml authors, see third_party/main/ggml/LICENSE).  Each sub-group of 32 owns one (head, column) and keeps its four
// state rows in registers.
//
// CUDA compiled this with --use_fast_math to match ggml-cuda; the Xe version uses the precise exp and sqrt.
#include "strata/kernels/native_gdn.hpp"
#include "strata/core/runtime.hpp"
#define STRATA_DEVICE_ARCH_TAG_TU xe_native_gdn
#include "strata/kernels/device_arch_tag.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace strata::kernels {
namespace {

constexpr int S = 128;
constexpr int WARP = 32;
constexpr int RG = 4;       // row groups per work-group (each owns S / RG = 32 state rows)
constexpr int RPG = S / RG;
constexpr int GS_COLS = 32; // consecutive columns per sub-group (128-byte coalesced state accesses)
constexpr int kWg = GS_COLS * RG;

bool valid_span(const void* pointer, size_t bytes) {
    const auto address = reinterpret_cast<uintptr_t>(pointer);
    return pointer && address % sizeof(float) == 0 && bytes <= UINTPTR_MAX - address;
}
bool overlap(const void* a, size_t an, const void* b, size_t bn) {
    const auto ap = reinterpret_cast<uintptr_t>(a), bp = reinterpret_cast<uintptr_t>(b);
    return ap < bp + bn && bp < ap + an;
}

}  // namespace

void native_gdn_step(float* state, const float* q, const float* k, const float* v,
                     const float* gate, const float* beta, float* output,
                     const GdnShapes& shape, void* stream) {
    if (!stream || shape.S != S || shape.h_k <= 0 || shape.h_v <= 0 ||
        shape.h_v > 65535 || shape.h_v % shape.h_k != 0)
        throw std::invalid_argument("native GDN requires a stream, S=128 and positive divisible head counts <=65535");
    if (!stream) throw core::DeviceError("native GDN requires an explicit stream");
    auto& queue = core::Runtime::get().stream(stream);
    const size_t state_bytes = size_t(S) * S * size_t(shape.h_v) * sizeof(float);
    const size_t qk_bytes = size_t(S) * size_t(shape.h_k) * sizeof(float);
    const size_t output_bytes = size_t(S) * size_t(shape.h_v) * sizeof(float);
    const size_t head_bytes = size_t(shape.h_v) * sizeof(float);
    if (!valid_span(state, state_bytes) || !valid_span(output, output_bytes) ||
        overlap(state, state_bytes, output, output_bytes))
        throw std::invalid_argument("native GDN requires aligned, disjoint state and output spans");
    const void* inputs[] = {q, k, v, gate, beta};
    const size_t bytes[] = {qk_bytes, qk_bytes, output_bytes, head_bytes, head_bytes};
    for (int i = 0; i < 5; ++i) {
        if (!valid_span(inputs[i], bytes[i]) || overlap(state, state_bytes, inputs[i], bytes[i]) ||
            overlap(output, output_bytes, inputs[i], bytes[i]))
            throw std::invalid_argument("native GDN requires aligned input spans disjoint from state and output");
    }
    const float scale = 1.0f / sycl::sqrt(float(S));
    const int h_k = int(shape.h_k), h_v = int(shape.h_v);
    const bool grouped = gdn_grouped_heads();
    queue.submit([&](sycl::handler& hd) {
        sycl::local_accessor<float, 1> sk(sycl::range<1>(S), hd);
        sycl::local_accessor<float, 1> sq(sycl::range<1>(S), hd);
        sycl::local_accessor<float, 1> red(sycl::range<1>((size_t) RG * GS_COLS), hd);
        hd.parallel_for(sycl::nd_range<1>((size_t) h_v * (S / GS_COLS) * kWg, (size_t) kWg),
                        [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(kWg), sycl::reqd_sub_group_size(WARP)]] {
            const int grp = (int) it.get_group(0);
            const int head = grp / (S / GS_COLS);
            const int c0 = (grp % (S / GS_COLS)) * GS_COLS;
            const int tid = (int) it.get_local_id(0);
            const int lc = tid % GS_COLS;
            const int rg = tid / GS_COLS;
            const int col = c0 + lc;
            const int q_head = grouped ? head / (h_v / h_k) : head % h_k;

            sk[tid] = k[q_head * S + tid];
            sq[tid] = q[q_head * S + tid];
            sycl::group_barrier(it.get_group());

            float s[RPG];
            float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
            const size_t row_stride = (size_t) h_v * S;
            #pragma unroll
            for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];

            const float g_val = sycl::native::exp(gate[head]);
            float kv = 0.0f;
            #pragma unroll
            for (int r = 0; r < RPG; ++r) kv = sycl::fma(s[r], sk[rg * RPG + r], kv);
            red[rg * GS_COLS + lc] = kv;
            sycl::group_barrier(it.get_group());

            const float kv_col = red[lc] + red[GS_COLS + lc] + red[2 * GS_COLS + lc] + red[3 * GS_COLS + lc];
            const float delta_col = (v[head * S + col] - g_val * kv_col) * beta[head];

            float o = 0.0f;
            #pragma unroll
            for (int r = 0; r < RPG; ++r) {
                s[r] = sycl::fma(g_val, s[r], sk[rg * RPG + r] * delta_col);
                o = sycl::fma(s[r], sq[rg * RPG + r], o);
            }
            sycl::group_barrier(it.get_group());
            red[rg * GS_COLS + lc] = o;
            sycl::group_barrier(it.get_group());

            if (rg == 0)
                output[head * S + col] =
                    (red[lc] + red[GS_COLS + lc] + red[2 * GS_COLS + lc] + red[3 * GS_COLS + lc]) * scale;

            #pragma unroll
            for (int r = 0; r < RPG; ++r) base[r * row_stride] = s[r];
        });
    });
}

}  // namespace strata::kernels

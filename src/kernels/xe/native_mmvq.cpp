// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-FileCopyrightText: 2026 ruc1j
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/kernels/xe/native_mmvq.cpp - see include/strata/kernels/native_mmvq.hpp; the Xe port of
// Strata's src/kernels/cuda/native_mmvq.cu.
//
// Adapted from llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d:
// ggml/src/ggml-cuda/{quantize.cu,vecdotq.cuh,mmvq.cu,common.cuh}
// and ggml/src/ggml-common.h, through the CUDA version.
//
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
//
// The CUDA file keeps separate ncols = 1 kernels and a multi-column kernel built to be bitwise equal to them; here
// the multi-column kernel with NCOLS = 1 and the ncols = 1 layout (4 warps, 1 row, or 4 rows for small K) is the
// single-column path, so both share one set of dot-product traits.  A warp is a sub-group of 32.
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/q8_act.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/core/gpu.hpp"
#include "strata/core/per_device.hpp"
#include "strata/core/runtime.hpp"
#include "cuda_intrinsics.hpp"
#include "device_caps.hpp"
#include "native_mmvq_kernels.hpp"
#include "iq_gemv.hpp"
#define STRATA_DEVICE_ARCH_TAG_TU xe_native_mmvq
#include "strata/kernels/device_arch_tag.hpp"
#include "strata/platform/env.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <typeindex>

namespace strata::kernels {
namespace {

// NW warps per work-group and ROWS rows per work-group.  The EXACT layout (NW = 4, ROWS = 1, or 4 for small K) is
// the ncols = 1 layout and keeps every column bitwise equal to a single-column call.  The UPSTREAM layout is
// llama.cpp's generic multi-column table (ncols 2-4: 4 warps; 5-8: 2 warps; always 2 rows per block).
bool g_multi_exact = true;

// Which layout a shape's rows take on a GPU.  A sub-group alone walks a row in ceil(blocks / (WARP / T)) dependent
// steps; the work-group's four sub-groups split it and add their sums through local memory.  On a B70 the sub-group
// is the faster up to 10 steps (the 2560-wide rows), the work-group beyond (the 6144-wide rows, 12-24 steps; the
// 2026-10-02-xe-decode-gpu record); on an RX 9060 XT the work-group from 8 (Qwen3.5-9B's 4096-wide Q4_K and Q5_K rows:
// its decode 47.1 -> 49.4 tok/s, 2026-11-01).  So a shape's layout is timed on each GPU on its first product
// (native_mmvq_tune, or the first call outside a graph's capture) and kept for the process: either layout gives every
// column the bits of its one-column call, and a shape keeping its layout keeps a token's rows the same in every
// window.  The steps rule stands where the shape is first met in a capture, and under STRATA_MMVQ_TUNE=0.
bool steps_rule(int blocks, int per_step) { return (blocks + per_step - 1) / per_step <= 10; }

// Timed by the host over back-to-back launches, as the decode runs them (HIP's profiling events added some 35 us to
// each kernel on an RX 9060 XT and turned its choices around).  Each timing lasts about kTuneUs, the two layouts in
// turn kTuneRounds times.  The launches read random weights at places through a span of VRAM several times the GPU's
// last cache (kTuneSpanCaches of it, at least kTuneSpanMin): the decode reads every other weight before a matrix
// comes again, so its rows come from VRAM, and the same rows read again and again stayed in an RX 9060 XT's 32 MiB
// Infinity Cache, where the sub-group's layout came out ahead and its decode the slower (4096-wide Q4_K: 54.8 us
// against the work-group's 66.2 in the cache, the decode 47.1 tok/s against 49.4).  The span is not the cache the
// device reports alone: HIP reports the L2 only.  Random, not zero: a GPU that compresses its memory may read a
// zeroed buffer faster than weights.  The other layout is taken only where it beats the rule's in all the rounds but
// one, by kTuneMargin: on an RTX 4070 every shape of Qwen3.5-9B was within 5% either way and the choices of those
// ties changed from run to run, the text with them, for no speed; at 0.95 an RX 9060 XT's 4096 x 12288 Q4_K (0.944)
// did too.  A shape that near the margin can still change its layout from one run to the next.  A product shorter than kTuneFloorUs keeps the
// rule: what it could save is small and its times are the least steady.
constexpr double kTuneUs = 3000.0;
constexpr int kTuneRounds = 7;
constexpr double kTuneMargin = 0.93;
// Multi-row sub-group layouts (2..5 rows/SG) are bitwise identical to 1 row/SG, so a consistent 4% win in 6 of 7
// rounds suffices without risking run-to-run text drift.
constexpr double kTuneMultiMargin = 0.96;
constexpr double kTuneFloorUs = 10.0;
constexpr uint64_t kTuneSpanCaches = 4;
constexpr uint64_t kTuneSpanMin = 256ull << 20;
using LayoutKey = std::tuple<std::type_index, int, int>;   // the format, n_in, n_out
std::mutex layouts_mu;
std::map<LayoutKey, std::unique_ptr<core::PerDevice<char>>> layouts;

core::PerDevice<char>& layouts_for(const LayoutKey& key) {
    std::lock_guard<std::mutex> lock(layouts_mu);
    auto& p = layouts[key];
    if (!p) p = std::make_unique<core::PerDevice<char>>();
    return *p;
}

const char* format_name(const std::type_index& t);

// Concurrent 32-lane sub-groups estimated purely from SYCL device capability reports:
// - GPUs reporting 16-lane sub-groups report per-EU compute units (~8 hardware threads per CU).
// - GPUs with 32-lane minimum sub-groups report SM/CU compute units (~max_work_group_size / 32 waves per CU).
int64_t concurrent_sub_groups(const sycl::device& dev) {
    const int64_t cu = std::max<int64_t>(1, (int64_t) dev.get_info<sycl::info::device::max_compute_units>());
    if (xe::has_sub_group(dev, 16)) return cu * 8;
    const int64_t max_wg = std::max<int64_t>(WARP, (int64_t) dev.get_info<sycl::info::device::max_work_group_size>());
    return cu * std::max<int64_t>(1, max_wg / WARP);
}

// Up to two wave-occupancy multi-row candidates (rows per sub-group in 2..5) for medium-to-large output matrices
// (T_hw < n_out <= 65536): the best wave-fill candidate maximizing sg / (ceil(sg / T_hw) * T_hw) while keeping at
// least 50% wave occupancy, plus R = 2 when distinct.
int wave_row_candidates(const sycl::device& dev, int n_out, int cands[2]) {
    const int64_t t_hw = concurrent_sub_groups(dev);
    if (n_out <= t_hw || n_out > 65536) return 0;
    int best_r = 0;
    double best_fill = -1.0;
    int64_t best_rounds = std::numeric_limits<int64_t>::max();
    for (int r = 2; r <= 5; ++r) {
        const int64_t sgs = (n_out + r - 1) / r;
        if (sgs * 2 < t_hw) continue;
        const int64_t rounds = (sgs + t_hw - 1) / t_hw;
        const double fill = (double) sgs / (double) (rounds * t_hw);
        if (fill > best_fill + 1e-6 || (std::abs(fill - best_fill) <= 1e-6 && rounds < best_rounds)) {
            best_fill = fill;
            best_rounds = rounds;
            best_r = r;
        }
    }
    int n = 0;
    if (best_r >= 2) cands[n++] = best_r;
    if (best_r != 2 && (int64_t) ((n_out + 1) / 2) * 2 >= t_hw) cands[n++] = 2;
    return n;
}

// the faster layout of the shape on the queue's GPU (y is written; the caller's weights only where no span fits):
// 0 = work-group per row, 1 = 1 row per sub-group, 2..5 = R rows per sub-group (bitwise equal to 1).
struct Regions {
    int n = 0;
    const void* const* ptrs = nullptr;
    const uint64_t* bytes = nullptr;
};

template<typename F>
char time_layout(sycl::queue& q, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out,
                 const Regions& regions = {}) {
    const int sg = xe::native_sg_16_or_32(q.get_device());
    const char rule = steps_rule(n_in / F::DIV, sg / F::T) ? 1 : 0;
    uint8_t* span = nullptr;
    try {
        // the span: as many places for the matrix as fit, each on a 256-byte boundary
        const sycl::device dev = q.get_device();
        const uint64_t bytes = (uint64_t) n_out * (uint64_t) (n_in / F::DIV) * sizeof(typename F::Block);
        const uint64_t stride = (bytes + 255) / 256 * 256;
        uint64_t want = std::max<uint64_t>(kTuneSpanCaches * dev.get_info<sycl::info::device::global_mem_cache_size>(),
                                           kTuneSpanMin);
        want = std::min<uint64_t>(std::max(want, 2 * stride), dev.get_info<sycl::info::device::max_mem_alloc_size>());
        // the places: in the regions given (each a matrix's bytes at a 256-byte boundary within one), until they
        // cover the span; else a span allocated for them
        std::vector<const uint8_t*> at;
        uint64_t covered = 0;
        for (int r = 0; r < regions.n && covered < want; ++r) {
            const auto* base = static_cast<const uint8_t*>(regions.ptrs[r]);
            const uint64_t lead = (256 - reinterpret_cast<uintptr_t>(base) % 256) % 256;
            for (uint64_t o = lead; o + bytes <= regions.bytes[r] && covered < want; o += stride) {
                at.push_back(base + o);
                covered += stride;
            }
        }
        if (covered < want) at.clear();
        uint64_t got = 0;
        for (uint64_t w = want; at.empty() && w >= 2 * stride && span == nullptr; w /= 2) {
            span = sycl::malloc_device<uint8_t>(w, q);
            got = w;
        }
        const uint64_t places = !at.empty() ? at.size() : span != nullptr ? got / stride : 1;
        if (span != nullptr) {
            auto* w32 = reinterpret_cast<uint32_t*>(span);
            q.parallel_for(sycl::range<1>((size_t) (places * stride / 4)), [=](sycl::id<1> i) {
                uint32_t x = (uint32_t) i[0] * 2654435761u;
                x ^= x >> 13;
                x *= 0x5bd1e995u;
                w32[i] = x ^ (x >> 15);
            }).wait_and_throw();
        }
        int lay[5] = {0, 1, 0, 0, 0};
        int n_lay = 2;
        if (n_out >= 2) lay[n_lay++] = 2;   // interleaved 2-row/SG sharing x (and Q4_K/Q5_K s2), including output heads
        int wave_cands[2] = {0, 0};
        const int n_wave = wave_row_candidates(dev, n_out, wave_cands);
        for (int i = 0; i < n_wave; ++i)
            if (wave_cands[i] != 2) lay[n_lay++] = wave_cands[i];
        const int base_idx = rule != 0 ? 1 : 0;

        uint64_t next = 0;
        auto run = [&](int l) {
            const void* w = !at.empty()       ? (const void*) at[next++ % places]
                            : span != nullptr ? (const void*) (span + (next++ % places) * stride)
                                              : weights;
            if (l == 2) {
                if (sg == 16) launch_row2<F, 1, 4, 16>(q, w, x_q8_1, y, n_in, n_out);
                else launch_row2<F, 1, 4, 32>(q, w, x_q8_1, y, n_in, n_out);
            } else if (l > 2) {
                if (sg == 16) launch_row_multi<F, 1, 4, 16>(q, w, x_q8_1, y, n_in, n_out, l);
                else launch_row_multi<F, 1, 4, 32>(q, w, x_q8_1, y, n_in, n_out, l);
            } else if (l == 1) {
                if (sg == 16) launch_row<F, 1, 8, 16>(q, w, x_q8_1, y, n_in, n_out);
                else launch_row<F, 1, 8, 32>(q, w, x_q8_1, y, n_in, n_out);
            } else {
                launch_group<F, 1>(q, w, x_q8_1, y, n_in, n_out);
            }
        };
        auto timed = [&](int l, int reps) {
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < reps; ++i) run(l);
            q.wait_and_throw();
            return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
        };
        for (int c = 0; c < n_lay; ++c) run(lay[c]);
        q.wait_and_throw();
        const int reps = (int) std::clamp(kTuneUs / std::max(timed(lay[base_idx], 4), 1.0), 4.0, 2000.0);
        timed(lay[base_idx], reps);   // the GPU's clocks up before the rounds
        double us[5] = {std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity(),
                        std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity(),
                        std::numeric_limits<double>::infinity()};
        double ratio[5][kTuneRounds];   // candidate c's time over the rule's, a round
        for (int round = 0; round < kTuneRounds; ++round) {
            double cur[5] = {};
            for (int c = 0; c < n_lay; ++c) {
                cur[c] = timed(lay[c], reps);
                us[c] = std::min(us[c], cur[c]);
            }
            for (int c = 0; c < n_lay; ++c) ratio[c][round] = cur[c] / cur[base_idx];
        }
        int best_idx = base_idx;
        double best_score = 1.0;
        if (us[base_idx] >= kTuneFloorUs) {
            for (int c = 0; c < n_lay; ++c) {
                if (c == base_idx) continue;
                std::sort(ratio[c], ratio[c] + kTuneRounds);
                const bool same_bits = lay[base_idx] >= 1 && lay[c] >= 1;
                // Bitwise-equal multi-row candidates use the median of 7 rounds (immune to 2-round host jitter);
                // group <-> row switches keep the strict 6-of-7 0.93 gate to prevent run-to-run FP order drift.
                const double score = same_bits ? ratio[c][kTuneRounds / 2] : ratio[c][kTuneRounds - 2];
                const double margin = same_bits ? kTuneMultiMargin : kTuneMargin;
                if (score < margin && score < best_score && (!same_bits || us[c] < us[base_idx] * 0.97)) {
                    best_score = score;
                    best_idx = c;
                }
            }
        }
        const char chosen = (char) lay[best_idx];
        static const bool log_all = strata::env_get("MMVQ_TUNE_LOG") != nullptr;
        if (chosen != rule || log_all) {
            std::string desc = chosen == 0 ? "a work-group a row"
                               : chosen == 1 ? "a sub-group a row"
                                             : (std::to_string((int) chosen) + " rows a sub-group");
            std::fprintf(stderr, "xestrata: the decode products of %s %d -> %d on %s: %s (timed: %.1f us wg, %.1f us "
                                 "1r/sg",
                         format_name(std::type_index(typeid(F))), n_in, n_out,
                         dev.get_info<sycl::info::device::name>().c_str(), desc.c_str(), us[0], us[1]);
            for (int c = 2; c < n_lay; ++c) std::fprintf(stderr, ", %.1f us %dr/sg", us[c], lay[c]);
            std::fprintf(stderr, "; ratio %.3f)\n", best_score);
        }
        if (span != nullptr) sycl::free(span, q);
        return chosen;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "xestrata: timing the decode products of %s %d -> %d: %s\n",
                     format_name(std::type_index(typeid(F))), n_in, n_out, e.what());
        if (span != nullptr) {
            q.wait();
            sycl::free(span, q);
        }
        return rule;
    }
}

bool env_off(const char* name) {
    const char* v = strata::env_get(name);
    return v != nullptr && std::strtol(v, nullptr, 10) == 0;
}

// Canonical layout-cache key: repacked row layouts (kNativeQ8Rows / kNativeQ6KRows) keep the same reduction order
// (work-group vs sub-group) as their GGUF-order counterpart so both produce bit-for-bit identical results.
template<typename F>
std::type_index layout_type_key() {
    if constexpr (std::is_same_v<F, Q80RowTraits>) return std::type_index(typeid(Q80Traits));
    else if constexpr (std::is_same_v<F, Q6KRowTraits>) return std::type_index(typeid(Q6KTraits));
    else return std::type_index(typeid(F));
}

bool mmvq_slm_enabled() {
    static const bool on = !env_off("MMVQ_SLM");
    return on;
}

// IQ4_XS with the work-group's whole activation columns staged once in local memory (3..8 columns whose Q8_1 blocks
// fit 32 KiB, bitwise launch_row).  XESTRATA_MMVQ_LDS=0 disables.
bool iq4xs_lds_fits(int ncols, int n_in) {
    static const bool on = !env_off("MMVQ_LDS");
    return on && ncols >= 3 && (std::size_t) ncols * (std::size_t) (n_in / Q8K) * 36 <= 32768;
}

template<int NCOLS, int RPG>
sycl::event launch_iq4xs_lds(sycl::queue& q, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out,
                             const void* weights2 = nullptr, float* y2 = nullptr, int n_out2 = 0) {
    using F = IQ4XSTraits;
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const int m2 = weights2 ? (n_out2 > 0 ? n_out2 : n_out) : 0;
    const int rows_all = n_out + m2;
    const std::size_t groups = (std::size_t(rows_all) + RPG - 1) / RPG;
    const int nb = n_in / Q8K;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::int4, 1> xq(sycl::range<1>(std::size_t(NCOLS) * (std::size_t) nb * 2), h);
        sycl::local_accessor<float, 1> xd(sycl::range<1>(std::size_t(NCOLS) * (std::size_t) nb), h);
        h.parallel_for(sycl::nd_range<1>(groups * RPG * WARP, std::size_t(RPG) * WARP),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(RPG * WARP), sycl::reqd_sub_group_size(WARP)]] {
            const int t = (int) it.get_local_id(0);
            for (int i = t; i < NCOLS * nb; i += RPG * WARP) {
                const Q81Block* xb = x + i;
                const int* qi = reinterpret_cast<const int*>(xb->qs);
                xq[(std::size_t) i * 2] = sycl::int4(qi[0], qi[1], qi[2], qi[3]);
                xq[(std::size_t) i * 2 + 1] = sycl::int4(qi[4], qi[5], qi[6], qi[7]);
                xd[i] = low(xb->ds);
            }
            sycl::group_barrier(it.get_group());
            const sycl::sub_group sg = it.get_sub_group();
            const int lane = (int) sg.get_local_linear_id();
            int row = (int) it.get_group(0) * RPG + (int) sg.get_group_linear_id();
            if (row >= rows_all) return;
            const void* wsrc = weights;
            float* ydst = y;
            int y_stride = n_out;
            if (row >= n_out) {
                row -= n_out;
                wsrc = weights2;
                ydst = y2;
                y_stride = m2;
            }
            const auto* w = static_cast<const F::Block*>(wsrc);
            const int blocks_per_row = n_in / F::DIV;
            const int kqs = F::kqs(lane);
            float tmp[NCOLS] = {};
            for (int kbx = lane / F::T; kbx < blocks_per_row; kbx += WARP / F::T) {
                const F::W wv = F::load(w + std::size_t(row) * blocks_per_row + kbx, kqs);
                #pragma unroll
                for (int j = 0; j < NCOLS; ++j) {
                    const int b = j * nb + kbx * F::KBY + kqs / 4;
                    const sycl::int4 a = xq[(std::size_t) b * 2], c = xq[(std::size_t) b * 2 + 1];
                    const int xv[8] = {a.x(), a.y(), a.z(), a.w(), c.x(), c.y(), c.z(), c.w()};
                    int sumi = 0;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        sumi = dp4a(wv.v[k].x, xv[k], sumi);
                        sumi = dp4a(wv.v[k].y, xv[k + 4], sumi);
                    }
                    sumi *= wv.ls - 32;
                    tmp[j] += wv.dw * xd[b] * (float) sumi;
                }
            }
            #pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                const float s = warp_sum(sg, tmp[j]);
                if (lane == 0) ydst[std::size_t(j) * y_stride + row] = s;
            }
        });
    });
}

// Indexed IQ4_XS with activations staged in local memory: multi-column 2-stage head candidate evaluation.
template<int NCOLS, int RPG>
sycl::event launch_iq4xs_lds_indexed(sycl::queue& q, const void* weights, const void* x_q8_1, float* y,
                                     int n_in, int n_cand, const int32_t* cand, const int32_t* vocab_map) {
    using F = IQ4XSTraits;
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const std::size_t groups = (std::size_t(n_cand) + RPG - 1) / RPG;
    const int nb = n_in / Q8K;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::int4, 1> xq(sycl::range<1>(std::size_t(NCOLS) * (std::size_t) nb * 2), h);
        sycl::local_accessor<float, 1> xd(sycl::range<1>(std::size_t(NCOLS) * (std::size_t) nb), h);
        h.parallel_for(sycl::nd_range<1>(groups * RPG * WARP, std::size_t(RPG) * WARP),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(RPG * WARP), sycl::reqd_sub_group_size(WARP)]] {
            const int t = (int) it.get_local_id(0);
            for (int i = t; i < NCOLS * nb; i += RPG * WARP) {
                const Q81Block* xb = x + i;
                const int* qi = reinterpret_cast<const int*>(xb->qs);
                xq[(std::size_t) i * 2] = sycl::int4(qi[0], qi[1], qi[2], qi[3]);
                xq[(std::size_t) i * 2 + 1] = sycl::int4(qi[4], qi[5], qi[6], qi[7]);
                xd[i] = low(xb->ds);
            }
            sycl::group_barrier(it.get_group());
            const sycl::sub_group sg = it.get_sub_group();
            const int lane = (int) sg.get_local_linear_id();
            const int out_row = (int) it.get_group(0) * RPG + (int) sg.get_group_linear_id();
            if (out_row >= n_cand) return;
            const int cid = cand[out_row];
            const int src_row = cid >= 0 ? (vocab_map != nullptr ? vocab_map[cid] : cid) : -1;
            if (src_row < 0) {
                if (lane == 0) {
                    #pragma unroll
                    for (int j = 0; j < NCOLS; ++j) y[std::size_t(j) * n_cand + out_row] = 0.0f;
                }
                return;
            }
            const auto* w = static_cast<const F::Block*>(weights);
            const int blocks_per_row = n_in / F::DIV;
            const int kqs = F::kqs(lane);
            float tmp[NCOLS] = {};
            for (int kbx = lane / F::T; kbx < blocks_per_row; kbx += WARP / F::T) {
                const F::W wv = F::load(w + std::size_t(src_row) * blocks_per_row + kbx, kqs);
                #pragma unroll
                for (int j = 0; j < NCOLS; ++j) {
                    const int b = j * nb + kbx * F::KBY + kqs / 4;
                    const sycl::int4 a = xq[(std::size_t) b * 2], c = xq[(std::size_t) b * 2 + 1];
                    const int xv[8] = {a.x(), a.y(), a.z(), a.w(), c.x(), c.y(), c.z(), c.w()};
                    int sumi = 0;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        sumi = dp4a(wv.v[k].x, xv[k], sumi);
                        sumi = dp4a(wv.v[k].y, xv[k + 4], sumi);
                    }
                    sumi *= wv.ls - 32;
                    tmp[j] += wv.dw * xd[b] * (float) sumi;
                }
            }
            #pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                const float s = warp_sum(sg, tmp[j]);
                if (lane == 0) y[std::size_t(j) * n_cand + out_row] = s;
            }
        });
    });
}

// the shape's layout on the queue's GPU (0: work-group, 1..5: rows per sub-group), timed over the call's buffers first
template<typename F>
int row_layout(sycl::queue& q, void* stream, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out) {
    static const bool tune = !env_off("MMVQ_TUNE");
    const int sg = xe::native_sg_16_or_32(q.get_device());
    if (!tune) return steps_rule(n_in / F::DIV, sg / F::T) ? 1 : 0;
    return (int) layouts_for(LayoutKey{layout_type_key<F>(), n_in, n_out}).get(q.get_device(), [&]() -> char {
        if (gpu::is_capturing(stream)) return steps_rule(n_in / F::DIV, sg / F::T) ? 1 : 0;
        return time_layout<F>(q, weights, x_q8_1, y, n_in, n_out);
    });
}

template<typename F, int NCOLS>
void launch_n(sycl::queue& q, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int layout) {
    if (NCOLS > 1 && !g_multi_exact) {
        constexpr int NW = NCOLS <= 4 ? 4 : 2;
        launch_kernel<F, NCOLS, NW, 2>(q, weights, x_q8_1, y, n_in, n_out, (std::size_t(n_out) + 1) / 2);
        return;
    }
    if (layout == 0) {
        launch_group<F, NCOLS>(q, weights, x_q8_1, y, n_in, n_out);
        return;
    }
    const int sg = xe::native_sg_16_or_32(q.get_device());
    if constexpr (std::is_same_v<F, IQ4XSTraits> && NCOLS >= 3) {
        if (sg == 32 && iq4xs_lds_fits(NCOLS, n_in)) {
            launch_iq4xs_lds<NCOLS, 8>(q, weights, x_q8_1, y, n_in, n_out);
            return;
        }
    }
    if constexpr (NCOLS >= 3) {
        // Multi-column bucket (3..8): stage Q8_1 K-tiles once in SLM across RPG=8 rows (bit-exact with launch_row)
        // and avoid launch_row2/launch_row_multi accumulator register spill at large NCOLS.
        const std::size_t lmem = q.get_device().get_info<sycl::info::device::local_mem_size>();
        const std::size_t need = (sg == 16) ? mmvq_row_slm_bytes<F, NCOLS, 8, 16>()
                                            : mmvq_row_slm_bytes<F, NCOLS, 8, 32>();
        if (mmvq_slm_enabled() && lmem >= need) {
            if (sg == 16) launch_row_slm<F, NCOLS, 8, 16>(q, weights, x_q8_1, y, n_in, n_out);
            else launch_row_slm<F, NCOLS, 8, 32>(q, weights, x_q8_1, y, n_in, n_out);
            return;
        }
        if (sg == 16) launch_row<F, NCOLS, 8, 16>(q, weights, x_q8_1, y, n_in, n_out);
        else launch_row<F, NCOLS, 8, 32>(q, weights, x_q8_1, y, n_in, n_out);
    } else {
        if (layout == 2) {
            if (sg == 16) launch_row2<F, NCOLS, 4, 16>(q, weights, x_q8_1, y, n_in, n_out);
            else launch_row2<F, NCOLS, 4, 32>(q, weights, x_q8_1, y, n_in, n_out);
        } else if (layout > 2) {
            if (sg == 16) launch_row_multi<F, NCOLS, 4, 16>(q, weights, x_q8_1, y, n_in, n_out, layout);
            else launch_row_multi<F, NCOLS, 4, 32>(q, weights, x_q8_1, y, n_in, n_out, layout);
        } else {
            if (sg == 16) launch_row<F, NCOLS, 8, 16>(q, weights, x_q8_1, y, n_in, n_out);
            else launch_row<F, NCOLS, 8, 32>(q, weights, x_q8_1, y, n_in, n_out);
        }
    }
}

void validate_shape(int n_in, int ncols, int block_elems = Q8K) {
    if (n_in <= 0 || n_in % block_elems != 0) {
        throw std::invalid_argument("native MMVQ requires n_in > 0 and divisible by its block element count");
    }
    if (ncols < 1) throw std::invalid_argument("native MMVQ requires ncols >= 1");
}
void validate_pointer(const void* p) {
    if (!p || reinterpret_cast<std::uintptr_t>(p) % 4 != 0) {
        throw std::invalid_argument("native MMVQ requires non-null 4-byte aligned device pointers");
    }
}
sycl::queue& validate_stream(void* stream) {
    if (!stream) throw std::invalid_argument("native MMVQ requires an explicit stream");
    auto& queue = core::Runtime::get().stream(stream);
    return queue;
}

template<typename F>
void mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, F::DIV);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    auto& q = validate_stream(stream);
    if (ncols > MAX_NCOLS) {   // a prompt's rows (the latent D stage): MAX_NCOLS at a time, each column as in one call
        const std::size_t col_bytes = std::size_t(n_in / Q8K) * sizeof(Q81Block);
        for (int c0 = 0; c0 < ncols; c0 += MAX_NCOLS)
            mmvq<F>(weights, static_cast<const uint8_t*>(x_q8_1) + std::size_t(c0) * col_bytes,
                    y + std::size_t(c0) * n_out, n_in, n_out, std::min(MAX_NCOLS, ncols - c0), stream);
        return;
    }
    const int layout = row_layout<F>(q, stream, weights, x_q8_1, y, n_in, n_out);
    switch (ncols) {
        case 1: launch_n<F, 1>(q, weights, x_q8_1, y, n_in, n_out, layout); break;
        case 2: launch_n<F, 2>(q, weights, x_q8_1, y, n_in, n_out, layout); break;
        case 3: launch_n<F, 3>(q, weights, x_q8_1, y, n_in, n_out, layout); break;
        case 4: launch_n<F, 4>(q, weights, x_q8_1, y, n_in, n_out, layout); break;
        case 5: launch_n<F, 5>(q, weights, x_q8_1, y, n_in, n_out, layout); break;
        case 6: launch_n<F, 6>(q, weights, x_q8_1, y, n_in, n_out, layout); break;
        case 7: launch_n<F, 7>(q, weights, x_q8_1, y, n_in, n_out, layout); break;
        case 8: launch_n<F, 8>(q, weights, x_q8_1, y, n_in, n_out, layout); break;
        default:   // 9..16: native_mmvq_wide.cpp
            mmvq_xe::mmvq_wide(kWideFmt<F>, q, weights, x_q8_1, y, n_in, n_out, ncols, layout >= 1, g_multi_exact);
            break;
    }
}

// native_mmvq_tune: the layout timed over a zero activation and an output of the shape's own
template<typename F>
void mmvq_tune(const void* weights, int n_in, int n_out, void* stream, const Regions& regions) {
    validate_shape(n_in, 1, F::DIV);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    auto& q = validate_stream(stream);
    if (env_off("MMVQ_TUNE") || gpu::is_capturing(stream)) return;
    layouts_for(LayoutKey{layout_type_key<F>(), n_in, n_out}).get(q.get_device(), [&]() -> char {
        void* x = sycl::malloc_device(native_q8_1_bytes(n_in, 1), q);
        float* y = sycl::malloc_device<float>((size_t) n_out, q);
        if (x == nullptr || y == nullptr) {   // no VRAM for it: the rule, as in a capture
            if (x != nullptr) sycl::free(x, q);
            if (y != nullptr) sycl::free(y, q);
            return steps_rule(n_in / F::DIV, xe::native_sg_16_or_32(q.get_device()) / F::T) ? 1 : 0;
        }
        strata::gpu::memset_async(x, 0, native_q8_1_bytes(n_in, 1), stream);
        q.wait_and_throw();
        const char lay = time_layout<F>(q, weights, x, y, n_in, n_out, regions);
        sycl::free(x, q);
        sycl::free(y, q);
        return lay;
    });
}

// the pair in one launch where launch_n would take launch_row (exact multi-column layout); false, launching nothing,
// otherwise
template<typename F>
bool mmvq_pair(const void* w1, const void* w2, const void* x_q8_1, float* y1, float* y2, int n_in, int n_out, int ncols,
               void* stream, int n_out2 = 0) {
    validate_shape(n_in, ncols, F::DIV);
    if (n_out <= 0 || n_out2 < 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(w1);
    validate_pointer(w2);
    validate_pointer(x_q8_1);
    validate_pointer(y1);
    validate_pointer(y2);
    auto& q = validate_stream(stream);
    const int lay = row_layout<F>(q, stream, w1, x_q8_1, y1, n_in, n_out);
    if ((ncols > 1 && !g_multi_exact) || lay == 0) return false;
    const bool two = (lay == 2);
    const int sg = xe::native_sg_16_or_32(q.get_device());
    if constexpr (std::is_same_v<F, IQ4XSTraits>) {
        if (sg == 32 && iq4xs_lds_fits(ncols, n_in)) {
            switch (ncols) {
                case 3: launch_iq4xs_lds<3, 8>(q, w1, x_q8_1, y1, n_in, n_out, w2, y2, n_out2); return true;
                case 4: launch_iq4xs_lds<4, 8>(q, w1, x_q8_1, y1, n_in, n_out, w2, y2, n_out2); return true;
                case 5: launch_iq4xs_lds<5, 8>(q, w1, x_q8_1, y1, n_in, n_out, w2, y2, n_out2); return true;
                case 6: launch_iq4xs_lds<6, 8>(q, w1, x_q8_1, y1, n_in, n_out, w2, y2, n_out2); return true;
                case 7: launch_iq4xs_lds<7, 8>(q, w1, x_q8_1, y1, n_in, n_out, w2, y2, n_out2); return true;
                case 8: launch_iq4xs_lds<8, 8>(q, w1, x_q8_1, y1, n_in, n_out, w2, y2, n_out2); return true;
                default: break;
            }
        }
    }
    const std::size_t lmem = q.get_device().get_info<sycl::info::device::local_mem_size>();
    auto fire = [&](auto nc_tag) {
        constexpr int NC = decltype(nc_tag)::value;
        if constexpr (NC >= 3) {
            const std::size_t need = (sg == 16) ? mmvq_row_slm_bytes<F, NC, 8, 16>()
                                                : mmvq_row_slm_bytes<F, NC, 8, 32>();
            if (mmvq_slm_enabled() && lmem >= need) {
                if (sg == 16) launch_row_slm<F, NC, 8, 16>(q, w1, x_q8_1, y1, n_in, n_out, w2, y2, n_out2);
                else launch_row_slm<F, NC, 8, 32>(q, w1, x_q8_1, y1, n_in, n_out, w2, y2, n_out2);
                return;
            }
            if (sg == 16) launch_row<F, NC, 8, 16>(q, w1, x_q8_1, y1, n_in, n_out, w2, y2, n_out2);
            else launch_row<F, NC, 8, 32>(q, w1, x_q8_1, y1, n_in, n_out, w2, y2, n_out2);
        } else {
            if (two) {
                if (sg == 16) launch_row2<F, NC, 8, 16>(q, w1, x_q8_1, y1, n_in, n_out, w2, y2, n_out2);
                else launch_row2<F, NC, 8, 32>(q, w1, x_q8_1, y1, n_in, n_out, w2, y2, n_out2);
            } else {
                if (sg == 16) launch_row<F, NC, 8, 16>(q, w1, x_q8_1, y1, n_in, n_out, w2, y2, n_out2);
                else launch_row<F, NC, 8, 32>(q, w1, x_q8_1, y1, n_in, n_out, w2, y2, n_out2);
            }
        }
    };
    switch (ncols) {
        case 1: fire(std::integral_constant<int, 1>{}); break;
        case 2: fire(std::integral_constant<int, 2>{}); break;
        case 3: fire(std::integral_constant<int, 3>{}); break;
        case 4: fire(std::integral_constant<int, 4>{}); break;
        case 5: fire(std::integral_constant<int, 5>{}); break;
        case 6: fire(std::integral_constant<int, 6>{}); break;
        case 7: fire(std::integral_constant<int, 7>{}); break;
        case 8: fire(std::integral_constant<int, 8>{}); break;
        default: return false;   // (a wider window: the two products' own launches)
    }
    return true;
}

template<typename F1, typename F2>
bool mmvq_pair2_impl(const void* w1, const void* w2, const void* x_q8_1, float* y1, float* y2, int n_in, int n_out1,
                     int ncols, void* stream, int n_out2) {
    validate_shape(n_in, ncols, F1::DIV);
    validate_shape(n_in, ncols, F2::DIV);
    const int m2 = n_out2 > 0 ? n_out2 : n_out1;
    if (n_out1 <= 0 || m2 <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(w1);
    validate_pointer(w2);
    validate_pointer(x_q8_1);
    validate_pointer(y1);
    validate_pointer(y2);
    auto& q = validate_stream(stream);
    if (ncols > 1 && !g_multi_exact) return false;
    if (row_layout<F1>(q, stream, w1, x_q8_1, y1, n_in, n_out1) == 0 ||
        row_layout<F2>(q, stream, w2, x_q8_1, y2, n_in, m2) == 0)
        return false;
    const int sg = xe::native_sg_16_or_32(q.get_device());
    auto fire = [&](auto nc_tag) {
        constexpr int NC = decltype(nc_tag)::value;
        if (sg == 16) launch_row_pair2<F1, F2, NC, 8, 16>(q, w1, w2, x_q8_1, y1, y2, n_in, n_out1, m2);
        else launch_row_pair2<F1, F2, NC, 8, 32>(q, w1, w2, x_q8_1, y1, y2, n_in, n_out1, m2);
    };
    switch (ncols) {
        case 1: fire(std::integral_constant<int, 1>{}); break;
        case 2: fire(std::integral_constant<int, 2>{}); break;
        case 3: fire(std::integral_constant<int, 3>{}); break;
        case 4: fire(std::integral_constant<int, 4>{}); break;
        case 5: fire(std::integral_constant<int, 5>{}); break;
        case 6: fire(std::integral_constant<int, 6>{}); break;
        case 7: fire(std::integral_constant<int, 7>{}); break;
        case 8: fire(std::integral_constant<int, 8>{}); break;
        default: return false;
    }
    return true;
}

// the i-quants', Q4_1's and Q5_1's bodies (iq_kernels.cpp), the arguments checked as the native bodies check theirs
template<int TY>
void iq_body(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, TY == 3 || TY == 7 ? 32 : 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    iq_gemv<TY>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

// Pre-capture wave-occupancy tuning for iq_gemv formats (timed once per (TY, n_in, n_out, device) inside iq_gemv).
std::mutex iq_tuned_mu;
std::map<std::tuple<int, int, int>, std::unique_ptr<core::PerDevice<char>>> iq_tuned;

template<int TY>
void iq_tune(const void* weights, int n_in, int n_out, void* stream) {
    validate_shape(n_in, 1, TY == 3 || TY == 7 ? 32 : 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    auto& q = validate_stream(stream);
    if (env_off("MMVQ_TUNE") || gpu::is_capturing(stream)) return;
    core::PerDevice<char>* slot = nullptr;
    {
        std::lock_guard<std::mutex> lock(iq_tuned_mu);
        auto& p = iq_tuned[std::make_tuple(TY, n_in, n_out)];
        if (!p) p = std::make_unique<core::PerDevice<char>>();
        slot = p.get();
    }
    slot->get(q.get_device(), [&]() -> char {
        void* x = sycl::malloc_device(native_q8_1_bytes(n_in, 1), q);
        float* y = sycl::malloc_device<float>((size_t) n_out, q);
        if (x != nullptr && y != nullptr) {
            strata::gpu::memset_async(x, 0, native_q8_1_bytes(n_in, 1), stream);
            q.wait_and_throw();
            iq_gemv<TY>(weights, x, y, n_in, n_out, 1, stream);
            q.wait_and_throw();
        }
        if (x != nullptr) sycl::free(x, q);
        if (y != nullptr) sycl::free(y, q);
        return 1;
    });
}

const char* format_name(const std::type_index& t) {
    const std::pair<std::type_index, const char*> names[] = {
        {typeid(Q5KTraits), "Q5_K"}, {typeid(Q4KTraits), "Q4_K"}, {typeid(Q20Traits), "Q2_0"},
        {typeid(PQ20Traits), "PQ2_0"},
        {typeid(Q3KTraits), "Q3_K"}, {typeid(Q2KTraits), "Q2_K"}, {typeid(Q6KTraits), "Q6_K"},
        {typeid(Q6KRowTraits), "Q6_K"}, {typeid(IQ4XSTraits), "IQ4_XS"}, {typeid(Q40Traits), "Q4_0"},
        {typeid(Q41Traits), "Q4_1"},
        {typeid(Q50Traits), "Q5_0"}, {typeid(Q80Traits), "Q8_0"}, {typeid(Q80RowTraits), "Q8_0"},
        {typeid(IQ4NLTraits), "IQ4_NL"}};
    for (const auto& [ti, name] : names)
        if (ti == t) return name;
    return "a format";
}

} // namespace

// native_swiglu_q8_1's values, in a namespace of their own (SYCL names a kernel by its type)
namespace native_q8 {
struct Swiglu {
    static constexpr bool kRows = false;
    const float *gate, *up;
    float operator()(int64_t, int64_t c, int j) const {
        // contraction off: the SwiGLU product must not fuse into the sub-group sum's first add (the stored and
        // reloaded value of the two launches is rounded on its own)
#pragma clang fp contract(off)
        const int64_t i = c * Q8K + j;
        const float g = gate[i];
        return g / (1.0f + sycl::exp(-g)) * up[i];   // native_swiglu's expression
    }
};
}  // namespace native_q8

void native_mmvq_set_multi_exact(bool exact) { g_multi_exact = exact; }
bool native_mmvq_multi_exact() { return g_multi_exact; }

std::size_t native_q8_1_bytes(int n_in, int ncols) {
    validate_shape(n_in, ncols);
    return std::size_t(ncols) * std::size_t(n_in / Q8K) * sizeof(Q81Block);
}

std::size_t native_q8_1_rows_bytes(int n_in, int64_t rows) {
    if (n_in <= 0 || n_in % Q8K != 0 || rows < 0)
        throw std::invalid_argument("native Q8_1 rows require n_in > 0 and divisible by 32, and rows >= 0");
    return std::size_t(rows) * std::size_t(n_in / Q8K) * sizeof(Q81Block);
}

void quantize_q8_1(const float* x, void* x_q8_1, int64_t n_in, int64_t rows, Q81Rule rule, void* stream) {
    if (n_in <= 0 || n_in % Q8K != 0 || rows < 0)
        throw std::invalid_argument("q8_1 rows require n_in > 0 and divisible by 32, and rows >= 0");
    if (rows == 0) return;
    validate_pointer(x);
    validate_pointer(x_q8_1);
    auto& q = validate_stream(stream);
    // Rows are contiguous and n_in is a multiple of 32 (of 256 for the canon rule's shared scale), so the rows
    // quantize as one vector of n_in * rows elements: every block (every 256) stays inside one row.
    const int64_t blocks = n_in * rows / Q8K;
    const q8act::Q8_1 out{static_cast<uint8_t*>(x_q8_1)};
    if (rule == Q81Rule::Decode) q8act::quantize<1, q8act::Ggml>(q, blocks, 0, q8act::Flat{x}, out);
    else if (n_in % 256 == 0) q8act::quantize<8, q8act::Canon<256>>(q, blocks, 0, q8act::Flat{x}, out);
    else q8act::quantize<1, q8act::Canon<32>>(q, blocks, 0, q8act::Flat{x}, out);
}

void native_swiglu_q8_1(const float* gate, const float* up, void* x_q8_1, int n_in, int ncols, void* stream) {
    validate_shape(n_in, ncols);
    validate_pointer(gate);
    validate_pointer(up);
    validate_pointer(x_q8_1);
    auto& q = validate_stream(stream);
    q8act::quantize<1, q8act::Ggml>(q, (int64_t) n_in * ncols / Q8K, 0, native_q8::Swiglu{gate, up},
                                    q8act::Q8_1{static_cast<uint8_t*>(x_q8_1)});
}

void native_swiglu_f32(const float* gate, const float* up, float* out, int n_in, int ncols, void* stream) {
    validate_shape(n_in, ncols);
    validate_pointer(gate);
    validate_pointer(up);
    validate_pointer(out);
    auto& q = validate_stream(stream);
    q.parallel_for(sycl::range<1>((std::size_t) n_in * (std::size_t) ncols), [=](sycl::id<1> id) {
#pragma clang fp contract(off)
        const std::size_t i = id[0];
        const float g = gate[i];
        out[i] = g / (1.0f + sycl::exp(-g)) * up[i];
    });
}


bool native_q6_k_rows_ok(int n_in) noexcept { return n_in > 0 && n_in % 512 == 0; }
bool native_q8_0_rows_ok(int n_in) noexcept { return n_in > 0 && n_in % 64 == 0; }

void native_q8_0_to_rows(void* weights, int n_in, int n_out, void* stream) {
    if (!native_q8_0_rows_ok(n_in)) throw std::invalid_argument("Q8_0 rows need an even number of blocks per row");
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    auto& q = validate_stream(stream);
    const int bpr = n_in / 32;
    const std::size_t row_bytes = std::size_t(bpr) * sizeof(Q80Block);
    auto* w = static_cast<uint8_t*>(weights);
    constexpr int WG = 256;
    // as native_q6_k_to_rows: one work-group a row, through local memory, in place
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint8_t, 1> row(sycl::range<1>(row_bytes), h);
        h.parallel_for(sycl::nd_range<1>(std::size_t(n_out) * WG, WG), [=](sycl::nd_item<1> it) {
            uint8_t* r = w + it.get_group(0) * row_bytes;
            const int t = (int) it.get_local_id(0);
            for (std::size_t i = t; i < row_bytes; i += WG) row[i] = r[i];
            sycl::group_barrier(it.get_group());
            for (std::size_t i = t; i < row_bytes; i += WG) {
                const std::size_t b = i / sizeof(Q80Block), o = i % sizeof(Q80Block);
                r[o < 2 ? std::size_t(bpr) * 32 + b * 2 + o : b * 32 + (o - 2)] = row[i];
            }
        });
    });
}

void native_q8_0_to_q4_1(const void* src_q8_0, void* dst_q4_1, int64_t n_blocks, void* stream) {
    if (n_blocks <= 0) return;
    validate_pointer(src_q8_0);
    validate_pointer(dst_q4_1);
    auto& q = validate_stream(stream);
    const auto* src = static_cast<const uint8_t*>(src_q8_0);
    auto* dst = static_cast<Q41Block*>(dst_q4_1);
    constexpr int WG = 256;
    const std::size_t n_wg = ((std::size_t) n_blocks + WG - 1) / WG;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(n_wg * WG, WG), [=](sycl::nd_item<1> it) {
            const int64_t b = (int64_t) it.get_global_id(0);
            if (b >= n_blocks) return;
            const uint8_t* sb = src + (std::size_t) b * 34;
            const uint16_t d8_bits = (uint16_t) ((uint32_t) sb[0] | ((uint32_t) sb[1] << 8u));
            const float d8 = (float) sycl::bit_cast<sycl::half>(d8_bits);
            const int8_t* qs8 = reinterpret_cast<const int8_t*>(sb + 2);
            float vals[32];
            float fmin = d8 * (float) qs8[0];
            float fmax = fmin;
            vals[0] = fmin;
            for (int j = 1; j < 32; ++j) {
                const float v = d8 * (float) qs8[j];
                vals[j] = v;
                if (v < fmin) fmin = v;
                if (v > fmax) fmax = v;
            }
            const float d4 = (fmax > fmin) ? (fmax - fmin) / 15.0f : 0.0f;
            const float inv_d = d4 > 0.0f ? 1.0f / d4 : 0.0f;
            Q41Block* db = dst + (std::size_t) b;
            db->dm = sycl::half2((sycl::half) d4, (sycl::half) fmin);
            for (int j = 0; j < 16; ++j) {
                int q0 = d4 > 0.0f ? (int) sycl::rint((vals[j] - fmin) * inv_d) : 0;
                int q1 = d4 > 0.0f ? (int) sycl::rint((vals[j + 16] - fmin) * inv_d) : 0;
                q0 = q0 < 0 ? 0 : (q0 > 15 ? 15 : q0);
                q1 = q1 < 0 ? 0 : (q1 > 15 ? 15 : q1);
                db->qs[j] = (uint8_t) ((uint32_t) q0 | ((uint32_t) q1 << 4u));
            }
        });
    });
}

void native_q6_k_to_rows(void* weights, int n_in, int n_out, void* stream) {
    if (!native_q6_k_rows_ok(n_in)) throw std::invalid_argument("Q6_K rows need an even number of blocks per row");
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    auto& q = validate_stream(stream);
    const int bpr = n_in / QK;
    const std::size_t row_bytes = std::size_t(bpr) * sizeof(Q6KBlock);
    auto* w = static_cast<uint8_t*>(weights);
    constexpr int WG = 256;
    // One work-group a row: the row goes to local memory, then each byte is written to its place in the split
    // arrays, so the rewrite is in place and needs no second buffer.
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint8_t, 1> row(sycl::range<1>(row_bytes), h);
        h.parallel_for(sycl::nd_range<1>(std::size_t(n_out) * WG, WG), [=](sycl::nd_item<1> it) {
            uint8_t* r = w + it.get_group(0) * row_bytes;
            const int t = (int) it.get_local_id(0);
            for (std::size_t i = t; i < row_bytes; i += WG) row[i] = r[i];
            sycl::group_barrier(it.get_group());
            for (std::size_t i = t; i < row_bytes; i += WG) {
                const std::size_t b = i / sizeof(Q6KBlock), o = i % sizeof(Q6KBlock);
                std::size_t to;
                if (o < 128) to = b * 128 + o;
                else if (o < 192) to = std::size_t(bpr) * 128 + b * 64 + (o - 128);
                else if (o < 208) to = std::size_t(bpr) * 192 + b * 16 + (o - 192);
                else to = std::size_t(bpr) * 208 + b * 2 + (o - 208);
                r[to] = row[i];
            }
        });
    });
}

bool native_mmvq_supported(int ggml_type) noexcept {
    return ggml_type == kNativeQ6KRows || ggml_type == kNativeQ8Rows || ggml_type == 2 || ggml_type == 3 ||
           ggml_type == 6 || ggml_type == 7 || ggml_type == 8 ||
           ggml_type == 10 || ggml_type == 11 ||
           ggml_type == 12 || ggml_type == 13 || ggml_type == 14 || ggml_type == 20 ||
           ggml_type == 23 || ggml_type == 42 || ggml_type == 142 || ggml_type == 16 || ggml_type == 17 || ggml_type == 18 ||
           ggml_type == 21 || ggml_type == 22 || ggml_type == 29 || ggml_type == 19;
}

std::size_t native_mmvq_weight_bytes(int ggml_type, int n_in, int n_out) {
    int block_elems, block_bytes;
    switch (ggml_type) {
    case 2: block_elems = 32; block_bytes = 18; break;
    case 3: block_elems = 32; block_bytes = 20; break;   // Q4_1 (a few down projections of llama-quantize's Q4_0)
    case 6: block_elems = 32; block_bytes = 22; break;
    case 7: block_elems = 32; block_bytes = 24; break;   // Q5_1 (OrcaRouter Q4_K_S, upstream d652cd6)
    case 8: block_elems = 32; block_bytes = 34; break;
    case 20: block_elems = 32; block_bytes = 18; break;
    case 10: block_elems = 256; block_bytes = 84; break;
    case 11: block_elems = 256; block_bytes = 110; break;
    case 12: block_elems = 256; block_bytes = 144; break;
    case 13: block_elems = 256; block_bytes = 176; break;
    case 14: block_elems = 256; block_bytes = 210; break;
    case kNativeQ6KRows: block_elems = 512; block_bytes = 420; break;   // whole rows of an even block count
    case kNativeQ8Rows: block_elems = 64; block_bytes = 68; break;
    case 23: block_elems = 256; block_bytes = 136; break;
    case 42: block_elems = 64; block_bytes = 18; break;
    case 142: block_elems = 128; block_bytes = 34; break;
    case 16: case 17: case 18: case 19: case 21: case 22: case 29:
        block_elems = 256; block_bytes = (int) iq_row_bytes(ggml_type, 256); break;
    default: throw std::invalid_argument("unsupported native MMVQ GGML type");
    }
    validate_shape(n_in, 1, block_elems);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    const std::size_t row_bytes = std::size_t(n_in / block_elems) * block_bytes;
    if (row_bytes > std::numeric_limits<std::size_t>::max() / std::size_t(n_out)) {
        throw std::length_error("native MMVQ weight byte count overflows size_t");
    }
    return row_bytes * std::size_t(n_out);
}

bool native_mmvq_pair(int ggml_type, const void* w1, const void* w2, const void* x_q8_1, float* y1, float* y2,
                      int n_in, int n_out, int ncols, void* stream, int n_out2) {
    switch (ggml_type) {
    case 2: return mmvq_pair<Q40Traits>(w1, w2, x_q8_1, y1, y2, n_in, n_out, ncols, stream, n_out2);
    case 3: return mmvq_pair<Q41Traits>(w1, w2, x_q8_1, y1, y2, n_in, n_out, ncols, stream, n_out2);
    case 6: return mmvq_pair<Q50Traits>(w1, w2, x_q8_1, y1, y2, n_in, n_out, ncols, stream, n_out2);
    case 8: return mmvq_pair<Q80Traits>(w1, w2, x_q8_1, y1, y2, n_in, n_out, ncols, stream, n_out2);
    case 20: return mmvq_pair<IQ4NLTraits>(w1, w2, x_q8_1, y1, y2, n_in, n_out, ncols, stream, n_out2);
    case 12: return mmvq_pair<Q4KTraits>(w1, w2, x_q8_1, y1, y2, n_in, n_out, ncols, stream, n_out2);
    case 13: return mmvq_pair<Q5KTraits>(w1, w2, x_q8_1, y1, y2, n_in, n_out, ncols, stream, n_out2);
    case 14: return mmvq_pair<Q6KTraits>(w1, w2, x_q8_1, y1, y2, n_in, n_out, ncols, stream, n_out2);
    case kNativeQ6KRows:
        return native_q6_k_rows_ok(n_in) && mmvq_pair<Q6KRowTraits>(w1, w2, x_q8_1, y1, y2, n_in, n_out, ncols, stream, n_out2);
    case kNativeQ8Rows:
        return native_q8_0_rows_ok(n_in) && mmvq_pair<Q80RowTraits>(w1, w2, x_q8_1, y1, y2, n_in, n_out, ncols, stream, n_out2);
    case 23: return mmvq_pair<IQ4XSTraits>(w1, w2, x_q8_1, y1, y2, n_in, n_out, ncols, stream, n_out2);
    case 142: return mmvq_pair<PQ20Traits>(w1, w2, x_q8_1, y1, y2, n_in, n_out, ncols, stream, n_out2);
    default: return false;   // the K-quants' and i-quants' own kernels: two launches
    }
}

bool native_mmvq_pair2(int type1, const void* w1, int type2, const void* w2, const void* x_q8_1, float* y1, float* y2,
                       int n_in, int n_out1, int ncols, void* stream, int n_out2) {
    if (type1 == type2) return native_mmvq_pair(type1, w1, w2, x_q8_1, y1, y2, n_in, n_out1, ncols, stream, n_out2);
    int m1 = n_out1, m2 = n_out2 > 0 ? n_out2 : n_out1;
    // Canonicalize order (type1 < type2) by swapping operands so 6 template instantiations cover all 12 ordered pairs.
    if (type1 > type2) {
        std::swap(type1, type2);
        std::swap(w1, w2);
        std::swap(y1, y2);
        std::swap(m1, m2);
    }
    if (type1 == 20 && type2 == 23)
        return mmvq_pair2_impl<IQ4NLTraits, IQ4XSTraits>(w1, w2, x_q8_1, y1, y2, n_in, m1, ncols, stream, m2);
    if (type1 == 20 && type2 == kNativeQ6KRows)
        return native_q6_k_rows_ok(n_in) &&
               mmvq_pair2_impl<IQ4NLTraits, Q6KRowTraits>(w1, w2, x_q8_1, y1, y2, n_in, m1, ncols, stream, m2);
    if (type1 == 20 && type2 == kNativeQ8Rows)
        return native_q8_0_rows_ok(n_in) &&
               mmvq_pair2_impl<IQ4NLTraits, Q80RowTraits>(w1, w2, x_q8_1, y1, y2, n_in, m1, ncols, stream, m2);
    if (type1 == 23 && type2 == kNativeQ6KRows)
        return native_q6_k_rows_ok(n_in) &&
               mmvq_pair2_impl<IQ4XSTraits, Q6KRowTraits>(w1, w2, x_q8_1, y1, y2, n_in, m1, ncols, stream, m2);
    if (type1 == 23 && type2 == kNativeQ8Rows)
        return native_q8_0_rows_ok(n_in) &&
               mmvq_pair2_impl<IQ4XSTraits, Q80RowTraits>(w1, w2, x_q8_1, y1, y2, n_in, m1, ncols, stream, m2);
    if (type1 == kNativeQ6KRows && type2 == kNativeQ8Rows)
        return native_q6_k_rows_ok(n_in) && native_q8_0_rows_ok(n_in) &&
               mmvq_pair2_impl<Q6KRowTraits, Q80RowTraits>(w1, w2, x_q8_1, y1, y2, n_in, m1, ncols, stream, m2);
    return false;
}

void native_mmvq(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                 int n_in, int n_out, int ncols, void* stream) {
    switch (ggml_type) {
    case 2: mmvq<Q40Traits>(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 3: mmvq<Q41Traits>(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 6: mmvq<Q50Traits>(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 8: mmvq<Q80Traits>(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 20: mmvq<IQ4NLTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 10: mmvq<Q2KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 11: mmvq<Q3KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 12: mmvq<Q4KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 13: mmvq<Q5KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 14: mmvq<Q6KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case kNativeQ6KRows:
        if (!native_q6_k_rows_ok(n_in)) throw std::invalid_argument("Q6_K rows need an even number of blocks per row");
        mmvq<Q6KRowTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        break;
    case kNativeQ8Rows:
        if (!native_q8_0_rows_ok(n_in)) throw std::invalid_argument("Q8_0 rows need an even number of blocks per row");
        mmvq<Q80RowTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        break;
    case 23: mmvq<IQ4XSTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 42: mmvq<Q20Traits>(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 142: mmvq<PQ20Traits>(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    // Q5_1 and the i-quants: their dot products are iq_kernels.cpp's (iq_gemv.hpp)
    case 7: iq_body<7>(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 16: iq_body<16>(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 17: iq_body<17>(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 18: iq_body<18>(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 19: iq_body<19>(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 21: iq_body<21>(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 22: iq_body<22>(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 29: iq_body<29>(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    default: throw std::invalid_argument("unsupported native MMVQ GGML type " + std::to_string(ggml_type));
    }
}

bool native_mmvq_indexed_supported(int ggml_type) noexcept {
    switch (ggml_type) {
    case 2: case 3: case 6: case 8: case 20: case 10: case 11: case 12: case 13: case 14:
    case kNativeQ6KRows: case kNativeQ8Rows: case 23: case 42: case 142:
        return true;
    default:
        return false;
    }
}

bool native_mmvq_indexed(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                         int n_in, int n_cand, const int32_t* cand, const int32_t* vocab_map, void* stream,
                         int ncols) {
    if (!native_mmvq_indexed_supported(ggml_type)) return false;
    if (n_cand <= 0) return true;
    if (ncols < 1 || ncols > MAX_NCOLS) return false;
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_pointer(cand);
    auto& q = validate_stream(stream);
    const int sg = xe::native_sg_16_or_32(q.get_device());
    auto fire_n = [&](auto tag, auto nc_tag) {
        using F = typename decltype(tag)::type;
        constexpr int NC = decltype(nc_tag)::value;
        validate_shape(n_in, NC, F::DIV);
        if constexpr (std::is_same_v<F, IQ4XSTraits>) {
            if (sg == 32 && iq4xs_lds_fits(NC, n_in)) {
                launch_iq4xs_lds_indexed<NC, 8>(q, weights, x_q8_1, y, n_in, n_cand, cand, vocab_map);
                return;
            }
        }
        if constexpr (NC >= 3) {
            const std::size_t lmem = q.get_device().get_info<sycl::info::device::local_mem_size>();
            const std::size_t need = (sg == 16) ? mmvq_row_slm_bytes<F, NC, 8, 16>()
                                                : mmvq_row_slm_bytes<F, NC, 8, 32>();
            if (mmvq_slm_enabled() && lmem >= need) {
                if (sg == 16) launch_row_slm_indexed<F, NC, 8, 16>(q, weights, x_q8_1, y, n_in, n_cand, cand, vocab_map);
                else launch_row_slm_indexed<F, NC, 8, 32>(q, weights, x_q8_1, y, n_in, n_cand, cand, vocab_map);
                return;
            }
        }
        if (sg == 16) launch_row_indexed<F, NC, 8, 16>(q, weights, x_q8_1, y, n_in, n_cand, cand, vocab_map);
        else launch_row_indexed<F, NC, 8, 32>(q, weights, x_q8_1, y, n_in, n_cand, cand, vocab_map);
    };
    auto fire = [&](auto tag) {
        switch (ncols) {
        case 1: fire_n(tag, std::integral_constant<int, 1>{}); break;
        case 2: fire_n(tag, std::integral_constant<int, 2>{}); break;
        case 3: fire_n(tag, std::integral_constant<int, 3>{}); break;
        case 4: fire_n(tag, std::integral_constant<int, 4>{}); break;
        case 5: fire_n(tag, std::integral_constant<int, 5>{}); break;
        case 6: fire_n(tag, std::integral_constant<int, 6>{}); break;
        case 7: fire_n(tag, std::integral_constant<int, 7>{}); break;
        default: fire_n(tag, std::integral_constant<int, 8>{}); break;
        }
    };
    switch (ggml_type) {
    case 2: fire(std::type_identity<Q40Traits>{}); break;
    case 3: fire(std::type_identity<Q41Traits>{}); break;
    case 6: fire(std::type_identity<Q50Traits>{}); break;
    case 8: fire(std::type_identity<Q80Traits>{}); break;
    case 20: fire(std::type_identity<IQ4NLTraits>{}); break;
    case 10: fire(std::type_identity<Q2KTraits>{}); break;
    case 11: fire(std::type_identity<Q3KTraits>{}); break;
    case 12: fire(std::type_identity<Q4KTraits>{}); break;
    case 13: fire(std::type_identity<Q5KTraits>{}); break;
    case 14: fire(std::type_identity<Q6KTraits>{}); break;
    case kNativeQ6KRows:
        if (!native_q6_k_rows_ok(n_in)) throw std::invalid_argument("Q6_K rows need an even number of blocks per row");
        fire(std::type_identity<Q6KRowTraits>{});
        break;
    case kNativeQ8Rows:
        if (!native_q8_0_rows_ok(n_in)) throw std::invalid_argument("Q8_0 rows need an even number of blocks per row");
        fire(std::type_identity<Q80RowTraits>{});
        break;
    case 23: fire(std::type_identity<IQ4XSTraits>{}); break;
    case 42: fire(std::type_identity<Q20Traits>{}); break;
    case 142: fire(std::type_identity<PQ20Traits>{}); break;
    default: return false;
    }
    return true;
}

void native_mmvq_tune(int ggml_type, const void* weights, int n_in, int n_out, void* stream, int regions,
                      const void* const* region_ptrs, const uint64_t* region_bytes) {
    const Regions r{regions, region_ptrs, region_bytes};
    switch (ggml_type) {
    case 2: mmvq_tune<Q40Traits>(weights, n_in, n_out, stream, r); break;
    case 3: mmvq_tune<Q41Traits>(weights, n_in, n_out, stream, r); break;
    case 6: mmvq_tune<Q50Traits>(weights, n_in, n_out, stream, r); break;
    case 8: mmvq_tune<Q80Traits>(weights, n_in, n_out, stream, r); break;
    case 20: mmvq_tune<IQ4NLTraits>(weights, n_in, n_out, stream, r); break;
    case 10: mmvq_tune<Q2KTraits>(weights, n_in, n_out, stream, r); break;
    case 11: mmvq_tune<Q3KTraits>(weights, n_in, n_out, stream, r); break;
    case 12: mmvq_tune<Q4KTraits>(weights, n_in, n_out, stream, r); break;
    case 13: mmvq_tune<Q5KTraits>(weights, n_in, n_out, stream, r); break;
    case 14: mmvq_tune<Q6KTraits>(weights, n_in, n_out, stream, r); break;
    case kNativeQ6KRows:
        if (native_q6_k_rows_ok(n_in)) mmvq_tune<Q6KRowTraits>(weights, n_in, n_out, stream, r);
        break;
    case kNativeQ8Rows:
        if (native_q8_0_rows_ok(n_in)) mmvq_tune<Q80RowTraits>(weights, n_in, n_out, stream, r);
        break;
    case 23: mmvq_tune<IQ4XSTraits>(weights, n_in, n_out, stream, r); break;
    case 42: mmvq_tune<Q20Traits>(weights, n_in, n_out, stream, r); break;
    case 142: mmvq_tune<PQ20Traits>(weights, n_in, n_out, stream, r); break;
    case 7: iq_tune<7>(weights, n_in, n_out, stream); break;
    case 16: iq_tune<16>(weights, n_in, n_out, stream); break;
    case 17: iq_tune<17>(weights, n_in, n_out, stream); break;
    case 18: iq_tune<18>(weights, n_in, n_out, stream); break;
    case 19: iq_tune<19>(weights, n_in, n_out, stream); break;
    case 21: iq_tune<21>(weights, n_in, n_out, stream); break;
    case 22: iq_tune<22>(weights, n_in, n_out, stream); break;
    case 29: iq_tune<29>(weights, n_in, n_out, stream); break;
    default: break;
    }
}

} // namespace strata::kernels

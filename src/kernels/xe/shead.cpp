// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-FileCopyrightText: 2026 the YASAKANI authors
// SPDX-License-Identifier: LGPL-3.0-or-later AND Apache-2.0
// src/kernels/xe/shead.cpp - see include/strata/kernels/shead.hpp.
#define STRATA_DEVICE_ARCH_TAG_TU xe_shead
#include "strata/kernels/shead.hpp"
#include "strata/kernels/draft_head.hpp"

#include "strata/core/runtime.hpp"
#include "strata/kernels/device_arch_tag.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace strata::kernels {
namespace {

constexpr int kSheadRowChunk = 8;
constexpr int kSheadTokPerWg = 32;

}  // namespace

void shead_top512(const float* h, const float* bt, const int8_t* a, const float* as, const int8_t* w,
                  const float* ws, int rows, int hidden, int rank, int vocab, float* q, float* score,
                  int32_t* candidates, float* exact, int32_t* sort_tmp, int32_t* top_id, float* top_value, void* stream) {
    if (!h || !bt || !a || !as || !w || !ws || !q || !score || !candidates || !exact || !top_id || !top_value ||
        !sort_tmp || !stream || rows < 1 || hidden < 1 || rank < 1 || vocab < 512)
        throw std::invalid_argument("shead: invalid buffers or shape");
    sycl::queue& qu = core::Runtime::get().stream(stream);
    constexpr int M = 512, TOP = 16;
    const auto device = qu.get_device();
    const size_t limit = std::min(device.get_info<sycl::info::device::max_work_group_size>(),
                                  device.get_info<sycl::info::device::max_work_item_sizes<2>>()[1]);
    int wg = 1;
    while ((size_t) wg * 2 <= limit && wg < 256) wg *= 2;

    // Stage 1: q[r][k] = dot(h[r], bt[k]).  Read bt[k] once across up to kSheadRowChunk rows (7x less bt traffic).
    for (int r0 = 0; r0 < rows; r0 += kSheadRowChunk) {
        const int nr = std::min(kSheadRowChunk, rows - r0);
        qu.parallel_for(sycl::nd_range<1>((size_t) rank * (size_t) wg, (size_t) wg), [=](sycl::nd_item<1> it) {
            const int k = (int) it.get_group(0), t = (int) it.get_local_id(0);
            const float* btk = bt + (size_t) k * hidden;
            float v[kSheadRowChunk] = {};
            for (int j = t; j < hidden; j += wg) {
                const float bv = btk[j];
#pragma unroll
                for (int ri = 0; ri < kSheadRowChunk; ++ri)
                    if (ri < nr) v[ri] = sycl::fma(h[(size_t) (r0 + ri) * hidden + j], bv, v[ri]);
            }
#pragma unroll
            for (int ri = 0; ri < kSheadRowChunk; ++ri)
                if (ri < nr) {
                    const float s = sycl::reduce_over_group(it.get_group(), v[ri], sycl::plus<float>());
                    if (t == 0) q[(size_t) (r0 + ri) * rank + k] = s;
                }
        });
    }

    // Stage 2: score[r][token] = dot(q[r], a[token]) * as[token].
    // Keep q[chunk][rank] in SLM (one load + one barrier per WG) and assign one sub-group per token so each sub-group
    // reads a[token][0..rank-1] coalesced and reduces via sub-group shuffles with zero work-group barriers inside the
    // token loop.  Fall back cleanly if a device has too little SLM for the chunk.
    const size_t local_mem = device.get_info<sycl::info::device::local_mem_size>();
    const int wg2 = std::min(wg, 128);
    if ((size_t) kSheadRowChunk * (size_t) rank * sizeof(float) <= local_mem && wg2 >= 32) {
        const size_t nwg = ((size_t) vocab + kSheadTokPerWg - 1) / kSheadTokPerWg;
        for (int r0 = 0; r0 < rows; r0 += kSheadRowChunk) {
            const int nr = std::min(kSheadRowChunk, rows - r0);
            const size_t slm_elems = (size_t) nr * (size_t) rank;
            qu.submit([&](sycl::handler& ch) {
                sycl::local_accessor<float, 1> ql(sycl::range<1>(slm_elems), ch);
                ch.parallel_for(sycl::nd_range<1>(nwg * (size_t) wg2, (size_t) wg2), [=](sycl::nd_item<1> it) {
                    const int lid = (int) it.get_local_id(0);
                    const int tok0 = (int) it.get_group(0) * kSheadTokPerWg;
                    const int tok1 = sycl::min(vocab, tok0 + kSheadTokPerWg);
                    for (int i = lid; i < nr * rank; i += wg2)
                        ql[i] = q[(size_t) r0 * rank + i];
                    sycl::group_barrier(it.get_group());
                    const auto sg = it.get_sub_group();
                    const int sg_size = (int) sg.get_local_range()[0];
                    const int sg_lane = (int) sg.get_local_id()[0];
                    const int sg_id = (int) sg.get_group_id()[0];
                    const int n_sg = (int) sg.get_group_range()[0];
                    const bool vec4 = (rank % 4) == 0;
                    const int rank4 = rank >> 2;
                    for (int tok = tok0 + sg_id; tok < tok1; tok += n_sg) {
                        const int8_t* at = a + (size_t) tok * rank;
                        float v[kSheadRowChunk] = {};
                        if (vec4) {
                            const auto* at4 = reinterpret_cast<const sycl::vec<int8_t, 4>*>(at);
                            for (int j4 = sg_lane; j4 < rank4; j4 += sg_size) {
                                const sycl::vec<int8_t, 4> av = at4[j4];
                                const float a0 = (float) av[0], a1 = (float) av[1], a2 = (float) av[2], a3 = (float) av[3];
                                const int j = j4 << 2;
#pragma unroll
                                for (int ri = 0; ri < kSheadRowChunk; ++ri)
                                    if (ri < nr) {
                                        const int qo = ri * rank + j;
                                        float s = sycl::fma(ql[qo], a0, v[ri]);
                                        s = sycl::fma(ql[qo + 1], a1, s);
                                        s = sycl::fma(ql[qo + 2], a2, s);
                                        v[ri] = sycl::fma(ql[qo + 3], a3, s);
                                    }
                            }
                        } else {
                            for (int j = sg_lane; j < rank; j += sg_size) {
                                const float av = (float) at[j];
#pragma unroll
                                for (int ri = 0; ri < kSheadRowChunk; ++ri)
                                    if (ri < nr) v[ri] = sycl::fma(ql[ri * rank + j], av, v[ri]);
                            }
                        }
                        const float sc = as[tok];
#pragma unroll
                        for (int ri = 0; ri < kSheadRowChunk; ++ri)
                            if (ri < nr) {
                                const float s = sycl::reduce_over_group(sg, v[ri], sycl::plus<float>());
                                if (sg_lane == 0) {
                                    const float val = s * sc;
                                    score[(size_t) (r0 + ri) * vocab + tok] = sycl::isnan(val) ? -INFINITY : val;
                                }
                            }
                    }
                });
            });
        }
    } else {
        qu.parallel_for(sycl::nd_range<2>({(size_t) rows, (size_t) vocab * wg}, {1, (size_t) wg}), [=](sycl::nd_item<2> it) {
            const int r = (int) it.get_group(0), token = (int) it.get_group(1), t = (int) it.get_local_id(1);
            float v = 0;
            for (int j = t; j < rank; j += wg) v += q[(size_t) r * rank + j] * (float) a[(size_t) token * rank + j];
            v = sycl::reduce_over_group(it.get_group(), v, sycl::plus<float>());
            if (t == 0) {
                const float value = v * as[token];
                score[(size_t) r * vocab + token] = sycl::isnan(value) ? -INFINITY : value;
            }
        });
    }

    // Stage 3: Share the exact vocabulary top-k with the draft head, including its ID tie rule.
    const size_t scratch_bytes = topk_scratch_bytes(vocab, M);
    for (int r = 0; r < rows; ++r)
        topk(score + (size_t) r * vocab, vocab, M, candidates + (size_t) r * M,
             reinterpret_cast<uint8_t*>(sort_tmp) + (size_t) r * scratch_bytes, stream);

    // Stage 4: Exact int8 rescoring of the 512 shortlisted candidates per row (vectorized 4-byte reads when hidden%4==0).
    qu.parallel_for(sycl::nd_range<2>({(size_t) rows, (size_t) M * wg}, {1, (size_t) wg}), [=](sycl::nd_item<2> it) {
        const int r = (int) it.get_group(0), k = (int) it.get_group(1), t = (int) it.get_local_id(1);
        const int id = candidates[(size_t) r * M + k];
        const float* hr = h + (size_t) r * hidden;
        const int8_t* wid = w + (size_t) id * hidden;
        float v = 0;
        if ((hidden % 4) == 0) {
            const auto* w4 = reinterpret_cast<const sycl::vec<int8_t, 4>*>(wid);
            const int h4 = hidden >> 2;
            for (int j4 = t; j4 < h4; j4 += wg) {
                const sycl::vec<int8_t, 4> wv = w4[j4];
                const int j = j4 << 2;
                v = sycl::fma(hr[j], (float) wv[0], v);
                v = sycl::fma(hr[j + 1], (float) wv[1], v);
                v = sycl::fma(hr[j + 2], (float) wv[2], v);
                v = sycl::fma(hr[j + 3], (float) wv[3], v);
            }
        } else {
            for (int j = t; j < hidden; j += wg) v = sycl::fma(hr[j], (float) wid[j], v);
        }
        v = sycl::reduce_over_group(it.get_group(), v, sycl::plus<float>());
        if (t == 0) {
            const float value = v * ws[id];
            exact[(size_t) r * M + k] = sycl::isnan(value) ? -INFINITY : value;
        }
    });

    // Stage 5: Final top-16 with mapped token-ID tie-breaking.
    for (int r = 0; r < rows; ++r)
        topk_mapped(exact + (size_t) r * M, candidates + (size_t) r * M, M, TOP, top_id + (size_t) r * TOP,
                    top_value + (size_t) r * TOP, reinterpret_cast<uint8_t*>(sort_tmp) + (size_t) r * scratch_bytes,
                    stream);
}

}  // namespace strata::kernels

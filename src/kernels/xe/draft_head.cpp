// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/kernels/xe/draft_head.cpp - see include/strata/kernels/draft_head.hpp.
#include "strata/kernels/draft_head.hpp"

#include "strata/core/runtime.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace strata::kernels {
namespace {

sycl::queue& Q(void* stream) { return core::Runtime::get().stream(stream); }

void done(void* stream, const sycl::event& e, const char* what) {
    if (!stream) core::Runtime::get().wait(e, what);
}

constexpr int kTopWG = 256, kTopPer = 16, kTopChunk = kTopWG * kTopPer;   // topk_stage's work-group and chunk
constexpr int kWideTile = 1024;                                         // topk_wide's SLM bitonic tile (k > 64)

// One stage of topk: each work-group the k largest of its kTopChunk of the `n` values (their indices `ids_in[i]`, or
// i without), into out_v / out_i at k a group.  Each work-item holds kTopPer of them; the group's reductions pick one
// a turn, so no local memory and no barrier of its own.
template <bool Stable>
sycl::event topk_stage(sycl::queue& q, const float* v, const int32_t* ids_in, int64_t n, int k, float* out_v,
                       int32_t* out_i) {
    const int64_t groups = (n + kTopChunk - 1) / kTopChunk;
    return q.parallel_for(sycl::nd_range<1>((size_t) groups * kTopWG, kTopWG), [=](sycl::nd_item<1> it) {
        constexpr float kNone = -std::numeric_limits<float>::infinity();
        const int64_t g = (int64_t) it.get_group(0), base = g * kTopChunk;
        const int t = (int) it.get_local_id(0);
        float val[kTopPer];
        int32_t id[kTopPer];
#pragma unroll
        for (int i = 0; i < kTopPer; ++i) {
            const int64_t at = base + (int64_t) i * kTopWG + t;
            val[i] = at < n ? v[at] : kNone;
            id[i] = at < n ? (ids_in != nullptr ? ids_in[at] : (int32_t) at) : -1;
        }
        for (int j = 0; j < k; ++j) {
            float best = kNone;
            int slot = -1;
#pragma unroll
            for (int i = 0; i < kTopPer; ++i) {
                if (id[i] < 0) continue;
                if (slot < 0 || val[i] > best || (Stable && val[i] == best && id[i] < id[slot])) {
                    best = val[i];
                    slot = i;
                }
            }
            const float top = sycl::reduce_over_group(it.get_group(), best, sycl::maximum<float>());
            if constexpr (Stable) {
                const int winner = sycl::reduce_over_group(it.get_group(),
                                                           slot >= 0 && best == top ? id[slot] : INT32_MAX,
                                                           sycl::minimum<int>());
                if (slot >= 0 && id[slot] == winner) {
                    out_v[g * k + j] = top;
                    out_i[g * k + j] = winner;
                    id[slot] = -1;
                } else if (winner == INT32_MAX && t == 0) {
                    out_v[g * k + j] = kNone;
                    out_i[g * k + j] = -1;
                }
            } else {
                // the lowest work-item holding it gives it up, so one value leaves the chunk each turn
                const int who = sycl::reduce_over_group(it.get_group(), slot >= 0 && best == top ? t : kTopWG,
                                                        sycl::minimum<int>());
                if (t == who) {
                    out_v[g * k + j] = top;
                    out_i[g * k + j] = id[slot];
                    id[slot] = -1;
                } else if (who == kTopWG && t == 0) {   // fewer than k values in the chunk
                    out_v[g * k + j] = kNone;
                    out_i[g * k + j] = -1;
                }
            }
        }
    });
}


// Devices that cannot launch 256 work-items keep the same 4096-value chunks. The local taken
// flags replace the fast form's per-thread register list; this path is not yet speed-measured.
sycl::event topk_stage_small(sycl::queue& q, const float* v, const int32_t* ids_in, int64_t n, int k, float* out_v,
                             int32_t* out_i, int wg) {
    const int64_t groups = (n + kTopChunk - 1) / kTopChunk;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint8_t, 1> taken(kTopChunk, h);
        h.parallel_for(sycl::nd_range<1>((size_t) groups * wg, (size_t) wg), [=](sycl::nd_item<1> it) {
            const int64_t g = (int64_t) it.get_group(0), base = g * kTopChunk;
            const int t = (int) it.get_local_id(0);
            auto group = it.get_group();
            for (int i = t; i < kTopChunk; i += wg) {
                const int64_t at = base + i;
                taken[i] = at >= n || (ids_in != nullptr && ids_in[at] < 0);
            }
            sycl::group_barrier(group);
            for (int j = 0; j < k; ++j) {
                float best = -std::numeric_limits<float>::infinity();
                int id = INT32_MAX;
                for (int i = t; i < kTopChunk; i += wg) {
                    if (taken[i]) continue;
                    const int64_t at = base + i;
                    const int next = ids_in ? ids_in[at] : (int) at;
                    const float value = v[at];
                    if (value > best || (value == best && next < id)) { best = value; id = next; }
                }
                const float top = sycl::reduce_over_group(group, best, sycl::maximum<float>());
                const int winner = sycl::reduce_over_group(group, best == top ? id : INT32_MAX, sycl::minimum<int>());
                if (t == 0) { out_v[g * k + j] = top; out_i[g * k + j] = winner == INT32_MAX ? -1 : winner; }
                if (winner != INT32_MAX)
                    for (int i = t; i < kTopChunk; i += wg) {
                        if (taken[i]) continue;
                        const int64_t at = base + i;
                        if ((ids_in ? ids_in[at] : (int) at) == winner) taken[i] = 1;
                    }
                sycl::group_barrier(group);
            }
        });
    });
}

// Wide selection (k > 64, e.g. SHEAD top-512): SLM bitonic sort of 1024-value tiles followed by parallel binary-search
// merges.  Breaks ties by lower mapped ID (or index when map is null).
sycl::event topk_wide(sycl::queue& q, const float* v, const int32_t* map, int64_t n, int k, int32_t* ids,
                      float* values, void* scratch, int wg) {
    const int chunks = (int) ((n - 1) / kWideTile + 1);
    auto* src = static_cast<int32_t*>(scratch);
    int32_t* dst = src + (size_t) chunks * (size_t) k;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> score(kWideTile, h);
        sycl::local_accessor<int32_t, 1> index(kWideTile, h);
        h.parallel_for(sycl::nd_range<1>((size_t) chunks * (size_t) wg, (size_t) wg), [=](sycl::nd_item<1> it) {
            const int chunk = (int) it.get_group(0), t = (int) it.get_local_id(0);
            const auto group = it.get_group();
            for (int i = t; i < kWideTile; i += wg) {
                const int64_t at = (int64_t) chunk * kWideTile + i;
                index[i] = at < n ? (int32_t) at : INT32_MAX;
                score[i] = at < n ? v[at] : -std::numeric_limits<float>::infinity();
            }
            sycl::group_barrier(group);
            for (int span = 2; span <= kWideTile; span *= 2) {
                for (int stride = span / 2; stride > 0; stride /= 2) {
                    for (int i = t; i < kWideTile; i += wg) {
                        const int j = i ^ stride;
                        if (j <= i) continue;
                        const int ii = index[i], jj = index[j];
                        const int ki = ii == INT32_MAX ? INT32_MAX : (map ? map[ii] : ii);
                        const int kj = jj == INT32_MAX ? INT32_MAX : (map ? map[jj] : jj);
                        const bool j_better = score[j] > score[i] || (score[j] == score[i] && kj < ki);
                        const bool i_better = score[i] > score[j] || (score[i] == score[j] && ki < kj);
                        if (((i & span) == 0 && j_better) || ((i & span) != 0 && i_better)) {
                            const float tmp = score[i];
                            score[i] = score[j];
                            score[j] = tmp;
                            index[i] = jj;
                            index[j] = ii;
                        }
                    }
                    sycl::group_barrier(group);
                }
            }
            for (int i = t; i < k; i += wg) src[(size_t) chunk * (size_t) k + (size_t) i] = index[i];
        });
    });
    int lists = chunks;
    while (lists > 1) {
        const int next = (lists + 1) / 2;
        const size_t work = (size_t) next * 2 * (size_t) k;
        q.parallel_for(sycl::nd_range<1>(((work + (size_t) wg - 1) / (size_t) wg) * (size_t) wg, (size_t) wg),
                       [=](sycl::nd_item<1> it) {
                           const size_t j = it.get_global_id(0);
                           if (j >= work) return;
                           const int pair = (int) (j / (2 * (size_t) k)), item = (int) (j % (2 * (size_t) k));
                           const int side = item / k, row = item % k, left = pair * 2, right = left + 1;
                           int32_t* out = dst + (size_t) pair * (size_t) k;
                           if (right >= lists) {
                               if (side == 0) out[row] = src[(size_t) left * (size_t) k + (size_t) row];
                               return;
                           }
                           const int ix = src[(size_t) (left + side) * (size_t) k + (size_t) row];
                           if (ix == INT32_MAX) return;
                           const float value = v[ix];
                           const int id = map ? map[ix] : ix;
                           const int32_t* other = src + (size_t) (left + 1 - side) * (size_t) k;
                           int lo = 0, hi = k;
                           while (lo < hi) {
                               const int mid = (lo + hi) / 2, ox = other[mid];
                               const float ov = ox == INT32_MAX ? -std::numeric_limits<float>::infinity() : v[ox];
                               const int oid = ox == INT32_MAX ? INT32_MAX : (map ? map[ox] : ox);
                               if (ov > value || (ov == value && oid < id)) lo = mid + 1;
                               else hi = mid;
                           }
                           if (row + lo < k) out[row + lo] = ix;
                       });
        lists = next;
        int32_t* swap = src;
        src = dst;
        dst = swap;
    }
    return q.parallel_for(sycl::range<1>((size_t) k), [=](sycl::id<1> p) {
        const int ix = src[p[0]];
        ids[p[0]] = ix == INT32_MAX ? -1 : (map ? map[ix] : ix);
        if (values) values[p[0]] = ix == INT32_MAX ? -std::numeric_limits<float>::infinity() : v[ix];
    });
}


}  // namespace

std::size_t int2_row_bytes(int n_in) {
    return (std::size_t) n_in / 4 + (std::size_t) (n_in / kInt2Group) * 4;
}

void int2_pack_rows(const float* rows, int64_t n_rows, int n_in, uint8_t* out) {
    if (n_in <= 0 || n_in % kInt2Group != 0) throw std::invalid_argument("int2_pack_rows: n_in is not a multiple of 128");
    const std::size_t rb = int2_row_bytes(n_in);
    for (int64_t r = 0; r < n_rows; ++r) {
        const float* x = rows + r * (int64_t) n_in;
        uint8_t* codes = out + (std::size_t) r * rb;
        auto* scales = reinterpret_cast<sycl::half*>(codes + n_in / 4);
        std::fill(codes, codes + n_in / 4, (uint8_t) 0);
        for (int g = 0; g < n_in / kInt2Group; ++g) {
            const float* xg = x + (std::size_t) g * kInt2Group;
            const auto [lo, hi] = std::minmax_element(xg, xg + kInt2Group);
            const sycl::half m = (sycl::half) *lo, d = (sycl::half) ((*hi - *lo) / 3.0f);
            sycl::half* md = scales + (std::size_t) g * 2;
            md[0] = m;
            md[1] = d;
            const float fm = (float) m, fd = (float) d;
            for (int i = 0; i < kInt2Group; ++i) {
                const int q = fd > 0.0f ? std::clamp((int) std::lround((xg[i] - fm) / fd), 0, 3) : 0;
                const int at = g * kInt2Group + i;
                codes[at / 4] |= (uint8_t) (q << (2 * (at % 4)));
            }
        }
    }
}

void int2_gemv(const uint8_t* w, const float* x, float* y, int n_in, int64_t n_out, void* stream) {
    if (n_out <= 0) return;
    if (n_in <= 0 || n_in % kInt2Group != 0) throw std::invalid_argument("int2_gemv: n_in is not a multiple of 128");
    // a sub-group a row at a time, its lanes on consecutive 32-bit words of codes (16 values each), a work-group of
    // kRows rows: one work-group a row left most of its time to the launch (B70 271 GB/s, RTX 4070 68 GB/s on the
    // 2560 x 106,299 draft head, 2026-10-26).  The sub-group's width is the device's.
    constexpr int WG = 256, kRows = 32;
    const std::size_t rb = int2_row_bytes(n_in);
    const int words = n_in / 16;
    const int64_t groups = (n_out + kRows - 1) / kRows;
    const auto e = Q(stream).parallel_for(sycl::nd_range<1>((size_t) groups * WG, WG), [=](sycl::nd_item<1> it) {
        const sycl::sub_group sg = it.get_sub_group();
        const int lanes = (int) sg.get_local_range()[0], lane = (int) sg.get_local_id()[0];
        const int n_sg = (int) sg.get_group_range()[0], sgi = (int) sg.get_group_id()[0];
        const int64_t r0 = (int64_t) it.get_group(0) * kRows;
        for (int rr = sgi; rr < kRows; rr += n_sg) {
            const int64_t r = r0 + rr;
            if (r >= n_out) break;   // the same for the whole sub-group
            const uint8_t* row = w + (std::size_t) r * rb;
            const auto* code = reinterpret_cast<const uint32_t*>(row);
            const auto* sc = reinterpret_cast<const sycl::half*>(row + n_in / 4);
            float acc = 0.0f;
            for (int wd = lane; wd < words; wd += lanes) {
                const uint32_t c = code[wd];
                const sycl::float4* xw = reinterpret_cast<const sycl::float4*>(x + (std::size_t) wd * 16);
                float dot = 0.0f, sum = 0.0f;
#pragma unroll
                for (int j4 = 0; j4 < 4; ++j4) {
                    const sycl::float4 xv = xw[j4];
                    const uint32_t cb = c >> (8 * j4);
                    dot = sycl::fma((float) (cb & 3u), xv.x(), dot);
                    dot = sycl::fma((float) ((cb >> 2) & 3u), xv.y(), dot);
                    dot = sycl::fma((float) ((cb >> 4) & 3u), xv.z(), dot);
                    dot = sycl::fma((float) ((cb >> 6) & 3u), xv.w(), dot);
                    sum += (xv.x() + xv.y()) + (xv.z() + xv.w());
                }
                const sycl::half* md = sc + (std::size_t) (wd / (kInt2Group / 16)) * 2;   // the group's minimum and step
                acc = sycl::fma((float) md[1], dot, sycl::fma((float) md[0], sum, acc));
            }
            const float total = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
            if (lane == 0) y[r] = total;
        }
    });
    done(stream, e, "int2_gemv");
}

std::size_t topk_scratch_bytes(int64_t n, int k) {
    // the first stage's candidates at most, twice (the stages go back and forth), values and indices; or topk_wide's
    // two index buffers for k > kTopKMax
    const int64_t c = ((n + kTopChunk - 1) / kTopChunk) * k;
    const std::size_t red = (std::size_t) (2 * c) * (sizeof(float) + sizeof(int32_t));
    if (k <= kTopKMax) return red;
    const int64_t wc = ((n + kWideTile - 1) / kWideTile) * k;
    const std::size_t wide = (std::size_t) (2 * wc) * sizeof(int32_t);
    return std::max(red, wide);
}

void topk_mapped(const float* v, const int32_t* id_map, int64_t n, int k, int32_t* ids, float* values,
                 void* scratch, void* stream) {
    if (k < 1 || k > kTopKSelectionMax || n < 1 || n > INT32_MAX)
        throw std::invalid_argument("topk: invalid k or input length");
    auto& q = Q(stream);
    const auto dev = q.get_device();
    const size_t limit = std::min(dev.get_info<sycl::info::device::max_work_group_size>(),
                                  dev.get_info<sycl::info::device::max_work_item_sizes<1>>()[0]);
    int wg = 1;
    while ((size_t) wg * 2 <= limit && wg < kTopWG) wg *= 2;
    const size_t local = dev.get_info<sycl::info::device::local_mem_size>();
    if (k > kTopKMax && n >= k && local >= kWideTile * (sizeof(float) + sizeof(int32_t))) {
        const auto e = topk_wide(q, v, id_map, n, k, ids, values, scratch, wg);
        done(stream, e, "topk");
        return;
    }
    if (wg < kTopWG && local < kTopChunk)
        throw std::runtime_error("topk: the device cannot hold the selection flags");
    const int64_t cap = ((n + kTopChunk - 1) / kTopChunk) * k;   // topk_scratch_bytes' room for one side
    auto* fv = static_cast<float*>(scratch);
    auto* fi = reinterpret_cast<int32_t*>(fv + 2 * cap);
    float* bv[2] = {fv, fv + cap};
    int32_t* bi[2] = {fi, fi + cap};
    const float* in_v = v;
    const int32_t* in_i = id_map;
    int side = 0;
    sycl::event e;
    while (true) {
        const int64_t groups = (n + kTopChunk - 1) / kTopChunk;
        e = wg == kTopWG ? (id_map != nullptr ? topk_stage<true>(q, in_v, in_i, n, k, bv[side], bi[side])
                                              : topk_stage<false>(q, in_v, in_i, n, k, bv[side], bi[side]))
                         : topk_stage_small(q, in_v, in_i, n, k, bv[side], bi[side], wg);
        n = groups * k;
        in_v = bv[side];
        in_i = bi[side];
        side ^= 1;
        if (groups == 1) break;
    }
    e = q.memcpy(ids, in_i, (size_t) k * sizeof(int32_t));
    if (values != nullptr) e = q.memcpy(values, in_v, (size_t) k * sizeof(float));
    done(stream, e, "topk");
}

void topk(const float* v, int64_t n, int k, int32_t* ids, void* scratch, void* stream) {
    topk_mapped(v, nullptr, n, k, ids, nullptr, scratch, stream);
}

void int2_pad_from(const int32_t* pos, int32_t from, float* y, int64_t n, void* stream) {
    if (n <= 0 || pos == nullptr) return;
    const auto e = Q(stream).parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> i) {
        if (*pos >= from) y[i] = -1.7e38f;
    });
    done(stream, e, "int2_pad_from");
}

void scatter_values(const float* vals, const int32_t* ids, int k, float* y, void* stream) {
    if (k <= 0) return;
    const auto e = Q(stream).parallel_for(sycl::range<1>((size_t) k), [=](sycl::id<1> j) {
        const int32_t at = ids[j];
        if (at >= 0) y[at] = vals[j];
    });
    done(stream, e, "scatter_values");
}

void sketch_input_norm(const float* x, float* norms, int n_in, void* stream) {
    if (n_in <= 0 || norms == nullptr) return;
    auto& qu = Q(stream);
    const auto dev = qu.get_device();
    const size_t limit = std::min(dev.get_info<sycl::info::device::max_work_group_size>(),
                                  dev.get_info<sycl::info::device::max_work_item_sizes<1>>()[0]);
    int wg = 1;
    while ((size_t) wg * 2 <= limit && wg < 256) wg *= 2;
    const auto e = qu.parallel_for(sycl::nd_range<1>((size_t) wg, (size_t) wg), [=](sycl::nd_item<1> it) {
        const int t = (int) it.get_local_id(0);
        float acc = 0.0f;
        for (int j = t; j < n_in; j += wg) {
            const float v = x[j];
            acc = sycl::fma(v, v, acc);
        }
        const float sum2 = sycl::reduce_over_group(it.get_group(), acc, sycl::plus<float>());
        if (t == 0) {
            norms[0] = 0.0f;
            norms[1] = sycl::sqrt(sycl::fmax(0.0f, sum2));
        }
    });
    done(stream, e, "sketch_input_norm");
}

void sketch_gemv_i1(const uint16_t* codes, const uint16_t* scales_f16, const float* x, float* stratum_scores, int n_in,
                    int64_t n_out, int64_t stride, void* stream) {
    if (n_out <= 0 || stride <= 0) return;
    if (n_in <= 0 || n_in % kSketchI1Group != 0)
        throw std::invalid_argument("sketch_gemv_i1: n_in is not a multiple of 128");
    // Full-dimension 1-bit sign+scale GEMV in stratum-major layout [64, stride]:
    // Builds a 16-entry FP16 quartet LUT per 4 inputs in SLM, padded by +2 halves per 32-weight word (130 halves = 260B
    // = 65 4-byte banks; gcd(65, 32) = 1 -> zero SLM/LDS bank conflicts across sub-group lanes on Intel Arc, NVIDIA,
    // and AMD). Each sub-group streams coalesced uint32_t bit-words (8 tree-reduced LUT lookups per 32 weights).
    auto& qu = Q(stream);
    const auto dev = qu.get_device();
    const size_t limit = std::min(dev.get_info<sycl::info::device::max_work_group_size>(),
                                  dev.get_info<sycl::info::device::max_work_item_sizes<1>>()[0]);
    const size_t local = dev.get_info<sycl::info::device::local_mem_size>();
    int wg = 1;
    while ((size_t) wg * 2 <= limit && wg < 256) wg *= 2;
    constexpr int kRows = 64;
    constexpr int kWordLutStride = 130;     // 8 quartets * 16 halves + 2 half padding (65 4-byte banks)
    const int n_words = n_in / 32;          // uint32_t bit-words per row (4 words per 128-element group)
    const int n_q = n_in / 4;               // quartets per row
    const int n_groups = n_in / kSketchI1Group;
    const int64_t total_slots = (int64_t) kSketchStrata * stride;
    const int64_t groups = (total_slots + kRows - 1) / kRows;
    const auto* code32 = reinterpret_cast<const uint32_t*>(codes);
    const auto* sc_h = reinterpret_cast<const sycl::half*>(scales_f16);
    const size_t lut_elems = (size_t) n_words * kWordLutStride;
    const size_t slm_bytes = lut_elems * sizeof(sycl::half) + (size_t) n_groups * sizeof(float);
    const bool use_slm = slm_bytes <= local && wg >= 32;
    sycl::event e;
    if (use_slm) {
        e = qu.submit([&](sycl::handler& h) {
            sycl::local_accessor<sycl::half, 1> lut(lut_elems, h);
            sycl::local_accessor<float, 1> gsum((size_t) n_groups, h);
            h.parallel_for(sycl::nd_range<1>((size_t) groups * (size_t) wg, (size_t) wg), [=](sycl::nd_item<1> it) {
                const int lid = (int) it.get_local_id(0);
                const auto* x4 = reinterpret_cast<const sycl::float4*>(x);
                for (int q = lid; q < n_q; q += wg) {
                    const sycl::float4 xv = x4[q];
                    const float x0 = xv.x(), x1 = xv.y(), x2 = xv.z(), x3 = xv.w();
                    const float p01 = x0 + x1, m01 = x0 - x1;
                    const float a = x3 - x2, b = x3 + x2;
                    const float v0 = a - p01, v1 = a + m01, v2 = a - m01, v3 = a + p01;
                    const float v4 = b - p01, v5 = b + m01, v6 = b - m01, v7 = b + p01;
                    const int wd = q >> 3, qi = q & 7;
                    const size_t qb = (size_t) wd * kWordLutStride + (size_t) qi * 16;
                    lut[qb + 0] = (sycl::half) (-v7);
                    lut[qb + 1] = (sycl::half) (-v6);
                    lut[qb + 2] = (sycl::half) (-v5);
                    lut[qb + 3] = (sycl::half) (-v4);
                    lut[qb + 4] = (sycl::half) (-v3);
                    lut[qb + 5] = (sycl::half) (-v2);
                    lut[qb + 6] = (sycl::half) (-v1);
                    lut[qb + 7] = (sycl::half) (-v0);
                    lut[qb + 8] = (sycl::half) v0;
                    lut[qb + 9] = (sycl::half) v1;
                    lut[qb + 10] = (sycl::half) v2;
                    lut[qb + 11] = (sycl::half) v3;
                    lut[qb + 12] = (sycl::half) v4;
                    lut[qb + 13] = (sycl::half) v5;
                    lut[qb + 14] = (sycl::half) v6;
                    lut[qb + 15] = (sycl::half) v7;
                }
                sycl::group_barrier(it.get_group());
                for (int g = lid; g < n_groups; g += wg) {
                    float gs = 0.0f;
                    const int wd0 = g * 4;
                    for (int w = 0; w < 4; ++w) {
                        const size_t wb = (size_t) (wd0 + w) * kWordLutStride;
                        for (int qi = 0; qi < 8; ++qi) gs += (float) lut[wb + (size_t) qi * 16 + 15];
                    }
                    gsum[g] = gs;
                }
                sycl::group_barrier(it.get_group());
                const sycl::sub_group sg = it.get_sub_group();
                const int lanes = (int) sg.get_local_range()[0], lane = (int) sg.get_local_id()[0];
                const int n_sg = (int) sg.get_group_range()[0], sgi = (int) sg.get_group_id()[0];
                const int64_t slot0 = (int64_t) it.get_group(0) * kRows;
                for (int rr = sgi; rr < kRows; rr += n_sg) {
                    const int64_t slot = slot0 + rr;
                    if (slot >= total_slots) break;
                    const int64_t p = slot / stride;
                    const int64_t idx = slot - p * stride;
                    if (idx * kSketchStrata + p >= n_out) {
                        if (lane == 0) stratum_scores[slot] = -std::numeric_limits<float>::infinity();
                        continue;
                    }
                    const uint32_t* row_c = code32 + (size_t) slot * (size_t) n_words;
                    const sycl::half* row_s = sc_h + (size_t) slot * (size_t) (n_groups * 2);
                    float acc = 0.0f;
                    for (int wd = lane; wd < n_words; wd += lanes) {
                        const uint32_t c = row_c[wd];
                        const int g = wd >> 2;
                        const sycl::half* md = row_s + (size_t) g * 2;
                        const size_t wb = (size_t) wd * kWordLutStride;
                        const float d0 = (float) lut[wb + 0 + (c & 15u)];
                        const float d1 = (float) lut[wb + 16 + ((c >> 4) & 15u)];
                        const float d2 = (float) lut[wb + 32 + ((c >> 8) & 15u)];
                        const float d3 = (float) lut[wb + 48 + ((c >> 12) & 15u)];
                        const float d4 = (float) lut[wb + 64 + ((c >> 16) & 15u)];
                        const float d5 = (float) lut[wb + 80 + ((c >> 20) & 15u)];
                        const float d6 = (float) lut[wb + 96 + ((c >> 24) & 15u)];
                        const float d7 = (float) lut[wb + 112 + ((c >> 28) & 15u)];
                        const float d = ((d0 + d1) + (d2 + d3)) + ((d4 + d5) + (d6 + d7));
                        acc = sycl::fma((float) md[1], d, acc);
                        if ((wd & 3) == 0) acc = sycl::fma((float) md[0], gsum[g], acc);
                    }
                    const float total = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                    if (lane == 0)
                        stratum_scores[slot] = sycl::isnan(total) ? -std::numeric_limits<float>::infinity() : total;
                }
            });
        });
    } else {
        e = qu.parallel_for(sycl::range<1>((size_t) total_slots), [=](sycl::id<1> sid) {
            const int64_t slot = (int64_t) sid[0];
            const int64_t p = slot / stride;
            const int64_t idx = slot - p * stride;
            if (idx * kSketchStrata + p >= n_out) {
                stratum_scores[slot] = -std::numeric_limits<float>::infinity();
                return;
            }
            const uint32_t* row_c = code32 + (size_t) slot * (size_t) n_words;
            const sycl::half* row_s = sc_h + (size_t) slot * (size_t) (n_groups * 2);
            float acc = 0.0f;
            for (int g = 0; g < n_groups; ++g) {
                const float fm = (float) row_s[(size_t) g * 2 + 0];
                const float fs = (float) row_s[(size_t) g * 2 + 1];
                float dot = 0.0f, sum = 0.0f;
                for (int w = 0; w < 4; ++w) {
                    const uint32_t c = row_c[(size_t) g * 4 + (size_t) w];
                    const float* xw = x + (size_t) (g * 4 + w) * 32;
                    for (int b = 0; b < 32; ++b) {
                        const float xv = xw[b];
                        sum += xv;
                        dot += ((c >> b) & 1u) != 0u ? xv : -xv;
                    }
                }
                acc = sycl::fma(fs, dot, sycl::fma(fm, sum, acc));
            }
            stratum_scores[slot] = sycl::isnan(acc) ? -std::numeric_limits<float>::infinity() : acc;
        });
    }
    done(stream, e, "sketch_gemv_i1");
}

void sketch_project(const float* basis, const float* x, float* q, float* norms, int rank, int n_in, void* stream) {
    if (rank <= 0 || n_in <= 0) throw std::invalid_argument("sketch_project: invalid shape");
    auto& qu = Q(stream);
    const auto dev = qu.get_device();
    const size_t limit = std::min(dev.get_info<sycl::info::device::max_work_group_size>(),
                                  dev.get_info<sycl::info::device::max_work_item_sizes<1>>()[0]);
    int wg = 1;
    while ((size_t) wg * 2 <= limit && wg < 256) wg *= 2;
    const int n_groups = rank + (norms != nullptr ? 1 : 0);
    sycl::event e = qu.parallel_for(sycl::nd_range<1>((size_t) n_groups * (size_t) wg, (size_t) wg),
                                    [=](sycl::nd_item<1> it) {
                                        const int g = (int) it.get_group(0);
                                        const int t = (int) it.get_local_id(0);
                                        float acc = 0.0f;
                                        if (g < rank) {
                                            const float* bk = basis + (size_t) g * (size_t) n_in;
                                            for (int j = t; j < n_in; j += wg) acc = sycl::fma(bk[j], x[j], acc);
                                            const float s = sycl::reduce_over_group(it.get_group(), acc, sycl::plus<float>());
                                            if (t == 0) q[g] = s;
                                        } else {
                                            for (int j = t; j < n_in; j += wg) {
                                                const float v = x[j];
                                                acc = sycl::fma(v, v, acc);
                                            }
                                            const float s = sycl::reduce_over_group(it.get_group(), acc, sycl::plus<float>());
                                            if (t == 0) norms[1] = s;
                                        }
                                    });
    if (norms != nullptr) {
        const int nwg = std::min(wg, 64);
        e = qu.parallel_for(sycl::nd_range<1>((size_t) nwg, (size_t) nwg), [=](sycl::nd_item<1> it) {
            const int t = (int) it.get_local_id(0);
            float q2 = 0.0f;
            for (int k = t; k < rank; k += nwg) {
                const float v = q[k];
                q2 = sycl::fma(v, v, q2);
            }
            const float sum_q2 = sycl::reduce_over_group(it.get_group(), q2, sycl::plus<float>());
            if (t == 0) {
                const float x2 = norms[1];
                norms[0] = sycl::sqrt(sycl::fmax(0.0f, sum_q2));
                norms[1] = sycl::sqrt(sycl::fmax(0.0f, x2 - sum_q2));
            }
        });
    }
    done(stream, e, "sketch_project");
}

void sketch_gemv_i8(const int8_t* codes, const float* scales, const float* q, float* stratum_scores, int rank,
                    int64_t n_out, int64_t stride, void* stream) {
    if (n_out <= 0 || stride <= 0 || rank <= 0) return;
    auto& qu = Q(stream);
    const auto dev = qu.get_device();
    const size_t limit = std::min(dev.get_info<sycl::info::device::max_work_group_size>(),
                                  dev.get_info<sycl::info::device::max_work_item_sizes<1>>()[0]);
    const size_t local = dev.get_info<sycl::info::device::local_mem_size>();
    int wg = 1;
    while ((size_t) wg * 2 <= limit && wg < 256) wg *= 2;
    constexpr int kRows = 32;
    const int64_t total_slots = (int64_t) kSketchStrata * stride;
    const int64_t groups = (total_slots + kRows - 1) / kRows;
    const bool use_slm = (size_t) rank * sizeof(float) <= local && wg >= 32;
    sycl::event e;
    if (use_slm) {
        e = qu.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> ql((size_t) rank, h);
            h.parallel_for(sycl::nd_range<1>((size_t) groups * (size_t) wg, (size_t) wg), [=](sycl::nd_item<1> it) {
                const int lid = (int) it.get_local_id(0);
                for (int j = lid; j < rank; j += wg) ql[j] = q[j];
                sycl::group_barrier(it.get_group());
                const sycl::sub_group sg = it.get_sub_group();
                const int lanes = (int) sg.get_local_range()[0], lane = (int) sg.get_local_id()[0];
                const int n_sg = (int) sg.get_group_range()[0], sgi = (int) sg.get_group_id()[0];
                const int64_t slot0 = (int64_t) it.get_group(0) * kRows;
                const bool vec4 = (rank % 4) == 0 && lanes <= (rank / 4);
                const bool vec2 = !vec4 && (rank % 2) == 0 && lanes <= (rank / 2);
                const int rank4 = rank >> 2, rank2 = rank >> 1;
                for (int rr = sgi; rr < kRows; rr += n_sg) {
                    const int64_t slot = slot0 + rr;
                    if (slot >= total_slots) break;
                    const int64_t p = slot / stride;
                    const int64_t idx = slot - p * stride;
                    const int64_t orig_id = idx * kSketchStrata + p;
                    if (orig_id >= n_out) {
                        if (lane == 0) stratum_scores[slot] = -std::numeric_limits<float>::infinity();
                        continue;
                    }
                    const int8_t* row = codes + (size_t) slot * (size_t) rank;
                    float acc = 0.0f;
                    if (vec4) {
                        const auto* row4 = reinterpret_cast<const sycl::vec<int8_t, 4>*>(row);
                        for (int j4 = lane; j4 < rank4; j4 += lanes) {
                            const sycl::vec<int8_t, 4> av = row4[j4];
                            const int j = j4 << 2;
                            acc = sycl::fma((float) av[0], ql[j], acc);
                            acc = sycl::fma((float) av[1], ql[j + 1], acc);
                            acc = sycl::fma((float) av[2], ql[j + 2], acc);
                            acc = sycl::fma((float) av[3], ql[j + 3], acc);
                        }
                    } else if (vec2) {
                        const auto* row2 = reinterpret_cast<const sycl::vec<int8_t, 2>*>(row);
                        for (int j2 = lane; j2 < rank2; j2 += lanes) {
                            const sycl::vec<int8_t, 2> av = row2[j2];
                            const int j = j2 << 1;
                            acc = sycl::fma((float) av[0], ql[j], acc);
                            acc = sycl::fma((float) av[1], ql[j + 1], acc);
                        }
                    } else {
                        for (int j = lane; j < rank; j += lanes) acc = sycl::fma((float) row[j], ql[j], acc);
                    }
                    const float total = sycl::reduce_over_group(sg, acc, sycl::plus<float>()) * scales[slot];
                    if (lane == 0) stratum_scores[slot] = sycl::isnan(total) ? -std::numeric_limits<float>::infinity() : total;
                }
            });
        });
    } else {
        e = qu.parallel_for(sycl::range<1>((size_t) total_slots), [=](sycl::id<1> sid) {
            const int64_t slot = (int64_t) sid[0];
            const int64_t p = slot / stride;
            const int64_t idx = slot - p * stride;
            if (idx * kSketchStrata + p >= n_out) {
                stratum_scores[slot] = -std::numeric_limits<float>::infinity();
                return;
            }
            const int8_t* row = codes + (size_t) slot * (size_t) rank;
            float acc = 0.0f;
            for (int j = 0; j < rank; ++j) acc = sycl::fma((float) row[j], q[j], acc);
            const float total = acc * scales[slot];
            stratum_scores[slot] = sycl::isnan(total) ? -std::numeric_limits<float>::infinity() : total;
        });
    }
    done(stream, e, "sketch_gemv_i8");
}

void sketch_stratified_topk(const float* stratum_scores, const uint16_t* res_norm_f16, const uint16_t* err_norm_f16,
                            const float* norms, int64_t n_out, int64_t stride, int k_per_stratum, int32_t* out_ids,
                            float* part_bounds, void* stream) {
    if (k_per_stratum < 1 || k_per_stratum > kSketchPerStratumMax || n_out < 1 || stride < 1)
        throw std::invalid_argument("sketch_stratified_topk: invalid shape");
    auto& qu = Q(stream);
    const auto dev = qu.get_device();
    const size_t limit = std::min(dev.get_info<sycl::info::device::max_work_group_size>(),
                                  dev.get_info<sycl::info::device::max_work_item_sizes<1>>()[0]);
    int wg = 1;
    while ((size_t) wg * 2 <= limit && wg < kTopWG) wg *= 2;
    const auto* res_h = reinterpret_cast<const sycl::half*>(res_norm_f16);
    const auto* err_h = reinterpret_cast<const sycl::half*>(err_norm_f16);
    sycl::event e;
    if (wg == kTopWG && stride <= kTopChunk) {
        // Fast register-resident path: 256 threads * 16 items = 4,096 slots/stratum (covers vocab up to 262,144).
        e = qu.parallel_for(sycl::nd_range<1>((size_t) kSketchStrata * kTopWG, kTopWG), [=](sycl::nd_item<1> it) {
            constexpr float kNone = -std::numeric_limits<float>::infinity();
            const int64_t p = (int64_t) it.get_group(0);
            const int t = (int) it.get_local_id(0);
            const int64_t len_p = n_out > p ? ((n_out - 1 - p) / kSketchStrata + 1) : 0;
            const int64_t base = p * stride;
            float val[kTopPer];
            int32_t idx[kTopPer];
#pragma unroll
            for (int i = 0; i < kTopPer; ++i) {
                const int64_t at = (int64_t) i * kTopWG + t;
                const bool ok = at < len_p;
                val[i] = ok ? stratum_scores[base + at] : kNone;
                idx[i] = ok ? (int32_t) at : -1;
            }
            const auto group = it.get_group();
            for (int j = 0; j < k_per_stratum; ++j) {
                float best = kNone;
                int slot = -1;
#pragma unroll
                for (int i = 0; i < kTopPer; ++i) {
                    if (idx[i] < 0) continue;
                    if (slot < 0 || val[i] > best || (val[i] == best && idx[i] < idx[slot])) {
                        best = val[i];
                        slot = i;
                    }
                }
                const float top = sycl::reduce_over_group(group, best, sycl::maximum<float>());
                const int winner = sycl::reduce_over_group(group, (slot >= 0 && best == top) ? idx[slot] : INT32_MAX,
                                                           sycl::minimum<int>());
                if (slot >= 0 && idx[slot] == winner) {
                    out_ids[p * k_per_stratum + j] = (int32_t) ((int64_t) winner * kSketchStrata + p);
                    idx[slot] = -1;
                } else if (winner == INT32_MAX && t == 0) {
                    out_ids[p * k_per_stratum + j] = -1;
                }
            }
            if (part_bounds != nullptr) {
                if (res_h != nullptr && norms != nullptr) {
                    const float qn = norms[0], xpn = norms[1];
                    float u_local = kNone;
#pragma unroll
                    for (int i = 0; i < kTopPer; ++i) {
                        if (idx[i] < 0) continue;
                        const int64_t off = base + (int64_t) idx[i];
                        const float e_term = err_h != nullptr ? ((float) err_h[off] * qn) : 0.0f;
                        const float u = val[i] + e_term + (float) res_h[off] * xpn;
                        u_local = sycl::fmax(u_local, u);
                    }
                    const float u_max = sycl::reduce_over_group(group, u_local, sycl::maximum<float>());
                    if (t == 0)
                        part_bounds[p] = u_max > -1e30f ? (u_max + sycl::fabs(u_max) * 1e-4f + 1e-4f) : kNone;
                } else if (t == 0) {
                    part_bounds[p] = std::numeric_limits<float>::infinity();
                }
            }
        });
    } else {
        // Portable fallback for smaller work-groups or vocabularies exceeding 262,144 tokens.
        e = qu.submit([&](sycl::handler& h) {
            sycl::local_accessor<int32_t, 1> chosen((size_t) kSketchPerStratumMax, h);
            h.parallel_for(sycl::nd_range<1>((size_t) kSketchStrata * (size_t) wg, (size_t) wg),
                           [=](sycl::nd_item<1> it) {
                               constexpr float kNone = -std::numeric_limits<float>::infinity();
                               const int64_t p = (int64_t) it.get_group(0);
                               const int t = (int) it.get_local_id(0);
                               const int64_t len_p = n_out > p ? ((n_out - 1 - p) / kSketchStrata + 1) : 0;
                               const int64_t base = p * stride;
                               const auto group = it.get_group();
                               for (int j = 0; j < k_per_stratum; ++j) {
                                   float best = kNone;
                                   int best_idx = INT32_MAX;
                                   for (int64_t at = t; at < len_p; at += wg) {
                                       bool skip = false;
                                       for (int c = 0; c < j; ++c)
                                           if (chosen[c] == (int32_t) at) { skip = true; break; }
                                       if (skip) continue;
                                       const float v = stratum_scores[base + at];
                                       if (v > best || (v == best && (int) at < best_idx)) {
                                           best = v;
                                           best_idx = (int) at;
                                       }
                                   }
                                   const float top = sycl::reduce_over_group(group, best, sycl::maximum<float>());
                                   const int winner = sycl::reduce_over_group(
                                       group, (best_idx != INT32_MAX && best == top) ? best_idx : INT32_MAX,
                                       sycl::minimum<int>());
                                   if (t == 0) {
                                       chosen[j] = winner == INT32_MAX ? -1 : winner;
                                       out_ids[p * k_per_stratum + j] =
                                           winner == INT32_MAX ? -1 : (int32_t) ((int64_t) winner * kSketchStrata + p);
                                   }
                                   sycl::group_barrier(group);
                               }
                               if (part_bounds != nullptr) {
                                   if (res_h != nullptr && norms != nullptr) {
                                       const float qn = norms[0], xpn = norms[1];
                                       float u_local = kNone;
                                       for (int64_t at = t; at < len_p; at += wg) {
                                           bool skip = false;
                                           for (int c = 0; c < k_per_stratum; ++c)
                                               if (chosen[c] == (int32_t) at) { skip = true; break; }
                                           if (skip) continue;
                                           const int64_t off = base + at;
                                           const float e_term = err_h != nullptr ? ((float) err_h[off] * qn) : 0.0f;
                                           const float u =
                                               stratum_scores[off] + e_term + (float) res_h[off] * xpn;
                                           u_local = sycl::fmax(u_local, u);
                                       }
                                       const float u_max = sycl::reduce_over_group(group, u_local, sycl::maximum<float>());
                                       if (t == 0)
                                           part_bounds[p] = u_max > -1e30f ? (u_max + sycl::fabs(u_max) * 1e-4f + 1e-4f) : kNone;
                                   } else if (t == 0) {
                                       part_bounds[p] = std::numeric_limits<float>::infinity();
                                   }
                               }
                           });
        });
    }
    done(stream, e, "sketch_stratified_topk");
}

void sketch_exact_argmax_prob(const float* cand_logits, const int32_t* cand_ids, const int32_t* vocab_map, int n_cand,
                              const float* part_bounds, int n_strata, int32_t* out_id, float* out_prob,
                              int32_t* out_certified, void* stream) {
    if (n_cand <= 0) throw std::invalid_argument("sketch_exact_argmax_prob: empty candidates");
    auto& qu = Q(stream);
    const auto dev = qu.get_device();
    const size_t limit = std::min(dev.get_info<sycl::info::device::max_work_group_size>(),
                                  dev.get_info<sycl::info::device::max_work_item_sizes<1>>()[0]);
    int wg = 1;
    while ((size_t) wg * 2 <= limit && wg < 256) wg *= 2;
    const auto e = qu.parallel_for(sycl::nd_range<1>((size_t) wg, (size_t) wg), [=](sycl::nd_item<1> it) {
        constexpr float kNone = -std::numeric_limits<float>::infinity();
        const int t = (int) it.get_local_id(0);
        const auto group = it.get_group();
        float best = kNone;
        int best_id = INT32_MAX;
        for (int i = t; i < n_cand; i += wg) {
            const int32_t cid = cand_ids[i];
            if (cid < 0) continue;
            const float v = cand_logits[i];
            if (sycl::isnan(v)) continue;
            if (v > best || (v == best && cid < best_id)) {
                best = v;
                best_id = cid;
            }
        }
        const float global_max = sycl::reduce_over_group(group, best, sycl::maximum<float>());
        const int win_id = sycl::reduce_over_group(
            group, (best_id != INT32_MAX && best == global_max) ? best_id : INT32_MAX, sycl::minimum<int>());
        float sum_e = 0.0f;
        if (win_id != INT32_MAX) {
            for (int i = t; i < n_cand; i += wg) {
                const int32_t cid = cand_ids[i];
                if (cid < 0) continue;
                const float v = cand_logits[i];
                if (!sycl::isnan(v)) sum_e += sycl::exp(v - global_max);
            }
        }
        const float total_e = sycl::reduce_over_group(group, sum_e, sycl::plus<float>());
        float max_bound = std::numeric_limits<float>::infinity();
        if (part_bounds != nullptr && n_strata > 0) {
            float lb = kNone;
            for (int p = t; p < n_strata; p += wg) lb = sycl::fmax(lb, part_bounds[p]);
            max_bound = sycl::reduce_over_group(group, lb, sycl::maximum<float>());
        }
        if (t == 0) {
            if (out_id != nullptr)
                *out_id = win_id == INT32_MAX ? 0 : (vocab_map != nullptr ? vocab_map[win_id] : win_id);
            if (out_prob != nullptr) *out_prob = total_e > 0.0f ? (1.0f / total_e) : 0.0f;
            if (out_certified != nullptr)
                *out_certified = (win_id != INT32_MAX && global_max >= max_bound) ? 1 : 0;
        }
    });
    done(stream, e, "sketch_exact_argmax_prob");
}

void sketch_scatter_stratum_scores(const float* stratum_scores, int64_t n_out, int64_t stride, float* out,
                                   void* stream) {
    if (n_out <= 0 || stride <= 0) return;
    const auto e = Q(stream).parallel_for(sycl::range<1>((size_t) n_out), [=](sycl::id<1> sid) {
        const int64_t orig_id = (int64_t) sid[0];
        const int64_t p = orig_id & (kSketchStrata - 1);
        const int64_t idx = orig_id / kSketchStrata;
        out[orig_id] = stratum_scores[p * stride + idx];
    });
    done(stream, e, "sketch_scatter_stratum_scores");
}

void mtp_write_verify_anchor(const int32_t* tok_buf, const int32_t* row_dev, int32_t* verify_ids, void* stream) {
    const auto e = Q(stream).single_task([=] { verify_ids[0] = tok_buf[*row_dev]; });
    done(stream, e, "mtp_write_verify_anchor");
}

void mtp_write_verify_draft(const int32_t* tok_dev, int32_t* verify_ids, int slot, void* stream) {
    const auto e = Q(stream).single_task([=] { verify_ids[slot] = *tok_dev; });
    done(stream, e, "mtp_write_verify_draft");
}

}  // namespace strata::kernels

// SPDX-FileCopyrightText: 2026 ruc1j
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/kernels/xe/draft_head.cpp - see include/strata/kernels/draft_head.hpp.
#include "strata/kernels/draft_head.hpp"
#include "xe_shuffle.hpp"

#include "strata/core/runtime.hpp"
#include "cuda_intrinsics.hpp"
#include "device_caps.hpp"
#include "device_target.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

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
    constexpr int kWordLutStride = 130;     // 8 quartets * 16 halves + 2 half padding (65 4-byte banks)
    const int n_words = n_in / 32;          // uint32_t bit-words per row (4 words per 128-element group)
    const int n_q = n_in / 4;               // quartets per row
    const int n_groups = n_in / kSketchI1Group;
    const int64_t total_slots = (int64_t) kSketchStrata * stride;
    // Amortize the SLM LUT build across 64..512 rows per work-group while keeping >= ~12 WGs per CU.
    const int cu = std::max(1, (int) dev.get_info<sycl::info::device::max_compute_units>());
    const int64_t target_groups = (int64_t) cu * 12;
    const int64_t rows_per_wg =
        std::clamp<int64_t>(((total_slots + target_groups - 1) / target_groups + 63) & ~63ll, 64, 512);
    const int64_t groups = (total_slots + rows_per_wg - 1) / rows_per_wg;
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
                const int64_t slot0 = (int64_t) it.get_group(0) * rows_per_wg;
                auto eval_word = [&](uint32_t c, int wd) -> float {
                    const size_t wb = (size_t) wd * kWordLutStride;
                    const float d0 = (float) lut[wb + 0 + (c & 15u)];
                    const float d1 = (float) lut[wb + 16 + ((c >> 4) & 15u)];
                    const float d2 = (float) lut[wb + 32 + ((c >> 8) & 15u)];
                    const float d3 = (float) lut[wb + 48 + ((c >> 12) & 15u)];
                    const float d4 = (float) lut[wb + 64 + ((c >> 16) & 15u)];
                    const float d5 = (float) lut[wb + 80 + ((c >> 20) & 15u)];
                    const float d6 = (float) lut[wb + 96 + ((c >> 24) & 15u)];
                    const float d7 = (float) lut[wb + 112 + ((c >> 28) & 15u)];
                    return ((d0 + d1) + (d2 + d3)) + ((d4 + d5) + (d6 + d7));
                };
                if (lanes == 32 && n_groups <= 16) {
                    // Two rows per 32-lane sub-group (16 lanes/row): each lane reads one 128-element group (uint4)
                    // and its (mean, scale) pair once, keeping all 32 lanes active for n_in <= 2048.
                    const int half_sg = lane >> 4;
                    const int glane = lane & 15;
                    const int row_step = n_sg * 2;
                    for (int rr = sgi * 2 + half_sg; rr < (int) rows_per_wg; rr += row_step) {
                        const int64_t slot = slot0 + rr;
                        if (slot >= total_slots) break;
                        const int64_t p = slot / stride;
                        const int64_t idx = slot - p * stride;
                        if (idx * kSketchStrata + p >= n_out) {
                            if (glane == 0) stratum_scores[slot] = -std::numeric_limits<float>::infinity();
                            continue;
                        }
                        const auto* row_c4 = reinterpret_cast<const sycl::uint4*>(code32 + (size_t) slot * (size_t) n_words);
                        const sycl::half* row_s = sc_h + (size_t) slot * (size_t) (n_groups * 2);
                        float acc = 0.0f;
                        if (glane < n_groups) {
                            const sycl::uint4 cw = row_c4[glane];
                            const int wd0 = glane * 4;
                            const float d = (eval_word(cw.x(), wd0 + 0) + eval_word(cw.y(), wd0 + 1)) +
                                            (eval_word(cw.z(), wd0 + 2) + eval_word(cw.w(), wd0 + 3));
                            const float fm = (float) row_s[(size_t) glane * 2 + 0];
                            const float fs = (float) row_s[(size_t) glane * 2 + 1];
                            acc = sycl::fma(fs, d, fm * gsum[glane]);
                        }
                        acc += strata_shfl_xor(sg, acc, 8u);
                        acc += strata_shfl_xor(sg, acc, 4u);
                        acc += strata_shfl_xor(sg, acc, 2u);
                        acc += strata_shfl_xor(sg, acc, 1u);
                        if (glane == 0)
                            stratum_scores[slot] = sycl::isnan(acc) ? -std::numeric_limits<float>::infinity() : acc;
                    }
                } else {
                    for (int rr = sgi; rr < (int) rows_per_wg; rr += n_sg) {
                        const int64_t slot = slot0 + rr;
                        if (slot >= total_slots) break;
                        const int64_t p = slot / stride;
                        const int64_t idx = slot - p * stride;
                        if (idx * kSketchStrata + p >= n_out) {
                            if (lane == 0) stratum_scores[slot] = -std::numeric_limits<float>::infinity();
                            continue;
                        }
                        const auto* row_c4 = reinterpret_cast<const sycl::uint4*>(code32 + (size_t) slot * (size_t) n_words);
                        const sycl::half* row_s = sc_h + (size_t) slot * (size_t) (n_groups * 2);
                        float acc = 0.0f;
                        for (int g = lane; g < n_groups; g += lanes) {
                            const sycl::uint4 cw = row_c4[g];
                            const int wd0 = g * 4;
                            const float d = (eval_word(cw.x(), wd0 + 0) + eval_word(cw.y(), wd0 + 1)) +
                                            (eval_word(cw.z(), wd0 + 2) + eval_word(cw.w(), wd0 + 3));
                            const float fm = (float) row_s[(size_t) g * 2 + 0];
                            const float fs = (float) row_s[(size_t) g * 2 + 1];
                            acc = sycl::fma(fs, d, sycl::fma(fm, gsum[g], acc));
                        }
                        const float total = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                        if (lane == 0)
                            stratum_scores[slot] = sycl::isnan(total) ? -std::numeric_limits<float>::infinity() : total;
                    }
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
    const size_t local = dev.get_info<sycl::info::device::local_mem_size>();
    const auto* res_h = reinterpret_cast<const sycl::half*>(res_norm_f16);
    const auto* err_h = reinterpret_cast<const sycl::half*>(err_norm_f16);
    sycl::event e;
    if (wg == kTopWG && stride <= kTopChunk && local >= 2048) {
        // Fast register-resident 8-bit MSB radix-select: 256 threads * <= 16 items = 4,096 slots/stratum
        // (covers vocab up to 262,144). Replaces the k-iteration 2*k-barrier loop with <= 4 radix passes
        // (typically 2-3 with early exit), selecting the exact top-k set and breaking ties by lowest index.
        e = qu.submit([&](sycl::handler& h) {
            sycl::local_accessor<uint32_t, 1> hist(256, h);
            sycl::local_accessor<uint32_t, 1> meta(4, h);
            h.parallel_for(sycl::nd_range<1>((size_t) kSketchStrata * kTopWG, kTopWG), [=](sycl::nd_item<1> it) {
                constexpr float kNone = -std::numeric_limits<float>::infinity();
                const int64_t p = (int64_t) it.get_group(0);
                const int t = (int) it.get_local_id(0);
                const int64_t len_p = n_out > p ? ((n_out - 1 - p) / kSketchStrata + 1) : 0;
                const int64_t base = p * stride;
                const auto group = it.get_group();

                float val[kTopPer];
                uint32_t key[kTopPer];
                int32_t idx[kTopPer];
                int n_valid = 0;
                uint32_t active_mask = 0u;
#pragma unroll
                for (int i = 0; i < kTopPer; ++i) {
                    const int64_t at = (int64_t) i * kTopWG + t;
                    if (at < len_p) {
                        float v = stratum_scores[base + at];
                        if (sycl::isnan(v)) v = kNone;
                        val[i] = v;
                        const float vc = (v == 0.0f) ? 0.0f : v;
                        const uint32_t b = sycl::bit_cast<uint32_t>(vc);
                        key[i] = (b & 0x80000000u) != 0u ? ~b : (b ^ 0x80000000u);
                        idx[i] = (int32_t) at;
                        active_mask |= (1u << i);
                        n_valid = i + 1;
                    } else {
                        val[i] = kNone;
                        key[i] = 0u;
                        idx[i] = -1;
                    }
                }

                const int want = (int) sycl::min((int64_t) k_per_stratum, len_p);
                uint32_t strict_mask = 0u;
                int rem = want;
                uint32_t eq_total = 0u;

                if (want == 0) {
                    active_mask = 0u;
                } else if (len_p <= k_per_stratum) {
                    strict_mask = active_mask;
                    active_mask = 0u;
                    rem = 0;
                } else {
                    for (int pass = 0; pass < 4; ++pass) {
                        const int shift = 24 - pass * 8;
                        hist[t] = 0u;
                        sycl::group_barrier(group);
                        if (active_mask != 0u) {
                            for (int i = 0; i < n_valid; ++i) {
                                if (((active_mask >> i) & 1u) != 0u) {
                                    const uint32_t bin = (key[i] >> shift) & 0xFFu;
                                    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                                                     sycl::memory_scope::work_group,
                                                     sycl::access::address_space::local_space>(hist[bin])
                                        .fetch_add(1u);
                                }
                            }
                        }
                        sycl::group_barrier(group);
                        const uint32_t c = hist[255 - t];
                        const uint32_t suf = sycl::inclusive_scan_over_group(group, c, sycl::plus<uint32_t>());
                        const uint32_t prev = suf - c;
                        if (prev < (uint32_t) rem && suf >= (uint32_t) rem) {
                            meta[0] = (uint32_t) (255 - t);
                            meta[1] = prev;
                            meta[2] = c;
                        }
                        sycl::group_barrier(group);
                        const uint32_t win_bin = meta[0];
                        const uint32_t win_prev = meta[1];
                        const uint32_t win_cnt = meta[2];
                        rem -= (int) win_prev;
                        eq_total = win_cnt;
                        if (active_mask != 0u) {
                            uint32_t next_active = 0u;
                            for (int i = 0; i < n_valid; ++i) {
                                if (((active_mask >> i) & 1u) != 0u) {
                                    const uint32_t bin = (key[i] >> shift) & 0xFFu;
                                    if (bin > win_bin) {
                                        strict_mask |= (1u << i);
                                    } else if (bin == win_bin) {
                                        next_active |= (1u << i);
                                    }
                                }
                            }
                            active_mask = next_active;
                        }
                        if (win_cnt == (uint32_t) rem) {
                            strict_mask |= active_mask;
                            active_mask = 0u;
                            rem = 0;
                            eq_total = 0u;
                            break;
                        }
                    }
                }

                // Emit all strictly-selected items (and all threshold items when no tie split is needed).
                const uint32_t local_cnt = (uint32_t) sycl::popcount(strict_mask);
                const uint32_t out_off = sycl::exclusive_scan_over_group(group, local_cnt, sycl::plus<uint32_t>());
                if (t == kTopWG - 1) meta[3] = out_off + local_cnt;
                if (strict_mask != 0u) {
                    uint32_t pos = out_off;
                    for (int i = 0; i < n_valid; ++i) {
                        if (((strict_mask >> i) & 1u) != 0u) {
                            out_ids[p * k_per_stratum + (int64_t) pos] =
                                (int32_t) ((int64_t) idx[i] * kSketchStrata + p);
                            idx[i] = -1;
                            ++pos;
                        }
                    }
                }

                // Boundary tie-break (rare: multiple items share exact k-th score): pick lowest idx first.
                if (rem > 0 && eq_total > 0u) {
                    sycl::group_barrier(group);
                    uint32_t out_base = meta[3];
                    const int max_rounds = (int) ((len_p + kTopWG - 1) / kTopWG);
                    for (int i = 0; i < max_rounds && rem > 0; ++i) {
                        const uint32_t eq = (active_mask >> i) & 1u;
                        const uint32_t rank = sycl::exclusive_scan_over_group(group, eq, sycl::plus<uint32_t>());
                        if (t == kTopWG - 1) meta[2] = rank + eq;
                        sycl::group_barrier(group);
                        const uint32_t round_eq = meta[2];
                        if (eq != 0u && rank < (uint32_t) rem) {
                            out_ids[p * k_per_stratum + (int64_t) (out_base + rank)] =
                                (int32_t) ((int64_t) idx[i] * kSketchStrata + p);
                            idx[i] = -1;
                        }
                        const uint32_t take = sycl::min(round_eq, (uint32_t) rem);
                        out_base += take;
                        rem -= (int) take;
                        sycl::group_barrier(group);
                    }
                }

                // Fill empty slots when stratum has fewer than k_per_stratum entries.
                if (want < k_per_stratum && t >= want && t < k_per_stratum) {
                    out_ids[p * k_per_stratum + t] = -1;
                }

                if (part_bounds != nullptr) {
                    if (res_h != nullptr && norms != nullptr) {
                        const float qn = norms[0], xpn = norms[1];
                        float u_local = kNone;
                        for (int i = 0; i < n_valid; ++i) {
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
                              int32_t* out_certified, void* stream,
                              int32_t* mapped_id, float* mapped_prob) {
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
            const int32_t tok = win_id == INT32_MAX ? 0 : (vocab_map != nullptr ? vocab_map[win_id] : win_id);
            const float pr = total_e > 0.0f ? (1.0f / total_e) : 0.0f;
            if (out_id != nullptr) *out_id = tok;
            if (out_prob != nullptr) *out_prob = pr;
            if (out_certified != nullptr)
                *out_certified = (win_id != INT32_MAX && global_max >= max_bound) ? 1 : 0;
            if (mapped_prob != nullptr) *mapped_prob = pr;
            if (mapped_id != nullptr) {
                sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
                // relaxed, ordered by the release fence above (the verify_kernels flag-store pattern):
                // intel/llvm NVPTX refuses a release atomic store for sm_60 and older (Pascal, the
                // cuda12.4 packages target it), which stopped the device link on this store.
                sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::system,
                                 sycl::access::address_space::global_space>(*mapped_id)
                    .store(tok, sycl::memory_order::relaxed);
            }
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

// ---- Had128NoPerm/Had64 + INT4-G16 draft lm_head (portable 3-GPU SYCL)

int int4_had_block(int n_in) noexcept {
    if (n_in > 0 && (n_in % kInt4HadBlock) == 0) return kInt4HadBlock;
    if (n_in > 0 && (n_in % kInt4HadBlockSmall) == 0) return kInt4HadBlockSmall;
    return 0;
}

int64_t int4_col_stride(int64_t n_out) noexcept {
    if (n_out <= 0) return 0;
    return ((n_out + kInt4ColAlign - 1) / kInt4ColAlign) * kInt4ColAlign;
}

void int4_make_signs(int n_in, int8_t* signs) {
    if (int4_had_block(n_in) == 0 || signs == nullptr)
        throw std::invalid_argument("int4_make_signs: n_in must be a positive multiple of 64");
    uint64_t z = 0x48464934473136ull ^ (101ull * 100003ull + static_cast<uint64_t>(n_in));
    for (int i = 0; i < n_in; ++i) {
        z += 0x9e3779b97f4a7c15ull;
        uint64_t t = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        t = (t ^ (t >> 27)) * 0x94d049bb133111ebull;
        t ^= (t >> 31);
        signs[i] = (t & 1u) != 0u ? int8_t{1} : int8_t{-1};
    }
}

void int4_hadamard_row(float* row, int n_in, const int8_t* signs) {
    const int blk = int4_had_block(n_in);
    if (blk == 0 || row == nullptr)
        throw std::invalid_argument("int4_hadamard_row: n_in must be a positive multiple of 64");
    const float inv_s = blk == kInt4HadBlock ? 0.08838834764831845f : 0.125f;
    for (int base = 0; base < n_in; base += blk) {
        if (signs != nullptr) {
            for (int i = 0; i < blk; ++i) row[base + i] *= static_cast<float>(signs[base + i]);
        }
        for (int len = 1; len < blk; len <<= 1) {
            for (int i = 0; i < blk; i += 2 * len) {
                for (int j = 0; j < len; ++j) {
                    const float a = row[base + i + j];
                    const float b = row[base + i + j + len];
                    row[base + i + j] = a + b;
                    row[base + i + j + len] = a - b;
                }
            }
        }
        for (int i = 0; i < blk; ++i) row[base + i] *= inv_s;
    }
}

void int4_pack_rows(const float* rows, int64_t col0, int64_t n_rows, int n_in, int64_t stride_n, const int8_t* signs,
                    uint32_t* q_pack, uint16_t* u_pack, float* d_row) {
    if (n_rows <= 0) return;
    if (int4_had_block(n_in) == 0 || col0 < 0 || col0 + n_rows > stride_n || rows == nullptr || q_pack == nullptr ||
        u_pack == nullptr || d_row == nullptr)
        throw std::invalid_argument("int4_pack_rows: invalid shape or null buffer");

    const int ng = n_in / kInt4Group;
    const int n_qrows = n_in / 8;
    const int n_urows = n_in / 64;
    constexpr float kRatios[6] = {0.76f, 0.82f, 0.88f, 0.94f, 1.00f, 1.06f};
    const int64_t tile = std::min<int64_t>(64, n_rows);

    std::vector<float> w_rot(static_cast<size_t>(n_in));
    std::vector<float> g_amax(static_cast<size_t>(ng));
    std::vector<uint8_t> cand_u(static_cast<size_t>(ng));
    std::vector<uint8_t> best_u(static_cast<size_t>(ng));
    std::vector<uint8_t> q_plus8(static_cast<size_t>(n_in));
    std::vector<uint32_t> lq(static_cast<size_t>(n_qrows) * static_cast<size_t>(tile));
    std::vector<uint16_t> lu(static_cast<size_t>(n_urows) * static_cast<size_t>(tile));

    for (int64_t t0 = 0; t0 < n_rows; t0 += tile) {
        const int64_t cnt = std::min(tile, n_rows - t0);
        for (int64_t lr = 0; lr < cnt; ++lr) {
            const int64_t r = t0 + lr;
            const float* src = rows + static_cast<size_t>(r) * static_cast<size_t>(n_in);
            for (int i = 0; i < n_in; ++i) w_rot[static_cast<size_t>(i)] = std::isfinite(src[i]) ? src[i] : 0.0f;
            int4_hadamard_row(w_rot.data(), n_in, signs);

            float row_amax = 0.0f;
            for (int g = 0; g < ng; ++g) {
                const float* wg = w_rot.data() + static_cast<size_t>(g) * kInt4Group;
                float ga = 0.0f;
                for (int i = 0; i < kInt4Group; ++i) ga = std::max(ga, std::fabs(wg[i]));
                g_amax[static_cast<size_t>(g)] = ga;
                row_amax = std::max(row_amax, ga);
            }
            const float safe_amax = std::max(row_amax, 1e-12f);

            float best_row_err = std::numeric_limits<float>::infinity();
            float best_d = safe_amax / 112.0f;
            std::fill(best_u.begin(), best_u.end(), uint8_t{0});

            for (float ratio : kRatios) {
                const float dc = (safe_amax * ratio) / 112.0f;
                const float inv_75dc = 1.0f / (7.5f * dc);
                float row_err = 0.0f;
                for (int g = 0; g < ng; ++g) {
                    const float ga = g_amax[static_cast<size_t>(g)];
                    if (ga <= 0.0f) {
                        cand_u[static_cast<size_t>(g)] = 0;
                        continue;
                    }
                    const float* wg = w_rot.data() + static_cast<size_t>(g) * kInt4Group;
                    // Quantization MSE is unimodal around u ~ g_amax / (7.5 * dc); checking a 5-point window
                    // matches exhaustive u in [1..16] while cutting load-time CPU work by ~3x.
                    const int u_est = std::clamp(static_cast<int>(std::lround(ga * inv_75dc)), 1, 16);
                    const int u_lo = std::max(1, u_est - 2);
                    const int u_hi = std::min(16, u_est + 2);
                    int best_gu = u_lo;
                    float best_ge = std::numeric_limits<float>::infinity();
                    for (int u = u_lo; u <= u_hi; ++u) {
                        const float sc = dc * static_cast<float>(u);
                        const float inv_sc = 1.0f / sc;
                        float ge = 0.0f;
                        for (int i = 0; i < kInt4Group; ++i) {
                            const float qf = std::clamp(std::nearbyint(wg[i] * inv_sc), -8.0f, 7.0f);
                            const float diff = wg[i] - qf * sc;
                            ge += diff * diff;
                        }
                        if (ge < best_ge) {
                            best_ge = ge;
                            best_gu = u;
                        }
                    }
                    cand_u[static_cast<size_t>(g)] = static_cast<uint8_t>(best_gu - 1);
                    row_err += best_ge;
                }
                if (row_err < best_row_err) {
                    best_row_err = row_err;
                    best_d = dc;
                    best_u = cand_u;
                }
            }

            d_row[col0 + r] = best_d;
            for (int g = 0; g < ng; ++g) {
                const float* wg = w_rot.data() + static_cast<size_t>(g) * kInt4Group;
                const float inv_sc = 1.0f / (best_d * static_cast<float>(best_u[static_cast<size_t>(g)] + 1u));
                uint8_t* qp = q_plus8.data() + static_cast<size_t>(g) * kInt4Group;
                for (int i = 0; i < kInt4Group; ++i) {
                    const int q = std::clamp(static_cast<int>(std::nearbyint(wg[i] * inv_sc)), -8, 7);
                    qp[i] = static_cast<uint8_t>(q + 8);
                }
            }

            for (int r8 = 0; r8 < n_qrows; ++r8) {
                const uint8_t* qp = q_plus8.data() + static_cast<size_t>(r8) * 8;
                const uint32_t w =
                    (static_cast<uint32_t>(qp[0])) | (static_cast<uint32_t>(qp[4]) << 4) |
                    (static_cast<uint32_t>(qp[1]) << 8) | (static_cast<uint32_t>(qp[5]) << 12) |
                    (static_cast<uint32_t>(qp[2]) << 16) | (static_cast<uint32_t>(qp[6]) << 20) |
                    (static_cast<uint32_t>(qp[3]) << 24) | (static_cast<uint32_t>(qp[7]) << 28);
                lq[static_cast<size_t>(r8) * static_cast<size_t>(cnt) + static_cast<size_t>(lr)] = w;
            }
            for (int kb = 0; kb < n_urows; ++kb) {
                const uint8_t* up = best_u.data() + static_cast<size_t>(kb) * 4;
                const uint16_t uword = static_cast<uint16_t>(
                    (static_cast<uint32_t>(up[0])) | (static_cast<uint32_t>(up[1]) << 4) |
                    (static_cast<uint32_t>(up[2]) << 8) | (static_cast<uint32_t>(up[3]) << 12));
                lu[static_cast<size_t>(kb) * static_cast<size_t>(cnt) + static_cast<size_t>(lr)] = uword;
            }
        }
        for (int r8 = 0; r8 < n_qrows; ++r8) {
            std::memcpy(q_pack + static_cast<size_t>(r8) * static_cast<size_t>(stride_n) +
                            static_cast<size_t>(col0 + t0),
                        lq.data() + static_cast<size_t>(r8) * static_cast<size_t>(cnt),
                        static_cast<size_t>(cnt) * sizeof(uint32_t));
        }
        for (int kb = 0; kb < n_urows; ++kb) {
            std::memcpy(u_pack + static_cast<size_t>(kb) * static_cast<size_t>(stride_n) +
                            static_cast<size_t>(col0 + t0),
                        lu.data() + static_cast<size_t>(kb) * static_cast<size_t>(cnt),
                        static_cast<size_t>(cnt) * sizeof(uint16_t));
        }
    }
}

namespace {

// Shared in-register Sylvester FWHT-128 / FWHT-64 across SG lanes (NJ = HAD_BLK / SG floats per lane).
template <int SG, int HAD_BLK>
inline void int4_fwht_in_reg(const sycl::sub_group& sg, float v[HAD_BLK / SG], int lane) {
    constexpr int NJ = HAD_BLK / SG;
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
        const float o = strata_shfl_xor(sg, v[j], 1u);
        v[j] = (lane & 1) != 0 ? (o - v[j]) : (v[j] + o);
    }
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
        const float o = strata_shfl_xor(sg, v[j], 2u);
        v[j] = (lane & 2) != 0 ? (o - v[j]) : (v[j] + o);
    }
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
        const float o = strata_shfl_xor(sg, v[j], 4u);
        v[j] = (lane & 4) != 0 ? (o - v[j]) : (v[j] + o);
    }
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
        const float o = strata_shfl_xor(sg, v[j], 8u);
        v[j] = (lane & 8) != 0 ? (o - v[j]) : (v[j] + o);
    }
    if constexpr (SG == 32) {
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
            const float o = strata_shfl_xor(sg, v[j], 16u);
            v[j] = (lane & 16) != 0 ? (o - v[j]) : (v[j] + o);
        }
    }
    constexpr float inv_s = HAD_BLK == kInt4HadBlock ? 0.08838834764831845f : 0.125f;
    if constexpr (NJ == 2) {
        const float a = v[0], b = v[1];
        v[0] = (a + b) * inv_s;
        v[1] = (a - b) * inv_s;
    } else if constexpr (NJ == 4) {
#pragma unroll
        for (int j = 0; j < 4; j += 2) {
            const float a = v[j], b = v[j + 1];
            v[j] = a + b;
            v[j + 1] = a - b;
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float a = v[j], b = v[j + 2];
            v[j] = (a + b) * inv_s;
            v[j + 2] = (a - b) * inv_s;
        }
    } else if constexpr (NJ == 8) {
#pragma unroll
        for (int j = 0; j < 8; j += 2) {
            const float a = v[j], b = v[j + 1];
            v[j] = a + b;
            v[j + 1] = a - b;
        }
#pragma unroll
        for (int j = 0; j < 8; j += 4) {
            const float a0 = v[j], a1 = v[j + 1], b0 = v[j + 2], b1 = v[j + 3];
            v[j] = a0 + b0;
            v[j + 2] = a0 - b0;
            v[j + 1] = a1 + b1;
            v[j + 3] = a1 - b1;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float a = v[j], b = v[j + 4];
            v[j] = (a + b) * inv_s;
            v[j + 4] = (a - b) * inv_s;
        }
    }
}

// Single-row (M=1) fused in-register FWHT-128/64 + INT4-G16 unpack + exact FP32 dot product.
// Work-group of 128 work-items owns 128 contiguous output columns (one column per thread -> 100% coalesced 512 B
// q_pack / 256 B u_pack reads on Intel Xe, NVIDIA CUDA, and AMD RDNA).  Sub-group 0 rotates the single input block in
// registers and stages it in 544 B of SLM along with per-16-group -8*sum(x_rot) terms, saturating DRAM bandwidth
// (300+ GB/s on RX 9060 XT) with 0 spill in default 128-GRF mode.
template <int SG, int HAD_BLK>
struct DraftHeadInt4FusedM1Kernel {
    static constexpr int WG = 128;
    static constexpr int NJ = HAD_BLK / SG;
    static constexpr int NG = HAD_BLK / kInt4Group;
    static constexpr int NKB = HAD_BLK / 64;

    const uint32_t* q_pack;
    const uint16_t* u_pack;
    const float* d_row;
    const int8_t* signs;
    const float* x;
    float* out;
    int n_in;
    int64_t n_out;
    int64_t stride_n;
    sycl::local_accessor<float, 1> slm_x;
    sycl::local_accessor<float, 1> slm_xsum;

    [[sycl::reqd_work_group_size(WG), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(SG))]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (SG == 16 && STRATA_DEVICE_NOT_INTEL) {
            (void) it;
            return;
        } else {
            const int lid = static_cast<int>(it.get_local_id(0));
            const int64_t col = static_cast<int64_t>(it.get_group(0)) * WG + lid;
            const bool valid = col < n_out;
            const sycl::sub_group sg = it.get_sub_group();
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int sgi = static_cast<int>(sg.get_group_linear_id());
            const auto grp = it.get_group();

            float acc = 0.0f;
            const int n_blk = n_in / HAD_BLK;
            const size_t stride = static_cast<size_t>(stride_n);
            const uint32_t* qp = valid ? (q_pack + static_cast<size_t>(col)) : q_pack;
            const uint16_t* up = valid ? (u_pack + static_cast<size_t>(col)) : u_pack;

            for (int blk = 0; blk < n_blk; ++blk) {
                const int base = blk * HAD_BLK;
                if (sgi == 0) {
                    float v[NJ];
                    const float* xm = x + static_cast<size_t>(base);
#pragma unroll
                    for (int j = 0; j < NJ; ++j) {
                        const int off = j * SG + lane;
                        v[j] = xm[off] * static_cast<float>(signs[base + off]);
                    }
                    int4_fwht_in_reg<SG, HAD_BLK>(sg, v, lane);
#pragma unroll
                    for (int j = 0; j < NJ; ++j) {
                        slm_x[static_cast<size_t>(j) * SG + static_cast<size_t>(lane)] = v[j];
                        if constexpr (SG == 16) {
                            const float gs = sycl::reduce_over_group(sg, v[j], sycl::plus<float>());
                            if (lane == 0) slm_xsum[static_cast<size_t>(j)] = -8.0f * gs;
                        } else {
                            float gs = v[j];
                            gs += strata_shfl_xor(sg, gs, 1u);
                            gs += strata_shfl_xor(sg, gs, 2u);
                            gs += strata_shfl_xor(sg, gs, 4u);
                            gs += strata_shfl_xor(sg, gs, 8u);
                            if ((lane & 15) == 0)
                                slm_xsum[static_cast<size_t>(j) * 2 + static_cast<size_t>(lane >> 4)] = -8.0f * gs;
                        }
                    }
                }
                sycl::group_barrier(grp);

#pragma unroll
                for (int h = 0; h < NKB; ++h) {
                    const uint32_t u4 = valid ? static_cast<uint32_t>(*up) : 0u;
                    up += stride;
#pragma unroll
                    for (int g4 = 0; g4 < 4; ++g4) {
                        const int g = h * 4 + g4;
                        const float ug = static_cast<float>(((u4 >> (4 * g4)) & 0xFu) + 1u);
                        const uint32_t wa = valid ? *qp : 0u;
                        qp += stride;
                        const uint32_t wb = valid ? *qp : 0u;
                        qp += stride;
                        const float xl = slm_x[static_cast<size_t>(g) * 16 + static_cast<size_t>(lane & 15)];
                        float s = slm_xsum[static_cast<size_t>(g)];
                        s = sycl::fma(sycl::group_broadcast(sg, xl, 0u), static_cast<float>(wa & 0xFu), s);
                        s = sycl::fma(sycl::group_broadcast(sg, xl, 1u), static_cast<float>((wa >> 8) & 0xFu), s);
                        s = sycl::fma(sycl::group_broadcast(sg, xl, 2u), static_cast<float>((wa >> 16) & 0xFu), s);
                        s = sycl::fma(sycl::group_broadcast(sg, xl, 3u), static_cast<float>((wa >> 24) & 0xFu), s);
                        s = sycl::fma(sycl::group_broadcast(sg, xl, 4u), static_cast<float>((wa >> 4) & 0xFu), s);
                        s = sycl::fma(sycl::group_broadcast(sg, xl, 5u), static_cast<float>((wa >> 12) & 0xFu), s);
                        s = sycl::fma(sycl::group_broadcast(sg, xl, 6u), static_cast<float>((wa >> 20) & 0xFu), s);
                        s = sycl::fma(sycl::group_broadcast(sg, xl, 7u), static_cast<float>((wa >> 28) & 0xFu), s);
                        s = sycl::fma(sycl::group_broadcast(sg, xl, 8u), static_cast<float>(wb & 0xFu), s);
                        s = sycl::fma(sycl::group_broadcast(sg, xl, 9u), static_cast<float>((wb >> 8) & 0xFu), s);
                        s = sycl::fma(sycl::group_broadcast(sg, xl, 10u), static_cast<float>((wb >> 16) & 0xFu), s);
                        s = sycl::fma(sycl::group_broadcast(sg, xl, 11u), static_cast<float>((wb >> 24) & 0xFu), s);
                        s = sycl::fma(sycl::group_broadcast(sg, xl, 12u), static_cast<float>((wb >> 4) & 0xFu), s);
                        s = sycl::fma(sycl::group_broadcast(sg, xl, 13u), static_cast<float>((wb >> 12) & 0xFu), s);
                        s = sycl::fma(sycl::group_broadcast(sg, xl, 14u), static_cast<float>((wb >> 20) & 0xFu), s);
                        s = sycl::fma(sycl::group_broadcast(sg, xl, 15u), static_cast<float>((wb >> 28) & 0xFu), s);
                        acc = sycl::fma(s, ug, acc);
                    }
                }
                sycl::group_barrier(grp);
            }

            if (valid) out[static_cast<size_t>(col)] = acc * d_row[col];
        }
    }
};

// Batched (M = 2..16, covering DFlash2 T=8 and T=16 draft blocks) fused in-register FWHT-128/64 + per-16-group INT8
// activation quantization + portable 3-GPU DP4a INT4-G16 GEMM.
// Hadamard rotation removes activation outliers before per-16-group INT8 quantization (cos > 0.9999 vs FP32 dot),
// while the interleaved nibble layout of q_pack unpacks to four signed int8x4 words in 4 masks + 2 shifts and
// multiplies all M rows with 4 xe::dp4a ops per 16 weights (uniform SLM broadcast, <= 3 KiB SLM, 0 spill in 128-GRF).
template <int SG, int HAD_BLK, int M_TILE>
struct DraftHeadInt4Dp4aKernel {
    static constexpr int WG = 128;
    static constexpr int NSG = WG / SG;
    static constexpr int NJ = HAD_BLK / SG;
    static constexpr int NG = HAD_BLK / kInt4Group;
    static constexpr int NKB = HAD_BLK / 64;
    static constexpr int XQ_WORDS = HAD_BLK / 4;

    const uint32_t* q_pack;
    const uint16_t* u_pack;
    const float* d_row;
    const int8_t* signs;
    const float* x;
    float* out;
    int n_in;
    int64_t n_out;
    int64_t stride_n;
    int n_batch;
    sycl::local_accessor<int, 1> slm_xq;       // [M_TILE * (HAD_BLK / 4)] packed int8x4
    sycl::local_accessor<int, 1> slm_xsum_i;   // [M_TILE * NG] -8 * sum(xq[0..15])
    sycl::local_accessor<float, 1> slm_sx;     // [M_TILE * NG] per-16-group activation scale

    [[sycl::reqd_work_group_size(WG), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(SG))]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (SG == 16 && STRATA_DEVICE_NOT_INTEL) {
            (void) it;
            return;
        } else {
            const int lid = static_cast<int>(it.get_local_id(0));
            const int64_t col = static_cast<int64_t>(it.get_group(0)) * WG + lid;
            const bool valid = col < n_out;
            const sycl::sub_group sg = it.get_sub_group();
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int sgi = static_cast<int>(sg.get_group_linear_id());
            const auto grp = it.get_group();

            float acc[M_TILE];
#pragma unroll
            for (int m = 0; m < M_TILE; ++m) acc[m] = 0.0f;

            const int n_blk = n_in / HAD_BLK;
            const size_t stride = static_cast<size_t>(stride_n);
            const uint32_t* qp = valid ? (q_pack + static_cast<size_t>(col)) : q_pack;
            const uint16_t* up = valid ? (u_pack + static_cast<size_t>(col)) : u_pack;

            for (int blk = 0; blk < n_blk; ++blk) {
                const int base = blk * HAD_BLK;
                for (int m = sgi; m < n_batch; m += NSG) {
                    float v[NJ];
                    const float* xm = x + static_cast<size_t>(m) * static_cast<size_t>(n_in) + static_cast<size_t>(base);
#pragma unroll
                    for (int j = 0; j < NJ; ++j) {
                        const int off = j * SG + lane;
                        v[j] = xm[off] * static_cast<float>(signs[base + off]);
                    }
                    int4_fwht_in_reg<SG, HAD_BLK>(sg, v, lane);
                    const size_t x4base = static_cast<size_t>(m) * XQ_WORDS;
                    const size_t sbase = static_cast<size_t>(m) * NG;
#pragma unroll
                    for (int j = 0; j < NJ; ++j) {
                        float amax = sycl::fabs(v[j]);
                        if constexpr (SG == 16) {
                            amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
                        } else {
                            amax = sycl::fmax(amax, strata_shfl_xor(sg, amax, 1u));
                            amax = sycl::fmax(amax, strata_shfl_xor(sg, amax, 2u));
                            amax = sycl::fmax(amax, strata_shfl_xor(sg, amax, 4u));
                            amax = sycl::fmax(amax, strata_shfl_xor(sg, amax, 8u));
                        }
                        const float sx = amax * (1.0f / 127.0f);
                        const float inv_sx = amax > 0.0f ? (127.0f / amax) : 0.0f;
                        const int qi = static_cast<int>(sycl::clamp(sycl::rint(v[j] * inv_sx), -127.0f, 127.0f));
                        int qsum = qi;
                        if constexpr (SG == 16) {
                            qsum = sycl::reduce_over_group(sg, qi, sycl::plus<int>());
                        } else {
                            qsum += strata_shfl_xor(sg, qsum, 1u);
                            qsum += strata_shfl_xor(sg, qsum, 2u);
                            qsum += strata_shfl_xor(sg, qsum, 4u);
                            qsum += strata_shfl_xor(sg, qsum, 8u);
                        }
                        const uint32_t b0 = static_cast<uint32_t>(qi) & 0xFFu;
                        const uint32_t b1 = strata_shfl_xor(sg, b0, 1u);
                        const uint32_t b2 = strata_shfl_xor(sg, b0, 2u);
                        const uint32_t b3 = strata_shfl_xor(sg, b1, 2u);
                        const int g = SG == 16 ? j : (j * 2 + (lane >> 4));
                        if ((lane & 3) == 0) {
                            const uint32_t pack4 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                            slm_xq[x4base + static_cast<size_t>(g) * 4 + static_cast<size_t>((lane & 15) >> 2)] =
                                static_cast<int>(pack4);
                        }
                        if ((lane & 15) == 0) {
                            slm_sx[sbase + static_cast<size_t>(g)] = sx;
                            slm_xsum_i[sbase + static_cast<size_t>(g)] = -8 * qsum;
                        }
                    }
                }
                sycl::group_barrier(grp);

                for (int h = 0; h < NKB; ++h) {
                    const uint32_t u4 = valid ? static_cast<uint32_t>(*up) : 0u;
                    up += stride;
                    for (int g4 = 0; g4 < 4; ++g4) {
                        const int g = h * 4 + g4;
                        const float ug = static_cast<float>(((u4 >> (4 * g4)) & 0xFu) + 1u);
                        const uint32_t wa = valid ? *qp : 0u;
                        qp += stride;
                        const uint32_t wb = valid ? *qp : 0u;
                        qp += stride;
                        const int qa0 = static_cast<int>(wa & 0x0F0F0F0Fu);
                        const int qa1 = static_cast<int>((wa >> 4) & 0x0F0F0F0Fu);
                        const int qb0 = static_cast<int>(wb & 0x0F0F0F0Fu);
                        const int qb1 = static_cast<int>((wb >> 4) & 0x0F0F0F0Fu);
#pragma unroll
                        for (int m = 0; m < M_TILE; ++m) {
                            if (m < n_batch) {
                                const size_t x4 = static_cast<size_t>(m) * XQ_WORDS + static_cast<size_t>(g) * 4;
                                const size_t si = static_cast<size_t>(m) * NG + static_cast<size_t>(g);
                                int dot = slm_xsum_i[si];
                                dot = xe::dp4a(qa0, slm_xq[x4 + 0], dot);
                                dot = xe::dp4a(qa1, slm_xq[x4 + 1], dot);
                                dot = xe::dp4a(qb0, slm_xq[x4 + 2], dot);
                                dot = xe::dp4a(qb1, slm_xq[x4 + 3], dot);
                                acc[m] = sycl::fma(static_cast<float>(dot) * slm_sx[si], ug, acc[m]);
                            }
                        }
                    }
                }
                sycl::group_barrier(grp);
            }

            if (valid) {
                const float d = d_row[col];
#pragma unroll
                for (int m = 0; m < M_TILE; ++m) {
                    if (m < n_batch)
                        out[static_cast<size_t>(m) * static_cast<size_t>(n_out) + static_cast<size_t>(col)] =
                            acc[m] * d;
                }
            }
        }
    }
};

// Portable fallback without required sub-group size (handles SG=64-only devices, small WG limits, or tiny SLM).
template <int HAD_BLK>
struct DraftHeadInt4FallbackKernel {
    const uint32_t* q_pack;
    const uint16_t* u_pack;
    const float* d_row;
    const int8_t* signs;
    const float* x;
    float* out;
    int n_in;
    int64_t n_out;
    int64_t stride_n;
    int n_batch;
    int wg;
    sycl::local_accessor<float, 1> slm_blk;  // [HAD_BLK]

    void operator()(sycl::nd_item<1> it) const {
        const int lid = static_cast<int>(it.get_local_id(0));
        const int64_t col = static_cast<int64_t>(it.get_group(0)) * wg + lid;
        const bool valid = col < n_out;
        const auto grp = it.get_group();
        const int n_blk = n_in / HAD_BLK;
        const size_t stride = static_cast<size_t>(stride_n);
        constexpr float inv_s = HAD_BLK == kInt4HadBlock ? 0.08838834764831845f : 0.125f;
        constexpr int nkb = HAD_BLK / 64;

        for (int m = 0; m < n_batch; ++m) {
            float acc = 0.0f;
            const uint32_t* qp = valid ? (q_pack + static_cast<size_t>(col)) : q_pack;
            const uint16_t* up = valid ? (u_pack + static_cast<size_t>(col)) : u_pack;
            const float* xm = x + static_cast<size_t>(m) * static_cast<size_t>(n_in);

            for (int blk = 0; blk < n_blk; ++blk) {
                const int base = blk * HAD_BLK;
                for (int i = lid; i < HAD_BLK; i += wg)
                    slm_blk[i] = xm[base + i] * static_cast<float>(signs[base + i]);
                for (int len = 1; len < HAD_BLK; len <<= 1) {
                    sycl::group_barrier(grp);
                    for (int p = lid; p < HAD_BLK / 2; p += wg) {
                        const int i = (p / len) * 2 * len + (p % len);
                        const float a = slm_blk[i], b = slm_blk[i + len];
                        slm_blk[i] = a + b;
                        slm_blk[i + len] = a - b;
                    }
                }
                sycl::group_barrier(grp);
                for (int i = lid; i < HAD_BLK; i += wg) slm_blk[i] *= inv_s;
                sycl::group_barrier(grp);

                for (int h = 0; h < nkb; ++h) {
                    const uint32_t u4 = valid ? static_cast<uint32_t>(*up) : 0u;
                    up += stride;
                    for (int g4 = 0; g4 < 4; ++g4) {
                        const int g = h * 4 + g4;
                        const float ug = static_cast<float>(((u4 >> (4 * g4)) & 0xFu) + 1u);
                        const uint32_t wa = valid ? *qp : 0u;
                        qp += stride;
                        const uint32_t wb = valid ? *qp : 0u;
                        qp += stride;
                        if (valid) {
                            const int off = g * 16;
                            float xsum = 0.0f;
                            for (int i = 0; i < 16; ++i) xsum += slm_blk[off + i];
                            float s = -8.0f * xsum;
                            s = sycl::fma(slm_blk[off + 0], static_cast<float>(wa & 0xFu), s);
                            s = sycl::fma(slm_blk[off + 1], static_cast<float>((wa >> 8) & 0xFu), s);
                            s = sycl::fma(slm_blk[off + 2], static_cast<float>((wa >> 16) & 0xFu), s);
                            s = sycl::fma(slm_blk[off + 3], static_cast<float>((wa >> 24) & 0xFu), s);
                            s = sycl::fma(slm_blk[off + 4], static_cast<float>((wa >> 4) & 0xFu), s);
                            s = sycl::fma(slm_blk[off + 5], static_cast<float>((wa >> 12) & 0xFu), s);
                            s = sycl::fma(slm_blk[off + 6], static_cast<float>((wa >> 20) & 0xFu), s);
                            s = sycl::fma(slm_blk[off + 7], static_cast<float>((wa >> 28) & 0xFu), s);
                            s = sycl::fma(slm_blk[off + 8], static_cast<float>(wb & 0xFu), s);
                            s = sycl::fma(slm_blk[off + 9], static_cast<float>((wb >> 8) & 0xFu), s);
                            s = sycl::fma(slm_blk[off + 10], static_cast<float>((wb >> 16) & 0xFu), s);
                            s = sycl::fma(slm_blk[off + 11], static_cast<float>((wb >> 24) & 0xFu), s);
                            s = sycl::fma(slm_blk[off + 12], static_cast<float>((wb >> 4) & 0xFu), s);
                            s = sycl::fma(slm_blk[off + 13], static_cast<float>((wb >> 12) & 0xFu), s);
                            s = sycl::fma(slm_blk[off + 14], static_cast<float>((wb >> 20) & 0xFu), s);
                            s = sycl::fma(slm_blk[off + 15], static_cast<float>((wb >> 28) & 0xFu), s);
                            acc = sycl::fma(s, ug, acc);
                        }
                    }
                }
                sycl::group_barrier(grp);
            }
            if (valid)
                out[static_cast<size_t>(m) * static_cast<size_t>(n_out) + static_cast<size_t>(col)] = acc * d_row[col];
        }
    }
};

template <int SG, int HAD_BLK>
sycl::event launch_int4_m1(sycl::queue& q, const uint32_t* q_pack, const uint16_t* u_pack, const float* d_row,
                           const int8_t* signs, const float* x, float* out, int n_in, int64_t n_out,
                           int64_t stride_n) {
    using K = DraftHeadInt4FusedM1Kernel<SG, HAD_BLK>;
    const int64_t groups = (n_out + K::WG - 1) / K::WG;
    return q.submit([&](sycl::handler& h) {
        K kern{q_pack, u_pack, d_row, signs, x, out, n_in, n_out, stride_n,
               sycl::local_accessor<float, 1>(static_cast<size_t>(HAD_BLK), h),
               sycl::local_accessor<float, 1>(static_cast<size_t>(K::NG), h)};
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(groups) * K::WG, K::WG), kern);
    });
}

template <int SG, int HAD_BLK, int M_TILE>
sycl::event launch_int4_dp4a(sycl::queue& q, const uint32_t* q_pack, const uint16_t* u_pack, const float* d_row,
                             const int8_t* signs, const float* x, float* out, int n_in, int64_t n_out,
                             int64_t stride_n, int n_batch) {
    using K = DraftHeadInt4Dp4aKernel<SG, HAD_BLK, M_TILE>;
    const int64_t groups = (n_out + K::WG - 1) / K::WG;
    return q.submit([&](sycl::handler& h) {
        K kern{q_pack, u_pack, d_row, signs, x, out, n_in, n_out, stride_n, n_batch,
               sycl::local_accessor<int, 1>(static_cast<size_t>(M_TILE * K::XQ_WORDS), h),
               sycl::local_accessor<int, 1>(static_cast<size_t>(M_TILE * K::NG), h),
               sycl::local_accessor<float, 1>(static_cast<size_t>(M_TILE * K::NG), h)};
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(groups) * K::WG, K::WG), kern);
    });
}

struct Int4ActScratch {
    sycl::queue q_;
    uint8_t* buf = nullptr;
    size_t cap = 0;

    explicit Int4ActScratch(sycl::queue& q) : q_(q) {}
    ~Int4ActScratch() {
        if (buf != nullptr) sycl::free(buf, q_);
    }
    Int4ActScratch(const Int4ActScratch&) = delete;
    Int4ActScratch& operator=(const Int4ActScratch&) = delete;

    bool ensure(size_t need_bytes) {
        if (cap >= need_bytes) return true;
        if (q_.ext_oneapi_get_state() == sycl::ext::oneapi::experimental::queue_state::recording) return false;
        const size_t alloc_b = std::max<size_t>(need_bytes, size_t{128} << 10);
        uint8_t* p = static_cast<uint8_t*>(sycl::malloc_device(alloc_b, q_));
        if (p == nullptr) return false;
        if (buf != nullptr) sycl::free(buf, q_);
        buf = p;
        cap = alloc_b;
        return true;
    }
};

// Stage 1: runs FWHT-128/64 + per-16-group INT8 quantization once across the batch (instead of redundantly in every
// output-column WG) and writes g-major packed activations so Stage 2 reads contiguous 16B int4 vectors per group with
// zero SLM and zero barriers.
template <int SG, int HAD_BLK>
struct DraftHeadInt4PrepKernel {
    static constexpr int WG = 128;
    static constexpr int NSG = WG / SG;
    static constexpr int NJ = HAD_BLK / SG;
    static constexpr int NG = HAD_BLK / kInt4Group;

    const float* x;
    const int8_t* signs;
    int* xq_out;       // [n_groups, n_batch, 4] packed int8x4
    int* xsum_out;     // [n_groups, n_batch] -8 * sum(xq)
    float* sx_out;     // [n_groups, n_batch] amax / 127
    int n_in;
    int n_batch;

    [[sycl::reqd_work_group_size(WG), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(SG))]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (SG == 16 && STRATA_DEVICE_NOT_INTEL) {
            (void) it;
            return;
        } else {
            const sycl::sub_group sg = it.get_sub_group();
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int sgi = static_cast<int>(sg.get_group_linear_id());
            const int n_blk = n_in / HAD_BLK;
            const int sg_id = static_cast<int>(it.get_group(0)) * NSG + sgi;
            if (sg_id >= n_batch * n_blk) return;

            const int m = sg_id / n_blk;
            const int blk = sg_id - m * n_blk;
            const int base = blk * HAD_BLK;
            const int g0 = blk * NG;

            float v[NJ];
            const float* xm = x + static_cast<size_t>(m) * static_cast<size_t>(n_in) + static_cast<size_t>(base);
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                const int off = j * SG + lane;
                v[j] = xm[off] * static_cast<float>(signs[base + off]);
            }
            int4_fwht_in_reg<SG, HAD_BLK>(sg, v, lane);

#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                float amax = sycl::fabs(v[j]);
                if constexpr (SG == 16) {
                    amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
                } else {
                    amax = sycl::fmax(amax, strata_shfl_xor(sg, amax, 1u));
                    amax = sycl::fmax(amax, strata_shfl_xor(sg, amax, 2u));
                    amax = sycl::fmax(amax, strata_shfl_xor(sg, amax, 4u));
                    amax = sycl::fmax(amax, strata_shfl_xor(sg, amax, 8u));
                }
                const float sx = amax * (1.0f / 127.0f);
                const float inv_sx = amax > 0.0f ? (127.0f / amax) : 0.0f;
                const int qi = static_cast<int>(sycl::clamp(sycl::rint(v[j] * inv_sx), -127.0f, 127.0f));
                int qsum = qi;
                if constexpr (SG == 16) {
                    qsum = sycl::reduce_over_group(sg, qi, sycl::plus<int>());
                } else {
                    qsum += strata_shfl_xor(sg, qsum, 1u);
                    qsum += strata_shfl_xor(sg, qsum, 2u);
                    qsum += strata_shfl_xor(sg, qsum, 4u);
                    qsum += strata_shfl_xor(sg, qsum, 8u);
                }
                const uint32_t b0 = static_cast<uint32_t>(qi) & 0xFFu;
                const uint32_t b1 = strata_shfl_xor(sg, b0, 1u);
                const uint32_t b2 = strata_shfl_xor(sg, b0, 2u);
                const uint32_t b3 = strata_shfl_xor(sg, b1, 2u);
                const int g = g0 + (SG == 16 ? j : (j * 2 + (lane >> 4)));
                const size_t slot = static_cast<size_t>(g) * static_cast<size_t>(n_batch) + static_cast<size_t>(m);
                if ((lane & 3) == 0) {
                    const uint32_t pack4 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                    xq_out[slot * 4 + static_cast<size_t>((lane & 15) >> 2)] = static_cast<int>(pack4);
                }
                if ((lane & 15) == 0) {
                    sx_out[slot] = sx;
                    xsum_out[slot] = -8 * qsum;
                }
            }
        }
    }
};

// Stage 2: barrier-free, zero-SLM 2-column-per-thread INT4-G16 DP4a GEMM consuming prepped g-major activations.
// Each thread processes two coalesced columns (col0, col0 + WG) to halve activation load instructions and increase MLP.
template <int SG, int M_EXACT>
struct DraftHeadInt4PreppedKernel {
    static constexpr int WG = 128;

    const uint32_t* q_pack;
    const uint16_t* u_pack;
    const float* d_row;
    const int* xq_in;
    const int* xsum_in;
    const float* sx_in;
    float* out;
    int n_in;
    int64_t n_out;
    int64_t stride_n;

    [[sycl::reqd_work_group_size(WG), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(SG))]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (SG == 16 && STRATA_DEVICE_NOT_INTEL) {
            (void) it;
            return;
        } else {
            const int lid = static_cast<int>(it.get_local_id(0));
            const int64_t col0 = static_cast<int64_t>(it.get_group(0)) * static_cast<int64_t>(2 * WG) + lid;
            const int64_t col1 = col0 + WG;
            const bool v0 = col0 < n_out;
            const bool v1 = col1 < n_out;
            if (!v0 && !v1) return;

            float acc0[M_EXACT];
            float acc1[M_EXACT];
#pragma unroll
            for (int m = 0; m < M_EXACT; ++m) {
                acc0[m] = 0.0f;
                acc1[m] = 0.0f;
            }

            const size_t stride = static_cast<size_t>(stride_n);
            const uint32_t* qp0 = v0 ? (q_pack + static_cast<size_t>(col0)) : q_pack;
            const uint32_t* qp1 = v1 ? (q_pack + static_cast<size_t>(col1)) : q_pack;
            const uint16_t* up0 = v0 ? (u_pack + static_cast<size_t>(col0)) : u_pack;
            const uint16_t* up1 = v1 ? (u_pack + static_cast<size_t>(col1)) : u_pack;
            const auto* xq4 = reinterpret_cast<const sycl::int4*>(xq_in);
            const int n_h = n_in / 64;

            for (int h = 0; h < n_h; ++h) {
                const uint32_t u4_0 = v0 ? static_cast<uint32_t>(*up0) : 0u;
                const uint32_t u4_1 = v1 ? static_cast<uint32_t>(*up1) : 0u;
                up0 += stride;
                up1 += stride;

                uint32_t wa0_b[4], wb0_b[4], wa1_b[4], wb1_b[4];
#pragma unroll
                for (int g4 = 0; g4 < 4; ++g4) {
                    wa0_b[g4] = v0 ? *qp0 : 0u;
                    qp0 += stride;
                    wb0_b[g4] = v0 ? *qp0 : 0u;
                    qp0 += stride;
                    wa1_b[g4] = v1 ? *qp1 : 0u;
                    qp1 += stride;
                    wb1_b[g4] = v1 ? *qp1 : 0u;
                    qp1 += stride;
                }

#pragma unroll
                for (int g4 = 0; g4 < 4; ++g4) {
                    const int g = h * 4 + g4;
                    const float ug0 = static_cast<float>(((u4_0 >> (4 * g4)) & 0xFu) + 1u);
                    const float ug1 = static_cast<float>(((u4_1 >> (4 * g4)) & 0xFu) + 1u);
                    const uint32_t wa0 = wa0_b[g4], wb0 = wb0_b[g4];
                    const uint32_t wa1 = wa1_b[g4], wb1 = wb1_b[g4];
                    const int qa0_0 = static_cast<int>(wa0 & 0x0F0F0F0Fu);
                    const int qa1_0 = static_cast<int>((wa0 >> 4) & 0x0F0F0F0Fu);
                    const int qb0_0 = static_cast<int>(wb0 & 0x0F0F0F0Fu);
                    const int qb1_0 = static_cast<int>((wb0 >> 4) & 0x0F0F0F0Fu);
                    const int qa0_1 = static_cast<int>(wa1 & 0x0F0F0F0Fu);
                    const int qa1_1 = static_cast<int>((wa1 >> 4) & 0x0F0F0F0Fu);
                    const int qb0_1 = static_cast<int>(wb1 & 0x0F0F0F0Fu);
                    const int qb1_1 = static_cast<int>((wb1 >> 4) & 0x0F0F0F0Fu);
                    const size_t g_off = static_cast<size_t>(g) * static_cast<size_t>(M_EXACT);
#pragma unroll
                    for (int m = 0; m < M_EXACT; ++m) {
                        const size_t slot = g_off + static_cast<size_t>(m);
                        const sycl::int4 xv = xq4[slot];
                        const int xsum = xsum_in[slot];
                        const float sx = sx_in[slot];
                        if (v0) {
                            int dot0 = xsum;
                            dot0 = xe::dp4a(qa0_0, xv.x(), dot0);
                            dot0 = xe::dp4a(qa1_0, xv.y(), dot0);
                            dot0 = xe::dp4a(qb0_0, xv.z(), dot0);
                            dot0 = xe::dp4a(qb1_0, xv.w(), dot0);
                            acc0[m] = sycl::fma(static_cast<float>(dot0) * sx, ug0, acc0[m]);
                        }
                        if (v1) {
                            int dot1 = xsum;
                            dot1 = xe::dp4a(qa0_1, xv.x(), dot1);
                            dot1 = xe::dp4a(qa1_1, xv.y(), dot1);
                            dot1 = xe::dp4a(qb0_1, xv.z(), dot1);
                            dot1 = xe::dp4a(qb1_1, xv.w(), dot1);
                            acc1[m] = sycl::fma(static_cast<float>(dot1) * sx, ug1, acc1[m]);
                        }
                    }
                }
            }

            if (v0) {
                const float d0 = d_row[col0];
#pragma unroll
                for (int m = 0; m < M_EXACT; ++m)
                    out[static_cast<size_t>(m) * static_cast<size_t>(n_out) + static_cast<size_t>(col0)] =
                        acc0[m] * d0;
            }
            if (v1) {
                const float d1 = d_row[col1];
#pragma unroll
                for (int m = 0; m < M_EXACT; ++m)
                    out[static_cast<size_t>(m) * static_cast<size_t>(n_out) + static_cast<size_t>(col1)] =
                        acc1[m] * d1;
            }
        }
    }
};

template <int SG, int M_EXACT>
sycl::event launch_int4_prepped_m(sycl::queue& q, const uint32_t* q_pack, const uint16_t* u_pack, const float* d_row,
                                  const int* xq_in, const int* xsum_in, const float* sx_in, float* out, int n_in,
                                  int64_t n_out, int64_t stride_n) {
    using K = DraftHeadInt4PreppedKernel<SG, M_EXACT>;
    const int64_t groups = (n_out + (2 * K::WG) - 1) / (2 * K::WG);
    return q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(groups) * K::WG, K::WG),
                          K{q_pack, u_pack, d_row, xq_in, xsum_in, sx_in, out, n_in, n_out, stride_n});
}

template <int SG, int HAD_BLK>
sycl::event launch_int4_two_stage(sycl::queue& q, Int4ActScratch& scratch, const uint32_t* q_pack,
                                  const uint16_t* u_pack, const float* d_row, const int8_t* signs, const float* x,
                                  float* out, int n_in, int64_t n_out, int64_t stride_n, int n_batch) {
    const size_t n_groups = static_cast<size_t>(n_in / kInt4Group);
    const size_t slots = n_groups * static_cast<size_t>(n_batch);
    const size_t xq_bytes = ((slots * 4 * sizeof(int)) + 255u) & ~size_t{255};
    const size_t xsum_bytes = ((slots * sizeof(int)) + 255u) & ~size_t{255};
    int* xq_buf = reinterpret_cast<int*>(scratch.buf);
    int* xsum_buf = reinterpret_cast<int*>(scratch.buf + xq_bytes);
    float* sx_buf = reinterpret_cast<float*>(scratch.buf + xq_bytes + xsum_bytes);

    using P = DraftHeadInt4PrepKernel<SG, HAD_BLK>;
    const int total_sg = n_batch * (n_in / HAD_BLK);
    const int prep_groups = (total_sg + P::NSG - 1) / P::NSG;
    q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(prep_groups) * P::WG, P::WG),
                   P{x, signs, xq_buf, xsum_buf, sx_buf, n_in, n_batch});
    switch (n_batch) {
        case 2: return launch_int4_prepped_m<SG, 2>(q, q_pack, u_pack, d_row, xq_buf, xsum_buf, sx_buf, out, n_in, n_out, stride_n);
        case 3: return launch_int4_prepped_m<SG, 3>(q, q_pack, u_pack, d_row, xq_buf, xsum_buf, sx_buf, out, n_in, n_out, stride_n);
        case 4: return launch_int4_prepped_m<SG, 4>(q, q_pack, u_pack, d_row, xq_buf, xsum_buf, sx_buf, out, n_in, n_out, stride_n);
        case 5: return launch_int4_prepped_m<SG, 5>(q, q_pack, u_pack, d_row, xq_buf, xsum_buf, sx_buf, out, n_in, n_out, stride_n);
        case 6: return launch_int4_prepped_m<SG, 6>(q, q_pack, u_pack, d_row, xq_buf, xsum_buf, sx_buf, out, n_in, n_out, stride_n);
        case 7: return launch_int4_prepped_m<SG, 7>(q, q_pack, u_pack, d_row, xq_buf, xsum_buf, sx_buf, out, n_in, n_out, stride_n);
        case 8: return launch_int4_prepped_m<SG, 8>(q, q_pack, u_pack, d_row, xq_buf, xsum_buf, sx_buf, out, n_in, n_out, stride_n);
        default: return launch_int4_dp4a<SG, HAD_BLK, 8>(q, q_pack, u_pack, d_row, signs, x, out, n_in, n_out, stride_n, n_batch);
    }
}

template <int SG, int HAD_BLK>
sycl::event dispatch_int4_m(sycl::queue& q, const uint32_t* q_pack, const uint16_t* u_pack, const float* d_row,
                            const int8_t* signs, const float* x, float* out, int n_in, int64_t n_out, int64_t stride_n,
                            int n_batch) {
    if (n_batch <= 1)
        return launch_int4_m1<SG, HAD_BLK>(q, q_pack, u_pack, d_row, signs, x, out, n_in, n_out, stride_n);
    if (n_batch >= 2 && n_batch <= 8) {
        const size_t n_groups = static_cast<size_t>(n_in / kInt4Group);
        const size_t slots = n_groups * static_cast<size_t>(n_batch);
        const size_t need_bytes = (((slots * 4 * sizeof(int)) + 255u) & ~size_t{255}) +
                                  (((slots * sizeof(int)) + 255u) & ~size_t{255}) +
                                  (((slots * sizeof(float)) + 255u) & ~size_t{255});
        auto& scratch = core::Runtime::of_queue(q).queue_item<Int4ActScratch>(q);
        if (scratch.ensure(need_bytes)) {
            return launch_int4_two_stage<SG, HAD_BLK>(q, scratch, q_pack, u_pack, d_row, signs, x, out, n_in, n_out,
                                                      stride_n, n_batch);
        }
    }
    if (n_batch <= 4)
        return launch_int4_dp4a<SG, HAD_BLK, 4>(q, q_pack, u_pack, d_row, signs, x, out, n_in, n_out, stride_n, n_batch);
    if constexpr (SG == 16) {
        if (n_batch <= 8)
            return launch_int4_dp4a<SG, HAD_BLK, 8>(q, q_pack, u_pack, d_row, signs, x, out, n_in, n_out, stride_n,
                                                    n_batch);
        return launch_int4_dp4a<SG, HAD_BLK, 16>(q, q_pack, u_pack, d_row, signs, x, out, n_in, n_out, stride_n,
                                                 n_batch);
    } else {
        // SG=32 caps M_TILE at 8 (max_batch_sg32=8 in int4_gemm): keeps VGPRs <= 49 on RDNA/CUDA for peak occupancy
        // and avoids 128-GRF spills when SPIR-V compiles the SG=32 kernel on Intel devices.
        return launch_int4_dp4a<SG, HAD_BLK, 8>(q, q_pack, u_pack, d_row, signs, x, out, n_in, n_out, stride_n, n_batch);
    }
}

template <int HAD_BLK>
sycl::event launch_int4_fallback(sycl::queue& q, const uint32_t* q_pack, const uint16_t* u_pack, const float* d_row,
                                 const int8_t* signs, const float* x, float* out, int n_in, int64_t n_out,
                                 int64_t stride_n, int n_batch, int wg) {
    const int64_t groups = (n_out + wg - 1) / wg;
    return q.submit([&](sycl::handler& h) {
        DraftHeadInt4FallbackKernel<HAD_BLK> kern{q_pack, u_pack, d_row, signs, x, out, n_in, n_out, stride_n, n_batch,
                                                  wg, sycl::local_accessor<float, 1>(static_cast<size_t>(HAD_BLK), h)};
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(groups) * static_cast<size_t>(wg),
                                         static_cast<size_t>(wg)),
                       kern);
    });
}

}  // namespace

void int4_gemm(const uint32_t* q_pack, const uint16_t* u_pack, const float* d_row, const int8_t* signs,
               const float* x, float* out, int n_in, int64_t n_out, int64_t stride_n, int n_batch, void* stream) {
    if (n_out <= 0 || n_batch <= 0) return;
    const int had_blk = int4_had_block(n_in);
    if (had_blk == 0 || stride_n < n_out)
        throw std::invalid_argument("int4_gemm: invalid n_in or stride_n");

    auto& qu = Q(stream);
    const auto dev = qu.get_device();
    const size_t wg_limit = std::min(dev.get_info<sycl::info::device::max_work_group_size>(),
                                     dev.get_info<sycl::info::device::max_work_item_sizes<1>>()[0]);
    const size_t local = dev.get_info<sycl::info::device::local_mem_size>();
    const bool sg16 = xe::has_sub_group(dev, 16);
    const bool sg32 = xe::has_sub_group(dev, 32);

    const int max_b = sg16 ? kInt4MaxBatch : 8;
    sycl::event last;
    for (int m0 = 0; m0 < n_batch; m0 += max_b) {
        const int mb = std::min(max_b, n_batch - m0);
        const int m_tile = mb <= 1 ? 1 : mb <= 4 ? 4 : mb <= 8 ? 8 : 16;
        const size_t need_slm =
            m_tile == 1
                ? static_cast<size_t>(had_blk + had_blk / kInt4Group) * sizeof(float)
                : static_cast<size_t>(m_tile) *
                      static_cast<size_t>(had_blk / 4 + 2 * (had_blk / kInt4Group)) * sizeof(float);
        const float* xm = x + static_cast<size_t>(m0) * static_cast<size_t>(n_in);
        float* om = out + static_cast<size_t>(m0) * static_cast<size_t>(n_out);

        if (wg_limit >= 128 && local >= need_slm && (sg16 || sg32)) {
            if (sg16) {
                last = had_blk == kInt4HadBlock
                           ? dispatch_int4_m<16, kInt4HadBlock>(qu, q_pack, u_pack, d_row, signs, xm, om, n_in, n_out,
                                                                stride_n, mb)
                           : dispatch_int4_m<16, kInt4HadBlockSmall>(qu, q_pack, u_pack, d_row, signs, xm, om, n_in,
                                                                     n_out, stride_n, mb);
            } else {
                last = had_blk == kInt4HadBlock
                           ? dispatch_int4_m<32, kInt4HadBlock>(qu, q_pack, u_pack, d_row, signs, xm, om, n_in, n_out,
                                                                stride_n, mb)
                           : dispatch_int4_m<32, kInt4HadBlockSmall>(qu, q_pack, u_pack, d_row, signs, xm, om, n_in,
                                                                     n_out, stride_n, mb);
            }
        } else {
            int wg = 1;
            while (static_cast<size_t>(wg) * 2 <= wg_limit && wg < 128) wg *= 2;
            last = had_blk == kInt4HadBlock
                       ? launch_int4_fallback<kInt4HadBlock>(qu, q_pack, u_pack, d_row, signs, xm, om, n_in, n_out,
                                                             stride_n, mb, wg)
                       : launch_int4_fallback<kInt4HadBlockSmall>(qu, q_pack, u_pack, d_row, signs, xm, om, n_in, n_out,
                                                                  stride_n, mb, wg);
        }
    }
    done(stream, last, "int4_gemm");
}

namespace {

[[maybe_unused]] inline float bf16_bits_to_f32(uint16_t h) noexcept {
    return sycl::bit_cast<float>(static_cast<uint32_t>(h) << 16u);
}

template <int SG, int HAD_BLK>
struct DraftHeadInt4PackFromIqrKernel {
    static constexpr int WG = 128;
    static constexpr int NSG = WG / SG;
    static constexpr int NJ = HAD_BLK / SG;

    const int8_t* w_codes;
    const uint8_t* w_scale;
    const uint16_t* w_scale2;
    const int32_t* subset_ids;
    const int8_t* signs;
    uint32_t* q_pack;
    uint16_t* u_pack;
    float* d_row;
    int64_t full_rows;
    int64_t n_rows;
    int64_t stride_n;
    int n_in;
    bool g256;
    sycl::local_accessor<float, 1> slm_w;
    sycl::local_accessor<float, 1> slm_gamax;
    sycl::local_accessor<uint8_t, 1> slm_cand_u;
    sycl::local_accessor<uint8_t, 1> slm_best_u;

    [[sycl::reqd_work_group_size(WG), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(SG))]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (SG == 16 && STRATA_DEVICE_NOT_INTEL) {
            (void) it;
            return;
        } else {
            const int64_t r = static_cast<int64_t>(it.get_group(0));
            if (r >= n_rows) return;
            const int lid = static_cast<int>(it.get_local_id(0));
            const sycl::sub_group sg = it.get_sub_group();
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int sgi = static_cast<int>(sg.get_group_linear_id());
            const auto grp = it.get_group();

            const int64_t fr = (subset_ids != nullptr) ? static_cast<int64_t>(subset_ids[r]) : r;
            const int ng = n_in / kInt4Group;
            const int n_qrows = n_in / 8;
            const int n_urows = n_in / 64;
            if (fr < 0 || fr >= full_rows) {
                if (lid == 0) d_row[r] = 0.0f;
                for (int r8 = lid; r8 < n_qrows; r8 += WG) {
                    q_pack[static_cast<size_t>(r8) * static_cast<size_t>(stride_n) + static_cast<size_t>(r)] = 0u;
                }
                for (int kb = lid; kb < n_urows; kb += WG) {
                    u_pack[static_cast<size_t>(kb) * static_cast<size_t>(stride_n) + static_cast<size_t>(r)] = 0u;
                }
                return;
            }

            const int n_blk = n_in / HAD_BLK;
            const int8_t* wr = w_codes + static_cast<size_t>(fr) * static_cast<size_t>(n_in);
            const int ngrp = g256 ? (n_in / 256) : (n_in / 128);
            const uint16_t* sr16 =
                g256 ? nullptr : (reinterpret_cast<const uint16_t*>(w_scale) + static_cast<size_t>(fr) * static_cast<size_t>(ngrp));
            const uint8_t* sr8 =
                g256 ? (w_scale + static_cast<size_t>(fr) * static_cast<size_t>(ngrp)) : nullptr;
            const float r_s2 = g256 ? bf16_bits_to_f32(w_scale2[fr]) : 1.0f;

            for (int blk = sgi; blk < n_blk; blk += NSG) {
                const int base = blk * HAD_BLK;
                const size_t base_sz = static_cast<size_t>(base);
                float v[NJ];
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
                    const int idx = base + j * SG + lane;
                    const float sc = g256 ? (static_cast<float>(sr8[idx >> 8]) * r_s2)
                                          : bf16_bits_to_f32(sr16[idx >> 7]);
                    const float raw = static_cast<float>(wr[idx]) * sc;
                    const float safe = sycl::isfinite(raw) ? raw : 0.0f;
                    v[j] = safe * static_cast<float>(signs[idx]);
                }
                int4_fwht_in_reg<SG, HAD_BLK>(sg, v, lane);
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
                    slm_w[base_sz + static_cast<size_t>(j) * static_cast<size_t>(SG) + static_cast<size_t>(lane)] = v[j];
                }
            }
            sycl::group_barrier(grp);

            float my_amax = 0.0f;
            for (int g = lid; g < ng; g += WG) {
                const size_t g0_sz = static_cast<size_t>(g) * static_cast<size_t>(kInt4Group);
                float ga = 0.0f;
#pragma unroll
                for (int i = 0; i < kInt4Group; ++i) {
                    ga = sycl::fmax(ga, sycl::fabs(slm_w[g0_sz + static_cast<size_t>(i)]));
                }
                slm_gamax[static_cast<size_t>(g)] = ga;
                slm_best_u[static_cast<size_t>(g)] = 0u;
                my_amax = sycl::fmax(my_amax, ga);
            }
            const float row_amax = sycl::reduce_over_group(grp, my_amax, sycl::maximum<float>{});
            const float safe_amax = sycl::fmax(row_amax, 1e-12f);

            constexpr float kRatios[6] = {0.76f, 0.82f, 0.88f, 0.94f, 1.00f, 1.06f};
            float best_row_err = 3.402823466e+38f;
            float best_d = safe_amax / 112.0f;

            for (int ri = 0; ri < 6; ++ri) {
                const float dc = (safe_amax * kRatios[ri]) / 112.0f;
                const float inv_75dc = 1.0f / (7.5f * dc);
                float my_err = 0.0f;
                for (int g = lid; g < ng; g += WG) {
                    const float ga = slm_gamax[static_cast<size_t>(g)];
                    if (ga <= 0.0f) {
                        slm_cand_u[static_cast<size_t>(g)] = 0u;
                        continue;
                    }
                    const size_t g0_sz = static_cast<size_t>(g) * static_cast<size_t>(kInt4Group);
                    int u_est = static_cast<int>(sycl::round(ga * inv_75dc));
                    if (u_est < 1) u_est = 1;
                    else if (u_est > 16) u_est = 16;
                    const int u_lo = (u_est > 3) ? (u_est - 2) : 1;
                    const int u_hi = (u_est < 14) ? (u_est + 2) : 16;
                    int best_gu = u_lo;
                    float best_ge = 3.402823466e+38f;
                    for (int u = u_lo; u <= u_hi; ++u) {
                        const float sc = dc * static_cast<float>(u);
                        const float inv_sc = 1.0f / sc;
                        float ge = 0.0f;
#pragma unroll
                        for (int i = 0; i < kInt4Group; ++i) {
                            const float wv = slm_w[g0_sz + static_cast<size_t>(i)];
                            const float qf = sycl::clamp(sycl::rint(wv * inv_sc), -8.0f, 7.0f);
                            const float diff = wv - qf * sc;
                            ge += diff * diff;
                        }
                        if (ge < best_ge) {
                            best_ge = ge;
                            best_gu = u;
                        }
                    }
                    slm_cand_u[static_cast<size_t>(g)] = static_cast<uint8_t>(best_gu - 1);
                    my_err += best_ge;
                }
                const float row_err = sycl::reduce_over_group(grp, my_err, sycl::plus<float>{});
                if (row_err < best_row_err) {
                    best_row_err = row_err;
                    best_d = dc;
                    for (int g = lid; g < ng; g += WG) {
                        slm_best_u[static_cast<size_t>(g)] = slm_cand_u[static_cast<size_t>(g)];
                    }
                }
            }
            sycl::group_barrier(grp);

            if (lid == 0) d_row[r] = best_d;
            for (int g = lid; g < ng; g += WG) {
                const size_t g0_sz = static_cast<size_t>(g) * static_cast<size_t>(kInt4Group);
                const float inv_sc = 1.0f / (best_d * static_cast<float>(slm_best_u[static_cast<size_t>(g)] + 1u));
                uint8_t qp[16];
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const float qf = sycl::clamp(sycl::rint(slm_w[g0_sz + static_cast<size_t>(i)] * inv_sc), -8.0f, 7.0f);
                    qp[i] = static_cast<uint8_t>(static_cast<int>(qf) + 8);
                }
                const uint32_t w0 =
                    (static_cast<uint32_t>(qp[0])) | (static_cast<uint32_t>(qp[4]) << 4) |
                    (static_cast<uint32_t>(qp[1]) << 8) | (static_cast<uint32_t>(qp[5]) << 12) |
                    (static_cast<uint32_t>(qp[2]) << 16) | (static_cast<uint32_t>(qp[6]) << 20) |
                    (static_cast<uint32_t>(qp[3]) << 24) | (static_cast<uint32_t>(qp[7]) << 28);
                const uint32_t w1 =
                    (static_cast<uint32_t>(qp[8])) | (static_cast<uint32_t>(qp[12]) << 4) |
                    (static_cast<uint32_t>(qp[9]) << 8) | (static_cast<uint32_t>(qp[13]) << 12) |
                    (static_cast<uint32_t>(qp[10]) << 16) | (static_cast<uint32_t>(qp[14]) << 20) |
                    (static_cast<uint32_t>(qp[11]) << 24) | (static_cast<uint32_t>(qp[15]) << 28);
                const size_t g2_sz = static_cast<size_t>(g) * 2u;
                q_pack[g2_sz * static_cast<size_t>(stride_n) + static_cast<size_t>(r)] = w0;
                q_pack[(g2_sz + 1u) * static_cast<size_t>(stride_n) + static_cast<size_t>(r)] = w1;
            }
            for (int kb = lid; kb < n_urows; kb += WG) {
                const size_t u_base = static_cast<size_t>(kb) * 4u;
                const uint32_t u0 = slm_best_u[u_base + 0u];
                const uint32_t u1 = slm_best_u[u_base + 1u];
                const uint32_t u2 = slm_best_u[u_base + 2u];
                const uint32_t u3 = slm_best_u[u_base + 3u];
                u_pack[static_cast<size_t>(kb) * static_cast<size_t>(stride_n) + static_cast<size_t>(r)] =
                    static_cast<uint16_t>(u0 | (u1 << 4) | (u2 << 8) | (u3 << 12));
            }
        }
    }
};

template <int SG, int HAD_BLK>
sycl::event launch_int4_pack_from_iqr(sycl::queue& q, const int8_t* w_codes, const uint8_t* w_scale,
                                      const uint16_t* w_scale2, bool g256, int64_t full_rows,
                                      const int32_t* subset_ids_dev, int64_t n_rows, int n_in, int64_t stride_n,
                                      const int8_t* signs_dev, uint32_t* q_pack, uint16_t* u_pack, float* d_row) {
    using K_t = DraftHeadInt4PackFromIqrKernel<SG, HAD_BLK>;
    const size_t ng = static_cast<size_t>(n_in / kInt4Group);
    return q.submit([&](sycl::handler& h) {
        K_t kern{w_codes, w_scale, w_scale2, subset_ids_dev, signs_dev, q_pack, u_pack, d_row, full_rows, n_rows,
                 stride_n, n_in, g256,
                 sycl::local_accessor<float, 1>(static_cast<size_t>(n_in), h),
                 sycl::local_accessor<float, 1>(ng, h),
                 sycl::local_accessor<uint8_t, 1>(ng, h),
                 sycl::local_accessor<uint8_t, 1>(ng, h)};
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n_rows) * static_cast<size_t>(K_t::WG),
                                         static_cast<size_t>(K_t::WG)),
                       kern);
    });
}

}  // namespace

bool int4_pack_from_iqr(const int8_t* w_codes, const void* w_scale, const uint16_t* w_scale2, bool g256,
                        int64_t full_rows, const int32_t* subset_ids_dev, int64_t n_rows, int n_in, int64_t stride_n,
                        const int8_t* signs_dev, uint32_t* q_pack, uint16_t* u_pack, float* d_row, void* stream) {
    if (n_rows <= 0) return true;
    const int had_blk = int4_had_block(n_in);
    if (had_blk == 0 || stride_n < n_rows || w_codes == nullptr || w_scale == nullptr ||
        (g256 && w_scale2 == nullptr) || signs_dev == nullptr || q_pack == nullptr || u_pack == nullptr ||
        d_row == nullptr) {
        return false;
    }
    auto& qu = Q(stream);
    const auto dev = qu.get_device();
    const size_t wg_limit = std::min(dev.get_info<sycl::info::device::max_work_group_size>(),
                                     dev.get_info<sycl::info::device::max_work_item_sizes<1>>()[0]);
    const size_t local = dev.get_info<sycl::info::device::local_mem_size>();
    const size_t ng = static_cast<size_t>(n_in / kInt4Group);
    const size_t need_slm = static_cast<size_t>(n_in) * sizeof(float) + ng * (sizeof(float) + 2u * sizeof(uint8_t)) + 256u;
    const bool sg16 = xe::has_sub_group(dev, 16);
    const bool sg32 = xe::has_sub_group(dev, 32);
    if (wg_limit < 128 || local < need_slm || (!sg16 && !sg32)) return false;

    const auto* w_scale_u8 = static_cast<const uint8_t*>(w_scale);
    sycl::event ev;
    if (sg16) {
        ev = had_blk == kInt4HadBlock
                 ? launch_int4_pack_from_iqr<16, kInt4HadBlock>(qu, w_codes, w_scale_u8, w_scale2, g256, full_rows,
                                                                subset_ids_dev, n_rows, n_in, stride_n, signs_dev,
                                                                q_pack, u_pack, d_row)
                 : launch_int4_pack_from_iqr<16, kInt4HadBlockSmall>(qu, w_codes, w_scale_u8, w_scale2, g256, full_rows,
                                                                     subset_ids_dev, n_rows, n_in, stride_n, signs_dev,
                                                                     q_pack, u_pack, d_row);
    } else {
        ev = had_blk == kInt4HadBlock
                 ? launch_int4_pack_from_iqr<32, kInt4HadBlock>(qu, w_codes, w_scale_u8, w_scale2, g256, full_rows,
                                                                subset_ids_dev, n_rows, n_in, stride_n, signs_dev,
                                                                q_pack, u_pack, d_row)
                 : launch_int4_pack_from_iqr<32, kInt4HadBlockSmall>(qu, w_codes, w_scale_u8, w_scale2, g256, full_rows,
                                                                     subset_ids_dev, n_rows, n_in, stride_n, signs_dev,
                                                                     q_pack, u_pack, d_row);
    }
    done(stream, ev, "int4_pack_from_iqr");
    return true;
}

}  // namespace strata::kernels

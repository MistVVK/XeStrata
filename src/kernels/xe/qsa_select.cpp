// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 ruc1j
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/kernels/xe/qsa_select.cpp - the Xe port of Strata's src/kernels/cuda/qsa_select.cu (see qsa_select.hpp): the QSA block
// scores for many queries and the per-query top-k over cells (a radix threshold, ties to the lowest index, the cells
// written ascending).
//
// qsa_block_scores_tc is CUDA's 3xTF32 mma.sync scorer.  It refuses devices without TF32 mma, which sends the caller
// to qsa_block_scores; this port refuses the same way until an XMX version is written in the performance stage.
// The top-k's integer prefix sums use SYCL group scans: integer sums are exact in any order, so the ids are the
// CUDA kernels' ids.
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/qsa_tiling.hpp"
#include "xe_shuffle.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/matrix_report.hpp"
#include "strata/core/runtime.hpp"
#include "strata/core/timed_choice.hpp"
#include "amd_wmma.hpp"
#include "cuda_intrinsics.hpp"
#include "nv_mma.hpp"
#include "device_caps.hpp"
#include "device_target.hpp"
#include "qsa_prompt_attn_esimd.hpp"
#define STRATA_DEVICE_ARCH_TAG_TU xe_qsa_select
#include "strata/kernels/device_arch_tag.hpp"
#include "strata/platform/env.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <utility>
#include <vector>
#include <unordered_map>
#include <string>

namespace strata::kernels {

template <int BlockSize, bool Cached = false, bool Bf16Sc = false, bool SmallWg = false>
class TopkWideKernel;   // the wide top-k's kernel, asked for its work-group size (topk_wide_fits)
template <int BlockSize, int MaxBlocks, bool Bf16Sc = false>
class TopkSlmKernel;    // 1-read SLM-cached exact top-k (zero register-array spill)
template <int BlockSize, int MaxBlocks>
class TopkSlmSg16Kernel;   // 1-read SG=16 SLM-cached exact top-k for Intel Xe/Xe2 decode <= 16K
template <int BlockSize, bool Bf16Sc = false>
class TopkSampleKernel;   // 1-read sampled exact top-k for long contexts

namespace {

constexpr int IDX_DIM = 128, IDX_HEADS = 4, R = 4;
constexpr int SCORE_WARPS = 8;
constexpr int TOPK_T = 256;
constexpr int TK_T = 1024, TK_CACHED_T = 512, TK_CACHED_ROUNDS = 17;
constexpr int TK_SLM_T = 256, TK_SLM_CAP_SM = 4096, TK_SLM_CAP_LG = 8192;
constexpr int TS_T = 512, TS_CAP = 4096, TS_STRIDE = 8, TS_STRIDE_MAX = 128;
constexpr int WARP = 32;

inline uint32_t order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = sycl::bit_cast<uint32_t>(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

inline uint32_t order_key_bf16(uint16_t bits) {
    if ((bits & 0x7FFFu) > 0x7F80u) return 0u;
    if ((bits & 0x7FFFu) == 0u) return 0x8000u;
    return (bits & 0x8000u) ? static_cast<uint32_t>(static_cast<uint16_t>(~bits))
                            : (static_cast<uint32_t>(bits) | 0x8000u);
}

sycl::queue& queue_for(void* stream) {
    auto& queue = core::Runtime::get().stream(stream);
    return queue;
}
void finish(void* stream, const sycl::event& e, const char* what) {
    if (!stream) core::Runtime::get().wait(e, what);
}

using local_atomic = sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                      sycl::access::address_space::local_space>;

// The radix digit of a pass: the highest d in 255..1 whose bins from 255 down to d hold `width` cells with the `above`
// already counted, else 0, and the count above it.  The work-items 0..255 scan the bins in descending order (bin
// 255 - t) and the one where the count reaches `width` writes the digit (upstream 6ef23b89: one work-item walked the 255
// bins while the others waited); the same digit and count, so the same ids.  `h` is bin 255 - (t & 255), read by every
// work-item (the scan is over the whole work-group; items 256 and up count 0).
template <class G, class A>
inline void pick_digit(const G& grp, int t, int h, int above, int64_t width, A& s_digit_above) {
    const int v = t < 256 ? h : 0;
    const int incl = sycl::inclusive_scan_over_group(grp, v, sycl::plus<int>());
    const int excl = incl - v;
    if (t < 255) {
        if (above + excl < width && above + incl >= width) {
            s_digit_above[0] = 255 - t;
            s_digit_above[1] = above + excl;
        }
    } else if (t == 255 && above + excl < width) {   // none of 255..1 reaches width: digit 0
        s_digit_above[0] = 0;
        s_digit_above[1] = above + excl;
    }
    sycl::group_barrier(grp);
}

// the reference top-k: 256 work-items, each over a contiguous run of blocks, one shared histogram per digit
template <int BlockSize>
sycl::event launch_topk_ref(sycl::queue& q, const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks,
                            int64_t cap, int32_t* ids) {
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<int, 1> hist(sycl::range<1>(256), h);
        sycl::local_accessor<int, 1> s_digit_above(sycl::range<1>(2), h);
        h.parallel_for(sycl::nd_range<1>(size_t(nq) * TOPK_T, TOPK_T),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(TOPK_T)]] {
            const auto grp = it.get_group();
            const int64_t qi = int64_t(it.get_group(0));
            const int32_t* st = steps + qi * kStepCount;
            const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
            int32_t* out = ids + qi * cap;
            const int t = int(it.get_local_id(0));
            if (n_kv <= width) {   // everything is selected: the identity, ascending (uniform)
                for (int64_t j = t; j < n_kv; j += TOPK_T) out[j] = int32_t(j);
                return;
            }
            const float* sc = scores + qi * max_blocks;
            const int64_t nb = n_bid + 1;
            const int64_t per = (nb + TOPK_T - 1) / TOPK_T;
            const int64_t b0 = int64_t(t) * per, b1 = (b0 + per < nb) ? b0 + per : nb;
            auto weight = [&](int64_t b) -> int { return b < n_bid ? BlockSize : int(n_kv - n_bid * BlockSize); };
            uint32_t prefix = 0;
            int above = 0;
            for (int shift = 24; shift >= 0; shift -= 8) {
                for (int i = t; i < 256; i += TOPK_T) hist[i] = 0;
                sycl::group_barrier(grp);
                const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
                for (int64_t b = b0; b < b1; ++b) {
                    const int w = weight(b);
                    if (w == 0) continue;
                    const uint32_t k = order_key(sc[b]);
                    if ((k & hi_mask) == (prefix & hi_mask)) local_atomic(hist[(k >> shift) & 255]).fetch_add(w);
                }
                sycl::group_barrier(grp);
                pick_digit(grp, t, hist[255 - (t & 255)], above, width, s_digit_above);
                prefix |= uint32_t(s_digit_above[0]) << shift;
                above = s_digit_above[1];
                sycl::group_barrier(grp);
            }
            const uint32_t thr = prefix;
            const int64_t eq_budget = width - above;
            int gt = 0, eq = 0;
            for (int64_t b = b0; b < b1; ++b) {
                const int w = weight(b);
                if (w == 0) continue;
                const uint32_t k = order_key(sc[b]);
                if (k > thr) gt += w;
                else if (k == thr) eq += w;
            }
            const int64_t eq_before = sycl::exclusive_scan_over_group(grp, eq, sycl::plus<int>());
            int64_t my_eq = eq_budget - eq_before;
            if (my_eq < 0) my_eq = 0;
            if (my_eq > eq) my_eq = eq;
            const int sel = gt + int(my_eq);
            int64_t wpos = sycl::exclusive_scan_over_group(grp, sel, sycl::plus<int>());
            int64_t eq_left = my_eq;
            for (int64_t b = b0; b < b1; ++b) {
                const int w = weight(b);
                if (w == 0) continue;
                const uint32_t k = order_key(sc[b]);
                if (k > thr) {
                    for (int c = 0; c < w; ++c) out[wpos++] = int32_t(b * BlockSize + c);
                } else if (k == thr) {
                    for (int c = 0; c < w && eq_left > 0; ++c, --eq_left) out[wpos++] = int32_t(b * BlockSize + c);
                }
            }
        });
    });
}

// The top-k on TK_T work-items (upstream cce52db), per-sub-group histograms and sub-group scans, with each key read
// from memory again on every pass.  A histogram has no order, so on the four radix passes work-item t reads blocks t,
// t + TK_T, ...: a sub-group reads WARP neighbours at a time.  It replaced the kernel that kept each work-item's run of
// contiguous blocks in registers, which upstream 1bb5c72 left for Turing above 90K cells: these coalesced reads were
// faster at every context and batch measured, 4K-135K cells and 1-2,048 queries (B70 1.1-2.3x, RTX 4070 1.05-1.25x).  The cells are emitted ascending in the order (sub-group, row, lane):
// sub-group w holds the `per` rows of WARP consecutive blocks from block w * WARP * per.  launch_topk_ref's selection
// rule (radix threshold, ties to the lowest index): identical ids.
template <int BlockSize, bool Cached = false, bool Bf16Sc = false, bool SmallWg = false>
sycl::event launch_topk_wide(sycl::queue& q, const std::conditional_t<Bf16Sc, uint16_t, float>* scores,
                             const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap, int32_t* ids,
                             const int32_t* fail_mask = nullptr) {
    constexpr int Threads = SmallWg ? TOPK_T : (Cached ? TK_CACHED_T : TK_T);
    constexpr int kShiftStart = Bf16Sc ? 8 : 24;
    using ScoreT = std::conditional_t<Bf16Sc, uint16_t, float>;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<int, 2> hist(sycl::range<2>(Threads / WARP, 256), h);
        sycl::local_accessor<int, 1> s_gt(sycl::range<1>(Threads / WARP), h);
        sycl::local_accessor<int, 1> s_eq(sycl::range<1>(Threads / WARP), h);
        sycl::local_accessor<int, 1> s_digit_above(sycl::range<1>(2), h);
        h.parallel_for<TopkWideKernel<BlockSize, Cached, Bf16Sc, SmallWg>>(
            sycl::nd_range<1>(size_t(nq) * Threads, Threads),
            [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(Threads), sycl::reqd_sub_group_size(WARP)]] {
            const auto grp = it.get_group();
            const sycl::sub_group sg = it.get_sub_group();
            const int64_t qi = int64_t(it.get_group(0));
            if (fail_mask != nullptr && fail_mask[qi] == 0) return;
            const int32_t* st = steps + qi * kStepCount;
            const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
            int32_t* out = ids + qi * cap;
            const int t = int(it.get_local_id(0)), lane = int(sg.get_local_linear_id()), warp = int(sg.get_group_linear_id());
            if (n_kv <= width) {
                for (int64_t j = t; j < n_kv; j += Threads) out[j] = int32_t(j);
                return;
            }
            const ScoreT* sc = scores + qi * max_blocks;
            auto load_key = [&](int64_t b) -> uint32_t {
                if constexpr (Bf16Sc) return order_key_bf16(sc[b]);
                else return order_key(sc[b]);
            };
            const int64_t nb = n_bid + 1;
            const int64_t per = (nb + Threads - 1) / Threads;   // rows of WARP blocks per sub-group
            auto weight = [&](int64_t b) -> int { return b < n_bid ? BlockSize : int(n_kv - n_bid * BlockSize); };
            // Use the same coalesced (sub-group, row, lane) order for scoring and emission, so each
            // bounded fast-path thread loads its order keys once instead of rereading every radix pass.
            const int64_t w0 = int64_t(warp) * WARP * per;
            uint32_t keys[Cached ? TK_CACHED_ROUNDS : 1];
            auto block_at = [&](int64_t row) { return w0 + row * WARP + lane; };
            auto valid_weight = [&](int64_t b) { return b < nb ? weight(b) : 0; };
            if constexpr (Cached) {
#pragma unroll
                for (int i = 0; i < TK_CACHED_ROUNDS; ++i) {
                    const int64_t b = block_at(i);
                    keys[i] = i < per && valid_weight(b) ? load_key(b) : 0u;
                }
            }
            uint32_t prefix = 0;
            int above = 0;
            for (int shift = kShiftStart; shift >= 0; shift -= 8) {
                for (int i = lane; i < 256; i += WARP) hist[warp][i] = 0;
                sycl::group_barrier(sg);
                const uint32_t hi_mask = shift == kShiftStart ? 0u : (0xffffffffu << (shift + 8));
                if constexpr (Cached) {
#pragma unroll
                    for (int i = 0; i < TK_CACHED_ROUNDS; ++i) {
                        const int w = i < per ? valid_weight(block_at(i)) : 0;
                        const uint32_t k = keys[i];
                        if (w && (k & hi_mask) == (prefix & hi_mask))
                            local_atomic(hist[warp][(k >> shift) & 255]).fetch_add(w);
                    }
                } else {
                    for (int64_t b = t; b < nb; b += Threads) {
                        const int w = weight(b);
                        if (w == 0) continue;
                        const uint32_t k = load_key(b);
                        if ((k & hi_mask) == (prefix & hi_mask)) local_atomic(hist[warp][(k >> shift) & 255]).fetch_add(w);
                    }
                }
                sycl::group_barrier(grp);
                if (t < 256) {   // fold the sub-groups' histograms into sub-group 0's
                    int sum = 0;
                    for (int w2 = 0; w2 < Threads / WARP; ++w2) sum += hist[w2][t];
                    hist[0][t] = sum;
                }
                sycl::group_barrier(grp);
                pick_digit(grp, t, hist[0][255 - (t & 255)], above, width, s_digit_above);
                prefix |= uint32_t(s_digit_above[0]) << shift;
                above = s_digit_above[1];
                sycl::group_barrier(grp);
            }
            const uint32_t thr = prefix;
            const int eq_budget = int(width - above);   // cells equal to thr that fit, lowest index first
            int gt = 0, eq = 0;
            auto count_key = [&](int w, uint32_t k) {
                if (k > thr) gt += w;
                else if (k == thr) eq += w;
            };
            if constexpr (Cached) {
#pragma unroll
                for (int i = 0; i < TK_CACHED_ROUNDS; ++i)
                    count_key(i < per ? valid_weight(block_at(i)) : 0, keys[i]);
            } else {
                for (int64_t i = 0; i < per && block_at(i) < nb; ++i) {
                    const int64_t b = block_at(i);
                    const int w = weight(b);
                    if (w) count_key(w, load_key(b));
                }
            }
            gt = sycl::reduce_over_group(sg, gt, sycl::plus<int>());
            eq = sycl::reduce_over_group(sg, eq, sycl::plus<int>());
            if (lane == 0) { s_gt[warp] = gt; s_eq[warp] = eq; }
            sycl::group_barrier(grp);
            if (t == 0) {   // per sub-group: the selected cells and the tied cells before it
                int eb = 0, sb = 0;
                for (int w2 = 0; w2 < Threads / WARP; ++w2) {
                    const int g2 = s_gt[w2], e2 = s_eq[w2];
                    const int take = eq_budget - eb < 0 ? 0 : (eq_budget - eb > e2 ? e2 : eq_budget - eb);
                    s_gt[w2] = sb;
                    s_eq[w2] = eb;
                    sb += g2 + take;
                    eb += e2;
                }
            }
            sycl::group_barrier(grp);
            int run_sel = s_gt[warp], run_eq = s_eq[warp];
            auto emit_row = [&](int64_t b, int w, uint32_t k) {
                const int my_gt = (w && k > thr) ? w : 0, my_eq = (w && k == thr) ? w : 0;
                if (!sycl::any_of_group(sg, (my_gt | my_eq) != 0)) return;   // a row without a selected block
                const int pe = sycl::inclusive_scan_over_group(sg, my_eq, sycl::plus<int>());   // tied cells up to this lane
                const int left = eq_budget - (run_eq + pe - my_eq);
                const int take = left < 0 ? 0 : (left > my_eq ? my_eq : left);
                const int my_sel = my_gt + take;
                const int ps = sycl::inclusive_scan_over_group(sg, my_sel, sycl::plus<int>());
                int32_t* dst = out + run_sel + ps - my_sel;
                for (int c = 0; c < my_sel; ++c) dst[c] = int32_t(b * BlockSize + c);
                run_eq += sycl::group_broadcast(sg, pe, WARP - 1);
                run_sel += sycl::group_broadcast(sg, ps, WARP - 1);
            };
            if constexpr (Cached) {
#pragma unroll
                for (int i = 0; i < TK_CACHED_ROUNDS; ++i) {
                    if (i < per && w0 + static_cast<int64_t>(i) * WARP < nb)
                        emit_row(block_at(i), valid_weight(block_at(i)), keys[i]);
                }
            } else {
                for (int64_t i = 0; i < per && w0 + static_cast<int64_t>(i) * WARP < nb; ++i) {
                    const int64_t b = block_at(i);
                    const int w = valid_weight(b);
                    emit_row(b, w, w ? load_key(b) : 0u);
                }
            }
        });
    });
}

// One-read SLM-cached exact top-k for contexts up to MaxBlocks blocks (16K/32K/64K cells at R=4):
// caches all order keys in SLM instead of a per-thread register array, eliminating register/private spills while
// keeping identical radix threshold selection and ascending (warp, row, lane) emission.
template <int BlockSize, int MaxBlocks, bool Bf16Sc = false>
sycl::event launch_topk_slm(sycl::queue& q, const std::conditional_t<Bf16Sc, uint16_t, float>* scores,
                            const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap, int32_t* ids) {
    constexpr int kWarps = TK_SLM_T / WARP;
    constexpr int kShiftStart = Bf16Sc ? 8 : 24;
    using ScoreT = std::conditional_t<Bf16Sc, uint16_t, float>;
    using KeyT = std::conditional_t<Bf16Sc, uint16_t, uint32_t>;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<KeyT, 1> s_keys(sycl::range<1>(MaxBlocks), h);
        sycl::local_accessor<int, 2> hist(sycl::range<2>(kWarps, 256), h);
        sycl::local_accessor<int, 1> s_gt(sycl::range<1>(kWarps), h);
        sycl::local_accessor<int, 1> s_eq(sycl::range<1>(kWarps), h);
        sycl::local_accessor<int, 1> s_digit_above(sycl::range<1>(2), h);
        h.parallel_for<TopkSlmKernel<BlockSize, MaxBlocks, Bf16Sc>>(
            sycl::nd_range<1>(size_t(nq) * TK_SLM_T, TK_SLM_T),
            [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(TK_SLM_T), sycl::reqd_sub_group_size(WARP)]] {
                const auto grp = it.get_group();
                const sycl::sub_group sg = it.get_sub_group();
                const int64_t qi = int64_t(it.get_group(0));
                const int32_t* st = steps + qi * kStepCount;
                const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
                int32_t* out = ids + qi * cap;
                const int t = int(it.get_local_id(0)), lane = int(sg.get_local_linear_id()),
                          warp = int(sg.get_group_linear_id());
                if (n_kv <= width) {
                    for (int64_t j = t; j < n_kv; j += TK_SLM_T) out[j] = int32_t(j);
                    return;
                }
                const ScoreT* sc = scores + qi * max_blocks;
                const int64_t nb = (n_bid + 1 <= MaxBlocks) ? (n_bid + 1) : MaxBlocks;
                auto weight = [&](int64_t b) -> int { return b < n_bid ? BlockSize : int(n_kv - n_bid * BlockSize); };
                if constexpr (Bf16Sc) {
                    if (((reinterpret_cast<uintptr_t>(sc) & 15u) == 0u) && nb >= 8) {
                        const int64_t nb_v8 = nb >> 3;
                        for (int64_t v = t; v < nb_v8; v += TK_SLM_T) {
                            const sycl::uint4 raw = *reinterpret_cast<const sycl::uint4*>(sc + v * 8);
                            const int64_t b0 = v * 8;
                            s_keys[b0 + 0] = static_cast<uint16_t>(order_key_bf16(uint16_t(raw.x() & 0xFFFFu)));
                            s_keys[b0 + 1] = static_cast<uint16_t>(order_key_bf16(uint16_t(raw.x() >> 16)));
                            s_keys[b0 + 2] = static_cast<uint16_t>(order_key_bf16(uint16_t(raw.y() & 0xFFFFu)));
                            s_keys[b0 + 3] = static_cast<uint16_t>(order_key_bf16(uint16_t(raw.y() >> 16)));
                            s_keys[b0 + 4] = static_cast<uint16_t>(order_key_bf16(uint16_t(raw.z() & 0xFFFFu)));
                            s_keys[b0 + 5] = static_cast<uint16_t>(order_key_bf16(uint16_t(raw.z() >> 16)));
                            s_keys[b0 + 6] = static_cast<uint16_t>(order_key_bf16(uint16_t(raw.w() & 0xFFFFu)));
                            s_keys[b0 + 7] = static_cast<uint16_t>(order_key_bf16(uint16_t(raw.w() >> 16)));
                        }
                        for (int64_t b = (nb_v8 * 8) + t; b < nb; b += TK_SLM_T)
                            s_keys[b] = static_cast<uint16_t>(order_key_bf16(sc[b]));
                    } else {
                        for (int64_t b = t; b < nb; b += TK_SLM_T)
                            s_keys[b] = static_cast<uint16_t>(order_key_bf16(sc[b]));
                    }
                } else {
                    for (int64_t b = t; b < nb; b += TK_SLM_T) s_keys[b] = order_key(sc[b]);
                }
                sycl::group_barrier(grp);

                uint32_t prefix = 0;
                int above = 0;
                for (int shift = kShiftStart; shift >= 0; shift -= 8) {
                    for (int i = lane; i < 256; i += WARP) hist[warp][i] = 0;
                    sycl::group_barrier(sg);
                    const uint32_t hi_mask = shift == kShiftStart ? 0u : (0xffffffffu << (shift + 8));
                    for (int64_t b = t; b < nb; b += TK_SLM_T) {
                        const int w = weight(b);
                        if (w == 0) continue;
                        const uint32_t k = static_cast<uint32_t>(s_keys[b]);
                        if ((k & hi_mask) == (prefix & hi_mask))
                            local_atomic(hist[warp][(k >> shift) & 255]).fetch_add(w);
                    }
                    sycl::group_barrier(grp);
                    int sum = 0;
#pragma unroll
                    for (int w2 = 0; w2 < kWarps; ++w2) sum += hist[w2][t];
                    hist[0][t] = sum;
                    sycl::group_barrier(grp);
                    pick_digit(grp, t, hist[0][255 - t], above, width, s_digit_above);
                    prefix |= uint32_t(s_digit_above[0]) << shift;
                    above = s_digit_above[1];
                    sycl::group_barrier(grp);
                }

                const uint32_t thr = prefix;
                const int eq_budget = int(width - above);
                const int64_t per = (nb + TK_SLM_T - 1) / TK_SLM_T;
                const int64_t w0 = int64_t(warp) * WARP * per;
                int gt = 0, eq = 0;
                for (int64_t i = 0; i < per; ++i) {
                    const int64_t b = w0 + i * WARP + lane;
                    if (b >= nb) break;
                    const int w = weight(b);
                    if (!w) continue;
                    const uint32_t k = s_keys[b];
                    if (k > thr) gt += w;
                    else if (k == thr) eq += w;
                }
                gt = sycl::reduce_over_group(sg, gt, sycl::plus<int>());
                eq = sycl::reduce_over_group(sg, eq, sycl::plus<int>());
                if (lane == 0) {
                    s_gt[warp] = gt;
                    s_eq[warp] = eq;
                }
                sycl::group_barrier(grp);
                if (t == 0) {
                    int eb = 0, sb = 0;
                    for (int w2 = 0; w2 < kWarps; ++w2) {
                        const int g2 = s_gt[w2], e2 = s_eq[w2];
                        const int take = eq_budget - eb < 0 ? 0 : (eq_budget - eb > e2 ? e2 : eq_budget - eb);
                        s_gt[w2] = sb;
                        s_eq[w2] = eb;
                        sb += g2 + take;
                        eb += e2;
                    }
                }
                sycl::group_barrier(grp);
                int run_sel = s_gt[warp], run_eq = s_eq[warp];
                for (int64_t i = 0; i < per && w0 + i * WARP < nb; ++i) {
                    const int64_t b = w0 + i * WARP + lane;
                    const int w = b < nb ? weight(b) : 0;
                    const uint32_t k = w ? s_keys[b] : 0u;
                    const int my_gt = (w && k > thr) ? w : 0, my_eq = (w && k == thr) ? w : 0;
                    if (!sycl::any_of_group(sg, (my_gt | my_eq) != 0)) continue;
                    const int pe = sycl::inclusive_scan_over_group(sg, my_eq, sycl::plus<int>());
                    const int left = eq_budget - (run_eq + pe - my_eq);
                    const int take = left < 0 ? 0 : (left > my_eq ? my_eq : left);
                    const int my_sel = my_gt + take;
                    const int ps = sycl::inclusive_scan_over_group(sg, my_sel, sycl::plus<int>());
                    int32_t* dst = out + run_sel + ps - my_sel;
                    for (int c = 0; c < my_sel; ++c) dst[c] = int32_t(b * BlockSize + c);
                    run_eq += sycl::group_broadcast(sg, pe, WARP - 1);
                    run_sel += sycl::group_broadcast(sg, ps, WARP - 1);
                }
            });
    });
}

// Native SG=16 1-read SLM-cached exact top-k for Intel Xe/Xe2 decode up to MaxBlocks blocks (16K cells at R=4):
// runs 16 sub-groups of 16 lanes (256 threads), tracks min/max keys during coalesced load to skip redundant top
// radix passes, and avoids emulated SIMD-32 shuffles and 3-kernel sampling launches at 4K-16K contexts.
template <int BlockSize, int MaxBlocks>
struct TopkSlmSg16Body {
    static constexpr int kSg = 16;
    static constexpr int kT = 256;
    static constexpr int kWarps = kT / kSg;
    static constexpr int kHistBanks = 8;
    const float* scores;
    const int32_t* steps;
    int64_t max_blocks;
    int64_t cap;
    int32_t* ids;
    sycl::local_accessor<uint32_t, 1> s_keys;
    sycl::local_accessor<int, 2> hist;
    sycl::local_accessor<int, 1> s_gt;
    sycl::local_accessor<int, 1> s_eq;
    sycl::local_accessor<int, 1> s_sg;
    sycl::local_accessor<int, 1> s_digit_above;

    [[sycl::reqd_work_group_size(kT), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(kSg))]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (STRATA_DEVICE_NOT_INTEL) {
            (void) it;
        } else {
            const auto grp = it.get_group();
            const sycl::sub_group sg = it.get_sub_group();
            const int64_t qi = int64_t(it.get_group(0));
            const int32_t* st = steps + qi * kStepCount;
            const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
            int32_t* out = ids + qi * cap;
            const int t = int(it.get_local_id(0));
            const int lane = int(sg.get_local_linear_id());
            const int warp = int(sg.get_group_linear_id());
            if (n_kv <= width) {
                for (int64_t j = t; j < n_kv; j += kT) out[j] = int32_t(j);
                return;
            }
            const float* sc = scores + qi * max_blocks;
            const int64_t nb = (n_bid + 1 <= MaxBlocks) ? (n_bid + 1) : MaxBlocks;
            auto weight = [&](int64_t b) -> int { return b < n_bid ? BlockSize : int(n_kv - n_bid * BlockSize); };
            uint32_t my_min = 0xFFFFFFFFu;
            uint32_t my_max = 0u;
            for (int64_t b = t; b < nb; b += kT) {
                const uint32_t k = order_key(sc[b]);
                s_keys[b] = k;
                if (weight(b) > 0) {
                    if (k < my_min) my_min = k;
                    if (k > my_max) my_max = k;
                }
            }
            const uint32_t min_k = sycl::reduce_over_group(grp, my_min, sycl::minimum<uint32_t>());
            const uint32_t max_k = sycl::reduce_over_group(grp, my_max, sycl::maximum<uint32_t>());
            sycl::group_barrier(grp);

            const int hbank = warp & (kHistBanks - 1);
            uint32_t prefix = 0;
            int above = 0;
            for (int shift = 24; shift >= 0; shift -= 8) {
                if (((min_k ^ max_k) >> shift) == 0u) {
                    prefix |= (min_k & (0xFFu << shift));
                    continue;
                }
                for (int i = t; i < kHistBanks * 256; i += kT) hist[i >> 8][i & 255] = 0;
                sycl::group_barrier(grp);
                const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
                for (int64_t b = t; b < nb; b += kT) {
                    const int w = weight(b);
                    if (w == 0) continue;
                    const uint32_t k = s_keys[b];
                    if ((k & hi_mask) == (prefix & hi_mask))
                        local_atomic(hist[hbank][(k >> shift) & 255]).fetch_add(w);
                }
                sycl::group_barrier(grp);
                int v = 0;
                const int bin = 255 - t;
#pragma unroll
                for (int bk = 0; bk < kHistBanks; ++bk) v += hist[bk][bin];
                const int sg_inc = sycl::inclusive_scan_over_group(sg, v, sycl::plus<int>());
                if (lane == kSg - 1) s_sg[warp] = sg_inc;
                sycl::group_barrier(grp);
                if (warp == 0) {
                    const int sv = s_sg[lane];
                    s_sg[lane] = sycl::inclusive_scan_over_group(sg, sv, sycl::plus<int>());
                }
                sycl::group_barrier(grp);
                const int incl = sg_inc + (warp > 0 ? s_sg[warp - 1] : 0);
                const int excl = incl - v;
                if (t < 255) {
                    if (above + excl < width && above + incl >= width) {
                        s_digit_above[0] = 255 - t;
                        s_digit_above[1] = above + excl;
                    }
                } else if (above + excl < width) {
                    s_digit_above[0] = 0;
                    s_digit_above[1] = above + excl;
                }
                sycl::group_barrier(grp);
                prefix |= uint32_t(s_digit_above[0]) << shift;
                above = s_digit_above[1];
                sycl::group_barrier(grp);
            }

            const uint32_t thr = prefix;
            const int eq_budget = int(width - above);
            const int64_t per = (nb + kT - 1) / kT;
            const int64_t w0 = int64_t(warp) * kSg * per;
            int gt = 0, eq = 0;
            for (int64_t i = 0; i < per; ++i) {
                const int64_t b = w0 + i * kSg + lane;
                if (b >= nb) break;
                const int w = weight(b);
                if (!w) continue;
                const uint32_t k = s_keys[b];
                if (k > thr) gt += w;
                else if (k == thr) eq += w;
            }
            gt = sycl::reduce_over_group(sg, gt, sycl::plus<int>());
            eq = sycl::reduce_over_group(sg, eq, sycl::plus<int>());
            if (lane == 0) {
                s_gt[warp] = gt;
                s_eq[warp] = eq;
            }
            sycl::group_barrier(grp);
            if (t == 0) {
                int eb = 0, sb = 0;
                for (int w2 = 0; w2 < kWarps; ++w2) {
                    const int g2 = s_gt[w2], e2 = s_eq[w2];
                    const int take = eq_budget - eb < 0 ? 0 : (eq_budget - eb > e2 ? e2 : eq_budget - eb);
                    s_gt[w2] = sb;
                    s_eq[w2] = eb;
                    sb += g2 + take;
                    eb += e2;
                }
            }
            sycl::group_barrier(grp);
            int run_sel = s_gt[warp], run_eq = s_eq[warp];
            for (int64_t i = 0; i < per && w0 + i * kSg < nb; ++i) {
                const int64_t b = w0 + i * kSg + lane;
                const int w = b < nb ? weight(b) : 0;
                const uint32_t k = w ? s_keys[b] : 0u;
                const int my_gt = (w && k > thr) ? w : 0, my_eq = (w && k == thr) ? w : 0;
                if (!sycl::any_of_group(sg, (my_gt | my_eq) != 0)) continue;
                const int pe = sycl::inclusive_scan_over_group(sg, my_eq, sycl::plus<int>());
                const int left = eq_budget - (run_eq + pe - my_eq);
                const int take = left < 0 ? 0 : (left > my_eq ? my_eq : left);
                const int my_sel = my_gt + take;
                const int ps = sycl::inclusive_scan_over_group(sg, my_sel, sycl::plus<int>());
                int32_t* dst = out + run_sel + ps - my_sel;
                for (int c = 0; c < my_sel; ++c) dst[c] = int32_t(b * BlockSize + c);
                run_eq += sycl::group_broadcast(sg, pe, kSg - 1);
                run_sel += sycl::group_broadcast(sg, ps, kSg - 1);
            }
        }
    }
};

template <int BlockSize, int MaxBlocks>
sycl::event launch_topk_slm_sg16(sycl::queue& q, const float* scores, const int32_t* steps, int64_t nq,
                                 int64_t max_blocks, int64_t cap, int32_t* ids) {
    using Body = TopkSlmSg16Body<BlockSize, MaxBlocks>;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> s_keys(sycl::range<1>(MaxBlocks), h);
        sycl::local_accessor<int, 2> hist(sycl::range<2>(Body::kHistBanks, 256), h);
        sycl::local_accessor<int, 1> s_gt(sycl::range<1>(Body::kWarps), h);
        sycl::local_accessor<int, 1> s_eq(sycl::range<1>(Body::kWarps), h);
        sycl::local_accessor<int, 1> s_sg(sycl::range<1>(Body::kWarps), h);
        sycl::local_accessor<int, 1> s_digit_above(sycl::range<1>(2), h);
        h.parallel_for<TopkSlmSg16Kernel<BlockSize, MaxBlocks>>(
            sycl::nd_range<1>(size_t(nq) * Body::kT, Body::kT),
            Body{scores, steps, max_blocks, cap, ids, s_keys, hist, s_gt, s_eq, s_sg, s_digit_above});
    });
}

// One-read sampled exact top-k for long contexts beyond the register-cached limit (upstream #2093): samples 1/ts of
// blocks to compute a conservative lower bound, filters all blocks in a single global pass into local memory, and
// runs exact radix selection + ascending emit. Sets fail[qi]=1 on overflow/underflow so a masked wide pass guarantees
// bit-identical IDs with zero host sync.
template <int BlockSize, bool Bf16Sc = false>
sycl::event launch_topk_sample(sycl::queue& q, const std::conditional_t<Bf16Sc, uint16_t, float>* scores,
                               const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap, int32_t* ids,
                               int32_t* fail) {
    // 8 histogram banks for BF16 (32 KiB total SLM) halve SLM atomic contention on tied/zero ReLU scores;
    // FP32 keeps 4 banks (36 KiB total SLM) to stay well within 48 KiB SLM across all GPU vendors.
    constexpr int kHistBanks = Bf16Sc ? 8 : 4;
    constexpr int kShiftStart = Bf16Sc ? 8 : 24;
    constexpr int kSampleShiftEnd = Bf16Sc ? 0 : 16;
    using ScoreT = std::conditional_t<Bf16Sc, uint16_t, float>;
    using KeyT = std::conditional_t<Bf16Sc, uint16_t, uint32_t>;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<KeyT, 1> s_key(sycl::range<1>(TS_CAP), h);
        sycl::local_accessor<int32_t, 1> s_idx(sycl::range<1>(TS_CAP), h);
        sycl::local_accessor<int, 2> hist(sycl::range<2>(kHistBanks, 256), h);
        sycl::local_accessor<int, 1> s_meta(sycl::range<1>(4), h);   // [0]=cnt, [1]=cells, [2]=digit, [3]=above
        h.parallel_for<TopkSampleKernel<BlockSize, Bf16Sc>>(
            sycl::nd_range<1>(size_t(nq) * TS_T, TS_T),
            [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(TS_T), sycl::reqd_sub_group_size(WARP)]] {
                const auto grp = it.get_group();
                const int64_t qi = int64_t(it.get_group(0));
                const int32_t* st = steps + qi * kStepCount;
                const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
                int32_t* out = ids + qi * cap;
                const int t = int(it.get_local_id(0));
                const int hbank = (t >> 5) & (kHistBanks - 1);
                if (n_kv <= width) {
                    if (t == 0) fail[qi] = 0;
                    for (int64_t j = t; j < n_kv; j += TS_T) out[j] = int32_t(j);
                    return;
                }
                const ScoreT* sc = scores + qi * max_blocks;
                auto load_key = [&](int64_t b) -> uint32_t {
                    if constexpr (Bf16Sc) return order_key_bf16(sc[b]);
                    else return order_key(sc[b]);
                };
                const int64_t nb = n_bid + 1;
                auto weight = [&](int64_t b) -> int { return b < n_bid ? BlockSize : int(n_kv - n_bid * BlockSize); };
                int ts = TS_STRIDE;
                constexpr int TS_SAMPLE_CAP = 2048;
                while (ts < TS_STRIDE_MAX && nb > (int64_t) TS_SAMPLE_CAP * ts) ts <<= 1;
                // Sample contiguous 8-block chunks spaced by 8*ts: coalesced DRAM reads with low variance (fail=0).
                const int64_t chunk_stride = 8ll * (int64_t) ts;
                const int64_t n_chunks = (nb + chunk_stride - 1) / chunk_stride;
                const int ns = (int) (n_chunks * 8ll);
                if (ns > TS_CAP) {
                    if (t == 0) fail[qi] = 1;
                    return;
                }
                if constexpr (Bf16Sc) {
                    if ((reinterpret_cast<uintptr_t>(sc) & 15u) == 0u) {
                        for (int c = t; c < int(n_chunks); c += TS_T) {
                            const int64_t b0 = int64_t(c) * chunk_stride;
                            if (b0 + 8 <= n_bid) {
                                const sycl::uint4 raw = *reinterpret_cast<const sycl::uint4*>(sc + b0);
                                s_key[c * 8 + 0] = static_cast<uint16_t>(order_key_bf16(uint16_t(raw.x() & 0xFFFFu)));
                                s_key[c * 8 + 1] = static_cast<uint16_t>(order_key_bf16(uint16_t(raw.x() >> 16)));
                                s_key[c * 8 + 2] = static_cast<uint16_t>(order_key_bf16(uint16_t(raw.y() & 0xFFFFu)));
                                s_key[c * 8 + 3] = static_cast<uint16_t>(order_key_bf16(uint16_t(raw.y() >> 16)));
                                s_key[c * 8 + 4] = static_cast<uint16_t>(order_key_bf16(uint16_t(raw.z() & 0xFFFFu)));
                                s_key[c * 8 + 5] = static_cast<uint16_t>(order_key_bf16(uint16_t(raw.z() >> 16)));
                                s_key[c * 8 + 6] = static_cast<uint16_t>(order_key_bf16(uint16_t(raw.w() & 0xFFFFu)));
                                s_key[c * 8 + 7] = static_cast<uint16_t>(order_key_bf16(uint16_t(raw.w() >> 16)));
                            } else {
                                for (int j = 0; j < 8; ++j) {
                                    const int64_t b = b0 + j;
                                    s_key[c * 8 + j] = static_cast<KeyT>((b < nb && weight(b)) ? load_key(b) : 0u);
                                }
                            }
                        }
                    } else {
                        for (int i = t; i < ns; i += TS_T) {
                            const int64_t b = (int64_t) (i >> 3) * chunk_stride + (int64_t) (i & 7);
                            s_key[i] = static_cast<KeyT>((b < nb && weight(b)) ? load_key(b) : 0u);
                        }
                    }
                } else {
                    for (int i = t; i < ns; i += TS_T) {
                        const int64_t b = (int64_t) (i >> 3) * chunk_stride + (int64_t) (i & 7);
                        s_key[i] = static_cast<KeyT>((b < nb && weight(b)) ? load_key(b) : 0u);
                    }
                }
                const int64_t step_b = (int64_t) BlockSize * (int64_t) ts;
                const int ks_want = (int) (2 * ((width + step_b - 1) / step_b) + 16);
                const int need = ks_want < ns ? ks_want : ns;
                uint32_t prefix = 0;
                int above = 0;
                auto s_da = [&](int idx) -> int& { return s_meta[2 + idx]; };
                sycl::group_barrier(grp);
                // Top 16 bits (exact for BF16, conservative floor for FP32) find lb in 2 radix passes.
                for (int shift = kShiftStart; shift >= kSampleShiftEnd; shift -= 8) {
                    for (int i = t; i < kHistBanks * 256; i += TS_T) hist[i >> 8][i & 255] = 0;
                    sycl::group_barrier(grp);
                    const uint32_t hi_mask = shift == kShiftStart ? 0u : (0xffffffffu << (shift + 8));
                    for (int i = t; i < ns; i += TS_T) {
                        const uint32_t k = static_cast<uint32_t>(s_key[i]);
                        if ((k & hi_mask) == (prefix & hi_mask))
                            local_atomic(hist[hbank][(k >> shift) & 255]).fetch_add(1);
                    }
                    sycl::group_barrier(grp);
                    int v = 0;
                    if (t < 256) {
                        const int bin = 255 - t;
#pragma unroll
                        for (int bk = 0; bk < kHistBanks; ++bk) v += hist[bk][bin];
                    }
                    const int incl = sycl::inclusive_scan_over_group(grp, v, sycl::plus<int>());
                    const int excl = incl - v;
                    if (t < 255) {
                        if (above + excl < need && above + incl >= need) { s_da(0) = 255 - t; s_da(1) = above + excl; }
                    } else if (t == 255 && above + excl < need) {
                        s_da(0) = 0; s_da(1) = above + excl;
                    }
                    sycl::group_barrier(grp);
                    prefix |= uint32_t(s_da(0)) << shift;
                    above = s_da(1);
                    sycl::group_barrier(grp);
                }
                const uint32_t lb = prefix;
                const sycl::sub_group sg = it.get_sub_group();
                const int lane = int(sg.get_local_linear_id());
                int my_gt_cells = 0;
                int my_eq_cells = 0;
                int base = 0;
                int64_t tail_start = 0;
                // Work-group ordered single-pass filter: each iteration scans contiguous blocks in strict ascending
                // thread order and compacts via group exclusive_scan, keeping s_idx[0..n-1] strictly sorted and
                // eliminating the bitonic sort completely in the common tot_gt >= width path.
                if constexpr (Bf16Sc) {
                    if (((reinterpret_cast<uintptr_t>(sc) & 15u) == 0u) && n_bid >= 8) {
                        const int64_t nb_v8 = n_bid >> 3;
                        constexpr int kUnroll = 2;
                        constexpr int64_t kStep = int64_t(TS_T) * kUnroll;
                        for (int64_t v0 = 0; v0 < nb_v8; v0 += kStep) {
                            uint32_t gt_mask[kUnroll];
                            uint32_t k8[kUnroll][8];
                            int my_cnt = 0;
#pragma unroll
                            for (int u = 0; u < kUnroll; ++u) {
                                const int64_t v = v0 + int64_t(t) * kUnroll + u;
                                uint32_t gm = 0u;
                                if (v < nb_v8) {
                                    const sycl::uint4 raw = *reinterpret_cast<const sycl::uint4*>(sc + v * 8);
                                    const uint32_t w0 = raw.x(), w1 = raw.y(), w2 = raw.z(), w3 = raw.w();
                                    const uint16_t h8[8] = {
                                        uint16_t(w0 & 0xFFFFu), uint16_t(w0 >> 16),
                                        uint16_t(w1 & 0xFFFFu), uint16_t(w1 >> 16),
                                        uint16_t(w2 & 0xFFFFu), uint16_t(w2 >> 16),
                                        uint16_t(w3 & 0xFFFFu), uint16_t(w3 >> 16),
                                    };
                                    int eq_c = 0;
#pragma unroll
                                    for (int j = 0; j < 8; ++j) {
                                        const uint32_t kj = order_key_bf16(h8[j]);
                                        k8[u][j] = kj;
                                        if (kj > lb) gm |= (1u << j);
                                        else if (kj == lb) ++eq_c;
                                    }
                                    my_eq_cells += eq_c * BlockSize;
                                }
                                gt_mask[u] = gm;
                                my_cnt += static_cast<int>(sycl::popcount(gm));
                            }
                            const int off = sycl::exclusive_scan_over_group(grp, my_cnt, sycl::plus<int>());
                            const int step_tot = sycl::group_broadcast(grp, off + my_cnt, TS_T - 1);
                            if (my_cnt > 0) {
                                int pos = base + off;
                                my_gt_cells += my_cnt * BlockSize;
#pragma unroll
                                for (int u = 0; u < kUnroll; ++u) {
                                    const uint32_t gm = gt_mask[u];
                                    if (gm != 0u) {
                                        const int64_t b0 = (v0 + int64_t(t) * kUnroll + u) * 8;
#pragma unroll
                                        for (int j = 0; j < 8; ++j) {
                                            if (gm & (1u << j)) {
                                                if (pos < TS_CAP) {
                                                    s_key[pos] = static_cast<KeyT>(k8[u][j]);
                                                    s_idx[pos] = int32_t(b0 + j);
                                                }
                                                ++pos;
                                            }
                                        }
                                    }
                                }
                            }
                            base += step_tot;
                        }
                        tail_start = nb_v8 * 8;
                    }
                }
                for (int64_t b0 = tail_start; b0 < nb; b0 += TS_T) {
                    const int64_t b = b0 + t;
                    int w = 0;
                    uint32_t k = 0u;
                    bool gt = false;
                    if (b < nb) {
                        w = weight(b);
                        if (w != 0) {
                            k = load_key(b);
                            gt = (k > lb);
                            if (k == lb) my_eq_cells += w;
                        }
                    }
                    const int my_cnt = gt ? 1 : 0;
                    const int off = sycl::exclusive_scan_over_group(grp, my_cnt, sycl::plus<int>());
                    const int step_tot = sycl::group_broadcast(grp, off + my_cnt, TS_T - 1);
                    if (gt) {
                        const int pos = base + off;
                        if (pos < TS_CAP) {
                            s_key[pos] = static_cast<KeyT>(k);
                            s_idx[pos] = int32_t(b);
                        }
                        my_gt_cells += w;
                    }
                    base += step_tot;
                }
                sycl::group_barrier(grp);
                const int tot_gt = sycl::reduce_over_group(grp, my_gt_cells, sycl::plus<int>());
                const int tot_eq = sycl::reduce_over_group(grp, my_eq_cells, sycl::plus<int>());
                int n = base;
                if (n > TS_CAP || tot_gt + tot_eq < width) {
                    if (t == 0) fail[qi] = 1;
                    return;
                }
                if (t == 0) fail[qi] = 0;
                uint32_t thr = 0;
                int eq_budget = 0;
                bool need_sort = false;
                if (tot_gt < width) {
                    // Exact tie-overflow immunity (e.g. lb == 0.0f ReLU ties): true threshold is lb, so collect only the
                    // lowest-index blocks with k == lb until eq_budget is met, avoiding TS_CAP overflow and TopkWide.
                    need_sort = true;
                    thr = lb;
                    eq_budget = int(width - tot_gt);
                    int need_cells = eq_budget;
                    for (int64_t b0 = 0; b0 < nb && need_cells > 0; b0 += TS_T) {
                        const int64_t b = b0 + t;
                        int w = 0;
                        bool is_eq = false;
                        if (b < nb) {
                            w = weight(b);
                            if (w != 0 && load_key(b) == lb) is_eq = true;
                        }
                        const int cw = is_eq ? w : 0;
                        const int cw_excl = sycl::exclusive_scan_over_group(grp, cw, sycl::plus<int>());
                        const bool take = is_eq && (cw_excl < need_cells);
                        const int p_take = take ? 1 : 0;
                        const int pos_off = sycl::exclusive_scan_over_group(grp, p_take, sycl::plus<int>());
                        const int blk_taken = sycl::reduce_over_group(grp, p_take, sycl::plus<int>());
                        const int cells_taken = sycl::reduce_over_group(grp, take ? w : 0, sycl::plus<int>());
                        if (n + blk_taken > TS_CAP) {
                            if (t == 0) fail[qi] = 1;
                            return;
                        }
                        if (take) {
                            s_key[n + pos_off] = static_cast<KeyT>(lb);
                            s_idx[n + pos_off] = int32_t(b);
                        }
                        n += blk_taken;
                        need_cells -= cells_taken;
                    }
                    sycl::group_barrier(grp);
                } else {
                    prefix = 0;
                    above = 0;
                    for (int shift = kShiftStart; shift >= 0; shift -= 8) {
                        for (int i = t; i < kHistBanks * 256; i += TS_T) hist[i >> 8][i & 255] = 0;
                        sycl::group_barrier(grp);
                        const uint32_t hi_mask = shift == kShiftStart ? 0u : (0xffffffffu << (shift + 8));
                        for (int i = t; i < n; i += TS_T) {
                            const uint32_t k = static_cast<uint32_t>(s_key[i]);
                            if ((k & hi_mask) == (prefix & hi_mask))
                                local_atomic(hist[hbank][(k >> shift) & 255]).fetch_add(weight(s_idx[i]));
                        }
                        sycl::group_barrier(grp);
                        int v = 0;
                        if (t < 256) {
                            const int bin = 255 - t;
#pragma unroll
                            for (int bk = 0; bk < kHistBanks; ++bk) v += hist[bk][bin];
                        }
                        const int incl = sycl::inclusive_scan_over_group(grp, v, sycl::plus<int>());
                        const int excl = incl - v;
                        if (t < 255) {
                            if (above + excl < width && above + incl >= width) { s_da(0) = 255 - t; s_da(1) = above + excl; }
                        } else if (t == 255 && above + excl < width) {
                            s_da(0) = 0; s_da(1) = above + excl;
                        }
                        sycl::group_barrier(grp);
                        prefix |= uint32_t(s_da(0)) << shift;
                        above = s_da(1);
                        sycl::group_barrier(grp);
                    }
                    thr = prefix;
                    eq_budget = int(width - above);
                }
                constexpr int PER = TS_CAP / TS_T;
                int nc = n;
                if (need_sort) {
                    // Rare tie-overflow path (tot_gt < width): appended k==lb blocks must be merged in ascending s_idx
                    // order with the already-ascending k>lb blocks via hybrid warp-bitonic sort.
                    uint32_t rk[PER];
                    int32_t ri[PER];
                    int my_pass = 0;
#pragma unroll
                    for (int r = 0; r < PER; ++r) {
                        const int i = t * PER + r;
                        if (i < n) {
                            const uint32_t kv = static_cast<uint32_t>(s_key[i]);
                            const int32_t iv = s_idx[i];
                            rk[r] = kv;
                            ri[r] = iv;
                            if (kv >= thr) ++my_pass;
                        } else {
                            rk[r] = 0u;
                            ri[r] = 0x7fffffff;
                        }
                    }
                    int pass_base = sycl::exclusive_scan_over_group(grp, my_pass, sycl::plus<int>());
                    if (t == TS_T - 1) s_meta[0] = pass_base + my_pass;
                    sycl::group_barrier(grp);
#pragma unroll
                    for (int r = 0; r < PER; ++r) {
                        const int i = t * PER + r;
                        if (i < n && rk[r] >= thr) {
                            s_key[pass_base] = static_cast<KeyT>(rk[r]);
                            s_idx[pass_base] = ri[r];
                            ++pass_base;
                        }
                    }
                    sycl::group_barrier(grp);
                    nc = s_meta[0];
                    int n2 = 1;
                    while (n2 < nc) n2 <<= 1;
                    if (n2 < WARP) n2 = WARP;
                    for (int i = nc + t; i < n2; i += TS_T) { s_idx[i] = 0x7fffffff; s_key[i] = static_cast<KeyT>(0u); }
                    sycl::group_barrier(grp);
                    for (int b0 = 0; b0 < n2; b0 += TS_T) {
                        const int idx = b0 + t;
                        int my_idx = s_idx[idx];
                        uint32_t my_key = static_cast<uint32_t>(s_key[idx]);
                        for (int kk = 2; kk <= WARP; kk <<= 1) {
                            for (int j = kk >> 1; j > 0; j >>= 1) {
                                const int p_idx = strata_shfl_xor(sg, my_idx, j);
                                const uint32_t p_key = strata_shfl_xor(sg, my_key, j);
                                const bool hi = (lane & j) != 0;
                                const bool up = ((idx & kk) == 0);
                                if (my_idx != p_idx && ((my_idx > p_idx) == (up ^ hi))) {
                                    my_idx = p_idx;
                                    my_key = p_key;
                                }
                            }
                        }
                        s_idx[idx] = my_idx;
                        s_key[idx] = static_cast<KeyT>(my_key);
                    }
                    sycl::group_barrier(grp);
                    for (int kk = WARP << 1; kk <= n2; kk <<= 1) {
                        for (int j = kk >> 1; j >= WARP; j >>= 1) {
                            for (int i = t; i < n2; i += TS_T) {
                                const int p = i ^ j;
                                if (p > i) {
                                    const bool up = (i & kk) == 0;
                                    const int a = s_idx[i], b = s_idx[p];
                                    if ((a > b) == up) {
                                        s_idx[i] = b; s_idx[p] = a;
                                        const KeyT ka = s_key[i]; s_key[i] = s_key[p]; s_key[p] = ka;
                                    }
                                }
                            }
                            sycl::group_barrier(grp);
                        }
                        for (int b0 = 0; b0 < n2; b0 += TS_T) {
                            const int idx = b0 + t;
                            int my_idx = s_idx[idx];
                            uint32_t my_key = static_cast<uint32_t>(s_key[idx]);
                            for (int j = WARP >> 1; j > 0; j >>= 1) {
                                const int p_idx = strata_shfl_xor(sg, my_idx, j);
                                const uint32_t p_key = strata_shfl_xor(sg, my_key, j);
                                const bool hi = (lane & j) != 0;
                                const bool up = ((idx & kk) == 0);
                                if (my_idx != p_idx && ((my_idx > p_idx) == (up ^ hi))) {
                                    my_idx = p_idx;
                                    my_key = p_key;
                                }
                            }
                            s_idx[idx] = my_idx;
                            s_key[idx] = static_cast<KeyT>(my_key);
                        }
                        sycl::group_barrier(grp);
                    }
                }
                if (nc <= TS_T) {
                    const int w = t < nc ? weight(s_idx[t]) : 0;
                    const uint32_t k = t < nc ? static_cast<uint32_t>(s_key[t]) : 0u;
                    const int gtc0 = (t < nc && k > thr) ? w : 0;
                    const int eqc0 = (t < nc && k == thr) ? w : 0;
                    const int eq_before = sycl::exclusive_scan_over_group(grp, eqc0, sycl::plus<int>());
                    const int left = eq_budget - eq_before;
                    const int take = left < 0 ? 0 : (left > eqc0 ? eqc0 : left);
                    const int sel0 = gtc0 + take;
                    const int pos0 = sycl::exclusive_scan_over_group(grp, sel0, sycl::plus<int>());
                    if (sel0 > 0) {
                        const int64_t b = s_idx[t];
                        for (int c = 0; c < sel0; ++c) out[pos0 + c] = int32_t(b * BlockSize + c);
                    }
                } else {
                    const int per_n = (nc + TS_T - 1) / TS_T;
                    const int i0 = t * per_n;
                    int eqc[PER], gtc[PER];
                    int my_eq = 0;
                    for (int r = 0; r < per_n; ++r) {
                        const int i = i0 + r;
                        const int w = i < nc ? weight(s_idx[i]) : 0;
                        const uint32_t k = static_cast<uint32_t>(s_key[i < nc ? i : 0]);
                        gtc[r] = (i < nc && k > thr) ? w : 0;
                        eqc[r] = (i < nc && k == thr) ? w : 0;
                        my_eq += eqc[r];
                    }
                    int eq_before = sycl::exclusive_scan_over_group(grp, my_eq, sycl::plus<int>());
                    int sel[PER], my_sel = 0;
                    for (int r = 0; r < per_n; ++r) {
                        const int left = eq_budget - eq_before;
                        const int take = left < 0 ? 0 : (left > eqc[r] ? eqc[r] : left);
                        sel[r] = gtc[r] + take;
                        my_sel += sel[r];
                        eq_before += eqc[r];
                    }
                    int pos = sycl::exclusive_scan_over_group(grp, my_sel, sycl::plus<int>());
                    for (int r = 0; r < per_n; ++r) {
                        const int i = i0 + r;
                        if (sel[r] > 0) {
                            const int64_t b = s_idx[i];
                            for (int c = 0; c < sel[r]; ++c) out[pos + c] = int32_t(b * BlockSize + c);
                        }
                        pos += sel[r];
                    }
                }
            });
    });
}

int32_t* topk_fail_buf(sycl::queue& q, size_t nq) {
    struct Slot { int32_t* ptr = nullptr; size_t cap = 0; };
    static std::mutex mu;
    static std::unordered_map<sycl::device, Slot> bufs;
    std::lock_guard<std::mutex> lock(mu);
    Slot& s = bufs[q.get_device()];
    if (s.cap < nq) {
        if (s.ptr != nullptr) sycl::free(s.ptr, q);
        const size_t want = std::max<size_t>(nq, 4096);
        s.ptr = sycl::malloc_device<int32_t>(want, q);
        s.cap = s.ptr != nullptr ? want : 0;
    }
    return s.ptr;
}

// Fixed-size per-device scratch for split-WG top-k (kQsaTopkSplitMaxNq queries x kQsaTopkSplitChunks chunks).
// Fixed addresses keep recorded SYCL graphs valid across replays.
struct TopkSplitScratch {
    int32_t* hist = nullptr;      // [MaxNq, Chunks, 256]
    uint32_t* state = nullptr;    // [MaxNq, 2]: (prefix, above)
    int32_t* counts = nullptr;    // [MaxNq, Chunks, 2]: (gt, eq)
    int32_t* plan = nullptr;      // [MaxNq, Chunks, 2]: (out_base, eq_quota)
};

TopkSplitScratch topk_split_scratch(sycl::queue& q) {
    static std::mutex mu;
    static std::unordered_map<sycl::device, TopkSplitScratch> bufs;
    std::lock_guard<std::mutex> lock(mu);
    TopkSplitScratch& s = bufs[q.get_device()];
    if (s.hist == nullptr) {
        const size_t nq = static_cast<size_t>(kQsaTopkSplitMaxNq);
        const size_t ch = static_cast<size_t>(kQsaTopkSplitChunks);
        s.hist = sycl::malloc_device<int32_t>(nq * ch * 256, q);
        s.state = sycl::malloc_device<uint32_t>(nq * 2, q);
        s.counts = sycl::malloc_device<int32_t>(nq * ch * 2, q);
        s.plan = sycl::malloc_device<int32_t>(nq * ch * 2, q);
        if (!s.hist || !s.state || !s.counts || !s.plan) {
            if (s.hist) sycl::free(s.hist, q);
            if (s.state) sycl::free(s.state, q);
            if (s.counts) sycl::free(s.counts, q);
            if (s.plan) sycl::free(s.plan, q);
            s = {};
        }
    }
    return s;
}

// Bit-exact multi-WG radix top-k for long-context decode/verify (small nq, large max_blocks).
// Splits each query's blocks across kQsaTopkSplitChunks work-groups for parallel radix passes and parallel
// order-preserving emission; output IDs are bit-identical to launch_topk_ref.
template <int BlockSize>
sycl::event launch_topk_split(sycl::queue& q, const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks,
                              int64_t cap, int32_t* ids, const TopkSplitScratch& ws) {
    constexpr int kC = kQsaTopkSplitChunks;
    constexpr int kT = TOPK_T;   // 256
    const size_t split_groups = static_cast<size_t>(nq) * static_cast<size_t>(kC);

    // Four radix passes (MSB -> LSB), each split across kC work-groups per query.
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<int, 1> lhist(sycl::range<1>(256), h);
            h.parallel_for(sycl::nd_range<1>(split_groups * kT, kT),
                           [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(kT)]] {
                const auto grp = it.get_group();
                const int64_t wg = static_cast<int64_t>(it.get_group(0));
                const int64_t qi = wg / kC;
                const int c = static_cast<int>(wg % kC);
                const int t = static_cast<int>(it.get_local_id(0));
                const int32_t* st = steps + qi * kStepCount;
                const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
                if (n_kv <= width) return;
                lhist[t] = 0;
                sycl::group_barrier(grp);
                const uint32_t prefix = pass == 0 ? 0u : ws.state[qi * 2 + 0];
                const int64_t nb = n_bid + 1;
                const int64_t c_per = (nb + kC - 1) / kC;
                const int64_t cb0 = static_cast<int64_t>(c) * c_per;
                const int64_t cb1 = (cb0 + c_per < nb) ? (cb0 + c_per) : nb;
                const float* sc = scores + qi * max_blocks;
                for (int64_t b = cb0 + t; b < cb1; b += kT) {
                    const int w = b < n_bid ? BlockSize : static_cast<int>(n_kv - n_bid * BlockSize);
                    if (w == 0) continue;
                    const uint32_t k = order_key(sc[b]);
                    if ((k & hi_mask) == (prefix & hi_mask)) local_atomic(lhist[(k >> shift) & 255]).fetch_add(w);
                }
                sycl::group_barrier(grp);
                ws.hist[(qi * kC + c) * 256 + t] = lhist[t];
            });
        });
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<int, 1> s_digit_above(sycl::range<1>(2), h);
            h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(nq) * kT, kT),
                           [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(kT)]] {
                const auto grp = it.get_group();
                const int64_t qi = static_cast<int64_t>(it.get_group(0));
                const int t = static_cast<int>(it.get_local_id(0));
                const int32_t* st = steps + qi * kStepCount;
                const int64_t n_kv = st[kStepNKv], width = st[kStepWidth];
                if (n_kv <= width) return;
                const uint32_t prev_prefix = pass == 0 ? 0u : ws.state[qi * 2 + 0];
                const int prev_above = pass == 0 ? 0 : static_cast<int>(ws.state[qi * 2 + 1]);
                const int bin = 255 - t;
                int sum = 0;
                for (int c = 0; c < kC; ++c) sum += ws.hist[(qi * kC + c) * 256 + bin];
                pick_digit(grp, t, sum, prev_above, width, s_digit_above);
                if (t == 0) {
                    ws.state[qi * 2 + 0] = prev_prefix | (static_cast<uint32_t>(s_digit_above[0]) << shift);
                    ws.state[qi * 2 + 1] = static_cast<uint32_t>(s_digit_above[1]);
                }
            });
        });
    }

    // Count per-chunk (gt, eq) cells; also emit identity directly when n_kv <= width.
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(split_groups * kT, kT),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(kT)]] {
            const auto grp = it.get_group();
            const int64_t wg = static_cast<int64_t>(it.get_group(0));
            const int64_t qi = wg / kC;
            const int c = static_cast<int>(wg % kC);
            const int t = static_cast<int>(it.get_local_id(0));
            const int32_t* st = steps + qi * kStepCount;
            const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
            if (n_kv <= width) {
                int32_t* out = ids + qi * cap;
                for (int64_t j = static_cast<int64_t>(c) * kT + t; j < n_kv; j += static_cast<int64_t>(kC) * kT)
                    out[j] = static_cast<int32_t>(j);
                return;
            }
            const uint32_t thr = ws.state[qi * 2 + 0];
            const int64_t nb = n_bid + 1;
            const int64_t c_per = (nb + kC - 1) / kC;
            const int64_t cb0 = static_cast<int64_t>(c) * c_per;
            const int64_t cb1 = (cb0 + c_per < nb) ? (cb0 + c_per) : nb;
            const float* sc = scores + qi * max_blocks;
            int gt = 0, eq = 0;
            for (int64_t b = cb0 + t; b < cb1; b += kT) {
                const int w = b < n_bid ? BlockSize : static_cast<int>(n_kv - n_bid * BlockSize);
                if (w == 0) continue;
                const uint32_t k = order_key(sc[b]);
                if (k > thr) gt += w;
                else if (k == thr) eq += w;
            }
            const int gt_sum = sycl::reduce_over_group(grp, gt, sycl::plus<int>());
            const int eq_sum = sycl::reduce_over_group(grp, eq, sycl::plus<int>());
            if (t == 0) {
                ws.counts[(qi * kC + c) * 2 + 0] = gt_sum;
                ws.counts[(qi * kC + c) * 2 + 1] = eq_sum;
            }
        });
    });

    // Prefix-plan per-chunk output base and tie quota.
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(nq) * WARP, WARP),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(WARP)]] {
            const auto grp = it.get_group();
            const int64_t qi = static_cast<int64_t>(it.get_group(0));
            const int c = static_cast<int>(it.get_local_id(0));
            const int32_t* st = steps + qi * kStepCount;
            const int64_t n_kv = st[kStepNKv], width = st[kStepWidth];
            if (n_kv <= width) return;
            const int eq_budget = static_cast<int>(width) - static_cast<int>(ws.state[qi * 2 + 1]);
            const int gt_c = c < kC ? ws.counts[(qi * kC + c) * 2 + 0] : 0;
            const int eq_c = c < kC ? ws.counts[(qi * kC + c) * 2 + 1] : 0;
            const int gt_before = sycl::exclusive_scan_over_group(grp, gt_c, sycl::plus<int>());
            const int eq_before = sycl::exclusive_scan_over_group(grp, eq_c, sycl::plus<int>());
            if (c < kC) {
                const int eq_used_before = eq_before < eq_budget ? eq_before : eq_budget;
                int eq_rem = eq_budget - eq_before;
                if (eq_rem < 0) eq_rem = 0;
                const int eq_quota = eq_c < eq_rem ? eq_c : eq_rem;
                ws.plan[(qi * kC + c) * 2 + 0] = gt_before + eq_used_before;
                ws.plan[(qi * kC + c) * 2 + 1] = eq_quota;
            }
        });
    });

    // Parallel order-preserving emission per chunk.
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(split_groups * kT, kT),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(kT)]] {
            const auto grp = it.get_group();
            const int64_t wg = static_cast<int64_t>(it.get_group(0));
            const int64_t qi = wg / kC;
            const int c = static_cast<int>(wg % kC);
            const int t = static_cast<int>(it.get_local_id(0));
            const int32_t* st = steps + qi * kStepCount;
            const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
            if (n_kv <= width) return;
            const uint32_t thr = ws.state[qi * 2 + 0];
            const int chunk_base = ws.plan[(qi * kC + c) * 2 + 0];
            const int chunk_eq_quota = ws.plan[(qi * kC + c) * 2 + 1];
            const int64_t nb = n_bid + 1;
            const int64_t c_per = (nb + kC - 1) / kC;
            const int64_t cb0 = static_cast<int64_t>(c) * c_per;
            const int64_t cb1 = (cb0 + c_per < nb) ? (cb0 + c_per) : nb;
            const int64_t c_len = cb1 > cb0 ? (cb1 - cb0) : 0;
            const int64_t t_per = (c_len + kT - 1) / kT;
            const int64_t b0 = cb0 + static_cast<int64_t>(t) * t_per;
            const int64_t b1 = (b0 + t_per < cb1) ? (b0 + t_per) : cb1;
            const float* sc = scores + qi * max_blocks;
            int gt = 0, eq = 0;
            for (int64_t b = b0; b < b1; ++b) {
                const int w = b < n_bid ? BlockSize : static_cast<int>(n_kv - n_bid * BlockSize);
                if (w == 0) continue;
                const uint32_t k = order_key(sc[b]);
                if (k > thr) gt += w;
                else if (k == thr) eq += w;
            }
            const int eq_before = sycl::exclusive_scan_over_group(grp, eq, sycl::plus<int>());
            int my_eq = chunk_eq_quota - eq_before;
            if (my_eq < 0) my_eq = 0;
            if (my_eq > eq) my_eq = eq;
            const int sel = gt + my_eq;
            int64_t wpos = static_cast<int64_t>(chunk_base) +
                           static_cast<int64_t>(sycl::exclusive_scan_over_group(grp, sel, sycl::plus<int>()));
            int32_t* out = ids + qi * cap;
            int eq_left = my_eq;
            for (int64_t b = b0; b < b1; ++b) {
                const int w = b < n_bid ? BlockSize : static_cast<int>(n_kv - n_bid * BlockSize);
                if (w == 0) continue;
                const uint32_t k = order_key(sc[b]);
                if (k > thr) {
                    for (int j = 0; j < w; ++j) out[wpos++] = static_cast<int32_t>(b * BlockSize + j);
                } else if (k == thr) {
                    for (int j = 0; j < w && eq_left > 0; ++j, --eq_left)
                        out[wpos++] = static_cast<int32_t>(b * BlockSize + j);
                }
            }
        });
    });
}

static constexpr int kTopkFilterWgs = 64;
static constexpr int kTopkWgCap = 1024;
static constexpr int kTopkMultiMaxQ = 8;

struct TopkT1Scratch {
    uint32_t lb;
    int32_t sample_ok;
    int32_t wg_cnt[kTopkFilterWgs];
    int32_t wg_cells[kTopkFilterWgs];
    uint32_t wg_key[kTopkFilterWgs][kTopkWgCap];
    int32_t wg_idx[kTopkFilterWgs][kTopkWgCap];
};

TopkT1Scratch* topk_t1_scratch_buf(sycl::queue& q) {
    static std::mutex mu;
    static std::unordered_map<sycl::device, TopkT1Scratch*> bufs;
    std::lock_guard<std::mutex> lock(mu);
    auto& ptr = bufs[q.get_device()];
    if (ptr == nullptr) {
        ptr = sycl::malloc_device<TopkT1Scratch>(kTopkMultiMaxQ, q.get_device(), q.get_context());
        if (ptr != nullptr) {
            sycl::queue init_q(q.get_context(), q.get_device());
            init_q.memset(ptr, 0, sizeof(TopkT1Scratch) * kTopkMultiMaxQ).wait();
        }
    }
    return ptr;
}

// Three-kernel multi-WG sampled exact top-k for long-context decode (nq = 1..kTopkMultiMaxQ):
// - Kernel 0 (nq WGs x 256 threads): runs ONCE per query to compute the conservative 16-bit lower bound lb from
//   <=2048 strided samples in SLM (or writes the ascending identity when n_eff <= width), avoiding 64-96x redundant
//   sampling histograms across filter work-groups.
// - Kernel 1 (nq x filter_wgs WGs x 256 threads, zero SLM): reads scratch->lb and filters its contiguous [b0, b1)
//   slice in ascending order into its dedicated scratch->wg_* slice with zero global atomics.
// - Kernel 2 (nq WGs x 512 threads): scans and resets wg_cnt[0..filter_wgs-1] to 0, coalesced-loads the pre-sorted WG
//   slices into SLM (already strictly ascending in block index, eliminating compaction and bitonic sort), runs exact
//   4-pass SLM radix threshold + direct ascending emit (or inline 512-thread global radix fallback) + optional tail.
constexpr int kT1HistBanks = 8;
constexpr int kT1HistSlots = 16;
constexpr int kT1FilterT = 256;
constexpr int kT1SampleCap = 2048;

template <int BlockSize, bool WithCurrent>
struct TopkT1SampleKernel {
    const float* scores_all;
    std::conditional_t<WithCurrent, int32_t*, const int32_t*> steps_all;
    int64_t max_blocks;
    int64_t cap;
    int budget;
    int32_t* ids_all;
    TopkT1Scratch* scratch_all;
    sycl::local_accessor<uint32_t, 1> s_key;
    sycl::local_accessor<int, 2> hist;
    sycl::local_accessor<int, 1> s_meta;

    [[sycl::reqd_work_group_size(1, kT1FilterT), sycl::reqd_sub_group_size(WARP)]]
    void operator()(sycl::nd_item<2> it) const {
        const auto grp = it.get_group();
            const int64_t qi = int64_t(it.get_group(0));
            const int t = int(it.get_local_id(1));
            const float* scores = scores_all + qi * max_blocks;
            auto* steps = steps_all + qi * kStepCount;
            int32_t* ids = ids_all + qi * cap;
            TopkT1Scratch* scratch = scratch_all + qi;
            const int hbank = (t >> 5) & (kT1HistBanks - 1);
            const int n_orig = steps[kStepNKv];
            const int64_t n_eff = WithCurrent ? (int64_t) (n_orig - (n_orig % BlockSize)) : (int64_t) n_orig;
            const int64_t width =
                WithCurrent ? (int64_t) (n_eff < budget ? (int) n_eff : budget) : (int64_t) steps[kStepWidth];
            if (n_eff <= width) {
                if (t == 0) scratch->sample_ok = 0;
                for (int64_t j = t; j < n_eff; j += kT1FilterT) ids[j] = int32_t(j);
                if constexpr (WithCurrent) {
                    sycl::group_barrier(grp);
                    if (t == 0) {
                        const int n_all = steps[kStepPos] + 1;
                        int w_out = (int) width;
                        if (n_all != (int) n_eff) {
                            for (int cell = (int) n_eff; cell < n_all; ++cell) ids[w_out++] = cell;
                        } else if (n_all > w_out && w_out > 0 && ids[w_out - 1] != n_all - 1) {
                            for (int cell = n_all - BlockSize; cell < n_all; ++cell) ids[w_out++] = cell;
                        }
                        steps[kStepNKv] = n_all;
                        steps[kStepWidth] = w_out;
                    }
                }
                return;
            }
            const int64_t n_bid = steps[kStepNBid];
            const int64_t nb = n_bid + 1;
            auto weight = [&](int64_t b) -> int { return b < n_bid ? BlockSize : int(n_eff - n_bid * BlockSize); };
            int ts = TS_STRIDE;
            while (ts < TS_STRIDE_MAX && nb > (int64_t) kT1SampleCap * ts) ts <<= 1;
            const int ns = (int) ((nb + ts - 1) / ts);
            if (ns > kT1SampleCap) {
                if (t == 0) scratch->sample_ok = 0;
                return;   // wg_cnt remains 0 -> Kernel 2 takes its inline global radix fallback
            }
            for (int i = t; i < ns; i += kT1FilterT) {
                const int64_t b = (int64_t) i * ts;
                s_key[i] = weight(b) ? (order_key(scores[b]) >> 16) : 0u;
            }
            const int64_t step_b = (int64_t) BlockSize * (int64_t) ts;
            const int ks_want = (int) (2 * ((width + step_b - 1) / step_b) + 16);
            const int need = ks_want < ns ? ks_want : ns;
            uint32_t prefix = 0;
            int above = 0;
            sycl::group_barrier(grp);
            for (int shift = 8; shift >= 0; shift -= 8) {
                for (int i = t; i < kT1HistBanks * 256; i += kT1FilterT) hist[i >> 8][i & 255] = 0;
                sycl::group_barrier(grp);
                const uint32_t hi_mask = shift == 8 ? 0u : 0xff00u;
                for (int i = t; i < ns; i += kT1FilterT) {
                    const uint32_t k = s_key[i];
                    if ((k & hi_mask) == (prefix & hi_mask))
                        local_atomic(hist[hbank][(k >> shift) & 255]).fetch_add(1);
                }
                sycl::group_barrier(grp);
                const int bin = 255 - t;
                int v = 0;
#pragma unroll
                for (int bk = 0; bk < kT1HistBanks; ++bk) v += hist[bk][bin];
                const int incl = sycl::inclusive_scan_over_group(grp, v, sycl::plus<int>());
                const int excl = incl - v;
                if (t < 255) {
                    if (above + excl < need && above + incl >= need) {
                        s_meta[0] = 255 - t;
                        s_meta[1] = above + excl;
                    }
                } else if (above + excl < need) {
                    s_meta[0] = 0;
                    s_meta[1] = above + excl;
                }
                sycl::group_barrier(grp);
                prefix |= uint32_t(s_meta[0]) << shift;
                above = s_meta[1];
                sycl::group_barrier(grp);
            }
            if (t == 0) {
                scratch->lb = prefix << 16;
                scratch->sample_ok = 1;
            }
    }
};

template <int BlockSize, bool WithCurrent>
struct TopkT1FilterKernel {
    const float* scores_all;
    std::conditional_t<WithCurrent, int32_t*, const int32_t*> steps_all;
    int64_t max_blocks;
    TopkT1Scratch* scratch_all;
    int filter_wgs;

    [[sycl::reqd_work_group_size(1, kT1FilterT), sycl::reqd_sub_group_size(WARP)]]
    void operator()(sycl::nd_item<2> it) const {
        const auto grp = it.get_group();
            const int64_t qi = int64_t(it.get_group(0));
            const int wg = int(it.get_group(1));
            const int t = int(it.get_local_id(1));
            TopkT1Scratch* scratch = scratch_all + qi;
            if (scratch->sample_ok == 0) return;
            const uint32_t lb = scratch->lb;
            const float* scores = scores_all + qi * max_blocks;
            auto* steps = steps_all + qi * kStepCount;
            const int n_orig = steps[kStepNKv];
            const int64_t n_eff = WithCurrent ? (int64_t) (n_orig - (n_orig % BlockSize)) : (int64_t) n_orig;
            const int64_t n_bid = steps[kStepNBid];
            const int64_t nb = n_bid + 1;
            auto weight = [&](int64_t b) -> int { return b < n_bid ? BlockSize : int(n_eff - n_bid * BlockSize); };
            const int64_t chunk = (nb + filter_wgs - 1) / filter_wgs;
            const int64_t b0 = (int64_t) wg * chunk;
            const int64_t b1 = (b0 + chunk < nb) ? (b0 + chunk) : nb;
            int local_cnt = 0;
            int local_cells = 0;
            bool local_ovf = false;
            int64_t base_b = b0;
            const bool f4_ok = ((reinterpret_cast<uintptr_t>(scores + b0) & 15u) == 0u);
            if (f4_ok) {
                // All blocks strictly below n_bid have constant weight BlockSize; allow the final
                // 1024-block WG slice ending cleanly at n_bid + 1 (= b1) to take the fast float4 path too.
                const int64_t b1_full = (b1 < n_bid) ? b1 : n_bid;
                constexpr int64_t kT1FilterStep = static_cast<int64_t>(4) * kT1FilterT;
                for (; base_b + kT1FilterStep <= b1; base_b += kT1FilterStep) {
                    const bool has_tail_bid = (base_b + kT1FilterStep > b1_full);
                    const int64_t tb = base_b + (int64_t) t * 4;
                    const sycl::float4 sv = *reinterpret_cast<const sycl::float4*>(scores + tb);
                    const uint32_t k0 = order_key(sv.x()), k1 = order_key(sv.y());
                    const uint32_t k2 = order_key(sv.z()), k3 = order_key(sv.w());
                    const int w3 = (has_tail_bid && tb + 3 == n_bid) ? weight(n_bid) : BlockSize;
                    const int h0 = (k0 >= lb) ? 1 : 0;
                    const int h1 = (k1 >= lb) ? 1 : 0;
                    const int h2 = (k2 >= lb) ? 1 : 0;
                    const int h3 = (w3 > 0 && k3 >= lb) ? 1 : 0;
                    const int nh = h0 + h1 + h2 + h3;
                    if (!sycl::any_of_group(grp, nh != 0)) continue;
                    const int off = sycl::exclusive_scan_over_group(grp, nh, sycl::plus<int>());
                    const int tot_hit = sycl::group_broadcast(grp, off + nh, kT1FilterT - 1);
                    if (local_cnt + tot_hit <= kTopkWgCap) {
                        int pos = local_cnt + off;
                        if (h0) { scratch->wg_key[wg][pos] = k0; scratch->wg_idx[wg][pos++] = int32_t(tb + 0); }
                        if (h1) { scratch->wg_key[wg][pos] = k1; scratch->wg_idx[wg][pos++] = int32_t(tb + 1); }
                        if (h2) { scratch->wg_key[wg][pos] = k2; scratch->wg_idx[wg][pos++] = int32_t(tb + 2); }
                        if (h3) { scratch->wg_key[wg][pos] = k3; scratch->wg_idx[wg][pos++] = int32_t(tb + 3); }
                    } else {
                        local_ovf = true;
                    }
                    local_cnt += tot_hit;
                    int add_cells = tot_hit * BlockSize;
                    if (has_tail_bid) {
                        add_cells -= sycl::group_broadcast(
                            grp, (tb + 3 == n_bid && h3) ? (BlockSize - w3) : 0, kT1FilterT - 1);
                    }
                    local_cells += add_cells;
                }
            }
            for (; base_b < b1; base_b += kT1FilterT) {
                const int64_t b = base_b + t;
                const int w = (b < b1) ? weight(b) : 0;
                const uint32_t k = (w > 0) ? order_key(scores[b]) : 0u;
                const int hit = (w > 0 && k >= lb) ? 1 : 0;
                if (!sycl::any_of_group(grp, hit != 0)) continue;
                const int off = sycl::exclusive_scan_over_group(grp, hit, sycl::plus<int>());
                const int tot_hit = sycl::group_broadcast(grp, off + hit, kT1FilterT - 1);
                const int tot_cells = sycl::reduce_over_group(grp, hit ? w : 0, sycl::plus<int>());
                if (local_cnt + tot_hit <= kTopkWgCap) {
                    if (hit) {
                        const int pos = local_cnt + off;
                        scratch->wg_key[wg][pos] = k;
                        scratch->wg_idx[wg][pos] = int32_t(b);
                    }
                } else {
                    local_ovf = true;
                }
                local_cnt += tot_hit;
                local_cells += tot_cells;
            }
            if (t == 0 && (local_cnt > 0 || local_ovf)) {
                scratch->wg_cnt[wg] = local_ovf ? (kTopkWgCap + 1) : local_cnt;
                scratch->wg_cells[wg] = local_cells;
            }
    }
};

template <int BlockSize, bool WithCurrent>
struct TopkT1EmitKernel {
    const float* scores_all;
    std::conditional_t<WithCurrent, int32_t*, const int32_t*> steps_all;
    int64_t max_blocks;
    int64_t cap;
    int budget;
    int32_t* ids_all;
    TopkT1Scratch* scratch_all;
    int filter_wgs;
    sycl::local_accessor<uint32_t, 1> s_key;
    sycl::local_accessor<int32_t, 1> s_idx;
    sycl::local_accessor<int, 2> hist;
    sycl::local_accessor<int, 1> s_wg_off;
    sycl::local_accessor<int, 1> s_meta;

    [[sycl::reqd_work_group_size(1, TS_T), sycl::reqd_sub_group_size(WARP)]]
    void operator()(sycl::nd_item<2> it) const {
        constexpr int kWarps = TS_T / WARP;
            const auto grp = it.get_group();
            const sycl::sub_group sg = it.get_sub_group();
            const int64_t qi = int64_t(it.get_group(0));
            const int t = int(it.get_local_id(1));
            const float* scores = scores_all + qi * max_blocks;
            auto* steps = steps_all + qi * kStepCount;
            int32_t* ids = ids_all + qi * cap;
            TopkT1Scratch* scratch = scratch_all + qi;
            const int lane = int(sg.get_local_linear_id());
            const int warp = int(sg.get_group_linear_id());
            const int hbank = warp & (kT1HistBanks - 1);
            const int n_orig = steps[kStepNKv];
            const int64_t n_eff = WithCurrent ? (int64_t) (n_orig - (n_orig % BlockSize)) : (int64_t) n_orig;
            const int64_t width =
                WithCurrent ? (int64_t) (n_eff < budget ? (int) n_eff : budget) : (int64_t) steps[kStepWidth];
            if (n_eff <= width) return;   // completed by WG 0 in Kernel 1 (scratch wg_cnt untouched at 0)

            const int my_cnt = (t < filter_wgs) ? scratch->wg_cnt[t] : 0;
            const int my_cells = (t < filter_wgs) ? scratch->wg_cells[t] : 0;
            if (t < filter_wgs && my_cnt != 0) {
                scratch->wg_cnt[t] = 0;
                scratch->wg_cells[t] = 0;
            }
            const bool any_ovf = sycl::any_of_group(grp, my_cnt > kTopkWgCap);
            const int my_off = sycl::exclusive_scan_over_group(grp, my_cnt, sycl::plus<int>());
            const int n = sycl::reduce_over_group(grp, my_cnt, sycl::plus<int>());
            const int cells = sycl::reduce_over_group(grp, my_cells, sycl::plus<int>());
            if (t < filter_wgs) s_wg_off[t] = my_off;
            if (t == filter_wgs) s_wg_off[filter_wgs] = n;
            sycl::group_barrier(grp);

            const int64_t n_bid = steps[kStepNBid];
            const int64_t nb = n_bid + 1;
            auto weight = [&](int64_t b) -> int { return b < n_bid ? BlockSize : int(n_eff - n_bid * BlockSize); };
            auto s_da = [&](int idx) -> int& { return s_meta[2 + idx]; };

            if (!any_ovf && n > 0 && n <= TS_CAP && cells >= width) {
                for (int w = warp; w < filter_wgs; w += kWarps) {
                    const int dst0 = s_wg_off[w];
                    const int cnt_w = s_wg_off[w + 1] - dst0;
                    for (int j = lane; j < cnt_w; j += WARP) {
                        s_key[dst0 + j] = scratch->wg_key[w][j];
                        s_idx[dst0 + j] = scratch->wg_idx[w][j];
                    }
                }
                sycl::group_barrier(grp);
                uint32_t prefix = 0;
                int above = 0;
                for (int shift = 24; shift >= 0; shift -= 8) {
                    for (int i = t; i < kT1HistBanks * 256; i += TS_T) hist[i >> 8][i & 255] = 0;
                    sycl::group_barrier(grp);
                    const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
                    for (int i = t; i < n; i += TS_T) {
                        const uint32_t k = s_key[i];
                        if ((k & hi_mask) == (prefix & hi_mask))
                            local_atomic(hist[hbank][(k >> shift) & 255]).fetch_add(weight(s_idx[i]));
                    }
                    sycl::group_barrier(grp);
                    int v = 0;
                    if (t < 256) {
                        const int bin = 255 - t;
#pragma unroll
                        for (int bk = 0; bk < kT1HistBanks; ++bk) v += hist[bk][bin];
                    }
                    const int incl = sycl::inclusive_scan_over_group(grp, v, sycl::plus<int>());
                    const int excl = incl - v;
                    if (t < 255) {
                        if (above + excl < width && above + incl >= width) {
                            s_da(0) = 255 - t;
                            s_da(1) = above + excl;
                        }
                    } else if (t == 255 && above + excl < width) {
                        s_da(0) = 0;
                        s_da(1) = above + excl;
                    }
                    sycl::group_barrier(grp);
                    prefix |= uint32_t(s_da(0)) << shift;
                    above = s_da(1);
                    sycl::group_barrier(grp);
                }
                const uint32_t thr = prefix;
                const int eq_budget = int(width - above);
                // s_idx[0..n-1] is already strictly ascending across WGs 0..63 and blocks within each WG.
                constexpr int PER = TS_CAP / TS_T;
                int eqc[PER], gtc[PER];
                int my_eq = 0;
#pragma unroll
                for (int r = 0; r < PER; ++r) {
                    const int i = t * PER + r;
                    const bool valid_i = (i < n);
                    const uint32_t k = valid_i ? s_key[i] : 0u;
                    const int w = (valid_i && k >= thr) ? weight(s_idx[i]) : 0;
                    gtc[r] = (valid_i && k > thr) ? w : 0;
                    eqc[r] = (valid_i && k == thr) ? w : 0;
                    my_eq += eqc[r];
                }
                int eq_before = sycl::exclusive_scan_over_group(grp, my_eq, sycl::plus<int>());
                int sel[PER], my_sel = 0;
#pragma unroll
                for (int r = 0; r < PER; ++r) {
                    const int left = eq_budget - eq_before;
                    const int take = left < 0 ? 0 : (left > eqc[r] ? eqc[r] : left);
                    sel[r] = gtc[r] + take;
                    my_sel += sel[r];
                    eq_before += eqc[r];
                }
                int pos = sycl::exclusive_scan_over_group(grp, my_sel, sycl::plus<int>());
#pragma unroll
                for (int r = 0; r < PER; ++r) {
                    const int i = t * PER + r;
                    if (sel[r] > 0) {
                        const int64_t b = s_idx[i];
                        for (int c = 0; c < sel[r]; ++c) ids[pos + c] = int32_t(b * BlockSize + c);
                    }
                    pos += sel[r];
                }
            } else {
                // Inline 512-thread global 4-pass radix fallback (0 extra kernel launches, bit-exact IDs).
                const int hslot = warp & (kT1HistSlots - 1);
                uint32_t prefix = 0;
                int above = 0;
                for (int shift = 24; shift >= 0; shift -= 8) {
                    for (int i = t; i < kT1HistSlots * 256; i += TS_T) hist[i >> 8][i & 255] = 0;
                    sycl::group_barrier(grp);
                    const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
                    for (int64_t b = t; b < nb; b += TS_T) {
                        const int w = weight(b);
                        if (w == 0) continue;
                        const uint32_t k = order_key(scores[b]);
                        if ((k & hi_mask) == (prefix & hi_mask))
                            local_atomic(hist[hslot][(k >> shift) & 255]).fetch_add(w);
                    }
                    sycl::group_barrier(grp);
                    int v = 0;
                    if (t < 256) {
                        const int bin = 255 - t;
#pragma unroll
                        for (int w2 = 0; w2 < kT1HistSlots; ++w2) v += hist[w2][bin];
                    }
                    const int incl = sycl::inclusive_scan_over_group(grp, v, sycl::plus<int>());
                    const int excl = incl - v;
                    if (t < 255) {
                        if (above + excl < width && above + incl >= width) {
                            s_da(0) = 255 - t;
                            s_da(1) = above + excl;
                        }
                    } else if (t == 255 && above + excl < width) {
                        s_da(0) = 0;
                        s_da(1) = above + excl;
                    }
                    sycl::group_barrier(grp);
                    prefix |= uint32_t(s_da(0)) << shift;
                    above = s_da(1);
                    sycl::group_barrier(grp);
                }
                const uint32_t thr = prefix;
                const int eq_budget = int(width - above);
                const int64_t per = (nb + TS_T - 1) / TS_T;
                const int64_t w0 = int64_t(warp) * WARP * per;
                auto block_at = [&](int64_t row) { return w0 + row * WARP + lane; };
                int gt = 0, eq = 0;
                for (int64_t i = 0; i < per && block_at(i) < nb; ++i) {
                    const int64_t b = block_at(i);
                    const int w = weight(b);
                    if (w) {
                        const uint32_t k = order_key(scores[b]);
                        if (k > thr) gt += w;
                        else if (k == thr) eq += w;
                    }
                }
                gt = sycl::reduce_over_group(sg, gt, sycl::plus<int>());
                eq = sycl::reduce_over_group(sg, eq, sycl::plus<int>());
                if (lane == 0) {
                    s_idx[warp] = gt;
                    s_idx[kWarps + warp] = eq;
                }
                sycl::group_barrier(grp);
                if (t == 0) {
                    int eb = 0, sb = 0;
                    for (int w2 = 0; w2 < kWarps; ++w2) {
                        const int g2 = s_idx[w2], e2 = s_idx[kWarps + w2];
                        const int take = eq_budget - eb < 0 ? 0 : (eq_budget - eb > e2 ? e2 : eq_budget - eb);
                        s_idx[w2] = sb;
                        s_idx[kWarps + w2] = eb;
                        sb += g2 + take;
                        eb += e2;
                    }
                }
                sycl::group_barrier(grp);
                int run_sel = s_idx[warp], run_eq = s_idx[kWarps + warp];
                for (int64_t i = 0; i < per && w0 + i * WARP < nb; ++i) {
                    const int64_t b = block_at(i);
                    const int w = b < nb ? weight(b) : 0;
                    const uint32_t k = w ? order_key(scores[b]) : 0u;
                    const int my_gt = (w && k > thr) ? w : 0, my_eq = (w && k == thr) ? w : 0;
                    if (!sycl::any_of_group(sg, (my_gt | my_eq) != 0)) continue;
                    const int pe = sycl::inclusive_scan_over_group(sg, my_eq, sycl::plus<int>());
                    const int left = eq_budget - (run_eq + pe - my_eq);
                    const int take = left < 0 ? 0 : (left > my_eq ? my_eq : left);
                    const int my_sel = my_gt + take;
                    const int ps = sycl::inclusive_scan_over_group(sg, my_sel, sycl::plus<int>());
                    int32_t* dst = ids + run_sel + ps - my_sel;
                    for (int c = 0; c < my_sel; ++c) dst[c] = int32_t(b * BlockSize + c);
                    run_eq += sycl::group_broadcast(sg, pe, WARP - 1);
                    run_sel += sycl::group_broadcast(sg, ps, WARP - 1);
                }
            }
            if constexpr (WithCurrent) {
                sycl::group_barrier(grp);
                if (t == 0) {
                    const int n_all = steps[kStepPos] + 1;
                    int w_out = (int) width;
                    if (n_all != (int) n_eff) {
                        for (int cell = (int) n_eff; cell < n_all; ++cell) ids[w_out++] = cell;
                    } else if (n_all > w_out && w_out > 0 && ids[w_out - 1] != n_all - 1) {
                        for (int cell = n_all - BlockSize; cell < n_all; ++cell) ids[w_out++] = cell;
                    }
                    steps[kStepNKv] = n_all;
                    steps[kStepWidth] = w_out;
                }
            }
    }
};

template <int BlockSize, bool WithCurrent>
sycl::event launch_topk_t1_multi(sycl::queue& q, const float* scores_all,
                                 std::conditional_t<WithCurrent, int32_t*, const int32_t*> steps_all,
                                 int64_t max_blocks, int64_t cap, int budget, int32_t* ids_all,
                                 TopkT1Scratch* scratch_all, int64_t nq = 1) {
    const int filter_wgs = (nq <= 1) ? kTopkFilterWgs : (nq <= 2 ? 32 : 16);

    // Kernel 0: 1 WG per query computes sample lower bound lb (or identity emit when n_eff <= width)
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> s_key(sycl::range<1>(kT1SampleCap), h);
        sycl::local_accessor<int, 2> hist(sycl::range<2>(kT1HistBanks, 256), h);
        sycl::local_accessor<int, 1> s_meta(sycl::range<1>(2), h);   // [0]=digit, [1]=above
        h.parallel_for(
            sycl::nd_range<2>({(size_t) nq, (size_t) kT1FilterT}, {1, kT1FilterT}),
            TopkT1SampleKernel<BlockSize, WithCurrent>{
                scores_all, steps_all, max_blocks, cap, budget, ids_all, scratch_all, s_key, hist, s_meta});
    });

    // Kernel 1: multi-WG zero-SLM atomic-free ascending score filter using scratch->lb
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<2>({(size_t) nq, (size_t) filter_wgs * kT1FilterT}, {1, kT1FilterT}),
            TopkT1FilterKernel<BlockSize, WithCurrent>{scores_all, steps_all, max_blocks, scratch_all, filter_wgs});
    });

    // Kernel 2: pre-sorted WG-slice gather + exact SLM radix + direct ascending emit (zero bitonic sort!)
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> s_key(sycl::range<1>(TS_CAP), h);
        sycl::local_accessor<int32_t, 1> s_idx(sycl::range<1>(TS_CAP), h);
        sycl::local_accessor<int, 2> hist(sycl::range<2>(kT1HistSlots, 256), h);
        sycl::local_accessor<int, 1> s_wg_off(sycl::range<1>(kTopkFilterWgs + 1), h);
        sycl::local_accessor<int, 1> s_meta(sycl::range<1>(4), h);
        h.parallel_for(
            sycl::nd_range<2>({(size_t) nq, TS_T}, {1, TS_T}),
            TopkT1EmitKernel<BlockSize, WithCurrent>{
                scores_all, steps_all, max_blocks, cap, budget, ids_all, scratch_all, filter_wgs, s_key, s_idx, hist,
                s_wg_off, s_meta});
    });
}

}  // namespace

bool qsa_eager_enabled() {
    static const bool eager = [] {
        const char* v = strata::env_get("QSA_EAGER");
        return v != nullptr && std::strtol(v, nullptr, 10) != 0;
    }();
    return eager;
}

void qsa_fill_exact_sel(const int32_t* steps, int64_t nq, int64_t cap, int32_t* ids, void* stream) {
    if (nq <= 0) return;
    if (cap <= 0 || !steps || !ids || nq > 65535)
        throw core::DeviceError("qsa_fill_exact_sel: unsupported geometry or missing buffers");
    auto& q = queue_for(stream);
    const auto e = q.parallel_for(sycl::nd_range<1>((size_t) nq * TOPK_T, TOPK_T), [=](sycl::nd_item<1> it) {
        const int64_t qi = int64_t(it.get_group(0));
        const int32_t* st = steps + qi * kStepCount;
        const int64_t n_kv = st[kStepNKv];
        const int64_t lim = n_kv < cap ? n_kv : cap;
        int32_t* out = ids + qi * cap;
        for (int64_t j = int64_t(it.get_local_id(0)); j < lim; j += TOPK_T) out[j] = int32_t(j);
    });
    finish(stream, e, "qsa_fill_exact_sel");
}

void qsa_block_scores(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                      int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks) {
    if (nq <= 0) return;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || nq > 65535)
        throw core::DeviceError("qsa_block_scores: unsupported indexer geometry");
    // a block past a query's n_bid returns at once: the launch need only reach the batch's largest n_bid.
    // Packing 4 blocks per warp cuts empty-WG launch overhead 4x inside fixed-grid graphs and reuses q_idx in regs.
    constexpr int64_t kBlocksPerWarp = 4;
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    const size_t gx =
        size_t((reach + SCORE_WARPS * kBlocksPerWarp - 1) / (SCORE_WARPS * kBlocksPerWarp));
    const auto e = queue_for(stream).parallel_for(
        sycl::nd_range<2>({size_t(nq), gx * SCORE_WARPS * WARP}, {1, (size_t) SCORE_WARPS * WARP}),
        [=](sycl::nd_item<2> it) [[sycl::reqd_work_group_size(1, SCORE_WARPS * WARP), sycl::reqd_sub_group_size(WARP)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int64_t qi = int64_t(it.get_group(0));
            const int32_t* st = steps + qi * kStepCount;
            const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid];
            const int64_t b0 =
                (int64_t(it.get_group(1)) * SCORE_WARPS + int64_t(sg.get_group_linear_id())) * kBlocksPerWarp;
            if (b0 > n_bid || b0 >= max_blocks) return;   // uniform over the sub-group
            const int lane = int(sg.get_local_linear_id());
            const int lane4 = lane * 4;
            const bool hi16 = (lane & 16) != 0;
            const bool hi8 = (lane & 8) != 0;
            const float* q = q_idx + qi * IDX_HEADS * IDX_DIM + lane4;
            sycl::float4 qv[IDX_HEADS];
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                qv[h] = *reinterpret_cast<const sycl::float4*>(q + (ptrdiff_t) h * IDX_DIM);
            }
#pragma unroll
            for (int64_t db = 0; db < kBlocksPerWarp; ++db) {
                const int64_t b = b0 + db;
                if (b > n_bid || b >= max_blocks) break;
                const float* key = (b == n_bid) ? dead : pooled + b * IDX_DIM;
                const sycl::float4 kv = *reinterpret_cast<const sycl::float4*>(key + lane4);
                float d[IDX_HEADS];
#pragma unroll
                for (int h = 0; h < IDX_HEADS; ++h) {
                    d[h] = kv.x() * qv[h].x() + kv.y() * qv[h].y() + kv.z() * qv[h].z() + kv.w() * qv[h].w();
                }
                const float s0 = strata_shfl_xor(sg, hi16 ? d[0] : d[2], 16);
                const float s1 = strata_shfl_xor(sg, hi16 ? d[1] : d[3], 16);
                const float a0 = (hi16 ? d[2] : d[0]) + s0, a1 = (hi16 ? d[3] : d[1]) + s1;
                const float s2 = strata_shfl_xor(sg, hi8 ? a0 : a1, 8);
                float c = (hi8 ? a1 : a0) + s2;
                for (int o = 4; o > 0; o >>= 1) c += strata_shfl_xor(sg, c, o);
                const float e1 = sycl::select_from_group(sg, c, 8);
                const float e2 = sycl::select_from_group(sg, c, 16);
                const float e3 = sycl::select_from_group(sg, c, 24);
                if (lane == 0) {
                    float score = (c > 0.0f ? c : 0.0f) + (e1 > 0.0f ? e1 : 0.0f) + (e2 > 0.0f ? e2 : 0.0f) +
                                  (e3 > 0.0f ? e3 : 0.0f);
                    if (b == n_bid && n_kv % R != 0) score += 1e9f;
                    scores[qi * max_blocks + b] = score;
                }
            }
        });
    finish(stream, e, "qsa_block_scores");
}

template <int SG, bool kAligned16>
struct BlockScoresQ8Kernel {
    static_assert(SG == 16 || SG == 32, "BlockScoresQ8Kernel requires SG=16 or 32");
    static constexpr int kWg = 128;
    static constexpr int kWarps = kWg / SG;
    static constexpr int kBlocksPerIter = SG / 8;   // 2 (SG=16) or 4 (SG=32)
    static constexpr int kItersPerWarp = 16;
    static constexpr int kBlocksPerWarp = kItersPerWarp * kBlocksPerIter;   // 32 (SG=16) or 64 (SG=32)
    static constexpr int kBlocksPerWg = kWarps * kBlocksPerWarp;            // 256

    const int8_t* pooled_q8;
    const float* pooled_s;
    const int8_t* dead_q8;
    const float* dead_s;
    const float* q_idx;
    const int32_t* steps;
    int64_t max_blocks;
    float* scores;
    sycl::local_accessor<uint32_t, 2> s_qv;
    sycl::local_accessor<float, 1> s_qs;
    sycl::local_accessor<float, 1> s_ks;
    sycl::local_accessor<float, 1> s_out;

    [[sycl::reqd_work_group_size(1, kWg), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(SG))]]
    void operator()(sycl::nd_item<2> it) const {
        if constexpr (SG != 32 && STRATA_DEVICE_NOT_INTEL) {
            (void) it;
        } else {
            const int64_t qi = int64_t(it.get_group(0));
            const int32_t* st = steps + qi * kStepCount;
            const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid];
            const int64_t wg_b0 = int64_t(it.get_group(1)) * kBlocksPerWg;
            if (wg_b0 > n_bid || wg_b0 >= max_blocks) return;

            const auto grp = it.get_group();
            const sycl::sub_group sg = it.get_sub_group();
            const int tid = int(it.get_local_id(1));
            const int warp = int(sg.get_group_linear_id());
            const int lane = int(sg.get_local_linear_id());
            auto quant_byte = [](float v, float inv) -> uint32_t {
                int qv_i = int(sycl::rint(v * inv));
                qv_i = qv_i < -127 ? -127 : (qv_i > 127 ? 127 : qv_i);
                return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qv_i)));
            };
            // Coalesced burst loads of pooled_s for this WG's kBlocksPerWg blocks.
            for (int i = tid; i < kBlocksPerWg; i += kWg) {
                const int64_t bt = wg_b0 + i;
                float ks = 0.0f;
                if (bt < n_bid && bt < max_blocks) ks = pooled_s[bt];
                else if (bt == n_bid && bt < max_blocks) ks = dead_s[0];
                s_ks[i] = ks;
            }
            // Quantize the 4 indexer query heads into SLM (528 B).
            if (warp < IDX_HEADS) {
                if constexpr (SG == 32) {
                    const float* qh = q_idx + ((ptrdiff_t) qi * IDX_HEADS + warp) * IDX_DIM + (ptrdiff_t) lane * 4;
                    const sycl::float4 qf = *reinterpret_cast<const sycl::float4*>(qh);
                    float am = sycl::fmax(sycl::fmax(sycl::fabs(qf.x()), sycl::fabs(qf.y())),
                                          sycl::fmax(sycl::fabs(qf.z()), sycl::fabs(qf.w())));
                    for (int o = 16; o > 0; o >>= 1) am = sycl::fmax(am, strata_shfl_xor(sg, am, o));
                    const float sc = am * (1.0f / 127.0f);
                    const float inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
                    s_qv[warp][lane] =
                        sc > 0.0f ? (quant_byte(qf.x(), inv) | (quant_byte(qf.y(), inv) << 8) |
                                     (quant_byte(qf.z(), inv) << 16) | (quant_byte(qf.w(), inv) << 24))
                                  : 0u;
                    if (lane == 0) s_qs[warp] = sc;
                } else {
                    const float* qh = q_idx + ((ptrdiff_t) qi * IDX_HEADS + warp) * IDX_DIM + (ptrdiff_t) lane * 8;
                    const sycl::float4 qf0 = *reinterpret_cast<const sycl::float4*>(qh);
                    const sycl::float4 qf1 = *reinterpret_cast<const sycl::float4*>(qh + 4);
                    float am0 = sycl::fmax(sycl::fmax(sycl::fabs(qf0.x()), sycl::fabs(qf0.y())),
                                           sycl::fmax(sycl::fabs(qf0.z()), sycl::fabs(qf0.w())));
                    float am1 = sycl::fmax(sycl::fmax(sycl::fabs(qf1.x()), sycl::fabs(qf1.y())),
                                           sycl::fmax(sycl::fabs(qf1.z()), sycl::fabs(qf1.w())));
                    float am = sycl::fmax(am0, am1);
                    for (int o = 8; o > 0; o >>= 1) am = sycl::fmax(am, strata_shfl_xor(sg, am, o));
                    const float sc = am * (1.0f / 127.0f);
                    const float inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
                    const size_t qv_idx = static_cast<size_t>(lane) * 2u;
                    s_qv[warp][qv_idx] =
                        sc > 0.0f ? (quant_byte(qf0.x(), inv) | (quant_byte(qf0.y(), inv) << 8) |
                                     (quant_byte(qf0.z(), inv) << 16) | (quant_byte(qf0.w(), inv) << 24))
                                  : 0u;
                    s_qv[warp][qv_idx + 1u] =
                        sc > 0.0f ? (quant_byte(qf1.x(), inv) | (quant_byte(qf1.y(), inv) << 8) |
                                     (quant_byte(qf1.z(), inv) << 16) | (quant_byte(qf1.w(), inv) << 24))
                                  : 0u;
                    if (lane == 0) s_qs[warp] = sc;
                }
            }
            sycl::group_barrier(grp);

            const int64_t b0 = wg_b0 + int64_t(warp) * kBlocksPerWarp;
            const int q_lane = lane & 7;
            const int sub_b = lane >> 3;
            const bool hi4 = (q_lane & 4) != 0;
            const bool hi2 = (q_lane & 2) != 0;
            sycl::uint4 qv4[IDX_HEADS];
            float qs[IDX_HEADS];
#pragma unroll
            for (int hd = 0; hd < IDX_HEADS; ++hd) {
                const int q0 = q_lane * 4;
                qv4[hd] = sycl::uint4(s_qv[hd][q0], s_qv[hd][q0 + 1], s_qv[hd][q0 + 2], s_qv[hd][q0 + 3]);
                qs[hd] = s_qs[hd];
            }

            if (b0 <= n_bid && b0 < max_blocks) {
                for (int64_t it_b = 0; it_b < kItersPerWarp; it_b += 4) {
                    const int64_t base0 = b0 + it_b * kBlocksPerIter;
                    if (base0 > n_bid || base0 >= max_blocks) break;
                    int64_t b[4];
                    bool valid[4];
                    sycl::uint4 kv4[4];
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        const int64_t bb = base0 + int64_t(u) * kBlocksPerIter + sub_b;
                        b[u] = bb;
                        const bool ok = (bb <= n_bid && bb < max_blocks);
                        valid[u] = ok;
                        if (ok) {
                            const int8_t* key_q = (bb == n_bid) ? dead_q8 : (pooled_q8 + bb * IDX_DIM);
                            const int byte_off = q_lane * 16;
                            if constexpr (kAligned16) {
                                kv4[u] = *reinterpret_cast<const sycl::uint4*>(key_q + byte_off);
                            } else {
                                const auto* kw = reinterpret_cast<const uint32_t*>(key_q + byte_off);
                                kv4[u] = sycl::uint4(kw[0], kw[1], kw[2], kw[3]);
                            }
                        } else {
                            kv4[u] = sycl::uint4(0u);
                        }
                    }
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        int d[IDX_HEADS];
#pragma unroll
                        for (int hd = 0; hd < IDX_HEADS; ++hd) {
                            int acc = xe::dp4a(static_cast<int>(kv4[u].x()), static_cast<int>(qv4[hd].x()), 0);
                            acc = xe::dp4a(static_cast<int>(kv4[u].y()), static_cast<int>(qv4[hd].y()), acc);
                            acc = xe::dp4a(static_cast<int>(kv4[u].z()), static_cast<int>(qv4[hd].z()), acc);
                            d[hd] = xe::dp4a(static_cast<int>(kv4[u].w()), static_cast<int>(qv4[hd].w()), acc);
                        }
                        const int s0 = strata_shfl_xor(sg, hi4 ? d[0] : d[2], 4);
                        const int s1 = strata_shfl_xor(sg, hi4 ? d[1] : d[3], 4);
                        const int a0 = (hi4 ? d[2] : d[0]) + s0, a1 = (hi4 ? d[3] : d[1]) + s1;
                        const int s2 = strata_shfl_xor(sg, hi2 ? a0 : a1, 2);
                        int c = (hi2 ? a1 : a0) + s2;
                        c += strata_shfl_xor(sg, c, 1);
                        const int e1 = strata_shfl_xor(sg, c, 2);
                        const int e2 = strata_shfl_xor(sg, c, 4);
                        const int e3 = strata_shfl_xor(sg, c, 6);
                        if (q_lane == 0 && valid[u]) {
                            const int loc_b = int(b[u] - wg_b0);
                            const float ks = s_ks[loc_b];
                            const float h0 = static_cast<float>(c) * (ks * qs[0]);
                            const float h1 = static_cast<float>(e1) * (ks * qs[1]);
                            const float h2 = static_cast<float>(e2) * (ks * qs[2]);
                            const float h3 = static_cast<float>(e3) * (ks * qs[3]);
                            float score = (h0 > 0.0f ? h0 : 0.0f) + (h1 > 0.0f ? h1 : 0.0f) +
                                          (h2 > 0.0f ? h2 : 0.0f) + (h3 > 0.0f ? h3 : 0.0f);
                            if (b[u] == n_bid && n_kv % R != 0) score += 1e9f;
                            s_out[loc_b] = score;
                        }
                    }
                }
            }
            sycl::group_barrier(grp);
            // Coalesced burst stores of this WG's kBlocksPerWg block scores.
            for (int i = tid; i < kBlocksPerWg; i += kWg) {
                const int64_t b_out = wg_b0 + i;
                if (b_out <= n_bid && b_out < max_blocks) scores[qi * max_blocks + b_out] = s_out[i];
            }
        }
    }
};

void qsa_block_scores_q8(const int8_t* pooled_q8, const float* pooled_s, const int8_t* dead_q8, const float* dead_s,
                         const float* q_idx, const int32_t* steps, int64_t nq, int64_t max_blocks, const QsaShapes& s,
                         float* scores, void* stream, int64_t active_blocks) {
    if (nq <= 0) return;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || nq > 65535)
        throw core::DeviceError("qsa_block_scores_q8: unsupported indexer geometry");
    constexpr int64_t kBlocksPerWg = 256;
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    const size_t gx = size_t((reach + kBlocksPerWg - 1) / kBlocksPerWg);
    const bool aligned16 =
        ((reinterpret_cast<uintptr_t>(pooled_q8) | reinterpret_cast<uintptr_t>(dead_q8)) & 15u) == 0u;
    auto& queue = queue_for(stream);
    const bool use_sg16 = xe::has_sub_group(queue.get_device(), 16);
    auto launch_scores_q8 = [&]<int SG, bool kAl>() {
        using K = BlockScoresQ8Kernel<SG, kAl>;
        return queue.submit([&](sycl::handler& h) {
            sycl::local_accessor<uint32_t, 2> s_qv(sycl::range<2>(IDX_HEADS, 32), h);
            sycl::local_accessor<float, 1> s_qs(sycl::range<1>(IDX_HEADS), h);
            sycl::local_accessor<float, 1> s_ks(sycl::range<1>(K::kBlocksPerWg), h);
            sycl::local_accessor<float, 1> s_out(sycl::range<1>(K::kBlocksPerWg), h);
            h.parallel_for(
                sycl::nd_range<2>({size_t(nq), gx * (size_t) K::kWg}, {1, (size_t) K::kWg}),
                K{pooled_q8, pooled_s, dead_q8, dead_s, q_idx, steps, max_blocks, scores, s_qv, s_qs, s_ks, s_out});
        });
    };
    const auto e = use_sg16 ? (aligned16 ? launch_scores_q8.template operator()<16, true>()
                                         : launch_scores_q8.template operator()<16, false>())
                            : (aligned16 ? launch_scores_q8.template operator()<32, true>()
                                         : launch_scores_q8.template operator()<32, false>());
    finish(stream, e, "qsa_block_scores_q8");
}

template <int SG, bool kAligned16>
struct BlockScoresRowsQ8Kernel {
    static_assert(SG == 16 || SG == 32, "BlockScoresRowsQ8Kernel requires SG=16 or 32");
    static constexpr int kWg = 128;
    static constexpr int kWarps = kWg / SG;
    static constexpr int kBlocksPerIter = SG / 8;   // 2 (SG=16) or 4 (SG=32)
    static constexpr int kItersPerWarp = 16;
    static constexpr int kBlocksPerWarp = kItersPerWarp * kBlocksPerIter;   // 32 (SG=16) or 64 (SG=32)
    static constexpr int kBlocksPerWg = kWarps * kBlocksPerWarp;            // 256

    const int8_t* pooled_q8;
    const float* pooled_s;
    const int8_t* dead_q8;
    const float* dead_s;
    const float* q_idx;
    const int32_t* steps;
    int64_t nq;
    int64_t max_blocks;
    float* scores;
    sycl::local_accessor<uint32_t, 3> s_qv;
    sycl::local_accessor<float, 2> s_qs;
    sycl::local_accessor<int32_t, 1> s_nkv;
    sycl::local_accessor<int32_t, 1> s_nbid;
    sycl::local_accessor<float, 1> s_ks;

    [[sycl::reqd_work_group_size(kWg), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(SG))]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (SG != 32 && STRATA_DEVICE_NOT_INTEL) {
            (void) it;
        } else {
            const int64_t top = steps[(nq - 1) * kStepCount + kStepNBid];
            if (steps[(nq - 1) * kStepCount + kStepNKv] <= steps[(nq - 1) * kStepCount + kStepWidth]) return;
            const int64_t wg_b0 = int64_t(it.get_group(0)) * kBlocksPerWg;
            if (wg_b0 > top || wg_b0 >= max_blocks) return;

            const sycl::sub_group sg = it.get_sub_group();
            const int tid = int(it.get_local_id(0));
            const int warp = int(sg.get_group_linear_id());
            const int lane = int(sg.get_local_linear_id());
            auto quant_byte = [](float v, float inv) -> uint32_t {
                int qv_i = int(sycl::rint(v * inv));
                qv_i = qv_i < -127 ? -127 : (qv_i > 127 ? 127 : qv_i);
                return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qv_i)));
            };
            for (int i = tid; i < kBlocksPerWg; i += kWg) {
                const int64_t bt = wg_b0 + i;
                s_ks[i] = (bt < top && bt < max_blocks) ? pooled_s[bt] : 0.0f;
            }
            if (warp < IDX_HEADS) {
                for (int64_t qi = 0; qi < nq; ++qi) {
                    if constexpr (SG == 32) {
                        const float* qh = q_idx + ((ptrdiff_t) qi * IDX_HEADS + warp) * IDX_DIM + (ptrdiff_t) lane * 4;
                        const sycl::float4 qf = *reinterpret_cast<const sycl::float4*>(qh);
                        float am = sycl::fmax(sycl::fmax(sycl::fabs(qf.x()), sycl::fabs(qf.y())),
                                              sycl::fmax(sycl::fabs(qf.z()), sycl::fabs(qf.w())));
                        for (int o = 16; o > 0; o >>= 1) am = sycl::fmax(am, strata_shfl_xor(sg, am, o));
                        const float sc = am * (1.0f / 127.0f);
                        const float inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
                        s_qv[size_t(qi)][warp][lane] =
                            sc > 0.0f ? (quant_byte(qf.x(), inv) | (quant_byte(qf.y(), inv) << 8) |
                                         (quant_byte(qf.z(), inv) << 16) | (quant_byte(qf.w(), inv) << 24))
                                      : 0u;
                        if (lane == 0) {
                            s_qs[size_t(qi)][warp] = sc;
                            if (warp == 0) {
                                s_nkv[size_t(qi)] = steps[qi * kStepCount + kStepNKv];
                                s_nbid[size_t(qi)] = steps[qi * kStepCount + kStepNBid];
                            }
                        }
                    } else {
                        const float* qh = q_idx + ((ptrdiff_t) qi * IDX_HEADS + warp) * IDX_DIM + (ptrdiff_t) lane * 8;
                        const sycl::float4 qf0 = *reinterpret_cast<const sycl::float4*>(qh);
                        const sycl::float4 qf1 = *reinterpret_cast<const sycl::float4*>(qh + 4);
                        float am0 = sycl::fmax(sycl::fmax(sycl::fabs(qf0.x()), sycl::fabs(qf0.y())),
                                               sycl::fmax(sycl::fabs(qf0.z()), sycl::fabs(qf0.w())));
                        float am1 = sycl::fmax(sycl::fmax(sycl::fabs(qf1.x()), sycl::fabs(qf1.y())),
                                               sycl::fmax(sycl::fabs(qf1.z()), sycl::fabs(qf1.w())));
                        float am = sycl::fmax(am0, am1);
                        for (int o = 8; o > 0; o >>= 1) am = sycl::fmax(am, strata_shfl_xor(sg, am, o));
                        const float sc = am * (1.0f / 127.0f);
                        const float inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
                        const size_t qv_idx = static_cast<size_t>(lane) * 2u;
                        s_qv[size_t(qi)][warp][qv_idx] =
                            sc > 0.0f ? (quant_byte(qf0.x(), inv) | (quant_byte(qf0.y(), inv) << 8) |
                                         (quant_byte(qf0.z(), inv) << 16) | (quant_byte(qf0.w(), inv) << 24))
                                      : 0u;
                        s_qv[size_t(qi)][warp][qv_idx + 1u] =
                            sc > 0.0f ? (quant_byte(qf1.x(), inv) | (quant_byte(qf1.y(), inv) << 8) |
                                         (quant_byte(qf1.z(), inv) << 16) | (quant_byte(qf1.w(), inv) << 24))
                                      : 0u;
                        if (lane == 0) {
                            s_qs[size_t(qi)][warp] = sc;
                            if (warp == 0) {
                                s_nkv[size_t(qi)] = steps[qi * kStepCount + kStepNKv];
                                s_nbid[size_t(qi)] = steps[qi * kStepCount + kStepNBid];
                            }
                        }
                    }
                }
            }
            sycl::group_barrier(it.get_group());

            const int64_t b0 = wg_b0 + int64_t(warp) * kBlocksPerWarp;
            if (b0 > top || b0 >= max_blocks) return;
            const int64_t first_nbid = int64_t(s_nbid[0]);
            const int q_lane = lane & 7;
            const int sub_b = lane >> 3;
            const bool hi4 = (q_lane & 4) != 0;
            const bool hi2 = (q_lane & 2) != 0;
            const int byte_off = q_lane * 16;
            const int q0 = q_lane * 4;
            sycl::uint4 dkv4(0u);
            float dks = 0.0f;
            const bool need_dead = (b0 + kBlocksPerWarp > first_nbid);
            if (need_dead) {
                if constexpr (kAligned16) {
                    dkv4 = *reinterpret_cast<const sycl::uint4*>(dead_q8 + byte_off);
                } else {
                    const auto* kw = reinterpret_cast<const uint32_t*>(dead_q8 + byte_off);
                    dkv4 = sycl::uint4(kw[0], kw[1], kw[2], kw[3]);
                }
                if (q_lane == 0) dks = dead_s[0];
            }

            for (int64_t it_b = 0; it_b < kItersPerWarp; it_b += 2) {
                const int64_t b_base0 = b0 + it_b * kBlocksPerIter;
                if (b_base0 > top || b_base0 >= max_blocks) break;
                const int64_t b_base1 = b_base0 + kBlocksPerIter;
                const bool has_b1 = (b_base1 <= top && b_base1 < max_blocks);
                const int64_t ba = b_base0 + sub_b;
                const int64_t bb = b_base1 + sub_b;
                const bool valid_a = (ba <= top && ba < max_blocks);
                const bool valid_b = has_b1 && (bb <= top && bb < max_blocks);
                sycl::uint4 kv4_a(0u), kv4_b(0u);
                float ks_a = 0.0f, ks_b = 0.0f;
                if (valid_a && ba < top) {
                    const int8_t* key_q = pooled_q8 + ba * IDX_DIM;
                    if constexpr (kAligned16) {
                        kv4_a = *reinterpret_cast<const sycl::uint4*>(key_q + byte_off);
                    } else {
                        const auto* kw = reinterpret_cast<const uint32_t*>(key_q + byte_off);
                        kv4_a = sycl::uint4(kw[0], kw[1], kw[2], kw[3]);
                    }
                    if (q_lane == 0) ks_a = s_ks[int(ba - wg_b0)];
                }
                if (valid_b && bb < top) {
                    const int8_t* key_q = pooled_q8 + bb * IDX_DIM;
                    if constexpr (kAligned16) {
                        kv4_b = *reinterpret_cast<const sycl::uint4*>(key_q + byte_off);
                    } else {
                        const auto* kw = reinterpret_cast<const uint32_t*>(key_q + byte_off);
                        kv4_b = sycl::uint4(kw[0], kw[1], kw[2], kw[3]);
                    }
                    if (q_lane == 0) ks_b = s_ks[int(bb - wg_b0)];
                }
                for (int64_t qi = 0; qi < nq; ++qi) {
                    const int64_t n_bid = int64_t(s_nbid[size_t(qi)]);
                    const bool is_dead_a = (ba == n_bid);
                    const sycl::uint4 ka = is_dead_a ? dkv4 : kv4_a;
                    const float ksa = is_dead_a ? dks : ks_a;
                    sycl::uint4 qv[IDX_HEADS];
#pragma unroll
                    for (int hd = 0; hd < IDX_HEADS; ++hd) {
                        qv[hd] = *reinterpret_cast<const sycl::uint4*>(&s_qv[size_t(qi)][hd][q0]);
                    }
                    {
                        int d[IDX_HEADS];
#pragma unroll
                        for (int hd = 0; hd < IDX_HEADS; ++hd) {
                            int acc = xe::dp4a(static_cast<int>(ka.x()), static_cast<int>(qv[hd].x()), 0);
                            acc = xe::dp4a(static_cast<int>(ka.y()), static_cast<int>(qv[hd].y()), acc);
                            acc = xe::dp4a(static_cast<int>(ka.z()), static_cast<int>(qv[hd].z()), acc);
                            d[hd] = xe::dp4a(static_cast<int>(ka.w()), static_cast<int>(qv[hd].w()), acc);
                        }
                        const int s0 = strata_shfl_xor(sg, hi4 ? d[0] : d[2], 4);
                        const int s1 = strata_shfl_xor(sg, hi4 ? d[1] : d[3], 4);
                        const int a0 = (hi4 ? d[2] : d[0]) + s0, a1 = (hi4 ? d[3] : d[1]) + s1;
                        const int s2 = strata_shfl_xor(sg, hi2 ? a0 : a1, 2);
                        int c = (hi2 ? a1 : a0) + s2;
                        c += strata_shfl_xor(sg, c, 1);
                        const int e1 = strata_shfl_xor(sg, c, 2);
                        const int e2 = strata_shfl_xor(sg, c, 4);
                        const int e3 = strata_shfl_xor(sg, c, 6);
                        if (q_lane == 0 && valid_a && ba <= n_bid) {
                            const float h0 = static_cast<float>(c) * (ksa * s_qs[size_t(qi)][0]);
                            const float h1 = static_cast<float>(e1) * (ksa * s_qs[size_t(qi)][1]);
                            const float h2 = static_cast<float>(e2) * (ksa * s_qs[size_t(qi)][2]);
                            const float h3 = static_cast<float>(e3) * (ksa * s_qs[size_t(qi)][3]);
                            float score = (h0 > 0.0f ? h0 : 0.0f) + (h1 > 0.0f ? h1 : 0.0f) +
                                          (h2 > 0.0f ? h2 : 0.0f) + (h3 > 0.0f ? h3 : 0.0f);
                            if (is_dead_a && (s_nkv[size_t(qi)] % R) != 0) score += 1e9f;
                            scores[qi * max_blocks + ba] = score;
                        }
                    }
                    if (has_b1) {
                        const bool is_dead_b = (bb == n_bid);
                        const sycl::uint4 kb = is_dead_b ? dkv4 : kv4_b;
                        const float ksb = is_dead_b ? dks : ks_b;
                        int d[IDX_HEADS];
#pragma unroll
                        for (int hd = 0; hd < IDX_HEADS; ++hd) {
                            int acc = xe::dp4a(static_cast<int>(kb.x()), static_cast<int>(qv[hd].x()), 0);
                            acc = xe::dp4a(static_cast<int>(kb.y()), static_cast<int>(qv[hd].y()), acc);
                            acc = xe::dp4a(static_cast<int>(kb.z()), static_cast<int>(qv[hd].z()), acc);
                            d[hd] = xe::dp4a(static_cast<int>(kb.w()), static_cast<int>(qv[hd].w()), acc);
                        }
                        const int s0 = strata_shfl_xor(sg, hi4 ? d[0] : d[2], 4);
                        const int s1 = strata_shfl_xor(sg, hi4 ? d[1] : d[3], 4);
                        const int a0 = (hi4 ? d[2] : d[0]) + s0, a1 = (hi4 ? d[3] : d[1]) + s1;
                        const int s2 = strata_shfl_xor(sg, hi2 ? a0 : a1, 2);
                        int c = (hi2 ? a1 : a0) + s2;
                        c += strata_shfl_xor(sg, c, 1);
                        const int e1 = strata_shfl_xor(sg, c, 2);
                        const int e2 = strata_shfl_xor(sg, c, 4);
                        const int e3 = strata_shfl_xor(sg, c, 6);
                        if (q_lane == 0 && valid_b && bb <= n_bid) {
                            const float h0 = static_cast<float>(c) * (ksb * s_qs[size_t(qi)][0]);
                            const float h1 = static_cast<float>(e1) * (ksb * s_qs[size_t(qi)][1]);
                            const float h2 = static_cast<float>(e2) * (ksb * s_qs[size_t(qi)][2]);
                            const float h3 = static_cast<float>(e3) * (ksb * s_qs[size_t(qi)][3]);
                            float score = (h0 > 0.0f ? h0 : 0.0f) + (h1 > 0.0f ? h1 : 0.0f) +
                                          (h2 > 0.0f ? h2 : 0.0f) + (h3 > 0.0f ? h3 : 0.0f);
                            if (is_dead_b && (s_nkv[size_t(qi)] % R) != 0) score += 1e9f;
                            scores[qi * max_blocks + bb] = score;
                        }
                    }
                }
            }
        }
    }
};

void qsa_block_scores_rows_q8(const int8_t* pooled_q8, const float* pooled_s, const int8_t* dead_q8,
                              const float* dead_s, const float* q_idx, const int32_t* steps, int64_t nq,
                              int64_t max_blocks, const QsaShapes& s, float* scores, void* stream,
                              int64_t active_blocks) {
    if (nq <= 0) return;
    if (nq == 1 || nq > kQsaRowsMax) {
        qsa_block_scores_q8(pooled_q8, pooled_s, dead_q8, dead_s, q_idx, steps, nq, max_blocks, s, scores, stream,
                            active_blocks);
        return;
    }
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R)
        throw core::DeviceError("qsa_block_scores_rows_q8: unsupported indexer geometry");
    constexpr int64_t kBlocksPerWg = 256;
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    const size_t gx = size_t((reach + kBlocksPerWg - 1) / kBlocksPerWg);
    const bool aligned16 =
        ((reinterpret_cast<uintptr_t>(pooled_q8) | reinterpret_cast<uintptr_t>(dead_q8)) & 15u) == 0u;
    auto& queue = queue_for(stream);
    const bool use_sg16 = xe::has_sub_group(queue.get_device(), 16);
    auto launch_rows_q8 = [&]<int SG, bool kAl>() {
        using K = BlockScoresRowsQ8Kernel<SG, kAl>;
        return queue.submit([&](sycl::handler& h) {
            sycl::local_accessor<uint32_t, 3> s_qv(sycl::range<3>(size_t(nq), IDX_HEADS, 32), h);
            sycl::local_accessor<float, 2> s_qs(sycl::range<2>(size_t(nq), IDX_HEADS), h);
            sycl::local_accessor<int32_t, 1> s_nkv(sycl::range<1>(size_t(nq)), h);
            sycl::local_accessor<int32_t, 1> s_nbid(sycl::range<1>(size_t(nq)), h);
            sycl::local_accessor<float, 1> s_ks(sycl::range<1>(K::kBlocksPerWg), h);
            h.parallel_for(
                sycl::nd_range<1>(gx * (size_t) K::kWg, (size_t) K::kWg),
                K{pooled_q8, pooled_s, dead_q8, dead_s, q_idx, steps, nq, max_blocks, scores, s_qv, s_qs, s_nkv, s_nbid,
                  s_ks});
        });
    };
    const auto e = use_sg16 ? (aligned16 ? launch_rows_q8.template operator()<16, true>()
                                         : launch_rows_q8.template operator()<16, false>())
                            : (aligned16 ? launch_rows_q8.template operator()<32, true>()
                                         : launch_rows_q8.template operator()<32, false>());
    finish(stream, e, "qsa_block_scores_rows_q8");
}

namespace {
// qsa_block_scores_rows' reduction for one (block, row): the four heads' lane sums with qsa_block_scores' pairings.
inline void score_row_heads(const sycl::sub_group& sg, const int lane, float kp0, float kp1, float kp2, float kp3,
                            const float* q, bool& hi16, bool& hi8, float& c, float& e1, float& e2, float& e3) {
    hi16 = (lane & 16) != 0;
    hi8 = (lane & 8) != 0;
    float d[IDX_HEADS];
    for (int h = 0; h < IDX_HEADS; ++h) {
        const float* q4 = q + (ptrdiff_t) h * IDX_DIM;
        d[h] = kp0 * q4[0] + kp1 * q4[1] + kp2 * q4[2] + kp3 * q4[3];
    }
    const float s0 = strata_shfl_xor(sg, hi16 ? d[0] : d[2], 16);
    const float s1 = strata_shfl_xor(sg, hi16 ? d[1] : d[3], 16);
    const float a0 = (hi16 ? d[2] : d[0]) + s0, a1 = (hi16 ? d[3] : d[1]) + s1;
    const float s2 = strata_shfl_xor(sg, hi8 ? a0 : a1, 8);
    c = (hi8 ? a1 : a0) + s2;
    for (int o = 4; o > 0; o >>= 1) c += strata_shfl_xor(sg, c, o);
    e1 = sycl::select_from_group(sg, c, 8);
    e2 = sycl::select_from_group(sg, c, 16);
    e3 = sycl::select_from_group(sg, c, 24);
}
}  // namespace

void qsa_block_scores_rows(const QsaScoreRows& rows, const float* q_idx, const int32_t* steps, int64_t nq,
                           int64_t max_blocks, const QsaShapes& s, float* scores, void* stream) {
    if (nq <= 0) return;
    if (rows.n != nq)
        throw core::DeviceError("qsa_block_scores_rows: a row's keys are missing");
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R)
        throw core::DeviceError("qsa_block_scores_rows: unsupported indexer geometry");
    const size_t gx = size_t((max_blocks + SCORE_WARPS - 1) / SCORE_WARPS);
    const auto e = queue_for(stream).parallel_for(
        sycl::nd_range<1>(gx * (size_t) (SCORE_WARPS * WARP), (size_t) (SCORE_WARPS * WARP)),
        [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(SCORE_WARPS * WARP), sycl::reqd_sub_group_size(WARP)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int64_t b = int64_t(it.get_group(0)) * SCORE_WARPS + int64_t(sg.get_group_linear_id());
            if (b >= max_blocks) return;   // uniform over the sub-group
            const int lane = int(sg.get_local_linear_id());
            for (int64_t qi = 0; qi < nq; ++qi) {
                const int32_t* st = steps + qi * kStepCount;
                const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid];
                if (b > n_bid) continue;   // uniform
                float kp0 = 0.0f, kp1 = 0.0f, kp2 = 0.0f, kp3 = 0.0f;
                if (b < n_bid) {   // this row's own completed block
                    const float* kp = rows.pooled[qi] + b * IDX_DIM + (ptrdiff_t) lane * 4;
                    kp0 = kp[0]; kp1 = kp[1]; kp2 = kp[2]; kp3 = kp[3];
                } else {   // its tail block: its own dead key
                    const float* kd = rows.dead[qi] + (ptrdiff_t) lane * 4;
                    kp0 = kd[0]; kp1 = kd[1]; kp2 = kd[2]; kp3 = kd[3];
                }
                bool hi16 = false, hi8 = false;
                float c = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
                score_row_heads(sg, lane, kp0, kp1, kp2, kp3, q_idx + qi * IDX_HEADS * IDX_DIM + (ptrdiff_t) lane * 4,
                                hi16, hi8, c, e1, e2, e3);
                if (lane == 0) {
                    float score = 0.0f;
                    score += c > 0.0f ? c : 0.0f;
                    score += e1 > 0.0f ? e1 : 0.0f;
                    score += e2 > 0.0f ? e2 : 0.0f;
                    score += e3 > 0.0f ? e3 : 0.0f;
                    if (b == n_bid && n_kv % R != 0) score += 1e9f;
                    scores[qi * max_blocks + b] = score;
                }
            }
        });
    finish(stream, e, "qsa_block_scores_rows");
}

bool qsa_rows_pays(int n_rows, int64_t blocks, const QsaShapes& s, void* stream) {
    if (n_rows <= 1 || n_rows > kQsaRowsMax || blocks <= 0 || s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS ||
        s.idx_block != R)
        return false;
    auto& q = queue_for(stream);
    using Key = std::pair<int, int64_t>;
    static core::TimedCache<sycl::device, Key, bool> choices;
    const Key key{n_rows, blocks};
    if (const auto c = choices.get(q.get_device(), key)) return *c;
    if (core::timing_depth != 0 || q.ext_oneapi_get_state() == sycl::ext::oneapi::experimental::queue_state::recording)
        return false;
    const size_t nb = (size_t) blocks, nq = (size_t) n_rows;
    const size_t buf_n = nq * (nb * IDX_DIM + IDX_DIM + (size_t) IDX_HEADS * IDX_DIM) + nq * nb + 64;
    float* buf = sycl::malloc_device<float>(buf_n, q);
    int32_t* steps = sycl::malloc_device<int32_t>(nq * kStepCount, q);
    if (buf == nullptr || steps == nullptr) {
        sycl::free(buf, q);
        sycl::free(steps, q);
        return false;
    }
    float* pooled = buf;
    float* dead = pooled + nq * nb * IDX_DIM;
    float* qidx = dead + nq * IDX_DIM;
    float* scores = qidx + nq * (size_t) IDX_HEADS * IDX_DIM;
    q.fill(buf, 0.01f, buf_n);
    std::vector<int32_t> st(nq * kStepCount, 0);
    for (int r = 0; r < n_rows; ++r) {
        int32_t* p = st.data() + (size_t) r * kStepCount;
        p[kStepNKv] = (int32_t) (blocks * R);
        p[kStepNBid] = (int32_t) (blocks - 1);
        p[kStepWidth] = (int32_t) (blocks * R);
    }
    q.memcpy(steps, st.data(), st.size() * sizeof(int32_t)).wait_and_throw();
    QsaScoreRows rows;
    rows.n = n_rows;
    for (int r = 0; r < n_rows; ++r) {
        rows.pooled[r] = pooled + (size_t) r * nb * IDX_DIM;
        rows.dead[r] = dead + (size_t) r * IDX_DIM;
    }
    auto one_row = [&] {
        for (int r = 0; r < n_rows; ++r)
            qsa_block_scores(rows.pooled[r], rows.dead[r], qidx + (size_t) r * IDX_HEADS * IDX_DIM,
                             steps + (size_t) r * kStepCount, 1, blocks, s, scores + (size_t) r * nb, stream);
    };
    auto all_rows = [&] { qsa_block_scores_rows(rows, qidx, steps, n_rows, blocks, s, scores, stream); };
    const auto measured = core::timed_choice({{[&] { one_row(); return true; }}, {[&] { all_rows(); return true; }}},
                                             [&] { q.wait_and_throw(); }, 5, 1.05, 0.0);
    const bool on = measured.pick == 1;
    std::fprintf(stderr, "xestrata: QSA block scores %s (%d rows, %lld blocks; %.1f / %.1f us)\n",
                 on ? "one launch" : "a row a launch", n_rows, (long long) blocks, measured.seconds[0] * 1e6,
                 measured.seconds[1] * 1e6);
    sycl::free(buf, q);
    sycl::free(steps, q);
    return choices.put(q.get_device(), key, on);
}

void qsa_block_scores_rows(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps,
                           int64_t nq, int64_t max_blocks, const QsaShapes& s, float* scores, void* stream) {
    if (nq <= 0) return;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R)
        throw core::DeviceError("qsa_block_scores_rows: unsupported indexer geometry");
    static_assert(IDX_DIM == WARP * 4 && IDX_HEADS == 4, "the scatter below is for 4 heads of 4 values a lane");
    const size_t gx = size_t((max_blocks + SCORE_WARPS - 1) / SCORE_WARPS);
    const auto e = queue_for(stream).parallel_for(
        sycl::nd_range<1>(gx * (size_t) (SCORE_WARPS * WARP), (size_t) (SCORE_WARPS * WARP)),
        [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(SCORE_WARPS * WARP), sycl::reqd_sub_group_size(WARP)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int64_t b = int64_t(it.get_group(0)) * SCORE_WARPS + int64_t(sg.get_group_linear_id());
            const int64_t top = steps[(nq - 1) * kStepCount + kStepNBid];   // the last row's: the largest
            // the last row selects every cell, so every row does (the width is the cells up to a fixed count, and the
            // rows' cells rise): qsa_block_topk writes the identity without reading a score
            if (steps[(nq - 1) * kStepCount + kStepNKv] <= steps[(nq - 1) * kStepCount + kStepWidth]) return;
            if (b > top || b >= max_blocks) return;   // uniform over the sub-group
            const int lane = int(sg.get_local_linear_id());
            const bool hi16 = (lane & 16) != 0, hi8 = (lane & 8) != 0;
            const float* kpool = pooled + b * IDX_DIM + (ptrdiff_t) lane * 4;
            float k0 = 0.0f, k1 = 0.0f, k2 = 0.0f, k3 = 0.0f;
            if (b < top) { k0 = kpool[0]; k1 = kpool[1]; k2 = kpool[2]; k3 = kpool[3]; }   // a completed block's key
            for (int64_t qi = 0; qi < nq; ++qi) {
                const int32_t* st = steps + qi * kStepCount;
                const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid];
                if (b > n_bid) continue;   // uniform
                float kp0 = k0, kp1 = k1, kp2 = k2, kp3 = k3;
                if (b == n_bid) {   // this row's tail block: the dead key
                    const float* kd = dead + (ptrdiff_t) lane * 4;
                    kp0 = kd[0]; kp1 = kd[1]; kp2 = kd[2]; kp3 = kd[3];
                }
                const float* q = q_idx + qi * IDX_HEADS * IDX_DIM + (ptrdiff_t) lane * 4;
                float d[IDX_HEADS];
                for (int h = 0; h < IDX_HEADS; ++h) {
                    const float* q4 = q + (ptrdiff_t) h * IDX_DIM;
                    d[h] = kp0 * q4[0] + kp1 * q4[1] + kp2 * q4[2] + kp3 * q4[3];   // qsa_block_scores' expression
                }
                // qsa_block_scores sums each head over the lanes by xor 16, 8, 4, 2, 1.  The same pairs here, with the
                // heads spread: at 16 the low half keeps heads 0 and 1 and the high half 2 and 3, at 8 one head a
                // lane, then 4, 2, 1 - every partial sum is the same two operands (a + b == b + a), so the same bits
                const float s0 = strata_shfl_xor(sg, hi16 ? d[0] : d[2], 16);
                const float s1 = strata_shfl_xor(sg, hi16 ? d[1] : d[3], 16);
                const float a0 = (hi16 ? d[2] : d[0]) + s0, a1 = (hi16 ? d[3] : d[1]) + s1;
                const float s2 = strata_shfl_xor(sg, hi8 ? a0 : a1, 8);
                float c = (hi8 ? a1 : a0) + s2;   // head (hi16 ? 2 : 0) + (hi8 ? 1 : 0)
                for (int o = 4; o > 0; o >>= 1) c += strata_shfl_xor(sg, c, o);
                const float e1 = sycl::select_from_group(sg, c, 8), e2 = sycl::select_from_group(sg, c, 16),
                            e3 = sycl::select_from_group(sg, c, 24);
                if (lane == 0) {
                    float score = 0.0f;
                    score += c > 0.0f ? c : 0.0f;
                    score += e1 > 0.0f ? e1 : 0.0f;
                    score += e2 > 0.0f ? e2 : 0.0f;
                    score += e3 > 0.0f ? e3 : 0.0f;
                    if (b == n_bid && n_kv % R != 0) score += 1e9f;
                    scores[qi * max_blocks + b] = score;
                }
            }
        });
    finish(stream, e, "qsa_block_scores_rows");
}

namespace {
// upstream 65ce3299 (STRATA_SELECT_SIMT=1): the block scores below each query's n_bid as an FP32 tiled GEMM - rows
// (query, indexer head) x columns (blocks), K = 128 through local memory in steps of 32, 2 queries x 4 heads x 4 blocks
// a work-item, relu per head summed in registers.  The warp kernel spends 5 sub-group shuffles on 4 products.  FP32 in
// another summation order, so not the warp kernel's bits (upstream keeps it opt-in; here the default, faster on both
// cards measured).
constexpr int SM_QT = 32, SM_NB = 64, SM_KC = 32, SM_QS = SM_QT * IDX_HEADS + 4, SM_KS = SM_NB + 4;
template<bool Fast>
sycl::event block_scores_simt(sycl::queue& q, const float* pooled, const float* q_idx, const int32_t* steps, int64_t nq,
                              int64_t max_blocks, int64_t reach, float* out) {
    const size_t gb = (size_t) ((reach + SM_NB - 1) / SM_NB), gq = (size_t) ((nq + SM_QT - 1) / SM_QT);
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> qs(sycl::range<1>((size_t) SM_KC * SM_QS), h);
        sycl::local_accessor<float, 1> ks(sycl::range<1>((size_t) SM_KC * SM_KS), h);
        h.parallel_for(sycl::nd_range<2>({gq, gb * 256}, {1, 256}),
                       [=](sycl::nd_item<2> it) [[sycl::reqd_work_group_size(1, 256)]] {
            const int64_t q0 = (int64_t) it.get_group(0) * SM_QT, b0 = (int64_t) it.get_group(1) * SM_NB;
            const int64_t qlast = (q0 + SM_QT < nq ? q0 + SM_QT : nq) - 1;
            const int64_t last_block = steps[qlast * kStepCount + kStepNBid];
            if (b0 >= last_block) return;   // n_bid rises with the position: the whole group
            const int tid = (int) it.get_local_id(1), tx = tid & 15, ty = tid >> 4;
            // Spread simultaneous reads from each lane's 8 query rows and 4 key columns over the banks.
            // Only local-memory addresses change: each accumulator still takes the same ordered FP32 FMAs.
            auto q_col = [](int r) { return Fast ? ((r & 7) * 16 + (r >> 3)) : r; };
            auto k_col = [](int c) { return Fast ? ((c & 3) * 16 + (c >> 2)) : c; };
            float acc[8][4] = {};
            for (int kc = 0; kc < IDX_DIM; kc += SM_KC) {
                for (int i = 0; i < 4; ++i) {   // the query rows: 128 x 8 float4
                    const int idx = tid + i * 256, r = idx >> 3, k4 = idx & 7;
                    sycl::float4 v(0.0f);
                    if (q0 + (r >> 2) < nq)
                        v = *reinterpret_cast<const sycl::float4*>(q_idx + (q0 * IDX_HEADS + r) * IDX_DIM + (int64_t) (kc + k4 * 4));
                    qs[(k4 * 4 + 0) * SM_QS + q_col(r)] = v.x(); qs[(k4 * 4 + 1) * SM_QS + q_col(r)] = v.y();
                    qs[(k4 * 4 + 2) * SM_QS + q_col(r)] = v.z(); qs[(k4 * 4 + 3) * SM_QS + q_col(r)] = v.w();
                }
                for (int i = 0; i < 2; ++i) {   // the pooled keys: 64 x 8 float4
                    const int idx = tid + i * 256, c = idx >> 3, k4 = idx & 7;
                    sycl::float4 v(0.0f);
                    if (b0 + c < (Fast ? sycl::min(reach, last_block) : reach)) v = *reinterpret_cast<const sycl::float4*>(pooled + (b0 + c) * IDX_DIM + (int64_t) (kc + k4 * 4));
                    ks[(k4 * 4 + 0) * SM_KS + k_col(c)] = v.x(); ks[(k4 * 4 + 1) * SM_KS + k_col(c)] = v.y();
                    ks[(k4 * 4 + 2) * SM_KS + k_col(c)] = v.z(); ks[(k4 * 4 + 3) * SM_KS + k_col(c)] = v.w();
                }
                sycl::group_barrier(it.get_group());
#pragma unroll 8
                for (int k = 0; k < SM_KC; ++k) {
                    float qr[8], kr[4];
                    for (int i = 0; i < 8; ++i) qr[i] = qs[k * SM_QS + q_col(ty * 8 + i)];
                    for (int j = 0; j < 4; ++j) kr[j] = ks[k * SM_KS + k_col(tx * 4 + j)];
                    for (int i = 0; i < 8; ++i)
                        for (int j = 0; j < 4; ++j) acc[i][j] = sycl::fma(qr[i], kr[j], acc[i][j]);
                }
                if (!Fast || kc + SM_KC < IDX_DIM) sycl::group_barrier(it.get_group());
            }
            for (int i = 0; i < 2; ++i) {
                const int64_t qq = q0 + (int64_t) (ty * 2 + i);
                if (qq >= nq) continue;
                const int64_t n_bid = steps[qq * kStepCount + kStepNBid];
                for (int j = 0; j < 4; ++j) {
                    const int64_t b = b0 + (int64_t) (tx * 4 + j);
                    if (b >= n_bid || b >= max_blocks) continue;
                    float sc = 0.0f;
                    for (int hh = 0; hh < IDX_HEADS; ++hh) {
                        const float d = acc[i * 4 + hh][j];
                        sc += d > 0.0f ? d : 0.0f;
                    }
                    out[qq * max_blocks + b] = sc;
                }
            }
        });
    });
}
// Three-way BF16 split WMMA scorer for RDNA3/RDNA4 (upstream STRATA_SELECT_WMMA): exact hi+mid+lo BF16 split of both
// operands and six WMMA products per head (corrections kept separate from hi*hi) for FP32-level accuracy at matrix-core
// throughput.
constexpr int WQT = 16, WITER = 4, WMMA_QS = IDX_DIM + 8;
#if STRATA_AMD_WMMA
inline void split3_bf16(float x, uint16_t& hi, uint16_t& mid, uint16_t& lo) {
    const uint32_t h = sycl::bit_cast<uint32_t>(x) & 0xffff0000u;
    const float r1 = x - sycl::bit_cast<float>(h);
    const uint32_t m = sycl::bit_cast<uint32_t>(r1) & 0xffff0000u;
    const uint32_t l = sycl::bit_cast<uint32_t>(r1 - sycl::bit_cast<float>(m)) & 0xffff0000u;
    hi = static_cast<uint16_t>(h >> 16);
    mid = static_cast<uint16_t>(m >> 16);
    lo = static_cast<uint16_t>(l >> 16);
}
#endif

struct BlockScoresWmmaKernel {
    const float* pooled;
    const float* q_idx;
    const int32_t* steps;
    int64_t nq;
    int64_t max_blocks;
    int64_t reach;
    float* out;
    sycl::local_accessor<uint16_t, 1> sq;
    sycl::local_accessor<int, 1> s_nbid;

    [[sycl::reqd_work_group_size(1, 128), sycl::reqd_sub_group_size(WARP)]]
    void operator()(sycl::nd_item<2> it) const {
#if STRATA_AMD_WMMA
        const sycl::sub_group sg = it.get_sub_group();
        const int t = int(it.get_local_id(1)), lane = int(sg.get_local_linear_id()), warp = t >> 5;
        const int l16 = lane & 15, g = lane >> 4;
        const int64_t q0 = int64_t(it.get_group(0)) * WQT;
        auto sq_at = [&](int p, int hd, int qr, int d) -> uint16_t& {
            return sq[(((size_t) p * IDX_HEADS + (size_t) hd) * WQT + (size_t) qr) * WMMA_QS + (size_t) d];
        };
        for (int i = t; i < WQT * IDX_HEADS * IDX_DIM / 4; i += 128) {
            const int row = i / (IDX_DIM / 4), c = i % (IDX_DIM / 4);
            const int qr = row / IDX_HEADS, hd = row % IDX_HEADS;
            sycl::float4 v(0.0f);
            if (q0 + qr < nq)
                v = *reinterpret_cast<const sycl::float4*>(q_idx + (q0 + qr) * IDX_HEADS * IDX_DIM +
                                                           (int64_t) hd * IDX_DIM + (int64_t) c * 4);
            const float x[4] = {v.x(), v.y(), v.z(), v.w()};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint16_t hb, mb, lb;
                split3_bf16(x[j], hb, mb, lb);
                sq_at(0, hd, qr, c * 4 + j) = hb;
                sq_at(1, hd, qr, c * 4 + j) = mb;
                sq_at(2, hd, qr, c * 4 + j) = lb;
            }
        }
        if (t < WQT) s_nbid[t] = q0 + t < nq ? steps[(q0 + t) * kStepCount + kStepNBid] : 0;
        sycl::group_barrier(it.get_group());
        int hi_nbid = 0;
#pragma unroll
        for (int i = 0; i < WQT; ++i) hi_nbid = hi_nbid > s_nbid[i] ? hi_nbid : s_nbid[i];
        const int64_t qi = q0 + l16;
        const int nb_q = s_nbid[l16];
        for (int iter = 0; iter < WITER; ++iter) {
            const int64_t b0 = (((int64_t) it.get_group(1) * WITER + iter) * 4 + warp) * 16;
            if (b0 >= reach || b0 >= hi_nbid) break;
            const int64_t row = b0 + l16;
            const bool rv = row < hi_nbid && row < max_blocks;
            const float* kp = pooled + (rv ? row : 0) * IDX_DIM + g * xe::wmma::KOFF;
            xe::wmma::C acc[IDX_HEADS], cor[IDX_HEADS];
#pragma unroll
            for (int hd = 0; hd < IDX_HEADS; ++hd) {
                xe::wmma::fill(sg, acc[hd], 0.0f);
                xe::wmma::fill(sg, cor[hd], 0.0f);
            }
#pragma unroll 2
            for (int kk = 0; kk < IDX_DIM / 16; ++kk) {
                xe::wmma::A<uint16_t> Ah, Am, Al;
#pragma unroll
                for (int j = 0; j < xe::wmma::KN / 4; ++j) {
                    sycl::float4 kv(0.0f);
                    if (rv) kv = *reinterpret_cast<const sycl::float4*>(kp + kk * 16 + 4 * j);
                    const float xv[4] = {kv.x(), kv.y(), kv.z(), kv.w()};
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        uint16_t hb, mb, lb;
                        split3_bf16(xv[e], hb, mb, lb);
                        Ah.v[4 * j + e] = sycl::bit_cast<short>(hb);
                        Am.v[4 * j + e] = sycl::bit_cast<short>(mb);
                        Al.v[4 * j + e] = sycl::bit_cast<short>(lb);
                    }
                }
#pragma unroll
                for (int hd = 0; hd < IDX_HEADS; ++hd) {
                    xe::wmma::Bc<uint16_t> Bh, Bm, Bl;
                    const size_t base0 = (((size_t) 0 * IDX_HEADS + (size_t) hd) * WQT + (size_t) l16) * WMMA_QS +
                                         (size_t) (kk * 16 + g * xe::wmma::KOFF);
                    const size_t base1 = base0 + (size_t) IDX_HEADS * WQT * WMMA_QS;
                    const size_t base2 = base1 + (size_t) IDX_HEADS * WQT * WMMA_QS;
                    std::memcpy(&Bh.v, &sq[base0], sizeof(Bh.v));
                    std::memcpy(&Bm.v, &sq[base1], sizeof(Bm.v));
                    std::memcpy(&Bl.v, &sq[base2], sizeof(Bl.v));
                    xe::wmma::mad<uint16_t>(sg, cor[hd], Al, Bh, cor[hd]);
                    xe::wmma::mad<uint16_t>(sg, cor[hd], Ah, Bl, cor[hd]);
                    xe::wmma::mad<uint16_t>(sg, cor[hd], Am, Bm, cor[hd]);
                    xe::wmma::mad<uint16_t>(sg, cor[hd], Ah, Bm, cor[hd]);
                    xe::wmma::mad<uint16_t>(sg, cor[hd], Am, Bh, cor[hd]);
                    xe::wmma::mad<uint16_t>(sg, acc[hd], Ah, Bh, acc[hd]);
                }
            }
            if (qi < nq) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int64_t b = b0 + xe::wmma::row_of(g, i);
                    if (b >= nb_q || b >= max_blocks) continue;
                    float score = 0.0f;
#pragma unroll
                    for (int hd = 0; hd < IDX_HEADS; ++hd) {
                        const float d = acc[hd].v[i] + cor[hd].v[i];
                        score += d > 0.0f ? d : 0.0f;
                    }
                    out[qi * max_blocks + b] = score;
                }
            }
        }
#else
        (void) it;
#endif
    }
};

sycl::event block_scores_wmma(sycl::queue& q, const float* pooled, const float* q_idx, const int32_t* steps, int64_t nq,
                              int64_t max_blocks, int64_t reach, float* out) {
    constexpr int64_t kBlocksPerGroup = (int64_t) WITER * 4 * 16;
    const size_t gb = (size_t) ((reach + kBlocksPerGroup - 1) / kBlocksPerGroup);
    const size_t gq = (size_t) ((nq + WQT - 1) / WQT);
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint16_t, 1> sq(sycl::range<1>((size_t) 3 * IDX_HEADS * WQT * WMMA_QS), h);
        sycl::local_accessor<int, 1> s_nbid(sycl::range<1>(WQT), h);
        h.parallel_for(sycl::nd_range<2>({gq, gb * 128}, {1, 128}),
                       BlockScoresWmmaKernel{pooled, q_idx, steps, nq, max_blocks, reach, out, sq, s_nbid});
    });
}

// Unified capability-dispatched BF16 matrix-core block scorer across Intel Xe2/Xe1 XMX, NVIDIA SM80+ Tensor Cores,
// and AMD RDNA3/4 WMMA. Computes 16 queries (64 q-head rows) x 64 pooled blocks per WG in 16 KiB SLM/SMEM/LDS,
// eliminating the O(N^2) FP32 SIMT / 6-WMMA 3-split bottleneck at 32k-256k contexts across all 3 GPU vendors.
namespace sel_mx = sycl::ext::oneapi::experimental::matrix;
using sel_bf16_t = sycl::ext::oneapi::bfloat16;

template <int TM_, int TN_, int TK_, int SG_>
struct SelBf16JmOps {
    static constexpr int TM = TM_, TN = TN_, TK = TK_, SG = SG_;
    using A = sel_mx::joint_matrix<sycl::sub_group, sel_bf16_t, sel_mx::use::a, TM, TK, sel_mx::layout::row_major>;
    using Bc = sel_mx::joint_matrix<sycl::sub_group, sel_bf16_t, sel_mx::use::b, TK, TN, sel_mx::layout::col_major>;
    using C = sel_mx::joint_matrix<sycl::sub_group, float, sel_mx::use::accumulator, TM, TN>;
    static void zero(sycl::sub_group sg, C& c) { sel_mx::joint_matrix_fill(sg, c, 0.0f); }
    static void load_a(sycl::sub_group sg, A& a, uint16_t* local_p, size_t ld) {
        auto mp = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
            reinterpret_cast<sel_bf16_t*>(local_p));
        sel_mx::joint_matrix_load(sg, a, mp, ld);
    }
    static void load_b(sycl::sub_group sg, Bc& b, uint16_t* local_p, size_t ld) {
        auto mp = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
            reinterpret_cast<sel_bf16_t*>(local_p));
        sel_mx::joint_matrix_load(sg, b, mp, ld);
    }
    static void mad(sycl::sub_group sg, C& c, A& a, Bc& b) { sel_mx::joint_matrix_mad(sg, c, a, b, c); }
    static void store(sycl::sub_group sg, C& c, float* local_p, size_t ld) {
        auto mp = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
            local_p);
        sel_mx::joint_matrix_store(sg, c, mp, ld, sel_mx::layout::row_major);
    }
};

#if STRATA_AMD_WMMA
struct SelBf16WmOps {
    static constexpr int TM = 16, TN = 16, TK = 16, SG = 32;
    using A = xe::wmma::A<uint16_t>;
    using Bc = xe::wmma::Bc<uint16_t>;
    using C = xe::wmma::C;
    static void zero(sycl::sub_group sg, C& c) { xe::wmma::fill(sg, c, 0.0f); }
    static void load_a(sycl::sub_group sg, A& a, uint16_t* local_p, size_t ld) {
        xe::wmma::load<uint16_t>(sg, a, local_p, ld);
    }
    static void load_b(sycl::sub_group sg, Bc& b, uint16_t* local_p, size_t ld) {
        xe::wmma::load<uint16_t>(sg, b, local_p, ld);
    }
    static void mad(sycl::sub_group sg, C& c, A& a, Bc& b) { xe::wmma::mad(sg, c, a, b, c); }
    static void store(sycl::sub_group sg, C& c, float* local_p, size_t ld) { xe::wmma::store(sg, c, local_p, ld); }
};
#else
using SelBf16WmOps = SelBf16JmOps<16, 16, 16, 32>;
#endif

template <int P> struct SelBf16Path;
template <> struct SelBf16Path<0> { using Ops = SelBf16JmOps<8, 16, 16, 16>; static constexpr int WGM = 8, WGN = 2, SGM = 2, SGN = 2; };
template <> struct SelBf16Path<1> { using Ops = SelBf16JmOps<8, 8, 16, 8>;   static constexpr int WGM = 8, WGN = 2, SGM = 2, SGN = 4; };
template <> struct SelBf16Path<2> { using Ops = SelBf16JmOps<16, 16, 16, 32>; static constexpr int WGM = 4, WGN = 2, SGM = 2, SGN = 2; };
template <> struct SelBf16Path<3> { using Ops = SelBf16WmOps;                 static constexpr int WGM = 4, WGN = 2, SGM = 1, SGN = 2; };

#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
[[maybe_unused]] constexpr bool built_sel_bf16_path(int p) { return p == 2 && (STRATA_NV_ARCH == 0 || STRATA_NV_ARCH >= 800); }
#elif defined(__SYCL_DEVICE_ONLY__) && defined(__AMDGCN__)
[[maybe_unused]] constexpr bool built_sel_bf16_path(int p) { return p == 3 && STRATA_AMD_WMMA; }
#else
[[maybe_unused]] constexpr bool built_sel_bf16_path(int p) { return p == 0 || p == 1; }
#endif

inline int detect_sel_bf16_path(const sycl::device& d) {
    if (no_xmx() || no_bf16_mma()) return -1;
    if (has_form(d, MatrixForm::wmma)) return 3;
    struct S { int m, n, k, sg; };
    const S shapes[] = {{8, 16, 16, 16}, {8, 8, 16, 8}, {16, 16, 16, 32}};
    for (int i = 0; i < 3; ++i) {
        const S& s = shapes[i];
        if (!xe::has_sub_group(d, (size_t) s.sg)) continue;
        for (const auto& c : matrix_combinations(d)) {
            const bool m = c.msize == (size_t) s.m || (c.msize == 0 && c.max_msize >= (size_t) s.m);
            const bool n = c.nsize == (size_t) s.n || (c.nsize == 0 && c.max_nsize >= (size_t) s.n);
            const bool k = c.ksize == (size_t) s.k || (c.ksize == 0 && c.max_ksize >= (size_t) s.k);
            if (c.atype == sel_mx::matrix_type::bf16 && c.btype == sel_mx::matrix_type::bf16 &&
                c.ctype == sel_mx::matrix_type::fp32 && c.dtype == sel_mx::matrix_type::fp32 && m && n && k)
                return i;
        }
    }
    return -1;
}

template <int P, bool OutBf16 = false>
struct BlockScoresBf16Kernel {
    using Path = SelBf16Path<P>;
    using Ops = typename Path::Ops;
    [[maybe_unused]] static constexpr int TM = Ops::TM, TN = Ops::TN, TK = Ops::TK, SG = Ops::SG;
    [[maybe_unused]] static constexpr int WGM = Path::WGM, WGN = Path::WGN, SGM = Path::SGM, SGN = Path::SGN;
    static constexpr int NSG = WGM * WGN;
    static constexpr int WG = NSG * SG;
    static constexpr int BM = WGM * SGM * TM;      // 128 (= 32 queries x 4 heads) or 64 (= 16 queries x 4 heads)
    static constexpr int BN = WGN * SGN * TN;      // 64 blocks (exact coalesced 256B stores)
    static constexpr int kEpiPasses = BM / 64;     // 2 for BM=128, 1 for BM=64 (16 KiB SLM epilogue)
    static constexpr int BM_PASS = 64;
    static constexpr int QT = BM / IDX_HEADS;      // 32 or 16 queries
    static constexpr int QT_PASS = BM_PASS / IDX_HEADS;  // 16 queries per epilogue pass
    [[maybe_unused]] static constexpr int BK = 32;
    [[maybe_unused]] static constexpr int LD = BK + 8;  // 40 halves (80 B, bank-conflict padded)
    static constexpr size_t kABBytes = (size_t) (BM + BN) * (size_t) LD * sizeof(uint16_t);  // <= 15360 B
    static constexpr size_t kOutBytes = (size_t) BM_PASS * (size_t) BN * sizeof(float);      // 16384 B
    static constexpr size_t kSmemBytes = kABBytes > kOutBytes ? kABBytes : kOutBytes;
    static constexpr size_t kSmemV4 = (kSmemBytes + 15u) / 16u;
    static_assert((BM == 64 || BM == 128) && BN == 64 && (WGM % kEpiPasses == 0));

    const uint16_t* pooled_bf;
    const uint16_t* q_bf;
    const int32_t* steps;
    int64_t nq;
    int64_t max_blocks;
    int64_t reach;
    std::conditional_t<OutBf16, uint16_t*, float*> out;
    sycl::local_accessor<sycl::vec<uint32_t, 4>, 1> smem;

    [[sycl::reqd_work_group_size(1, WG), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(SG))]]
    void operator()(sycl::nd_item<2> it) const {
        if constexpr (!built_sel_bf16_path(P)) {
            (void) it;
            return;
        } else {
            const auto grp = it.get_group();
            const auto sg = it.get_sub_group();
            const int64_t b0 = (int64_t) it.get_group(0) * BN;
            const int64_t q0 = (int64_t) it.get_group(1) * QT;
            const int64_t qlast = (q0 + QT < nq ? q0 + QT : nq) - 1;
            const int64_t last_block = steps[qlast * kStepCount + kStepNBid];
            if (b0 >= last_block) return;

            const int tid = (int) it.get_local_id(1);
            const int sg_id = (int) sg.get_group_linear_id();
            const int sg_m = sg_id / WGN;
            const int sg_n = sg_id - sg_m * WGN;

            auto* sm_bytes = reinterpret_cast<uint8_t*>(
                smem.template get_multi_ptr<sycl::access::decorated::no>().get());
            auto* s_a = reinterpret_cast<uint16_t*>(sm_bytes);
            auto* s_b = s_a + (size_t) BM * LD;

            typename Ops::C acc[SGM][SGN];
#pragma unroll
            for (int mi = 0; mi < SGM; ++mi) {
#pragma unroll
                for (int ni = 0; ni < SGN; ++ni) Ops::zero(sg, acc[mi][ni]);
            }

            const int64_t b_lim = reach < last_block ? reach : last_block;
            constexpr int kQVecs = (BM * BK) / 8;   // 16B loads (8 bf16 each): 512 for BM=128, 256 for BM=64
            constexpr int kKVecs = (BN * BK) / 8;   // 16B loads (8 bf16 each): 256 for BN=64
            for (int kc = 0; kc < IDX_DIM; kc += BK) {
                for (int idx = tid; idx < kQVecs; idx += WG) {
                    const int r = idx >> 2;         // 0..BM-1
                    const int k8 = (idx & 3) * 8;   // 0, 8, 16, 24
                    sycl::uint4 qv(0u);
                    if (q0 + (r >> 2) < nq) {
                        qv = *reinterpret_cast<const sycl::uint4*>(
                            q_bf + (q0 * IDX_HEADS + r) * IDX_DIM + (int64_t) (kc + k8));
                    }
                    *reinterpret_cast<sycl::uint4*>(s_a + (size_t) r * LD + k8) = qv;
                }
                for (int idx = tid; idx < kKVecs; idx += WG) {
                    const int c = idx >> 2;         // 0..BN-1
                    const int k8 = (idx & 3) * 8;   // 0, 8, 16, 24
                    sycl::uint4 kv(0u);
                    if (b0 + c < b_lim) {
                        kv = *reinterpret_cast<const sycl::uint4*>(
                            pooled_bf + (b0 + c) * IDX_DIM + (int64_t) (kc + k8));
                    }
                    *reinterpret_cast<sycl::uint4*>(s_b + (size_t) c * LD + k8) = kv;
                }
                sycl::group_barrier(grp);

#pragma unroll
                for (int kk = 0; kk < BK / TK; ++kk) {
                    typename Ops::A af[SGM];
#pragma unroll
                    for (int mi = 0; mi < SGM; ++mi) {
                        const int row_off = (sg_m * SGM + mi) * TM;
                        Ops::load_a(sg, af[mi], s_a + (size_t) row_off * LD + (size_t) (kk * TK), LD);
                    }
#pragma unroll
                    for (int ni = 0; ni < SGN; ++ni) {
                        typename Ops::Bc bf;
                        const int col_off = (sg_n * SGN + ni) * TN;
                        Ops::load_b(sg, bf, s_b + (size_t) col_off * LD + (size_t) (kk * TK), LD);
#pragma unroll
                        for (int mi = 0; mi < SGM; ++mi) Ops::mad(sg, acc[mi][ni], af[mi], bf);
                    }
                }
                sycl::group_barrier(grp);
            }

            // 1- or 2-pass M-epilogue reusing the 16 KiB SLM (keeps 4 WGs/SM & high CU occupancy).
            auto* s_c = reinterpret_cast<float*>(sm_bytes);
            constexpr int WGM_PASS = WGM / kEpiPasses;
            const int sg_m_pass = sg_m / WGM_PASS;
            const int sg_m_loc = sg_m - sg_m_pass * WGM_PASS;
            for (int pass = 0; pass < kEpiPasses; ++pass) {
                if (kEpiPasses == 1 || sg_m_pass == pass) {
#pragma unroll
                    for (int mi = 0; mi < SGM; ++mi) {
                        const int row_off = (sg_m_loc * SGM + mi) * TM;
#pragma unroll
                        for (int ni = 0; ni < SGN; ++ni) {
                            const int col_off = (sg_n * SGN + ni) * TN;
                            Ops::store(sg, acc[mi][ni], s_c + (size_t) row_off * BN + (size_t) col_off, BN);
                        }
                    }
                }
                sycl::group_barrier(grp);

                for (int idx = tid; idx < QT_PASS * BN; idx += WG) {
                    const int qi_loc = idx >> 6;  // 0..15
                    const int bi_loc = idx & 63;  // 0..63
                    const int64_t qq = q0 + (int64_t) (pass * QT_PASS + qi_loc);
                    const int64_t b = b0 + (int64_t) bi_loc;
                    if (qq < nq && b < max_blocks && b < steps[qq * kStepCount + kStepNBid]) {
                        const float* p = s_c + (size_t) (qi_loc * IDX_HEADS) * BN + bi_loc;
                        float sc = 0.0f;
#pragma unroll
                        for (int hh = 0; hh < IDX_HEADS; ++hh) {
                            const float d = p[(size_t) hh * BN];
                            sc += d > 0.0f ? d : 0.0f;
                        }
                        if constexpr (OutBf16) out[qq * max_blocks + b] = bf16_from_f32(sc);
                        else out[qq * max_blocks + b] = sc;
                    }
                }
                if (pass + 1 < kEpiPasses) sycl::group_barrier(grp);
            }
        }
    }
};

// Native SM80+ PTX BF16 block scorer (BM=128 = 32q x 4h, BN=64, BK=32, 8 warps, 2-stage cp.async + XOR-swizzled
// ldsm4 + mma_f16<true> + zero-SMEM shuffle ReLU epilogue, 4 barriers total vs 9 in joint_matrix path).
template <bool OutBf16 = false>
struct BlockScoresBf16NvKernel {
    static constexpr int BM = 128;
    static constexpr int BN = 64;
    static constexpr int BK = 32;
    static constexpr int WG = 256;
    static constexpr int kStages = 2;
    static constexpr int QT = BM / IDX_HEADS;
    static constexpr int kRowBytes = BK * 2;
    static constexpr int kSaBytes = BM * kRowBytes;
    static constexpr int kSbBytes = BN * kRowBytes;
    static constexpr int kStageBytes = kSaBytes + kSbBytes;
    static constexpr int kNbidBytes = QT * 4;
    static constexpr size_t kSmemBytes = (size_t) kStages * (size_t) kStageBytes + (size_t) kNbidBytes;
    static constexpr size_t kSmemV4 = (kSmemBytes + 15u) / 16u;

    const uint16_t* pooled_bf;
    const uint16_t* q_bf;
    const int32_t* steps;
    int64_t nq;
    int64_t max_blocks;
    int64_t reach;
    std::conditional_t<OutBf16, uint16_t*, float*> out;
    sycl::local_accessor<sycl::vec<uint32_t, 4>, 1> smem;

    [[sycl::reqd_work_group_size(1, WG), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(32))]]
    void operator()(sycl::nd_item<2> it) const {
#if STRATA_NV_MMA
        const auto grp = it.get_group();
        const auto sg = it.get_sub_group();
        const int64_t b0 = (int64_t) it.get_group(0) * BN;
        const int64_t q0 = (int64_t) it.get_group(1) * QT;
        const int64_t qlast = (q0 + QT < nq ? q0 + QT : nq) - 1;
        const int64_t last_block = steps[qlast * kStepCount + kStepNBid];
        if (b0 >= last_block) return;

        const int tid = (int) it.get_local_id(1);
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int wm = warp >> 1;  // 0..3 (8 queries/warp)
        const int wn = warp & 1;   // 0..1 (32 blocks/warp)
        const int l_row = lane & 15;
        const int l_hi = lane >> 4;
        const int gi = lane >> 2;
        const int tig = lane & 3;

        auto* base_u8 = reinterpret_cast<uint8_t*>(
            smem.template get_multi_ptr<sycl::access::decorated::no>().get());
        auto* s_nbid = reinterpret_cast<int32_t*>(base_u8 + (size_t) kStages * (size_t) kStageBytes);
        if (tid < QT) s_nbid[tid] = (q0 + tid < nq) ? steps[(q0 + tid) * kStepCount + kStepNBid] : 0;

        const int ld_r = tid >> 2;  // 0..63
        const int ld_c16 = tid & 3;
        const int ld_sw = ld_c16 ^ (ld_r & 3);
        const int64_t b_lim = reach < last_block ? reach : last_block;
        const bool a0_ok = (q0 + (ld_r >> 2)) < nq;
        const bool a1_ok = (q0 + ((ld_r + 64) >> 2)) < nq;
        const bool b_ok = (b0 + ld_r) < b_lim;

        auto issue_stage = [&](int step, int stage) {
            const int64_t kc = (int64_t) step * BK + (int64_t) ld_c16 * 8;
            uint8_t* st = base_u8 + (size_t) stage * (size_t) kStageBytes;
            uint8_t* sA = st;
            uint8_t* sB = st + kSaBytes;
            xe::nv::cp_async_cg(sA + (size_t) (ld_r * kRowBytes + ld_sw * 16),
                                a0_ok ? (q_bf + (q0 * IDX_HEADS + ld_r) * IDX_DIM + kc) : q_bf, a0_ok);
            xe::nv::cp_async_cg(sA + (size_t) ((ld_r + 64) * kRowBytes + ld_sw * 16),
                                a1_ok ? (q_bf + (q0 * IDX_HEADS + ld_r + 64) * IDX_DIM + kc) : q_bf, a1_ok);
            xe::nv::cp_async_cg(sB + (size_t) (ld_r * kRowBytes + ld_sw * 16),
                                b_ok ? (pooled_bf + (b0 + ld_r) * IDX_DIM + kc) : pooled_bf, b_ok);
            xe::nv::cp_async_commit();
        };

        issue_stage(0, 0);
        float acc[2][4][4] = {};
        for (int step = 0; step < IDX_DIM / BK; ++step) {
            const int cur = step & 1;
            xe::nv::cp_async_wait<0>();
            sycl::group_barrier(grp);
            if (step + 1 < IDX_DIM / BK) issue_stage(step + 1, cur ^ 1);

            const uint8_t* st = base_u8 + (size_t) cur * (size_t) kStageBytes;
            const uint8_t* sA = st;
            const uint8_t* sB = st + kSaBytes;
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const int col_c = kk * 2 + l_hi;
                uint32_t af[2][4];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    const int ar = wm * 32 + mt * 16 + l_row;
                    const int sw = col_c ^ (ar & 3);
                    xe::nv::ldsm4(af[mt], xe::nv::smem_addr(sA + (size_t) (ar * kRowBytes + sw * 16)));
                }
#pragma unroll
                for (int nb = 0; nb < 2; ++nb) {
                    const int br = wn * 32 + nb * 16 + l_row;
                    const int sw = col_c ^ (br & 3);
                    uint32_t bf[4];
                    xe::nv::ldsm4(bf, xe::nv::smem_addr(sB + (size_t) (br * kRowBytes + sw * 16)));
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        xe::nv::mma_f16<true>(acc[mt][nb * 2 + 0], af[mt], bf[0], bf[2]);
                        xe::nv::mma_f16<true>(acc[mt][nb * 2 + 1], af[mt], bf[1], bf[3]);
                    }
                }
            }
        }

        const bool vec_ok =
            ((max_blocks & 1) == 0) && ((reinterpret_cast<uintptr_t>(out) & (OutBf16 ? 3u : 7u)) == 0u);
        auto emit_pair = [&](int qi_loc, int64_t col0, float v0, float v1) {
            const int64_t qq = q0 + (int64_t) qi_loc;
            if (qq >= nq) return;
            const int64_t nbid = (int64_t) s_nbid[qi_loc];
            const int64_t lim = nbid < max_blocks ? nbid : max_blocks;
            if (vec_ok && col0 + 1 < lim) {
                if constexpr (OutBf16) {
                    const uint32_t p = (uint32_t) bf16_from_f32(v0) | ((uint32_t) bf16_from_f32(v1) << 16);
                    *reinterpret_cast<uint32_t*>(out + qq * max_blocks + col0) = p;
                } else {
                    *reinterpret_cast<sycl::float2*>(out + qq * max_blocks + col0) = sycl::float2(v0, v1);
                }
            } else {
                if (col0 < lim) {
                    if constexpr (OutBf16) out[qq * max_blocks + col0] = bf16_from_f32(v0);
                    else out[qq * max_blocks + col0] = v0;
                }
                if (col0 + 1 < lim) {
                    if constexpr (OutBf16) out[qq * max_blocks + col0 + 1] = bf16_from_f32(v1);
                    else out[qq * max_blocks + col0 + 1] = v1;
                }
            }
        };

#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int qi0_loc = wm * 8 + mt * 4 + (gi >> 2);
            const int qi1_loc = qi0_loc + 2;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int64_t col0 = b0 + (int64_t) (wn * 32 + nt * 8 + tig * 2);
                float s00 = acc[mt][nt][0] > 0.0f ? acc[mt][nt][0] : 0.0f;
                float s01 = acc[mt][nt][1] > 0.0f ? acc[mt][nt][1] : 0.0f;
                float s10 = acc[mt][nt][2] > 0.0f ? acc[mt][nt][2] : 0.0f;
                float s11 = acc[mt][nt][3] > 0.0f ? acc[mt][nt][3] : 0.0f;
                s00 += strata_shfl_xor(sg, s00, 4);
                s01 += strata_shfl_xor(sg, s01, 4);
                s10 += strata_shfl_xor(sg, s10, 4);
                s11 += strata_shfl_xor(sg, s11, 4);
                s00 += strata_shfl_xor(sg, s00, 8);
                s01 += strata_shfl_xor(sg, s01, 8);
                s10 += strata_shfl_xor(sg, s10, 8);
                s11 += strata_shfl_xor(sg, s11, 8);
                if ((gi & 3) == 0) {
                    emit_pair(qi0_loc, col0, s00, s01);
                    emit_pair(qi1_loc, col0, s10, s11);
                }
            }
        }
#else
        (void) it;
#endif
    }
};

// 2-stage XOR-swizzled RDNA3/4 WMMA BF16 block scorer (BM=128 = 32q x 4h, BN=64, BK=64, 8 waves = 256 threads,
// 49 KiB LDS -> 2 barriers total for K=128 and zero-LDS / zero-shuffle register epilogue on RDNA4).
template <bool OutBf16 = false>
struct BlockScoresBf16WmKernel {
    static constexpr int WGM = 4, WGN = 2, SGM = 2, SGN = 2;
    static constexpr int NSG = WGM * WGN;
    static constexpr int WG = NSG * 32;
    static constexpr int BM = WGM * SGM * 16;  // 128 (= 32 queries x 4 heads)
    static constexpr int BN = WGN * SGN * 16;  // 64 blocks
    static constexpr int BK = 64;
    static constexpr int QT = BM / IDX_HEADS;
    static constexpr size_t kSaHalves = (size_t) BM * BK;          // 8192 halves (16 KiB)
    static constexpr size_t kSbHalves = (size_t) BN * BK;          // 4096 halves (8 KiB)
    static constexpr size_t kStageHalves = kSaHalves + kSbHalves;  // 12288 halves (24 KiB)
    static constexpr size_t kSmemBytes = 2u * kStageHalves * 2u + (size_t) QT * 4u;  // 49280 B <= 64 KiB
    static constexpr size_t kSmemV4 = (kSmemBytes + 15u) / 16u;

    const uint16_t* pooled_bf;
    const uint16_t* q_bf;
    const int32_t* steps;
    int64_t nq;
    int64_t max_blocks;
    int64_t reach;
    std::conditional_t<OutBf16, uint16_t*, float*> out;
    sycl::local_accessor<sycl::vec<uint32_t, 4>, 1> smem;

    [[sycl::reqd_work_group_size(1, WG), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(32))]]
    void operator()(sycl::nd_item<2> it) const {
#if STRATA_AMD_WMMA
        const auto grp = it.get_group();
        const auto sg = it.get_sub_group();
        const int64_t b0 = (int64_t) it.get_group(0) * BN;
        const int64_t q0 = (int64_t) it.get_group(1) * QT;
        const int64_t qlast = (q0 + QT < nq ? q0 + QT : nq) - 1;
        const int64_t last_block = steps[qlast * kStepCount + kStepNBid];
        if (b0 >= last_block) return;

        const int tid = (int) it.get_local_id(1);
        const int sg_id = (int) sg.get_group_linear_id();
        const int lane = (int) sg.get_local_linear_id();
        const int sg_m = sg_id / WGN;
        const int sg_n = sg_id - sg_m * WGN;
        const int lo = lane & 15;
        const int hi = lane >> 4;

        auto* sm_base = reinterpret_cast<uint16_t*>(
            smem.template get_multi_ptr<sycl::access::decorated::no>().get());
        auto* s_nbid = reinterpret_cast<int32_t*>(sm_base + 2u * kStageHalves);
        if (tid < QT) s_nbid[tid] = (q0 + tid < nq) ? steps[(q0 + tid) * kStepCount + kStepNBid] : 0;

        xe::wmma::C acc[SGM][SGN];
#pragma unroll
        for (int mt = 0; mt < SGM; ++mt) {
#pragma unroll
            for (int nt = 0; nt < SGN; ++nt) xe::wmma::fill(sg, acc[mt][nt], 0.0f);
        }

        using V8 = sycl::vec<uint16_t, 8>;
        const int64_t b_lim = reach < last_block ? reach : last_block;
        const int r0 = tid >> 3;  // 0..31
        const int c8 = tid & 7;   // 0..7
        const int sc = xe::wmma::swiz_chunk<BK>(r0, c8);

        auto load_regs = [&](int k0, V8 (&av)[4], V8 (&bv)[2]) {
            const int64_t ko = (int64_t) k0 + (int64_t) c8 * 8;
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const int r = r0 + m * 32;
                av[m] = (q0 + (r >> 2) < nq)
                            ? *reinterpret_cast<const V8*>(q_bf + (q0 * IDX_HEADS + r) * IDX_DIM + ko)
                            : V8(0);
            }
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                const int c = r0 + m * 32;
                bv[m] = (b0 + c < b_lim) ? *reinterpret_cast<const V8*>(pooled_bf + (b0 + c) * IDX_DIM + ko) : V8(0);
            }
        };
        auto store_lds = [&](int stage, const V8 (&av)[4], const V8 (&bv)[2]) {
            uint16_t* s_a = sm_base + (size_t) stage * kStageHalves;
            uint16_t* s_b = s_a + kSaHalves;
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                *reinterpret_cast<V8*>(s_a + (size_t) (r0 + m * 32) * BK + (size_t) sc * 8u) = av[m];
            }
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                *reinterpret_cast<V8*>(s_b + (size_t) (r0 + m * 32) * BK + (size_t) sc * 8u) = bv[m];
            }
        };
        auto run_stage = [&](int stage) {
            const uint16_t* s_a = sm_base + (size_t) stage * kStageHalves;
            const uint16_t* s_b = s_a + kSaHalves;
#pragma unroll
            for (int kk = 0; kk < BK / 16; ++kk) {
                xe::wmma::A<uint16_t> af[SGM];
#pragma unroll
                for (int mt = 0; mt < SGM; ++mt) {
                    xe::wmma::load_swiz<uint16_t, BK>(sg, af[mt], s_a, (sg_m * SGM + mt) * 16, kk * 16);
                }
#pragma unroll
                for (int nt = 0; nt < SGN; ++nt) {
                    xe::wmma::Bc<uint16_t> bf;
                    xe::wmma::load_swiz<uint16_t, BK>(sg, bf, s_b, (sg_n * SGN + nt) * 16, kk * 16);
#pragma unroll
                    for (int mt = 0; mt < SGM; ++mt) xe::wmma::mad(sg, acc[mt][nt], af[mt], bf, acc[mt][nt]);
                }
            }
        };

        V8 av[4], bv[2];
        load_regs(0, av, bv);
        store_lds(0, av, bv);
        sycl::group_barrier(grp);

        load_regs(BK, av, bv);
        run_stage(0);
        store_lds(1, av, bv);
        sycl::group_barrier(grp);
        run_stage(1);

#pragma unroll
        for (int mt = 0; mt < SGM; ++mt) {
            const int q_tile = (sg_m * SGM + mt) * 4;
#pragma unroll
            for (int nt = 0; nt < SGN; ++nt) {
                const int64_t b = b0 + (int64_t) ((sg_n * SGN + nt) * 16 + lo);
                const bool b_ok = b < max_blocks;
#if defined(__GFX12__)
                if (b_ok) {
#pragma unroll
                    for (int qp = 0; qp < 2; ++qp) {
                        const int qi_loc = q_tile + hi * 2 + qp;
                        const int64_t qq = q0 + (int64_t) qi_loc;
                        if (qq < nq && b < (int64_t) s_nbid[qi_loc]) {
                            float sc_sum = 0.0f;
#pragma unroll
                            for (int hh = 0; hh < IDX_HEADS; ++hh) {
                                const float d = acc[mt][nt].v[qp * IDX_HEADS + hh];
                                sc_sum += d > 0.0f ? d : 0.0f;
                            }
                            if constexpr (OutBf16) out[qq * max_blocks + b] = bf16_from_f32(sc_sum);
                            else out[qq * max_blocks + b] = sc_sum;
                        }
                    }
                }
#else
#pragma unroll
                for (int qp = 0; qp < 4; ++qp) {
                    const int qi_loc = q_tile + qp;
                    const float d0 = acc[mt][nt].v[qp * 2 + 0];
                    const float d1 = acc[mt][nt].v[qp * 2 + 1];
                    float sc_sum = (d0 > 0.0f ? d0 : 0.0f) + (d1 > 0.0f ? d1 : 0.0f);
                    sc_sum += strata_shfl_xor(sg, sc_sum, 16);
                    if (hi == 0 && b_ok) {
                        const int64_t qq = q0 + (int64_t) qi_loc;
                        if (qq < nq && b < (int64_t) s_nbid[qi_loc]) {
                            if constexpr (OutBf16) out[qq * max_blocks + b] = bf16_from_f32(sc_sum);
                            else out[qq * max_blocks + b] = sc_sum;
                        }
                    }
                }
#endif
            }
        }
#else
        (void) it;
#endif
    }
};

struct SelBf16Scratch {
    uint16_t* pooled_bf = nullptr;
    uint16_t* q_bf = nullptr;
    bool pooled_reused = false;
};

SelBf16Scratch acquire_sel_bf16_buf(sycl::queue& q, const float* pooled, size_t pool_elems, size_t q_elems,
                                    int64_t pooled_ready) {
    struct Slot {
        uint16_t* p_ptr = nullptr;
        size_t p_cap = 0;
        uint16_t* q_ptr = nullptr;
        size_t q_cap = 0;
        const float* last_pooled = nullptr;
    };
    static std::mutex mu;
    static std::unordered_map<sycl::device, Slot> bufs;
    std::lock_guard<std::mutex> lock(mu);
    Slot& s = bufs[q.get_device()];
    bool p_realloc = false;
    if (s.p_cap < pool_elems) {
        if (s.p_ptr != nullptr) {
            sycl::free(s.p_ptr, q);
            s.p_ptr = nullptr;
            s.p_cap = 0;
        }
        // Exponential growth avoids per-batch sycl::free/malloc GPU stalls as context length rises toward 256k.
        const size_t want = std::max<size_t>(pool_elems, std::max<size_t>(s.p_cap * 2u, size_t{65538} * IDX_DIM));
        try {
            s.p_ptr = sycl::malloc_device<uint16_t>(want, q);
            if (s.p_ptr != nullptr) {
                s.p_cap = want;
            } else {
                s.p_ptr = sycl::malloc_device<uint16_t>(pool_elems, q);
                s.p_cap = s.p_ptr != nullptr ? pool_elems : 0;
            }
        } catch (const std::exception&) {
            s.p_ptr = nullptr;
            s.p_cap = 0;
        }
        p_realloc = true;
    }
    if (s.q_cap < q_elems) {
        if (s.q_ptr != nullptr) {
            sycl::free(s.q_ptr, q);
            s.q_ptr = nullptr;
            s.q_cap = 0;
        }
        const size_t want = std::max<size_t>(q_elems, std::max<size_t>(s.q_cap * 2u, size_t{1024} * IDX_HEADS * IDX_DIM));
        try {
            s.q_ptr = sycl::malloc_device<uint16_t>(want, q);
            if (s.q_ptr != nullptr) {
                s.q_cap = want;
            } else {
                s.q_ptr = sycl::malloc_device<uint16_t>(q_elems, q);
                s.q_cap = s.q_ptr != nullptr ? q_elems : 0;
            }
        } catch (const std::exception&) {
            s.q_ptr = nullptr;
            s.q_cap = 0;
        }
    }
    if (s.p_ptr == nullptr || s.q_ptr == nullptr) return {};
    const bool reused = !p_realloc && s.last_pooled == pooled && pooled_ready > 0;
    s.last_pooled = pooled;
    return SelBf16Scratch{s.p_ptr, s.q_ptr, reused};
}

bool convert_sel_inputs_bf16(sycl::queue& q, const float* pooled, const float* q_idx, int64_t nq, int64_t reach,
                             int64_t pooled_ready, uint16_t*& pooled_bf, uint16_t*& q_bf) {
    // Pre-convert pooled keys and queries to BF16 once per batch: cuts A/B tile traffic by 50% (fitting 65k
    // pooled keys in 16 MiB L2) and skips already-converted pooled blocks across sel_batch tiles of the same chunk.
    const size_t pool_elems = (size_t) reach * IDX_DIM;
    const size_t q_elems = (size_t) nq * IDX_HEADS * IDX_DIM;
    const SelBf16Scratch scr = acquire_sel_bf16_buf(q, pooled, pool_elems, q_elems, pooled_ready);
    if (scr.pooled_bf == nullptr || scr.q_bf == nullptr) return false;
    pooled_bf = scr.pooled_bf;
    q_bf = scr.q_bf;
    const int64_t start_blk = (scr.pooled_reused && pooled_ready > 0 && pooled_ready <= reach) ? pooled_ready : 0;
    const size_t p_off_v4 = ((size_t) start_blk * IDX_DIM) >> 2;
    const size_t n_pool_v4 = ((size_t) (reach - start_blk) * IDX_DIM) >> 2;
    const size_t n_q_v4 = q_elems >> 2;
    const size_t tot_v4 = n_pool_v4 + n_q_v4;
    if (tot_v4 == 0) return true;
    constexpr size_t kCvtWg = 256;
    const size_t cvt_g = ((tot_v4 + kCvtWg - 1u) / kCvtWg) * kCvtWg;
    q.parallel_for(sycl::nd_range<1>(cvt_g, kCvtWg), [=](sycl::nd_item<1> it) {
        const size_t idx = it.get_global_linear_id();
        if (idx >= tot_v4) return;
        const bool is_q = idx >= n_pool_v4;
        const size_t off = is_q ? (idx - n_pool_v4) : (p_off_v4 + idx);
        const sycl::float4 v = *reinterpret_cast<const sycl::float4*>((is_q ? q_idx : pooled) + off * 4u);
        const uint32_t p0 = (uint32_t) bf16_from_f32(v.x()) | ((uint32_t) bf16_from_f32(v.y()) << 16);
        const uint32_t p1 = (uint32_t) bf16_from_f32(v.z()) | ((uint32_t) bf16_from_f32(v.w()) << 16);
        *reinterpret_cast<sycl::uint2*>((is_q ? q_bf : pooled_bf) + off * 4u) = sycl::uint2(p0, p1);
    });
    return true;
}

template <class K, bool OutBf16 = false>
bool launch_block_scores_bf16_k(sycl::queue& q, const float* pooled, const float* q_idx, const int32_t* steps,
                                int64_t nq, int64_t max_blocks, int64_t reach, int64_t pooled_ready,
                                std::conditional_t<OutBf16, uint16_t*, float*> out) {
    const sycl::device d = q.get_device();
    if (d.get_info<sycl::info::device::local_mem_size>() < K::kSmemBytes ||
        d.get_info<sycl::info::device::max_work_group_size>() < (size_t) K::WG ||
        xe::kernel_work_group<K>(q) < (size_t) K::WG) {
        return false;
    }
    uint16_t* pooled_bf = nullptr;
    uint16_t* q_bf = nullptr;
    if (!convert_sel_inputs_bf16(q, pooled, q_idx, nq, reach, pooled_ready, pooled_bf, q_bf)) return false;
    const size_t gb = (size_t) ((reach + K::BN - 1) / K::BN);
    const size_t gq = (size_t) ((nq + K::QT - 1) / K::QT);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::vec<uint32_t, 4>, 1> smem(sycl::range<1>(K::kSmemV4), h);
        // Place block tiles on dim0 (outer) and query tiles on dim1 (inner hardware X) so concurrent WGs share
        // the same 16 KiB pooled-key tile in L2 cache instead of re-reading pooled keys per query tile.
        h.parallel_for(sycl::nd_range<2>({gb, gq * (size_t) K::WG}, {1, (size_t) K::WG}),
                       K{pooled_bf, q_bf, steps, nq, max_blocks, reach, out, smem});
    });
    return true;
}

template <int P, bool OutBf16 = false>
bool launch_block_scores_bf16(sycl::queue& q, const float* pooled, const float* q_idx, const int32_t* steps, int64_t nq,
                              int64_t max_blocks, int64_t reach, int64_t pooled_ready,
                              std::conditional_t<OutBf16, uint16_t*, float*> out) {
    return launch_block_scores_bf16_k<BlockScoresBf16Kernel<P, OutBf16>, OutBf16>(
        q, pooled, q_idx, steps, nq, max_blocks, reach, pooled_ready, out);
}

template <bool OutBf16 = false>
bool try_block_scores_bf16(sycl::queue& q, const float* pooled, const float* q_idx, const int32_t* steps, int64_t nq,
                           int64_t max_blocks, int64_t reach, int64_t pooled_ready,
                           std::conditional_t<OutBf16, uint16_t*, float*> out) {
    static const int bf16_env = strata::env_auto("SELECT_BF16");
    if (bf16_env == 0) return false;
    if (bf16_env < 0 && (nq < 16 || reach < 256)) return false;
    if (((reinterpret_cast<uintptr_t>(pooled) | reinterpret_cast<uintptr_t>(q_idx)) & 15u) != 0u) return false;
    if (xe::bf16_dpas16(q.get_device()) && !no_xmx() && !no_bf16_mma() && (max_blocks & 3) == 0 &&
        (reinterpret_cast<uintptr_t>(out) & 15u) == 0u) {
        uint16_t* pooled_bf = nullptr;
        uint16_t* q_bf = nullptr;
        if (convert_sel_inputs_bf16(q, pooled, q_idx, nq, reach, pooled_ready, pooled_bf, q_bf)) {
            const bool ok = OutBf16
                                ? xe::qsa_block_scores_bf16_esimd(q, pooled_bf, q_bf, steps, kStepCount, kStepNBid, nq,
                                                                  max_blocks, reach, nullptr,
                                                                  reinterpret_cast<uint16_t*>(out))
                                : xe::qsa_block_scores_bf16_esimd(q, pooled_bf, q_bf, steps, kStepCount, kStepNBid, nq,
                                                                  max_blocks, reach, reinterpret_cast<float*>(out),
                                                                  nullptr);
            if (ok) return true;
        }
    }
    const int p = detect_sel_bf16_path(q.get_device());
    if (p == 0) return launch_block_scores_bf16<0, OutBf16>(q, pooled, q_idx, steps, nq, max_blocks, reach, pooled_ready, out);
    if (p == 1) return launch_block_scores_bf16<1, OutBf16>(q, pooled, q_idx, steps, nq, max_blocks, reach, pooled_ready, out);
    if (p == 2) {
        if (has_form(q.get_device(), MatrixForm::mma_s8) &&
            launch_block_scores_bf16_k<BlockScoresBf16NvKernel<OutBf16>, OutBf16>(q, pooled, q_idx, steps, nq,
                                                                                 max_blocks, reach, pooled_ready, out)) {
            return true;
        }
        return launch_block_scores_bf16<2, OutBf16>(q, pooled, q_idx, steps, nq, max_blocks, reach, pooled_ready, out);
    }
    if (p == 3) {
        if (launch_block_scores_bf16_k<BlockScoresBf16WmKernel<OutBf16>, OutBf16>(q, pooled, q_idx, steps, nq,
                                                                                 max_blocks, reach, pooled_ready, out)) {
            return true;
        }
        return launch_block_scores_bf16<3, OutBf16>(q, pooled, q_idx, steps, nq, max_blocks, reach, pooled_ready, out);
    }
    return false;
}

// the tail block (b == n_bid, the dead key) of every query, as the warp kernel computes it
template <bool OutBf16 = false>
sycl::event block_scores_tail(sycl::queue& q, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                              int64_t max_blocks, std::conditional_t<OutBf16, uint16_t*, float*> scores) {
    return q.parallel_for(sycl::nd_range<1>((size_t) nq * WARP, WARP),
                          [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(WARP), sycl::reqd_sub_group_size(WARP)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const int64_t qi = int64_t(it.get_group(0));
        const int32_t* st = steps + qi * kStepCount;
        const int64_t n_kv = st[kStepNKv], b = st[kStepNBid];
        if (b >= max_blocks) return;
        const int lane = int(sg.get_local_linear_id());
        const float* kp = dead + (ptrdiff_t) lane * 4;
        const float* qv = q_idx + qi * IDX_HEADS * IDX_DIM + (ptrdiff_t) lane * 4;
        float score = 0.0f;
        for (int hh = 0; hh < IDX_HEADS; ++hh) {
            const float* q4 = qv + (ptrdiff_t) hh * IDX_DIM;
            float d = kp[0] * q4[0] + kp[1] * q4[1] + kp[2] * q4[2] + kp[3] * q4[3];
            for (int o = 16; o > 0; o >>= 1) d += strata_shfl_xor(sg, d, o);
            score += d > 0.0f ? d : 0.0f;
        }
        if (lane == 0) {
            if (n_kv % R != 0) score += 1e9f;
            if constexpr (OutBf16) scores[qi * max_blocks + b] = bf16_from_f32(score);
            else scores[qi * max_blocks + b] = score;
        }
    });
}
}  // namespace

static bool scores_tc_bf16(sycl::queue& q, const float* pooled, const float* dead, const float* q_idx,
                           const int32_t* steps, int64_t nq, int64_t max_blocks, const QsaShapes& s, uint16_t* scores,
                           void* stream, int64_t active_blocks, int64_t pooled_ready = 0) {
    if (nq <= 0) return true;
    static const bool simt = [] {
        const char* v = strata::env_get("SELECT_SIMT");
        return v == nullptr || std::strtol(v, nullptr, 10) != 0;
    }();
    if (!simt || s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R) return false;
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    if (!try_block_scores_bf16<true>(q, pooled, q_idx, steps, nq, max_blocks, reach, pooled_ready, scores))
        return false;
    finish(stream, block_scores_tail<true>(q, dead, q_idx, steps, nq, max_blocks, scores),
           "qsa_block_scores (bf16)");
    return true;
}

static bool scores_tc(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                         int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks,
                         bool fast, int64_t pooled_ready = 0, bool* used_bf16_out = nullptr) {
    if (used_bf16_out != nullptr) *used_bf16_out = false;
    if (nq <= 0) return true;
    // no TF32 matrix scorer here (CUDA's mma.sync): the FP32 tiled one (or 3-split BF16 WMMA on RDNA3/4);
    // STRATA_SELECT_SIMT=0: refused, and the caller runs qsa_block_scores.
    static const bool simt = [] {
        const char* v = strata::env_get("SELECT_SIMT");
        return v == nullptr || std::strtol(v, nullptr, 10) != 0;
    }();
    static const int wmma_env = strata::env_auto("SELECT_WMMA");
    if (!simt || s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R) return false;
    auto& q = queue_for(stream);
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    const bool use_wmma = wmma_env != 0 && xe::amd_wmma(q.get_device()) &&
                          q.get_device().get_info<sycl::info::device::local_mem_size>() >=
                              sizeof(uint16_t) * 3 * IDX_HEADS * WQT * WMMA_QS + sizeof(int) * WQT &&
                          (wmma_env == 1 || reach * R >= 16384);
    // block_scores_simt<true> (bank-swizzled SLM indexing) measured slower than <false> at nq=512..4096,
    // active_blocks=4096..8000 on both B70 (0.48 vs 0.19 ms at nq=512; 3.69 vs 3.38 ms at nq=4096) and RTX 4070
    // (0.34 vs 0.26 ms; 6.24 vs 5.13 ms); keep <false> (SM_QS=132, SM_KS=68 already pad against bank conflicts).
    (void) fast;
    if (try_block_scores_bf16(q, pooled, q_idx, steps, nq, max_blocks, reach, pooled_ready, scores)) {
        if (used_bf16_out != nullptr) *used_bf16_out = true;
    } else if (use_wmma) {
        block_scores_wmma(q, pooled, q_idx, steps, nq, max_blocks, reach, scores);
    } else {
        block_scores_simt<false>(q, pooled, q_idx, steps, nq, max_blocks, reach, scores);
    }
    finish(stream, block_scores_tail(q, dead, q_idx, steps, nq, max_blocks, scores), "qsa_block_scores (simt)");
    return true;
}

bool qsa_block_scores_tc(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                         int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks) {
    return scores_tc(pooled, dead, q_idx, steps, nq, max_blocks, s, scores, stream, active_blocks, false);
}

void qsa_block_topk_ref(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                        const QsaShapes& s, int32_t* ids, void* stream) {
    if (nq <= 0) return;
    if ((s.idx_block != R && s.idx_block != 1) || cap < qsa_selection_width(kTopkMaxCells, s))
        throw core::DeviceError("qsa_block_topk: unsupported geometry or cap");
    auto& q = queue_for(stream);
    const auto e = s.idx_block == 1 ? launch_topk_ref<1>(q, scores, steps, nq, max_blocks, cap, ids)
                                    : launch_topk_ref<R>(q, scores, steps, nq, max_blocks, cap, ids);
    finish(stream, e, "qsa_block_topk_ref");
}

// Whether the wide top-k's own kernel takes TK_T work-items on q's device.  The device's largest work-group is not
// enough (#35): on CUDA the kernel's registers bound it too - sm_90's code takes 67 a work-item, 68,608 for 1,024, past
// the 65,536 of a block, and a GPU newer than the package's newest code (an RTX 5090 running sm_90's PTX) gets what its
// driver compiles - so its launch failed with "Exceeded the number of registers available on the hardware".  Asked
// of the kernel itself (kernel_device_specific::work_group_size), once a device.
template <int BlockSize, bool Cached = false, bool Bf16Sc = false, bool SmallWg = false>
static bool topk_wide_fits(sycl::queue& q) {
    static std::mutex mu;
    static std::unordered_map<sycl::device, bool> fits;
    const sycl::device dev = q.get_device();
    std::lock_guard<std::mutex> lock(mu);
    if (auto it = fits.find(dev); it != fits.end()) return it->second;
    constexpr size_t threads = SmallWg ? TOPK_T : (Cached ? TK_CACHED_T : TK_T);
    bool ok = xe::max_work_group(q) >= threads;
    if constexpr (Cached || SmallWg) {
        ok = ok && xe::has_sub_group(dev, WARP) &&
             dev.get_info<sycl::info::device::local_mem_size>() >=
                 ((threads / WARP) * (256 + 2) + 2) * sizeof(int);
    }
    if (ok) {
        try {
            const auto id = sycl::get_kernel_id<TopkWideKernel<BlockSize, Cached, Bf16Sc, SmallWg>>();
            const auto bundle = sycl::get_kernel_bundle<sycl::bundle_state::executable>(q.get_context(), {dev}, {id});
            ok = bundle.get_kernel(id).template get_info<sycl::info::kernel_device_specific::work_group_size>(dev) >=
                 threads;
        } catch (const sycl::exception&) {
            ok = false;                                // not built for this device: the other kernel
        }
    }
    return fits.emplace(dev, ok).first->second;
}

template <int BlockSize, int MaxBlocks, bool Bf16Sc = false>
static bool topk_slm_fits(sycl::queue& q) {
    static std::mutex mu;
    static std::unordered_map<sycl::device, bool> fits;
    const sycl::device dev = q.get_device();
    std::lock_guard<std::mutex> lock(mu);
    if (auto it = fits.find(dev); it != fits.end()) return it->second;
    constexpr size_t key_bytes = static_cast<size_t>(MaxBlocks) * (Bf16Sc ? sizeof(uint16_t) : sizeof(uint32_t));
    constexpr size_t slm_bytes =
        key_bytes + (static_cast<size_t>(TK_SLM_T / WARP) * (256u + 2u) + 2u) * sizeof(int);
    bool ok = xe::max_work_group(q) >= TK_SLM_T && xe::has_sub_group(dev, WARP) &&
              dev.get_info<sycl::info::device::local_mem_size>() >= slm_bytes;
    if (ok) {
        try {
            const auto id = sycl::get_kernel_id<TopkSlmKernel<BlockSize, MaxBlocks, Bf16Sc>>();
            const auto bundle = sycl::get_kernel_bundle<sycl::bundle_state::executable>(q.get_context(), {dev}, {id});
            ok = bundle.get_kernel(id).template get_info<sycl::info::kernel_device_specific::work_group_size>(dev) >=
                 TK_SLM_T;
        } catch (const sycl::exception&) {
            ok = false;
        }
    }
    return fits.emplace(dev, ok).first->second;
}

template <int BlockSize, bool Bf16Sc = false>
static bool topk_sample_fits(sycl::queue& q) {
    static std::mutex mu;
    static std::unordered_map<sycl::device, bool> fits;
    const sycl::device dev = q.get_device();
    std::lock_guard<std::mutex> lock(mu);
    if (auto it = fits.find(dev); it != fits.end()) return it->second;
    constexpr size_t key_bytes = (size_t) TS_CAP * (Bf16Sc ? sizeof(uint16_t) : sizeof(uint32_t));
    constexpr size_t slm_bytes = key_bytes + ((size_t) TS_CAP + (size_t) 4u * 256u + 4u) * sizeof(int);
    bool ok = xe::max_work_group(q) >= TS_T && xe::has_sub_group(dev, WARP) &&
              dev.get_info<sycl::info::device::local_mem_size>() >= slm_bytes;
    if (ok) {
        try {
            const auto id = sycl::get_kernel_id<TopkSampleKernel<BlockSize, Bf16Sc>>();
            const auto bundle = sycl::get_kernel_bundle<sycl::bundle_state::executable>(q.get_context(), {dev}, {id});
            ok = bundle.get_kernel(id).template get_info<sycl::info::kernel_device_specific::work_group_size>(dev) >=
                 TS_T;
        } catch (const sycl::exception&) {
            ok = false;
        }
    }
    return fits.emplace(dev, ok).first->second;
}

template <int BlockSize, int MaxBlocks>
static bool topk_slm_sg16_fits(sycl::queue& q) {
    static std::mutex mu;
    static std::unordered_map<sycl::device, bool> fits;
    const sycl::device dev = q.get_device();
    std::lock_guard<std::mutex> lock(mu);
    if (auto it = fits.find(dev); it != fits.end()) return it->second;
    constexpr size_t slm_bytes = static_cast<size_t>(MaxBlocks) * sizeof(uint32_t) +
                                 (static_cast<size_t>(8u) * 256u + 50u) * sizeof(int);
    bool ok = xe::max_work_group(q) >= 256 && xe::has_sub_group(dev, 16) &&
              dev.get_info<sycl::info::device::local_mem_size>() >= slm_bytes;
    if (ok) {
        try {
            const auto id = sycl::get_kernel_id<TopkSlmSg16Kernel<BlockSize, MaxBlocks>>();
            const auto bundle = sycl::get_kernel_bundle<sycl::bundle_state::executable>(q.get_context(), {dev}, {id});
            ok = bundle.get_kernel(id).template get_info<sycl::info::kernel_device_specific::work_group_size>(dev) >=
                 256;
        } catch (const sycl::exception&) {
            ok = false;
        }
    }
    return fits.emplace(dev, ok).first->second;
}

void qsa_block_topk(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                    const QsaShapes& s, int32_t* ids, void* stream, int64_t active_blocks) {
    // STRATA_TOPK_OLD=1: the kernel with one shared histogram, which a device whose wide kernel takes no TK_T-item
    // work-group (topk_wide_fits) runs as well; the same ids
    static const bool old = strata::env_get("TOPK_OLD") != nullptr;
    static const bool sample_on = strata::env_auto("TOPK_SAMPLE") != 0;
    static const bool split_on = [] {
        const char* v = strata::env_get("TOPK_SPLIT");
        return v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0');
    }();
    static const bool multi_on = strata::env_auto("TOPK_MULTI") != 0;
    if (nq <= 0) return;
    if ((s.idx_block != R && s.idx_block != 1) || cap < qsa_selection_width(kTopkMaxCells, s))
        throw core::DeviceError("qsa_block_topk: unsupported geometry or cap");
    auto& q = queue_for(stream);
    if (!old && split_on && qsa_topk_split_chunks(nq, max_blocks) > 0 && xe::max_work_group(q) >= TOPK_T) {
        const TopkSplitScratch ws = topk_split_scratch(q);
        if (ws.hist != nullptr) {
            const auto e = s.idx_block == 1 ? launch_topk_split<1>(q, scores, steps, nq, max_blocks, cap, ids, ws)
                                            : launch_topk_split<R>(q, scores, steps, nq, max_blocks, cap, ids, ws);
            finish(stream, e, "qsa_block_topk split");
            return;
        }
    }
    if (!old && s.idx_block == R && active_blocks > 0 && active_blocks <= TK_SLM_CAP_SM) {
        if (topk_slm_sg16_fits<R, TK_SLM_CAP_SM>(q)) {
            finish(stream, launch_topk_slm_sg16<R, TK_SLM_CAP_SM>(q, scores, steps, nq, max_blocks, cap, ids),
                   "qsa_block_topk slm4k_sg16");
            return;
        }
        if (topk_slm_fits<R, TK_SLM_CAP_SM>(q)) {
            finish(stream, launch_topk_slm<R, TK_SLM_CAP_SM>(q, scores, steps, nq, max_blocks, cap, ids),
                   "qsa_block_topk slm4k");
            return;
        }
    }
    const bool wide = !old && (s.idx_block == 1 ? topk_wide_fits<1>(q) : topk_wide_fits<R>(q));
    if (!wide) {
        qsa_block_topk_ref(scores, steps, nq, max_blocks, cap, s, ids, stream);
        return;
    }
    if (sample_on && s.idx_block == R &&
        max_blocks > static_cast<int64_t>(TK_CACHED_T) * TK_CACHED_ROUNDS && topk_sample_fits<R>(q)) {
        if (nq <= kTopkMultiMaxQ && multi_on) {
            if (TopkT1Scratch* scratch = topk_t1_scratch_buf(q); scratch != nullptr) {
                const auto e_t1 = launch_topk_t1_multi<R, false>(q, scores, steps, max_blocks, cap, 0, ids, scratch, nq);
                finish(stream, e_t1, "qsa_block_topk t1_multi");
                return;
            }
        }
        if (int32_t* fail = topk_fail_buf(q, (size_t) nq); fail != nullptr) {
            launch_topk_sample<R>(q, scores, steps, nq, max_blocks, cap, ids, fail);
            finish(stream, launch_topk_wide<R, false>(q, scores, steps, nq, max_blocks, cap, ids, fail),
                   "qsa_block_topk sample");
            return;
        }
    }
    const auto e = s.idx_block == 1 ? launch_topk_wide<1>(q, scores, steps, nq, max_blocks, cap, ids)
                                    : launch_topk_wide<R>(q, scores, steps, nq, max_blocks, cap, ids);
    finish(stream, e, "qsa_block_topk");
}

static void select_topk_prefill(sycl::queue& q, bool fast, bool old, bool sample_on, const float* scores,
                                const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t active_blocks,
                                int64_t cap, const QsaShapes& s, int32_t* ids, void* stream) {
    if (fast && !old && s.idx_block == R && cap >= qsa_selection_width(kTopkMaxCells, s) &&
        active_blocks <= TK_SLM_CAP_SM && topk_slm_fits<R, TK_SLM_CAP_SM>(q)) {
        finish(stream, launch_topk_slm<R, TK_SLM_CAP_SM>(q, scores, steps, nq, max_blocks, cap, ids),
               "qsa_block_topk slm4k");
    } else if (fast && !old && s.idx_block == R && cap >= qsa_selection_width(kTopkMaxCells, s) &&
               active_blocks <= TK_SLM_CAP_LG && topk_slm_fits<R, TK_SLM_CAP_LG>(q)) {
        finish(stream, launch_topk_slm<R, TK_SLM_CAP_LG>(q, scores, steps, nq, max_blocks, cap, ids),
               "qsa_block_topk slm8k");
    } else if (fast && !old && sample_on && s.idx_block == R && cap >= qsa_selection_width(kTopkMaxCells, s) &&
               active_blocks > TK_SLM_CAP_LG && topk_sample_fits<R>(q) && topk_wide_fits<R, false>(q)) {
        if (int32_t* fail = topk_fail_buf(q, (size_t) nq); fail != nullptr) {
            launch_topk_sample<R>(q, scores, steps, nq, max_blocks, cap, ids, fail);
            finish(stream, launch_topk_wide<R, false>(q, scores, steps, nq, max_blocks, cap, ids, fail),
                   "qsa_block_topk sample");
            return;
        }
        qsa_block_topk(scores, steps, nq, max_blocks, cap, s, ids, stream);
    } else {
        qsa_block_topk(scores, steps, nq, max_blocks, cap, s, ids, stream);
    }
}

static bool can_topk_prefill_bf16(sycl::queue& q, bool fast, bool old, bool sample_on, int64_t active_blocks,
                                  int64_t cap, const QsaShapes& s) {
    if (!fast || old || s.idx_block != R || cap < qsa_selection_width(kTopkMaxCells, s)) return false;
    if (active_blocks <= TK_SLM_CAP_SM) return topk_slm_fits<R, TK_SLM_CAP_SM, true>(q);
    if (active_blocks <= TK_SLM_CAP_LG) return topk_slm_fits<R, TK_SLM_CAP_LG, true>(q);
    return sample_on && topk_sample_fits<R, true>(q) && topk_wide_fits<R, false, true, true>(q);
}

static void select_topk_prefill_bf16(sycl::queue& q, const uint16_t* scores, const int32_t* steps, int64_t nq,
                                     int64_t max_blocks, int64_t active_blocks, int64_t cap, int32_t* ids,
                                     void* stream) {
    if (active_blocks <= TK_SLM_CAP_SM && topk_slm_fits<R, TK_SLM_CAP_SM, true>(q)) {
        finish(stream, launch_topk_slm<R, TK_SLM_CAP_SM, true>(q, scores, steps, nq, max_blocks, cap, ids),
               "qsa_block_topk bf16 slm4k");
    } else if (active_blocks <= TK_SLM_CAP_LG && topk_slm_fits<R, TK_SLM_CAP_LG, true>(q)) {
        finish(stream, launch_topk_slm<R, TK_SLM_CAP_LG, true>(q, scores, steps, nq, max_blocks, cap, ids),
               "qsa_block_topk bf16 slm8k");
    } else if (int32_t* fail = topk_fail_buf(q, (size_t) nq); fail != nullptr) {
        launch_topk_sample<R, true>(q, scores, steps, nq, max_blocks, cap, ids, fail);
        finish(stream, launch_topk_wide<R, false, true, true>(q, scores, steps, nq, max_blocks, cap, ids, fail),
               "qsa_block_topk bf16 sample");
    } else {
        finish(stream, launch_topk_wide<R, false, true, true>(q, scores, steps, nq, max_blocks, cap, ids),
               "qsa_block_topk bf16 wide");
    }
}

static int64_t prefill_q_tile_plan(sycl::queue& q, int64_t nq, int64_t max_blocks, int64_t active_blocks,
                                   int64_t cap, const QsaShapes& s, bool enabled, bool old, bool sample_on,
                                   int64_t& scores_ld) {
    static const int l2_tile_env = strata::env_auto("QSA_L2_TILE");
    static const int bf16_env = strata::env_auto("SELECT_BF16");
    static const bool simt = [] {
        const char* v = strata::env_get("SELECT_SIMT");
        return v == nullptr || std::strtol(v, nullptr, 10) != 0;
    }();
    scores_ld = (active_blocks > 0 && active_blocks < max_blocks)
                    ? std::min<int64_t>(max_blocks, ((active_blocks + 63) / 64) * 64)
                    : max_blocks;
    const bool fast_all = enabled && nq >= 16 && active_blocks >= 256 && xe::max_work_group(q) >= TOPK_T &&
                          q.get_device().get_info<sycl::info::device::local_mem_size>() >=
                              sizeof(float) * (SM_QS + SM_KS) * SM_KC;
    // Full-chunk launch in BF16 prefill mode outperforms L2 sub-tiling (1 launch vs up to 43x repeated
    // topk/scorer launches and avoids small-remainder qt<16 FP32 fallbacks).
    const bool bf16_prefill_auto =
        (l2_tile_env < 0) && simt && (bf16_env != 0) &&
        can_topk_prefill_bf16(q, fast_all, old, sample_on, active_blocks, cap, s);
    return (l2_tile_env == 0 || bf16_prefill_auto) ? nq : qsa_idx_q_tile(nq, true, scores_ld);
}

void qsa_select_prefill(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                        int64_t max_blocks, int64_t active_blocks, int64_t cap, const QsaShapes& s,
                        float* scores, int32_t* ids, void* stream, int64_t pooled_ready, size_t scores_cap_bytes) {
    if (nq <= 0) return;
    static const bool enabled = strata::env_auto("QSA_SELECT_FAST") != 0;
    static const bool sample_on = strata::env_auto("TOPK_SAMPLE") != 0;
    static const bool old = strata::env_get("TOPK_OLD") != nullptr;
    static const bool prof = strata::env_get("QSA_SEL_PROFILE") != nullptr;
    static const int bf16_env = strata::env_auto("SELECT_BF16");
    static const bool simt = [] {
        const char* v = strata::env_get("SELECT_SIMT");
        return v == nullptr || std::strtol(v, nullptr, 10) != 0;
    }();
    auto& q = queue_for(stream);
    // Compact internal scratch row stride to active_blocks (rounded up to 64 for 256B coalescing) since scores is
    // strictly private to this call: cuts DRAM footprint/TLB pressure 2x-4x across prefill chunks.
    int64_t scores_ld = max_blocks;
    int64_t q_tile = prefill_q_tile_plan(q, nq, max_blocks, active_blocks, cap, s, enabled, old, sample_on, scores_ld);
    if (scores_cap_bytes > 0 && scores_ld > 0) {
        const bool fast_all = enabled && nq >= 16 && active_blocks >= 256 && xe::max_work_group(q) >= TOPK_T &&
                              q.get_device().get_info<sycl::info::device::local_mem_size>() >=
                                  sizeof(float) * (SM_QS + SM_KS) * SM_KC;
        const bool bf16_ok = (bf16_env != 0) && simt &&
                             can_topk_prefill_bf16(q, fast_all, old, sample_on, active_blocks, cap, s);
        const size_t elem_b = bf16_ok ? sizeof(uint16_t) : sizeof(float);
        int64_t cap_q = static_cast<int64_t>(scores_cap_bytes / (static_cast<size_t>(scores_ld) * elem_b));
        if (cap_q >= 32) cap_q &= ~int64_t{31};
        else if (cap_q < 1) cap_q = 1;
        q_tile = std::min<int64_t>(q_tile, cap_q);
    }
    using Clk = std::chrono::steady_clock;
    double ms_s_tot = 0.0, ms_t_tot = 0.0;
    bool any_bf16 = false;
    int64_t tile_pooled_ready = pooled_ready;
    for (int64_t q0 = 0; q0 < nq; q0 += q_tile) {
        const int64_t qt = std::min<int64_t>(q_tile, nq - q0);
        const float* qi_ptr = q_idx + q0 * IDX_HEADS * IDX_DIM;
        const int32_t* st_ptr = steps + q0 * kStepCount;
        float* sc_ptr = (scores_cap_bytes > 0) ? scores : (scores + q0 * scores_ld);
        int32_t* id_ptr = ids + q0 * cap;
        const bool fast = enabled && qt >= 16 && active_blocks >= 256 && xe::max_work_group(q) >= TOPK_T &&
                          q.get_device().get_info<sycl::info::device::local_mem_size>() >=
                              sizeof(float) * (SM_QS + SM_KS) * SM_KC;
        Clk::time_point t0{}, t1{}, t2{};
        if (prof) { q.wait(); t0 = Clk::now(); }
        // Private BF16 score buffer + 2-pass 16-bit radix top-k halves score DRAM bandwidth (343 GB -> 171 GB at 256k)
        // and radix passes across all 3 GPU vendors whenever BF16 matrix-core scoring is active.
        const bool use_bf16_sc =
            can_topk_prefill_bf16(q, fast, old, sample_on, active_blocks, cap, s) &&
            scores_tc_bf16(q, pooled, dead, qi_ptr, st_ptr, qt, scores_ld, s, reinterpret_cast<uint16_t*>(sc_ptr),
                           stream, active_blocks, tile_pooled_ready);
        any_bf16 = any_bf16 || use_bf16_sc;
        if (use_bf16_sc) {
            tile_pooled_ready = std::max(tile_pooled_ready, active_blocks);
            if (prof) { q.wait(); t1 = Clk::now(); }
            select_topk_prefill_bf16(q, reinterpret_cast<const uint16_t*>(sc_ptr), st_ptr, qt, scores_ld,
                                     active_blocks, cap, id_ptr, stream);
            if (prof) {
                q.wait();
                t2 = Clk::now();
                ms_s_tot += std::chrono::duration<double, std::milli>(t1 - t0).count();
                ms_t_tot += std::chrono::duration<double, std::milli>(t2 - t1).count();
            }
        } else if (scores_cap_bytes > 0 && scores_ld > 0 &&
                   static_cast<size_t>(qt) * static_cast<size_t>(scores_ld) * sizeof(float) > scores_cap_bytes) {
            const int64_t fp32_cap_q = std::max<int64_t>(
                1, static_cast<int64_t>(scores_cap_bytes / (static_cast<size_t>(scores_ld) * sizeof(float))));
            for (int64_t sq0 = 0; sq0 < qt; sq0 += fp32_cap_q) {
                const int64_t sqt = std::min<int64_t>(fp32_cap_q, qt - sq0);
                const float* sqi = qi_ptr + sq0 * IDX_HEADS * IDX_DIM;
                const int32_t* sst = st_ptr + sq0 * kStepCount;
                int32_t* sid = id_ptr + sq0 * cap;
                const bool sfast = enabled && sqt >= 16 && active_blocks >= 256 && xe::max_work_group(q) >= TOPK_T &&
                                   q.get_device().get_info<sycl::info::device::local_mem_size>() >=
                                       sizeof(float) * (SM_QS + SM_KS) * SM_KC;
                if (prof && sq0 > 0) { q.wait(); t0 = Clk::now(); }
                bool used_bf16_sub = false;
                if (!scores_tc(pooled, dead, sqi, sst, sqt, scores_ld, s, scores, stream, active_blocks, sfast,
                               tile_pooled_ready, &used_bf16_sub))
                    qsa_block_scores(pooled, dead, sqi, sst, sqt, scores_ld, s, scores, stream, active_blocks);
                if (used_bf16_sub) tile_pooled_ready = std::max(tile_pooled_ready, active_blocks);
                if (prof) { q.wait(); t1 = Clk::now(); }
                select_topk_prefill(q, sfast, old, sample_on, scores, sst, sqt, scores_ld, active_blocks, cap, s, sid,
                                    stream);
                if (prof) {
                    q.wait();
                    t2 = Clk::now();
                    ms_s_tot += std::chrono::duration<double, std::milli>(t1 - t0).count();
                    ms_t_tot += std::chrono::duration<double, std::milli>(t2 - t1).count();
                }
            }
        } else {
            bool used_bf16 = false;
            if (!scores_tc(pooled, dead, qi_ptr, st_ptr, qt, scores_ld, s, sc_ptr, stream, active_blocks, fast,
                           tile_pooled_ready, &used_bf16))
                qsa_block_scores(pooled, dead, qi_ptr, st_ptr, qt, scores_ld, s, sc_ptr, stream, active_blocks);
            if (used_bf16) tile_pooled_ready = std::max(tile_pooled_ready, active_blocks);
            if (prof) { q.wait(); t1 = Clk::now(); }
            select_topk_prefill(q, fast, old, sample_on, sc_ptr, st_ptr, qt, scores_ld, active_blocks, cap, s, id_ptr,
                                stream);
            if (prof) {
                q.wait();
                t2 = Clk::now();
                ms_s_tot += std::chrono::duration<double, std::milli>(t1 - t0).count();
                ms_t_tot += std::chrono::duration<double, std::milli>(t2 - t1).count();
            }
        }
    }
    if (prof) {
        int fail_cnt = -1;
        if (active_blocks > TK_SLM_CAP_LG && sample_on && !old) {
            if (int32_t* fail = topk_fail_buf(q, (size_t) nq); fail != nullptr) {
                std::vector<int32_t> hf((size_t) nq, 0);
                q.memcpy(hf.data(), fail, (size_t) nq * sizeof(int32_t)).wait();
                fail_cnt = 0;
                for (int32_t v : hf) fail_cnt += (v != 0);
            }
        }
        static int bucket_logged[32] = {};
        const int bkt = (int) std::min<int64_t>(31, active_blocks >> 12);
        if (bucket_logged[bkt] < 3) {
            ++bucket_logged[bkt];
            std::fprintf(stderr, "xestrata qsa_sel_profile: nq=%lld active=%lld ld=%lld bf16=%d scores=%.3f ms topk=%.3f ms fail=%d\n",
                         (long long) nq, (long long) active_blocks, (long long) scores_ld, any_bf16 ? 1 : 0, ms_s_tot,
                         ms_t_tot, fail_cnt);
        }
    }
}

void qsa_select_prefill_with_current(const float* pooled, const float* dead, const float* q_idx, int32_t* steps,
                                     int64_t nq, int64_t max_blocks, int64_t active_blocks, int64_t cap,
                                     const QsaShapes& s, float* scores, int32_t* ids, void* stream) {
    if (nq <= 0) return;
    if (!stream || s.idx_block != R || s.idx_top_k <= 0 || s.idx_top_k > INT32_MAX - R ||
        s.idx_top_k % R || cap < s.idx_top_k + R || !steps || !ids)
        throw core::DeviceError("qsa_select_prefill_with_current: unsupported geometry or cap");
    static const bool enabled = strata::env_auto("QSA_SELECT_FAST") != 0;
    static const bool sample_on = strata::env_auto("TOPK_SAMPLE") != 0;
    static const bool old = strata::env_get("TOPK_OLD") != nullptr;
    auto& q = queue_for(stream);
    const int budget = (int) s.idx_top_k;
    int64_t scores_ld = max_blocks;
    const int64_t q_tile = prefill_q_tile_plan(q, nq, max_blocks, active_blocks, cap, s, enabled, old, sample_on, scores_ld);
    int64_t tile_pooled_ready = 0;
    for (int64_t q0 = 0; q0 < nq; q0 += q_tile) {
        const int64_t qt = std::min<int64_t>(q_tile, nq - q0);
        const float* qi_ptr = q_idx + q0 * IDX_HEADS * IDX_DIM;
        int32_t* st_ptr = steps + q0 * kStepCount;
        float* sc_ptr = scores + q0 * scores_ld;
        int32_t* id_ptr = ids + q0 * cap;
        const bool fast = enabled && qt >= 16 && active_blocks >= 256 && xe::max_work_group(q) >= TOPK_T &&
                          q.get_device().get_info<sycl::info::device::local_mem_size>() >=
                              sizeof(float) * (SM_QS + SM_KS) * SM_KC;
        const bool use_bf16_sc =
            can_topk_prefill_bf16(q, fast, old, sample_on, active_blocks, cap, s) &&
            scores_tc_bf16(q, pooled, dead, qi_ptr, st_ptr, qt, scores_ld, s, reinterpret_cast<uint16_t*>(sc_ptr),
                           stream, active_blocks, tile_pooled_ready);
        bool used_bf16 = use_bf16_sc;
        if (!use_bf16_sc) {
            if (!scores_tc(pooled, dead, qi_ptr, st_ptr, qt, scores_ld, s, sc_ptr, stream, active_blocks, fast,
                           tile_pooled_ready, &used_bf16))
                qsa_block_scores(pooled, dead, qi_ptr, st_ptr, qt, scores_ld, s, sc_ptr, stream, active_blocks);
        }
        if (used_bf16) tile_pooled_ready = std::max(tile_pooled_ready, active_blocks);
        q.parallel_for(sycl::range<1>((size_t) qt), [=](sycl::id<1> id) {
            int32_t* st = st_ptr + id[0] * kStepCount;
            const int n = st[kStepNKv];
            const int complete = n - n % R;
            st[kStepNKv] = complete;
            st[kStepWidth] = complete < budget ? complete : budget;
        });
        if (use_bf16_sc) {
            select_topk_prefill_bf16(q, reinterpret_cast<const uint16_t*>(sc_ptr), st_ptr, qt, scores_ld,
                                     active_blocks, cap, id_ptr, stream);
        } else {
            select_topk_prefill(q, fast, old, sample_on, sc_ptr, st_ptr, qt, scores_ld, active_blocks, cap, s, id_ptr,
                                stream);
        }
        q.parallel_for(sycl::range<1>((size_t) qt), [=](sycl::id<1> id) {
            int32_t* st = st_ptr + id[0] * kStepCount;
            const int n = st[kStepPos] + 1, complete = n - n % R;
            int width = st[kStepWidth];
            int32_t* out = id_ptr + id[0] * cap;
            if (n != complete) {
                for (int cell = complete; cell < n; ++cell) out[width++] = cell;
            } else if (n > width && out[width - 1] != n - 1) {
                for (int cell = n - R; cell < n; ++cell) out[width++] = cell;
            }
            st[kStepNKv] = n;
            st[kStepWidth] = width;
        });
    }
}

void qsa_block_topk_with_current(const float* scores, int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                                 const QsaShapes& s, int32_t* ids, void* stream, int64_t active_blocks) {
    if (nq <= 0) return;
    if (!stream || s.idx_block != R || s.idx_top_k <= 0 || s.idx_top_k > INT32_MAX - R ||
        s.idx_top_k % R || cap < s.idx_top_k + R || !steps || !ids)
        throw core::DeviceError("qsa_block_topk_with_current: unsupported geometry or cap");
    auto& q = queue_for(stream);
    const int budget = (int) s.idx_top_k;
    static const bool multi_on = strata::env_auto("TOPK_MULTI") != 0;
    static const bool sample_on = strata::env_auto("TOPK_SAMPLE") != 0;
    static const bool old = strata::env_get("TOPK_OLD") != nullptr;
    if (nq <= kTopkMultiMaxQ && multi_on && sample_on && !old &&
        max_blocks > static_cast<int64_t>(TK_CACHED_T) * TK_CACHED_ROUNDS && topk_sample_fits<R>(q) &&
        topk_wide_fits<R, false>(q)) {
        if (TopkT1Scratch* scratch = topk_t1_scratch_buf(q); scratch != nullptr) {
            launch_topk_t1_multi<R, true>(q, scores, steps, max_blocks, cap, budget, ids, scratch, nq);
            return;
        }
    }
    // Rank whole blocks only. The tail is unioned afterwards, so even an arbitrarily large block score cannot
    // displace a tail cell. kStepPos keeps n_kv - 1 while the top-k reads the temporary complete-cell count.
    q.parallel_for(sycl::range<1>((size_t) nq), [=](sycl::id<1> id) {
        int32_t* st = steps + id[0] * kStepCount;
        const int n = st[kStepNKv];
        const int complete = n - n % R;
        st[kStepNKv] = complete;
        st[kStepWidth] = complete < budget ? complete : budget;
    });
    if (active_blocks > 0 && nq >= 16) {
        static const bool enabled = strata::env_auto("QSA_SELECT_FAST") != 0;
        static const bool sample_on = strata::env_auto("TOPK_SAMPLE") != 0;
        static const bool old = strata::env_get("TOPK_OLD") != nullptr;
        const bool fast = enabled && active_blocks >= 256 && xe::max_work_group(q) >= TOPK_T;
        select_topk_prefill(q, fast, old, sample_on, scores, steps, nq, max_blocks, active_blocks, cap, s, ids, stream);
    } else {
        qsa_block_topk(scores, steps, nq, max_blocks, cap, s, ids, stream);
    }
    q.parallel_for(sycl::range<1>((size_t) nq), [=](sycl::id<1> id) {
        int32_t* st = steps + id[0] * kStepCount;
        const int n = st[kStepPos] + 1, complete = n - n % R;
        int width = st[kStepWidth];
        int32_t* out = ids + id[0] * cap;
        if (n != complete) {
            for (int cell = complete; cell < n; ++cell) out[width++] = cell;
        } else if (n > width && out[width - 1] != n - 1) {
            for (int cell = n - R; cell < n; ++cell) out[width++] = cell;
        }
        st[kStepNKv] = n;
        st[kStepWidth] = width;
    });
}

void qsa_pool_preproj_f16(const float* in_k, const float* tail, const int32_t* new_src, uint16_t* kmean16,
                          int n_new, int n_embd, int n_full, int full_idx, int idx_block, void* stream) {
    if (n_new <= 0 || n_embd <= 0 || idx_block <= 0) return;
    constexpr int kWg = 256;
    const size_t d_blocks = (size_t) ((n_embd + kWg - 1) / kWg);
    const float inv_b = 1.0f / (float) idx_block;
    auto* km = reinterpret_cast<sycl::half*>(kmean16);
    auto& q = queue_for(stream);
    const auto ev = q.parallel_for(
        sycl::nd_range<2>(sycl::range<2>((size_t) n_new, d_blocks * kWg), sycl::range<2>(1, kWg)),
        [=](sycl::nd_item<2> it) {
            const int j = (int) it.get_group(0);
            const int d = (int) it.get_group(1) * kWg + (int) it.get_local_id(1);
            if (d >= n_embd) return;
            float acc = 0.0f;
            for (int t = 0; t < idx_block; ++t) {
                const int r = new_src[(size_t) j * (size_t) idx_block + (size_t) t];
                if (r >= 0) {
                    acc += in_k[(size_t) r * (size_t) n_embd + d];
                } else {
                    const int idx = -1 - r;
                    const int sl = idx / idx_block, qq = idx % idx_block;
                    acc += tail[(((size_t) sl * (size_t) n_full + (size_t) full_idx) * (size_t) idx_block +
                                 (size_t) qq) *
                                    (size_t) n_embd +
                                d];
                }
            }
            km[(size_t) j * (size_t) n_embd + d] = (sycl::half) (acc * inv_b);
        });
    finish(stream, ev, "qsa_pool_preproj_f16");
}

void qsa_tail_scatter(const float* in_k, const int32_t* tail_row, const int32_t* tail_dst, float* tail,
                      int n_tail, int n_embd, int n_full, int full_idx, int idx_block, void* stream) {
    if (n_tail <= 0 || n_embd <= 0 || idx_block <= 0) return;
    constexpr int kWg = 256;
    const size_t d_blocks = (size_t) ((n_embd + kWg - 1) / kWg);
    auto& q = queue_for(stream);
    const auto ev = q.parallel_for(
        sycl::nd_range<2>(sycl::range<2>((size_t) n_tail, d_blocks * kWg), sycl::range<2>(1, kWg)),
        [=](sycl::nd_item<2> it) {
            const int j = (int) it.get_group(0);
            const int d = (int) it.get_group(1) * kWg + (int) it.get_local_id(1);
            if (d >= n_embd) return;
            const int td = tail_dst[j];
            const int sl = td / idx_block, qq = td % idx_block;
            tail[(((size_t) sl * (size_t) n_full + (size_t) full_idx) * (size_t) idx_block + (size_t) qq) *
                     (size_t) n_embd +
                 d] = in_k[(size_t) tail_row[j] * (size_t) n_embd + d];
        });
    finish(stream, ev, "qsa_tail_scatter");
}

void qsa_rmsnorm_scatter_blocks(const float* kraw, const float* k_norm, const int32_t* new_dst, float* k_comp,
                                int n_new, int d_idx, int n_full, int full_idx, int max_blocks, float eps,
                                void* stream) {
    if (n_new <= 0 || d_idx <= 0) return;
    constexpr int kWg = 128;
    auto& q = queue_for(stream);
    const auto ev = q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>((size_t) n_new * kWg), sycl::range<1>(kWg)),
        [=](sycl::nd_item<1> it) {
            const int j = (int) it.get_group(0), tid = (int) it.get_local_id(0);
            const float* src = kraw + (size_t) j * (size_t) d_idx;
            float ss = 0.0f;
            for (int d = tid; d < d_idx; d += kWg) ss = sycl::fma(src[d], src[d], ss);
            const float inv =
                sycl::rsqrt(sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>()) / (float) d_idx + eps);
            const int sb = new_dst[j], s = sb / max_blocks, b = sb % max_blocks;
            float* dst = k_comp + (((size_t) s * (size_t) n_full + (size_t) full_idx) * (size_t) max_blocks +
                                   (size_t) b) *
                                      (size_t) d_idx;
            for (int d = tid; d < d_idx; d += kWg) dst[d] = src[d] * inv * k_norm[d];
        });
    finish(stream, ev, "qsa_rmsnorm_scatter_blocks");
}

void qsa_rmsnorm_heads_inplace(float* qraw, const float* q_norm, int n_rows, int d_idx, float eps, void* stream,
                               const float* w_head, int h_idx, float extra_scale) {
    if (n_rows <= 0 || d_idx <= 0) return;
    constexpr int kWg = 128;
    auto& q = queue_for(stream);
    const auto ev = q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>((size_t) n_rows * kWg), sycl::range<1>(kWg)),
        [=](sycl::nd_item<1> it) {
            const int row = (int) it.get_group(0), tid = (int) it.get_local_id(0);
            float* p = qraw + (size_t) row * (size_t) d_idx;
            float ss = 0.0f;
            for (int d = tid; d < d_idx; d += kWg) ss = sycl::fma(p[d], p[d], ss);
            const float inv =
                sycl::rsqrt(sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>()) / (float) d_idx + eps);
            sycl::group_barrier(it.get_group());
            const float head_sc = (w_head != nullptr && h_idx > 0) ? (w_head[row % h_idx] * extra_scale) : extra_scale;
            if (head_sc != 1.0f) {
                for (int d = tid; d < d_idx; d += kWg) p[d] = p[d] * inv * q_norm[d] * head_sc;
            } else {
                for (int d = tid; d < d_idx; d += kWg) p[d] = p[d] * inv * q_norm[d];
            }
        });
    finish(stream, ev, "qsa_rmsnorm_heads_inplace");
}

void qsa_weighted_block_scores(const float* k_comp, const float* q_idx, const float* w_head, const int32_t* steps,
                               const int32_t* q_slot, const uint8_t* use, int M, int n_full, int full_idx,
                               int max_blocks, int h_idx, int d_idx, int idx_block, int sink_blocks, int local_blocks,
                               float* scores, void* stream) {
    if (M <= 0 || max_blocks <= 0 || h_idx <= 0 || d_idx <= 0 || idx_block <= 0) return;
    constexpr int kWg = 256;
    const size_t b_groups = (size_t) ((max_blocks + kWg - 1) / kWg);
    const float scale = 1.0f / std::sqrt((float) d_idx);
    auto& q = queue_for(stream);
    const auto ev = q.parallel_for(
        sycl::nd_range<2>(sycl::range<2>((size_t) M, b_groups * kWg), sycl::range<2>(1, kWg)),
        [=](sycl::nd_item<2> it) {
            const int m = (int) it.get_group(0);
            const int b = (int) it.get_group(1) * kWg + (int) it.get_local_id(1);
            if (b >= max_blocks) return;
            const int n_bid = steps[(size_t) m * kStepCount + kStepNKv] / idx_block;
            float v = -1.0f;
            if (b < n_bid && (use == nullptr || use[m] != 0)) {
                if (b < sink_blocks || b >= n_bid - local_blocks) {
                    v = 1e6f;
                } else {
                    const float* kp =
                        k_comp + (((size_t) q_slot[m] * (size_t) n_full + (size_t) full_idx) * (size_t) max_blocks +
                                  (size_t) b) *
                                     (size_t) d_idx;
                    v = 0.0f;
                    for (int h = 0; h < h_idx; ++h) {
                        const float* qp = q_idx + ((size_t) m * (size_t) h_idx + (size_t) h) * (size_t) d_idx;
                        float d = 0.0f;
                        for (int t = 0; t < d_idx; ++t) d = sycl::fma(qp[t], kp[t], d);
                        const float wh = w_head != nullptr ? w_head[h] : 1.0f;
                        v = sycl::fma(wh, sycl::fmax(d * scale, 0.0f), v);
                    }
                }
            }
            scores[(size_t) m * (size_t) max_blocks + (size_t) b] = v;
        });
    finish(stream, ev, "qsa_weighted_block_scores");
}

}  // namespace strata::kernels

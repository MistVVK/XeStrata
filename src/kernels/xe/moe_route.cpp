// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/kernels/xe/moe_route.cpp - see include/strata/kernels/moe_route.hpp.
#include "strata/kernels/moe_route.hpp"

#include "strata/core/graph.hpp"
#include "strata/core/runtime.hpp"
#include "strata/kernels/glm5.hpp"
#include "strata/kernels/router_top10.hpp"
#include "strata/platform/env.hpp"
#define STRATA_DEVICE_ARCH_TAG_TU xe_moe_route
#include "strata/kernels/device_arch_tag.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <stdexcept>

namespace strata::kernels {

namespace moe_route_detail {

sycl::queue& queue_for(void* stream) { return core::Runtime::get().stream(stream); }

void finish(void* stream, const sycl::event& e, const char* what) {
    if (stream == nullptr) core::Runtime::get().wait(e, what);
}

constexpr int64_t kSlmHistMaxExperts = 2048;
constexpr size_t kHistWg = 256;
constexpr size_t kScanWg = 256;

// Accumulate histogram of idx[0..n) into dst[0..E), optionally recording out-of-range ids in bad_flag.
// Uses work-group SLM privatization when E fits in local memory to minimize global atomic contention.
sycl::event submit_histogram(sycl::queue& q, const int32_t* idx, int64_t n, int64_t E, int32_t* dst,
                             int32_t* bad_flag, bool allow_neg1) {
    using dev_ref = sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::device>;
    using wg_ref = sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                    sycl::access::address_space::local_space>;
    const size_t need_local = static_cast<size_t>(E + 1) * sizeof(int32_t);
    const bool use_slm = E > 0 && E <= kSlmHistMaxExperts && n >= static_cast<int64_t>(kHistWg) &&
                         q.get_device().get_info<sycl::info::device::local_mem_size>() >= need_local &&
                         q.get_device().get_info<sycl::info::device::max_work_group_size>() >= kHistWg;
    if (use_slm) {
        const size_t max_groups = 128;
        const size_t n_groups = std::min<size_t>(max_groups, static_cast<size_t>((n + static_cast<int64_t>(kHistWg) - 1) /
                                                                                 static_cast<int64_t>(kHistWg)));
        const int32_t min_ok = allow_neg1 ? -1 : 0;
        return q.submit([&](sycl::handler& h) {
            sycl::local_accessor<int32_t, 1> shist(sycl::range<1>(static_cast<size_t>(E + 1)), h);
            h.parallel_for(sycl::nd_range<1>(n_groups * kHistWg, kHistWg),
                           [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(kHistWg)]] {
                const int64_t lid = static_cast<int64_t>(it.get_local_id(0));
                const int64_t lsz = static_cast<int64_t>(it.get_local_range(0));
                for (int64_t e = lid; e <= E; e += lsz) shist[e] = 0;
                sycl::group_barrier(it.get_group());
                const int64_t step = static_cast<int64_t>(it.get_global_range(0));
                for (int64_t i = static_cast<int64_t>(it.get_global_id(0)); i < n; i += step) {
                    const int32_t ex = idx[i];
                    if (ex >= 0 && ex < E) {
                        wg_ref(shist[ex]).fetch_add(1);
                    } else if (bad_flag != nullptr && (ex < min_ok || ex >= E)) {
                        wg_ref(shist[E]).fetch_add(1);
                    }
                }
                sycl::group_barrier(it.get_group());
                for (int64_t e = lid; e < E; e += lsz) {
                    const int32_t v = shist[e];
                    if (v != 0) dev_ref(dst[e]).fetch_add(v);
                }
                if (bad_flag != nullptr && lid == 0 && shist[E] != 0) {
                    dev_ref(*bad_flag).fetch_add(shist[E]);
                }
            });
        });
    }
    const int32_t min_ok = allow_neg1 ? -1 : 0;
    return q.parallel_for(sycl::range<1>(static_cast<size_t>(n)), [=](sycl::id<1> id) {
        const int32_t ex = idx[id[0]];
        if (ex >= 0 && ex < E) {
            dev_ref(dst[ex]).fetch_add(1);
        } else if (bad_flag != nullptr && (ex < min_ok || ex >= E)) {
            dev_ref(*bad_flag).fetch_add(1);
        }
    });
}

sycl::event submit_scatter(sycl::queue& q, const int32_t* idx, const float* wt, int64_t T, int64_t K, int64_t E,
                           int32_t* cursor, int32_t* rows, float* w, int32_t* slot, int32_t* entry) {
    const int64_t n = T * K;
    using dev_ref = sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::device>;
    return q.parallel_for(sycl::range<1>(static_cast<size_t>(n)), [=](sycl::id<1> id) {
        const int64_t i = static_cast<int64_t>(id[0]);
        const int32_t ex = idx[i];
        if (ex == -1) {
            if (slot != nullptr) slot[i] = 0;
            return;
        }
        if (ex < 0 || ex >= E) return;
        const int32_t at = dev_ref(cursor[ex]).fetch_add(1);
        if (rows != nullptr) rows[at] = static_cast<int32_t>(i / K);
        if (w != nullptr && wt != nullptr) w[at] = wt[i];
        if (slot != nullptr) slot[i] = at;
        if (entry != nullptr) entry[at] = static_cast<int32_t>(i);
    });
}

// The ordered scatter: the T * K entries in blocks of `chunk`, a work-group a block.  (1) each block counts its
// entries per expert into its row of `blk` [blocks][E]; (2) each expert's column becomes the exclusive prefix over the
// blocks before it (and its total, the expert's count, when asked); (3) each block starts its experts at base[e] plus
// its column prefix and walks its entries in order, kRouteWg at a time, an entry's place the number of equal experts
// before it in the step.  Every expert's entries keep their order i = t * K + k, as the host grouping placed them:
// the device-wide atomic cursor of submit_scatter dealt the tokens of an expert out of order, and the gather after it
// (quantize_scatter) and moe_combine lost their locality (Flash-Next 32K on the B70: 16,717 ms against the host
// grouping's 15,374, 2026-12-02; this scatter 15,372).
constexpr size_t kRouteWg = 64;

struct RoutePlan {
    explicit RoutePlan(sycl::queue& q)
        : q(q),
          local_mem(q.get_device().get_info<sycl::info::device::local_mem_size>()),
          max_wg(q.get_device().get_info<sycl::info::device::max_work_group_size>()),
          // blocks enough for a few work-groups on each compute unit: past that a block's walk is short and the
          // table (blocks x E) and its column scan grow for nothing
          most_blocks(4 * static_cast<int64_t>(q.get_device().get_info<sycl::info::device::max_compute_units>())) {}
    ~RoutePlan() {
        if (blk != nullptr) {
            sycl::free(blk, q);
            core::graph_epoch_bump();   // a recorded step may hold the old one
        }
    }
    sycl::queue q;
    size_t local_mem, max_wg;
    int64_t most_blocks;
    std::mutex mu;
    int32_t* blk = nullptr;
    size_t cap = 0;
};

// the block table for n entries over E experts, or null where the ordered scatter does not fit (submit_scatter then)
int32_t* route_blocks(sycl::queue& q, int64_t n, int64_t E, int64_t& chunk, int64_t& blocks) {
    if (E > kSlmHistMaxExperts) return nullptr;
    RoutePlan& p = core::Runtime::of_queue(q).queue_item<RoutePlan>(q);
    if (p.max_wg < kRouteWg || p.local_mem < (static_cast<size_t>(E) + kRouteWg) * sizeof(int32_t)) return nullptr;
    const int64_t wg = static_cast<int64_t>(kRouteWg);
    const int64_t steps = std::max<int64_t>(1, (n + p.most_blocks * wg - 1) / (p.most_blocks * wg));
    chunk = steps * wg;
    blocks = (n + chunk - 1) / chunk;
    const size_t need = static_cast<size_t>(blocks * E);
    std::lock_guard<std::mutex> lock(p.mu);
    if (p.cap < need) {
        q.wait();
        if (p.blk != nullptr) {
            sycl::free(p.blk, q);
            core::graph_epoch_bump();
        }
        p.blk = sycl::malloc_device<int32_t>(need, q);
        p.cap = p.blk != nullptr ? need : 0;
    }
    return p.blk;
}

// (1) and (2): blk's columns as exclusive prefixes over the blocks, each expert's total into total[e] when not null
void submit_block_counts(sycl::queue& q, const int32_t* idx, int64_t n, int64_t E, int64_t chunk, int64_t blocks,
                         int32_t* blk, int32_t* total) {
    using wg_ref = sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                    sycl::access::address_space::local_space>;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<int32_t, 1> hist(sycl::range<1>(static_cast<size_t>(E)), h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(blocks) * kRouteWg, kRouteWg),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(kRouteWg)]] {
            const int64_t b = static_cast<int64_t>(it.get_group(0));
            const int64_t lid = static_cast<int64_t>(it.get_local_id(0));
            const int64_t wg = static_cast<int64_t>(kRouteWg);
            for (int64_t e = lid; e < E; e += wg) hist[e] = 0;
            sycl::group_barrier(it.get_group());
            const int64_t end = sycl::min(n, (b + 1) * chunk);
            for (int64_t i = b * chunk + lid; i < end; i += wg) {
                const int32_t ex = idx[i];
                if (ex >= 0 && ex < E) wg_ref(hist[ex]).fetch_add(1);
            }
            sycl::group_barrier(it.get_group());
            for (int64_t e = lid; e < E; e += wg) blk[b * E + e] = hist[e];
        });
    });
    const size_t scan_wg =
        std::min<size_t>(kScanWg, q.get_device().get_info<sycl::info::device::max_work_group_size>());
    const auto scan_body = [=](sycl::nd_item<1> it) {
        const auto grp = it.get_group();
        const int64_t e = static_cast<int64_t>(it.get_group(0));
        const int64_t lid = static_cast<int64_t>(it.get_local_id(0));
        const int64_t wgsz = static_cast<int64_t>(it.get_local_range(0));
        int32_t carry = 0;
        for (int64_t base = 0; base < blocks; base += wgsz) {
            const int64_t b = base + lid;
            const int32_t c = b < blocks ? blk[b * E + e] : 0;
            const int32_t exc = sycl::exclusive_scan_over_group(grp, c, 0, sycl::plus<int32_t>());
            if (b < blocks) blk[b * E + e] = carry + exc;
            carry += sycl::reduce_over_group(grp, c, sycl::plus<int32_t>());
        }
        if (total != nullptr && lid == 0) total[e] = carry;
    };
    if (scan_wg == kScanWg) {
        q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(E) * kScanWg, kScanWg),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(kScanWg)]] { scan_body(it); });
    } else {
        q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(E) * scan_wg, scan_wg), scan_body);
    }
}

// (3): expert e's entries of block b from base[e] + blk[b][e] on, in the order of i
sycl::event submit_ordered_scatter(sycl::queue& q, const int32_t* idx, const float* wt, int64_t T, int64_t K,
                                   int64_t E, int64_t chunk, int64_t blocks, const int32_t* blk, const int32_t* base,
                                   int32_t* rows, float* w, int32_t* slot, int32_t* entry) {
    const int64_t n = T * K;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<int32_t, 1> cur(sycl::range<1>(static_cast<size_t>(E)), h);
        sycl::local_accessor<int32_t, 1> step(sycl::range<1>(kRouteWg), h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(blocks) * kRouteWg, kRouteWg),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(kRouteWg)]] {
            const int64_t b = static_cast<int64_t>(it.get_group(0));
            const int lid = static_cast<int>(it.get_local_id(0));
            const int64_t wg = static_cast<int64_t>(kRouteWg);
            for (int64_t e = lid; e < E; e += wg) cur[e] = base[e] + blk[b * E + e];
            const int64_t end = sycl::min(n, (b + 1) * chunk);
            for (int64_t i0 = b * chunk; i0 < end; i0 += wg) {
                const int64_t i = i0 + lid;
                const int32_t ex = i < end ? idx[i] : -2;
                step[lid] = ex;
                sycl::group_barrier(it.get_group());   // the step's experts, and the cursors the step before moved
                const bool in = ex >= 0 && ex < E;
                int32_t at = 0;
                bool last = true;
                if (in) {
                    int32_t before = 0;
                    for (int j = 0; j < static_cast<int>(kRouteWg); ++j) {
                        const bool same = step[j] == ex;
                        before += same && j < lid ? 1 : 0;
                        last = last && !(same && j > lid);
                    }
                    at = cur[ex] + before;
                    if (rows != nullptr) rows[at] = static_cast<int32_t>(i / K);
                    if (w != nullptr && wt != nullptr) w[at] = wt[i];
                    if (slot != nullptr) slot[i] = at;
                    if (entry != nullptr) entry[at] = static_cast<int32_t>(i);
                } else if (ex == -1 && slot != nullptr) {
                    slot[i] = 0;
                }
                sycl::group_barrier(it.get_group());   // the step's reads of step[] and cur[] done
                if (in && last) cur[ex] = at + 1;
            }
        });
    });
}

sycl::event zero_i32(sycl::queue& q, int32_t* dst, size_t count) {
    constexpr size_t kWg = 256u;
    const size_t groups = (count + kWg - 1u) / kWg;
    return q.parallel_for(sycl::nd_range<1>(groups * kWg, kWg), [=](sycl::nd_item<1> it) {
        const size_t i = it.get_global_id(0);
        if (i < count) dst[i] = 0;
    });
}

}  // namespace moe_route_detail

bool moe_route_gpu_enabled() noexcept {
    static const bool on = strata::env_auto("GPU_ROUTER_GROUP") != 0;
    return on;
}

void moe_route_histogram(const int32_t* idx, int64_t n, int64_t E, int32_t* counts, void* stream, bool allow_neg1,
                         int32_t* routed_acc) {
    if (E <= 0 || counts == nullptr) return;
    sycl::queue& q = moe_route_detail::queue_for(stream);
    sycl::event e = moe_route_detail::zero_i32(q, counts, static_cast<size_t>(E + 1));
    if (n > 0) {
        e = moe_route_detail::submit_histogram(q, idx, n, E, counts, counts + E, allow_neg1);
        if (routed_acc != nullptr) {
            e = q.parallel_for(sycl::range<1>(static_cast<size_t>(E)),
                               [=](sycl::id<1> id) { routed_acc[id[0]] += counts[id[0]]; });
        }
    }
    moe_route_detail::finish(stream, e, "moe_route_histogram");
}

void moe_route_scatter_from_offsets(const int32_t* idx, const float* wt, int64_t T, int64_t K, int64_t E,
                                    const int32_t* offsets, int32_t* rows, float* w, int32_t* cursor, void* stream,
                                    int32_t* slot, int32_t* entry) {
    if (T <= 0 || K <= 0 || E <= 0) return;
    sycl::queue& q = moe_route_detail::queue_for(stream);
    int64_t chunk = 0, blocks = 0;
    sycl::event e;
    if (int32_t* blk = moe_route_detail::route_blocks(q, T * K, E, chunk, blocks); blk != nullptr) {
        moe_route_detail::submit_block_counts(q, idx, T * K, E, chunk, blocks, blk, nullptr);
        e = moe_route_detail::submit_ordered_scatter(q, idx, wt, T, K, E, chunk, blocks, blk, offsets, rows, w, slot,
                                                     entry);
    } else {
        q.memcpy(cursor, offsets, static_cast<size_t>(E) * sizeof(int32_t));
        e = moe_route_detail::submit_scatter(q, idx, wt, T, K, E, cursor, rows, w, slot, entry);
    }
    moe_route_detail::finish(stream, e, "moe_route_scatter_from_offsets");
}

void moe_route_lists(const int32_t* idx, const float* wt, int64_t T, int64_t K, int64_t E, int32_t* bounds,
                     int32_t* rows, float* w, int32_t* cursor, void* stream, int32_t* slot, int32_t* entry,
                     int32_t* routed_acc) {
    if (T <= 0 || K <= 0 || E <= 0) {
        if (E > 0 && bounds != nullptr) {
            sycl::queue& q = moe_route_detail::queue_for(stream);
            const auto e = moe_route_detail::zero_i32(q, bounds, static_cast<size_t>(E + 1));
            moe_route_detail::finish(stream, e, "moe_route_lists");
        }
        return;
    }
    sycl::queue& q = moe_route_detail::queue_for(stream);
    const int64_t n = T * K;
    // 1. Each expert's count into bounds[1..E]: the ordered scatter's column totals, or a histogram.
    int64_t chunk = 0, blocks = 0;
    int32_t* blk = moe_route_detail::route_blocks(q, n, E, chunk, blocks);
    if (blk != nullptr) {
        moe_route_detail::submit_block_counts(q, idx, n, E, chunk, blocks, blk, bounds + 1);
    } else {
        moe_route_detail::zero_i32(q, bounds, static_cast<size_t>(E + 1));
        moe_route_detail::submit_histogram(q, idx, n, E, bounds + 1, nullptr, true);
    }
    // 2. Work-group parallel prefix sum over E experts into bounds[0..E] (and cursor[0..E) for submit_scatter),
    //    optionally accumulating per-expert routed counts into routed_acc[0..E).
    int32_t* const cur = blk != nullptr ? nullptr : cursor;
    const size_t scan_wg = std::min<size_t>(
        moe_route_detail::kScanWg, q.get_device().get_info<sycl::info::device::max_work_group_size>());
    const auto list_scan = [=](sycl::nd_item<1> it) {
        const auto grp = it.get_group();
        const int64_t lid = static_cast<int64_t>(it.get_local_id(0));
        const int64_t wgsz = static_cast<int64_t>(it.get_local_range(0));
        int32_t carry = 0;
        for (int64_t base = 0; base < E; base += wgsz) {
            const int64_t ex = base + lid;
            const int32_t c = ex < E ? bounds[ex + 1] : 0;
            const int32_t exc = sycl::exclusive_scan_over_group(grp, c, 0, sycl::plus<int32_t>());
            const int32_t chunk_sum = sycl::reduce_over_group(grp, c, sycl::plus<int32_t>());
            sycl::group_barrier(grp);
            if (ex < E) {
                const int32_t off = carry + exc;
                bounds[ex] = off;
                if (cur != nullptr) cur[ex] = off;
                if (routed_acc != nullptr) routed_acc[ex] += c;
            }
            carry += chunk_sum;
            sycl::group_barrier(grp);
        }
        if (lid == 0) bounds[E] = carry;
    };
    if (scan_wg == moe_route_detail::kScanWg) {
        q.parallel_for(sycl::nd_range<1>(moe_route_detail::kScanWg, moe_route_detail::kScanWg),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(moe_route_detail::kScanWg)]] { list_scan(it); });
    } else {
        q.parallel_for(sycl::nd_range<1>(scan_wg, scan_wg), list_scan);
    }
    // 3. Scatter each (t, k) entry into its expert's slice.
    const sycl::event e =
        blk != nullptr ? moe_route_detail::submit_ordered_scatter(q, idx, wt, T, K, E, chunk, blocks, blk, bounds, rows,
                                                                  w, slot, entry)
                       : moe_route_detail::submit_scatter(q, idx, wt, T, K, E, cursor, rows, w, slot, entry);
    moe_route_detail::finish(stream, e, "moe_route_lists");
}

void moe_route_softmax(const float* logits, int64_t T, int64_t E, int64_t K, int32_t* idx, float* wt, void* stream) {
    if (T <= 0) return;
    router_top10(logits, static_cast<int>(T), static_cast<int>(E), static_cast<int>(K), idx, wt, stream);
}

void moe_route_sigmoid(const float* logits, const float* bias, int64_t T, int64_t E, int64_t K, bool norm, float scale,
                       int32_t* idx, float* wt, void* stream) {
    if (T <= 0) return;
    glm5_router_sigmoid(logits, bias, static_cast<int>(T), static_cast<int>(E), static_cast<int>(K), norm, scale, idx,
                        wt, stream);
}

void moe_route_dispatch_lists(const float* logits, const float* bias, bool sigmoid, bool norm, float scale, int64_t T,
                              int64_t E, int64_t K, int32_t* idx, float* wt, int32_t* bounds, int32_t* rows, float* w,
                              int32_t* cursor, void* stream, int32_t* slot) {
    if (T <= 0) {
        moe_route_lists(idx, wt, 0, K, E, bounds, rows, w, cursor, stream, slot);
        return;
    }
    if (sigmoid) moe_route_sigmoid(logits, bias, T, E, K, norm, scale, idx, wt, stream);
    else moe_route_softmax(logits, T, E, K, idx, wt, stream);
    moe_route_lists(idx, wt, T, K, E, bounds, rows, w, cursor, stream, slot);
}

}  // namespace strata::kernels

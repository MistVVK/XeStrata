// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/kernels/xe/moe_route.cpp - see include/strata/kernels/moe_route.hpp.
#include "strata/kernels/moe_route.hpp"

#include "strata/core/runtime.hpp"
#include "strata/kernels/glm5.hpp"
#include "strata/kernels/router_top10.hpp"
#include "strata/platform/env.hpp"
#define STRATA_DEVICE_ARCH_TAG_TU xe_moe_route
#include "strata/kernels/device_arch_tag.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cstdint>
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
            h.parallel_for(sycl::nd_range<1>(n_groups * kHistWg, kHistWg), [=](sycl::nd_item<1> it) {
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

}  // namespace moe_route_detail

bool moe_route_gpu_enabled() noexcept {
    static const bool on = strata::env_auto("GPU_ROUTER_GROUP") != 0;
    return on;
}

void moe_route_histogram(const int32_t* idx, int64_t n, int64_t E, int32_t* counts, void* stream, bool allow_neg1,
                         int32_t* routed_acc) {
    if (E <= 0 || counts == nullptr) return;
    sycl::queue& q = moe_route_detail::queue_for(stream);
    sycl::event e = q.memset(counts, 0, static_cast<size_t>(E + 1) * sizeof(int32_t));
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
    q.memcpy(cursor, offsets, static_cast<size_t>(E) * sizeof(int32_t));
    const sycl::event e = moe_route_detail::submit_scatter(q, idx, wt, T, K, E, cursor, rows, w, slot, entry);
    moe_route_detail::finish(stream, e, "moe_route_scatter_from_offsets");
}

void moe_route_lists(const int32_t* idx, const float* wt, int64_t T, int64_t K, int64_t E, int32_t* bounds,
                     int32_t* rows, float* w, int32_t* cursor, void* stream, int32_t* slot, int32_t* entry,
                     int32_t* routed_acc) {
    if (T <= 0 || K <= 0 || E <= 0) {
        if (E > 0 && bounds != nullptr) {
            sycl::queue& q = moe_route_detail::queue_for(stream);
            const auto e = q.memset(bounds, 0, static_cast<size_t>(E + 1) * sizeof(int32_t));
            moe_route_detail::finish(stream, e, "moe_route_lists");
        }
        return;
    }
    sycl::queue& q = moe_route_detail::queue_for(stream);
    const int64_t n = T * K;
    // 1. Histogram counts into bounds[1..E] (bounds[0] cleared to 0).
    q.memset(bounds, 0, static_cast<size_t>(E + 1) * sizeof(int32_t));
    moe_route_detail::submit_histogram(q, idx, n, E, bounds + 1, nullptr, true);
    // 2. Work-group parallel prefix sum over E experts into bounds[0..E] and cursor[0..E), optionally accumulating
    //    per-expert routed counts into routed_acc[0..E).
    const size_t scan_wg = std::min<size_t>(
        moe_route_detail::kScanWg, q.get_device().get_info<sycl::info::device::max_work_group_size>());
    q.parallel_for(sycl::nd_range<1>(scan_wg, scan_wg), [=](sycl::nd_item<1> it) {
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
                cursor[ex] = off;
                if (routed_acc != nullptr) routed_acc[ex] += c;
            }
            carry += chunk_sum;
            sycl::group_barrier(grp);
        }
        if (lid == 0) bounds[E] = carry;
    });
    // 3. Scatter each (t, k) entry into its expert's slice.
    const auto e = moe_route_detail::submit_scatter(q, idx, wt, T, K, E, cursor, rows, w, slot, entry);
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

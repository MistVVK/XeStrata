// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/kernels/xe/moe_route.cpp - see include/strata/kernels/moe_route.hpp.
#include "strata/kernels/moe_route.hpp"

#include "strata/core/runtime.hpp"
#include "strata/kernels/glm5.hpp"
#include "strata/kernels/router_top10.hpp"
#define STRATA_DEVICE_ARCH_TAG_TU xe_moe_route
#include "strata/kernels/device_arch_tag.hpp"

#include <sycl/sycl.hpp>

#include <cstdint>
#include <stdexcept>

namespace strata::kernels {

namespace moe_route_detail {

sycl::queue& queue_for(void* stream) { return core::Runtime::get().stream(stream); }

void finish(void* stream, const sycl::event& e, const char* what) {
    if (stream == nullptr) core::Runtime::get().wait(e, what);
}

}  // namespace moe_route_detail

void moe_route_lists(const int32_t* idx, const float* wt, int64_t T, int64_t K, int64_t E, int32_t* bounds,
                     int32_t* rows, float* w, int32_t* cursor, void* stream, int32_t* slot) {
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
    using ref = sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::device>;
    // Histogram counts into bounds[1..E], prefix-sum into bounds[0..E] and cursor[0..E), then scatter each (t, k)
    // entry into its expert's slice.
    q.memset(bounds, 0, static_cast<size_t>(E + 1) * sizeof(int32_t));
    q.parallel_for(sycl::range<1>(static_cast<size_t>(n)), [=](sycl::id<1> id) {
        const int32_t ex = idx[id[0]];
        if (ex >= 0 && ex < E) ref(bounds[ex + 1]).fetch_add(1);
    });
    q.single_task([=]() {
        for (int64_t ex = 0; ex < E; ++ex) {
            bounds[ex + 1] += bounds[ex];
            cursor[ex] = bounds[ex];
        }
    });
    const auto e = q.parallel_for(sycl::range<1>(static_cast<size_t>(n)), [=](sycl::id<1> id) {
        const int64_t i = static_cast<int64_t>(id[0]);
        const int32_t ex = idx[i];
        if (ex < 0 || ex >= E) return;
        const int32_t at = ref(cursor[ex]).fetch_add(1);
        rows[at] = static_cast<int32_t>(i / K);
        if (w != nullptr && wt != nullptr) w[at] = wt[i];
        if (slot != nullptr) slot[i] = at;
    });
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

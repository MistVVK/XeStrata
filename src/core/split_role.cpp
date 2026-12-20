// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/core/split_role.cpp - the GPU probe of the helper's fixed cost a layer; the prediction and the choice are pure,
// in split_role.hpp (both engines call them, split_role_test.cpp checks them on the CPU).
#include "strata/core/split_role.hpp"
#include "strata/core/gpu.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <thread>

namespace strata::core {

HelperLayerProbe probe_helper_layer_paired() {
    HelperLayerProbe out;
    constexpr size_t kMeta = (size_t) 2 << 10, kBytes = (size_t) 64 << 10;
    void* h = nullptr;
    void* d = nullptr;
    strata::gpu::Stream s = strata::gpu::stream_create();
    if (s == nullptr) return out;
    if (!strata::gpu::alloc_host(&h, kMeta) || !strata::gpu::alloc_device(&d, kBytes)) {
        if (h != nullptr) strata::gpu::free(h);
        strata::gpu::stream_destroy(s);
        return out;
    }
    std::memset(h, 0, kMeta);
    std::vector<double> sub, exec_after;
    sub.reserve(16);
    exec_after.reserve(16);
    // Warm-up trial 0 discarded, followed by 16 paired (t1 - t0, t2 - t1) measurements (v5 §4.1).
    for (int i = 0; i < 17; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        bool ok = strata::gpu::copy_async(d, h, kMeta, s);
        for (int c = 0; c < 3 && ok; ++c) ok = strata::gpu::memset_async((char*) d + kMeta, c, kBytes - kMeta, s);
        if (!ok) continue;
        const auto t1 = std::chrono::steady_clock::now();
        strata::gpu::Status st = strata::gpu::Status::Pending;
        while ((st = strata::gpu::stream_status(s)) == strata::gpu::Status::Pending) std::this_thread::yield();
        const auto t2 = std::chrono::steady_clock::now();
        if (st == strata::gpu::Status::Failed) continue;
        if (i > 0) {
            const double dt_sub = std::chrono::duration<double, std::milli>(t1 - t0).count();
            const double dt_exec = std::chrono::duration<double, std::milli>(t2 - t1).count();
            if (dt_sub >= 0.0 && dt_exec >= 0.0) {
                sub.push_back(dt_sub);
                exec_after.push_back(dt_exec);
            }
        }
    }
    strata::gpu::stream_sync(s);
    strata::gpu::free(d);
    strata::gpu::free(h);
    strata::gpu::stream_destroy(s);
    if (sub.empty() || exec_after.empty()) return out;
    std::sort(sub.begin(), sub.end());
    std::sort(exec_after.begin(), exec_after.end());
    out.submit_ms = sub[sub.size() / 2];
    out.exec_after_submit_ms = exec_after[exec_after.size() / 2];
    return out;
}

double probe_helper_layer_ms(double& submit_ms) {
    submit_ms = -1.0;
    const HelperLayerProbe p = probe_helper_layer_paired();
    if (!p.ok()) return -1.0;
    submit_ms = p.submit_ms;
    return p.submit_ms + p.exec_after_submit_ms;
}

}  // namespace strata::core

// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// tests/core/stream_memop_test.cpp - hardware stream memory ops (write/wait) on plain streams and recorded graphs.
#include "strata/core/gpu.hpp"
#include "strata/core/runtime.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <thread>

namespace {

int g_fails = 0;
#define CHECK(c)                                                                           \
    do {                                                                                   \
        if (!(c)) {                                                                        \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);              \
            ++g_fails;                                                                     \
        }                                                                                  \
    } while (0)

bool wait_flag(const uint32_t* h_ptr, uint32_t want, int timeout_ms) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (std::chrono::steady_clock::now() < deadline) {
        if (__atomic_load_n(h_ptr, __ATOMIC_ACQUIRE) >= want) return true;
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    return __atomic_load_n(h_ptr, __ATOMIC_ACQUIRE) >= want;
}

}  // namespace

int main() {
    try {
        strata::core::Runtime::get();
    } catch (const std::exception& e) {
        std::printf("stream_memop_test: no GPU (%s) - skipped\n", e.what());
        return 77;
    }

    uint32_t *h_wait = nullptr, *d_wait = nullptr;
    uint32_t *h_done = nullptr, *d_done = nullptr;
    CHECK(strata::gpu::alloc_signal_u32(&h_wait, &d_wait));
    CHECK(strata::gpu::alloc_signal_u32(&h_done, &d_done));
    if (h_wait == nullptr || h_done == nullptr) return 1;

    const bool plain_ok = strata::gpu::stream_memop_usable(false);
    const bool graph_ok = strata::gpu::stream_memop_usable(true);
    std::printf("stream_memop_test: usable plain=%d graph=%d\n", plain_ok ? 1 : 0, graph_ok ? 1 : 0);

    strata::gpu::Stream s = strata::gpu::stream_create();
    CHECK(s != nullptr);
    if (s == nullptr) return 1;

    // 1. Plain stream write + wait_ge (with host delay and below-threshold check)
    if (plain_ok) {
        __atomic_store_n(h_done, 0u, __ATOMIC_RELEASE);
        CHECK(strata::gpu::stream_write_u32(d_done, 42u, s));
        CHECK(strata::gpu::stream_sync(s));
        CHECK(__atomic_load_n(h_done, __ATOMIC_ACQUIRE) == 42u);

        __atomic_store_n(h_wait, 0u, __ATOMIC_RELEASE);
        __atomic_store_n(h_done, 0u, __ATOMIC_RELEASE);
        CHECK(strata::gpu::stream_wait_u32_ge(d_wait, 10u, s));
        CHECK(strata::gpu::stream_write_u32(d_done, 99u, s));

        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        CHECK(__atomic_load_n(h_done, __ATOMIC_ACQUIRE) == 0u);   // must still be waiting on 0

        __atomic_store_n(h_wait, 9u, __ATOMIC_RELEASE);
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        CHECK(__atomic_load_n(h_done, __ATOMIC_ACQUIRE) == 0u);   // 9 < 10: must still be waiting

        __atomic_store_n(h_wait, 10u, __ATOMIC_RELEASE);
        CHECK(wait_flag(h_done, 99u, 3000));
        CHECK(strata::gpu::stream_sync(s));
        CHECK(__atomic_load_n(h_done, __ATOMIC_ACQUIRE) == 99u);

        // Also test > threshold (15 >= 10)
        __atomic_store_n(h_wait, 15u, __ATOMIC_RELEASE);
        __atomic_store_n(h_done, 0u, __ATOMIC_RELEASE);
        CHECK(strata::gpu::stream_wait_u32_ge(d_wait, 10u, s));
        CHECK(strata::gpu::stream_write_u32(d_done, 123u, s));
        CHECK(wait_flag(h_done, 123u, 3000));
        CHECK(strata::gpu::stream_sync(s));
        CHECK(__atomic_load_n(h_done, __ATOMIC_ACQUIRE) == 123u);
    } else {
        // Verify clean false return when plain stream memops are disabled/unavailable
        const bool w = strata::gpu::stream_write_u32(d_done, 1u, s);
        const bool r = strata::gpu::stream_wait_u32_ge(d_wait, 1u, s);
        std::printf("stream_memop_test: plain disabled/partial (write=%d wait=%d)\n", w ? 1 : 0, r ? 1 : 0);
        if (w && !r) CHECK(strata::gpu::stream_sync(s));
    }

    // 2. Recorded graph: 3 consecutive replays with delayed host signaling
    if (graph_ok) {
        strata::gpu::Graph* g = nullptr;
        CHECK(strata::gpu::begin_capture(s));
        CHECK(strata::gpu::stream_wait_u32_ge(d_wait, 7u, s));
        CHECK(strata::gpu::stream_write_u32(d_done, 77u, s));
        CHECK(strata::gpu::end_capture(s, &g));
        CHECK(g != nullptr);
        if (g != nullptr) {
            for (int rep = 0; rep < 3; ++rep) {
                __atomic_store_n(h_wait, 0u, __ATOMIC_RELEASE);
                __atomic_store_n(h_done, 0u, __ATOMIC_RELEASE);
                CHECK(strata::gpu::graph_launch(g, s));
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
                CHECK(__atomic_load_n(h_done, __ATOMIC_ACQUIRE) == 0u);
                __atomic_store_n(h_wait, static_cast<uint32_t>(7 + rep), __ATOMIC_RELEASE);
                CHECK(wait_flag(h_done, 77u, 3000));
                CHECK(strata::gpu::stream_sync(s));
                CHECK(__atomic_load_n(h_done, __ATOMIC_ACQUIRE) == 77u);
            }
            strata::gpu::graph_destroy(g);
        }
    }

    strata::gpu::stream_destroy(s);
    strata::gpu::free_signal_u32(h_wait);
    strata::gpu::free_signal_u32(h_done);

    if (!plain_ok && !graph_ok) {
        std::printf("stream_memop_test: stream memops unavailable/disabled here - ok (fallback path)\n");
        return g_fails ? 1 : 0;
    }
    std::printf("stream_memop_test: %s\n", g_fails ? "FAILED" : "ok");
    return g_fails ? 1 : 0;
}

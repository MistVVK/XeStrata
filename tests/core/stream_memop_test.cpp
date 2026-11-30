// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// tests/core/stream_memop_test.cpp - hardware stream memory ops (write/wait) on plain streams and recorded graphs.
#include "strata/core/gpu.hpp"
#include "strata/core/runtime.hpp"
#include "strata/kernels/elementwise.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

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

constexpr int kPayloadWords = 64;

int32_t payload_word(int round, int idx) {
    return static_cast<int32_t>(static_cast<uint32_t>(round) * 0x9E3779B1u ^
                                (static_cast<uint32_t>(idx) * 0x85EBCA6Bu + 0xC2B2AE35u));
}

void fill_payload(int32_t* h_pay, int round) {
    for (int i = 0; i < kPayloadWords; ++i) h_pay[i] = payload_word(round, i);
    std::atomic_thread_fence(std::memory_order_release);
}

bool check_payload(const int32_t* got, int round) {
    for (int i = 0; i < kPayloadWords; ++i) {
        if (got[i] != payload_word(round, i)) return false;
    }
    return true;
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

    int32_t *h_pay = nullptr, *d_pay = nullptr, *d_dst = nullptr;
    void* h_pay_v = strata::gpu::alloc_host(kPayloadWords * sizeof(int32_t));
    void* d_pay_v = nullptr;
    CHECK(h_pay_v != nullptr && strata::gpu::device_pointer(&d_pay_v, h_pay_v));
    CHECK(strata::gpu::alloc_device(&d_dst, kPayloadWords * sizeof(int32_t)));
    if (h_pay_v == nullptr || d_pay_v == nullptr || d_dst == nullptr) return 1;
    h_pay = static_cast<int32_t*>(h_pay_v);
    d_pay = static_cast<int32_t*>(d_pay_v);
    std::memset(h_pay, 0, kPayloadWords * sizeof(int32_t));
    std::vector<int32_t> got(kPayloadWords, 0);

    const bool plain_ok = strata::gpu::stream_memop_usable(false);
    const bool graph_ok = strata::gpu::stream_memop_usable(true);
    std::printf("stream_memop_test: usable plain=%d graph=%d\n", plain_ok ? 1 : 0, graph_ok ? 1 : 0);

    strata::gpu::Stream s = strata::gpu::stream_create();
    CHECK(s != nullptr);
    if (s == nullptr) return 1;

    // 1. Plain stream write + wait_ge (host delay, below-threshold check, and 16-round payload coherency)
    if (plain_ok) {
        // Warm up copy_i32_from_mapped before any blocking wait (CUDA cuModuleLoadDataEx synchronizes the context).
        strata::kernels::copy_i32_from_mapped(d_dst, d_pay, kPayloadWords, s);
        CHECK(strata::gpu::stream_sync(s));

        __atomic_store_n(h_done, 0u, __ATOMIC_RELEASE);
        CHECK(strata::gpu::stream_write_u32(d_done, 42u, s));
        CHECK(strata::gpu::stream_sync(s));
        CHECK(__atomic_load_n(h_done, __ATOMIC_ACQUIRE) == 42u);

        __atomic_store_n(h_wait, 0u, __ATOMIC_RELEASE);
        __atomic_store_n(h_done, 0u, __ATOMIC_RELEASE);
        CHECK(strata::gpu::stream_wait_u32_ge(d_wait, 10u, s));
        strata::kernels::copy_i32_from_mapped(d_dst, d_pay, kPayloadWords, s);
        CHECK(strata::gpu::stream_write_u32(d_done, 99u, s));

        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        CHECK(__atomic_load_n(h_done, __ATOMIC_ACQUIRE) == 0u);   // must still be waiting on 0

        __atomic_store_n(h_wait, 9u, __ATOMIC_RELEASE);
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        CHECK(__atomic_load_n(h_done, __ATOMIC_ACQUIRE) == 0u);   // 9 < 10: must still be waiting

        fill_payload(h_pay, 1);
        __atomic_store_n(h_wait, 10u, __ATOMIC_RELEASE);
        CHECK(wait_flag(h_done, 99u, 3000));
        CHECK(strata::gpu::stream_sync(s));
        CHECK(__atomic_load_n(h_done, __ATOMIC_ACQUIRE) == 99u);
        CHECK(strata::gpu::copy(got.data(), d_dst, kPayloadWords * sizeof(int32_t)));
        CHECK(check_payload(got.data(), 1));

        // 16 rounds reusing the exact same host-mapped payload buffer (catches missing L2/remote-write flush)
        for (int round = 2; round <= 17; ++round) {
            const uint32_t thresh = static_cast<uint32_t>(10 + round);
            const uint32_t done_v = static_cast<uint32_t>(100 + round);
            __atomic_store_n(h_wait, 0u, __ATOMIC_RELEASE);
            __atomic_store_n(h_done, 0u, __ATOMIC_RELEASE);
            CHECK(strata::gpu::stream_wait_u32_ge(d_wait, thresh, s));
            strata::kernels::copy_i32_from_mapped(d_dst, d_pay, kPayloadWords, s);
            CHECK(strata::gpu::stream_write_u32(d_done, done_v, s));
            fill_payload(h_pay, round);
            __atomic_store_n(h_wait, thresh + (round == 2 ? 5u : 0u), __ATOMIC_RELEASE);
            CHECK(wait_flag(h_done, done_v, 3000));
            CHECK(strata::gpu::stream_sync(s));
            CHECK(__atomic_load_n(h_done, __ATOMIC_ACQUIRE) == done_v);
            CHECK(strata::gpu::copy(got.data(), d_dst, kPayloadWords * sizeof(int32_t)));
            CHECK(check_payload(got.data(), round));
        }
    } else {
        // Verify clean false/partial behavior when plain stream wait is disabled/unavailable
        __atomic_store_n(h_done, 0u, __ATOMIC_RELEASE);
        const bool w = strata::gpu::stream_write_u32(d_done, 42u, s);
        const bool r = strata::gpu::stream_wait_u32_ge(d_wait, 1u, s);
        std::printf("stream_memop_test: plain disabled/partial (write=%d wait=%d)\n", w ? 1 : 0, r ? 1 : 0);
        CHECK(!r);
        if (w) {
            CHECK(strata::gpu::stream_sync(s));
            CHECK(__atomic_load_n(h_done, __ATOMIC_ACQUIRE) == 42u);
        }
    }

    // 2. Recorded graph: 8 consecutive replays with delayed host signaling and reused payload buffer
    if (graph_ok) {
        strata::gpu::Graph* g = nullptr;
        CHECK(strata::gpu::begin_capture(s));
        CHECK(strata::gpu::stream_wait_u32_ge(d_wait, 7u, s));
        strata::kernels::copy_i32_from_mapped(d_dst, d_pay, kPayloadWords, s);
        CHECK(strata::gpu::stream_write_u32(d_done, 77u, s));
        CHECK(strata::gpu::end_capture(s, &g));
        CHECK(g != nullptr);
        if (g != nullptr) {
            for (int rep = 0; rep < 8; ++rep) {
                const int round = 100 + rep;
                __atomic_store_n(h_wait, 0u, __ATOMIC_RELEASE);
                __atomic_store_n(h_done, 0u, __ATOMIC_RELEASE);
                CHECK(strata::gpu::graph_launch(g, s));
                if (rep < 3) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                    CHECK(__atomic_load_n(h_done, __ATOMIC_ACQUIRE) == 0u);
                }
                fill_payload(h_pay, round);
                __atomic_store_n(h_wait, static_cast<uint32_t>(7 + rep), __ATOMIC_RELEASE);
                CHECK(wait_flag(h_done, 77u, 3000));
                CHECK(strata::gpu::stream_sync(s));
                CHECK(__atomic_load_n(h_done, __ATOMIC_ACQUIRE) == 77u);
                CHECK(strata::gpu::copy(got.data(), d_dst, kPayloadWords * sizeof(int32_t)));
                CHECK(check_payload(got.data(), round));
            }
            strata::gpu::graph_destroy(g);
        }
    }

    strata::gpu::stream_destroy(s);
    strata::gpu::free(d_dst);
    strata::gpu::free(h_pay);
    strata::gpu::free_signal_u32(h_wait);
    strata::gpu::free_signal_u32(h_done);

    if (!plain_ok && !graph_ok) {
        std::printf("stream_memop_test: stream memops unavailable/partial here - ok (fallback path)\n");
        return g_fails ? 1 : 0;
    }
    std::printf("stream_memop_test: %s\n", g_fails ? "FAILED" : "ok");
    return g_fails ? 1 : 0;
}

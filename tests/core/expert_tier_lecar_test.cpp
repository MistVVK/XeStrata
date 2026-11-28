// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// Unit tests & trace-replay A/B comparison for Candidate 7 (LeCaR adaptive eviction vs LRU vs LFU-decay).
#include "strata/core/expert_tier.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

using namespace strata::core;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_fail;
    }
}

struct ReplayResult {
    double hit_rate = 0.0;
    float final_w_lru = 0.5f;
};

// Simulates a single-layer expert cache of `slots` over `trace` (each step routes `k` experts).
// policy: 0 = LFU-decay (choose_swaps), 1 = pure LRU, 2 = LeCaR (choose_swaps_lecar).
ReplayResult replay(const std::vector<std::vector<int32_t>>& trace, int32_t n_expert, int32_t slots, int policy) {
    std::vector<int32_t> res((size_t) n_expert, -1);
    for (int32_t e = 0; e < slots; ++e) res[(size_t) e] = e;
    std::vector<float> usage((size_t) n_expert, 0.0f);
    std::vector<uint64_t> last_seen((size_t) n_expert, 0);
    LecarState lecar;
    lecar.init(1, n_expert, (size_t) slots * 2);

    int64_t hits = 0, total = 0;
    for (size_t step = 1; step <= trace.size(); ++step) {
        for (int32_t e : trace[step - 1]) {
            ++total;
            const bool hit = res[(size_t) e] >= 0;
            if (hit) ++hits;
            usage[(size_t) e] += 1.0f;
            last_seen[(size_t) e] = step;
            lecar.observe_route(0, e, step, hit);
        }
        if (step % 4 == 0) {
            constexpr int kSwaps = 4;
            if (policy == 0) {
                auto sw = choose_swaps(usage.data(), res.data(), 1, n_expert, 0.5f);
                const int n = std::min<int>((int) sw.size(), kSwaps);
                for (int i = 0; i < n; ++i) {
                    const int32_t slot = res[(size_t) sw[(size_t) i].out];
                    res[(size_t) sw[(size_t) i].out] = -1;
                    res[(size_t) sw[(size_t) i].in] = slot;
                }
            } else if (policy == 1) {
                // pure LRU: evict oldest resident experts for most recently seen missing experts
                std::vector<int32_t> miss, vict;
                for (int32_t e = 0; e < n_expert; ++e) {
                    if (res[(size_t) e] < 0 && last_seen[(size_t) e] + 4 >= step) miss.push_back(e);
                    else if (res[(size_t) e] >= 0) vict.push_back(e);
                }
                std::sort(miss.begin(), miss.end(), [&](int32_t a, int32_t b) { return last_seen[(size_t) a] > last_seen[(size_t) b]; });
                std::sort(vict.begin(), vict.end(), [&](int32_t a, int32_t b) { return last_seen[(size_t) a] < last_seen[(size_t) b]; });
                const int n = std::min<int>({kSwaps, (int) miss.size(), (int) vict.size()});
                for (int i = 0; i < n; ++i) {
                    const int32_t slot = res[(size_t) vict[(size_t) i]];
                    res[(size_t) vict[(size_t) i]] = -1;
                    res[(size_t) miss[(size_t) i]] = slot;
                }
            } else {
                auto sw = choose_swaps_lecar(usage.data(), res.data(), lecar, 1, n_expert, 0.5f,
                                             [](int64_t) { return 0; }, [](int64_t, int32_t) { return false; });
                const int n = std::min<int>((int) sw.size(), kSwaps);
                for (int i = 0; i < n; ++i) {
                    const int32_t slot = res[(size_t) sw[(size_t) i].out];
                    res[(size_t) sw[(size_t) i].out] = -1;
                    res[(size_t) sw[(size_t) i].in] = slot;
                    lecar.record_eviction(0, sw[(size_t) i].out, sw[(size_t) i].by_lru, step);
                }
            }
            for (float& u : usage) u *= 0.92f;
        }
    }
    return {(double) hits / (double) std::max<int64_t>(total, 1), lecar.layers[0].w_lru};
}
}  // namespace

int main() {
    constexpr int32_t E = 64, SLOTS = 16, K = 4;
    std::mt19937 rng(20261128);  // NOLINT(bugprone-random-generator-seed): reproducible trace

    // Workload A: Stationary Zipfian (hot core 0..15 gets 85% of traffic, tail 16..63 gets 15%)
    std::vector<std::vector<int32_t>> zipf(400);
    for (auto& step : zipf) {
        for (int j = 0; j < K; ++j) {
            const int32_t e = (rng() % 100 < 85) ? (int32_t) (rng() % 16) : (int32_t) (16 + rng() % 48);
            step.push_back(e);
        }
    }
    const auto z_lfu = replay(zipf, E, SLOTS, 0);
    const auto z_lru = replay(zipf, E, SLOTS, 1);
    const auto z_lec = replay(zipf, E, SLOTS, 2);
    std::printf("Zipfian  : LFU=%.4f LRU=%.4f LeCaR=%.4f (w_lru=%.3f)\n",
                z_lfu.hit_rate, z_lru.hit_rate, z_lec.hit_rate, z_lec.final_w_lru);
    check(z_lec.hit_rate >= z_lfu.hit_rate - 0.03, "LeCaR matches LFU on stationary Zipfian");

    // Workload B: Phase-shift (first 160 steps use 0..15; next 240 steps shift abruptly to 32..47)
    std::vector<std::vector<int32_t>> shift(400);
    for (size_t s = 0; s < shift.size(); ++s) {
        const int32_t base = s < 160 ? 0 : 32;
        for (int j = 0; j < K; ++j) {
            const int32_t e = (rng() % 100 < 92) ? (base + (int32_t) (rng() % 16)) : (int32_t) (rng() % E);
            shift[s].push_back(e);
        }
    }
    const auto s_lfu = replay(shift, E, SLOTS, 0);
    const auto s_lru = replay(shift, E, SLOTS, 1);
    const auto s_lec = replay(shift, E, SLOTS, 2);
    std::printf("PhaseShft: LFU=%.4f LRU=%.4f LeCaR=%.4f (w_lru=%.3f)\n",
                s_lfu.hit_rate, s_lru.hit_rate, s_lec.hit_rate, s_lec.final_w_lru);
    check(s_lec.hit_rate >= s_lfu.hit_rate, "LeCaR beats or matches LFU on phase-shift workload");

    // Workload C: Scan/burst + hot core (80% hot core 0..11, 20% sequential scan across 12..63)
    std::vector<std::vector<int32_t>> scan(400);
    int32_t cursor = 12;
    for (auto& step : scan) {
        for (int j = 0; j < K; ++j) {
            if (rng() % 100 < 80) step.push_back((int32_t) (rng() % 12));
            else {
                step.push_back(cursor);
                cursor = 12 + ((cursor - 12 + 1) % (E - 12));
            }
        }
    }
    const auto c_lfu = replay(scan, E, SLOTS, 0);
    const auto c_lru = replay(scan, E, SLOTS, 1);
    const auto c_lec = replay(scan, E, SLOTS, 2);
    std::printf("Scan+Core: LFU=%.4f LRU=%.4f LeCaR=%.4f (w_lru=%.3f)\n",
                c_lfu.hit_rate, c_lru.hit_rate, c_lec.hit_rate, c_lec.final_w_lru);
    check(c_lec.hit_rate > c_lru.hit_rate, "LeCaR beats pure LRU on scan+core workload");

    // Determinism check
    const auto det = replay(shift, E, SLOTS, 2);
    check(det.hit_rate == s_lec.hit_rate && det.final_w_lru == s_lec.final_w_lru, "LeCaR replay is deterministic");

    std::printf("expert_tier_lecar_test: %s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}

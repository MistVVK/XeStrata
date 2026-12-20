// SPDX-FileCopyrightText: 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND Apache-2.0
// XeStrata adapted the radiance MoE reference for checks alongside CPU expert offload.
// src/kernels/cpu/iqr_moe_cpu.cpp - model-agnostic IQR MoE blob layout/repackers, scratch sizing, exact CPU reference
// oracle (written after radiance's libref/ref_moe.cpp), and low-VRAM CPU expert offload routines.

#include "strata/kernels/iqr_moe.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/platform/env.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#include <mutex>
#include <set>
#include <thread>
#include <utility>
#include <vector>
#if defined(__linux__)
#include <sched.h>
#endif

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#define STRATA_IQR_MOE_AVX2_SIMD 1
#define STRATA_IQR_MOE_AVX2_FN __attribute__((target("avx2,fma")))
#else
#define STRATA_IQR_MOE_AVX2_SIMD 0
#endif

namespace strata::kernels::iqr {
namespace {

inline void cpu_spin_pause() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#endif
}

std::vector<int> detect_iqr_cpu_cores() noexcept {
    size_t target = 0;
    if (const char* env = strata::env_get("IQR_CPU_THREADS"); env != nullptr && env[0] != '\0') {
        const long v = std::strtol(env, nullptr, 10);
        if (v >= 1 && v <= 128) target = static_cast<size_t>(v);
    }
    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    std::vector<int> cores;
#if defined(__linux__)
    std::set<std::pair<long, long>> seen;
    for (unsigned c = 0; c < hw && c < 256u; ++c) {
        char p_core[96], p_pkg[96];
        std::snprintf(p_core, sizeof(p_core), "/sys/devices/system/cpu/cpu%u/topology/core_id", c);
        std::snprintf(p_pkg, sizeof(p_pkg), "/sys/devices/system/cpu/cpu%u/topology/physical_package_id", c);
        auto read_sysfs_long = [](const char* path, long fallback) -> long {
            std::FILE* f = std::fopen(path, "r");
            if (!f) return fallback;
            char buf[64]{};
            long val = fallback;
            if (std::fgets(buf, static_cast<int>(sizeof(buf)), f) != nullptr) {
                char* end = nullptr;
                const long parsed = std::strtol(buf, &end, 10);
                if (end != buf) val = parsed;
            }
            std::fclose(f);
            return val;
        };
        const long core_id = read_sysfs_long(p_core, -1);
        const long pkg_id = read_sysfs_long(p_pkg, 0);
        if (core_id >= 0 && seen.emplace(pkg_id, core_id).second) {
            cores.push_back(static_cast<int>(c));
        }
    }
#endif
    if (cores.empty()) {
        const size_t n = std::min<size_t>(std::max<size_t>(1u, hw > 2u ? hw - 2u : 1u), 20u);
        for (size_t i = 0; i < n; ++i) cores.push_back(static_cast<int>(i));
    }
    if (target > 0) {
        if (cores.size() > target) cores.resize(target);
        while (cores.size() < target && cores.size() < hw) {
            cores.push_back(static_cast<int>(cores.size() % hw));
        }
    } else if (cores.size() > 24u) {
        cores.resize(24u);
    }
    return cores;
}

// Low-latency spin-then-park thread pool for CPU overflow MoE decode: workers spin briefly (~1-2 ms) on an atomic
// generation counter so consecutive layers during decode wake in < 1 us with zero futex/mutex overhead, then park
// cleanly on a condition variable when idle.
class IqrCpuPool {
public:
    static IqrCpuPool& get() {
        static IqrCpuPool pool;
        return pool;
    }

    int thread_count() const noexcept { return static_cast<int>(workers_.size()) + 1; }

    void parallel_for(int count, const std::function<void(int)>& fn) {
        if (count <= 0) return;
        if (count == 1 || workers_.empty()) {
            for (int i = 0; i < count; ++i) fn(i);
            return;
        }
        bool expected = false;
        if (!busy_.compare_exchange_strong(expected, true, std::memory_order_acquire)) {
            for (int i = 0; i < count; ++i) fn(i);
            return;
        }
        fn_ = &fn;
        count_ = count;
        next_.store(0, std::memory_order_relaxed);
        done_.store(0, std::memory_order_relaxed);
        gen_.fetch_add(1, std::memory_order_seq_cst);
        if (sleeping_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_all();
        }

        // Calling thread participates in draining the work queue.
        for (;;) {
            if (next_.load(std::memory_order_relaxed) >= count) break;
            const int i = next_.fetch_add(1, std::memory_order_relaxed);
            if (i >= count) break;
            fn(i);
        }

        const int n_workers = static_cast<int>(workers_.size());
        while (done_.load(std::memory_order_acquire) < n_workers) {
            cpu_spin_pause();
        }
        fn_ = nullptr;
        busy_.store(false, std::memory_order_release);
    }

private:
    static constexpr uint32_t kSpinIters = 8000u;  // ~100-200 us on modern x86-64 before parking

    IqrCpuPool() {
        const std::vector<int> cores = detect_iqr_cpu_cores();
        if (cores.size() <= 1) return;
        // Host thread may already be pinned to one CPU (e.g. CPU 0) by generate.cpp; skip that CPU when placing
        // pool workers so workers never contend with the host thread on a single core.
        int host_cpu = -1;
#if defined(__linux__)
        {
            cpu_set_t cur;
            CPU_ZERO(&cur);
            if (sched_getaffinity(0, sizeof(cur), &cur) == 0 && CPU_COUNT(&cur) == 1) {
                for (int c = 0; c < CPU_SETSIZE; ++c) {
                    if (CPU_ISSET(c, &cur)) {
                        host_cpu = c;
                        break;
                    }
                }
            }
        }
#endif
        std::vector<int> worker_cpus;
        worker_cpus.reserve(cores.size());
        for (int c : cores) {
            if (c != host_cpu) worker_cpus.push_back(c);
        }
        if (worker_cpus.size() >= cores.size()) worker_cpus.resize(cores.size() - 1);
        workers_.reserve(worker_cpus.size());
        for (size_t tid = 0; tid < worker_cpus.size(); ++tid) {
            const int pin_cpu = worker_cpus[tid];
            workers_.emplace_back([this, pin_cpu] {
#if defined(__linux__)
                if (pin_cpu >= 0 && pin_cpu < CPU_SETSIZE) {
                    cpu_set_t mask;
                    CPU_ZERO(&mask);
                    CPU_SET(pin_cpu, &mask);
                    (void) sched_setaffinity(0, sizeof(mask), &mask);
                }
#else
                (void) pin_cpu;
#endif
                uint64_t seen = 0;
                for (;;) {
                    uint64_t g = gen_.load(std::memory_order_acquire);
                    if (g == seen) {
                        for (uint32_t sp = 0; sp < kSpinIters; ++sp) {
                            cpu_spin_pause();
                            g = gen_.load(std::memory_order_acquire);
                            if (g != seen || stop_.load(std::memory_order_relaxed)) break;
                        }
                    }
                    if (g == seen) {
                        if (stop_.load(std::memory_order_acquire)) return;
                        sleeping_.fetch_add(1, std::memory_order_seq_cst);
                        std::unique_lock<std::mutex> lk(mu_);
                        cv_.wait(lk, [&] {
                            return stop_.load(std::memory_order_acquire) ||
                                   gen_.load(std::memory_order_seq_cst) != seen;
                        });
                        lk.unlock();
                        sleeping_.fetch_sub(1, std::memory_order_seq_cst);
                        if (stop_.load(std::memory_order_acquire)) return;
                        g = gen_.load(std::memory_order_acquire);
                    }
                    if (stop_.load(std::memory_order_acquire)) return;
                    seen = g;
                    const std::function<void(int)>* fn = fn_;
                    const int count = count_;
                    if (fn != nullptr) {
                        for (;;) {
                            if (next_.load(std::memory_order_relaxed) >= count) break;
                            const int i = next_.fetch_add(1, std::memory_order_relaxed);
                            if (i >= count) break;
                            (*fn)(i);
                        }
                    }
                    done_.fetch_add(1, std::memory_order_release);
                }
            });
        }
    }

    ~IqrCpuPool() {
        stop_.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mu_);
        }
        cv_.notify_all();
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
    }

    std::mutex mu_;
    std::condition_variable cv_;
    std::vector<std::thread> workers_;
    alignas(64) std::atomic<uint64_t> gen_{0};
    alignas(64) std::atomic<int> next_{0};
    alignas(64) std::atomic<int> done_{0};
    alignas(64) std::atomic<int> sleeping_{0};
    std::atomic<bool> busy_{false};
    std::atomic<bool> stop_{false};
    const std::function<void(int)>* fn_ = nullptr;
    int count_ = 0;
};

inline int scale_groups(int K, ActScaleMode mode) noexcept {
    if (K <= 0) return 0;
    if (mode == ActScaleMode::PerRow) return 1;
    return K / (mode == ActScaleMode::Group256 ? 256 : kBlockK);
}

inline ActScaleMode act_scale_mode_for(const Form& f) noexcept {
    if (f.scale == ScaleKind::U8Group256RowBf16) return ActScaleMode::Group256;
    return ActScaleMode::Group128;
}

inline int8_t quant_i8_rne(float x) noexcept {
    const float r = std::nearbyintf(x);
    if (r >= 127.0f) return 127;
    if (r <= -127.0f) return -127;
    return static_cast<int8_t>(static_cast<int>(r));
}

/// Resolve expert `e` in `w` on host memory. Returns true if resident / fallback is available and fills `out`.
bool resolve_expert_host(const MoeExpertWeights& w, int e, WeightDev& out) noexcept {
    if (e < 0 || e >= w.n_expert) return false;
    out = WeightDev{};
    out.form = w.mat.form;
    out.rows = w.mat.rows;
    out.cols = w.mat.cols;

    if (w.blob_base != nullptr) {
        const uint8_t* blob = nullptr;
        if (w.res_slot == nullptr) {
            blob = w.blob_base + static_cast<size_t>(e) * w.blob_stride;
        } else {
            const int32_t sl = w.res_slot[e];
            if (sl >= 0) {
                const size_t off = w.slot_offsets != nullptr ? static_cast<size_t>(w.slot_offsets[sl])
                                                             : static_cast<size_t>(sl) * w.blob_stride;
                blob = w.blob_base + off;
            } else if (w.fallback_blobs != nullptr && w.fallback_blobs[e] != 0u) {
                blob = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(w.fallback_blobs[e]));
            } else {
                return false;
            }
        }
        out = weight_dev_from_blob(w.mat, blob + w.mat_off);
        out.xform_smooth_inv = w.xform_smooth_inv;
        out.xform_sign = w.xform_sign;
        return out.codes != nullptr && out.scale != nullptr;
    }

    if (!w.codes_ptrs || !w.scale_ptrs) return false;
    const uint64_t cp = w.codes_ptrs[e];
    const uint64_t sp = w.scale_ptrs[e];
    if (cp == 0u || sp == 0u) return false;
    out.codes = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(cp));
    out.scale = reinterpret_cast<const void*>(static_cast<uintptr_t>(sp));
    out.xform_smooth_inv = w.xform_smooth_inv;
    out.xform_sign = w.xform_sign;
    if (w.scale2_ptrs != nullptr && w.scale2_ptrs[e] != 0u) {
        out.scale2 = reinterpret_cast<const void*>(static_cast<uintptr_t>(w.scale2_ptrs[e]));
    }
    if (w.aux_ptrs != nullptr && w.aux_ptrs[e] != 0u) {
        if (w.mat.form.kind == Kind::Zero) {
            out.zeros = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(w.aux_ptrs[e]));
        } else {
            out.lut = reinterpret_cast<const int8_t*>(static_cast<uintptr_t>(w.aux_ptrs[e]));
        }
    }
    return true;
}

inline bool expert_is_live_host(int e, int n_expert, const int32_t* res_slot, const uint64_t* fallback_blobs) noexcept {
    if (e < 0 || e >= n_expert) return false;
    if (res_slot == nullptr) return true;
    if (res_slot[e] >= 0) return true;
    return fallback_blobs != nullptr && fallback_blobs[e] != 0u;
}

template<bool BF16_OUT>
void store_zero_row(void* y, int64_t ldy, int row, int N) noexcept {
    const size_t off = static_cast<size_t>(row) * static_cast<size_t>(ldy);
    if constexpr (BF16_OUT) {
        std::memset(static_cast<uint16_t*>(y) + off, 0, static_cast<size_t>(N) * sizeof(uint16_t));
    } else {
        std::memset(static_cast<float*>(y) + off, 0, static_cast<size_t>(N) * sizeof(float));
    }
}

template<bool BF16_OUT>
void gemm_single_row(const WeightDev& wd, const int8_t* xq_row, const float* xs_row, void* y_row) {
    if constexpr (BF16_OUT) {
        cpu::gemm_bf16(wd, xq_row, xs_row, 1, static_cast<uint16_t*>(y_row), wd.rows);
    } else {
        cpu::gemm(wd, xq_row, xs_row, 1, static_cast<float*>(y_row), wd.rows, false);
    }
}

template<bool BF16_OUT>
void moe_gemm_direct_impl(const MoeExpertWeights& w, const int8_t* xq, const float* xs, const MoeDirectRoute& route,
                          void* y, int64_t ldy) {
    if (!route.expert_ids || !xq || !xs || !y || route.T <= 0 || route.top_k <= 0 || w.n_expert <= 0 ||
        w.mat.rows <= 0 || w.mat.cols <= 0) {
        return;
    }
    const int n_slots = route.T * route.top_k;
    const int K = w.mat.cols;
    const int ngrp = scale_groups(K, act_scale_mode_for(w.mat.form));
    auto run_slot = [&](int s) {
        const int e = route.expert_ids[s];
        if (e < 0 || e >= w.n_expert) {
            store_zero_row<BF16_OUT>(y, ldy, s, w.mat.rows);
            return;
        }
        WeightDev wd{};
        if (!resolve_expert_host(w, e, wd)) {
            if (route.zero_missing) store_zero_row<BF16_OUT>(y, ldy, s, w.mat.rows);
            return;
        }
        const int tok = route.a_sorted ? s : (s / route.top_k);
        const int8_t* xr = xq + static_cast<size_t>(tok) * static_cast<size_t>(K);
        const float* xsr = xs + static_cast<size_t>(tok) * static_cast<size_t>(ngrp);
        if constexpr (BF16_OUT) {
            gemm_single_row<true>(wd, xr, xsr, static_cast<uint16_t*>(y) + static_cast<size_t>(s) * static_cast<size_t>(ldy));
        } else {
            gemm_single_row<false>(wd, xr, xsr, static_cast<float*>(y) + static_cast<size_t>(s) * static_cast<size_t>(ldy));
        }
    };
    IqrCpuPool::get().parallel_for(n_slots, run_slot);
}

template<bool BF16_OUT>
void moe_gemm_sorted_impl(const MoeExpertWeights& w, const int8_t* xq, const float* xs, const MoeSortedRoute& route,
                          void* y, int64_t ldy) {
    if (!route.sorted_slots || !route.expert_off || !xq || !xs || !y || route.n_slots <= 0 || w.n_expert <= 0 ||
        w.mat.rows <= 0 || w.mat.cols <= 0) {
        return;
    }
    const int K = w.mat.cols;
    const int ngrp = scale_groups(K, act_scale_mode_for(w.mat.form));
    const int div = route.tok_div > 0 ? route.tok_div : std::max(1, route.top_k);
    thread_local std::vector<int8_t> tl_xq;
    thread_local std::vector<float> tl_xs;

    for (int e = 0; e < w.n_expert; ++e) {
        const int rs = std::clamp(route.expert_off[e], 0, route.n_slots);
        const int re = std::clamp(route.expert_off[e + 1], rs, route.n_slots);
        if (rs >= re) continue;
        WeightDev wd{};
        if (!resolve_expert_host(w, e, wd)) {
            if (route.zero_missing) {
                for (int r = rs; r < re; ++r) store_zero_row<BF16_OUT>(y, ldy, r, w.mat.rows);
            }
            continue;
        }
        const int cnt = re - rs;
        if (route.a_sorted) {
            const int8_t* xr = xq + static_cast<size_t>(rs) * static_cast<size_t>(K);
            const float* xsr = xs + static_cast<size_t>(rs) * static_cast<size_t>(ngrp);
            if constexpr (BF16_OUT) {
                cpu::gemm_bf16(wd, xr, xsr, cnt,
                               static_cast<uint16_t*>(y) + static_cast<size_t>(rs) * static_cast<size_t>(ldy), ldy);
            } else {
                cpu::gemm(wd, xr, xsr, cnt, static_cast<float*>(y) + static_cast<size_t>(rs) * static_cast<size_t>(ldy),
                          ldy, false);
            }
            continue;
        }
        bool any_neg = false;
        for (int r = rs; r < re; ++r) {
            if (route.sorted_slots[r] < 0) {
                any_neg = true;
                break;
            }
        }
        if (!any_neg && cnt >= 2) {
            tl_xq.resize(static_cast<size_t>(cnt) * static_cast<size_t>(K));
            tl_xs.resize(static_cast<size_t>(cnt) * static_cast<size_t>(ngrp));
            for (int i = 0; i < cnt; ++i) {
                const int tok = route.sorted_slots[rs + i] / div;
                std::memcpy(tl_xq.data() + static_cast<size_t>(i) * static_cast<size_t>(K),
                            xq + static_cast<size_t>(tok) * static_cast<size_t>(K), static_cast<size_t>(K));
                std::memcpy(tl_xs.data() + static_cast<size_t>(i) * static_cast<size_t>(ngrp),
                            xs + static_cast<size_t>(tok) * static_cast<size_t>(ngrp),
                            static_cast<size_t>(ngrp) * sizeof(float));
            }
            if constexpr (BF16_OUT) {
                cpu::gemm_bf16(wd, tl_xq.data(), tl_xs.data(), cnt,
                               static_cast<uint16_t*>(y) + static_cast<size_t>(rs) * static_cast<size_t>(ldy), ldy);
            } else {
                cpu::gemm(wd, tl_xq.data(), tl_xs.data(), cnt,
                          static_cast<float*>(y) + static_cast<size_t>(rs) * static_cast<size_t>(ldy), ldy, false);
            }
            continue;
        }
        for (int r = rs; r < re; ++r) {
            const int32_t sl = route.sorted_slots[r];
            if (sl < 0) {
                store_zero_row<BF16_OUT>(y, ldy, r, w.mat.rows);
                continue;
            }
            const int tok = sl / div;
            const int8_t* xr = xq + static_cast<size_t>(tok) * static_cast<size_t>(K);
            const float* xsr = xs + static_cast<size_t>(tok) * static_cast<size_t>(ngrp);
            if constexpr (BF16_OUT) {
                gemm_single_row<true>(wd, xr, xsr,
                                      static_cast<uint16_t*>(y) + static_cast<size_t>(r) * static_cast<size_t>(ldy));
            } else {
                gemm_single_row<false>(wd, xr, xsr,
                                       static_cast<float*>(y) + static_cast<size_t>(r) * static_cast<size_t>(ldy));
            }
        }
    }
    const int live = std::clamp(route.expert_off[w.n_expert], 0, route.n_slots);
    for (int r = live; r < route.n_slots; ++r) store_zero_row<BF16_OUT>(y, ldy, r, w.mat.rows);
}

#if STRATA_IQR_MOE_AVX2_SIMD

STRATA_IQR_MOE_AVX2_FN inline __m256 fast_exp_f32_avx2(__m256 z) noexcept {
    const __m256 vmin = _mm256_set1_ps(-88.0f);
    const __m256 vmax = _mm256_set1_ps(88.0f);
    z = _mm256_max_ps(_mm256_min_ps(z, vmax), vmin);
    const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693359375f);
    const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f);
    const __m256 n = _mm256_round_ps(_mm256_mul_ps(z, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256 r = _mm256_fnmadd_ps(n, ln2_lo, _mm256_fnmadd_ps(n, ln2_hi, z));
    __m256 p = _mm256_set1_ps(1.38888889e-3f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.33333333e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.16666667e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.66666667e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    const __m256i ni = _mm256_cvtps_epi32(n);
    const __m256 pow2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(ni, _mm256_set1_epi32(127)), 23));
    return _mm256_mul_ps(p, pow2);
}

STRATA_IQR_MOE_AVX2_FN inline void fwht128_regs_moe_avx2(__m256 (&v)[16]) noexcept {
    const __m256 sign_odd = _mm256_setr_ps(0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f);
    const __m256 sign_hi2 = _mm256_setr_ps(0.0f, 0.0f, -0.0f, -0.0f, 0.0f, 0.0f, -0.0f, -0.0f);
    const __m256 sign_hi4 = _mm256_setr_ps(0.0f, 0.0f, 0.0f, 0.0f, -0.0f, -0.0f, -0.0f, -0.0f);
    for (int i = 0; i < 16; ++i) {
        __m256 x = v[i];
        x = _mm256_add_ps(_mm256_moveldup_ps(x), _mm256_xor_ps(_mm256_movehdup_ps(x), sign_odd));
        x = _mm256_add_ps(_mm256_shuffle_ps(x, x, 0x44), _mm256_xor_ps(_mm256_shuffle_ps(x, x, 0xEE), sign_hi2));
        x = _mm256_add_ps(_mm256_permute2f128_ps(x, x, 0x00),
                          _mm256_xor_ps(_mm256_permute2f128_ps(x, x, 0x11), sign_hi4));
        v[i] = x;
    }
    for (int i = 0; i < 16; i += 2) {
        const __m256 a = v[i], b = v[i + 1];
        v[i] = _mm256_add_ps(a, b);
        v[i + 1] = _mm256_sub_ps(a, b);
    }
    for (int i = 0; i < 16; i += 4) {
        for (int j = 0; j < 2; ++j) {
            const __m256 a = v[i + j], b = v[i + j + 2];
            v[i + j] = _mm256_add_ps(a, b);
            v[i + j + 2] = _mm256_sub_ps(a, b);
        }
    }
    for (int i = 0; i < 16; i += 8) {
        for (int j = 0; j < 4; ++j) {
            const __m256 a = v[i + j], b = v[i + j + 4];
            v[i + j] = _mm256_add_ps(a, b);
            v[i + j + 4] = _mm256_sub_ps(a, b);
        }
    }
    for (int j = 0; j < 8; ++j) {
        const __m256 a = v[j], b = v[j + 8];
        v[j] = _mm256_add_ps(a, b);
        v[j + 8] = _mm256_sub_ps(a, b);
    }
}

STRATA_IQR_MOE_AVX2_FN inline float hmax_ymm_moe_ps(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 m = _mm_max_ps(lo, hi);
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 0x55));
    return _mm_cvtss_f32(m);
}

STRATA_IQR_MOE_AVX2_FN inline __m128i quant16_f32_to_i8_moe_avx2(__m256 a, __m256 b, __m256 vinv) noexcept {
    const __m256i vmin = _mm256_set1_epi32(-127);
    const __m256i vmax = _mm256_set1_epi32(127);
    const __m256i qa = _mm256_max_epi32(_mm256_min_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(a, vinv)), vmax), vmin);
    const __m256i qb = _mm256_max_epi32(_mm256_min_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(b, vinv)), vmax), vmin);
    __m256i p16 = _mm256_packs_epi32(qa, qb);
    p16 = _mm256_permute4x64_epi64(p16, 0xD8);
    const __m256i p8 = _mm256_packs_epi16(p16, p16);
    return _mm_unpacklo_epi64(_mm256_castsi256_si128(p8), _mm256_extracti128_si256(p8, 1));
}

STRATA_IQR_MOE_AVX2_FN inline void eval_moe_act_block128_avx2(const float* gp, const float* up,
                                                              const MoeActParams& act, bool rotated,
                                                              __m256 (&dst)[16]) noexcept {
    const __m256 neg_zero = _mm256_set1_ps(-0.0f);
    const __m256 v_one = _mm256_set1_ps(1.0f);
    const __m256 v_zero = _mm256_setzero_ps();
    if (act.kind == MoeActKind::SwiGLU && act.has_gate) {
        for (int i = 0; i < 16; ++i) {
            const size_t off = static_cast<size_t>(i) * 8;
            const __m256 g = _mm256_loadu_ps(gp + off);
            const __m256 u = _mm256_loadu_ps(up + off);
            const __m256 sig = _mm256_div_ps(v_one, _mm256_add_ps(v_one, fast_exp_f32_avx2(_mm256_xor_ps(g, neg_zero))));
            dst[i] = _mm256_mul_ps(_mm256_mul_ps(g, sig), u);
        }
    } else if (act.kind == MoeActKind::SigmoidMul && act.has_gate) {
        for (int i = 0; i < 16; ++i) {
            const size_t off = static_cast<size_t>(i) * 8;
            const __m256 g = _mm256_loadu_ps(gp + off);
            const __m256 u = _mm256_loadu_ps(up + off);
            const __m256 sig = _mm256_div_ps(v_one, _mm256_add_ps(v_one, fast_exp_f32_avx2(_mm256_xor_ps(g, neg_zero))));
            dst[i] = _mm256_mul_ps(sig, u);
        }
    } else if (act.kind == MoeActKind::ReLU2) {
        if (!act.has_gate) {
            for (int i = 0; i < 16; ++i) {
                const __m256 v = _mm256_max_ps(_mm256_loadu_ps(up + static_cast<size_t>(i) * 8), v_zero);
                dst[i] = _mm256_mul_ps(v, v);
            }
        } else {
            for (int i = 0; i < 16; ++i) {
                const size_t off = static_cast<size_t>(i) * 8;
                const __m256 v = _mm256_max_ps(_mm256_loadu_ps(gp + off), v_zero);
                dst[i] = _mm256_mul_ps(_mm256_mul_ps(v, v), _mm256_loadu_ps(up + off));
            }
        }
    } else {
        alignas(32) float buf[kBlockK];
        for (int i = 0; i < kBlockK; ++i) {
            buf[i] = cpu::eval_moe_act(act.has_gate ? gp[i] : 0.0f, up[i], act);
        }
        for (int i = 0; i < 16; ++i) dst[i] = _mm256_load_ps(buf + static_cast<size_t>(i) * 8);
    }
    if (rotated) fwht128_regs_moe_avx2(dst);
}

STRATA_IQR_MOE_AVX2_FN void moe_act_had_quant_strip_f32_avx2(const float* gate_base, int64_t ld_g, const float* up_base,
                                                             int64_t ld_u, int n_rows, int strip_len,
                                                             const MoeActParams& act, bool rotated, bool g256,
                                                             int8_t* q_base, int64_t ld_q, float* s_base,
                                                             int64_t ld_s) noexcept {
    const int grp = g256 ? 256 : kBlockK;
    const int ngrp = strip_len / grp;
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));

    for (int r = 0; r < n_rows; ++r) {
        const float* gr = gate_base ? (gate_base + static_cast<size_t>(r) * static_cast<size_t>(ld_g)) : nullptr;
        const float* ur = up_base + static_cast<size_t>(r) * static_cast<size_t>(ld_u);
        int8_t* qr = q_base + static_cast<size_t>(r) * static_cast<size_t>(ld_q);
        float* sr = s_base + static_cast<size_t>(r) * static_cast<size_t>(ld_s);
        for (int g = 0; g < ngrp; ++g) {
            const int b0 = g * grp;
            __m256 v0[16];
            __m256 v1[16];
            eval_moe_act_block128_avx2(gr ? gr + b0 : nullptr, ur + b0, act, rotated, v0);
            __m256 am = _mm256_setzero_ps();
            for (int i = 0; i < 16; ++i) am = _mm256_max_ps(am, _mm256_and_ps(v0[i], abs_mask));
            if (g256) {
                eval_moe_act_block128_avx2(gr ? gr + b0 + kBlockK : nullptr, ur + b0 + kBlockK, act, rotated, v1);
                for (int i = 0; i < 16; ++i) am = _mm256_max_ps(am, _mm256_and_ps(v1[i], abs_mask));
            }
            const float amax = hmax_ymm_moe_ps(am);
            const float sc = amax > 0.0f ? amax * (1.0f / 127.0f) : 1.0f;
            const float inv = amax > 0.0f ? 1.0f / sc : 0.0f;
            sr[g] = sc;
            const __m256 vinv = _mm256_set1_ps(inv);
            for (int i = 0; i < 16; i += 2) {
                _mm_storeu_si128(reinterpret_cast<__m128i*>(qr + b0 + static_cast<size_t>(i) * 8),
                                 quant16_f32_to_i8_moe_avx2(v0[i], v0[i + 1], vinv));
            }
            if (g256) {
                for (int i = 0; i < 16; i += 2) {
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(qr + b0 + kBlockK + static_cast<size_t>(i) * 8),
                                     quant16_f32_to_i8_moe_avx2(v1[i], v1[i + 1], vinv));
                }
            }
        }
    }
}

STRATA_IQR_MOE_AVX2_FN void quant_unrotated_f32_avx2(const float* x, int64_t ldx, int cnt, int K, int8_t* q, float* s,
                                                     bool g256) noexcept {
    const int grp = g256 ? 256 : kBlockK;
    const int ngrp = K / grp;
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    for (int t = 0; t < cnt; ++t) {
        const float* xr = x + static_cast<size_t>(t) * static_cast<size_t>(ldx);
        int8_t* qr = q + static_cast<size_t>(t) * static_cast<size_t>(K);
        float* sr = s + static_cast<size_t>(t) * static_cast<size_t>(ngrp);
        for (int g = 0; g < ngrp; ++g) {
            const int b0 = g * grp;
            __m256 am = _mm256_setzero_ps();
            for (int i = 0; i < grp; i += 8) {
                am = _mm256_max_ps(am, _mm256_and_ps(_mm256_loadu_ps(xr + b0 + i), abs_mask));
            }
            const float amax = hmax_ymm_moe_ps(am);
            const float sc = amax > 0.0f ? amax * (1.0f / 127.0f) : 1.0f;
            const float inv = amax > 0.0f ? 1.0f / sc : 0.0f;
            sr[g] = sc;
            const __m256 vinv = _mm256_set1_ps(inv);
            for (int i = 0; i < grp; i += 16) {
                const __m256 a = _mm256_loadu_ps(xr + b0 + i);
                const __m256 b = _mm256_loadu_ps(xr + b0 + i + 8);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(qr + b0 + i), quant16_f32_to_i8_moe_avx2(a, b, vinv));
            }
        }
    }
}

STRATA_IQR_MOE_AVX2_FN void fma_accum_f32_avx2(float* dst, const float* src, float w, int n) noexcept {
    const __m256 vw = _mm256_set1_ps(w);
    int h = 0;
    for (; h + 32 <= n; h += 32) {
        _mm256_storeu_ps(dst + h + 0, _mm256_fmadd_ps(_mm256_loadu_ps(src + h + 0), vw, _mm256_loadu_ps(dst + h + 0)));
        _mm256_storeu_ps(dst + h + 8, _mm256_fmadd_ps(_mm256_loadu_ps(src + h + 8), vw, _mm256_loadu_ps(dst + h + 8)));
        _mm256_storeu_ps(dst + h + 16, _mm256_fmadd_ps(_mm256_loadu_ps(src + h + 16), vw, _mm256_loadu_ps(dst + h + 16)));
        _mm256_storeu_ps(dst + h + 24, _mm256_fmadd_ps(_mm256_loadu_ps(src + h + 24), vw, _mm256_loadu_ps(dst + h + 24)));
    }
    for (; h + 8 <= n; h += 8) {
        _mm256_storeu_ps(dst + h, _mm256_fmadd_ps(_mm256_loadu_ps(src + h), vw, _mm256_loadu_ps(dst + h)));
    }
    for (; h < n; ++h) dst[h] = std::fma(src[h], w, dst[h]);
}

#endif  // STRATA_IQR_MOE_AVX2_SIMD

void moe_act_had_quant_strip_f32(const float* gate_base, int64_t ld_g, const float* up_base, int64_t ld_u, int n_rows,
                                 int strip_len, const MoeActParams& act, bool rotated, ActScaleMode scale_mode,
                                 int8_t* q_base, int64_t ld_q, float* s_base, int64_t ld_s) {
#if STRATA_IQR_MOE_AVX2_SIMD
    if (scale_mode != ActScaleMode::PerRow && strata::kernels::cpu::cpu_avx2_ok()) {
        moe_act_had_quant_strip_f32_avx2(gate_base, ld_g, up_base, ld_u, n_rows, strip_len, act, rotated,
                                         scale_mode == ActScaleMode::Group256, q_base, ld_q, s_base, ld_s);
        return;
    }
#endif
    const int grp = (scale_mode == ActScaleMode::Group256) ? 256 : kBlockK;
    const int ngrp = strip_len / grp;
    float buf[256];
    for (int r = 0; r < n_rows; ++r) {
        const float* gr = gate_base ? (gate_base + static_cast<size_t>(r) * static_cast<size_t>(ld_g)) : nullptr;
        const float* ur = up_base + static_cast<size_t>(r) * static_cast<size_t>(ld_u);
        int8_t* qr = q_base + static_cast<size_t>(r) * static_cast<size_t>(ld_q);
        float* sr = s_base + static_cast<size_t>(r) * static_cast<size_t>(ld_s);
        for (int g_idx = 0; g_idx < ngrp; ++g_idx) {
            const int b0 = g_idx * grp;
            for (int i = 0; i < grp; ++i) {
                buf[i] = cpu::eval_moe_act(act.has_gate ? gr[b0 + i] : 0.0f, ur[b0 + i], act);
            }
            if (rotated) {
                for (int b = 0; b < grp; b += kBlockK) cpu::fwht128_inplace(buf + b);
            }
            float amax = 0.0f;
            for (int i = 0; i < grp; ++i) amax = std::max(amax, std::fabs(buf[i]));
            const float sc = amax > 0.0f ? amax * (1.0f / 127.0f) : 1.0f;
            const float inv = amax > 0.0f ? 1.0f / sc : 0.0f;
            sr[g_idx] = sc;
            for (int i = 0; i < grp; ++i) qr[b0 + i] = quant_i8_rne(buf[i] * inv);
        }
    }
}

inline void fma_accum_f32(float* dst, const float* src, float w, int n) noexcept {
#if STRATA_IQR_MOE_AVX2_SIMD
    if (strata::kernels::cpu::cpu_avx2_ok()) {
        fma_accum_f32_avx2(dst, src, w, n);
        return;
    }
#endif
    for (int h = 0; h < n; ++h) dst[h] = std::fma(src[h], w, dst[h]);
}

template<bool BF16_IN>
void moe_gated_had_quant_impl(const void* gate_up, int64_t ld_gu, int n_rows, int inter, const MoeActParams& act,
                              bool rotated, ActScaleMode scale_mode, int8_t* q, float* s, const int32_t* row_expert,
                              int n_expert, const int32_t* res_slot, const uint64_t* fallback_blobs) {
    if (!gate_up || !q || !s || n_rows <= 0 || inter <= 0 || (inter % kBlockK) != 0) return;
    if (scale_mode == ActScaleMode::Group256 && (inter % 256) != 0) return;

    const int ngrp = scale_groups(inter, scale_mode);
    if constexpr (!BF16_IN) {
        if (scale_mode != ActScaleMode::PerRow && (row_expert == nullptr || n_expert <= 0)) {
            const auto* gp = static_cast<const float*>(gate_up);
            const float* gate_ptr = act.has_gate ? gp : nullptr;
            const float* up_ptr = act.has_gate ? (gp + inter) : gp;
            moe_act_had_quant_strip_f32(gate_ptr, ld_gu, up_ptr, ld_gu, n_rows, inter, act, rotated, scale_mode, q,
                                        inter, s, ngrp);
            return;
        }
    }

    thread_local std::vector<float> tmp;
    tmp.resize(static_cast<size_t>(inter));
    for (int r = 0; r < n_rows; ++r) {
        if (row_expert != nullptr && n_expert > 0) {
            if (!expert_is_live_host(row_expert[r], n_expert, res_slot, fallback_blobs)) continue;
        }
        const size_t base = static_cast<size_t>(r) * static_cast<size_t>(ld_gu);
        if constexpr (!BF16_IN) {
            if (scale_mode != ActScaleMode::PerRow) {
                const auto* gp = static_cast<const float*>(gate_up) + base;
                moe_act_had_quant_strip_f32(act.has_gate ? gp : nullptr, ld_gu, act.has_gate ? (gp + inter) : gp, ld_gu,
                                            1, inter, act, rotated, scale_mode,
                                            q + static_cast<size_t>(r) * static_cast<size_t>(inter), inter,
                                            s + static_cast<size_t>(r) * static_cast<size_t>(ngrp), ngrp);
                continue;
            }
        }
        for (int i = 0; i < inter; ++i) {
            float g = 0.0f;
            float u = 0.0f;
            if constexpr (BF16_IN) {
                const auto* gp = static_cast<const uint16_t*>(gate_up) + base;
                if (act.has_gate) {
                    g = f32_from_bf16(gp[i]);
                    u = f32_from_bf16(gp[inter + i]);
                } else {
                    u = f32_from_bf16(gp[i]);
                }
            } else {
                const auto* gp = static_cast<const float*>(gate_up) + base;
                if (act.has_gate) {
                    g = gp[i];
                    u = gp[inter + i];
                } else {
                    u = gp[i];
                }
            }
            const float val = cpu::eval_moe_act(g, u, act);
            if constexpr (BF16_IN) {
                tmp[static_cast<size_t>(i)] = f32_from_bf16(bf16_from_f32(val));
            } else {
                tmp[static_cast<size_t>(i)] = val;
            }
        }
        int8_t* qr = q + static_cast<size_t>(r) * static_cast<size_t>(inter);
        float* sr = s + static_cast<size_t>(r) * static_cast<size_t>(ngrp);
        if (scale_mode == ActScaleMode::PerRow) {
            float amax = 0.0f;
            for (int b = 0; b < inter; b += kBlockK) {
                if (rotated) cpu::fwht128_inplace(tmp.data() + b);
                for (int i = 0; i < kBlockK; ++i) {
                    amax = std::max(amax, std::fabs(tmp[static_cast<size_t>(b) + static_cast<size_t>(i)]));
                }
            }
            const float m = std::max(amax, 1e-8f);
            const float inv = 127.0f / m;
            sr[0] = rotated ? (m / (127.0f * std::sqrt(static_cast<float>(kBlockK)))) : (m / 127.0f);
            for (int i = 0; i < inter; ++i) qr[i] = quant_i8_rne(tmp[static_cast<size_t>(i)] * inv);
        } else {
            const int grp = (scale_mode == ActScaleMode::Group256) ? 256 : kBlockK;
            for (int g_idx = 0; g_idx < ngrp; ++g_idx) {
                const int b0 = g_idx * grp;
                if (rotated) {
                    for (int b = b0; b < b0 + grp; b += kBlockK) cpu::fwht128_inplace(tmp.data() + b);
                }
                float amax = 0.0f;
                for (int i = 0; i < grp; ++i) {
                    amax = std::max(amax, std::fabs(tmp[static_cast<size_t>(b0) + static_cast<size_t>(i)]));
                }
                const float sc = amax > 0.0f ? amax * (1.0f / 127.0f) : 1.0f;
                const float inv = amax > 0.0f ? 1.0f / sc : 0.0f;
                sr[g_idx] = sc;
                for (int i = 0; i < grp; ++i) {
                    qr[b0 + i] = quant_i8_rne(tmp[static_cast<size_t>(b0) + static_cast<size_t>(i)] * inv);
                }
            }
        }
    }
}

template<bool BF16_IO>
void moe_combine_impl(const void* down_out, int64_t ld_down, const int32_t* expert_ids, const float* router_w, int T,
                      int top_k, int hidden, void* out, int64_t ld_out, const int32_t* slot_map, const void* shared,
                      const float* shared_gate, bool add_out, int n_expert, const int32_t* res_slot,
                      const uint64_t* fallback_blobs) {
    if (!down_out || !router_w || !out || T <= 0 || top_k <= 0 || hidden <= 0) return;
    for (int t = 0; t < T; ++t) {
        const float sh_scale = (shared != nullptr && shared_gate != nullptr)
                                   ? (1.0f / (1.0f + std::exp(-shared_gate[t])))
                                   : 1.0f;
        for (int h = 0; h < hidden; ++h) {
            float acc = 0.0f;
            if (add_out) {
                if constexpr (BF16_IO) {
                    acc = f32_from_bf16(
                        static_cast<const uint16_t*>(out)[static_cast<size_t>(t) * static_cast<size_t>(ld_out) +
                                                          static_cast<size_t>(h)]);
                } else {
                    acc = static_cast<const float*>(out)[static_cast<size_t>(t) * static_cast<size_t>(ld_out) +
                                                         static_cast<size_t>(h)];
                }
            }
            for (int k = 0; k < top_k; ++k) {
                const int s = t * top_k + k;
                if (expert_ids != nullptr && n_expert > 0) {
                    if (!expert_is_live_host(expert_ids[s], n_expert, res_slot, fallback_blobs)) continue;
                }
                const int row = slot_map != nullptr ? slot_map[s] : s;
                if (row < 0) continue;
                float dv = 0.0f;
                if constexpr (BF16_IO) {
                    dv = f32_from_bf16(
                        static_cast<const uint16_t*>(down_out)[static_cast<size_t>(row) * static_cast<size_t>(ld_down) +
                                                               static_cast<size_t>(h)]);
                } else {
                    dv = static_cast<const float*>(down_out)[static_cast<size_t>(row) * static_cast<size_t>(ld_down) +
                                                             static_cast<size_t>(h)];
                }
                acc = std::fma(dv, router_w[s], acc);
            }
            if (shared != nullptr) {
                float sv = 0.0f;
                if constexpr (BF16_IO) {
                    sv = f32_from_bf16(
                        static_cast<const uint16_t*>(shared)[static_cast<size_t>(t) * static_cast<size_t>(hidden) +
                                                             static_cast<size_t>(h)]);
                } else {
                    sv = static_cast<const float*>(shared)[static_cast<size_t>(t) * static_cast<size_t>(hidden) +
                                                           static_cast<size_t>(h)];
                }
                acc = std::fma(sv, sh_scale, acc);
            }
            const size_t ooff = static_cast<size_t>(t) * static_cast<size_t>(ld_out) + static_cast<size_t>(h);
            if constexpr (BF16_IO) {
                static_cast<uint16_t*>(out)[ooff] = bf16_from_f32(acc);
            } else {
                static_cast<float*>(out)[ooff] = acc;
            }
        }
    }
}

template<bool BF16_IO>
void moe_ffn_from_i8_impl(const MoeExpertWeights& gu, const MoeExpertWeights& dn, const int8_t* xq, const float* xs,
                          const int32_t* expert_ids, const float* router_w, int T, int top_k, const MoeActParams& act,
                          void* out, int64_t ld_out, const void* shared, const float* shared_gate, bool add_out) {
    if (T <= 0 || top_k <= 0 || !xq || !xs || !expert_ids || !router_w || !out) return;
    const int n_slots = T * top_k;
    const int inter = dn.mat.cols;
    const int hidden = dn.mat.rows;
    const int gu_rows = gu.mat.rows;
    const ActScaleMode dn_sm = act_scale_mode_for(dn.mat.form);
    const int dn_ngrp = scale_groups(inter, dn_sm);

    std::vector<int8_t> hq(static_cast<size_t>(n_slots) * static_cast<size_t>(inter), 0);
    std::vector<float> hs(static_cast<size_t>(n_slots) * static_cast<size_t>(dn_ngrp), 1.0f);

    MoeDirectRoute r_gu{};
    r_gu.expert_ids = expert_ids;
    r_gu.T = T;
    r_gu.top_k = top_k;
    r_gu.a_sorted = false;
    r_gu.zero_missing = false;

    MoeDirectRoute r_dn = r_gu;
    r_dn.a_sorted = true;

    if constexpr (BF16_IO) {
        std::vector<uint16_t> gu_buf(static_cast<size_t>(n_slots) * static_cast<size_t>(gu_rows), 0u);
        std::vector<uint16_t> dn_buf(static_cast<size_t>(n_slots) * static_cast<size_t>(hidden), 0u);
        moe_gemm_direct_impl<true>(gu, xq, xs, r_gu, gu_buf.data(), gu_rows);
        moe_gated_had_quant_impl<true>(gu_buf.data(), gu_rows, n_slots, inter, act, dn.mat.form.rotated, dn_sm,
                                       hq.data(), hs.data(), expert_ids, gu.n_expert, gu.res_slot, gu.fallback_blobs);
        moe_gemm_direct_impl<true>(dn, hq.data(), hs.data(), r_dn, dn_buf.data(), hidden);
        moe_combine_impl<true>(dn_buf.data(), hidden, expert_ids, router_w, T, top_k, hidden, out, ld_out, nullptr,
                               shared, shared_gate, add_out, dn.n_expert, dn.res_slot, dn.fallback_blobs);
    } else {
        std::vector<float> gu_buf(static_cast<size_t>(n_slots) * static_cast<size_t>(gu_rows), 0.0f);
        std::vector<float> dn_buf(static_cast<size_t>(n_slots) * static_cast<size_t>(hidden), 0.0f);
        moe_gemm_direct_impl<false>(gu, xq, xs, r_gu, gu_buf.data(), gu_rows);
        moe_gated_had_quant_impl<false>(gu_buf.data(), gu_rows, n_slots, inter, act, dn.mat.form.rotated, dn_sm,
                                        hq.data(), hs.data(), expert_ids, gu.n_expert, gu.res_slot, gu.fallback_blobs);
        moe_gemm_direct_impl<false>(dn, hq.data(), hs.data(), r_dn, dn_buf.data(), hidden);
        moe_combine_impl<false>(dn_buf.data(), hidden, expert_ids, router_w, T, top_k, hidden, out, ld_out, nullptr,
                                shared, shared_gate, add_out, dn.n_expert, dn.res_slot, dn.fallback_blobs);
    }
}

}  // namespace

// ---- Layout, repack, and scratch sizing helpers ----

ExpertMatLayout make_expert_mat_layout(const Form& form, int rows, int cols, bool has_col_factor) noexcept {
    ExpertMatLayout l{};
    l.form = form;
    l.rows = rows;
    l.cols = cols;
    if (rows <= 0 || cols <= 0) return l;
    l.codes_off = 0;
    l.scale_off = repacked_codes_bytes(form, rows, cols);
    l.scale2_off = l.scale_off + repacked_scale_bytes(form, rows, cols);
    l.has_scale2 = (form.scale == ScaleKind::RowF32) ? has_col_factor : (repacked_scale2_bytes(form, rows, cols) > 0);
    const size_t s2_bytes = l.has_scale2 ? repacked_scale2_bytes(form, rows, cols) : 0u;
    l.aux_off = l.scale2_off + s2_bytes;
    const size_t aux_bytes = repacked_aux_bytes(form, rows, cols);
    l.has_aux = (aux_bytes > 0);
    l.total_bytes = l.aux_off + aux_bytes;
    return l;
}

ExpertBlobLayout make_expert_blob_layout(const Form& gu_form, const Form& dn_form, int hidden, int inter, bool has_gate,
                                         bool gu_has_col_factor, bool dn_has_col_factor) noexcept {
    ExpertBlobLayout b{};
    b.hidden = hidden;
    b.inter = inter;
    b.has_gate = has_gate;
    b.gu = make_expert_mat_layout(gu_form, has_gate ? 2 * inter : inter, hidden, gu_has_col_factor);
    b.dn = make_expert_mat_layout(dn_form, hidden, inter, dn_has_col_factor);
    b.gu_off = 0;
    b.dn_off = b.gu.total_bytes;
    b.total_bytes = b.dn_off + b.dn.total_bytes;
    return b;
}

WeightDev weight_dev_from_blob(const ExpertMatLayout& layout, const uint8_t* mat_base) noexcept {
    WeightDev w{};
    w.form = layout.form;
    w.rows = layout.rows;
    w.cols = layout.cols;
    if (!mat_base || layout.total_bytes == 0) return w;
    w.codes = mat_base + layout.codes_off;
    w.scale = mat_base + layout.scale_off;
    if (layout.has_scale2) w.scale2 = mat_base + layout.scale2_off;
    if (layout.has_aux) {
        if (layout.form.kind == Kind::Zero) w.zeros = mat_base + layout.aux_off;
        else w.lut = reinterpret_cast<const int8_t*>(mat_base + layout.aux_off);
    }
    return w;
}

bool repack_expert_mat(const ExpertMatLayout& layout, const CanonicalPlanes& src, uint8_t* dst_mat, size_t dst_bytes,
                       std::string* err) {
    if (!dst_mat || dst_bytes < layout.total_bytes || layout.total_bytes == 0) {
        if (err) *err = "iqr_moe::repack_expert_mat: destination buffer too small";
        return false;
    }
    const size_t c_bytes = repacked_codes_bytes(layout.form, layout.rows, layout.cols);
    const size_t s_bytes = repacked_scale_bytes(layout.form, layout.rows, layout.cols);
    const size_t s2_bytes = layout.has_scale2 ? repacked_scale2_bytes(layout.form, layout.rows, layout.cols) : 0u;
    const size_t aux_bytes = layout.has_aux ? repacked_aux_bytes(layout.form, layout.rows, layout.cols) : 0u;
    return repack_weight(layout.form, layout.rows, layout.cols, src, dst_mat + layout.codes_off, c_bytes,
                         dst_mat + layout.scale_off, s_bytes,
                         layout.has_scale2 ? (dst_mat + layout.scale2_off) : nullptr, s2_bytes,
                         layout.has_aux ? (dst_mat + layout.aux_off) : nullptr, aux_bytes, err);
}

bool repack_expert_blob(const ExpertBlobLayout& layout, const CanonicalPlanes& gu_src, const CanonicalPlanes& dn_src,
                        uint8_t* dst_blob, size_t dst_bytes, std::string* err) {
    if (!dst_blob || dst_bytes < layout.total_bytes || layout.total_bytes == 0) {
        if (err) *err = "iqr_moe::repack_expert_blob: destination buffer too small";
        return false;
    }
    if (!repack_expert_mat(layout.gu, gu_src, dst_blob + layout.gu_off, layout.gu.total_bytes, err)) return false;
    return repack_expert_mat(layout.dn, dn_src, dst_blob + layout.dn_off, layout.dn.total_bytes, err);
}

size_t moe_gemm_scratch_bytes(int n_slots, int n_expert) noexcept {
    if (n_slots <= 0 || n_expert <= 0) return 0;
    const size_t active = static_cast<size_t>(std::min(n_slots, n_expert));
    const size_t cap_small = active + 4u;
    const size_t cap_mma = active + static_cast<size_t>(n_slots / 32) + 4u;
    // Header (counts[4], 16B) + small_map (16B/entry) + mma_map (16B/entry)
    return align256(16u) + align256(cap_small * 16u) + align256(cap_mma * 16u);
}

size_t moe_ffn_scratch_bytes(int T, int top_k, int n_expert, int hidden, int inter, bool has_gate, bool bf16_io,
                             ActScaleMode act_scale_mode) noexcept {
    if (T <= 0 || top_k <= 0 || n_expert <= 0 || hidden <= 0 || inter <= 0) return 0;
    const size_t n_slots = static_cast<size_t>(T) * static_cast<size_t>(top_k);
    const size_t gu_rows = static_cast<size_t>(has_gate ? 2 * inter : inter);
    // Prefill (T > 8) stores intermediate gu_out and dn_out in BF16 regardless of external FP32/BF16 I/O.
    const size_t elem_b = (bf16_io || T > 8) ? sizeof(uint16_t) : sizeof(float);
    const size_t x_ngrp = static_cast<size_t>(std::max(1, scale_groups(hidden, act_scale_mode)));
    const size_t h_ngrp = static_cast<size_t>(std::max(1, scale_groups(inter, act_scale_mode)));

    size_t total = 0;
    total += align256(static_cast<size_t>(T) * static_cast<size_t>(hidden));             // x_q
    total += align256(static_cast<size_t>(T) * x_ngrp * sizeof(float));                  // x_s
    const size_t csr_and_run_map =
        align256(n_slots * sizeof(int32_t)) +                                // sorted_slots
        align256(static_cast<size_t>(n_expert + 1) * sizeof(int32_t)) +      // expert_off
        align256(static_cast<size_t>(n_expert) * sizeof(int32_t)) +          // cursor
        align256(n_slots * sizeof(int32_t)) +                                // slot_map
        align256(n_slots * sizeof(int32_t)) +                                // row_expert
        moe_gemm_scratch_bytes(static_cast<int>(n_slots), n_expert);         // run_map
    // Direct multi-slot weight dedup (T <= 16) aliases the CSR/run-map region for up to 12 per-bucket MoeDedupEntry tables.
    const size_t dedup_pack_bytes =
        (T <= 16) ? (align256(12u * sizeof(uint32_t)) + align256(12u * n_slots * 16u)) : 0u;
    total += std::max(csr_and_run_map, dedup_pack_bytes);
    const size_t gu_out_b = align256(n_slots * gu_rows * elem_b);
    const size_t dn_out_b = align256(n_slots * static_cast<size_t>(hidden) * elem_b);
    const size_t xq_raw_b = static_cast<size_t>(T) * static_cast<size_t>(hidden);
    const size_t pre_gather_b =
        (T > 8 && xq_raw_b > (size_t{24} << 20))
            ? (align256(n_slots * static_cast<size_t>(hidden)) + align256(n_slots * x_ngrp * sizeof(float)))
            : 0u;
    total += std::max(dn_out_b, gu_out_b + pre_gather_b);                                // union(dn_out, gu_out + pre_gather)
    total += align256(n_slots * static_cast<size_t>(inter));                             // h_q
    total += align256(n_slots * h_ngrp * sizeof(float));                                 // h_s
    return total;
}

namespace cpu {

float eval_moe_act(float g, float u, const MoeActParams& act) noexcept {
    switch (act.kind) {
        case MoeActKind::SwiGLU: {
            const float sig = 1.0f / (1.0f + std::exp(-g));
            return (g * sig) * u;
        }
        case MoeActKind::SiTU: {
            const float sig = 1.0f / (1.0f + std::exp(-g));
            const float ga = act.beta * std::tanh(std::clamp(g / act.beta, -15.0f, 15.0f)) * sig;
            const float ua = act.linear_beta * std::tanh(std::clamp(u / act.linear_beta, -15.0f, 15.0f));
            return ga * ua;
        }
        case MoeActKind::ReLU2: {
            if (!act.has_gate) {
                const float v = u > 0.0f ? u : 0.0f;
                return v * v;
            }
            const float v = g > 0.0f ? g : 0.0f;
            return (v * v) * u;
        }
        case MoeActKind::SigmoidMul: {
            const float sig = 1.0f / (1.0f + std::exp(-g));
            return sig * u;
        }
    }
    return 0.0f;
}

void moe_expert_gu_dn(const WeightDev& gu, const WeightDev& dn, const int8_t* xq, const float* xs, int n_rows,
                      const MoeActParams& act, float* out, int64_t ld_out) {
    if (n_rows <= 0 || !xq || !xs || !out) return;
    const int inter = dn.cols;
    const int gu_rows = gu.rows;
    const ActScaleMode dn_sm = act_scale_mode_for(dn.form);
    const int dn_ngrp = scale_groups(inter, dn_sm);
    const int strip = (dn_sm == ActScaleMode::Group256) ? 256 : kBlockK;

    thread_local std::vector<int8_t> tl_hq;
    thread_local std::vector<float> tl_hs;
    tl_hq.resize(static_cast<size_t>(n_rows) * static_cast<size_t>(inter));
    tl_hs.resize(static_cast<size_t>(n_rows) * static_cast<size_t>(dn_ngrp));

    // Strip-fused GU + activation + FWHT128 + INT8 quantization keeps gate/up intermediates hot in L1/L2.
    if (dn_sm != ActScaleMode::PerRow && (inter % strip) == 0 && gu_rows == (act.has_gate ? 2 * inter : inter)) {
        thread_local std::vector<float> tl_gate;
        thread_local std::vector<float> tl_up;
        const size_t strip_elems = static_cast<size_t>(n_rows) * static_cast<size_t>(strip);
        if (act.has_gate) tl_gate.resize(static_cast<size_t>(inter) + strip_elems);
        tl_up.resize(static_cast<size_t>(gu_rows) + strip_elems);
        for (int s0 = 0; s0 < inter; s0 += strip) {
            const int up_r0 = act.has_gate ? (inter + s0) : s0;
            if (act.has_gate) {
                cpu::gemm_rows(gu, xq, xs, n_rows, s0, s0 + strip, tl_gate.data(), strip, false);
                cpu::gemm_rows(gu, xq, xs, n_rows, up_r0, up_r0 + strip, tl_up.data(), strip, false);
            } else {
                cpu::gemm_rows(gu, xq, xs, n_rows, up_r0, up_r0 + strip, tl_up.data(), strip, false);
            }
            moe_act_had_quant_strip_f32(act.has_gate ? (tl_gate.data() + s0) : nullptr, strip, tl_up.data() + up_r0,
                                        strip, n_rows, strip, act, dn.form.rotated, dn_sm, tl_hq.data() + s0, inter,
                                        tl_hs.data() + (s0 / strip), dn_ngrp);
        }
    } else {
        thread_local std::vector<float> tl_gu;
        tl_gu.resize(static_cast<size_t>(n_rows) * static_cast<size_t>(gu_rows));
        cpu::gemm(gu, xq, xs, n_rows, tl_gu.data(), gu_rows, false);
        moe_gated_had_quant_i8(tl_gu.data(), gu_rows, n_rows, inter, act, dn.form.rotated, dn_sm, tl_hq.data(),
                               tl_hs.data());
    }
    cpu::gemm(dn, tl_hq.data(), tl_hs.data(), n_rows, out, ld_out, false);
}

void moe_expert_gu_dn_bf16(const WeightDev& gu, const WeightDev& dn, const int8_t* xq, const float* xs, int n_rows,
                           const MoeActParams& act, uint16_t* out, int64_t ld_out) {
    if (n_rows <= 0 || !xq || !xs || !out) return;
    const int inter = dn.cols;
    const int gu_rows = gu.rows;
    const ActScaleMode dn_sm = act_scale_mode_for(dn.form);
    const int dn_ngrp = scale_groups(inter, dn_sm);

    std::vector<uint16_t> gu_out(static_cast<size_t>(n_rows) * static_cast<size_t>(gu_rows));
    std::vector<int8_t> hq(static_cast<size_t>(n_rows) * static_cast<size_t>(inter));
    std::vector<float> hs(static_cast<size_t>(n_rows) * static_cast<size_t>(dn_ngrp));

    cpu::gemm_bf16(gu, xq, xs, n_rows, gu_out.data(), gu_rows);
    moe_gated_had_quant_i8_bf16(gu_out.data(), gu_rows, n_rows, inter, act, dn.form.rotated, dn_sm, hq.data(), hs.data());
    cpu::gemm_bf16(dn, hq.data(), hs.data(), n_rows, out, ld_out);
}

void moe_expert_gu_dn_canonical(const Form& gu_form, const CanonicalPlanes& gu_planes, const Form& dn_form,
                                const CanonicalPlanes& dn_planes, int hidden, int inter, const int8_t* xq,
                                const float* xs, int n_rows, const MoeActParams& act, float* out, int64_t ld_out) {
    if (n_rows <= 0 || !xq || !xs || !out || hidden <= 0 || inter <= 0) return;
    const int gu_rows = act.has_gate ? 2 * inter : inter;
    const ActScaleMode dn_sm = act_scale_mode_for(dn_form);
    const int dn_ngrp = scale_groups(inter, dn_sm);

    std::vector<float> gu_out(static_cast<size_t>(n_rows) * static_cast<size_t>(gu_rows));
    std::vector<int8_t> hq(static_cast<size_t>(n_rows) * static_cast<size_t>(inter));
    std::vector<float> hs(static_cast<size_t>(n_rows) * static_cast<size_t>(dn_ngrp));

    cpu::gemm_canonical(gu_form, gu_rows, hidden, gu_planes, xq, xs, n_rows, gu_out.data(), gu_rows);
    moe_gated_had_quant_i8(gu_out.data(), gu_rows, n_rows, inter, act, dn_form.rotated, dn_sm, hq.data(), hs.data());
    cpu::gemm_canonical(dn_form, hidden, inter, dn_planes, hq.data(), hs.data(), n_rows, out, ld_out);
}

void moe_gemm_direct(const MoeExpertWeights& w, const int8_t* xq, const float* xs, const MoeDirectRoute& route,
                     float* y, int64_t ldy) {
    moe_gemm_direct_impl<false>(w, xq, xs, route, y, ldy);
}

void moe_gemm_direct_bf16(const MoeExpertWeights& w, const int8_t* xq, const float* xs, const MoeDirectRoute& route,
                          uint16_t* y, int64_t ldy) {
    moe_gemm_direct_impl<true>(w, xq, xs, route, y, ldy);
}

void moe_gemm_sorted(const MoeExpertWeights& w, const int8_t* xq, const float* xs, const MoeSortedRoute& route,
                     float* y, int64_t ldy) {
    moe_gemm_sorted_impl<false>(w, xq, xs, route, y, ldy);
}

void moe_gemm_sorted_bf16(const MoeExpertWeights& w, const int8_t* xq, const float* xs, const MoeSortedRoute& route,
                          uint16_t* y, int64_t ldy) {
    moe_gemm_sorted_impl<true>(w, xq, xs, route, y, ldy);
}

void moe_gated_had_quant_i8(const float* gate_up, int64_t ld_gu, int n_rows, int inter, const MoeActParams& act,
                            bool rotated, ActScaleMode scale_mode, int8_t* q, float* s, const int32_t* row_expert,
                            int n_expert, const int32_t* res_slot, const uint64_t* fallback_blobs) {
    moe_gated_had_quant_impl<false>(gate_up, ld_gu, n_rows, inter, act, rotated, scale_mode, q, s, row_expert, n_expert,
                                    res_slot, fallback_blobs);
}

void moe_gated_had_quant_i8_bf16(const uint16_t* gate_up, int64_t ld_gu, int n_rows, int inter,
                                 const MoeActParams& act, bool rotated, ActScaleMode scale_mode, int8_t* q, float* s,
                                 const int32_t* row_expert, int n_expert, const int32_t* res_slot,
                                 const uint64_t* fallback_blobs) {
    moe_gated_had_quant_impl<true>(gate_up, ld_gu, n_rows, inter, act, rotated, scale_mode, q, s, row_expert, n_expert,
                                   res_slot, fallback_blobs);
}

void moe_combine(const float* down_out, int64_t ld_down, const int32_t* expert_ids, const float* router_w, int T,
                 int top_k, int hidden, float* out, int64_t ld_out, const int32_t* slot_map, const float* shared,
                 const float* shared_gate, bool add_out, int n_expert, const int32_t* res_slot,
                 const uint64_t* fallback_blobs) {
    moe_combine_impl<false>(down_out, ld_down, expert_ids, router_w, T, top_k, hidden, out, ld_out, slot_map, shared,
                            shared_gate, add_out, n_expert, res_slot, fallback_blobs);
}

void moe_combine_bf16(const uint16_t* down_out, int64_t ld_down, const int32_t* expert_ids, const float* router_w,
                      int T, int top_k, int hidden, uint16_t* out, int64_t ld_out, const int32_t* slot_map,
                      const uint16_t* shared, const float* shared_gate, bool add_out, int n_expert,
                      const int32_t* res_slot, const uint64_t* fallback_blobs) {
    moe_combine_impl<true>(down_out, ld_down, expert_ids, router_w, T, top_k, hidden, out, ld_out, slot_map, shared,
                           shared_gate, add_out, n_expert, res_slot, fallback_blobs);
}

void moe_ffn_from_i8(const MoeExpertWeights& gu, const MoeExpertWeights& dn, const int8_t* xq, const float* xs,
                     const int32_t* expert_ids, const float* router_w, int T, int top_k, const MoeActParams& act,
                     float* out, int64_t ld_out, const float* shared, const float* shared_gate, bool add_out) {
    moe_ffn_from_i8_impl<false>(gu, dn, xq, xs, expert_ids, router_w, T, top_k, act, out, ld_out, shared, shared_gate,
                                add_out);
}

void moe_ffn_from_i8_bf16(const MoeExpertWeights& gu, const MoeExpertWeights& dn, const int8_t* xq, const float* xs,
                          const int32_t* expert_ids, const float* router_w, int T, int top_k, const MoeActParams& act,
                          uint16_t* out, int64_t ld_out, const uint16_t* shared, const float* shared_gate,
                          bool add_out) {
    moe_ffn_from_i8_impl<true>(gu, dn, xq, xs, expert_ids, router_w, T, top_k, act, out, ld_out, shared, shared_gate,
                               add_out);
}

void moe_ffn(const MoeExpertWeights& gu, const MoeExpertWeights& dn, const float* x, int64_t ldx,
             const int32_t* expert_ids, const float* router_w, int T, int top_k, const MoeActParams& act, float* out,
             int64_t ld_out, const float* shared, const float* shared_gate, bool add_out) {
    if (T <= 0 || top_k <= 0 || !x || !expert_ids || !router_w || !out) return;
    const int hidden = gu.mat.cols;
    const ActScaleMode sm = act_scale_mode_for(gu.mat.form);
    const int ngrp = scale_groups(hidden, sm);
    std::vector<int8_t> xq(static_cast<size_t>(T) * static_cast<size_t>(hidden));
    std::vector<float> xs(static_cast<size_t>(T) * static_cast<size_t>(ngrp));
    if (gu.mat.form.rotated) {
        cpu::had_quant_act_i8(x, ldx, T, hidden, xq.data(), xs.data(), sm);
    } else {
        const int grp = (sm == ActScaleMode::Group256) ? 256 : kBlockK;
        for (int t = 0; t < T; ++t) {
            const float* xr = x + static_cast<size_t>(t) * static_cast<size_t>(ldx);
            int8_t* qr = xq.data() + static_cast<size_t>(t) * static_cast<size_t>(hidden);
            float* sr = xs.data() + static_cast<size_t>(t) * static_cast<size_t>(ngrp);
            for (int g = 0; g < ngrp; ++g) {
                float amax = 0.0f;
                for (int i = 0; i < grp; ++i) amax = std::max(amax, std::fabs(xr[g * grp + i]));
                const float sc = amax > 0.0f ? amax * (1.0f / 127.0f) : 1.0f;
                const float inv = amax > 0.0f ? 1.0f / sc : 0.0f;
                sr[g] = sc;
                for (int i = 0; i < grp; ++i) qr[g * grp + i] = quant_i8_rne(xr[g * grp + i] * inv);
            }
        }
    }
    moe_ffn_from_i8(gu, dn, xq.data(), xs.data(), expert_ids, router_w, T, top_k, act, out, ld_out, shared, shared_gate,
                    add_out);
}

void moe_ffn_bf16(const MoeExpertWeights& gu, const MoeExpertWeights& dn, const uint16_t* x, int64_t ldx,
                  const int32_t* expert_ids, const float* router_w, int T, int top_k, const MoeActParams& act,
                  uint16_t* out, int64_t ld_out, const uint16_t* shared, const float* shared_gate, bool add_out) {
    if (T <= 0 || top_k <= 0 || !x || !expert_ids || !router_w || !out) return;
    const int hidden = gu.mat.cols;
    const ActScaleMode sm = act_scale_mode_for(gu.mat.form);
    const int ngrp = scale_groups(hidden, sm);
    std::vector<int8_t> xq(static_cast<size_t>(T) * static_cast<size_t>(hidden));
    std::vector<float> xs(static_cast<size_t>(T) * static_cast<size_t>(ngrp));
    if (gu.mat.form.rotated) {
        cpu::had_quant_act_i8_bf16(x, ldx, T, hidden, xq.data(), xs.data(), sm);
    } else {
        const int grp = (sm == ActScaleMode::Group256) ? 256 : kBlockK;
        for (int t = 0; t < T; ++t) {
            const uint16_t* xr = x + static_cast<size_t>(t) * static_cast<size_t>(ldx);
            int8_t* qr = xq.data() + static_cast<size_t>(t) * static_cast<size_t>(hidden);
            float* sr = xs.data() + static_cast<size_t>(t) * static_cast<size_t>(ngrp);
            for (int g = 0; g < ngrp; ++g) {
                float amax = 0.0f;
                for (int i = 0; i < grp; ++i) amax = std::max(amax, std::fabs(f32_from_bf16(xr[g * grp + i])));
                const float sc = amax > 0.0f ? amax * (1.0f / 127.0f) : 1.0f;
                const float inv = amax > 0.0f ? 1.0f / sc : 0.0f;
                sr[g] = sc;
                for (int i = 0; i < grp; ++i) qr[g * grp + i] = quant_i8_rne(f32_from_bf16(xr[g * grp + i]) * inv);
            }
        }
    }
    moe_ffn_from_i8_bf16(gu, dn, xq.data(), xs.data(), expert_ids, router_w, T, top_k, act, out, ld_out, shared,
                         shared_gate, add_out);
}

void moe_ffn_from_i8_multi(const MoeExpertWeights* gu_buckets, int n_gu, const MoeExpertWeights* dn_buckets, int n_dn,
                           const int8_t* xq, const float* xs, const int32_t* expert_ids, const float* router_w, int T,
                           int top_k, const MoeActParams& act, float* out, int64_t ld_out, const float* shared,
                           const float* shared_gate, bool add_out, const int32_t* live_res_slot,
                           const uint64_t* live_fallback) {
    if (!gu_buckets || !dn_buckets || n_gu <= 0 || n_dn <= 0 || T <= 0 || top_k <= 0 || !xq || !xs || !expert_ids ||
        !router_w || !out) {
        return;
    }
    const MoeExpertWeights& gu0 = gu_buckets[0];
    const MoeExpertWeights& dn0 = dn_buckets[0];
    const int n_expert = gu0.n_expert;
    const int n_slots = T * top_k;
    const int gu_rows = gu0.mat.rows;
    const int inter = dn0.mat.cols;
    const int hidden = dn0.mat.rows;
    const ActScaleMode gu_sm = act_scale_mode_for(gu0.mat.form);
    const int gu_ngrp = scale_groups(hidden, gu_sm);
    const int32_t* live_rs = live_res_slot ? live_res_slot : (n_gu == 1 ? gu0.res_slot : nullptr);
    const uint64_t* live_fb = live_res_slot ? live_fallback : (n_gu == 1 ? gu0.fallback_blobs : nullptr);

    // Reuse thread_local routing & weight-resolution tables to avoid per-layer heap churn and resolve ONLY the
    // distinct experts actually hit by `expert_ids[0..n_slots)` instead of scanning all `n_expert` entries.
    thread_local std::vector<int> tl_exp_cnt;
    thread_local std::vector<int> tl_exp_off;
    thread_local std::vector<int> tl_active_experts;
    thread_local std::vector<WeightDev> tl_gu_w;
    thread_local std::vector<WeightDev> tl_dn_w;
    thread_local std::vector<int> tl_cursor;
    thread_local std::vector<int> tl_grouped_slots;
    thread_local std::vector<int> tl_slot_to_live;

    tl_exp_cnt.assign(static_cast<size_t>(n_expert), 0);
    tl_active_experts.clear();
    for (int s = 0; s < n_slots; ++s) {
        const int e = expert_ids[s];
        if (e < 0 || e >= n_expert || !expert_is_live_host(e, n_expert, live_rs, live_fb)) continue;
        if (tl_exp_cnt[static_cast<size_t>(e)]++ == 0) {
            tl_active_experts.push_back(e);
        }
    }

    tl_gu_w.resize(tl_active_experts.size());
    tl_dn_w.resize(tl_active_experts.size());
    int n_active = 0;
    for (size_t i = 0; i < tl_active_experts.size(); ++i) {
        const int e = tl_active_experts[i];
        WeightDev gw{}, dw{};
        bool ok_gu = false;
        for (int b = 0; b < n_gu; ++b) {
            if (resolve_expert_host(gu_buckets[b], e, gw)) {
                ok_gu = true;
                break;
            }
        }
        bool ok_dn = false;
        if (ok_gu) {
            for (int b = 0; b < n_dn; ++b) {
                if (resolve_expert_host(dn_buckets[b], e, dw)) {
                    ok_dn = true;
                    break;
                }
            }
        }
        if (ok_gu && ok_dn) {
            tl_active_experts[static_cast<size_t>(n_active)] = e;
            tl_gu_w[static_cast<size_t>(n_active)] = gw;
            tl_dn_w[static_cast<size_t>(n_active)] = dw;
            ++n_active;
        } else {
            tl_exp_cnt[static_cast<size_t>(e)] = 0;
        }
    }
    tl_active_experts.resize(static_cast<size_t>(n_active));

    tl_exp_off.resize(static_cast<size_t>(n_active) + 1u);
    int total_live = 0;
    for (int ai = 0; ai < n_active; ++ai) {
        tl_exp_off[static_cast<size_t>(ai)] = total_live;
        total_live += tl_exp_cnt[static_cast<size_t>(tl_active_experts[static_cast<size_t>(ai)])];
    }
    tl_exp_off[static_cast<size_t>(n_active)] = total_live;

    if (total_live == 0) {
        if (!add_out || shared != nullptr) {
            auto run_zero = [&](int t) {
                float* op = out + static_cast<size_t>(t) * static_cast<size_t>(ld_out);
                if (!add_out) std::memset(op, 0, static_cast<size_t>(hidden) * sizeof(float));
                if (shared != nullptr) {
                    const float sh_scale = shared_gate ? (1.0f / (1.0f + std::exp(-shared_gate[t]))) : 1.0f;
                    const float* sp = shared + static_cast<size_t>(t) * static_cast<size_t>(hidden);
                    for (int h = 0; h < hidden; ++h) op[h] = std::fma(sp[h], sh_scale, op[h]);
                }
            };
            if (T <= 8) {
                for (int t = 0; t < T; ++t) run_zero(t);
            } else {
                IqrCpuPool::get().parallel_for(T, run_zero);
            }
        }
        return;
    }

    // Map each active expert id -> dense index [0..n_active) inside `tl_exp_cnt` (reused as exp_to_ai) and scatter slots.
    thread_local std::vector<int> tl_exp_to_ai;
    tl_exp_to_ai.assign(static_cast<size_t>(n_expert), -1);
    for (int ai = 0; ai < n_active; ++ai) {
        tl_exp_to_ai[static_cast<size_t>(tl_active_experts[static_cast<size_t>(ai)])] = ai;
    }
    tl_cursor.assign(tl_exp_off.begin(), tl_exp_off.begin() + n_active);
    tl_grouped_slots.resize(static_cast<size_t>(total_live));
    tl_slot_to_live.assign(static_cast<size_t>(n_slots), -1);
    for (int s = 0; s < n_slots; ++s) {
        const int e = expert_ids[s];
        if (e >= 0 && e < n_expert) {
            const int ai = tl_exp_to_ai[static_cast<size_t>(e)];
            if (ai >= 0) {
                const int dst = tl_cursor[static_cast<size_t>(ai)]++;
                tl_grouped_slots[static_cast<size_t>(dst)] = s;
                tl_slot_to_live[static_cast<size_t>(s)] = dst;
            }
        }
    }

    // Compact output buffer sized only to live CPU slots (reusing thread_local buffers to avoid decode heap churn).
    thread_local std::vector<float> tl_dn_live;
    tl_dn_live.resize(static_cast<size_t>(total_live) * static_cast<size_t>(hidden));
    float* const dn_live = tl_dn_live.data();
    const WeightDev* const gu_w = tl_gu_w.data();
    const WeightDev* const dn_w = tl_dn_w.data();
    const int* const exp_off = tl_exp_off.data();
    const int* const grouped_slots = tl_grouped_slots.data();
    const int* const slot_to_live = tl_slot_to_live.data();

    // Unified strip-fused GU+Act+FWHT128+Quant + row-striped DN across all CPU pool threads:
    //  - Zero full FP32 `gu_all` materialization: each strip keeps gate/up intermediates hot in L1/L2.
    //  - Eliminates the GU->Act barrier and balances P-cores/E-cores across both decode (T=1) and prefill (T=32..512).
    const int n_threads = IqrCpuPool::get().thread_count();
    bool any_dn_g256 = false;
    bool can_strip_fuse = (gu_rows == (act.has_gate ? 2 * inter : inter));
    for (int ai = 0; ai < n_active; ++ai) {
        const ActScaleMode dsm = act_scale_mode_for(dn_w[ai].form);
        if (dsm == ActScaleMode::Group256) any_dn_g256 = true;
        if (dsm == ActScaleMode::PerRow || dn_w[ai].form.is_mix_v2()) can_strip_fuse = false;
    }
    const int strip_unit = any_dn_g256 ? 256 : kBlockK;
    if ((inter % strip_unit) != 0) can_strip_fuse = false;

    thread_local std::vector<int8_t> tl_xq_all;
    thread_local std::vector<float> tl_xs_all;
    thread_local std::vector<int8_t> tl_hq_all;
    thread_local std::vector<float> tl_hs_all;
    const int dn_ngrp_stride = std::max(1, inter / kBlockK);
    tl_xq_all.resize(static_cast<size_t>(total_live) * static_cast<size_t>(hidden));
    tl_xs_all.resize(static_cast<size_t>(total_live) * static_cast<size_t>(gu_ngrp));
    tl_hq_all.resize(static_cast<size_t>(total_live) * static_cast<size_t>(inter));
    tl_hs_all.resize(static_cast<size_t>(total_live) * static_cast<size_t>(dn_ngrp_stride));
    int8_t* const xq_all = tl_xq_all.data();
    float* const xs_all = tl_xs_all.data();
    int8_t* const hq_all = tl_hq_all.data();
    float* const hs_all = tl_hs_all.data();

    auto gather_x = [&](int i0, int i1) {
        for (int i = i0; i < i1; ++i) {
            const int tok = grouped_slots[i] / top_k;
            std::memcpy(xq_all + static_cast<size_t>(i) * static_cast<size_t>(hidden),
                        xq + static_cast<size_t>(tok) * static_cast<size_t>(hidden), static_cast<size_t>(hidden));
            std::memcpy(xs_all + static_cast<size_t>(i) * static_cast<size_t>(gu_ngrp),
                        xs + static_cast<size_t>(tok) * static_cast<size_t>(gu_ngrp),
                        static_cast<size_t>(gu_ngrp) * sizeof(float));
        }
    };
    if (total_live <= 64) {
        gather_x(0, total_live);
    } else {
        const int gblk = std::max(16, (total_live + n_threads * 2 - 1) / (n_threads * 2));
        const int ngb = (total_live + gblk - 1) / gblk;
        IqrCpuPool::get().parallel_for(ngb, [&](int bi) {
            const int i0 = bi * gblk;
            gather_x(i0, std::min(total_live, i0 + gblk));
        });
    }

    const int target_stripes = std::max(1, (n_threads * 4 + n_active - 1) / std::max(1, n_active));
    auto pick_stripe = [&](int total_rows) -> int {
        int s = ((total_rows / target_stripes + 15) / 16) * 16;
        return std::clamp(s, 64, 512);
    };

    if (can_strip_fuse) {
        // Choose fused GU+Act strip width (multiple of strip_unit = 128 or 256) so total tasks balance hybrid cores
        // while keeping each thread's temporary gate/up buffers small enough to stay hot in L1/L2.
        const int raw_strip = ((inter / target_stripes + strip_unit - 1) / strip_unit) * strip_unit;
        const int gu_strip = std::clamp(raw_strip, strip_unit, std::max(strip_unit, std::min(inter, 512)));
        const int gu_strips = (inter + gu_strip - 1) / gu_strip;
        IqrCpuPool::get().parallel_for(n_active * gu_strips, [&](int task) {
            const int ai = task / gu_strips;
            const int si = task - ai * gu_strips;
            const int off0 = exp_off[ai];
            const int cnt = exp_off[ai + 1] - off0;
            const int s0 = si * gu_strip;
            const int s1 = std::min(inter, s0 + gu_strip);
            const int slen = s1 - s0;
            const WeightDev& gw = gu_w[ai];
            const WeightDev& dw = dn_w[ai];
            const ActScaleMode dn_sm = act_scale_mode_for(dw.form);
            const int dn_grp = (dn_sm == ActScaleMode::Group256) ? 256 : kBlockK;
            const int dn_ngrp = scale_groups(inter, dn_sm);
            const int8_t* xq_ai = xq_all + static_cast<size_t>(off0) * static_cast<size_t>(hidden);
            const float* xs_ai = xs_all + static_cast<size_t>(off0) * static_cast<size_t>(gu_ngrp);
            int8_t* hq_ai = hq_all + static_cast<size_t>(off0) * static_cast<size_t>(inter);
            float* hs_ai = hs_all + static_cast<size_t>(off0) * static_cast<size_t>(dn_ngrp_stride);

            // Process in sub-strips of `dn_grp` (128 or 256) so gate+up intermediates remain L1-resident.
            // `gemm_rows` indexes `y + m * ldy + r` for `r in [r0, r0 + dn_grp)`, so sizing the thread-local buffer to
            // `gu_rows + cnt * dn_grp` keeps the active `cnt * dn_grp` slice strictly in-bounds and contiguous in L1.
            thread_local std::vector<float> tl_g;
            thread_local std::vector<float> tl_u;
            const size_t sub_elems = static_cast<size_t>(cnt) * static_cast<size_t>(dn_grp);
            if (act.has_gate) tl_g.resize(static_cast<size_t>(inter) + sub_elems);
            tl_u.resize(static_cast<size_t>(gu_rows) + sub_elems);
            for (int off = s0; off < s0 + slen; off += dn_grp) {
                const int up_r0 = act.has_gate ? (inter + off) : off;
                if (act.has_gate) {
                    cpu::gemm_rows(gw, xq_ai, xs_ai, cnt, off, off + dn_grp, tl_g.data(), dn_grp, false);
                    cpu::gemm_rows(gw, xq_ai, xs_ai, cnt, up_r0, up_r0 + dn_grp, tl_u.data(), dn_grp, false);
                } else {
                    cpu::gemm_rows(gw, xq_ai, xs_ai, cnt, up_r0, up_r0 + dn_grp, tl_u.data(), dn_grp, false);
                }
                moe_act_had_quant_strip_f32(act.has_gate ? (tl_g.data() + off) : nullptr, dn_grp, tl_u.data() + up_r0,
                                            dn_grp, cnt, dn_grp, act, dw.form.rotated, dn_sm, hq_ai + off, inter,
                                            hs_ai + (off / dn_grp), dn_ngrp);
            }
        });
    } else {
        thread_local std::vector<float> tl_gu_all;
        tl_gu_all.resize(static_cast<size_t>(total_live) * static_cast<size_t>(gu_rows));
        float* const gu_all = tl_gu_all.data();
        const int gu_stripe = pick_stripe(gu_rows);
        const int gu_stripes = (gu_rows + gu_stripe - 1) / gu_stripe;
        IqrCpuPool::get().parallel_for(n_active * gu_stripes, [&](int task) {
            const int ai = task / gu_stripes;
            const int si = task - ai * gu_stripes;
            const int off0 = exp_off[ai];
            const int cnt = exp_off[ai + 1] - off0;
            const int r0 = si * gu_stripe;
            const int r1 = std::min(gu_rows, r0 + gu_stripe);
            cpu::gemm_rows(gu_w[ai], xq_all + static_cast<size_t>(off0) * static_cast<size_t>(hidden),
                           xs_all + static_cast<size_t>(off0) * static_cast<size_t>(gu_ngrp), cnt, r0, r1,
                           gu_all + static_cast<size_t>(off0) * static_cast<size_t>(gu_rows), gu_rows, false);
        });
        auto run_act = [&](int ai) {
            const int off0 = exp_off[ai];
            const int cnt = exp_off[ai + 1] - off0;
            const WeightDev& dw = dn_w[ai];
            if (dw.form.is_mix_v2()) {
                thread_local std::vector<float> tl_act;
                tl_act.resize(static_cast<size_t>(cnt) * static_cast<size_t>(inter));
                for (int r = 0; r < cnt; ++r) {
                    const float* gp = gu_all + static_cast<size_t>(off0 + r) * static_cast<size_t>(gu_rows);
                    float* dst = tl_act.data() + static_cast<size_t>(r) * static_cast<size_t>(inter);
                    for (int i = 0; i < inter; ++i) {
                        const float gv = act.has_gate ? gp[i] : 0.0f;
                        const float uv = act.has_gate ? gp[inter + i] : gp[i];
                        dst[i] = cpu::eval_moe_act(gv, uv, act);
                    }
                }
                cpu::had_quant_act_v2_i8(tl_act.data(), inter, cnt, inter, dw.form.fwht_block, dw.xform_smooth_inv,
                                         dw.xform_sign, hq_all + static_cast<size_t>(off0) * static_cast<size_t>(inter),
                                         hs_all + static_cast<size_t>(off0) * static_cast<size_t>(dn_ngrp_stride));
                return;
            }
            const ActScaleMode dn_sm = act_scale_mode_for(dw.form);
            moe_gated_had_quant_impl<false>(
                gu_all + static_cast<size_t>(off0) * static_cast<size_t>(gu_rows), gu_rows, cnt, inter, act,
                dw.form.rotated, dn_sm, hq_all + static_cast<size_t>(off0) * static_cast<size_t>(inter),
                hs_all + static_cast<size_t>(off0) * static_cast<size_t>(dn_ngrp_stride), nullptr, 0, nullptr,
                nullptr);
        };
        if (n_active <= 2) {
            for (int ai = 0; ai < n_active; ++ai) run_act(ai);
        } else {
            IqrCpuPool::get().parallel_for(n_active, run_act);
        }
    }

    const int dn_stripe = pick_stripe(hidden);
    const int dn_stripes = (hidden + dn_stripe - 1) / dn_stripe;
    IqrCpuPool::get().parallel_for(n_active * dn_stripes, [&](int task) {
        const int ai = task / dn_stripes;
        const int si = task - ai * dn_stripes;
        const int off0 = exp_off[ai];
        const int cnt = exp_off[ai + 1] - off0;
        const WeightDev& dw = dn_w[ai];
        const int r0 = si * dn_stripe;
        const int r1 = std::min(hidden, r0 + dn_stripe);
        cpu::gemm_rows(dw, hq_all + static_cast<size_t>(off0) * static_cast<size_t>(inter),
                       hs_all + static_cast<size_t>(off0) * static_cast<size_t>(dn_ngrp_stride), cnt, r0, r1,
                       dn_live + static_cast<size_t>(off0) * static_cast<size_t>(hidden), hidden, false);
    });

    // Parallel race-free token combine in exact slot order (k = 0..top_k-1); inline for small T <= 8 to save a barrier.
    auto combine_range = [&](int t0, int t1) {
        for (int t = t0; t < t1; ++t) {
            float* op = out + static_cast<size_t>(t) * static_cast<size_t>(ld_out);
            if (!add_out) std::memset(op, 0, static_cast<size_t>(hidden) * sizeof(float));
            for (int k = 0; k < top_k; ++k) {
                const int s = t * top_k + k;
                const int live_idx = slot_to_live[s];
                if (live_idx < 0) continue;
                const float rw = router_w[s];
                const float* dp = dn_live + static_cast<size_t>(live_idx) * static_cast<size_t>(hidden);
                fma_accum_f32(op, dp, rw, hidden);
            }
            if (shared != nullptr) {
                const float sh_scale = shared_gate ? (1.0f / (1.0f + std::exp(-shared_gate[t]))) : 1.0f;
                const float* sp = shared + static_cast<size_t>(t) * static_cast<size_t>(hidden);
                fma_accum_f32(op, sp, sh_scale, hidden);
            }
        }
    };
    if (T <= 8) {
        combine_range(0, T);
    } else {
        const int block_t = std::max(1, (T + 63) / 64);
        const int n_blocks = (T + block_t - 1) / block_t;
        IqrCpuPool::get().parallel_for(n_blocks, [&](int bi) {
            const int t0 = bi * block_t;
            combine_range(t0, std::min(T, t0 + block_t));
        });
    }
}

void moe_ffn_multi(const MoeExpertWeights* gu_buckets, int n_gu, const MoeExpertWeights* dn_buckets, int n_dn,
                   const float* x, int64_t ldx, const int32_t* expert_ids, const float* router_w, int T, int top_k,
                   const MoeActParams& act, float* out, int64_t ld_out, const float* shared, const float* shared_gate,
                   bool add_out, const int32_t* live_res_slot, const uint64_t* live_fallback) {
    if (!gu_buckets || n_gu <= 0 || T <= 0 || top_k <= 0 || !x || !expert_ids || !router_w || !out) return;
    const MoeExpertWeights& gu = gu_buckets[0];
    const int hidden = gu.mat.cols;
    const ActScaleMode sm = act_scale_mode_for(gu.mat.form);
    const int ngrp = scale_groups(hidden, sm);
    thread_local std::vector<int8_t> tl_xq;
    thread_local std::vector<float> tl_xs;
    tl_xq.resize(static_cast<size_t>(T) * static_cast<size_t>(hidden));
    tl_xs.resize(static_cast<size_t>(T) * static_cast<size_t>(ngrp));
    int8_t* const xq_ptr = tl_xq.data();
    float* const xs_ptr = tl_xs.data();
    auto quant_range = [&](int t0, int cnt) {
        if (gu.mat.form.is_mix_v2()) {
            cpu::had_quant_act_v2_i8(x + static_cast<size_t>(t0) * static_cast<size_t>(ldx), ldx, cnt, hidden,
                                     gu.mat.form.fwht_block, gu.xform_smooth_inv, gu.xform_sign,
                                     xq_ptr + static_cast<size_t>(t0) * static_cast<size_t>(hidden),
                                     xs_ptr + static_cast<size_t>(t0) * static_cast<size_t>(ngrp));
        } else if (gu.mat.form.rotated) {
            cpu::had_quant_act_i8(x + static_cast<size_t>(t0) * static_cast<size_t>(ldx), ldx, cnt, hidden,
                                  xq_ptr + static_cast<size_t>(t0) * static_cast<size_t>(hidden),
                                  xs_ptr + static_cast<size_t>(t0) * static_cast<size_t>(ngrp), sm);
        } else {
#if STRATA_IQR_MOE_AVX2_SIMD
            if (strata::kernels::cpu::cpu_avx2_ok()) {
                quant_unrotated_f32_avx2(x + static_cast<size_t>(t0) * static_cast<size_t>(ldx), ldx, cnt, hidden,
                                         xq_ptr + static_cast<size_t>(t0) * static_cast<size_t>(hidden),
                                         xs_ptr + static_cast<size_t>(t0) * static_cast<size_t>(ngrp),
                                         sm == ActScaleMode::Group256);
                return;
            }
#endif
            const int grp = (sm == ActScaleMode::Group256) ? 256 : kBlockK;
            for (int t = t0; t < t0 + cnt; ++t) {
                const float* xr = x + static_cast<size_t>(t) * static_cast<size_t>(ldx);
                int8_t* qr = xq_ptr + static_cast<size_t>(t) * static_cast<size_t>(hidden);
                float* sr = xs_ptr + static_cast<size_t>(t) * static_cast<size_t>(ngrp);
                for (int g = 0; g < ngrp; ++g) {
                    float amax = 0.0f;
                    for (int i = 0; i < grp; ++i) amax = std::max(amax, std::fabs(xr[g * grp + i]));
                    const float sc = amax > 0.0f ? amax * (1.0f / 127.0f) : 1.0f;
                    const float inv = amax > 0.0f ? 1.0f / sc : 0.0f;
                    sr[g] = sc;
                    for (int i = 0; i < grp; ++i) qr[g * grp + i] = quant_i8_rne(xr[g * grp + i] * inv);
                }
            }
        }
    };
    if (T <= 4) {
        quant_range(0, T);
    } else {
        const int block_t = std::max(1, (T + 31) / 32);
        const int n_blocks = (T + block_t - 1) / block_t;
        IqrCpuPool::get().parallel_for(n_blocks, [&](int bi) {
            const int t0 = bi * block_t;
            quant_range(t0, std::min(T, t0 + block_t) - t0);
        });
    }
    moe_ffn_from_i8_multi(gu_buckets, n_gu, dn_buckets, n_dn, xq_ptr, xs_ptr, expert_ids, router_w, T, top_k, act, out,
                          ld_out, shared, shared_gate, add_out, live_res_slot, live_fallback);
}

}  // namespace cpu

}  // namespace strata::kernels::iqr

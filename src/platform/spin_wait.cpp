// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/platform/spin_wait.cpp - see include/strata/platform/spin_wait.hpp.
#include "strata/platform/spin_wait.hpp"
#include "strata/platform/env.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <string>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#define STRATA_X86_SPIN 1
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#else
#define STRATA_X86_SPIN 0
#endif

namespace strata::platform {
namespace {

constexpr uint64_t kDefaultUmwaitCycles = 32000;
constexpr uint64_t kDefaultTpauseCycles = 4096;
constexpr uint64_t kMinWaitCycles = 256;
constexpr uint64_t kMaxWaitCycles = 400000;

uint64_t clamp_cycles(uint64_t c, uint64_t fallback) noexcept {
    if (c == 0) return fallback;
    return std::clamp<uint64_t>(c, kMinWaitCycles, kMaxWaitCycles);
}

#if STRATA_X86_SPIN
bool probe_waitpkg() noexcept {
#if defined(_MSC_VER)
    int x[4] = {0, 0, 0, 0};
    __cpuidex(x, 0, 0);
    if (x[0] < 7) return false;
    __cpuidex(x, 7, 0);
    return ((static_cast<unsigned>(x[2]) >> 5) & 1u) != 0u;
#else
    unsigned r[4] = {0, 0, 0, 0};
    __cpuid_count(0, 0, r[0], r[1], r[2], r[3]);
    if (r[0] < 7) return false;
    __cpuid_count(7, 0, r[0], r[1], r[2], r[3]);
    return ((r[2] >> 5) & 1u) != 0u;
#endif
}

struct SpinConfig {
    bool waitpkg = false;
    bool enabled = false;
    unsigned state = 1u;   // 1 = C0.1 (light, faster wakeup), 0 = C0.2 (deeper)
    uint64_t cycles = kDefaultUmwaitCycles;
};

const SpinConfig& spin_config() noexcept {
    static const SpinConfig cfg = [] {
        SpinConfig c;
        c.waitpkg = probe_waitpkg();
        const char* env = strata::env_get("SPIN_UMWAIT");
        bool want = true;
        uint64_t cycles = kDefaultUmwaitCycles;
        if (env != nullptr && *env != '\0') {
            std::string s(env);
            for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
            if (s == "0" || s == "off" || s == "false" || s == "no") {
                want = false;
            } else if (s == "1" || s == "on" || s == "true" || s == "yes" || s == "auto") {
                want = true;
            } else {
                char* end = nullptr;
                const long long v = std::strtoll(s.c_str(), &end, 10);
                if (end != s.c_str() && *end == '\0') {
                    want = v > 0;
                    if (v > 1) cycles = clamp_cycles(static_cast<uint64_t>(v), kDefaultUmwaitCycles);
                }
            }
        }
        const char* c02 = strata::env_get("SPIN_UMWAIT_C02");
        if (c02 != nullptr && c02[0] == '1') c.state = 0u;
        c.enabled = c.waitpkg && want;
        c.cycles = cycles;
        return c;
    }();
    return cfg;
}

#if defined(__clang__) || defined(__GNUC__)
__attribute__((target("waitpkg")))
#endif
void waitpkg_tpause(unsigned state, uint64_t cycles) noexcept {
    const unsigned long long deadline = static_cast<unsigned long long>(__rdtsc()) + static_cast<unsigned long long>(cycles);
    (void) _tpause(state, deadline);
}

#if defined(__clang__) || defined(__GNUC__)
__attribute__((target("waitpkg")))
#endif
void waitpkg_umwait_u32_lt(const volatile uint32_t* addr, uint32_t want, unsigned state, uint64_t cycles) noexcept {
    _umonitor(const_cast<void*>(static_cast<const volatile void*>(addr)));
    if (*addr >= want) return;
    const unsigned long long deadline = static_cast<unsigned long long>(__rdtsc()) + static_cast<unsigned long long>(cycles);
    (void) _umwait(state, deadline);
}

#if defined(__clang__) || defined(__GNUC__)
__attribute__((target("waitpkg")))
#endif
void waitpkg_umwait_i32_neg(const volatile int32_t* addr, unsigned state, uint64_t cycles) noexcept {
    _umonitor(const_cast<void*>(static_cast<const volatile void*>(addr)));
    if (*addr >= 0) return;
    const unsigned long long deadline = static_cast<unsigned long long>(__rdtsc()) + static_cast<unsigned long long>(cycles);
    (void) _umwait(state, deadline);
}
#endif

}  // namespace

bool cpu_waitpkg_ok() noexcept {
#if STRATA_X86_SPIN
    return spin_config().waitpkg;
#else
    return false;
#endif
}

bool spin_umwait_enabled() noexcept {
#if STRATA_X86_SPIN
    return spin_config().enabled;
#else
    return false;
#endif
}

uint64_t spin_umwait_cycles() noexcept {
#if STRATA_X86_SPIN
    return spin_config().cycles;
#else
    return kDefaultUmwaitCycles;
#endif
}

void spin_pause(uint64_t cycles, int fallback_pauses) noexcept {
#if STRATA_X86_SPIN
    const SpinConfig& cfg = spin_config();
    if (cfg.enabled) {
        const uint64_t c = clamp_cycles(cycles, std::min<uint64_t>(cfg.cycles, kDefaultTpauseCycles));
        waitpkg_tpause(cfg.state, c);
        return;
    }
    const int n = fallback_pauses > 0 ? fallback_pauses : 1;
    for (int i = 0; i < n; ++i) _mm_pause();
#else
    (void) cycles;
    (void) fallback_pauses;
#endif
}

bool spin_until_u64(const uint64_t* addr, uint64_t want, uint64_t budget_ns) noexcept {
#if STRATA_X86_SPIN && (defined(__x86_64__) || defined(_M_X64))
    // Use monotonic elapsed time, not a cycle count or a truncated GPU clock. Sample it in batches
    // so the common case does not make a clock call for every load.
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    do {
        for (int i = 0; i < 16; ++i) {
            if (__atomic_load_n(addr, __ATOMIC_ACQUIRE) == want) return true;
            _mm_pause();
        }
    } while (static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count()) < budget_ns);
#else
    (void) addr;
    (void) want;
    (void) budget_ns;
#endif
    return false;
}

void spin_wait_u32_lt(const volatile uint32_t* addr, uint32_t want, uint64_t max_cycles) noexcept {
#if STRATA_X86_SPIN
    const SpinConfig& cfg = spin_config();
    if (cfg.enabled && addr != nullptr) {
        const uint64_t c = clamp_cycles(max_cycles, cfg.cycles);
        waitpkg_umwait_u32_lt(addr, want, cfg.state, c);
        return;
    }
    (void) addr;
    (void) want;
    (void) max_cycles;
    _mm_pause();
#else
    (void) addr;
    (void) want;
    (void) max_cycles;
#endif
}

void spin_wait_i32_neg(const volatile int32_t* addr, uint64_t max_cycles) noexcept {
#if STRATA_X86_SPIN
    const SpinConfig& cfg = spin_config();
    if (cfg.enabled && addr != nullptr) {
        const uint64_t c = clamp_cycles(max_cycles, cfg.cycles);
        waitpkg_umwait_i32_neg(addr, cfg.state, c);
        return;
    }
    (void) addr;
    (void) max_cycles;
    _mm_pause();
#else
    (void) addr;
    (void) max_cycles;
#endif
}

}  // namespace strata::platform

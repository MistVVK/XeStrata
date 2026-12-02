// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/platform/spin_wait.hpp - x86-64 WAITPKG (UMONITOR/UMWAIT/TPAUSE) low-power spin wait with fallback.
//
// Host threads waiting on GPU doorbells or stream/event completion burn CPU package power when spinning tightly on
// _mm_pause, which under tight RAPL power limits (such as 65 W long-term TDP) steals clock headroom from active compute
// cores. On x86-64 CPUs that report WAITPKG (CPUID.07H.0H:ECX bit 5), UMONITOR/UMWAIT (address-monitored wait) and
// TPAUSE (timed pause) drop the waiting core into C0.1 (or C0.2) with a bounded TSC deadline so wakeups stay low-latency
// and deadlock-free; CPUs without WAITPKG or non-x86 targets fall back cleanly to _mm_pause().
#pragma once

#include <cstdint>

namespace strata::platform {

/// Runtime CPUID check for x86-64 WAITPKG (CPUID.07H.0H:ECX bit 5: UMONITOR/UMWAIT/TPAUSE).
/// Always false on non-x86 targets.
bool cpu_waitpkg_ok() noexcept;

/// Whether low-power WAITPKG spin waiting is active (cpu_waitpkg_ok() and XESTRATA_SPIN_UMWAIT != 0).
bool spin_umwait_enabled() noexcept;

/// Default TSC cycle bound for one UMWAIT wait (XESTRATA_SPIN_UMWAIT=<cycles> or 32000).
uint64_t spin_umwait_cycles() noexcept;

/// Short low-power pause for polling loops without a single watched cache line:
/// uses TPAUSE when WAITPKG is enabled, otherwise `fallback_pauses` iterations of `_mm_pause()`.
/// `cycles == 0` uses a short default (4096 TSC cycles) suited for status polling.
void spin_pause(uint64_t cycles = 0, int fallback_pauses = 1) noexcept;

/// Poll a naturally aligned coherent completion word with acquire loads and PAUSE. False on timeout.
bool spin_until_u64(const uint64_t* addr, uint64_t want, uint64_t budget_ns) noexcept;

/// Low-power address-monitored wait while `*addr < want`:
/// arms UMONITOR on `addr`, re-checks `*addr < want`, and enters bounded UMWAIT when WAITPKG is enabled;
/// falls back to `_mm_pause()` otherwise.
void spin_wait_u32_lt(const volatile uint32_t* addr, uint32_t want, uint64_t max_cycles = 0) noexcept;

/// Low-power address-monitored wait while `*addr < 0`:
/// arms UMONITOR on `addr`, re-checks `*addr < 0`, and enters bounded UMWAIT when WAITPKG is enabled;
/// falls back to `_mm_pause()` otherwise.
void spin_wait_i32_neg(const volatile int32_t* addr, uint64_t max_cycles = 0) noexcept;

/// Bitmask for periodic timeout/flush checks in spin loops:
/// UMWAIT iterations can sleep on the order of microseconds, so callers check wall-clock timeouts more often
/// than in tight `_mm_pause()` loops.
inline uint32_t spin_check_mask() noexcept {
    return spin_umwait_enabled() ? 15u : 1023u;
}

}  // namespace strata::platform

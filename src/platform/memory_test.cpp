// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/platform/memory_test.cpp - plan v0.3 P0.1: lock_resident on a 256 MiB region (CPU only, no GPU, no model).
#include "strata/platform/memory.hpp"
#include "strata/platform/working_set.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <sys/resource.h>
#endif

namespace {
int ledger_checks = 0;
void check(bool ok, const char* what) {
    ++ledger_checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); std::exit(1); }
}

void test_working_set_ledger() {
    using strata::platform::WorkingSetLedger;
    constexpr uint64_t MiB = 1ull << 20;
    constexpr uint64_t base = 64 * MiB;
    WorkingSetLedger l(base);
    check(l.base() == base && l.minimum() == base && l.held() == 0, "initial ledger state");
    check(l.hold(100 * MiB), "first hold raises minimum");
    check(l.held() == 100 * MiB && l.minimum() == base + 100 * MiB + WorkingSetLedger::kSlack,
          "first hold adds slack");
    // Park/restore inside the 512 MiB slack band costs no OS minimum change.
    check(!l.hold(200 * MiB), "hold within slack leaves minimum unchanged");
    check(!l.release(200 * MiB), "release within slack leaves minimum unchanged");
    check(l.held() == 100 * MiB && l.minimum() == base + 100 * MiB + WorkingSetLedger::kSlack,
          "slack band preserves held and minimum");
    const uint64_t prev = l.minimum();
    check(l.hold(2048 * MiB), "hold past slack raises minimum");
    check(l.minimum() == base + 2148 * MiB + WorkingSetLedger::kSlack, "raised minimum tracks held + slack");
    l.refused(prev);
    check(l.minimum() == prev, "refused restores previous minimum");
    check(l.hold(0) && l.minimum() == base + 2148 * MiB + WorkingSetLedger::kSlack,
          "subsequent hold retries after refusal");
    check(l.release(2048 * MiB), "large release lowers minimum once excess exceeds two slack");
    check(l.held() == 100 * MiB && l.minimum() == base + 100 * MiB + WorkingSetLedger::kSlack,
          "lowered minimum keeps one slack");
    check(l.release(500 * MiB), "releasing past held clamps to zero and restores base");
    check(l.held() == 0 && l.minimum() == base, "full release restores base minimum");
    check(!l.release(1), "release at zero is a no-op");
    WorkingSetLedger sat(base);
    check(sat.hold((std::numeric_limits<uint64_t>::max)()), "saturating hold does not wrap");
    check(sat.minimum() == (std::numeric_limits<uint64_t>::max)(), "saturating minimum caps at max");
}
}  // namespace

int main() {
    test_working_set_ledger();
    const uint64_t bytes = 256ull << 20;
    void* p = std::malloc(bytes);
    if (p == nullptr) return 2;
    std::memset(p, 1, bytes);
#if defined(_WIN32)
    SIZE_T min_before = 0, max_before = 0;
    DWORD flags_before = 0;
    const bool got_before = GetProcessWorkingSetSizeEx(GetCurrentProcess(), &min_before, &max_before, &flags_before) != 0;
#endif
    const strata::platform::LockResult r = strata::platform::lock_resident(p, bytes);
    std::printf("lock_resident: ok=%d locked=%llu MiB (%s)\n", (int) r.ok, (unsigned long long) (r.locked_bytes >> 20),
                r.note.c_str());
#if !defined(_WIN32)
    // a refusal under a memlock limit below the region (8 MiB by default on Ubuntu, without CAP_IPC_LOCK) is the
    // machine's setting, not a fault: skipped.  With the limit high enough, a refusal still fails.  (Windows raises
    // the working-set minimum instead: a refusal there fails.)
    rlimit lim{};
    if (!r.ok && getrlimit(RLIMIT_MEMLOCK, &lim) == 0 && lim.rlim_cur != RLIM_INFINITY && lim.rlim_cur < bytes) {
        std::printf("platform_memory_test: skipped (ulimit -l is %llu KiB, below the %llu MiB region; %d ledger checks passed)\n",
                    (unsigned long long) (lim.rlim_cur >> 10), (unsigned long long) (bytes >> 20), ledger_checks);
        std::free(p);
        return 77;
    }
#endif
    int fail = !(r.ok && r.locked_bytes == bytes);
    strata::platform::unlock_resident(p, bytes);
#if defined(_WIN32)
    if (got_before && !fail) {
        SIZE_T min_after = 0, max_after = 0;
        DWORD flags_after = 0;
        if (GetProcessWorkingSetSizeEx(GetCurrentProcess(), &min_after, &max_after, &flags_after))
            check(min_after == min_before, "unlock_resident restores Windows working-set minimum");
    }
#endif
    std::free(p);
    std::printf("platform_memory_test: %s (%d ledger checks passed)\n", fail ? "FAILED" : "OK", ledger_checks);
    return fail;
}

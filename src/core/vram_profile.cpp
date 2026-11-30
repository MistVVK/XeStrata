// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/core/vram_profile.cpp - tight-VRAM auto profile, dynamic VRAM pressure monitor, WINDOW_REDO switch,
// and dynamic batch-sized MMVQ scratch (vram_profile.hpp).
#include "strata/core/vram_profile.hpp"

#include "strata/core/gpu.hpp"
#include "strata/core/graph.hpp"
#include "strata/platform/env.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::core {
namespace {

int64_t env_i64(const char* name, int64_t fallback, int64_t lo, int64_t hi) {
    const char* v = strata::env_get(name);
    if (v == nullptr || v[0] == '\0') return fallback;
    char* end = nullptr;
    const long long x = std::strtoll(v, &end, 10);
    if (end == v) return fallback;
    return std::clamp<int64_t>(static_cast<int64_t>(x), lo, hi);
}

}  // namespace

VramTierProfile detect_vram_tier_profile(uint64_t total_vram_bytes, uint64_t free_vram_bytes, uint64_t model_bytes) {
    VramTierProfile p;
    const int forced = strata::env_auto("TIGHT_VRAM");
    constexpr uint64_t kTightTotalBytes = 13ull << 30;      // <= 13 GiB covers 8/10/12 GiB cards (hardware-independent)
    constexpr uint64_t kTightHeadroomBytes = 2ull << 30;    // < 2 GiB above model footprint
    bool tight = false;
    if (forced == 1) {
        tight = true;
    } else if (forced == 0) {
        tight = false;
    } else {
        tight = (total_vram_bytes > 0 && total_vram_bytes <= kTightTotalBytes) ||
                (free_vram_bytes > 0 && model_bytes > 0 && free_vram_bytes < model_bytes + kTightHeadroomBytes);
    }
    p.tight = tight;
    if (tight) {
        p.moe_staging_blobs = 8;
        p.qsa_score_cap_mib = 16;
        p.omit_aux_head_on_spill = true;
        p.prefer_compressed_kv = true;
        // Keep prompt_pad_bytes at 1 GiB: shrinking it to 512 MiB packed 2 extra dense blocks onto 12 GiB cards
        // (e.g. Qwen3.8-27B 43 -> 45/64), leaving <vram_room free at open_dense() and collapsing prompt_chunk to 0
        // (decode-window prefill at 7.9 tok/s instead of batched 114+ tok/s).
        p.default_max_t_cap = 8;
    }
    return p;
}

bool dynamic_mmvq_scratch_on() noexcept {
    static const bool on = [] {
        const int v = strata::env_auto("DYNAMIC_MMVQ_SCRATCH");
        return v != 0;
    }();
    return on;
}

bool window_redo_on() noexcept {
    static const bool on = [] {
        const int v = strata::env_auto("WINDOW_REDO");
        return v != 0;
    }();
    return on;
}

int window_redo_max() noexcept {
    static const int n = static_cast<int>(env_i64("WINDOW_REDO_MAX", 2, 0, 8));
    return n;
}

bool VramPressureMonitor::init(bool serve_mode, bool elastic_capable, const char* who) {
    const char* tag = (who != nullptr && who[0] != '\0') ? who : "xestrata";
    const int forced = strata::env_auto("VRAM_PRESSURE");
    on_ = false;
    low_run_ = false;
    high_run_ = false;
    shrinks_ = 0;
    grows_ = 0;
    last_ = Clock::time_point{};
    if (forced == 0) {
        if (serve_mode)
            std::fprintf(stderr, "%s: VRAM pressure: off (XESTRATA_VRAM_PRESSURE=0)\n", tag);
        return false;
    }
    if (!serve_mode && forced != 1) return false;
    if (!elastic_capable) return false;

    low_mib_ = env_i64("VRAM_PRESSURE_LOW", 128, 32, 8192);
    step_mib_ = env_i64("VRAM_PRESSURE_STEP", 256, 16, 4096);
    back_s_ = env_i64("VRAM_PRESSURE_BACK_S", 30, 2, 600);
    back_mib_ = step_mib_ + low_mib_ + 128;
    on_ = true;
    std::fprintf(stderr,
                 "%s: VRAM pressure: on (shrink %lld MiB below %lld MiB for 2 s or <%lld MiB at once; restore once "
                 "%lld MiB free for %lld s; XESTRATA_VRAM_PRESSURE=0: off)\n",
                 tag, static_cast<long long>(step_mib_), static_cast<long long>(low_mib_),
                 static_cast<long long>(low_mib_ / 2), static_cast<long long>(back_mib_),
                 static_cast<long long>(back_s_));
    return true;
}

VramPressureMonitor::Action VramPressureMonitor::tick(uint64_t free_bytes, bool has_shrunk, bool at_start) {
    if (!on_) return Action::None;
    const Clock::time_point now = Clock::now();
    if (!at_start && last_ != Clock::time_point{} && now - last_ < std::chrono::milliseconds(500))
        return Action::None;
    last_ = now;

    const int64_t free_mib = static_cast<int64_t>(free_bytes >> 20);
    if (free_mib < low_mib_) {
        high_run_ = false;
        if (free_mib < low_mib_ / 2) {
            low_run_ = false;
            return Action::Shrink;
        }
        if (!low_run_) {
            low_run_ = true;
            low_since_ = now;
            return Action::None;
        }
        if (at_start || now - low_since_ >= std::chrono::seconds(2)) {
            low_run_ = false;
            return Action::Shrink;
        }
        return Action::None;
    }
    low_run_ = false;
    if (has_shrunk && free_mib >= back_mib_) {
        if (!high_run_) {
            high_run_ = true;
            high_since_ = now;
            return Action::None;
        }
        if (now - high_since_ >= std::chrono::seconds(back_s_)) {
            high_run_ = false;
            return Action::Grow;
        }
        return Action::None;
    }
    high_run_ = false;
    return Action::None;
}

bool DynamicDeviceScratch::ensure(size_t need_bytes, std::string& err, bool* reallocated) {
    if (reallocated != nullptr) *reallocated = false;
    const size_t aligned = (std::max<size_t>(need_bytes, 256) + 255) & ~static_cast<size_t>(255);
    if (ptr_ != nullptr && cap_ >= aligned) return true;
    void* next = nullptr;
    if (!strata::gpu::alloc_device(&next, aligned)) {
        err = std::string("dynamic scratch allocation (") + std::to_string(aligned >> 10) +
              " KiB) failed: " + strata::gpu::last_error();
        return false;
    }
    if (ptr_ != nullptr) {
        strata::gpu::free(ptr_);
        strata::core::graph_epoch_bump();
    }
    ptr_ = static_cast<uint8_t*>(next);
    cap_ = aligned;
    if (reallocated != nullptr) *reallocated = true;
    return true;
}

void DynamicDeviceScratch::release() {
    if (ptr_ != nullptr) {
        strata::gpu::free(ptr_);
        ptr_ = nullptr;
        cap_ = 0;
        batch_cap_ = 0;
        strata::core::graph_epoch_bump();
    }
}

}  // namespace strata::core

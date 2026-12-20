// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "strata/core/peer_link.hpp"
#include "strata/core/device.hpp"
#include "strata/core/gpu.hpp"
#include "strata/core/runtime.hpp"
#include "strata/platform/direct_file.hpp"
#include "strata/platform/env.hpp"

#include <cstdio>
#include <cstring>
#include <mutex>

namespace strata::core {

namespace {
std::mutex g_quarantine_mu;
std::vector<void*> g_quarantined_shared_pinned;
}  // namespace

bool shared_pinned_on() {
    if (strata::env_auto("SHARED_PINNED") == 0) return false;
    if (strata::env_auto("TP2_PEER") == 0) return false;
    return true;
}

bool tp2_peer_on() { return shared_pinned_on(); }

bool p2p_allowed() {
    if (!shared_pinned_on()) return false;
    return strata::env_auto("P2P") != 0;
}

size_t SharedPinned::quarantined_count() {
    std::lock_guard<std::mutex> lock(g_quarantine_mu);
    return g_quarantined_shared_pinned.size();
}

bool SharedPinned::alloc(size_t bytes, const std::vector<int>& devices, std::string& err) {
    release();
    if (!shared_pinned_on()) {
        err = "shared pinned transport disabled (XESTRATA_SHARED_PINNED=0 or XESTRATA_TP2_PEER=0)";
        return false;
    }
    if (bytes == 0 || devices.empty()) {
        err = "invalid shared pinned allocation parameters";
        return false;
    }
    for (const int d : devices) {
        if (d < 0 || d >= Runtime::count()) {
            err = "invalid device ordinal " + std::to_string(d) + " for shared pinned buffer";
            return false;
        }
        if (integrated_gpu(Runtime::at(d).device())) {
            err = "GPU " + std::to_string(d) + " is integrated; using dedicated staging";
            return false;
        }
    }
    p_ = strata::platform::DirectFile::alloc_aligned(bytes);
    if (p_ == nullptr) {
        err = "no host memory for the GPUs' shared rows";
        return false;
    }
    bytes_ = bytes;
    for (const int d : devices) {
        if (!strata::gpu::host_register_on(d, p_, bytes)) {
            err = "registering the shared rows on GPU " + std::to_string(d) + ": " + strata::gpu::last_error();
            std::string rel_err;
            if (!release_checked(rel_err) && !rel_err.empty()) err += " (cleanup: " + rel_err + ")";
            return false;
        }
        devs_.push_back(d);
    }
    return true;
}

bool SharedPinned::release_checked(std::string& err) {
    if (p_ == nullptr) return true;
    bool all_ok = true;
    std::string first_err;
    for (const int d : devs_) {
        if (!strata::gpu::host_unregister_on(d, p_)) {
            all_ok = false;
            if (first_err.empty()) {
                first_err = "host_unregister_on GPU " + std::to_string(d) + ": " + strata::gpu::last_error();
            }
        }
    }
    devs_.clear();
    if (all_ok) {
        strata::platform::DirectFile::free_aligned(p_);
    } else {
        // Quarantine the allocation for process lifetime so driver pin tables are never freed underneath live state.
        {
            std::lock_guard<std::mutex> lock(g_quarantine_mu);
            g_quarantined_shared_pinned.push_back(p_);
        }
        err = first_err.empty() ? "host_unregister_on failed; quarantined shared pinned buffer" : first_err;
        std::fprintf(stderr, "xestrata: SharedPinned::release quarantined %zu bytes: %s\n", bytes_, err.c_str());
    }
    p_ = nullptr;
    bytes_ = 0;
    return all_ok;
}

void SharedPinned::release() {
    std::string ignore;
    (void) release_checked(ignore);
}

}  // namespace strata::core

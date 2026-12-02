// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "strata/core/peer_link.hpp"
#include "strata/core/gpu.hpp"
#include "strata/platform/direct_file.hpp"
#include "strata/platform/env.hpp"

namespace strata::core {

bool tp2_peer_on() {
    static const bool on = strata::env_auto("TP2_PEER") != 0;
    return on;
}

bool SharedPinned::alloc(size_t bytes, const std::vector<int>& devices, std::string& err) {
    release();
    p_ = strata::platform::DirectFile::alloc_aligned(bytes);
    if (p_ == nullptr) {
        err = "no host memory for the GPUs' shared rows";
        return false;
    }
    bytes_ = bytes;
    for (const int d : devices) {
        if (!strata::gpu::host_register_on(d, p_, bytes)) {
            err = "registering the shared rows on GPU " + std::to_string(d) + ": " + strata::gpu::last_error();
            release();
            return false;
        }
        devs_.push_back(d);
    }
    return true;
}

void SharedPinned::release() {
    if (p_ == nullptr) return;
    for (const int d : devs_) strata::gpu::host_unregister_on(d, p_);
    devs_.clear();
    strata::platform::DirectFile::free_aligned(p_);
    p_ = nullptr;
    bytes_ = 0;
}

}  // namespace strata::core

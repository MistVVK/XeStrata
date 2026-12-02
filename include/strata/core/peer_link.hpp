// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/core/peer_link.hpp - the rows two GPUs of one process hand each other (a layer split's chunk rows, a
// helper GPU's expert rows): host memory pinned on both, so each side's copy is its own DMA and no host copy sits
// between them.
#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace strata::core {

/// XESTRATA_TP2_PEER (on by default; 0: the hand-offs as before, each GPU's own pinned memory with a host copy
/// between, and the helper GPU's share queued in line with the prompt's thread).
bool tp2_peer_on();

/// Host memory registered on several GPUs at once (gpu::host_register_on), for a hand-off both copy through.  Plain
/// page-aligned memory, not one runtime's host USM: another backend's device does not take that (a B70's host USM
/// on an RTX 4070), and reads it as pageable memory, through its driver's bounce buffers.  The devices are the
/// capability check: a refused registration fails `alloc` (the caller keeps its own buffers).
class SharedPinned {
public:
    SharedPinned() = default;
    ~SharedPinned() { release(); }
    SharedPinned(const SharedPinned&) = delete;
    SharedPinned& operator=(const SharedPinned&) = delete;
    bool alloc(size_t bytes, const std::vector<int>& devices, std::string& err);
    /// Unregisters and frees: no copy may still read or write it.
    void release();
    float* data() const { return static_cast<float*>(p_); }
    size_t bytes() const { return bytes_; }

private:
    void* p_ = nullptr;
    size_t bytes_ = 0;
    std::vector<int> devs_;   ///< the devices it is registered on
};

}  // namespace strata::core

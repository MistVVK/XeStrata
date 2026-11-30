// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// include/strata/core/gguf_expert_source.hpp - experts streamed from GGUF shards on demand, no host arena.
//
// `ArenaExpertSource` keeps every expert as a resident host copy (R2.1), which cannot fit on low-RAM machines and is
// never read after startup fill when the VRAM tier holds every expert. This source gathers one blob at a time straight
// from the GGUF shards into a small ring of staging buffers (valid until the ring wraps). Optional `mirror()` copies a
// bounded subset of non-VRAM experts into device-readable host USM chunks (sized from `strata::core::max_alloc_bytes()`)
// so the GPU can read them over PCIe without a full host arena.
#pragma once

#include "strata/core/expert_source.hpp"

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::core {

class GgufExpertSource : public ExpertSource {
public:
    GgufExpertSource() = default;
    ~GgufExpertSource() override;
    GgufExpertSource(const GgufExpertSource&) = delete;
    GgufExpertSource& operator=(const GgufExpertSource&) = delete;

    /// Needs `expert_layout()` loaded from a native pack or GGUF model (carrying GGUF tensor offsets).
    /// Refuses a canonical pack (which has experts.bin) or mixed-size layouts.
    bool open(const std::string& shard1, int64_t n_layers, int64_t n_expert, std::string& err);
    void close();

    const uint8_t* blob(int64_t layer, int64_t expert) override;
    bool transient(int64_t layer, int64_t expert) const override;
    bool copy_blob(int64_t layer, int64_t expert, uint8_t* dst) override;
    /// Gather one expert blob directly into `dst` (thread-safe, no ring slot).
    bool read_into(int64_t layer, int64_t expert, uint8_t* dst, size_t bytes) const;
    int64_t reads() const override { return reads_.load(std::memory_order_relaxed); }

    /// Mirror up to `cap` bytes of `(layer, expert)` pairs into pinned device-readable host USM chunks (sized from
    /// hardware `max_alloc_bytes()`). Returns count mirrored, or -1 on error.
    int64_t mirror(const std::vector<std::pair<int64_t, int64_t>>& pairs, uint64_t cap, int threads, std::string& err);
    bool pinned(int64_t layer, int64_t expert) const override;
    /// Device-readable address of a mirrored expert (or the layer's first mirrored expert for plan layer queries).
    const uint8_t* device_alias(int64_t layer, int64_t expert) const override;
    bool pcie_layer(int64_t layer) const override;
    /// Exact mirrored address of `(layer, expert)` (0 if not mirrored), for `resident_plan_set_mirror`.
    unsigned long long mirror_address(int64_t layer, int64_t expert) const;
    bool register_on(int device, std::string& err) override;
    bool registered_on(int device) const override;
    /// Same-layer VRAM/mirror exchange via `strata::gpu::*` bounce buffer (portable across Intel/AMD/NVIDIA).
    bool exchange_cached_expert(int64_t layer, int32_t incoming, int32_t outgoing,
                                void* device_slot, void* stream, std::string& err);
    uint64_t mirrored_bytes() const { return mirror_bytes_; }
    bool is_open() const { return !handles_.empty(); }

private:
    int open_shard_for(int64_t layer, int role, std::string& err);
    bool pread_exact(size_t handle_idx, uint64_t offset, uint8_t* dst, uint64_t bytes) const;

    std::string shard_;
    std::string dir_;
    std::vector<intptr_t> handles_;                 ///< POSIX fd or Windows HANDLE per distinct shard
    std::vector<std::string> names_;
    std::vector<int> layer_handle_;                 ///< 3 * layer + role -> index into handles_
    std::vector<std::vector<uint8_t>> ring_;
    std::vector<int64_t> ring_key_;                 ///< (layer * n_expert + expert) per slot, -1 = empty
    std::vector<uint8_t> ring_busy_;                ///< 1 while a thread is filling ring_[slot] outside mu_
    std::unordered_map<int64_t, size_t> where_;     ///< key -> slot
    size_t ring_next_ = 0;
    mutable std::mutex mu_;
    int64_t n_layers_ = 0, n_expert_ = 0;
    std::atomic<int64_t> reads_{0};
    struct Chunk { uint8_t* host = nullptr; const uint8_t* device = nullptr; size_t bytes = 0; };
    std::vector<Chunk> mirror_chunks_;              ///< host USM chunks
    uint64_t mirror_bytes_ = 0;
    std::vector<uint8_t*> mirror_ptr_;              ///< [n_layers * n_expert]: host pointer, null = not mirrored
    std::vector<const uint8_t*> layer_first_;       ///< [n_layers]: first mirrored blob of layer, null = none
    std::vector<std::pair<int, std::vector<void*>>> regs_;
    uint8_t* bounce_ = nullptr;                     ///< host USM bounce buffer for exchange_cached_expert
    size_t bounce_bytes_ = 0;
};

}  // namespace strata::core

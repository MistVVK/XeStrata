// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/core/gguf_expert_source.cpp - zero-host-arena GGUF expert streaming source over strata::gpu::*.
#include "strata/core/gguf_expert_source.hpp"
#include "strata/core/device.hpp"
#include "strata/core/gpu.hpp"
#include "strata/core/on_device.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <thread>
#include <utility>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

namespace strata::core {

namespace {
constexpr size_t kRing = 512;   // blobs alive at once: the prompt path holds a layer's worth of streamed experts

void close_handle(intptr_t h) {
#if defined(_WIN32)
    HANDLE wh = reinterpret_cast<HANDLE>(h);
    if (wh != nullptr && wh != INVALID_HANDLE_VALUE) CloseHandle(wh);
#else
    const int fd = (int) h;
    if (fd >= 0) ::close(fd);
#endif
}
}  // namespace

GgufExpertSource::~GgufExpertSource() { close(); }

void GgufExpertSource::close() {
    for (auto& r : regs_) {
        const OnDevice on(r.first);
        (void) strata::gpu::device_sync();
        for (void* p : r.second) strata::gpu::host_unregister_on(r.first, p);
    }
    regs_.clear();
    if (!mirror_chunks_.empty() || bounce_ != nullptr) (void) strata::gpu::device_sync();
    if (bounce_ != nullptr) {
        strata::gpu::free(bounce_);
        bounce_ = nullptr;
        bounce_bytes_ = 0;
    }
    for (const Chunk& c : mirror_chunks_)
        if (c.host != nullptr) strata::gpu::free(c.host);
    mirror_chunks_.clear();
    mirror_bytes_ = 0;
    mirror_ptr_.clear();
    layer_first_.clear();
    for (intptr_t h : handles_) close_handle(h);
    handles_.clear();
    names_.clear();
    layer_handle_.clear();
    ring_.clear();
    ring_key_.clear();
    ring_busy_.clear();
    where_.clear();
    inputs_.clear();
    ring_next_ = 0;
    n_layers_ = 0;
    n_expert_ = 0;
    reads_.store(0, std::memory_order_relaxed);
}

bool GgufExpertSource::open(const std::string& shard1, int64_t n_layers, int64_t n_expert, std::string& err) {
    close();
    const auto& lay = strata::kernels::cpu::expert_layout();
    if (!lay.native || lay.mixed() || lay.gguf_off.size() < (size_t) (3 * n_layers)) {
        err = "--stream-experts needs a native (IQ) GGUF model or pack whose layout carries the GGUF tensor offsets";
        return false;
    }
    if (n_layers <= 0 || n_expert <= 0 || lay.max_blob == 0) {
        err = "--stream-experts: invalid expert geometry";
        return false;
    }
    for (int64_t l = 0; l < n_layers; ++l) {
        const bool has_gate = l >= (int64_t) lay.fmt.size() || lay.fmt[(size_t) l].has_gate;
        for (int r = 0; r < 3; ++r) {
            if (!has_gate && r == 0) continue;
            if (lay.gguf_off[(size_t) (3 * l + r)] == 0) {
                err = "--stream-experts: layer " + std::to_string(l) + " has no GGUF offset for its experts";
                return false;
            }
        }
    }
    shard_ = shard1;
    const size_t cut = shard1.find_last_of("/\\");
    dir_ = cut == std::string::npos ? std::string() : shard1.substr(0, cut + 1);
    n_layers_ = n_layers;
    n_expert_ = n_expert;
    layer_handle_.assign((size_t) (3 * n_layers), -1);
    for (int64_t l = 0; l < n_layers; ++l) {
        const bool has_gate = l >= (int64_t) lay.fmt.size() || lay.fmt[(size_t) l].has_gate;
        for (int r = 0; r < 3; ++r) {
            if (!has_gate && r == 0) continue;
            if (open_shard_for(l, r, err) < 0) { close(); return false; }
        }
    }
    ring_.resize(kRing);
    for (auto& b : ring_) b.resize((size_t) lay.max_blob);
    ring_key_.assign(kRing, -1);
    ring_busy_.assign(kRing, 0);
    record_inputs(std::string(), shard1, lay, true);
    return true;
}

int GgufExpertSource::open_shard_for(int64_t layer, int role, std::string& err) {
    const size_t i = (size_t) (3 * layer + role);
    if (layer_handle_[i] >= 0) return layer_handle_[i];
    const auto& lay = strata::kernels::cpu::expert_layout();
    std::string name = shard_;
    if (lay.gguf_file.size() > i && !lay.gguf_file[i].empty()) name = dir_ + lay.gguf_file[i];
    for (size_t k = 0; k < names_.size(); ++k)
        if (names_[k] == name) { layer_handle_[i] = (int) k; return (int) k; }
#if defined(_WIN32)
    const int wlen = MultiByteToWideChar(CP_UTF8, 0, name.c_str(), -1, nullptr, 0);
    std::vector<wchar_t> wpath((size_t) (wlen > 0 ? wlen : 1), L'\0');
    if (wlen > 0) MultiByteToWideChar(CP_UTF8, 0, name.c_str(), -1, wpath.data(), wlen);
    HANDLE h = CreateFileW(wpath.data(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED, nullptr);
    if (h == INVALID_HANDLE_VALUE) { err = "--stream-experts: cannot open " + name; return -1; }
    handles_.push_back(reinterpret_cast<intptr_t>(h));
#else
    const int fd = ::open(name.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) { err = "--stream-experts: cannot open " + name; return -1; }
    handles_.push_back((intptr_t) fd);
#endif
    names_.push_back(name);
    layer_handle_[i] = (int) handles_.size() - 1;
    return layer_handle_[i];
}

bool GgufExpertSource::pread_exact(size_t handle_idx, uint64_t offset, uint8_t* dst, uint64_t bytes) const {
    if (handle_idx >= handles_.size() || dst == nullptr) return false;
#if defined(_WIN32)
    HANDLE h = reinterpret_cast<HANDLE>(handles_[handle_idx]);
    HANDLE ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (ev == nullptr) return false;
    uint64_t done = 0;
    bool ok = true;
    while (done < bytes) {
        const DWORD chunk = (DWORD) std::min<uint64_t>(bytes - done, 16ull << 20);
        OVERLAPPED ov{};
        const uint64_t pos = offset + done;
        ov.Offset = (DWORD) (pos & 0xFFFFFFFFull);
        ov.OffsetHigh = (DWORD) (pos >> 32);
        ov.hEvent = ev;
        ResetEvent(ev);
        DWORD got = 0;
        if (!ReadFile(h, dst + done, chunk, nullptr, &ov)) {
            if (GetLastError() != ERROR_IO_PENDING) { ok = false; break; }
        }
        if (!GetOverlappedResult(h, &ov, &got, TRUE) || got == 0) { ok = false; break; }
        done += got;
    }
    CloseHandle(ev);
    return ok && done == bytes;
#else
    const int fd = (int) handles_[handle_idx];
    uint64_t done = 0;
    while (done < bytes) {
        const ssize_t n = ::pread(fd, dst + done, (size_t) (bytes - done), (off_t) (offset + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        done += (uint64_t) n;
    }
    return true;
#endif
}

bool GgufExpertSource::read_into(int64_t layer, int64_t expert, uint8_t* dst, size_t bytes) const {
    if (layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_expert_ || dst == nullptr) return false;
    const auto& lay = strata::kernels::cpu::expert_layout();
    const auto& fm = lay.fmt[(size_t) layer];
    const uint64_t blob = lay.bytes[(size_t) layer];
    if (bytes < blob) return false;
    const bool fused_gu = (size_t) layer < lay.gguf_fused_gu.size() && lay.gguf_fused_gu[(size_t) layer] != 0;
    const uint64_t down_bytes = (fm.tail_off != 0 ? fm.tail_off : blob) - fm.down_off;
    const uint64_t per[3] = {fm.up_off, fm.down_off - fm.up_off, down_bytes};
    const uint64_t stride[3] = {fused_gu ? fm.down_off : per[0], fused_gu ? fm.down_off : per[1], per[2]};
    const uint64_t at[3] = {0, fm.up_off, fm.down_off};
    for (int r = 0; r < 3; ++r) {
        if ((!fm.has_gate && r == 0) || per[r] == 0) continue;
        const size_t idx = (size_t) (3 * layer + r);
        const size_t hi = (size_t) layer_handle_[idx];
        const uint64_t src = lay.gguf_off[idx] + stride[r] * (uint64_t) expert;
        if (!pread_exact(hi, src, dst + at[r], per[r])) return false;
    }
    if (fm.tail_off != 0) {
        const size_t idx = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
        std::array<float, 4> tail = {1.0f, 1.0f, 1.0f, 0.0f};
        if (idx < lay.gguf_nvfp4_tails.size()) tail = lay.gguf_nvfp4_tails[idx];
        std::memcpy(dst + fm.tail_off, tail.data(), sizeof(tail));
    }
    return true;
}

bool GgufExpertSource::transient(int64_t layer, int64_t expert) const {
    if (layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_expert_) return false;
    if (!mirror_ptr_.empty() && mirror_ptr_[(size_t) (layer * n_expert_ + expert)] != nullptr) return false;
    return true;
}

const uint8_t* GgufExpertSource::blob(int64_t layer, int64_t expert) {
    if (layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_expert_ || ring_.empty()) return nullptr;
    if (!mirror_ptr_.empty()) {
        const uint8_t* p = mirror_ptr_[(size_t) (layer * n_expert_ + expert)];
        if (p != nullptr) return p;
    }
    const auto& lay = strata::kernels::cpu::expert_layout();
    const uint64_t blob_b = lay.bytes[(size_t) layer];
    const int64_t key = layer * n_expert_ + expert;
    size_t slot = ring_.size();
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = where_.find(key);
        if (it != where_.end()) {
            reads_.fetch_add(1, std::memory_order_relaxed);
            return ring_[it->second].data();
        }
        // Claim an idle ring slot and hide it from `where_` until read_into() finishes, so concurrent callers never
        // observe a partially populated staging buffer.
        for (size_t probe = 0; probe < ring_.size(); ++probe) {
            const size_t cand = ring_next_;
            ring_next_ = (ring_next_ + 1) % ring_.size();
            if (ring_busy_[cand] == 0) {
                slot = cand;
                if (ring_key_[slot] >= 0) where_.erase(ring_key_[slot]);
                ring_key_[slot] = -1;
                ring_busy_[slot] = 1;
                break;
            }
        }
    }
    if (slot >= ring_.size()) return nullptr;
    std::vector<uint8_t>& buf = ring_[slot];
    const bool ok = read_into(layer, expert, buf.data(), (size_t) blob_b);
    {
        std::lock_guard<std::mutex> lk(mu_);
        ring_busy_[slot] = 0;
        if (!ok) return nullptr;
        auto it = where_.find(key);
        if (it != where_.end()) {
            reads_.fetch_add(1, std::memory_order_relaxed);
            return ring_[it->second].data();
        }
        ring_key_[slot] = key;
        where_[key] = slot;
    }
    reads_.fetch_add(1, std::memory_order_relaxed);
    return buf.data();
}

bool GgufExpertSource::copy_blob(int64_t layer, int64_t expert, uint8_t* dst) {
    if (layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_expert_ || dst == nullptr) return false;
    const uint64_t blob_b = strata::kernels::cpu::expert_layout().bytes[(size_t) layer];
    if (!mirror_ptr_.empty()) {
        const uint8_t* p = mirror_ptr_[(size_t) (layer * n_expert_ + expert)];
        if (p != nullptr) {
            std::memcpy(dst, p, (size_t) blob_b);
            return true;
        }
    }
    return read_into(layer, expert, dst, (size_t) blob_b);
}

int64_t GgufExpertSource::mirror(const std::vector<std::pair<int64_t, int64_t>>& pairs, uint64_t cap, int threads,
                                 std::string& err) {
    err.clear();
    const auto& lay = strata::kernels::cpu::expert_layout();
    std::vector<std::pair<int64_t, int64_t>> take;
    uint64_t total = 0;
    for (const auto& [l, e] : pairs) {
        if (l < 0 || l >= n_layers_ || e < 0 || e >= n_expert_) continue;
        const uint64_t b = (lay.bytes[(size_t) l] + 255) / 256 * 256;
        if (b > cap - total) break;
        take.push_back({l, e});
        total += b;
    }
    if (take.empty()) return 0;
    // Derive chunk bound from the device's reported single-allocation limit (capped at 2 GiB) rather than hardcoding
    // per-card constants, so small-limit GPUs stay within max_alloc_bytes while large GPUs remain neutral.
    const uint64_t dev_max = strata::core::max_alloc_bytes();
    const uint64_t kChunk = std::min<uint64_t>(2ull << 30, dev_max >= (128ull << 20) ? dev_max / 2 : (256ull << 20));
    std::vector<Chunk> chunks;
    struct ChunkCleanup {
        std::vector<Chunk>& v;
        bool armed = true;
        ~ChunkCleanup() {
            if (armed)
                for (const Chunk& c : v)
                    if (c.host != nullptr) strata::gpu::free(c.host);
        }
    } cleanup{chunks};
    std::vector<uint8_t*> ptrs(take.size(), nullptr);
    uint64_t placed = 0;
    uint8_t* cur = nullptr;
    uint64_t cur_off = 0, cur_size = 0;
    for (size_t j = 0; j < take.size(); ++j) {
        const uint64_t b = (lay.bytes[(size_t) take[j].first] + 255) / 256 * 256;
        if (cur == nullptr || cur_off + b > cur_size) {
            const uint64_t want = std::max(b, std::min<uint64_t>(kChunk, total - placed));
            void* nc = nullptr;
            void* dc = nullptr;
            if (!strata::gpu::alloc_host(&nc, (size_t) want) || nc == nullptr ||
                !strata::gpu::device_pointer(&dc, nc) || dc == nullptr) {
                if (nc != nullptr) strata::gpu::free(nc);
                err = "mirror: no pinned host memory for " + std::to_string(want >> 20) + " MiB (" +
                      strata::gpu::last_error() + ")";
                return -1;
            }
            chunks.push_back({static_cast<uint8_t*>(nc), static_cast<const uint8_t*>(dc), (size_t) want});
            cur = static_cast<uint8_t*>(nc);
            cur_off = 0;
            cur_size = want;
        }
        ptrs[j] = cur + cur_off;
        cur_off += b;
        placed += b;
    }
    std::atomic<size_t> next{0};
    std::atomic<bool> bad{false};
    std::vector<std::thread> ts;
    try {
        for (int i = 0; i < std::max(1, threads); ++i)
            ts.emplace_back([&] {
                for (size_t j; (j = next.fetch_add(1)) < take.size() && !bad.load();) {
                    const auto [l, e] = take[j];
                    if (!read_into(l, e, ptrs[j], (size_t) lay.bytes[(size_t) l])) bad.store(true);
                }
            });
    } catch (...) {
        for (auto& th : ts) if (th.joinable()) th.join();
        throw;
    }
    for (auto& th : ts) th.join();
    if (bad.load()) {
        err = "mirror: reading an expert from the GGUF failed";
        return -1;
    }
    for (auto& r : regs_) {
        const OnDevice on(r.first);
        (void) strata::gpu::device_sync();
        for (void* p : r.second) strata::gpu::host_unregister_on(r.first, p);
    }
    regs_.clear();
    if (!mirror_chunks_.empty()) (void) strata::gpu::device_sync();
    for (const Chunk& c : mirror_chunks_)
        if (c.host != nullptr) strata::gpu::free(c.host);
    mirror_chunks_ = std::move(chunks);
    cleanup.armed = false;
    mirror_bytes_ = total;
    mirror_ptr_.assign((size_t) (n_layers_ * n_expert_), nullptr);
    layer_first_.assign((size_t) n_layers_, nullptr);
    for (size_t j = 0; j < take.size(); ++j) {
        const auto [l, e] = take[j];
        mirror_ptr_[(size_t) (l * n_expert_ + e)] = ptrs[j];
        if (layer_first_[(size_t) l] == nullptr) layer_first_[(size_t) l] = ptrs[j];
    }
    return (int64_t) take.size();
}

bool GgufExpertSource::pinned(int64_t layer, int64_t expert) const {
    if (mirror_ptr_.empty() || layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_expert_) return false;
    return mirror_ptr_[(size_t) (layer * n_expert_ + expert)] != nullptr;
}

const uint8_t* GgufExpertSource::device_alias(int64_t layer, int64_t expert) const {
    if (mirror_ptr_.empty() || layer < 0 || layer >= n_layers_) return nullptr;
    if (expert >= 0 && expert < n_expert_) {
        const uint8_t* p = mirror_ptr_[(size_t) (layer * n_expert_ + expert)];
        if (p != nullptr) return p;
    }
    return layer_first_[(size_t) layer];
}

bool GgufExpertSource::pcie_layer(int64_t layer) const {
    return layer >= 0 && layer < (int64_t) layer_first_.size() && layer_first_[(size_t) layer] != nullptr;
}

unsigned long long GgufExpertSource::mirror_address(int64_t layer, int64_t expert) const {
    if (mirror_ptr_.empty() || layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_expert_) return 0ull;
    return (unsigned long long) reinterpret_cast<uintptr_t>(mirror_ptr_[(size_t) (layer * n_expert_ + expert)]);
}

bool GgufExpertSource::registered_on(int device) const {
    for (const auto& r : regs_)
        if (r.first == device) return true;
    return false;
}

bool GgufExpertSource::register_on(int device, std::string& err) {
    if (registered_on(device) || mirror_chunks_.empty()) return true;
    std::vector<void*> got;
    for (const Chunk& c : mirror_chunks_) {
        if (!strata::gpu::host_register_on(device, c.host, c.bytes)) {
            for (void* p : got) strata::gpu::host_unregister_on(device, p);
            err = std::string("GgufExpertSource: registering mirror on GPU ") + std::to_string(device) + ": " +
                  strata::gpu::last_error();
            return false;
        }
        got.push_back(c.host);
    }
    regs_.emplace_back(device, std::move(got));
    return true;
}

bool GgufExpertSource::exchange_cached_expert(int64_t layer, int32_t incoming, int32_t outgoing,
                                              void* device_slot, void* stream, std::string& err) {
    if (layer < 0 || layer >= n_layers_ || incoming < 0 || outgoing < 0 ||
        incoming >= n_expert_ || outgoing >= n_expert_ || incoming == outgoing ||
        mirror_ptr_.empty() || device_slot == nullptr) {
        err = "mirror cache exchange invalid identity";
        return false;
    }
    const size_t in = (size_t) (layer * n_expert_ + incoming);
    const size_t out = (size_t) (layer * n_expert_ + outgoing);
    std::lock_guard<std::mutex> lock(mu_);
    if (mirror_ptr_[in] == nullptr || mirror_ptr_[out] != nullptr) {
        err = "mirror cache exchange requires incoming mirror and unmirrored outgoing";
        return false;
    }
    const size_t bytes = (size_t) strata::kernels::cpu::expert_layout().blob_bytes(layer);
    if (bytes == 0) { err = "mirror cache exchange: empty expert blob"; return false; }
    if (bounce_ == nullptr || bounce_bytes_ < bytes) {
        if (bounce_ != nullptr) { strata::gpu::free(bounce_); bounce_ = nullptr; bounce_bytes_ = 0; }
        void* p = nullptr;
        if (!strata::gpu::alloc_host(&p, bytes) || p == nullptr) {
            err = std::string("mirror cache exchange: bounce allocation failed: ") + strata::gpu::last_error();
            return false;
        }
        bounce_ = static_cast<uint8_t*>(p);
        bounce_bytes_ = bytes;
    }
    uint8_t* memory = mirror_ptr_[in];
    auto s = static_cast<strata::gpu::Stream>(stream);
    // Portable host-bounce swap through strata::gpu::*: D2H device_slot -> bounce, H2D mirror -> device_slot, then memcpy.
    if (!strata::gpu::copy_async(bounce_, device_slot, bytes, s, "mirror exchange D2H", (int) layer) ||
        !strata::gpu::copy_async(device_slot, memory, bytes, s, "mirror exchange H2D", (int) layer) ||
        !strata::gpu::stream_sync(s)) {
        err = std::string("mirror cache exchange copy failed: ") + strata::gpu::last_error();
        return false;
    }
    std::memcpy(memory, bounce_, bytes);
    mirror_ptr_[out] = memory;
    mirror_ptr_[in] = nullptr;
    if (layer_first_[(size_t) layer] == nullptr) layer_first_[(size_t) layer] = memory;
    return true;
}

}  // namespace strata::core

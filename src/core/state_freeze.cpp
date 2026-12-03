// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

#include "strata/core/state_freeze.hpp"

#include "strata/core/device.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/runtime.hpp"
#include "strata/platform/env.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <limits>
#include <thread>
#include <utility>

namespace strata::core {
namespace {

constexpr size_t kCopyPiece = 4U << 20;
constexpr size_t kMinFreezeSlots = 2;

struct FreezeSlot {
    std::shared_ptr<AsyncSnapshotRecord> record;
    std::thread worker;
    uint8_t* stage = nullptr;
    size_t capacity = 0;
    gpu::Stream copy = nullptr;
    gpu::Stream compute = nullptr;
    gpu::Event* frozen = nullptr;
    uint8_t* bounce = nullptr;
    uint64_t tag = 0;
    uint64_t issued = 0;
};

struct FreezeRead {
    StateSpan span;
    size_t direct = 0;
    size_t stage_offset = 0;
};

bool pending(FreezeState s) {
    return s == FreezeState::Freezing || s == FreezeState::FrozenInVram;
}

}  // namespace

struct AsyncSnapshotRecord {
    int64_t tokens = 0;
    size_t bytes = 0;
    uint64_t kv_gen = 0;
    uint64_t tag = 0;
    std::atomic<FreezeState> state{FreezeState::Freezing};
    std::atomic<bool> worker_done{false};
    std::weak_ptr<FreezeSlot> slot;
    std::vector<FreezeRead> reads;
    std::vector<std::vector<uint8_t>> parts;
    std::vector<uint8_t> typesizes;
    std::string error;

    void publish(FreezeState s) {
        FreezeState prior = state.load();
        while (prior != FreezeState::Discarded && !state.compare_exchange_weak(prior, s)) {}
        state.notify_all();
    }
};

AsyncSnapshotHandle::operator bool() const noexcept { return rec_ != nullptr; }
int64_t AsyncSnapshotHandle::tokens() const noexcept { return rec_ ? rec_->tokens : 0; }
size_t AsyncSnapshotHandle::total_bytes() const noexcept { return rec_ ? rec_->bytes : 0; }
FreezeState AsyncSnapshotHandle::state() const noexcept { return rec_ ? rec_->state.load() : FreezeState::Failed; }

bool AsyncSnapshotHandle::wait_host_ready(std::string& err) const {
    FreezeState s = state();
    while (s == FreezeState::FrozenInVram) {
        rec_->state.wait(s);
        s = state();
    }
    if (s == FreezeState::ReadyHost) return true;
    err = rec_ && s == FreezeState::Failed && !rec_->error.empty() ? rec_->error : "snapshot is unavailable";
    return false;
}

const std::vector<std::vector<uint8_t>>& AsyncSnapshotHandle::host_parts() const {
    assert(state() == FreezeState::ReadyHost);
    return rec_->parts;
}

const std::vector<uint8_t>& AsyncSnapshotHandle::typesizes() const {
    assert(state() == FreezeState::ReadyHost);
    return rec_->typesizes;
}

void AsyncSnapshotHandle::discard() noexcept {
    if (rec_) {
        rec_->state.store(FreezeState::Discarded);
        rec_->state.notify_all();
    }
}

AsyncSnapshotHandle AsyncSnapshotHandle::from_host(int64_t tokens, std::vector<std::vector<uint8_t>> parts,
                                                    std::vector<uint8_t> typesizes) {
    AsyncSnapshotHandle h;
    h.rec_ = std::make_shared<AsyncSnapshotRecord>();
    h.rec_->tokens = tokens;
    for (const auto& p : parts) h.rec_->bytes += p.size();
    h.rec_->parts = std::move(parts);
    h.rec_->typesizes = std::move(typesizes);
    h.rec_->publish(FreezeState::ReadyHost);
    return h;
}

bool AsyncSnapshotHandle::try_restore_from_vram(const std::vector<void*>& dst_ptrs, gpu::Stream cs,
                                                std::string& err) const {
    const FreezeState s = state();
    if ((s != FreezeState::FrozenInVram && s != FreezeState::ReadyHost) || dst_ptrs.size() != rec_->reads.size())
        return false;
    const auto slot = rec_->slot.lock();
    if (!slot || slot->tag != rec_->tag || slot->compute != cs || rec_->kv_gen != 0) return false;
    for (size_t i = 0; i < dst_ptrs.size(); ++i) {
        const auto& r = rec_->reads[i];
        if (r.span.bytes != 0 && (r.span.host_mem || dst_ptrs[i] == nullptr)) return false;
    }
    for (size_t i = 0; i < dst_ptrs.size(); ++i) {
        const auto& r = rec_->reads[i];
        if (r.span.bytes != 0 && !gpu::copy_async(dst_ptrs[i], slot->stage + r.stage_offset, r.span.bytes, cs)) {
            err = gpu::last_error();
            return false;
        }
    }
    return true;
}

struct StateFreezePool::Impl {
    explicit Impl(int dev) : device(dev) {}
    int device;
    uint64_t sequence = 0;
    bool warned = false;
    std::array<std::shared_ptr<FreezeSlot>, kMinFreezeSlots> slots;
};

StateFreezePool::StateFreezePool(int device_ordinal) : impl_(std::make_unique<Impl>(device_ordinal)) {}

StateFreezePool::~StateFreezePool() {
    cancel_and_join_all();
    release_idle_vram();
    const OnDevice on(impl_->device);
    for (auto& s : impl_->slots) {
        if (!s) continue;
        gpu::event_destroy(s->frozen);
        gpu::free(s->bounce);
        if (s->copy != nullptr) gpu::stream_destroy(s->copy);
    }
}

AsyncSnapshotHandle StateFreezePool::freeze_async(int64_t tokens, const std::vector<StateSpan>& spans,
                                                  gpu::Stream cs, uint64_t kv_gen, std::string& err) {
    const OnDevice on(impl_->device);
    AsyncSnapshotHandle h;
    h.rec_ = std::make_shared<AsyncSnapshotRecord>();
    auto& rec = *h.rec_;
    rec.tokens = tokens;
    auto fail = [&](const std::string& reason) {
        err = reason;
        rec.error = reason;
        rec.publish(FreezeState::Failed);
        return h;
    };
    // Plan all allocations and validate sizes before submitting a copy that refers to caller-owned state.
    struct D2D { const void* src; size_t bytes; size_t offset; };
    std::vector<D2D> copies;
    size_t need = 0;
    const void* last_slab = nullptr;
    size_t slab_offset = 0;
    for (const StateSpan& span : spans) {
        if ((span.bytes != 0 && span.dev == nullptr) || span.stable_prefix > span.bytes ||
            span.bytes > std::numeric_limits<size_t>::max() - rec.bytes)
            return fail("invalid snapshot span");
        rec.bytes += span.bytes;
        rec.typesizes.push_back(span.typesize);
        rec.parts.emplace_back();
        auto& r = rec.reads.emplace_back();
        r.span = span;
        if (span.bytes == 0 || span.host_mem) continue;
        r.direct = span.volatile_state ? span.stable_prefix : span.bytes;
        if (r.direct != 0) {
            if (kv_gen == 0) return fail("snapshot has no KV generation");
            rec.kv_gen = kv_gen;
        }
        if (r.direct == span.bytes) continue;
        if (span.slab != nullptr) {
            const auto base = reinterpret_cast<uintptr_t>(span.slab), ptr = reinterpret_cast<uintptr_t>(span.dev);
            if (r.direct != 0 || ptr < base || span.bytes > span.slab_bytes || ptr - base > span.slab_bytes - span.bytes)
                return fail("invalid snapshot slab");
            if (span.slab != last_slab) {
                if (span.slab_bytes > std::numeric_limits<size_t>::max() - need) return fail("snapshot is too large");
                last_slab = span.slab;
                slab_offset = need;
                copies.push_back({span.slab, span.slab_bytes, need});
                need += span.slab_bytes;
            } else if (copies.back().bytes != span.slab_bytes) {
                return fail("inconsistent snapshot slab size");
            }
            r.stage_offset = slab_offset + (ptr - base);
        } else {
            const size_t rest = span.bytes - r.direct;
            if (rest > std::numeric_limits<size_t>::max() - need) return fail("snapshot is too large");
            last_slab = nullptr;
            r.stage_offset = need;
            copies.push_back({static_cast<const uint8_t*>(span.dev) + r.direct, rest, need});
            need += rest;
        }
    }
    const auto sync_save = [&]() {
        rec.kv_gen = 0;
        if (!gpu::stream_sync(cs)) return fail(gpu::last_error());
        for (size_t i = 0; i < rec.reads.size(); ++i) {
            const StateSpan& p = rec.reads[i].span;
            if (p.bytes == 0) continue;
            rec.parts[i].resize(p.bytes);
            if (p.host_mem) std::memcpy(rec.parts[i].data(), p.dev, p.bytes);
            else if (!gpu::copy(rec.parts[i].data(), p.dev, p.bytes)) return fail(gpu::last_error());
        }
        rec.publish(FreezeState::ReadyHost);
        return h;
    };
    if (strata::env_auto("ASYNC_CKPT") == 0 || rec.bytes == 0 || (need == 0 && rec.kv_gen == 0)) return sync_save();
    // The older adapter is known to stall on a cross-queue event wait (PlainModel::prompt_gemm).
    const char* l0v2 = std::getenv("SYCL_UR_USE_LEVEL_ZERO_V2");
    if (l0v2 && std::strcmp(l0v2, "0") == 0 && Runtime::get().device().get_backend() == sycl::backend::ext_oneapi_level_zero)
        return sync_save();

    // Prefer an idle slot (even if the oldest is still busy); otherwise wait for just the oldest one.
    // When VRAM is tight and only one slot is allocated, prefer the already-sized slot if idle.
    auto idle = [](const auto& s) {
        return !s || !s->record || s->record->worker_done.load();
    };
    auto it = std::min_element(impl_->slots.begin(), impl_->slots.end(), [&](const auto& a, const auto& b) {
        if (idle(a) != idle(b)) return idle(a);
        const bool a_fit = a && a->capacity >= need;
        const bool b_fit = b && b->capacity >= need;
        if (a_fit != b_fit) return a_fit;
        return (a ? a->issued : 0) < (b ? b->issued : 0);
    });
    if (!*it) *it = std::make_shared<FreezeSlot>();
    std::shared_ptr<FreezeSlot>* chosen = &*it;
    if ((*chosen)->worker.joinable()) (*chosen)->worker.join();
    const auto fallback = [&]() {
        if (!impl_->warned) {
            std::fprintf(stderr, "xestrata: checkpoint staging is unavailable; saving synchronously\n");
            impl_->warned = true;
        }
        return sync_save();
    };
    if ((*chosen)->capacity < need) {
        // Leave room for the runtime's headroom (capped at 256 MiB so large-VRAM cards running close to full
        // expert-cache capacity still stage asynchronously). If a second slot does not fit, reuse the already
        // allocated slot instead of falling back to blocking pageable D2H copies.
        auto& other = impl_->slots[(size_t) (it - impl_->slots.begin()) ^ 1u];
        size_t free = 0, total = 0;
        const bool have_info = gpu::mem_info(&free, &total) && need <= max_alloc_bytes();
        const size_t headroom = std::min<size_t>(total / 32, 256u << 20);
        const bool can_alloc = have_info && headroom <= free && need <= free - headroom;
        if (!can_alloc) {
            if (other && other->capacity >= need) {
                chosen = &other;
                if ((*chosen)->worker.joinable()) (*chosen)->worker.join();
            } else {
                return fallback();
            }
        } else {
            (*chosen)->tag = 0;
            gpu::free((*chosen)->stage);
            (*chosen)->stage = nullptr;
            (*chosen)->capacity = 0;
            if (!gpu::alloc_device(&(*chosen)->stage, need)) {
                if (other && other->capacity >= need) {
                    chosen = &other;
                    if ((*chosen)->worker.joinable()) (*chosen)->worker.join();
                } else {
                    return fallback();
                }
            } else {
                (*chosen)->capacity = need;
            }
        }
    }
    FreezeSlot& slot = **chosen;
    if (slot.copy == nullptr) slot.copy = gpu::stream_create_copy();
    if (slot.copy == nullptr || (slot.frozen == nullptr && !gpu::event_create(&slot.frozen)) ||
        (slot.bounce == nullptr && !gpu::alloc_host(&slot.bounce, kCopyPiece))) return fallback();
    if (slot.compute != nullptr && slot.compute != cs && !gpu::stream_sync(slot.compute)) return fail(gpu::last_error());
    slot.tag = 0;
    slot.compute = cs;
    for (size_t i = 0; i < rec.reads.size(); ++i) {
        const StateSpan& p = rec.reads[i].span;
        if (p.host_mem && p.bytes != 0) {
            rec.parts[i].resize(p.bytes);
            std::memcpy(rec.parts[i].data(), p.dev, p.bytes);
        }
    }
    for (const D2D& c : copies) {
        if (!gpu::copy_async(slot.stage + c.offset, c.src, c.bytes, cs)) {
            const std::string error = gpu::last_error();
            gpu::stream_sync(cs);
            return fail(error);
        }
    }
    if (!gpu::event_record(slot.frozen, cs)) {
        const std::string error = gpu::last_error();
        gpu::stream_sync(cs);
        return fail(error);
    }
    slot.tag = slot.issued = ++impl_->sequence;
    rec.tag = slot.tag;
    rec.slot = *chosen;
    slot.record = h.rec_;
    rec.publish(FreezeState::FrozenInVram);
    auto run = [record = h.rec_, &slot, device = impl_->device]() {
        const OnDevice on_worker(device);
        auto pull = [&](const uint8_t* src, uint8_t* dst, size_t n) {
            for (size_t off = 0; off < n;) {
                if (record->state.load() == FreezeState::Discarded) return false;
                const size_t piece = std::min(kCopyPiece, n - off);
                if (!gpu::copy_async(slot.bounce, src + off, piece, slot.copy) || !gpu::stream_sync(slot.copy)) {
                    record->error = gpu::last_error();
                    return false;
                }
                std::memcpy(dst + off, slot.bounce, piece);
                off += piece;
            }
            return true;
        };
        bool ok = false;
        try {
            ok = gpu::stream_wait_event(slot.copy, slot.frozen);
            if (!ok) record->error = gpu::last_error();
            for (size_t i = 0; ok && i < record->reads.size(); ++i) {
                const auto& r = record->reads[i];
                if (r.span.host_mem || r.span.bytes == 0) continue;
                auto& part = record->parts[i];
                part.resize(r.span.bytes);
                if (r.direct != 0) ok = pull(static_cast<const uint8_t*>(r.span.dev), part.data(), r.direct);
                if (ok && r.direct < r.span.bytes)
                    ok = pull(slot.stage + r.stage_offset, part.data() + r.direct, r.span.bytes - r.direct);
            }
        } catch (const std::exception& e) {
            ok = false;
            record->error = e.what();
        }
        // Even a discarded copy must release both the recorded event and its source before reuse.
        const bool copy_done = gpu::stream_sync(slot.copy);
        const bool freeze_done = gpu::event_sync(slot.frozen);
        if (!copy_done || !freeze_done) {
            ok = false;
            record->error = gpu::last_error();
        }
        record->publish(ok ? FreezeState::ReadyHost : FreezeState::Failed);
        record->worker_done.store(true);
    };
    try { slot.worker = std::thread(run); }
    catch (const std::system_error&) { run(); }
    return h;
}

bool StateFreezePool::barrier_before_kv_mutate(uint64_t kv_gen, std::string& err) {
    bool ok = true;
    for (auto& s : impl_->slots) {
        if (!s || !s->record || s->record->kv_gen != kv_gen || kv_gen == 0) continue;
        if (s->worker.joinable()) s->worker.join();
        if (s->record->state.load() == FreezeState::Failed) {
            err = s->record->error;
            ok = false;
        }
        s->record->kv_gen = 0;
        s->tag = 0;   // the record never had a complete VRAM image
    }
    return ok;
}

void StateFreezePool::cancel_and_join_all() noexcept {
    for (auto& s : impl_->slots) {
        if (!s || !s->record || !pending(s->record->state.load())) continue;
        s->record->state.store(FreezeState::Discarded);
        s->record->state.notify_all();
    }
    for (auto& s : impl_->slots) {
        if (s && s->worker.joinable()) s->worker.join();
        if (s && s->record && s->record->state.load() == FreezeState::Discarded) s->tag = 0;
    }
}

size_t StateFreezePool::release_idle_vram() noexcept {
    const OnDevice on(impl_->device);
    size_t released = 0;
    for (auto& s : impl_->slots) {
        if (!s || (s->record && !s->record->worker_done.load())) continue;
        if (s->worker.joinable()) s->worker.join();
        s->tag = 0;
        gpu::free(s->stage);
        s->stage = nullptr;
        released += std::exchange(s->capacity, 0);
    }
    return released;
}

}  // namespace strata::core

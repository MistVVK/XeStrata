// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include "strata/core/gpu.hpp"
#include "strata/core/runtime.hpp"
#include "strata/core/vram_budget.hpp"
#include "strata/kernels/kv_i4r.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/platform/env.hpp"

#include <cstdio>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace strata::prefill {

inline kernels::QsaAttnPools pools_of(const kernels::KvHostPools& h, const int32_t* table) {
    kernels::QsaAttnPools p;
    p.k_pool = h.k_pool; p.v_pool = h.v_pool; p.k_q = h.k_q; p.v_q = h.v_q; p.k_scale = h.k_scale; p.v_scale = h.v_scale;
    p.k_q4 = h.k_q4; p.v_q4 = h.v_q4;
    p.k_i4r = h.k_i4r; p.v_i4r = h.v_i4r; p.i4r_bits = h.i4r_bits;
    p.page_table = table;
    return p;
}

// The borrowed first plane stays in the caller's arena. The optional plane and both queues are drained before
// returning the loan, including on cancellation or failure. Only the host's prior cells are copied ahead.
class KvStagePrefetch {
public:
    KvStagePrefetch(gpu::Stream cs, const kernels::QsaShapes& shape, int64_t pages,
                    const kernels::KvHostPools& first, const int32_t* table)
        : cs_(cs), shape_(shape), pages_(pages), planes_{first, {}}, table_(table) {}
    ~KvStagePrefetch() { close(); }
    KvStagePrefetch(const KvStagePrefetch&) = delete;
    KvStagePrefetch& operator=(const KvStagePrefetch&) = delete;

    // Across a chunk boundary the previous sweep may still be writing the next layer's host mirror.
    void begin_sweep() {
        if (copy_ && pending_) {
            check(gpu::stream_wait_event(cs_, ready_[queued_]));
            pending_ = nullptr;
        }
        epoch_needed_ = true;
        if (copy_) fence_host();
    }

    const kernels::KvHostPools& stage(const kernels::KvHostPools& host, int fmt, int64_t blocks,
                                      const kernels::KvHostPools* next, int64_t next_blocks) {
        const bool ahead = next && next != &host && next->present() && next_blocks > 0 && next_blocks <= pages_;
        if (!copy_ && ahead && !attempted_) init(fmt);
        if (!copy_) {
            kernels::kv_stage_from_host(pools_of(planes_[0], table_), host, fmt, blocks, shape_, cs_);
            return planes_[0];
        }
        if (current_ >= 0) {
            check(gpu::event_record(used_[current_], cs_));
            was_used_[current_] = true;
        }
        int h = current_ < 0 || fmt != fmt_ ? 0 : current_;
        const bool matched = pending_ == &host && pending_blocks_ == blocks && fmt_ == fmt;
        if (pending_) {
            // On an unexpected schedule wait even for an unconsumed copy before reusing either plane.
            check(gpu::stream_wait_event(cs_, ready_[queued_]));
            if (matched) h = queued_;
            else {
                check(gpu::event_record(used_[queued_], cs_));
                was_used_[queued_] = true;
            }
            pending_ = nullptr;
        }
        if (!matched) kernels::kv_stage_from_host(pools_of(planes_[h], table_), host, fmt, blocks, shape_, cs_);
        current_ = h;
        if (ahead && fmt == fmt_) {
            if (epoch_needed_) fence_host();
            queued_ = h ^ 1;
            if (was_used_[queued_]) check(gpu::stream_wait_event(copy_, used_[queued_]));
            kernels::kv_stage_from_host(pools_of(planes_[queued_], table_), *next, fmt, next_blocks, shape_, copy_);
            check(gpu::event_record(ready_[queued_], copy_));
            pending_ = next;
            pending_blocks_ = next_blocks;
        }
        return planes_[h];
    }

private:
    static void check(bool ok) {
        if (!ok) throw std::runtime_error(std::string("xestrata KV prefetch: ") + gpu::last_error());
    }

    void fence_host() {
        check(gpu::event_record(epoch_, cs_));
        check(gpu::stream_wait_event(copy_, epoch_));
        epoch_needed_ = false;
    }

    size_t layout(void* base, int fmt) {
        using namespace kernels;
        const size_t rows = (size_t) pages_ * shape_.page_size * shape_.n_head_kv;
        const size_t codes = rows * shape_.head_dim;
        size_t bytes = 0;
        auto take = [&](auto*& dst, size_t size_bytes) {
            using T = std::remove_reference_t<decltype(dst)>;
            if (base) dst = reinterpret_cast<T>(static_cast<uint8_t*>(base) + bytes);
            bytes += (size_bytes + 255) & ~size_t{255};
        };
        auto& p = planes_[1];
        if (fmt == kKvI4r || fmt == kKvI6r || fmt == kKvK5v4) {
            p.i4r_bits = fmt == kKvI6r ? 6 : fmt == kKvK5v4 ? 5 : 4;
            take(p.k_i4r, rows * kv_i4r_plane_bytes_per_head((int) shape_.head_dim, p.i4r_bits, false));
            take(p.v_i4r, rows * kv_i4r_plane_bytes_per_head((int) shape_.head_dim, p.i4r_bits, true));
        } else if (fmt == kKvQ4) {
            const size_t n = rows * kv_q4_bytes_per_head((int) shape_.head_dim);
            take(p.k_q4, n); take(p.v_q4, n);
        } else if (fmt == kKvInt8 || fmt == kKvHybrid) {
            const size_t scales = rows * (shape_.head_dim / KV_Q8_GROUP) * sizeof(uint16_t);
            take(p.k_q, codes); take(p.k_scale, scales);
            if (fmt == kKvHybrid) take(p.v_q4, rows * kv_q4_bytes_per_head((int) shape_.head_dim));
            else { take(p.v_q, codes); take(p.v_scale, scales); }
        } else {
            take(p.k_pool, codes * sizeof(uint16_t)); take(p.v_pool, codes * sizeof(uint16_t));
        }
        return bytes;
    }

    void init(int fmt) {
        attempted_ = true;
        static const bool enabled = strata::env_auto("KV_PREFETCH_ASYNC") != 0;
        if (!enabled || !cs_ || !planes_[0].present() || gpu::is_capturing(cs_)) return;
        try {
            auto& budget = core::PrefillVramBudget::for_stream(cs_);
            const auto bytes = layout(nullptr, fmt);
            const auto grant = budget.acquire(core::BudgetSlot::KvStageDoubleBuf, bytes, bytes, 256, cs_);
            if (!grant.ok()) return;
            budget_ = &budget;
            layout(grant.ptr, fmt);
            auto& rt = core::Runtime::of_queue(*static_cast<sycl::queue*>(cs_));
            copy_ = rt.create_copy_stream();
            if (!copy_) { close(); return; }
            check(gpu::event_create(&epoch_));
            for (int h = 0; h < 2; ++h) {
                check(gpu::event_create(&ready_[h]));
                check(gpu::event_create(&used_[h]));
            }
            fmt_ = fmt;
        } catch (const std::exception&) {
            close();  // Optional allocation or queue setup failed before the first cross-stream submission.
        }
    }

    static bool drain(gpu::Stream stream) noexcept {
        if (gpu::stream_sync(stream)) return true;
        // A failed barrier submission is not proof that the queue is drained.
        try { static_cast<sycl::queue*>(stream)->wait(); return true; }
        catch (const sycl::exception&) { return false; }
    }

    void close() noexcept {
        bool drained = true;
        if (copy_) {
            const bool cs_done = drain(cs_);
            const bool copy_done = drain(copy_);
            drained = cs_done && copy_done;
            if (copy_done) gpu::stream_destroy(copy_);
            copy_ = nullptr;
        }
        for (auto*& e : ready_) { gpu::event_destroy(e); e = nullptr; }
        for (auto*& e : used_) { gpu::event_destroy(e); e = nullptr; }
        gpu::event_destroy(epoch_);
        epoch_ = nullptr;
        if (budget_) {
            if (drained) budget_->release(core::BudgetSlot::KvStageDoubleBuf, cs_);
            else std::fputs("xestrata KV prefetch: could not drain both queues; retaining the staging plane\n", stderr);
            budget_ = nullptr;
        }
    }

    gpu::Stream cs_, copy_ = nullptr;
    kernels::QsaShapes shape_;
    int64_t pages_;
    kernels::KvHostPools planes_[2];
    const int32_t* table_;
    core::PrefillVramBudget* budget_ = nullptr;
    gpu::Event *epoch_ = nullptr, *ready_[2] = {}, *used_[2] = {};
    bool attempted_ = false, epoch_needed_ = true, was_used_[2] = {};
    int fmt_ = -1, current_ = -1, queued_ = -1;
    const kernels::KvHostPools* pending_ = nullptr;
    int64_t pending_blocks_ = 0;
};

}  // namespace strata::prefill

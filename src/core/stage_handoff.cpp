// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/core/stage_handoff.cpp - see include/strata/core/stage_handoff.hpp.
#include "strata/core/stage_handoff.hpp"
#include "strata/core/device.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/runtime.hpp"
#include "strata/platform/env.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace strata::core {

namespace {

bool trace_handoff() {
    static const bool on = strata::env_auto("TRACE_HANDOFF") == 1;
    return on;
}

double elapsed_ms(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

bool device_is_integrated(int dev) {
    if (dev < 0 || dev >= Runtime::count()) return false;
    return integrated_gpu(Runtime::at(dev).device());
}

}  // namespace

HandoffCodec resolve_handoff_codec(bool auto_allow_bf16) {
    const int env = strata::env_auto("HANDOFF_BF16");
    if (env == 0) return HandoffCodec::Fp32;
    if (env == 1) return HandoffCodec::Bf16;
    return auto_allow_bf16 ? HandoffCodec::Bf16 : HandoffCodec::Fp32;
}

bool resolve_handoff_pipe(int64_t rows, const char* env_raw, HandoffPipePlan& out, std::string& err,
                          bool auto_allow_pipe) {
    out = HandoffPipePlan{};
    out.wave_size = StageHandoff::kMaxSlots;
    if (rows < 0) {
        err = "resolve_handoff_pipe: negative rows (" + std::to_string(rows) + ")";
        return false;
    }
    if (rows == 0) {
        out.pieces = 0;
        return true;
    }

    std::string raw;
    if (env_raw != nullptr) {
        const char* b = env_raw;
        while (*b != '\0' && std::isspace(static_cast<unsigned char>(*b))) ++b;
        const char* e = b + std::strlen(b);
        while (e > b && std::isspace(static_cast<unsigned char>(*(e - 1)))) --e;
        raw.assign(b, e);
    }

    auto ci_eq = [](const std::string& a, const char* lit) {
        size_t i = 0;
        for (; lit[i] != '\0'; ++i) {
            if (i >= a.size()) return false;
            if (std::tolower(static_cast<unsigned char>(a[i])) !=
                std::tolower(static_cast<unsigned char>(lit[i]))) {
                return false;
            }
        }
        return i == a.size();
    };

    int64_t requested = 1;
    if (raw.empty() || ci_eq(raw, "auto")) {
        if (!auto_allow_pipe || rows < 64) {
            requested = 1;
        } else if (rows < 512) {
            requested = 4;
        } else {
            requested = StageHandoff::kMaxSlots;
        }
    } else {
        int64_t parsed = 0;
        const char* first = raw.data();
        const char* last = raw.data() + raw.size();
        const auto res = std::from_chars(first, last, parsed);
        if (res.ec != std::errc{} || res.ptr != last || parsed < 0) {
            err = "resolve_handoff_pipe: invalid XESTRATA_HANDOFF_PIPE value '" + raw + "'";
            return false;
        }
        if (parsed == 0 || parsed == 1) {
            requested = 1;
        } else if (parsed <= 16) {
            requested = parsed;
        } else {
            requested = 16;
            out.saturated_from_legacy = true;
        }
    }

    const int64_t pieces = std::min<int64_t>(requested, rows);
    out.pieces = pieces;
    out.ranges.reserve(static_cast<size_t>(pieces));
    const int64_t q = rows / pieces;
    const int64_t r = rows % pieces;
    for (int64_t i = 0; i < pieces; ++i) {
        const int64_t begin = i * q + std::min<int64_t>(i, r);
        const int64_t len = q + (i < r ? 1 : 0);
        out.ranges.push_back(HandoffPiece{begin, len});
    }
    return true;
}

bool StageHandoff::checked_wire_bytes(const HandoffSpec& spec, size_t& bytes) {
    if (spec.max_rows <= 0 || spec.row_stride_bytes == 0) return false;
    return checked_mul_size((size_t) spec.max_rows, spec.row_stride_bytes, bytes);
}

bool select_transport(int src_dev, int dst_dev, size_t probe_bytes, TransportSelection& out, std::string& err) {
    out = TransportSelection{};
    if (src_dev < 0 || dst_dev < 0 || src_dev >= Runtime::count() || dst_dev >= Runtime::count()) {
        err = "select_transport: invalid device ordinals (" + std::to_string(src_dev) + ", " +
              std::to_string(dst_dev) + ")";
        return false;
    }

    // 0. split_same (src == dst): SameDevice with zero registration and zero peer queries/attempts.
    if (src_dev == dst_dev) {
        out.kind = TransportKind::SameDevice;
        out.reason = "same_device";
        return true;
    }

    // 1. Explicit disable (XESTRATA_SHARED_PINNED=0 or XESTRATA_TP2_PEER=0) or integrated GPU -> DualStaging.
    if (!shared_pinned_on()) {
        out.kind = TransportKind::DualStaging;
        out.reason = "disabled_by_env";
        return true;
    }
    if (device_is_integrated(src_dev) || device_is_integrated(dst_dev)) {
        out.kind = TransportKind::DualStaging;
        out.reason = "integrated_gpu_dual_staging";
        return true;
    }

    const size_t test_bytes = std::clamp<size_t>(probe_bytes, 65536u, 4u << 20);

    // 2. SharedPinned registration check on both devices. Failure falls back immediately with 0 peer attempts.
    SharedPinned probe_shared;
    std::string sp_err;
    if (!probe_shared.alloc(test_bytes, {src_dev, dst_dev}, sp_err)) {
        out.kind = TransportKind::DualStaging;
        out.reason = "shared_pinned_failed: " + sp_err;
        return true;
    }

    // 3. Explicit P2P disable -> SharedPinned DMA.
    if (!p2p_allowed()) {
        std::string rel_err;
        if (!probe_shared.release_checked(rel_err)) {
            err = "select_transport: probe SharedPinned release failed: " + rel_err;
            return false;
        }
        out.kind = TransportKind::SharedPinned;
        out.reason = "p2p_disabled_by_env";
        return true;
    }

    // 4. Peer capability check: same backend, distinct GPUs, bidirectional peer_access.
    if (!gpu::same_backend(src_dev, dst_dev) || !gpu::peer_access(src_dev, dst_dev) ||
        !gpu::peer_access(dst_dev, src_dev)) {
        std::string rel_err;
        if (!probe_shared.release_checked(rel_err)) {
            err = "select_transport: probe SharedPinned release failed: " + rel_err;
            return false;
        }
        out.kind = TransportKind::SharedPinned;
        out.reason = "peer_access_unsupported";
        return true;
    }

    // 5. Bidirectional peer enable + isolated bit-exact check + alternating 5-trial timing vs SharedPinned.
    out.peer_attempts = 1;
    bool en_ab = false, en_ba = false;
    void* d_src = nullptr;
    void* d_dst = nullptr;
    gpu::Stream q_src = nullptr;
    gpu::Stream q_dst = nullptr;
    gpu::Event* ev_src = nullptr;
    gpu::Event* ev_dst = nullptr;

    auto cleanup = [&](bool& fatal_cleanup) {
        if (ev_src != nullptr) gpu::event_destroy(ev_src);
        if (ev_dst != nullptr) gpu::event_destroy(ev_dst);
        if (q_src != nullptr) {
            const OnDevice on(src_dev);
            if (!gpu::stream_sync(q_src)) fatal_cleanup = true;
            gpu::stream_destroy(q_src);
        }
        if (q_dst != nullptr) {
            const OnDevice on(dst_dev);
            if (!gpu::stream_sync(q_dst)) fatal_cleanup = true;
            gpu::stream_destroy(q_dst);
        }
        if (d_src != nullptr) {
            const OnDevice on(src_dev);
            gpu::free(d_src);
        }
        if (d_dst != nullptr) {
            const OnDevice on(dst_dev);
            gpu::free(d_dst);
        }
        if (en_ab) (void) gpu::disable_peer_access(src_dev, dst_dev);
        if (en_ba) (void) gpu::disable_peer_access(dst_dev, src_dev);
        std::string rel_err;
        if (!probe_shared.release_checked(rel_err)) {
            fatal_cleanup = true;
            if (err.empty()) err = "select_transport: SharedPinned release failed: " + rel_err;
        }
    };

    en_ab = gpu::enable_peer_access(src_dev, dst_dev);
    en_ba = en_ab && gpu::enable_peer_access(dst_dev, src_dev);
    if (!en_ab || !en_ba) {
        bool fatal = false;
        cleanup(fatal);
        if (fatal) return false;
        out.kind = TransportKind::SharedPinned;
        out.reason = std::string("enable_peer_access_failed: ") + gpu::last_error();
        return true;
    }

    {
        const OnDevice on(src_dev);
        d_src = gpu::alloc_device(test_bytes);
        q_src = gpu::stream_create();
        (void) gpu::event_create(&ev_src);
    }
    {
        const OnDevice on(dst_dev);
        d_dst = gpu::alloc_device(test_bytes);
        q_dst = gpu::stream_create();
        (void) gpu::event_create(&ev_dst);
    }
    if (!d_src || !d_dst || !q_src || !q_dst || !ev_src || !ev_dst) {
        bool fatal = false;
        cleanup(fatal);
        if (fatal) return false;
        out.kind = TransportKind::SharedPinned;
        out.reason = "probe_alloc_failed";
        return true;
    }

    // Fixed pattern bidirectional bit-exact test.
    std::vector<uint32_t> pat_ab(test_bytes / 4u), pat_ba(test_bytes / 4u), verify_buf(test_bytes / 4u);
    for (size_t i = 0; i < pat_ab.size(); ++i) {
        pat_ab[i] = (uint32_t) (i * 2654435761u ^ 0xa5a55a5au);
        pat_ba[i] = (uint32_t) (i * 2246822519u ^ 0x5a5aa5a5u);
    }

    bool peer_ok = true;
    {
        const OnDevice on(src_dev);
        if (!gpu::copy_async(d_src, pat_ab.data(), test_bytes, q_src) || !gpu::stream_sync(q_src)) peer_ok = false;
    }
    if (peer_ok) {
        const OnDevice on(dst_dev);
        if (!gpu::memset_async(d_dst, 0, test_bytes, q_dst) || !gpu::stream_sync(q_dst)) peer_ok = false;
    }
    if (peer_ok) {
        const OnDevice on(src_dev);
        if (!gpu::copy_peer_async(d_dst, dst_dev, d_src, src_dev, test_bytes, q_src) ||
            !gpu::event_record(ev_src, q_src) || !gpu::event_sync(ev_src)) {
            peer_ok = false;
        }
    }
    if (peer_ok) {
        const OnDevice on(dst_dev);
        if (!gpu::copy_async(verify_buf.data(), d_dst, test_bytes, q_dst) || !gpu::stream_sync(q_dst) ||
            std::memcmp(verify_buf.data(), pat_ab.data(), test_bytes) != 0) {
            peer_ok = false;
        }
    }
    // Reverse direction dst -> src
    if (peer_ok) {
        const OnDevice on(dst_dev);
        if (!gpu::copy_async(d_dst, pat_ba.data(), test_bytes, q_dst) || !gpu::stream_sync(q_dst)) peer_ok = false;
    }
    if (peer_ok) {
        const OnDevice on(src_dev);
        if (!gpu::memset_async(d_src, 0, test_bytes, q_src) || !gpu::stream_sync(q_src)) peer_ok = false;
    }
    if (peer_ok) {
        const OnDevice on(dst_dev);
        if (!gpu::copy_peer_async(d_src, src_dev, d_dst, dst_dev, test_bytes, q_dst) ||
            !gpu::event_record(ev_dst, q_dst) || !gpu::event_sync(ev_dst)) {
            peer_ok = false;
        }
    }
    if (peer_ok) {
        const OnDevice on(src_dev);
        if (!gpu::copy_async(verify_buf.data(), d_src, test_bytes, q_src) || !gpu::stream_sync(q_src) ||
            std::memcmp(verify_buf.data(), pat_ba.data(), test_bytes) != 0) {
            peer_ok = false;
        }
    }

    if (!peer_ok) {
        bool fatal = false;
        cleanup(fatal);
        if (fatal) {
            if (err.empty()) err = "select_transport: probe queue broken during P2P verification";
            return false;
        }
        out.kind = TransportKind::SharedPinned;
        out.reason = "peer_verify_failed";
        return true;
    }

    // Warmup + alternating 5-trial timing on directed edge src -> dst (with full sync on both paths).
    auto run_peer_once = [&]() -> double {
        const auto t0 = std::chrono::steady_clock::now();
        const OnDevice on(src_dev);
        if (!gpu::copy_peer_async(d_dst, dst_dev, d_src, src_dev, test_bytes, q_src) ||
            !gpu::event_record(ev_src, q_src) || !gpu::event_sync(ev_src)) {
            return -1.0;
        }
        return elapsed_ms(t0);
    };
    auto run_shared_once = [&]() -> double {
        const auto t0 = std::chrono::steady_clock::now();
        {
            const OnDevice on(src_dev);
            if (!gpu::copy_async(probe_shared.data(), d_src, test_bytes, q_src) ||
                !gpu::event_record(ev_src, q_src) || !gpu::event_sync(ev_src)) {
                return -1.0;
            }
        }
        {
            const OnDevice on(dst_dev);
            if (!gpu::copy_async(d_dst, probe_shared.data(), test_bytes, q_dst) ||
                !gpu::event_record(ev_dst, q_dst) || !gpu::event_sync(ev_dst)) {
                return -1.0;
            }
        }
        return elapsed_ms(t0);
    };

    if (run_peer_once() < 0.0 || run_shared_once() < 0.0) {
        bool fatal = false;
        cleanup(fatal);
        if (fatal) {
            if (err.empty()) err = "select_transport: probe queue broken during warmup";
            return false;
        }
        out.kind = TransportKind::SharedPinned;
        out.reason = "probe_warmup_failed";
        return true;
    }

    std::vector<double> p2p_samples, sh_samples;
    p2p_samples.reserve(5);
    sh_samples.reserve(5);
    for (int i = 0; i < 5; ++i) {
        const double pm = run_peer_once();
        const double sm = run_shared_once();
        if (pm < 0.0 || sm < 0.0) {
            peer_ok = false;
            break;
        }
        p2p_samples.push_back(pm);
        sh_samples.push_back(sm);
    }

    bool fatal = false;
    cleanup(fatal);
    if (fatal) {
        if (err.empty()) err = "select_transport: probe cleanup failed";
        return false;
    }
    if (!peer_ok || p2p_samples.size() < 5 || sh_samples.size() < 5) {
        out.kind = TransportKind::SharedPinned;
        out.reason = "probe_timing_failed";
        return true;
    }

    std::sort(p2p_samples.begin(), p2p_samples.end());
    std::sort(sh_samples.begin(), sh_samples.end());
    out.p2p_ms = p2p_samples[2];
    out.shared_ms = sh_samples[2];
    if (out.p2p_ms < 0.95 * out.shared_ms) {
        out.kind = TransportKind::Peer;
        out.reason = "peer_faster_by_5pct";
    } else {
        out.kind = TransportKind::SharedPinned;
        out.reason = "shared_pinned_within_5pct";
    }
    return true;
}

StageHandoff::~StageHandoff() { close(); }

void StageHandoff::mark_corrupt(const std::string& why) {
    if (!corrupt_) {
        corrupt_ = true;
        corrupt_err_ = why;
    }
}

bool StageHandoff::init(int src_dev, int dst_dev, const HandoffSpec& spec, std::string& err) {
    std::string close_err;
    if (initialized_ && !close_checked(close_err)) {
        err = "StageHandoff::init: prior close failed: " + close_err;
        return false;
    }
    corrupt_ = false;
    corrupt_err_.clear();

    size_t total_bytes = 0;
    if (!checked_wire_bytes(spec, total_bytes)) {
        err = "StageHandoff::init: invalid or overflowing HandoffSpec dimensions";
        return false;
    }
    TransportSelection sel;
    if (!select_transport(src_dev, dst_dev, total_bytes, sel, err)) {
        return false;
    }

    src_dev_ = src_dev;
    dst_dev_ = dst_dev;
    spec_ = spec;
    sel_ = sel;
    wire_bytes_ = total_bytes;

    // Allocate device wire buffers on each owning device.
    {
        const OnDevice on(src_dev_);
        d_out_ = gpu::alloc_device(wire_bytes_);
    }
    if (d_out_ == nullptr) {
        err = "StageHandoff::init: failed to allocate d_out on GPU " + std::to_string(src_dev_) + ": " +
              gpu::last_error();
        close();
        return false;
    }
    {
        const OnDevice on(dst_dev_);
        d_in_ = gpu::alloc_device(wire_bytes_);
    }
    if (d_in_ == nullptr) {
        err = "StageHandoff::init: failed to allocate d_in on GPU " + std::to_string(dst_dev_) + ": " +
              gpu::last_error();
        close();
        return false;
    }

    // Establish transport backing resources.
    if (sel_.kind == TransportKind::Peer) {
        if (!gpu::enable_peer_access(src_dev_, dst_dev_)) {
            err = "StageHandoff::init: enable_peer_access failed after probe: " + std::string(gpu::last_error());
            close();
            return false;
        }
        peer_held_ = true;
    } else if (sel_.kind == TransportKind::SharedPinned) {
        std::string sp_err;
        if (!shared_.alloc(wire_bytes_, {src_dev_, dst_dev_}, sp_err)) {
            // Safe fallback to DualStaging if runtime allocation fails before start.
            sel_.kind = TransportKind::DualStaging;
            sel_.reason = "runtime_shared_pinned_fallback: " + sp_err;
        }
    }

    if (sel_.kind == TransportKind::DualStaging) {
        {
            const OnDevice on(src_dev_);
            tx_host_ = gpu::alloc_host(wire_bytes_);
        }
        {
            const OnDevice on(dst_dev_);
            rx_host_ = gpu::alloc_host(wire_bytes_);
        }
        if (tx_host_ == nullptr || rx_host_ == nullptr) {
            err = "StageHandoff::init: failed to allocate DualStaging host buffers";
            close();
            return false;
        }
    }

    // Create per-slot reuse events on their owning devices.
    for (int i = 0; i < kMaxSlots; ++i) {
        Slot& sl = slots_[(size_t) i];
        sl = Slot{};
        {
            const OnDevice on(src_dev_);
            if (!gpu::event_create(&sl.tx_read_done)) {
                err = "StageHandoff::init: tx_read_done event_create failed";
                close();
                return false;
            }
        }
        {
            const OnDevice on(dst_dev_);
            if (!gpu::event_create(&sl.rx_landed) || !gpu::event_create(&sl.rx_read_done)) {
                err = "StageHandoff::init: rx event_create failed";
                close();
                return false;
            }
        }
    }

    next_seq_ = 1;
    initialized_ = true;
    std::fprintf(stderr,
                 "xestrata handoff: stage=%d->%d parity=%d gen=%llu dev=%d->%d transport=%s codec=%s "
                 "max_rows=%d stride=%zu wire_bytes=%zu peer_attempts=%d reason=%s\n",
                 spec_.stage, spec_.stage + 1, spec_.parity, (unsigned long long) spec_.generation,
                 src_dev_, dst_dev_, transport_kind_name(sel_.kind), handoff_codec_name(spec_.codec),
                 spec_.max_rows, spec_.row_stride_bytes, wire_bytes_, sel_.peer_attempts, sel_.reason.c_str());
    return true;
}

bool StageHandoff::close_checked(std::string& err) {
    bool all_ok = true;
    auto note_err = [&](const std::string& msg) {
        all_ok = false;
        if (err.empty()) err = msg;
    };

    for (auto& sl : slots_) {
        if (sl.tx_armed && gpu::event_recorded(sl.tx_read_done)) {
            const OnDevice on(src_dev_);
            if (!gpu::event_sync(sl.tx_read_done))
                note_err("StageHandoff::close: tx_read_done sync failed: " + std::string(gpu::last_error()));
        }
        if (sl.rx_landed_armed && gpu::event_recorded(sl.rx_landed)) {
            const OnDevice on(dst_dev_);
            if (!gpu::event_sync(sl.rx_landed))
                note_err("StageHandoff::close: rx_landed sync failed: " + std::string(gpu::last_error()));
        }
        if (sl.rx_read_armed && gpu::event_recorded(sl.rx_read_done)) {
            const OnDevice on(dst_dev_);
            if (!gpu::event_sync(sl.rx_read_done))
                note_err("StageHandoff::close: rx_read_done sync failed: " + std::string(gpu::last_error()));
        }
        if (sl.tx_read_done != nullptr) {
            const OnDevice on(src_dev_);
            gpu::event_destroy(sl.tx_read_done);
        }
        if (sl.rx_landed != nullptr) {
            const OnDevice on(dst_dev_);
            gpu::event_destroy(sl.rx_landed);
        }
        if (sl.rx_read_done != nullptr) {
            const OnDevice on(dst_dev_);
            gpu::event_destroy(sl.rx_read_done);
        }
        sl = Slot{};
    }

    // Only free buffers if all fences completed; otherwise quarantine to avoid UAF on broken queues.
    if (all_ok) {
        if (d_out_ != nullptr) {
            const OnDevice on(src_dev_);
            gpu::free(d_out_);
            d_out_ = nullptr;
        }
        if (d_in_ != nullptr) {
            const OnDevice on(dst_dev_);
            gpu::free(d_in_);
            d_in_ = nullptr;
        }
        if (tx_host_ != nullptr) {
            const OnDevice on(src_dev_);
            gpu::free(tx_host_);
            tx_host_ = nullptr;
        }
        if (rx_host_ != nullptr) {
            const OnDevice on(dst_dev_);
            gpu::free(rx_host_);
            rx_host_ = nullptr;
        }
        if (peer_held_) {
            if (!gpu::disable_peer_access(src_dev_, dst_dev_))
                note_err("StageHandoff::close: disable_peer_access failed: " + std::string(gpu::last_error()));
            peer_held_ = false;
        }
        std::string sp_err;
        if (!shared_.release_checked(sp_err)) note_err("StageHandoff::close: " + sp_err);
    } else {
        corrupt_ = true;
    }

    initialized_ = false;
    wire_bytes_ = 0;
    return all_ok;
}

void StageHandoff::close() {
    std::string ignore;
    (void) close_checked(ignore);
}

bool StageHandoff::validate_range(int row0, int n, size_t& off, size_t& bytes, std::string& err) const {
    if (!initialized_) {
        err = "StageHandoff: link not initialized";
        return false;
    }
    if (corrupt_) {
        err = "StageHandoff: link is corrupt (" + corrupt_err_ + ")";
        return false;
    }
    if (n < 0 || n > spec_.max_rows || row0 < 0 || row0 > spec_.max_rows - n) {
        err = "StageHandoff: row range out of bounds (stage=" + std::to_string(spec_.stage) +
              " row0=" + std::to_string(row0) + " n=" + std::to_string(n) +
              " max_rows=" + std::to_string(spec_.max_rows) + ")";
        return false;
    }
    if (!checked_mul_size((size_t) row0, spec_.row_stride_bytes, off) ||
        !checked_mul_size((size_t) n, spec_.row_stride_bytes, bytes) ||
        off > wire_bytes_ || bytes > wire_bytes_ - off) {
        err = "StageHandoff: byte range overflow";
        return false;
    }
    return true;
}

bool StageHandoff::poll_slot_events(Slot& sl, std::string& err) {
    if (sl.state == TicketState::Isolated) {
        err = "StageHandoff: slot is isolated (" + corrupt_err_ + ")";
        return false;
    }
    if (sl.tx_armed) {
        const OnDevice on(src_dev_);
        const gpu::Status st = gpu::event_status(sl.tx_read_done);
        if (st == gpu::Status::Failed) {
            sl.state = TicketState::Isolated;
            err = "StageHandoff::poll_slot_events: tx_read_done failed: " + std::string(gpu::last_error());
            mark_corrupt(err);
            return false;
        }
        if (st == gpu::Status::Done) sl.tx_armed = false;
    }
    if (sl.rx_landed_armed) {
        const OnDevice on(dst_dev_);
        const gpu::Status st = gpu::event_status(sl.rx_landed);
        if (st == gpu::Status::Failed) {
            sl.state = TicketState::Isolated;
            err = "StageHandoff::poll_slot_events: rx_landed failed: " + std::string(gpu::last_error());
            mark_corrupt(err);
            return false;
        }
        if (st == gpu::Status::Done) sl.rx_landed_armed = false;
    }
    if (sl.rx_read_armed) {
        const OnDevice on(dst_dev_);
        const gpu::Status st = gpu::event_status(sl.rx_read_done);
        if (st == gpu::Status::Failed) {
            sl.state = TicketState::Isolated;
            err = "StageHandoff::poll_slot_events: rx_read_done failed: " + std::string(gpu::last_error());
            mark_corrupt(err);
            return false;
        }
        if (st == gpu::Status::Done) sl.rx_read_armed = false;
    }
    if ((sl.state == TicketState::Reading || sl.state == TicketState::Retired) && !sl.tx_armed &&
        !sl.rx_landed_armed && !sl.rx_read_armed) {
        sl.state = TicketState::Free;
        sl.leg = LegPhase::None;
        sl.row0 = -1;
        sl.n = 0;
        sl.request_id = 0;
        sl.seq = 0;
    }
    return true;
}

bool StageHandoff::poll_retire_all(std::string& err) {
    if (!initialized_) return true;
    if (corrupt_) {
        err = "StageHandoff: link is corrupt (" + corrupt_err_ + ")";
        return false;
    }
    for (auto& sl : slots_) {
        if (!poll_slot_events(sl, err)) return false;
    }
    return true;
}

int StageHandoff::find_active_slot_by_row(int row0) const {
    for (int i = 0; i < kMaxSlots; ++i) {
        const Slot& sl = slots_[static_cast<size_t>(i)];
        if (sl.state != TicketState::Free && sl.state != TicketState::Isolated && sl.row0 == row0) return i;
    }
    return -1;
}

int StageHandoff::find_free_or_matching_slot(int row0, std::string& err) {
    if (!poll_retire_all(err)) return -1;
    const int active = find_active_slot_by_row(row0);
    if (active >= 0) return active;
    for (int i = 0; i < kMaxSlots; ++i) {
        if (slots_[static_cast<size_t>(i)].state == TicketState::Free) return i;
    }
    return -1;
}

bool StageHandoff::reserve_slot(int slot, int row0, int n, uint64_t request_id, bool nonblocking,
                                TicketId& out_ticket, AdvanceStatus& st, std::string& err) {
    st = AdvanceStatus::Error;
    out_ticket = TicketId{};
    if (slot < 0 || slot >= kMaxSlots) {
        err = "StageHandoff::reserve_slot: physical slot out of range (" + std::to_string(slot) + ")";
        return false;
    }
    size_t off = 0, bytes = 0;
    if (!validate_range(row0, n, off, bytes, err)) return false;
    if (!poll_retire_all(err)) return false;

    Slot& sl = slots_[static_cast<size_t>(slot)];
    if (sl.state == TicketState::Reading || sl.state == TicketState::Retired) {
        if (nonblocking) {
            st = AdvanceStatus::Pending;
            return true;
        }
        if (sl.tx_armed) {
            const OnDevice on(src_dev_);
            if (!gpu::event_sync(sl.tx_read_done)) {
                sl.state = TicketState::Isolated;
                err = "StageHandoff::reserve_slot: tx_read_done sync failed: " + std::string(gpu::last_error());
                mark_corrupt(err);
                return false;
            }
            sl.tx_armed = false;
        }
        if (sl.rx_landed_armed) {
            const OnDevice on(dst_dev_);
            if (!gpu::event_sync(sl.rx_landed)) {
                sl.state = TicketState::Isolated;
                err = "StageHandoff::reserve_slot: rx_landed sync failed: " + std::string(gpu::last_error());
                mark_corrupt(err);
                return false;
            }
            sl.rx_landed_armed = false;
        }
        if (sl.rx_read_armed) {
            const OnDevice on(dst_dev_);
            if (!gpu::event_sync(sl.rx_read_done)) {
                sl.state = TicketState::Isolated;
                err = "StageHandoff::reserve_slot: rx_read_done sync failed: " + std::string(gpu::last_error());
                mark_corrupt(err);
                return false;
            }
            sl.rx_read_armed = false;
        }
        if (!poll_slot_events(sl, err)) return false;
    }
    if (sl.state != TicketState::Free) {
        err = "StageHandoff::reserve_slot: physical slot " + std::to_string(slot) +
              " is occupied by unconsumed ticket (stage=" + std::to_string(spec_.stage) +
              ", parity=" + std::to_string(spec_.parity) + ", row0=" + std::to_string(sl.row0) + ")";
        mark_corrupt(err);
        return false;
    }

    // Ensure no overlapping prior tx reader still reads from d_out_[row0, row0 + n).
    if (n > 0) {
        for (int i = 0; i < kMaxSlots; ++i) {
            if (i == slot) continue;
            Slot& other = slots_[static_cast<size_t>(i)];
            if (other.row0 < 0 || other.n <= 0) continue;
            const bool overlap = (other.row0 < row0 + n) && (row0 < other.row0 + other.n);
            if (!overlap) continue;
            if (other.state == TicketState::Packing || other.state == TicketState::InFlight) {
                if (nonblocking) {
                    st = AdvanceStatus::Pending;
                    return true;
                }
                err = "StageHandoff::reserve_slot: overlapping active TX ticket at row0=" +
                      std::to_string(other.row0);
                mark_corrupt(err);
                return false;
            }
            if (!other.tx_armed) continue;
            if (nonblocking) {
                if (!poll_slot_events(other, err)) return false;
                if (other.tx_armed) {
                    st = AdvanceStatus::Pending;
                    return true;
                }
            } else {
                const OnDevice on(src_dev_);
                if (!gpu::event_sync(other.tx_read_done)) {
                    other.state = TicketState::Isolated;
                    err = "StageHandoff::reserve_slot(stage=" + std::to_string(spec_.stage) +
                          ", seq=" + std::to_string(other.seq) + "): tx_read_done sync failed: " +
                          std::string(gpu::last_error());
                    mark_corrupt(err);
                    return false;
                }
                other.tx_armed = false;
                if (!poll_slot_events(other, err)) return false;
            }
        }
    }

    if (next_seq_ == std::numeric_limits<uint64_t>::max()) {
        err = "StageHandoff::reserve_slot: ticket sequence exhausted";
        mark_corrupt(err);
        return false;
    }
    sl.row0 = row0;
    sl.n = n;
    sl.request_id = request_id;
    sl.seq = next_seq_++;
    sl.state = TicketState::Packing;
    sl.leg = LegPhase::None;

    out_ticket.engine_gen = spec_.generation;
    out_ticket.request_id = request_id;
    out_ticket.kind = spec_.kind;
    out_ticket.edge = spec_.stage;
    out_ticket.plane = spec_.parity;
    out_ticket.slot = slot;
    out_ticket.seq = sl.seq;
    st = AdvanceStatus::Ready;
    return true;
}

bool StageHandoff::advance_slot(const TicketId& ticket, gpu::Stream cs_s, gpu::Stream cs_r, bool nonblocking,
                                AdvanceStatus& st, std::string& err) {
    st = AdvanceStatus::Error;
    if (!initialized_) {
        err = "StageHandoff::advance_slot: link not initialized";
        return false;
    }
    if (corrupt_) {
        err = "StageHandoff::advance_slot: link is corrupt (" + corrupt_err_ + ")";
        return false;
    }
    if (ticket.slot < 0 || ticket.slot >= kMaxSlots) {
        err = "StageHandoff::advance_slot: invalid slot";
        return false;
    }
    Slot& sl = slots_[static_cast<size_t>(ticket.slot)];
    if (ticket.engine_gen != spec_.generation || ticket.edge != spec_.stage || ticket.plane != spec_.parity ||
        ticket.kind != spec_.kind || ticket.seq == 0 || sl.seq != ticket.seq ||
        sl.request_id != ticket.request_id) {
        err = "StageHandoff::advance_slot: ticket identity mismatch (slot=" + std::to_string(ticket.slot) + ")";
        mark_corrupt(err);
        return false;
    }
    if (sl.state == TicketState::Landed) {
        st = AdvanceStatus::Ready;
        return true;
    }
    if (sl.state != TicketState::Packing && sl.state != TicketState::InFlight) {
        err = "StageHandoff::advance_slot: invalid slot state for advance";
        mark_corrupt(err);
        return false;
    }

    size_t off = 0, bytes = 0;
    if (!validate_range(sl.row0, sl.n, off, bytes, err)) return false;
    if (sl.n == 0) {
        sl.leg = LegPhase::Complete;
        sl.state = TicketState::Landed;
        st = AdvanceStatus::Ready;
        return true;
    }
    if (!poll_retire_all(err)) return false;

    // Helper: check/wait overlapping active/retiring slots before writing shared host or dst wire surfaces.
    auto check_overlap = [&](bool check_rx_dst, bool check_rx_host, bool check_tx_host, bool& pending_out) -> bool {
        pending_out = false;
        for (int i = 0; i < kMaxSlots; ++i) {
            if (i == ticket.slot) continue;
            Slot& other = slots_[static_cast<size_t>(i)];
            if (other.row0 < 0 || other.n <= 0) continue;
            const bool overlap = (other.row0 < sl.row0 + sl.n) && (sl.row0 < other.row0 + other.n);
            if (!overlap) continue;
            if (check_rx_dst && other.state == TicketState::Landed) {
                if (nonblocking) {
                    pending_out = true;
                    return true;
                }
                err = "StageHandoff::advance_slot: overlapping unconsumed Landed ticket at row0=" +
                      std::to_string(other.row0);
                mark_corrupt(err);
                return false;
            }
            if (check_rx_dst && other.rx_read_armed) {
                if (nonblocking) {
                    if (!poll_slot_events(other, err)) return false;
                    if (other.rx_read_armed) {
                        pending_out = true;
                        return true;
                    }
                } else {
                    const OnDevice on(dst_dev_);
                    if (!gpu::event_sync(other.rx_read_done)) {
                        other.state = TicketState::Isolated;
                        err = "StageHandoff::advance_slot: rx_read_done sync failed: " +
                              std::string(gpu::last_error());
                        mark_corrupt(err);
                        return false;
                    }
                    other.rx_read_armed = false;
                    if (!poll_slot_events(other, err)) return false;
                }
            }
            if (check_rx_host && other.rx_landed_armed) {
                if (nonblocking) {
                    if (!poll_slot_events(other, err)) return false;
                    if (other.rx_landed_armed) {
                        pending_out = true;
                        return true;
                    }
                } else {
                    const OnDevice on(dst_dev_);
                    if (!gpu::event_sync(other.rx_landed)) {
                        other.state = TicketState::Isolated;
                        err = "StageHandoff::advance_slot: rx_landed sync failed: " +
                              std::string(gpu::last_error());
                        mark_corrupt(err);
                        return false;
                    }
                    other.rx_landed_armed = false;
                    if (!poll_slot_events(other, err)) return false;
                }
            }
            if (check_tx_host && other.tx_armed) {
                if (nonblocking) {
                    if (!poll_slot_events(other, err)) return false;
                    if (other.tx_armed) {
                        pending_out = true;
                        return true;
                    }
                } else {
                    const OnDevice on(src_dev_);
                    if (!gpu::event_sync(other.tx_read_done)) {
                        other.state = TicketState::Isolated;
                        err = "StageHandoff::advance_slot: tx_read_done sync failed: " +
                              std::string(gpu::last_error());
                        mark_corrupt(err);
                        return false;
                    }
                    other.tx_armed = false;
                    if (!poll_slot_events(other, err)) return false;
                }
            }
        }
        return true;
    };

    auto poll_or_sync_tx = [&](bool& done_out) -> bool {
        done_out = false;
        const OnDevice on(src_dev_);
        if (nonblocking) {
            const gpu::Status ev_st = gpu::event_status(sl.tx_read_done);
            if (ev_st == gpu::Status::Pending) return true;
            if (ev_st == gpu::Status::Failed) {
                sl.state = TicketState::Isolated;
                err = "StageHandoff::advance_slot: tx_read_done failed: " + std::string(gpu::last_error());
                mark_corrupt(err);
                return false;
            }
            sl.tx_armed = false;
            done_out = true;
            return true;
        }
        if (!gpu::event_sync(sl.tx_read_done)) {
            sl.state = TicketState::Isolated;
            err = "StageHandoff::advance_slot: tx_read_done sync failed: " + std::string(gpu::last_error());
            mark_corrupt(err);
            return false;
        }
        sl.tx_armed = false;
        done_out = true;
        return true;
    };

    uint8_t* d_out_b = static_cast<uint8_t*>(d_out_) + off;
    uint8_t* d_in_b = static_cast<uint8_t*>(d_in_) + off;

    if (sel_.kind == TransportKind::SameDevice || sel_.kind == TransportKind::Peer) {
        if (sl.leg == LegPhase::None) {
            bool pending = false;
            if (!check_overlap(/*rx_dst=*/true, /*rx_host=*/false, /*tx_host=*/false, pending)) return false;
            if (pending) {
                st = AdvanceStatus::Pending;
                return true;
            }
            const OnDevice on(src_dev_);
            const bool copy_ok =
                (sel_.kind == TransportKind::SameDevice)
                    ? gpu::copy_async(d_in_b, d_out_b, bytes, cs_s, "handoff same-dev")
                    : gpu::copy_peer_async(d_in_b, dst_dev_, d_out_b, src_dev_, bytes, cs_s, "handoff peer");
            if (!copy_ok || !gpu::event_record(sl.tx_read_done, cs_s)) {
                sl.state = TicketState::Isolated;
                err = "StageHandoff::advance_slot(" + std::string(transport_kind_name(sel_.kind)) +
                      ", stage=" + std::to_string(spec_.stage) + ", seq=" + std::to_string(sl.seq) +
                      "): " + gpu::last_error();
                mark_corrupt(err);
                return false;
            }
            sl.tx_armed = true;
            sl.leg = LegPhase::TxIssued;
            sl.state = TicketState::InFlight;
        }
        if (sl.leg == LegPhase::TxIssued) {
            bool done = false;
            if (!poll_or_sync_tx(done)) return false;
            if (!done) {
                st = AdvanceStatus::Pending;
                return true;
            }
            sl.leg = LegPhase::Complete;
            sl.state = TicketState::Landed;
        }
    } else {
        uint8_t* tx_b = (sel_.kind == TransportKind::SharedPinned
                             ? reinterpret_cast<uint8_t*>(shared_.data())
                             : static_cast<uint8_t*>(tx_host_)) + off;
        uint8_t* rx_b = (sel_.kind == TransportKind::SharedPinned
                             ? reinterpret_cast<uint8_t*>(shared_.data())
                             : static_cast<uint8_t*>(rx_host_)) + off;

        if (sl.leg == LegPhase::None) {
            bool pending = false;
            const bool shared_host = (sel_.kind == TransportKind::SharedPinned);
            if (!check_overlap(/*rx_dst=*/false, /*rx_host=*/shared_host, /*tx_host=*/true, pending)) return false;
            if (pending) {
                st = AdvanceStatus::Pending;
                return true;
            }
            const OnDevice on(src_dev_);
            if (!gpu::copy_async(tx_b, d_out_b, bytes, cs_s, "handoff d2h") ||
                !gpu::event_record(sl.tx_read_done, cs_s)) {
                sl.state = TicketState::Isolated;
                err = "StageHandoff::advance_slot(D2H, stage=" + std::to_string(spec_.stage) +
                      ", seq=" + std::to_string(sl.seq) + "): " + gpu::last_error();
                mark_corrupt(err);
                return false;
            }
            sl.tx_armed = true;
            sl.leg = LegPhase::TxIssued;
            sl.state = TicketState::InFlight;
        }
        if (sl.leg == LegPhase::TxIssued) {
            bool done = false;
            if (!poll_or_sync_tx(done)) return false;
            if (!done) {
                st = AdvanceStatus::Pending;
                return true;
            }
            sl.leg = LegPhase::HostCopied;
        }
        if (sl.leg == LegPhase::HostCopied) {
            bool pending = false;
            const bool dual_host = (sel_.kind == TransportKind::DualStaging);
            if (!check_overlap(/*rx_dst=*/true, /*rx_host=*/dual_host, /*tx_host=*/false, pending)) return false;
            if (pending) {
                st = AdvanceStatus::Pending;
                return true;
            }
            if (dual_host) std::memcpy(rx_b, tx_b, bytes);
            {
                const OnDevice on(dst_dev_);
                if (!gpu::copy_async(d_in_b, rx_b, bytes, cs_r, "handoff h2d") ||
                    !gpu::event_record(sl.rx_landed, cs_r)) {
                    sl.state = TicketState::Isolated;
                    err = "StageHandoff::advance_slot(H2D, stage=" + std::to_string(spec_.stage) +
                          ", seq=" + std::to_string(sl.seq) + "): " + gpu::last_error();
                    mark_corrupt(err);
                    return false;
                }
                sl.rx_landed_armed = true;
            }
            sl.leg = LegPhase::Complete;
            sl.state = TicketState::Landed;
        }
    }

    if (trace_handoff()) {
        std::fprintf(stderr,
                     "xestrata handoff xfer: stage=%d->%d parity=%d gen=%llu slot=%d row0=%d n=%d bytes=%zu "
                     "seq=%llu mode=%s\n",
                     spec_.stage, spec_.stage + 1, spec_.parity, (unsigned long long) spec_.generation,
                     ticket.slot, sl.row0, sl.n, bytes, (unsigned long long) sl.seq,
                     transport_kind_name(sel_.kind));
    }
    st = AdvanceStatus::Ready;
    return true;
}

bool StageHandoff::mark_slot_rx_read_done(const TicketId& ticket, gpu::Stream cs_r, std::string& err) {
    if (!initialized_) return true;
    if (corrupt_) {
        err = "StageHandoff::mark_slot_rx_read_done: link is corrupt (" + corrupt_err_ + ")";
        return false;
    }
    if (ticket.slot < 0 || ticket.slot >= kMaxSlots) {
        err = "StageHandoff::mark_slot_rx_read_done: invalid slot";
        return false;
    }
    Slot& sl = slots_[static_cast<size_t>(ticket.slot)];
    if (ticket.engine_gen != spec_.generation || ticket.edge != spec_.stage || ticket.plane != spec_.parity ||
        ticket.kind != spec_.kind || ticket.seq == 0 || sl.seq != ticket.seq ||
        sl.request_id != ticket.request_id) {
        err = "StageHandoff::mark_slot_rx_read_done: ticket identity mismatch";
        mark_corrupt(err);
        return false;
    }
    if (sl.state != TicketState::Landed) {
        err = "StageHandoff::mark_slot_rx_read_done: ticket not in Landed state";
        mark_corrupt(err);
        return false;
    }
    {
        const OnDevice on(dst_dev_);
        if (!gpu::event_record(sl.rx_read_done, cs_r)) {
            sl.state = TicketState::Isolated;
            err = "StageHandoff::mark_slot_rx_read_done(stage=" + std::to_string(spec_.stage) +
                  ", seq=" + std::to_string(sl.seq) + "): " + gpu::last_error();
            mark_corrupt(err);
            return false;
        }
    }
    sl.rx_read_armed = true;
    sl.state = TicketState::Reading;
    return poll_slot_events(sl, err);
}

bool StageHandoff::discard_slot(const TicketId& ticket, std::string& err) {
    if (!initialized_) return true;
    if (corrupt_) {
        err = "StageHandoff::discard_slot: link is corrupt (" + corrupt_err_ + ")";
        return false;
    }
    if (ticket.slot < 0 || ticket.slot >= kMaxSlots) {
        err = "StageHandoff::discard_slot: invalid slot";
        return false;
    }
    Slot& sl = slots_[static_cast<size_t>(ticket.slot)];
    if (sl.state == TicketState::Free) return true;
    if (ticket.engine_gen != spec_.generation || ticket.edge != spec_.stage || ticket.plane != spec_.parity ||
        ticket.kind != spec_.kind || ticket.seq == 0 || sl.seq != ticket.seq ||
        sl.request_id != ticket.request_id) {
        err = "StageHandoff::discard_slot: ticket identity mismatch";
        mark_corrupt(err);
        return false;
    }
    if (sl.state == TicketState::Isolated) {
        err = "StageHandoff::discard_slot: slot isolated";
        return false;
    }
    if (sl.tx_armed) {
        const OnDevice on(src_dev_);
        if (!gpu::event_sync(sl.tx_read_done)) {
            sl.state = TicketState::Isolated;
            err = "StageHandoff::discard_slot: tx_read_done sync failed: " + std::string(gpu::last_error());
            mark_corrupt(err);
            return false;
        }
        sl.tx_armed = false;
    }
    if (sl.rx_landed_armed) {
        const OnDevice on(dst_dev_);
        if (!gpu::event_sync(sl.rx_landed)) {
            sl.state = TicketState::Isolated;
            err = "StageHandoff::discard_slot: rx_landed sync failed: " + std::string(gpu::last_error());
            mark_corrupt(err);
            return false;
        }
        sl.rx_landed_armed = false;
    }
    if (sl.rx_read_armed) {
        const OnDevice on(dst_dev_);
        if (!gpu::event_sync(sl.rx_read_done)) {
            sl.state = TicketState::Isolated;
            err = "StageHandoff::discard_slot: rx_read_done sync failed: " + std::string(gpu::last_error());
            mark_corrupt(err);
            return false;
        }
        sl.rx_read_armed = false;
    }
    sl.state = TicketState::Free;
    sl.leg = LegPhase::None;
    sl.row0 = -1;
    sl.n = 0;
    sl.request_id = 0;
    sl.seq = 0;
    return true;
}

bool StageHandoff::before_pack(int row0, int n, std::string& err) {
    size_t off = 0, bytes = 0;
    if (!validate_range(row0, n, off, bytes, err)) return false;
    if (n == 0) return true;
    if (!poll_retire_all(err)) return false;

    int idx = find_active_slot_by_row(row0);
    if (idx >= 0) {
        const Slot& existing = slots_[static_cast<size_t>(idx)];
        if (existing.state == TicketState::Packing && existing.n == n) return true;
        if (existing.state == TicketState::Landed || existing.state == TicketState::InFlight) {
            err = "StageHandoff::before_pack: unconsumed ticket at row0=" + std::to_string(row0) +
                  " (stage=" + std::to_string(spec_.stage) + ", parity=" + std::to_string(spec_.parity) + ")";
            mark_corrupt(err);
            return false;
        }
        // Reading or Retired with same row0: reserve_slot (blocking) will sync and reclaim it.
    } else {
        for (int i = 0; i < kMaxSlots; ++i) {
            if (slots_[static_cast<size_t>(i)].state == TicketState::Free) {
                idx = i;
                break;
            }
        }
        if (idx < 0) {
            // Reclaim the oldest Reading/Retired physical slot so variable row0 never overflows kMaxSlots.
            uint64_t best_seq = std::numeric_limits<uint64_t>::max();
            for (int i = 0; i < kMaxSlots; ++i) {
                const Slot& sl = slots_[static_cast<size_t>(i)];
                if ((sl.state == TicketState::Reading || sl.state == TicketState::Retired) && sl.seq < best_seq) {
                    best_seq = sl.seq;
                    idx = i;
                }
            }
        }
        if (idx < 0) {
            err = "StageHandoff::before_pack: all " + std::to_string(kMaxSlots) + " physical slots active";
            mark_corrupt(err);
            return false;
        }
    }

    TicketId ticket{};
    AdvanceStatus st = AdvanceStatus::Error;
    return reserve_slot(idx, row0, n, /*request_id=*/0, /*nonblocking=*/false, ticket, st, err) &&
           st == AdvanceStatus::Ready;
}

bool StageHandoff::transfer_rows(int row0, int n, gpu::Stream cs_s, gpu::Stream cs_r, bool nonblocking,
                                 int& status_out, std::string& err) {
    status_out = -1;
    size_t off = 0, bytes = 0;
    if (!validate_range(row0, n, off, bytes, err)) return false;
    if (n == 0) {
        status_out = 1;
        return true;
    }
    if (!poll_retire_all(err)) return false;

    int idx = -1;
    for (int i = 0; i < kMaxSlots; ++i) {
        const Slot& sl = slots_[static_cast<size_t>(i)];
        if (sl.row0 == row0 && (sl.state == TicketState::Packing || sl.state == TicketState::InFlight)) {
            idx = i;
            break;
        }
    }
    if (idx < 0) {
        // Check for unconsumed Landed ticket at the same row0.
        for (int i = 0; i < kMaxSlots; ++i) {
            const Slot& sl = slots_[static_cast<size_t>(i)];
            if (sl.row0 == row0 && sl.state == TicketState::Landed) {
                err = "StageHandoff::transfer_rows: previous ticket not yet consumed (stage=" +
                      std::to_string(spec_.stage) + " row0=" + std::to_string(row0) + ")";
                mark_corrupt(err);
                return false;
            }
        }
        // Reserve a free physical slot on demand (e.g. if caller did not call before_pack).
        for (int i = 0; i < kMaxSlots; ++i) {
            if (slots_[static_cast<size_t>(i)].state == TicketState::Free) {
                idx = i;
                break;
            }
        }
        if (idx < 0) {
            uint64_t best_seq = std::numeric_limits<uint64_t>::max();
            for (int i = 0; i < kMaxSlots; ++i) {
                const Slot& sl = slots_[static_cast<size_t>(i)];
                if ((sl.state == TicketState::Reading || sl.state == TicketState::Retired) && sl.seq < best_seq) {
                    best_seq = sl.seq;
                    idx = i;
                }
            }
        }
        if (idx < 0) {
            if (nonblocking) {
                status_out = 0;
                return true;
            }
            err = "StageHandoff::transfer_rows: no available physical slot";
            mark_corrupt(err);
            return false;
        }
        TicketId reserved{};
        AdvanceStatus rst = AdvanceStatus::Error;
        if (!reserve_slot(idx, row0, n, /*request_id=*/0, nonblocking, reserved, rst, err)) return false;
        if (rst == AdvanceStatus::Pending) {
            status_out = 0;
            return true;
        }
    }

    const Slot& sl = slots_[static_cast<size_t>(idx)];
    TicketId ticket{};
    ticket.engine_gen = spec_.generation;
    ticket.request_id = sl.request_id;
    ticket.kind = spec_.kind;
    ticket.edge = spec_.stage;
    ticket.plane = spec_.parity;
    ticket.slot = idx;
    ticket.seq = sl.seq;

    AdvanceStatus st = AdvanceStatus::Error;
    if (!advance_slot(ticket, cs_s, cs_r, nonblocking, st, err)) return false;
    status_out = (st == AdvanceStatus::Ready) ? 1 : 0;
    return true;
}

bool StageHandoff::mark_rx_read_done(int row0, gpu::Stream cs_r, std::string& err) {
    if (!initialized_) return true;
    if (corrupt_) {
        err = "StageHandoff::mark_rx_read_done: link is corrupt (" + corrupt_err_ + ")";
        return false;
    }
    if (!poll_retire_all(err)) return false;
    for (int i = 0; i < kMaxSlots; ++i) {
        const Slot& sl = slots_[static_cast<size_t>(i)];
        if (sl.row0 == row0 && sl.state == TicketState::Landed) {
            TicketId ticket{};
            ticket.engine_gen = spec_.generation;
            ticket.request_id = sl.request_id;
            ticket.kind = spec_.kind;
            ticket.edge = spec_.stage;
            ticket.plane = spec_.parity;
            ticket.slot = i;
            ticket.seq = sl.seq;
            return mark_slot_rx_read_done(ticket, cs_r, err);
        }
    }
    return true;
}

bool StageHandoff::reset_after_drain(std::string& err) {
    if (!initialized_) return true;
    if (corrupt_) {
        err = "StageHandoff::reset_after_drain: link is corrupt (" + corrupt_err_ + ")";
        return false;
    }
    for (auto& sl : slots_) {
        if (sl.state == TicketState::Isolated) {
            err = "StageHandoff::reset_after_drain: isolated slot present";
            mark_corrupt(err);
            return false;
        }
        if (sl.tx_armed && gpu::event_recorded(sl.tx_read_done)) {
            const OnDevice on(src_dev_);
            if (!gpu::event_sync(sl.tx_read_done)) {
                sl.state = TicketState::Isolated;
                err = "StageHandoff::reset_after_drain: tx_read_done sync failed: " +
                      std::string(gpu::last_error());
                mark_corrupt(err);
                return false;
            }
        }
        if (sl.rx_landed_armed && gpu::event_recorded(sl.rx_landed)) {
            const OnDevice on(dst_dev_);
            if (!gpu::event_sync(sl.rx_landed)) {
                sl.state = TicketState::Isolated;
                err = "StageHandoff::reset_after_drain: rx_landed sync failed: " +
                      std::string(gpu::last_error());
                mark_corrupt(err);
                return false;
            }
        }
        if (sl.rx_read_armed && gpu::event_recorded(sl.rx_read_done)) {
            const OnDevice on(dst_dev_);
            if (!gpu::event_sync(sl.rx_read_done)) {
                sl.state = TicketState::Isolated;
                err = "StageHandoff::reset_after_drain: rx_read_done sync failed: " +
                      std::string(gpu::last_error());
                mark_corrupt(err);
                return false;
            }
        }
        sl.tx_armed = false;
        sl.rx_landed_armed = false;
        sl.rx_read_armed = false;
        sl.state = TicketState::Free;
        sl.leg = LegPhase::None;
        sl.row0 = -1;
        sl.n = 0;
        sl.request_id = 0;
        sl.seq = 0;
    }
    return true;
}

}  // namespace strata::core

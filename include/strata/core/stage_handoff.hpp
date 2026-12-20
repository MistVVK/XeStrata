// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/core/stage_handoff.hpp - Stage-to-stage boundary transport selection, physical 0..7 slot
// ticket ring, nonblocking leg-by-leg advancement, and XESTRATA_HANDOFF_PIPE wave resolution (v2 §3.1, B03, B04, m02).
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "strata/core/gpu.hpp"
#include "strata/core/peer_link.hpp"

namespace strata::core {

enum class TransportKind { SameDevice, DualStaging, SharedPinned, Peer };
enum class HandoffCodec { Fp32, Bf16 };
enum class HandoffKind : uint8_t { Prompt = 0, Window = 1, Batch = 2 };

inline const char* transport_kind_name(TransportKind k) {
    switch (k) {
        case TransportKind::SameDevice: return "SameDevice";
        case TransportKind::DualStaging: return "DualStaging";
        case TransportKind::SharedPinned: return "SharedPinned";
        case TransportKind::Peer: return "Peer";
    }
    return "Unknown";
}

inline const char* handoff_codec_name(HandoffCodec c) {
    return c == HandoffCodec::Bf16 ? "bf16" : "fp32";
}

/// Immutable specification binding stage (s, p, g) -> (s+1, p, g).
struct HandoffSpec {
    int stage = 0;
    int parity = 0;
    uint64_t generation = 0;
    HandoffKind kind = HandoffKind::Window;
    HandoffCodec codec = HandoffCodec::Fp32;
    size_t row_stride_bytes = 0;
    int max_rows = 0;
};

struct TransportSelection {
    TransportKind kind = TransportKind::DualStaging;
    double shared_ms = 0.0;
    double p2p_ms = 0.0;
    int peer_attempts = 0;
    std::string reason;
};

struct TicketId {
    uint64_t engine_gen = 0;
    uint64_t request_id = 0;
    HandoffKind kind = HandoffKind::Window;
    int edge = 0;
    int plane = 0;
    int slot = -1;
    uint64_t seq = 0;
};

enum class AdvanceStatus : int {
    Error = -1,
    Pending = 0,
    Ready = 1,
};

struct HandoffPiece {
    int64_t begin = 0;
    int64_t len = 0;
};

struct HandoffPipePlan {
    int64_t pieces = 0;
    int wave_size = 8;
    std::vector<HandoffPiece> ranges;
    bool saturated_from_legacy = false;
};

/// Resolves XESTRATA_HANDOFF_BF16 (0 forces FP32, 1 forces BF16, unset/auto defaults to FP32 until calibrated).
HandoffCodec resolve_handoff_codec(bool auto_allow_bf16 = false);

/// Resolves XESTRATA_HANDOFF_PIPE (unset/"auto": <64->1, 64..511->4, 512+->8; "0"/"1"->1; "2".."8"->fixed;
/// legacy "9".."16"->logical pieces wave-split across physical slots 0..7; >16 saturates to 16; invalid fails).
bool resolve_handoff_pipe(int64_t rows, const char* env_raw, HandoffPipePlan& out, std::string& err,
                          bool auto_allow_pipe = true);

/// Checked integer multiplication for byte extents (false on overflow).
inline bool checked_mul_size(size_t a, size_t b, size_t& out) {
    if (a != 0 && b > SIZE_MAX / a) return false;
    out = a * b;
    return true;
}

/// Single transport selector shared by probe and runtime creation (v5 §2.1.1).
bool select_transport(int src_dev, int dst_dev, size_t probe_bytes, TransportSelection& out, std::string& err);

/// Per-(kind, stage, parity) handoff link owning device wire surfaces, staging/shared host memory, peer refcount,
/// and physical 0..7 slot ring state machine (`Free -> Packing -> InFlight -> Landed -> Reading -> Retired / Isolated`).
class StageHandoff {
public:
    static constexpr int kMaxSlots = 8;

    enum class TicketState : uint8_t {
        Free = 0,
        Packing = 1,
        InFlight = 2,
        Landed = 3,
        Reading = 4,
        Retired = 5,
        Isolated = 6,
    };

    StageHandoff() = default;
    ~StageHandoff();
    StageHandoff(const StageHandoff&) = delete;
    StageHandoff& operator=(const StageHandoff&) = delete;

    bool init(int src_dev, int dst_dev, const HandoffSpec& spec, std::string& err);
    bool close_checked(std::string& err);
    void close();

    const HandoffSpec& spec() const { return spec_; }
    TransportKind transport() const { return sel_.kind; }
    const TransportSelection& selection() const { return sel_; }
    int src_device() const { return src_dev_; }
    int dst_device() const { return dst_dev_; }
    bool initialized() const { return initialized_; }
    bool corrupt() const { return corrupt_; }
    void mark_corrupt(const std::string& why);

    /// Device wire surfaces owned on src_dev_ and dst_dev_ respectively (never cross-device or host-captured).
    void* d_out() const { return d_out_; }
    void* d_in() const { return d_in_; }
    size_t wire_bytes() const { return wire_bytes_; }

    /// Physical-slot nonblocking Ticket API (v2 §3.1, B03, B04).
    /// Polls retired slots and attempts to reserve physical `slot` (0..7) for `[row0, row0 + n)`.
    bool reserve_slot(int slot, int row0, int n, uint64_t request_id, bool nonblocking, TicketId& out_ticket,
                      AdvanceStatus& st, std::string& err);

    /// Advances an active ticket one leg at a time without blocking when `nonblocking == true`.
    bool advance_slot(const TicketId& ticket, gpu::Stream cs_s, gpu::Stream cs_r, bool nonblocking,
                      AdvanceStatus& st, std::string& err);

    /// Called by receiver right after submitting unpack on `cs_r`: transitions `Landed -> Reading`.
    bool mark_slot_rx_read_done(const TicketId& ticket, gpu::Stream cs_r, std::string& err);

    /// Safely retires an unconsumed ticket (recovers any issued leg before releasing slot; marks Isolated on failure).
    bool discard_slot(const TicketId& ticket, std::string& err);

    /// Polls all Reading/Retired slots and releases those whose GPU events have completed.
    bool poll_retire_all(std::string& err);

    // ---- Compatibility wrappers over the physical 0..7 slot state machine (Window / --batch-groups) ----
    bool before_pack(int row0, int n, std::string& err);
    bool transfer_rows(int row0, int n, gpu::Stream cs_s, gpu::Stream cs_r, bool nonblocking,
                       int& status_out, std::string& err);
    bool mark_rx_read_done(int row0, gpu::Stream cs_r, std::string& err);
    bool reset_after_drain(std::string& err);

    static bool checked_wire_bytes(const HandoffSpec& spec, size_t& bytes);

private:
    enum class LegPhase : uint8_t {
        None = 0,
        TxIssued = 1,
        HostCopied = 2,
        RxIssued = 3,
        Complete = 4,
    };

    struct Slot {
        int row0 = -1;
        int n = 0;
        uint64_t request_id = 0;
        uint64_t seq = 0;
        TicketState state = TicketState::Free;
        LegPhase leg = LegPhase::None;
        gpu::Event* tx_read_done = nullptr;
        gpu::Event* rx_landed = nullptr;
        gpu::Event* rx_read_done = nullptr;
        bool tx_armed = false;
        bool rx_landed_armed = false;
        bool rx_read_armed = false;
    };

    bool poll_slot_events(Slot& sl, std::string& err);
    int find_active_slot_by_row(int row0) const;
    int find_free_or_matching_slot(int row0, std::string& err);
    bool validate_range(int row0, int n, size_t& off, size_t& bytes, std::string& err) const;

    bool initialized_ = false;
    bool corrupt_ = false;
    std::string corrupt_err_;
    int src_dev_ = -1;
    int dst_dev_ = -1;
    HandoffSpec spec_{};
    TransportSelection sel_{};
    size_t wire_bytes_ = 0;
    bool peer_held_ = false;

    void* d_out_ = nullptr;
    void* d_in_ = nullptr;
    SharedPinned shared_;
    void* tx_host_ = nullptr;
    void* rx_host_ = nullptr;

    uint64_t next_seq_ = 1;
    std::array<Slot, kMaxSlots> slots_{};
};

}  // namespace strata::core

// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/core/collective.hpp - Native spinless SYCL CollectiveGroup for Tensor Parallelism (N=2,4),
// deterministic fixed-order FP32 AllReduce, raw Broadcast, CommitVote, 2-plane reader-credit tracking, and
// host steady_clock watchdog with quarantine on abort (v2 §4.1, B07–B09).
#pragma once

#include "strata/core/gpu.hpp"
#include "strata/core/peer_link.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace strata::core {

enum class CollectiveTransport : uint8_t {
    Auto = 0,
    SharedPinnedHostReduce = 1,
    DualStagingHostReduce = 2,
    P2pCopyReduce = 3,
    P2pKernelDirect = 4,
};

enum class CollectiveCodec : uint8_t {
    Fp32 = 0,
    Bf16 = 1,
    Fp16 = 2,
};

enum class CollectiveOpKind : uint8_t {
    AllReduceSum = 0,
    Broadcast = 1,
    CommitVote = 2,
};

inline const char* collective_transport_name(CollectiveTransport t) {
    switch (t) {
        case CollectiveTransport::Auto: return "auto";
        case CollectiveTransport::SharedPinnedHostReduce: return "shared_pinned_host_reduce";
        case CollectiveTransport::DualStagingHostReduce: return "dual_staging_host_reduce";
        case CollectiveTransport::P2pCopyReduce: return "p2p_copy_reduce";
        case CollectiveTransport::P2pKernelDirect: return "p2p_kernel_direct";
    }
    return "unknown";
}

inline const char* collective_codec_name(CollectiveCodec c) {
    switch (c) {
        case CollectiveCodec::Fp32: return "fp32";
        case CollectiveCodec::Bf16: return "bf16";
        case CollectiveCodec::Fp16: return "fp16";
    }
    return "unknown";
}

inline size_t collective_codec_bytes(CollectiveCodec c) {
    return c == CollectiveCodec::Fp32 ? 4u : 2u;
}

/// Parses XESTRATA_TP_CODEC (auto/fp32/bf16/fp16). Auto defaults to FP32 until G3-certified for low-precision.
bool resolve_tp_codec(const char* env_raw, CollectiveCodec& out, bool& is_auto, std::string& err,
                      bool allow_auto_bf16 = false);

struct GroupSpec {
    std::vector<int> ordered_devices;
    CollectiveTransport transport = CollectiveTransport::Auto;
    CollectiveCodec codec = CollectiveCodec::Fp32;
    int64_t max_rows = 0;
    int64_t H = 0;
    size_t max_broadcast_bytes = 0;
    uint64_t epoch = 1;
    int64_t watchdog_ms = 5000;
    bool allow_same_device = false;
};

struct OpKey {
    uint64_t epoch = 0;
    uint64_t request = 0;
    uint64_t window = 0;
    uint64_t visit = 0;
    uint32_t phase = 0;
    uint64_t seq = 0;
    int64_t rows = 0;
    int64_t cols = 0;
    CollectiveCodec dtype = CollectiveCodec::Fp32;
    CollectiveOpKind kind = CollectiveOpKind::AllReduceSum;
    int root_rank = 0;

    bool operator==(const OpKey& o) const noexcept {
        return epoch == o.epoch && request == o.request && window == o.window && visit == o.visit &&
               phase == o.phase && seq == o.seq && rows == o.rows && cols == o.cols && dtype == o.dtype &&
               kind == o.kind && root_rank == o.root_rank;
    }
    bool operator!=(const OpKey& o) const noexcept { return !(*this == o); }
};

enum class CollectiveStatus : int {
    Error = -1,
    Pending = 0,
    Ready = 1,
};

struct CollectiveProbeResult {
    CollectiveTransport selected = CollectiveTransport::SharedPinnedHostReduce;
    bool p2p_copy_ok = false;
    bool p2p_kernel_read_ok = false;
    double ar_rtt_1row_ms = -1.0;
    double ar_rtt_8row_ms = -1.0;
    double ar_bw_bytes_per_ms = -1.0;
    std::string reason;
};

/// Native spinless SYCL collective communicator for N in {2, 4} devices.
/// Guarantees:
///  - Zero cross-device event dependencies (all producer/copy/consumer events polled under OnDevice(owner_dev)).
///  - Zero device-side spin loops or peer atomic flags (B07, B08).
///  - Strict fixed-order FP32 accumulation across ranks 0..N-1 (B09).
///  - Two-plane reader-credit tracking: a plane is reused only after all N ranks acknowledge reader completion.
///  - Independent host steady_clock watchdog; abort() forbids new work and quarantines resources without calling
///    blocking finish/free/graph_destroy on hung contexts.
class CollectiveGroup {
public:
    static constexpr int kMaxRanks = 4;
    static constexpr int kPlanes = 2;

    CollectiveGroup() = default;
    ~CollectiveGroup();
    CollectiveGroup(const CollectiveGroup&) = delete;
    CollectiveGroup& operator=(const CollectiveGroup&) = delete;

    bool init(const GroupSpec& spec, std::string& err);
    bool close_checked(std::string& err);
    void close();

    int world_size() const { return world_size_; }
    int device_of(int rank) const { return (rank >= 0 && rank < world_size_) ? devices_[(size_t) rank] : -1; }
    uint64_t epoch() const { return spec_.epoch; }
    CollectiveTransport transport() const { return active_transport_; }
    CollectiveCodec codec() const { return spec_.codec; }
    bool initialized() const { return initialized_; }
    bool aborted() const { return aborted_.load(std::memory_order_acquire); }
    bool quarantined() const { return quarantined_.load(std::memory_order_acquire); }
    std::string abort_reason() const;

    /// Returns the next monotonic sequence number (fails if uint64_t is exhausted -> caller must drain + bump epoch).
    bool next_seq(uint64_t& out_seq, std::string& err);

    /// Asynchronously submits rank `rank`'s participation for `key`.
    /// When all `N` ranks submit identical `key`, the coordinator executes the collective.
    bool submit(int rank, const OpKey& key, const void* src, void* dst, gpu::Stream stream,
                gpu::Event* producer_done, std::string& err);

    /// Polls progress of `key` without blocking on GPU work (checks steady_clock watchdog).
    bool poll(const OpKey& key, CollectiveStatus& out_status, std::string& err);

    /// Acknowledges that rank `rank`'s downstream consumer reading `dst` has finished (or recorded `consumer_done`).
    /// A plane returns to Free only when all N ranks have acknowledged and their events completed.
    bool ack_reader(int rank, const OpKey& key, gpu::Event* consumer_done, std::string& err);

    /// Lockstep coordinator helper for single-host-thread multi-rank execution: performs AllReduceSum across all N
    /// ranks on their respective streams with deterministic rank 0..N-1 FP32 accumulation and watchdog protection.
    bool allreduce_sum_lockstep(const OpKey& key, const void* const* srcs, void* const* dsts,
                                const gpu::Stream* streams, std::string& err);

    /// Lockstep uncompressed raw-byte broadcast from `key.root_rank` (src on root, dst on all ranks).
    /// Used for PLE R_, QSA Twindex sel_, MoE router ids+weights, and commit packets (v2 §4.3–§4.5).
    bool broadcast_bytes_lockstep(const OpKey& key, const void* root_src_host_or_dev, bool root_on_device,
                                  void* const* rank_dsts_host_or_dev, bool dsts_on_device, size_t nbytes,
                                  const gpu::Stream* streams, std::string& err);

    /// Lockstep all-rank commit vote: returns true and sets `all_ok` iff every rank votes ok==true with matching key.
    bool commit_vote_lockstep(const OpKey& key, const bool* rank_ok, bool& all_ok, std::string& err);

    /// Immediately aborts the epoch, forbidding new submissions and quarantining potentially hung device resources.
    void abort(const std::string& reason);

    /// Waits up to `deadline` for all active planes and reader credits to complete cleanly; aborts on timeout.
    bool drain(std::chrono::steady_clock::time_point deadline, std::string& err);

    /// Probes transport selection and measures real end-to-end AllReduce RTT / logical payload bandwidth (v2 §2.1, §4.1).
    static bool probe_group(const std::vector<int>& ordered_devices, CollectiveCodec codec,
                            CollectiveProbeResult& out, std::string& err);

private:
    struct Plane {
        bool in_use = false;
        bool executed = false;
        bool ready = false;
        OpKey key{};
        int submitted_mask = 0;
        std::array<const void*, kMaxRanks> srcs{};
        std::array<void*, kMaxRanks> dsts{};
        std::array<gpu::Stream, kMaxRanks> streams{};
        std::array<gpu::Event*, kMaxRanks> producer_ev{};
        std::array<bool, kMaxRanks> reader_acked{};
        std::array<gpu::Event*, kMaxRanks> reader_ev{};
        std::array<bool, kMaxRanks> reader_ev_armed{};
        std::chrono::steady_clock::time_point start_tp{};

        // Host staging / SharedPinned backing per plane.
        SharedPinned shared_buf;
        std::array<void*, kMaxRanks> host_tx{};
        std::array<void*, kMaxRanks> host_rx{};
        std::vector<float> host_accum;

        // Device-side wire codec pack/unpack surfaces per plane (for BF16/FP16 wire over FP32 caller buffers).
        std::array<void*, kMaxRanks> wire_tx{};
        std::array<void*, kMaxRanks> wire_rx{};

        // Device-side P2P buffers per plane (P2pCopyReduce: rx[owner][src], out[owner]).
        std::array<std::array<void*, kMaxRanks>, kMaxRanks> p2p_rx{};
        std::array<void*, kMaxRanks> p2p_out{};

        // Coordinator-owned per-rank completion events (always queried on owning device!).
        std::array<gpu::Event*, kMaxRanks> ev_leg1{};
        std::array<gpu::Event*, kMaxRanks> ev_leg2{};
        std::array<gpu::Event*, kMaxRanks> ev_leg3{};
        std::array<bool, kMaxRanks> ev_leg1_armed{};
        std::array<bool, kMaxRanks> ev_leg2_armed{};
        std::array<bool, kMaxRanks> ev_leg3_armed{};
        int leg_stage = 0;  // 0=idle, 1=wait_producer, 2=leg1, 3=leg2, 4=leg3, 5=unpack, 6=ready
    };

    bool validate_devices_and_probe(std::string& err);
    bool alloc_plane_resources(int p, std::string& err);
    bool try_retire_plane(Plane& pl, std::string& err);
    bool advance_plane(Plane& pl, std::string& err);
    bool run_host_reduce(Plane& pl, size_t elems, size_t bytes);
    bool run_p2p_copy_reduce_leg1(Plane& pl, size_t elems, std::string& err);
    bool run_p2p_copy_reduce_leg2(Plane& pl, size_t elems, std::string& err);
    bool run_p2p_copy_reduce_leg3(Plane& pl, size_t elems, std::string& err);
    bool wait_plane_events_with_watchdog(std::array<gpu::Event*, kMaxRanks>& evs,
                                         std::array<bool, kMaxRanks>& armed,
                                         std::chrono::steady_clock::time_point deadline, std::string& err);

    bool initialized_ = false;
    std::atomic<bool> aborted_{false};
    std::atomic<bool> quarantined_{false};
    mutable std::mutex abort_mu_;
    std::string abort_reason_;

    GroupSpec spec_{};
    int world_size_ = 0;
    std::array<int, kMaxRanks> devices_{-1, -1, -1, -1};
    CollectiveTransport active_transport_ = CollectiveTransport::SharedPinnedHostReduce;
    size_t max_payload_bytes_ = 0;
    size_t max_elems_ = 0;
    uint64_t next_seq_ = 1;

    // Directed peer pairs actually enabled by this instance (disabled in reverse order on clean close).
    std::vector<std::pair<int, int>> enabled_peer_pairs_;
    std::array<Plane, kPlanes> planes_{};
};

}  // namespace strata::core

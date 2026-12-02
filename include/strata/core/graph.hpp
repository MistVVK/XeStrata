// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// include/strata/core/graph.hpp - P2.S5: the GraphRegistry.
//
// `GraphRegistry`: capture/replay wrappers keyed by `(layer_type, n_tokens)`, with static input/output
// buffers at fixed addresses.
//
// THREE THINGS ARE BAKED INTO THIS INTERFACE, and each one is a measurement rather than a preference.  All
// three come from `bench/micro/graph_capture.cu`, which was written to answer the phase's own instruction -
// "verify on the installed CUDA version with a minimal test before building on it".
//
// 1. **THE WAIT MUST POLL THE DRIVER, NOT MEMORY.**  The phase's host loop says "spin on
//    doorbell_seq == expected ... no cudaStreamSynchronize anywhere".  A spin that only reads memory NEVER
//    RUNS THE KERNEL: 5,907,703 spins over 500 ms, and the datum flips to 1 the instant anything calls into
//    the driver and never before. Hence `wait_ms`, which polls an event -
//    a QUERY and not a blocking sync, so P2.X3's "zero synchronization calls in the layer loop" still holds,
//    and it costs 0.021 ms.
//
// 2. **A GRAPH RE-READS ITS INPUT BUFFERS AT REPLAY, BUT NOT ITS KERNEL ARGUMENTS.**  Verified: eight
//    replays with a different pinned input each time all tracked correctly, so the data path is live; but a
//    kernel argument is copied into the node at capture and is never re-read.  **Anything that changes per
//    step - a position, a page-table base, a token id - must be DATA in a device buffer, never an argument.**
//    This is the phase's "graph capture with pointers that change between steps silently replays stale
//    addresses" hazard, and it now has a measurement behind it.
//
// 3. **FIXED ADDRESSES ARE THE CALLER'S OBLIGATION.**  The registry cannot check them.  Every buffer a
//    captured body touches must be allocated before `record` and never reallocated; the registry holds the
//    graph, not the memory.
//
// What the registry is FOR: a layer's ops are the same every token, so recording them once and replaying
// removes the per-call host cost of submitting them individually.  Measured, that cost is 10-22 us PER CALL
// into the driver on this machine, and a layer with 8 submissions is ~0.1 ms of round trip.
#pragma once

#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "strata/core/gpu.hpp"

namespace strata::core {

/// The two attention families.  `docs/semantics.md`: 36 GDN layers and 12 QSA, at indices 3, 7, ... 47.
enum class LayerType : int { GDN = 0, QSA = 1 };
inline const char* to_string(LayerType t) { return t == LayerType::GDN ? "GDN" : "QSA"; }

/// One recorded graph.  Move-only: it owns an executable graph and an event, and two owners would
/// double-destroy.
class CapturedGraph {
public:
    CapturedGraph() = default;
    ~CapturedGraph() { reset(); }
    CapturedGraph(const CapturedGraph&) = delete;
    CapturedGraph& operator=(const CapturedGraph&) = delete;
    CapturedGraph(CapturedGraph&& o) noexcept { *this = std::move(o); }
    CapturedGraph& operator=(CapturedGraph&& o) noexcept;

    /// Start recording everything the caller launches into `stream`.
    bool begin(void* stream, std::string& err);

    /// Stop recording, instantiate, and record the completion event.  A capture that produced ZERO nodes is
    /// reported as an error: it means the body did nothing, which is a wiring mistake and NOT an empty graph
    /// to be replayed happily forever.
    bool end(void* stream, std::string& err);

    /// Stops a recording in progress and discards it.
    void abandon(void* stream);

    /// Replay.  Does not synchronise.
    bool launch(void* stream, std::string& err) const;

    /// The host loop's wait: poll `done_` until it completes or `timeout_ms` elapses.  Returns false on
    /// timeout or a failed query, `err` saying which, which the caller must treat as a hang and not as "probably
    /// fine".  See NOTE 1 above for why this exists instead of a memory spin.
    bool wait_ms(int timeout_ms, std::string& err) const;

    size_t nodes() const { return nodes_; }
    bool valid() const { return exec_ != nullptr; }

private:
    void reset();
    gpu::Graph* exec_ = nullptr;
    gpu::Event* done_ = nullptr;
    bool capturing_ = false;
    void* capture_stream_ = nullptr;   // the stream a recording in progress belongs to
    size_t nodes_ = 0;
};

/// Capture-once, replay-many, keyed by `(layer_type, n_tokens)`.
///
/// `record` is given a CALLABLE that launches the layer's ops.  On the first call for a key it captures;
/// afterwards it returns the cached graph and does NOT run the callable - so a caller that mutates state
/// inside the body will be surprised, which is why the body must only launch.
class GraphRegistry {
public:
    explicit GraphRegistry(void* stream) : stream_(stream) {}

    /// Capture `body` for `key` if it is not already recorded.  Returns false and fills `err` on failure.
    /// Recording the same key twice is a no-op and is NOT an error - that is the point of a registry, and a
    /// regression test asserts that the body runs exactly once across many calls.
    bool record(LayerType type, int n_tokens, const std::function<void()>& body, std::string& err);

    const CapturedGraph* find(LayerType type, int n_tokens) const;

    /// Launch and wait, in that order, the two things the host loop does per layer.
    bool launch(LayerType type, int n_tokens, int timeout_ms, std::string& err) const;

    size_t size() const { return graphs_.size(); }
    /// How many times a BODY was actually captured.  With a working cache this equals `size()`.
    size_t captures() const { return captures_; }

private:
    using Key = std::pair<int, int>;
    void* stream_ = nullptr;
    std::map<Key, CapturedGraph> graphs_;
    size_t captures_ = 0;
};

/// A count raised wherever a buffer shared between calls (a library's workspace, a kernel's buffer kept per queue) is
/// freed and allocated anew: a graph recorded before it may hold the old address, so StepForm drops its graphs.
uint64_t graph_epoch();
void graph_epoch_bump();

/// Dynamic per-request metadata for bucketed short-prefill SYCL/HIP/CUDA graphs (W0-4 §2.3).
/// Lives at a fixed device address and is updated via copy_async immediately before graph replay.
struct ShortPrefillMeta {
    int32_t real_T = 0;         ///< Actual token count (1 .. bucket_T)
    int32_t pos0 = 0;           ///< Starting position (resume offset)
    int32_t valid_keys = 0;     ///< pos0 + real_T (attention valid key upper bound)
    int32_t last_row = 0;       ///< real_T - 1 (last token row index)
    int32_t pad[4] = {};
};

inline constexpr int32_t kShortPrefillMaxT = 128;

/// Maps an actual token count in [1, 128] to its bucket in {16, 32, 64, 128}; returns 0 outside range.
inline int32_t short_prefill_bucket(int64_t real_T) noexcept {
    if (real_T <= 0 || real_T > kShortPrefillMaxT) return 0;
    if (real_T <= 16) return 16;
    if (real_T <= 32) return 32;
    if (real_T <= 64) return 64;
    return 128;
}

/// Cache key for short-prefill graph capture/replay (W0-4 §2.3).
struct ShortPrefillGraphKey {
    static constexpr uint8_t kFlagQsaOn = 1u << 0;
    static constexpr uint8_t kFlagQsaBelowBound = 1u << 1;
    static constexpr uint8_t kFlagCvecOn = 1u << 2;
    static constexpr uint8_t kFlagSwaActive = 1u << 3;
    static constexpr uint8_t kFlagHasMtpChunk = 1u << 4;
    static constexpr uint8_t kFlagDenseHalfSums = 1u << 5;
    static constexpr uint8_t kFlagRadF16Path = 1u << 6;
    static constexpr uint8_t kFlagLowp16Path = 1u << 7;

    int32_t bucket_T = 0;           ///< 16 / 32 / 64 / 128
    int32_t exact_T = 0;            ///< T_real when non-paddable kernels are used, else 0
    uint8_t resume_class = 0;       ///< 0: pos0==0, 1: pos0>0 (short), 2: pos0>0 (long >= split)
    uint8_t flags = 0;
    uint64_t buf_fingerprint = 0;   ///< FNV-1a-64 of all referenced device buffer addresses and sizes

    bool operator==(const ShortPrefillGraphKey& o) const noexcept {
        return bucket_T == o.bucket_T && exact_T == o.exact_T && resume_class == o.resume_class &&
               flags == o.flags && buf_fingerprint == o.buf_fingerprint;
    }
    bool operator<(const ShortPrefillGraphKey& o) const noexcept {
        if (bucket_T != o.bucket_T) return bucket_T < o.bucket_T;
        if (exact_T != o.exact_T) return exact_T < o.exact_T;
        if (resume_class != o.resume_class) return resume_class < o.resume_class;
        if (flags != o.flags) return flags < o.flags;
        return buf_fingerprint < o.buf_fingerprint;
    }
};

inline constexpr uint64_t fnv1a64_init() noexcept { return 14695981039346656037ull; }

inline constexpr uint64_t fnv1a64_mix(uint64_t h, uint64_t v) noexcept {
    for (int i = 0; i < 8; ++i) {
        h ^= (v >> (i * 8)) & 0xffu;
        h *= 1099511628211ull;
    }
    return h;
}

inline uint64_t fnv1a64_ptr(uint64_t h, const void* p) noexcept {
    return fnv1a64_mix(h, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p)));
}

/// XESTRATA_SHORT_PREFILL_GRAPH=auto|0|1 (-1: auto, 0: force eager, 1: force graph).
int short_prefill_graph_env() noexcept;

/// Preventive ROCm 10.1.0 guard (W0-4 §2.3 D): disables HIP graph capture when DEBUG_HIP_DYNAMIC_QUEUES=0.
bool hip_dynamic_queues_guard_blocks(void* stream, bool* logged = nullptr);

/// Thread-local scope that suppresses oneDNN selection so the eager verification reference runs the exact same
/// graph-recordable kernels (`without_dnn` / own attention) as the captured graph.
bool no_onednn_scope() noexcept;
struct ScopedNoOneDnn {
    ScopedNoOneDnn() noexcept;
    ~ScopedNoOneDnn() noexcept;
    ScopedNoOneDnn(const ScopedNoOneDnn&) = delete;
    ScopedNoOneDnn& operator=(const ScopedNoOneDnn&) = delete;
};

/// Shared short-prefill graph cache, verification, invalidation, and auto-selection (W0-4 §2.3).
/// Used by both `PlainModel` (`plain_prompt.cpp`) and `LoopState` (`plain_loop.cpp`).
class ShortPrefillGraphCache {
public:
    static constexpr size_t kMaxEntries = 16;

    struct VerifyHooks {
        std::function<bool(std::string&)> save_state;
        std::function<bool(std::string&)> restore_state;
        std::function<bool(std::vector<float>&, std::string&)> read_output;
    };

    ShortPrefillGraphCache() = default;
    ~ShortPrefillGraphCache() { clear(nullptr); }
    ShortPrefillGraphCache(const ShortPrefillGraphCache&) = delete;
    ShortPrefillGraphCache& operator=(const ShortPrefillGraphCache&) = delete;

    /// Loads or binds persistent auto-selection from TuneCache ("probe.short_prefill_graph").
    void init_probe(void* stream, const char* engine, bool dense, int64_t layers, int64_t width, int64_t kv_format);

    /// True if short-prefill graph capture/replay is permitted on `stream`.
    bool enabled(void* stream);

    int form() const noexcept { return form_; }
    void select(int form);

    /// Drops all cached graphs (with stream_sync before graph_destroy) if any invalidation epoch advanced.
    void sync_epochs(void* stream, uint64_t kv_layout_epoch, uint64_t page_table_epoch);

    /// Synchronizes `stream` (if non-null) and destroys all cached graphs.
    void clear(void* stream);

    /// Verifies finite outputs within `tol` (W0-4 §2.3 C.2: max_abs_diff <= 1e-4 and all finite).
    static bool verify_f32_outputs(const std::vector<float>& want, const std::vector<float>& got, float tol,
                                   float& max_diff, size_t& nonfinite_cnt) noexcept;

    /// Executes a short-prefill body eagerly (1st call / disabled / fallback), captures + verifies (2nd call),
    /// or replays + auto-times (3rd+ calls). `body(for_graph, err)` submits device work onto `stream`.
    bool run_monolithic(const ShortPrefillGraphKey& key, void* stream, uint64_t kv_layout_epoch,
                        uint64_t page_table_epoch, const std::function<bool(bool, std::string&)>& body,
                        const VerifyHooks& verify, const char* who, std::string& err);

private:
    struct Entry {
        bool warmed = false;
        bool verified = false;
        gpu::Graph* exec = nullptr;
        uint64_t lru_tick = 0;
    };

    void evict_lru(void* stream);

    int form_ = -1;                         ///< -1: auto timing, 0: graph, 1: eager
    bool probe_initialized_ = false;
    bool hip_guard_logged_ = false;
    bool fail_logged_ = false;
    std::function<void(int)> store_probe_;
    uint64_t cached_graph_epoch_ = 0;
    uint64_t cached_kv_layout_epoch_ = 0;
    uint64_t cached_page_table_epoch_ = 0;
    std::map<ShortPrefillGraphKey, Entry> entries_;
    uint64_t lru_clock_ = 0;
    bool has_timing_key_ = false;
    ShortPrefillGraphKey timing_key_{};
    int timing_trial_ = 0;                  ///< 0..9: 2 warmup + 4 straight (even) + 4 graph (odd)
    double timing_ms_[2] = {0.0, 0.0};      ///< [0] graph, [1] straight
};

/// A step the same every time (what changes per step DATA in device buffers, NOTE 2), run with a recorded graph or
/// straight onto the stream, whichever is faster on this GPU.  The graph is not always faster (Qwen3.5-9B's decode,
/// 2026-10-27: the B70 46.9 tok/s with it, 52.7 without; the RTX 4070 79.9 and 77.1, the RX 9060 XT 47.5 and 41.4),
/// so the first steps take the two in turns, then the faster stays: one of each to warm up, then 4 of each counted
/// (each step timed in the slower form costs the run, and the two differ by a tenth or so).  A key's first step goes
/// straight, so what a library sets up at its first call (a plan, a scratch buffer, a wait) is done before a recording.
/// An environment variable may fix it: "0" a graph, "1" straight (a profiler that cannot take the graphs sees the
/// kernels).  Optionally it keeps the graphs too, by a key the caller makes of everything the step bakes in (its
/// buffers' addresses and sizes): a recording that fails leaves the steps straight.
class StepForm {
public:
    explicit StepForm(const char* env = nullptr);
    ~StepForm() { clear(); }
    StepForm(const StepForm&) = delete;
    StepForm& operator=(const StepForm&) = delete;

    /// -1 while timed, 0 with a graph, 1 straight
    int form() const { return form_; }
    void fix(int form) { form_ = form; }
    void init_probe(void* stream, const char* engine, bool dense, int64_t layers, int64_t width, int64_t kv_format);
    void select(int form);   // a measured decision, or a graph that failed to record
    /// Whether this step goes straight (while timed, in turns).
    bool straight() const { return form_ == 1 || (form_ == -1 && (trial_ & 1) == 0); }
    /// After a step taken while timed, its milliseconds; the tenth counted picks the form and says so (`who`, `what`).
    /// A step of run()'s that ran a key the first time or recorded it is not counted.
    void timed(double ms, const char* who, const char* what);

    /// The step: `body` onto `stream` straight, or recorded once for `key` and replayed.  Does not synchronise.
    /// With `outputs` (the step's results read back, the stream synchronised) and `clear` (which puts something else
    /// in them onto the stream), a recording is checked once: the step straight, then its results cleared and its graph
    /// replayed on the same inputs, must give the same bytes, else the steps go straight.  A library that runs outside
    /// a recording (oneMath's rocBLAS backend before xestrata-13) did its work once, at the recording, and is left out
    /// of the replays; the clearing keeps what it wrote then from passing for the replay's results.  That needs a step
    /// that gives the same results when run again on its inputs.
    bool run(uint64_t key, void* stream, const std::function<void()>& body, std::string& err,
             const std::function<std::vector<uint8_t>()>& outputs = nullptr,
             const std::function<void()>& clear = nullptr);
    /// Drops the graphs (before their buffers go).
    void clear();

private:
    int form_ = -1;
    std::function<void(int)> store_probe_;
    bool probe_initialized_ = false;
    int trial_ = 0;
    double ms_[2] = {};                    ///< the timed steps' milliseconds, with a graph and straight
    bool setup_ = false;                   ///< the last run() set a key up
    std::map<uint64_t, gpu::Graph*> graphs_;   ///< null: the key's first step, run straight
    uint64_t epoch_ = 0;                   ///< graph_epoch() when the graphs were recorded
};

}  // namespace strata::core

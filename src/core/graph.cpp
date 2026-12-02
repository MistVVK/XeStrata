// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/core/graph.cpp - P2.S5: the GraphRegistry implementation, on SYCL command graphs (strata/core/gpu.hpp).
#include "strata/core/graph.hpp"
#include "strata/core/runtime.hpp"
#include "strata/platform/env.hpp"
#include "strata/platform/spin_wait.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace strata::core {
namespace {

bool fail(std::string& err, const char* what) {
    err = std::string(what) + ": " + gpu::last_error();
    return false;
}

}  // namespace

CapturedGraph& CapturedGraph::operator=(CapturedGraph&& o) noexcept {
    if (this != &o) {
        reset();
        exec_ = o.exec_;
        done_ = o.done_;
        nodes_ = o.nodes_;
        capturing_ = o.capturing_;
        capture_stream_ = o.capture_stream_;
        o.exec_ = nullptr;
        o.done_ = nullptr;
        o.nodes_ = 0;
        o.capturing_ = false;
        o.capture_stream_ = nullptr;
    }
    return *this;
}

void CapturedGraph::reset() {
    if (capturing_) { gpu::abandon_capture(capture_stream_); capturing_ = false; capture_stream_ = nullptr; }
    // graph_destroy drains the queues first, so a replay in flight completes before its graph goes
    if (exec_) { gpu::graph_destroy(exec_); exec_ = nullptr; }
    if (done_) { gpu::event_destroy(done_); done_ = nullptr; }
    nodes_ = 0;
}

bool CapturedGraph::begin(void* stream, std::string& err) {
    if (exec_ || capturing_) { err = "begin: this CapturedGraph is already recorded"; return false; }
    if (!gpu::begin_capture(stream)) return fail(err, "begin_capture");
    capturing_ = true;
    capture_stream_ = stream;
    return true;
}

bool CapturedGraph::end(void* stream, std::string& err) {
    capturing_ = false;
    capture_stream_ = nullptr;
    // an empty recording is a wiring mistake: a graph that replays nothing produces no error and no output
    if (!gpu::end_capture(stream, &exec_)) return fail(err, "end_capture");
    nodes_ = gpu::graph_nodes(exec_);
    // the completion event is re-recorded after each replay, which makes `wait_ms` a query rather than a sync
    if (!gpu::event_create(&done_)) return fail(err, "event_create");
    return true;
}

void CapturedGraph::abandon(void* stream) {
    gpu::abandon_capture(stream);
    capturing_ = false;
    capture_stream_ = nullptr;
    reset();
}

bool CapturedGraph::launch(void* stream, std::string& err) const {
    if (!exec_) { err = "launch: not recorded"; return false; }
    if (!gpu::graph_launch(exec_, stream)) return fail(err, "graph_launch");
    if (!gpu::event_record(done_, stream)) return fail(err, "event_record");
    return true;
}

bool CapturedGraph::wait_ms(int timeout_ms, std::string& err) const {
    if (!done_) { err = "launch: not recorded"; return false; }
    // A BOUNDED wait on a real clock: an unbounded spin turns a protocol bug into a hung run.  The event query is a
    // driver call that does not block.
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    for (;;) {
        const gpu::Status st = gpu::event_status(done_);
        if (st == gpu::Status::Done) return true;
        if (st == gpu::Status::Failed) return fail(err, "launch: the graph");
        if (std::chrono::steady_clock::now() >= deadline) {
            err = "launch: timed out waiting for the graph to complete";
            return false;
        }
        strata::platform::spin_pause(4096, 64);
    }
}

bool GraphRegistry::record(LayerType type, int n_tokens, const std::function<void()>& body, std::string& err) {
    const Key k{(int) type, n_tokens};
    if (graphs_.count(k)) return true;              // already recorded: the point of a registry

    CapturedGraph g;
    if (!g.begin(stream_, err)) return false;
    try {
        body();                                    // the caller submits into the recorded stream
    } catch (const std::exception& e) {
        g.abandon(stream_);                        // leave the stream out of recording mode
        err = std::string("the capture body failed: ") + e.what();
        return false;
    }
    if (!g.end(stream_, err)) return false;

    graphs_.emplace(k, std::move(g));
    ++captures_;
    return true;
}

const CapturedGraph* GraphRegistry::find(LayerType type, int n_tokens) const {
    const auto it = graphs_.find(Key{(int) type, n_tokens});
    return it == graphs_.end() ? nullptr : &it->second;
}

bool GraphRegistry::launch(LayerType type, int n_tokens, int timeout_ms, std::string& err) const {
    const CapturedGraph* g = find(type, n_tokens);
    if (!g) {
        char buf[128];
        std::snprintf(buf, sizeof buf, "launch: no graph recorded for %s n=%d", to_string(type), n_tokens);
        err = buf;
        return false;
    }
    if (!g->launch(stream_, err)) return false;
    return g->wait_ms(timeout_ms, err);
}

namespace {
std::atomic<uint64_t> g_epoch{0};
}

uint64_t graph_epoch() { return g_epoch.load(std::memory_order_acquire); }
void graph_epoch_bump() { g_epoch.fetch_add(1, std::memory_order_acq_rel); }

namespace {
thread_local int g_no_onednn_depth = 0;
}  // namespace

bool no_onednn_scope() noexcept { return g_no_onednn_depth > 0; }

ScopedNoOneDnn::ScopedNoOneDnn() noexcept { ++g_no_onednn_depth; }

ScopedNoOneDnn::~ScopedNoOneDnn() noexcept { --g_no_onednn_depth; }

int short_prefill_graph_env() noexcept {
    static const int mode = strata::env_auto("SHORT_PREFILL_GRAPH");
    return mode;
}

bool hip_dynamic_queues_guard_blocks(void* stream, bool* logged) {
    if (stream == nullptr) return false;
    const char* v = std::getenv("DEBUG_HIP_DYNAMIC_QUEUES");
    if (v == nullptr || v[0] == '\0') return false;
    char* end = nullptr;
    const long val = std::strtol(v, &end, 10);
    if (end == v || val != 0) return false;
    try {
        const sycl::queue& q = Runtime::get().stream(stream);
        if (q.get_device().get_backend() != sycl::backend::ext_oneapi_hip) return false;
    } catch (const std::exception&) {
        return false;
    }
    if (logged == nullptr || !*logged) {
        std::fprintf(stderr,
                     "xestrata: short-prefill HIP graph disabled because DEBUG_HIP_DYNAMIC_QUEUES=0 "
                     "(ROCm 10.1.0 deadlock guard)\n");
        if (logged != nullptr) *logged = true;
    }
    return true;
}

bool ShortPrefillGraphCache::enabled(void* stream) {
    if (short_prefill_graph_env() == 0) return false;
    if (hip_dynamic_queues_guard_blocks(stream, &hip_guard_logged_)) return false;
    return form_ != 1;
}

void ShortPrefillGraphCache::select(int form) {
    form_ = form;
    if (store_probe_) store_probe_(form);
}

void ShortPrefillGraphCache::sync_epochs(void* stream, uint64_t kv_layout_epoch, uint64_t page_table_epoch) {
    const uint64_t ge = graph_epoch();
    if (cached_graph_epoch_ != ge || cached_kv_layout_epoch_ != kv_layout_epoch ||
        cached_page_table_epoch_ != page_table_epoch) {
        clear(stream);
        cached_graph_epoch_ = ge;
        cached_kv_layout_epoch_ = kv_layout_epoch;
        cached_page_table_epoch_ = page_table_epoch;
    }
}

void ShortPrefillGraphCache::clear(void* stream) {
    bool any_graph = false;
    for (const auto& kv : entries_) {
        if (kv.second.exec != nullptr) {
            any_graph = true;
            break;
        }
    }
    if (any_graph && stream != nullptr) (void) gpu::stream_sync(stream);
    for (auto& kv : entries_) {
        if (kv.second.exec != nullptr) {
            gpu::graph_destroy(kv.second.exec);
            kv.second.exec = nullptr;
        }
    }
    entries_.clear();
    has_timing_key_ = false;
    timing_trial_ = 0;
    timing_ms_[0] = 0.0;
    timing_ms_[1] = 0.0;
}

void ShortPrefillGraphCache::evict_lru(void* stream) {
    if (entries_.empty()) return;
    auto victim = entries_.begin();
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
        if (it->second.lru_tick < victim->second.lru_tick) victim = it;
    }
    if (victim->second.exec != nullptr) {
        if (stream != nullptr) (void) gpu::stream_sync(stream);
        gpu::graph_destroy(victim->second.exec);
        victim->second.exec = nullptr;
    }
    if (has_timing_key_ && victim->first == timing_key_) {
        has_timing_key_ = false;
        timing_trial_ = 0;
        timing_ms_[0] = 0.0;
        timing_ms_[1] = 0.0;
    }
    entries_.erase(victim);
}

bool ShortPrefillGraphCache::verify_f32_outputs(const std::vector<float>& want, const std::vector<float>& got,
                                                float tol, float& max_diff, size_t& nonfinite_cnt) noexcept {
    max_diff = 0.0f;
    nonfinite_cnt = 0;
    if (want.size() != got.size()) return false;
    for (size_t i = 0; i < want.size(); ++i) {
        const float w = want[i], g = got[i];
        if (!std::isfinite(w) || !std::isfinite(g)) {
            ++nonfinite_cnt;
            continue;
        }
        const float d = std::fabs(w - g);
        if (d > max_diff) max_diff = d;
    }
    return nonfinite_cnt == 0 && max_diff <= tol;
}

bool ShortPrefillGraphCache::run_monolithic(const ShortPrefillGraphKey& key, void* stream, uint64_t kv_layout_epoch,
                                            uint64_t page_table_epoch,
                                            const std::function<bool(bool, std::string&)>& body,
                                            const VerifyHooks& verify, const char* who, std::string& err) {
    if (!enabled(stream)) return body(false, err);

    sync_epochs(stream, kv_layout_epoch, page_table_epoch);

    auto it = entries_.find(key);
    if (it == entries_.end()) {
        // First call for this key runs straight (eager) so JIT compilation, library init, and scratch settle.
        if (entries_.size() >= kMaxEntries) evict_lru(stream);
        Entry e;
        e.warmed = true;
        e.lru_tick = ++lru_clock_;
        entries_.emplace(key, e);
        return body(false, err);
    }

    Entry& ent = it->second;
    ent.lru_tick = ++lru_clock_;

    if (ent.exec == nullptr) {
        // Second call: capture + one-time numerical verification (W0-4 §2.3 C.2).
        auto downgrade_and_run_eager = [&](const std::string& why) -> bool {
            if (!fail_logged_) {
                std::fprintf(stderr, "%s: short-prefill graph disabled (%s); using eager\n", who, why.c_str());
                fail_logged_ = true;
            }
            select(1);
            clear(stream);
            if (verify.restore_state && !verify.restore_state(err)) return false;
            return body(false, err);
        };

        if (verify.save_state && !verify.save_state(err)) return false;

        std::vector<float> want;
        if (verify.read_output) {
            {
                const ScopedNoOneDnn no_dnn;
                if (!body(true, err)) return false;
            }
            if (!verify.read_output(want, err)) return false;
            if (verify.restore_state && !verify.restore_state(err)) return false;
        }
        if (!gpu::stream_sync(stream)) return fail(err, "short-prefill stream_sync before capture");

        if (!gpu::begin_capture(stream)) {
            const std::string why = std::string("begin_capture: ") + gpu::last_error();
            return downgrade_and_run_eager(why);
        }
        std::string cap_err;
        bool cap_ok = false;
        try {
            cap_ok = body(true, cap_err);
        } catch (const std::exception& e) {
            cap_err = e.what();
            cap_ok = false;
        }
        gpu::Graph* g = nullptr;
        if (!cap_ok) {
            gpu::abandon_capture(stream);
            return downgrade_and_run_eager(cap_err.empty() ? "capture body failed" : cap_err);
        }
        if (!gpu::end_capture(stream, &g) || g == nullptr) {
            const std::string why = std::string("end_capture: ") + gpu::last_error();
            return downgrade_and_run_eager(why);
        }

        // Reset inputs, recurrent states, and output buffer AFTER end_capture so any out-of-graph library side effect
        // during recording cannot masquerade as replay output (W0-4 §2.3 D rocBLAS guard).
        if (verify.restore_state && !verify.restore_state(err)) {
            (void) gpu::stream_sync(stream);
            gpu::graph_destroy(g);
            return false;
        }
        if (!gpu::graph_launch(g, stream)) {
            const std::string why = std::string("graph_launch: ") + gpu::last_error();
            (void) gpu::stream_sync(stream);
            gpu::graph_destroy(g);
            return downgrade_and_run_eager(why);
        }
        if (verify.read_output) {
            std::vector<float> got;
            if (!verify.read_output(got, err)) {
                (void) gpu::stream_sync(stream);
                gpu::graph_destroy(g);
                return false;
            }
            float max_diff = 0.0f;
            size_t nonfinite = 0;
            if (!verify_f32_outputs(want, got, 1e-4f, max_diff, nonfinite)) {
                (void) gpu::stream_sync(stream);
                gpu::graph_destroy(g);
                char msg[160];
                std::snprintf(msg, sizeof msg, "output mismatch max_abs_diff=%.3e nonfinite=%zu",
                              static_cast<double>(max_diff), nonfinite);
                return downgrade_and_run_eager(msg);
            }
        }
        ent.exec = g;
        ent.verified = true;
        return true;
    }

    // Verified graph available: replay directly (form_ == 0) or race against eager (form_ == -1).
    if (form_ == 0) {
        if (!gpu::graph_launch(ent.exec, stream)) return fail(err, "short-prefill graph_launch");
        return true;
    }

    // Auto-timing (2 warmup + 4 straight vs 4 graph, matching StepForm).
    if (!has_timing_key_ || !(timing_key_ == key)) {
        has_timing_key_ = true;
        timing_key_ = key;
        timing_trial_ = 0;
        timing_ms_[0] = 0.0;
        timing_ms_[1] = 0.0;
    }
    const bool want_graph = (timing_trial_ & 1) != 0;
    if (!gpu::stream_sync(stream)) return fail(err, "short-prefill timing pre-sync");
    const auto t0 = std::chrono::steady_clock::now();
    if (want_graph) {
        if (!gpu::graph_launch(ent.exec, stream)) return fail(err, "short-prefill graph_launch");
    } else {
        if (!body(false, err)) return false;
    }
    if (!gpu::stream_sync(stream)) return fail(err, "short-prefill timing post-sync");
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (timing_trial_ >= 2) timing_ms_[want_graph ? 0 : 1] += ms;
    if (++timing_trial_ == 10) {
        const int chosen = timing_ms_[1] < timing_ms_[0] ? 1 : 0;
        select(chosen);
        std::fprintf(stderr, "%s: short prefill %s (timed: %.2f ms with a graph, %.2f ms without)\n", who,
                     chosen == 1 ? "without a graph" : "with a graph", timing_ms_[0] / 4.0, timing_ms_[1] / 4.0);
        if (chosen == 1) clear(stream);
    }
    return true;
}

StepForm::StepForm(const char* env) {
    const char* e = env != nullptr ? strata::env_get(env) : nullptr;
    if (e != nullptr && (e[0] == '0' || e[0] == '1')) form_ = e[0] - '0';
}

void StepForm::select(int form) {
    form_ = form;
    if (store_probe_) store_probe_(form);
}

void StepForm::timed(double ms, const char* who, const char* what) {
    if (form_ != -1) return;
    if (setup_) {   // a step that set up or recorded: not counted
        setup_ = false;
        return;
    }
    if (trial_ >= 2) ms_[(trial_ & 1) == 0 ? 1 : 0] += ms;
    if (++trial_ == 10) {
        select(ms_[1] < ms_[0] ? 1 : 0);
        std::fprintf(stderr, "%s: %s %s (timed: %.2f ms with a graph, %.2f ms without)\n", who, what,
                     form_ == 1 ? "without a graph" : "with a graph", ms_[0] / 4, ms_[1] / 4);
    }
}

bool StepForm::run(uint64_t key, void* stream, const std::function<void()>& body, std::string& err,
                   const std::function<std::vector<uint8_t>()>& outputs, const std::function<void()>& clear) {
    if (straight()) {
        body();
        return true;
    }
    if (epoch_ != graph_epoch()) {
        this->clear();
        epoch_ = graph_epoch();
    }
    auto it = graphs_.find(key);
    if (it == graphs_.end()) {   // a key's first step straight: what its libraries set up at a first call is done
        if (graphs_.size() >= 16) this->clear();   // the keys of buffers since grown or shapes since gone
        graphs_.emplace(key, nullptr);
        setup_ = true;
        body();
        return true;
    }
    if (it->second == nullptr) {
        std::vector<uint8_t> want;
        if (outputs) {
            body();
            want = outputs();
        }
        if (!gpu::begin_capture(stream)) {
            if (!gpu::stream_sync(stream)) return fail(err, "begin_capture");
            select(1);
            body();
            return true;
        }
        gpu::Graph* g = nullptr;
        try {
            body();
        } catch (const std::exception& e) {
            gpu::abandon_capture(stream);
            std::fprintf(stderr, "xestrata: a step could not be recorded (%s); its steps go straight\n", e.what());
            select(1);
            body();
            return true;
        }
        if (!gpu::end_capture(stream, &g)) {
            std::fprintf(stderr, "xestrata: a step could not be recorded (%s); its steps go straight\n",
                         gpu::last_error());
            select(1);
            body();
            return true;
        }
        it->second = g;
        setup_ = true;
        if (outputs) {
            if (clear) clear();
            if (!gpu::graph_launch(g, stream)) return fail(err, "graph_launch");
            const std::vector<uint8_t> got = outputs();
            if (got != want) {
                size_t differ = 0;
                for (size_t i = 0; i < std::min(got.size(), want.size()); ++i) differ += got[i] != want[i];
                std::fprintf(stderr, "xestrata: a recorded step gave other results than the step itself (%zu of %zu "
                                     "bytes); its steps go straight\n", differ, want.size());
                select(1);
                body();
            }
            return true;
        }
    }
    if (!gpu::graph_launch(it->second, stream)) return fail(err, "graph_launch");
    return true;
}

void StepForm::clear() {
    for (auto& [k, g] : graphs_)
        if (g != nullptr) gpu::graph_destroy(g);
    graphs_.clear();
}

}  // namespace strata::core

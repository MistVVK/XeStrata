// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// Device buffers and context/draft entry points for the YASAKANI block drafter.
#pragma once

#include "strata/core/bdraft2.hpp"
#include "strata/core/coupled_draft.hpp"
#include "strata/core/draft_ring_log.hpp"
#include "strata/core/gpu.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace strata::core {

class PlainModel;

class Bdraft2Runner {
public:
    Bdraft2Runner() = default;
    ~Bdraft2Runner();
    Bdraft2Runner(const Bdraft2Runner&) = delete;
    Bdraft2Runner& operator=(const Bdraft2Runner&) = delete;
    // Read only the target tap list before PlainModel::load, which allocates its tap staging then.
    static bool taps(const std::string& path, std::vector<int>& result, std::string& err);
    bool load(const std::string& path, const std::string& head, PlainModel& model, int device, std::string& err,
              uint64_t keep_free = 0);
    void release();
    bool loaded() const { return weights_.loaded(); }
    uint64_t bytes() const { return bytes_ + weights_.bytes(); }
    void set_head_mode(Bdraft2Weights::HeadMode mode) { mode_ = mode; weights_.set_head_mode(mode); }
    bool head_auto() const { return mode_ == Bdraft2Weights::HeadMode::Auto && weights_.has_shead(); }
    void set_probe_shead(bool use) { weights_.set_probe_shead(use); }
    bool has_shead() const { return weights_.has_shead(); }
    bool uses_shead() const { return weights_.uses_shead(); }
    // The caller first selects SHEAD. Destroys any captured full-head graph and drains the stream before freeing
    // the full-head scratch.
    bool release_full_head(std::string& err);
    // These update only committed positions. q and scales receive the exact rows to put into the shared ring log.
    bool context(const float* taps, int rows, int64_t pos0, std::vector<int8_t>& q, std::vector<float>& scales,
                 std::string& err);
    // Restore the saved rows at their original positions, without recomputing the context projection.
    bool replay(const int8_t* q, const float* scales, const int32_t* positions, int rows, std::string& err);
    // Drafts after the supplied anchor. The caller first commits the previous window's taps with context().
    bool draft(int32_t anchor, int64_t position, int32_t* drafts, float* probabilities, std::string& err);
    // Adapt the shared history to the runner without duplicating its begin/stash/rewind policy. The epoch is set
    // both before a replay and after begin: a cache hit may not need replay, and a failed replay invalidates it again.
    bool begin_request(DraftRingHistory& history, const int32_t* ids, int64_t n, int64_t resume, bool* cold,
                       std::string& replay_error, std::string& err) {
        auto restore = [&](const int32_t* pos, const int8_t* q, const float* scales, int rows, int32_t ep,
                           std::string& why) {
            return epoch(ep, why) && replay(q, scales, pos, rows, why);
        };
        if (!history.begin_request(ids, n, resume, restore, cold, replay_error)) {
            err = replay_error;
            return false;
        }
        return epoch(history.epoch(), err);
    }
    // Record exactly the activation rows used by the committed context update. Token history is a separate
    // history.note_rows() call, as for DFlash2; a failure must never put a partial row in the log.
    bool commit_context(DraftRingHistory& history, const float* taps, int rows, int64_t pos0, std::string& err) {
        std::vector<int8_t> q;
        std::vector<float> scales;
        if (!epoch(history.epoch(), err) || !context(taps, rows, pos0, q, scales, err)) return false;
        history.commit(pos0, rows, q.data(), scales.data());
        return true;
    }
    // The same entry points as DFlash2: context and draft commit the exact activation rows to this history.
    bool begin_request(const int32_t* ids, int64_t n, int64_t resume, bool* cold, std::string& err);
    void note_rows(const int32_t* tokens, int64_t n, int64_t pos0) { history_.note_rows(tokens, n, pos0); }
    bool context(const float* taps, int64_t rows, int64_t pos0, std::string& err);
    bool draft(const float* taps, int rows, int64_t pos0, int32_t anchor, int32_t* drafts, float* probabilities,
               std::string& err);
    // Called once after the start probe selected a form, after its work has finished.
    bool finish_head_choice(bool use_shead, std::string& err);
    // A new lineage changes the epoch; the shared history decides when this is required.
    bool epoch(int32_t value, std::string& err);
    /// Synchronize request sampling parameters for exact Traversal Verification (`temperature > 0` + coupled draft).
    void set_draft_sampling(const strata::kernels::SamplerParams& sp, bool coupled) {
        draft_sp_ = sp;
        coupled_draft_ = coupled;
        if (!coupled || sp.greedy || !(sp.temperature > 0.0f)) n_draft_dists_ = 0;
    }
    const strata::spec::DraftDist* draft_dists() const { return draft_dists_; }
    int n_draft_dists() const { return n_draft_dists_; }
    void clear_draft_dists() { n_draft_dists_ = 0; }

private:
    bool stage_positions(const int32_t* positions, int rows, int32_t* h_pos, float* h_rope, int32_t* d_pos,
                         float* d_rope, std::string& err);
    void destroy_graph(int idx);
    void destroy_context_graphs();
    void ensure_block_graph(int gi);
    void ensure_context_graph(const float* taps, int rows);
    Bdraft2Weights weights_;
    DraftRingHistory history_;
    Bdraft2Weights::HeadMode mode_ = Bdraft2Weights::HeadMode::Auto;
    Bdraft2Weights::FullHead full_;
    uint64_t full_bytes_ = 0;
    Bdraft2Weights::ContextWorkspace context_;
    Bdraft2Weights::BlockWorkspace block_;
    PlainModel* model_ = nullptr;
    gpu::Stream stream_ = nullptr;
    int device_ = -1;
    uint64_t bytes_ = 0;
    std::vector<void*> allocations_;
    std::vector<void*> host_allocs_;
    float* keys_[5] = {};
    float* values_[5] = {};
    int32_t *positions_ = nullptr, *ctx_positions_ = nullptr, *anchor_ = nullptr, *epoch_ = nullptr, *out_ = nullptr;
    int64_t* tags_ = nullptr;
    float *rope_ = nullptr, *ctx_rope_ = nullptr, *anchor_embedding_ = nullptr, *mask_embedding_ = nullptr,
          *probabilities_ = nullptr;
    int32_t *h_pos_ = nullptr, *h_ctx_pos_ = nullptr, *h_anchor_ = nullptr, *h_epoch_ = nullptr, *h_out_ = nullptr;
    float *h_rope_ = nullptr, *h_ctx_rope_ = nullptr, *h_emb_ = nullptr, *h_prob_ = nullptr, *h_log_scales_ = nullptr;
    int8_t* h_log_q_ = nullptr;
    strata::kernels::Df2SelectDraw* d_draw_ = nullptr;
    strata::kernels::Df2SelectDraw* h_draw_ = nullptr;
    strata::spec::DraftDeviceOut* d_dists_ = nullptr;
    strata::spec::DraftDeviceOut* h_dists_ = nullptr;
    strata::spec::DraftDist draft_dists_[7] = {};
    int n_draft_dists_ = 0;
    strata::kernels::SamplerParams draft_sp_ = [] {
        strata::kernels::SamplerParams s;
        s.greedy = true;
        s.temperature = 0.0f;
        return s;
    }();
    bool coupled_draft_ = false;
    int32_t last_epoch_ = -1;
    gpu::Graph* block_graph_[2] = {};
    bool block_warm_[2] = {};
    bool block_graph_failed_[2] = {};
    const float* ctx_graph_taps_ = nullptr;
    gpu::Graph* context_graph_[8] = {};
    bool ctx_warm_[8] = {};
    bool ctx_graph_failed_[8] = {};
};

}  // namespace strata::core

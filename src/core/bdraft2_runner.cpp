// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// The buffers and stream of the YASAKANI block drafter.
#include "strata/core/bdraft2_runner.hpp"

#include "strata/core/on_device.hpp"
#include "strata/core/plain_model.hpp"
#include "strata/kernels/dflash2.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/platform/env.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace strata::kernels {
void df2_select_path_cutoff(float min_p);
}  // namespace strata::kernels

namespace strata::core {
namespace {
constexpr int B = 8, H = 5120, FF = 17408, Q = 4096, KV = 1024, SLOTS = 2064, RANK = 256;

float bdraft2_path_cutoff_env() {
    const char* e = strata::env_get("DF2_PATH_MIN_P");
    if (e == nullptr || e[0] == '\0') return 0.30f;   // T1-7: GPU cumulative path probability cutoff
    char* end = nullptr;
    const float v = std::strtof(e, &end);
    if (end == e || *end != '\0' || v <= 0.0f) return 0.0f;
    return std::min(v, 0.99f);
}
}  // namespace

Bdraft2Runner::~Bdraft2Runner() { release(); }

bool Bdraft2Runner::taps(const std::string& path, std::vector<int>& result, std::string& err) {
    try {
        const strata::yskn::Container c(path);
        if (c.model().arch != "bdraft2" || c.model().target_layers.size() != 5)
            throw std::runtime_error("bdraft2: invalid tap list");
        result = c.model().target_layers;
        return true;
    } catch (const std::exception& e) { err = e.what(); return false; }
}

void Bdraft2Runner::destroy_graph(int idx) {
    if (idx < 0 || idx > 1 || !block_graph_[idx]) return;
    gpu::graph_destroy(block_graph_[idx]);
    block_graph_[idx] = nullptr;
}

void Bdraft2Runner::destroy_context_graphs() {
    for (int i = 0; i < B; ++i) {
        if (context_graph_[i]) {
            gpu::graph_destroy(context_graph_[i]);
            context_graph_[i] = nullptr;
        }
        ctx_warm_[i] = false;
        ctx_graph_failed_[i] = false;
    }
    ctx_graph_taps_ = nullptr;
}

void Bdraft2Runner::ensure_block_graph(int gi) {
    if (block_graph_[gi] != nullptr || !block_warm_[gi] || block_graph_failed_[gi]) return;
    if (!gpu::stream_sync(stream_) || !gpu::begin_capture(stream_)) {
        block_graph_failed_[gi] = true;
        return;
    }
    bool ok = true;
    try {
        weights_.block(anchor_embedding_, mask_embedding_, anchor_, positions_, rope_, keys_, values_, SLOTS,
                       tags_, epoch_, block_, out_, probabilities_, stream_);
    } catch (const std::exception&) {
        ok = false;
    }
    if (!ok || !gpu::end_capture(stream_, &block_graph_[gi])) {
        if (!ok) gpu::abandon_capture(stream_);
        block_graph_[gi] = nullptr;
        block_graph_failed_[gi] = true;
    }
}

void Bdraft2Runner::ensure_context_graph(const float* taps, int rows) {
    if (rows < 1 || rows > B) return;
    if (ctx_graph_taps_ != nullptr && ctx_graph_taps_ != taps) destroy_context_graphs();
    const int ci = rows - 1;
    if (context_graph_[ci] != nullptr || !ctx_warm_[ci] || ctx_graph_failed_[ci]) return;
    if (!gpu::stream_sync(stream_) || !gpu::begin_capture(stream_)) {
        ctx_graph_failed_[ci] = true;
        return;
    }
    bool ok = true;
    try {
        weights_.context(taps, rows, ctx_positions_, ctx_rope_, keys_, values_, SLOTS, tags_, epoch_, context_,
                         stream_);
    } catch (const std::exception&) {
        ok = false;
    }
    if (ok && gpu::end_capture(stream_, &context_graph_[ci])) {
        ctx_graph_taps_ = taps;
    } else {
        if (!ok) gpu::abandon_capture(stream_);
        context_graph_[ci] = nullptr;
        ctx_graph_failed_[ci] = true;
    }
}

void Bdraft2Runner::release() {
    if (device_ >= 0) {
        const OnDevice on(device_);
        if (stream_) gpu::stream_sync(stream_);
        destroy_graph(0);
        destroy_graph(1);
        destroy_context_graphs();
        weights_.release();
        for (void* p : allocations_) gpu::free(p);
        for (void* p : host_allocs_) gpu::free(p);
    }
    allocations_.clear(); host_allocs_.clear(); history_.reset(); bytes_ = 0; device_ = -1; model_ = nullptr;
    stream_ = nullptr; context_ = {}; block_ = {}; full_ = {}; full_bytes_ = 0; mode_ = Bdraft2Weights::HeadMode::Auto;
    positions_ = nullptr; ctx_positions_ = nullptr; anchor_ = nullptr; epoch_ = nullptr; out_ = nullptr;
    tags_ = nullptr; rope_ = nullptr; ctx_rope_ = nullptr; anchor_embedding_ = nullptr; mask_embedding_ = nullptr;
    probabilities_ = nullptr;
    h_pos_ = nullptr; h_ctx_pos_ = nullptr; h_anchor_ = nullptr; h_epoch_ = nullptr; h_out_ = nullptr;
    h_rope_ = nullptr; h_ctx_rope_ = nullptr; h_emb_ = nullptr; h_prob_ = nullptr; h_log_scales_ = nullptr;
    h_log_q_ = nullptr; d_draw_ = nullptr; h_draw_ = nullptr; d_dists_ = nullptr; h_dists_ = nullptr;
    n_draft_dists_ = 0; last_epoch_ = -1;
    block_warm_[0] = block_warm_[1] = false;
    block_graph_failed_[0] = block_graph_failed_[1] = false;
    ctx_graph_taps_ = nullptr;
    for (int i = 0; i < B; ++i) { context_graph_[i] = nullptr; ctx_warm_[i] = false; ctx_graph_failed_[i] = false; }
}

bool Bdraft2Runner::load(const std::string& path, const std::string& head, PlainModel& model, int device,
                         std::string& err, uint64_t keep_free) {
    release();
    device_ = device; model_ = &model; stream_ = model.stream();
    const OnDevice on(device_);
    try {
        const char* choice = strata::env_get("BDRAFT_SHEAD");
        const std::string mode = choice ? choice : "auto";
        if (mode != "auto" && mode != "on" && mode != "1" && mode != "off" && mode != "0")
            throw std::runtime_error("bdraft2: XESTRATA_BDRAFT_SHEAD must be auto, off or on");
        const bool want_off = mode == "off" || mode == "0";
        const bool want_on = mode == "on" || mode == "1";
        const auto* yskn_head = model.yskn_draft_head();
        const auto raw_head = model.draft_head_view();
        const bool raw_head_ok =
            raw_head.rows != nullptr && raw_head.n_in == (int64_t) model.spec().n_embd && raw_head.n_rows > 0 &&
            (raw_head.type == 30 || raw_head.type == 0 || kernels::native_mmvq_supported(raw_head.type));
        const bool head_optional = !want_on && !want_off && (yskn_head != nullptr || raw_head_ok);
        // Include runner work buffers (KV rings, scratch, full-head staging, allocator margin) and the target's 8-row
        // recurrent state copies in head_keep_free so optional SHEAD only loads when all of them leave keep_free free.
        const uint64_t runner_extra =
            (uint64_t) (5 * 2 * SLOTS * KV) * sizeof(float) + (192ull << 20) + model.window_drafts_bytes(B - 1);
        {
            // Refuse before calling alloc_device if the drafter weights and runner buffers cannot fit (avoids driver
            // OOM error spam on ROCm when a tight GPU runs a large model with --draft dflash2).
            size_t fb = 0, tb = 0;
            if (gpu::mem_info(&fb, &tb)) {
                std::error_code ec;
                const uint64_t dsz = std::filesystem::file_size(path, ec);
                const uint64_t base_need = (ec ? 0 : dsz) + (uint64_t) (5 * 2 * SLOTS * KV) * sizeof(float) + (96ull << 20);
                if (fb < base_need)
                    throw std::runtime_error("bdraft2: needs ~" + std::to_string(base_need >> 20) + " MiB with " +
                                             std::to_string(fb >> 20) + " MiB free");
            }
        }
        if (!weights_.load(path, want_off ? "" : head, device, (int) model.spec().n_embd,
                           (int) model.spec().n_layer, (int) model.vocab(), err, head_optional,
                           keep_free + runner_extra))
            throw std::runtime_error(err);
        if (want_on) {
            if (!weights_.has_shead()) throw std::runtime_error("bdraft2: XESTRATA_BDRAFT_SHEAD=on needs a SHEAD file");
            set_head_mode(Bdraft2Weights::HeadMode::On);
        } else if (want_off || !weights_.has_shead()) {
            set_head_mode(Bdraft2Weights::HeadMode::Off);
        }
        auto alloc = [&](auto*& p, size_t n) {
            using T = std::remove_pointer_t<std::decay_t<decltype(p)>>;
            p = static_cast<T*>(gpu::alloc_device(n * sizeof(T)));
            if (!p) throw std::runtime_error("bdraft2: work buffers do not fit");
            allocations_.push_back(p); bytes_ += n * sizeof(T);
        };
        for (int l = 0; l < 5; ++l) { alloc(keys_[l], (size_t) SLOTS * KV); alloc(values_[l], (size_t) SLOTS * KV); }
        alloc(tags_, SLOTS); alloc(positions_, B); alloc(ctx_positions_, B); alloc(anchor_, 1); alloc(epoch_, 1);
        alloc(out_, B - 1);
        alloc(rope_, (size_t) B * 128); alloc(ctx_rope_, (size_t) B * 128); alloc(anchor_embedding_, H); alloc(mask_embedding_, H);
        alloc(probabilities_, B - 1);
        alloc(context_.fc, (size_t) B * H); alloc(context_.normalized, (size_t) B * H); alloc(context_.key, (size_t) B * KV);
        alloc(context_.value, (size_t) B * KV); alloc(context_.quantized, (size_t) B * H); alloc(context_.scales, (size_t) B * H / 512);
        context_.projection = gpu::alloc_device(weights_.scratch_bytes());
        if (!context_.projection) throw std::runtime_error("bdraft2: projection scratch does not fit");
        allocations_.push_back(context_.projection); bytes_ += weights_.scratch_bytes();
        block_.projection = context_.projection;
        if (mode_ != Bdraft2Weights::HeadMode::On) {
            const auto* target_head = model.yskn_draft_head();
            Bdraft2Weights::FullHead full;
            const uint64_t before = bytes_;
            int64_t logit_cols = model.vocab();
            if (target_head != nullptr) {
                full.weights = target_head;
                const size_t full_scratch = strata::kernels::yskn_scratch_bytes(*target_head, B - 1);
                full.projection = gpu::alloc_device(full_scratch);
                if (!full.projection) throw std::runtime_error("bdraft2: full head scratch does not fit");
                allocations_.push_back(full.projection); bytes_ += full_scratch;
            } else {
                const auto hv = model.draft_head_view();
                if (hv.rows == nullptr || hv.n_in != H || hv.n_rows <= 0 ||
                    (hv.type != 30 && hv.type != 0 && !kernels::native_mmvq_supported(hv.type)))
                    throw std::runtime_error("bdraft2: the target has no compatible output head");
                if ((hv.n_rows + kernels::kDf2TopBlocks - 1) / kernels::kDf2TopBlocks > 4096)
                    throw std::runtime_error("bdraft2: the target head has too many rows for top-k");
                full.raw_rows = hv.rows;
                full.raw_type = hv.type;
                full.raw_n_in = (int) hv.n_in;
                full.raw_n_rows = (int) hv.n_rows;
                full.vocab_dev = hv.vocab_dev;
                logit_cols = hv.n_rows;
                if (hv.type != 30 && hv.type != 0) {
                    const size_t q8_bytes = kernels::native_q8_1_rows_bytes(H, B - 1);
                    full.projection = gpu::alloc_device(q8_bytes);
                    if (!full.projection) throw std::runtime_error("bdraft2: full head scratch does not fit");
                    allocations_.push_back(full.projection); bytes_ += q8_bytes;
                }
            }
            alloc(full.logits, (size_t) (B - 1) * (size_t) logit_cols);
            alloc(full.top_scratch, (size_t) (B - 1) * kernels::kDf2TopBlocks * kernels::kDf2TopK * 2);
            weights_.set_full_head(full);
            full_ = full;
            full_bytes_ = bytes_ - before;
        }
        alloc(block_.h, (size_t) B * H); alloc(block_.normalized, (size_t) B * H); alloc(block_.conv, (size_t) B * H);
        alloc(block_.dynamic, (size_t) B * H / 4); alloc(block_.output, (size_t) B * H);
        alloc(block_.q, (size_t) B * Q); alloc(block_.qnorm, (size_t) B * Q); alloc(block_.k, (size_t) B * KV); alloc(block_.knorm, (size_t) B * KV);
        alloc(block_.v, (size_t) B * KV); alloc(block_.attention, (size_t) B * Q);
        alloc(block_.gate, (size_t) B * FF); alloc(block_.up, (size_t) B * FF); alloc(block_.glu, (size_t) B * FF); alloc(block_.final, (size_t) (B - 1) * H);
        alloc(block_.hp, (size_t) (B - 1) * RANK); alloc(block_.part, (size_t) kernels::kDf2PartChunks * 8 * 32 * 130);
        alloc(block_.scores, (size_t) (B - 1) * 16); alloc(block_.ids, (size_t) (B - 1) * 16);
        alloc(d_draw_, 1); alloc(d_dists_, B - 1);
        block_.draw = d_draw_;
        block_.out_dists = d_dists_;
        auto alloc_h = [&](auto*& p, size_t n) {
            using T = std::remove_pointer_t<std::decay_t<decltype(p)>>;
            if (!gpu::alloc_host(&p, n * sizeof(T))) throw std::runtime_error("bdraft2: host staging allocation failed");
            host_allocs_.push_back(p);
        };
        alloc_h(h_pos_, B); alloc_h(h_ctx_pos_, B); alloc_h(h_rope_, (size_t) B * 128); alloc_h(h_ctx_rope_, (size_t) B * 128);
        alloc_h(h_emb_, H); alloc_h(h_anchor_, 1); alloc_h(h_epoch_, 1); alloc_h(h_out_, B - 1);
        alloc_h(h_prob_, B - 1); alloc_h(h_log_q_, (size_t) B * H); alloc_h(h_log_scales_, (size_t) B * H / 512);
        alloc_h(h_draw_, 1); alloc_h(h_dists_, B - 1);
        std::memset(h_draw_, 0, sizeof(*h_draw_));
        std::memset(h_dists_, 0, (size_t) (B - 1) * sizeof(*h_dists_));
        history_.init(H, 512, SLOTS, weights_.model().window);
        bool log_on = true;
        if (const char* e = strata::env_get("DF2_RING_LOG"); e && e[0] == '0') log_on = false;
        uint64_t budget = 256ull << 20;
        if (const char* e = strata::env_get("DF2_LOG_MIB"); e && *e)
            budget = (uint64_t) std::max<long>(0, std::strtol(e, nullptr, 10)) << 20;
        history_.configure(log_on, budget);
        if (!model.embed_token(weights_.model().mask_token, h_emb_) ||
            !gpu::copy_async(mask_embedding_, h_emb_, H * sizeof(float), stream_, "bdraft2 mask") ||
            !gpu::memset_async(d_draw_, 0, sizeof(*d_draw_), stream_) ||
            !gpu::memset_async(d_dists_, 0, (size_t) (B - 1) * sizeof(*d_dists_), stream_) ||
            !gpu::memset_async(tags_, 0xff, SLOTS * sizeof(int64_t), stream_) || !epoch(history_.epoch(), err) ||
            !gpu::stream_sync(stream_)) throw std::runtime_error("bdraft2: initial buffers");
        strata::kernels::df2_select_path_cutoff(bdraft2_path_cutoff_env());
        return true;
    } catch (const std::exception& e) { err = e.what(); release(); return false; }
}

bool Bdraft2Runner::release_full_head(std::string& err) {
    if (!loaded() || !weights_.uses_shead()) { err = "bdraft2: the full head is in use"; return false; }
    const OnDevice on(device_);
    destroy_graph(0);
    if (!gpu::stream_sync(stream_)) { err = "bdraft2: full head is still in use"; return false; }
    const std::initializer_list<void*> buffers = {full_.projection, full_.logits, full_.top_scratch};
    for (void* p : buffers)
        if (p && std::find(allocations_.begin(), allocations_.end(), p) == allocations_.end()) {
            err = "bdraft2: unknown full head allocation"; return false;
        }
    for (void* p : buffers) {
        if (!p) continue;
        gpu::free(p);
        allocations_.erase(std::find(allocations_.begin(), allocations_.end(), p));
    }
    bytes_ -= full_bytes_;
    full_ = {}; full_bytes_ = 0;
    weights_.set_full_head(full_);
    return true;
}

bool Bdraft2Runner::finish_head_choice(bool use_shead, std::string& err) {
    if (!loaded() || !head_auto()) { err = "bdraft2: the head choice is not automatic"; return false; }
    const OnDevice on(device_);
    destroy_graph(use_shead ? 0 : 1);
    if (!gpu::stream_sync(stream_)) { err = "bdraft2: head choice synchronization"; return false; }
    weights_.set_probe_shead(use_shead);
    return use_shead ? release_full_head(err) : weights_.release_shead(err);
}

bool Bdraft2Runner::begin_request(const int32_t* ids, int64_t n, int64_t resume, bool* cold, std::string& err) {
    std::string replay_error;
    if (!begin_request(history_, ids, n, resume, cold, replay_error, err)) return false;
    if (!replay_error.empty())
        std::fprintf(stderr, "xestrata bdraft2: %s: the ring starts over for this request\n", replay_error.c_str());
    return true;
}

bool Bdraft2Runner::context(const float* taps, int64_t rows, int64_t pos0, std::string& err) {
    if (!loaded() || !taps || rows < 0 || pos0 < 0 || pos0 > std::numeric_limits<int32_t>::max() - rows) {
        err = "bdraft2: invalid context"; return false;
    }
    if (rows == 0) return true;
    try {
        // Batched prompt path (WS4): dequantize fc (in 5 tap strips) and each layer's k/v once per chunk and run
        // through shared FP16 matrix engines (xmx_gemm) with a single stream_sync per chunk instead of 256 8-row syncs.
        if (rows >= 32) {
            const OnDevice on(device_);
            size_t fb = 0, tb = 0;
            const bool have_mem = gpu::mem_info(&fb, &tb);
            const size_t w16_bytes = (size_t) H * (size_t) H * sizeof(uint16_t);
            const size_t per_row_bytes = (size_t) H * sizeof(uint16_t) + (size_t) H * sizeof(float) +
                                         (size_t) (2 * KV) * sizeof(float) + (size_t) H +
                                         (size_t) (H / 512) * sizeof(float) + sizeof(int32_t) + 128 * sizeof(float);
            int64_t chunk = 0;
            for (int64_t cand : {std::min<int64_t>(rows, 2048), std::min<int64_t>(rows, 512),
                                 std::min<int64_t>(rows, 128)}) {
                const size_t need = w16_bytes + (size_t) cand * per_row_bytes;
                if (!have_mem || fb >= need + (96ull << 20)) {
                    chunk = cand;
                    break;
                }
            }
            if (chunk >= 32) {
                if (!epoch(history_.epoch(), err)) return false;
                std::vector<void*> tmp_dev;
                auto free_tmp = [&] {
                    for (void* p : tmp_dev) gpu::free(p);
                    tmp_dev.clear();
                };
                auto alloc_tmp = [&](auto*& p, size_t n) -> bool {
                    using T = std::remove_pointer_t<std::decay_t<decltype(p)>>;
                    p = static_cast<T*>(gpu::alloc_device(n * sizeof(T)));
                    if (!p) return false;
                    tmp_dev.push_back(p);
                    return true;
                };
                Bdraft2Weights::BatchContextWorkspace bw{};
                int32_t* d_pos = nullptr;
                float* d_rope = nullptr;
                const bool ok_alloc =
                    alloc_tmp(bw.w16, (size_t) H * H) && alloc_tmp(bw.x16, (size_t) chunk * H) &&
                    alloc_tmp(bw.fc, (size_t) chunk * H) && alloc_tmp(bw.key, (size_t) chunk * KV) &&
                    alloc_tmp(bw.value, (size_t) chunk * KV) && alloc_tmp(bw.quantized, (size_t) chunk * H) &&
                    alloc_tmp(bw.scales, (size_t) chunk * (H / 512)) && alloc_tmp(d_pos, (size_t) chunk) &&
                    alloc_tmp(d_rope, (size_t) chunk * 128);
                if (ok_alloc) {
                    try {
                        std::vector<int32_t> h_pos((size_t) chunk);
                        std::vector<float> h_rope((size_t) chunk * 128);
                        std::vector<int8_t> h_q((size_t) chunk * H);
                        std::vector<float> h_s((size_t) chunk * (H / 512));
                        for (int64_t r = 0; r < rows; r += chunk) {
                            const int count = (int) std::min<int64_t>(chunk, rows - r);
                            for (int i = 0; i < count; ++i) h_pos[(size_t) i] = (int32_t) (pos0 + r + i);
                            kernels::df2_rope_table_cpu(h_pos.data(), count, weights_.model().rope_theta, h_rope.data());
                            if (!gpu::copy_async(d_pos, h_pos.data(), (size_t) count * sizeof(int32_t), stream_,
                                                 "bdraft2 batch pos") ||
                                !gpu::copy_async(d_rope, h_rope.data(), (size_t) count * 128 * sizeof(float), stream_,
                                                 "bdraft2 batch rope"))
                                throw std::runtime_error("bdraft2: batch context staging");
                            weights_.context_batch(taps + (size_t) r * 5 * H, count, d_pos, d_rope, keys_, values_,
                                                   SLOTS, tags_, epoch_, bw, stream_);
                            if (!gpu::copy_async(h_q.data(), bw.quantized, (size_t) count * H, stream_,
                                                 "bdraft2 batch log") ||
                                !gpu::copy_async(h_s.data(), bw.scales, (size_t) count * (H / 512) * sizeof(float),
                                                 stream_, "bdraft2 batch log") ||
                                !gpu::stream_sync(stream_))
                                throw std::runtime_error("bdraft2: batch context sync");
                            history_.commit(pos0 + r, count, h_q.data(), h_s.data());
                        }
                        free_tmp();
                        return true;
                    } catch (...) {
                        gpu::stream_sync(stream_);
                        free_tmp();
                        throw;
                    }
                }
                free_tmp();
            }
        }
        // Fast graph-captured context-only path for 1..B rows (used when Copy D0 skips neural block drafting):
        // reuses the captured context_graph_[ci] and pinned h_log_q_/h_log_scales_ with zero heap allocations.
        if (rows >= 1 && rows <= B) {
            const OnDevice on(device_);
            if (!epoch(history_.epoch(), err)) return false;
            const int count = (int) rows;
            const int ci = count - 1;
            ensure_context_graph(taps, count);
            int32_t cpos[B];
            for (int i = 0; i < count; ++i) cpos[i] = (int32_t) (pos0 + i);
            if (!stage_positions(cpos, count, h_ctx_pos_, h_ctx_rope_, ctx_positions_, ctx_rope_, err)) return false;
            if (context_graph_[ci] != nullptr) {
                if (!gpu::graph_launch(context_graph_[ci], stream_))
                    throw std::runtime_error("bdraft2: context graph launch");
            } else {
                weights_.context(taps, count, ctx_positions_, ctx_rope_, keys_, values_, SLOTS, tags_, epoch_,
                                 context_, stream_);
                ctx_warm_[ci] = true;
                ctx_graph_taps_ = taps;
            }
            const size_t q_bytes = (size_t) count * H;
            const size_t s_bytes = (size_t) count * (H / 512) * sizeof(float);
            if (!gpu::copy_async(h_log_q_, context_.quantized, q_bytes, stream_, "bdraft2 log") ||
                !gpu::copy_async(h_log_scales_, context_.scales, s_bytes, stream_, "bdraft2 log") ||
                !gpu::stream_sync(stream_))
                throw std::runtime_error("bdraft2: context sync");
            history_.commit(pos0, count, h_log_q_, h_log_scales_);
            return true;
        }
        for (int64_t r = 0; r < rows; r += B) {
            const int count = (int) std::min<int64_t>(B, rows - r);
            if (!commit_context(history_, taps + (size_t) r * 5 * H, count, pos0 + r, err)) return false;
        }
        return true;
    } catch (const std::exception& e) { err = e.what(); return false; }
}

bool Bdraft2Runner::draft(const float* taps, int rows, int64_t pos0, int32_t anchor, int32_t* drafts,
                          float* probabilities, std::string& err) {
    if (rows < 1 || rows > B) return context(taps, rows, pos0, err) && draft(anchor, pos0 + rows, drafts, probabilities, err);
    if (!loaded() || !taps || !drafts || !probabilities || pos0 < 0 ||
        pos0 > std::numeric_limits<int32_t>::max() - rows - B) {
        err = "bdraft2: invalid draft"; return false;
    }
    try {
        const OnDevice on(device_);
        if (!epoch(history_.epoch(), err)) return false;
        const int ci = rows - 1;
        const int gi = weights_.uses_shead() ? 1 : 0;
        ensure_context_graph(taps, rows);
        ensure_block_graph(gi);
        int32_t cpos[B], bpos[B];
        for (int i = 0; i < rows; ++i) cpos[i] = (int32_t) pos0 + i;
        const int64_t bpos0 = pos0 + rows;
        for (int i = 0; i < B; ++i) bpos[i] = (int32_t) bpos0 + i;
        *h_anchor_ = anchor;
        if (!model_->embed_token(anchor, h_emb_) ||
            !stage_positions(cpos, rows, h_ctx_pos_, h_ctx_rope_, ctx_positions_, ctx_rope_, err))
            throw std::runtime_error(err.empty() ? "bdraft2: context staging" : err);
        if (context_graph_[ci] != nullptr) {
            if (!gpu::graph_launch(context_graph_[ci], stream_)) throw std::runtime_error("bdraft2: context graph launch");
        } else {
            weights_.context(taps, rows, ctx_positions_, ctx_rope_, keys_, values_, SLOTS, tags_, epoch_, context_,
                             stream_);
            ctx_warm_[ci] = true;
            ctx_graph_taps_ = taps;
        }
        const bool draw_on = coupled_draft_ && !draft_sp_.greedy && draft_sp_.temperature > 0.0f &&
                             draft_verify_traversal_active();
        *h_draw_ = kernels::make_df2_select_draw(draft_sp_, (uint64_t) bpos0, weights_.model().vocab, draw_on);
        const size_t q_bytes = (size_t) rows * H;
        const size_t s_bytes = (size_t) rows * (H / 512) * sizeof(float);
        if (!gpu::copy_async(h_log_q_, context_.quantized, q_bytes, stream_, "bdraft2 log") ||
            !gpu::copy_async(h_log_scales_, context_.scales, s_bytes, stream_, "bdraft2 log") ||
            !stage_positions(bpos, B, h_pos_, h_rope_, positions_, rope_, err) ||
            !gpu::copy_async(anchor_embedding_, h_emb_, H * sizeof(float), stream_, "bdraft2 anchor") ||
            !gpu::copy_async(anchor_, h_anchor_, sizeof anchor, stream_, "bdraft2 anchor") ||
            !gpu::copy_async(d_draw_, h_draw_, sizeof(*h_draw_), stream_, "bdraft2 draw"))
            throw std::runtime_error("bdraft2: draft staging");
        if (block_graph_[gi] != nullptr) {
            if (!gpu::graph_launch(block_graph_[gi], stream_)) throw std::runtime_error("bdraft2: graph launch");
        } else {
            weights_.block(anchor_embedding_, mask_embedding_, anchor_, positions_, rope_, keys_, values_, SLOTS, tags_,
                           epoch_, block_, out_, probabilities_, stream_);
            block_warm_[gi] = true;
        }
        if (!gpu::copy_async(h_out_, out_, (B - 1) * sizeof(int32_t), stream_, "bdraft2 result") ||
            !gpu::copy_async(h_prob_, probabilities_, (B - 1) * sizeof(float), stream_, "bdraft2 result") ||
            (draw_on && !gpu::copy_async(h_dists_, d_dists_, (size_t) (B - 1) * sizeof(*h_dists_), stream_,
                                         "bdraft2 dists")) ||
            !gpu::stream_sync(stream_)) throw std::runtime_error("bdraft2: draft result");
        history_.commit(pos0, rows, h_log_q_, h_log_scales_);
        std::memcpy(drafts, h_out_, (B - 1) * sizeof(int32_t));
        std::memcpy(probabilities, h_prob_, (B - 1) * sizeof(float));
        n_draft_dists_ = 0;
        if (draw_on) {
            for (int i = 0; i < B - 1; ++i) {
                strata::spec::draft_dist_from_device(h_dists_[i], draft_dists_[i]);
                if (draft_dists_[i].status == 1 && i == n_draft_dists_) ++n_draft_dists_;
            }
        }
        return true;
    } catch (const std::exception& e) { gpu::stream_sync(stream_); err = e.what(); return false; }
}

bool Bdraft2Runner::epoch(int32_t value, std::string& err) {
    if (value == last_epoch_) return true;
    const OnDevice on(device_);
    if (!epoch_ || !h_epoch_ || value < 0) { err = "bdraft2: epoch update"; return false; }
    *h_epoch_ = value;
    if (!gpu::copy_async(epoch_, h_epoch_, sizeof value, stream_, "bdraft2 epoch") || !gpu::stream_sync(stream_)) {
        err = "bdraft2: epoch update"; return false;
    }
    last_epoch_ = value;
    return true;
}

bool Bdraft2Runner::stage_positions(const int32_t* positions, int rows, int32_t* h_pos, float* h_rope, int32_t* d_pos,
                                    float* d_rope, std::string& err) {
    std::memcpy(h_pos, positions, (size_t) rows * sizeof(int32_t));
    kernels::df2_rope_table_cpu(h_pos, rows, weights_.model().rope_theta, h_rope);
    if (!gpu::copy_async(d_pos, h_pos, (size_t) rows * sizeof(int32_t), stream_, "bdraft2 positions") ||
        !gpu::copy_async(d_rope, h_rope, (size_t) rows * 128 * sizeof(float), stream_, "bdraft2 rope")) {
        gpu::stream_sync(stream_); err = "bdraft2: positions"; return false;
    }
    return true;
}

bool Bdraft2Runner::context(const float* taps, int rows, int64_t pos0, std::vector<int8_t>& q,
                            std::vector<float>& scales, std::string& err) {
    if (!loaded() || !taps || rows < 1 || rows > B || pos0 < 0 || pos0 > std::numeric_limits<int32_t>::max() - rows) {
        err = "bdraft2: invalid context"; return false;
    }
    try {
        const OnDevice on(device_);
        int32_t positions[B];
        for (int i = 0; i < rows; ++i) positions[i] = (int32_t) pos0 + i;
        if (!stage_positions(positions, rows, h_ctx_pos_, h_ctx_rope_, ctx_positions_, ctx_rope_, err)) return false;
        weights_.context(taps, rows, ctx_positions_, ctx_rope_, keys_, values_, SLOTS, tags_, epoch_, context_, stream_);
        q.resize((size_t) rows * H); scales.resize((size_t) rows * H / 512);
        if (!gpu::copy_async(q.data(), context_.quantized, q.size(), stream_, "bdraft2 log") ||
            !gpu::copy_async(scales.data(), context_.scales, scales.size() * sizeof(float), stream_, "bdraft2 log") ||
            !gpu::stream_sync(stream_)) throw std::runtime_error("bdraft2: context or log copy");
        return true;
    } catch (const std::exception& e) { gpu::stream_sync(stream_); err = e.what(); return false; }
}

bool Bdraft2Runner::replay(const int8_t* q, const float* scales, const int32_t* positions, int rows, std::string& err) {
    if (!loaded() || !q || !scales || !positions || rows < 1 || rows > B) { err = "bdraft2: invalid replay"; return false; }
    try {
        const OnDevice on(device_);
        if (!stage_positions(positions, rows, h_ctx_pos_, h_ctx_rope_, ctx_positions_, ctx_rope_, err) ||
            !gpu::copy_async(context_.quantized, q, (size_t) rows * H, stream_, "bdraft2 replay") ||
            !gpu::copy_async(context_.scales, scales, (size_t) rows * H / 512 * sizeof(float), stream_, "bdraft2 replay")) {
            gpu::stream_sync(stream_); err = "bdraft2: replay staging"; return false;
        }
        weights_.context_replay(context_.quantized, context_.scales, rows, ctx_positions_, ctx_rope_, keys_, values_,
                                SLOTS, tags_, epoch_, context_, stream_);
        if (!gpu::stream_sync(stream_)) throw std::runtime_error("bdraft2: replay");
        return true;
    } catch (const std::exception& e) { gpu::stream_sync(stream_); err = e.what(); return false; }
}

bool Bdraft2Runner::draft(int32_t anchor, int64_t position, int32_t* drafts, float* probabilities, std::string& err) {
    if (!loaded() || !drafts || !probabilities || position < 0 || position > std::numeric_limits<int32_t>::max() - B) {
        err = "bdraft2: invalid draft"; return false;
    }
    try {
        const OnDevice on(device_);
        if (!epoch(history_.epoch(), err)) return false;
        const int gi = weights_.uses_shead() ? 1 : 0;
        ensure_block_graph(gi);
        int32_t positions[B];
        for (int i = 0; i < B; ++i) positions[i] = (int32_t) position + i;
        *h_anchor_ = anchor;
        const bool draw_on = coupled_draft_ && !draft_sp_.greedy && draft_sp_.temperature > 0.0f &&
                             draft_verify_traversal_active();
        *h_draw_ = kernels::make_df2_select_draw(draft_sp_, (uint64_t) position, weights_.model().vocab, draw_on);
        if (!model_->embed_token(anchor, h_emb_) ||
            !stage_positions(positions, B, h_pos_, h_rope_, positions_, rope_, err) ||
            !gpu::copy_async(anchor_embedding_, h_emb_, H * sizeof(float), stream_, "bdraft2 anchor") ||
            !gpu::copy_async(anchor_, h_anchor_, sizeof anchor, stream_, "bdraft2 anchor") ||
            !gpu::copy_async(d_draw_, h_draw_, sizeof(*h_draw_), stream_, "bdraft2 draw"))
            throw std::runtime_error("bdraft2: anchor staging");
        if (block_graph_[gi] != nullptr) {
            if (!gpu::graph_launch(block_graph_[gi], stream_)) throw std::runtime_error("bdraft2: graph launch");
        } else {
            weights_.block(anchor_embedding_, mask_embedding_, anchor_, positions_, rope_, keys_, values_, SLOTS, tags_,
                           epoch_, block_, out_, probabilities_, stream_);
            block_warm_[gi] = true;
        }
        if (!gpu::copy_async(h_out_, out_, (B - 1) * sizeof(int32_t), stream_, "bdraft2 result") ||
            !gpu::copy_async(h_prob_, probabilities_, (B - 1) * sizeof(float), stream_, "bdraft2 result") ||
            (draw_on && !gpu::copy_async(h_dists_, d_dists_, (size_t) (B - 1) * sizeof(*h_dists_), stream_,
                                         "bdraft2 dists")) ||
            !gpu::stream_sync(stream_)) throw std::runtime_error("bdraft2: draft result");
        std::memcpy(drafts, h_out_, (B - 1) * sizeof(int32_t));
        std::memcpy(probabilities, h_prob_, (B - 1) * sizeof(float));
        n_draft_dists_ = 0;
        if (draw_on) {
            for (int i = 0; i < B - 1; ++i) {
                strata::spec::draft_dist_from_device(h_dists_[i], draft_dists_[i]);
                if (draft_dists_[i].status == 1 && i == n_draft_dists_) ++n_draft_dists_;
            }
        }
        return true;
    } catch (const std::exception& e) { gpu::stream_sync(stream_); err = e.what(); return false; }
}

}  // namespace strata::core

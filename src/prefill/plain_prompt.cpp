// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/prefill/plain_prompt.cpp - PlainModel::prompt: a plain model's prompt in chunks of batched products.
//
// The block of plain_model.cpp, T tokens at a time: every projection a matrix product of the chunk's rows by the weight
// dequantized to FP16 (Gemm::native), the GDN conv and recurrence walking the chunk inside their kernels (the prompt
// path's, kernels.hpp), and the routed experts grouped by expert - each expert's weights read once for all the tokens
// routed to it, from its VRAM slot or copied from RAM, dequantized to FP16 and multiplied in one grouped product per
// group of experts.  The norms with the rotation, the gate, the K/V append, the attention over every cell, the router
// and the combine are the decode's kernels, called over the chunk's rows.
//
// The state is left as the windows leave it: the GDN recurrent state and conv history (the same layouts), the K/V
// cells of the chunk's positions.  The decode then continues at the next position.
#include "strata/core/conversation_arena.hpp"
#include "strata/core/kv_host_dma.hpp"
#include "strata/core/plain_model.hpp"
#include "strata/core/vision_loan.hpp"
#include "strata/core/peer_link.hpp"
#include "strata/core/stage_handoff.hpp"
#include "kv_stage_prefetch.hpp"
#include "strata/core/probe_cache.hpp"
#include "strata/core/stream_watch.hpp"
#include "strata/core/plain_cpu.hpp"
#include "strata/core/expert_tier.hpp"

#include "strata/core/gpu.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/per_device.hpp"
#include "strata/core/runtime.hpp"
#include "strata/core/timed_choice.hpp"
#include "strata/core/tune_cache.hpp"
#include "strata/core/twindex_capture.hpp"
#include "strata/prefill/act_contract.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/cvec.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/kernels/yskn.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/expert_act.hpp"
#include "strata/kernels/flash_attn.hpp"
#include "strata/kernels/glm5.hpp"
#include "strata/kernels/i8_gemm.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/iq_mmq.hpp"
#include "strata/kernels/iqr.hpp"
#include "strata/kernels/rad_ops.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/moe_route.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/prompt_attn.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/rope.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/kv_i4r.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_tcq.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/loop_ops.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/rope_scaling.hpp"
#include "strata/kernels/router_top10.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/matrix_report.hpp"
#include "strata/kernels/rows_i8.hpp"
#include "strata/kernels/xmx_gemm.hpp"
#include "strata/prefill/act_contract.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/moe_mmq.hpp"
#include "strata/prefill/prefill.hpp"
#include "strata/prefill/kernels.hpp"
#include "strata/prefill/share_rules.hpp"
#include "strata/platform/env.hpp"
#include "plain_prompt.hpp"
#include "other_prefill.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <thread>
#include <tuple>
#include <vector>

namespace strata::core {

namespace k = strata::kernels;

namespace {

bool dense_int8_env() {   // STRATA_PLAIN_DENSE_MMQ=0: every dense product through Gemm::native
    static const bool on = [] {
        const char* v = strata::env_get("PLAIN_DENSE_MMQ");
        return v == nullptr || std::strtol(v, nullptr, 10) != 0;
    }();
    return on;
}

// 2-projection MoE (!spec.moe_has_gate, e.g. Nemotron-Labs-Image-30B-A3B with ff=1856, N=2688):
// PlainModel::prompt_int8() stays gated on moe_has_gate, while prompt_carve still allocates xq/hq/identity/gu/hh/parts.
// With iq_mmq N-tail support (w_rows % 64 == 0), these layers run directly on int8 tensor cores too.
bool nogate_int8_ok(const ModelSpec& s, bool has_bufs) {
    if (s.moe_has_gate || !has_bufs) return false;
    const char* v = strata::env_get("PLAIN_MMQ");
    if (v != nullptr && std::strtol(v, nullptr, 10) == 0) return false;
    if (!prefill::mmq::chosen()) return false;
    const int64_t N = s.n_embd, FF = s.n_ff_exp;
    if (N % 64 != 0 || FF % 64 != 0) return false;
    const auto& lay = k::cpu::expert_layout();
    if (!lay.native || lay.fmt.empty()) return false;
    for (const auto& f : lay.fmt)
        if (f.has_gate || f.up_off != 0 || !k::iq_mmq_type_ok(f.gu_type) || !k::iq_mmq_type_ok(f.d_type))
            return false;
    return true;
}

enum class PlainLmMode { Off, Auto, Force };

PlainLmMode plain_lm_mode() {
    static const PlainLmMode v = [] {
        const char* e = strata::env_get("PREFILL_LAYER_MAJOR");
        if (e == nullptr || e[0] == '\0' || std::strcmp(e, "auto") == 0) return PlainLmMode::Auto;
        if (std::strcmp(e, "0") == 0 || std::strcmp(e, "off") == 0) return PlainLmMode::Off;
        if (std::strcmp(e, "1") == 0 || std::strcmp(e, "on") == 0) return PlainLmMode::Force;
        return std::strtol(e, nullptr, 10) != 0 ? PlainLmMode::Force : PlainLmMode::Off;
    }();
    return v;
}

int64_t plain_lm_tokens_env() {
    static const int64_t v = [] {
        const char* e = strata::env_get("PREFILL_LM_TOKENS");
        return e != nullptr ? (int64_t) std::strtoll(e, nullptr, 10) : (int64_t) 0;
    }();
    return v;
}

int plain_lm_r_env() {   // 0 auto, 1 vram, 2 host
    static const int v = [] {
        const char* e = strata::env_get("PREFILL_LM_R");
        if (e == nullptr) return 0;
        return std::strcmp(e, "vram") == 0 ? 1 : std::strcmp(e, "host") == 0 ? 2 : 0;
    }();
    return v;
}

int64_t plain_lm_margin_bytes() {
    static const int64_t v = [] {
        const char* e = strata::env_get("PREFILL_LM_MARGIN_MIB");
        return (e != nullptr ? (int64_t) std::strtoll(e, nullptr, 10) : (int64_t) 96) << 20;
    }();
    return v;
}

bool plain_lm_even_env() {
    static const bool v = [] {
        const char* e = strata::env_get("PREFILL_LM_EVEN");
        return !(e != nullptr && e[0] == '0');
    }();
    return v;
}

constexpr int64_t kPlainLmDefaultTokens = 8192;
int64_t plain_lm_entries_max(int64_t n_expert, int64_t rows, int64_t G) {
    return n_expert + rows / std::max<int64_t>(G, 1) + 2;
}
int64_t plain_lm_table_ints(int64_t n_expert, int64_t rows, int64_t G) {
    return 5 * rows + 3 * plain_lm_entries_max(n_expert, rows, G);
}

}  // namespace


void PlainModel::prompt_gemm_free(PromptGemm* g) { delete g; }

PlainModel::PromptGemm& PlainModel::prompt_gemm() {
    if (!prompt_gemm_) {
        prompt_gemm_ = std::unique_ptr<PromptGemm, void (*)(PromptGemm*)>(new PromptGemm, &PlainModel::prompt_gemm_free);
        prompt_gemm_->gemm.init_external(cs_, pb_.gemm_scratch, pb_.gemm_elems);
        PromptGemm& g = *prompt_gemm_;
        // the copies on a stream of their own, but not through the first Level Zero adapter (the processor's own
        // graphics, plain_generate.cpp): there a product's wait on the copy stream's event hung now and then, about one
        // prompt in ten on the UHD 770, and none in 15 without it (llm-jp-4.1 Q4_K_M, 2026-10-19)
        const char* v2 = std::getenv("SYCL_UR_USE_LEVEL_ZERO_V2");
        if (v2 == nullptr || std::strcmp(v2, "0") != 0 ||
            strata::core::Runtime::get().device().get_backend() != sycl::backend::ext_oneapi_level_zero)
            g.xs = strata::gpu::stream_create();
        for (int h = 0; h < 2; ++h) {
            if (!strata::gpu::event_create(&g.ready[h])) g.ready[h] = nullptr;
            if (!strata::gpu::event_create(&g.used[h])) g.used[h] = nullptr;
        }
        // without them the copies stay on the compute stream, in order with the products
    }
    return *prompt_gemm_;
}

bool PlainModel::prompt_borrow(int64_t T, std::string& err) {
    if (!settle_swaps(true, err)) return false;   // the tier's copies may still be writing the slots lent below
    if (complement_ != nullptr && !complement_->sync_and_clear_cold_backups()) {
        err = "plain prompt: cold backup background DMA failed to synchronize";
        return false;
    }
    suspend_decode_kv_boost();
    if (dense_) {   // no tier: the buffers of its own (open_dense), in even chunks of up to their length
        if (borrow_first_ >= 0 || prompt_dev_.at.empty() || prompt_dev_T_ < 1) {
            err = "plain prompt: no buffers for the prompt's chunks";
            return false;
        }
        const int64_t pieces = (T + prompt_dev_T_ - 1) / prompt_dev_T_;
        uint64_t db = 0, hb = 0;
        borrow_short_ = false;
        borrowed_res_.clear();
        borrow_first_ = 0;
        prompt_carve((T + pieces - 1) / pieces, pb_, nullptr, (uint8_t*) prompt_host_, db, hb, &prompt_dev_);
        PromptGemm& g = prompt_gemm();
        g.gemm.rebind(pb_.gemm_scratch, pb_.gemm_elems);
        g.identity = false;
        return true;
    }
    if (lend_prompt_refill_enabled()) prompt_refill_seen_ = prompt_routed_;
    const int64_t L = n_moe_, E = spec_.n_expert, n = cache_.slots();   // the live slots (--vram-elastic's shrinks)
    const uint64_t* off = cache_.slot_offsets();
    if (borrow_first_ >= 0 || off == nullptr || L <= 0 || n < 2) { err = "plain prompt: no tier to borrow from"; return false; }
    // the chunk's device bytes from the tier's last slots: halved until they take at most the share lend_lowest
    // allows, within its last piece (the slots lie back to back only inside one)
    borrow_short_ = false;
    borrow_pieces_ = PromptPieces{};
    uint64_t db = 0, hb = 0;
    const int64_t want = T;
    int64_t first = n;
    const int64_t lowest = lend_lowest(n);
    const int64_t least = std::clamp<int64_t>(want, 1, 16);   // a prompt under 16 tokens: one chunk of its length
    for (;; T /= 2) {
        if (T < least) break;
        prompt_carve(T, pb_, nullptr, nullptr, db, hb);
        if (plan_tier_borrow(T, first, &borrow_pieces_)) break;
    }
    // the buffers of their own when their chunk is no shorter than the borrowed one: no slot lent, prompt_return
    // gives back none
    if (!prompt_dev_.at.empty() && (T < least || std::min(want, prompt_dev_T_) >= T)) {
        const int64_t pieces = (want + prompt_dev_T_ - 1) / prompt_dev_T_;   // even chunks: no short last one
        T = (want + pieces - 1) / pieces;
        borrowed_res_.clear();
        borrow_first_ = n;
        prompt_carve(T, pb_, nullptr, (uint8_t*) prompt_host_, db, hb, &prompt_dev_);
        PromptGemm& g = prompt_gemm();
        g.gemm.rebind(pb_.gemm_scratch, pb_.gemm_elems);
        g.identity = false;
        return true;
    }
    if (T < least) {
        const int64_t total_b = cache_.bytes_of(n);
        const int64_t lend_b = std::max<int64_t>(0, total_b - cache_.bytes_of(lowest));
        err = "plain prompt: the VRAM tier is too small for the prompt's buffers (" + std::to_string(least) +
              " tokens need " + std::to_string(db >> 20) + " MiB, the tier lends at most " +
              std::to_string(lend_b >> 20) + " MiB of its " + std::to_string(total_b >> 20) + ")";
        borrow_short_ = true;
        return false;
    }
    borrowed_res_.clear();
    for (int64_t l = 0; l < L; ++l)
        for (int64_t e = 0; e < E; ++e) {
            int32_t& r = res_[(size_t) (l * E + e)];
            if (r >= first) {
                borrowed_res_.emplace_back((int32_t) l, (int32_t) e);
                r = -1;
            }
        }
    for (auto& f : free_) f.erase(std::remove_if(f.begin(), f.end(), [&](int32_t x) { return x >= first; }), f.end());
    borrow_first_ = first;
    if (cache_.usm_elastic() && !borrow_pieces_.at.empty()) {
        prompt_carve(T, pb_, nullptr, (uint8_t*) prompt_host_, db, hb, &borrow_pieces_);
    } else {
        prompt_carve(T, pb_, cache_.device_slot((int32_t) first), (uint8_t*) prompt_host_, db, hb);
    }
    PromptGemm& g = prompt_gemm();
    g.gemm.rebind(pb_.gemm_scratch, pb_.gemm_elems);
    g.identity = false;   // the identity map is rewritten where the buffers now lie
    return true;
}

bool PlainModel::prompt_return(std::string& err) {
    if (cs_ != nullptr) k::prompt_attn_trim_scratch(cs_);
    const int64_t LS = (int64_t) moe_local_.size(), n = cache_.slots();
    if (dense_) borrow_first_ = -1;   // its own buffers: nothing to give back
    if (borrow_first_ < 0 || LS <= 0) return true;   // a borrow needs slots, and slots need MoE layers
    const bool lent = borrow_first_ < n;
    if (lent) short_prefill_graphs_.clear(cs_);   // W0-4 §2.3 B.2: borrowed tier slots released
    const auto& lay = k::cpu::expert_layout();
    const bool compute = strata::gpu::stream_sync(cs_);
    const bool copies = !lent || !prompt_gemm_ || !prompt_gemm_->xs || strata::gpu::stream_sync(prompt_gemm_->xs);
    if (!compute || !copies) { err = std::string("plain prompt: ") + strata::gpu::last_error(); return false; }
    for (int64_t s = borrow_first_; s < n; ++s) free_[(size_t) slot_layer_[(size_t) s]].push_back((int32_t) s);
    borrow_first_ = -1;
    if (lent && prompt_gemm_) prompt_gemm_->gemm.rebind(nullptr, 0);
    if (!borrowed_res_.empty() && lend_prompt_refill_enabled()) {
        const int64_t E = spec_.n_expert;
        std::vector<size_t> used(free_.size(), 0);
        std::vector<LendSlot> loan;
        loan.reserve(borrowed_res_.size());
        for (const auto& [l, e] : borrowed_res_) {
            const auto& f = free_[(size_t) l];
            loan.emplace_back((int32_t) (l * E + e), f[f.size() - 1 - used[(size_t) l]++]);
        }
        plan_lend_refill(loan, prompt_routed_, prompt_refill_seen_, res_, E, cache_, *src_);
        for (size_t i = 0; i < loan.size(); ++i) borrowed_res_[i].second = (int32_t) (loan[i].first % E);
    }
    // the experts the prompt displaced, back into the slots: straight from pinned RAM, else through fill_slot
    for (const auto& [l, e] : borrowed_res_) {
        auto& f = free_[(size_t) l];
        if (f.empty()) break;
        const uint8_t* hb = src_->transient(l, e) ? nullptr : src_->blob(l, e);
        if (hb != nullptr && (strata::gpu::is_host_usm(hb) || (dev_ >= 0 && src_->registered_on(dev_)))) {
            const int32_t slot = f.back();
            if (!strata::gpu::copy_async(cache_.device_slot(slot), hb, lay.blob_bytes(l), cs_)) {
                err = std::string("plain prompt: ") + strata::gpu::last_error();
                return false;
            }
            f.pop_back();
            res_[(size_t) (l * spec_.n_expert + e)] = slot;
        } else if (!fill_slot(l, e, err)) {
            return false;
        }
    }
    borrowed_res_.clear();
    if (!strata::gpu::stream_sync(cs_)) { err = std::string("plain prompt: ") + strata::gpu::last_error(); return false; }
    return true;
}

bool PlainModel::vision_borrow(const std::vector<uint64_t>& block_sizes,
                               std::vector<std::pair<uint8_t*, uint64_t>>& out_spans, void*& out_stream,
                               std::string& err) {
    out_spans.clear();
    out_stream = nullptr;
    if (vision_borrow_first_ >= 0 || vision_temp_buf_ != nullptr) {
        err = "vision loan already active";
        return false;
    }
    if (opt_.cpu) {
        err = "no_room: engine is running on CPU";
        return false;
    }
    const strata::core::OnDevice on(dev_);
    if (!settle_swaps(true, err)) return false;
    if (!strata::gpu::device_sync()) {
        err = std::string("vision borrow sync failed: ") + strata::gpu::last_error();
        return false;
    }
    uint64_t total_need = 0;
    for (const uint64_t b : block_sizes) total_need += (b + 255u) & ~uint64_t(255u);
    if (total_need == 0) {
        err = "vision borrow: empty block list";
        return false;
    }
    const int64_t L = n_moe_;
    const int64_t E = spec_.n_expert;
    const int64_t n = cache_.slots();
    if (!dense_ && L > 0 && E > 0 && n > 0 && src_ != nullptr) {
        std::vector<uint8_t> in_ram;
        if (const auto* fsrc = dynamic_cast<const FileExpertSource*>(src_); fsrc != nullptr && fsrc->complement_ready()) {
            in_ram.resize((size_t) (L * E), 0);
            for (int64_t l = 0; l < L; ++l)
                for (int64_t e = 0; e < E; ++e)
                    in_ram[(size_t) (l * E + e)] = fsrc->resident_blob(l, e) != nullptr ? 1 : 0;
        }
        const int64_t floor = strata::core::image_lend_floor(res_, in_ram, n);
        const int64_t first = strata::core::plan_vision_loan_slots(
            n, floor, [&](int64_t s, std::vector<std::pair<uint8_t*, uint64_t>>& sp) {
                cache_.collect_borrow_pieces(s, sp);
            },
            block_sizes, out_spans);
        if (first >= 0) {
            vision_borrowed_res_.clear();
            for (int64_t l = 0; l < L; ++l)
                for (int64_t e = 0; e < E; ++e) {
                    int32_t& r = res_[(size_t) (l * E + e)];
                    if (r >= first) {
                        vision_borrowed_res_.push_back({(int32_t) l, (int32_t) e, r});
                        r = -1;
                    }
                }
            for (auto& f : free_)
                f.erase(std::remove_if(f.begin(), f.end(), [&](int32_t x) { return x >= first; }), f.end());
            vision_borrow_first_ = first;
            out_stream = cs_;
            return true;
        }
    }
    // Fallback for dense models or small MoE caches with ample free VRAM beside the reserve.
    size_t free_b = 0, total_b = 0;
    if (strata::gpu::mem_info(&free_b, &total_b)) {
        const uint64_t reserve =
            std::max<uint64_t>(256ull << 20, opt_.reserve_mib > 0 ? (uint64_t) opt_.reserve_mib << 20 : 256ull << 20);
        if (total_need <= strata::core::max_alloc_bytes() && (uint64_t) free_b > reserve &&
            total_need <= (uint64_t) free_b - reserve) {
            void* tmp = nullptr;
            if (strata::gpu::alloc_device(&tmp, (size_t) total_need)) {
                vision_temp_buf_ = tmp;
                out_spans.emplace_back(static_cast<uint8_t*>(tmp), total_need);
                out_stream = cs_;
                return true;
            }
        }
    }
    err = "no_room: expert cache cannot lend enough slots for dynamic vision (" +
          std::to_string((unsigned long long) ((total_need + (1ull << 20) - 1) >> 20)) + " MiB needed)";
    return false;
}

bool PlainModel::vision_return(std::string& err) {
    const strata::core::OnDevice on(dev_);
    if (vision_temp_buf_ != nullptr) {
        (void) strata::gpu::stream_sync(cs_);
        strata::gpu::free(vision_temp_buf_);
        vision_temp_buf_ = nullptr;
    }
    if (vision_borrow_first_ < 0) return true;
    if (!strata::gpu::stream_sync(cs_)) {
        err = std::string("vision return sync failed: ") + strata::gpu::last_error();
        return false;
    }
    short_prefill_graphs_.clear(cs_);
    const int64_t n = cache_.slots();
    const int64_t first = vision_borrow_first_;
    vision_borrow_first_ = -1;
    std::vector<uint8_t> restored((size_t) std::max<int64_t>(0, n - first), 0);
    const auto& lay = k::cpu::expert_layout();
    std::vector<uint8_t> tmp_blob;
    bool ok = true;
    for (const VisionBorrowed& b : vision_borrowed_res_) {
        if (b.slot < first || b.slot >= n) continue;
        const size_t nb = (size_t) lay.blob_bytes(b.layer, b.expert);
        const uint8_t* hb = src_->transient(b.layer, b.expert) ? nullptr : src_->blob(b.layer, b.expert);
        if (hb != nullptr && (strata::gpu::is_host_usm(hb) || (dev_ >= 0 && src_->registered_on(dev_)))) {
            if (!strata::gpu::copy_async(cache_.device_slot(b.slot), hb, nb, cs_)) {
                err = std::string("vision return copy failed: ") + strata::gpu::last_error();
                ok = false;
                break;
            }
        } else if (hb != nullptr) {
            if (!cache_.fill_slot_queued(b.slot, hb, err, (int64_t) nb)) {
                ok = false;
                break;
            }
        } else {
            tmp_blob.resize(nb);
            if (!src_->copy_blob(b.layer, b.expert, tmp_blob.data()) ||
                !cache_.fill_slot_blocking(b.slot, tmp_blob.data(), err, (int64_t) nb)) {
                if (err.empty()) err = "vision return: failed to read expert blob";
                ok = false;
                break;
            }
        }
        res_[(size_t) (b.layer * spec_.n_expert + b.expert)] = b.slot;
        restored[(size_t) (b.slot - first)] = 1;
    }
    for (int64_t s = first; s < n; ++s) {
        if (!restored[(size_t) (s - first)]) free_[(size_t) slot_layer_[(size_t) s]].push_back((int32_t) s);
    }
    vision_borrowed_res_.clear();
    if (ok && (!strata::gpu::stream_sync(cs_) || !cache_.sync_queued(err))) {
        if (err.empty()) err = std::string("vision return sync failed: ") + strata::gpu::last_error();
        ok = false;
    }
    return ok;
}

// After a prompt, as Qwen3.8-Flash-Next's tier (generate.cpp): the counts seeded from its routing at the steady state
// (seed_usage), and the free slots - which Qwen3.8's cache admits misses into as they come - take what the prompt
// routed most (an empty tier, no profile, took a hundred windows to fill a round at a time).  Unlike Qwen3.8's, a
// round's worth of the experts in VRAM (--adapt-swaps) is evicted for them here as well: without it a profiled tier
// kept the profile's experts through the first rounds, Qwen3.6 UD-Q4_K_XL in 8 GB of the B70 (256 tokens, 2026-10-26)
// 90.9 -> 92.9 tok/s with it (Ornith-1.5, llm-jp-4.1 and GLM-5.3-Flash equal).  No more than a round's: up to 2,048,
// after upstream's q36 engine, took the RAM's and the link's bandwidth from GLM-5.3-Flash's decode after a 1K prompt,
// B70 9.5 -> 13.5 tok/s with one round's (2026-10-20).
bool PlainModel::prompt_settle(std::string& err) {
    if (disp_.usage.empty()) return true;
    seed_usage(disp_.usage, prompt_routed_, moe_kp(), prompt_seen_, spec_.n_expert, 4 * (int64_t) opt_.adapt_every,
               opt_.adapt_decay);
    int64_t n_free = 0;
    for (const auto& f : free_) n_free += (int64_t) f.size();
    return (n_free == 0 && opt_.adapt_swaps <= 0) || adapt(err, std::max<int64_t>(n_free, opt_.adapt_swaps), opt_.adapt_swaps);
}

bool PlainModel::prompt_cpu_experts(int64_t ml, const std::vector<int32_t>& experts, const std::vector<int32_t>& count,
                                    const std::vector<int32_t>& start, std::string& err) {
    // On the host while the GPU computes its share: each routed row's token quantized once to the layer's native
    // activation, up to MAXT rows per job, and the outputs back to their routing entries' rows of parts.
    namespace kc = k::cpu;
    PromptBufs& P = pb_;
    const int64_t N = spec_.n_embd;
    const kc::ExpertLayout& lay = kc::expert_layout();
    const kc::NativeFmt& f = lay.fmt[(size_t) ml];
    // the tokens the CPU's rows read, each quantized once; on the pool, 32 tokens a piece (upstream 431a26db1)
    std::vector<char> quantized((size_t) P.T, 0);
    std::vector<int32_t> toks;
    for (int32_t e : experts)
        for (int32_t r = start[(size_t) e]; r < start[(size_t) e] + count[(size_t) e]; ++r)
            if (!quantized[(size_t) P.h_src[r]]) { quantized[(size_t) P.h_src[r]] = 1; toks.push_back(P.h_src[r]); }
    // the chunks pipelined over a layer split (prompt_split): the stages take the pool one at a time
    std::unique_lock<std::mutex> turn(root_->pool_mu_, std::defer_lock);
    if (root_->piping_) turn.lock();
    pool_->run_items((int) toks.size(), 32, 64, [&](int i) {
        const int32_t tok = toks[(size_t) i];
        kc::native_quant_act(f, P.h_hn + (size_t) tok * N, P.h_nact + (size_t) tok * kc::kNativeActBytes);
    });
    std::vector<kc::ExpertJobMulti> jobs;
    jobs.reserve(experts.size());
    int64_t q = 0;
    for (int32_t e : experts) {
        kc::ExpertJobMulti j;
        j.blob = src_->blob(ml, e);
        j.fmt = lay.mixed() ? &lay.format(ml, e) : nullptr;
        if (j.blob == nullptr) { err = "plain prompt: an expert could not be read for the CPU"; return false; }
        for (int32_t r = start[(size_t) e]; r < start[(size_t) e] + count[(size_t) e]; ++r) {
            const int32_t tok = P.h_src[r];
            uint8_t* act = P.h_nact + (size_t) tok * kc::kNativeActBytes;
            j.nact[j.nt] = act;
            j.out[j.nt] = P.h_cpu + q * N;
            P.h_cpu_row[q] = P.h_entry[r];
            ++j.nt;
            ++q;
            if (j.nt == kc::MAXT) { jobs.push_back(j); j.nt = 0; }
        }
        if (j.nt > 0) jobs.push_back(j);
    }
    for (size_t i = 0; i < jobs.size(); i += kc::ExpertPool::kMaxSplitMulti)
        pool_->run_split_multi_native(f, jobs.data() + i,
                                      (int) std::min<size_t>(kc::ExpertPool::kMaxSplitMulti, jobs.size() - i));
    if (!strata::gpu::copy_async(P.cpu, P.h_cpu, (size_t) (q * N) * 4, cs_) ||
        !strata::gpu::copy_async(P.cpu_row, P.h_cpu_row, (size_t) q * 4, cs_)) {
        err = std::string("plain prompt: the CPU's rows: ") + strata::gpu::last_error();
        return false;
    }
    prefill::scatter_rows(P.cpu, P.cpu_row, P.parts, q, N, cs_);
    return true;
}

bool PlainModel::prompt_warm(std::string& err) {
    if (ernie_) return ernie_prompt_warm(err);
    if (suzume_) return suzume_prompt_warm(err);
    if (loop_) return loop_prompt_warm(err);
    if (cpu_ != nullptr) return true;   // the CPU's products need no warming
    if (tp_degree_ > 1) return true;    // TP prefill runs lockstep through forward_run / tp_stage_forward
    for (auto& st : next_) {   // every GPU's products
        const OnDevice on(st->dev_);
        if (!st->prompt_warm(err)) return false;
    }
    if (opt_.prompt_chunk <= 0 || prompt_host_ == nullptr) return true;
    if (!prompt_borrow(std::min<int64_t>(opt_.prompt_chunk, rad_ || dense_ ? 4096 : 512), err)) return false;
    const bool ok = prompt_warm_products(err);
    // the W8A8 choice of the dense products (Gemm::llm_w8a8): measured at startup where the program called it; an
    // encoder opened in another process measures here, once a GPU.  A MoE model (dense_ false) takes neither the
    // timing nor the int8 library's load, and neither does a model whose chunks never reach the form's rows: the
    // image engine's text readers (TextEncoder's chunks of 512) paid the timing's 1.3 s in their first encode for a
    // form they never take (MOSS-Image, RX 9060 XT, 2026-11-12: the first request's text 5.37 -> 4.03 s)
    if (ok && opt_.prompt_chunk >= prefill::Gemm::kLlmW8a8Rows && yskn_ == nullptr && rad_ == nullptr)
        prefill::Gemm::llm_w8a8(cs_, dense_);
    if (ok && dense_) prompt_dense_calibrate();
    if (ok && !dense_ && spec_.n_expert > 0 &&
        (prompt_int8() || nogate_int8_ok(spec_, pb_.xq != nullptr && pb_.hq != nullptr && pb_.identity != nullptr))) {
        const int64_t N = spec_.n_embd, FF = spec_.n_ff_exp;
        for (const auto& f : k::cpu::expert_layout().fmt) {
            if (k::cpu::native_mixed_gu(f)) {
                prefill::mmq::choose_forms(f.gu_type, FF, N, 16, cs_);
                prefill::mmq::choose_forms(f.up_type, FF, N, 16, cs_);
            } else {
                prefill::mmq::choose_forms(f.gu_type, f.has_gate ? 2 * FF : FF, N, 16, cs_);
            }
            prefill::mmq::choose_forms(f.d_type, N, FF, 16, cs_);
        }
    }
    std::string err2;
    if (!prompt_return(err2) && ok) { err = err2; return false; }
    if (ok) activate_decode_kv_boost(0);
    return ok;
}

namespace {
int64_t rad_f16_override() {
    static const int64_t rows = [] {
        if (const char* v = strata::env_get("RAD_F16_MIN_T"); v && *v)
            return std::max(1ll, std::strtoll(v, nullptr, 10));
        return 0ll;
    }();
    return rows;
}
}

PlainModel::RadTuneShape PlainModel::rad_tune_shape(const W& w) {
    const auto& f = w.iq->form;
    const int64_t kind = (int64_t) f.kind | ((int64_t) f.scale << 8) | ((int64_t) f.bits << 16) |
                         ((int64_t) f.state_bits << 24) | ((int64_t) f.rotated << 32);
    return {kind, w.n_in, w.n_out};
}

bool PlainModel::rad_f16_eligible(const W& w) const {
    return w.iq && w.iq->form.rotated &&
           (w.iq->form.kind == k::iqr::Kind::TrellisMad || w.iq->form.kind == k::iqr::Kind::SignedI8) &&
           w.n_out > 0 && w.n_out % 16 == 0 && w.n_in > 0 && w.n_in % k::iqr::kBlockK == 0 &&
           pb_.gemm_scratch && pb_.gemm_elems / w.n_in >= 16;
}

void PlainModel::prompt_rad_f16(const W& w, const uint16_t* x16, float* y, int64_t T, int64_t ldy, bool add) {
    auto& P = pb_;
    auto& gm = prompt_gemm().gemm;
    const int64_t n_out = w.n_out, k_in = w.n_in;
    const int64_t ld = ldy > 0 ? ldy : n_out;
    const int64_t strip = std::min(n_out, (P.gemm_elems / k_in / 16) * 16);
    for (int64_t r0 = 0; r0 < n_out; r0 += strip) {
        const int64_t nr = std::min(strip, n_out - r0);
        k::rad_ops::iqr_dequant_f16(*w.iq, r0, nr, P.gemm_scratch, cs_);
        gm.f16_llm(x16, P.gemm_scratch, y + r0, T, nr, k_in, dense_, ld,
                   !prefill::prefill_fp32_ref_enabled() && dense_half_sums_ && !add, add);
    }
}

void PlainModel::prompt_rad_warm(const W& w, float* x, float* y, int64_t ldy) {
    auto& P = pb_;
    if (!w.iq || !x || !y || !P.iqr_xq || !P.iqr_xs || !w.iq->form.rotated) return;
    const auto shape = rad_tune_shape(w);
    if (rad_f16_rows_.contains(shape)) return;
    const int64_t hi = std::min<int64_t>(P.T, 4096);
    const int64_t ld = ldy > 0 ? ldy : w.n_out;
    const auto mode = iqr_act_mode_ == 1 ? k::iqr::ActScaleMode::Group256 : k::iqr::ActScaleMode::Group128;
    auto& q = Runtime::get().stream(cs_);
    const auto [kind, n_in, n_out] = shape;
    int64_t threshold = INT64_MAX;
    const bool eligible = rad_f16_eligible(w);
    const auto run = [&](int64_t rows, bool f16) {
        if (f16) {
            k::rad_ops::fwht_f16_from_f32(x, w.n_in, (int) rows, w.n_in, P.x16, cs_);
            prompt_rad_f16(w, P.x16, y, rows, ld);
        } else {
            k::iqr::had_quant_act_i8(x, w.n_in, (int) rows, w.n_in, P.iqr_xq, P.iqr_xs, mode, cs_);
            k::iqr::gemm(*w.iq, P.iqr_xq, P.iqr_xs, (int) rows, y, ld, cs_);
        }
        return true;
    };
    q.fill(x, 0.03125f, (size_t) (hi * w.n_in));
    if (const int64_t fixed = rad_f16_override(); fixed != 0) {
        threshold = fixed;
    } else if (eligible && hi > 0 && k::f16_matrix_engines()) {
        // W0-5's same-T, RESUME=0 A/B on RX 9060 XT crossed between 1024 and 2048, not at 64.
        // Compare both paths with the same rows and weights, including activation conversion and every weight strip.
        // A projection microbenchmark does not predict full-prompt latency exactly; require a margin and a win at
        // every sampled point above the chosen crossover. No calibration changes KV or recurrent state.
        const int64_t scratch_mib = (P.gemm_elems * 2 + (1 << 20) - 1) >> 20;
        const auto key = tune_fields({kind, n_in, n_out, hi, ld, P.gemm_elems, iqr_act_mode_});
        const TuneCache cache(q, scratch_mib);
        int64_t saved[1];
        if (const auto v = cache.get("probe.rad_f16", key); v && parse_tune_fields(*v, saved) &&
            ((saved[0] >= 1 && saved[0] <= hi) || saved[0] == INT64_MAX)) {
            threshold = saved[0];
        } else {
            try {
                int64_t previous = 0;
                for (int64_t sample : {hi, int64_t{2048}, int64_t{1024}, int64_t{512}, int64_t{256}, int64_t{128},
                                       int64_t{64}, int64_t{32}, int64_t{16}, int64_t{1}}) {
                    const int64_t rows = std::min(sample, hi);
                    if (rows == previous) continue;
                    previous = rows;
                    run(rows, true);   // load the same GEMM route that execution will use, before nested timing
                    const auto choice = timed_choice({{[&] { return run(rows, false); }}, {[&] { return run(rows, true); }}},
                                                     [&] { q.wait_and_throw(); }, 3, 1.05);
                    if (choice.pick != 1) break;
                    threshold = rows;
                }
                const TuneCache settled(q, scratch_mib);
                settled.put("probe.rad_f16", key, tune_fields({threshold}));
                settled.flush();
                std::fprintf(stderr, "xestrata: .rad FP16 calibration %d x %d (up to %lld rows): %lld\n",
                             w.n_out, w.n_in, (long long) hi, (long long) (threshold == INT64_MAX ? 0 : threshold));
            } catch (const std::exception& e) {
                std::fprintf(stderr, "xestrata: .rad FP16 calibration: %s; keeping the int8 route\n", e.what());
                threshold = INT64_MAX;
            }
        }
    }
    // Warm the small native product and, when eligible, the selected chunk route. On a cache hit this submits
    // products, not an A/B trial, so the first prompt need not pay for their device images.
    const int64_t short_rows = std::min<int64_t>(hi, 16);
    if (short_rows > 0) run(short_rows, eligible && short_rows >= threshold);
    if (hi > short_rows && eligible && hi >= threshold) run(hi, true);
    rad_f16_rows_.emplace(shape, threshold);
}

bool PlainModel::prompt_warm_products(std::string& err) {
    // A library's first product of a kind loads its kernels for it, inside whichever prompt comes first (rocBLAS on
    // the RX 9060 XT: 0.5 s for the first product, 0.9 s more for the first of 32 rows): each dense shape the prompt
    // takes, once, on a chunk of zeros into the buffers the prompt overwrites.
    if (glm_) return true;   // GLM-5.3-Flash's first prompt loads its products' kernels itself
    // A shape warmed once in the process on the GPU stays warm (Gemm::native_warm): a model opened again
    // (MOSS-Image's text encoder, after each image) skips it, and a streamed layer whose shapes are all warm is not
    // bound (the RTX 4070's 12 GB, the encoder with one layer resident: binding the other 31 to warm them took 3 s
    // an image, 2026-11-05).
    PromptBufs& P = pb_;
    prefill::Gemm& gm = prompt_gemm().gemm;
    const int64_t T = P.T, HV = spec_.ssm_dt_rank;
    std::set<std::tuple<int64_t, int64_t, int64_t>> yskn_warmed;
    auto cold = [&](const W& w, int64_t ldy = 0) {
        if (w.iq) return !rad_f16_rows_.contains(rad_tune_shape(w));
        if (w.yk) return !yskn_warmed.contains({w.n_in, w.n_out, ldy});
        return gm.native_cold(w.type, w.n_out, w.n_in, ldy, T);
    };
    auto warm = [&](const W& w, float* y, int64_t ldy = 0, float* x = nullptr) {
        if (w.iq) {
            prompt_rad_warm(w, x ? x : (w.n_in == spec_.n_embd ? P.x : nullptr), y, ldy);
        } else if (w.yk) {
            if (!y || w.yk == head_.yk || !yskn_scratch_ || !yskn_warmed.emplace(w.n_in, w.n_out, ldy).second) return;
            auto& q = Runtime::get().stream(cs_);
            for (const int64_t rows : {std::min<int64_t>(T, 16), std::min<int64_t>(T, 256), T}) {
                if (rows >= yskn_dequant_rows_ && (!yskn_w16_ || !yskn_x16_ || !yskn_yrot_ || yskn_prompt_rows_ < 1)) continue;
                q.memset(P.x16, 0, (size_t) (rows * w.n_in) * 2);
                prompt_yskn(w, P.x16, w.n_in, y, rows, ldy);
            }
        } else if (w.data != nullptr) {
            gm.native_warm(P.x16, w.type, w.data, y, T, w.n_out, w.n_in, ldy);
        }
    };
    try {
        std::vector<const Block*> all;
        all.reserve(blocks_.size() + 1);
        for (const Block& b : blocks_) all.push_back(&b);
        if (has_mtp_) {
            all.push_back(&mtp_);
            warm(mtp_eh_, P.x);
        }
        if (k::onednn_dense_ok(cs_)) {
            std::vector<k::DenseWarmShape> dnn_shapes;
            auto add_dnn = [&](const W& w, int64_t = 0) {
                if (!w.iq && !w.yk && w.data != nullptr && w.n_out > 0 && w.n_in > 0)
                    dnn_shapes.push_back({false, w.n_out, w.n_in});
            };
            if (has_mtp_) add_dnn(mtp_eh_);
            for (const Block* bp : all) {
                const Block& b = *bp;
                if (nemotron_) {
                    if (b.kind == BlockKind::Mamba2) { add_dnn(b.ssm_in); add_dnn(b.ssm_out); }
                    else if (b.kind == BlockKind::Attention) { add_dnn(b.q); add_dnn(b.k); add_dnn(b.v); add_dnn(b.o); }
                    else if (has_shared_) { add_dnn(b.sh_up); add_dnn(b.sh_down); }
                    continue;
                }
                if (b.recurrent) {
                    if (!b.qkv_all.iq) { add_dnn(b.qkv); add_dnn(b.z); }
                    add_dnn(b.alpha, 2 * HV);
                    add_dnn(b.beta, 2 * HV);
                    add_dnn(b.ssm_out);
                } else {
                    add_dnn(b.q); add_dnn(b.k); add_dnn(b.v); add_dnn(b.o);
                }
                if (has_shared_ || dense_ || b.dense_ffn) {
                    if (!b.gu_all.iq) { add_dnn(b.sh_gate); add_dnn(b.sh_up); }
                    add_dnn(b.sh_down);
                }
            }
            if (!dnn_shapes.empty()) {
                k::onednn_dense_warm_async(
                    dnn_shapes, {std::min<int64_t>(T, 16), std::min<int64_t>(T, 128), std::min<int64_t>(T, 512),
                                 std::min<int64_t>(T, 1024), T},
                    cs_);
                k::onednn_dense_warm_wait();
            }
        }
        for (const Block* bp : all) {
            const Block& b = *bp;
            if (nemotron_) {
                const bool need =
                    b.kind == BlockKind::Mamba2 ? (cold(b.ssm_in) || cold(b.ssm_out))
                    : b.kind == BlockKind::Attention ? (cold(b.q) || cold(b.k) || cold(b.v) || cold(b.o))
                    : (has_shared_ && (cold(b.sh_up) || cold(b.sh_down)));
                if (!need) continue;
                const int64_t l = bp - blocks_.data();
                bind_block(l);
                if (b.kind == BlockKind::Mamba2) {
                    warm(b.ssm_in, P.m2_proj);
                    warm(b.ssm_out, P.mix);
                } else if (b.kind == BlockKind::Attention) {
                    warm(b.q, P.qcur);
                    warm(b.k, P.kcur);
                    warm(b.v, P.vcur);
                    warm(b.o, P.mix);
                } else if (has_shared_) {
                    warm(b.sh_up, P.sh_up);
                    warm(b.sh_down, P.shared);
                }
                unbind_block(l);
                continue;
            }
            const bool shared = has_shared_ || dense_ || b.dense_ffn;
            if (!(b.recurrent ? (cold(b.qkv_all) || cold(b.qkv) || cold(b.z)) || cold(b.alpha, 2 * HV) || cold(b.beta, 2 * HV) ||
                                    cold(b.ssm_out)
                              : cold(b.q) || cold(b.k) || cold(b.v) || cold(b.o)) &&
                !(shared && (cold(b.gu_all) || cold(b.sh_gate) || cold(b.sh_up) || cold(b.sh_down))))
                continue;
            const int64_t l = bp == &mtp_ ? -1 : bp - blocks_.data();   // the MTP layer: nothing to bind
            bind_block(l);
            if (b.recurrent) {
                if (b.qkv_all.iq) warm(b.qkv_all, P.sh_gate);
                else {
                    warm(b.qkv, P.qkv);
                    warm(b.z, P.z);
                }
                warm(b.alpha, P.ab, 2 * HV);
                warm(b.beta, P.ab + HV, 2 * HV);
                warm(b.ssm_out, P.mix, 0, P.y);
            } else {
                warm(b.q, P.qfull);
                warm(b.k, P.kraw);
                warm(b.v, P.vcur);
                warm(b.o, P.mix, 0, P.attn);
            }
            if (shared) {   // the shared expert, or the dense FFN in its fields
                if (b.gu_all.iq) warm(b.gu_all, P.sh_gate);
                else {
                    warm(b.sh_gate, P.sh_gate);
                    warm(b.sh_up, P.sh_up);
                }
                warm(b.sh_down, P.shared, 0, P.sh_gate);
            }
            unbind_block(l);
        }
    } catch (const std::exception& e) {
        err = std::string("plain prompt: warming: ") + e.what();
        return false;
    }
    if (!strata::gpu::stream_sync(cs_)) {
        err = std::string("plain prompt: warming: ") + strata::gpu::last_error();
        return false;
    }
    return true;
}

void PlainModel::prompt_yskn(const W& w, const uint16_t* x16, int64_t ldx, float* y, int64_t T, int64_t ldy,
                             bool reuse_in) {
    const k::YsknDev& d = *w.yk;
    // the scratch taken at the load (yskn_scratch): the FP16 matrix of the largest matrix but the head (178 MB for
    // Qwen3.8-27B), the rotated rows of the widest / tallest one (yskn_prompt_rows_ rows; the head takes the decode's)
    if (w.yk == head_.yk) throw std::runtime_error("plain prompt: the .yskn head takes the decode's product");
    const int64_t ld = ldy > 0 ? ldy : w.n_out;
    if (T < yskn_dequant_rows_) {
        if (reuse_in && T <= k::kYsknMmaRows && (T <= k::kYsknMaxRows || k::yskn_mma_take((int) T, cs_))) {
            const k::YsknScratch ys = k::yskn_scratch_parts(d, yskn_scratch_);
            k::yskn_gemv_auto(d, ys.xq, ys.alpha, (int) T, ys.part, cs_);
            k::yskn_finish(d, ys.part, ys.alpha, (int) T, y, ld, cs_);
            return;
        }
        k::yskn_proj_f16(d, x16, ldx, (int) T, y, ld, yskn_scratch_, cs_);
        return;
    }
    prefill::Gemm& gm = prompt_gemm().gemm;
    const bool eff_half_sums = dense_half_sums_ && !prefill::prefill_fp32_ref_enabled();
    k::yskn_dequant_f16(d, yskn_w16_, cs_);
    for (int64_t t0 = 0; t0 < T; t0 += yskn_prompt_rows_) {
        const int64_t n = std::min(yskn_prompt_rows_, T - t0);
        if (!(reuse_in && t0 == 0 && T <= yskn_prompt_rows_))
            k::yskn_rotate_in_f16(d, x16 + (size_t) t0 * ldx, ldx, (int) n, yskn_x16_, cs_);
        gm.f16_llm(yskn_x16_, yskn_w16_, yskn_yrot_, n, d.rows, d.cols, dense_, 0, eff_half_sums);
        k::yskn_rotate_out(d, yskn_yrot_, (int) n, y + (size_t) t0 * ld, ld, cs_);
    }
}

bool PlainModel::dense_int8_ok(const W& w) const {
    return dense_int8_env() && prefill::mmq::chosen() && w.data != nullptr && prefill::mmq::supported(w.type) &&
           w.n_out % 64 == 0 && w.n_in % 32 == 0;
}

bool PlainModel::prompt_dense_int8(const W& w, const float* x, int64_t ldx, float* y, int64_t T, int64_t ldy) {
    if (!dense_int8_ok(w)) return false;
    PromptBufs& P = pb_;
    const float* xin = x;
    int64_t xin_ld = ldx;
    if (w.hdmd_block > 0) {
        if (ldx != w.n_in || P.gemm_elems <= 0 || (size_t) T * (size_t) w.n_in * 2 > (size_t) P.gemm_elems) return false;
        auto* rot = reinterpret_cast<float*>(P.gemm_scratch);
        k::hadamard_rows(x, rot, T, w.n_in, w.hdmd_block, w.hdmd_signs, cs_);
        xin = rot;
        xin_ld = w.n_in;
    }
    prefill::mmq::quantize(xin, nullptr, P.xq, w.type, w.n_in, xin_ld, T, cs_);
    prefill::mmq::Product p;
    p.w = w.data; p.type = w.type; p.w_rows = w.n_out; p.w_cols = w.n_in; p.n = 1; p.xq = P.xq;
    p.bounds = P.dense_bounds; p.ids = P.identity; p.total_rows = T; p.max_rows = T;
    p.dst = y; p.ld_dst = ldy > 0 ? ldy : w.n_out;
    prompt_gemm().mmq.run(p, cs_);
    return true;
}

// The int8 products read the weight in its blocks a row tile at a time; Gemm::native dequantizes it to FP16 once a
// product (a time of its own, whatever the rows) and multiplies it in the products' library.  Each is timed as
// a + b rows from 16 rows and the chunk's (the best of three, after one), and dense_native_rows_ is where they cross.
// The RX 9060 XT, Qwen3.5-9B Q4_K_M (2026-10-27): int8 faster at 16 and 23 tokens, FP16 at 128 and above (2289 tok/s
// at 1K against 843).  Gemm::native is timed with its sums in FP32 and in FP16 too: the RTX 4070 takes FP16's (1K
// 2842 -> 3572 tok/s warm, 32K 1524 -> 1681); on the B70 the two are close in the timing and FP32's ahead in the
// prompt (1K 3476 against 3304; 2026-10-29: 1K 3125 against 2945, 32K 1276 against 1248), where FP32's are kept
// (below).
void PlainModel::prompt_dense_calibrate() {
    PromptBufs& P = pb_;
    if (prefill::prefill_fp32_ref_enabled()) {
        prefill::log_prefill_fp32_ref_once();
        dense_half_sums_ = false;
        return;
    }
    if (blocks_.empty() || P.T < 32) return;
    bind_block(0);
    struct Unbind {
        PlainModel* m;
        ~Unbind() { m->unbind_block(0); }
    } unbind{this};
    const W& w = blocks_.front().sh_gate;   // the dense FFN's gate: the largest of the products a chunk takes
    if (rad_ != nullptr) {
        // C2 (.rad): calibrate FP16-compute vs FP32-compute on `sh_gate` (or `gu_all`) so GPUs where FP16 sums are
        // >= 1.2x faster (e.g. NVIDIA Ada/Ampere cublasLt FP16) enable the 16-bit downstream path automatically.
        const W& rw = blocks_.front().gu_all.iq != nullptr ? blocks_.front().gu_all : w;
        if (rw.iq == nullptr || !prompt_gemm().gemm.half_ok(cs_) || P.gemm_scratch == nullptr || P.gemm_elems < (int64_t) rw.n_in * 16)
            return;
        const int64_t hi = P.T;
        const int64_t nr = std::min<int64_t>(rw.n_out, (P.gemm_elems / rw.n_in / 16) * 16);
        if (nr <= 0) return;
        struct RadCalib {
            std::mutex mu;
            std::map<std::tuple<int64_t, int64_t, int64_t>, bool> of;
        };
        static PerDevice<std::shared_ptr<RadCalib>> rad_of;
        RadCalib& rc = *rad_of.get(Runtime::get().stream(cs_).get_device(), [] { return std::make_shared<RadCalib>(); });
        const auto rkey = std::make_tuple(rw.n_in, nr, hi);
        {
            std::lock_guard<std::mutex> lock(rc.mu);
            if (const auto it = rc.of.find(rkey); it != rc.of.end()) {
                dense_half_sums_ = it->second;
                return;
            }
        }
        prefill::Gemm& gm = prompt_gemm().gemm;
        using Clock = std::chrono::steady_clock;
        auto best1 = [&](const std::function<void()>& run) {
            const auto t0 = Clock::now();
            run();
            if (!strata::gpu::stream_sync(cs_)) return -1.0;
            return std::chrono::duration<double>(Clock::now() - t0).count();
        };
        try {
            if (!strata::gpu::memset_async(P.x16, 0, (size_t) (hi * rw.n_in) * 2, cs_) ||
                !strata::gpu::memset_async(P.gemm_scratch, 0, (size_t) (nr * rw.n_in) * 2, cs_))
                return;
            double n_gemm = 1e30, h_gemm = 1e30;
            for (int k = 0; k < 4; ++k) {
                const double a = best1([&] { gm.f16(P.x16, P.gemm_scratch, P.sh_gate, hi, nr, rw.n_in, 0, false); });
                const double b = best1([&] { gm.f16(P.x16, P.gemm_scratch, P.sh_gate, hi, nr, rw.n_in, 0, true); });
                if (a < 0 || b < 0) return;
                if (k > 0) {
                    n_gemm = std::min(n_gemm, a);
                    h_gemm = std::min(h_gemm, b);
                }
            }
            dense_half_sums_ = h_gemm * 1.2 < n_gemm;
            std::fprintf(stderr, "xestrata plain: .rad prompt FP16 sums %s (%.2f ms FP32 vs %.2f ms FP16 at %lld rows)\n",
                         dense_half_sums_ ? "enabled" : "off", 1e3 * n_gemm, 1e3 * h_gemm, (long long) hi);
            std::lock_guard<std::mutex> lock(rc.mu);
            rc.of[rkey] = dense_half_sums_;
        } catch (const std::exception&) {
            dense_half_sums_ = false;
        }
        return;
    }
    if (w.yk == nullptr && !dense_int8_ok(w)) return;
    // timed once a GPU and a shape: a model opened again in the same process (MOSS-Image's text encoder, after each
    // image) takes what the first open chose, its timings beside the image engine's other work having moved the choice
    // and the same prompt's states with it (the B70, 2026-10-29: FP16 from 320 rows at the first open, 2816 at the next)
    struct Chosen {
        int64_t rows;
        bool half;
    };
    struct Chosens {
        std::mutex mu;
        std::map<std::tuple<int, int64_t, int64_t, int64_t>, Chosen> of;
    };
    static PerDevice<std::shared_ptr<Chosens>> chosen_of;
    auto& queue = Runtime::get().stream(cs_);
    Chosens& chosen = *chosen_of.get(queue.get_device(), [] { return std::make_shared<Chosens>(); });
    auto load = [&](const std::string& key, int64_t& rows, int multiple) {
        int64_t values[2]{};
        if (!probe_load(queue, "probe.dense_calib", key, values) ||
            (values[1] != 0 && values[1] != 1) || values[0] < 0 ||
            (values[0] != INT64_MAX && values[0] % multiple != 0)) return false;
        rows = values[0];
        dense_half_sums_ = values[1] != 0;
        return true;
    };
    auto store = [&](const std::string& key, int64_t rows) {
        probe_save(queue, "probe.dense_calib", key, tune_fields({rows, dense_half_sums_}));
    };
    if (w.yk != nullptr) {
        const k::YsknDev& d = *w.yk;
        const int64_t lo = 16, hi = std::min(P.T, yskn_prompt_rows_), mid = std::min<int64_t>(hi, 64);
        const auto ykey = std::make_tuple(-2 - d.bits, w.n_in, w.n_out, hi);
        const auto ydisk = tune_fields({-2 - d.bits, w.n_in, w.n_out, hi});
        {
            std::lock_guard<std::mutex> lock(chosen.mu);
            if (const auto it = chosen.of.find(ykey); it != chosen.of.end()) {
                yskn_dequant_rows_ = it->second.rows;
                dense_half_sums_ = it->second.half;
                return;
            }
        }
        if (load(ydisk, yskn_dequant_rows_, 16)) {
            std::lock_guard<std::mutex> lock(chosen.mu);
            chosen.of[ykey] = {yskn_dequant_rows_, dense_half_sums_};
            return;
        }
        prefill::Gemm& gm = prompt_gemm().gemm;
        using Clock = std::chrono::steady_clock;
        auto best1 = [&](const std::function<void()>& run) {
            const auto t0 = Clock::now();
            run();
            if (!strata::gpu::stream_sync(cs_)) return -1.0;
            return std::chrono::duration<double>(Clock::now() - t0).count();
        };
        auto best = [&](const std::function<void()>& run) {
            double t = 1e30;
            for (int i = 0; i < 4; ++i) {
                const double r = best1(run);
                if (r < 0) return -1.0;
                if (i > 0) t = std::min(t, r);
            }
            return t;
        };
        try {
            if (!strata::gpu::memset_async(P.x16, 0, (size_t) (hi * w.n_in) * 2, cs_) ||
                !strata::gpu::memset_async(yskn_x16_, 0, (size_t) (hi * d.cols) * 2, cs_))
                return;
            k::yskn_dequant_f16(d, yskn_w16_, cs_);
            double n_gemm = 1e30, h_gemm = 1e30;
            for (int k = 0; k < 4; ++k) {
                const double a = best1([&] { gm.f16(yskn_x16_, yskn_w16_, yskn_yrot_, hi, d.rows, d.cols, 0, false); });
                const double b = best1([&] { gm.f16(yskn_x16_, yskn_w16_, yskn_yrot_, hi, d.rows, d.cols, 0, true); });
                if (a < 0 || b < 0) return;
                if (k > 0) {
                    n_gemm = std::min(n_gemm, a);
                    h_gemm = std::min(h_gemm, b);
                }
            }
            dense_half_sums_ = h_gemm * 1.2 < n_gemm;
            auto run_dq = [&](int64_t rows) {
                k::yskn_dequant_f16(d, yskn_w16_, cs_);
                k::yskn_rotate_in_f16(d, P.x16, w.n_in, (int) rows, yskn_x16_, cs_);
                gm.f16(yskn_x16_, yskn_w16_, yskn_yrot_, rows, d.rows, d.cols, 0, !prefill::prefill_fp32_ref_enabled() && dense_half_sums_);
                k::yskn_rotate_out(d, yskn_yrot_, (int) rows, P.sh_gate, w.n_out, cs_);
            };
            const double d_lo = best([&] { run_dq(lo); });
            const double d_hi = best([&] { run_dq(hi); });
            const double c_lo = best([&] { k::yskn_proj_f16(d, P.x16, w.n_in, (int) lo, P.sh_gate, w.n_out, yskn_scratch_, cs_); });
            const double c_mid = mid > lo
                ? best([&] { k::yskn_proj_f16(d, P.x16, w.n_in, (int) mid, P.sh_gate, w.n_out, yskn_scratch_, cs_); })
                : c_lo;
            if (d_lo < 0 || d_hi < 0 || c_lo < 0 || c_mid < 0) return;
            const double d0 = d_lo - c_lo;
            const double slope_dq = hi > lo ? (d_hi - d_lo) / (double) (hi - lo) : 0.0;
            const double slope_c = mid > lo ? (c_mid - c_lo) / (double) (mid - lo) : c_lo / (double) lo;
            const double d1 = slope_dq - slope_c;
            if (d0 <= 0.0) yskn_dequant_rows_ = 0;
            else if (d1 < 0.0) yskn_dequant_rows_ = std::max<int64_t>(16, (lo + (int64_t) std::ceil(d0 / -d1) + 8) / 16 * 16);
            else yskn_dequant_rows_ = INT64_MAX;
            std::fprintf(stderr,
                         "xestrata plain: .yskn prompt products in FP16 (%s sums) from %s rows, compressed below "
                         "(%.2f / %.2f ms at %lld rows, %.2f ms at %lld)\n",
                         dense_half_sums_ ? "FP16" : "FP32",
                         yskn_dequant_rows_ == INT64_MAX ? "no" : std::to_string(yskn_dequant_rows_).c_str(),
                         1e3 * d_lo, 1e3 * c_lo, (long long) lo, 1e3 * d_hi, (long long) hi);
            std::lock_guard<std::mutex> lock(chosen.mu);
            chosen.of[ykey] = {yskn_dequant_rows_, dense_half_sums_};
            store(ydisk, yskn_dequant_rows_);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "xestrata plain: timing the .yskn prompt products: %s (default kept)\n", e.what());
            yskn_dequant_rows_ = 64;
            dense_half_sums_ = false;
        }
        return;
    }
    const auto key = std::make_tuple((int) w.type, w.n_in, w.n_out, P.T);
    // the int8 products of few rows take K in parts where the stream holds their buffer (iq_mmq.cpp's launch)
    prompt_split_reserve();
    {
        std::lock_guard<std::mutex> lock(chosen.mu);
        const auto it = chosen.of.find(key);
        if (it != chosen.of.end()) {
            dense_native_rows_ = it->second.rows;
            dense_half_sums_ = it->second.half;
            return;
        }
    }
    const auto disk = tune_fields({(int) w.type, w.n_in, w.n_out, P.T});
    if (load(disk, dense_native_rows_, 64)) {
        std::lock_guard<std::mutex> lock(chosen.mu);
        chosen.of[key] = {dense_native_rows_, dense_half_sums_};
        return;
    }
    prefill::Gemm& gm = prompt_gemm().gemm;
    PromptGemm& pg = prompt_gemm();
    const int64_t lo = 16, hi = P.T;
    using Clock = std::chrono::steady_clock;
    auto best1 = [&](const std::function<void()>& run) {   // one run's time
        const auto t0 = Clock::now();
        run();
        if (!strata::gpu::stream_sync(cs_)) return -1.0;
        return std::chrono::duration<double>(Clock::now() - t0).count();
    };
    auto best = [&](const std::function<void()>& run) {
        double t = 1e30;
        for (int i = 0; i < 4; ++i) {
            const double r = best1(run);
            if (r < 0) return -1.0;
            if (i > 0) t = std::min(t, r);
        }
        return t;
    };
    try {
        if (!strata::gpu::memset_async(P.hn, 0, (size_t) (hi * w.n_in) * 4, cs_) ||
            !strata::gpu::memset_async(P.x16, 0, (size_t) (hi * w.n_in) * 2, cs_))
            return;
        if (!pg.identity) {
            prefill::mmq::iota(P.identity, P.T, cs_);
            pg.identity = true;
        }
        // Gemm::native with its sums in FP32 and in FP16 (h), the faster at the chunk's rows taken for the products
        // from the normed rows
        double n[2], h[2], q[2];
        for (int i = 0; i < 2; ++i) {
            const int64_t T = i == 0 ? lo : hi;
            P.h_dense_bounds[0] = 0;
            P.h_dense_bounds[1] = (int32_t) T;
            if (!strata::gpu::copy_async(P.dense_bounds, P.h_dense_bounds, 2 * sizeof(int32_t), cs_)) return;
            // the two sums timed in turn, so that the GPU's clocks rising over the timings favour neither (the B70,
            // MOSS-Image's text encoder just opened, 2026-10-29: the products 2.4 times slower in one start of five,
            // FP16's timed after FP32's and taken)
            n[i] = h[i] = 1e30;
            for (int k = 0; k < 4; ++k) {
                const auto sums = [&](bool half) {
                    return best1([&] { gm.native(P.x16, w.type, w.data, P.sh_gate, T, w.n_out, w.n_in, 0, half); });
                };
                const double a = sums(false), b = sums(true);
                if (a < 0 || b < 0) return;
                if (k > 0) {
                    n[i] = std::min(n[i], a);
                    h[i] = std::min(h[i], b);
                }
            }
            q[i] = best([&] { prompt_dense_int8(w, P.hn, w.n_in, P.sh_gate, T, 0); });
            if (n[i] < 0 || h[i] < 0 || q[i] < 0) return;
        }
        // FP32's sums unless FP16's are clearly the faster (the GeForce's twice): the two form different values (the
        // GDN blocks' ssm_out takes them at every length), and a near tie (the B70, 2026-10-29: FP16's 0.80 ms at 512
        // rows, FP32's 0.83 in one start of five, 0.89 in the others) picked one or the other from start to start, the
        // same prompt's states, and an image made from them, changing with it
        dense_half_sums_ = h[1] * 1.2 < n[1];
        if (dense_half_sums_) { n[0] = h[0]; n[1] = h[1]; }
        // native - int8 = d0 + d1 (T - lo): FP16 from where it turns negative, at a multiple of 64 rows, so that the
        // timings' noise (the B70: 304 to 322 rows from start to start) leaves a prompt of a given length on one side
        const double d0 = n[0] - q[0], d1 = ((n[1] - q[1]) - d0) / (double) (hi - lo);
        if (d0 <= 0) dense_native_rows_ = 0;
        else if (d1 < 0) dense_native_rows_ = std::max<int64_t>(64, (lo + (int64_t) std::ceil(d0 / -d1) + 32) / 64 * 64);
        std::fprintf(stderr, "xestrata plain: dense products in FP16 (the products' library, %s sums) from %s rows, in "
                             "int8 below (%.2f / %.2f ms at %lld rows, %.2f / %.2f at %lld)\n",
                     dense_half_sums_ ? "FP16" : "FP32",
                     dense_native_rows_ == INT64_MAX ? "no" : std::to_string(dense_native_rows_).c_str(), 1e3 * n[0],
                     1e3 * q[0], (long long) lo, 1e3 * n[1], 1e3 * q[1], (long long) hi);
        std::lock_guard<std::mutex> lock(chosen.mu);
        chosen.of[key] = {dense_native_rows_, dense_half_sums_};
        store(disk, dense_native_rows_);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "xestrata plain: timing the dense products: %s (int8 kept)\n", e.what());
        dense_native_rows_ = INT64_MAX;
        dense_half_sums_ = false;
    }
}

// The parts' buffer of the int8 products of few rows (prefill::mmq::split_reserve): for the widest of the dense
// products a block takes, at their few rows
bool PlainModel::prompt_split_reserve() {
    int64_t n_out = spec_.n_embd;
    const Block& b = blocks_.front();
    for (const W* w : {&b.qkv, &b.z, &b.ssm_out, &b.q, &b.k, &b.v, &b.o, &b.qkv_all, &b.gu_all, &b.sh_gate, &b.sh_up,
                       &b.sh_down})
        if (w->data != nullptr) n_out = std::max<int64_t>(n_out, w->n_out);
    const int64_t split_rows =
        (pb_.T > 0 && dynamic_mmvq_scratch_on()) ? std::min<int64_t>(pb_.T, k::kIqMmqSplitRows) : k::kIqMmqSplitRows;
    return prefill::mmq::split_reserve(split_rows, n_out, cs_);
}

namespace {
// The routed path's small tables (the routing ids back, the rows' sources, entries and bounds, each group's blob table
// and bounds up) as kernels that read or write the pinned host buffers in place, not as copies (upstream 5480e2bad,
// #6053: a 224-byte record's host copy queued behind the streamed experts' copies, so a group's products waited for
// the experts in flight; Qwen3.8-Flash-Next's prompt path does the same with HostVec, upstream 1b3bb8f8).  The bytes
// are the same.  Measured 2026-11-23 (3 alternating rounds, the same answers): RTX 4070, Ornith-1.5 GSQ-RCO-3bit, a
// 3,562-token prompt 1,580 -> 1,530 ms (-3.2%, streamed experts); Qwen3.6 UD-Q4_K_XL there and every cell on the B70
// (all experts in VRAM) and the RX 9060 XT within 10 ms.  XESTRATA_PLAIN_MAPPED_TABLES=0: the copies.
inline bool mapped_tables() {
    static const bool on = [] { const char* v = strata::env_get("PLAIN_MAPPED_TABLES"); return v == nullptr || std::strtol(v, nullptr, 10) != 0; }();
    return on;
}
// up to 8 host-to-device copies of 4-byte words: one kernel, or copies with XESTRATA_PLAIN_MAPPED_TABLES=0
bool tables_up(std::initializer_list<k::MappedCopy> cs, strata::gpu::Stream s) {
    if (mapped_tables()) {
        std::vector<k::MappedCopy> v(cs);
        k::copy_from_mapped_multi(v.data(), (int) v.size(), s);
        return true;
    }
    for (const k::MappedCopy& c : cs)
        if (!strata::gpu::copy_async(c.dst, c.src, (size_t) c.words * 4, s)) return false;
    return true;
}
}  // namespace

bool PlainModel::prompt_routed(int64_t ml, int64_t T, bool cpu_share, bool large_share, int64_t max_cpu, int32_t* routes,
                                const std::function<void(int)>& mark, PromptRouted& st, std::string& err,
                                int k_override) {
    PromptBufs& P = pb_;
    const auto& lay = k::cpu::expert_layout();
    const int64_t N = spec_.n_embd, E = spec_.n_expert, FF = spec_.n_ff_exp;
    const int64_t K = k_override > 0 ? (int64_t) k_override : moe_kp();
    if (K <= 0 || K > spec_.n_expert_used) {
        err = "plain prompt: routed expert count " + std::to_string(K) + " exceeds model's " +
              std::to_string(spec_.n_expert_used);
        return false;
    }
    strata::gpu::Stream cs = cs_;
    PromptGemm& pg = prompt_gemm();
    if (!pg.identity && P.identity != nullptr) {
        prefill::mmq::iota(P.identity, std::max<int64_t>(P.T * spec_.n_expert_used, P.T), cs);
        pg.identity = true;
    }
    const auto& f = lay.fmt[(size_t) ml];
    const bool situ_fp16 = (f.act == k::kActSitu && P.f16 && f.gu_type != 42 && f.d_type != 42);
    const bool mmq_avail = P.int8 || nogate_int8_ok(spec_, P.xq != nullptr && P.hq != nullptr && P.identity != nullptr);
    const bool gpu_group = k::moe_route_gpu_enabled();
    bool layer_all_res = !res_.empty() && (size_t) ((ml + 1) * E) <= res_.size();
    if (layer_all_res && !tier_whole_) {
        for (int64_t e = 0; e < E; ++e) {
            if (res_[(size_t) (ml * E + e)] < 0) {
                layer_all_res = false;
                break;
            }
        }
    }
    // E1 Fast Path 1: All experts of this layer are VRAM-resident and routed through MMQ -> pure GPU grouping
    // (SLM histogram + parallel prefix sum + scatter) + compact GPU tile-run map with ZERO host sync / D2H / H2D.
    // XESTRATA_GPU_ROUTER_GROUP=0 bypasses this and restores legacy host grouping.
    const bool all_res_mmq =
        gpu_group && layer_all_res && routes == nullptr && route_dump_ == nullptr && !opt_.vram_elastic &&
        moe_ced_native_k_eff() == 0 && !situ_fp16 && mmq_avail &&
        (f.tail_off != 0 || !P.f16 || P.int8_below == INT64_MAX ||
         T * K < P.int8_below * std::min<int64_t>(E, std::max<int64_t>(T * K, 1)));
    if (all_res_mmq && pg.ensure_grp_bufs(E) && pg.ensure_res_wtab(res_, cache_, n_moe_, E, cs) &&
        prefill::mmq::run_map_reserve(std::min<int64_t>(T * K, E) + (T * K) / 16 + 1, cs)) {
        const int64_t nr = T * K;
        k::moe_route_lists(P.ids, nullptr, T, K, E, P.bounds, P.src, nullptr, pg.grp_cur_d, cs, P.slot, P.entry);
        const int up_type = k::cpu::native_mixed_gu(f) ? f.up_type : f.gu_type;
        const bool up_xq2 = k::iq_mmq_type_dup(up_type) != k::iq_mmq_type_dup(f.gu_type);
        prefill::mmq::quantize_scatter(P.hn, P.slot, P.src, P.xq, f.gu_type, N, N, T, (int) K, cs);
        if (up_xq2) prefill::mmq::quantize_scatter(P.hn, P.slot, P.src, P.xq2, up_type, N, N, T, (int) K, cs);
        mark(1);
        const int64_t gu_rows = f.has_gate ? 2 * FF : FF;
        const uint8_t* const* layer_wtab = pg.res_wtab_d + ml * E;
        prefill::mmq::Product gu;
        gu.type = f.gu_type; gu.w_rows = gu_rows; gu.w_cols = N; gu.n = (int) E; gu.xq = P.xq;
        gu.bounds = P.bounds; gu.ids = P.identity; gu.total_rows = nr; gu.max_rows = 0; gu.rows = nr;
        gu.dst = P.gu; gu.ld_dst = gu_rows; gu.wtab = layer_wtab; gu.woff = 0;
        if (k::cpu::native_mixed_gu(f)) {
            gu.w_rows = FF;
            pg.mmq.run(gu, cs);
            gu.type = up_type; gu.xq = up_xq2 ? P.xq2 : P.xq; gu.dst = P.gu + FF; gu.woff = f.up_off;
        }
        prefill::mmq::Product dn;
        dn.type = f.d_type; dn.w_rows = N; dn.w_cols = FF; dn.n = (int) E; dn.xq = P.hq;
        dn.bounds = P.bounds; dn.ids = f.tail_off != 0 ? P.identity : P.entry;
        dn.total_rows = nr; dn.max_rows = 0; dn.rows = nr;
        dn.dst = f.tail_off != 0 ? P.dm : P.parts;
        dn.ld_dst = N; dn.wtab = layer_wtab; dn.woff = f.down_off;
        if (f.tail_off != 0) {
            pg.mmq.run(gu, cs);
            const prefill::mmq::TailAt ta = prefill::mmq::tails_of(dn, f.tail_off - f.down_off);
            prefill::mmq::swiglu_tails(P.gu, P.hh, nr, FF, P.bounds, (int) E, ta, cs, f.act, f.situ_beta,
                                       f.situ_linear_beta);
            prefill::mmq::quantize(P.hh, nullptr, P.hq, f.d_type, FF, FF, nr, cs);
            pg.mmq.run(dn, cs);
            prefill::mmq::scale_rows_tails(P.dm, N, N, nr, P.bounds, (int) E, ta, cs);
        } else {
            if (!f.has_gate || k::cpu::native_mixed_gu(f) ||
                !pg.mmq.run_swiglu(gu, P.hq, f.d_type, nr, 0, /*interleaved=*/false, cs, f.act)) {
                pg.mmq.run(gu, cs);
                prefill::mmq::swiglu(P.gu, P.hh, nr, FF, /*interleaved=*/false, cs, false, f.act, f.situ_beta,
                                     f.situ_linear_beta);
                prefill::mmq::quantize(P.hh, nullptr, P.hq, f.d_type, FF, FF, nr, cs);
            }
            pg.mmq.run(dn, cs);
        }
        mark(2);
        if (f.tail_off != 0)
            k::gather_rows(reinterpret_cast<const uint8_t*>(P.dm), N * 4, P.slot, nr,
                           reinterpret_cast<uint8_t*>(P.parts), cs);
        return true;
    }

    // E1 Fast Path 1b: All experts of this layer are VRAM-resident on the FP16 path -> pure GPU grouping + batched
    // FP16 dequant + compact tile-map grouped GEMM with ZERO per-layer host sync (mirrors prefill.cpp).
    const bool all_res_f16 =
        !all_res_mmq && gpu_group && layer_all_res && routes == nullptr && route_dump_ == nullptr &&
        !opt_.vram_elastic && moe_ced_native_k_eff() == 0 && !situ_fp16 && P.f16 && P.int8 &&
        k::has_form(k::MatrixForm::f16_grouped) && !prefill::prefill_fp32_ref_enabled() &&
        !prefill::Gemm::llm_fp8(cs, false) && P.x16 != nullptr && P.xs16 != nullptr && P.h16 != nullptr &&
        P.dq_gu != nullptr && P.dq_d != nullptr && f.has_gate && f.tail_off == 0 && !k::cpu::native_mixed_gu(f) &&
        N % 256 == 0 && f.act == 0 && f.situ_beta == 0.0f &&
        k::xmx_gemm_ok(P.xs16, P.dq_gu, P.gu, 2 * FF, N, 2 * FF) &&
        k::xmx_gemm_ok(P.h16, P.dq_d, P.dm, N, FF, N) &&
        (P.gu_elems * 2) % 64 == 0 && (P.d_elems * 2) % 64 == 0;
    if (all_res_f16 && pg.ensure_grp_bufs(E) && pg.ensure_res_wtab(res_, cache_, n_moe_, E, cs)) {
        const int64_t nr = T * K;
        const int64_t avg_rows = std::max<int64_t>(1, (nr + E - 1) / E);
        const int G_step = std::min<int>(PromptBufs::kGroup, k::kIqDequantBatchMax);
        const uint8_t* const* layer_wtab = pg.res_wtab_d + ml * E;
        k::moe_route_lists(P.ids, nullptr, T, K, E, P.bounds, P.src, nullptr, pg.grp_cur_d, cs, P.slot, P.entry);
        prefill::gather_rows16(P.x16, P.src, P.xs16, nr, N, cs);
        mark(1);
        for (int64_t e0 = 0; e0 < E; e0 += G_step) {
            const int g = (int) std::min<int64_t>(G_step, E - e0);
            k::iq_dequant_experts_f16_batch(f.gu_type, f.d_type, layer_wtab + e0, g, f.up_off, f.down_off, FF, N,
                                            P.dq_gu, P.gu_elems, P.dq_d, P.d_elems, P.bounds + e0, cs);
            k::xmx_gemm_grouped_indirect(P.xs16, P.dq_gu, P.gu_elems, P.gu, P.bounds + e0, g, nr, avg_rows, 2 * FF, N,
                                         cs);
            prefill::swiglu_interleaved_range(P.gu, P.h16, P.bounds + e0, g, cs, FF);
            k::xmx_gemm_grouped_indirect(P.h16, P.dq_d, P.d_elems, P.dm, P.bounds + e0, g, nr, avg_rows, N, FF, cs,
                                         /*reuse_tiles=*/true);
        }
        mark(2);
        k::gather_rows(reinterpret_cast<const uint8_t*>(P.dm), N * 4, P.slot, nr,
                       reinterpret_cast<uint8_t*>(P.parts), cs);
        return true;
    }

    // E1 Fast Path 2 (mixed resident/offloaded or FP16): histogram on GPU (D2H only E+1 ints instead of T*K) and
    // scatter on GPU (H2D only E offsets instead of 2*T*K maps).
    const bool use_gpu_hist = gpu_group && routes == nullptr && route_dump_ == nullptr && pg.ensure_grp_bufs(E);
    std::vector<int32_t> count((size_t) E, 0);
    if (use_gpu_hist) {
        k::moe_route_histogram(P.ids, T * K, E, pg.grp_cnt_d, cs, /*allow_neg1=*/true);
        if ((cpu_share && !layer_all_res && !strata::gpu::copy_async(P.h_hn, P.hn, (size_t) (T * N) * 4, cs)) ||
            !strata::gpu::copy_async(pg.grp_cnt_h, pg.grp_cnt_d, (size_t) (E + 1) * 4, cs) ||
            !strata::gpu::stream_sync(cs)) {
            err = std::string("plain prompt: the routes: ") + strata::gpu::last_error();
            return false;
        }
        if (pg.grp_cnt_h[E] != 0) {
            err = "plain prompt: a routed expert is out of range";
            return false;
        }
        for (int64_t e = 0; e < E; ++e) {
            const int32_t c = pg.grp_cnt_h[e];
            count[(size_t) e] = c;
            if (c > 0) heat_[(size_t) (ml * E + e)] += (double) c;
        }
    } else {
        // Legacy host grouping path (also used when routes/route_dump_ is requested or XESTRATA_GPU_ROUTER_GROUP=0).
        if (mapped_tables()) k::copy_i32_from_mapped(P.h_ids, P.ids, T * K, cs);
        if ((cpu_share && !strata::gpu::copy_async(P.h_hn, P.hn, (size_t) (T * N) * 4, cs)) ||
            (!mapped_tables() && !strata::gpu::copy_async(P.h_ids, P.ids, (size_t) (T * K) * 4, cs)) ||
            !strata::gpu::stream_sync(cs)) {
            err = std::string("plain prompt: the routes: ") + strata::gpu::last_error();
            return false;
        }
        for (int64_t i = 0; i < T * K; ++i) {
            const int32_t e = P.h_ids[i];
            if (e == -1) continue;   // CED-MoE deferred sentinel
            if (e < 0 || e >= E) { err = "plain prompt: a routed expert is out of range"; return false; }
            ++count[(size_t) e];
            heat_[(size_t) (ml * E + e)] += 1.0;
        }
        dump_routes(ml, P.h_ids, T, K);
    }
    // the int8 products while the experts this layer routes to average fewer rows than this GPU measured them faster
    // at (int8_below, prefill::mmq::int8_rows_below: Qwen3.8-Flash-Next's rule), else the FP16 path - where every one
    // of them is in VRAM: the FP16 path copies a missed expert on the compute queue before its dequantization, where
    // the int8 products copy the next group's beside this one's products.  Ornith-1.5-35B-A3B GSQ-RCO 3bit on the RTX
    // 4070 (about 78% of the routed experts in VRAM), a 32K prompt's chunks of 8192 tokens (256 rows an expert, where
    // the products alone time FP16 8% faster): 2,934 tok/s in int8, 2,336 to 2,441 on the FP16 path (2026-11-12)
    int64_t routed = 0, missed = 0;
    for (int64_t e = 0; e < E; ++e) {
        routed += count[(size_t) e] > 0;
        missed += count[(size_t) e] > 0 && res_[(size_t) (ml * E + e)] < 0;
    }
    const bool use_mmq = !situ_fp16 && mmq_avail &&
                         (f.tail_off != 0 || !P.f16 || P.int8_below == INT64_MAX || missed > 0 ||
                          T * K < P.int8_below * std::max<int64_t>(routed, 1));
    if (routes != nullptr) std::copy(P.h_ids, P.h_ids + T * K, routes);
    // the CPU's share of the missed experts (after Project Maya's CPU lane, as the windows split them): of
    // the f experts not in VRAM, pcie_split_m's count over PCIe from the times measured at load, the rest
    // on the CPU pool beside the GPU, those with the fewest rows first; longer experts are split into jobs
    // of at most MAXT rows each.
    std::vector<char> on_cpu((size_t) E, 0);
    std::vector<int32_t> cpu_experts;
    if (cpu_share && f.gu_type != 42) {
        int64_t hits = 0;
        for (int64_t e = 0; e < E; ++e) hits += count[(size_t) e] > 0 && res_[(size_t) (ml * E + e)] >= 0;
        // the candidates and how many of them (core/expert_tier, as Qwen3.8-Flash-Next's prompt path takes them)
        const CpuShareCandidates cc = cpu_share_candidates(
            count.data(), E, ml, *src_, [&](int32_t e) { return res_[(size_t) (ml * E + e)] >= 0; },
            [](int32_t) { return false; }, large_share ? T : k::cpu::MAXT);
        // a fixed share (--prefill-cpu-share S) gives the CPU S of the missed experts, else the decode's split times:
        // the share measured on the prompt's layers (Qwen3.8-Flash-Next's) was no faster here.  Qwen3.6-35B-A3B
        // UD-Q4_K_XL on the RTX 4070 (2026-11-12, 2 rounds): the same with the split measured; with --pcie-frac 0, where
        // no split is measured and the CPU took none, 1K 519 -> 645 tok/s, 4K 1284 -> 1304, 32K 2651 -> 2371
        const double fixed = strata::prefill::cpu_share_setting();
        const int64_t want = std::min(max_cpu, cpu_share_count(cc.missed, hits, fixed > 0.0 ? fixed : -1.0, nullptr, &split_));
        cpu_share_take(cc.cand, want, P.cpu_cap, [&](int32_t e) { return src_->blob(ml, e); },
                       [&](int32_t e, int32_t, const uint8_t*) {
                           on_cpu[(size_t) e] = 1;
                           cpu_experts.push_back(e);
                       });
    }
    // The FP16 path's resident experts of at most direct_rows_most rows: their products iq_gemm_grouped_f16 takes
    // straight from their GGUF blocks in the cache (dequantized in local memory to the same FP16 values: the same bits
    // as dequantizing and multiplying, without writing the dequantized weights), as Qwen3.8-Flash-Next's prompt does
    // (prefill.cpp); past that bound (this GPU's timing) the weights decoded again for each tile of rows cost more than
    // dequantizing them once.  Gate and up of one type, the rows of up right after gate's; the f16_from_blocks form.
    // STRATA_PREFILL_FUSED=0: every expert dequantized.
    static const bool fused_on = [] {
        const char* v = strata::env_get("PREFILL_FUSED");
        return v == nullptr || std::strtol(v, nullptr, 10) != 0;
    }();
    const bool fuse_res = fused_on && !use_mmq && f.has_gate && f.tail_off == 0 && !k::cpu::native_mixed_gu(f) &&
                          f.up_off == (size_t) FF * f.gu_row && k::has_form(k::MatrixForm::f16_from_blocks) &&
                          k::iq_gemm_grouped_ok(f.gu_type, 2 * FF, N) && k::iq_gemm_grouped_ok(f.d_type, N, FF);
    const int64_t direct_most = fuse_res ? prefill::mmq::direct_rows_most(f, (size_t) lay.blob_bytes(ml)) : 0;
    auto fusable = [&](int64_t e) {
        return fuse_res && count[(size_t) e] <= direct_most && res_[(size_t) (ml * E + e)] >= 0;
    };
    // rows in expert order, the GPU's experts first (their bounds one run; the fusable ones before the others), the
    // CPU's after them
    std::vector<int32_t> experts, start((size_t) E, 0);
    int64_t gpu_rows = 0;
    size_t nf = 0;   // experts' first nf: the fusable
    {
        int32_t at = 0;
        for (int pass = 0; pass < 3; ++pass)
            for (int64_t e = 0; e < E; ++e)
                if (count[(size_t) e] > 0 && (pass == 2 ? on_cpu[(size_t) e] != 0
                                                        : on_cpu[(size_t) e] == 0 && fusable(e) == (pass == 0))) {
                    start[(size_t) e] = at;
                    at += count[(size_t) e];
                    if (pass < 2) experts.push_back((int32_t) e);
                    if (pass == 0) ++nf;
                }
        for (int32_t e : experts) gpu_rows += count[(size_t) e];
    }
    // the group bounds: the routed rows of the experts in `experts` order, absolute
    int64_t nb = 0;
    for (int32_t e : experts) P.h_bounds[nb++] = start[(size_t) e];
    P.h_bounds[nb] = (int32_t) gpu_rows;
    if (use_gpu_hist) {
        std::copy(start.begin(), start.end(), pg.grp_off_h);
        if (!tables_up({{pg.grp_off_d, pg.grp_off_h, E}, {P.bounds, P.h_bounds, nb + 1}}, cs)) {
            err = std::string("plain prompt: the groups: ") + strata::gpu::last_error();
            return false;
        }
        k::moe_route_scatter_from_offsets(P.ids, nullptr, T, K, E, pg.grp_off_d, P.src, nullptr, pg.grp_cur_d, cs,
                                          P.slot, P.entry);
        if (!cpu_experts.empty()) {
            int64_t cpu_rows_n = 0;
            for (int32_t e : cpu_experts) cpu_rows_n += count[(size_t) e];
            if (cpu_rows_n > 0 &&
                (!strata::gpu::copy_async(P.h_src + gpu_rows, P.src + gpu_rows, (size_t) cpu_rows_n * 4, cs) ||
                 !strata::gpu::copy_async(P.h_entry + gpu_rows, P.entry + gpu_rows, (size_t) cpu_rows_n * 4, cs) ||
                 !strata::gpu::stream_sync(cs))) {
                err = std::string("plain prompt: the CPU groups: ") + strata::gpu::last_error();
                return false;
            }
        }
    } else {
        std::vector<int32_t> fill(start);
        for (int64_t i = 0; i < T * K; ++i) {
            const int32_t e = P.h_ids[i];
            if (e == -1) {
                P.h_slot[i] = 0;
                continue;
            }
            const int32_t row = fill[(size_t) e]++;
            P.h_src[row] = (int32_t) (i / K);   // the token whose row it reads
            P.h_slot[i] = row;                  // where routing entry i finds its expert's output
            P.h_entry[row] = (int32_t) i;       // the int8 down product's: the row it writes
        }
        const bool use_slot = !use_mmq || f.tail_off != 0;
        if (!tables_up({{P.src, P.h_src, T * K}, {use_slot ? P.slot : P.entry, use_slot ? P.h_slot : P.h_entry, T * K},
                        {P.bounds, P.h_bounds, nb + 1}}, cs)) {
            err = std::string("plain prompt: the groups: ") + strata::gpu::last_error();
            return false;
        }
    }
    // a layer whose gate and up differ in type: up's rows too, into xq2 where the two repeat the
    // blocks differently (Q2_K against another type)
    const int up_type = k::cpu::native_mixed_gu(f) ? f.up_type : f.gu_type;
    const bool up_xq2 = k::iq_mmq_type_dup(up_type) != k::iq_mmq_type_dup(f.gu_type);
    if (use_mmq) {
        if (use_gpu_hist && moe_ced_native_k_eff() == 0) {
            prefill::mmq::quantize_scatter(P.hn, P.slot, P.src, P.xq, f.gu_type, N, N, T, (int) K, cs);
            if (up_xq2) prefill::mmq::quantize_scatter(P.hn, P.slot, P.src, P.xq2, up_type, N, N, T, (int) K, cs);
        } else {
            prefill::mmq::quantize(P.hn, P.src, P.xq, f.gu_type, N, N, T * K, cs);
            if (up_xq2) prefill::mmq::quantize(P.hn, P.src, P.xq2, up_type, N, N, T * K, cs);
        }
    } else {
        prefill::gather_rows16(P.x16, P.src, P.xs16, T * K, N, cs);
    }
    mark(1);
    // whether a missed expert's blob is assembled into a short-lived buffer, asked of each: with a RAM copy of part
    // of the layer the first expert says nothing of the others (as the read-ahead below)
    bool transient = false;
    for (int32_t e : experts)
        if (res_[(size_t) (ml * E + e)] < 0 && src_->transient(ml, e)) {
            transient = true;
            break;
        }
    // a source that assembles its experts from the files (transient: GGUF read in place): each group's missed experts
    // read ahead on the source's threads (prefetch, its page faults side by side), the next group's while this one is
    // copied and multiplied.  Group gi of the loop below takes the gi-th kGroup of the missed experts in order.
    // (GLM-5.3-Flash UD-IQ3_XXS on the B70, a 1K-token prompt: its 11,735 missed experts took 22 s read one by one.)
    // (each expert asked: with a RAM copy of part of the layer the first expert says nothing of the others - the
    // layer's file reads went one by one whenever its lowest routed expert was in RAM)
    std::vector<std::vector<int64_t>> ahead;
    if (use_mmq) {
        int64_t missed = 0;   // the loop's groups count every missed expert: a group's read-ahead takes its file ones
        for (int32_t e : experts)
            if (res_[(size_t) (ml * E + e)] < 0) {
                if (missed++ % PromptBufs::kGroup == 0) ahead.emplace_back();
                if (src_->transient(ml, e)) ahead.back().push_back(e);
            }
    } else if (transient && strata::core::lazy_prestage_active(T)) {
        // Short-turn lazy prestage (<4096 rows): prefetch only the routed non-resident transient experts per FP16 group.
        for (size_t g0 = nf; g0 < experts.size(); g0 += PromptBufs::kGroup) {
            const size_t g1 = std::min<size_t>(experts.size(), g0 + PromptBufs::kGroup);
            ahead.emplace_back();
            for (size_t j = g0; j < g1; ++j) {
                const int32_t e = experts[j];
                if (res_[(size_t) (ml * E + e)] < 0 && src_->transient(ml, e)) ahead.back().push_back(e);
            }
        }
    }
    std::future<void> fetch;
    auto fetch_group = [&](size_t i) {
        if (i < ahead.size() && !ahead[i].empty())
            fetch = std::async(std::launch::async, [this, ml, &ahead, i] {
                src_->prefetch(ml, ahead[i].data(), (int64_t) ahead[i].size());
            });
    };
    fetch_group(0);
    // int8: as many experts a launch as the staging lets (those in VRAM read where they lie, kGroup from
    // RAM at most), gate/up, the SwiGLU, its rows to int8, down
    // a transient source's blobs through pinned host memory (h_stage's halves, as the device staging's) with the copies
    // beside the products, instead of each copied from pageable memory before the next is read
    const bool bounce = transient && P.h_stage != nullptr && pg.overlap();
    for (size_t g0 = 0, gi = 0; use_mmq && g0 < experts.size(); ++gi) {
        if (transient && !bounce && !strata::gpu::stream_sync(cs)) {   // the staging's last readers are done
            err = std::string("plain prompt: ") + strata::gpu::last_error();
            return false;
        }
        if (fetch.valid()) fetch.wait();   // this group's missed experts are assembled
        fetch_group(gi + 1);
        size_t g1 = g0;
        int staged = 0;
        int64_t mr = 0;
        // the half of the staging this group takes; its copies wait for the products two groups back
        const bool ovl = (!transient || bounce) && pg.overlap();
        const int h = (int) (gi % 2);
        if (bounce && pg.ready_live[h] && !strata::gpu::event_sync(pg.ready[h])) {   // the half's last copies are done
            err = std::string("plain prompt: ") + strata::gpu::last_error();
            return false;
        }
        strata::gpu::Stream ccs = ovl ? pg.xs : cs;
        if (ovl && pg.used_live[h] && !strata::gpu::stream_wait_event(ccs, pg.used[h])) {
            err = std::string("plain prompt: ") + strata::gpu::last_error();
            return false;
        }
        for (; g1 < experts.size(); ++g1) {
            const int32_t e = experts[g1];
            const int32_t sl = res_[(size_t) (ml * E + e)];
            const uint8_t* blob = nullptr;
            if (sl >= 0) {
                blob = cache_.device_slot(sl);
            } else {
                if (staged == PromptBufs::kGroup) break;
                const size_t at = (size_t) ((ovl ? h * PromptBufs::kGroup : 0) + staged++) * lay.max_blob;
                uint8_t* dst = P.stage + at;
                const uint8_t* hb = src_->blob(ml, e);
                if (bounce && hb != nullptr) {
                    std::memcpy(P.h_stage + at, hb, f.bytes);
                    hb = P.h_stage + at;
                }
                const bool copied = hb != nullptr && (transient && !bounce ? strata::gpu::copy(dst, hb, f.bytes)
                                                                           : strata::gpu::copy_async(dst, hb, f.bytes, ccs));
                if (!copied) { err = "plain prompt: an expert could not be read"; return false; }
                blob = dst;
            }
            P.h_wtab[g1] = blob;
            mr = std::max<int64_t>(mr, count[(size_t) e]);
        }
        if (ovl && (!strata::gpu::event_record(pg.ready[h], ccs) || !strata::gpu::stream_wait_event(cs, pg.ready[h]))) {
            err = std::string("plain prompt: ") + strata::gpu::last_error();
            return false;
        }
        if (ovl) pg.ready_live[h] = true;
        const int G = (int) (g1 - g0);
        const int32_t r0 = P.h_bounds[g0], nr = P.h_bounds[g1] - r0;
        int32_t* hrb = P.h_rbounds + g0 + gi;
        for (int q = 0; q <= G; ++q) hrb[q] = P.h_bounds[g0 + (size_t) q] - r0;
        static_assert(sizeof(void*) == 8, "a blob pointer is two words");
        if (!tables_up({{static_cast<void*>(P.wtab + g0), static_cast<const void*>(P.h_wtab + g0), 2 * (int64_t) G},
                        {P.rbounds + g0 + gi, hrb, (int64_t) G + 1}}, cs)) {
            err = std::string("plain prompt: the groups: ") + strata::gpu::last_error();
            return false;
        }
        const int64_t gu_rows = f.has_gate ? 2 * FF : FF;
        prefill::mmq::Product gu;
        gu.type = f.gu_type; gu.w_rows = gu_rows; gu.w_cols = N; gu.n = G; gu.xq = P.xq;
        gu.bounds = P.bounds + g0; gu.ids = P.identity; gu.total_rows = T * K; gu.max_rows = mr; gu.rows = nr;
        gu.dst = P.gu; gu.ld_dst = gu_rows; gu.wtab = P.wtab + g0; gu.woff = 0;
        if (k::cpu::native_mixed_gu(f)) {   // the gate rows, then the up rows in their own type
            gu.w_rows = FF;
            pg.mmq.run(gu, cs);
            gu.type = up_type; gu.xq = up_xq2 ? P.xq2 : P.xq; gu.dst = P.gu + FF; gu.woff = f.up_off;
        }
        prefill::mmq::Product dn;
        dn.type = f.d_type; dn.w_rows = N; dn.w_cols = FF; dn.n = G; dn.xq = P.hq;
        dn.bounds = P.rbounds + g0 + gi; dn.ids = f.tail_off != 0 ? P.identity : (P.entry + r0);
        dn.total_rows = nr; dn.max_rows = mr;
        dn.dst = f.tail_off != 0 ? (P.dm + (int64_t) r0 * N) : P.parts;
        dn.ld_dst = N; dn.wtab = P.wtab + g0; dn.woff = f.down_off;   // routing order (or dm for tail scaling)
        // the SwiGLU and the down's int8 rows in the gate/up kernel where it takes them (not gate and up apart, nor NVFP4 tails)
        if (f.tail_off != 0) {
            pg.mmq.run(gu, cs);
            const prefill::mmq::TailAt ta = prefill::mmq::tails_of(dn, f.tail_off - f.down_off);
            prefill::mmq::swiglu_tails(P.gu + (int64_t) r0 * gu_rows, P.hh + (int64_t) r0 * FF, nr, FF, P.bounds + g0, G,
                                       ta, cs, f.act, f.situ_beta, f.situ_linear_beta);
            prefill::mmq::quantize(P.hh + (int64_t) r0 * FF, nullptr, P.hq, f.d_type, FF, FF, nr, cs);
            pg.mmq.run(dn, cs);
            prefill::mmq::scale_rows_tails(P.dm + (int64_t) r0 * N, N, N, nr, P.bounds + g0, G, ta, cs);
        } else {
            if (!f.has_gate || k::cpu::native_mixed_gu(f) ||
                !pg.mmq.run_swiglu(gu, P.hq, f.d_type, nr, r0, /*interleaved=*/false, cs, f.act)) {
                pg.mmq.run(gu, cs);
                prefill::mmq::swiglu(P.gu + (int64_t) r0 * gu_rows, P.hh + (int64_t) r0 * FF, nr, FF,
                                     /*interleaved=*/false, cs, false, f.act, f.situ_beta, f.situ_linear_beta);
                prefill::mmq::quantize(P.hh + (int64_t) r0 * FF, nullptr, P.hq, f.d_type, FF, FF, nr, cs);
            }
            pg.mmq.run(dn, cs);
        }
        if (ovl) {
            if (!strata::gpu::event_record(pg.used[h], cs)) {
                err = std::string("plain prompt: ") + strata::gpu::last_error();
                return false;
            }
            pg.used_live[h] = true;
        }
        g0 = g1;
    }
    // the CPU's rows go into parts after the GPU's products are queued (it computes beside them): here on
    // the int8 path, which writes parts itself; after the FP16 path's gather, which writes every routing
    // entry's row of parts (the CPU's from rows of dm no product wrote)
    if (use_mmq && f.tail_off == 0 && !cpu_experts.empty() && !prompt_cpu_experts(ml, cpu_experts, count, start, err))
        return false;
    st.cpu_n += (int64_t) cpu_experts.size();
    for (int32_t e : cpu_experts) st.cpu_rows += count[(size_t) e];
    for (int64_t e = 0; e < E; ++e) st.miss_n += count[(size_t) e] > 0 && res_[(size_t) (ml * E + e)] < 0;
    // A layer the int8 products could take (their types) has its gate and up rows dequantized interleaved, with down's,
    // in one launch an expert (iq_dequant_expert_f16, Qwen3.8-Flash-Next's layout and launch; three launches an expert
    // before), the SwiGLU reading them so; else gate rows then up rows (the GGUF order)
    const bool il = P.int8 && f.has_gate && f.tail_off == 0 && !k::cpu::native_mixed_gu(f) && N % 256 == 0;
    // the fusable experts, kIqGemmGroup a launch, from their cache slots
    std::vector<const void*> fgu, fd;
    for (size_t j0 = 0; !use_mmq && j0 < nf; j0 += (size_t) k::kIqGemmGroup) {
        const size_t j1 = std::min(nf, j0 + (size_t) k::kIqGemmGroup);
        fgu.clear();
        fd.clear();
        int64_t maxr = 0;
        for (size_t j = j0; j < j1; ++j) {
            const int32_t e = experts[j];
            const uint8_t* blob = cache_.device_slot(res_[(size_t) (ml * E + e)]);
            fgu.push_back(blob);
            fd.push_back(blob + f.down_off);
            maxr = std::max<int64_t>(maxr, count[(size_t) e]);
        }
        const int G = (int) (j1 - j0);
        const int64_t r0 = P.h_bounds[j0], r1 = P.h_bounds[j1];
        k::iq_gemm_grouped_f16(f.gu_type, P.xs16, fgu.data(), il ? FF : 0, P.gu, 2 * FF, P.bounds + j0, G, maxr, 2 * FF,
                               N, cs);
        prefill::mmq::swiglu(P.gu + r0 * 2 * FF, P.hh + r0 * FF, r1 - r0, FF, il, cs, false, f.act, f.situ_beta,
                             f.situ_linear_beta);
        kernels::f32_to_f16_bulk(P.hh + r0 * FF, P.h16 + r0 * FF, (r1 - r0) * FF, cs);
        k::iq_gemm_grouped_f16(f.d_type, P.h16, fd.data(), 0, P.dm, N, P.bounds + j0, G, maxr, N, FF, cs);
    }
    for (size_t g0 = nf, gi = 0; !use_mmq && g0 < experts.size(); g0 += PromptBufs::kGroup, ++gi) {
        const int G = (int) std::min<size_t>(PromptBufs::kGroup, experts.size() - g0);
        if (transient && !strata::gpu::stream_sync(cs)) {   // the staging's last readers are done
            err = std::string("plain prompt: ") + strata::gpu::last_error();
            return false;
        }
        if (fetch.valid()) fetch.wait();
        fetch_group(gi + 1);
        // the launch for the group's own largest expert (Qwen3.8-Flash-Next's): the layer's largest padded every group
        int64_t maxr = 0;
        for (int q = 0; q < G; ++q) maxr = std::max<int64_t>(maxr, count[(size_t) experts[g0 + (size_t) q]]);
        // a group of at most direct_most rows an expert: its products straight from the blobs (cache slots, staging)
        const bool grp_direct = maxr <= direct_most;
        fgu.clear();
        fd.clear();
        const void* batch_blobs[k::kIqDequantBatchMax];
        const bool batch_il = !grp_direct && il && G <= k::kIqDequantBatchMax;
        for (int q = 0; q < G; ++q) {   // each expert's weights, then FP16
            const int32_t e = experts[g0 + (size_t) q];
            const int32_t sl = res_[(size_t) (ml * E + e)];
            const uint8_t* blob = nullptr;
            if (sl >= 0) {
                blob = cache_.device_slot(sl);
            } else {
                uint8_t* dst = P.stage + (size_t) q * lay.max_blob;
                const uint8_t* hb = src_->blob(ml, e);
                const bool copied = hb != nullptr &&
                    (transient ? strata::gpu::copy(dst, hb, f.bytes) : strata::gpu::copy_async(dst, hb, f.bytes, cs));
                if (!copied) { err = "plain prompt: an expert could not be read"; return false; }
                blob = dst;
            }
            if (f.tail_off != 0) P.h_wtab[g0 + (size_t) q] = blob;
            if (grp_direct) {
                fgu.push_back(blob);
                fd.push_back(blob + f.down_off);
                continue;
            }
            if (batch_il) {
                batch_blobs[q] = blob;
                continue;
            }
            uint16_t* dq = P.dq_gu + (size_t) q * P.gu_elems;
            uint16_t* dqd = P.dq_d + (size_t) q * P.d_elems;
            if (il) {
                k::iq_dequant_expert_f16(f.gu_type, blob, blob + f.up_off, FF, N, dq, f.d_type, blob + f.down_off, dqd,
                                         cs);
                continue;
            }
            if (!f.has_gate) {
                k::dequant_f16(f.up_type >= 0 ? f.up_type : f.gu_type, blob + f.up_off, 0, FF, N, dq, cs);
            } else if (k::cpu::native_mixed_gu(f)) {   // gate and up of different types: each by its own
                k::dequant_f16(f.gu_type, blob, 0, FF, N, dq, cs);
                k::dequant_f16(f.up_type, blob + f.up_off, 0, FF, N, dq + FF * N, cs);
            } else {
                k::dequant_f16(f.gu_type, blob, 0, 2 * FF, N, dq, cs);
            }
            k::dequant_f16(f.d_type, blob + f.down_off, 0, N, FF, dqd, cs);
        }
        if (batch_il) {
            k::iq_dequant_experts_f16_batch_host(f.gu_type, f.d_type, batch_blobs, G, f.up_off, f.down_off, FF, N,
                                                 P.dq_gu, P.gu_elems, P.dq_d, P.d_elems, cs);
        }
        const int32_t* hbnd = P.h_bounds + g0;
        const int32_t* dbnd = P.bounds + g0;
        const int64_t r0 = hbnd[0], r1 = hbnd[G];
        if (f.tail_off != 0 &&
            !tables_up({{static_cast<void*>(P.wtab + g0), static_cast<const void*>(P.h_wtab + g0), 2 * (int64_t) G}},
                       cs)) {
            err = std::string("plain prompt: the groups: ") + strata::gpu::last_error();
            return false;
        }
        const int64_t gu_rows = f.has_gate ? 2 * FF : FF;
        if (grp_direct)
            k::iq_gemm_grouped_f16(f.gu_type, P.xs16, fgu.data(), il ? FF : 0, P.gu, 2 * FF, dbnd, G, maxr, 2 * FF, N,
                                   cs);
        else if (!prefill::Gemm::f16_groups(P.xs16, P.dq_gu, P.gu_elems, P.gu, hbnd, G, gu_rows, N, cs))
            k::xmx_gemm_grouped(P.xs16, P.dq_gu, P.gu_elems, P.gu, dbnd, G, maxr, gu_rows, N, cs);
        // h = silu(gate) * up (or SiTU or ReLU^2), then FP16 for the down product
        prefill::mmq::TailAt ta{};
        if (f.tail_off != 0) {
            prefill::mmq::Product dn{};
            dn.type = f.d_type; dn.w_rows = N; dn.w_cols = FF; dn.wtab = P.wtab + g0; dn.woff = f.down_off;
            ta = prefill::mmq::tails_of(dn, f.tail_off - f.down_off);
            prefill::mmq::swiglu_tails(P.gu + r0 * gu_rows, P.hh + r0 * FF, r1 - r0, FF, P.bounds + g0, G, ta, cs,
                                       f.act, f.situ_beta, f.situ_linear_beta);
        } else {
            prefill::mmq::swiglu(P.gu + r0 * gu_rows, P.hh + r0 * FF, r1 - r0, FF, il, cs, false, f.act, f.situ_beta,
                                 f.situ_linear_beta);
        }
        kernels::f32_to_f16_bulk(P.hh + r0 * FF, P.h16 + r0 * FF, (r1 - r0) * FF, cs);
        if (grp_direct)
            k::iq_gemm_grouped_f16(f.d_type, P.h16, fd.data(), 0, P.dm, N, dbnd, G, maxr, N, FF, cs);
        else if (!prefill::Gemm::f16_groups(P.h16, P.dq_d, P.d_elems, P.dm, hbnd, G, N, FF, cs))
            k::xmx_gemm_grouped(P.h16, P.dq_d, P.d_elems, P.dm, dbnd, G, maxr, N, FF, cs);
        if (f.tail_off != 0) {
            prefill::mmq::scale_rows_tails(P.dm + r0 * N, N, N, r1 - r0, P.bounds + g0, G, ta, cs);
        }
    }
    mark(2);
    // routing entry i's output into row i, then the weighted sum (and the gated shared expert)
    if (!use_mmq || f.tail_off != 0)
        k::gather_rows(reinterpret_cast<const uint8_t*>(P.dm), N * 4, P.slot, T * K,
                       reinterpret_cast<uint8_t*>(P.parts), cs);
    if ((!use_mmq || f.tail_off != 0) && !cpu_experts.empty() && !prompt_cpu_experts(ml, cpu_experts, count, start, err))
        return false;
    return true;
}

bool PlainModel::prompt_routed_tuned(int64_t ml, int64_t T, bool cpu_share, int32_t* routes,
                                     const std::function<void(int)>& mark, PromptRouted& st, std::string& err) {
    const int mode = cpu_share_staged_3k_mode();
    const bool eligible = cpu_share && T >= 2048 && T <= 3072 && mode != 0;
    if (eligible && mode < 0 && prompt_share_pending_) {
        float ms = 0;
        if (!strata::gpu::event_sync(prompt_share_events_[1]) ||
            !strata::gpu::event_elapsed_ms(&ms, prompt_share_events_[0], prompt_share_events_[1])) {
            err = "plain prompt: share timing event"; return false;
        }
        prompt_share_3k_.add(prompt_share_arm_, prompt_share_layer_, prompt_share_missed_, ms, "plain");
        prompt_share_pending_ = false;
    }
    const bool tune = eligible && mode < 0 && !prompt_share_3k_.decided();
    const bool large = eligible && (mode == 1 || (mode < 0 && prompt_share_3k_.next()));
    if (tune) {
        if (!prompt_share_events_[0] && (!strata::gpu::event_create(&prompt_share_events_[0], true) ||
                                          !strata::gpu::event_create(&prompt_share_events_[1], true))) {
            err = "plain prompt: share timing event"; return false;
        }
        if (!strata::gpu::event_record(prompt_share_events_[0], cs_)) { err = "plain prompt: share timing start"; return false; }
    }
    // The trial moves at most 16 experts; the chosen path takes its full share after the timing.
    if (!prompt_routed(ml, T, cpu_share, large, tune && large ? 16 : INT64_MAX, routes, mark, st, err)) return false;
    if (tune && st.miss_n > 0 && (!large || st.cpu_n > 0)) {
        if (!strata::gpu::event_record(prompt_share_events_[1], cs_)) { err = "plain prompt: share timing end"; return false; }
        prompt_share_pending_ = true; prompt_share_arm_ = large; prompt_share_layer_ = ml; prompt_share_missed_ = st.miss_n;
    }
    return true;
}

bool PlainModel::prompt(const int32_t* tokens, int64_t n, int64_t pos, int32_t* out, float* logits, std::string& err) {
    if (ernie_) return ernie_prompt(tokens, n, pos, out, logits, err);
    if (suzume_) return suzume_prompt(tokens, n, pos, out, logits, err);
    if (loop_) return loop_prompt(tokens, n, pos, out, logits, err);
    if (cpu_ != nullptr) return cpu_run(tokens, n, pos, 1, out, logits, err);
    if (tp_degree_ > 1) {
        if (n <= 0) {
            err = "plain model: no tokens to read";
            return false;
        }
        std::vector<int32_t> last_out(static_cast<size_t>(opt_.max_t), 0);
        std::vector<float> last_logits(
            logits != nullptr ? static_cast<size_t>(opt_.max_t) * static_cast<size_t>(n_vocab_) : 0u);
        if (!forward_run(tokens, n, pos, last_out.data(), logits != nullptr ? last_logits.data() : nullptr, err,
                         [this, n](int64_t read) {
                             if (prompt_progress_) prompt_progress_(read, n);
                         })) {
            return false;
        }
        const int last_T = static_cast<int>((n - 1) % opt_.max_t) + 1;
        if (out != nullptr) *out = last_out[static_cast<size_t>(last_T - 1)];
        if (logits != nullptr) {
            std::memcpy(logits, last_logits.data() + static_cast<size_t>(last_T - 1) * static_cast<size_t>(n_vocab_),
                        static_cast<size_t>(n_vocab_) * sizeof(float));
        }
        seed_draft_shortlist(tokens, n);
        return true;
    }
    // upstream 711a7e937: the stall report asks this stream (the one the prompt's waits block on) whether its work is done
    const strata::core::WatchedStream watched("the prompt path's compute stream", cs_, strata::core::current_device());
    const bool ok = next_.empty() ? prompt_one(tokens, n, pos, out, logits, err)
                                  : prompt_split(tokens, n, pos, out, logits, err);
    if (ok) seed_draft_shortlist(tokens, n);
    return ok;
}

bool PlainModel::product_shape(int64_t layer, ProductHook::Which which, int64_t& n_out, int64_t& n_in) const {
    if (layer < 0 || layer >= (int64_t) blocks_.size()) return false;
    const Block& b = blocks_[(size_t) layer];
    const W* w = nullptr;
    switch (which) {
    case ProductHook::kQkv: w = b.recurrent ? &b.qkv : nullptr; break;
    case ProductHook::kZ: w = b.recurrent ? &b.z : nullptr; break;
    case ProductHook::kAlpha: w = b.recurrent ? &b.alpha : nullptr; break;
    case ProductHook::kBeta: w = b.recurrent ? &b.beta : nullptr; break;
    case ProductHook::kSsmOut: w = b.recurrent ? &b.ssm_out : nullptr; break;
    case ProductHook::kQ: w = b.recurrent ? nullptr : &b.q; break;
    case ProductHook::kK: w = b.recurrent ? nullptr : &b.k; break;
    case ProductHook::kV: w = b.recurrent ? nullptr : &b.v; break;
    case ProductHook::kO: w = b.recurrent ? nullptr : &b.o; break;
    case ProductHook::kGate: w = dense_ ? &b.sh_gate : nullptr; break;
    case ProductHook::kUp: w = dense_ ? &b.sh_up : nullptr; break;
    case ProductHook::kDown: w = dense_ ? &b.sh_down : nullptr; break;
    }
    if (w == nullptr || w->n_out <= 0) return false;
    n_out = w->n_out;
    n_in = w->n_in;
    return true;
}

bool PlainModel::encode(const int32_t* tokens, int64_t n, float* hidden, std::string& err, bool final_norm) {
    if (!dense_ || !next_.empty() || hidden == nullptr || n <= 0 || n > opt_.max_cells) {
        err = "plain model: encode takes 1 .. max_cells tokens of a dense model on one GPU";
        return false;
    }
    if (!reset(err)) return false;
    if (opt_.encoder && !encoder_buffers(n, err)) return false;   // the prompt in one chunk (the K/V cells are shared)
    enc_out_ = hidden;
    enc_norm_ = final_norm;
    int32_t next = 0;
    const bool ok = prompt_one(tokens, n, 0, &next, nullptr, err);
    enc_out_ = nullptr;
    enc_norm_ = true;
    if (!ok && err.empty()) err = "plain model: the device cannot lend the prompt's buffers";
    return ok;
}

// A layer split's prompt: every stage's buffers for chunks as long as its GPU's tier lends them, then each chunk of the
// longest through the stages in turn, the rows handed on through pinned memory, a stage of shorter chunks reading them
// in its own.  Chunks of the shortest everywhere made the RTX 4070's 1K the B70's too, which then read every missed
// expert four times as often: GLM-5.3-Flash's 4K prompt 78 tok/s (B70 + 4070, 2026-10-20)
bool PlainModel::prompt_split(const int32_t* tokens, int64_t n, int64_t pos, int32_t* out, float* logits,
                              std::string& err) {
    const std::vector<PlainModel*> c = chain();
    int64_t T = n;
    for (PlainModel* st : c) {
        if (st->opt_.prompt_chunk <= 0 || n <= 0 || st->prompt_host_ == nullptr ||
            (st->hand_host_ == nullptr && !(st->first() && st->last()))) {
            err.clear();
            return false;
        }
        T = std::min(T, st->opt_.prompt_chunk);
    }
    if (pos < 0 || pos + n > opt_.max_cells) { err = "plain prompt: past the context"; return false; }
    auto give_back = [&](size_t upto) {
        std::string e2;
        for (size_t i = 0; i < upto; ++i) {
            const OnDevice on(c[i]->dev_);
            (void) c[i]->prompt_return(e2);
        }
    };
    int64_t longest = 0;
    for (size_t i = 0; i < c.size(); ++i) {
        const OnDevice on(c[i]->dev_);
        if (!c[i]->prompt_borrow(T, err)) {
            give_back(i);
            if (c[i]->borrow_short_) {   // as prompt_one: the windows read the prompt
                static bool said = false;
                if (!said) std::fprintf(stderr, "xestrata plain: %s: prompts are read through the decode windows\n", err.c_str());
                said = true;
                err.clear();
            }
            return false;
        }
        longest = std::max(longest, c[i]->pb_.T);
    }
    // Validate XESTRATA_HANDOFF_PIPE contract (v2 §3.1, §3.2, m02) and checked byte sizes before allocating planes.
    strata::core::HandoffPipePlan pipe_plan;
    if (!strata::core::resolve_handoff_pipe(longest, strata::env_get("HANDOFF_PIPE"), pipe_plan, err,
                                            /*auto_allow_pipe=*/true)) {
        give_back(c.size());
        return false;
    }
    // XESTRATA_TP2_PEER: each stage's rows on in host memory pinned on its GPU and the next one's, the next stage
    // reading them in place: no host copy between the stages (two with --pipeline-windows), and both copies DMA.
    // A stage whose pair refuses it hands on through its own pinned memory, said once
    for (size_t i = 0; i + 1 < c.size(); ++i) {
        PlainModel* st = c[i];
        if (st->hand_w_ <= 0 || st->hand_w_ != c[i + 1]->hand_w_) {
            give_back(c.size());
            err = "plain prompt: mismatched stage handoff width across layer split";
            return false;
        }
        size_t elems = 0, need = 0;
        if (!strata::core::checked_mul_size((size_t) longest, (size_t) st->hand_w_, elems) ||
            !strata::core::checked_mul_size(elems, sizeof(float), need)) {
            give_back(c.size());
            err = "plain prompt: handoff buffer size overflow";
            return false;
        }
        bool peer = strata::core::shared_pinned_on() && c[i + 1]->dev_ != st->dev_;
        for (int b = 0; peer && b < 2; ++b) {
            if (st->hand_peer_[b].bytes() >= need) continue;
            std::string why;
            peer = st->hand_peer_[b].alloc(need, {st->dev_, c[i + 1]->dev_}, why);
            if (!peer) {
                std::string rel_err;
                (void) st->hand_peer_[0].release_checked(rel_err);
                (void) st->hand_peer_[1].release_checked(rel_err);
                static bool said = false;
                if (!said)
                    std::fprintf(stderr, "xestrata plain: the layer split's rows through each GPU's own pinned memory: %s\n",
                                 why.c_str());
                said = true;
            }
        }
        c[i + 1]->hand_in_peer_ = peer;
    }
    // stage s's rows of chunk j: its pair's buffer j % 2 (or its own pinned memory)
    auto hand_of = [&](size_t s, size_t j) {
        PlainModel* st = c[s];
        return s + 1 < c.size() && c[s + 1]->hand_in_peer_ ? st->hand_peer_[j % 2].data() : st->hand_host_;
    };
    bool ok = true;
    const bool use_tick_pipe =
        (opt_.pipeline_windows > 0) || (pipe_plan.pieces >= 2 && c.size() >= 2 && n > longest);
    if (!use_tick_pipe) {
        for (int64_t c0 = 0, j = 0; ok && c0 < n; c0 += longest, ++j) {
            const float* hand = nullptr;
            for (size_t s = 0; s < c.size(); ++s) {
                PlainModel* st = c[s];
                const OnDevice on(st->dev_);
                st->hand_out_ = hand_of(s, (size_t) j);
                if (!st->prompt_chunks(tokens, n, pos, out, logits, err, c0, c0 + longest, hand)) { ok = false; break; }
                hand = st->hand_out_;
            }
            if (ok && prompt_progress_) prompt_progress_(std::min(n, c0 + longest), n);
        }
    } else {
        // Pipelined chunks across stages: stage s reads chunk j while stage s + 1 reads chunk j - 1 on distinct
        // edge-owned parity buffers (hand_peer_[j % 2] or per-edge hands[s][j]), joined at each tick barrier so
        // no stage overwrites an input still read downstream (v2 §3.2, B05).
        std::vector<int64_t> starts;
        for (int64_t c0 = 0; c0 < n; c0 += longest) starts.push_back(c0);
        const size_t J = starts.size(), S = c.size();
        std::vector<std::vector<float>> hands(S * J);
        std::vector<std::string> errs(S);
        std::vector<char> failed(S, 0);
        auto run = [&](size_t s, size_t j) {
            PlainModel* st = c[s];
            const OnDevice on(st->dev_);
            st->hand_out_ = hand_of(s, j);
            const float* hand = s == 0 ? nullptr
                                : st->hand_in_peer_ ? c[s - 1]->hand_peer_[j % 2].data()
                                                    : hands[(s - 1) * J + j].data();
            if (!st->prompt_chunks(tokens, n, pos, out, logits, errs[s], starts[j], starts[j] + longest, hand)) {
                failed[s] = 1;
                return;
            }
            if (s + 1 < S && !c[s + 1]->hand_in_peer_) {
                const int64_t rows = std::min(n, starts[j] + longest) - starts[j];
                hands[s * J + j].assign(st->hand_host_, st->hand_host_ + (size_t) rows * (size_t) st->hand_w_);
            }
        };
        for (size_t tick = 0; ok && tick < J + S - 1; ++tick) {
            piping_ = true;
            {
                std::vector<std::thread> later;
                for (size_t s = 1; s < S; ++s)
                    if (tick >= s && tick - s < J) later.emplace_back(run, s, tick - s);
                if (tick < J) run(0, tick);
                for (auto& t : later) t.join();
            }
            piping_ = false;
            for (size_t s = 0; s < S && ok; ++s)
                if (failed[s]) {
                    err = errs[s];
                    ok = false;
                }
            if (ok) {
                for (size_t s = 1; s < S; ++s) {
                    if (tick >= s && tick - s < J) {
                        std::vector<float>().swap(hands[(s - 1) * J + (tick - s)]);
                    }
                }
                if (tick >= S - 1) {
                    const size_t j = tick - (S - 1);
                    if (prompt_progress_) prompt_progress_(std::min(n, starts[j] + longest), n);
                }
            }
        }
    }
    std::string err2;
    for (PlainModel* st : c) {
        st->hand_out_ = nullptr;
        st->hand_in_peer_ = false;
        const OnDevice on(st->dev_);
        if (!st->prompt_return(err2) && ok) { err = err2; ok = false; }
        if (ok) st->activate_decode_kv_boost(pos + n);
    }
    if (!ok) return false;
    for (PlainModel* st : c) {   // each tier's counts from the prompt, its free slots filled (prompt_one)
        const OnDevice on(st->dev_);
        if (!st->prompt_settle(err)) return false;
    }
    return true;
}

bool PlainModel::prompt_one(const int32_t* tokens, int64_t n, int64_t pos, int32_t* out, float* logits,
                            std::string& err) {
    if (opt_.prompt_chunk <= 0 || n <= 0 || prompt_host_ == nullptr) { err.clear(); return false; }
    if (pos < 0 || pos + n > opt_.max_cells) { err = "plain prompt: past the context"; return false; }
    const auto tb = std::chrono::steady_clock::now();
    // one chunk the prompt's length, up to prompt_chunk (prompt_borrow may take fewer). For short prompts that can
    // enter the bucketed SYCL/HIP/CUDA graph cache, carve at the bucket size {16,32,64,128} so pb_ buffer addresses
    // stay stable across lengths in the same bucket (W0-4 §2.3 B.2).
    int64_t borrow_T = std::min<int64_t>(n, opt_.prompt_chunk);
    const int32_t sp_bucket = core::short_prefill_bucket(n);
    if (sp_bucket > 0 && sp_bucket <= opt_.prompt_chunk &&
        (dense_ ? sp_bucket <= prompt_dev_T_ : (!prompt_dev_.at.empty() && sp_bucket <= prompt_dev_T_)) &&
        short_prefill_graphs_.enabled(cs_)) {
        borrow_T = sp_bucket;
    }
    if (!prompt_borrow(borrow_T, err)) {
        // a report on WSL 2 (an RTX 2050, 4 GB): the tier lent too little for even a short chunk and every request
        // failed; the windows read the prompt instead (slower, but it answers), said once
        if (borrow_short_) {
            static bool said = false;
            if (!said) std::fprintf(stderr, "xestrata plain: %s: prompts are read through the decode windows\n", err.c_str());
            said = true;
            err.clear();
        }
        return false;
    }
    static const bool profile = strata::env_get("PROMPT_PROFILE") != nullptr;
    if (profile)
        std::fprintf(stderr, "xestrata plain: borrowing the tier's slots %.1f ms\n",
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb).count());
    auto since = [](std::chrono::steady_clock::time_point t) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
    };
    auto tc = std::chrono::steady_clock::now();
    bool lm_ran = false;
    bool ok = prompt_layer_major(tokens, n, pos, out, logits, lm_ran, err);
    if (ok && !lm_ran) ok = prompt_chunks(tokens, n, pos, out, logits, err, 0, n, nullptr);
    const double chunks_ms = since(tc);
    tc = std::chrono::steady_clock::now();
    std::string err2;
    if (!prompt_return(err2) && ok) { err = err2; return false; }
    if (ok) activate_decode_kv_boost(pos + n);
    if (profile)
        std::fprintf(stderr, "xestrata plain: the chunks %.1f ms, giving the tier its slots back %.1f ms\n", chunks_ms, since(tc));
    const auto t0 = std::chrono::steady_clock::now();
    if (ok && !prompt_settle(err)) return false;
    if (profile)
        std::fprintf(stderr, "xestrata plain: the tier after the prompt: %.1f ms\n",
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    return ok;
}

bool PlainModel::prompt_chunks(const int32_t* tokens, int64_t n, int64_t pos, int32_t* out, float* logits,
                               std::string& err, int64_t c_begin, int64_t c_end, const float* hand_in) {
    if (glm_) return prompt_chunks_glm5(tokens, n, pos, out, logits, err, c_begin, c_end, hand_in);
    PromptBufs& P = pb_;
    const ModelSpec& s = spec_;
    const int64_t N = s.n_embd, NH = s.n_head, HD = s.key_length, NKV = nkv_, HV = s.ssm_dt_rank, HK = s.ssm_n_group;
    const int64_t E = s.n_expert, K = moe_kp();
    const int64_t FS = dense_ ? s.n_ff : s.n_ff_shexp, qw = (has_gate_ ? 2 : 1) * NH * HD;
    const float eps = (float) s.rms_eps;
    const bool loop = s.arch == ModelArch::SenseNovaLoop;
    const k::QsaShapes qs = attn_shapes();
    strata::gpu::Stream cs = cs_;
    prefill::KvStagePrefetch kv_prefetch(cs, qs, n_pages_, P.kv_stage, page_table_);
    const auto next_kv_host = [&](int64_t l) -> const k::KvHostPools* {
        for (++l; l < le_; ++l) {
            const auto a = blocks_[(size_t) l].attn;
            if (a >= 0 && kv_streamed((size_t) a)) return &kv_host_[(size_t) a];
        }
        return nullptr;
    };
    prefill::Gemm& gm = prompt_gemm().gemm;
    using prefill::ActDtype;
    using prefill::ActView;
    using prefill::RotState;
    const bool fp32_ref = prefill::prefill_fp32_ref_enabled();
    ActView x16;
    const uint16_t* yskn_in_x = nullptr;
    const int8_t* yskn_in_si = nullptr;
    const int32_t* yskn_in_pi = nullptr;
    int yskn_in_cols = 0;
    int64_t yskn_in_t = 0;
    auto f16 = [&](const float* x, int64_t rows, int64_t cols) {
        kernels::f32_to_f16_bulk(x, P.x16, rows * cols, cs);
        x16 = {P.x16, rows, cols, cols, ActDtype::FP16};
        yskn_in_x = nullptr;
    };
    auto prep_x16 = [&](const W& w, const float* primal, int64_t rows) {
        if (w.hdmd_block > 0) {
            if (x16.rot == RotState::GgufHadamard && x16.rot_block == w.hdmd_block && x16.rot_signs == w.hdmd_signs &&
                x16.rows == rows && x16.cols == w.n_in) return;
            if (x16.rot != RotState::None) f16(primal, rows, w.n_in);
            k::hadamard_rows_f16(P.x16, rows, w.n_in, w.hdmd_block, w.hdmd_signs, cs);
            x16 = {P.x16, rows, w.n_in, w.n_in, ActDtype::FP16, RotState::GgufHadamard,
                   (uint16_t) w.hdmd_block, w.hdmd_signs};
            yskn_in_x = nullptr;
        } else if (x16.rot != RotState::None) {
            f16(primal, rows, w.n_in);
        }
    };
    const bool gdn_tc = !fp32_ref && k::has_form(k::MatrixForm::f16_grouped);
    auto project_ab = [&](const W& alpha, const W& beta, int64_t rows) {
        if (!gdn_tc || rows < 16 || alpha.type != 0 || beta.type != 0 || alpha.hdmd_block || beta.hdmd_block ||
            alpha.n_in != N || beta.n_in != N || alpha.n_out != HV || beta.n_out != HV ||
            P.gemm_elems < 2 * HV * N || !P.gemm_scratch ||
            !k::xmx_gemm_ok(P.x16, P.gemm_scratch, P.ab, 2 * HV, N, 2 * HV)) return false;
        const ActView hn{P.hn, rows, N, N, ActDtype::FP32};
        x16 = {P.x16, rows, N, N, ActDtype::FP16};
        x16.saturated = true;
        yskn_in_x = nullptr;
        const ActView w16{P.gemm_scratch, 2 * HV, N, N, ActDtype::FP16};
        prefill::gdn_pack_ab(hn, static_cast<const float*>(alpha.data), static_cast<const float*>(beta.data), x16,
                             w16, cs);
        gm.f16(x16.as_f16(), w16.as_f16(), P.ab, rows, 2 * HV, N, 2 * HV, /*half_sums=*/false);
        return true;
    };
    // a dense product from float rows x (ldx a row) in int8 below dense_native_rows_ rows where the weight is the int8
    // products'; false: the caller takes Gemm::native from the FP16 copy
    const bool dense_on = dense_int8_env() && prefill::mmq::chosen();   // as for the experts: PlainModel::prompt_int8
    // an encoder's adapters (set_product_hook): the products from their FP16 inputs, each followed by the hook
    const bool hooked = hook_ != nullptr && enc_out_ != nullptr;
    auto dense = [&](const W& w, const float* x, int64_t ldx, float* y, int64_t T, int64_t ldy = 0) {
        return !hooked && T < dense_native_rows_ && prompt_dense_int8(w, x, ldx, y, T, ldy);
    };
    auto proj = [&](const W& w, float* y, int64_t T, int64_t ldy = 0, bool half_sums = false) {
        if (w.yk != nullptr) {
            const k::YsknDev& d = *w.yk;
            const bool can_reuse = T < yskn_dequant_rows_
                                       ? (T <= k::kYsknMmaRows && (T <= k::kYsknMaxRows || k::yskn_mma_take((int) T, cs)))
                                       : (T <= yskn_prompt_rows_);
            const bool reuse = can_reuse && yskn_in_x == P.x16 && yskn_in_si == d.sign_in && yskn_in_pi == d.perm_in &&
                               yskn_in_cols == d.cols && yskn_in_t == T;
            prompt_yskn(w, P.x16, w.n_in, y, T, ldy, reuse);
            if (can_reuse) {
                yskn_in_x = P.x16;
                yskn_in_si = d.sign_in;
                yskn_in_pi = d.perm_in;
                yskn_in_cols = d.cols;
                yskn_in_t = T;
            } else {
                yskn_in_x = nullptr;
            }
            return;
        }
        const int64_t T_gemm =
            (T >= 32 && ((T + 7) & ~int64_t(7)) <= P.T && k::onednn_dense_ok(cs)) ? ((T + 7) & ~int64_t(7)) : T;
        gm.native_llm(P.x16, w.type, w.data, y, T_gemm, w.n_out, w.n_in, dense_, ldy, half_sums);
    };
    // the routed experts in their quantized blocks (int8 products, iq_mmq: on the matrix engines, else by dp4a where the
    // FP16 products have none either) where every layer's types are theirs (prompt_int8, decided with the buffers) and
    // a chunk's layer has few enough rows an expert (prompt_routed), else dequantized to FP16
    const bool use_mmq = P.int8 || nogate_int8_ok(spec_, P.xq != nullptr && P.hq != nullptr && P.identity != nullptr);
    // the CPU's share of the missed experts needs the split's times (measured at load from pinned RAM, on the decode
    // window's kernels: the int8 and the FP16 path take them alike); STRATA_PLAIN_CPU_SHARE=0, or
    // --prefill-cpu-share 0 (STRATA_PREFILL_CPU_SHARE, as Qwen3.8-Flash-Next's): every expert on the GPU
    static const bool cpu_env = [] {
        const char* v = strata::env_get("PLAIN_CPU_SHARE");
        return v == nullptr || std::strtol(v, nullptr, 10) != 0;
    }();
    const double share_setting = strata::prefill::cpu_share_setting();
    const bool cpu_share = cpu_env && share_setting != 0.0 &&
                           (share_setting > 0.0 || (split_.c > 0.0 && split_.p > 0.0)) && P.cpu_cap > 0;
    static const bool prompt_attn_on = [] {   // STRATA_PLAIN_PROMPT_ATTN=0: the decode's attention kernel
        const char* v = strata::env_get("PLAIN_PROMPT_ATTN");
        return v == nullptr || std::strtol(v, nullptr, 10) != 0;
    }();
    PromptGemm& pg = prompt_gemm();
    const int64_t rows_id = P.T * std::max<int64_t>(K, 1);   // the identity's rows: the routed ones, or a dense chunk's
    if (use_mmq && !pg.identity) {
        prefill::mmq::iota(P.identity, rows_id, cs);
        pg.identity = true;
    }
    // STRATA_PROMPT_PROFILE=1: the time of each stage, the stream synchronized after each (slower; for finding where it
    // goes): 0 the GDN layers, 4 the attention layers, 1 the router and the host's grouping, 2 the experts, 3 the shared
    // expert and the combine
    static const bool profile = strata::env_get("PROMPT_PROFILE") != nullptr;
    double stage_ms[16] = {};   // 5-9: GDN parts (sum -> 0); 10-15: attention parts (sum -> 4)
    int64_t cpu_n = 0, cpu_rows = 0, miss_n = 0;   // for the profile: the CPU's experts and rows, the missed experts
    auto mark = [&](int stage, std::chrono::steady_clock::time_point& t) {
        if (!profile) return;
        strata::gpu::stream_sync(cs);
        const auto now = std::chrono::steady_clock::now();
        stage_ms[stage] += std::chrono::duration<double, std::milli>(now - t).count();
        t = now;
    };
    auto t_mark = std::chrono::steady_clock::now();
    try {
        // the chunk's routes, every MoE layer's, for the adaptive tier's counts (below, after the chunk)
        const int64_t L = n_moe_;
        std::vector<int32_t> routes(prompt_routed_.empty() ? 0 : (size_t) (L * P.T * K));
        const int64_t c_last = std::min(n, c_end);
        if (c_last > c_begin) ring_advance(pos + c_begin, c_last - c_begin);
        // the position after the last staging copies (an event of this call's)
        struct Staged {
            strata::gpu::Event* e = nullptr;
            bool set = false;
            ~Staged() { if (e != nullptr) strata::gpu::event_destroy(e); }
            bool mark(strata::gpu::Stream s) {
                if (e == nullptr && !strata::gpu::event_create(&e)) return false;
                set = strata::gpu::event_record(e, s);
                return set;
            }
            bool wait() { return !set || strata::gpu::event_sync(e); }
        } staged;
        // Twindex keeps pooled indexer keys in host USM for VRAM savings; during prompt prefill (high query count)
        // stage one layer's active blocks into a single temporary VRAM buffer so tiled GEMM selection runs at native
        // prefill speed with bit-exact KV construction, falling back to twindex_->select only if VRAM is full.
        struct TwStage {
            float* p = nullptr;
            int64_t blocks = 0;
            strata::gpu::Stream s = nullptr;
            ~TwStage() {
                if (p != nullptr) {
                    if (s != nullptr) strata::gpu::stream_sync(s);
                    strata::gpu::free(p);
                }
            }
        } tw_stage;
        if (sparse_qsa_ && twindex_ && twindex_->ready()) {
            const int64_t max_blk = opt_.max_cells / 4 + 1;
            const int64_t need_blk = std::min<int64_t>((pos + c_last) / 4 + 1, max_blk);
            if (need_blk > 0 && strata::gpu::alloc_device((void**) &tw_stage.p, (size_t) need_blk * 128 * sizeof(float))) {
                tw_stage.blocks = need_blk;
                tw_stage.s = cs;
            }
        }
        // the rows handed on, into this stage's own pinned memory (and its rows out from there).  XESTRATA_TP2_PEER
        // (prompt_split): read where they are and written on into the next stage's, both pinned on the two GPUs
        if (!first() && !hand_in_peer_)
            std::memcpy(hand_host_, hand_in, (size_t) ((c_last - c_begin) * hand_w_) * 4);
        // Stay inside the caller's cut (checkpoint / batch yield). Hand-offs and special layer-major paths
        // retain their own shape and scratch layout; encoders must keep the full attention span.
        const int64_t count = c_last - c_begin;
        const auto chunks = first() && last() && c_begin == 0 && c_end == n && !opt_.encoder && !ernie_ &&
                                    strata::env_auto("DYNAMIC_CHUNK") != 0
            ? prefill::plan_prompt_chunks(count, pos, P.T, dynamic_chunk_cap_)
            : prefill::PromptChunkPlan{count, P.T};
        for (int64_t c0 = c_begin; c0 < c_last; c0 += chunks.rows_at(c0 - c_begin)) {
            kv_prefetch.begin_sweep();
            enc_row0_ = c0;   // the chunk's first row (block_hook_)
            const int64_t T_real = chunks.rows_at(c0 - c_begin), p0 = pos + c0;
            float* hand = hand_host_ != nullptr ? hand_host_ + (c0 - c_begin) * hand_w_ : nullptr;
            const float* hand_rd = hand_in_peer_ ? hand_in + (c0 - c_begin) * hand_w_ : hand;
            float* hand_wr = hand_out_ != nullptr ? hand_out_ + (c0 - c_begin) * hand_w_ : hand;
            // the staging buffers are pinned host memory the last chunk's copies read: written again only once those
            // copies ran (a dense model's chunk has nothing else that waits on the host, and its next inputs went
            // over the last chunk's before the GPU read them: PLaMo 3 Translate and Qwen3.5 through the FP16 and the
            // decode kernels read garbage from the second chunk on, 2026-11-09)
            if (!staged.wait()) {
                err = std::string("plain prompt: staging: ") + strata::gpu::last_error();
                return false;
            }
            if (first()) {
                if (!prompt_embed(tokens + c0, T_real, p0, P, err)) return false;
            } else if (!strata::gpu::copy_async(loop ? P.g_hs : P.x, hand_rd, (size_t) (T_real * (loop ? 2 * N : N)) * 4, cs)) {
                err = std::string("plain prompt: staging: ") + strata::gpu::last_error();
                return false;
            }
            if (loop && !first() && !s.mhc_active_before(lb_)) k::glm5_hc_mean(P.g_hs, P.x, N, T_real, cs, 2);
            if (!staged.mark(cs)) {
                err = std::string("plain prompt: staging: ") + strata::gpu::last_error();
                return false;
            }
            if (dense_on && !pg.identity) {   // the dense products' row map (the experts' sets it too)
                prefill::mmq::iota(P.identity, rows_id, cs);
                pg.identity = true;
            }
            const bool fp32_ref = prefill::prefill_fp32_ref_enabled();
            if (fp32_ref) prefill::log_prefill_fp32_ref_once();
            const bool eff_half_sums = !fp32_ref && dense_half_sums_;
            const auto iqr_mode = iqr_act_mode_ == 1 ? k::iqr::ActScaleMode::Group256 : k::iqr::ActScaleMode::Group128;
            // the last token's logits, by the decode's head (an encoder's chunks write their rows instead, below)
            auto last_logits = [&] {
                if (c0 + T_real < n || enc_out_ != nullptr) return;
                k::native_qsa_rms_norm_weighted(P.x + (T_real - 1) * N, out_norm_, P.hn, (int) N, 1, eps, cs);
                head_logits(P.hn, 1, cs);
                pick(logits_, 1, p0 + T_real - 1, m_out_, cs);   // the last token's position, as forward counts
            };
            // the MTP layer after the trunk, its K/V a cell ahead: row t pairs the trunk's normed row t with the token
            // after it (the prompt's last row with a stand-in, rewritten by spec_start once the token is picked).
            // Only its K/V cells are read after prefill, so Q, attention and FFN/MoE are skipped, and when MTP uses
            // sliding-window attention earlier cells outside the post-prompt window are skipped as well.
            const auto mtp_sl = strata::prefill::share_rules::mtp_prefill_slice(
                has_mtp_, pos, n, c0, T_real, opt_.max_cells, mtp_.swa, s.swa_window);
            const bool mtp_chunk = mtp_sl.run;
            const int core_len = loop_ad_.active ? (loop_ad_.core_end - loop_ad_.core_start) : 0;
            const int64_t gdn_c = 2 * HK * s.ssm_d_state + s.ssm_d_inner;

            auto run_trunk = [&](int64_t T, bool for_graph, int64_t graph_attn_cap, bool graph_exact_t) -> bool {
                x16 = {};
                yskn_in_x = nullptr;
                yskn_in_si = nullptr;
                yskn_in_pi = nullptr;
                yskn_in_cols = 0;
                yskn_in_t = 0;
                if (for_graph) {
                    k::qsa_prompt_steps_meta(P.steps, P.pos_q, P.pos_k, P.dense_bounds, d_short_meta_, T, qs, cs);
                } else {
                    k::qsa_prompt_steps(P.steps, P.pos_q, P.pos_k, P.dense_bounds, p0, T, qs, cs);
                }
                // Shared FP16 prefill fast path for .rad IQR-V4 weights: dequantize row strips directly to FP16 into
                // `P.gemm_scratch` and multiply through `prefill::Gemm::f16_llm` (oneDNN / rocBLAS / cuBLASLt / xmx_gemm),
                // paired with orthonormal FWHT128 in `P.x16` when T reaches the device-calibrated threshold.
                auto can_rad_f16 = [&](const W& w) {
                    if (fp32_ref || !rad_f16_eligible(w)) return false;
                    if (const int64_t rows = rad_f16_override(); rows != 0) return T >= rows;
                    const auto it = rad_f16_rows_.find(rad_tune_shape(w));
                    return it != rad_f16_rows_.end() && T >= it->second;
                };
                auto rad_attn_f16 = [&](const Block& b) {
                    return !nemotron_ && (b.recurrent ? (b.qkv_all.iq != nullptr ? can_rad_f16(b.qkv_all)
                                                                                 : can_rad_f16(b.qkv) && can_rad_f16(b.z))
                                                      : can_rad_f16(b.q) && can_rad_f16(b.k) && can_rad_f16(b.v));
                };
                auto rad_ffn_f16 = [&](const Block& b) {
                    return (dense_ || b.dense_ffn) && can_rad_f16(b.sh_down) &&
                           (b.gu_all.iq != nullptr ? can_rad_f16(b.gu_all) : can_rad_f16(b.sh_gate) && can_rad_f16(b.sh_up));
                };
                auto rad_view = [&](int64_t cols) {
                    x16 = {P.x16, T, cols, cols, ActDtype::FP16, RotState::RadFwht128Orthonormal, k::iqr::kBlockK};
                    x16.saturated = true;
                    yskn_in_x = nullptr;
                };
                auto add_norm_fwht = [&](float* delta, const float* norm, float* hn) {
                    rad_view(N);
                    const ActView residual{P.x, T, N, N, ActDtype::FP32};
                    const ActView update{delta, T, N, N, ActDtype::FP32};
                    k::rad_ops::add_rmsnorm_fwht_f16(residual, update, norm, eps, x16, hn, cs);
                };
                int64_t norm_ready = -1;
                auto proj_iqr_f16 = [&](const W& w, const ActView& x_rot, float* y, int64_t ldy = 0, bool add = false) {
                    x_rot.require_rot(RotState::RadFwht128Orthonormal, k::iqr::kBlockK);
                    prompt_rad_f16(w, x_rot.as_f16(), y, T, ldy, add);
                };
                auto proj_iqr_f16_16 = [&](const W& w, const uint16_t* x16_rot, uint16_t* y16, int64_t ldy = 0,
                                           bool allow_half = true) -> prefill::ActDtype {
                    if (fp32_ref) return prefill::ActDtype::None;
                    const int64_t n_out = w.n_out, k_in = w.n_in;
                    const int64_t ld = ldy > 0 ? ldy : n_out;
                    const int64_t strip = std::min<int64_t>(n_out, (P.gemm_elems / k_in / 16) * 16);
                    if (strip <= 0) return prefill::ActDtype::None;
                    const bool half_avail = allow_half && gm.half_ok(cs);
                    if (strip == n_out) {
                        const bool fp8_cand = T >= prefill::Gemm::kLlmFp8Rows && n_out >= 1024 && k_in % 32 == 0 &&
                                              n_out % 16 == 0 && ld % 16 == 0 && gm.llm_fp8(cs, dense_);
                        const bool w8_cand = T >= prefill::Gemm::kLlmW8a8Rows && n_out >= 1024 &&
                                             k_in % k::kI8Rotate == 0 && gm.llm_w8a8_bf16(cs, dense_);
                        if (!half_avail && !fp8_cand && !w8_cand) return prefill::ActDtype::None;
                        k::rad_ops::iqr_dequant_f16(*w.iq, 0, n_out, P.gemm_scratch, cs);
                        return gm.f16_llm_16(x16_rot, P.gemm_scratch, y16, T, n_out, k_in, dense_, ld, allow_half);
                    }
                    if (!half_avail) return prefill::ActDtype::None;
                    for (int64_t r0 = 0; r0 < n_out; r0 += strip) {
                        const int64_t nr = std::min<int64_t>(strip, n_out - r0);
                        k::rad_ops::iqr_dequant_f16(*w.iq, r0, nr, P.gemm_scratch, cs);
                        gm.native_half(x16_rot, /*F16*/ 1, P.gemm_scratch, y16 + r0, T, nr, k_in, ld);
                    }
                    return prefill::ActDtype::FP16;
                };
                // from the normed rows: int8 where it can, else FP16 (x16, written once a layer if any product needs it),
                // its sums in FP16 where that was measured faster (a norm's rows keep them in FP16's range)
                auto proj_hn = [&](const W& w, float* y, int64_t ldy = 0) {
                    if (w.iq != nullptr) {
                        k::iqr::gemm(*w.iq, P.iqr_xq, P.iqr_xs, (int) T, y, ldy > 0 ? ldy : w.n_out, cs);
                        return;
                    }
                    if (!dense(w, P.hn, N, y, T, ldy)) {
                        prep_x16(w, P.hn, T);
                        proj(w, y, T, ldy, eff_half_sums);
                    }
                };
                // C2/C3/C4: 16-bit output path (W8A8 BF16 via i8_gemm_bf16, FP8 BF16, or FP16 native_half) when downstream
                // consumes the output once via typed `swiglu_pair_16` / `add_16` / `gated_fwht_f16_from_16`.
                const bool half_rows = eff_half_sums && !hooked && !plamo_ && !loop && yskn_ == nullptr &&
                                       rad_ == nullptr && T >= dense_native_rows_ && gm.half_ok(cs);
                const bool lowp_16_rows =
                    !fp32_ref && !hooked && !plamo_ && !loop && yskn_ == nullptr && rad_ == nullptr &&
                    T >= dense_native_rows_ &&
                    ((T >= prefill::Gemm::kLlmFp8Rows && gm.llm_fp8(cs, dense_)) ||
                     (T >= prefill::Gemm::kLlmW8a8Rows && gm.llm_w8a8_bf16(cs, dense_)));
                const bool rad_16_rows =
                    !fp32_ref && !hooked && !plamo_ && !loop && rad_ != nullptr &&
                    ((eff_half_sums && gm.half_ok(cs)) ||
                     (T >= prefill::Gemm::kLlmFp8Rows && gm.llm_fp8(cs, dense_)) ||
                     (T >= prefill::Gemm::kLlmW8a8Rows && gm.llm_w8a8_bf16(cs, dense_)));
                const size_t loop_row_bytes = (size_t) T * (size_t) N * sizeof(float);
                for (int64_t l = lb_; l < le_; ++l) {
                if (loop_ad_.active && loop_ad_.visit_pass[(size_t) l] >= 1) {
                    const int p = loop_ad_.visit_pass[(size_t) l];
                    const int step = loop_ad_.visit_core_step[(size_t) l];
                    if (step == 0) {
                        if (!strata::gpu::copy_async(P.loop_m_penult, P.loop_m_prev, loop_row_bytes, cs)) {
                            err = "plain prompt: copying looped m_penult";
                            return false;
                        }
                        const auto& we = loop_ad_.workspace_entries[(size_t) (p - 1)];
                        k::loop_workspace_entry(P.loop_anchor, P.loop_m_prev, we.norm_a, we.norm_s, we.gs_eff, we.gm_eff,
                                                we.entry_a, we.entry_b, P.x, P.qfull, P.loop_rank, P.hn, (int) T,
                                                (int) N, we.rank, 1e-5f, 1e-6f, cs);
                    }
                    const auto& mx = loop_ad_.cross_pass_mixers[(size_t) (p - 1)][(size_t) step];
                    k::loop_cross_pass_mix(P.loop_m_prev, mx.norm_w, mx.mix_a, mx.mix_b, mx.g_eff, mx.dk_eff, P.x, P.hn,
                                           P.loop_rank, P.mix, (int) T, (int) N, mx.rank, 1e-5f, cs);
                }
                bind_block(l);   // a streamed block's matrices
                const Block& b = blocks_[(size_t) l];
                const BlockLoopLoras* lr =
                    (loop_ad_.active && (size_t) l < loop_ad_.visit_loras.size() &&
                     loop_ad_.visit_loras[(size_t) l].any())
                        ? &loop_ad_.visit_loras[(size_t) l]
                        : nullptr;
                const int64_t cvec_l = phys_layer_of(l);
                const bool blk_16 = (half_rows || lowp_16_rows) && lr == nullptr && !k::cvec().covers_block_out(cvec_l);
                const bool rad_blk_16 = rad_16_rows && lr == nullptr && !k::cvec().covers_block_out(cvec_l);
                auto can_combine = [&](const W& w) {
                    // If the fused weight would still need strips, keep the original launch shapes.
                    return prompt_pack_limit_ != 0 && (uint64_t) P.T * 2 * FS * 4 <= prompt_pack_limit_ &&
                           !fp32_ref && hook_ == nullptr && block_hook_ == nullptr && lr == nullptr && w.data != nullptr &&
                           w.iq == nullptr && T >= std::max<int64_t>(16, dense_native_rows_) &&
                           (int64_t) w.n_out * w.n_in <= P.gemm_elems;
                };
                prefill::ActDtype mix_dt = prefill::ActDtype::FP32;
                bool mix_fused_add = false;
                auto add_lora = [&](const LoopLoraPair& p, const float* x, int64_t ldx, float* y, int64_t ldy,
                                    int64_t n_in, int64_t n_out) {
                    if (p.a != nullptr)
                        k::loop_lora_add(x, ldx, p.a, p.b_eff, y, ldy, P.loop_rank, (int) T, (int) n_in, (int) n_out,
                                         p.rank, cs);
                };
                auto after_loop_block = [&]() -> bool {
                    if (!loop_ad_.active) return true;
                    const int p = loop_ad_.visit_pass[(size_t) l];
                    const int step = loop_ad_.visit_core_step[(size_t) l];
                    if (l == loop_ad_.core_start - 1) {
                        if (!strata::gpu::copy_async(P.loop_anchor, P.x, loop_row_bytes, cs)) {
                            err = "plain prompt: copying looped anchor";
                            return false;
                        }
                    } else if (p == 0 && step == core_len - 1) {
                        if (!strata::gpu::copy_async(P.loop_m0, P.x, loop_row_bytes, cs) ||
                            !strata::gpu::copy_async(P.loop_m_prev, P.x, loop_row_bytes, cs) ||
                            !strata::gpu::copy_async(P.loop_m_penult, P.x, loop_row_bytes, cs)) {
                            err = "plain prompt: copying looped m0";
                            return false;
                        }
                    } else if (p >= 1 && step == core_len - 1) {
                        if (!strata::gpu::copy_async(P.loop_m_prev, P.x, loop_row_bytes, cs)) {
                            err = "plain prompt: copying looped m_prev";
                            return false;
                        }
                        if (p == loop_ad_.num_passes - 1 && loop_ad_.cd_omega != 0.0f) {
                            const float* m_ref = loop_ad_.cd_ref_first ? P.loop_m0 : P.loop_m_penult;
                            k::loop_cd_hidden(P.x, m_ref, loop_ad_.cd_omega, loop_ad_.cd_rms_match,
                                              loop_ad_.cd_outlier_thresh, 1e-6f, (int) T, (int) N, cs);
                        }
                    }
                    return true;
                };
                auto hook = [&](ProductHook::Which which, const W& w, const uint16_t* x, float* y, int64_t ldy = 0) {
                    if (hooked) hook_->after(l - lb_, which, x, T, y, ldy > 0 ? ldy : w.n_out);
                };
                const int64_t pa = p0;   // the rows' first position
                const bool mhc = b.hc_attn_fn.data != nullptr;
                auto route = [&](const W& fn, const float* bias) {
                    k::f32_gemm_rows(P.g_hs, 2 * N, static_cast<const float*>(fn.data), P.g_mixes, 8, 2 * N, 8, T, cs);
                    k::glm5_hc_pre(P.g_hs, P.g_mixes, nullptr, bias, 1e-6f, 0, (int) s.mhc_iterations,
                                   P.g_y, P.g_post, P.g_comb, N, T, cs, 2, (float) s.mhc_pre_scale);
                };
                const bool iqr_attn = !nemotron_ &&
                                      (b.recurrent ? (b.qkv_all.iq != nullptr || b.qkv.iq != nullptr) : (b.q.iq != nullptr));
                const bool iqr_attn_f16 = rad_attn_f16(b);
                const bool attn_norm_ready = norm_ready == l;
                norm_ready = -1;
                if (mhc && !iqr_attn && !fp32_ref && T > 8) {
                    if (s.physical_layer(l) == s.mhc_start) k::glm5_hc_init(P.x, P.g_hs, N, T, cs, 2);
                    k::glm5_hc2_route_pre_norm(P.g_hs, static_cast<const float*>(b.hc_attn_fn.data), b.hc_attn_bias,
                                               1e-6f, (int) s.mhc_iterations, (float) s.mhc_pre_scale, b.attn_norm, eps,
                                               P.g_post, P.g_comb, P.hn, P.x16, nullptr, N, T, cs);
                    x16 = {P.x16, T, N, N, ActDtype::FP16};
                    yskn_in_x = nullptr;
                } else {
                    if (mhc) {
                        if (s.physical_layer(l) == s.mhc_start) k::glm5_hc_init(P.x, P.g_hs, N, T, cs, 2);
                        route(b.hc_attn_fn, b.hc_attn_bias);
                    }
                    if (iqr_attn) {
                        const bool need_hn = b.recurrent || lr != nullptr ||
                                             (sparse_qsa_ && (size_t) b.attn < qsa_weights_.size() &&
                                              qsa_weights_[(size_t) b.attn].q.data != nullptr);
                        if (iqr_attn_f16) {
                            if (!attn_norm_ready) {
                                rad_view(N);
                                k::rad_ops::rmsnorm_fwht_f16(mhc ? P.g_y : P.x, b.attn_norm, (int) T, (int) N, eps,
                                                            x16.as_f16(), need_hn ? P.hn : nullptr, cs);
                            }
                        } else if (fp32_ref) {
                            k::native_qsa_rms_norm_weighted(mhc ? P.g_y : P.x, b.attn_norm, P.hn, (int) N, (int) T, eps, cs);
                            k::iqr::had_quant_act_i8(P.hn, N, (int) T, (int) N, P.iqr_xq, P.iqr_xs, iqr_mode, cs);
                            if (b.recurrent && b.alpha.type != 0) f16(P.hn, T, N);
                        } else {
                            k::iqr::rmsnorm_had_quant_i8(mhc ? P.g_y : P.x, nullptr, b.attn_norm, (int) T, (int) N, eps,
                                                         0.0f, P.iqr_xq, P.iqr_xs, need_hn ? P.hn : nullptr, iqr_mode, cs);
                            if (b.recurrent && b.alpha.type != 0) f16(P.hn, T, N);
                        }
                    } else {
                        k::native_qsa_rms_norm_weighted(mhc ? P.g_y : P.x, b.attn_norm, P.hn, (int) N, (int) T, eps, cs);
                        f16(P.hn, T, N);
                    }
                }
                if (nemotron_) {
                    if (b.kind == BlockKind::Mamba2) {
                        proj_hn(b.ssm_in, P.m2_proj);
                        const auto mp = mamba2_params();
                        k::Mamba2Prefill m2_opts;
                        m2_opts.profile = profile;
                        // The input projection is complete before this scratch is reused, and Gram GEMM never
                        // dequantizes into it. An insufficient strip leaves the original FP32 scan in place.
                        if (T >= k::kMamba2MinGramRows && T <= k::kMamba2ScanThreshold && P.m2_ssd &&
                            gm.scratch_elems() >= 2 * k::kMamba2GramRows * mp.d_state &&
                            prefill::other_prefill_matrix(cs)) {
                            m2_opts.pack = gm.scratch();
                            m2_opts.context = &gm;
                            m2_opts.gram = [](void* ctx, const uint16_t* c, const uint16_t* b, float* cb,
                                              int64_t rows, int64_t state, int64_t ld) {
                                static_cast<prefill::Gemm*>(ctx)->f16_llm(c, b, cb, rows, rows, state, false, ld);
                            };
                        }
                        k::mamba2_step(mp, P.m2_proj, b.conv, b.conv_bias, b.dt, b.a, b.ssm_d, b.ssm_norm,
                                       gdn_conv_[(size_t) b.gdn], gdn_state_[(size_t) b.gdn], P.h, P.y, P.m2_ssd, P.y,
                                       P.y16, T, cs, &m2_opts);
                        if (!dense(b.ssm_out, P.y, s.ssm_d_inner, P.mix, T))
                            gm.native(P.y16, b.ssm_out.type, b.ssm_out.data, P.mix, T, b.ssm_out.n_out, b.ssm_out.n_in,
                                      0, eff_half_sums);
                        steer_block_out(b, T, P.mix, cs, 0);
                        k::add_inplace(P.x, P.mix, T * N, cs);
                        mark(0, t_mark);
                    } else if (b.kind == BlockKind::Attention) {
                        const int64_t a = b.attn;
                        proj_hn(b.q, P.qcur);
                        proj_hn(b.k, P.kcur);
                        proj_hn(b.v, P.vcur);
                        const bool streamed = kv_streamed((size_t) a);
                        k::QsaAttnPools pools = kv_pools((size_t) a);
                        const bool fused_i4r = opt_.kv_i4r != 0 && k::kv_i4r_hd_ok(HD) &&
                                               !strata::prefill::prefill_fp32_ref_enabled();
                        if (!fused_i4r && opt_.kv_i4r != 0) {
                            k::fwht_i4r(P.kcur, T * NKV, (int) HD, false, cs);
                            k::fwht_i4r(P.vcur, T * NKV, (int) HD, false, cs);
                            k::fwht_i4r(P.qcur, T * NH, (int) HD, false, cs);
                        }
                        if (streamed) {
                            const int fmt = opt_.kv_i4r == 4 ? k::kKvI4r : opt_.kv_i4r == 6 ? k::kKvI6r : opt_.kv_i4r == 5 ? k::kKvK5v4
                                          : opt_.kv_q4 == 1 ? k::kKvQ4 : opt_.kv_q4 == 2 ? k::kKvHybrid
                                          : opt_.kv_int8 ? k::kKvInt8 : k::kKvF16;
                            const int64_t old_pages = (pa + qs.page_size - 1) / qs.page_size;
                            const auto& kv_plane = kv_prefetch.stage(kv_host_[(size_t) a], fmt, old_pages,
                                                                     loop_ad_.active ? nullptr : next_kv_host(l), old_pages);
                            const auto stage = prefill::pools_of(kv_plane, page_table_);
                            const bool host_by_dma =
                                opt_.kv_tcq == 0 &&
                                strata::core::kv_host_dma_use(strata::core::kv_host_dma(), true, kv_plane.present());
                            if (fused_i4r) {
                                const KvPtrs kp = kv_ptrs((size_t) a, -1);
                                k::QkNormRopeFwhtKvI4r f3;
                                f3.q_in = P.qcur; f3.k_in = P.kcur; f3.v_in = P.vcur; f3.q_out = P.qcur;
                                f3.q_in_head_stride = HD; f3.n_rot = 0;
                                f3.step = P.steps; f3.step_stride = k::kStepCount; f3.n_tok = T;
                                f3.k_i4r = kp.k_i4r; f3.v_i4r = kp.v_i4r; f3.i4r_bits = opt_.kv_i4r;
                                f3.k_sink = kp.k_sink; f3.v_sink = kp.v_sink;
                                f3.page_table = table_of((size_t) a);
                                f3.host = host_by_dma ? nullptr : &kv_host_[(size_t) a];
                                f3.stage = &kv_plane;
                                k::qk_norm_rope_fwht_kv_i4r(f3, qs, cs);
                            } else {
                                kv_append_cells((size_t) a, -1, P.steps, (int) T, P.kcur, P.vcur, cs, &kv_plane,
                                                host_by_dma);
                            }
                            if (host_by_dma)
                                k::kv_unstage_to_host(stage, kv_host_[(size_t) a], fmt, pa / qs.page_size,
                                                      (pa + T + qs.page_size - 1) / qs.page_size, qs, cs);
                            if (kv_stream_slots_ > 0 &&
                                (pa + T - 1) / qs.page_size - pa / qs.page_size >= kv_stream_slots_) {
                                const int64_t b1 = (pa + T + qs.page_size - 1) / qs.page_size;
                                const int64_t b0 = std::max<int64_t>(0, b1 - kv_stream_slots_);
                                k::kv_ring_restore(kv_pools((size_t) a), kv_host_[(size_t) a], fmt, b0, b1,
                                                   kv_stream_slots_, qs, cs);
                            }
                            pools = stage;
                            { const KvPtrs kp_s = kv_ptrs((size_t) a, -1); pools.k_sink = kp_s.k_sink; pools.v_sink = kp_s.v_sink; }
                        } else if (fused_i4r) {
                            const KvPtrs kp = kv_ptrs((size_t) a, -1);
                            k::QkNormRopeFwhtKvI4r f3;
                            f3.q_in = P.qcur; f3.k_in = P.kcur; f3.v_in = P.vcur; f3.q_out = P.qcur;
                            f3.q_in_head_stride = HD; f3.n_rot = 0;
                            f3.step = P.steps; f3.step_stride = k::kStepCount; f3.n_tok = T;
                            f3.k_i4r = kp.k_i4r; f3.v_i4r = kp.v_i4r; f3.i4r_bits = opt_.kv_i4r;
                            f3.k_sink = kp.k_sink; f3.v_sink = kp.v_sink;
                            f3.page_table = table_of((size_t) a);
                            k::qk_norm_rope_fwht_kv_i4r(f3, qs, cs);
                        } else {
                            kv_append_cells((size_t) a, -1, P.steps, (int) T, P.kcur, P.vcur, cs);
                        }
                        const int64_t cap =
                            (for_graph && graph_attn_cap > 0) ? graph_attn_cap : std::min<int64_t>(opt_.max_cells, pa + T);
                        const int64_t per_q = (int64_t) k::qsa_decode_attn_scratch_floats(cap, qs);
                        const int64_t nq_max =
                            std::max<int64_t>(1, std::min<int64_t>((int64_t) opt_.max_t * attn_scratch_floats_ / per_q,
                                                                   4096));
                        const bool allow_batched = !for_graph || (pa == 0 && graph_exact_t);
                        const bool batched =
                            allow_batched && prompt_attn_on && k::prompt_attn(P.qcur, pools, pa, T, qs, P.attn, cs, window_of(b));
                        for (int64_t t = 0; !batched && t < T; t += nq_max) {
                            const int nq = (int) std::min<int64_t>(nq_max, T - t);
                            k::qsa_dense_attn_batch(P.qcur + t * NH * HD, pools, P.steps + t * k::kStepCount, cap, qs,
                                                    attn_scratch_, P.attn + t * NH * HD, nq, cs, window_of(b));
                        }
                        if (opt_.kv_i4r != 0) k::fwht_i4r(P.attn, T * NH, (int) HD, true, cs);
                        if (!dense(b.o, P.attn, NH * HD, P.mix, T)) {
                            f16(P.attn, T, NH * HD);
                            proj(b.o, P.mix, T, 0, eff_half_sums);
                        }
                        steer_block_out(b, T, P.mix, cs, 0);
                        k::add_inplace(P.x, P.mix, T * N, cs);
                        mark(4, t_mark);
                    } else {
                        k::f32_gemm_rows(P.hn, N, b.router, P.rlog, E, N, E, T, cs);
                        k::glm5_router_sigmoid(P.rlog, b.router_b, (int) T, (int) E, (int) K, s.expert_weights_norm,
                                               (float) s.expert_weights_scale, P.ids, P.w, cs,
                                               (int) moe_ced_native_k_eff(), 0.0f);
                        if (has_shared_) proj_hn(b.sh_up, P.sh_up);
                        const int64_t ml = s.moe_index(l);
                        PromptRouted rst;
                        if (!prompt_routed_tuned(ml, T, cpu_share,
                                                 routes.empty() ? nullptr : routes.data() + ml * P.T * K,
                                                 [&](int stage) { mark(stage, t_mark); }, rst, err))
                            return false;
                        cpu_n += rst.cpu_n;
                        cpu_rows += rst.cpu_rows;
                        miss_n += rst.miss_n;
                        if (has_shared_) {
                            k::relu2_f32(P.sh_up, P.sh_up, T * FS, cs);
                            if (!dense(b.sh_down, P.sh_up, FS, P.shared, T)) {
                                f16(P.sh_up, T, FS);
                                proj(b.sh_down, P.shared, T);
                            }
                        }
                        k::native_moe_combine_multi(P.parts, P.w, has_shared_ ? P.shared : nullptr, P.moe_out, N, K,
                                                    (int) T, cs, nullptr);
                        steer_block_out(b, T, P.moe_out, cs, 1);
                        k::add_inplace(P.x, P.moe_out, T * N, cs);
                        mark(3, t_mark);
                    }
                    steer(b, T, P.x, cs);
                    tap_rows(l, P.x, 1, T, p0, false, cs);
                    unbind_block(l);
                    continue;
                }
                if (b.recurrent) {
                    auto part = [&](int stage) {   // the profile's GDN parts, summed into stage 0 as well
                        if (!profile) return;
                        const auto t0 = t_mark;
                        mark(stage, t_mark);
                        if (stage != 0) stage_ms[0] += std::chrono::duration<double, std::milli>(t_mark - t0).count();
                    };
                    part(0);   // the norm and its FP16 copy
                    const bool gdn_fast = !fp32_ref && !hooked && lr == nullptr;
                    const bool bundled = gdn_fast && b.qkv_all.iq != nullptr;
                    const int64_t qkv_ld_elems = bundled ? gdn_c + s.ssm_d_inner : gdn_c;
                    const int64_t z_ld_elems = bundled ? qkv_ld_elems : s.ssm_d_inner;
                    float* conv_in = bundled ? P.sh_gate : P.qkv;
                    const float* z_in = bundled ? P.sh_gate + gdn_c : P.z;
                    if (b.qkv_all.iq != nullptr) {
                        if (iqr_attn_f16) {
                            proj_iqr_f16(b.qkv_all, x16, P.sh_gate, gdn_c + s.ssm_d_inner);
                        } else {
                            k::iqr::gemm(*b.qkv_all.iq, P.iqr_xq, P.iqr_xs, (int) T, P.sh_gate, gdn_c + s.ssm_d_inner, cs);
                        }
                        if (!bundled) k::rad_ops::split_rows_f32(P.sh_gate, P.qkv, P.z, (int) T, gdn_c, s.ssm_d_inner, cs);
                        if (lr) add_lora(lr->gdn_qkv, P.hn, N, P.qkv, gdn_c, N, gdn_c);
                    } else if (iqr_attn_f16) {
                        proj_iqr_f16(b.qkv, x16, P.qkv);
                        if (lr) add_lora(lr->gdn_qkv, P.hn, N, P.qkv, gdn_c, N, gdn_c);
                        proj_iqr_f16(b.z, x16, P.z);
                    } else if (gdn_fast && b.qkv.iq != nullptr && b.z.iq != nullptr) {
                        k::iqr::gemm_pair_ex(*b.qkv.iq, *b.z.iq, P.iqr_xq, P.iqr_xs, (int) T, P.qkv, gdn_c, 0, P.z,
                                             s.ssm_d_inner, 0, cs);
                    } else {
                        proj_hn(b.qkv, P.qkv);
                        if (lr) add_lora(lr->gdn_qkv, P.hn, N, P.qkv, gdn_c, N, gdn_c);
                        proj_hn(b.z, P.z);
                    }
                    hook(ProductHook::kQkv, b.qkv, P.x16, P.qkv);
                    hook(ProductHook::kZ, b.z, P.x16, P.z);
                    part(5);
                    if (iqr_attn_f16 && b.alpha.type != 0) f16(P.hn, T, N);
                    if (gdn_fast && project_ab(b.alpha, b.beta, T)) {
                        // Both FP16 products accumulated to a shared FP32 output by one GEMM.
                    } else if (b.beta_alpha_all.data != nullptr && b.alpha.data == b.beta_alpha_all.data && !hooked) {
                        if (b.beta_alpha_all.type == 0)
                            k::f32_gemm_rows(P.hn, N, static_cast<const float*>(b.beta_alpha_all.data), P.ab, 2 * HV,
                                             b.beta_alpha_all.n_in, b.beta_alpha_all.n_out, T, cs);
                        else {
                            prep_x16(b.beta_alpha_all, P.hn, T);
                            proj(b.beta_alpha_all, P.ab, T, 2 * HV);
                        }
                    } else {
                        for (const auto& [w, y] : {std::pair<const W*, float*>{&b.alpha, P.ab}, {&b.beta, P.ab + HV}}) {
                            if (w->type == 0)   // F32 (Qwen3.6), from the FP32 rows as the router
                                k::f32_gemm_rows(P.hn, N, static_cast<const float*>(w->data), y, 2 * HV, w->n_in,
                                                 w->n_out, T, cs);
                            else {
                                prep_x16(*w, P.hn, T);
                                proj(*w, y, T, 2 * HV);
                            }
                            hook(w == &b.alpha ? ProductHook::kAlpha : ProductHook::kBeta, *w, P.x16, y, 2 * HV);
                        }
                    }
                    if (lr) {
                        add_lora(lr->gdn_a, P.hn, N, P.ab, 2 * HV, N, HV);
                        add_lora(lr->gdn_b, P.hn, N, P.ab + HV, 2 * HV, N, HV);
                    }
                    part(6);
                    float* history = gdn_conv_[(size_t) b.gdn];
                    if (gdn_fast) {
                        const ActView qkv{conv_in, T, gdn_c, qkv_ld_elems, ActDtype::FP32};
                        const ActView ab{P.ab, T, 2 * HV, 2 * HV, ActDtype::FP32};
                        prefill::gdn_prepare(history, qkv, b.conv, P.h, ab, b.dt, b.a, P.gate, P.beta, eps, cs, HK, HV);
                    } else {
                        prefill::gdn_gates(P.ab, b.dt, b.a, P.gate, P.beta, T, cs, HK, HV);
                        prefill::gdn_conv(history, P.qkv, b.conv, P.h, T, eps, cs, HK, HV);
                    }
                    part(7);
                    prefill::gdn_recurrence(gdn_state_[(size_t) b.gdn], P.h, P.gate, P.beta, z_in, b.ssm_norm, eps, P.y,
                                            P.y16, T, cs, HK, HV, /*silu=*/true, z_ld_elems);
                    part(8);
                    // (y16, the normed and gated output, exists only in FP16: no float rows to round to int8; normed,
                    // its sums in FP16 as proj_hn's)
                    const uint16_t* ssm_in = P.y16;
                    if (b.ssm_out.hdmd_block > 0) {
                        if (b.ssm_out.hdmd_gdn_v_perm) {
                            k::gdn_v_tiled_to_grouped_f16(P.y16, P.x16, T, (int) (b.ssm_out.n_in / HV), (int) HK,
                                                          (int) (HV / HK), cs);
                            k::hadamard_rows_f16(P.x16, T, b.ssm_out.n_in, b.ssm_out.hdmd_block, b.ssm_out.hdmd_signs, cs);
                            ssm_in = P.x16;
                            yskn_in_x = nullptr;
                        } else if (lr != nullptr || hooked) {
                            k::f16_to_f32_bulk(P.y16, P.y, T * b.ssm_out.n_in, cs);
                            f16(P.y, T, b.ssm_out.n_in);
                            prep_x16(b.ssm_out, P.y, T);
                            ssm_in = P.x16;
                        } else {
                            k::hadamard_rows_f16(P.y16, T, b.ssm_out.n_in, b.ssm_out.hdmd_block, b.ssm_out.hdmd_signs, cs);
                        }
                    }
                    if (b.ssm_out.iq != nullptr) {
                        if (can_rad_f16(b.ssm_out)) {
                            rad_view(s.ssm_d_inner);
                            k::rad_ops::fwht_f16_from_f16(P.y16, s.ssm_d_inner, (int) T, (int) s.ssm_d_inner,
                                                          x16.as_f16(), cs);
                            if (rad_blk_16 && !mhc && b.attn_post == nullptr) {
                                mix_dt = proj_iqr_f16_16(b.ssm_out, x16.as_f16(), reinterpret_cast<uint16_t*>(P.mix), N,
                                                         eff_half_sums);
                            }
                            if (mix_dt == prefill::ActDtype::None || mix_dt == prefill::ActDtype::FP32) {
                                proj_iqr_f16(b.ssm_out, x16, P.mix, N);
                                mix_dt = prefill::ActDtype::FP32;
                            }
                        } else {
                            k::rad_ops::had_quant_act_i8_f16(P.y16, s.ssm_d_inner, (int) T, (int) s.ssm_d_inner, P.iqr_xq,
                                                             P.iqr_xs, iqr_mode, cs);
                            const bool can_fuse_mix = !fp32_ref && !mhc && b.attn_post == nullptr && lr == nullptr &&
                                                      !k::cvec().covers_block_out(cvec_l) && !rad_ffn_f16(b);
                            k::iqr::gemm(*b.ssm_out.iq, P.iqr_xq, P.iqr_xs, (int) T, can_fuse_mix ? P.x : P.mix, N, cs,
                                         can_fuse_mix);
                            mix_fused_add = can_fuse_mix;
                        }
                        if (lr && lr->gdn_out.a) {
                            k::loop_f16_to_f32(P.y16, P.y, T * s.ssm_d_inner, cs);
                            add_lora(lr->gdn_out, P.y, s.ssm_d_inner, P.mix, N, s.ssm_d_inner, N);
                        }
                    } else if (b.ssm_out.yk != nullptr) {
                        yskn_in_x = nullptr;
                        prompt_yskn(b.ssm_out, ssm_in, b.ssm_out.n_in, P.mix, T, 0);
                        if (lr && lr->gdn_out.a) {
                            k::loop_f16_to_f32(P.y16, P.y, T * s.ssm_d_inner, cs);
                            add_lora(lr->gdn_out, P.y, s.ssm_d_inner, P.mix, N, s.ssm_d_inner, N);
                        }
                        hook(ProductHook::kSsmOut, b.ssm_out, ssm_in, P.mix);
                    } else if (blk_16) {
                        mix_dt = gm.native_llm_16(ssm_in, b.ssm_out.type, b.ssm_out.data,
                                                  reinterpret_cast<uint16_t*>(P.mix), T, b.ssm_out.n_out,
                                                  b.ssm_out.n_in, dense_, 0, half_rows);
                        if (mix_dt == prefill::ActDtype::None) {
                            gm.native_llm(ssm_in, b.ssm_out.type, b.ssm_out.data, P.mix, T, b.ssm_out.n_out,
                                          b.ssm_out.n_in, dense_, 0, eff_half_sums);
                            mix_dt = prefill::ActDtype::FP32;
                        }
                    } else {
                        gm.native_llm(ssm_in, b.ssm_out.type, b.ssm_out.data, P.mix, T, b.ssm_out.n_out, b.ssm_out.n_in,
                                      dense_, 0, eff_half_sums);
                        if (lr && lr->gdn_out.a) {
                            k::loop_f16_to_f32(P.y16, P.y, T * s.ssm_d_inner, cs);
                            add_lora(lr->gdn_out, P.y, s.ssm_d_inner, P.mix, N, s.ssm_d_inner, N);
                        }
                        hook(ProductHook::kSsmOut, b.ssm_out, ssm_in, P.mix);
                    }
                    part(9);
                } else {
                    auto apart = [&](int stage) {
                        if (!profile) return;
                        const auto t0 = t_mark;
                        mark(stage, t_mark);
                        if (stage != 4) stage_ms[4] += std::chrono::duration<double, std::milli>(t_mark - t0).count();
                    };
                    apart(4);   // layer entry norm / mHC
                    const int64_t a = b.attn;
                    if (iqr_attn_f16) {
                        proj_iqr_f16(b.q, x16, P.qfull);
                        proj_iqr_f16(b.k, x16, P.kraw);
                        proj_iqr_f16(b.v, x16, P.vcur);
                    } else {
                        const W& qkv = plamo_ ? b.qkv_all : b.prompt_qkv;
                        if (can_combine(qkv) && qkv.n_out == qw + 2 * NKV * HD && qkv.n_out <= 2 * FS) {
                            proj_hn(qkv, P.sh_gate);
                            const int64_t kvw = NKV * HD, qkvw = qkv.n_out;
                            const float* src = P.sh_gate;
                            float* q = P.qfull;
                            float* kraw = P.kraw;
                            float* v = P.vcur;
                            Runtime::get().stream(cs).parallel_for(sycl::range<1>((size_t) (T * qkvw)), [=](sycl::id<1> i) {
                                const int64_t j = (int64_t) i[0], r = j / qkvw, col = j % qkvw;
                                if (col < qw) q[r * qw + col] = src[j];
                                else if (col < qw + kvw) kraw[r * kvw + col - qw] = src[j];
                                else v[r * kvw + col - qw - kvw] = src[j];
                            });
                        } else {
                            proj_hn(b.q, P.qfull);
                            if (!fp32_ref && !hooked && lr == nullptr && b.k.iq != nullptr && b.v.iq != nullptr) {
                                k::iqr::gemm_pair_ex(*b.k.iq, *b.v.iq, P.iqr_xq, P.iqr_xs, (int) T, P.kraw, NKV * HD, 0,
                                                     P.vcur, NKV * HD, 0, cs);
                            } else {
                                proj_hn(b.k, P.kraw);
                                proj_hn(b.v, P.vcur);
                            }
                        }
                    }
                    if (lr) {
                        add_lora(lr->attn_q, P.hn, N, P.qfull, qw, N, qw);
                        add_lora(lr->attn_k, P.hn, N, P.kraw, NKV * HD, N, NKV * HD);
                        add_lora(lr->attn_v, P.hn, N, P.vcur, NKV * HD, N, NKV * HD);
                    }
                    hook(ProductHook::kQ, b.q, P.x16, P.qfull);
                    hook(ProductHook::kK, b.k, P.x16, P.kraw);
                    hook(ProductHook::kV, b.v, P.x16, P.vcur);
                    const bool streamed = kv_streamed((size_t) a);
                    k::QsaAttnPools pools = kv_pools((size_t) a);
                    const bool fused_i4r = opt_.kv_i4r != 0 && k::kv_i4r_hd_ok(HD) &&
                                           (s.rope_dims == 0 || s.rope_dims == 64 || s.rope_dims == HD) &&
                                           !strata::prefill::prefill_fp32_ref_enabled();
                    if (!fused_i4r) {
                        // Use the 3-GPU fused rms_norm_rope_heads kernel for contiguous 1D positions; fall back to
                        // the 65535-row sliced native kernel for short-prefill graph capture, M-RoPE, or no gamma.
                        auto norm_rope = [&](const float* in, int64_t in_row, const float* gamma, float* out,
                                             int64_t heads, const int32_t* pos) {
                            const bool can_fused = !fp32_ref && !for_graph &&
                                                   (mrope_ == nullptr || mrope_non_identity_end_ == 0) &&
                                                   gamma != nullptr && (HD == 128 || HD == 256) &&
                                                   (s.rope_dims == 64 || s.rope_dims == 128 || s.rope_dims == 256) &&
                                                   s.rope_dims <= HD && in_row >= HD;
                            if (can_fused) {
                                k::rms_norm_rope_heads(in, heads * in_row, in_row, gamma, out, heads * HD, T, heads,
                                                       (int) HD, (int) s.rope_dims, eps, p0, rope_of(b), cs);
                                return;
                            }
                            const int64_t per = 65535 / heads;
                            for (int64_t t0 = 0; t0 < T; t0 += per) {
                                const int n_rows = (int) (std::min(per, T - t0) * heads);
                                if (gamma != nullptr) {
                                    k::native_qsa_rms_norm_rope(in + t0 * heads * in_row, (int) in_row, gamma,
                                                                out + t0 * heads * HD, n_rows, (int) HD,
                                                                (int) s.rope_dims, eps, rope_of(b), pos + t0 * heads,
                                                                cs);
                                } else {
                                    k::native_rope_apply(in + t0 * heads * in_row, out + t0 * heads * HD, n_rows,
                                                         (int) HD, (int) s.rope_dims, rope_of(b), pos + t0 * heads, cs);
                                }
                            }
                        };
                        norm_rope(P.qfull, qw / NH, b.q_norm, P.qcur, NH, P.pos_q);
                        norm_rope(P.kraw, HD, b.k_norm, P.kcur, NKV, P.pos_k);
                        // --kv q4_0: K, V and the queries rotated (kv_q4.hpp); k8v4: V alone; tcq4/5 or i4r/i6r: all
                        // three with signs (kv_tcq.hpp, kv_i4r.hpp); the output back below
                        if (opt_.kv_i4r != 0) {
                            k::fwht_i4r(P.kcur, T * NKV, (int) HD, false, cs);
                            k::fwht_i4r(P.vcur, T * NKV, (int) HD, false, cs);
                            k::fwht_i4r(P.qcur, T * NH, (int) HD, false, cs);
                        } else if (opt_.kv_tcq != 0) {
                            k::fwht256_signed(P.kcur, T * NKV, false, cs);
                            k::fwht256_signed(P.vcur, T * NKV, false, cs);
                            k::fwht256_signed(P.qcur, T * NH, false, cs);
                        } else if (opt_.kv_q4 == 1) {
                            k::fwht256_inplace_cuda(P.kcur, T * NKV, cs);
                            k::fwht256_inplace_cuda(P.vcur, T * NKV, cs);
                            k::fwht256_inplace_cuda(P.qcur, T * NH, cs);
                        } else if (opt_.kv_q4 == 2) {
                            k::fwht256_inplace_cuda(P.vcur, T * NKV, cs);
                        }
                    }
                    if (streamed) {
                        // --kv-resident: stage this layer's cells [0, pa) from the host copy into the staging pool
                        // (the identity layout), then the chunk's cells go to the host copy, the staging pool and the
                        // VRAM ring; the prompt attention reads the staging pool (Qwen3.8-Flash-Next's prompt path)
                        const int fmt = opt_.kv_i4r == 4 ? k::kKvI4r : opt_.kv_i4r == 6 ? k::kKvI6r : opt_.kv_i4r == 5 ? k::kKvK5v4
                                      : opt_.kv_q4 == 1 ? k::kKvQ4 : opt_.kv_q4 == 2 ? k::kKvHybrid
                                      : opt_.kv_int8 ? k::kKvInt8 : k::kKvF16;
                        const int64_t old_pages = (pa + qs.page_size - 1) / qs.page_size;
                        const auto& kv_plane = kv_prefetch.stage(kv_host_[(size_t) a], fmt, old_pages,
                                                                 loop_ad_.active ? nullptr : next_kv_host(l), old_pages);
                        const auto stage = prefill::pools_of(kv_plane, page_table_);
                        // the chunk's cells reach the host copy by DMA from the staging pool, not by the append
                        // kernel's stores over the link (core/kv_host_dma.hpp, XESTRATA_KV_HOST_DMA)
                        const bool host_by_dma = opt_.kv_tcq == 0 &&
                                                 strata::core::kv_host_dma_use(strata::core::kv_host_dma(), true, kv_plane.present());
                        if (fused_i4r) {
                            const KvPtrs kp = kv_ptrs((size_t) a, -1);
                            k::QkNormRopeFwhtKvI4r f3;
                            f3.q_in = P.qfull; f3.k_in = P.kraw; f3.v_in = P.vcur; f3.q_out = P.qcur;
                            f3.q_in_head_stride = qw / NH;
                            f3.q_norm = b.q_norm; f3.k_norm = b.k_norm; f3.eps = eps;
                            f3.n_rot = (int) s.rope_dims; f3.rope = rope_of(b);
                            f3.step = P.steps; f3.step_stride = k::kStepCount; f3.n_tok = T;
                            f3.k_i4r = kp.k_i4r; f3.v_i4r = kp.v_i4r; f3.i4r_bits = opt_.kv_i4r;
                            f3.k_sink = kp.k_sink; f3.v_sink = kp.v_sink;
                            f3.page_table = table_of((size_t) a);
                            f3.host = host_by_dma ? nullptr : &kv_host_[(size_t) a];
                            f3.stage = &kv_plane;
                            k::qk_norm_rope_fwht_kv_i4r(f3, qs, cs);
                        } else {
                            kv_append_cells((size_t) a, -1, P.steps, (int) T, P.kcur, P.vcur, cs, &kv_plane,
                                            host_by_dma);
                        }
                        if (host_by_dma)
                            k::kv_unstage_to_host(stage, kv_host_[(size_t) a], fmt, pa / qs.page_size,
                                                  (pa + T + qs.page_size - 1) / qs.page_size, qs, cs);
                        // When a prompt chunk spans more pages than the VRAM ring holds (e.g. small --kv-vram N),
                        // parallel workgroups in kv_append_cells collide on the same ring slot; refill the trailing
                        // ring slots deterministically from the race-free host copy.
                        if (kv_stream_slots_ > 0 && (pa + T - 1) / qs.page_size - pa / qs.page_size >= kv_stream_slots_) {
                            const int64_t b1 = (pa + T + qs.page_size - 1) / qs.page_size;
                            const int64_t b0 = std::max<int64_t>(0, b1 - kv_stream_slots_);
                            k::kv_ring_restore(kv_pools((size_t) a), kv_host_[(size_t) a], fmt, b0, b1,
                                               kv_stream_slots_, qs, cs);
                        }
                        pools = stage;
                        { const KvPtrs kp_s = kv_ptrs((size_t) a, -1); pools.k_sink = kp_s.k_sink; pools.v_sink = kp_s.v_sink; }
                    } else if (fused_i4r) {
                        const KvPtrs kp = kv_ptrs((size_t) a, -1);
                        k::QkNormRopeFwhtKvI4r f3;
                        f3.q_in = P.qfull; f3.k_in = P.kraw; f3.v_in = P.vcur; f3.q_out = P.qcur;
                        f3.q_in_head_stride = qw / NH;
                        f3.q_norm = b.q_norm; f3.k_norm = b.k_norm; f3.eps = eps;
                        f3.n_rot = (int) s.rope_dims; f3.rope = rope_of(b);
                        f3.step = P.steps; f3.step_stride = k::kStepCount; f3.n_tok = T;
                        f3.k_i4r = kp.k_i4r; f3.v_i4r = kp.v_i4r; f3.i4r_bits = opt_.kv_i4r;
                        f3.k_sink = kp.k_sink; f3.v_sink = kp.v_sink;
                        f3.page_table = table_of((size_t) a);
                        k::qk_norm_rope_fwht_kv_i4r(f3, qs, cs);
                    } else {
                        kv_append_cells((size_t) a, -1, P.steps, (int) T, P.kcur, P.vcur, cs);
                    }
                    apart(10);   // Q/K/V proj + RoPE + KV append
                    // the prompt attention (prompt_attn: K and V read once a block of queries), else the decode's
                    // kernel: every query reads the cells up to its own; the grid as wide as the chunk's last context (not
                    // the cache's capacity: no graph holds it), as many queries a launch as the scratch takes
                    // a chunk whose last row is within the indexer's budget (or dense runtime override) selects every
                    // cell: keep indexer keys current, attend densely
                    const bool qsa = sparse_qsa_ && (size_t) a < qsa_weights_.size() && qsa_weights_[(size_t) a].q.data;
                    const bool use_tw =
                        qsa && twindex_ && (size_t) a < qsa_ord_of_.size() && twindex_->has_layer(qsa_ord_of_[(size_t) a]);
                    const k::TwindexRopeArgs tw_rp =
                        use_tw ? k::twindex_make_rope_args(rope_of(b), 64, qsa_bf16_table_, 0) : k::TwindexRopeArgs{};
                    auto qsa_proj = [&](const W& w, float* dst, int64_t n_out) {
                        if (!fp32_ref && T >= 16 && w.type == 0 && P.gemm_elems >= N && P.gemm_scratch != nullptr) {
                            if (x16.data != P.x16 || x16.dtype != ActDtype::FP16 || x16.rot != RotState::None ||
                                x16.rows != T || x16.cols != N)
                                f16(P.hn, T, N);
                            gm.native(P.x16, 0, w.data, dst, T, n_out, N, n_out, /*half_sums=*/false);
                        } else {
                            k::f32_gemm_rows(P.hn, N, static_cast<const float*>(w.data), dst, n_out, N, n_out, T, cs);
                        }
                    };
                    if (qsa && (!qsa_runtime_on_ || pa + T <= qs.idx_top_k)) {
                        const QsaWeights& w = qsa_weights_[(size_t) a];
                        qsa_proj(w.k, P.qsa_raw, 128);
                        k::native_qsa_indexer_append_batch(P.qsa_raw, T, pa, 0, w.k_norm, eps, qsa_index_[(size_t) a], qs,
                                                           opt_.max_cells, rope_of(b), cs, w.block_norm,
                                                           qsa_bf16_table_);
                        if (use_tw) twindex_->compress_prompt_chunk(qsa_ord_of_[(size_t) a], pa, T, cs, &tw_rp);
                    }
                    if (qsa && qsa_runtime_on_ && pa + T > qs.idx_top_k) {
                        const QsaWeights& w = qsa_weights_[(size_t) a];
                        const auto& ib = qsa_index_[(size_t) a];
                        qsa_proj(w.q, P.qsa_query, 512);
                        qsa_proj(w.k, P.qsa_raw, 128);
                        for (int64_t t = 0; t < T; t += 65535 / 4)
                            k::native_qsa_rms_norm_rope(P.qsa_query + t * 512, 128, w.q_norm,
                                                        P.qsa_query + t * 512, (int) (std::min<int64_t>(65535 / 4, T - t) * 4),
                                                        128, 64, eps, rope_of(b), P.pos_k + t * 4, cs, qsa_bf16_table_);
                        k::native_qsa_indexer_append_batch(P.qsa_raw, T, pa, 0, w.k_norm, eps, ib, qs,
                                                           opt_.max_cells, rope_of(b), cs, w.block_norm,
                                                           qsa_bf16_table_);
                        if (use_tw) twindex_->compress_prompt_chunk(qsa_ord_of_[(size_t) a], pa, T, cs, &tw_rp);
                        apart(11);   // QSA indexer Q/K proj + append
                        const int64_t blocks = opt_.max_cells / 4 + 1;
                        const int64_t active_blk = std::min<int64_t>((pa + T) / 4 + 1, blocks);
                        const bool staged_tw = use_tw && tw_stage.p != nullptr && active_blk <= tw_stage.blocks &&
                                               strata::gpu::copy_async(tw_stage.p, ib.pooled,
                                                                       (size_t) active_blk * 128 * sizeof(float), cs);
                        const float* score_pooled = staged_tw ? tw_stage.p : ib.pooled;
                        const int64_t scratch = (int64_t) k::qsa_decode_attn_scratch_floats(2052, qs);
                        const int64_t per_dec = std::max<int64_t>(1, opt_.max_t * attn_scratch_floats_ / scratch);
                        const int64_t per = std::max<int64_t>(1, P.qsa_rows);
                        const size_t scratch_b = (size_t) opt_.max_t * (size_t) attn_scratch_floats_ * 4;
                        for (int64_t t = 0; t < T; t += per) {
                            const int64_t nq = std::min<int64_t>(per, T - t);
                            int32_t* steps = P.steps + t * k::kStepCount;
                            if (use_tw && !staged_tw) {
                                twindex_->select(qsa_ord_of_[(size_t) a], ib.dead, P.qsa_query + t * 512, steps, nq,
                                                 2052, true, qs, P.qsa_ids, cs, active_blk, &tw_rp);
                            } else {
                                k::qsa_select_prefill_with_current(score_pooled, ib.dead, P.qsa_query + t * 512, steps,
                                                                   nq, blocks, active_blk, 2052, qs, P.qsa_scores,
                                                                   P.qsa_ids, cs);
                            }
                            apart(12);   // QSA block scores + top-k
                            if (twindex_capture_enabled()) {
                                int64_t qsa_ord = 0;
                                for (int64_t ja = 0; ja < a; ++ja)
                                    if (qsa_weights_[(size_t) ja].q.data) ++qsa_ord;
                                twindex_capture_queries(qsa_ord, pa + t, nq, P.qsa_query + t * 512,
                                                        P.qcur + t * NH * HD, P.qsa_ids, steps, 2052, pools, qs, cs);
                            }
                            if (!k::flash_attn_select(P.qcur + t * NH * HD, pools, P.qsa_ids, steps, 2052, qs,
                                                      P.attn + t * NH * HD, nq, cs, attn_scratch_, scratch_b)) {
                                for (int64_t s0 = 0; s0 < nq; s0 += per_dec) {
                                    const int64_t sub = std::min<int64_t>(per_dec, nq - s0);
                                    if (!k::flash_attn_select(P.qcur + (t + s0) * NH * HD, pools,
                                                              P.qsa_ids + s0 * 2052, steps + s0 * k::kStepCount, 2052,
                                                              qs, P.attn + (t + s0) * NH * HD, sub, cs, attn_scratch_,
                                                              scratch_b))
                                        k::qsa_decode_attn_batch(P.qcur + (t + s0) * NH * HD, pools,
                                                                 P.qsa_ids + s0 * 2052, steps + s0 * k::kStepCount,
                                                                 2052, qs, attn_scratch_, P.attn + (t + s0) * NH * HD,
                                                                 sub, cs);
                                }
                            }
                            apart(13);   // flash_attn_select per sub-batch
                        }
                    } else {
                        const int64_t cap =
                            (for_graph && graph_attn_cap > 0) ? graph_attn_cap : std::min<int64_t>(opt_.max_cells, pa + T);
                        const int64_t per_q = (int64_t) k::qsa_decode_attn_scratch_floats(cap, qs);
                        const int64_t nq_max = std::max<int64_t>(1, std::min<int64_t>((int64_t) opt_.max_t * attn_scratch_floats_ / per_q, 4096));
                        const bool allow_batched = !for_graph || (pa == 0 && graph_exact_t);
                        const bool batched =
                            allow_batched && prompt_attn_on && k::prompt_attn(P.qcur, pools, pa, T, qs, P.attn, cs, window_of(b));
                        for (int64_t t = 0; !batched && t < T; t += nq_max) {
                            const int nq = (int) std::min<int64_t>(nq_max, T - t);
                            k::qsa_dense_attn_batch(P.qcur + t * NH * HD, pools, P.steps + t * k::kStepCount, cap, qs,
                                                    attn_scratch_, P.attn + t * NH * HD, nq, cs, window_of(b));
                        }
                    }
                    if (opt_.kv_i4r != 0) k::fwht_i4r(P.attn, T * NH, (int) HD, true, cs);
                    else if (opt_.kv_tcq != 0) k::fwht256_signed(P.attn, T * NH, true, cs);
                    else if (opt_.kv_q4 != 0) k::fwht256_inplace_cuda(P.attn, T * NH, cs);
                    const float* ao = P.attn;
                    if (has_gate_) {
                        k::native_qsa_gate_apply(P.attn, P.qfull, P.attn32, (int) (T * NH), (int) HD, cs);
                        ao = P.attn32;
                    }
                    apart(13);   // flash_attn_select / dense attn + FWHT + gate
                    if (b.o.iq != nullptr) {
                        if (can_rad_f16(b.o)) {
                            rad_view(NH * HD);
                            k::rad_ops::fwht_f16_from_f32(ao, NH * HD, (int) T, (int) (NH * HD), x16.as_f16(), cs);
                            if (rad_blk_16 && !mhc && b.attn_post == nullptr) {
                                mix_dt = proj_iqr_f16_16(b.o, x16.as_f16(), reinterpret_cast<uint16_t*>(P.mix), N,
                                                         eff_half_sums);
                            }
                            if (mix_dt == prefill::ActDtype::None || mix_dt == prefill::ActDtype::FP32) {
                                proj_iqr_f16(b.o, x16, P.mix, N);
                                mix_dt = prefill::ActDtype::FP32;
                            }
                        } else {
                            k::iqr::had_quant_act_i8(ao, NH * HD, (int) T, (int) (NH * HD), P.iqr_xq, P.iqr_xs, iqr_mode, cs);
                            const bool can_fuse_mix = !fp32_ref && !mhc && b.attn_post == nullptr && lr == nullptr &&
                                                      !k::cvec().covers_block_out(cvec_l) && !rad_ffn_f16(b);
                            k::iqr::gemm(*b.o.iq, P.iqr_xq, P.iqr_xs, (int) T, can_fuse_mix ? P.x : P.mix, N, cs,
                                         can_fuse_mix);
                            mix_fused_add = can_fuse_mix;
                        }
                        if (lr) add_lora(lr->attn_o, ao, NH * HD, P.mix, N, NH * HD, N);
                    } else if (blk_16) {
                        f16(ao, T, NH * HD);
                        prep_x16(b.o, ao, T);
                        mix_dt = gm.native_llm_16(P.x16, b.o.type, b.o.data, reinterpret_cast<uint16_t*>(P.mix), T,
                                                  b.o.n_out, b.o.n_in, dense_, 0, half_rows);
                        if (mix_dt == prefill::ActDtype::None) {
                            proj(b.o, P.mix, T, 0, eff_half_sums);
                            mix_dt = prefill::ActDtype::FP32;
                        }
                    } else {
                        if (!dense(b.o, ao, NH * HD, P.mix, T)) {
                            f16(ao, T, NH * HD);
                            prep_x16(b.o, ao, T);
                            proj(b.o, P.mix, T, 0, eff_half_sums);   // averages of V's rows: in FP16's range as well
                            hook(ProductHook::kO, b.o, P.x16, P.mix);
                        }
                        if (lr) add_lora(lr->attn_o, ao, NH * HD, P.mix, N, NH * HD, N);
                    }
                    apart(14);   // O projection
                }
                const bool mix_is_16 = mix_dt == prefill::ActDtype::FP16 || mix_dt == prefill::ActDtype::BF16;
                auto residual_hook = [&](const Block& block, int64_t layer) {
                    const int64_t phys = phys_layer_of(layer);
                    return hooked || block_hook_ != nullptr || loop_ad_.active || taps_on_ ||
                           block.hc_attn_fn.data != nullptr || block.attn_post != nullptr || block.ffn_post != nullptr ||
                           k::cvec().covers(phys) || k::cvec().covers_block_out(phys);
                };
                const bool can_fuse = !fp32_ref && lr == nullptr && !blk_16 && !mix_is_16 && !residual_hook(b, l) &&
                                      N <= k::rad_ops::kAddRmsnormMaxCols && N % k::iqr::kBlockK == 0;
                const bool ffn_norm_ready = can_fuse && rad_ffn_f16(b);
                auto add_ffn_out = [&] {
                    if (can_fuse && !opt_.stream_blocks && l + 1 < le_) {
                        const Block& next = blocks_[(size_t) l + 1];
                        if (!residual_hook(next, l + 1) && rad_attn_f16(next)) {
                            const bool need_hn = next.recurrent || sparse_qsa_;
                            add_norm_fwht(P.moe_out, next.attn_norm, need_hn ? P.hn : nullptr);
                            norm_ready = l + 1;
                            return;
                        }
                    }
                    k::add_inplace(P.x, P.moe_out, T * N, cs);
                };
                bool mhc_ffn_normed = false;
                if (!mix_is_16 && !mix_fused_add) steer_block_out(b, T, P.mix, cs, 0);
                if (mix_fused_add) {
                    // Residual add already fused into `iqr::gemm(..., P.x, N, cs, true)`.
                } else if (mhc) {
                    const bool iqr_ffn_here =
                        (b.gu_all.iq != nullptr || (b.sh_gate.iq != nullptr && b.sh_up.iq != nullptr)) &&
                        b.sh_down.iq != nullptr;
                    if (!fp32_ref && T > 8 && (dense_ || b.dense_ffn) && !iqr_ffn_here) {
                        const bool need_ffn_hn = lr != nullptr || (!hooked && T < dense_native_rows_) ||
                                                 b.sh_gate.hdmd_block > 0 || b.sh_up.hdmd_block > 0 ||
                                                 b.prompt_gu.hdmd_block > 0;
                        k::glm5_hc2_post_route_pre_norm(P.mix, P.g_hs, P.g_post, P.g_comb,
                                                        static_cast<const float*>(b.hc_ffn_fn.data), b.hc_ffn_bias,
                                                        1e-6f, (int) s.mhc_iterations, (float) s.mhc_pre_scale,
                                                        b.post_norm, eps, need_ffn_hn ? P.hn : nullptr, P.x16, nullptr,
                                                        N, T, cs);
                        x16 = {P.x16, T, N, N, ActDtype::FP16};
                        yskn_in_x = nullptr;
                        mhc_ffn_normed = true;
                    } else {
                        k::glm5_hc_post(P.mix, P.g_hs, P.g_post, P.g_comb, P.g_hs, N, T, cs, 2);
                        route(b.hc_ffn_fn, b.hc_ffn_bias);
                    }
                } else if (mix_is_16) {
                    prefill::add_16(prefill::ActSlot{P.x, 0}.bind(prefill::ActDtype::FP32, T, N),
                                    prefill::ActSlot{P.mix, 0}.bind(mix_dt, T, N), cs);
                } else if (b.attn_post != nullptr) {   // plamo3: the mixer's output normed before the add
                    k::native_qsa_rms_norm_weighted(P.mix, b.attn_post, P.hn, (int) N, (int) T, eps, cs);
                    k::add_inplace(P.x, P.hn, T * N, cs);
                } else if (ffn_norm_ready) {
                    add_norm_fwht(P.mix, b.post_norm, nullptr);
                } else {
                    k::add_inplace(P.x, P.mix, T * N, cs);
                }
                mark(b.recurrent ? 0 : 4, t_mark);

                if (dense_ || b.dense_ffn) {   // qwen35's FFN or a leading dense block: gate and up from the normed rows, the SwiGLU, down; int8 where it can
                    const int64_t df = b.sh_gate.n_out;
                    const bool iqr_ffn = (b.gu_all.iq != nullptr || (b.sh_gate.iq != nullptr && b.sh_up.iq != nullptr)) &&
                                         b.sh_down.iq != nullptr;
                    if (iqr_ffn) {
                        const bool has_down_lora = lr != nullptr && lr->mlp_down.a != nullptr;
                        const bool iqr_ffn_f16 = rad_ffn_f16(b);
                        const bool fused_add = !fp32_ref && !iqr_ffn_f16 && !mhc && b.ffn_post == nullptr && !has_down_lora &&
                                               !k::cvec().covers_block_out(cvec_l);
                        prefill::ActDtype ffn_out_dt = prefill::ActDtype::FP32;
                        if (iqr_ffn_f16) {
                            if (!ffn_norm_ready) {
                                rad_view(N);
                                k::rad_ops::rmsnorm_fwht_f16(mhc ? P.g_y : P.x, b.post_norm, (int) T, (int) N, eps,
                                                             x16.as_f16(), lr ? P.hn : nullptr, cs);
                            }
                            const bool rad_ffn_16 = rad_blk_16 && !mhc && b.ffn_post == nullptr && !has_down_lora;
                            if (b.gu_all.iq != nullptr) {
                                prefill::ActDtype gu_dt = prefill::ActDtype::None;
                                if (rad_ffn_16) {
                                    gu_dt = proj_iqr_f16_16(b.gu_all, x16.as_f16(), reinterpret_cast<uint16_t*>(P.sh_gate),
                                                            2 * df, eff_half_sums);
                                }
                                if (gu_dt == prefill::ActDtype::FP16 || gu_dt == prefill::ActDtype::BF16) {
                                    rad_view(df);
                                    k::rad_ops::gated_fwht_f16_from_16(reinterpret_cast<const uint16_t*>(P.sh_gate),
                                                                       nullptr, gu_dt == prefill::ActDtype::BF16,
                                                                       (int) T, (int) df, x16.as_f16(), nullptr, cs);
                                } else {
                                    proj_iqr_f16(b.gu_all, x16, P.sh_gate, 2 * df);
                                    if (lr && lr->mlp_up.a) add_lora(lr->mlp_up, P.hn, N, P.sh_gate + df, 2 * df, N, df);
                                    rad_view(df);
                                    k::rad_ops::gated_fwht_f16(P.sh_gate, nullptr, (int) T, (int) df, x16.as_f16(),
                                                               has_down_lora ? P.gu : nullptr, cs);
                                }
                            } else {
                                prefill::ActDtype g_dt = prefill::ActDtype::None, u_dt = prefill::ActDtype::None;
                                if (rad_ffn_16) {
                                    g_dt = proj_iqr_f16_16(b.sh_gate, x16.as_f16(), reinterpret_cast<uint16_t*>(P.sh_gate),
                                                           df, eff_half_sums);
                                    u_dt = proj_iqr_f16_16(b.sh_up, x16.as_f16(), reinterpret_cast<uint16_t*>(P.sh_up), df,
                                                           eff_half_sums);
                                }
                                if ((g_dt == prefill::ActDtype::FP16 || g_dt == prefill::ActDtype::BF16) &&
                                    g_dt == u_dt) {
                                    rad_view(df);
                                    k::rad_ops::gated_fwht_f16_from_16(reinterpret_cast<const uint16_t*>(P.sh_gate),
                                                                       reinterpret_cast<const uint16_t*>(P.sh_up),
                                                                       g_dt == prefill::ActDtype::BF16, (int) T,
                                                                       (int) df, x16.as_f16(), nullptr, cs);
                                } else {
                                    proj_iqr_f16(b.sh_gate, x16, P.sh_gate, df);
                                    proj_iqr_f16(b.sh_up, x16, P.sh_up, df);
                                    if (lr && lr->mlp_up.a) add_lora(lr->mlp_up, P.hn, N, P.sh_up, df, N, df);
                                    rad_view(df);
                                    k::rad_ops::gated_fwht_f16(P.sh_gate, P.sh_up, (int) T, (int) df, x16.as_f16(),
                                                               has_down_lora ? P.gu : nullptr, cs);
                                }
                            }
                            if (rad_ffn_16) {
                                ffn_out_dt = proj_iqr_f16_16(b.sh_down, x16.as_f16(), reinterpret_cast<uint16_t*>(P.moe_out),
                                                             N, eff_half_sums);
                            }
                            if (ffn_out_dt == prefill::ActDtype::None || ffn_out_dt == prefill::ActDtype::FP32) {
                                proj_iqr_f16(b.sh_down, x16, P.moe_out, N, false);
                                ffn_out_dt = prefill::ActDtype::FP32;
                            }
                        } else {
                            if (fp32_ref) {
                                k::native_qsa_rms_norm_weighted(mhc ? P.g_y : P.x, b.post_norm, P.hn, (int) N, (int) T,
                                                                eps, cs);
                                k::iqr::had_quant_act_i8(P.hn, N, (int) T, (int) N, P.iqr_xq, P.iqr_xs, iqr_mode, cs);
                            } else {
                                k::iqr::rmsnorm_had_quant_i8(mhc ? P.g_y : P.x, nullptr, b.post_norm, (int) T, (int) N,
                                                             eps, 0.0f, P.iqr_xq, P.iqr_xs, lr ? P.hn : nullptr,
                                                             iqr_mode, cs);
                            }
                            // Keep FFN gate/up outputs in FP32 before SiLU + FWHT + INT8 quantization to avoid BF16
                            // double-rounding (matching prefill.cpp's shared-expert precision contract).
                            if (b.gu_all.iq != nullptr) {
                                k::iqr::gemm(*b.gu_all.iq, P.iqr_xq, P.iqr_xs, (int) T, P.sh_gate, 2 * df, cs);
                                if (lr && lr->mlp_up.a) add_lora(lr->mlp_up, P.hn, N, P.sh_gate + df, 2 * df, N, df);
                                k::iqr::gated_had_quant_i8(P.sh_gate, nullptr, (int) T, (int) df, k::iqr::ActMode::SiLU,
                                                           P.iqr_xq, P.iqr_xs, has_down_lora ? P.gu : nullptr, iqr_mode,
                                                           cs, b.sh_down.iq->form.rotated);
                            } else {
                                if (!fp32_ref && !(lr != nullptr && lr->mlp_up.a != nullptr)) {
                                    k::iqr::gemm_pair_ex(*b.sh_gate.iq, *b.sh_up.iq, P.iqr_xq, P.iqr_xs, (int) T,
                                                         P.sh_gate, df, 0, P.sh_up, df, 0, cs);
                                } else {
                                    k::iqr::gemm(*b.sh_gate.iq, P.iqr_xq, P.iqr_xs, (int) T, P.sh_gate, df, cs);
                                    k::iqr::gemm(*b.sh_up.iq, P.iqr_xq, P.iqr_xs, (int) T, P.sh_up, df, cs);
                                    if (lr && lr->mlp_up.a) add_lora(lr->mlp_up, P.hn, N, P.sh_up, df, N, df);
                                }
                                k::iqr::gated_had_quant_i8(P.sh_gate, P.sh_up, (int) T, (int) df, k::iqr::ActMode::SiLU,
                                                           P.iqr_xq, P.iqr_xs, has_down_lora ? P.gu : nullptr, iqr_mode,
                                                           cs, b.sh_down.iq->form.rotated);
                            }
                            k::iqr::gemm(*b.sh_down.iq, P.iqr_xq, P.iqr_xs, (int) T, fused_add ? P.x : P.moe_out, N, cs,
                                         fused_add);
                        }
                        if (!fused_add) {
                            const bool ffn_is_16 =
                                ffn_out_dt == prefill::ActDtype::FP16 || ffn_out_dt == prefill::ActDtype::BF16;
                            if (ffn_is_16) {
                                prefill::add_16(prefill::ActSlot{P.x, 0}.bind(prefill::ActDtype::FP32, T, N),
                                                prefill::ActSlot{P.moe_out, 0}.bind(ffn_out_dt, T, N), cs);
                            } else {
                                if (has_down_lora) add_lora(lr->mlp_down, P.gu, df, P.moe_out, N, df, N);
                                steer_block_out(b, T, P.moe_out, cs, 1);
                                if (mhc) {
                                    k::glm5_hc_post(P.moe_out, P.g_hs, P.g_post, P.g_comb, P.g_hs, N, T, cs, 2);
                                    if (s.physical_layer(l) == s.mhc_end - 1) k::glm5_hc_mean(P.g_hs, P.x, N, T, cs, 2);
                                } else if (b.ffn_post != nullptr) {
                                    k::native_qsa_rms_norm_weighted(P.moe_out, b.ffn_post, P.hn, (int) N, (int) T, eps, cs);
                                    k::add_inplace(P.x, P.hn, T * N, cs);
                                } else {
                                    add_ffn_out();
                                }
                            }
                        }
                        if (!mhc || s.physical_layer(l) == s.mhc_end - 1) {
                            steer(b, T, P.x, cs);
                            tap_rows(l, P.x, 1, T, p0, false, cs);
                        }
                        if (!after_loop_block()) return false;
                        mark(3, t_mark);
                        unbind_block(l);
                        continue;
                    }
                    if (!mhc_ffn_normed) {
                        k::native_qsa_rms_norm_weighted(mhc ? P.g_y : P.x, b.post_norm, P.hn, (int) N, (int) T, eps, cs);
                        f16(P.hn, T, N);
                    }
                    const W& gu = plamo_ ? b.gu_all : b.prompt_gu;
                    const bool packed_gu = can_combine(gu) && gu.n_out == 2 * df && df <= FS;
                    if (blk_16) {
                        // C2/C3/C4: W8A8 BF16 (`i8_gemm_bf16`) / FP8 BF16 takes priority over FP16 `native_half`,
                        // keeping downstream SwiGLU and residual add strictly typed via W0-2 `ActView`.
                        auto proj_16 = [&](const W& w, float* dst) {
                            prep_x16(w, P.hn, T);
                            return gm.native_llm_16(P.x16, w.type, w.data, reinterpret_cast<uint16_t*>(dst),
                                                    T, w.n_out, w.n_in, dense_, 0, half_rows);
                        };
                        const ActDtype g_dt = proj_16(packed_gu ? gu : b.sh_gate, P.sh_gate);
                        const ActDtype u_dt = packed_gu ? g_dt : proj_16(b.sh_up, P.sh_up);
                        if ((g_dt == ActDtype::FP16 || g_dt == ActDtype::BF16) && g_dt == u_dt) {
                            const auto gate = prefill::ActSlot{P.sh_gate, 0}.bind(g_dt, T, packed_gu ? 2 * df : df);
                            const auto up = packed_gu ? ActView{} : prefill::ActSlot{P.sh_up, 0}.bind(u_dt, T, df);
                            prefill::swiglu_pair_16(gate, up, prefill::ActSlot{P.x16, 0}.bind(ActDtype::FP16, T, df), cs);
                            x16 = {P.x16, T, df, df, ActDtype::FP16};
                            if (b.sh_down.hdmd_block > 0) {
                                k::hadamard_rows_f16(P.x16, T, df, b.sh_down.hdmd_block, b.sh_down.hdmd_signs, cs);
                                x16.rot = RotState::GgufHadamard;
                                x16.rot_block = (uint16_t) b.sh_down.hdmd_block;
                                x16.rot_signs = b.sh_down.hdmd_signs;
                            }
                            const prefill::ActDtype d_dt =
                                gm.native_llm_16(P.x16, b.sh_down.type, b.sh_down.data,
                                                 reinterpret_cast<uint16_t*>(P.moe_out), T, b.sh_down.n_out,
                                                 b.sh_down.n_in, dense_, 0, half_rows);
                            if (d_dt == prefill::ActDtype::FP16 || d_dt == prefill::ActDtype::BF16) {
                                prefill::add_16(prefill::ActSlot{P.x, 0}.bind(prefill::ActDtype::FP32, T, N),
                                                prefill::ActSlot{P.moe_out, 0}.bind(d_dt, T, N), cs);
                            } else {
                                proj(b.sh_down, P.moe_out, T, 0, eff_half_sums);
                                k::add_inplace(P.x, P.moe_out, T * N, cs);
                            }
                            steer(b, T, P.x, cs);
                            tap_rows(l, P.x, 1, T, p0, false, cs);   // DFlash2's prompt taps
                            if (!after_loop_block()) return false;
                            mark(3, t_mark);
                            unbind_block(l);
                            continue;
                        }
                    }
                    if (packed_gu) {
                        proj_hn(gu, P.sh_gate);
                    } else {
                        proj_hn(b.sh_gate, P.sh_gate);
                        proj_hn(b.sh_up, P.sh_up);
                    }
                    if (lr) add_lora(lr->mlp_up, P.hn, N, P.sh_up, df, N, df);
                    hook(ProductHook::kGate, b.sh_gate, P.x16, P.sh_gate);
                    hook(ProductHook::kUp, b.sh_up, P.x16, P.sh_up);
                    if (!hooked && T < dense_native_rows_ && dense_int8_ok(b.sh_down) &&
                        (b.sh_down.hdmd_block == 0 ||
                         (P.gemm_elems > 0 && (size_t) T * (size_t) df * 2 <= (size_t) P.gemm_elems))) {
                        // the SwiGLU in FP32 rows for the int8 product: the chunk as one row (the kernel is
                        // element-wise, and takes at most 8 rows)
                        k::native_swiglu_f32(P.sh_gate, P.sh_up, P.sh_gate, (int) (df * T), 1, cs);
                        dense(b.sh_down, P.sh_gate, df, P.moe_out, T);
                        if (lr) add_lora(lr->mlp_down, P.sh_gate, df, P.moe_out, N, df, N);
                    } else {   // into FP16 (x16 is free again) for Gemm::native
                        prefill::swiglu_pair(P.sh_gate, packed_gu ? P.sh_gate + df : P.sh_up, P.x16, T, cs, df,
                                             packed_gu ? 2 * df : df);
                        if (lr && lr->mlp_down.a)
                            k::native_swiglu_f32(P.sh_gate, P.sh_up, P.sh_gate, (int) (df * T), 1, cs);
                        x16 = {P.x16, T, df, df, ActDtype::FP16};
                        yskn_in_x = nullptr;
                        if (b.sh_down.hdmd_block > 0) {
                            k::hadamard_rows_f16(P.x16, T, df, b.sh_down.hdmd_block, b.sh_down.hdmd_signs, cs);
                            x16.rot = RotState::GgufHadamard;
                            x16.rot_block = (uint16_t) b.sh_down.hdmd_block;
                            x16.rot_signs = b.sh_down.hdmd_signs;
                        }
                        // its sums in FP16 too where they were measured faster, as llama.cpp's cuBLAS products of FP16
                        // weights take every product's (its default precision): the SwiGLU's rows are in FP16 already
                        proj(b.sh_down, P.moe_out, T, 0, eff_half_sums);
                        if (lr && lr->mlp_down.a) add_lora(lr->mlp_down, P.sh_gate, df, P.moe_out, N, df, N);
                        hook(ProductHook::kDown, b.sh_down, P.x16, P.moe_out);
                    }
                    steer_block_out(b, T, P.moe_out, cs, 1);
                    if (mhc) {
                        k::glm5_hc_post(P.moe_out, P.g_hs, P.g_post, P.g_comb, P.g_hs, N, T, cs, 2);
                        if (s.physical_layer(l) == s.mhc_end - 1) k::glm5_hc_mean(P.g_hs, P.x, N, T, cs, 2);
                    } else if (b.ffn_post != nullptr) {   // plamo3: the FFN's output normed before the add
                        k::native_qsa_rms_norm_weighted(P.moe_out, b.ffn_post, P.hn, (int) N, (int) T, eps, cs);
                        k::add_inplace(P.x, P.hn, T * N, cs);
                    } else {
                        add_ffn_out();
                    }
                    if (!mhc || s.physical_layer(l) == s.mhc_end - 1) {
                        steer(b, T, P.x, cs);
                        tap_rows(l, P.x, 1, T, p0, false, cs);
                    }
                    if (!after_loop_block()) return false;
                    mark(3, t_mark);
                    unbind_block(l);
                    continue;
                }

                // the MoE
                k::native_qsa_rms_norm_weighted(P.x, b.post_norm, P.hn, (int) N, (int) T, eps, cs);
                k::f32_gemm_rows(P.hn, N, b.router, P.rlog, E, N, E, T, cs);
                k::router_top10(P.rlog, (int) T, (int) E, (int) K, P.ids, P.w, cs, softmax_router_norm(),
                                (float) s.routed_scaling_factor, (int) moe_ced_native_k_eff(), 0.0f);
                f16(P.hn, T, N);
                const bool gated_sh = has_shared_ && s.shared_expert_gated;
                if (has_shared_) {
                    if (!(!fp32_ref && !hooked && lr == nullptr && b.sh_gate.iq != nullptr && b.sh_up.iq != nullptr &&
                          gm.iqr_pair(P.x16, *b.sh_gate.iq, *b.sh_up.iq, P.sh_gate, FS, 0, P.sh_up, FS, 0, T))) {
                        proj_hn(b.sh_gate, P.sh_gate);
                        proj_hn(b.sh_up, P.sh_up);
                    }
                    if (gated_sh) k::f32_gemm_rows(P.hn, N, b.sh_gate_inp, P.sh_g, 1, N, 1, T, cs);
                }
                // the routed experts grouped by expert (prompt_routed), into parts in routing order
                const int64_t ml = s.moe_index(l);
                PromptRouted rst;
                if (!prompt_routed_tuned(ml, T, cpu_share, routes.empty() ? nullptr : routes.data() + ml * P.T * K,
                                   [&](int stage) { mark(stage, t_mark); }, rst, err))
                    return false;
                cpu_n += rst.cpu_n;
                cpu_rows += rst.cpu_rows;
                miss_n += rst.miss_n;
                if (has_shared_) {   // shared = down(silu(gate) * up): the SwiGLU into FP16 (x16 is free again)
                    prefill::swiglu_pair(P.sh_gate, P.sh_up, P.x16, T, cs, FS);
                    yskn_in_x = nullptr;
                    proj(b.sh_down, P.shared, T);
                }
                k::native_moe_combine_multi(P.parts, P.w, has_shared_ ? P.shared : nullptr, P.moe_out, N, K, (int) T,
                                            cs, gated_sh ? P.sh_g : nullptr);
                steer_block_out(b, T, P.moe_out, cs, 1);
                add_ffn_out();
                steer(b, T, P.x, cs);
                tap_rows(l, P.x, 1, T, p0, false, cs);
                mark(3, t_mark);
            }
            return true;
            };

            // Short-prefill SYCL/HIP/CUDA Graph capture/replay (W0-4 §2.3, B5):
            // Buckets {16, 32, 64, 128} via ShortPrefillMeta* d_short_meta_; last_logits and MTP stay outside.
            const int32_t sp_bucket = core::short_prefill_bucket(T_real);
            bool sp_eligible = sp_bucket > 0 && sp_bucket <= P.T && c_begin == 0 && c_end >= n && c0 == 0 &&
                               T_real == n && first() && last() && dense_ && !profile && !fp32_ref &&
                               emb_rows_ == nullptr && enc_out_ == nullptr && !opt_.encoder && !hooked &&
                               block_hook_ == nullptr && cpu_tail_ == nullptr && !opt_.stream_blocks &&
                               block_src_ == nullptr && !loop_ad_.active && !loop && !taps_on_ &&
                               ptap_dev_ == nullptr && !twindex_capture_enabled();
            bool sp_non_paddable = nemotron_ || opt_.kv_tcq != 0;
            bool sp_swa_active = false;
            bool sp_has_qsa = false;
            if (sp_eligible) {
                for (int64_t l = lb_; l < le_; ++l) {
                    const Block& b = blocks_[(size_t) l];
                    if (b.recurrent) {
                        sp_non_paddable = true;
                    } else if (!nemotron_ || b.kind == BlockKind::Attention) {
                        if (kv_streamed((size_t) b.attn)) {
                            sp_eligible = false;
                            break;
                        }
                        if (b.swa && p0 + T_real > s.swa_window) sp_swa_active = true;
                        if (sparse_qsa_ && (size_t) b.attn < qsa_weights_.size() &&
                            qsa_weights_[(size_t) b.attn].q.data != nullptr) {
                            sp_has_qsa = true;
                            sp_non_paddable = true;
                        }
                    }
                }
                // Sparse QSA indexer append takes host scalar pa: restrict to pa==0 (eager when resumed).
                if (sp_has_qsa && p0 > 0) sp_eligible = false;
            }
            if (sp_eligible) {
                const int kv_format = opt_.kv_int8 | (opt_.kv_q4 << 1) | (opt_.kv_tcq << 3) | (opt_.kv_i4r << 6);
                short_prefill_graphs_.init_probe(cs, "plain", dense_, le_ - lb_, N, kv_format);
                if (!short_prefill_graphs_.enabled(cs)) sp_eligible = false;
            }
            if (sp_eligible) {
                if (!ensure_short_prefill_meta(err)) return false;
                const int64_t T_graph = sp_non_paddable ? T_real : (int64_t) sp_bucket;
                if (T_graph > T_real &&
                    !strata::gpu::memset_async(P.x + T_real * N, 0, (size_t) ((T_graph - T_real) * N) * sizeof(float), cs)) {
                    err = std::string("plain prompt: zeroing pad rows: ") + strata::gpu::last_error();
                    return false;
                }
                *h_short_meta_ = ShortPrefillMeta{(int32_t) T_real, (int32_t) p0, (int32_t) (p0 + T_real),
                                                  (int32_t) (T_real - 1), {}};
                if (!strata::gpu::copy_async(d_short_meta_, h_short_meta_, sizeof(ShortPrefillMeta), cs)) {
                    err = std::string("plain prompt: short-prefill meta upload: ") + strata::gpu::last_error();
                    return false;
                }
                if (!staged.mark(cs)) {
                    err = std::string("plain prompt: staging: ") + strata::gpu::last_error();
                    return false;
                }
                ShortPrefillGraphKey sp_key;
                sp_key.bucket_T = sp_bucket;
                sp_key.exact_T = sp_non_paddable ? (int32_t) T_real : 0;
                int64_t sp_attn_cap = std::min<int64_t>(opt_.max_cells, T_graph);
                if (p0 == 0) {
                    sp_key.resume_class = 0;
                } else if (p0 + T_real <= 4096) {
                    sp_key.resume_class = 1;
                    sp_attn_cap = std::min<int64_t>(opt_.max_cells, 4096);
                } else {
                    sp_key.resume_class = 2;
                    sp_attn_cap = opt_.max_cells;
                }
                uint8_t sp_flags = 0;
                if (sparse_qsa_ && qsa_runtime_on_) sp_flags |= ShortPrefillGraphKey::kFlagQsaOn;
                if (sparse_qsa_ && (!qsa_runtime_on_ || p0 + T_real <= qs.idx_top_k))
                    sp_flags |= ShortPrefillGraphKey::kFlagQsaBelowBound;
                if (k::cvec().loaded() && k::cvec_enabled()) sp_flags |= ShortPrefillGraphKey::kFlagCvecOn;
                if (sp_swa_active) sp_flags |= ShortPrefillGraphKey::kFlagSwaActive;
                if (mtp_chunk) sp_flags |= ShortPrefillGraphKey::kFlagHasMtpChunk;
                if (eff_half_sums) sp_flags |= ShortPrefillGraphKey::kFlagDenseHalfSums;
                if (rad_ != nullptr) {
                    const int64_t rad_ovr = rad_f16_override();
                    bool any_rad_f16 = false;
                    for (int64_t l = lb_; l < le_ && !any_rad_f16; ++l) {
                        const W& probe_w = blocks_[(size_t) l].sh_down;
                        if (rad_f16_eligible(probe_w)) {
                            if (rad_ovr != 0) any_rad_f16 = T_graph >= rad_ovr;
                            else {
                                const auto it_r = rad_f16_rows_.find(rad_tune_shape(probe_w));
                                any_rad_f16 = it_r != rad_f16_rows_.end() && T_graph >= it_r->second;
                            }
                        }
                    }
                    if (any_rad_f16) sp_flags |= ShortPrefillGraphKey::kFlagRadF16Path;
                }
                sp_key.flags = sp_flags;
                sp_key.buf_fingerprint = short_prefill_buf_fingerprint();

                // Save/restore hooks for one-time 2nd-call verification (W0-4 §2.3 C.2 & D).
                std::vector<float> x_in_bak;
                std::vector<uint8_t> gdn_bak;
                ShortPrefillGraphCache::VerifyHooks vhooks;
                vhooks.save_state = [&](std::string& verr) -> bool {
                    if (!strata::gpu::stream_sync(cs)) {
                        verr = std::string("plain prompt: verify sync: ") + strata::gpu::last_error();
                        return false;
                    }
                    x_in_bak.resize((size_t) (T_graph * N));
                    if (!strata::gpu::copy(x_in_bak.data(), P.x, x_in_bak.size() * sizeof(float))) {
                        verr = std::string("plain prompt: verify save x: ") + strata::gpu::last_error();
                        return false;
                    }
                    if (n_gdn_local_ > 0 && state_bytes_ > 0) {
                        if (gdn_slab_ != nullptr && gdn_slab_stride_ > 0) {
                            const size_t sb = (size_t) n_gdn_local_ * gdn_slab_stride_ * sizeof(float);
                            gdn_bak.resize(sb);
                            if (!strata::gpu::copy(gdn_bak.data(), gdn_slab_, sb)) {
                                verr = std::string("plain prompt: verify save gdn slab: ") + strata::gpu::last_error();
                                return false;
                            }
                        } else {
                            const size_t per = state_bytes_ + conv_bytes_;
                            gdn_bak.resize(gdn_state_.size() * per);
                            for (size_t g = 0; g < gdn_state_.size(); ++g) {
                                if (!strata::gpu::copy(gdn_bak.data() + g * per, gdn_state_[g], state_bytes_) ||
                                    (conv_bytes_ > 0 &&
                                     !strata::gpu::copy(gdn_bak.data() + g * per + state_bytes_, gdn_conv_[g], conv_bytes_))) {
                                    verr = std::string("plain prompt: verify save gdn: ") + strata::gpu::last_error();
                                    return false;
                                }
                            }
                        }
                    }
                    return true;
                };
                vhooks.restore_state = [&](std::string& verr) -> bool {
                    if (!strata::gpu::stream_sync(cs)) {
                        verr = std::string("plain prompt: verify restore sync: ") + strata::gpu::last_error();
                        return false;
                    }
                    if (!x_in_bak.empty() &&
                        !strata::gpu::copy(P.x, x_in_bak.data(), x_in_bak.size() * sizeof(float))) {
                        verr = std::string("plain prompt: verify restore x: ") + strata::gpu::last_error();
                        return false;
                    }
                    (void) strata::gpu::memset_async(P.hn, 0, (size_t) (T_graph * N) * sizeof(float), cs);
                    (void) strata::gpu::memset_async(P.mix, 0, (size_t) (T_graph * N) * sizeof(float), cs);
                    if (!gdn_bak.empty()) {
                        if (gdn_slab_ != nullptr && gdn_slab_stride_ > 0) {
                            if (!strata::gpu::copy(gdn_slab_, gdn_bak.data(), gdn_bak.size())) {
                                verr = std::string("plain prompt: verify restore gdn slab: ") + strata::gpu::last_error();
                                return false;
                            }
                        } else {
                            const size_t per = state_bytes_ + conv_bytes_;
                            for (size_t g = 0; g < gdn_state_.size(); ++g) {
                                if (!strata::gpu::copy(gdn_state_[g], gdn_bak.data() + g * per, state_bytes_) ||
                                    (conv_bytes_ > 0 &&
                                     !strata::gpu::copy(gdn_conv_[g], gdn_bak.data() + g * per + state_bytes_, conv_bytes_))) {
                                    verr = std::string("plain prompt: verify restore gdn: ") + strata::gpu::last_error();
                                    return false;
                                }
                            }
                        }
                    }
                    return strata::gpu::stream_sync(cs);
                };
                vhooks.read_output = [&](std::vector<float>& dst, std::string& verr) -> bool {
                    if (!strata::gpu::stream_sync(cs)) {
                        verr = std::string("plain prompt: verify output sync: ") + strata::gpu::last_error();
                        return false;
                    }
                    dst.resize((size_t) (T_real * N));
                    if (!strata::gpu::copy(dst.data(), P.x, dst.size() * sizeof(float))) {
                        verr = std::string("plain prompt: verify read output: ") + strata::gpu::last_error();
                        return false;
                    }
                    return true;
                };
                if (!short_prefill_graphs_.run_monolithic(
                        sp_key, cs, kv_layout_epoch_, page_table_epoch_,
                        [&](bool fg, std::string& rerr) -> bool {
                            const bool ok = run_trunk(fg ? T_graph : T_real, fg, fg ? sp_attn_cap : 0, sp_non_paddable);
                            if (!ok && rerr.empty()) rerr = err;
                            return ok;
                        },
                        vhooks, "xestrata plain", err))
                    return false;
            } else {
                if (!run_trunk(T_real, false, 0, true)) return false;
            }

            // MTP KV-only prefill and last_logits always execute outside any short-prefill graph (W0-4 §2.3 A.4).
            if (mtp_chunk && le_ == s.n_layer) {
                last_logits();
                const int64_t t0 = mtp_sl.row0;
                const int64_t mT = mtp_sl.rows;
                k::native_qsa_rms_norm_weighted(P.x + t0 * N, out_norm_, P.hn, (int) N, (int) mT, eps, cs);
                if (c0 + T_real >= n &&
                    !strata::gpu::copy_async(mtp_h_, P.hn + (mT - 1) * N, (size_t) N * 4, cs)) {
                    err = std::string("plain prompt: the MTP layer's input: ") + strata::gpu::last_error();
                    return false;
                }
                k::native_qsa_rms_norm_weighted(P.hn, mtp_hnorm_, P.mix, (int) N, (int) mT, eps, cs);
                if (!staged.wait()) {   // the staging again (above)
                    err = std::string("plain prompt: staging: ") + strata::gpu::last_error();
                    return false;
                }
                const int64_t ci = std::min(c0 + t0 + 1, n - 1);
                const int64_t pi = p0 + t0 + 1;
                if (!prompt_embed(tokens + ci, mT, pi, P, err, std::min(mT, n - ci)))
                    return false;
                k::qsa_prompt_steps(P.steps, nullptr, P.pos_k, P.dense_bounds, pi, mT, qs, cs);
                if (!staged.mark(cs)) {
                    err = std::string("plain prompt: staging: ") + strata::gpu::last_error();
                    return false;
                }
                k::native_qsa_rms_norm_weighted(P.x, mtp_enorm_, P.hn, (int) N, (int) mT, eps, cs);
                k::concat_rows(P.qfull, P.hn, P.mix, N, mT, cs);
                if (!dense(mtp_eh_, P.qfull, 2 * N, P.x, mT)) {
                    f16(P.qfull, mT, 2 * N);
                    prep_x16(mtp_eh_, P.qfull, mT);
                    proj(mtp_eh_, P.x, mT);
                }
                const Block& mb = mtp_;
                k::native_qsa_rms_norm_weighted(P.x, mb.attn_norm, P.hn, (int) N, (int) mT, eps, cs);
                f16(P.hn, mT, N);
                auto proj_mtp = [&](const W& w, float* y) {
                    if (!dense(w, P.hn, N, y, mT)) {
                        prep_x16(w, P.hn, mT);
                        proj(w, y, mT, 0, eff_half_sums);
                    }
                };
                proj_mtp(mb.k, P.kraw);
                proj_mtp(mb.v, P.vcur);
                const int64_t per = 65535 / NKV;
                for (int64_t rt = 0; rt < mT; rt += per)
                    k::native_qsa_rms_norm_rope(P.kraw + rt * NKV * HD, (int) HD, mb.k_norm, P.kcur + rt * NKV * HD,
                                                (int) (std::min(per, mT - rt) * NKV), (int) HD, (int) s.rope_dims,
                                                eps, rope_of(mb), P.pos_k + rt * NKV, cs);
                if (opt_.kv_i4r != 0) {
                    k::fwht_i4r(P.kcur, mT * NKV, (int) HD, false, cs);
                    k::fwht_i4r(P.vcur, mT * NKV, (int) HD, false, cs);
                } else if (opt_.kv_tcq != 0) {
                    k::fwht256_signed(P.kcur, mT * NKV, false, cs);
                    k::fwht256_signed(P.vcur, mT * NKV, false, cs);
                } else if (opt_.kv_q4 == 1) {
                    k::fwht256_inplace_cuda(P.kcur, mT * NKV, cs);
                    k::fwht256_inplace_cuda(P.vcur, mT * NKV, cs);
                } else if (opt_.kv_q4 == 2) {
                    k::fwht256_inplace_cuda(P.vcur, mT * NKV, cs);
                }
                // KV-only prefill under --kv-resident (plan A): write directly to VRAM ring + host copy,
                // skipping kv_stage_from_host of prior pages [0, pa) since MTP does not run prompt attention.
                kv_append_cells((size_t) mb.attn, -1, P.steps, (int) mT, P.kcur, P.vcur, cs);
                const int64_t mp0 = p0 + t0 + 1;
                if (kv_streamed((size_t) mb.attn) && kv_stream_slots_ > 0 &&
                    (mp0 + mT - 1) / qs.page_size - mp0 / qs.page_size >= kv_stream_slots_) {
                    const int fmt = opt_.kv_i4r == 4 ? k::kKvI4r : opt_.kv_i4r == 6 ? k::kKvI6r : opt_.kv_i4r == 5 ? k::kKvK5v4
                                  : opt_.kv_q4 == 1 ? k::kKvQ4 : opt_.kv_q4 == 2 ? k::kKvHybrid
                                  : opt_.kv_int8 ? k::kKvInt8 : k::kKvF16;
                    const int64_t b1 = (mp0 + mT + qs.page_size - 1) / qs.page_size;
                    const int64_t b0 = std::max<int64_t>(0, b1 - kv_stream_slots_);
                    k::kv_ring_restore(kv_pools((size_t) mb.attn), kv_host_[(size_t) mb.attn], fmt, b0, b1,
                                       kv_stream_slots_, qs, cs);
                }
                mark(4, t_mark);
            }
            if (!prompt_taps_deliver(ptap_dev_, T_real, p0, cs, err)) return false;   // the chunk's DFlash2 taps
            if (enc_out_ != nullptr) {   // encode: every row through the final norm (or as it is), to the host
                if (enc_norm_) k::native_qsa_rms_norm_weighted(P.x, out_norm_, P.hn, (int) N, (int) T_real, eps, cs);
                if (!strata::gpu::stream_sync(cs) ||
                    !strata::gpu::copy(enc_out_ + (c0 - c_begin) * N, enc_norm_ ? P.hn : P.x, (size_t) (T_real * N) * 4)) {
                    err = std::string("plain prompt: the encoder's rows: ") + strata::gpu::last_error();
                    return false;
                }
            } else if (cpu_tail_ != nullptr) {   // --gpu-layers: the CPU's blocks over the chunk's rows, the head here
                if (!strata::gpu::copy_async(hand_host_, P.x, (size_t) (T_real * N) * 4, cs) || !strata::gpu::stream_sync(cs)) {
                    err = std::string("plain prompt: the rows to the CPU: ") + strata::gpu::last_error();
                    return false;
                }
                if (!cpu_tail_->run_blocks(hand_host_, T_real, p0, err)) return false;
                if (c0 + T_real >= n) {   // the last row back, for the logits
                    if (!strata::gpu::copy_async(P.x + (T_real - 1) * N, hand_host_ + (T_real - 1) * N, (size_t) N * 4, cs)) {
                        err = std::string("plain prompt: the rows from the CPU: ") + strata::gpu::last_error();
                        return false;
                    }
                    last_logits();
                }
            } else if (!last()) {   // the rows to the next stage
                if (loop && !s.mhc_active_before(le_)) k::glm5_hc_init(P.x, P.g_hs, N, T_real, cs, 2);
                if (!strata::gpu::copy_async(hand_wr, loop ? P.g_hs : P.x, (size_t) (T_real * hand_w_) * 4, cs)) {
                    err = std::string("plain prompt: the rows to the next GPU: ") + strata::gpu::last_error();
                    return false;
                }
            } else if (!mtp_chunk) {
                last_logits();
            }
            if (!routes.empty()) {
                // the counts start from the prompt's routing at the tier's steady state (seed_usage), as Qwen3.8-
                // Flash-Next's; the rounds themselves are left to the decode (MTP is KV-only and not routed here)
                for (int64_t ml : trunk_layers_)   // this stage's trunk layers' routes (seed_usage at the prompt's end)
                    for (int64_t i = 0; i < T_real * K; ++i) ++prompt_routed_[(size_t) (ml * E + routes[(size_t) (ml * P.T * K + i)])];
            }
            // the whole prompt on one GPU (a layer split's chunks are told by prompt_split, through every stage)
            if (prompt_progress_ && c_begin == 0 && c_end >= n) prompt_progress_(c0 + T_real, n);
        }
    } catch (const std::exception& e) {
        err = std::string("plain prompt: ") + e.what();
        return false;
    }
    if (!strata::gpu::stream_sync(cs)) {
        err = std::string("plain prompt: ") + strata::gpu::last_error();
        return false;
    }
    if (c_end < n) return true;   // a layer split's chunk: the stage's part of the prompt goes on with the next
    if (sparse_qsa_ && twindex_capture_enabled()) {
        TwindexCaptureMeta meta;
        meta.indexer_sha256 = twindex_indexer_hash_;
        meta.extra_hash = twindex_extra_hash_;
        meta.model_arch = spec_.arch_name;
        meta.shapes = attn_shapes();
        meta.n_blocks = (pos + n) / meta.shapes.idx_block;
        meta.rope = rope_full_;
        meta.rope_bf16_table = qsa_bf16_table_;
        std::vector<const float*> ptrs;
        for (size_t a = 0; a < qsa_weights_.size(); ++a)
            if (qsa_weights_[a].q.data) ptrs.push_back(qsa_index_[a].pooled);
        meta.n_qsa_layers = (int64_t) ptrs.size();
        twindex_capture_finish(meta, ptrs);
    }
    windows_ += (n + opt_.max_t - 1) / opt_.max_t;
    mtp_h_set_ = has_mtp_ && pos + n < opt_.max_cells;   // the trunk's last row is in mtp_h_ for spec_start
    if (profile)
        std::fprintf(stderr, "xestrata plain: prompt of %lld tokens: GDN %.1f ms, attention %.1f, router and grouping %.1f, "
                             "experts %.1f, shared and combine %.1f\n", (long long) n, stage_ms[0], stage_ms[4], stage_ms[1],
                     stage_ms[2], stage_ms[3]);
    if (profile && stage_ms[0] > 0.0)
        std::fprintf(stderr, "xestrata plain: the GDN layers: in-projections %.1f ms, alpha and beta %.1f, gates and conv %.1f, "
                             "recurrence %.1f, out-projection %.1f\n", stage_ms[5], stage_ms[6], stage_ms[7], stage_ms[8],
                     stage_ms[9]);
    if (profile && stage_ms[4] > 0.0)
        std::fprintf(stderr, "xestrata plain: the attention layers: qkv+kv %.1f ms, idx_proj %.1f, qsa_select %.1f, "
                             "attn+gate %.1f, o_proj %.1f\n", stage_ms[10], stage_ms[11], stage_ms[12], stage_ms[13],
                     stage_ms[14]);
    if (profile)
        std::fprintf(stderr, "xestrata plain: prompt experts not in VRAM %lld, of them on the CPU %lld (%lld rows)\n",
                     (long long) miss_n, (long long) cpu_n, (long long) cpu_rows);
    if (!last() && cpu_tail_ == nullptr) return true;
    *out = ((volatile int32_t*) h_out_)[0];
    if (logits != nullptr && !strata::gpu::copy(logits, logits_, (size_t) n_vocab_ * 4)) {
        err = "plain prompt: reading the logits failed";
        return false;
    }
    return true;
}

bool PlainModel::prompt_layer_major(const int32_t* tokens, int64_t n, int64_t pos, int32_t* out, float* logits,
                                    bool& ran, std::string& err) {
    ran = false;
    const PlainLmMode mode = plain_lm_mode();
    if (mode == PlainLmMode::Off) return true;
    // Single-GPU standard MoE models only (no dense, GLM-5/MLA, loop, ERNIE, layer split, encoder, CPU tail, or DFlash2
    // tap staging across sub-chunks).
    if (dense_ || glm_ || loop_ || ernie_ || nemotron_ || !next_.empty() || cpu_tail_ != nullptr || enc_out_ != nullptr ||
        opt_.encoder || opt_.stream_blocks || loop_ad_.active || spec_.arch == ModelArch::SenseNovaLoop ||
        hook_ != nullptr || ptap_dev_ != nullptr || spec_.n_dense_lead != 0 || n_moe_ <= 0 || src_ == nullptr)
        return true;
    PromptBufs& P = pb_;
    const ModelSpec& s = spec_;
    const int64_t N = s.n_embd, NH = s.n_head, HD = s.key_length, NKV = nkv_, HV = s.ssm_dt_rank, HK = s.ssm_n_group;
    const int64_t E = s.n_expert, K = moe_kp(), FF = s.n_ff_exp;
    const int64_t FS = s.n_ff_shexp, qw = (has_gate_ ? 2 : 1) * NH * HD;
    const float eps = (float) s.rms_eps;
    const int64_t T_sub = P.T;
    if (T_sub <= 0 || E <= 0 || K <= 0) return true;
    const int64_t lm_tok_req = plain_lm_tokens_env();
    const int64_t min_s = lm_tok_req > 0 ? T_sub : 2 * T_sub;
    if (n < min_s) return true;

    // Auto mode: switch to layer-major when a substantial share of experts are not resident in VRAM and the prompt
    // spans multiple chunks (small VRAM / small chunk), so streaming traffic drops by ~S / T_sub.
    if (mode == PlainLmMode::Auto) {
        const int64_t total_pairs = n_moe_ * E;
        int64_t res_pairs = 0;
        for (int64_t i = 0; i < total_pairs && i < (int64_t) res_.size(); ++i)
            if (res_[(size_t) i] >= 0) ++res_pairs;
        const double res_frac = total_pairs > 0 ? (double) res_pairs / (double) total_pairs : 1.0;
        if (res_frac >= 0.85 || (T_sub > 2048 && n < 4 * T_sub)) return true;
    }

    // Verify every MoE layer can execute on either the int8 MMQ path (when P.int8) or the FP16 path (when P.f16).
    const auto& lay = k::cpu::expert_layout();
    bool need_f16 = false;
    for (int64_t ml = 0; ml < n_moe_; ++ml) {
        const auto& f = lay.fmt[(size_t) ml];
        const bool had = f.had_gu || f.had_d;
        const bool can_mmq = P.int8 && !lay.mixed() && !had && f.gu_type != 30 && f.d_type != 30;
        if (!can_mmq) {
            if (!P.f16) return true;
            need_f16 = true;
        }
    }
    const bool keep_hn16 = P.f16 || need_f16;

    const int64_t G = T_sub * K;   // every chunk scratch buffer in P holds T_sub * K rows
    const int64_t want = lm_tok_req > 0 ? lm_tok_req : kPlainLmDefaultTokens;
    int64_t S_target = std::max<int64_t>(min_s, want / T_sub * T_sub);
    S_target = std::min<int64_t>(S_target, (n + T_sub - 1) / T_sub * T_sub);

    auto dev_bytes = [&](int64_t sv, bool r_dev_flag) -> uint64_t {
        const int64_t em = plain_lm_entries_max(E, sv * K, G);
        const int64_t tab = plain_lm_table_ints(E, sv * K, G);
        const uint64_t per_tok = (uint64_t) (2 * N + 2 * K) * 4 + (keep_hn16 ? (uint64_t) N * 2 : 0) +
                                 (r_dev_flag ? (uint64_t) N * 4 : 0);
        return (uint64_t) sv * per_tok + (uint64_t) tab * 4 + (uint64_t) em * sizeof(void*) + 8192;
    };

    size_t free_b = 0, total_b = 0;
    if (!strata::gpu::mem_info(&free_b, &total_b)) return true;
    const int64_t room = (int64_t) free_b - plain_lm_margin_bytes();
    auto fit_room = [&](int64_t avail, bool r_dev_flag) -> int64_t {
        int64_t sv = S_target;
        while (sv >= min_s && (int64_t) dev_bytes(sv, r_dev_flag) > avail) sv -= T_sub;
        return sv >= min_s ? sv : (int64_t) 0;
    };
    const int r_mode = plain_lm_r_env();
    auto choose_in = [&](int64_t avail, bool& r_dev_out) -> int64_t {
        if (r_mode == 1) { r_dev_out = true; return fit_room(avail, true); }
        if (r_mode == 2) { r_dev_out = false; return fit_room(avail, false); }
        const int64_t sv = fit_room(avail, true);
        if (sv == S_target) { r_dev_out = true; return sv; }
        r_dev_out = false;
        return fit_room(avail, false);
    };

    bool r_dev = false;
    int64_t S = choose_in(room, r_dev);
    bool lm_borrowed = false;
    int64_t lm_borrow_lo = -1, lm_borrow_hi = -1;
    auto contiguous_with_tail = [&](int64_t lo, int64_t hi) -> bool {
        if (lo < 0 || hi <= lo) return false;
        const uint8_t* p0 = cache_.device_slot((int32_t) lo);
        const uint8_t* p1 = cache_.device_slot((int32_t) (hi - 1));
        if (p0 == nullptr || p1 == nullptr || p1 < p0) return false;
        return (uint64_t) (p1 - p0) == (uint64_t) (cache_.bytes_of(hi - 1) - cache_.bytes_of(lo));
    };
    auto try_borrow = [&]() -> bool {
        const uint64_t* off = cache_.slot_offsets();
        const int64_t n_slots = cache_.slots();
        if (off == nullptr || n_slots < 2 || borrow_first_ < 0) return false;
        const int64_t hi = borrow_first_;
        int64_t lo_min = lend_lowest(n_slots);
        if (hi <= lo_min) return false;
        while (lo_min < hi && !contiguous_with_tail(lo_min, hi)) ++lo_min;
        if (hi <= lo_min) return false;
        const int64_t avail = cache_.bytes_of(hi) - cache_.bytes_of(lo_min);
        bool rd = false;
        const int64_t sb = choose_in(avail, rd);
        if (sb <= 0) return false;
        const uint64_t need = dev_bytes(sb, rd);
        int64_t lo = hi;
        while (lo > lo_min && (uint64_t) (cache_.bytes_of(hi) - cache_.bytes_of(lo)) < need) --lo;
        if ((uint64_t) (cache_.bytes_of(hi) - cache_.bytes_of(lo)) < need || !contiguous_with_tail(lo, hi))
            return false;
        S = sb;
        r_dev = rd;
        lm_borrow_lo = lo;
        lm_borrow_hi = hi;
        lm_borrowed = true;
        return true;
    };
    if (S <= 0 && !try_borrow()) return true;

    // Even super-chunks: split n into near-equal super-chunks so residual rows fit VRAM where possible.
    if (plain_lm_even_env()) {
        const int64_t k_sup = (n + S - 1) / S;
        const int64_t even = ((n + k_sup - 1) / k_sup + T_sub - 1) / T_sub * T_sub;
        if (k_sup >= 2 && even >= min_s && even < S) S = even;
    }

    // Allocate device workspace (either from free VRAM or borrowed cache slots below borrow_first_).
    void* lm_dev = nullptr;
    if (!lm_borrowed) {
        lm_dev = strata::gpu::alloc_device((size_t) dev_bytes(S, r_dev));
        if (lm_dev == nullptr && try_borrow()) {
            if (plain_lm_even_env()) {
                const int64_t k_sup = (n + S - 1) / S;
                const int64_t even = ((n + k_sup - 1) / k_sup + T_sub - 1) / T_sub * T_sub;
                if (k_sup >= 2 && even >= min_s && even < S) S = even;
            }
        }
    }
    if (lm_borrowed) {
        // Re-tighten borrowed slot count to the final S (possibly shrunk by even splitting).
        const uint64_t need = dev_bytes(S, r_dev);
        int64_t lo = lm_borrow_hi;
        while (lo > lm_borrow_lo && (uint64_t) (cache_.bytes_of(lm_borrow_hi) - cache_.bytes_of(lo)) < need) --lo;
        lm_borrow_lo = lo;
        for (int64_t l = 0; l < n_moe_; ++l)
            for (int64_t e = 0; e < E; ++e) {
                int32_t& r = res_[(size_t) (l * E + e)];
                if (r >= lm_borrow_lo && r < lm_borrow_hi) {
                    borrowed_res_.emplace_back((int32_t) l, (int32_t) e);
                    r = -1;
                }
            }
        for (auto& fv : free_)
            fv.erase(std::remove_if(fv.begin(), fv.end(), [&](int32_t x) { return x >= lm_borrow_lo; }), fv.end());
        borrow_first_ = lm_borrow_lo;
        lm_dev = cache_.device_slot((int32_t) lm_borrow_lo);
    }
    if (lm_dev == nullptr) return true;

    struct LmAllocGuard {
        void* dev = nullptr;
        bool borrowed = false;
        int32_t* h_ids = nullptr;
        float* h_w = nullptr;
        int32_t* h_tab = nullptr;
        const uint8_t** h_wtab = nullptr;
        float* h_x = nullptr;
        strata::gpu::Stream cs = nullptr;
        strata::gpu::Stream xs = nullptr;
        ~LmAllocGuard() {
            if (cs != nullptr) (void) strata::gpu::stream_sync(cs);
            if (xs != nullptr) (void) strata::gpu::stream_sync(xs);
            if (dev != nullptr && !borrowed) strata::gpu::free(dev);
            if (h_ids != nullptr) strata::gpu::free(h_ids);
            if (h_w != nullptr) strata::gpu::free(h_w);
            if (h_tab != nullptr) strata::gpu::free(h_tab);
            if (h_wtab != nullptr) strata::gpu::free(static_cast<void*>(h_wtab));
            if (h_x != nullptr) strata::gpu::free(h_x);
        }
    } guard;
    guard.dev = lm_dev;
    guard.borrowed = lm_borrowed;
    guard.cs = cs_;

    const size_t em_cap = (size_t) plain_lm_entries_max(E, S * K, G);
    const size_t tab_cap = (size_t) plain_lm_table_ints(E, S * K, G);
    if (!strata::gpu::alloc_host(&guard.h_ids, (size_t) (S * K) * sizeof(int32_t)) ||
        !strata::gpu::alloc_host(&guard.h_w, (size_t) (S * K) * sizeof(float)) ||
        !strata::gpu::alloc_host(&guard.h_tab, tab_cap * sizeof(int32_t)) ||
        !strata::gpu::alloc_host(&guard.h_wtab, em_cap * sizeof(const uint8_t*)) ||
        (!r_dev && !strata::gpu::alloc_host(&guard.h_x, (size_t) (S * N) * sizeof(float)))) {
        // Host pinned memory exhausted: fall back cleanly to chunk-major (prompt_return will restore any borrowed slots).
        return true;
    }

    uint8_t* q_dev = static_cast<uint8_t*>(lm_dev);
    auto carve_d = [&](size_t b) {
        uint8_t* p = q_dev;
        q_dev += (b + 255) & ~(size_t) 255;
        return p;
    };
    float* const lm_hn = reinterpret_cast<float*>(carve_d((size_t) (S * N) * sizeof(float)));
    float* const lm_acc = reinterpret_cast<float*>(carve_d((size_t) (S * N) * sizeof(float)));
    uint16_t* const lm_hn16 = keep_hn16 ? reinterpret_cast<uint16_t*>(carve_d((size_t) (S * N) * sizeof(uint16_t)))
                                        : nullptr;
    int32_t* const lm_ids = reinterpret_cast<int32_t*>(carve_d((size_t) (S * K) * sizeof(int32_t)));
    float* const lm_w = reinterpret_cast<float*>(carve_d((size_t) (S * K) * sizeof(float)));
    float* const lm_x = r_dev ? reinterpret_cast<float*>(carve_d((size_t) (S * N) * sizeof(float))) : nullptr;
    int32_t* const lm_tab = reinterpret_cast<int32_t*>(carve_d(tab_cap * sizeof(int32_t)));
    const uint8_t** const lm_wtab = reinterpret_cast<const uint8_t**>(carve_d(em_cap * sizeof(const uint8_t*)));

    ran = true;
    const auto t_start = std::chrono::steady_clock::now();
    const k::QsaShapes qs = attn_shapes();
    strata::gpu::Stream cs = cs_;
    prefill::KvStagePrefetch kv_prefetch(cs, qs, n_pages_, P.kv_stage, page_table_);
    const auto next_kv_host = [&](int64_t l) -> const k::KvHostPools* {
        for (++l; l < le_; ++l) {
            const auto a = blocks_[(size_t) l].attn;
            if (a >= 0 && kv_streamed((size_t) a)) return &kv_host_[(size_t) a];
        }
        return nullptr;
    };
    PromptGemm& pg = prompt_gemm();
    guard.xs = pg.xs;
    prefill::Gemm& gm = pg.gemm;
    const bool dense_on = dense_int8_env() && prefill::mmq::chosen();
    static const bool prompt_attn_on = [] {
        const char* v = strata::env_get("PLAIN_PROMPT_ATTN");
        return v == nullptr || std::strtol(v, nullptr, 10) != 0;
    }();
    if ((P.int8 || dense_on) && !pg.identity) {
        prefill::mmq::iota(P.identity, P.T * std::max<int64_t>(K, 1), cs);
        pg.identity = true;
    }

    using prefill::ActDtype;
    using prefill::ActView;
    using prefill::RotState;
    const bool fp32_ref = prefill::prefill_fp32_ref_enabled();
    ActView x16;
    const uint16_t* yskn_in_x = nullptr;
    const int8_t* yskn_in_si = nullptr;
    const int32_t* yskn_in_pi = nullptr;
    int yskn_in_cols = 0;
    int64_t yskn_in_t = 0;
    auto f16 = [&](const float* x, int64_t rows, int64_t cols) {
        kernels::f32_to_f16_bulk(x, P.x16, rows * cols, cs);
        x16 = {P.x16, rows, cols, cols, ActDtype::FP16};
        yskn_in_x = nullptr;
    };
    auto prep_x16 = [&](const W& w, const float* primal, int64_t rows) {
        if (w.hdmd_block > 0) {
            if (x16.rot == RotState::GgufHadamard && x16.rot_block == w.hdmd_block && x16.rot_signs == w.hdmd_signs &&
                x16.rows == rows && x16.cols == w.n_in) return;
            if (x16.rot != RotState::None) f16(primal, rows, w.n_in);
            k::hadamard_rows_f16(P.x16, rows, w.n_in, w.hdmd_block, w.hdmd_signs, cs);
            x16 = {P.x16, rows, w.n_in, w.n_in, ActDtype::FP16, RotState::GgufHadamard,
                   (uint16_t) w.hdmd_block, w.hdmd_signs};
            yskn_in_x = nullptr;
        } else if (x16.rot != RotState::None) {
            f16(primal, rows, w.n_in);
        }
    };
    const bool gdn_tc = !fp32_ref && k::has_form(k::MatrixForm::f16_grouped);
    auto project_ab = [&](const W& alpha, const W& beta, int64_t rows) {
        if (!gdn_tc || rows < 16 || alpha.type != 0 || beta.type != 0 || alpha.hdmd_block || beta.hdmd_block ||
            alpha.n_in != N || beta.n_in != N || alpha.n_out != HV || beta.n_out != HV ||
            P.gemm_elems < 2 * HV * N || !P.gemm_scratch ||
            !k::xmx_gemm_ok(P.x16, P.gemm_scratch, P.ab, 2 * HV, N, 2 * HV)) return false;
        const ActView hn{P.hn, rows, N, N, ActDtype::FP32};
        x16 = {P.x16, rows, N, N, ActDtype::FP16};
        x16.saturated = true;
        yskn_in_x = nullptr;
        const ActView w16{P.gemm_scratch, 2 * HV, N, N, ActDtype::FP16};
        prefill::gdn_pack_ab(hn, static_cast<const float*>(alpha.data), static_cast<const float*>(beta.data), x16,
                             w16, cs);
        gm.f16(x16.as_f16(), w16.as_f16(), P.ab, rows, 2 * HV, N, 2 * HV, /*half_sums=*/false);
        return true;
    };
    auto dense = [&](const W& w, const float* x, int64_t ldx, float* y, int64_t T, int64_t ldy = 0) {
        return T < dense_native_rows_ && prompt_dense_int8(w, x, ldx, y, T, ldy);
    };
    auto proj = [&](const W& w, float* y, int64_t T, int64_t ldy = 0, bool half_sums = false) {
        if (w.yk != nullptr) {
            const k::YsknDev& d = *w.yk;
            const bool can_reuse = T < yskn_dequant_rows_
                                       ? (T <= k::kYsknMmaRows && (T <= k::kYsknMaxRows || k::yskn_mma_take((int) T, cs)))
                                       : (T <= yskn_prompt_rows_);
            const bool reuse = can_reuse && yskn_in_x == P.x16 && yskn_in_si == d.sign_in && yskn_in_pi == d.perm_in &&
                               yskn_in_cols == d.cols && yskn_in_t == T;
            prompt_yskn(w, P.x16, w.n_in, y, T, ldy, reuse);
            if (can_reuse) {
                yskn_in_x = P.x16;
                yskn_in_si = d.sign_in;
                yskn_in_pi = d.perm_in;
                yskn_in_cols = d.cols;
                yskn_in_t = T;
            } else {
                yskn_in_x = nullptr;
            }
            return;
        }
        const int64_t T_gemm =
            (T >= 32 && ((T + 7) & ~int64_t(7)) <= P.T && k::onednn_dense_ok(cs)) ? ((T + 7) & ~int64_t(7)) : T;
        gm.native_llm(P.x16, w.type, w.data, y, T_gemm, w.n_out, w.n_in, false, ldy, half_sums);
    };

    struct Staged {
        strata::gpu::Event* e = nullptr;
        bool set = false;
        ~Staged() { if (e != nullptr) strata::gpu::event_destroy(e); }
        bool mark(strata::gpu::Stream st) {
            if (e == nullptr && !strata::gpu::event_create(&e)) return false;
            set = strata::gpu::event_record(e, st);
            return set;
        }
        bool wait() { return !set || strata::gpu::event_sync(e); }
    } staged;

    struct TwStage {
        float* p = nullptr;
        int64_t blocks = 0;
        strata::gpu::Stream st = nullptr;
        ~TwStage() {
            if (p != nullptr) {
                if (st != nullptr) (void) strata::gpu::stream_sync(st);
                strata::gpu::free(p);
            }
        }
    } tw_stage;
    if (sparse_qsa_ && twindex_ && twindex_->ready()) {
        const int64_t max_blk = opt_.max_cells / 4 + 1;
        const int64_t need_blk = std::min<int64_t>((pos + n) / 4 + 1, max_blk);
        if (need_blk > 0 && strata::gpu::alloc_device((void**) &tw_stage.p, (size_t) need_blk * 128 * sizeof(float))) {
            tw_stage.blocks = need_blk;
            tw_stage.st = cs;
        }
    }

    int64_t lm_supers = 0, lm_streamed = 0, lm_resident = 0, lm_groups = 0;
    uint64_t lm_bytes = 0;
    float* const out_buf = P.dm != nullptr ? P.dm : P.parts;
    std::vector<uint8_t> is_trunk_moe((size_t) n_moe_, 0);
    for (int64_t ml : trunk_layers_)
        if (ml >= 0 && ml < n_moe_) is_trunk_moe[(size_t) ml] = 1;

    try {
        ring_advance(pos, n);
        for (int64_t sc0 = 0; sc0 < n; sc0 += S) {
            kv_prefetch.begin_sweep();
            const int64_t Sn = std::min<int64_t>(S, n - sc0);
            const int64_t nc = (Sn + T_sub - 1) / T_sub;
            ++lm_supers;

            for (int64_t l = lb_; l <= le_; ++l) {
                // ---- Pass A: sub-chunks c = 0 .. nc-1 in strict token order ----
                for (int64_t c = 0; c < nc; ++c) {
                    const int64_t c0 = sc0 + c * T_sub;
                    const int64_t T = std::min<int64_t>(T_sub, n - c0);
                    const int64_t p0 = pos + c0;
                    const int64_t t0 = c * T_sub;

                    if (l == lb_) {
                        if (!staged.wait()) {
                            err = std::string("plain prompt (layer-major): staging: ") + strata::gpu::last_error();
                            return false;
                        }
                        if (!prompt_embed(tokens + c0, T, p0, P, err)) return false;
                        if (!staged.mark(cs)) {
                            err = std::string("plain prompt (layer-major): embedding upload: ") +
                                  strata::gpu::last_error();
                            return false;
                        }
                    } else {
                        // Load residual rows saved after attention of layer l - 1, then add layer l - 1's MoE output.
                        const float* prev_x = r_dev ? (lm_x + t0 * N) : (guard.h_x + t0 * N);
                        if (!strata::gpu::copy_async(P.x, prev_x, (size_t) (T * N) * sizeof(float), cs)) {
                            err = std::string("plain prompt (layer-major): residual load: ") +
                                  strata::gpu::last_error();
                            return false;
                        }
                        const Block& prev_b = blocks_[(size_t) (l - 1)];
                        steer_block_out(prev_b, T, lm_acc + t0 * N, cs, 1);
                        k::add_inplace(P.x, lm_acc + t0 * N, T * N, cs);
                        steer(prev_b, T, P.x, cs);
                    }

                    if (l == le_) {
                        // Final pass: last token logits and optional KV-only MTP prefill.
                        if (c0 + T >= n) {
                            k::native_qsa_rms_norm_weighted(P.x + (T - 1) * N, out_norm_, P.hn, (int) N, 1, eps, cs);
                            head_logits(P.hn, 1, cs);
                            pick(logits_, 1, p0 + T - 1, m_out_, cs);
                        }
                        const auto mtp_sl = strata::prefill::share_rules::mtp_prefill_slice(
                            has_mtp_, pos, n, c0, T, opt_.max_cells, mtp_.swa, s.swa_window);
                        if (mtp_sl.run) {
                            const int64_t r0 = mtp_sl.row0;
                            const int64_t mT = mtp_sl.rows;
                            k::native_qsa_rms_norm_weighted(P.x + r0 * N, out_norm_, P.hn, (int) N, (int) mT, eps, cs);
                            if (c0 + T >= n &&
                                !strata::gpu::copy_async(mtp_h_, P.hn + (mT - 1) * N, (size_t) N * 4, cs)) {
                                err = std::string("plain prompt (layer-major): MTP input: ") +
                                      strata::gpu::last_error();
                                return false;
                            }
                            k::native_qsa_rms_norm_weighted(P.hn, mtp_hnorm_, P.mix, (int) N, (int) mT, eps, cs);
                            if (!staged.wait()) {
                                err = std::string("plain prompt (layer-major): staging: ") + strata::gpu::last_error();
                                return false;
                            }
                            const int64_t ci = std::min(c0 + r0 + 1, n - 1);
                            const int64_t pi = p0 + r0 + 1;
                            if (!prompt_embed(tokens + ci, mT, pi, P, err, std::min(mT, n - ci)))
                                return false;
                            k::qsa_prompt_steps(P.steps, nullptr, P.pos_k, P.dense_bounds, pi, mT, qs, cs);
                            if (!staged.mark(cs)) {
                                err = std::string("plain prompt (layer-major): MTP staging: ") +
                                      strata::gpu::last_error();
                                return false;
                            }
                            k::native_qsa_rms_norm_weighted(P.x, mtp_enorm_, P.hn, (int) N, (int) mT, eps, cs);
                            k::concat_rows(P.qfull, P.hn, P.mix, N, mT, cs);
                            if (!dense(mtp_eh_, P.qfull, 2 * N, P.x, mT)) {
                                f16(P.qfull, mT, 2 * N);
                                prep_x16(mtp_eh_, P.qfull, mT);
                                proj(mtp_eh_, P.x, mT);
                            }
                            const Block& mb = mtp_;
                            k::native_qsa_rms_norm_weighted(P.x, mb.attn_norm, P.hn, (int) N, (int) mT, eps, cs);
                            f16(P.hn, mT, N);
                            auto proj_mtp = [&](const W& w, float* y) {
                                if (!dense(w, P.hn, N, y, mT)) {
                                    prep_x16(w, P.hn, mT);
                                    proj(w, y, mT, 0, !fp32_ref && dense_half_sums_);
                                }
                            };
                            proj_mtp(mb.k, P.kraw);
                            proj_mtp(mb.v, P.vcur);
                            const int64_t per = 65535 / NKV;
                            for (int64_t rt = 0; rt < mT; rt += per)
                                k::native_qsa_rms_norm_rope(P.kraw + rt * NKV * HD, (int) HD, mb.k_norm,
                                                            P.kcur + rt * NKV * HD,
                                                            (int) (std::min(per, mT - rt) * NKV), (int) HD,
                                                            (int) s.rope_dims, eps, rope_of(mb), P.pos_k + rt * NKV,
                                                            cs);
                            if (opt_.kv_i4r != 0) {
                                k::fwht_i4r(P.kcur, mT * NKV, (int) HD, false, cs);
                                k::fwht_i4r(P.vcur, mT * NKV, (int) HD, false, cs);
                            } else if (opt_.kv_tcq != 0) {
                                k::fwht256_signed(P.kcur, mT * NKV, false, cs);
                                k::fwht256_signed(P.vcur, mT * NKV, false, cs);
                            } else if (opt_.kv_q4 == 1) {
                                k::fwht256_inplace_cuda(P.kcur, mT * NKV, cs);
                                k::fwht256_inplace_cuda(P.vcur, mT * NKV, cs);
                            } else if (opt_.kv_q4 == 2) {
                                k::fwht256_inplace_cuda(P.vcur, mT * NKV, cs);
                            }
                            kv_append_cells((size_t) mb.attn, -1, P.steps, (int) mT, P.kcur, P.vcur, cs);
                            const int64_t mp0 = p0 + r0 + 1;
                            if (kv_streamed((size_t) mb.attn) && kv_stream_slots_ > 0 &&
                                (mp0 + mT - 1) / qs.page_size - mp0 / qs.page_size >= kv_stream_slots_) {
                                const int fmt = opt_.kv_i4r == 4 ? k::kKvI4r : opt_.kv_i4r == 6 ? k::kKvI6r : opt_.kv_i4r == 5 ? k::kKvK5v4
                                              : opt_.kv_q4 == 1 ? k::kKvQ4 : opt_.kv_q4 == 2 ? k::kKvHybrid
                                              : opt_.kv_int8 ? k::kKvInt8 : k::kKvF16;
                                const int64_t b1 = (mp0 + mT + qs.page_size - 1) / qs.page_size;
                                const int64_t b0 = std::max<int64_t>(0, b1 - kv_stream_slots_);
                                k::kv_ring_restore(kv_pools((size_t) mb.attn), kv_host_[(size_t) mb.attn], fmt, b0, b1,
                                                   kv_stream_slots_, qs, cs);
                            }
                        }
                        if (prompt_progress_) prompt_progress_(c0 + T, n);
                        continue;
                    }

                    k::qsa_prompt_steps(P.steps, P.pos_q, P.pos_k, P.dense_bounds, p0, T, qs, cs);

                    const Block& b = blocks_[(size_t) l];
                    const int64_t cvec_l = phys_layer_of(l);
                    const bool eff_half_sums = !fp32_ref && dense_half_sums_;
                    const bool half_rows = eff_half_sums && !plamo_ && yskn_ == nullptr &&
                                           T >= dense_native_rows_ && gm.half_ok(cs);
                    const bool lowp_16_rows =
                        !fp32_ref && !plamo_ && yskn_ == nullptr && T >= dense_native_rows_ &&
                        ((T >= prefill::Gemm::kLlmFp8Rows && gm.llm_fp8(cs, dense_)) ||
                         (T >= prefill::Gemm::kLlmW8a8Rows && gm.llm_w8a8_bf16(cs, dense_)));
                    const bool blk_16 = (half_rows || lowp_16_rows) && !k::cvec().covers_block_out(cvec_l);
                    prefill::ActDtype mix_dt = prefill::ActDtype::FP32;
                    auto proj_hn = [&](const W& w, float* y, int64_t ldy = 0) {
                        if (!dense(w, P.hn, N, y, T, ldy)) {
                            prep_x16(w, P.hn, T);
                            proj(w, y, T, ldy, eff_half_sums);
                        }
                    };

                    k::native_qsa_rms_norm_weighted(P.x, b.attn_norm, P.hn, (int) N, (int) T, eps, cs);
                    f16(P.hn, T, N);
                    if (b.recurrent) {
                        proj_hn(b.qkv, P.qkv);
                        proj_hn(b.z, P.z);
                        if (!project_ab(b.alpha, b.beta, T)) {
                            for (const auto& [w, y] : {std::pair<const W*, float*>{&b.alpha, P.ab}, {&b.beta, P.ab + HV}}) {
                                if (w->type == 0)
                                    k::f32_gemm_rows(P.hn, N, static_cast<const float*>(w->data), y, 2 * HV, w->n_in,
                                                     w->n_out, T, cs);
                                else {
                                    prep_x16(*w, P.hn, T);
                                    proj(*w, y, T, 2 * HV);
                                }
                            }
                        }
                        float* history = gdn_conv_[(size_t) b.gdn];
                        if (!fp32_ref) {
                            const int64_t gdn_c = 2 * HK * s.ssm_d_state + s.ssm_d_inner;
                            const ActView qkv{P.qkv, T, gdn_c, gdn_c, ActDtype::FP32};
                            const ActView ab{P.ab, T, 2 * HV, 2 * HV, ActDtype::FP32};
                            prefill::gdn_prepare(history, qkv, b.conv, P.h, ab, b.dt, b.a, P.gate, P.beta, eps, cs, HK, HV);
                        } else {
                            prefill::gdn_gates(P.ab, b.dt, b.a, P.gate, P.beta, T, cs, HK, HV);
                            prefill::gdn_conv(history, P.qkv, b.conv, P.h, T, eps, cs, HK, HV);
                        }
                        prefill::gdn_recurrence(gdn_state_[(size_t) b.gdn], P.h, P.gate, P.beta, P.z, b.ssm_norm, eps,
                                                P.y, P.y16, T, cs, HK, HV, /*silu=*/true);
                        const uint16_t* ssm_in = P.y16;
                        if (b.ssm_out.hdmd_block > 0) {
                            if (b.ssm_out.hdmd_gdn_v_perm) {
                                k::gdn_v_tiled_to_grouped_f16(P.y16, P.x16, T, (int) (b.ssm_out.n_in / HV), (int) HK,
                                                              (int) (HV / HK), cs);
                                k::hadamard_rows_f16(P.x16, T, b.ssm_out.n_in, b.ssm_out.hdmd_block,
                                                     b.ssm_out.hdmd_signs, cs);
                                ssm_in = P.x16;
                                yskn_in_x = nullptr;
                            } else {
                                k::hadamard_rows_f16(P.y16, T, b.ssm_out.n_in, b.ssm_out.hdmd_block,
                                                     b.ssm_out.hdmd_signs, cs);
                            }
                        }
                        if (b.ssm_out.yk != nullptr) {
                            yskn_in_x = nullptr;
                            prompt_yskn(b.ssm_out, ssm_in, b.ssm_out.n_in, P.mix, T, 0);
                        } else if (blk_16) {
                            mix_dt = gm.native_llm_16(ssm_in, b.ssm_out.type, b.ssm_out.data,
                                                      reinterpret_cast<uint16_t*>(P.mix), T, b.ssm_out.n_out,
                                                      b.ssm_out.n_in, dense_, 0, half_rows);
                            if (mix_dt == prefill::ActDtype::None) {
                                gm.native_llm(ssm_in, b.ssm_out.type, b.ssm_out.data, P.mix, T, b.ssm_out.n_out,
                                              b.ssm_out.n_in, dense_, 0, eff_half_sums);
                                mix_dt = prefill::ActDtype::FP32;
                            }
                        } else {
                            gm.native_llm(ssm_in, b.ssm_out.type, b.ssm_out.data, P.mix, T, b.ssm_out.n_out,
                                          b.ssm_out.n_in, dense_, 0, eff_half_sums);
                        }
                    } else {
                        const int64_t a = b.attn;
                        const int64_t pa = p0;
                        proj_hn(b.q, P.qfull);
                        proj_hn(b.k, P.kraw);
                        proj_hn(b.v, P.vcur);
                        const bool streamed = kv_streamed((size_t) a);
                        k::QsaAttnPools pools = kv_pools((size_t) a);
                        const bool fused_i4r = opt_.kv_i4r != 0 && k::kv_i4r_hd_ok(HD) &&
                                               (s.rope_dims == 0 || s.rope_dims == 64 || s.rope_dims == HD) &&
                                               !strata::prefill::prefill_fp32_ref_enabled();
                        if (!fused_i4r) {
                            auto norm_rope = [&](const float* in, int64_t in_row, const float* gamma, float* dst,
                                                 int64_t heads, const int32_t* pos_d) {
                                const bool can_fused = !fp32_ref &&
                                                       (mrope_ == nullptr || mrope_non_identity_end_ == 0) &&
                                                       gamma != nullptr && (HD == 128 || HD == 256) &&
                                                       (s.rope_dims == 64 || s.rope_dims == 128 || s.rope_dims == 256) &&
                                                       s.rope_dims <= HD && in_row >= HD;
                                if (can_fused) {
                                    k::rms_norm_rope_heads(in, heads * in_row, in_row, gamma, dst, heads * HD, T, heads,
                                                           (int) HD, (int) s.rope_dims, eps, p0, rope_of(b), cs);
                                    return;
                                }
                                const int64_t per = 65535 / heads;
                                for (int64_t rt = 0; rt < T; rt += per)
                                    k::native_qsa_rms_norm_rope(in + rt * heads * in_row, (int) in_row, gamma,
                                                                dst + rt * heads * HD,
                                                                (int) (std::min(per, T - rt) * heads), (int) HD,
                                                                (int) s.rope_dims, eps, rope_of(b),
                                                                pos_d + rt * heads, cs);
                            };
                            norm_rope(P.qfull, qw / NH, b.q_norm, P.qcur, NH, P.pos_q);
                            norm_rope(P.kraw, HD, b.k_norm, P.kcur, NKV, P.pos_k);
                            if (opt_.kv_i4r != 0) {
                                k::fwht_i4r(P.kcur, T * NKV, (int) HD, false, cs);
                                k::fwht_i4r(P.vcur, T * NKV, (int) HD, false, cs);
                                k::fwht_i4r(P.qcur, T * NH, (int) HD, false, cs);
                            } else if (opt_.kv_tcq != 0) {
                                k::fwht256_signed(P.kcur, T * NKV, false, cs);
                                k::fwht256_signed(P.vcur, T * NKV, false, cs);
                                k::fwht256_signed(P.qcur, T * NH, false, cs);
                            } else if (opt_.kv_q4 == 1) {
                                k::fwht256_inplace_cuda(P.kcur, T * NKV, cs);
                                k::fwht256_inplace_cuda(P.vcur, T * NKV, cs);
                                k::fwht256_inplace_cuda(P.qcur, T * NH, cs);
                            } else if (opt_.kv_q4 == 2) {
                                k::fwht256_inplace_cuda(P.vcur, T * NKV, cs);
                            }
                        }
                        if (streamed) {
                            const int fmt = opt_.kv_i4r == 4 ? k::kKvI4r : opt_.kv_i4r == 6 ? k::kKvI6r : opt_.kv_i4r == 5 ? k::kKvK5v4
                                          : opt_.kv_q4 == 1 ? k::kKvQ4 : opt_.kv_q4 == 2 ? k::kKvHybrid
                                          : opt_.kv_int8 ? k::kKvInt8 : k::kKvF16;
                            const int64_t old_pages = (pa + qs.page_size - 1) / qs.page_size;
                            const auto& kv_plane = kv_prefetch.stage(kv_host_[(size_t) a], fmt, old_pages,
                                                                     c + 1 == nc ? next_kv_host(l) : nullptr,
                                                 (pos + sc0 + qs.page_size - 1) / qs.page_size);
                            const auto stage = prefill::pools_of(kv_plane, page_table_);
                            const bool host_by_dma = opt_.kv_tcq == 0 &&
                                                     strata::core::kv_host_dma_use(strata::core::kv_host_dma(), true,
                                                                                   kv_plane.present());
                            if (fused_i4r) {
                                const KvPtrs kp = kv_ptrs((size_t) a, -1);
                                k::QkNormRopeFwhtKvI4r f3;
                                f3.q_in = P.qfull; f3.k_in = P.kraw; f3.v_in = P.vcur; f3.q_out = P.qcur;
                                f3.q_in_head_stride = qw / NH;
                                f3.q_norm = b.q_norm; f3.k_norm = b.k_norm; f3.eps = eps;
                                f3.n_rot = (int) s.rope_dims; f3.rope = rope_of(b);
                                f3.step = P.steps; f3.step_stride = k::kStepCount; f3.n_tok = T;
                                f3.k_i4r = kp.k_i4r; f3.v_i4r = kp.v_i4r; f3.i4r_bits = opt_.kv_i4r;
                                f3.k_sink = kp.k_sink; f3.v_sink = kp.v_sink;
                                f3.page_table = table_of((size_t) a);
                                f3.host = host_by_dma ? nullptr : &kv_host_[(size_t) a];
                                f3.stage = &kv_plane;
                                k::qk_norm_rope_fwht_kv_i4r(f3, qs, cs);
                            } else {
                                kv_append_cells((size_t) a, -1, P.steps, (int) T, P.kcur, P.vcur, cs, &kv_plane,
                                                host_by_dma);
                            }
                            if (host_by_dma)
                                k::kv_unstage_to_host(stage, kv_host_[(size_t) a], fmt, pa / qs.page_size,
                                                      (pa + T + qs.page_size - 1) / qs.page_size, qs, cs);
                            if (kv_stream_slots_ > 0 &&
                                (pa + T - 1) / qs.page_size - pa / qs.page_size >= kv_stream_slots_) {
                                const int64_t b1 = (pa + T + qs.page_size - 1) / qs.page_size;
                                const int64_t b0 = std::max<int64_t>(0, b1 - kv_stream_slots_);
                                k::kv_ring_restore(kv_pools((size_t) a), kv_host_[(size_t) a], fmt, b0, b1,
                                                   kv_stream_slots_, qs, cs);
                            }
                            pools = stage;
                            { const KvPtrs kp_s = kv_ptrs((size_t) a, -1); pools.k_sink = kp_s.k_sink; pools.v_sink = kp_s.v_sink; }
                        } else if (fused_i4r) {
                            const KvPtrs kp = kv_ptrs((size_t) a, -1);
                            k::QkNormRopeFwhtKvI4r f3;
                            f3.q_in = P.qfull; f3.k_in = P.kraw; f3.v_in = P.vcur; f3.q_out = P.qcur;
                            f3.q_in_head_stride = qw / NH;
                            f3.q_norm = b.q_norm; f3.k_norm = b.k_norm; f3.eps = eps;
                            f3.n_rot = (int) s.rope_dims; f3.rope = rope_of(b);
                            f3.step = P.steps; f3.step_stride = k::kStepCount; f3.n_tok = T;
                            f3.k_i4r = kp.k_i4r; f3.v_i4r = kp.v_i4r; f3.i4r_bits = opt_.kv_i4r;
                            f3.k_sink = kp.k_sink; f3.v_sink = kp.v_sink;
                            f3.page_table = table_of((size_t) a);
                            k::qk_norm_rope_fwht_kv_i4r(f3, qs, cs);
                        } else {
                            kv_append_cells((size_t) a, -1, P.steps, (int) T, P.kcur, P.vcur, cs);
                        }
                        const bool qsa = sparse_qsa_ && (size_t) a < qsa_weights_.size() && qsa_weights_[(size_t) a].q.data;
                        const bool use_tw =
                            qsa && twindex_ && (size_t) a < qsa_ord_of_.size() && twindex_->has_layer(qsa_ord_of_[(size_t) a]);
                        const k::TwindexRopeArgs tw_rp =
                            use_tw ? k::twindex_make_rope_args(rope_of(b), 64, qsa_bf16_table_, 0) : k::TwindexRopeArgs{};
                        auto qsa_proj_lm = [&](const W& w, float* dst, int64_t n_out) {
                            if (!fp32_ref && T >= 16 && w.type == 0 && P.gemm_elems >= N && P.gemm_scratch != nullptr) {
                                if (x16.data != P.x16 || x16.dtype != ActDtype::FP16 || x16.rot != RotState::None ||
                                    x16.rows != T || x16.cols != N)
                                    f16(P.hn, T, N);
                                gm.native(P.x16, 0, w.data, dst, T, n_out, N, n_out, /*half_sums=*/false);
                            } else {
                                k::f32_gemm_rows(P.hn, N, static_cast<const float*>(w.data), dst, n_out, N, n_out, T, cs);
                            }
                        };
                        if (qsa && (!qsa_runtime_on_ || pa + T <= qs.idx_top_k)) {
                            const QsaWeights& w = qsa_weights_[(size_t) a];
                            qsa_proj_lm(w.k, P.qsa_raw, 128);
                            k::native_qsa_indexer_append_batch(P.qsa_raw, T, pa, 0, w.k_norm, eps, qsa_index_[(size_t) a],
                                                               qs, opt_.max_cells, rope_of(b), cs, w.block_norm,
                                                               qsa_bf16_table_);
                            if (use_tw) twindex_->compress_prompt_chunk(qsa_ord_of_[(size_t) a], pa, T, cs, &tw_rp);
                        }
                        if (qsa && qsa_runtime_on_ && pa + T > qs.idx_top_k) {
                            const QsaWeights& w = qsa_weights_[(size_t) a];
                            const auto& ib = qsa_index_[(size_t) a];
                            qsa_proj_lm(w.q, P.qsa_query, 512);
                            qsa_proj_lm(w.k, P.qsa_raw, 128);
                            for (int64_t t = 0; t < T; t += 65535 / 4)
                                k::native_qsa_rms_norm_rope(P.qsa_query + t * 512, 128, w.q_norm,
                                                            P.qsa_query + t * 512,
                                                            (int) (std::min<int64_t>(65535 / 4, T - t) * 4),
                                                            128, 64, eps, rope_of(b), P.pos_k + t * 4, cs,
                                                            qsa_bf16_table_);
                            k::native_qsa_indexer_append_batch(P.qsa_raw, T, pa, 0, w.k_norm, eps, ib, qs,
                                                               opt_.max_cells, rope_of(b), cs, w.block_norm,
                                                               qsa_bf16_table_);
                            if (use_tw) twindex_->compress_prompt_chunk(qsa_ord_of_[(size_t) a], pa, T, cs, &tw_rp);
                            const int64_t blocks = opt_.max_cells / 4 + 1;
                            const int64_t active_blk = std::min<int64_t>((pa + T) / 4 + 1, blocks);
                            const bool staged_tw = use_tw && tw_stage.p != nullptr && active_blk <= tw_stage.blocks &&
                                                   strata::gpu::copy_async(tw_stage.p, ib.pooled,
                                                                           (size_t) active_blk * 128 * sizeof(float), cs);
                            const float* score_pooled = staged_tw ? tw_stage.p : ib.pooled;
                            const int64_t scratch = (int64_t) k::qsa_decode_attn_scratch_floats(2052, qs);
                            const int64_t per_dec = std::max<int64_t>(1, opt_.max_t * attn_scratch_floats_ / scratch);
                            const int64_t per = std::max<int64_t>(1, P.qsa_rows);
                            const size_t scratch_b = (size_t) opt_.max_t * (size_t) attn_scratch_floats_ * 4;
                            for (int64_t t = 0; t < T; t += per) {
                                const int64_t nq = std::min<int64_t>(per, T - t);
                                int32_t* steps = P.steps + t * k::kStepCount;
                                if (use_tw && !staged_tw) {
                                    twindex_->select(qsa_ord_of_[(size_t) a], ib.dead, P.qsa_query + t * 512, steps, nq,
                                                     2052, true, qs, P.qsa_ids, cs, active_blk, &tw_rp);
                                } else {
                                    k::qsa_select_prefill_with_current(score_pooled, ib.dead, P.qsa_query + t * 512,
                                                                       steps, nq, blocks, active_blk, 2052, qs,
                                                                       P.qsa_scores, P.qsa_ids, cs);
                                }
                                if (!k::flash_attn_select(P.qcur + t * NH * HD, pools, P.qsa_ids, steps, 2052, qs,
                                                          P.attn + t * NH * HD, nq, cs, attn_scratch_, scratch_b)) {
                                    for (int64_t s0 = 0; s0 < nq; s0 += per_dec) {
                                        const int64_t sub = std::min<int64_t>(per_dec, nq - s0);
                                        if (!k::flash_attn_select(P.qcur + (t + s0) * NH * HD, pools,
                                                                  P.qsa_ids + s0 * 2052, steps + s0 * k::kStepCount, 2052,
                                                                  qs, P.attn + (t + s0) * NH * HD, sub, cs, attn_scratch_,
                                                                  scratch_b))
                                            k::qsa_decode_attn_batch(P.qcur + (t + s0) * NH * HD, pools,
                                                                     P.qsa_ids + s0 * 2052, steps + s0 * k::kStepCount,
                                                                     2052, qs, attn_scratch_, P.attn + (t + s0) * NH * HD,
                                                                     sub, cs);
                                    }
                                }
                            }
                        } else {
                            const int64_t cap = std::min<int64_t>(opt_.max_cells, pa + T);
                            const int64_t per_q = (int64_t) k::qsa_decode_attn_scratch_floats(cap, qs);
                            const int64_t nq_max = std::max<int64_t>(
                                1, std::min<int64_t>((int64_t) opt_.max_t * attn_scratch_floats_ / per_q, 4096));
                            const bool batched =
                                prompt_attn_on && k::prompt_attn(P.qcur, pools, pa, T, qs, P.attn, cs, window_of(b));
                            for (int64_t t = 0; !batched && t < T; t += nq_max) {
                                const int nq = (int) std::min<int64_t>(nq_max, T - t);
                                k::qsa_dense_attn_batch(P.qcur + t * NH * HD, pools, P.steps + t * k::kStepCount, cap,
                                                        qs, attn_scratch_, P.attn + t * NH * HD, nq, cs, window_of(b));
                            }
                        }
                        if (opt_.kv_i4r != 0) k::fwht_i4r(P.attn, T * NH, (int) HD, true, cs);
                        else if (opt_.kv_tcq != 0) k::fwht256_signed(P.attn, T * NH, true, cs);
                        else if (opt_.kv_q4 != 0) k::fwht256_inplace_cuda(P.attn, T * NH, cs);
                        const float* ao = P.attn;
                        if (has_gate_) {
                            k::native_qsa_gate_apply(P.attn, P.qfull, P.attn32, (int) (T * NH), (int) HD, cs);
                            ao = P.attn32;
                        }
                        if (blk_16) {
                            f16(ao, T, NH * HD);
                            prep_x16(b.o, ao, T);
                            mix_dt = gm.native_llm_16(P.x16, b.o.type, b.o.data, reinterpret_cast<uint16_t*>(P.mix), T,
                                                      b.o.n_out, b.o.n_in, dense_, 0, half_rows);
                            if (mix_dt == prefill::ActDtype::None) {
                                proj(b.o, P.mix, T, 0, eff_half_sums);
                                mix_dt = prefill::ActDtype::FP32;
                            }
                        } else if (!dense(b.o, ao, NH * HD, P.mix, T)) {
                            f16(ao, T, NH * HD);
                            prep_x16(b.o, ao, T);
                            proj(b.o, P.mix, T, 0, eff_half_sums);
                        }
                    }

                    const bool mix_is_16 = mix_dt == prefill::ActDtype::FP16 || mix_dt == prefill::ActDtype::BF16;
                    if (!mix_is_16) steer_block_out(b, T, P.mix, cs, 0);
                    if (mix_is_16) {
                        prefill::add_16(prefill::ActSlot{P.x, 0}.bind(prefill::ActDtype::FP32, T, N),
                                        prefill::ActSlot{P.mix, 0}.bind(mix_dt, T, N), cs);
                    } else if (b.attn_post != nullptr) {
                        k::native_qsa_rms_norm_weighted(P.mix, b.attn_post, P.hn, (int) N, (int) T, eps, cs);
                        k::add_inplace(P.x, P.hn, T * N, cs);
                    } else {
                        k::add_inplace(P.x, P.mix, T * N, cs);
                    }
                    // Save post-attention residual for layer l + 1 (in VRAM or pinned host RAM).
                    float* dst_x = r_dev ? (lm_x + t0 * N) : (guard.h_x + t0 * N);
                    if (!strata::gpu::copy_async(dst_x, P.x, (size_t) (T * N) * sizeof(float), cs)) {
                        err = std::string("plain prompt (layer-major): residual store: ") + strata::gpu::last_error();
                        return false;
                    }

                    // Post-attention norm, router, and shared expert (initialized into lm_acc).
                    k::native_qsa_rms_norm_weighted(P.x, b.post_norm, P.hn, (int) N, (int) T, eps, cs);
                    if (!strata::gpu::copy_async(lm_hn + t0 * N, P.hn, (size_t) (T * N) * sizeof(float), cs)) {
                        err = std::string("plain prompt (layer-major): hn store: ") + strata::gpu::last_error();
                        return false;
                    }
                    if (keep_hn16) kernels::f32_to_f16_bulk(P.hn, lm_hn16 + t0 * N, T * N, cs);
                    k::f32_gemm_rows(P.hn, N, b.router, P.rlog, E, N, E, T, cs);
                    k::router_top10(P.rlog, (int) T, (int) E, (int) K, lm_ids + t0 * K, lm_w + t0 * K, cs,
                                    softmax_router_norm(), (float) s.routed_scaling_factor,
                                    (int) moe_ced_native_k_eff(), 0.0f);
                    if (has_shared_) {
                        f16(P.hn, T, N);
                        if (!(!fp32_ref && b.sh_gate.iq != nullptr && b.sh_up.iq != nullptr &&
                              gm.iqr_pair(P.x16, *b.sh_gate.iq, *b.sh_up.iq, P.sh_gate, FS, 0, P.sh_up, FS, 0, T))) {
                            proj_hn(b.sh_gate, P.sh_gate);
                            proj_hn(b.sh_up, P.sh_up);
                        }
                        k::f32_gemm_rows(P.hn, N, b.sh_gate_inp, P.sh_g, 1, N, 1, T, cs);
                        prefill::swiglu_pair(P.sh_gate, P.sh_up, P.x16, T, cs, FS);
                        yskn_in_x = nullptr;
                        proj(b.sh_down, P.shared, T);
                        prefill::moe_shared_init(P.shared, P.sh_g, lm_acc + t0 * N, T, cs, N);
                    } else if (!strata::gpu::memset_async(lm_acc + t0 * N, 0, (size_t) (T * N) * sizeof(float), cs)) {
                        err = std::string("plain prompt (layer-major): acc zero: ") + strata::gpu::last_error();
                        return false;
                    }
                }
                if (l == le_) break;

                // ---- Pass B: routed experts ONCE for all Sn tokens of layer l ----
                const int64_t ml = s.moe_index(l);
                const int64_t rows = Sn * K;
                if (!strata::gpu::copy_async(guard.h_ids, lm_ids, (size_t) rows * sizeof(int32_t), cs) ||
                    !strata::gpu::copy_async(guard.h_w, lm_w, (size_t) rows * sizeof(float), cs) ||
                    !strata::gpu::stream_sync(cs)) {
                    err = std::string("plain prompt (layer-major): routing download: ") + strata::gpu::last_error();
                    return false;
                }
                std::vector<int32_t> cnt((size_t) E, 0), off_e((size_t) E + 1, 0);
                for (int64_t i = 0; i < rows; ++i) {
                    const int32_t e = guard.h_ids[(size_t) i];
                    if (e < 0 || e >= E) { err = "plain prompt (layer-major): routed expert out of range"; return false; }
                    ++cnt[(size_t) e];
                }
                for (int32_t e = 0; e < E; ++e) off_e[(size_t) e + 1] = off_e[(size_t) e] + cnt[(size_t) e];
                if (!prompt_routed_.empty() && ml >= 0 && ml < n_moe_ && is_trunk_moe[(size_t) ml]) {
                    for (int32_t e = 0; e < E; ++e) prompt_routed_[(size_t) (ml * E + e)] += cnt[(size_t) e];
                }

                // Sort rows by expert id and build per-group CSR scatter-add tables in pinned host memory.
                int32_t* const th = guard.h_tab;
                int32_t* const row_tok = th;
                std::vector<float> row_w((size_t) rows);
                {
                    std::vector<int32_t> fill(off_e.begin(), off_e.end() - 1);
                    for (int64_t i = 0; i < rows; ++i) {
                        const int32_t e = guard.h_ids[(size_t) i];
                        const int32_t p = fill[(size_t) e]++;
                        row_tok[p] = (int32_t) (i / K);
                        row_w[(size_t) p] = guard.h_w[(size_t) i];
                    }
                }
                struct Entry { int32_t e, r0, nr; };
                std::vector<Entry> ents;
                int64_t n_routed_exp = 0;
                for (int32_t e = 0; e < E; ++e) {
                    if (cnt[(size_t) e] == 0) continue;
                    ++n_routed_exp;
                    for (int32_t r = off_e[(size_t) e]; r < off_e[(size_t) e + 1]; r += (int32_t) G)
                        ents.push_back({e, r, (int32_t) std::min<int64_t>(G, off_e[(size_t) e + 1] - r)});
                }
                struct Grp { size_t j0, j1; int32_t r0, nr, maxr; int64_t b_at, u_at, uo_at, nu; };
                std::vector<Grp> grps;
                for (size_t j = 0; j < ents.size();) {
                    Grp gp{};
                    gp.j0 = j;
                    gp.r0 = ents[j].r0;
                    int32_t nr = 0, maxr = 0;
                    while (j < ents.size() && j - gp.j0 < (size_t) PromptBufs::kGroup && nr + ents[j].nr <= G) {
                        nr += ents[j].nr;
                        maxr = std::max(maxr, ents[j].nr);
                        ++j;
                    }
                    gp.j1 = j;
                    gp.nr = nr;
                    gp.maxr = maxr;
                    grps.push_back(gp);
                }
                const int64_t EM = plain_lm_entries_max(E, rows, G);
                if ((int64_t) ents.size() > EM) {
                    err = "plain prompt (layer-major): expert entry table overflow";
                    return false;
                }
                int64_t at = rows;
                int32_t* const bounds = th + at;
                int64_t b_used = 0;
                at += 2 * EM;
                int32_t* const u_tok = th + at;
                at += rows;
                int32_t* const u_off = th + at;
                at += rows + EM;
                int32_t* const u_rows = th + at;
                at += rows;
                float* const u_w = reinterpret_cast<float*>(th + at);
                at += rows;
                if ((size_t) at > tab_cap) {
                    err = "plain prompt (layer-major): routing table overflow";
                    return false;
                }
                int64_t u_used = 0, uo_used = 0;
                std::vector<int32_t> tok_slot((size_t) Sn, -1), fillp;
                for (Grp& gp : grps) {
                    gp.b_at = b_used;
                    for (size_t j = gp.j0; j < gp.j1; ++j) bounds[b_used++] = ents[j].r0 - gp.r0;
                    bounds[b_used++] = gp.nr;
                    gp.u_at = u_used;
                    gp.uo_at = uo_used;
                    int32_t* ut = u_tok + u_used;
                    int32_t* uo = u_off + uo_used;
                    int64_t nu = 0;
                    for (int32_t r = 0; r < gp.nr; ++r) {
                        const int32_t t = row_tok[gp.r0 + r];
                        if (tok_slot[(size_t) t] < 0) {
                            tok_slot[(size_t) t] = (int32_t) nu;
                            ut[nu] = t;
                            uo[nu] = 0;
                            ++nu;
                        }
                        ++uo[tok_slot[(size_t) t]];
                    }
                    fillp.assign((size_t) nu, 0);
                    for (int64_t i = 0, acc_n = 0; i < nu; ++i) {
                        const int32_t cnt_u = uo[i];
                        uo[i] = (int32_t) acc_n;
                        fillp[(size_t) i] = (int32_t) acc_n;
                        acc_n += cnt_u;
                    }
                    uo[nu] = gp.nr;
                    for (int32_t r = 0; r < gp.nr; ++r) {
                        const int32_t p = fillp[(size_t) tok_slot[(size_t) row_tok[gp.r0 + r]]]++;
                        u_rows[gp.r0 + p] = r;
                        u_w[gp.r0 + p] = row_w[(size_t) gp.r0 + (size_t) r];
                    }
                    for (int64_t i = 0; i < nu; ++i) tok_slot[(size_t) ut[i]] = -1;
                    gp.nu = nu;
                    u_used += nu;
                    uo_used += nu + 1;
                }
                if (!strata::gpu::copy_async(lm_tab, th, (size_t) at * sizeof(int32_t), cs)) {
                    err = std::string("plain prompt (layer-major): table upload: ") + strata::gpu::last_error();
                    return false;
                }
                const int32_t* const d_row_tok = lm_tab;
                const int32_t* const d_bounds = lm_tab + rows;
                const int32_t* const d_u_tok = lm_tab + rows + 2 * EM;
                const int32_t* const d_u_off = d_u_tok + rows;
                const int32_t* const d_u_rows = d_u_off + rows + EM;
                const float* const d_u_w = reinterpret_cast<const float*>(d_u_rows + rows);

                const auto& f = lay.fmt[(size_t) ml];
                const bool had_gu = f.had_gu;
                const bool had_d = f.had_d;
                const int had_block = f.had_block;
                const float* had_sx = had_gu ? k::hadamard_device_signs(f.gu_signs, (int) f.n_embd) : nullptr;
                const float* had_sh = had_d ? k::hadamard_device_signs(f.d_signs, (int) f.n_ff) : nullptr;
                const bool use_mmq_l = P.int8 && !lay.mixed() && !had_gu && !had_d && f.gu_type != 30 && f.d_type != 30 &&
                                       (!P.f16 || P.int8_below == INT64_MAX ||
                                        rows < P.int8_below * std::max<int64_t>(n_routed_exp, 1));
                const int up_type = f.up_type >= 0 ? f.up_type : f.gu_type;
                const bool up_xq2 = use_mmq_l && k::cpu::native_mixed_gu(f) &&
                                    k::iq_mmq_type_dup(up_type) != k::iq_mmq_type_dup(f.gu_type);
                const bool il = !lay.mixed() && P.int8 && f.tail_off == 0 && !k::cpu::native_mixed_gu(f) && N % 256 == 0;
                const bool transient = !src_->pinned(ml, 0);
                const bool bounce = transient && P.h_stage != nullptr && pg.overlap();
                // the FP16 groups of at most this many rows an expert: straight from the staged blobs
                const int64_t direct_lm =
                    use_mmq_l || lay.mixed() ? 0 : prefill::mmq::direct_rows_most(f, (size_t) lay.blob_bytes(ml));
                std::vector<const void*> dgu, ddn;

                for (size_t gi = 0; gi < grps.size(); ++gi) {
                    const Grp& gp = grps[gi];
                    const int ngx = (int) (gp.j1 - gp.j0);
                    const bool ovl = (!transient || bounce) && pg.overlap();
                    const int h = (int) (gi & 1);
                    if (transient && !bounce && !strata::gpu::stream_sync(cs)) {
                        err = std::string("plain prompt (layer-major): ") + strata::gpu::last_error();
                        return false;
                    }
                    if (bounce && pg.ready_live[h] && !strata::gpu::event_sync(pg.ready[h])) {
                        err = std::string("plain prompt (layer-major): ") + strata::gpu::last_error();
                        return false;
                    }
                    strata::gpu::Stream ccs = ovl ? pg.xs : cs;
                    if (ovl && pg.used_live[h] && !strata::gpu::stream_wait_event(ccs, pg.used[h])) {
                        err = std::string("plain prompt (layer-major): ") + strata::gpu::last_error();
                        return false;
                    }
                    int staged_cnt = 0;
                    for (size_t j = gp.j0; j < gp.j1; ++j) {
                        const int32_t e = ents[j].e;
                        const int32_t sl = res_[(size_t) (ml * E + e)];
                        const uint8_t* blob = nullptr;
                        if (sl >= 0) {
                            blob = cache_.device_slot(sl);
                            ++lm_resident;
                        } else {
                            const size_t at_s = (size_t) ((ovl ? h * PromptBufs::kGroup : 0) + staged_cnt++) * lay.max_blob;
                            uint8_t* dst_b = P.stage + at_s;
                            const size_t nb = (size_t) lay.blob_bytes(ml, e);
                            const uint8_t* hb = src_->transient(ml, e) ? nullptr : src_->blob(ml, e);
                            bool ok_cp = false;
                            if (hb != nullptr) {
                                if (bounce) {
                                    std::memcpy(P.h_stage + at_s, hb, nb);
                                    ok_cp = strata::gpu::copy_async(dst_b, P.h_stage + at_s, nb, ccs);
                                } else {
                                    ok_cp = transient ? strata::gpu::copy(dst_b, hb, nb)
                                                      : strata::gpu::copy_async(dst_b, hb, nb, ccs);
                                }
                            } else if (bounce) {
                                ok_cp = src_->copy_blob(ml, e, P.h_stage + at_s) &&
                                        strata::gpu::copy_async(dst_b, P.h_stage + at_s, nb, ccs);
                            } else {
                                const uint8_t* raw = src_->blob(ml, e);
                                ok_cp = raw != nullptr && strata::gpu::copy(dst_b, raw, nb);
                            }
                            if (!ok_cp) {
                                err = "plain prompt (layer-major): an expert could not be read";
                                return false;
                            }
                            blob = dst_b;
                            ++lm_streamed;
                            lm_bytes += (uint64_t) nb;
                        }
                        guard.h_wtab[j] = blob;
                    }
                    if (ovl && (!strata::gpu::event_record(pg.ready[h], ccs) ||
                                !strata::gpu::stream_wait_event(cs, pg.ready[h]))) {
                        err = std::string("plain prompt (layer-major): ") + strata::gpu::last_error();
                        return false;
                    }
                    if (ovl) pg.ready_live[h] = true;
                    if (!strata::gpu::copy_async(static_cast<void*>(lm_wtab + gp.j0),
                                                 static_cast<const void*>(guard.h_wtab + gp.j0),
                                                 (size_t) ngx * sizeof(const uint8_t*), cs)) {
                        err = std::string("plain prompt (layer-major): wtab upload: ") + strata::gpu::last_error();
                        return false;
                    }
                    if (use_mmq_l) {
                        prefill::mmq::quantize(lm_hn, d_row_tok + gp.r0, P.xq, f.gu_type, N, N, gp.nr, cs);
                        if (up_xq2) prefill::mmq::quantize(lm_hn, d_row_tok + gp.r0, P.xq2, up_type, N, N, gp.nr, cs);
                        prefill::mmq::Product gu;
                        gu.type = f.gu_type; gu.w_rows = 2 * FF; gu.w_cols = N; gu.n = ngx; gu.xq = P.xq;
                        gu.bounds = d_bounds + gp.b_at; gu.ids = P.identity; gu.total_rows = gp.nr;
                        gu.max_rows = gp.maxr; gu.rows = gp.nr; gu.dst = P.gu; gu.ld_dst = 2 * FF;
                        gu.wtab = lm_wtab + gp.j0; gu.woff = 0;
                        if (k::cpu::native_mixed_gu(f)) {
                            gu.w_rows = FF;
                            pg.mmq.run(gu, cs);
                            gu.type = up_type; gu.xq = up_xq2 ? P.xq2 : P.xq; gu.dst = P.gu + FF; gu.woff = f.up_off;
                        }
                        prefill::mmq::Product dn;
                        dn.type = f.d_type; dn.w_rows = N; dn.w_cols = FF; dn.n = ngx; dn.xq = P.hq;
                        dn.bounds = d_bounds + gp.b_at; dn.ids = P.identity; dn.total_rows = gp.nr;
                        dn.max_rows = gp.maxr; dn.dst = out_buf; dn.ld_dst = N;
                        dn.wtab = lm_wtab + gp.j0; dn.woff = f.down_off;
                        if (f.tail_off != 0) {
                            pg.mmq.run(gu, cs);
                            const prefill::mmq::TailAt ta = prefill::mmq::tails_of(dn, f.tail_off - f.down_off);
                            prefill::mmq::swiglu_tails(P.gu, P.hh, gp.nr, FF, d_bounds + gp.b_at, ngx, ta, cs, f.act,
                                                       f.situ_beta, f.situ_linear_beta);
                            prefill::mmq::quantize(P.hh, nullptr, P.hq, f.d_type, FF, FF, gp.nr, cs);
                            pg.mmq.run(dn, cs);
                            prefill::mmq::scale_rows_tails(out_buf, N, N, gp.nr, d_bounds + gp.b_at, ngx, ta, cs);
                        } else {
                            if (k::cpu::native_mixed_gu(f) ||
                                !pg.mmq.run_swiglu(gu, P.hq, f.d_type, gp.nr, 0, /*interleaved=*/false, cs, f.act)) {
                                pg.mmq.run(gu, cs);
                                prefill::mmq::swiglu(P.gu, P.hh, gp.nr, FF, /*interleaved=*/false, cs, false, f.act,
                                                     f.situ_beta, f.situ_linear_beta);
                                prefill::mmq::quantize(P.hh, nullptr, P.hq, f.d_type, FF, FF, gp.nr, cs);
                            }
                            pg.mmq.run(dn, cs);
                        }
                    } else if (gp.maxr <= direct_lm) {
                        dgu.clear();
                        ddn.clear();
                        for (int q = 0; q < ngx; ++q) {
                            const uint8_t* blob = guard.h_wtab[gp.j0 + (size_t) q];
                            dgu.push_back(blob);
                            ddn.push_back(blob + f.down_off);
                        }
                        prefill::gather_rows16(lm_hn16, d_row_tok + gp.r0, P.xs16, gp.nr, N, cs);
                        if (had_gu) k::hadamard_rows_f16(P.xs16, gp.nr, N, had_block, had_sx, cs);
                        k::iq_gemm_grouped_f16(f.gu_type, P.xs16, dgu.data(), il ? FF : 0, P.gu, 2 * FF,
                                               d_bounds + gp.b_at, ngx, gp.maxr, 2 * FF, N, cs);
                        prefill::mmq::swiglu(P.gu, P.hh, gp.nr, FF, il, cs, false, f.act, f.situ_beta,
                                             f.situ_linear_beta);
                        kernels::f32_to_f16_bulk(P.hh, P.h16, gp.nr * FF, cs);
                        if (had_d) k::hadamard_rows_f16(P.h16, gp.nr, FF, had_block, had_sh, cs);
                        k::iq_gemm_grouped_f16(f.d_type, P.h16, ddn.data(), 0, out_buf, N, d_bounds + gp.b_at, ngx,
                                               gp.maxr, N, FF, cs);
                    } else {
                        if (!lay.mixed() && il && ngx <= k::kIqDequantBatchMax) {
                            const void* batch_blobs[k::kIqDequantBatchMax];
                            for (int q = 0; q < ngx; ++q) batch_blobs[q] = guard.h_wtab[gp.j0 + (size_t) q];
                            k::iq_dequant_experts_f16_batch_host(f.gu_type, f.d_type, batch_blobs, ngx, f.up_off,
                                                                 f.down_off, FF, N, P.dq_gu, P.gu_elems, P.dq_d,
                                                                 P.d_elems, cs);
                        } else {
                            for (int q = 0; q < ngx; ++q) {
                                const size_t j = gp.j0 + (size_t) q;
                                const uint8_t* blob = guard.h_wtab[j];
                                uint16_t* dq = P.dq_gu + (size_t) q * P.gu_elems;
                                uint16_t* dqd = P.dq_d + (size_t) q * P.d_elems;
                                if (lay.mixed()) {
                                    const auto& ef = lay.format(ml, ents[j].e);
                                    k::Bih3R1q2Layer bl;
                                    bl.n_embd = (int) ef.n_embd; bl.n_ff = (int) ef.n_ff;
                                    std::memcpy(bl.p2, ef.p2, sizeof bl.p2);
                                    k::bih3_r1q2_dequant_f16(bl, blob, ef.gu_type - 180, ef.d_type - 180, dq, dqd, cs);
                                } else if (il) {
                                    k::iq_dequant_expert_f16(f.gu_type, blob, blob + f.up_off, FF, N, dq, f.d_type,
                                                             blob + f.down_off, dqd, cs);
                                } else {
                                    if (k::cpu::native_mixed_gu(f)) {
                                        k::dequant_f16(f.gu_type, blob, 0, FF, N, dq, cs);
                                        k::dequant_f16(f.up_type, blob + f.up_off, 0, FF, N, dq + FF * N, cs);
                                    } else {
                                        k::dequant_f16(f.gu_type, blob, 0, 2 * FF, N, dq, cs);
                                    }
                                    k::dequant_f16(f.d_type, blob + f.down_off, 0, N, FF, dqd, cs);
                                }
                            }
                        }
                        prefill::gather_rows16(lm_hn16, d_row_tok + gp.r0, P.xs16, gp.nr, N, cs);
                        if (had_gu) k::hadamard_rows_f16(P.xs16, gp.nr, N, had_block, had_sx, cs);
                        const int32_t* const hb = bounds + gp.b_at;
                        if (!prefill::Gemm::f16_groups(P.xs16, P.dq_gu, P.gu_elems, P.gu, hb, ngx, 2 * FF, N, cs))
                            k::xmx_gemm_grouped(P.xs16, P.dq_gu, P.gu_elems, P.gu, d_bounds + gp.b_at, ngx, gp.maxr,
                                                2 * FF, N, cs);
                        prefill::mmq::TailAt ta{};
                        if (f.tail_off != 0) {
                            prefill::mmq::Product dn{};
                            dn.type = f.d_type; dn.w_rows = N; dn.w_cols = FF; dn.wtab = lm_wtab + gp.j0;
                            dn.woff = f.down_off;
                            ta = prefill::mmq::tails_of(dn, f.tail_off - f.down_off);
                            prefill::mmq::swiglu_tails(P.gu, P.hh, gp.nr, FF, d_bounds + gp.b_at, ngx, ta, cs, f.act,
                                                       f.situ_beta, f.situ_linear_beta);
                        } else {
                            prefill::mmq::swiglu(P.gu, P.hh, gp.nr, FF, il, cs, false, f.act, f.situ_beta,
                                                 f.situ_linear_beta);
                        }
                        kernels::f32_to_f16_bulk(P.hh, P.h16, gp.nr * FF, cs);
                        if (had_d) k::hadamard_rows_f16(P.h16, gp.nr, FF, had_block, had_sh, cs);
                        if (!prefill::Gemm::f16_groups(P.h16, P.dq_d, P.d_elems, out_buf, hb, ngx, N, FF, cs))
                            k::xmx_gemm_grouped(P.h16, P.dq_d, P.d_elems, out_buf, d_bounds + gp.b_at, ngx, gp.maxr, N,
                                                FF, cs);
                        if (f.tail_off != 0) {
                            prefill::mmq::scale_rows_tails(out_buf, N, N, gp.nr, d_bounds + gp.b_at, ngx, ta, cs);
                        }
                    }
                    prefill::moe_scatter_add(out_buf, d_u_tok + gp.u_at, d_u_off + gp.uo_at, d_u_rows + gp.r0,
                                             d_u_w + gp.r0, gp.nu, lm_acc, cs, N);
                    if (ovl) {
                        if (!strata::gpu::event_record(pg.used[h], cs)) {
                            err = std::string("plain prompt (layer-major): ") + strata::gpu::last_error();
                            return false;
                        }
                        pg.used_live[h] = true;
                    }
                    ++lm_groups;
                }
            }
        }
    } catch (const std::exception& e) {
        err = std::string("plain prompt (layer-major): ") + e.what();
        return false;
    }
    if (!strata::gpu::stream_sync(cs) || (pg.xs != nullptr && !strata::gpu::stream_sync(pg.xs))) {
        err = std::string("plain prompt (layer-major): ") + strata::gpu::last_error();
        return false;
    }
    pg.ready_live[0] = pg.ready_live[1] = false;
    pg.used_live[0] = pg.used_live[1] = false;
    windows_ += (n + opt_.max_t - 1) / opt_.max_t;
    mtp_h_set_ = has_mtp_ && pos + n < opt_.max_cells;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
    std::fprintf(stderr, "xestrata plain: layer-major (%s): %lld tokens in %lld super-chunk(s) of up to %lld "
                         "(sub-chunk %lld, R in %s%s), %lld expert blobs streamed (%.1f MB), %lld resident, %lld "
                         "groups; %.0f ms\n",
                 mode == PlainLmMode::Auto ? "auto" : "forced", (long long) n, (long long) lm_supers, (long long) S,
                 (long long) T_sub, r_dev ? "VRAM" : "pinned RAM",
                 lm_borrowed ? (", borrowed " + std::to_string(lm_borrow_hi - lm_borrow_lo) + " cache slots").c_str()
                             : "",
                 (long long) lm_streamed, (double) lm_bytes / 1e6, (long long) lm_resident, (long long) lm_groups, ms);
    *out = ((volatile int32_t*) h_out_)[0];
    if (logits != nullptr && !strata::gpu::copy(logits, logits_, (size_t) n_vocab_ * 4)) {
        err = "plain prompt (layer-major): reading the logits failed";
        return false;
    }
    return true;
}

}  // namespace strata::core

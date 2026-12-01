// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/image/unlimited_svg_pipeline.cpp - see include/strata/image/unlimited_svg_pipeline.hpp.
#include "strata/image/unlimited_svg_pipeline.hpp"

#include "strata/core/gpu.hpp"
#include "strata/core/plain_model.hpp"
#include "strata/core/runtime.hpp"
#include "strata/platform/env.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <vector>

namespace strata::image {

namespace gpu = strata::gpu;
using Clock = std::chrono::steady_clock;

namespace {

double seconds_since(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

void log_vram(const char* phase) {
    const char* vlog = strata::env_get("VRAM_LOG");
    if (vlog == nullptr || vlog[0] == '\0' || vlog[0] == '0') return;
    size_t free_b = 0, total_b = 0;
    gpu::mem_info(&free_b, &total_b);
    std::fprintf(stderr, "unlimited-svg: %s device_held_mib=%.2f free_mib=%.2f total_mib=%.2f\n",
                 phase,
                 static_cast<double>(gpu::device_held()) / (1024.0 * 1024.0),
                 static_cast<double>(free_b) / (1024.0 * 1024.0),
                 static_cast<double>(total_b) / (1024.0 * 1024.0));
    std::fflush(stderr);
}

}  // namespace

UnlimitedSvgNeed UnlimitedSvgPipeline::need_bytes(int max_tokens) {
    const int64_t mt = std::clamp<int64_t>(max_tokens, 64, kMaxContext - kPromptTokens);
    const int64_t cells = std::min<int64_t>(kMaxContext, kPromptTokens + mt + 16);
    // Stage 2: dense weights (0.98 GiB) + routed experts (4.62 GiB) + FP16 KV (12 * 10 * 128 * 2 * 2 B/cell = 60 KiB/cell)
    const uint64_t kv_fp16 = static_cast<uint64_t>(cells) * 12u * 10u * 128u * 4u;
    const uint64_t dense_and_scratch = 1400ull << 20;
    const uint64_t all_experts = 4730ull << 20;
    UnlimitedSvgNeed n;
    // Least: dense + INT8 KV + minimal expert cache (~3.0 GiB; fits comfortably on 8 GB GPUs).
    n.least = std::max<uint64_t>(UnlimitedSvgEncoder::need_bytes(), dense_and_scratch + kv_fp16 / 2 + (1200ull << 20));
    // Full: all 704 BF16 experts resident in VRAM + FP16 KV.
    n.full = std::max<uint64_t>(n.least, dense_and_scratch + all_experts + kv_fp16);
    return n;
}

bool UnlimitedSvgPipeline::run(const std::string& model_dir, const QiRef& img_rgba, const UnlimitedSvgRequest& req,
                               std::vector<int32_t>& out_token_ids, UnlimitedSvgTimes& times, std::string& err,
                               const std::function<void(const char*)>& stage_cb,
                               const std::function<bool(int, int)>& step_cb,
                               const std::atomic<bool>* cancel_flag,
                               bool* cancelled,
                               std::vector<float>* prefill_logits_out,
                               std::vector<float>* vis_embeds_out) {
    out_token_ids.clear();
    times = {};
    if (cancelled != nullptr) *cancelled = false;
    auto is_cancelled = [&]() -> bool {
        return cancel_flag != nullptr && cancel_flag->load(std::memory_order_relaxed);
    };

    const int max_new = std::clamp(req.max_tokens, 1, static_cast<int>(kMaxContext - kPromptTokens));

    // ---- Stage 1: DeepEncoder -> [1057, 1280] FP32 visual embeddings ----
    if (stage_cb) stage_cb("encode");
    std::vector<float> vis_embeds;
    {
        UnlimitedSvgEncoder encoder;
        if (!encoder.open(model_dir, err)) return false;
        if (!encoder.encode(img_rgba, vis_embeds, times.encode_s, err, nullptr, &times.enc_stats)) return false;
    }
    times.stage1_after_bytes = gpu::device_held();
    log_vram("stage1_released");
    if (vis_embeds_out != nullptr) *vis_embeds_out = vis_embeds;

    if (is_cancelled()) {
        if (cancelled != nullptr) *cancelled = true;
        err = "stopped";
        return false;
    }

    // ---- Stage 2: DeepseekV2 non-MLA Decoder via shared PlainModel ----
    if (stage_cb) stage_cb("decode");
    const auto t_load0 = Clock::now();
    {
        core::PlainOptions opt;
        opt.gguf = model_dir;
        opt.max_t = 1;
        opt.max_cells = std::min<int64_t>(kMaxContext, kPromptTokens + static_cast<int64_t>(max_new) + 16);
        opt.spec = 0;
        opt.batch_slots = 0;
        opt.kv_grow = 0;
        opt.kv_auto = true;
        opt.kv_int8 = false;
        opt.kv_q4 = 0;
        opt.kv_tcq = 0;
        opt.prompt_chunk = 2048;
        if (req.budget_bytes > 0) {
            opt.vram_free_mib = static_cast<int64_t>(req.budget_bytes >> 20);
        }

        auto model = std::make_unique<core::PlainModel>();
        if (!model->load(opt, err)) return false;
        if (!model->reset(err)) return false;
        times.load_s = seconds_since(t_load0);

        kernels::SamplerParams sp{};
        sp.greedy = (req.temperature <= 0.0f);
        sp.temperature = sp.greedy ? 0.0f : req.temperature;
        sp.top_p = (req.top_p > 0.0f && req.top_p <= 1.0f) ? req.top_p : 1.0f;
        sp.top_k = std::max(0, req.top_k);
        sp.min_p = 0.0f;
        sp.seed = req.seed;
        model->set_sampler(sp);

        // Deterministic prompt: [0] + [128815]*1057 + [125430, 28]
        std::vector<int32_t> prompt_ids(static_cast<size_t>(kPromptTokens), kImageTokenId);
        prompt_ids[0] = kBosTokenId;
        prompt_ids[static_cast<size_t>(kPromptTokens - 2)] = kSvgPromptTok0;
        prompt_ids[static_cast<size_t>(kPromptTokens - 1)] = kSvgPromptTok1;

        std::vector<const float*> emb_rows(static_cast<size_t>(kPromptTokens), nullptr);
        for (int64_t i = 0; i < UnlimitedSvgEncoder::kVisTokens; ++i)
            emb_rows[static_cast<size_t>(1 + i)] = vis_embeds.data() + static_cast<size_t>(i * UnlimitedSvgEncoder::kEmbedDim);
        model->set_embeddings(&emb_rows);

        float* logits_ptr = nullptr;
        if (prefill_logits_out != nullptr) {
            prefill_logits_out->assign(static_cast<size_t>(model->vocab()), 0.0f);
            logits_ptr = prefill_logits_out->data();
        }

        const auto t_pre0 = Clock::now();
        int32_t next_tok = 0;
        if (!model->prompt(prompt_ids.data(), kPromptTokens, 0, &next_tok, logits_ptr, err)) {
            if (!err.empty()) {
                model->set_embeddings(nullptr);
                model.reset();
                return false;
            }
            if (!model->forward_run(prompt_ids.data(), kPromptTokens, 0, &next_tok, logits_ptr, err)) {
                model->set_embeddings(nullptr);
                model.reset();
                return false;
            }
        }
        model->set_embeddings(nullptr);
        times.prefill_s = seconds_since(t_pre0);

        const auto t_dec0 = Clock::now();
        out_token_ids.reserve(static_cast<size_t>(std::min(max_new, 4096)));
        int64_t pos = kPromptTokens;
        for (int k = 0; k < max_new; ++k) {
            out_token_ids.push_back(next_tok);
            if (next_tok == kEosTokenId) {
                times.ended_with_eos = true;
                break;
            }
            if (is_cancelled()) {
                model.reset();
                if (cancelled != nullptr) *cancelled = true;
                err = "stopped";
                return false;
            }
            if (step_cb && (((k + 1) % 64) == 0)) {
                if (!step_cb(k + 1, max_new)) {
                    model.reset();
                    if (cancelled != nullptr) *cancelled = true;
                    err = "stopped";
                    return false;
                }
            }
            if (k + 1 >= max_new) break;
            const int32_t cur = next_tok;
            if (!model->forward(&cur, 1, pos, &next_tok, nullptr, err)) {
                model.reset();
                return false;
            }
            ++pos;
        }
        times.decode_s = seconds_since(t_dec0);
        if (step_cb) step_cb(static_cast<int>(out_token_ids.size()), max_new);
        model.reset();
    }
    times.stage2_after_bytes = gpu::device_held();
    log_vram("stage2_released");
    return true;
}

}  // namespace strata::image

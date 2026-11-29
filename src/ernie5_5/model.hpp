// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/ernie5_5/model.hpp - ERNIE 5.5 Flash Preview engine (both 素F floating-point baseline and 素Q FP8/Hadamard
// quantized path): checkpoint folder read in place (artifact/safetensors_dir.hpp, core/ernie5_5_layout.hpp), native
// FP8/BF16 resident dense weights (~10.4 GiB), shared prefill::Gemm matrix products, direct FP8/MXFP4 decode GEMV,
// compact ring HCA + BF16/FP8 (fp8_ds_mla) DSA KV/indexer caches, 3-tier routed expert cache (VRAM ExpertCache +
// DRAM cache + SSD streaming), and shared GPU sampler.
#pragma once

#include "strata/artifact/safetensors_dir.hpp"
#include "strata/core/gpu.hpp"
#include "strata/kernels/sampler.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata::ernie5_5 {

struct Options {
    std::string dir;             ///< the checkpoint folder (config.json and the *.safetensors shards)
    int64_t max_cells = 8192;    ///< the positions the caches hold (multiple of 128)
    int max_t = 512;             ///< prefill window tokens per pass (attention micro-batched internally)
    int layers = -1;             ///< run the first `layers` layers only (parity runs; -1: all 43, then the head)
    std::string dump;            ///< optional folder: per-layer streams, routes, indexer rows and logits appended
    bool fp8_quant = true;       ///< true: 素Q (fp8_ds_mla KV, Hadamard + FP8 indexer, native FP8/MXFP4 weights); false: 素F
    bool act_fp8 = false;        ///< optional simulated W8A8/W4A8 UE8M0 FP8 dynamic activation quantization (off by default)
    std::string kv_format;       ///< "", "f32", "bf16", "fp8" (empty: fp8 in 素Q, bf16 in 素F)
    int64_t vram_reserve_mib = 512;   ///< VRAM headroom left free when sizing Tier 1 ExpertCache
    int64_t expert_vram_mib = -1;     ///< -1: auto from free VRAM; 0: disable VRAM cache
    int64_t expert_ram_mib = -1;      ///< -1: auto from host RAM; 0: disable DRAM tier (pure SSD streaming)
    bool profile = false;             ///< collect per-stage GPU-synced timing and cache hit statistics
};

struct StageProfile {
    int64_t tokens = 0;
    double total_ms = 0.0;
    double idx_total_ms = 0.0;   ///< all 6 DSA layers: idx projections + RoPE/Hadamard/quant + scores + topk + dsa_ids
    double idx_scan_ms = 0.0;    ///< all 6 DSA layers: idx_scores + topk + dsa_ids only
    double attn_ms = 0.0;        ///< HCA + DSA MLA attention and projections (excluding indexer)
    double moe_ms = 0.0;         ///< routed MoE total (router + transfer + compute + combine)
    double moe_io_ms = 0.0;      ///< routed MoE host read + H2D transfer wait
    double dense_ms = 0.0;       ///< layer 0 dense FFN + shared experts + mHC + output head
    int64_t vram_hits = 0;       ///< routed expert lookups satisfied from Tier 1 VRAM cache
    int64_t dram_hits = 0;       ///< routed expert lookups satisfied from Tier 2 DRAM cache
    int64_t ssd_misses = 0;      ///< routed expert lookups read from Tier 3 SSD shards
};

struct ProfileStats {
    StageProfile prefill;
    StageProfile decode;
};

struct CacheInfo {
    int64_t vram_slots = 0;
    int64_t dram_slots = 0;
    int64_t total_experts = 0;
    bool dram_pinned = false;
    size_t resident_bytes = 0;
    size_t kv_bytes = 0;
    size_t scratch_bytes = 0;
    size_t vram_cache_bytes = 0;
    size_t dram_cache_bytes = 0;
    std::string mode_label;
    std::string kv_label;
};

class Model {
public:
    Model();
    ~Model();
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    /// Reads config.json, checks shapes, uploads native FP8/BF16 resident weights, sizes compact caches and 3-tier
    /// routed expert cache, and prepares shared prefill::Gemm.
    bool load(const Options& opt, std::string& err);
    /// Tokens [0, T) at positions pos .. pos + T - 1 (T <= max_t; pos the previous window's end, 0 after reset):
    /// with `logits` (n_vocab floats, host), copies logits of the last token (multimax applied) to `logits`.
    bool forward(const int32_t* tokens, int T, int64_t pos, float* logits, std::string& err);
    /// Same forward pass, keeping the last token's logits on the device (for GPU sampling via sample_last).
    bool forward_dev(const int32_t* tokens, int T, int64_t pos, bool want_logits, std::string& err);
    /// Samples the next token directly on GPU from the last forward_dev(..., true) logits using shared sample_tokens.
    /// `history_host` is an optional HOST array of up to kPenaltyWindowCap recent token ids (nullptr when unused).
    bool sample_last(const kernels::SamplerParams& sp, const int32_t* history_host, int history_len, int32_t& token_out,
                     std::string& err);
    /// Device pointer to the last token's [vocab()] logits (valid after forward / forward_dev with want_logits=true).
    const float* logits_dev() const;

    void reset();
    int64_t pos() const { return pos_; }
    int64_t vocab() const;
    int64_t max_cells() const { return opt_.max_cells; }
    int max_t() const { return opt_.max_t; }
    const ProfileStats& profile_stats() const;
    void reset_profile();
    CacheInfo cache_info() const;

private:
    struct Impl;
    std::unique_ptr<Impl> m_;
    Options opt_;
    int64_t pos_ = 0;
};

/// Whether `dir` is a folder whose config.json names ERNIE 5.5's model type (`ernie5_5_moe`).
bool is_ernie5_5_dir(const std::string& dir);

}  // namespace strata::ernie5_5

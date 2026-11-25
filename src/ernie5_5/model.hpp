// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/ernie5_5/model.hpp - ERNIE 5.5 Flash Preview's floating-point base path (the plan's 素F): its checkpoint folder
// read in place (artifact/safetensors_dir.hpp, the names from core/ernie5_5_layout.hpp), every weight decoded exactly
// (FP8 E4M3 times its block scale and MXFP4 to BF16: both exact in BF16), the activations, caches and indexer in FP32.
//
// A window of T tokens goes through the 43 layers as vLLM 0.32.0 and vLLM-ERNIE compute them (the data folder's
// ERNIE-IMPL2 ARITH-2.md): the four mHC streams (glm5_hc_pre in ERNIE's RMS form, glm5_hc_post), 37 HCA layers (the
// window's 128 raw rows and the compressed blocks, the gate, VHA, the grouped output), 6 MLA layers with the DSA
// indexer (kv_b absorbed into the query, the token-level top-2048 and the window), the dense FFN of layer 0 and 42
// latent MoE layers (the split-feature router, the shared expert, the routed experts in the 2048-wide latent), then
// the learned stream contraction, the norm, lm_head and multimax.
//
// Where it sits: the dense weights stay on the device as BF16 (decoded once at load, ~16 GiB); a routed expert's MXFP4
// bytes are copied from the file's pages each time a window routes a token to it and decoded on the device into BF16
// (no expert cache yet); every product is the shared BF16-weight, FP32-activation matrix-vector kernel
// (bf16_gemv.hpp), eight rows at a time.  The caches are FP32 and sized for `max_cells` positions.  Speed is not this
// path's aim: correctness first, the plan's later stages put the experts in tiers and the products in the FP8 form.
#pragma once

#include "strata/artifact/safetensors_dir.hpp"
#include "strata/core/gpu.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata::ernie5_5 {

struct Options {
    std::string dir;           ///< the checkpoint folder (config.json and the *.safetensors shards)
    int64_t max_cells = 8192;  ///< the positions the caches hold
    int max_t = 128;           ///< the tokens of a window
    int layers = -1;           ///< run the first `layers` layers only (the parity runs; -1: all 43, then the head)
    std::string dump;          ///< a folder: each layer's streams, routes and indexer rows appended window by window
};

class Model {
public:
    Model();
    ~Model();
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    /// Reads config.json, checks the shapes, uploads the dense weights and sizes the caches and the window's buffers.
    bool load(const Options& opt, std::string& err);
    /// Tokens [0, T) at positions pos .. pos + T - 1 (T <= max_t; pos the previous window's end, 0 after reset):
    /// with `logits` (n_vocab floats, host), the logits after the last of them (multimax applied).
    bool forward(const int32_t* tokens, int T, int64_t pos, float* logits, std::string& err);
    void reset() { pos_ = 0; }
    int64_t vocab() const;
    int64_t max_cells() const { return opt_.max_cells; }
    int max_t() const { return opt_.max_t; }

private:
    struct Impl;
    std::unique_ptr<Impl> m_;
    Options opt_;
    int64_t pos_ = 0;
};

/// Whether `dir` is a folder whose config.json names ERNIE 5.5's model type (`ernie5_5_moe`).
bool is_ernie5_5_dir(const std::string& dir);

}  // namespace strata::ernie5_5

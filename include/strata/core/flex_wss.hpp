// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/core/flex_wss.hpp - Norm-layer Weight-Space Sampling (WSS) and Failure Logit Extrapolation (FLEx).
//
// WSS perturbs residual-stream and output RMSNorm/LayerNorm weights in device memory with deterministic Gaussian
// noise seeded per attempt and restores exact original bytes when scale returns to 0.  FLEx extrapolates logits
// away from a negative/failed trajectory under a plausibility cutoff before applying standard sampling constraints.
#pragma once

#include "strata/kernels/sampler.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::core {

/// Manages in-place Gaussian perturbation and exact byte restoration of normalization gamma vectors across one or
/// more GPU devices (Intel Level Zero, NVIDIA CUDA, AMD HIP via unified strata::gpu).
class NormWssManager {
public:
    enum class NormFormat : int { F32 = 0, BF16 = 1 };

    NormWssManager() = default;

    /// Returns true if a tensor name belongs to a residual/output norm safe for WSS perturbation.
    /// Excludes Q/K head norms, QSA/DSA indexer norms, GDN/SSM group norms, biases, gated-norm projections, and MTP
    /// drafter norms unless XESTRATA_WSS_ALL_NORMS=1.
    static bool should_perturb_norm_name(const std::string& name);

    /// Resolves a requested scale (`0`: off, `< 0`: auto depth-scaled, `> 0`: clamped `[0, 0.5]`).
    static float resolve_scale(float req_scale, int64_t n_layers);

    /// Registers a device normalization weight vector. Deduplicates by `(device, dev_ptr)`.
    void register_norm(int device, const std::string& name, void* dev_ptr, size_t n_elem, NormFormat fmt,
                       bool zero_centered = false, bool bypass_name_filter = false);

    size_t count() const { return entries_.size(); }
    bool active() const { return active_ || dirty_ || corrupted_; }
    bool corrupted() const { return corrupted_; }
    float active_scale() const { return cur_scale_; }
    uint64_t active_seed() const { return cur_seed_; }
    /// True when device norm weights already match `(req_scale, seed)` cleanly (neither dirty nor corrupted).
    bool matches(float req_scale, uint64_t seed, int64_t n_layers) const;

    /// Applies perturbation for `(req_scale, seed)` or restores exact original bytes when resolved scale == 0.
    /// Sets `*changed` to true if any device weights were modified.
    bool apply(float req_scale, uint64_t seed, int64_t n_layers, bool* changed, std::string& err);

    /// Restores exact original bytes if currently perturbed.
    bool restore(bool* changed, std::string& err) { return apply(0.0f, 0, 1, changed, err); }

private:
    struct Entry {
        int device = 0;
        std::string name;
        void* dev_ptr = nullptr;
        size_t n_elem = 0;
        NormFormat fmt = NormFormat::F32;
        bool zero_centered = false;
        std::vector<uint8_t> orig_bytes;
    };

    std::vector<Entry> entries_;
    bool active_ = false;
    bool dirty_ = false;
    bool corrupted_ = false;
    float cur_scale_ = 0.0f;
    uint64_t cur_seed_ = 0;
};

/// Combines positive and negative logits via Failure Logit Extrapolation (FLEx) with plausibility threshold `alpha`,
/// applies optional host-side logit bias, repetition/frequency/presence penalties, and allowed bitmask, and selects
/// one token according to `sp`.
///
/// For tokens with `z_pos[v] >= max_w z_pos[w] + ln(flex_alpha)`:
///     z[v] = (1 + flex_lambda) * z_pos[v] - flex_lambda * z_neg[v]
/// Otherwise `z[v] = z_pos[v]` so implausible tokens are never amplified by negative logits.
int32_t flex_combine_and_sample(const float* z_pos, const float* z_neg, int n_vocab, float flex_lambda,
                                float flex_alpha, const float* logit_bias, const uint32_t* allowed_mask,
                                const int32_t* hist, int n_hist, const strata::kernels::SamplerParams& sp,
                                uint64_t rng_step, float* z_out = nullptr);

}  // namespace strata::core

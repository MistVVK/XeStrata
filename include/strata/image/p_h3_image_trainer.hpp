// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/image/p_h3_image_trainer.hpp - P-H3-Image LoRA trainer built on shared `train::Trainer`:
// supports `w4a8`, `int8_convrot`, and `bf16` base checkpoints, 1-matrix on-demand `dgrad_scratch`, live frozen
// assistant LoRA (`--assistant-lora`), `schedule_shift(12.0)`, `t = 1 - sigma`, `-v_pred` sign flip, audio 4-row
// loss masking, `recompute_mlp` + QKV banding (band=1024), and `token_refiner` default frozen / `--train-refiner`.
#pragma once

#include "strata/image/mf_trainer.hpp"
#include "strata/image/train_loop.hpp"
#include "strata/image/train_trainer.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace strata::image {

class PH3ImageTrainer {
public:
    PH3ImageTrainer();
    ~PH3ImageTrainer();
    PH3ImageTrainer(const PH3ImageTrainer&) = delete;
    PH3ImageTrainer& operator=(const PH3ImageTrainer&) = delete;

    /// Open `dit` (`w4a8`, `int8_convrot`, or `bf16` safetensors), bind trainable LoRAs of `rank` (alpha = rank)
    /// matching `targets`, optionally load frozen `assistant_lora` (e.g. `p_h3_image_training_adapter_v1.safetensors`),
    /// and optionally enable training on `token_refiner.blocks.{0,1}` (`train_refiner`).
    bool open(const std::string& dit, int64_t rank, const train::Targets& targets, uint64_t seed, void* stream,
              std::string& err, const std::string& assistant_lora = "", bool train_refiner = false);

    train::Trainer& base();

    /// Cached text feature width (`5120`, output of `PH3ImageTextEncoder` before `condition_proj` + `token_refiner`).
    int64_t text_cols() const;

    /// One micro-step at `sigma` (`t = 1 - sigma`): `x0` is patchified video latent `[tokens][96]`, `eps` is Gaussian
    /// noise `[tokens][96]`.  Appends 4 stereo audio noise rows masked out of the loss, computes `-v_pred` flow loss
    /// scaled by `weight`, and runs backward when `backward` is true.
    float step(const MfTrainSample& smp, const std::vector<float>& x0, const std::vector<float>& eps, float sigma,
               float weight, bool backward);

    /// Clipped AdamW update (norm before clipping).
    double adamw(const train::AdamW& o);

    /// Save trainable LoRA weights in ComfyUI/ai-toolkit safetensors format (`diffusion_model.blocks.{b}.*`, BF16).
    void save(const std::string& path, const std::vector<std::pair<std::string, std::string>>& meta) const;

private:
    struct Impl;
    std::unique_ptr<Impl> m_;
};

}  // namespace strata::image

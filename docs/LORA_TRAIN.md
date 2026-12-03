<!--
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later
-->
# Image LoRA Training

English | [日本語](LORA_TRAIN.ja.md)

XeStrata trains LoRA, DoRA, and LoKr adapters for image models from the browser, chat, API, or CLI.
Training participates in the server's VRAM ledger (`serve/vram_ledger.py`), dynamically shrinking or pausing so chat and
image generation always take priority.

> **Contents:** [Supported models](#supported-models) · [Browser workflow and API](#browser-workflow-and-api) ·
> [File format and compatibility](#file-format-and-compatibility) ·
> [The latent and text-embedding disk caches](#the-latent-and-text-embedding-disk-caches) ·
> [VRAM budgeting and sharing](#vram-budgeting-and-sharing)

## Supported models

Four base model families are supported (adapters trained on a base also work on its distilled variant). Fetch training
base weights with `xestrata --setup --images <model> --image-lora-training` (or the matching GUI option).

| Model | Training base | VAE | Text encoder | Target linear layers |
| --- | --- | --- | --- | ---: |
| **Mage-Flow** | `mage-flow` (RL, 12 blocks) | Mage-VAE (32ch, 1/8) | Qwen3-VL-4B | 168 (12 x 14) |
| **MageTrail** | `magetrail` (12 blocks, excluding low-rank mod) | FLUX.2-klein-4B VAE | Qwen3-VL-4B | 144 (12 x 12) |
| **MOSS-Image** | `moss-image-sft` (42 blocks, excluding `layers.22`) | FLUX.2-style (32ch, 1/8) | Qwen3.5-9B | 246 (41 x 6) |
| **Qwen-Image-2.1** | `qwen-image-base` (F16, 32 blocks) | Qwen-Image-2.1 VAE (16ch, 1/8) | Qwen3-VL-8B | 224 (32 x 7) |

- Selecting a distilled model (Qwen-Image-2.1 Turbo, Mage-Flow Turbo, MOSS-Image 4-step, Anima Turbo) automatically
  trains against its base model; the resulting LoRA works on the distilled model too.
- Default targets are linear layers inside DiT blocks (input/output projections, shared modulations, and text encoders
  are excluded).

## Browser workflow and API

1. Open **"Train LoRA..."** from the **Images** tab, or ask in chat (triggers skill `lora-train` -> tool `train_lora`).
1. **Dataset setup:** upload up to 200 images (32 MiB per image, 2 GiB total), choose kind (`character`, `style`,
   `other`), name, trigger word (a short nonce token that does not shift the base model), and target model.
1. **Auto-captioning:** a vision-capable chat model generates captions (`tools/image/lora_caption.py`), which you can
   edit before starting.
1. **Training and checkpoint selection:** jobs run one at a time under `<data>/lora-jobs/<id>/` through preprocessing ->
   training -> fixed-seed sample generation -> checkpoint selection. Registering a checkpoint copies it to
   `models/loras/` for immediate use.
1. **Resuming and extending:** finished jobs save `state.bin` (weights, optimizer, RNG state) so you can raise max steps
   and continue training; interrupted jobs resume from the last unfinished stage.

### Key parameters and API

- **Defaults:** max resolution `512` / `768` / `1024` (default `1024`), `rank` 1-256 (default 16, `alpha = rank`),
  `caption_dropout` default `0`. Qwen-Image-2.1 character training defaults to layers 8-15 and 1500 steps (leave layers
  empty for full-layer style transfer).
- **API endpoints:** `GET /v1/lora/models` (trainable bases), `POST /v1/lora/jobs` / `GET /v1/lora/jobs/<id>` (create
  and inspect), `POST .../images` / `PUT .../captions` / `POST .../caption` (images and captions), and
  `POST .../start` / `cancel` / `resume` / `register` / `DELETE .../versions/<step>` (lifecycle and registration).

## File format and compatibility

Each adapter is saved as one `.safetensors` file using F32 dot-format keys (`diffusion_model.<target>.<role>`):

| Method | Keys | Notes |
| --- | --- | --- |
| **LoRA** | `lora_A.weight`, `lora_B.weight`, `alpha` | Delta `(alpha / rank) * B @ A`; default `alpha = rank` |
| **DoRA** | LoRA keys + `dora_scale` (`[out]`) | PEFT-compatible row-norm scaling (`eps = 1.1920929e-07`); FP16 base only |
| **LoKr** | `lokr_w1`, `lokr_w2_a`, `lokr_w2_b`, `alpha` | Factored sd-scripts layout (no full-matrix or Tucker cores) |

- **Qwen-Image-2.1 MLP:** saved split as `img_mlp.gate_layer` and `img_mlp.proj` for `diffusers` compatibility
  (MOSS-Image keeps fused `proj.ffn_up_gate`).
- **External loaders:** `diffusers`'s Qwen-Image dot-format loader ignores `.alpha`, so keeping `alpha = rank` ensures
  identical strength. External sd-scripts `lora_unet_` files are also supported at inference time.

## The latent and text-embedding disk caches

- **Aspect-ratio buckets:** input images are grouped into buckets aligned to 16 pixels (`SIZE_STEP = 16`).
- **Disk caches:** preprocessing (`mf_pre.py` / `mf_pre_export.py`) writes VAE latents and text-encoder embeddings to
  disk so the trainer does not keep the VAE or text encoder in VRAM. Resuming a job skips preprocessing when caches are
  already present.
- **Captioning:** put the trigger word first, describe variable elements (pose, background, clothing), and leave fixed
  subject identity to the trigger word.

## VRAM budgeting and sharing

Training runs at the **lowest priority on the server**:

- **Dynamic budgets:** `serve/train_budget.py` computes a VRAM budget (MiB) from device reports and measured bandwidth
  and passes it via control files (`--vram-budget` / `--vram-control`).
- **Yielding to chat and images:** while chat is active, training runs within leftover VRAM; when an image job arrives,
  training shrinks or pauses at a step boundary so the image job proceeds immediately, then expands again once the GPU
  is idle.

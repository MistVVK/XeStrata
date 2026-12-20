<!--
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later
-->
# Images, Video, and Tools (`xestrata-image`)

English | [日本語](IMAGE.ja.md)

XeStrata runs image generation, editing, upscaling, restoration, masking, background removal, SVG vectorization, and
video processing on the same PC and server as the text model.
Its dedicated engine `xestrata-image` shares the SYCL kernels of the text engine across Intel, AMD, and NVIDIA GPUs.
An **`image-only`** mode runs images, tools, and video without installing a text model.

> **Contents:** [Supported models](#supported-models) · [Setup and options](#setup-and-options) ·
> [Web UI, chat, and skills](#web-ui-chat-and-skills) · [API](#api) · [Video and the five tools](#video-and-the-five-tools) ·
> [LoRA (inference)](#lora-inference) · [Sharing the GPU's memory](#sharing-the-gpus-memory) ·
> [When something goes wrong](#when-something-goes-wrong) · [Licenses](#licenses)

## Supported models

| `--images` | Model | Steps | Notes |
| --- | --- | ---: | --- |
| `qwen-image-turbo` (default) | [Qwen-Image-2.1-Turbo](https://huggingface.co/unsloth/Qwen-Image-2.1-Turbo-GGUF) | 8 | Everyday generation and editing (up to 10 refs, transparency) |
| `qwen-image-base` | [Qwen-Image-2.1](https://huggingface.co/unsloth/Qwen-Image-2.1-GGUF) | 40 | Base model (~5x slower than Turbo) |
| `mage-flow-turbo` | [Mage-Flow-Turbo](https://huggingface.co/Comfy-Org/Mage-Flow) | 4 | Fastest 4B model for smaller RAM / VRAM |
| `mage-flow` / `mage-flow-base` | [Mage-Flow](https://huggingface.co/Comfy-Org/Mage-Flow) | 20 / 30 (CFG) | RL-tuned for prompt following and text / base (up to 3 edit refs) |
| `magetrail` | [MageTrail](https://huggingface.co/RicemanT/MageTrail) | 30 (CFG) | Danbooru / e621 fine-tune (img2img & mask; no multi-ref edit) |
| `hunyuan-image-3-distil` | [HunyuanImage 3.0 Instruct-Distil](https://huggingface.co/tencent/HunyuanImage-3.0-Instruct-Distil) | 8 | 80B MoE (w4a8 ~52.8 GB / int8 ~87.7 GB); high detail, 3 refs, `image_size="auto"` |
| `moss-image-sft` / `base` / `sft-4-step` | [MOSS-Image](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT) | 50 (CFG) / 4-8 | 5B model; strong text, `layout`, `enhance`, up to 4 edit refs |
| `anima-base` / `aesthetic` / `turbo` / `2.9b` / `anima:<name>` | [Anima](https://huggingface.co/circlestone-labs/Anima) | 30 (CFG) / 10 | 2B (2.9B) anime model; `(word:weight)` emphasis, custom `models/anima/` |
| `p-h3-image` | **P-H3-Image** (PrunaAI P-Image-OSS pruned 20.15B) | 8 | 50L DiT + 36L tiled ViT VAE; Qwen3.5-9B prompt upsampler (Mode C ON), up to 8 refs, 8 MP (2912x2912), skill `p-h3-image` |
| `nemotron-labs-image-30b` | [Nemotron-Labs-Image-30B-A3B](https://huggingface.co/nvidia/Nemotron-Labs-Image-30B-A3B) | autoregressive | NVIDIA 30B-A3B Mamba-2/MoE + L24SQ decoder; **English-only, text-to-image only** (no edit/mask/LoRA), **non-commercial license**, skill `nemotron-labs-image` |

- **`-uncensored`:** appending `-uncensored` (e.g., `qwen-image-turbo-uncensored`, `mage-flow-turbo-uncensored`,
  `moss-image-sft-uncensored`) swaps the text encoder for an uncensored variant (interactive setup defaults to the
  three `-uncensored` variants of Mage-Flow-Turbo, Qwen-Image-2.1-Turbo, and MOSS-Image).
- **Memory and auto-sizing:** image models use 8-20 GB RAM beyond the text model (52-87 GB for HunyuanImage 3.0). When
  RAM is tight, setup steps down the text encoder or quantization (`Q8_0` -> `Q6_K` -> `Q4_K_M`, `int8` -> `w4a8`),
  unless `--image-ssd-offload on` is set. Layers that do not fit in VRAM stream from RAM.
- **Image attention backends:** Intel uses oneDNN, AMD uses AOTriton, NVIDIA uses cuDNN (when installed), falling back
  to XeStrata's own kernels elsewhere.

## Setup and options

```bash
# Install multiple models (first is default)
xestrata --setup --images qwen-image-turbo:Q8_0,mage-flow-turbo,p-h3-image
# Add models later (also available in the GUI under "Images ...")
xestrata images --config ~/.config/xestrata/xestrata-<model>.json
# Disable image models
xestrata --setup --images no
```

### Setup options

| Option | Default | Meaning |
| --- | --- | --- |
| `--images <models\|no>` | — | Image models to install (`:<quant>` sets per-model quantization) |
| `--image-quant` | `Q8_0` (`w4a8` for HunyuanImage 3.0) | Quantization for Qwen-Image-2.1 (`Q8_0`/`Q6_K`/`Q4_K_M`) or HunyuanImage 3.0 (`w4a8`/`int8`) |
| `--image-ssd-offload on\|off` | `off` | Keep chosen size and stream from SSD when RAM is short |
| `--image-dit-q8 auto\|on\|off` | `auto` | 8-bit DiT quantization for Mage-Flow / MOSS-Image / Anima |
| `--image-dit-keep on\|off` | `on` | Keep inactive Mage-Flow DiT in RAM |
| `--image-gpu-policy auto\|keep\|shrink\|unload` | `auto` | How to handle the text model when sharing a GPU |
| `--image-gpu auto\|same\|<PCI>` | `auto` | GPU used for image jobs |
| `--image-lora-training` | `off` | Also fetch base weights needed for LoRA training ([LORA_TRAIN](LORA_TRAIN.md)) |

### Main config JSON keys (`"images"`)

| Key | Default | Meaning |
| --- | --- | --- |
| `max_n` / `max_side` | `16` / `2048` | Max images per request / max edge in pixels |
| `budget_s` / `timeout_s` | `600` / `3600` | Estimated request time budget / job timeout in seconds |
| `silence_s` / `daemon_idle_s` | `900` / `1800` | Hang-detection silence timeout / idle daemon shutdown |
| `reload` | `lazy` | When to reload text model after `unload` (`lazy` / `eager`) |
| `crop_edit` / `lora_bake` | `true` / `true` | Crop-and-paste mask editing / bake LoRAs into weights |
| `lora_dir` | `<data>/models/loras` | Shared LoRA directory |

## Web UI, chat, and skills

- **Web UI:** use the **Images**, **Tools**, and **Video** tabs at `http://127.0.0.1:8095`. On multi-GPU systems, you
  can pick the target GPU per request directly in the UI.
- **Chat tools:** chat can call `generate_image`, `edit_image`, and the image tools automatically.
- **Skills (`GET /v1/skills`):** built-in skills (`p-h3-image`, `nemotron-labs-image`, `vectorize-image`,
  `hunyuan-image-3`, `moss-image`, `anima`, `booru`, `edit-image`, `lora-train`, etc.) are readable via `load_skill` in
  chat or `GET /v1/skills/<name>` from external callers.

## API

Provides vLLM-Omni / OpenAI-compatible endpoints using the server's shared `api_key`.

| Endpoint | Purpose |
| --- | --- |
| `POST /v1/images/generations` | Text-to-image (`model`, `prompt`, `size`, `n`, `steps`, `seed`, `loras`, `control`, `output_format`, `gpu`) |
| `POST /v1/images/edits` | Multi-reference edit, img2img, masked inpainting (`image[]`, `mask`, `strength`, `crop_edit`) |
| `POST /v1/images/upscale` | Upscaling (SeedVR2 7B / 7B sharp / 3B, RealESRGAN x4plus) |
| `POST /v1/images/segmentations` | Text-prompted mask generation (SAM 3.1 / Florence-2) |
| `POST /v1/images/remove-background` | Background removal (7 BiRefNet variants) |
| `POST /v1/images/controls` | Control maps (depth, pose, HED, lineart, M-LSD, normal, segmentation) |
| `POST /v1/images/vectorize` | Raster-to-editable-SVG vectorization (**Unlimited-SVG**) |
| `POST /v1/videos` / `POST /v1/videos/sync` | Video upscaling (async job / sync) |
| `POST /v1/videos/segmentations` | Video object tracking and segmentation (SAM 3.1) |
| `GET /v1/skills` / `GET /v1/skills/<name>` | List or fetch built-in skills |

- `output_format` supports `png` (default), `jpeg`, `webp`, and `jxl` (when `cjxl` / `djxl` are installed).

## Video and the five tools

The **Tools** tab provides five tools (also exposed to chat and API):

1. **Upscale:** SeedVR2 (7B / 7B sharp / 3B) and RealESRGAN x4plus.
1. **Fix (ADetailer):** YOLOv8 detectors (face, hand, person) crop and refine detected regions.
1. **Mask (Segmentation):** SAM 3.1 (downloaded after license acceptance) or Florence-2.
1. **Remove Background:** BiRefNet (7 variants).
1. **Vectorize (SVG):** **Unlimited-SVG** (MIT) converts raster images to editable SVG.

The **Video** tab runs SeedVR2 video upscaling and SAM 3.1 video object tracking.

## LoRA (inference)

- Place `.safetensors` adapters in `lora_dir` (default `<data>/models/loras/`); each model lists compatible files.
- Apply up to 4 adapters via `loras` in the API or prompt tags. Supports standard LoRA, DoRA, and LoKr, baking plain
  LoRAs into DiT weights (`lora_bake: true`) where possible for zero per-step overhead.
- See **[docs/LORA_TRAIN.md](LORA_TRAIN.md)** for browser and API LoRA training.

## Sharing the GPU's memory

- **Separate free GPU (`SEPARATE_FREE`, `--image-gpu auto`):** assigns image jobs to an unused discrete GPU with no
  lease handshake required, keeping chat and image generation fully parallel. When the secondary card acts as an
  elastic standby replica (`ElasticPoolEngine`, `STANDBY_FREE` / `REPLICA_OPEN`), `CardLeaseManager` v2 drains and
  evicts only that standby replica before handing the card to `xestrata-image` (`REPLICA_LOANED`), then returns it to
  `STANDBY_FREE` afterward with zero restarts on the primary text engine (`E0`).
- **Separate helper GPU (`SEPARATE_HELPER`, `--split-roles auto-elastic`):** when GPU 2 runs a verified helper cache
  for the text model, `CardLeaseManager` closes it with checked `HELPER off` (`<30 ms` internal target), runs the image
  job while chat continues on GPU 0 + CPU, and schedules reopen 2.0 s after the last active lease token returns.
- **Same GPU or Split stage (`SHARED_STAGE`, `--image-gpu-policy`):** serializes with the text engine; if a topology
  check or helper release cannot be confirmed, the card enters `Isolated` fail-closed mode until resync.

| Policy | Behavior |
| --- | --- |
| `keep` | Keep text model in place; load as many image layers as fit in ledger-verified free VRAM + reusable cache and stream the rest from RAM |
| `shrink` | Single-GPU `--vram-elastic` only: temporarily shrink text-model VRAM and restore afterward (not used on multi-GPU Split stages or runtimes that cannot return VRAM, such as ROCm 7.x) |
| `unload` | Save chat state, unload text engine when recoverable, reload on next request (`lazy`) or immediately (`eager`), keeping experts in memfd / pagefile for fast reload |
| `auto` (default) | `keep` if all layers fit -> `shrink` on single-GPU elastic -> streaming `keep` if minimum fits -> `unload` |

## When something goes wrong

| Message / symptom | Cause and fix |
| --- | --- |
| `images_not_set_up` (404) | Image models not configured; run `xestrata --setup --images <model>` |
| `this image needs at least X GiB of VRAM` (400) | Insufficient VRAM; lower resolution or reference image count |
| `the VRAM budget ... is below the weights that always stay` (400) | HunyuanImage 3.0's always-resident weights (~10 GB) do not fit on this GPU |
| `the image engine did not start` / `ended` | Check `out_dir/xestrata-image.log`; 900s silence triggers automatic hang recovery |
| `faster with NVIDIA's ... cuDNN` | cuDNN missing on NVIDIA (running XeStrata kernels); install via the printed command for speed |
| `lora_rejected` (400) | Unsupported adapter format or conflicting keys; check the key named in the error |

## Licenses

Model weights carry their upstream licenses (XeStrata does not bundle weights; setup and the server fetch them with
SHA-256 verification):

- **Qwen-Image-2.1 / Fun ControlNet Union:** Qwen Research License (non-free; review before commercial use)
- **Mage-Flow / MageTrail:** MIT (MageTrail uses Apache-2.0 FLUX.2-klein-4B Flux2 VAE)
- **HunyuanImage 3.0:** Tencent Hunyuan Community License Agreement (excludes EU, UK, South Korea)
- **MOSS-Image / 4-step LoRA / control LoRAs:** Apache-2.0 (single-file edit LoRA carries GPL-3.0 notice)
- **Anima:** CircleStone Labs non-commercial license + NVIDIA Open Model License (non-commercial)
- **P-H3-Image:** subject to PrunaAI's upstream model license
- **Nemotron-Labs-Image-30B-A3B:** **NVIDIA Non-Commercial Research License** (non-commercial, English-only)
- **Unlimited-SVG / Florence-2 / BiRefNet / CLIP tokenizer:** MIT
- **SeedVR2 / Depth Anything V2 Small / DWPose / YOLOX-L / HED / M-LSD:** Apache-2.0
- **RealESRGAN x4plus:** BSD-3-Clause
- **YOLOv8 adetailer detectors:** published as Apache-2.0, trained with Ultralytics YOLOv8 (AGPL-3.0 notice embedded)
- **SAM 3.1:** Meta SAM License (non-open-source; fetched only after user acceptance)
- **BAE (ScanNet) / UniFormer (ADE20K):** MIT card (ScanNet terms restrict dataset derivatives to non-commercial use)

<!--
SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
-->
# Models and How to Choose

English | [日本語](MODELS.ja.md)

A catalog of all models managed by `xestrata --setup`, their automatic recommendation order, and memory guidelines.
**If unsure, press Enter at `xestrata --setup`'s prompts.**

## Recommendation order and prompts

1. **Multi-GPU systems (2+ GPUs where it fits):** **SC117 Swift** (`IQ3_S`, else `IQ3_XXS`) is offered first.
1. **Standard systems:** setup recommends the first family that fits your PC in this order (families whose Hugging Face
   repository returns 401 are skipped automatically):
   1. **Sync** (XS / S / M)
   1. **Qwen3.8-27B YASAKANI Loop QSA** (`qwen38-yasakani-loop-qsa`)
   1. **SenseNova-Loop-9B (QSA)**
   1. **Qwen3.5-2B** (also runs CPU-only)
1. **Manual-selection only (not offered by default):** Signal-2-Flash-Next, ERNIE-5.5, GigaChat 4 37B-A4B, Edge0,
   Usuzumi-Inkling-2-Mini-A2.5B (v2), and Suzume-1Bv0 (Original / SFT).

- **Three badges:** setup labels entries with **`[Vision]`**, **`[Text only]`**, or **`[Image only / No LLM]`**. The
  **`image-only`** mode runs image generation, tools, and video without installing a text model.
- **Add-ons ON by default:** where supported, QSA, Loop, LLKV, refusal-direction removal (`--refusal-removal`), and
  Twindex (`.twx`) auto-tuning are enabled automatically. A 4-layer guard prevents double application of `cvec` on
  already-uncensored models.
- **Size selection:** setup prompts in the order model -> variant -> source -> size. For GSQ-RCO builds, it prefers
  `IQ3_S`, then `IQ3_XXS`, else the highest quality that fits (`UD-IQ4_XS` on Ryzen AI Max with 80 GB+ RAM).
- **Adding models and local GGUFs:** run `xestrata --setup` again to add another model, or
  `xestrata --setup --gguf <file> --name <name>` for local GGUFs
  ([DETAILS](DETAILS.md#local-ggufs-and-low-ram-mode)).

## Qwen3.8-Flash-Next (125B MoE)

Experts live in RAM and compute is split across GPU, CPU, and SSD ([how it works](../README.md#how-it-works)). Sizes
are in GB (GiB for Sync).

| Variant | Size | Download | RAM guideline | Notes |
| --- | --- | ---: | ---: | --- |
| Original / Swift 1.5 | **Q2_0** | 66 GB | 48 GB | Fastest, good quality |
| Original / Swift 1.5 | **IQ2_XS** | 68 GB | 48 GB | Near Q2_0 speed, slightly better quality |
| Original / Swift 1.5 | **IQ3_XXS** | 76 GB | 60 GB | Strong balance, very good quality |
| Original / Swift 1.5 | **IQ3_S** | 84 GB | 62 GB | Matches original model quality |
| Coder | **IQ1_M** | 58 GB | 32 GB | Fast for code, weaker outside code |
| Signal-2 (Gyro) | **S** | 59.5 GB | 36 GB (38 GB total) | Manual-only, vision support (TQK6/7) |
| Sync | **Sync-XS / S / M** | 58 / 62 / 68 GB | 24 / 32 / 48 GiB | Mixed-bit `bih3` packs; #1 default recommendation |
| Gyro | **Gyro-S / M / L** | 58 / 92 / 108 GB | 36 / 43 / 59 GB | Uses VRAM to cover RAM shortfall |
| Gyro-Coder | **Coder / Coder-L** | 76 / 84 GB | 26 / 35 GB | Code-focused Gyro quantizations |
| Unsloth | **UD-Q2_0 to UD-Q3_K_XL** | 71-90 GB | 48 GB | Dynamic v3.1; slower below 61-80 GB RAM |
| Unsloth | **UD-IQ4_XS** | 94 GB | 48 GB | Slower below 84 GB RAM; higher quality than IQ3_S |
| Unsloth (experimental) | **UD-Q4_K_XL to Q8_0** | 111-188 GB | 48-136 GB | For high-RAM systems |
| AtomicChat | **AD-4.27bpw / AD-5.00bpw** | 94 / 110 GB | 61 GB | Similar speed/quality to IQ3_S (AD-3.84bpw unsupported) |

- **Main sources:** [ISTA-DASLab (Original / Coder)](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF),
  [UkisAI (Swift 1.5)](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF),
  [hiruhiru2005 / sync-strata (Sync)](https://huggingface.co/sync-strata/Sync-M),
  [agentionai (Signal-2 / Gyro)](https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF),
  [Unsloth](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF),
  [AtomicChat](https://huggingface.co/AtomicChat/Qwen3.8-Flash-Next-GGUF).
- **Pre-abliterated variants:** [SC117 (Swift 1.5 / Original)](https://huggingface.co/SC117/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF)
  and [huihui-ai](https://huggingface.co/huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated-GGUF) have refusal removal
  baked into weights, so `cvec` is automatically suppressed.
- **Auto-fetched auxiliary files:** non-abliterated families automatically fetch
  [MistVVK/Qwen3.8-Flash-Next-Refusal-Removal](https://huggingface.co/MistVVK/Qwen3.8-Flash-Next-Refusal-Removal)
  (`cvec`) and [MistVVK/Qwen3.8-Flash-Next-Twindex](https://huggingface.co/MistVVK/Qwen3.8-Flash-Next-Twindex)
  (`.twx`) with SHA-256 verification.

## Qwen3.8-27B (Original, QSA, Looped, Looped + QSA)

Qwen's 27B dense model (64 layers: 48 GatedDeltaNet + 16 full attention, 256K context, **`[Vision]`**, Apache-2.0).
Under `qwen3.8-27b` in `xestrata --setup`, choose from **4 sources** (YASAKANI `.yskn`, IQR-V4 `.rad` v2, Unsloth GGUF,
ConceptCountry GGUF) x **4 variants** (`original`, `qsa`, `loop`, `loop-qsa`), sharing the same base weights without
duplicate downloads. **YASAKANI Loop QSA** is the #2 default recommendation.

| Variant | Layout | Extra files | Notes |
| --- | --- | --- | --- |
| **original** | Standard 64-layer dense | none | Baseline (supports MTP / DFlash 2 drafters) |
| **qsa** | QSA on all 16 full-attention layers | `qsa-indexers.safetensors` (~210 MB) | Accelerates long-context prefill and decode |
| **loop** | 3 passes over core 16 layers (24..39) | `ckpt_200.safetensors` + `model-mtp.safetensors` | Looped-Qwen3.8-27B adapter + calibrated MTP |
| **loop-qsa** | Looped (3 passes) + QSA (default) | Both above | Per-pass KV / GDN / QSA state + Twindex `.twx` |

- MTP, Twindex `.twx` ([MistVVK/Qwen3.8-27B-QSA-Twindex](https://huggingface.co/MistVVK/Qwen3.8-27B-QSA-Twindex)), and
  refusal-removal `cvec` ([MistVVK/Qwen3.8-27B-Refusal-Removal](https://huggingface.co/MistVVK/Qwen3.8-27B-Refusal-Removal),
  default scale `:1.3`) are ON by default.
- Direct engine flags: `--qsa-indexer`, `--loop-ckpt`, `--loop-passes <1|2|3>`, `--mtp-safetensors`, and
  `XESTRATA_QSA_MODE=all|pre_loop|off`. Looped mode increases KV by ~50%; long contexts stream KV automatically with
  `--kv-resident auto`.

## Inkling-2-Mini

Thinking Machines' 1.8B-active model (128 experts, 3-pass loop, hybrid attention, **`[Vision]`**). Five sources are
supported, all with **QSA**, **Twindex `.twx`**
([MistVVK/Inkling-2-Mini-QSA-Twindex](https://huggingface.co/MistVVK/Inkling-2-Mini-QSA-Twindex)), and refusal-removal
`cvec` ([MistVVK/Inkling-2-Mini-Refusal-Removal](https://huggingface.co/MistVVK/Inkling-2-Mini-Refusal-Removal)) ON by
default.

| Source | Format / size | Notes |
| --- | --- | --- |
| **[IQR-V4](https://huggingface.co/StillDeadcode/inkling-2-mini-iq4r-v4)** | `.rad` v2 (14.43 GiB) | Single file bundling tokenizer, template, and vision |
| **[YASAKANI](https://huggingface.co/yasakani-dev/Inkling-2-Mini-YASAKANI-quality)** | `.yskn` v2 | Trellis quantization + vision + `mtp_d4` drafting + QSA |
| **[Unsloth](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)** | GGUF (`UD-Q4_K_XL`, etc.) | `dspark` drafting + `mmproj` vision |
| **[ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF)** | GSQ-RCO GGUF | `dspark` drafting + `mmproj` vision |
| **[Official `.strata`](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata)** | `SQ-20` (22.5 GiB+), `SQ-15` (17.9 GiB+), `SQ-10` (14.3 GiB+) | NVFP4/MXFP8, 4-5 bit, and 2-3 bit packs |

## Other text models

| Model | Parameters | RAM / VRAM guideline | Notes |
| --- | --- | --- | --- |
| **SenseNova-Loop-9B (QSA)** | 9B (dense, 32L x 56 passes) | Q5_K_M on 20 GB VRAM | **`[Vision]`**, 512K context, Apache-2.0; #3 default recommendation; official QSA GGUF + Twindex `.twx` |
| **Qwen4-35B-A3B** | 35B (3B active, 40L, 256 experts) | 16-48 GB RAM (MIX1 `.mix`: 4-16 GB VRAM hybrid up to 32 GB all-resident; 30 GB for `UD-Q4_K_XL`) | **`[Vision]`**, 256K context, Apache-2.0 (`qwen4exp`: PLE + GDN + QSA + HC); [MIX1 `.mix`](https://huggingface.co/MistVVK/Qwen4-35B-A3B-MIX1) (`mix-xs` 10.4 GiB / `mix-s` 12.4 GiB / `mix-m` 15.2 GiB auto-paired with `PLE-IQ4_NL`, `mix-l` 18.9 GiB / `mix-xl` 27.0 GiB auto-paired with `PLE-Q8_0`), [Unsloth GGUFs](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), and [AtomicChat AD GGUFs](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-GGUF) (including `Quality` / `v2`) + dedicated MTP / DFly2-KV + [Twindex `.twx`](https://huggingface.co/MistVVK/Qwen4-35B-A3B-Twindex) + refusal-removal `cvec` ([MistVVK/Qwen4-35B-A3B-Refusal-Removal](https://huggingface.co/MistVVK/Qwen4-35B-A3B-Refusal-Removal), SC117 `P3` rank-2 split, L8–L33, default scale `:1.0`) + [Loop adapter](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata) (`--loop`; MTP on/off is auto-tuned by startup probe and online Solo guard) |
| **Usuzumi-Inkling-2-Mini-A2.5B (v2)** | MoE (CED-MoE) | 8 GB RAM + VRAM | Manual-only, Apache-2.0, **`[Vision]`**; `CED theta=0.22` + Coda-Preserving LLKV + QSA v3 ON (pre-abliterated, `cvec` skipped) |
| **ERNIE-5.5** | MoE | 3-tier NVMe streaming | Manual-only; Maya-XS/S/M (Maya-GGUF + DSpark), IndrasMirror (10-shard abliterated GGUF), official MXFP4 safetensors |
| **Edge0** | 145B / 120B (Latent MoE) | 86-105 GB disk | Manual-only (`--family edge0 --agree-edge0`); **`[Vision]`** + refusal-removal `cvec` ON |
| **GigaChat 4 37B-A4B** | 37B (4B active) | 24-77 GB RAM | Manual-only; hybrid GDN + MLA/DSA, 1M context, MTP (personal non-commercial license) |
| **Ornith-1.5** | 35B (3B active) | 21-80 GB RAM | **`[Vision]`**; suited to smaller-RAM PCs |
| **llm-jp-4.1** | 32B (3B active) | 30-73 GB RAM | Japanese/English thinking model |
| **Qwen3.6-35B-A3B** | 35B (3B active) | 31-46 GB RAM | **`[Vision]`**; thinking model for smaller-RAM PCs |
| **Qwen3.5-9B** | 9B (dense) | 8 GB RAM + 8-20 GB VRAM | **`[Vision]`**; full weights resident in GPU |
| **Qwen3.5-2B / 0.8B** | 2B / 0.8B (dense) | 4-8 GB RAM / 2-6 GB VRAM | **`[Vision]`** (text-only on CPU); #4 default recommendation |
| **Suzume-1Bv0 / Suzume-1Bv0-SFT** | 1.2B (dense, 18L) | ~3 GB VRAM | Manual-only, **`[Text only]`**, MIT; loads official BF16 safetensors from [Suzume-1Bv0](https://huggingface.co/summerAIO/Suzume-1Bv0) or [Suzume-1Bv0-SFT](https://huggingface.co/summerAIO/Suzume-1Bv0-SFT) directly (12 Reservoir + 6 SWA-512 layers + CausalSDAMemory + TokenBinding, Japanese/English bilingual, model-card sampling with `no_repeat_ngram_size=3` by default) |
| **GLM-5.3-Flash** | 320B (18B active) | 101-165 GB RAM + VRAM | Large thinking model for high-RAM PCs |

## Image, video, and translation models

- **Image generation, editing, and SVG:** Qwen-Image-2.1, Mage-Flow, MageTrail, HunyuanImage 3.0, MOSS-Image, Anima,
  P-H3-Image (Mode C ON by default), Nemotron-Labs-Image-30B-A3B (English-only, NVIDIA non-commercial), and
  **Unlimited-SVG** (MIT) in Tools. See [IMAGE.md](IMAGE.md).
- **Translation:** PLaMo 3 Translate (2B / 0.8B / 8B). See [TRANSLATE.md](TRANSLATE.md).
- **Licenses:** each model carries its own upstream license ([credits and licenses](DETAILS.md#credits-and-licenses),
  [NOTICE](../NOTICE)).

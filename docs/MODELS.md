<!--
SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
-->
# The models in full

This document fills in [Choosing a model in the README](../README.md#choosing-a-model).
`xestrata --setup` asks which of these fits your PC. **Not sure? Press Enter.**

## The first install and how setup asks

On multi-GPU systems (2 or more GPUs where it fits), the first install offers **SC117 Swift** (`IQ3_S` / `IQ3_XXS`)
first. On standard setups, it takes the first family this PC runs in this order (`FIRST_CHOICE` in `setup.py`). A
family whose Hugging Face repository answers 401 is passed over.

1. Sync (XS, S, M)
1. Qwen3.8-27B YASAKANI Loop QSA (`qwen38-yasakani-loop-qsa`)
1. SenseNova-Loop-9B (QSA)
1. Qwen3.5-2B (also runs on the CPU alone on a PC without a GPU)

Signal-2-Flash-Next, ERNIE-5.5, GigaChat 4 37B-A4B, Edge0 and Usuzumi-Inkling-2-Mini-A2.5B (v2) are manual-selection
only and are not included in `FIRST_CHOICE`.

The model list uses three unified badges: **`[Vision]`**, **`[Text only]`** and **`[Image only / No LLM]`** (an
**`image-only`** mode is also available for image generation, tools and video without installing a text model). Where
supported, optional add-ons — QSA, Loop, LLKV, refusal-direction removal (`--refusal-removal`) and Twindex `.twx`
auto-tuning — default to ON. On already-uncensored models, a 4-layer guard automatically prevents double application of
the refusal-removal `cvec`.

setup asks for the model, its version, its quantization (who made the files) and the size, in that order.
The size is chosen by quality: the GSQ-RCO versions at **IQ3_S** where it fits, else **IQ3_XXS**, else the best
quality that fits; UD-IQ4_XS on a Ryzen AI Max with 80 GB or more.
See [how setup asks and recommends](DETAILS.md#how-setup-asks-and-recommends) and
[the low-RAM mode](DETAILS.md#less-ram-than-the-model-the-low-ram-mode).

To add a model later, run `xestrata --setup` again. GGUF files you already have can be installed with
`xestrata --setup --gguf <file> --name <name>` ([DETAILS](DETAILS.md#installing-from-your-own-gguf-files---gguf)).

## Qwen3.8-Flash-Next's versions and sizes

How far the same model is compressed. Sizes and RAM are in GB; Sync's are in GiB.

| Version | Size | Download | RAM (about) | Speed and quality |
| --- | --- | ---: | ---: | --- |
| the original, Swift 1.5 | **Q2_0** | 66 GB | 48 GB | fastest; good |
| the original, Swift 1.5 | **IQ2_XS** | 68 GB | 48 GB | close to Q2_0's speed, a bit better |
| the original, Swift 1.5 | **IQ3_XXS** | 76 GB | 60 GB | slower; very good |
| the original, Swift 1.5 | **IQ3_S** | 84 GB | 62 GB | slow; as the original model |
| Coder | **IQ1_M** | 58 GB | 32 GB | fast; good at code, weaker elsewhere |
| Signal-2 (Gyro) | **S** | 59.5 GB | 36 GB (38 GB of RAM and VRAM) | a fine-tune, 48 layers x 512 experts, TQK6 / TQK7 |
| Sync | **Sync-XS** | 58 GB | 24 GiB | mixed-bit bih3 pack |
| Sync | **Sync-S** | 62 GB | 32 GiB, at least 12 GiB VRAM | mixed-bit bih3 pack |
| Sync | **Sync-M** | 68 GB | 48 GiB | mixed-bit bih3 pack |
| Gyro | **Gyro-S** | 58 GB | 36 GB (38 GB of RAM and VRAM) | slow; below the 2-3-bit sizes |
| Gyro | **Gyro-M** | 92 GB | 43 GB (45 GB of RAM and VRAM) | slow; about IQ3_XXS |
| Gyro | **Gyro-L** | 108 GB | 59 GB (61 GB of RAM and VRAM) | slower than Gyro-M; the best of the Gyro sizes |
| Gyro-Coder | **Gyro-Coder-L** | 84 GB | 35 GB (37 GB of RAM and VRAM) | slower than Gyro-M; good at code, weaker elsewhere |
| Gyro-Coder | **Gyro-Coder** | 76 GB | 26 GB (28 GB of RAM and VRAM) | about Gyro-M's speed; below Gyro-Coder-L |
| Unsloth | **UD-Q2_0**, **UD-IQ2_XS**, **UD-Q2_K_XL**, **UD-IQ3_XXS**, **UD-Q3_K_XL** | 71-90 GB | 48 GB | Unsloth Dynamic v3.1's 2 to 3 bits; slow with less than about 61-80 GB of RAM |
| Unsloth | **UD-IQ4_XS** | 94 GB | 48 GB | slow with less than about 84 GB of RAM; better than IQ3_S |
| Unsloth (experimental) | **UD-Q4_K_XL** | 111 GB | 48 GB | slow on a 64 GB PC; better still |
| Unsloth (experimental) | **UD-Q5_K_XL**, **UD-Q6_K_XL**, **Q8_0** | 158-188 GB | 108-136 GB | for PCs with a lot of RAM; Q8_0 the closest to the original |
| AtomicChat | **AD-4.27bpw**, **AD-5.00bpw** | 94, 110 GB | 61 GB | about IQ3_S's speed and quality |

- **The original:** Qwen's [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next),
  [compressed](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) by ISTA-DASLab.
- **[Swift 1.5](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF):** UkisAI's fine-tune.
  It thinks shorter before it answers, at much the same quality.
- **[Coder](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF):** ISTA-DASLab's version for
  code, with half the experts; weaker outside code and in languages other than English.
- **[Signal-2](https://huggingface.co/agentionai/Signal-2-Flash-Next-Gyro-GGUF):** agentionai's fine-tune,
  quantized in Gyro's formats. It reads images, uses 36 GB of RAM (38 GB of RAM and VRAM) at run time, and is
  manual-selection only.
- **Sync:** hiruhiru2005's [Sync-XS](https://huggingface.co/hiru2005/Sync-XS),
  [Sync-S](https://huggingface.co/hiru2005/Sync-S) and [Sync-M](https://huggingface.co/sync-strata/Sync-M) packs.
  The [shared files](https://huggingface.co/hiru2005/Sync-shared) are downloaded once; the original model's picture
  reader is fetched for vision. It is first in the standard first-install order.
- **[Gyro](https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF)** and
  **[Gyro-Coder](https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-Coder-GGUF):** agentionai's quantizations.
  Where the RAM is short, the VRAM makes up for it (RAM and VRAM together, in brackets).
- **[Unsloth](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF):** 2- to 8-bit versions of the original.
  Experts that do not fit the RAM are read from the SSD while it answers. Those larger than UD-Q4_K_XL are
  experimental and have not been run in XeStrata.
- **[huihui-ai](https://huggingface.co/huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated-GGUF)**,
  **[SC117](https://huggingface.co/SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF)** and
  [SC117's Swift 1.5](https://huggingface.co/SC117/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF) remove
  the refusal direction in their weights (SC117 Swift is the top multi-GPU recommendation). Because they are already
  uncensored, refusal-removal `cvec` is automatically suppressed.
- **[AtomicChat](https://huggingface.co/AtomicChat/Qwen3.8-Flash-Next-GGUF):** an n-gram table at 5 bits
  (AD-4.27bpw) or 8 bits (AD-5.00bpw). AD-3.84bpw uses a format XeStrata's kernels do not read (MXFP4).

For all non-abliterated families (Sync, original, Swift 1.5, Coder, Signal-2, Unsloth, Gyro and AtomicChat), setup
automatically fetches and enables the refusal-removal vector
([MistVVK/Qwen3.8-Flash-Next-Refusal-Removal](https://huggingface.co/MistVVK/Qwen3.8-Flash-Next-Refusal-Removal)) by
default. The QSA Twindex `.twx` fit
([MistVVK/Qwen3.8-Flash-Next-Twindex](https://huggingface.co/MistVVK/Qwen3.8-Flash-Next-Twindex)) is also fetched
automatically and auto-tuned at startup (ON by default).
All of the model's experts ([how it works](../README.md#how-it-works)) are kept in RAM.
More detail on each version is in [DETAILS](DETAILS.md#which-model).

## Inkling-2-Mini

A 1.8B-active language model from Thinking Machines, with 128 experts, a 3-pass loop and hybrid attention.
It supports **`[Vision]`** (via the embedded IQR-V4 `.rad` vision tower, the YASAKANI `.yskn` v2 vision tower, or `mmproj`).

Five base distributions are supported. All five enable **QSA**, **Twindex `.twx`**
([MistVVK/Inkling-2-Mini-QSA-Twindex](https://huggingface.co/MistVVK/Inkling-2-Mini-QSA-Twindex)) and refusal-direction
removal ([MistVVK/Inkling-2-Mini-Refusal-Removal](https://huggingface.co/MistVVK/Inkling-2-Mini-Refusal-Removal)) by
default (the old SC117 `.strata` and `FIT-GGUF` families are retired and redirected via compatibility aliases to base +
refusal-removal `cvec`):

| Source | Format / Sizes | Notes |
| --- | --- | --- |
| **[IQR-V4](https://huggingface.co/StillDeadcode/inkling-2-mini-iq4r-v4)** | `.rad` v2 (14.43 GiB) | Tokenizer, chat template and vision tower in one file. Experts use VRAM first and spill to RAM. Decode does not use the embedded DFlash 2 drafter. |
| **[YASAKANI](https://huggingface.co/yasakani-dev/Inkling-2-Mini-YASAKANI-quality)** | `.yskn` v2 | Trellis quantization + Vision + `mtp_d4` drafting + QSA |
| **[Unsloth](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)** | GGUF (`UD-Q4_K_XL`, etc.) | Supports `dspark` drafting + `mmproj` vision |
| **[ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF)** | GSQ-RCO GGUF | Supports `dspark` drafting + `mmproj` vision |
| **[Official `.strata`](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata)** | `SQ-20` (22.5+ GiB), `SQ-15` (17.9+ GiB), `SQ-10` (14.3+ GiB) | NVFP4 / MXFP8, 4-5 bit, and 2-3 bit packs |

The card figures hold every expert in VRAM at 32K (at least 8 GB of RAM is needed). Smaller cards still run by reading
overflow experts from host memory at lower decode speed (on a 12 GiB B70 budget, SQ-10 reaches 19.5 and SQ-15 reaches
14.2 tok/s).
**QSA** (ON by default) adds a block-sparse indexer that speeds up long-context prefill (9 of 9 needles at 4K, 16K and
30K on B70, with 21% faster 30K prefill). A non-QSA setup can also be selected.

## Usuzumi-Inkling-2-Mini-A2.5B (v2)

**[shibadogcap/Usuzumi-Inkling-2-Mini-A2.5B](https://huggingface.co/shibadogcap/Usuzumi-Inkling-2-Mini-A2.5B)** (v2,
Apache-2.0) is an **independent manual-selection model**, treated like Edge0 rather than nested under `Inkling-2-Mini`
(not in `FIRST_CHOICE`; Apache-2.0 requires no separate license consent). It supports **`[Vision]`**
(`mmproj-Inkling-2-Mini-Q8_0.gguf`).

- **Quantizations:** `DenseQ8_0`, `DenseQ5_K` and `DenseQ4_K` (with `Q8_0` `token_embd` support).
- **Multi-Gear Non-Renormalized CED-MoE:** defaults to **`CED θ=0.22`** (`--moe-ced-theta 0.22 --moe-ced-native-k 8`
  with `MOE_TOPK=4/3/3`), skipping sub-threshold experts with zero compute and transfer; also switchable to `K=3` or
  baseline `K=8`.
- **Coda-Preserving LLKV + QSA v3:** loads `usuzumi_v2_llkv24_qsa.bin` (`24/48L`, ON by default) or
  `usuzumi_v2_llkv36_qsa.bin` (`36/48L`) via `--llkv-path` to accelerate long-context prefill while preserving exact
  48-layer execution for the final prompt chunk and every decode step. `inkling2-qsa-indexer-v3.bin` (QSA v3) is also
  ON by default.
- **Refusal removal:** uncensored weights are baked in, so the 4-layer guard automatically disables refusal-removal
  `cvec`.

## SenseNova-Loop-9B (QSA)

SenseNova's 9B dense model. It passes its 32 layers 56 times with two-stream mHC and uses block-sparse QSA
attention. It reads text and images (**`[Vision]`**) and takes a 512K context, using the official GGUFs with trained
QSA indexers and the auto-fetched Twindex `.twx` fit
([MistVVK/SenseNova-Loop-9B-QSA-GGUF](https://huggingface.co/MistVVK/SenseNova-Loop-9B-QSA-GGUF)). It is third in the
standard first-install order; setup picks the size from RAM and VRAM. Its license is Apache-2.0.

## Qwen3.8-27B (original, QSA, Looped, Looped + QSA)

Qwen's 27B dense model (64 layers: 48 GatedDeltaNet + 16 full attention, 24 Q / 4 KV heads of 256).
It reads text and images (**`[Vision]`**, Unsloth's `mmproj-BF16.gguf`) and takes a 256K context under Apache-2.0.

Under `qwen3.8-27b` in `xestrata --setup`, four sources — **YASAKANI** (`.yskn`), **IQR-V4** (`.rad` v2, all 15 sizes
`iq2r-v4` to `iq8r-v4` from `StillDeadcode/qwen3.8-27b-iqr-v4` with embedded BF16 vision tower and DFlash 2 drafter),
**Unsloth** (GGUF) and **ConceptCountry** (weight-edited GGUF) — are offered across four branches (`original`, `qsa`,
`loop`, `loop-qsa`), sharing the same base file without duplicate downloads (old HauhauCS and huihui-ai GGUF families
are retired with compatibility aliases preserved).
Every branch enables **MTP** (or the bundled / dedicated DFlash 2 drafter on plain and QSA IQR-V4 / YASAKANI),
**Twindex `.twx`**
([MistVVK/Qwen3.8-27B-QSA-Twindex](https://huggingface.co/MistVVK/Qwen3.8-27B-QSA-Twindex)) and refusal-direction
removal ([MistVVK/Qwen3.8-27B-Refusal-Removal](https://huggingface.co/MistVVK/Qwen3.8-27B-Refusal-Removal), recommended
scale `:1.3`) by default.
**Qwen3.8-27B YASAKANI Loop QSA** (`qwen38-yasakani-loop-qsa`) is second in the standard first-install order.

| Branch | Mode | Sidecars | Summary |
| --- | --- | --- | --- |
| **original** | Stock 64-layer dense model | None | Dense baseline (MTP, `bdraft2_k8` DFlash 2 on YASAKANI, or `.rad`-embedded DFlash 2 on IQR-V4) |
| **qsa** | Block-sparse QSA on 16 full-attention layers | `qsa-indexers.safetensors` (~210 MB) | Faster long-context prefill and decode (higa2515 external indexers) |
| **loop** | 3-pass looped core (layers 24..39) | `ckpt_200.safetensors` + `model-mtp.safetensors` | Looped-Qwen3.8-27B adapter and calibrated MTP (sliderforthewin) |
| **loop-qsa** | Combined 3-pass Looped + QSA (recommended default) | Both of the above | Independent per-pass KV, GDN, and QSA index caches + Twindex `.twx` |

- When running the engine directly, pass `--qsa-indexer <path>`, `--loop-ckpt <path>`, `--loop-passes <1|2|3>`,
  `--mtp-safetensors <path>`, and `XESTRATA_QSA_MODE=all|pre_loop|off`.
- Looped mode (`T=3`) shares the 64 base layers without weight duplication and allocates independent per-pass KV and
  GDN states (24 full-attention visits, +50% KV) plus adapter and MTP weights (~1.2-1.5 GB) in VRAM. When a long
  context exceeds VRAM beside the weights, `--kv-resident auto` streams older KV pages in pinned host RAM.

## ERNIE-5.5

Baidu's **ERNIE-5.5** (`ERNIE-5.5-Flash-Preview`) is a manual-selection MoE model (not in `FIRST_CHOICE`). It runs on
XeStrata's shared compute kernels with Track H 3-tier NVMe `O_DIRECT` expert streaming and HCA/MLA long-context
acceleration.

| Source / Variant | Format | Notes |
| --- | --- | --- |
| **Maya-XS / Maya-S / Maya-M** | Maya-GGUF (`IQ1_S` / `IQ2_XXS` / `IQ3_S` + DSpark drafter) | Compact RAM/disk footprint on NVMe streaming and shared kernels |
| **IndrasMirror** | 10-part split GGUF (auto-merged by setup) | Uncensored weights (`abliterated=True`; refusal-removal `cvec` disabled) |
| **Official MXFP4** | Official Baidu safetensors directory | Direct MXFP4 / FP8 weight loading |

## Other text models

All can be chosen with `xestrata --setup`. Whether they read images is also listed in
[DETAILS](DETAILS.md#or-models-other-than-qwen38-flash-next-ornith-15-llm-jp-41-qwen36-35b-a3b-qwen35-9b-glm-53-flash).

| Model | Parameters | RAM (about) | Good for |
| --- | --- | ---: | --- |
| **Qwen3.8-27B** | 27B (dense) | 8 GB (VRAM 16-32 GB) | a 27B dense model that reads images; QSA, Looped, and Looped + QSA share one base |
| **Qwen3.8-27B (YASAKANI)** | 27B (dense) | 8 GB (VRAM 12-32 GB) | reads images too; `.yskn` trellis quantization (`lightweight` 8.4 GB, `fastest` 10.3 GB, `quality` 12.4 GB, `max-quality` 15.7 GB); `Loop QSA` is #2 in first-install order |
| **Qwen3.8-27B (IQR-V4)** | 27B (dense) | 8 GB (VRAM 12-32 GB) | single-file `.rad` container (all 15 sizes from `iq2r-v4` 10.9 GB to `iq8r-v4` 29.6 GB) with embedded tokenizer, BF16 vision and DFlash 2 drafter; supports QSA, Looped, and `cvec` |
| **Ornith-1.5** | 35B (3B a token) | 21-80 GB | reads images too; a PC with less RAM |
| **llm-jp-4.1** | 32B (3B a token) | 30-73 GB | a thinking model for Japanese and English |
| **Qwen3.6-35B-A3B** | 35B (3B a token) | 31-46 GB | a thinking model that reads images; a PC with less RAM |
| **Qwen3.5-9B** | 9B (dense) | 8 GB (VRAM 8-20 GB) | a thinking model that reads images; every weight on the GPU |
| **Qwen3.5-2B, 0.8B** | 2B, 0.8B (dense) | 8 GB (VRAM 2-6 GB); 4-6 GB without a GPU | for a small GPU or a PC without one |
| **GLM-5.3-Flash** | 320B (18B a token) | 101-165 GB of RAM and VRAM | a large thinking model; a PC with a lot of RAM |
| **GigaChat 4 37B-A4B** | 37B (4B a token) | 24-77 GB | manual-selection only; GDN and MLA/DSA hybrid thinking model with 1M context and MTP (non-commercial license for individuals) |

`[Vision]` covers Qwen3.8-Flash-Next, Edge0, Inkling-2-Mini, Usuzumi-Inkling-2-Mini-A2.5B (v2), Qwen3.8-27B,
Ornith-1.5, Qwen3.6-35B-A3B, Qwen3.5-9B / 2B / 0.8B and SenseNova-Loop-9B (text-only when running on CPU alone). With
a GPU, image generation can be added too, or used standalone in **`image-only`** (`[Image only / No LLM]`) mode
([image generation](../README.md#image-generation-optional)).

## Edge0

Edge0's latent-MoE distillations (`Edge0-120B-NVFP4` and 145B / 120B in Q3_K or NVFP4) are independent
manual-selection models and are **not** in the first install or setup's default choices. To install one, name the
family and accept its license: `xestrata --setup --family edge0 --agree-edge0`. They take about 86-105 GB on disk.
**`[Vision]`** (vision ON) and the Qwen3.8-Flash-Next refusal-removal vector
([MistVVK/Qwen3.8-Flash-Next-Refusal-Removal](https://huggingface.co/MistVVK/Qwen3.8-Flash-Next-Refusal-Removal)) are
ON by default.

Its prefill and decode have been measured on a B70, an RTX 4070 and an RX 9060 XT. The figures for the models
that stay in VRAM and for small cards (with the VRAM limit set) are in
[the table in docs/XE.md](XE.md#integration-through-strata-0220). On a small card the D/U formats differ from
those of the resident model, so the answers differ too.

## Image and translation models

Images come from Qwen-Image-2.1, Mage-Flow, MageTrail, HunyuanImage 3.0, MOSS-Image, Anima, **P-H3-Image** (Mode C
ON by default) and **Nemotron-Labs-Image-30B-A3B** (English prompts only, NVIDIA non-commercial license). The Tools
tab also includes **Unlimited-SVG** (MIT) for raster-to-SVG vectorization. Standalone **`image-only`** mode (no LLM)
and browser-based LoRA training are supported too. Translation uses PLaMo 3 Translate's 2B, 0.8B or 8B. Choosing one,
using it, the API and built-in skills are in [IMAGE.md](IMAGE.md) and [TRANSLATE.md](TRANSLATE.md).

Each model's own license applies to its files. The individual licenses are in
[DETAILS's credits](DETAILS.md#credits-and-licenses) and in [NOTICE](../NOTICE).

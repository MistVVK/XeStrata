<!--
SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
-->
# XeStrata

English | [日本語](README.ja.md)

**XeStrata aims to replace ChatGPT.** It brings chat, an API for coding agents, reading and making pictures,
making videos larger and translation to one GPU in one ordinary PC.

At its centre is **[Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)**, a 125-billion-parameter
model that normally runs on a server; other text models and image models run here too.
It uses one or more Intel Arc, AMD Radeon (RDNA2 or later) or NVIDIA GPUs, on Linux or Windows.
One run of `xestrata --setup` gives you the models, the browser app and the API.
On Linux without an NVIDIA GPU, the free-software package (`xestrata-free`) is published on OBS for 10 distributions;
for NVIDIA GPUs or distributions not on OBS there are Podman and the `contrib-llvm` packages on GitHub Releases, and
Windows has a 7z archive.
It is free software, and on an Intel or AMD GPU it also builds and runs with free software only.
The changes of upstream [Strata](https://github.com/Niko1221/Strata) up to 0.2.23 are carried over.

> **Contents:** [All in One](#all-in-one) · [About XeStrata](#about-xestrata) · [What you need](#what-you-need) ·
> [Choosing a model](#choosing-a-model) · [The models in full](docs/MODELS.md) ·
> [Install](#install) · [Install guide](docs/INSTALL.md) · [Using it](#using-it) · [When something goes wrong](#when-something-goes-wrong) ·
> [How it works](#how-it-works) · [For developers](#for-developers) · [All the details](docs/DETAILS.md) ·
> [Image generation](docs/IMAGE.md) · [Translation](docs/TRANSLATE.md)

## All in One

- **Everything in one install:** `xestrata --setup` (the install screen in the GUI) asks for a text model that
  fits this PC, whether it should read pictures and which image models to install, then downloads them together.
  Pressing Enter picks Mage-Flow-Turbo, Qwen-Image-2.1-Turbo and MOSS-Image for the images. An `image-only` mode
  (image generation, tools and video with no LLM) can also be chosen. Everything installed
  is used at one address, `http://127.0.0.1:8095`.
- **Text and images on one GPU:** the text model and the image model share its VRAM. The default `gpu_policy auto`
  weighs the VRAM an image needs against what is free and chooses, for each request, to keep the model (`keep`),
  give up VRAM for a while (`shrink`), stream layers from RAM, or unload it (`unload`)
  ([Sharing the GPU's memory](docs/IMAGE.md#sharing-the-gpus-memory)).
- **A free GPU makes the images:** the default `--image-gpu auto` picks the GPU with the most VRAM that the text
  model does not use and is not integrated into the CPU; the chat goes on answering while an image is made
  ([MULTIGPU](docs/MULTIGPU.md)).
- **The app and the API:** the browser has seven tabs (Chat, Images, Tools — five tools: upscale, fix, mask, remove
  background and Vectorize (SVG) — Video, Translate, Monitor, About).
  A chat in the terminal, OpenAI- and Anthropic-compatible APIs, an image, SVG vectorization and video API
  (vLLM-Omni-compatible) and DeepL- and LibreTranslate-compatible translation APIs use the same address
  ([Using it](#using-it)).
- **As a tool:** the bundled skills are read in chat with `load_skill` and from outside with `GET /v1/skills`;
  MCP tools work too. Web search, LoRA training and finding objects in a video run on the same server
  ([API](docs/DETAILS.md#using-it), [skills from outside](docs/IMAGE.md#skills-for-an-external-caller-get-v1skills)).

## About XeStrata

Software written in CUDA runs only on NVIDIA's GPUs. XeStrata compiles one code base, written in the open standard
SYCL, for Intel, AMD and NVIDIA GPUs. It is a port of [Strata](https://github.com/Niko1221/Strata) to Intel GPUs,
with the GPU code rewritten from CUDA to SYCL and Level Zero. The models, the install, the app and the API are
much the same as Strata's.

There are two text engines, one for the Qwen3.8-Flash-Next family and a plain engine for the other models, but
attention, matrix products and expert placement are shared parts. Making one model faster reaches the others
([MULTIGPU](docs/MULTIGPU.md), [DETAILS](docs/DETAILS.md#how-it-works)).

- **Runs with free software only, too** (`xestrata-free`, free enough for Debian main; published on OBS for 10 Linux
  distributions, and also [buildable from source](docs/BUILD.md#the-deb-and-rpm-packages)). The `contrib-llvm` packages
  on GitHub Releases use Intel's oneMKL and NVIDIA's cuBLAS and cuDNN, which are not free software, when they are
  installed.
- **One GPU, as a rule,** but the layers can be spread over several GPUs, which can also help each other or run
  replicas. GPUs of different makers can be combined (with NVIDIA, in the contrib-llvm build).

## What you need

| | |
| --- | --- |
| GPU | Intel Arc (A series, B series), AMD Radeon (RDNA2 or later, [AMD GPUs](#amd-gpus)), or an NVIDIA GPU (Pascal or later; Pascal has no tensor cores and runs the slower paths). 12 GB of VRAM or more is recommended (less works, but slower). |
| CPU | x86-64 with AVX2. With AVX-512 (F, BW, VL, VNNI, VBMI) the CPU's part runs on AVX-512. |
| RAM | Usually 32-62 GB; see [the models in full](docs/MODELS.md). The small Sync-XS needs 24 GiB; the largest sizes 100 GB or more. |
| Disk | About 60-110 GB for the model (up to 190 GB for the largest sizes), and about 5 GB for the MTP layer. An SSD (NVMe) is strongly recommended. |
| OS | Linux (OBS packages for Ubuntu 24.04 / 26.04 / 26.10, Debian 13, Fedora 44 / 45, openSUSE Leap 16.1 / Slowroll / Tumbleweed and Arch Linux; for NVIDIA GPUs or other distributions, [Podman](docs/INSTALL.md#podman), the `contrib-llvm` packages on GitHub Releases, or [from the source](docs/BUILD.md#installing-from-the-source)), Windows 10 and 11 (x64, [Windows](docs/INSTALL.md#3-windows-7z)). WSL 2 may work. |
| BIOS | For a discrete GPU: Above 4G Decoding and Re-Size BAR on, CSM off. |

- **Matrix engines:** Intel's XMX, AMD's WMMA (RDNA3 or later) and NVIDIA's tensor cores are used; a GPU without
  them computes with integer dot-product instructions such as DP4a. Which one is chosen comes from what the GPU
  reports, and it runs without them too.
- **GPUs checked:** development and checks are done on an Arc Pro B70 (Xe2, 32 GB). On NVIDIA, an RTX 4070 and an
  RTX 3070 are checked; on AMD, an RX 9060 XT (RDNA4). On an Arc A380 only the arithmetic is checked. Windows is
  checked on an RTX 3050 Laptop (4 GB). Smaller cards are checked by limiting the memory and XMX the B70 may use.
- **The GPU's name:** `xestrata --check` and Monitor show the card's product name from udev's PCI database (or the
  PCI ID's name when it is not there); the die name alone is not shown.
- **The processor's own graphics:** checked up to starting and prefill. Its memory is shared with the RAM,
  and most have no XMX, so it is slow.

### AMD GPUs

On AMD GPUs, prefill's dense matrix products run in the distribution's ROCm rocBLAS and hipBLASLt.
So XeStrata runs only on the GPUs the distribution's rocBLAS has code for.
When AMD's own ROCm is installed (the amdrocm packages, `/opt/rocm/core-<version>`) and holds the three libraries the
engine links and the code of the GPUs in use, setup uses that one instead and does not ask for the distribution's (the
engine's library path is pointed at it).

| GPU | gfx | Ubuntu 26.04 | Fedora 44 / 45 and Windows |
| --- | --- | :-: | :-: |
| RX 6800 / 6900 | gfx1030 | yes | yes |
| RX 6700 | gfx1031 | no | yes |
| Ryzen integrated graphics (RDNA2) | gfx1035, gfx1036 | no | yes |
| RX 7900 | gfx1100 | yes | yes |
| RX 7800 / 7700 | gfx1101 | yes | yes |
| RX 7600 | gfx1102 | no | yes |
| Ryzen integrated graphics (780M and others) | gfx1103 | no | yes |
| Ryzen AI integrated graphics | gfx1150 | no | yes |
| Ryzen AI Max integrated graphics | gfx1151 | yes | yes |
| RX 9060 | gfx1200 | yes | yes |
| RX 9070 | gfx1201 | yes | yes |

- **On an RX 6700 or an RX 7600, use Fedora 44 or 45.** Ubuntu 26.04's rocBLAS has no code for these GPUs.
- The RX 6600 (gfx1032) and the RX 6500 / 6400 (gfx1034) do not run: neither distribution's rocBLAS has code for them.
- gfx1152 and gfx1153 (some Ryzen AI integrated graphics) do not run: Fedora's rocBLAS (44 and 45) has code for them, but the
  intel/llvm XeStrata builds with has no target for them.
- `xestrata --check` shows your GPU's gfx after its name.
- The table is that of Ubuntu 26.04's ROCm 7.1 and Fedora 44's 7.1 / 45's 7.2 rocBLAS. Only the RX 9060 XT (gfx1200) has been checked.

## Choosing a model

**Not sure? Press Enter at `xestrata --setup`'s questions.** On multi-GPU systems (2 or more GPUs where it fits),
**SC117 Swift** (`IQ3_S` / `IQ3_XXS`) is offered first; on standard setups, it takes the first family this PC runs in
this order: Sync, Qwen3.8-27B YASAKANI Loop QSA, SenseNova-Loop-9B (QSA), Qwen3.5-2B.
A family whose Hugging Face repository answers 401 is passed over and the next one is offered. Where supported, add-on
options — QSA, Loop, LLKV, refusal-direction removal (`--refusal-removal`) and Twindex (`.twx`) auto-tuning — are ON by
default.
The size is chosen by quality (the GSQ-RCO versions at **IQ3_S** where it fits, else **IQ3_XXS**, else the best
quality that fits). Setup's model list marks each entry with one of three unified badges (**`[Vision]`**,
**`[Text only]`**, **`[Image only / No LLM]`**), and asks for the model, its version, its quantization and its size in
that order ([how it asks and recommends](docs/DETAILS.md#how-setup-asks-and-recommends)).
An **`image-only`** mode (`[Image only / No LLM]`) lets you run image generation, tools and video without installing a
text model.
Every version and size, plus manual-selection models (Signal-2-Flash-Next, ERNIE-5.5, GigaChat 4 37B-A4B, Edge0,
Usuzumi-Inkling-2-Mini-A2.5B (v2)), are in [the models in full](docs/MODELS.md).

| Order | Model | Parameters | About |
| --- | --- | --- | --- |
| Multi-GPU first | **SC117 Swift** | 125B | On 2+ GPUs where it fits; IQ3_S where it fits, else IQ3_XXS |
| 1 | **Sync** (XS / S / M) | 125B | From 24 GiB of RAM (e.g., Sync-M on 12 GB VRAM + 64 GB RAM); mixed-bit bih3 packs |
| 2 | **Qwen3.8-27B YASAKANI Loop QSA** | 27B (dense, 3-pass loop + QSA) | 12-32 GB VRAM, 8+ GB RAM; vision, MTP and refusal-removal `cvec` ON by default |
| 3 | **SenseNova-Loop-9B (QSA)** | 9B (dense) | Vision support; Q5_K_M on a 20 GB card |
| 4 | **Qwen3.5-2B** | 2B (dense) | A small GPU or a PC without one (runs on the CPU alone) |

Inkling-2-Mini (YASAKANI `.yskn` v2, Unsloth, ISTA-DASLab and official `.strata`), Usuzumi-Inkling-2-Mini-A2.5B (v2)
(Apache-2.0, CED-MoE, LLKV + QSA v3), ERNIE-5.5 (Maya-XS/S/M, IndrasMirror, official MXFP4), GigaChat 4 37B-A4B, Edge0,
Ornith-1.5, llm-jp-4.1, Qwen3.6-35B-A3B, Qwen3.5-9B and 0.8B, and GLM-5.3-Flash can be chosen too
([the list](docs/MODELS.md#other-text-models)). GGUF files you already have can be installed with
`xestrata --setup --gguf <file> --name <name>` ([DETAILS](docs/DETAILS.md#installing-from-your-own-gguf-files---gguf)).
The low-RAM mode is in [DETAILS](docs/DETAILS.md#less-ram-than-the-model-the-low-ram-mode).

### Image generation (optional)

A model that makes images — Qwen-Image-2.1, Mage-Flow, MageTrail, HunyuanImage 3.0, MOSS-Image, Anima, P-H3-Image
(Mode C prompt upsampler ON by default) or Nemotron-Labs-Image-30B-A3B (English prompts only, NVIDIA non-commercial
license) — can be installed alongside the text model or standalone in `image-only` mode: choose it in
`xestrata --setup`, or name it, as in `--images qwen-image-turbo`.
The image model needs 16-20 GB of RAM besides the text model's (HunyuanImage 3.0 about 50 GB).
As the 5th tool in the Tools tab, **Unlimited-SVG** (MIT, `POST /v1/images/vectorize`, built-in skill `vectorize-image`)
converts raster images into editable SVG vectors.
LoRA training works from the browser too ([LORA_TRAIN](docs/LORA_TRAIN.md#training-from-the-browser)).
The default combinations are -uncensored versions.
Choosing one, using it, the API and the built-in skills (`p-h3-image`, `nemotron-labs-image`, `vectorize-image`, etc.):
[docs/IMAGE.md](docs/IMAGE.md).

### Translation (optional)

With PLaMo 3 Translate (2B, 0.8B or 8B), the same server translates through DeepL's and LibreTranslate's APIs,
the OpenAI-compatible API and the web page's Translate tab. The default is the 2B or the 0.8B, by the RAM
([docs/TRANSLATE.md](docs/TRANSLATE.md)).

## Install

Full instructions (per-distribution repository setup commands, first-time setup, background service, updating, and
removal) are in **[docs/INSTALL.md](docs/INSTALL.md)**. Pick one of the three paths for your setup:

1. **Linux without an NVIDIA GPU (OBS repository)** — for Intel Arc, AMD Radeon (RDNA2 or later), and CPU-only systems.
   Install the free-software package **`xestrata-free`** from openSUSE Build Service (`home:MistVVKs:xestrata`,
   supporting 10 distributions: Ubuntu 24.04 / 26.04 / 26.10, Debian 13, Fedora 44 / 45, openSUSE Leap 16.1 / Slowroll /
   Tumbleweed, and Arch Linux). To use the GUI as well, install **`xestrata-gui`** alongside it (Ubuntu 24.04 / 26.04 /
   26.10, Fedora 44 / 45, and Arch Linux). Then run `xestrata --setup`
   ([instructions](docs/INSTALL.md#1-linux-without-an-nvidia-gpu-obs)).
1. **Linux with an NVIDIA GPU or a distribution not on OBS** — use **[Podman](docs/INSTALL.md#podman)** (recommended)
   or the **`contrib-llvm` packages** on [GitHub Releases](https://github.com/MistVVK/XeStrata/releases) (Ubuntu 26.04,
   Fedora 44 / 45) ([instructions](docs/INSTALL.md#2-linux-with-an-nvidia-gpu-or-a-distribution-not-on-obs)).
1. **Windows (7z)** — extract `XeStrata-<version>-windows-x64.7z` from
   [GitHub Releases](https://github.com/MistVVK/XeStrata/releases) and start `xestrata.exe` (or `xestrata-cli.exe` in a
   terminal). Supports Intel, NVIDIA (Pascal or later), and AMD (RDNA2 or later)
   ([instructions](docs/INSTALL.md#3-windows-7z)).

- **First-time setup:** run `xestrata --setup` (or use the install screen in Windows / `xestrata-gui`), press Enter for
  the recommended choices, and your browser opens `http://127.0.0.1:8095`. Next time, run `xestrata`.
- **Installing from source:** see [docs/BUILD.md](docs/BUILD.md#installing-from-the-source) for `./setup.sh` and
  building from source.

## Using it

- **In the browser:** `http://127.0.0.1:8095` (it opens by itself when the model starts): **Chat**, **Images**,
  **Tools**, **Video**, **Translate**, **Monitor** (the model and the GPU, CPU and RAM) and **About**
  (the settings and addresses).
- **Chat in the terminal:** `xestrata chat`. `/think low` sets the thinking depth; `/image <path>` passes a picture.
- **Apps and coding agents:** add it as an "OpenAI-compatible" provider with the base URL
  **`http://127.0.0.1:8095/v1`**. Any API key and model name work. The Responses API (`/v1/responses`) and
  Anthropic's API (`/v1/messages`) are there too.
- **Images, video and translation:** `/v1/images/generations`, `/v1/images/vectorize`, `/v1/videos` and `/v2/translate`;
  LoRA training through `/v1/lora/jobs` ([IMAGE](docs/IMAGE.md#api), [TRANSLATE](docs/TRANSLATE.md),
  [LORA_TRAIN](docs/LORA_TRAIN.md)).
- **Skills and MCP:** read the bundled skills (including `p-h3-image`, `nemotron-labs-image` and `vectorize-image`)
  from outside with `GET /v1/skills` and `GET /v1/skills/<name>`;
  XeStrata calls MCP tools and also runs as an MCP server ([DETAILS](docs/DETAILS.md#using-it)).
- **Thinking:** choose **Off, Low, Medium or High**. Off is fastest; High suits hard questions.
- **From a phone or another PC:** run `xestrata --host 0.0.0.0 --api-key <secret>` and open the address the
  server prints ([details](docs/DETAILS.md#streaming-and-connecting)).

**Good to know:** it answers one request at a time (several at once with `"parallel": N`,
[BATCHING](docs/BATCHING.md)). The first message of a conversation is read in full; after that only what is new
is read, so follow-ups start right away. With a SearXNG-compatible search server set, the API and the web page
can search the web ([Web search](docs/DETAILS.md#web-search)). llama-swap is covered in
[LLAMA_SWAP](docs/LLAMA_SWAP.md).

## When something goes wrong

**My PC froze or got very slow the first time it started.**
It is loading the model into RAM and working out how many experts the GPU holds. Don't close the window; wait.
Still frozen after 10 minutes? Restart the PC, close other programs and try again. If it keeps happening, pick a
smaller size (Q2_0 or IQ2_XS).

**It stopped while downloading or installing.**
Run `xestrata` again. It continues where it stopped.

**It says it cannot find or use the GPU.**
Run `xestrata --setup`: it says what is missing and the command that installs it.

- NVIDIA GPUs run with the contrib-llvm packages only. For an AMD GPU, check also that it is one
  [XeStrata runs on](#amd-gpus).
- Check that your user can open the GPU's device (`/dev/dri/renderD*`, and `/dev/kfd` for an AMD GPU; the `render`
  group).
- The name shown is the card's product name. If no model number appears, `xestrata --check` also prints its PCI
  address.
- If the OS does not see a discrete GPU, check Above 4G Decoding and Re-Size BAR in the BIOS.

**Ubuntu's kernel has the broken SVM change.**
Ubuntu 26.04's 7.0.0 kernels from ABI 40 on, with the xe driver, break pages the GPU moves. When that applies,
the start log and About show a notice. Switch to Ubuntu 26.04's HWE kernel (`linux-hwe-7.3`), use Fedora 44 or 45,
or stay on a kernel without the error (7.0.0-38 or earlier). A container runs on the host's kernel, so Podman is no
escape.

**Setup says the driver or IGC is old; a VRAM allocation was refused.**
Some versions of Intel's GPU driver and IGC refuse allocations or run slower. Update them the way setup shows
(Intel's graphics PPA, Fedora 44 or 45, or Podman). When an allocation is refused, the engine allocates again in
smaller pieces; if the card stays in that state, restart the PC.

**It says XMX cannot be used; it is very slow and the disk light stays on.**
Without XMX it still runs, but prefill takes about 1.6 times as long. A disk light that stays on means the RAM is
not enough: close other programs or pick a smaller size.

**An answer stopped with "the engine stopped unexpectedly".**
Usually too little RAM. Send your message again: the engine starts again by itself. If it keeps happening, close
other programs.

**Port 8095 is already in use; the prompt exceeds the context.**
In the first case XeStrata is probably already running: look for its window, or choose another port with
`xestrata --port 8081`. In the second, start a new conversation or choose a longer context with `--setup`.

**Still stuck?**
See the [full troubleshooting table](docs/DETAILS.md#troubleshooting) (for image generation,
[IMAGE](docs/IMAGE.md#when-something-goes-wrong)). Give an LLM agent that can use your terminal the
[recovery and diagnosis instructions](docs/DIAGNOSE.md) and your symptoms.
If developer help is needed, open an [issue](https://github.com/MistVVK/XeStrata/issues) with the report, after
removing secrets and personal information.

## How it works

Models like this one normally run on servers with hundreds of gigabytes of GPU memory. XeStrata fits one on a
single GPU by **sharing the work across the whole PC**.

- **The model is a team of 24,576 small specialists ("experts"),** and each word needs only 10 of them.
- **The GPU** does the work every word needs and holds the few thousand experts used most often.
- **The RAM** holds every expert. When a word needs one the GPU does not have, **the CPU** computes it or it is
  carried to the GPU over PCIe.
- **The SSD** holds a large table, of which only a few rows are read per word.
- **Guess, then check:** a small helper guesses the next few words, and the big model checks them all at once.
  The big model always decides, so the quality of the answer does not change.
- **Long texts are read in large pieces** (up to 32,768 tokens at a time).

The two text engines and the image DiTs and VAEs share attention (XeFlash shared-KV decode), matrix products,
register-only Walsh-Hadamard transforms, expert placement and 64-row adaptive Copy+Hybrid speculation.
Intel's XMX, AMD's WMMA and NVIDIA's tensor cores are used; a GPU without matrix engines uses integer
dot-product instructions such as DP4a.
Runtime driver register-spill inspection (`--spill-scan`) and GPU hang protection (GPU failsafe) work across all three
GPU vendors.
Every part is explained in [docs/DETAILS.md](docs/DETAILS.md#how-it-works), and how it is done on Intel GPUs
in [docs/XE.md](docs/XE.md).

For long inputs, prefill sizes chunks to the GPU memory available and groups expert inputs on the GPU. Paged i4r/i6r KV blocks are read in compressed form; supported GPUs can read the pages selected by several queries together. See [Prefill and decode optimizations](docs/DETAILS.md#prefill-and-decode-optimizations) for details.

## For developers

Before sending a report or a pull request, read [CONTRIBUTING.md](CONTRIBUTING.md) (no dependence on the model
number, the licenses, the additional permission under GPL section 7, what goes in, and how to report).

- **Building:** the two build modes (free, contrib-llvm), what setup does, and how the deb, rpm and Windows 7z
  packages are made are in [docs/BUILD.md](docs/BUILD.md); the development tools are in
  [docs/DEVTOOLS.md](docs/DEVTOOLS.md).
- **The models:** versions, sizes and how setup recommends them are collected in [docs/MODELS.md](docs/MODELS.md).
- **Measuring the speed:** `xestrata --bench`, the upstream merges' measurements and the release table are in
  [docs/BENCH.md](docs/BENCH.md).
- **Rules:** [AGENTS.md](AGENTS.md) covers hardware independence, the lints (`tools/lint/run.sh`), the tests and
  the license notices. A pull request says which modes it was built in and on which GPUs and CPUs it ran,
  and states what the checks covered.
- **Upstream integration:** the changes of Strata up to 0.2.23 are carried over.
  Of the paths meant to be faster, those measured faster on the B70, the RTX 4070 or the RX 9060 XT are carried
  ([docs/XE.md](docs/XE.md#integration-through-strata-0220)).
- **The README and docs:** the Japanese ones (README.ja.md, docs/*.ja.md) are written first, and the English ones
  are their translations.

## Credits

- **The original software:** [Strata](https://github.com/Niko1221/Strata), by Niko1221 and the Strata contributors.
- **The models:** Qwen's Qwen3.8-Flash-Next, Qwen3.8-27B and Qwen3.5 families, ISTA-DASLab, UkisAI, Unsloth, agentionai,
  hiruhiru2005, SC117, yasakani-dev, Thinking Machines, shibadogcap (Usuzumi), Edge0, Baidu (ERNIE-5.5 and Unlimited-SVG),
  SaluteDevices (GigaChat 4 37B-A4B), Ornith AI, LLM-jp, SenseNova, Z.ai, Preferred Networks,
  alesha-pro's Looped-Qwen3.8-Flash-Next, sliderforthewin's Looped-Qwen3.8-27B, higa2515's and tamanekokoro's QSA indexers,
  and the authors of Qwen-Image-2.1, Mage-Flow, HunyuanImage 3.0, MOSS-Image, Anima, P-H3-Image and
  Nemotron-Labs-Image-30B-A3B, among others. The individual names and licenses are in
  [the models in full](docs/MODELS.md) and in [DETAILS's credits](docs/DETAILS.md#credits-and-licenses).
- **Components:** llama.cpp / ggml, oneMath, intel/llvm, YASAKANI, Sync-Strata, Edge0, radiance, vllm-hf-int4-g16-xpu,
  SageAttention, ai-toolkit, vLLM-Omni, jasontitus's loopedqwen (the looped models' base idea) and others. The list is in
  [third_party/main/README.md](third_party/main/README.md), and the licenses and the history in [NOTICE](NOTICE)
  and [DETAILS](docs/DETAILS.md#credits-and-licenses).
- Each model's own license applies to its files.

## License

XeStrata is free software. The code written for it, by MistVVK and the XeStrata contributors, is under the
[GNU Lesser General Public License, version 3 or later](COPYING.LESSER) (`COPYING.LESSER`, with `COPYING`), and
XeStrata as a combined work is distributed under that license. The code that comes from Strata and ggml /
llama.cpp (MIT) and the components below keep their own licenses.

- What is linked with a GPU or CPU maker's math library and with the operating system's C and C++ runtime
  libraries may be distributed as well: an additional permission under section 7 of the GPL, version 3, worded
  in [NOTICE](NOTICE).
- The patches to intel/llvm, the changes to oneMath and oneDNN, the AOTriton patch, the unmodified copies and the
  font and math-drawing components in `third_party/` keep their own licenses. `third_party/nonfree/` can be left
  out; XeStrata still builds and runs without it.
- Each package carries the license texts of the runtimes and libraries it contains. The models are not part of
  this repository.

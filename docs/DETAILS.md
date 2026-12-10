<!--
SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
-->
# XeStrata Reference (API, Features, and Troubleshooting)

English | [日本語](DETAILS.ja.md)

A reference covering APIs, web search, MCP, vision input, refusal-direction removal, local GGUFs, low-RAM mode,
troubleshooting, engine internals, and credits.
For installation see [INSTALL.md](INSTALL.md), for models see [MODELS.md](MODELS.md), for image generation see
[IMAGE.md](IMAGE.md), and for translation see [TRANSLATE.md](TRANSLATE.md).

> **Contents:** [API](#api) · [Web search](#web-search) · [MCP integration](#mcp-integration) · [Images](#images) ·
> [Refusal-direction removal (`--refusal-removal`)](#refusal-direction-removal---refusal-removal) ·
> [Local GGUFs and low-RAM mode](#local-ggufs-and-low-ram-mode) ·
> [When something goes wrong](#when-something-goes-wrong) · [How it works](#how-it-works) ·
> [Credits and licenses](#credits-and-licenses)

## API

Default address: `http://127.0.0.1:8095`. For LAN access, launch with `xestrata --host 0.0.0.0 --api-key <secret>`.

| Endpoint | Compatibility / purpose |
| --- | --- |
| `POST /v1/chat/completions` | OpenAI Chat Completions (streaming, tool calls, `response_format` JSON Schema) |
| `POST /v1/completions` | OpenAI Completions |
| `POST /v1/responses` | OpenAI Responses API (used by Codex CLI, etc.) |
| `POST /v1/messages` | Anthropic Messages API (used by Claude Code, etc.) |
| `GET /v1/models` | List loaded text and translation models |
| `GET /v1/skills` / `GET /v1/skills/<name>` | List or fetch built-in skills |
| `GET /health` / `GET /v1/status` / `GET /metrics` | Health, VRAM, batch slots, and live metrics |
| `POST /v1/images/*`, `/v1/videos*`, `/v2/translate`, `/v1/lora/*` | Images, SVG, video, translation, LoRA training (see dedicated guides) |

### Thinking depth and sampling

- **Thinking depth:** switch between **Off / Low / Medium / High** in the Web UI, terminal (`/think off|low|medium|high`),
  or API (`reasoning_effort` / Anthropic `output_config.effort`).
- **JSON Schema (structured output):** `response_format: {"type": "json_schema", ...}` uses bundled XGrammar
  (`STRATA_GRAMMAR`) for token-level grammar constraints and `jsonschema` for schema validation.
- **Conversation cache and eviction:** supports prompt caching (`--prompt-cache`), RAM/disk conversation eviction
  (`--conversation-cache-mib`, `--conversation-save`), compressed KV (`i4r` / `i6r` / `int8`), and automatic host-RAM KV
  streaming (`--kv-resident auto`).
- **Security:** when `api_key` is unset, requests with unknown `Host` headers (outside `localhost`, IPs, and
  `XESTRATA_ALLOWED_HOSTS`) or cross-origin requests are rejected to prevent DNS rebinding.

## Web search

Add a SearXNG-compatible endpoint in the model config JSON to enable the chat web-search tool:

```json
"web_search": {
  "url": "http://127.0.0.1:8888",
  "max_results": 5
}
```

## MCP integration

- **MCP client:** register external MCP servers (stdio or HTTP) in the config JSON to expose their tools in chat.
- **MCP server (`strata_mcp`):** expose XeStrata itself as an MCP server so external AI assistants can query status,
  chat, generate images, and translate.

## Images

`[Vision]` models (Qwen3.8-Flash-Next, Edge0, Inkling-2-Mini, Usuzumi-Inkling-2-Mini-A2.5B (v2), Qwen3.8-27B,
Ornith-1.5, Qwen3.6-35B-A3B, Qwen3.5-9B/2B/0.8B, SenseNova-Loop-9B) accept image input via the Web UI, terminal
(`/image <path>`), and OpenAI/Anthropic API image blocks (text-only on CPU-only runs).

- **Vision detail (`--vision-detail`):** choose `low`, `high`, or `xhigh` (defaults to `high` at 128K+ context, `low`
  below). Web UI and API requests can lower detail per image below the model's default.
- **Dynamic Vision Loan (`--vision dynamic`):** keeps vision VRAM at 0 while idle so the text engine can devote all
  available VRAM to its expert cache. When a request includes images, the engine temporarily borrows RAM-backed tail
  slots (or split USM pieces) from the expert cache to run the GPU vision encoder and restores the displaced experts
  from RAM immediately afterward, falling back to the CPU vision encoder when VRAM cannot fit.
- **Image embedding and visual prefix reuse:** encoded image embeddings are cached across requests (including in-engine
  handles for `SVM1` manifests), and conversation checkpoints are placed before and after the final image so replacing
  an image reuses the prefix of earlier images without re-prefilling them.

## Refusal-direction removal (`--refusal-removal`)

For supported non-abliterated models (Qwen3.8-Flash-Next, Edge0, Qwen3.8-27B, Inkling-2-Mini, Qwen4-35B-A3B),
`xestrata --setup` enables refusal-direction removal by default and fetches the matching control vector (`.gguf`
`cvec`) from Hugging Face with pinned revisions and SHA-256 verification into `<data>/models/cvec/`.

- **4-layer guard:** pre-abliterated models (SC117, huihui-ai, Usuzumi, IndrasMirror, etc.) automatically suppress
  `cvec` via name, family flag, metadata, and runtime checks to prevent double application.
- **Override:** pass `--refusal-removal off` to disable, or append `:<scale>` to adjust strength (default is `1.3` for
  Qwen3.8-27B and `1.0` for the other supported models, including Qwen4-35B-A3B's SC117 `P3` rank-2 split vector).

## Local GGUFs and low-RAM mode

- **Local GGUFs (`--gguf`):** register any local GGUF with `xestrata --setup --gguf <file> --name <name>` (or "Install
  from files on this PC" in the GUI). Bundled `gguf-radar` runs static GGUF structure and Jinja2 template security
  checks before loading.
- **Low-RAM mode (`--low-ram` / `--mmap-experts`):** streams experts from SSD via `mmap` when the model exceeds system
  RAM (NVMe SSD recommended).
- **Sharing memory with other apps:** use Web UI Unload, `idle_s` auto-stop, or `--image-gpu-policy` (`shrink` /
  `unload`) to release VRAM and RAM when idle or running other workloads.

## When something goes wrong

| Symptom / log | Cause and fix |
| --- | --- |
| `IGC's GEP simplification is off` | Works around an Intel Graphics Compiler (IGC) 2.27-2.30 miscompile on Xe2+ GPUs (5-10% slower 1K decode). For full speed, use Fedora 44 / 45, Podman ([INSTALL](INSTALL.md#podman)), or Ubuntu HWE kernel + Intel graphics PPA |
| `lacks the fix of the xe driver's CVE-2026-68264` | Running kernel's `xe` driver lacks the CVE-2026-68264 fix; update the host kernel and reboot |
| Crash or leak on Ubuntu 26.04 kernel 7.0.0 ABI 40+ | Kernel `drm/pagemap` bug; switch to Ubuntu HWE (`linux-hwe-7.3`), Fedora 44 / 45, or kernel 7.0.0-38 or earlier |
| Intel GPU refuses VRAM allocation | `compute-runtime` older than 26.22 (Ubuntu 26.04 ships 26.05); engine retries in pieces, but a reboot or driver update (Fedora 44 / 45, Podman, HWE + PPA) may be needed |
| `Resizable BAR looks off` | Enable Above 4G Decoding and Resizable BAR in BIOS |
| `... rocBLAS ... has no code for gfx...` | Installed ROCm lacks code for your GPU; see [AMD GPUs](../README.md#amd-gpus) and use Fedora 44 / 45, Podman (ROCm 10.1), or AMD's `/opt/rocm` |
| `the engine stopped unexpectedly` | Usually out of RAM; close other apps, pick a smaller quantization, or enable `--low-ram` |
| Port 8095 already in use | Another XeStrata instance or app holds 8095; pass `xestrata --port 8081` |

## How it works

- **Two text engines, shared compute parts:** Qwen3.8-Flash-Next uses `src/program/generate.cpp` and other LLMs use the
  plain engine (`src/program/plain_generate.cpp` / `src/core/plain_model.cpp`), sharing attention (XeFlash), matrix
  products (`prefill::Gemm`, `iq_mmq`, `i8_gemm`), row ops, QK norm / RoPE, Walsh-Hadamard transforms, compressed KV,
  VRAM budgeting, and GPU hang failsafe with the image engine.
- **Adaptive expert cache:** hot experts stay in VRAM while misses run on CPU (AVX2 / AVX-512) or stream over PCIe;
  learned placement profiles carry across restarts.
- **Hardware independence:** execution paths and tile sizes are derived at run time from CPUID and SYCL device queries
  rather than vendor or product names.

## Credits and licenses

- **Core license:** code written for XeStrata by MistVVK and contributors, and the combined work, are under
  **LGPL-3.0-or-later** (`COPYING.LESSER`, `COPYING`), with GPL v3 section 7 additional permission for linking vendor
  math libraries and OS runtimes in [NOTICE](../NOTICE).
- **Upstream and libraries:** [Strata](https://github.com/Niko1221/Strata) by Niko1221 and contributors (MIT), ggml /
  llama.cpp (MIT), oneMath, oneDNN, intel/llvm, XGrammar, AOTriton, YASAKANI, Sync-Strata, Edge0, radiance,
  vllm-hf-int4-g16-xpu, SageAttention, ai-toolkit, vLLM-Omni, py3langid, gguf-radar, mermaid, and KaTeX (full list:
  [third_party/main/README.md](../third_party/main/README.md)).
- **Model authors:** Qwen team, ISTA-DASLab, UkisAI, Unsloth, agentionai, hiruhiru2005, SC117, yasakani-dev,
  StillDeadcode, Thinking Machines, shibadogcap (Usuzumi), Edge0, Baidu (ERNIE-5.5, Unlimited-SVG), SaluteDevices
  (GigaChat 4), Ornith AI, LLM-jp, SenseNova, Z.ai, Preferred Networks (PLaMo 3 Translate), alesha-pro, sliderforthewin,
  higa2515, tamanekokoro, Microsoft, Tencent, OpenMOSS, CircleStone Labs, PrunaAI, NVIDIA, ByteDance Seed, and other
  upstream authors (each model carries its own license).

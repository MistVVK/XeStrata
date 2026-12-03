<!--
SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
-->
# Concurrent Requests (Batch Slots)

English | [日本語](BATCHING.ja.md)

`"parallel"` (engine `--batch N` / `--slots N`) keeps up to N conversations open and decodes them **together**,
sharing dense weights, shared experts, the output head, and common experts per window to reduce queuing latency for
multiple clients.

The default is `"auto"` (one request at a time), because slot sessions take VRAM from the expert cache and would slow
down single-user decode.

## Enabling and options

```json
"parallel": "auto"   // default: one at a time (no batch slots)
"parallel": 2        // start with 2 slots (or xestrata --setup --parallel 2)
"parallel": 1        // force single-request mode
```

| Option / variable | Meaning |
| --- | --- |
| `--batch N` / `--slots N` (2-16) | Concurrent decode slots (9+ widens window to 16 rows automatically; capped to what fits in VRAM) |
| `--batch-groups G\|auto` | With layer split, divide slots into G pipelined groups across GPUs ([MULTIGPU](MULTIGPU.md)) |
| `--batch-mtp` / `--no-batch-mtp` | ON by default with `--mtp`; verifies 1 MTP draft per slot (`XESTRATA_BATCH_MTP=0` disables) |
| `XESTRATA_PIPED_MTP=N` | Opt-in: verify up to N MTP drafts per slot inside `--batch-groups >= 2` pipelines (recommended `=1`) |
| `XESTRATA_PIPE_ADAPT_EVERY=N` | Opt-in: run expert-cache adaptation every N pipelined windows |
| `XESTRATA_BATCH_DECODE_SHARE` | Decode time share interleaved between prefill chunks (default `0.5`) |
| `XESTRATA_PARALLEL_SOLO=0` | Disable returning to the solo MTP path when only 1 active slot remains |

- Active slot count is logged as `INFO batch_slots=N` and exposed at `GET /v1/status` (`concurrency.serving`).
- At 32K context with int8 KV, each slot uses ~0.6 GB VRAM (or pinned RAM when `--kv-resident N` is set).

## How slots work

- **Single request:** runs on the solo path (full MTP speculative decoding) for maximum single-stream speed.
- **Second request arrives:** moves the first request into a batch slot without re-reading its prompt (uses the prompt
  cache; `--prompt-cache 0` forces re-read) and decodes both together.
- **Chunk interleaving and yielding:** active slots decode between prefill chunks; if a prompt less than half as long
  is waiting, `BYIELD` pauses the long prefill at a chunk boundary to admit the short request first (up to 2 yields per
  request).
- **Slot caching:** finished slots keep their session and checkpoint for subsequent turns of the same conversation or
  matching `prompt_cache_key`.
- **Cache adaptation:** hot experts adapt every `--adapt-every` windows (default 4); pass `--adapt-every 1000000` for
  deterministic comparison runs.
- **Plain engine:** plain models (Qwen3.6-35B-A3B, Ornith-1.5, etc.) support the same `--batch` protocol (`BGEN` /
  `BSTOP` / `BYIELD`).

<!--
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later
-->
# Translation

English | [日本語](TRANSLATE.ja.md)

XeStrata serves a dedicated translation model alongside the text model from the same server.
Translation runs on `xestrata-engine` across Intel, AMD, and NVIDIA GPUs as well as CPUs.
The translation engine starts on the first request, stops after being idle, and does not block the text model's queue.

> **Contents:** [Models](#models) · [Setup](#setup) · [GPU and memory](#gpu-and-memory) · [Web UI](#web-ui) ·
> [API](#api) · [Configuration](#configuration) · [Licenses](#licenses)

## Models

Uses Preferred Networks' **PLaMo 3 Translate** (53 languages). Japanese output supports plain and polite formality.

| `--translate` | Model (Q4_K_M) | Download | Notes |
| --- | --- | ---: | --- |
| `auto` (default) | `2b` if RAM allows, else `0.8b` | — | Default choice |
| `2b` | [PLaMo 3 Translate 2B](https://huggingface.co/pfnet/plamo-3-translate-2b-GGUF) | 1.8 GB | Everyday translation (recommended) |
| `0.8b` | [PLaMo 3 Translate 0.8B](https://huggingface.co/pfnet/plamo-3-translate-0.8b-GGUF) | 0.6 GB | Low-RAM / low-VRAM systems |
| `8b` | [PLaMo 3 Translate 8B](https://huggingface.co/pfnet/plamo-3-translate-8b-GGUF) | 5.3 GB | Highest quality, slowest |
| `no` | none | — | Disable translation |

## Setup

```bash
xestrata --setup --translate auto     # from source: ./setup.sh --setup --translate auto
```

- Model files are stored under `models/translate/` in the data folder with pinned revisions and SHA-256 verification.
- Interactive setup asks for the translation model right after image models; the GUI (`xestrata.exe` on Windows,
  `xestrata gui` on Linux) offers the same option.
- Pass `--translate no` to disable translation.

## GPU and memory

Choose the execution target with `--translate-gpu`:

| Value | Target |
| --- | --- |
| `auto` (default) | Image GPU if configured, else the text model's GPU |
| `same` | Text model's GPU |
| `cpu` | CPU |
| `<PCI address>` | Specific GPU reported by `xestrata --check` |

- Only layers that fit in free VRAM are loaded on the GPU; the rest run on the CPU without shrinking the text model's
  VRAM.
- Shares the per-GPU VRAM ledger with image jobs; once an image job frees VRAM, layers reload onto the GPU before the
  next translation.

## Web UI

When a translation model is installed, the **Translate** tab appears at `http://127.0.0.1:8095`.
Select source language (or auto-detect), target language, Japanese formality, optional context, and a glossary
(`source => target`); output streams live.

## API

Uses the server's shared `api_key` (`--api-key`). Accepts `Authorization: DeepL-Auth-Key <key>` for DeepL, body
`api_key` for LibreTranslate, and `Authorization: Bearer <key>` / `x-api-key` everywhere. Source language detection uses
bundled [py3langid](https://github.com/adbar/py3langid) (supports all 53 languages except Cebuano, which must be named
explicitly).

### DeepL-compatible (`POST /v2/translate`, `GET /v2/languages`)

```bash
curl http://127.0.0.1:8095/v2/translate -H 'Content-Type: application/json' \
  -d '{"text": ["Hello, world."], "target_lang": "JA", "formality": "more"}'
```

- Accepts JSON or `application/x-www-form-urlencoded` up to 128 KiB.
- Supports `text`, `target_lang`, `source_lang`, `formality` (`more`/`prefer_more` = polite, `less`/`prefer_less` =
  plain), `context`, `tag_handling` (`html`/`xml`), and `glossary_entries` (`{"source": "target"}`; `glossary_id`
  returns 400).
- Chinese uses `ZH` / `ZH-HANS` (Simplified) and `ZH-HANT` (Traditional).

### LibreTranslate-compatible (`POST /translate`, `POST /detect`, `GET /languages`, `GET /frontend/settings`)

```bash
curl http://127.0.0.1:8095/translate -H 'Content-Type: application/json' \
  -d '{"q": "Bonjour le monde", "source": "auto", "target": "ja"}'
```

- Accepts `q` (string or array), `source` (`auto` to detect), `target`, `format` (`text`/`html`), and `api_key`.
- HTML mode preserves tags and skips `<code>`, `<pre>`, `<script>`, `<style>`, and `translate="no"`.

### OpenAI-compatible (`POST /v1/chat/completions`, `POST /v1/completions`)

Set `model` to the translation model name (e.g., `plamo-3-translate-2b`, listed by `GET /v1/models`):

```bash
curl http://127.0.0.1:8095/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "plamo-3-translate-2b",
  "messages": [{"role": "user", "content": "The weather is nice today."}],
  "chat_template_kwargs": {"target_lang": "ja", "form": "polite"}}'
```

- `chat_template_kwargs` accepts `target_lang`, `source_lang`, `form`, `context`, and `glossary`.
- Engine state is reported under `translation` in `GET /health`.

## Configuration

Editable keys under `"translate"` in the model config JSON:

| Key | Default | Meaning |
| --- | --- | --- |
| `gpu` | `auto` | Execution target (same as `--translate-gpu`) |
| `max_context` | `8192` | Maximum combined source + target tokens per request |
| `idle_s` | `600` | Seconds of inactivity before stopping the engine |
| `threads` | `0` | CPU thread count (`0` = automatic) |

## Licenses

- PLaMo 3 Translate weights use the **PLaMo Community License** (not free software: free for personal/non-commercial
  use; registration required for businesses under 1B JPY annual revenue; separate contract above). Read the
  [PLaMo Community License](https://plamo.preferredai.jp/info/plamo-community-license-en) before use.
- `py3langid` is bundled under BSD-3-Clause (`third_party/main/py3langid/`).

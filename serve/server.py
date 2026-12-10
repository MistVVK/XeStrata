# SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
# SPDX-FileCopyrightText: 2026 ArcHitecture contributors
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
"""serve/server.py - plan v0.3 P8: OpenAI and Anthropic endpoints over any engine that maps token ids to tokens.

    python -m serve.server --engine mock --port 8095            (a scripted engine, for clients and tests)
    python -m serve.server --engine xestrata --config xestrata-<model>.json --port 8095   (the real engine, resident)

Endpoints: POST /v1/chat/completions (OpenAI, stream and non-stream), POST /v1/messages (Anthropic, stream and
non-stream), GET /v1/models, GET /models, GET /props, GET /slots, GET /health, GET /mcp. One sequence at a time
behind a FIFO (plan: one resident sequence).
Image generation (optional, when the config has an "images" section): POST /v1/images/generations and
/v1/images/edits (OpenAI's shapes, plus seed) run the image model setup --images installed (Qwen-Image-2.1-Turbo,
Qwen-Image-2.1 or Mage-Flow) on XeStrata's own image engine (xestrata-image, resident after the first image), one job at
a time on the GPU the text engine uses (serve/images.py; docs/IMAGE.md).
Tools from MCP servers (serve/mcp.py, `"mcp_servers"` in the config or --mcp-config) are offered only to requests that
ask for them with `"strata_mcp": true` - the web app does; other clients see exactly the API they always saw.
Images (optional, when the config has a "vision" entry): OpenAI image_url parts and Anthropic image blocks (base64
data, http(s) URLs or local file paths) go through `xestrata-vision` (the model's mmproj file) and reach the engine as
embeddings (`GENI`).  JPEG/PNG/BMP/GIF go straight in; WebP, TIFF, AVIF, ... (agents like omp send WebP) are
converted to PNG first with Pillow.
A request whose prompt alone does not fit the engine's context is REJECTED with 400, never truncated.  When the prompt
fits but prompt plus max tokens does not (Claude Code asks for 32000, the Harness for 16384), max tokens is shortened to
the room left (less CTX_SLACK) and the thinking budget follows it; `--no-fit-max-tokens` / `"fit_max_tokens": false`
brings back the strict 400 of llama.cpp.
An unset (or 0, or -1) max tokens means "unlimited": whatever the prompt leaves of the context.

The engine boundary is `Engine.generate(prompt_ids, max_new, sampling, cancel) -> iterator of token ids`.
`StrataEngine` keeps one `xestrata-engine --serve` process resident (weights, expert arena and VRAM tier load once) and
talks to it over stdin/stdout; `MockEngine` is a scripted stand-in that makes every API path testable without a GPU.
"""
from __future__ import annotations

import _thread
import argparse
import contextlib
import contextvars
import collections
import base64
import hashlib
import hmac
import codecs
import json
import math
import os
import queue
import re
import select
import shutil
import signal
import socket
import socketserver
import stat
import struct
import subprocess
import sys
import tempfile
from collections import OrderedDict
import threading
import time
import unicodedata
import urllib.request
import uuid
from http.client import HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Iterator, Protocol, cast
from urllib.parse import parse_qs, unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))   # run as a script (run-<model>.sh) as well as a module
SETUP_CMD = "xestrata" if (ROOT / "PACKAGED").is_file() else "./setup.sh"   # a deb or rpm package's command (setup.py)
from serve.frontend import (CALL_START, THINK_END, ChatTemplate, Event, GlmOutputParser, HarmonyParser,  # noqa: E402
                            OutputParser, ToolCall, allowed_tools, anthropic_format, anthropic_to_messages,
                            anthropic_tools, custom_tool_names, forced_call, images_of, legacy_function_call,
                            legacy_functions,
                            literal_tags, thinking_signature, mark_think_literals,
                            openai_to_messages, require_messages, tool_choice_of, unmark_think_literals)
from serve.mcp import McpCancelled, McpHub, hub_from_config  # noqa: E402
from serve import hardware, option_values, runconfig, sampling  # noqa: E402
from serve import places  # noqa: E402
from serve import downgrades  # noqa: E402
from serve import model_terms  # noqa: E402
from serve import notices  # noqa: E402
from serve import envvars, ernie5_5_kind, inkling_dialect, inkling_kind  # noqa: E402
from serve import autotune  # noqa: E402
from serve import search as search_api  # noqa: E402
from serve import skills as skills_api  # noqa: E402
from serve import tool_parallel  # noqa: E402
from serve.webfiles import subtree_file as web_subtree_file  # noqa: E402
from serve import logit_bias as bias_api  # noqa: E402
from serve import kernel_check  # noqa: E402
from serve import telemetry  # noqa: E402
from serve import device_libs  # noqa: E402
from serve import release_check  # noqa: E402
from serve import loop_guard  # noqa: E402
from serve import debuglog  # noqa: E402
from serve import script_guard  # noqa: E402
from serve import context_compress  # noqa: E402
from serve.structured import (StructuredOutputError, answer_grammar, checked_calls, constrained_tools,  # noqa: E402
                              call_names_grammar, extract_json, prepare_format, strict_schemas, tool_grammar,
                              validated_json)
from serve import responses as responses_api  # noqa: E402
from serve.responses import ResponsesError, error_body as responses_error_body  # noqa: E402
from serve import images as images_api  # noqa: E402
from serve import image_aux, vision_splice  # noqa: E402
from serve import image_controls as controls_api  # noqa: E402
from serve import image_regions as regions_api  # noqa: E402
from serve import image_vectorize as vectorize_api  # noqa: E402
from serve import videos as videos_api  # noqa: E402
from serve import lora_train as lora_train_api  # noqa: E402
from serve import loras as lora_api  # noqa: E402
from serve import translate as translate_mod  # noqa: E402
from serve import translate_api  # noqa: E402
from serve import vram_ledger  # noqa: E402
from serve import idle_watch  # noqa: E402
from serve import disk_watch  # noqa: E402
from serve import line_process  # noqa: E402
from serve import conversation_cache  # noqa: E402
from serve import deep_sleep  # noqa: E402
from serve import reader_room  # noqa: E402
from serve import winjob  # noqa: E402
from serve import documents as documents_api  # noqa: E402
from serve import image_source  # noqa: E402
from serve import live as live_mod  # noqa: E402
from serve import totals as totals_api  # noqa: E402
from serve.line_process import end_gpu_process, popen  # noqa: E402

KEEP_CKPT_KEY = "_xestrata_keep_ckpt"  # internal: keep the slot's prompt-end checkpoint on a later pass (ckpt=0)
DEFAULT_KEEPWARM_S = 25.0


def normalize_tools(tools):
    """Recursively key-sort dicts inside a tool list (preserving list order) for stable prefix-cache keys."""
    def norm(v):
        if isinstance(v, dict):
            return {k: norm(v[k]) for k in sorted(v, key=str)}
        if isinstance(v, list):
            return [norm(x) for x in v]
        return v
    return norm(tools) if tools else tools


def _percentile(vals: list[float], q: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    return round(s[min(len(s) - 1, int(round(q * (len(s) - 1))))], 1)


def keepwarm_setting(cfg: dict, cli_value: float | None = None) -> float:
    """Resolve keepwarm interval in seconds (0 = off; bool true -> DEFAULT_KEEPWARM_S)."""
    raw = cli_value if cli_value is not None else cfg.get("keepwarm")
    if raw is None or raw is False or raw == "":
        return 0.0
    if raw is True:
        return DEFAULT_KEEPWARM_S
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        v = float(raw)
        if not math.isfinite(v) or v < 0:
            raise ValueError(f'"keepwarm" must be false, true, or a number >= 0, not {raw!r}')
        return v
    raise ValueError(f'"keepwarm" must be false, true, or a number >= 0, not {raw!r}')


IM_END = "<|im_end|>"
IMAGE_PAD = "<|image_pad|>"


def listen_problem(host: str, port: int, e: OSError, windows: bool = os.name == "nt") -> str:
    """#769: why the server cannot listen.  Only an address that is taken says "already in use"; anything else (a port
    Windows keeps reserved, an address this PC does not have, no permission) says what the OS said.  `windows`: the
    system this sentence is for (the tests give both)."""
    import errno
    code = getattr(e, "winerror", None) or e.errno
    if code in (errno.EADDRINUSE, 10048):
        return (f"port {port} is already in use - is XeStrata (or another server) already running? "
                f"Close it, or start this one with a different --port")
    what = e.strerror or str(e)
    if code in (10013, errno.EACCES):
        if windows:              # Windows keeps whole ranges of ports for Hyper-V, WSL and Docker (upstream 8768e95f)
            hint = ("Windows may keep this port for itself (see `netsh int ipv4 show excludedportrange protocol=tcp`) "
                    "or a firewall rule forbids it: start this one with a different --port")
        else:                    # Linux and macOS keep none of them: below 1024 is where a privilege is needed
            hint = (f"this system does not let XeStrata use port {port}: on Linux and macOS, ports below 1024 need "
                    "administrator rights. Start this one with a different --port, for example 8801")
    elif code in (10049, errno.EADDRNOTAVAIL):
        hint = f"{host} is not an address of this PC: check \"host\" in the model's xestrata-<model>.json or --host"
    else:
        hint = "check --host and --port"
    return f"cannot listen on {host}:{port}: {what} [{code}]. {hint}"


def combined_embeddings_path(vision_dir: Path, nbytes: int) -> Path:
    """#874: where one request's combined image-embeddings file goes.  Every request with images rewrites it (it is
    deleted after the request), which on a disk is steady heavy writing: on Linux it goes to /dev/shm when that has
    room (the engine reads it back at once), on Windows the file is opened short-lived (the cache is not forced out
    to the drive).  Anywhere else, or when /dev/shm is too small (Docker's default is 64 MB), it stays in the encoder's
    own directory, as before."""
    name = f"req-{uuid.uuid4().hex[:12]}.sve"
    shm = Path("/dev/shm")
    if os.name != "nt" and shm.is_dir() and os.access(shm, os.W_OK):
        try:
            if shutil.disk_usage(shm).free > 2 * nbytes + (16 << 20):
                return shm / f"xestrata-vision-{os.getpid()}-{name}"
        except OSError:
            pass
    return Path(vision_dir) / name


def write_temporary(path: Path, parts: list) -> None:
    """#874: write `parts` (files) one after the other into `path`; on Windows with FILE_ATTRIBUTE_TEMPORARY
    (os.O_SHORT_LIVED), so the file normally never reaches the drive before it is deleted."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0) | getattr(os, "O_SHORT_LIVED", 0)
    with os.fdopen(os.open(path, flags, 0o600), "wb") as f:
        for part in parts:
            f.write(Path(part).read_bytes())


# #458: the trailing effort turn ("effort_position": "end"); low is the template's own sentence, medium (which the
# template says nothing for: no xhigh sentence is medium there) says it, since the xhigh one stays at the top
EFFORT_TURN = "<|im_start|>system\n{}<|im_end|>\n"
EFFORT_TEXT = {"low": "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the "
                      "conclusion without unnecessary elaboration.",
               "medium": "Reasoning effort is set to medium. Think as much as the task needs, without unnecessary "
                         "elaboration.",
               # the template's own xhigh sentence (chat_template.jinja), which #728's recovery swaps for the low one
               "xhigh": "Reasoning effort is set to xhigh. Please think carefully through the task, validate key "
                        "assumptions, consider plausible alternatives, and prioritize correctness, consistency, and "
                        "clarity in the final answer."}
VISION_START = "<|vision_start|>"
# #606: a reply that repeats one token this many times in a row is ended there ("length"): a model in a loop, or a
# broken state that answers one token forever (an issue saw 36,689 tokens of "!"). The config's "repeat_stop_tokens"
# sets it; 0 turns it off.
REPEAT_STOP_TOKENS = 256
# 0.1.45: from this max_tokens on, thinking without a budget is closed early enough to leave room to answer
ANSWER_ROOM_MIN_CAP = 1024
FIT_MIN_ROOM = 1024          # 台帳 0828 (#5924): fit_max_tokens never shortens below room for an answer


def fit_floor(ctx: int) -> int:
    """The least room fit_max_tokens shortens to: FIT_MIN_ROOM, at most a quarter of a small context."""
    return max(1, min(FIT_MIN_ROOM, (ctx - CTX_SLACK) // 4))


# #984: the tokens kept for the answer when a thinking budget is cut down to fit max_tokens
ANSWER_RESERVE_MIN = 512
# Inkling-2-Mini default thinking budget by level (upstream 39b8407c43, #6612) and re-wrap cap (#7084)
INKLING_BUDGET_BY_EFFORT = {
    "none": 1024, "minimal": 1024, "low": 2048, "medium": 4096, "high": 8192, "xhigh": 16384, "max": 16384,
}
INKLING_ROOM_MIN_CAP = 16
NO_ANSWER_LENGTH = (
    "[No answer: the model used all of the reply's token limit while thinking. Ask again with a higher max_tokens "
    "or a lower thinking budget (reasoning_budget_tokens).]"
)
NO_ANSWER_STOP = "[No answer: the model ended its reply without writing one. Ask again, or rephrase.]"
INKLING_REWRAP_BUDGET = 512
INKLING_ANSWER_OPENER = "<|message_model|><|content_text|>"
# #123: what closes the thinking when it reaches reasoning_budget_tokens (the model's own end-of-thinking tag after it)
# #1053 (opt-in "reasoning_close_retry": true): a reply that ends on its stop token still inside <think>, with no answer
# and no call, is continued once with the thinking closed (the same way the budget's wrap-up closes it)
REASONING_CLOSE = "\n</think>\n\n"
REASONING_WRAP_UP = "\n\nI have thought about this long enough; time to give my answer.\n</think>\n\n"
# #728: opt-in handling of reasoning that repeats whole passages (which the single-token guard above cannot see).
# "reasoning_loop_recovery": "stop" ends the reply there; "recover" (or true) goes on from the same output with the
# low-effort instruction in place of the xhigh one.  Both off by default.
HIGH_EFFORT = EFFORT_TEXT["xhigh"]
LOW_EFFORT = EFFORT_TEXT["low"]
LOOP_CHECK_EVERY = 512           # output tokens between two looks at the reasoning (at a clean parser boundary)
LOOP_COVERAGE = 0.25             # the share of the last 2,000 words inside 12-word passages seen three times
LOOP_HISTORY_WORDS = 30000       # how far back the passages are counted (bounds the cost of a look)
LOOP_TAIL_CHARS = 2048           # chars at the end of the reasoning also checked for a short period (#1753)
LOOP_TAIL_PERIOD = 64            # a period at most this long in that tail reads as a fully repeated window
# the loop guard (serve/loop_guard.py, from Project Maya): the answer it gets when it ends one before any answer text
# (never a silent end after the thinking)
LOOP_STOP_NOTE = "(The answer was stopped: the model kept repeating itself.)"


def reasoning_repeat_coverage(text):
    """Coverage of recent words by 12-word passages seen at least three times.

    Only reasoning is supplied. The history (the last LOOP_HISTORY_WORDS words) detects repeated verification passes
    separated by long code drafts; the recent window excludes old repetitions.  #1753: a loop can also be one long
    word (a 24k-digit string cycling an 11-digit pattern): the word split makes it a single word and no word count
    grows, and #606's token run never grows either (the tokenizer has no multi-digit tokens), so before the word
    count the last LOOP_TAIL_CHARS chars are checked for a period of at most LOOP_TAIL_PERIOD, and a periodic tail
    reads as full coverage: it is all of the recent output, repeated.
    """
    tail = text[-LOOP_TAIL_CHARS:].lower()
    if len(tail) == LOOP_TAIL_CHARS and any(tail[p:] == tail[:-p] for p in range(1, LOOP_TAIL_PERIOD + 1)):
        return 1.0
    words = re.findall(r"\w+|[^\w\s]", text.lower())[-LOOP_HISTORY_WORDS:]
    width, window = 12, 2000
    if len(words) < window:
        return 0.0
    grams = [tuple(words[i:i + width]) for i in range(len(words) - width + 1)]
    counts = collections.Counter(grams)
    start = max(0, len(words) - window)
    covered = set()
    for i in range(start, len(grams)):
        if counts[grams[i]] >= 3:
            covered.update(range(i, i + width))
    return len(covered) / (len(words) - start)


def focused_recovery_prompt(tok, ids, generated):
    """The prompt's ids with the xhigh effort sentence of the first system message replaced by the low one, then
    every token generated so far.  A splice of token ids: the prompt is never decoded and encoded again, so a literal
    `</think>` or vision marker in it (#537, #554) stays what it was.  None when the sentence is not there as whole
    tokens in the first system message (a user's text never counts).  No answer or end-of-thinking is inserted."""
    end = tok.encode(IM_END, parse_special=True)
    if len(end) != 1 or end[0] not in ids:
        return None
    head = ids[:ids.index(end[0])]
    if not tok.decode(head).startswith("<|im_start|>system\n"):
        return None
    old, new = tok.encode(HIGH_EFFORT, parse_special=False), tok.encode(LOW_EFFORT, parse_special=False)
    for i in range(len(head) - len(old) + 1):
        if head[i:i + len(old)] == old:
            return ids[:i] + new + ids[i + len(old):] + list(generated)
    return None


LOOPBACK_NAMES = ("localhost", "127.0.0.1", "::1")
QUEUE_BEAT_S = 10.0         # a request waiting for the single turn sends a keep-alive this often (#1619)
KEEPALIVE_S = 10.0          # a held-back tool argument leaves the stream quiet: ping at least this often
CTX_SLACK = 8               # `xestrata-engine --serve` rejects prompt + max_new + 8 > context: the same margin here


class ContextOverflow(ValueError):
    """A request that does not fit the context (a 400 on every API).  It keeps the numbers, so /v1/messages can also
    say it the way Anthropic's API does: a client that decides from the wording (Claude Code compacts on "prompt is
    too long", and shortens max_tokens on "input length and `max_tokens` exceed context limit") then does what it does
    for Anthropic's own error (#4838)."""

    def __init__(self, text, *, prompt, context, max_new=None, min_room=None):
        super().__init__(text)
        self.prompt, self.context, self.max_new, self.min_room = prompt, context, max_new, min_room

    def anthropic_text(self) -> str:
        if self.min_room:              # 台帳 0828: room left, but less than an answer needs: the client should compact
            return (f"prompt is too long: {self.prompt} tokens > {self.context - CTX_SLACK - self.min_room} "
                    f"maximum; {self}")
        room = self.context - CTX_SLACK
        if self.max_new is None or self.prompt > room - 1:   # the prompt alone leaves no room
            return f"prompt is too long: {self.prompt} tokens > {room - 1} maximum; {self}"
        return f"input length and `max_tokens` exceed context limit: {self.prompt} + {self.max_new} > {room}; {self}"


# The live tok/s is a rate over a window, not a mean since the first token: a mean reads ~1/elapsed at the first
# token (the Monitor showed five-digit numbers) and then undershoots for the first second of every answer.
RATE_WINDOW_S = 2.0
RATE_MIN_SPAN_S = 0.25      # younger than this there is no rate yet: the mean so far, with the span floored here
# #481: a running request whose engine prints nothing (no T, PP or any other line) for this long has lost step with the
# server (the engine's main thread waits, untimed, for its next command): the engine is ended and the request fails;
# the next request starts it again.  The config's "engine_silence_s" sets it (0: wait forever, as before).
ENGINE_SILENCE_S = 300.0
# Disk sessions: the longest allowance an engine may announce (`SWAIT <phase> <s>`) for one step that blocks in a
# single call (a file flush, the host->device transfer); the engine's own bound is the same (session_phase_limit_s).
SESSION_WAIT_MAX_S = 3600
# ... except while a prompt is read: a PP line comes once per chunk (up to 32768 tokens with --prefill auto, issue
# #282), and the slowest PCs read ~100 tok/s, so a first chunk can take minutes before the first line.  Until the first
# PP the wait adds the chunk's tokens at PP_FLOOR_TOK_S; after one, a chunk may take PP_SLACK x the last one's time.
PP_CHUNK_MAX = 32768
PP_FLOOR_TOK_S = 50.0
PP_SLACK = 3.0
# Reads that had no timeout (#1317).  A blocking read of the image encoder's pipe or of the engine's READY line that
# never returned held the request turn for good: the engine then sat idle in its command loop, so no watchdog could
# fire and every later request queued behind it (the "lost step" class of #481).  Generous on purpose: a cold model
# load, a slow disk or a slow CPU encode is not a hang.  Only a process that says nothing at all for this long is
# ended; the next request starts it again.
# XESTRATA_ENGINE_READY_S / XESTRATA_VISION_READY_S / XESTRATA_VISION_ENCODE_S override them (0 = wait for ever, as
# before).


def _timeout_env(name: str, default: float) -> float | None:
    try:
        v = float(envvars.get(name) or default)
    except ValueError:
        v = default
    return None if v <= 0 else v


# #1317 part 2: the quick watchdog for a FROZEN engine.  engine_silence_s (above) is generous on purpose: a slow PC
# reads a prompt chunk for minutes without a line.  But an engine that prints nothing for ENGINE_STALL_S and also uses
# no CPU time and moves no bytes of I/O in that time is not slow, it is idle or frozen (a deadlock in a CUDA call, a
# driver stall, a lost step), and waiting longer cannot help: it is ended, and the next request starts it again.  An
# engine that is silent but still working is never ended by this, only reported once (the recommendation:
# engine_silence_s, or this variable). XESTRATA_ENGINE_STALL_S overrides it (0 = off).  Needs psutil (setup installs
# it); without it nothing is ended.
ENGINE_STALL_S = _timeout_env("ENGINE_STALL_S", 90.0)
# #4271 (upstream), part 1: a streaming client that stops reading (a hung process, a network that dropped) leaves the
# thread that writes to it blocked once the socket buffers are full, and that thread holds the engine's turn.  A write
# that makes no progress for this long ends the request as a disconnect (the engine is stopped, the turn given back).
# XESTRATA_STREAM_WRITE_TIMEOUT_S=0: no limit, as before.
STREAM_WRITE_TIMEOUT_S = _timeout_env("STREAM_WRITE_TIMEOUT_S", 60.0) or 0.0
# --batch: new requests take the control lines (one prompt read at a time) short prompts first: a prompt of at most
# XESTRATA_ADMIT_SHORT_FIRST tokens goes before longer ones (opt-in; unset or 0: whoever gets the lock first), and a
# longer one that waited XESTRATA_ADMIT_MAX_WAIT_S (default 30) counts as short.  A chat question then waits for the one
# read in progress, not for every agent read that came before it.
try:
    ADMIT_SHORT_FIRST = max(0, int(envvars.get("ADMIT_SHORT_FIRST") or 0))
except ValueError:
    ADMIT_SHORT_FIRST = 0
ADMIT_MAX_WAIT_S = _timeout_env("ADMIT_MAX_WAIT_S", 30.0) or 0.0
STALL_CPU_EPS_S = 0.5       # CPU seconds the engine may use in the whole stall window and still count as frozen
STALL_IO_EPS_B = 1 << 20    # bytes read or written in that window


def engine_frozen(base: tuple[float, int], now: tuple[float, int]) -> bool:
    """#1317: True when two (cpu seconds, io bytes) samples of the engine show no work between them."""
    return (now[0] - base[0]) <= STALL_CPU_EPS_S and (now[1] - base[1]) <= STALL_IO_EPS_B


#: what the GPU picture reader takes from the card (1,342 MiB measured on an RTX A6000 and an R9700; upstream
#: 79dc46376): a start with less free VRAM than this reads the picture on the CPU where a CPU reader exists
READER_NEEDS_MIB = 1536
#: Image detail tiers: (max_tokens, min_tokens) per reader kind.  Kept identical to setup.VISION_DETAIL_TIERS.
VISION_DETAIL_TIERS: dict[str, dict[str, tuple[int, int]]] = {
    "low":   {"gpu": (1024, 1024), "cpu": (300, 0)},
    "high":  {"gpu": (4096, 1024), "cpu": (1024, 1024)},
    "xhigh": {"gpu": (8192, 1024), "cpu": (1024, 1024)},
}
VISION_VRAM_BASE_MIB = 1342       # measured at max_tokens=1024 (1,152 warm-up rows, upstream 79dc46376)
VISION_VRAM_BASE_ROWS = 1152
VISION_SCRATCH_BYTES_PER_TOKEN = 229280   # Vision::scratch_bytes (src/core/vision.cpp)
VISION_CACHE_MAX_BYTES = 512 << 20        # byte cap on cached .sve files on disk
VISION_NEW_TOKENS_CAP = 32768             # max newly encoded image tokens per request (min with context fraction)
VISION_NEW_TOKENS_CTX_FRAC = 0.75         # context fraction for newly encoded image tokens per request


class ImageTokenLimitError(ValueError):
    """Raised when newly encoded images in one request exceed the per-request image-token cap (HTTP 400)."""


def vision_vram_mib(max_tokens: int) -> int:
    """Estimated GPU VRAM (MiB) the picture reader holds when warmed up at `max_tokens` (0 = 2048x2048 warm-up)."""
    rows = (max_tokens + max_tokens // 8) if max_tokens > 0 else 4096
    delta_rows = max(0, rows - VISION_VRAM_BASE_ROWS)
    delta_mib = (delta_rows * VISION_SCRATCH_BYTES_PER_TOKEN + (1 << 20) - 1) >> 20
    return VISION_VRAM_BASE_MIB + delta_mib


def vision_reader_needs_mib(max_tokens: int) -> int:
    """Free VRAM (MiB) needed before starting the GPU picture reader at `max_tokens`.

    Measured across three makers' GPUs at warm-up boundaries (1152 / 4608 / 9216 rows):
    Arc Pro B70 1227 / 1983 / 2990 MiB, RTX 4070 1368 / 2124 / 3130 MiB, RX 9060 XT 1725 / 2383 / 3389 MiB.
    Returns 1536 at <= 1024 (existing baseline), 2432 at 4096, and 3456 at 8192
    (covering all three GPUs above 1024 with headroom)."""
    delta = max(0, vision_vram_mib(max_tokens) - VISION_VRAM_BASE_MIB)
    if delta == 0:
        return READER_NEEDS_MIB
    return READER_NEEDS_MIB + ((delta + 128 + 63) // 64) * 64


def vision_elastic_mib(max_tokens: int) -> int:
    """Default elastic VRAM room (MiB) kept free by the expert cache for the GPU reader.

    Measured across Arc Pro B70, RTX 4070 and RX 9060 XT (see vision_reader_needs_mib):
    returns 2048 at <= 1024, 2816 at 4096, and 3840 at 8192 (>= 320 MiB headroom on all three GPUs)."""
    delta = max(0, vision_vram_mib(max_tokens) - VISION_VRAM_BASE_MIB)
    return 2048 + ((delta + 255) // 256) * 256


def pdf_page_side(max_tokens: int) -> int:
    """Long side (px) for PDF page rendering derived from the active reader's effective max_tokens:
    32 * floor(sqrt(max * sqrt(2))) (300 -> 640, 1024 -> 1216, 4096 -> 2432, 8192 -> 3424; 0 -> 1216)."""
    if max_tokens <= 0:
        return 1216
    return max(32, 32 * int(math.floor(math.sqrt(max_tokens * math.sqrt(2.0)))))


def pdf_est_page_tokens(max_tokens: int, min_tokens: int = 0) -> int:
    """Estimated image tokens for one A4 portrait PDF page rendered at `pdf_page_side(max_tokens)`."""
    side = pdf_page_side(max_tokens)
    short = max(32, int(round(side / math.sqrt(2.0) / 32.0)) * 32)
    tokens = (side // 32) * (short // 32)
    if max_tokens > 0:
        tokens = min(tokens, max_tokens)
    if min_tokens > 0:
        tokens = max(tokens, min_tokens)
    return max(1, tokens)


VISION_READY_S = _timeout_env("VISION_READY_S", 600.0)   # a first GPU start compiles its kernels (JIT)
VISION_ENCODE_S = _timeout_env("VISION_ENCODE_S", 300.0)
ENGINE_READY_S = _timeout_env("ENGINE_READY_S", 900.0)


# ------------------------------------------------------------------------------------------------ engines
class Engine(Protocol):
    max_context: int
    def generate(self, ids: list[int], max_new: int, sampling: dict, cancel: threading.Event,
                 embeddings: list | None = None) -> Iterator[int]: ...


class MockEngine:
    """Replays a scripted completion (text) as token ids, one per step, then the end-of-turn token.  Given a list of
    scripts, each request gets the next one and the last one repeats (a tool call, then the answer after it)."""

    def __init__(self, tokenizer, script: str | list[str], max_context: int = 32768, delay_s: float = 0.0):
        self.tok, self.max_context, self.delay = tokenizer, max_context, delay_s
        end = tokenizer.encode(IM_END, parse_special=True)
        scripts = [script] if isinstance(script, str) else script
        self.scripts = [tokenizer.encode(x, parse_special=True) + end for x in scripts]
        self.script, self.turns = self.scripts[0], 0
        self.last_prompt: list[int] = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.last_prompt = list(ids)
        self.last_embeddings = embeddings
        if len(self.scripts) > 1:
            self.script = self.scripts[min(self.turns, len(self.scripts) - 1)]
            self.turns += 1
        for t in self.script[:max_new]:
            if cancel.is_set():
                return
            if self.delay:
                time.sleep(self.delay)
            yield t


class ImageOnlyEngine:
    """Stub engine when XeStrata runs in image-generation-only mode (no LLM loaded)."""

    max_context = 0

    def __init__(self):
        self.info: dict[str, Any] = {"max_context": 0, "image_only": True}

    def alive(self) -> bool:
        return False

    def close(self) -> None:
        pass

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        raise RuntimeError("This XeStrata server is running in image-generation-only mode (no LLM loaded).")


class EngineDied(RuntimeError):
    """The engine process ended in the middle of a request (issue #27: on Linux, the out-of-memory killer)."""


class EngineClosing(RuntimeError):
    """台帳 0589/0673（upstream 3cf22f5ef1/b1cdaa3899）: 停止中に届いた要求。受け付けず 503 server_draining。"""


class EngineStarting(RuntimeError):
    """The engine is (re)starting and has not said READY yet (#344): no context size to plan a request with - a 503,
    not a 400 about the prompt."""


class ClientGone(Exception):
    """#1999: the client hung up while its request was being prepared (an image URL downloading, a picture encoding or
    waiting for its turn): nothing is left to answer."""


class ServerStopping(RuntimeError):
    """台帳 0806（upstream ab0f20be0f）: 停止時の drain が要求を取り消した。再試行できる 503 を返す。"""


class ModelBusy(RuntimeError):
    """Explicit model controls must not interrupt active or queued requests."""


REPLY_ID = re.compile(r"[A-Za-z0-9_-]{8,64}")


class Reply:
    """A streamed chat reply kept apart from its connection (xestrata_reply): its SSE lines as they were made, so that a
    client whose connection broke (a browser that put the tab to sleep, a network that dropped for a moment) reads the
    rest again, and the answer, an image job's included, is not cancelled with the connection.  It is cancelled only
    by its own cancel (POST /v1/xestrata/replies/<id>/cancel: the web app's Stop).  The client says when it has read it
    (POST /v1/xestrata/replies/<id>/ack): `read_by_client`."""

    def __init__(self, cancel: threading.Event):
        self.cancel = cancel
        self.lines: list[bytes] = []
        self.done = False
        self.read_by_client = False
        self.ended_at: float | None = None
        self.cond = threading.Condition()

    def put(self, line: bytes) -> None:
        with self.cond:
            self.lines.append(line)
            self.cond.notify_all()

    def finish(self) -> None:
        with self.cond:
            self.done, self.ended_at = True, time.time()
            self.cond.notify_all()

    def read(self, start: int, wait_s: float) -> tuple[list[bytes], bool]:
        """The lines from `start`, waiting up to wait_s for one, and whether the reply has ended."""
        with self.cond:
            if len(self.lines) <= start and not self.done:
                self.cond.wait(wait_s)
            return self.lines[start:], self.done


class Replies:
    """The replies kept for their clients: a finished one until its client has read it (ack), for KEEP_S at most - a
    page closed while it was written gets it when it is opened again, up to 12 hours later - and at most MAX of them
    (the oldest finished go first; one still running is never dropped)."""
    KEEP_S = 12 * 3600.0
    MAX = 256

    def __init__(self):
        self.lock = threading.Lock()
        self.items: dict[str, Reply] = {}

    def open(self, rid: str, cancel: threading.Event) -> Reply:
        with self.lock:
            now = time.time()
            for k, r in list(self.items.items()):
                if r.done and (r.read_by_client or (r.ended_at is not None and now - r.ended_at > self.KEEP_S)):
                    del self.items[k]
            ended = sorted((r.ended_at or 0, k) for k, r in self.items.items() if r.done)
            while len(self.items) >= self.MAX and ended:
                del self.items[ended.pop(0)[1]]
            old = self.items.get(rid)
            if old is not None and not old.done:
                raise ValueError("xestrata_reply: a reply with this id is still running")
            r = self.items[rid] = Reply(cancel)
            return r

    def get(self, rid: str) -> Reply | None:
        with self.lock:
            r = self.items.get(rid)
            if r is not None and r.done and r.ended_at is not None and time.time() - r.ended_at > self.KEEP_S:
                del self.items[rid]
                return None
            return r

    def ack(self, rid: str) -> bool:
        """The client has the reply: a finished one goes now, one still running when it finishes.  False when there is
        none."""
        with self.lock:
            r = self.items.get(rid)
            if r is None:
                return False
            r.read_by_client = True
            if r.done:
                del self.items[rid]
            return True


REPLIES = Replies()


def own_field(req: dict, name: str):
    """A field of XeStrata's own in a request: xestrata_<name>, else its earlier name strata_<name>."""
    v = req.get("xestrata_" + name)
    return req.get("strata_" + name) if v is None else v   # its earlier name


def own_path(path: str) -> str:
    """XeStrata's own routes are /v1/xestrata/...; their earlier /v1/strata/... reaches the same."""
    old = "/v1/strata/"                                 # their earlier name
    return "/v1/xestrata/" + path[len(old):] if path.startswith(old) else path


def reply_id(req: dict) -> str | None:
    """A streamed request's xestrata_reply id (the web app's: {"id": ...}), or None."""
    r = own_field(req, "reply")
    if r is None:
        return None
    rid = r.get("id") if isinstance(r, dict) else None
    if not isinstance(rid, str) or not REPLY_ID.fullmatch(rid):
        raise ValueError("xestrata_reply: {\"id\": 8 to 64 letters, digits, - or _}")
    if not req.get("stream"):
        raise ValueError("xestrata_reply needs stream: true")
    return rid


class EngineSilent(EngineDied):
    """#481: the engine said nothing for too long during a request (or never acknowledged a STOP): the two sides lost
    step - the engine waiting for its next command, the server for this request's end - and the server ended it.  An
    EngineDied, so the request ends with an error and the next one starts the engine again."""


class EngineNonFinite(ValueError):
    """#879: the engine's DONE (or a slot's BDONE) said `nonfinite`: a window's logits held a NaN or an infinity.  The
    engine wrote none of that window's tokens and drops every cached state that may carry the poison, so its next
    request reads the prompt from token 0.  Service.run sends a request that had produced nothing yet once more, and
    ends one that had started with this error (as vLLM and llama.cpp end a reply their engine broke off).  A
    ValueError, so a stream that has started reports it as an error event."""


class SessionRefused(ValueError):
    """Disk sessions: the engine refused or failed a SAVE / RESTORE and is still in step (`SERR <kind> <published>
    <reason>`).  `kind` is the engine's category - invalid (400), storage (507), memory (503), io (500); `published`:
    a save whose new file already replaced the old one before a later step (the folder flush) failed."""

    STATUS = {"invalid": 400, "storage": 507, "memory": 503, "io": 500}

    def __init__(self, kind: str, message: str, published: bool = False):
        super().__init__(message)
        self.kind = kind if kind in self.STATUS else "io"
        self.published = published

    @property
    def status(self) -> int:
        return self.STATUS[self.kind]


class EngineStuck(RuntimeError):
    """The engine process did not end after QUIT, terminate and kill: the server keeps it (and says so) rather than
    reporting its GPU and RAM as given back."""


HOOK_REASON_MAX = 300   # 台帳 0740/0821: before_load の拒否理由として API に出す長さの上限


def hook_text(output) -> str:
    """before_load の出力をテキストにする。UTF-8 で読めなければ機械の文字コードで読む。"""
    if not isinstance(output, bytes):
        return output or ""
    try:
        return output.decode("utf-8")
    except UnicodeDecodeError:
        import locale
        return output.decode(locale.getpreferredencoding(False) or "utf-8", "replace")


def hook_reason(output, limit: int = HOOK_REASON_MAX, stderr=None) -> str:
    """コマンドが書いた最後の非空行を API 向けに整える。stderr を優先し、制御文字を空白に、
    空白を 1 つに、長さを limit に制限する（#5987）。"""
    for text in (stderr, output):
        for line in reversed(hook_text(text).splitlines()):
            s = " ".join("".join(" " if unicodedata.category(c)[0] == "C" else c for c in line).split())
            if s:
                return s if len(s) <= limit else s[:limit - 3].rstrip() + "..."
    return ""


def hook_echo(output, stream=None) -> None:
    """コマンドの出力をサーバーの出力へそのまま流す（#5987 で読む前の動作を保つ）。"""
    if not output:
        return
    lines = hook_text(output).splitlines()
    if lines:
        print("\n".join(lines), file=stream or sys.stdout, flush=True)


class GpuBusy(RuntimeError):
    """The model is unloaded and the GPU has less free VRAM than min_free_vram_mib: something else (a game, another
    model server) is using it, so the engine is not started into the little that is left.  `retry_after`: seconds
    for the Retry-After header of the 503."""

    def __init__(self, message="", retry_after=None):
        super().__init__(message)
        self.retry_after = retry_after


class QueueWaitExpired(GpuBusy):
    """The inference queue or api_keys wait deadline expired."""


# The page's only CSP directive: its preview frames (srcdoc) may not load any address. Other directives are left out
# on purpose: a frame made from srcdoc inherits the page's policy, and the opt-in "run scripts" preview needs its own
# inline script.
PAGE_CSP = "frame-src 'none'"


def unload_wait(value, default: float) -> float:
    """#1997: the `wait` of POST /unload?wait=...: absent / 0 / false: 0 (answer "busy" at once, as before); 1 / true /
    yes: `default` seconds; a number of seconds above 1: that long (at most an hour)."""
    if value is None:
        return 0.0
    v = str(value).strip().lower()
    if v in ("", "0", "false", "no", "off"):
        return 0.0
    if v in ("1", "true", "yes", "on"):
        return default
    try:
        return min(3600.0, max(0.0, float(v)))
    except ValueError:
        return default


def rttime_limit_note() -> str:
    """upstream #3238: Linux only. A hard RLIMIT_RTTIME that is not unlimited (PipeWire's client module sets it to 0
    when rtkit is missing; every program started from that desktop inherits it) makes the kernel SIGKILL a process as
    soon as it checks a thread with an armed CPU timer, with no OOM kill and no message. Returns one sentence naming the
    cause and the fix, or "" when the limit is unlimited, the platform has no such limit or it cannot be read."""
    try:
        import resource
        _soft, hard = resource.getrlimit(resource.RLIMIT_RTTIME)
    except (ImportError, AttributeError, OSError, ValueError):
        return ""
    if hard == resource.RLIM_INFINITY:
        return ""
    return (f"This session has a real-time CPU limit (RLIMIT_RTTIME hard limit {hard}; the desktop's audio system sets "
            "it to 0 when rtkit is not installed). Linux can then end a program with signal 9 for no visible reason. "
            "Install rtkit, or start XeStrata outside the desktop session's limits, for example: "
            "systemd-run --user --collect -p LimitRTTIME=infinity -- xestrata")


ENGINE_REQUEST = re.compile(
    # "+ 12288 of 98179 read": a request cancelled while its prompt was read (#471)
    r"prompt (?P<prompt>\d+) tokens = (?P<reused>\d+) reused \+ \d+(?: of \d+)? read in (?P<read>[\d.]+) ms "
    r"\((?P<pp>[\d.]+) tok/s\), "
    r"(?P<gen>\d+) generated in (?P<gen_ms>[\d.]+) ms \((?P<tg>[\d.]+) tok/s\)")


DRAFT_HEAD_FAIL = "the draft head does not fit"
DRAFT_HEAD_HINT = ("a smaller draft vocabulary needs less VRAM: --draft-vocab cyrillic (English, code and the Cyrillic "
                   "script) or --draft-vocab en (English and code, ~215 MiB less than the default). Run "
                   f"{SETUP_CMD} --draft-vocab en once and the model keeps it; or a smaller --context in setup.")


def exit_text(rc: int | None) -> str:
    """The engine's exit status in words (issue #12): "exit code N", or the signal that ended it ("killed by SIGSEGV")
    - a crash and the OS ending it for its RAM (SIGKILL) read alike as a negative code."""
    if rc is None:
        return "no exit status yet"
    if rc < 0:
        try:
            return f"killed by {signal.Signals(-rc).name}"
        except ValueError:
            return f"killed by signal {-rc}"
    return f"exit code {rc}"


def start_failure_hint(log: str | None, offset: int) -> str:
    """#474 (upstream f2aaba1): what to change when the engine stopped at the start because the MTP draft head did not
    fit the VRAM left: the engine's own `xestrata mtp:` lines after that failure (what it needs, what is free, the
    smaller subsets), else the same advice in words. Also recognizes the engine's device libraries: another build's
    (ld.so's "undefined symbol") or not beside it ("cannot open shared object file"; serve/device_libs.py).
    "" for any other failure: the log says why."""
    if not log:
        return ""
    try:
        with open(log, "rb") as f:
            f.seek(offset)
            text = f.read().decode("utf-8", "replace")
    except (OSError, ValueError):
        return ""
    if hint := device_libs.hint(text):
        return hint
    if DRAFT_HEAD_FAIL not in text:
        return ""
    said = [x.strip()[len("xestrata mtp: "):] for x in text.splitlines()
            if x.strip().startswith("xestrata mtp: ") and ("draft head over" in x or "hint:" in x)]
    return ". mtp: " + DRAFT_HEAD_FAIL + ". " + (" ".join(said) if said else "Hint: " + DRAFT_HEAD_HINT)


def start_log_tail(log: str | None, offset: int, n: int = 20) -> str:
    """#496: the last n lines this start wrote to the engine log, for the error when the engine ended before READY -
    whatever the failure, the engine's own reason is in them (people posted the traceback without the log).  "" when
    there is no log or nothing in it from this start."""
    if not log:
        return ""
    try:
        with open(log, "rb") as f:
            f.seek(0, 2)
            start = max(offset, f.tell() - 64 * 1024)   # enough for 20 lines, never an earlier start's
            f.seek(start)
            text = f.read().decode("utf-8", "replace")
    except (OSError, ValueError):
        return ""
    lines = text.splitlines()[1 if start > offset else 0:]   # not a line cut in half
    lines = [x.rstrip() for x in lines if x.strip()][-n:]
    if not lines:
        return ""
    return "\nthe engine log's last lines:\n" + "\n".join("  " + x for x in lines)


_echoing: set[str] = set()      # the logs echo_requests already follows (restart() runs StrataEngine.__init__ again)
# Windows NTSTATUS exit codes of a process the system ended (a crash, not an error the engine reported)
_WIN_CRASH = {0xC000001D: "illegal instruction (the CPU lacks an instruction the program uses)",
              0xC0000005: "access violation", 0xC0000409: "stack buffer overrun / fast-fail",
              0xC0000135: "a DLL the program needs was not found", 0xC0000139: "entry point not found in a DLL",
              0xC0000142: "a DLL failed to initialize", 0xC000007B: "bad image (32-bit / 64-bit mix-up)",
              0xC00000FD: "stack overflow", 0xC0000094: "integer division by zero",
              0xC0000096: "privileged instruction"}


def engine_exit_words(rc: int | None) -> str:
    """What a process's exit status says, in words: "killed by signal 4 (SIGILL, Illegal instruction)" (a negative
    status on Linux / macOS), a Windows NTSTATUS crash code, or "exit code N".  "" when there is no status."""
    if rc is None:
        return ""
    if rc < 0 and os.name != "nt":
        try:
            sig = signal.Signals(-rc)
            return f"killed by signal {-rc} ({sig.name}, {signal.strsignal(sig) or sig.name})"
        except (ValueError, AttributeError):
            return f"killed by signal {-rc}"
    code = rc & 0xFFFFFFFF
    if code in _WIN_CRASH:
        return f"exit code 0x{code:08X}: {_WIN_CRASH[code]}"
    if 0xC0000000 <= code < 0xD0000000:
        return f"exit code 0x{code:08X} (a system error status)"
    return f"exit code {rc}"


# Engine GPU failsafe exit codes (include/strata/core/watchdog.hpp):
#   3 = GPU hang / recoverable reset (Linux dGPU runs Probe-and-Clear on next start)
#   4 = GPU device-lost / unrecoverable fault or integrated-GPU hang (automatic restart halted; reboot or --clear-hang)
EXIT_GPU_RECOVERABLE = 3
EXIT_GPU_FATAL = 4


def engine_crashed(rc: int | None) -> bool:
    """True when the engine process was ended by the system (an illegal instruction, a bad memory access, the
    out-of-memory killer, a missing DLL ...) rather than leaving by itself: nothing a second try fixes."""
    if rc is None:
        return False
    if rc < 0 and os.name != "nt":
        return -rc in {int(getattr(signal, n)) for n in ("SIGILL", "SIGSEGV", "SIGBUS", "SIGFPE", "SIGKILL")
                       if hasattr(signal, n)}
    return 0xC0000000 <= (rc & 0xFFFFFFFF) < 0xD0000000      # an NTSTATUS error code


def cpu_isa_words() -> tuple:
    """(text, missing): the CPU's model and which of AVX / AVX2 / FMA / F16C it reports (Linux: /proc/cpuinfo), and the
    ones of those it lacks.  ("", []) where it cannot be read."""
    try:
        text = hardware.proc_text("cpuinfo", errors="replace")
    except OSError:
        return "", []
    model = next((x.split(":", 1)[1].strip() for x in text.splitlines() if x.lower().startswith("model name")), "")
    flags = next((x.split(":", 1)[1].split() for x in text.splitlines() if x.lower().startswith("flags")), [])
    have = ", ".join(f"{f} {'yes' if f in flags else 'NO'}" for f in ("avx", "avx2", "fma", "f16c", "avx512f"))
    missing = [f for f in ("avx", "avx2", "fma", "f16c") if f not in flags]
    return f"{model or 'this CPU'} ({have})", missing


def start_exit_note(rc: int | None) -> str:
    """The sentence the start error carries about how the engine process ended (the engine log is silent when the
    system ends it): "" without a status, else a line, with the CPU's AVX flags after an illegal instruction."""
    words = engine_exit_words(rc)
    if not words:
        return ""
    note = f"\nthe engine process ended: {words}"
    if rc is not None and ((rc < 0 and os.name != "nt" and -rc == int(getattr(signal, "SIGILL", 4))) or
                           (rc & 0xFFFFFFFF) == 0xC000001D):
        isa, missing = cpu_isa_words()
        note += "\n  An illegal instruction: the engine ran an instruction this CPU cannot execute"
        if isa and missing:
            note += f" ({', '.join(m.upper() for m in missing)} missing; {isa})"
        elif isa:
            note += f"; the CPU reports AVX, AVX2, FMA and F16C ({isa}), so this is a bug in the engine"
        note += ".  Please report it with the CPU model (github.com/MistVVK/XeStrata/issues)."
    if rc == EXIT_GPU_RECOVERABLE:
        note += ("\n  GPU hang / recoverable reset (exit code 3): the engine wrote a per-PCI hang marker. On a Linux "
                 "discrete GPU the next start probes and clears it automatically if the driver recovered.")
    elif rc == EXIT_GPU_FATAL:
        note += ("\n  Unrecoverable GPU fault / device-lost (exit code 4): automatic restarts are halted to prevent a "
                 "system hang loop. Reboot (or pass --clear-hang after verifying the GPU is healthy).")
    return note


def start_log_marks(log: str | None, offset: int) -> list:
    """The GPU runtime failure texts (TRANSIENT_START_MARKS) this start wrote to the log: what lets a retry notice say
    the GPU runtime failed.  [] when none, or no log."""
    if not log:
        return []
    try:
        with open(log, "rb") as f:
            f.seek(offset)
            text = f.read(64 * 1024).decode("utf-8", "replace")
    except (OSError, ValueError):
        return []
    return [m for m in TRANSIENT_START_MARKS if m in text]


# A start that ends at once with the GPU runtime's own failure and none of the engine's lines: on ROCm, a start right
# after the previous engine exited can fail inside the runtime's device/queue set-up while the old process's queues are
# still being torn down ("terminate called after throwing an instance of 'rocr::AMD::hsa_exception'", or an exit with
# nothing in the log).  Such a start is tried again after a short wait (XESTRATA_START_RETRIES, default 3; 0: never).
TRANSIENT_START_MARKS = ("hsa_exception", "HSA_STATUS_ERROR", "hsaKmt")
START_RETRIES = max(0, int(envvars.get("START_RETRIES", "3") or 0))


def transient_start_failure(log: str | None, offset: int, elapsed_s: float, rc: int | None = None) -> bool:
    """True when the start that wrote the log from `offset` failed the transient way above: within 30 s, and its lines
    are only the launcher's own "engine started" line plus (optionally) a GPU runtime failure.  An exit with no line
    at all counts only when it was not the engine's own error exit (1: it said why on stdout)."""
    if not log or elapsed_s > 30.0 or rc in (EXIT_GPU_RECOVERABLE, EXIT_GPU_FATAL):
        return False
    try:
        with open(log, "rb") as f:
            f.seek(offset)
            text = f.read(64 * 1024).decode("utf-8", "replace")
    except (OSError, ValueError):
        return False
    lines = [x.strip() for x in text.splitlines() if x.strip()]
    engine_lines = [x for x in lines if not x.startswith("[xestrata]")]
    if any(m in text for m in TRANSIENT_START_MARKS):
        return all(x.startswith("terminate called") or x.startswith("what()") or
                   any(m in x for m in TRANSIENT_START_MARKS) for x in engine_lines)
    # it exited without writing a single line of its own - but not when the system ended it (an illegal instruction, a
    # bad memory access, the OOM killer, a missing DLL): that is a crash a second try repeats, and the retry notice
    # must not call it a GPU runtime start (#2324: an old CPU's illegal instruction was retried 3 times as "GPU
    # runtime" and the real reason never shown)
    return not engine_lines and rc != 1 and not engine_crashed(rc)


def echo_requests(log_path: str, offset: int) -> None:
    """XESTRATA_REQUEST_LINES=1: one stdout line per finished request, from the engine's own summary in its log.

    The engine's stderr goes to the log file (the start narrator reads it), so a supervisor that only sees this
    process's output - a tray, llama-swap - has no per-request numbers. This re-states the engine's line with the
    total the two times make: `request prompt P cached C output O prompt_read R ms total S ms prefill X tok/s decode Y
    tok/s` (prompt_read: the time the engine spent reading the prompt's new tokens, not a time to first token).
    """
    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        f.seek(offset)
        while True:
            line = f.readline()
            if not line:
                time.sleep(0.2)
                continue
            m = ENGINE_REQUEST.search(line)
            if m:
                read_ms, gen_ms = float(m["read"]), float(m["gen_ms"])
                print("[xestrata] request prompt %s cached %s output %s prompt_read %.0f ms total %.0f ms prefill %s "
                      "tok/s decode %s tok/s" % (m["prompt"], m["reused"], m["gen"], read_ms, read_ms + gen_ms, m["pp"],
                                                 m["tg"]), flush=True)


def experts_loading_words(args: list, size: str) -> str:
    """#505: what the start does with the experts, by the engine's flags (generate.cpp's option parsing): a RAM budget
    copies the hottest N GiB into RAM (--resident-budget-gib), the resident low-RAM mode the ones the GPU does not hold
    (--resident-experts), plain --mmap-experts reads them from the model files through the OS file cache (nothing is
    loaded into RAM up front); otherwise all of them go into RAM."""
    if "--resident-budget-gib" in args:
        try:
            n = f"up to {float(args[args.index('--resident-budget-gib') + 1]):g} GiB"
        except (IndexError, ValueError):
            n = "a RAM budget"
        return (f"loading the most-used experts into RAM ({n}; the rest are read from the model files as needed) "
                "and locking part of them for the GPU.")
    if "--resident-experts" in args:
        return (f"loading the experts the GPU does not hold into RAM (of {size}) and locking part of them for the "
                "GPU.")
    if "--mmap-experts" in args:
        return (f"mapping the experts from the model files ({size}, --mmap-experts): they are not loaded into RAM - "
                "the OS file cache reads them as the GPU's expert cache fills and as requests need them.")
    return f"loading the experts into RAM ({size}) and locking part of them for the GPU."


def narrate_start(log_path: str, offset: int, args: list, done: threading.Event, heartbeat=20.0) -> None:
    """While the engine starts, say in the server window what it is doing, from its log: the start reads tens of GB
    into RAM and locks part of it for the GPU, and on many PCs everything is slow or frozen for a minute or more -
    people closed the window thinking it had hung.  The warning comes at that step, not after it."""
    gb = 0.0
    if "--native" in args:                              # about the size of the experts it will read
        try:
            gb = os.path.getsize(args[args.index("--native") + 1]) / 1e9
        except (OSError, IndexError):
            pass
    size = f"about {gb:.0f} GB" if gb >= 1 else "tens of GB"
    loading = experts_loading_words(args, size)
    t0 = last = time.time()
    said = set()

    def say(key, text):
        nonlocal last
        if key not in said:
            said.add(key)
            last = time.time()
            print(text, flush=True)

    say("weights", "[xestrata] starting the engine: reading the model's weights ...")
    pos = offset
    while not done.wait(0.5):
        try:
            with open(log_path, "rb") as f:
                f.seek(pos)
                chunk = f.read()
        except OSError:
            chunk = b""
        if chunk.count(b"\n"):
            cut = chunk.rfind(b"\n") + 1
            pos += cut
            for line in chunk[:cut].decode("utf-8", "replace").splitlines():
                if "PLE on" in line or "expert arena:" in line or "experts via mmap" in line:   # #505: mapped
                    say("arena", f"[xestrata] {loading}\n"
                        "         YOUR PC CAN BE SLOW OR STOP RESPONDING FOR 1-3 MINUTES NOW - this is normal.\n"
                        "         Please wait and don't close this window; the browser opens when it is ready.")
                elif " loaded " in line and "GiB at" in line:
                    say("loaded", "[xestrata] experts loaded: " + line.split(" loaded ", 1)[1].strip() +
                        f" ({time.time() - t0:.0f} s so far)")
                elif "expert cache " in line and " slots, " in line and "auto" not in line:
                    n = line.split("expert cache ", 1)[1].split(";")[0].replace(" slots,", " experts,").strip()
                    say("cache", f"[xestrata] filling the GPU's expert cache ({n}) ...")
                elif "IGC's GEP simplification is off" in line:   # Intel's compiler 2.27 to 2.30 (AGENTS.md)
                    v = line.split("; IGC ", 1)[1].split(")", 1)[0] if "; IGC " in line else "?"
                    say("igc", f"[xestrata] Intel's compiler IGC {v} has a bug XeStrata works around: the decode of "
                        "short prompts is up to 10% slower.\n"
                        "         For full speed, use Fedora 44 or 45 (their IGC is 2.32 or later), or install "
                        "with Podman (Fedora 45 inside).")
                elif "the xe driver's SVM is broken on Linux" in line:   # Ubuntu's 7.0.0 kernel (AGENTS.md)
                    v = line.split("on Linux ", 1)[1].split(" (Ubuntu", 1)[0] if "on Linux " in line else "?"
                    say("svm", f"[xestrata] Linux {v} has the xe driver's bug: a page its SVM moves can oops the "
                        "kernel or leak memory silently. XeStrata works around nothing; switch to Ubuntu 26.04's "
                        "HWE kernel (linux-hwe-7.3), use Fedora 44 or 45, or stay on a kernel without the error "
                        "(Ubuntu's 7.0.0-38 or earlier). A container runs on the host's kernel, so change the host's.")
                elif "session is up" in line:
                    say("up", "[xestrata] almost ready ...")
        if time.time() - last > heartbeat:
            last = time.time()
            print(f"[xestrata] still starting ({time.time() - t0:.0f} s) - please wait ...", flush=True)


_BTRACE = bool(envvars.get("BATCH_TRACE"))


def btrace(*a):
    if _BTRACE:
        print("[batch-trace]", threading.get_ident() % 10000, *a, file=sys.stderr, flush=True)


EOS_IDS = {248044, 248046}   # <|endoftext|>, <|im_end|>: the engine's default --eos-ids (Qwen3.8-Flash-Next's)


def stop_token_ids(tok) -> set[int]:
    """The tokens that end a reply: the model's end-of-sequence, end-of-turn and end-of-message tokens as its GGUF
    names them (the engine stops at the same ones), and `<|im_end|>` / `<|endoftext|>` where the vocabulary has them
    as single tokens; the Harmony format's `<|return|>` and `<|call|>` too (llm-jp-4.1: llama.cpp ends the generation
    at them, not at `<|end|>`, which closes the reasoning).  Qwen3.8-Flash-Next's EOS_IDS when the tokenizer names
    none."""
    special = getattr(tok, "special_ids", None) or {}
    ids = {int(v) for k, v in special.items()
           if k in ("tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id")}
    for text in (IM_END, "<|endoftext|>", "<|return|>", "<|call|>", *ernie5_5_kind.END_TEXTS):
        try:
            one = tok.encode(text, parse_special=True)
        except (KeyError, ValueError):
            continue
        if len(one) == 1:
            ids.add(one[0])
    return ids or set(EOS_IDS)


# The engine's own words for a verifier that cannot go on (its GPU waits were released, or an earlier window never
# finished, #267): the process may stay alive and even print DONE, but it must not take another request.
FATAL_PREFIXES = ("ERR verify: timed out at layer ", "ERR verify batch: timed out at layer ",
                  "ERR verify: an earlier window never finished", "ERR verify batch: an earlier window never finished")


class ConvCacheLog:
    """upstream #596: the engine's conversation cache as its log tells it (the engine writes "xestrata serve:
    conversation cache: parked N tokens ...; parked=P bytes=B evictions=E" and "restored N tokens ...; parked=P
    bytes=B" to stderr, which is the log): read on from where it was last read, from the start of the engine's current
    run."""
    EVENT = re.compile(r"conversation cache: (parked|skipped|restored) (\d+) tokens.*?parked=(\d+) bytes=(\d+)"
                       r"(?: evictions=(\d+))?")
    DROPPED = re.compile(r"conversation cache: dropped \d+ superseded .*?parked=(\d+)")
    # 台帳 0706（upstream f56ef6fe91）: 拒否された park を理由ごとに数える
    SKIP = re.compile(r"conversation cache: (?:skip parking \((.*)\)|allocation failed; skip parking)")
    REASONS = (("gave no memory back", "ram_no_progress"), ("physical RAM admission", "ram_floor"),
               ("RAM floor after capture", "ram_after_capture"), ("exceeds available budget", "budget"),
               ("below the", "short"), ("stage CUDA", "estimate"))
    READ_MAX = 1 << 20                                  # at most the last MiB of new lines per read

    def __init__(self):
        self.key, self.pos = None, 0
        self.lock = threading.Lock()                    # polls come from several request / monitor threads at once
        self.reset()

    def reset(self):
        self.state = {"parked": 0, "bytes": 0, "evictions": 0, "parks": 0, "restores": 0, "last_event": None,
                      "last_tokens": None, "last_at": None,
                      "refused": {}, "refused_total": 0, "last_refused": None}

    def poll(self, path, start) -> dict:
        """The state after the log's new lines; `start` is where the engine's current run began in it.  One poll at a
        time: a second one moved `pos` between the size check and the seek and raised ValueError (negative seek)."""
        with self.lock:
            st = self._poll(path, start)
            st["refused"] = dict(st["refused"])         # the caller's view does not move with later polls
            return st

    def _refused(self, reason: str) -> None:
        st = self.state
        st["refused"][reason] = st["refused"].get(reason, 0) + 1
        st["refused_total"] += 1
        st["last_refused"] = reason

    def _poll(self, path, start) -> dict:
        if not path or start is None:
            return dict(self.state)
        if self.key != (path, start):                   # another start of the engine: its cache starts empty
            self.key, self.pos = (path, start), start
            self.reset()
        try:
            size = os.path.getsize(path)
            if size < self.pos:                         # the log was emptied or replaced
                self.pos = 0
            if size - self.pos > self.READ_MAX:
                self.pos = size - self.READ_MAX
            with open(path, "rb") as f:
                f.seek(self.pos)
                data = f.read(size - self.pos)
        except OSError:
            return dict(self.state)
        end = data.rfind(b"\n") + 1                     # whole lines only: the rest is read next time
        self.pos += end
        now = time.time()
        for line in data[:end].decode("utf-8", "replace").splitlines():
            if "conversation cache:" not in line:
                continue
            m = self.EVENT.search(line)
            if m:
                st = self.state
                st["parked"], st["bytes"] = int(m.group(3)), int(m.group(4))
                if m.group(5) is not None:
                    st["evictions"] = int(m.group(5))
                if m.group(1) != "skipped":
                    st["parks" if m.group(1) == "parked" else "restores"] += 1
                    st["last_event"], st["last_tokens"], st["last_at"] = m.group(1), int(m.group(2)), now
                else:
                    self._refused("put")
                continue
            m = self.DROPPED.search(line)
            if m:
                self.state["parked"] = int(m.group(1))
                continue
            m = self.SKIP.search(line)
            if m:
                text = m.group(1)
                self._refused("alloc" if text is None else
                              next((r for k, r in self.REASONS if k in text), "estimate" if text else "other"))
        return dict(self.state)


PROMPT_KEEP_MAX = 32   # the prompts the encoder keeps at most (#567): the conversations a client interleaves


def conversation_slots(engine) -> int | None:
    """How many conversations the engine's cache holds: its --conversation-cache-slots argument, which is known
    before the engine has started (a lazy start has reported no INFO line yet), else the INFO line it reported."""
    args = engine.spawn[1] if hasattr(engine, "spawn") else []
    if "--conversation-cache-slots" in args[:-1]:
        try:
            return int(args[args.index("--conversation-cache-slots") + 1])
        except ValueError:
            pass
    slots = (getattr(engine, "info", None) or {}).get("conversation_cache_slots")
    return slots if isinstance(slots, int) else None


def conversation_cache_view(info: dict, hist: list, totals: dict, parked: dict) -> dict:
    """#596: the Monitor's Conversation cache card: the parked conversations (the engine's opt-in
    --conversation-cache-mib: budget, slots, what its log says) and how much of the prompts the cache gave back."""
    mib = info.get("conversation_cache_mib")
    last = hist[-1] if hist else None
    return {"enabled": isinstance(mib, int) and mib > 0, "budget_mib": mib if isinstance(mib, int) else None,
            "slots": info.get("conversation_cache_slots"), **parked,
            "requests": len(hist), "requests_reused": sum(1 for r in hist if (r.get("reused") or 0) > 0),
            "reused_tokens": totals.get("reused", 0), "prompt_tokens": totals.get("prompt_tokens", 0),
            "last_reused": last.get("reused") if last else None,
            "last_prompt": last.get("prompt_tokens") if last else None}


def hip_igpu_present() -> bool:
    """Linux AMD: whether a KFD GPU node is integrated — its node reports CPU cores (cpu_cores_count > 0), an APU that
    shares the system RAM and usually draws the desktop.  The device's own report, not a gfx name (AGENTS.md).  False
    off Linux or without the ROCm driver."""
    try:
        nodes = sorted(int(n) for n in os.listdir("/sys/class/kfd/kfd/topology/nodes") if n.isdigit())
    except OSError:
        return False
    for n in nodes:
        try:
            with open(f"/sys/class/kfd/kfd/topology/nodes/{n}/properties") as fh:
                props = dict(line.split() for line in fh if len(line.split()) == 2)
            if int(props.get("simd_count", "0")) > 0 and int(props.get("cpu_cores_count", "0")) > 0:
                return True
        except (OSError, ValueError):
            continue
    return False


def engine_nice(env: dict | None = None, platform: str | None = None) -> int:
    """Linux only: the nice value the engine starts with (upstream v0.2.13.1's engine_nice, a sync gap).  The engine's
    CPU pool spins on every physical core but one and its host thread on another; with the desktop drawn by a built-in
    Radeon (an APU) the compositor competes for the CPU and the screen reads as frozen.  +5 gives the desktop its share
    and costs nothing when nothing else runs.  XESTRATA_ENGINE_NICE=N sets it (0 = off, also for any PC without such a
    chip).  Not on Windows / macOS.  The integrated judgement is the KFD node's cpu_cores_count, not a gfx name list."""
    if not (platform or sys.platform).startswith("linux"):
        return 0
    asked = envvars.get("ENGINE_NICE", env=env)
    if asked is not None and str(asked).strip() != "":
        try:
            return max(0, min(19, int(str(asked).strip())))
        except ValueError:
            return 0
    return 5 if hip_igpu_present() else 0


class StrataEngine:
    """The resident engine: `xestrata-engine --serve` reads `GEN <max_new> <ids>` lines and streams `T <id>` lines, then
    `DONE ...`.  Requests are serialized by the service's FIFO, so one pipe is enough.

    Per-request sampling rides the same line as engine-side keys between max_new and the ids
    (`temperature=F top_p=F top_k=N seed=N`, the engine's own spelling).  An absent temperature keeps the
    engine's default, which is greedy; `temperature=0` means the same thing, so it is not forwarded.
    """
    silence_s = ENGINE_SILENCE_S         # #481: main() sets the config's engine_silence_s (survives restart())
    silent_note: str | None = None       # #481: why the server ended a silent engine (death_note says it)
    # #1317: () -> bool, "the GPU is working" (the telemetry's reading); a GPU at work is not frozen
    gpu_busy = None
    last_err: str | None = None          # #997: an ERR that was its last stdout line (death_note says it)
    batch = 0                            # --batch: the engine's batch slots (0: one request at a time)
    kept_arena: "KeptArena | None" = None   # main() sets it: the experts' arena kept across an image job's unload
    ledger_key: str | None = None           # main() sets it: its card's VRAM ledger (image, translation)
    eos_ids = EOS_IDS                    # the tokens that end a reply (Service sets the model's: stop_token_ids)

    # `last`: the figures of the engine's last DONE line.  With batch slots several requests run at once, each on its
    # own thread, so each one reads its own request's figures (Service.run records them); one at a time, the one dict.
    @property
    def last(self):
        if self.batch:
            tl = self.__dict__.setdefault("_tl", threading.local())
            if not hasattr(tl, "last"):
                tl.last = {}
            return tl.last
        return self.__dict__.get("_last", {})

    @last.setter
    def last(self, value):
        self.__dict__["_last"] = value
        if self.batch:
            tl = self.__dict__.setdefault("_tl", threading.local())
            tl.last = value

    def __init__(self, exe: str, args: list[str], cwd: str | None = None, log: str | None = None,
                 env: dict | None = None, lazy: bool = False, cpus: list[int] | None = None, _attempt: int = 0,
                 *, fds: tuple[int, ...] = ()):
        self.spawn = (exe, list(args), cwd, log, env, False, cpus)   # to start it again after it died (issue #27)
        self.spawn_kw = {"fds": tuple(fds)} if fds else {}           # descriptors the engine inherits (split's arena)
        self.session_save_reclaim = '--session-save-reclaim' in args
        paths = {k: v for k, v in zip(args, args[1:]) if k in ("--native", "--pack")}
        self.model_path = paths.get("--native") or paths.get("--pack", "pack/full")
        self.log_path = log
        self.proc, self.pump, self.log = None, None, None
        self.ended, self.unloaded = True, True
        if "--max-context" in args:
            _mc = args[args.index("--max-context") + 1].strip().lower()
            self.max_context = 0 if _mc == "auto" else int(_mc)
        else:
            self.max_context = 4096
        self.can_stop = False            # the engine honours a STOP line mid-request (READY <ctx> stop)
        self.last = {}
        self.info = {}                   # INFO key=value facts (engine 0.1.8+): kv, expert slots, ... (Monitor tab)
        self.prefill_tok_s_mean = None
        self.progress = None             # (read, total) prompt tokens while a prompt is read, from PP lines
        self.progress_ms = 0             # PP's own milliseconds since the prompt started (its third field)
        self.reused = 0                  # RESUME: prompt tokens not read again (a client takes them out of the work)
        self.silent_note = None
        self.last_err = None
        try:                            # a ready-made engine's BUILD.json says its version
            self.info["version"] = json.loads((Path(exe).parent / "BUILD.json").read_text()).get("version")
        except (OSError, ValueError):
            self.info["version"] = None
        if lazy:
            return
        self.unloaded = False            # `ended` stays True until READY (below): not alive while starting (#344)
        self.log = open(log, "a", encoding="utf-8") if log else subprocess.DEVNULL
        loading = threading.Event()                     # set once READY: the narrator below stops
        log_start = os.path.getsize(log) if log else 0  # where this start's lines begin (start_failure_hint)
        self.log_start = log_start                      # #596: the Monitor's conversation cache reads from here
        if log:
            threading.Thread(target=narrate_start, args=(log, os.path.getsize(log), args, loading),
                             daemon=True).start()
            # once per log: the follower keeps reading the same (appended) log across restarts and reloads
            if envvars.get("REQUEST_LINES") and os.path.abspath(log) not in _echoing:
                _echoing.add(os.path.abspath(log))
                threading.Thread(target=echo_requests, args=(log, os.path.getsize(log)), daemon=True).start()
        if log:                                          # #779: when an engine started (a crash report has the time)
            try:
                assert not isinstance(self.log, int)
                self.log.write(f"[xestrata] {time.strftime('%Y-%m-%d %H:%M:%S')} engine started: {exe} --serve "
                               f"{' '.join(args)}\n")
                self.log.flush()
            except OSError:
                pass
        self.max_context = 0                             # before the new process is visible: never its predecessor's
        pin: dict[str, Any] = {}
        if cpus and hasattr(os, "sched_setaffinity"):    # replicas: this engine's own physical cores (replicas.py)
            pin["preexec_fn"] = lambda: os.sched_setaffinity(0, cpus)
        nice = engine_nice(env)   # Linux with a built-in Radeon: the desktop keeps its share of the CPU
        if nice:
            say_nice = pin.get("preexec_fn")
            pin["preexec_fn"] = lambda: (say_nice() if say_nice else None, os.nice(nice))[0]
        if fds:
            pin["pass_fds"] = tuple(fds)
        spawned_at = time.monotonic()
        try:
            # errors="replace" (upstream b3c633868): a byte that is not UTF-8 on the engine's stdout (a Windows console
            # code page, a path in another encoding) ended the reader thread, and with it every reply
            self.proc = popen("the XeStrata engine", [exe, "--serve", *args], cwd=cwd, stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=self.log, text=True, encoding="utf-8", errors="replace",
                              bufsize=1, env=env, **pin)
        except OSError:                                  # nothing started: the narrator stops, the log handle goes back
            loading.set()
            if log and not isinstance(self.log, int):
                self.log.close()
            raise
        # THIS start's process: a close() on another thread may set self.proc to None meanwhile (#4792)
        proc = self.proc
        # the READY read has a timeout (#1317): the lines come from a thread, up to READY, so the rest of the stream
        # stays for _pump (one reader at a time)
        ready_q: queue.Queue = queue.Queue()
        threading.Thread(target=self._ready_pump, args=(self.proc, ready_q), daemon=True).start()
        ready_deadline = None if ENGINE_READY_S is None else time.monotonic() + ENGINE_READY_S
        timed_out = False
        # past ENGINE_READY_S an engine still at work (CPU or disk in the last window, as _stall_check reads it) is
        # waited for, a window at a time; a frozen one, or one that cannot be read, is ended as before.  A big RAM copy
        # from a cold disk took longer than the limit and was killed with SIGKILL while it loaded, with nothing in its
        # log (R9700 x2, IQ3_S, 30.8 GiB page-locked, the GPU caches filled at 88 MB/s).
        work_base = None
        work_window = min(x for x in (ENGINE_STALL_S, ENGINE_READY_S) if x is not None) if ENGINE_STALL_S else None
        start_err = None                                # an ERR line before READY: the engine said it cannot start
        try:
            while True:
                left = None if ready_deadline is None else ready_deadline - time.monotonic()
                if left is not None and left <= 0:
                    now = self._activity() if work_window else None
                    if work_window and now is not None and (work_base is None or not engine_frozen(work_base, now)):
                        if work_base is None:
                            print(f"[xestrata] the engine has not reported READY within {ENGINE_READY_S:.0f} s but is "
                                  "still loading (CPU or disk at work): waiting while it works "
                                  "(XESTRATA_ENGINE_READY_S, XESTRATA_ENGINE_STALL_S)", flush=True)
                        work_base, ready_deadline = now, time.monotonic() + work_window
                        continue
                    timed_out = True
                    break
                # Poll in <=1 s slices so SIGINT / _thread.interrupt_main() wakes Windows too while loading.
                wait_s = 1.0 if left is None else min(left, 1.0)
                try:
                    line = ready_q.get(timeout=wait_s)
                except queue.Empty:
                    continue
                if line is None:
                    break
                if downgrades.from_info_line(line, "text engine"):
                    continue
                if line.startswith("INFO "):
                    for kv in line.split()[1:]:
                        k, _, v = kv.partition("=")
                        self.info[k] = int(v) if v.lstrip("-").isdigit() else v
                if line.startswith("READY"):
                    f = line.split()
                    self.max_context = int(f[1])
                    self.can_stop = "stop" in f[2:]
                    break
                if line.startswith("ERR"):
                    # not waited for to exit: a process that failed to load and then hung in its clean-up (two engines
                    # on one pair of GPUs, 2026-11-01) kept a CPU busy, which the READY wait reads as still loading
                    start_err = line[3:].strip()
                    break
        except KeyboardInterrupt:
            loading.set()
            end_gpu_process(proc)
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
                if proc.stdout is not None:
                    proc.stdout.close()
                if log and not isinstance(self.log, int):
                    self.log.close()
            except OSError:
                pass
            self.proc = None
            raise
        loading.set()
        if self.max_context <= 0:
            if timed_out or start_err is not None:      # still loading, hung or failed: end it, so the turn is not held
                end_gpu_process(proc)
            try:                                        # its pipes and our handle on its log (the log stays)
                proc.wait(timeout=5)
                if proc.stdin is not None:
                    proc.stdin.close()
                if proc.stdout is not None:
                    proc.stdout.close()
                if log and not isinstance(self.log, int):
                    self.log.close()
            except (OSError, subprocess.TimeoutExpired):
                pass
            if not timed_out and start_err is None and _attempt < START_RETRIES and \
                    transient_start_failure(log, log_start, time.monotonic() - spawned_at, proc.returncode):
                wait_s = 2.0 * (2 ** _attempt)              # 2, 4, 8 s: the previous process's GPU queues go away
                exit_words = engine_exit_words(proc.returncode)
                if start_log_marks(log, log_start):         # the runtime said so itself (hsa_exception ...)
                    print(f"[xestrata] the engine stopped while the GPU runtime was starting (most often right after "
                          f"another engine exited, whose GPU queues were still being released"
                          f"{'; ' + exit_words if exit_words else ''}): starting it again in {wait_s:.0f} s "
                          f"(try {_attempt + 2} of {START_RETRIES + 1})", flush=True)
                else:                                       # an exit with nothing in the log: say only what is known
                    print(f"[xestrata] the engine exited before it wrote anything to its log"
                          f"{' (' + exit_words + ')' if exit_words else ''}; it may be a GPU runtime that was not "
                          f"ready yet: starting it again in {wait_s:.0f} s (try {_attempt + 2} of {START_RETRIES + 1})",
                          flush=True)
                time.sleep(wait_s)
                StrataEngine.__init__(self, exe, args, cwd, log, env, lazy, cpus, _attempt + 1, fds=fds)
                return
            why = (f"the engine did not report READY within {ENGINE_READY_S:.0f} s" if timed_out else
                   f"the engine could not start: {start_err}" if start_err is not None else
                   f"the engine exited before it was ready ({exit_text(proc.poll())})")
            # EngineDied, not bare RuntimeError: a request waiting on this load must end with a 503
            # through the request path's handler - a RuntimeError there left the turn with no answer (#1527)
            note = "" if timed_out or start_err is not None else start_exit_note(self.proc.returncode)
            tail = start_log_tail(log, log_start)
            lines = [x for x in tail.split("\n")[2:] if x.strip()]
            if tail and lines and all(x.strip().startswith("[xestrata]") for x in lines):
                tail += "\n  (those are the launcher's own lines: the engine itself wrote nothing)"
            raise EngineDied(why + (f" (see {log})" if log else "") + note +
                             start_failure_hint(log, log_start) + tail)
        self.known_ctx = self.max_context   # survives a failed restart: requests keep their limit and restart it
        # (from PR #41, midhatn) a locally built engine can sit next to another release's BUILD.json: engines that
        # report their own version (INFO engine=, 0.1.8+) win, the manifest stays the fallback for older ones
        if self.info.get("engine"):
            self.info["version"] = str(self.info["engine"])
        self.ended = False                              # READY: alive from here (restart() set it True, #344)
        # the engine's stdout on a thread, so a request can wait with a timeout (heartbeats, cancel checks)
        self.lines: queue.Queue = queue.Queue()
        # --batch: concurrent requests in the engine's batch slots (see generate_batched).  The engine says how many
        # it runs (INFO batch_slots=N: it may have fewer than asked, or none, when they do not fit)
        asked = next((int(args[args.index(k) + 1]) for k in ("--batch", "--slots") if k in args[:-1]), 0)
        self.batch = int(self.info.get("batch_slots") or 0)
        if asked and self.batch != asked:
            print(f"[xestrata] parallel requests: {asked} asked, the engine runs {self.batch or 'one at a time'} "
                  "(its log says why)", flush=True)
        # the engine resolves the groups (a number, auto, or auto by default on a layer split) and says what it runs:
        # INFO batch_groups=G (upstream 1bf6344c, ca001df5); an engine without it runs what --batch-groups asked
        bg = args[args.index("--batch-groups") + 1] if "--batch-groups" in args[:-1] else "1"
        groups = int(self.info["batch_groups"]) if "batch_groups" in self.info else int(bg) if bg.isdigit() else 1
        groups = groups if self.batch and groups > 0 and self.batch % groups == 0 else 1
        gs = self.batch // groups if self.batch else 0
        # slots in the order that spreads requests over the pipeline's groups first: 0, gs, 2gs, .., 1, gs+1, ..
        self.slot_order = [g * gs + t for t in range(gs) for g in range(groups)]
        self.slot_group = [b // gs if gs else 0 for b in range(self.batch)]   # each slot's pipeline group
        self.slot_groups = groups
        self.slot_gs = gs if groups > 1 else 0   # pipelined groups: their size (pick_slot fills a group's holes)
        self.slot_q: list[queue.Queue] = [queue.Queue() for _ in range(self.batch)]
        self.slot_busy = [False] * self.batch
        # #1603: who owns a busy flag.  slot_claims: slots a request of this server picked or reserved and has not
        # given back; slot_releasing: slots handed to the background BDONE wait.  A busy slot in neither has no owner
        # (its flag leaked) and would keep every later request waiting for a slot that nothing will free.
        self.slot_claims: set[int] = set()
        self.slot_releasing: set[int] = set()
        self._orphan_seen: dict[int, float] = {}
        # what each slot's session holds (prompt + every token a window fed), so a conversation's next turn goes to
        # the slot that has its start (the engine checks it again); when the slot was last used
        self.slot_held: list[list[int]] = [[] for _ in range(self.batch)]
        self.conv_checkpoints = conversation_cache.CheckpointIndex(self.batch)
        # Inkling-2-Mini: the prompt of the request a slot ran last (valid while slot_held[b] is not empty).  Its
        # engine resumes the next turn at the end of that prompt (the prompt-end checkpoint), not only from the whole
        # held stream (#6733)
        self.slot_prompt: list[list[int]] = [[] for _ in range(self.batch)]
        self.inkling_engine = (
            str((self.info or {}).get("model_family", "")).lower().startswith("inkling")
            or "inkling" in os.path.basename(str(exe)).lower()
        )
        self.slot_used = [0.0] * self.batch
        # the prompt_cache_key of the request each slot last took (OpenAI's field: an agent harness such as Mainplane
        # sends one per session), so a session whose prompt no slot starts overwrites its own slot first (pick_slot)
        self.slot_key: list[str | tuple | None] = [None] * self.batch
        self.slot_live: list[dict | None] = [None] * self.batch   # /metrics: the request in each slot
        # #1012: the admission state belongs to the server, not to one engine process.  restart() runs this again
        # while requests still wait on it (they hold these very objects), so it is made once and kept: new ones
        # would leave the waiters on a lock and a condition nobody notifies, with their counts missing from the
        # new lists.
        if "slot_cv" not in self.__dict__:
            self.slot_cv = threading.Condition()
            self.waiting = 0                            # requests waiting for the control lines (ctl)
            # #1603: ... and those that gave the lines back to wait for a slot
            self.admitting = 0
            self.wait_lens: list[list] = []        # ... their prompt lengths (a long read gives way to short ones)
            self.ctl_epoch = 0                          # how often the control lines were taken
            self.ctl = threading.Lock()                 # one admission or solo request on the control lines at a time
        self.gen = self.__dict__.get("gen", 0) + 1      # which engine process this is (a request notes its own)
        self._ctl_erred = False                         # #1059: the control lines ended on an ERR
        self._yielded = None                            # (slot, tokens read): the last request on them gave way
        self._ctl_mode, self._ctl_result, self._last_done = "solo", None, None
        self.wlock = threading.Lock()                   # stdin writes from several request threads
        self.pump = threading.Thread(target=self._pump, daemon=True)
        self.pump.start()

    def _pump(self):
        proc, lines = self.proc, self.lines             # this process's: a restart replaces both (#344)
        self.__dict__.setdefault("lp_lines", LPLines())   # (token id, LP line): logprobs
        last_t = None
        # a request asking for logprobs: its T line is held until the LP line after it is read, so that the token is
        # never spelled before its logprob is there (it went to the next token's text, and the last token had none)
        held = None
        slot_q: list[queue.Queue] = getattr(self, "slot_q", [])
        line = None
        for line in proc.stdout:
            if held is not None and not line.startswith("LP "):   # no LP line for it after all
                lines.put(held)
                held = None
            # checked before batch routing: a fatal line is never a slot's own
            if line.startswith(FATAL_PREFIXES):
                # release_gpu_waits invalidates the verifier, even if the native
                # process stays alive and prints DONE afterwards.
                if self.proc is proc:
                    self.silent_note = "Unrecoverable native verification failure: " + line[4:].strip()
                    self.ended = True
                try:
                    proc.terminate()
                except OSError:
                    pass
                break                           # publish EOF, never the trailing DONE
            if line.startswith(("BT ", "BDONE ")) and slot_q:   # --batch: a batch slot's own lines
                try:
                    slot_q[int(line.split()[1])].put(line)
                    continue
                except (IndexError, ValueError):
                    pass
            if line.startswith("LP "):                  # beside the token before it, not in the queue: in the lines of
                self.lp_lines.append((last_t, line))    # the request that has the control lines now (LPLines)
                if held is not None:
                    lines.put(held)
                    held = None
                continue
            if line.startswith("T "):
                try:
                    last_t = int(line[2:])
                except ValueError:
                    last_t = None
                if getattr(self.lp_lines, "owner", None) is not None:
                    held = line
                    continue
            lines.put(line)
        if held is not None:
            lines.put(held)
        if self.proc is proc:                           # a killed engine's pump must not mark its successor dead
            self.ended = True                           # its output closed: it is gone, even before the OS says so
            if line and line.startswith("ERR"):         # #997 #890: why it exited, though no request may read it
                self.last_err = line[4:].strip()        # (a failed batch window: every request reads its slot)
        lines.put(None)
        for q in slot_q:
            q.put(None)

    def death_note(self) -> str:
        """Why the engine most likely ended, from the end of its log: its own watchdog (issue #29), else RAM.  Only
        this start's lines (log_start): the log is appended across starts, and an earlier engine's watchdog line is
        not why this one ended (#59)."""
        if self.silent_note:                            # #481: the server ended it, not the OS or the engine itself
            return self.silent_note
        tail = wide = ""
        try:
            if self.log_path is None:
                raise OSError("no log")
            with open(self.log_path, "rb") as f:
                size = f.seek(0, 2)
                start = getattr(self, "log_start", 0) or 0
                f.seek(max(start if start <= size else 0, size - 262144))
                wide = f.read().decode("utf-8", "replace")
            tail = wide[-4096:]
        except (OSError, TypeError):
            pass
        # #1705: XESTRATA_VERIFY_TRACE dumps are ~30 KB and push the watchdog's line out of a 4 KB tail
        for line in reversed(wide.splitlines()):
            if "issue #29" in line:
                return ("The engine stopped itself because it had stopped making progress - a hang it caught (issue "
                        "#29 there is upstream Strata's). Its log line: " + line.strip() + " - please report it at "
                        "github.com/MistVVK/XeStrata/issues.")
        proc = self.proc                                 # None while a restart has not started the next one yet
        rc = proc.poll() if proc is not None else None
        if rc == EXIT_GPU_FATAL:
            return ("The engine stopped with an unrecoverable GPU fault / device-lost (exit code 4). Automatic "
                    "restarts are halted to avoid hanging the system; reboot (or pass --clear-hang once the GPU is "
                    "healthy) and check the engine log.")
        if rc == EXIT_GPU_RECOVERABLE:
            return ("The engine stopped after a GPU hang / recoverable reset (exit code 3). On a Linux discrete GPU "
                    "the next start probes the GPU and clears the hang marker if it recovered; check the engine log.")
        if rc is not None and rc >= 0 and not engine_crashed(rc) and self.last_err:
            return (f"The engine exited (code {rc}) after it reported: {self.last_err} - please report it at "
                    "github.com/MistVVK/XeStrata/issues with the log.")
        last = next((x.strip() for x in reversed(tail.splitlines())
                     if x.strip().startswith(("xestrata", "ERR", "Xe runtime"))), "")
        if rc is not None and rc < 0 and -rc != signal.SIGKILL:   # issue #12: a crash, not the OS ending it for RAM
            return (f"The engine crashed ({exit_text(rc)}). " + (f"It reported: {self.last_err}" if self.last_err
                    else f"Its last log line: {last}" if last else "It wrote nothing about it") +
                    " - please report it with the log.")
        if rc is not None and rc >= 0 and not engine_crashed(rc) and last:
            return (f"The engine exited (code {rc}). Its last log line: {last} - if that does not explain it, please "
                    "report it at github.com/MistVVK/XeStrata/issues with the log.")
        rt_note = rttime_limit_note() if rc == -9 else ""
        if rt_note:                                       # upstream #3238: the kernel killed it, but not for RAM
            return ("The engine was ended by signal 9. " + rt_note + " If dmesg (sudo dmesg | grep -i -E "
                    "'killed process|out of memory') shows an out-of-memory kill instead, close other programs or use "
                    "a smaller model (Q2_0 / IQ2_XS).")
        # #7245: a crash reported by the OS is a fault in the engine, not RAM
        ram_in_log = re.search(r"bad_alloc|cannot allocate memory|not enough memory|out of memory", tail, re.I)
        windows = sys.platform == "win32"
        if rc != -9 and not ram_in_log and engine_crashed(rc):
            return (f"The engine crashed ({engine_exit_words(rc)}). That is a fault in the engine itself, not a lack "
                    "of memory: closing other programs or choosing a smaller model will not help. Please report it at "
                    "github.com/MistVVK/XeStrata/issues with the engine log"
                    + (" and the Application error entry of Windows Event Viewer (Windows Logs, Application: the "
                       "faulting module and offset)." if windows else "."))
        if windows and not ram_in_log:
            return ("The engine ended and Windows gave no exit status, so the cause is not known. It is not known to "
                    "be a memory problem: Windows slows down when it runs short of memory, it does not end programs. "
                    "If it repeats, please report it at github.com/MistVVK/XeStrata/issues with the engine log and "
                    "the Application error entry of Windows Event Viewer (Windows Logs, Application: the faulting "
                    "module and offset).")
        return ("The usual cause is running out of RAM: Linux then ends the biggest program (check: sudo dmesg | "
                "grep -i -E 'killed process|out of memory'). Close other programs or use a "
                "smaller model (Q2_0 / IQ2_XS).")

    def alive(self) -> bool:
        proc = self.proc                                 # read once: restart() / close() may set it to None meanwhile
        return proc is not None and not getattr(self, "ended", False) and proc.poll() is None

    def exit_code(self):
        if self.proc is None:
            return None
        try:
            return self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            return None

    def unload(self, keep_arena: bool = False):
        """Release GPU/RAM between requests, retaining the spawn config for automatic reloading.  `keep_arena`: an image
        job's unload, after which the experts stay in the server's arena (kept_arena) but for those arena_drop gave
        up; any other unload gives the whole arena back."""
        self.close()
        self.unloaded = True
        kept = getattr(self, "kept_arena", None)
        if kept is not None:
            kept.after_unload(keep_arena)

    def arena_drop(self, mib: int, path: str, timeout: float = 60.0) -> dict:
        """`ARENA DROP <mib> <file>` before an image job's unload (the caller holds the service's FIFO): the engine
        marks at least `mib` of its coldest experts dropped from the shared arena and writes their ranges in the file
        to `path` -> {"dropped_mib", "ranges"}; ValueError with the engine's reason, EngineDied when it ended."""
        proc = self.proc
        if not self.alive() or proc is None or proc.stdin is None:
            raise EngineDied("the engine is not running")
        if any(c in path for c in "\r\n\0"):
            raise ValueError("invalid arena drop path")
        proc.stdin.write(f"ARENA DROP {int(mib)} {path}\n")
        proc.stdin.flush()
        deadline = time.time() + timeout
        while True:
            try:
                line = self.lines.get(timeout=max(0.1, deadline - time.time()))
            except queue.Empty:
                raise EngineDied("the engine did not answer the ARENA command") from None
            if line is None:
                raise EngineDied("the engine ended")
            line = line.strip()
            if line.startswith("ERR"):
                raise ValueError(line[4:].strip() or "the engine refused the ARENA command")
            if line.startswith("ARENA "):
                out = {k: int(v) for k, _, v in (kv.partition("=") for kv in line.split()[1:]) if v.isdigit()}
                return out
            if time.time() > deadline:
                raise EngineDied("the engine did not answer the ARENA command")

    def vram(self, reserve_mib: int | None, timeout: float = 120.0) -> dict:
        """#533: `VRAM <reserve_mib>` between requests (the caller holds the service's FIFO): the engine shrinks its
        expert cache until that much VRAM is free, or grows it back when more is free; None: back to the reserve it
        started with.  -> the engine's figures (expert_slots, expert_cache_mib, vram_free_mib, ...); raises ValueError
        with the engine's reason (e.g. it was not started with --vram-elastic), EngineDied when it ended."""
        proc = self.proc
        if not self.alive() or proc is None or proc.stdin is None:
            raise EngineDied("the engine is not running")
        self._ledger_cache(None)
        proc.stdin.write("VRAM" + ("" if reserve_mib is None else f" {int(reserve_mib)}") + "\n")
        proc.stdin.flush()
        deadline = time.time() + timeout
        while True:
            try:
                line = self.lines.get(timeout=max(0.1, deadline - time.time()))
            except queue.Empty:
                raise EngineDied("the engine did not answer the VRAM command") from None
            if line is None:
                raise EngineDied("the engine ended")
            line = line.strip()
            if line.startswith("ERR"):
                raise ValueError(line[4:].strip() or "the engine refused the VRAM command")
            if line.startswith("VRAM "):
                out: dict = {}
                for kv in line.split()[1:]:
                    k, _, v = kv.partition("=")
                    out[k] = int(v) if v.lstrip("-").isdigit() else v
                self.info.update({k: out[k] for k in ("expert_slots", "vram_free_mib") if k in out})
                self.info["vram"] = out
                self._ledger_cache(out)
                return out
            if time.time() > deadline:
                raise EngineDied("the engine did not answer the VRAM command")

    def _ledger_cache(self, out: dict | None) -> None:
        """The expert cache in its card's VRAM ledger (serve/vram_ledger.py; ledger_key, set where the server's image or
        translation engine may share the card): its entry, under the engine's pid, set to the MiB the VRAM answer `out`
        says the cache maps.  Before the process's first answer (None) it is entered as in the base at its size at the
        start: the cache was on the card before the ledger knew of it, so what it gives back is room and what it takes
        back charged."""
        key, pid = getattr(self, "ledger_key", None), getattr(self.proc, "pid", None)
        if not key or pid is None:
            return
        led = vram_ledger.Ledger(key)
        with contextlib.suppress(OSError):
            if out is None:
                mib = self.info.get("expert_cache_mib")    # the start's INFO: no VRAM answer yet from this process
                if isinstance(mib, int) and led.find("text", pid) is None:
                    led.hold("text", mib, pid, in_base=True)
            elif isinstance(out.get("expert_cache_mib"), int) and led.find("text", pid) is not None:
                led.hold("text", out["expert_cache_mib"], pid)

    def helper(self, on: bool, timeout: float = 120.0) -> dict:
        """`HELPER off|on` between requests (the caller holds the service's FIFO): the helper GPU's expert cache closed,
        its VRAM given back for an image job there, or filled again from the RAM copy (a second or two).  -> the
        engine's figures (experts, vram_free_mib, ms); ValueError with the engine's reason, EngineDied when it ended."""
        proc = self.proc
        if not self.alive() or proc is None or proc.stdin is None:
            raise EngineDied("the engine is not running")
        proc.stdin.write(f"HELPER {'on' if on else 'off'}\n")
        proc.stdin.flush()
        deadline = time.time() + timeout
        while True:
            try:
                line = self.lines.get(timeout=max(0.1, deadline - time.time()))
            except queue.Empty:
                raise EngineDied("the engine did not answer the HELPER command") from None
            if line is None:
                raise EngineDied("the engine ended")
            line = line.strip()
            if line.startswith("ERR"):
                raise ValueError(line[4:].strip() or "the engine refused the HELPER command")
            if line.startswith("HELPER "):
                out: dict = {}
                for kv in line.split()[2:]:
                    k, _, v = kv.partition("=")
                    out[k] = int(v) if v.lstrip("-").isdigit() else v
                return out
            if time.time() > deadline:
                raise EngineDied("the engine did not answer the HELPER command")

    def sleep(self, level: int = 1, timeout: float = 120.0) -> dict:
        """`SLEEP <level>` between requests (for engines advertising `INFO deep_sleep=1`): releases VRAM while
        keeping the process alive -> parsed key=value figures; ValueError on refusal, EngineDied if it ended."""
        proc = self.proc
        if not self.alive() or proc is None or proc.stdin is None:
            raise EngineDied("the engine is not running")
        proc.stdin.write(f"SLEEP {int(level)}\n")
        proc.stdin.flush()
        deadline = time.time() + timeout
        while True:
            try:
                line = self.lines.get(timeout=max(0.1, deadline - time.time()))
            except queue.Empty:
                raise EngineDied("the engine did not answer the SLEEP command") from None
            if line is None:
                raise EngineDied("the engine ended")
            line = line.strip()
            if line.startswith("ERR"):
                raise ValueError(line[4:].strip() or "the engine refused the SLEEP command")
            if line.startswith("SLEEP"):
                out: dict = {}
                for kv in line.split()[1:]:
                    k, _, v = kv.partition("=")
                    if k:
                        out[k] = int(v) if v.lstrip("-").isdigit() else v
                if "vram_free_mib" in out:
                    self.info["vram_free_mib"] = out["vram_free_mib"]
                return out
            if time.time() > deadline:
                raise EngineDied("the engine did not answer the SLEEP command")

    def wake(self, timeout: float = 120.0) -> dict:
        """`WAKE` between requests (for engines advertising `INFO deep_sleep=1`): restores VRAM allocations after
        `SLEEP` -> parsed key=value figures; ValueError on refusal, EngineDied if it ended."""
        proc = self.proc
        if not self.alive() or proc is None or proc.stdin is None:
            raise EngineDied("the engine is not running")
        proc.stdin.write("WAKE\n")
        proc.stdin.flush()
        deadline = time.time() + timeout
        while True:
            try:
                line = self.lines.get(timeout=max(0.1, deadline - time.time()))
            except queue.Empty:
                raise EngineDied("the engine did not answer the WAKE command") from None
            if line is None:
                raise EngineDied("the engine ended")
            line = line.strip()
            if line.startswith("ERR"):
                raise ValueError(line[4:].strip() or "the engine refused the WAKE command")
            if line.startswith("WAKE"):
                out: dict = {}
                for kv in line.split()[1:]:
                    k, _, v = kv.partition("=")
                    if k:
                        out[k] = int(v) if v.lstrip("-").isdigit() else v
                if "vram_free_mib" in out:
                    self.info["vram_free_mib"] = out["vram_free_mib"]
                return out
            if time.time() > deadline:
                raise EngineDied("the engine did not answer the WAKE command")

    def encode(self, ids_path: str, out_path: str, timeout: float = 600.0) -> dict:
        """`ENCODE <ids file> <states file>` between requests (the caller holds the service's FIFO; images.text_states):
        the prompt's states after the final norm into the file, the engine's conversation set aside and put back.
        -> {"tokens", "ms"}; ValueError with the engine's reason (a model it cannot encode with, a conversation it could
        not set aside), EngineDied when it ended or did not answer."""
        if " " in ids_path or any(c in ids_path + out_path for c in "\r\n\0"):   # the engine splits at the first space
            raise ValueError("invalid encode paths")
        proc = self.proc
        if not self.alive() or proc is None or proc.stdin is None:
            raise EngineDied("the engine is not running")
        proc.stdin.write(f"ENCODE {ids_path} {out_path}\n")
        proc.stdin.flush()
        deadline = time.time() + timeout
        while True:
            try:
                line = self.lines.get(timeout=max(0.1, deadline - time.time()))
            except queue.Empty:
                raise EngineDied("the engine did not answer the ENCODE command") from None
            if line is None:
                raise EngineDied("the engine ended")
            line = line.strip()
            if line.startswith("ERR"):
                raise ValueError(line[4:].strip() or "the engine refused the ENCODE command")
            if line.startswith("ENCODED "):
                f = line.split()
                return {"tokens": int(f[1]), "ms": float(f[2])}
            if time.time() > deadline:
                raise EngineDied("the engine did not answer the ENCODE command")

    RESTART_RETRY_S = 15.0   # between the tries of restart(): a dying engine's VRAM may take a while to come back

    @staticmethod
    def _ready_pump(proc, out: queue.Queue) -> None:
        """The engine's first lines up to READY, for a read that can time out; None when its output closed first."""
        line_process.pump_lines(proc, out, ready_only=True)

    def restart(self, tries: int = 3):
        """Start the engine again (the same command) after it died; the new process has its own line queue.
        close() ends and waits for the old process first (EngineStuck when it cannot be ended).  A start that still
        exits before READY - a dead engine's VRAM can take a while to come back, notably on ROCm - is retried
        (PR #637)."""
        info = dict(self.info)
        self.starting = True                     # prepare() answers 503 "starting" meanwhile (#344)
        try:
            self.close()
            for i in range(tries):
                # #344: not alive until READY - __init__ sets max_context to 0 and blocks until the engine says
                # READY, and a request that saw alive() in that window skipped load() and failed with "context
                # (0)".  __init__ clears `ended` itself once READY (before its pump thread can set it again).
                self.ended = True
                try:
                    # (a test's subclass starts again as itself; spawn_kw is not there for one built without __init__)
                    self.__init__(*self.spawn, **getattr(self, "spawn_kw", {}))   # type: ignore[misc]
                    break
                except RuntimeError:
                    rc = None
                    try:
                        if self.proc is not None:
                            rc = self.proc.wait(timeout=60)
                    except (subprocess.TimeoutExpired, OSError):
                        pass
                    if i == tries - 1 or rc in (EXIT_GPU_RECOVERABLE, EXIT_GPU_FATAL):
                        raise
                    print(f"[xestrata] the engine did not start (try {i + 1} of {tries}); again in "
                          f"{self.RESTART_RETRY_S:g} s", flush=True)
                    time.sleep(self.RESTART_RETRY_S)
        finally:
            self.starting = False
            # a lazy first start never reached the post-READY __init__ where slot_cv is made (#1527)
            if "slot_cv" in self.__dict__:
                with self.slot_cv:               # #1012: wake the requests that waited through it: they go on with the
                    self.slot_cv.notify_all()    # new engine, or (it did not start) end with a clean EngineDied
        self.info = {**info, **self.info}

    def _parse_done(self, line):
        f = line.split()
        self.last = {"generated": int(f[1]), "prompt_tokens": int(f[2]), "prompt_ms": float(f[3]),
                     "decode_ms": float(f[4]), "finish": f[5]}
        if len(f) >= 9:                                   # the conversation cache's fields (engine 0.1.3+)
            self.last.update(drafts_accepted=int(f[6]), drafts_offered=int(f[7]), reused=int(f[8]))
        if len(f) >= 11:                                  # decode hit rate fields
            self.last.update(hits=int(f[9]), lookups=int(f[10]))
        if len(f) >= 14:                                  # the expert tiers (engine 0.1.31+): RAM / file blobs, file MB
            self.last.update(ram_blobs=int(f[11]), file_blobs=int(f[12]), file_mb=float(f[13]))
        if len(f) >= 15:                                  # #471 (engine 0.1.36+): the prompt tokens actually read
            self.last.update(prompt_read=int(f[14]))
        if len(f) >= 16:                                  # #588 (engine 0.1.39+): routed experts read over PCIe
            self.last.update(offloaded=int(f[15]))

    @staticmethod
    def leg_keys(sampling: dict, written: int) -> str:
        """sampling_keys for a leg of a --batch request that continues a reply (a slot after the one-at-a-time path, or
        that path again): the prompt's last `written` tokens are the reply so far, which its grammar goes on from."""
        grammar = sampling.get("strata_grammar")
        if isinstance(grammar, dict) and written > 0:
            sampling = {**sampling, "strata_grammar": {**grammar, "reply_tokens": written}}
        return StrataEngine.sampling_keys(sampling)

    @staticmethod
    def sampling_keys(sampling: dict) -> str:
        keys = ""
        t = sampling.get("temperature")
        if isinstance(t, (int, float)) and float(t) > 0.0:
            keys += f" temperature={float(t)!r}"
        tp = sampling.get("top_p")
        if isinstance(tp, (int, float)) and float(tp) < 1.0:
            keys += f" top_p={float(tp)!r}"
        tk = sampling.get("top_k")
        if isinstance(tk, int) and not isinstance(tk, bool) and tk >= 0:
            # the engine's sampled path keeps at most 64 candidates: 0 ("off") and wider lists get all 64
            keys += f" top_k={tk if 1 <= tk <= 64 else 64}"
        mp = sampling.get("min_p")
        if isinstance(mp, (int, float)) and 0.0 < float(mp) <= 1.0:
            keys += f" min_p={float(mp)!r}"
        rp, pf, pp = (float(v) if isinstance(v, (int, float)) else None for v in
                      (sampling.get("repetition_penalty"), sampling.get("frequency_penalty"),
                       sampling.get("presence_penalty")))
        sampled_on = isinstance(t, (int, float)) and not isinstance(t, bool) and float(t) > 0.0
        tpp_raw = sampling.get("think_penalty_present")
        tpp: float | None = None
        if sampled_on and isinstance(tpp_raw, (int, float)) and not isinstance(tpp_raw, bool):
            tpp = float(tpp_raw)
        think_pp_on = tpp is not None and tpp > 0.0
        rp_on, pf_on, pp_on = rp is not None and rp != 1.0, pf is not None and pf != 0.0, pp is not None and pp != 0.0
        if rp_on:
            keys += f" penalty_repeat={rp!r}"
        if pf_on:
            keys += f" penalty_freq={pf!r}"
        if pp_on:
            keys += f" penalty_present={pp!r}"
        if rp_on or pf_on or pp_on or think_pp_on:
            # a penalty without a window counts over nothing: the engine's default is the last 64 tokens
            pln = sampling.get("penalty_last_n")
            if isinstance(pln, int) and not isinstance(pln, bool) and pln > 0:
                keys += f" penalty_last_n={pln}"
            else:
                keys += " penalty_last_n=64"
        if sampled_on:
            tt = sampling.get("thinking_temperature", sampling.get("think_temperature"))
            if isinstance(tt, (int, float)) and not isinstance(tt, bool) and float(tt) >= 0.0:
                keys += f" think_temperature={float(tt)!r}"
            ttp = sampling.get("think_top_p")
            if isinstance(ttp, (int, float)) and not isinstance(ttp, bool) and 0.0 < float(ttp) <= 1.0:
                keys += f" think_top_p={float(ttp)!r}"
            if tpp is not None and tpp >= 0.0:
                keys += f" think_penalty_present={tpp!r}"
            tlt = sampling.get("tool_temperature")
            if isinstance(tlt, (int, float)) and not isinstance(tlt, bool) and float(tlt) >= 0.0:
                keys += f" tool_temperature={float(tlt)!r}"
            for pkey in ("phase_think_ids", "phase_ans_ids", "phase_tool_ids", "phase_end_ids"):
                pval = sampling.get(pkey)
                if isinstance(pval, (list, tuple)):
                    pts = [str(int(x)) for x in pval if isinstance(x, int) and not isinstance(x, bool) and x >= 0]
                    csv = ",".join(pts)
                    if csv:
                        keys += f" {pkey}={csv}"
                elif isinstance(pval, str) and pval.strip():
                    keys += f" {pkey}={pval.strip()}"
            if sampling.get("edt") is True:
                keys += " edt=1"
                for ekey in ("edt_min", "edt_max", "edt_kref"):
                    ev = sampling.get(ekey)
                    if isinstance(ev, (int, float)) and not isinstance(ev, bool) and float(ev) > 0.0:
                        keys += f" {ekey}={float(ev)!r}"
        nrn = sampling.get("no_repeat_ngram_size")
        if isinstance(nrn, int) and not isinstance(nrn, bool) and nrn >= 2:
            keys += f" no_repeat_ngram_size={nrn}"
        seed = sampling.get("seed")
        if isinstance(seed, int) and seed > 0:
            keys += f" seed={seed}"
        if sampling.get("strata_route_prior") is False:   # the loop guard saw a loop: route exactly from here on
            keys += " route_prior=0"
        # "xestrata_draft": this request's drafter under the engine's --draft auto (a new field: no strata_ name)
        dr = sampling.get("xestrata_draft")
        if isinstance(dr, str) and dr in ("mtp", "dflash2", "df2", "auto", "off"):
            keys += f" draft={dr}"
        lp = sampling.get("xestrata_loop_passes", sampling.get("loop_passes"))
        if isinstance(lp, int) and not isinstance(lp, bool) and lp >= 1:
            keys += f" loop_passes={lp}"
        lco = sampling.get("loop_cd_omega")
        if isinstance(lco, (int, float)) and not isinstance(lco, bool):
            keys += f" loop_cd_omega={float(lco)!r}"
        lct = sampling.get("loop_cd_thinking")
        if isinstance(lct, bool):
            keys += f" loop_cd_thinking={1 if lct else 0}"
        # setup's calibration (tools/calibrate.py): engine settings for this request only, measured without a restart
        tune = sampling.get("strata_tune")
        if isinstance(tune, dict):
            for k in ("pcie_frac", "spec_min_p"):
                v = tune.get(k)
                if isinstance(v, (int, float)) and not isinstance(v, bool) and 0.0 <= float(v) <= 1.0:
                    keys += f" {k}={float(v)!r}"
            # --aux-cpus for this request: 1 puts the engine's threads that are neither pool workers nor the host on
            # the spare CPUs, 0 leaves them where they were created (true/false or 1/0; the engine started without a
            # spare CPU ignores a 1).  Anything else is not sent.
            ac = tune.get("aux_cpus")
            if isinstance(ac, bool) or (isinstance(ac, (int, float)) and ac in (0, 1)):
                keys += f" aux_cpus={int(ac)}"
        k = top_logprobs(sampling)
        if k is not None:
            keys += f" logprobs={k}"
            ids = allowed_ids(sampling)
            if ids:     # only these ids are printed (upstream 9ea044962, #3200); renormalised in LogprobEntries
                keys += " allowed=" + ",".join(str(i) for i in ids)
        # "strata_checkpoint": false - a one-shot call (a classification, a probe) whose turn no later request
        # extends: no conversation checkpoint for it (#830).  It still reuses a cached prefix.  Absent = as before.
        if sampling.get("strata_checkpoint") is False or sampling.get(KEEP_CKPT_KEY) is True:
            keys += " ckpt=0"
        # #2228: the pictures' keys (hex, in prompt order): the engine matches a picture by them, not by its embeddings
        ik = sampling.get("strata_img_keys")
        if isinstance(ik, list) and ik and all(isinstance(k, str) and k and all(c in "0123456789abcdef" for c in k)
                                               for k in ik):
            keys += " img_keys=" + ",".join(ik)
        # "strata_prefix" (resolved by Service.resolve_prefix to {"tokens": N}): the first N prompt tokens are a shared
        # prefix - the engine pins the checkpoint there.  Absent or unresolved = as before.
        prefix = sampling.get("strata_prefix")
        if isinstance(prefix, dict):
            pn = prefix.get("tokens")
            if isinstance(pn, int) and not isinstance(pn, bool) and pn > 0:
                keys += f" pin={pn}"
        # Candidate 8: system prompt / tool definitions head boundary -> engine protects head KV outside LRU slots
        hn = sampling.get("xestrata_head_tokens")
        if isinstance(hn, int) and not isinstance(hn, bool) and hn > 0:
            keys += f" head={hn}"
        # "strata_grammar" (Service.attach_grammar): the reply follows this grammar (src/core/grammar.cpp)
        grammar = sampling.get("strata_grammar")
        if isinstance(grammar, dict):
            keys += " grammar=" + base64.b64encode(json.dumps(grammar, ensure_ascii=False).encode()).decode("ascii")
        # the script guard's table (serve/script_guard.py; src/core/script_guard.hpp), its path in hex (spaces)
        sgt = sampling.get("strata_script")
        if isinstance(sgt, dict):
            keys += " script_table=" + str(sgt["table"]).encode().hex()
            keys += f" script_allow={sgt['allow']}" if sgt.get("allow") else ""
            keys += f" script_pending={sgt['pending']}" if sgt.get("pending") else ""
            keys += " script_code=1" if sgt.get("code") else ""
        return keys + StrataEngine.projection_key(sampling) + bias_api.engine_key(sampling.get("logit_bias"))

    @staticmethod
    def projection_key(sampling: dict) -> str:
        """`cvec=0|1`: the refusal-removal control vector for this request, when the engine was started with one
        (--control-vector-scaled; an engine without one ignores the key).  Absent = on.
        Accepts `refusal_removal` and the legacy alias `experimental_speed_projection`."""
        on = sampling.get("refusal_removal")
        if not isinstance(on, bool):
            on = sampling.get("experimental_speed_projection")
        return f" cvec={int(on)}" if isinstance(on, bool) else ""

    def _send(self, text: str):
        btrace("send>", text[:60])
        try:
            with self.wlock:
                proc = self.proc
                if proc is None or proc.stdin is None:
                    raise OSError("no engine")
                proc.stdin.write(text + "\n")
                proc.stdin.flush()
        except OSError:                                  # the pipe is gone: the engine died (not the client)
            raise EngineDied(f"the engine stopped unexpectedly ({exit_text(self.exit_code())})") from None

    def _control(self, cancel, on_token, stop_when=None, on_quiet=None):
        """Reads the control lines of the request on them (GEN / BGEN), yielding None heartbeats.  Calls on_token(id)
        for each `T`; returns ("done", None) at DONE, or ("badm", continues) at BADM (after DONE).  `stop_when()`
        true sends STOP once (the request is then read to its DONE).  `on_quiet()` runs whenever the engine has been
        quiet for half a second: between two PP lines of a read whose chunks take longer than that."""
        stopped = False
        beat = time.monotonic()
        while True:
            try:
                # A client can leave before the first PP/token.  Poll its Event as often as _take_control does;
                # the ten-second HTTP heartbeat is independent of how promptly STOP reaches the engine.
                line = self.lines.get(timeout=0.5)
            except queue.Empty:
                if cancel.is_set() and not stopped:
                    self._send("STOP")
                    stopped = True
                if on_quiet is not None:
                    on_quiet()
                if time.monotonic() - beat >= 10.0:
                    beat = time.monotonic()
                    yield None
                continue
            beat = time.monotonic()
            if line is None:
                raise EngineDied(f"the engine stopped unexpectedly ({exit_text(self.exit_code())})")
            if not line.startswith(("PP ", "INFO")):
                btrace("ctl<", self._ctl_mode, line.strip()[:60])
            if line.startswith("T "):
                on_token(int(line[2:]))
                if not stopped and (cancel.is_set() or (stop_when is not None and stop_when())):
                    self._send("STOP")
                    stopped = True
                yield False                              # a token is pending (not a heartbeat)
            elif line.startswith("PP "):
                f = line.split()
                if len(f) >= 3 and f[1].isdigit() and f[2].isdigit():
                    self.progress = (int(f[1]), int(f[2]))
                    self.progress_ms = float(f[3]) if len(f) >= 4 else 0.0
                    self.prefill_tok_s_mean = float(f[4]) if len(f) >= 5 else None
                if not stopped and cancel.is_set():
                    # #879: a Stop during the prompt read went out only after the first token (or after 10 s of
                    # silence, which a stream of PP lines never allows): the engine read the whole prompt first
                    self._send("STOP")
                    stopped = True
                yield None
            elif line.startswith("DONE"):
                self._parse_done(line)
                self._last_done = line
            elif line.startswith("BADM "):
                f = line.split()
                self._ctl_result = ("badm", len(f) >= 3 and f[2] == "1")
                return
            elif line.startswith("YIELDED "):            # the read gave way (BYIELD): <slot> <tokens read>
                f = line.split()
                if len(f) >= 3 and f[1].lstrip("-").isdigit() and f[2].isdigit():
                    self._yielded = (int(f[1]), int(f[2]))
            elif line.startswith("ERR"):
                self._ctl_erred = True                   # #1059: the engine refused it and is idle: no DONE follows
                raise ValueError(line[4:].strip())
            if line.startswith("DONE") and self._ctl_mode == "solo":
                self._ctl_result = ("done", None)
                return

    def _done_finish(self) -> str | None:
        """The finish field of the DONE line the control lines read last (None: none since it was cleared)."""
        f = (getattr(self, "_last_done", None) or "").split()
        return f[5] if len(f) > 5 else None

    def _drain_control(self, until: str, timeout: float = 300.0, born: int | None = None):
        """After a consumer left early: read the control lines up to the next `until` line (DONE or BADM) so the next
        request does not read this one's leftovers.  Returns that line (None: the engine ended or never answered).
        `born`: the engine process (self.gen) the request started on; once that one is gone there is nothing to
        drain - its end line was read already (by the request's own EngineDied), and waiting for another one held
        a request that had failed for the whole 300 s (#1012), or read the lines of the engine that replaced it."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if born is not None and (self.gen != born or not self.alive()):
                return None
            try:
                line = self.lines.get(timeout=max(0.1, min(1.0, end - time.monotonic())))
            except queue.Empty:
                continue
            if line is None:
                return None
            if line.startswith("DONE"):
                self._parse_done(line)
            if line.startswith(until) or line.startswith("ERR"):
                return line
        return None

    def _apply_bdone(self, f: list[str]) -> None:
        """BDONE counts the admission token too, but its clock starts after the admission's DONE: the slot time includes
        the admission time and the token is not counted twice; a figure the engine never reported stays unknown."""
        if len(f) >= 5 and isinstance(self.last, dict):
            admission_ms = self.last.get("decode_ms")
            self.last = {**self.last, "finish": f[3],
                         "decode_ms": admission_ms + float(f[4]) if admission_ms is not None else None,
                         "generated": int(f[2]) if f[2].isdigit() else None}

    def _bdone_after_eos(self, slot: int, wait_s: float = 2.0):
        """#1869: a request in a slot whose consumer left at the stop token has its BDONE right behind it (the engine
        prints it in the same window).  Read it here, so the request's figures are the slot leg's (the background wait
        would eat it, and the request kept the admission's single token).  None when it does not come in `wait_s`: then
        the background wait takes over."""
        if slot >= len(self.slot_q):
            return None
        end = time.monotonic() + wait_s
        while time.monotonic() < end:
            try:
                line = self.slot_q[slot].get(timeout=max(0.05, end - time.monotonic()))
            except queue.Empty:
                return None
            if line is None:
                return None
            if line.startswith("BDONE "):
                return line
        return None

    def _release_slot_when_done(self, slot: int, stream: list[int] | None = None,
                                born: int | None = None, already_releasing: bool = False):
        """A slot whose consumer left (a stop token, a stop string, a disconnect): BSTOP it and free it once the engine
        says BDONE (in the background).  `stream`: the prompt and every token of it so far - with the tokens still to
        come before BDONE, all but the last are what the slot holds then (the next turn of its conversation)."""
        if (born is not None and self.gen != born) or slot >= len(self.slot_q):
            return
        with self.slot_cv:
            q, busy, held = self.slot_q[slot], self.slot_busy, self.slot_held   # this process's: restart() replaces
            releasing = self.slot_releasing
            if not already_releasing:
                releasing.add(slot)
            checkpoints = getattr(self, "conv_checkpoints", None)
        try:
            self._send(f"BSTOP {slot}")
        except EngineDied:
            pass

        def wait():
            tail = list(stream or [])
            try:
                end = time.monotonic() + 600.0
                while time.monotonic() < end:
                    try:
                        line = q.get(timeout=5.0)
                    except queue.Empty:
                        if (born is not None and self.gen != born) or not self.alive():
                            tail = []
                            break
                        continue
                    if line is None:
                        tail = []
                        break
                    if line.startswith("BT "):
                        try:
                            tail.append(int(line.split()[2]))
                        except (IndexError, ValueError):
                            tail = []
                    if line.startswith("BDONE "):
                        if line.split()[3:4] == ["nonfinite"]:   # #879: the engine dropped the slot's state
                            tail = []
                        break
                held[slot] = tail[:-1] if stream and tail else []
                if checkpoints is not None:
                    if held[slot]:
                        checkpoints.record_slot(slot, held[slot], turn_id=self.TURN_ID)
                    else:
                        checkpoints.clear_slot(slot)
            finally:
                with self.slot_cv:
                    busy[slot] = False
                    releasing.discard(slot)
                    self.slot_cv.notify_all()
        try:
            threading.Thread(target=wait, daemon=True).start()
        except BaseException:
            with self.slot_cv:
                busy[slot] = False
                releasing.discard(slot)
                self.slot_cv.notify_all()
            raise

    BGEN_REFUSALS_MAX = 6    # #1994: how often one request tries another slot after the engine refused a BGEN
    SLOT_PARK_S = 2.0        # ... and how long a refused slot stays out of the picks

    def _park_slot(self, slot: int) -> None:
        """#1994: the engine refused a BGEN for `slot`.  Keep it busy here for SLOT_PARK_S (no request owns it), then
        give it back: the engine's view has caught up, or the next refusal parks it again."""
        with self.slot_cv:
            self.slot_claims.discard(slot)
            self.slot_busy[slot] = True
        busy = self.slot_busy

        def free():
            with self.slot_cv:
                if slot not in self.slot_claims and slot not in self.slot_releasing:
                    busy[slot] = False
                self.slot_cv.notify_all()
        t = threading.Timer(self.SLOT_PARK_S, free)
        t.daemon = True
        t.start()

    ORPHAN_SLOT_S = 3.0   # #1603: a busy flag nobody owns this long is a leak and is given back

    def _reap_orphan_slots(self) -> list[int]:
        """#1603: free the slots whose busy flag has no owner (no request holds or reserves them and no BDONE wait is
        running for them).  The caller holds slot_cv.  A flag that leaked kept every later request waiting for a slot
        that nothing would free - with nothing running, nothing queued and nothing for the frozen-engine check to see.
        A slot is only given back after it has looked ownerless for ORPHAN_SLOT_S, so a flag set a moment before its
        owner registers is never taken."""
        now = time.monotonic()
        freed = []
        for b, busy in enumerate(self.slot_busy):
            if busy and b not in self.slot_claims and b not in self.slot_releasing:
                first = self._orphan_seen.setdefault(b, now)
                if now - first >= self.ORPHAN_SLOT_S:
                    self.slot_busy[b] = False
                    self._orphan_seen.pop(b, None)
                    freed.append(b)
            else:
                self._orphan_seen.pop(b, None)
        if freed:
            print(f"[xestrata] parallel: slot(s) {', '.join(map(str, freed))} were marked busy with no request "
                  "using them "
                  "(issue #1603); freed, the waiting request goes on", flush=True)
            self.slot_cv.notify_all()
        return freed

    YIELDS_MAX = 2   # #656: how often one request's prompt read gives way to a shorter waiting one

    def _take_control(self, cancel, plen: int, after_epoch: int | None = None, new: bool = False):
        """Waits for the control lines (one prompt read at a time), yielding None heartbeats; False when cancelled.
        `after_epoch`: a request whose read gave way lets the requests waiting then go first.
        `new`: the request's first admission (XESTRATA_ADMIT_SHORT_FIRST orders only these)."""
        entry = [plen, time.monotonic(), new]           # (length, arrival, ordered: XESTRATA_ADMIT_SHORT_FIRST)
        with self.slot_cv:
            self.waiting += 1
            self.wait_lens.append(entry)
        beat = time.monotonic()
        try:
            while True:
                if not self.alive() and not getattr(self, "starting", False):
                    # #1012: the engine is gone and nobody is starting it again: this request was not sent, so it
                    # ends now (a clean 503) instead of waiting for control lines nothing will answer on.  While a
                    # restart is under way it keeps waiting and goes on with the new engine.
                    raise EngineDied("the engine stopped while this request waited; it was not sent")
                with self.slot_cv:
                    turn = after_epoch is None or self.ctl_epoch > after_epoch or self.waiting <= 1
                    if turn and new and ADMIT_SHORT_FIRST > 0:
                        turn = self._admit_next() is entry
                if turn and self.ctl.acquire(timeout=0.5):
                    if new and ADMIT_SHORT_FIRST > 0:
                        with self.slot_cv:              # a shorter one came while this one waited in acquire()
                            first = self._admit_next() is entry
                        if not first:
                            self.ctl.release()
                            with self.slot_cv:
                                self.slot_cv.notify_all()
                            continue
                    if self.alive():
                        break
                    self.ctl.release()                  # it died (or is being restarted) while this one was getting
                    turn = False                        # the lines: not the engine this request was meant for
                if not turn:
                    with self.slot_cv:
                        # #4738: the turn was read, and the lock given up, before this wait: a notification sent in
                        # between is gone.  Read it again under the lock and only wait when this request still has to.
                        eligible = after_epoch is None or self.ctl_epoch > after_epoch or self.waiting <= 1
                        if eligible and new and ADMIT_SHORT_FIRST > 0:
                            eligible = self._admit_next() is entry
                        if not eligible or not self.alive():
                            self.slot_cv.wait(timeout=0.5)
                if cancel.is_set():
                    return False
                if time.monotonic() - beat >= 10.0:     # a heartbeat every 10 s, as the engine's own wait
                    beat = time.monotonic()
                    yield None
        finally:
            with self.slot_cv:
                previous_waiting = self.waiting
                self.waiting = max(0, self.waiting - 1)
                if entry in self.wait_lens:
                    self.wait_lens.remove(entry)
                if (previous_waiting > 1 and self.waiting <= 1) or (new and ADMIT_SHORT_FIRST > 0):
                    # a waiter that leaves (cancelled, closed) can make another one the next in turn: tell it
                    self.slot_cv.notify_all()
        with self.slot_cv:
            self.ctl_epoch += 1
            self.slot_cv.notify_all()
        return True

    def _admit_next(self):
        """XESTRATA_ADMIT_SHORT_FIRST=<tokens> (the caller holds slot_cv): the new request that takes the control lines
        next - one whose prompt is at most that long (it reads little) before a longer one, in arrival order within
        each; a longer one that has waited XESTRATA_ADMIT_MAX_WAIT_S counts as short (it is never held back for good).
        Off (unset or 0): whoever gets the lock first, as before.  Only the order changes, never what is read."""
        now = time.monotonic()
        ordered = [e for e in self.wait_lens if len(e) > 2 and e[2]]
        if not ordered:
            return None
        return min(ordered, key=lambda e: (0 if e[0] <= ADMIT_SHORT_FIRST or now - e[1] >= ADMIT_MAX_WAIT_S else 1,
                                           e[1]))

    SOLO_AGAIN_MAX = 2      # how often a request left alone in a slot goes back to the solo path
    SOLO_AGAIN_MIN_LEFT = 32  # ... only with at least this many tokens still allowed (max_tokens)

    def _may_go_solo(self, left: int, times: int, embeddings) -> bool:
        """A request decoding in a slot that is alone now (no other slot busy, nobody waiting) goes back to the solo
        path with its MTP drafts: the engine continues it from the slot's sessions (its slot cache; INFO
        slot_cache=1).  XESTRATA_PARALLEL_SOLO=0 keeps it in the slot."""
        if (embeddings or times >= self.SOLO_AGAIN_MAX or left < self.SOLO_AGAIN_MIN_LEFT or
                not (self.info or {}).get("slot_cache") or envvars.get("PARALLEL_SOLO") == "0"):
            return False
        with self.slot_cv:
            return sum(1 for b in self.slot_busy if b) == 1 and self.waiting == 0

    def _shorter_waiting(self, plen: int) -> bool:
        """#656: someone waits for the control lines with a prompt under half this one's: worth giving way to."""
        with self.slot_cv:
            return any(e[0] * 2 <= plen for e in self.wait_lens)

    INKLING_ROUTE_MIN = 32      # a held prefix shorter than this does not decide the slot
    _side_note_said = False     # the "--parallel 2 keeps it" line is printed once per server run
    try:
        KEEP_IDLE_S = float((envvars.get("INKLING_KEEP_IDLE_S") or "600").strip() or 600)
    except ValueError:
        KEEP_IDLE_S = 600.0

    @staticmethod
    def inkling_keep_chats() -> bool:
        """#7226: keep a long chat in slot 0 when another slot is free, unless XESTRATA_INKLING_KEEP_CHATS=0."""
        return (envvars.get("INKLING_KEEP_CHATS") or "").strip().lower() not in ("0", "false", "no", "off")

    def _keeps_slot0_chat(self) -> bool:
        """#7226: slot 0 holds a chat of SIDE_REQUEST_MIN tokens or more that was used lately, and the switch is on."""
        return bool(
            self.inkling_keep_chats() and len(self.slot_held) > 0
            and len(self.slot_held[0]) >= self.SIDE_REQUEST_MIN
            and time.time() - self.slot_used[0] <= self.KEEP_IDLE_S
        )

    def _inkling_route(self, prompt: list[int]) -> int:
        """Inkling-2-Mini with several slots, nothing else running: where this prompt goes.  0 is the solo path (GEN:
        slot 0, where the drafter works); another number is the slot BGEN reads it in."""
        with self.slot_cv:
            held = [0 if self.slot_busy[b] else self._slot_prefix(b, prompt, 0) for b in range(self.batch)]
            best = max(range(self.batch), key=lambda b: (held[b], b == 0))
            if held[best] >= self.INKLING_ROUTE_MIN:
                return best
            if (not self.slot_busy[0] and len(self.slot_held[0]) >= self.SIDE_REQUEST_MIN
                    and (len(prompt) < self.SIDE_REQUEST_MIN or self._keeps_slot0_chat())):
                free = [b for b in range(1, self.batch) if not self.slot_busy[b]]
                if free:
                    return min(free, key=lambda b: (bool(self.slot_held[b]),
                                                    len(self.slot_held[b]) >= self.SIDE_REQUEST_MIN,
                                                    self.slot_used[b]))
            return 0

    def own_lp_lines(self, sampling, cancel, make_current=True):
        """A request asking for logprobs gets LP lines of its own, tagged with its cancel Event and kept on it (one per
        request, handed unchanged from the handler through Service.run): its last events can come after it left the
        queue, when the next request has the engine's lines already (upstream 9ea044962, #3200).  None when it did
        not ask; the engine's lines are then a fresh, untagged deque, as before."""
        if top_logprobs(sampling or {}) is None or cancel is None:
            if make_current:
                self.lp_lines = LPLines()
            return None
        lines = LPLines(cancel)
        cancel._xestrata_lp_lines = lines
        if make_current:
            self.lp_lines = lines
        return lines

    def generate_batched(self, ids, max_new, sampling, cancel, embeddings=None):
        """--batch.  Alone (no slot busy, nobody waiting): the solo path (GEN, with drafts: the fastest stream)
        - and when another request arrives meanwhile, this one is STOPped and continues in a batch slot (BGEN with
        its prompt + what it generated: the engine reuses that prefix).  Otherwise: BGEN into a free slot, then the
        slot's own BT lines until BDONE.  Several requests run at once; the control lines (prompt reading, admission)
        are taken one request at a time - and a long prompt read gives way at a chunk boundary to a waiting request
        with a much shorter prompt (#656: `BYIELD <slot>`; the part read waits in a slot and the read goes on after).
        A consumer that stops early leaves the engine in step: the solo request is STOPped and read to its DONE, an
        admission to its BADM, a slot is BSTOPped and freed at its BDONE."""
        if not self.alive():
            raise EngineDied("the engine is unavailable; this request was not sent")
        self.progress, self.progress_ms, self.reused = None, 0, 0
        born = self.gen                                 # the engine process this request is sent to
        keys = self.sampling_keys(sampling or {})
        cache_key = (sampling or {}).get("prompt_cache_key") or (sampling or {}).get("session_id")
        cache_key = cache_key if isinstance(cache_key, str) and cache_key else None
        first_user = (sampling or {}).get("xestrata_first_user")
        if first_user is not None:
            cache_key = (cache_key, first_user, ids)
        # logprobs: only a request the server let through (max_tokens 1, see the handler) asks for them here; its LP
        # lines go to its own LPLines, made the engine's while it has the control lines (below)
        own_lp = self.own_lp_lines(sampling, cancel, make_current=False)
        out: list[int] = []
        pending: list[int] = []
        prompt, left = list(ids), int(max_new)
        # Keep the wire form across BYIELD retries and append only the generated tail on promotion.
        ids_wire = ",".join(map(str, prompt))
        prompt_wire = ids_wire
        orig_len = len(prompt)   # a leg that continues an earlier one (prompt + what it generated) names where its
        # reply began: pen_from, the penalty window's start (solo -> slot, slot -> solo)
        reused0 = None      # the first read's reused tokens: a continued leg's count includes this request's own output
        # #1869: the figures of the legs that ended in a hand-back to the solo path (the final DONE adds to them)
        carry = {}
        yielded_legs = []   # prompt reads that gave way before producing output (their figures are summed once)
        ok = yield from self._take_control(cancel, len(prompt), new=True)
        if not ok:
            return
        holding, born = True, self.gen                  # (the engine it now has the control lines of)
        btrace("ctl acquired")
        slot, gen0, reserved = None, None, None
        slot_lease: conversation_cache.SlotLease | None = None
        reserved_lease: conversation_cache.SlotLease | None = None
        yielded_slot = False
        phase = "none"            # solo -> (admit -> slot) ; "done" once the engine has finished with this request
        stop_sent = False
        admission_pending, admission_before = False, None   # the admission's DONE is partial until BADM 0 or BDONE
        yields, solo_again, refused = 0, 0, 0
        solo_leg = None     # Inkling: (prompt, out_start, engine_gen): slot 0 holds it when this ends
        admit_wait, admit_since, admit_said = False, 0.0, False   # #1603: waiting for a slot, since when, said
        try:
            while True:   # a request in a slot that is left alone goes back to the solo path
                if not holding:
                    ok = yield from self._take_control(cancel, len(prompt))
                    if not ok:
                        return
                    holding, born = True, self.gen                  # (the engine it now has the control lines of)
                with self.slot_cv:
                    alone = not any(self.slot_busy) and self.waiting == 0
                if getattr(self, "inkling_engine", False) and self.batch > 1:
                    if alone and isinstance(cache_key, tuple):
                        with self.slot_cv:
                            route = self.pick_slot(prompt, cache_key)
                    else:
                        route = self._inkling_route(prompt) if alone else None
                    solo = alone and left > 1 and not embeddings and route == 0
                else:
                    solo = alone and left > 1
                if solo:
                    if getattr(self, "inkling_engine", False) and self.batch:
                        if (self.batch == 1 and not self._side_note_said
                                and len(self.slot_held[0]) >= self.SIDE_REQUEST_MIN
                                and len(prompt) < self.SIDE_REQUEST_MIN
                                and self._slot_prefix(0, prompt, 0) < self.INKLING_ROUTE_MIN):
                            self._side_note_said = True     # once per server run
                            print(f"[xestrata] a side request ({len(prompt)} tokens) replaced the cached chat "
                                  f"({len(self.slot_held[0])} tokens); --parallel 2 keeps it", flush=True)
                        self.slot_held[0] = []
                        if not (" ckpt=0" in keys and self.inkling_keep_chats()
                                and self.slot_prompt[0]
                                and prompt[:len(self.slot_prompt[0])] == self.slot_prompt[0]):
                            self.slot_prompt[0] = list(prompt)
                            self.slot_key[0] = cache_key
                        solo_leg = (list(prompt), len(out), self.gen)
                    pf = f" pen_from={orig_len - 1}" if len(prompt) > orig_len else ""
                    head = (f"GENI {left}{keys}{pf} {embeddings}" if embeddings
                            else f"GEN {left}{keys}{pf}")
                    self._last_done = None                  # (#879: this request's DONE decides below)
                    if own_lp is not None:
                        self.lp_lines = own_lp
                    self._send(f"{head} {prompt_wire}")
                    phase = "solo"
                    self._ctl_mode, self._ctl_result, self._yielded = "solo", None, None
                    self._ctl_erred = False

                    def others():
                        with self.slot_cv:
                            return self.waiting > 0

                    # at a PP line, and between two far apart (the engine takes it at its next boundary)
                    def give_way():
                        nonlocal reserved, reserved_lease
                        if (self.batch > 1 and reserved is None and not out and not embeddings and
                                yields < self.YIELDS_MAX and
                                self._shorter_waiting(len(prompt))):
                            with self.slot_cv:          # claim the slot before another waiter can take it
                                picked = self.pick_slot(prompt, cache_key)
                                if picked is not None:
                                    reserved_lease = conversation_cache.SlotLease(self, picked, born, cache_key)
                                    reserved = picked
                            if reserved is not None:
                                self._send(f"BYIELD {reserved}")
                    for x in self._control(cancel, pending.append, stop_when=others, on_quiet=give_way):
                        while pending:
                            t = pending.pop(0)
                            out.append(t)
                            yield t
                        if x is None:                       # a heartbeat (False: a token, flushed above)
                            give_way()
                            yield None
                    phase = "none"                          # its DONE is read
                    while pending:
                        t = pending.pop(0)
                        out.append(t)
                        yield t
                    if self._done_finish() == "nonfinite":    # #879 (never promoted to a slot)
                        raise EngineNonFinite("the engine's logits became non-finite (upstream Strata #879)")
                    if self._yielded is not None and reserved is not None and self._yielded[0] == reserved:
                        yielded_legs.append(self.last)
                        slot, reserved = reserved, None     # gave way: the read goes on in that slot (below)
                        slot_lease, reserved_lease = reserved_lease, None
                        yielded_slot = True
                    elif reserved is not None:              # it did not give way: the slot is free again
                        if reserved_lease is not None:
                            reserved_lease.restore_on_abort()
                            reserved_lease.release(clear_live=False)
                            reserved_lease = None
                        reserved = None
                    if slot is None:
                        finish = (self.last or {}).get("finish") if isinstance(self.last, dict) else None
                        left = int(max_new) - len(out)
                        stopped = bool(out) and out[-1] in self.eos_ids
                        if cancel.is_set() or left <= 0 or finish in ("stop", "length") or stopped:
                            return
                        if reused0 is None:
                            reused0 = (self.last or {}).get("reused")
                        # #1869: the solo leg's figures; the slot's admission (a copy of the held prefix:
                        # prompt_read 1) and BDONE replace them
                        carry_leg(carry, self.last)
                        prompt = list(ids) + out            # promoted: it continues in a batch slot from here
                        prompt_wire = ids_wire + ("," + ",".join(map(str, out)) if out else "")
                        keys = self.leg_keys(sampling or {}, len(out))
                while True:
                    if slot is None:
                        # a free slot (they free themselves at BDONE, which needs no control lines): the one that holds
                        # the start of this prompt (its conversation's last turn), else the one used longest ago.
                        # With none free the control lines are given back while waiting: a slot can be held by a read
                        # that gave way (BYIELD) and needs them to go on, so waiting with them is a deadlock - long,
                        # long, short at 0.25 s steps under parallel: 2 (ENGINE_REVIEW finding 1, reproduced in 0.1.41).
                        pick_t0 = time.monotonic()
                        while True:
                            patience = pick_t0 + self.OWN_SLOT_WAIT_S
                            with self.slot_cv:
                                slot = self.pick_slot(prompt, cache_key, patience_until=patience)
                                if slot is not None:
                                    if admit_wait:
                                        admit_wait = False
                                        self.admitting = max(0, self.admitting - 1)
                                    # Claim atomically under the same slot_cv acquisition via SlotLease fields below
                                    prev_key = self.slot_key[slot]
                                    prev_prompt = list(self.slot_prompt[slot]) if slot < len(self.slot_prompt) else []
                                    self.slot_busy[slot] = True
                                    self.slot_claims.add(slot)
                                    self.slot_key[slot] = cache_key
                                    slot_lease = object.__new__(conversation_cache.SlotLease)
                                    slot_lease.engine = self
                                    slot_lease.slot = slot
                                    slot_lease.born = born
                                    slot_lease.active = True
                                    slot_lease.handed_off = False
                                    slot_lease.prev_key = prev_key
                                    slot_lease.prev_prompt = prev_prompt
                                    slot_lease._busy = self.slot_busy
                                    slot_lease._claims = self.slot_claims
                                    slot_lease._releasing = self.slot_releasing
                                    slot_lease._key = self.slot_key
                                    slot_lease._live = self.slot_live
                                    slot_lease._prompt = self.slot_prompt
                                    break
                                if not admit_wait:          # #1603: counted while it waits for a slot (it holds no
                                    admit_wait, admit_since = True, time.monotonic()   # control lines then)
                                    self.admitting += 1
                            if holding:
                                self.ctl.release()
                                holding = False
                            with self.slot_cv:
                                if self.pick_slot(prompt, cache_key, patience_until=patience) is None:
                                    if (ENGINE_STALL_S or 0) > 0 and time.monotonic() - admit_since >= ENGINE_STALL_S:
                                        # the stall check of #1317 only watches a request on the control lines; one
                                        # waiting here is covered by looking for a slot nobody owns, and by saying so
                                        if not admit_said:
                                            admit_said = True
                                            busy = [b for b, v in enumerate(self.slot_busy) if v]
                                            waited = time.monotonic() - admit_since
                                            print(f"[xestrata] parallel: a request has waited {waited:.0f} s "
                                                  f"for a free slot (busy: {busy}, in use: {sorted(self.slot_claims)}, "
                                                  f"ending: {sorted(self.slot_releasing)}) (issue #1603)", flush=True)
                                    self._reap_orphan_slots()
                                if self.pick_slot(prompt, cache_key, patience_until=patience) is None:
                                    self.slot_cv.wait(timeout=1.0)
                            if cancel.is_set():
                                return
                            if not holding:
                                ok = yield from self._take_control(cancel, len(prompt))
                                if not ok:
                                    return
                                holding, born = True, self.gen
                    if self._yielded is not None:           # it gave way: the others waiting then go first
                        self.slot_held[slot] = list(prompt[:self._yielded[1]])
                        yielded_slot = True
                        self._yielded = None
                        yields += 1
                        self.ctl.release()
                        holding = False
                        with self.slot_cv:
                            epoch = self.ctl_epoch
                        ok = yield from self._take_control(cancel, len(prompt), after_epoch=epoch)
                        if not ok:
                            return
                        holding = True
                        if self.gen != born:                # engine restarted while yielded: re-pick on new engine
                            born = self.gen
                            if slot_lease is not None:
                                slot_lease.release()
                                slot_lease = None
                            slot, yielded_slot = None, False
                            continue
                    yielded_slot = False
                    while not self.slot_q[slot].empty():
                        self.slot_q[slot].get_nowait()
                    pf = f" pen_from={orig_len - 1}" if len(prompt) > orig_len else ""
                    head = (f"BGENI {slot} {left}{keys}{pf} {embeddings}" if embeddings
                            else f"BGEN {slot} {left}{keys}{pf}")
                    live = {"slot": slot, "state": "reading", "prompt_tokens": len(prompt), "generated": 0,
                            "started": time.time(), "first_token": None}
                    self.slot_live[slot] = live
                    self._last_done = None                  # (#879: this admission's DONE decides below)
                    if own_lp is not None:
                        self.lp_lines = own_lp
                    self._send(f"{head} {prompt_wire}")
                    self.slot_held[slot] = []               # the admission overwrites what the slot held
                    if hasattr(self, "conv_checkpoints"):
                        self.conv_checkpoints.clear_slot(slot)
                    if not (" ckpt=0" in keys and self.inkling_keep_chats()
                            and self.slot_prompt[slot]
                            and prompt[:len(self.slot_prompt[slot])] == self.slot_prompt[slot]):
                        self.slot_prompt[slot] = list(prompt)  # Inkling: valid once BDONE sets slot_held again (#7226)
                    admission_pending, admission_before = True, self.last
                    phase = "admit"
                    self._ctl_mode, self._ctl_result, self._yielded = "batch", None, None
                    self._ctl_erred = False
                    asked, first_token = False, False

                    def on_admit_token(token):
                        nonlocal first_token
                        first_token = True
                        pending.append(token)

                    def ask():        # as give_way above, for the slot this admission reads into
                        nonlocal asked
                        if (self.batch > 1 and not asked and not first_token and
                                not embeddings and yields < self.YIELDS_MAX and
                                self._shorter_waiting(len(prompt))):
                            self._send(f"BYIELD {slot}")
                            asked = True
                    try:
                        for x in self._control(cancel, on_admit_token, on_quiet=ask):
                            while pending:
                                t = pending.pop(0)
                                out.append(t)
                                yield t
                            if x is None:
                                ask()
                                yield None
                    except ValueError as e:
                        # #1994: the engine says this slot is not free (its view and ours differ for a moment, or a
                        # slot it still holds).  That is not the request's fault and nothing was read: park the slot
                        # for a moment (busy here too), and wait for another one - never a 400 for the conversation.
                        if not (self._ctl_erred and str(e).startswith("BGEN:") and left >= 1 and not cancel.is_set()):
                            raise
                        refused += 1
                        print(f"[xestrata] parallel: the engine refused slot {slot} ({e}); trying another slot "
                              f"({refused}/{self.BGEN_REFUSALS_MAX}) (issue #1994)", flush=True)
                        if refused > self.BGEN_REFUSALS_MAX:
                            raise GpuBusy("the engine's batch slots are not free right now; try again in a moment",
                                          retry_after=5) from e
                        self.slot_live[slot] = None
                        self.slot_held[slot] = []
                        if slot_lease is not None:
                            slot_lease.restore_on_abort()
                            slot_lease.active = False      # _park_slot takes over busy/claims for SLOT_PARK_S
                            slot_lease = None
                        phase = "none"
                        self._ctl_erred = False
                        self._park_slot(slot)
                        slot = None
                        continue
                    cont = bool(self._ctl_result and self._ctl_result[1])
                    admission_pending = cont
                    phase = "slot" if cont else "none"
                    while pending:
                        t = pending.pop(0)
                        out.append(t)
                        yield t
                    if not cont and self._done_finish() == "nonfinite":   # #879
                        raise EngineNonFinite("the engine's logits became non-finite (upstream Strata #879)")
                    if not cont and self._yielded is not None and self._yielded[0] == slot and not cancel.is_set():
                        yielded_legs.append(self.last)
                        continue                            # gave way: again once the shorter request is in
                    break
                self.ctl.release()
                holding = False
                if not cont:
                    return
                live.update(state="decoding", first_token=time.time(), generated=len(out))
                gen0 = len(out) - 1                         # the admission's own token: the slot feeds it first
                going_solo = False
                while True:
                    try:
                        line = self.slot_q[slot].get(timeout=10.0)
                    except queue.Empty:
                        if cancel.is_set() and not stop_sent:
                            self._send(f"BSTOP {slot}")
                            stop_sent = True
                        yield None
                        continue
                    if line is None:
                        phase = "none"
                        raise EngineDied(f"the engine stopped unexpectedly ({exit_text(self.exit_code())})")
                    if line.startswith("BT "):
                        t = int(line.split()[2])
                        out.append(t)
                        live["generated"] = len(out)
                        if cancel.is_set():
                            if not stop_sent:
                                self._send(f"BSTOP {slot}")
                                stop_sent = True
                            continue
                        yield t
                        if not going_solo and not stop_sent and self._may_go_solo(int(max_new) - len(out), solo_again,
                                                                                  embeddings):
                            self._send(f"BSTOP {slot}")         # alone now: on with the drafts (below)
                            going_solo = True
                    elif line.startswith("BDONE "):
                        phase = "none"
                        f = line.split()
                        self._apply_bdone(f)
                        admission_pending = False
                        # what the slot's sessions hold now: the prompt and every token fed (all but the last one)
                        self.slot_held[slot] = list(prompt) + out[gen0:-1] if len(out) > gen0 else []
                        if f[3:4] == ["nonfinite"]:              # #879: the engine dropped the slot's state
                            self.slot_held[slot] = []
                            if hasattr(self, "conv_checkpoints"):
                                self.conv_checkpoints.clear_slot(slot)
                            raise EngineNonFinite("the engine's logits became non-finite (upstream Strata #879)")
                        if hasattr(self, "conv_checkpoints") and self.slot_held[slot]:
                            self.conv_checkpoints.record_slot(
                                slot, self.slot_held[slot], turn_id=self.TURN_ID, prompt_len=len(prompt)
                            )
                        if (going_solo and f[3:4] == ["cancel"] and not cancel.is_set() and len(out) < int(max_new)
                                and not (out and out[-1] in self.eos_ids)):
                            # the solo path continues it: the engine copies the slot's sessions back (all but the
                            # last token are in them) and decodes with MTP drafts again
                            carry_leg(carry, self.last)         # #1869: the solo path's DONE replaces these figures
                            self.slot_used[slot] = time.time()
                            if slot_lease is not None:
                                slot_lease.release()
                                slot_lease = None
                            slot, gen0 = None, None
                            if reused0 is None:
                                reused0 = (self.last or {}).get("reused")
                            prompt, left = list(ids) + out, int(max_new) - len(out)
                            prompt_wire = ids_wire + "," + ",".join(map(str, out))
                            keys = self.leg_keys(sampling or {}, len(out))
                            solo_again += 1
                            btrace("back to the solo path")
                            break
                        return
        finally:
            # a consumer that left early (or an error): keep the engine and this server in step
            btrace("finally phase", phase, "slot", slot, "holding", holding)
            try:
                if phase in ("solo", "admit") and (self.gen != born or not self.alive()):
                    phase = "none"                      # #1012: its engine is gone: nothing to stop or drain
                if phase in ("solo", "admit") and self._ctl_erred:
                    phase = "none"                      # #1059: it ended on the engine's ERR: no DONE to wait 300 s for
                if phase == "solo":
                    self._send("STOP")
                    self._drain_control("DONE", born=born)
                elif phase == "admit":
                    # #156/#160: STOP an abandoned admission before draining BADM so a disconnect mid-prefill does
                    # not read the entire prompt and leak into a batch slot.
                    self._send("STOP")
                    line = self._drain_control("BADM", born=born)
                    if line and line.startswith("BADM "):
                        admission_pending = line.split()[2:3] == ["1"]
                    if line and line.startswith("BADM ") and line.split()[2:3] == ["1"]:
                        phase = "slot"
            except EngineDied:
                pass
            bdone_in = False
            eos = getattr(self, "eos_ids", EOS_IDS)
            if phase == "slot" and slot is not None and out and out[-1] in eos and self.gen == born:
                bd = self._bdone_after_eos(slot)            # (#1869) the slot's figures, not the admission's
                if bd is not None:
                    self._apply_bdone(bd.split())
                    admission_pending = False
                    bdone_in = True
            ended_on_yield = bool(yielded_legs and self.last is yielded_legs[-1])
            if admission_pending and isinstance(self.last, dict) and (self.last is not admission_before or carry):
                # a background drain owns the rest: the admission's one token and time are not this request's totals
                self.last = {**self.last, "generated": None, "decode_ms": None}
            if reused0 is not None and isinstance(self.last, dict):
                self.last = {**self.last, "reused": reused0}
            if carry and isinstance(self.last, dict):
                self.last = add_carry(carry, self.last)
            earlier_reads = yielded_legs[:-1] if ended_on_yield else yielded_legs
            if earlier_reads and isinstance(self.last, dict):
                self.last = prefill_leg_stats(earlier_reads, self.last, len(ids))
            if holding:
                self.ctl.release()
            if admit_wait:
                with self.slot_cv:
                    self.admitting = max(0, self.admitting - 1)
            if (solo_leg is not None and self.gen == born and solo_leg[2] == self.gen
                    and slot != 0 and len(self.slot_held)):
                # Inkling: slot 0 holds the solo leg's session: its prompt and every token fed (all but the last).
                self.slot_held[0] = (solo_leg[0] + out[solo_leg[1]:-1]) if len(out) > solo_leg[1] else []
                self.slot_used[0] = time.time()
                if hasattr(self, "conv_checkpoints"):
                    if self.slot_held[0]:
                        self.conv_checkpoints.record_slot(
                            0, self.slot_held[0], turn_id=self.TURN_ID, prompt_len=len(solo_leg[0])
                        )
                    else:
                        self.conv_checkpoints.clear_slot(0)
            if reserved_lease is not None:
                reserved_lease.restore_on_abort()
                reserved_lease.release(clear_live=False)
            elif reserved is not None and self.gen == born:
                with self.slot_cv:
                    self.slot_busy[reserved] = False
                    self.slot_claims.discard(reserved)
                    self.slot_cv.notify_all()
            if slot is not None:
                same_engine = self.gen == born
                if same_engine:
                    self.slot_live[slot] = None
                    self.slot_used[slot] = time.time()
                if same_engine and phase == "slot" and bdone_in:
                    stream = list(prompt) + out[gen0:] if gen0 is not None and len(out) > gen0 else None
                    self.slot_held[slot] = stream[:-1] if stream else []     # as the BDONE wait leaves it
                    if hasattr(self, "conv_checkpoints"):
                        if self.slot_held[slot]:
                            self.conv_checkpoints.record_slot(
                                slot, self.slot_held[slot], turn_id=self.TURN_ID, prompt_len=len(prompt)
                            )
                        else:
                            self.conv_checkpoints.clear_slot(slot)
                    if slot_lease is not None:
                        slot_lease.release()
                    else:
                        with self.slot_cv:
                            self.slot_busy[slot] = False
                            self.slot_claims.discard(slot)
                            self.slot_cv.notify_all()
                elif same_engine and phase == "slot":
                    self.slot_held[slot] = []
                    if hasattr(self, "conv_checkpoints"):
                        self.conv_checkpoints.clear_slot(slot)
                    stream = list(prompt) + out[gen0:] if gen0 is not None and len(out) > gen0 else None
                    if slot_lease is not None:
                        if slot_lease.hand_to_releasing():
                            self._release_slot_when_done(slot, stream, born=born, already_releasing=True)
                    else:
                        self._release_slot_when_done(slot, stream, born=born)
                        with self.slot_cv:
                            self.slot_claims.discard(slot)
                else:
                    if same_engine and yielded_slot:
                        # Cancelled while yielded: tell the engine to drop the partial slot state and clear cache
                        with contextlib.suppress(EngineDied):
                            self._send(f"BSTOP {slot}")
                        self.slot_held[slot] = []
                        if hasattr(self, "conv_checkpoints"):
                            self.conv_checkpoints.clear_slot(slot)
                    if same_engine and (cancel.is_set() or not out) and not self.slot_held[slot]:
                        if slot_lease is not None:
                            slot_lease.restore_on_abort()
                    if slot_lease is not None:
                        slot_lease.release()
                    elif same_engine:
                        with self.slot_cv:
                            self.slot_busy[slot] = False
                            self.slot_claims.discard(slot)
                            self.slot_cv.notify_all()

    slot_groups = 1         # --batch-groups (set when the engine starts)
    SLOT_PREFIX_MIN = 512   # a held prefix shorter than this is not worth unbalancing the pipeline's groups
    SIDE_REQUEST_MIN = 2048  # #6463: protect large parked conversations from tiny side-request eviction
    TURN_ID = 248045        # <|im_start|>: the engine's default --turn-token (its turn checkpoint sits at the last one)
    OWN_SLOT_WAIT_S = 5.0   # Inkling: a later pass of a slot's request waits this long for that slot to be released
    try:
        SLOT0_PREFIX_MAX = int((envvars.get("SLOT0_PREFIX") or "512").strip() or 512)
    except ValueError:
        SLOT0_PREFIX_MAX = 512

    def drafter_in_slot_zero(self) -> bool:
        """Inkling-2-Mini started with its DSpark or DFlash 2 drafter (slot 0 only)."""
        return bool(
            getattr(self, "inkling_engine", False)
            and (getattr(self, "info", None) or {}).get("drafting") in ("dspark", "dflash2")
        )

    def _slot_prefix(self, b: int, prompt: list[int], last_msg: int) -> int:
        """What of `prompt` slot `b`'s cache serves: the whole held stream, a prompt-end checkpoint (Inkling),
        or the deepest valid turn / recorded checkpoint strictly before a mid-prompt edit (#17)."""
        h = self.slot_held[b]
        if not h:
            return 0
        ck = self.slot_prompt[b] if b < len(getattr(self, "slot_prompt", ())) else []
        inkling = bool(getattr(self, "inkling_engine", False))
        idx = getattr(self, "conv_checkpoints", None)
        if idx is not None:
            m = idx.match_slot(
                b, h, prompt, turn_id=self.TURN_ID, slot_prompt=ck, inkling=inkling, last_msg=last_msg
            )
        else:
            m = conversation_cache.match_cached_prefix(
                h, prompt, turn_id=self.TURN_ID, prompt_end=ck, inkling=inkling, last_msg=last_msg
            )
        return m.reuse

    def pick_slot(self, prompt: list[int], key: str | tuple | None = None,
                  patience_until: float | None = None) -> int | None:
        """A free slot for `prompt` (the caller holds slot_cv): the one whose held tokens are the longest start of the
        prompt (the engine then reads only the rest), else one the same session (`key`, the request's
        prompt_cache_key) took last - what it holds is that session's own, which this prompt supersedes - else an
        empty one, else the one used longest ago - so the conversations other slots hold stay for their next turns.
        None: every slot is busy."""
        if patience_until is not None and getattr(self, "inkling_engine", False) and time.monotonic() < patience_until:
            for b in range(self.batch):
                sp = self.slot_prompt[b] if b < len(getattr(self, "slot_prompt", ())) else []
                if self.slot_busy[b] and sp and len(prompt) > len(sp) and prompt[:len(sp)] == sp:
                    return None
        free = [b for b in self.slot_order if not self.slot_busy[b]]
        if not free:
            return None
        if isinstance(key, tuple):
            # Ownership is distinct from the engine's exact KV match. A shared system prefix alone
            # must not let a title request or another chat take a slot away from its owner.
            def same_chat(b):
                old = self.slot_key[b]
                if not self.slot_held[b] or not isinstance(old, tuple) or old[:2] != key[:2]:
                    return False
                half = (min(len(old[2]), len(key[2])) + 1) // 2
                return half > 0 and all(old[2][i] == key[2][i] for i in range(half))

            own = [b for b in free if same_chat(b)]
            empty = [b for b in free if not self.slot_held[b]]
            if not own and not empty:
                return min(free, key=lambda b: self.slot_used[b])
            free = own or empty
        # #52: where the prompt's last message starts (its second-to-last <|im_start|>, before the reply's header).
        turns = [i for i, t in enumerate(prompt) if t == self.TURN_ID]
        last_msg = turns[-2] if len(turns) >= 4 else 0

        def held_prefix(b):
            return self._slot_prefix(b, prompt, last_msg)
        best = max(free, key=held_prefix)
        # #7226: slot 0 holds a long chat and another slot is free: the drafter's preference gives way
        keep0 = getattr(self, "inkling_engine", False) and self._keeps_slot0_chat() and any(b != 0 for b in free)
        if (self.drafter_in_slot_zero() and 0 in free and not keep0
                and (best == 0 or held_prefix(best) < self.SLOT0_PREFIX_MAX)):
            return 0
        # without --batch-groups a held prefix of any length is taken, as before
        if held_prefix(best) >= (self.SLOT_PREFIX_MIN if self.slot_groups > 1 else 1):
            return best
        own = [b for b in free if isinstance(key, str) and self.slot_key[b] == key]
        if own:
            return min(own, key=lambda b: self.slot_used[b])
        # pipelined groups: a group's window spans its slots up to its last busy one, so a free slot below a busy one
        # of its group costs no extra row: such a hole is filled first (upstream 2c7c02ab, #793)
        gs = getattr(self, "slot_gs", 0)
        if gs:
            holes = [b for b in free if any(self.slot_busy[x] for x in range(b + 1, b - b % gs + gs))]
            if holes:
                return min(holes, key=self.slot_order.index)
        # with --batch-groups: the group with the fewest busy slots first; then empty, then least recent
        busy_in: dict[int, int] = {}
        for b in range(self.batch):
            if self.slot_busy[b]:
                busy_in[self.slot_group[b]] = busy_in.get(self.slot_group[b], 0) + 1
        return min(free, key=lambda b: (busy_in.get(self.slot_group[b], 0) if self.slot_groups > 1 else 0,
                                        bool(self.slot_held[b]),
                                        len(self.slot_held[b]) >= self.SIDE_REQUEST_MIN,
                                        self.slot_used[b]))

    def slots_view(self) -> list[dict]:
        """/metrics: each batch slot - idle (with the tokens it holds for a next turn), reading or decoding."""
        now, view = time.time(), []
        for b in range(self.batch):
            r = self.slot_live[b]
            if r is None:
                view.append({"slot": b, "state": "idle", "held_tokens": len(self.slot_held[b])})
                continue
            ft = r.get("first_token")
            view.append({"slot": b, "state": r["state"], "prompt_tokens": r["prompt_tokens"],
                         "generated": r["generated"], "elapsed_s": round(now - r["started"], 1),
                         "tok_s": round(r["generated"] / max(1e-6, now - ft), 1) if ft else None})
        return view

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, prefill_only=False):
        """Yields token ids, and None as a heartbeat every 10 s while the engine is quiet (reading a long prompt):
        the HTTP layer turns it into an SSE comment, which keeps clients' watchdogs calm and notices a client that
        has gone.  A consumer that stops early (or `cancel`) makes the engine STOP, so it does not run to max_new."""
        if not self.alive():
            raise EngineDied("the engine is unavailable; this request was not sent")
        bias_api.validate_request(sampling or {}, self, None)
        if getattr(self, "batch", 0):
            yield from self.generate_batched(ids, max_new, sampling, cancel, embeddings)
            return
        self.progress, self.progress_ms, self.reused = None, 0, 0
        self.prefill_tok_s_mean = None
        self.own_lp_lines(sampling, cancel)             # this request's LP lines only
        # an image request takes the same sampling keys as text (#75: it used to decode greedily whatever was asked)
        head = f"GENI {int(max_new)}{self.sampling_keys(sampling or {})} {embeddings}" if embeddings else \
            f"GEN {int(max_new)}{self.sampling_keys(sampling or {})}"
        if prefill_only:                                 # split serving (serve/split.py): read the prompt, no token
            if embeddings or int(max_new) != 0:
                raise ValueError("prefill_only is a text prompt and max_new 0")
            head = "GEN 0 prefill=1"
        try:
            self.proc.stdin.write(f"{head} {','.join(map(str, ids))}\n")
            self.proc.stdin.flush()
        except OSError:                                  # the pipe is gone: the engine died (not the client)
            raise EngineDied(f"the engine stopped unexpectedly ({exit_text(self.exit_code())})") from None
        done = False
        # #481: how long the engine may stay silent from here.  Until the first line: the request's first prompt
        # chunk at the slowest prompt reading on top of silence_s; a PP line resets it to its own chunk's time.
        silence = float(self.silence_s or 0)
        allow = silence + min(len(ids), PP_CHUNK_MAX) / PP_FLOOR_TOK_S if silence > 0 else 0.0
        heard, read_to = time.monotonic(), 0
        beat = heard
        stall_s = ENGINE_STALL_S or 0.0
        stall_state: dict = {}
        try:
            while True:
                wait = 10.0
                if allow > 0:
                    wait = min(wait, allow - (time.monotonic() - heard))
                    if wait <= 0:
                        done = True                       # no STOP and no drain: nothing is listening
                        raise self._silent(f"the engine said nothing for {time.monotonic() - heard:.0f} s during "
                                           "the request")
                try:
                    line = self.lines.get(timeout=min(wait, 0.5))
                except queue.Empty:
                    if cancel.is_set():
                        return
                    if stall_s > 0:
                        try:
                            self._stall_check(heard, stall_state, stall_s)
                        except EngineSilent:
                            done = True                   # as above: nothing is listening
                            raise
                    if allow > 0 and time.monotonic() - heard >= allow:
                        continue                          # enforce the expired deadline before another heartbeat
                    if time.monotonic() - beat >= 10.0:
                        beat = time.monotonic()
                        yield None                        # polling cancellation does not add HTTP heartbeats
                    continue
                if line is None:
                    done = True
                    raise EngineDied(f"the engine stopped unexpectedly ({exit_text(self.exit_code())})")
                heard = time.monotonic()                  # any line is output: T, PP, RESUME, INFO ...
                beat = heard
                if stall_state:
                    stall_state.clear()
                if line.startswith("T "):
                    allow = silence
                    if cancel.is_set():
                        return
                    yield int(line[2:])
                elif line.startswith("PP "):
                    # prompt progress, one per chunk, and a heartbeat too: the lines reset the 10 s wait, so without
                    # the yield below a long prompt would send no keep-alive at all
                    f = line.split()
                    if len(f) >= 3 and f[1].isdigit() and f[2].isdigit():
                        self.progress = (int(f[1]), int(f[2]))
                        self.progress_ms = float(f[3]) if len(f) >= 4 else 0.0
                        self.prefill_tok_s_mean = float(f[4]) if len(f) >= 5 else None
                        rate, chunk = self.prefill_tok_s_mean or 0.0, int(f[1]) - read_to
                        read_to = int(f[1])
                        if silence > 0 and rate > 0 and chunk > 0:   # #481: the next chunk, as long as this one
                            allow = max(silence, PP_SLACK * chunk / rate)
                    if cancel.is_set():
                        return
                    yield None
                elif line.startswith("RESUME "):          # the reused tokens: the first chunk starts after them
                    try:
                        read_to = self.reused = int(line.split()[1])
                    except (IndexError, ValueError):
                        pass
                elif line.startswith("DONE"):
                    self._parse_done(line)
                    done = True
                    if self.last.get("finish") == "nonfinite":   # #879
                        raise EngineNonFinite("the engine's logits became non-finite (upstream Strata #879)")
                    return
                elif line.startswith("ERR"):
                    done = True
                    self._swallow_trailing_done()   # an engine that ended the request on ERR may still print its DONE
                    raise ValueError(line[4:].strip())
        finally:
            if not done:                                  # the consumer stopped early: stop the engine, drain to DONE
                # the engine can be ended or restarted on another thread meanwhile: close() closes stdin (a
                # write then raises ValueError) before it clears `proc` (None then) - the STOP has nobody to
                # reach, and the request's own outcome must not be replaced by that error
                proc = self.proc
                if self.can_stop and proc is not None:
                    try:
                        proc.stdin.write("STOP\n")
                        proc.stdin.flush()
                    except (OSError, ValueError):
                        pass
                # #481: never an untimed wait here - it holds the request FIFO, and an engine that lost step never
                # answers.  An engine that honours STOP gets the current allowance in all (a STOP during a prompt
                # chunk is seen after it); an older one runs on to max_new, so each line only has to come in time.
                heard = time.monotonic()
                while True:
                    left = allow - (time.monotonic() - heard) if allow > 0 else None
                    try:
                        if left is not None and left <= 0:
                            raise queue.Empty
                        line = self.lines.get(timeout=left)
                    except queue.Empty:
                        raise self._silent("the engine did not finish the request after it was stopped (STOP) "
                                           f"within {allow:.0f} s") from None
                    if line is None or line.startswith("ERR"):
                        break
                    if line.startswith("DONE"):
                        self._parse_done(line)
                        break
                    if not self.can_stop:
                        heard = time.monotonic()

    def _swallow_trailing_done(self, wait: float = 0.3) -> None:
        """A request that ends on `ERR ...` is over, but an engine that also prints the request's `DONE` after it (the
        DeepSeek engine did, after its NaN stop) would hand that DONE to the NEXT request as its own: 0 tokens at
        once, and every answer after it one request late.  So a short wait for a trailing DONE (or ERR) of the same
        request, taken off the queue and dropped, before the request is reported failed and the FIFO released.  An
        engine that prints only the ERR costs the wait."""
        end = time.monotonic() + wait
        while True:
            left = end - time.monotonic()
            if left <= 0:
                return
            try:
                late = self.lines.get(timeout=left)
            except queue.Empty:
                return
            if late is None or late.startswith(("DONE", "ERR")):
                return

    def _activity(self) -> tuple[float, int] | None:
        """#1317: (CPU seconds, I/O bytes) the engine process has used so far, or None when they cannot be read."""
        try:
            import psutil
            if self.proc is None:
                return None
            pr = psutil.Process(self.proc.pid)
            t = pr.cpu_times()
            io = pr.io_counters()
            return (t.user + t.system, io.read_bytes + io.write_bytes)
        except Exception:  # noqa: BLE001 - psutil missing, the process gone, no permission: no reading
            return None

    def _stall_check(self, heard: float, state: dict, stall_s: float) -> None:
        """#1317: called while the engine is silent.  Takes a baseline soon after the last line, and at stall_s of
        silence compares: no CPU and no I/O in all that time -> the engine is ended (EngineSilent); work going on -> one
        warning."""
        age = time.monotonic() - heard
        if state.get("base") is None:
            state["base"] = self._activity()
            return
        if age < state.get("next", stall_s) or state["base"] is None:
            return
        now = self._activity()
        try:
            gpu_working = bool(self.gpu_busy()) if self.gpu_busy is not None else False
        except Exception:  # noqa: BLE001 - a telemetry hiccup must not decide anything
            gpu_working = False
        if now is not None and not gpu_working and engine_frozen(state["base"], now):
            raise self._silent(f"the engine said nothing for {age:.0f} s and used no CPU or disk in that time (frozen; "
                               "XESTRATA_ENGINE_STALL_S sets this, 0 = off)")
        if now is not None:   # working: look again after another window from here, and say so once
            state["base"], state["next"] = now, age + stall_s
            if not state.get("warned"):
                state["warned"] = True
                print(f"[xestrata] the engine has said nothing for {age:.0f} s but is still working; it is not ended "
                      "(the limit is engine_silence_s). If it is stuck, \"engine_silence_s\" can be set lower.",
                      flush=True)
        else:
            state["next"] = float("inf")   # no reading (psutil missing): nothing to decide on

    def _silent(self, what: str) -> EngineSilent:
        """#481: end an engine that lost step with the server (its main thread waits for a command the server never
        sends), so the next request starts it again: killed now, its GPU and RAM go back with the process."""
        self.silent_note = ("The engine and the server lost step (issue #481; a very slow PC can raise "
                            "\"engine_silence_s\" in the config, 0 = wait forever). If it happens again, please add "
                            "the end of the engine log to an issue at github.com/MistVVK/XeStrata/issues.")
        self.ended = True                               # not alive from now: the next request restarts it
        proc = self.proc
        end_gpu_process(proc)
        try:
            if proc is not None:
                proc.wait(timeout=20)                       # restart() -> close() handles one that is still exiting
        except (OSError, AttributeError, subprocess.TimeoutExpired):
            pass
        return EngineSilent(f"{what}; the server ended the engine")

    def session_file(self, action: str, path: str) -> dict:
        """Disk sessions: `SAVE <path>` / `RESTORE <path>` between requests (the caller holds the service FIFO).
        -> {"tokens", "bytes", "ms"}.  SessionRefused (kind, published) when the engine refused or failed the file and
        is still in step (`SERR <kind> <0|1> <reason>`).  Any line this exchange does not allow - an unknown or
        malformed one, a bare ERR, an answer with negative counts or a non-finite time - means the two sides lost
        step: the engine is ended (EngineDied) and the next request starts it again.  EngineDied also when it ended
        by itself (a restore transfer that failed after the device state changed ends it on purpose: FATAL), and
        EngineSilent (#481) when it printed nothing valid for engine_silence_s - a SESSION progress line (one per
        block of the file moved, at most 16 MiB) counts only when its numbers are.  `SWAIT <phase> <seconds>` announces
        a step that blocks in one call (a flush, the device transfer): until the next line the wait is that step's
        explicit allowance (at most SESSION_WAIT_MAX_S) when it is longer than engine_silence_s - no more, so a step
        that never ends is still ended."""
        if action not in ("save", "restore") or any(c in path for c in "\r\n\0"):
            raise ValueError("invalid session command")
        proc = self.proc
        try:
            if proc is None or proc.stdin is None:
                raise OSError("no engine")
            proc.stdin.write(f"{'SAVE' if action == 'save' else 'RESTORE'} {path}\n")
            proc.stdin.flush()
        except OSError:
            raise EngineDied(f"the engine stopped unexpectedly ({exit_text(self.exit_code())})") from None
        silence = float(self.silence_s or 0)
        heard = time.monotonic()
        want = "SAVED" if action == "save" else "RESTORED"

        def out_of_step(line: str) -> EngineDied:
            self.ended = True                               # not alive from now: the next request restarts it
            end_gpu_process(proc)
            try:
                proc.wait(timeout=20)
            except (OSError, AttributeError, subprocess.TimeoutExpired):
                pass
            return EngineDied(f"the engine answered a session {action} with {line.strip()[:200]!r}; "
                              "the server ended the engine")

        def count(s: str) -> int:
            if not s.isdigit():                             # no sign, no blank, no fraction
                raise ValueError
            return int(s)

        last_done = -1
        allow = 0.0                                         # the announced blocking step's allowance, seconds
        while True:
            limit = max(silence, allow)
            left = limit - (time.monotonic() - heard) if silence > 0 else None
            try:
                if left is not None and left <= 0:
                    raise queue.Empty
                line = self.lines.get(timeout=left)
            except queue.Empty:
                raise self._silent(f"the engine said nothing for {limit:.0f} s during a session {action}"
                                   + (f" (in a blocking step allowed {allow:.0f} s)" if allow > silence else "")
                                   ) from None
            if line is None:
                raise EngineDied(f"the engine stopped unexpectedly ({exit_text(self.exit_code())})")
            f = line.split()
            head = f[0] if f else ""
            if head == "SESSION":                          # a large file moving: progress, and a heartbeat
                try:
                    if len(f) != 3:
                        raise ValueError
                    done, total = count(f[1]), count(f[2])
                    if done > total or done < last_done:
                        raise ValueError
                except ValueError:
                    raise out_of_step(line) from None
                last_done = done
                heard, allow = time.monotonic(), 0.0
                continue
            if head == "SWAIT":                            # a blocking step starts: its bounded allowance
                try:
                    if len(f) != 3 or not f[1].isalpha() or not f[1].isascii():
                        raise ValueError
                    seconds = count(f[2])
                    if not 0 < seconds <= SESSION_WAIT_MAX_S:
                        raise ValueError
                except ValueError:
                    raise out_of_step(line) from None
                heard, allow = time.monotonic(), float(seconds)
                continue
            if head == "FATAL":
                raise EngineDied(line[6:].strip() or "the engine ended during a session restore")
            if head == "SERR":
                parts = line.rstrip("\r\n").split(" ", 3)
                if len(parts) != 4 or parts[1] not in SessionRefused.STATUS or parts[2] not in ("0", "1"):
                    raise out_of_step(line)
                raise SessionRefused(parts[1], parts[3].strip(), parts[2] == "1")
            if head == want:
                try:
                    if len(f) != 4:
                        raise ValueError
                    tokens, size, ms = count(f[1]), count(f[2]), float(f[3])
                    if not math.isfinite(ms) or ms < 0:
                        raise ValueError
                except ValueError:
                    raise out_of_step(line) from None
                return {"tokens": tokens, "bytes": size, "ms": ms}
            if head == "INFO" or head == "WARN":          # engine log lines may interleave; they are not answers
                heard = time.monotonic()
                downgrades.from_info_line(line, "text engine")
                continue
            raise out_of_step(line)

    def close(self):
        """End the engine process: QUIT first (the engine frees its memory itself - unpinning tens of GB can take
        a while), then terminate, then kill, each given 20 s.  Raises EngineStuck when it still runs after all three."""
        if self.proc is None:
            return
        try:
            if not line_process.shutdown(self.proc, 20, 20, 20, close_stdin=True):
                raise EngineStuck("XeStrata is still releasing GPU/RAM; retry unloading after it exits")
        finally:
            if self.proc.poll() is not None:
                if self.pump is not None and self.pump.ident is not None:   # a restart can stop before starting it
                    self.pump.join(timeout=2)
                try:
                    self.proc.stdin.close()             # buffered data may flush again after the engine has exited
                except OSError:
                    pass
                self.proc.stdout.close()
                if self.log not in (None, subprocess.DEVNULL):
                    self.log.close()
                self.proc = None
                self.ended = True
                self.progress, self.last = None, {}
                self.progress_ms, self.reused = 0, 0


IMAGE_URL_MAX = 32 << 20        # an image URL is read up to this (the web app attaches pictures of up to 20 MB)


def private_url_host(url: str) -> str | None:
    """#28: the address an image URL's host resolves to when it is not a public one (loopback, link-local - the cloud
    metadata address -, private, reserved, multicast), else None.  A request's image URL must not make the server a
    proxy into its own network; XESTRATA_IMAGE_URL_PRIVATE=1 allows it (pictures served from the LAN on purpose).  An
    address that changes between this check and the connection (DNS rebinding) is not caught."""
    import ipaddress
    if (envvars.get("IMAGE_URL_PRIVATE") or "").strip() == "1":
        return None
    parts = urlsplit(url)
    host = parts.hostname or ""
    try:
        port = parts.port or (443 if parts.scheme == "https" else 80)
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except (OSError, UnicodeError):
        return None                                     # not resolvable: the fetch itself says so
    for info in infos:
        addr = ipaddress.ip_address(str(info[4][0]).split("%")[0])
        if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
            addr = addr.ipv4_mapped
        if not addr.is_global:
            return str(addr)
    return None


class _PublicRedirects(urllib.request.HTTPRedirectHandler):
    """#28: a redirect to a private address is refused as the first URL is (a public URL could bounce inward)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if (addr := private_url_host(newurl)) is not None:
            raise ValueError(f"the image URL redirects to a private address ({addr}); XESTRATA_IMAGE_URL_PRIVATE=1 "
                             "allows it")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def network_path(path: str) -> bool:
    r"""A path to another computer: \\host\share or //host/share (either slash), \\?\UNC\host\..., \\.\UNC\host\...
    or the NT form \??\UNC\host\...  Windows connects to that host at the first look at the path (os.path.isfile is
    enough) and signs in with the user's NTLM credentials.  \\?\ and \??\ name local files too; no client needs them."""
    p = path.replace("/", "\\")
    return p.startswith("\\\\") or p.startswith("\\??\\")


def vision_label(cfg: dict) -> str:
    return "the GPU encoder" if cfg.get("gpu") else "the CPU encoder"


def vision_attempts(cfg: dict) -> list[dict]:
    """The encoders to start, in order: the configured one, then the config's `fallback` (setup writes the CPU
    encoder there)."""
    first = dict(cfg)
    first.pop("fallback", None)
    out = [first]
    if isinstance(cfg.get("fallback"), dict):
        out.append(dict({k: cfg[k] for k in ("mmproj", "model") if k in cfg}, **cfg["fallback"]))
    return out


def vision_log_size(log=None) -> int:
    """How long the encoder's stderr file is now (0 when there is none): a start reads only what it wrote after this."""
    try:
        name = getattr(log, "name", None)
        return os.path.getsize(name) if name else 0
    except (OSError, TypeError):
        return 0


def vision_log_tail(log=None, limit: int = 16384, since: int = 0) -> str:
    """The last `limit` bytes of the encoder's stderr file (`log` is the file object it started with; "" when there is
    none or it cannot be read), but nothing from before `since` (the file's size when this start began: a log that
    several starts share, as the server's does)."""
    try:
        name = getattr(log, "name", None)
        if name:
            with open(name, "rb") as f:
                f.seek(0, 2)
                f.seek(max(since, f.tell() - limit))
                return f.read().decode("utf-8", "replace")
    except (OSError, ValueError):
        pass
    return ""


class VisionNoRoom(RuntimeError):
    """The picture reader could not start because its card has no room for it (`room`: reader_room.NoRoom)."""

    def __init__(self, message: str, room):
        super().__init__(message)
        self.room = room


def stray_words(strays) -> str:
    """The tail of a picture reader's start error: the last lines it printed instead of an answer (a debugger's, a
    library's), which say what went wrong when the reader's own answer did not come."""
    if not strays:
        return ""
    return " (it also printed on its output: " + " | ".join(x[:120] for x in list(strays)[-3:]) + ")"


# The picture formats the server opens through Pillow (upstream #4220): JPEG 2000 and the other decoders Pillow may
# carry are never handed a client's bytes (GHSA-78g4-xqwv-q3g8 is an OpenJPEG heap overflow reachable from
# Image.open().load(); Pillow picks the decoder by the file's first bytes).
PICTURE_FORMATS = ("JPEG", "PNG", "GIF", "BMP", "WEBP", "TIFF", "AVIF")


class Vision:
    """The resident image encoder: `xestrata-vision` (the engine's vision encoder + the mmproj file, on the GPU or the
    CPU) reads `ENC <image> <out>` lines and writes each image's embeddings; results are cached by the image's hash,
    so a conversation that sends the same picture again (every turn, with most clients) encodes it once.

    Every wait on it is bounded.  An encoder that stops or stops answering is marked dead: later image requests
    fail with the reason and text requests are unaffected."""

    @staticmethod
    def work_dir() -> Path:
        """#480: the directory for the encoder's files.  The engine reads the embeddings file named in a `GENI` line
        and the encoder the output named in an `ENC <image> <out>` line, both split at spaces, so a space in the path
        (a %TEMP% under a user name with a space) broke every image.  The system temp directory is used while its path
        has no space, then the working directory, then the system drive's root; the plain temp directory is the last
        resort (the encoder's own files are then named relative to it, see `_start`)."""
        for parent in (None, Path.cwd(), Path(os.environ.get("SystemDrive", "C:") + os.sep)):
            try:
                d = Path(tempfile.mkdtemp(prefix="xestrata-vision-", dir=parent))
            except OSError:
                continue                                       # not writable, or no such drive
            if " " not in str(d):
                return d
            try:
                d.rmdir()                                      # just created, so still empty
            except OSError:
                pass
        return Path(tempfile.mkdtemp(prefix="xestrata-vision-"))

    def __init__(self, cfg: dict, log=None, env: dict | None = None, lazy: bool = False,
                 async_start: bool = False):
        args = self.reader_args(cfg)
        self.label = vision_label(cfg)
        self.gpu_label = self.label
        self.dir = self.work_dir()
        self.spawn = (args, log, env)                   # to start it again after an unload (#208)
        # the processor's reader (setup writes it as the vision section's "fallback"): a GPU reader that does not
        # start - the card full, a kernel-image error, a card another program holds - reads on the processor instead
        # of ending the launch, in every mode (resident, lazy, elastic)
        attempts = vision_attempts(cfg)
        self.configured_gpu = bool(cfg.get("gpu"))
        self.gpu_max_tokens = self.token_limit(cfg)
        self.gpu_min_tokens = self.token_floor(cfg, self.gpu_max_tokens)
        self.cpu_max_tokens = self.token_limit(attempts[1]) if len(attempts) > 1 else self.gpu_max_tokens
        self.cpu_min_tokens = (self.token_floor(attempts[1], self.cpu_max_tokens)
                               if len(attempts) > 1 else self.gpu_min_tokens)
        self.cpu_label = vision_label(attempts[1]) if len(attempts) > 1 else None
        self.cpu_spawn = (self.reader_args(attempts[1]), log, env) if len(attempts) > 1 else None
        self.gpu_spawn = self.spawn
        self.fallback = self.cpu_spawn
        self.on_cpu = False                             # the processor's reader is what runs
        self.cpu_note = None                            # why, in the person's words, when the card had no room
        self.fallback_why = None                        # why the GPU one did not start (the /health "fallback")
        self.proc: subprocess.Popen | None = None
        self.dead: str | None = None
        self.stopped = True                             # until _start: a lazy encoder starts with the model
        self.timeouts = 0
        self.restarts = 0
        self._needs_restart = False
        self._bg_ready: threading.Event | None = None
        self.lock = threading.RLock()
        self.cache_batches = 0
        self.cache: dict[str, tuple[Path, int]] = {}
        self.cache_max_bytes = int(cfg.get("cache_max_bytes") or VISION_CACHE_MAX_BYTES)
        cache_path = Path(cfg["splice_cache"]).absolute() if cfg.get("splice_cache") else self.dir / "conversation"
        if not cache_path.name:
            cache_path = self.dir / "conversation"
        self.splice = (vision_splice.SpliceStore(cache_path, self.cache_max_bytes)
                       if envvars.get("ORPHAN_IMG_SPLICE", env=env) != "0" else None)
        self.splice_scopes = {}
        if self.splice is not None:
            # Separate projector revisions, backend and reader builds. A replaced binary or model must miss.
            for kind, attempt in zip(("gpu" if self.configured_gpu else "cpu", "cpu"), attempts):
                try:
                    args = self.reader_args(attempt)
                    files = []
                    for name in ("exe", "mmproj", "model"):
                        if attempt.get(name):
                            value = str(attempt[name])
                            if name == "exe" and not os.path.dirname(value):
                                value = shutil.which(value, path=(env or os.environ).get("PATH")) or value
                            path = Path(value).resolve(strict=True)
                            st = path.stat()
                            files.append((str(path), st.st_size, st.st_mtime_ns, st.st_ctime_ns))
                    outputs = (args, files, envvars.get("VISION_CPU_I8", env=env))
                    self.splice_scopes[kind] = hashlib.sha256(repr(outputs).encode()).hexdigest()[:32]
                except OSError:
                    continue

        # the vision section's "elastic" (vision_elastic_on: by default with a GPU encoder and an elastic expert cache):
        # the encoder starts with the first picture and stops after elastic_idle_s without one (0 stops it right after
        # encoding); while it runs, the engine's expert cache keeps elastic_mib of VRAM free for it
        # (Service._vision_up / _vision_release_locked / _vision_idle_down)
        self.max_tokens = self.gpu_max_tokens
        self.min_tokens = self.gpu_min_tokens
        self.elastic = cfg.get("elastic") is True
        self.elastic_mib = int(cfg.get("elastic_mib") or vision_elastic_mib(self.gpu_max_tokens))
        self.reader_needs_mib = vision_reader_needs_mib(self.gpu_max_tokens)
        idle_s = cfg.get("elastic_idle_s")
        self.elastic_idle_s = 120.0 if (idle_s is None or idle_s in ("", "auto")) else max(0.0, float(idle_s))
        if not lazy and not self.elastic:
            if async_start:
                self._bg_ready = threading.Event()
                threading.Thread(target=self._bg_start, daemon=True, name="xestrata-vision-start").start()
            else:
                try:
                    self._start()
                except (OSError, RuntimeError):
                    shutil.rmtree(self.dir, ignore_errors=True)
                    raise

    def _bg_start(self) -> None:
        try:
            self._start()
        except (OSError, RuntimeError) as e:
            if not self.dead:
                self.dead = str(e)
            print(f"[xestrata] images are off: {self.label}: {self.dead}", flush=True)
        finally:
            if self._bg_ready is not None:
                self._bg_ready.set()

    def _wait_async_start(self) -> None:
        ev = getattr(self, "_bg_ready", None)
        if ev is not None:
            ev.wait()

    # What a picture may become when the config does not say (setup writes the same numbers, setup.VISION): an old,
    # hand-edited or migrated config without vision.max_tokens left the reader unclamped, and #3690 saw one picture
    # become 93,700 image tokens (I7).  A key that is there is the person's: 0 means no limit, as before.
    DEFAULT_MAX_TOKENS = {"gpu": 1024, "cpu": 300}
    # the fewest image tokens a picture becomes on the GPU reader: below it a small or wide picture shrank to 300 tokens
    # or so and its text was misread (a receipt of 800 x 400 at 325 tokens, by every Qwen3.x reader and by llama.cpp's
    # mtmd, which recommends 1,024 for Qwen-VL); at 1,024 it read right, in 1.5 s at most a picture on the B70 and with
    # the same VRAM (the reader's buffers are sized for its maximum).  The CPU reader keeps its 300 (9-10 s a picture
    # at 1,024 on a Ryzen 7 5700X with 8 threads, 2.4-2.7 s at 300), and a config's min_tokens sets either
    DEFAULT_MIN_TOKENS = {"gpu": 1024, "cpu": 0}

    @staticmethod
    def token_limit(cfg: dict) -> int:
        """The --max-tokens of a reader config: its max_tokens, else the default of its kind (GPU 1024, CPU 300)."""
        if cfg.get("max_tokens") is not None:
            try:
                return max(0, int(cfg["max_tokens"]))
            except (TypeError, ValueError):
                pass
        return Vision.DEFAULT_MAX_TOKENS["gpu" if cfg.get("gpu") else "cpu"]

    @staticmethod
    def reader_args(cfg: dict) -> list:
        """The picture reader's command line from its config (upstream 828a2559a's, with XeStrata's --gpu-pci)."""
        def absolute(p):                                # the encoder runs in its own dir (#480)
            return os.path.abspath(p) if os.path.dirname(str(p)) else p
        args = [absolute(cfg["exe"]), "--mmproj", absolute(cfg["mmproj"]), "--model", absolute(cfg["model"])]
        if cfg.get("gpu"):
            args.append("--gpu")
            if cfg.get("gpu_pci"):
                args += ["--gpu-pci", str(cfg["gpu_pci"])]
        if cfg.get("threads"):
            args += ["--threads", str(cfg["threads"])]
        limit = Vision.token_limit(cfg)                 # I7 (#3690): a default when the config names none
        if limit:
            args += ["--max-tokens", str(limit)]
        floor = Vision.token_floor(cfg, limit)
        if floor:
            args += ["--min-tokens", str(floor)]
        return args

    @staticmethod
    def token_floor(cfg: dict, limit) -> int:
        """The --min-tokens of a reader config (#767: mtmd's image_min_tokens): its min_tokens, else the default of its
        kind, never above the reader's own limit."""
        floor = Vision.DEFAULT_MIN_TOKENS["gpu" if cfg.get("gpu") else "cpu"]
        if cfg.get("min_tokens") is not None:
            try:
                floor = max(0, int(cfg["min_tokens"]))
            except (TypeError, ValueError):
                pass
        return min(floor, limit) if limit else floor

    def _ensure_dir(self):
        """#3370: a temp cleaner (Windows Storage Sense) removes the empty work folder while the encoder is unloaded;
        the next start then failed with WinError 267 for as long as the server lived.  Make it again; pictures cached in
        it are gone."""
        if not self.dir.is_dir():
            self.dir.mkdir(parents=True, exist_ok=True)
            self.cache.clear()

    #: a GPU reader whose start failed the GPU runtime's transient way (TRANSIENT_START_MARKS) is tried again before
    #: the CPU reader takes over: upstream a95046690's bounds (12 tries, 18 s of budget, 1 s apart).  A reader that
    #: ends for its own reason (no room, a missing file, the engine's error line) is not retried.
    START_RETRIES = 12
    START_RETRY_BUDGET_S = 18.0

    def _start(self):
        """Start the reader; a start that failed the GPU runtime's transient way is tried again (12 tries, 18 s), and a
        GPU reader that does not start gives way to the processor's (RuntimeError only when nothing starts).  The
        reason stays in `fallback_why` and, for a full card or any other cause, in `cpu_note`."""
        t0 = time.monotonic()
        failure: BaseException | None = None
        for attempt in range(self.START_RETRIES + 1):
            log = self.spawn[1] if self.spawn else None
            since = vision_log_size(log)
            try:
                self._start_reader()
                return
            except (OSError, RuntimeError) as e:
                failure = e
                if isinstance(e, OSError):                 # a reader that is not installed: a retry repeats it
                    break
                if self.fallback is None or self.spawn == self.fallback:   # the CPU reader: no GPU runtime to wait for
                    break
                spent = time.monotonic() - t0
                if attempt >= self.START_RETRIES or spent + 1.0 > self.START_RETRY_BUDGET_S:
                    break
                # upstream b90d38aa8: only the graphics runtime's own failure is worth a retry (a card that is full, a
                # missing kernel image, a reader that ends for its own reason are not); in XeStrata that is the ROCm
                # set-up's transient text the engine's own retry knows (TRANSIENT_START_MARKS)
                text = str(e) + "\n" + vision_log_tail(log, since=since)
                if not any(mark in text for mark in TRANSIENT_START_MARKS):
                    break
                print(f"[xestrata] the GPU picture reader failed the graphics runtime's way; starting it again in 1 s "
                      f"(try {attempt + 2} of {self.START_RETRIES + 1})", flush=True)
                time.sleep(1.0)
        assert failure is not None
        if self.fallback is None or self.spawn == self.fallback:
            raise failure
        why = " ".join(str(failure).split())[:240]
        # the person is told the pictures became slow, whatever the cause: the card's size or the reader's own
        # reason, in the engine's log (the reader's stderr)
        self.cpu_note = (self._no_room_note(failure.room) if isinstance(failure, VisionNoRoom) else
                         reader_room.not_started_on_processor(self._spawn_arg("--gpu-pci"),
                                                              getattr(self.spawn[1], "name", None)))
        self.fallback_why = why
        again = " until it is idle" if self.elastic else ""
        print(f"[xestrata] the GPU picture reader did not start ({why}); pictures are read on the CPU{again}",
              flush=True)
        self.spawn, self.fallback, self.on_cpu = self.fallback, None, True
        self.label = self.cpu_label
        self.max_tokens = getattr(self, "cpu_max_tokens", self.max_tokens)
        self.min_tokens = getattr(self, "cpu_min_tokens", getattr(self, "min_tokens", 0))
        self._start_reader()

    def _spawn_arg(self, name: str) -> str | None:
        """The value this start's command line gives `name` (None when it does not name it)."""
        args = [str(a) for a in self.spawn[0]]
        return args[args.index(name) + 1] if name in args[:-1] else None

    def _no_room_note(self, room) -> str:
        """The sentence for the person when the card had no room for the reader and the processor reads instead: the
        card (by the PCI address the config names), what the reader needs (what its line says, else its mmproj's size)
        and the card's free memory now that the reader is gone."""
        card = self._spawn_arg("--gpu-pci")
        need = room.need_mib or reader_room.weights_mib(self._spawn_arg("--mmproj"))
        try:
            from serve.telemetry import free_vram_mib
            free = free_vram_mib(card)
        except Exception:                               # noqa: BLE001 - a message is a convenience
            free = None
        return reader_room.on_processor(card, need, free)

    def _start_reader(self):
        """Start the encoder process and wait (bounded) for its READY; RuntimeError when it does not come."""
        args, log, env = self.spawn
        self.dead = None
        self._ensure_dir()
        since = vision_log_size(log)               # this start's own lines of a log that earlier starts wrote too
        # cwd is the encoder's directory: the ENC lines name the files relative to it (#480: no space in the line)
        try:
            # errors="replace": a byte that is not UTF-8 must not end the reader either (upstream b3c633868)
            self.proc = popen("the image encoder", args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=log or subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace",
                              bufsize=1, env=env, cwd=self.dir, close_fds=True)
        except OSError as e:
            # the reason later pictures get too (they got "the picture reader is not running"): a reader that is not
            # there (a config written for another install, a package that lost it) with its path and the cure
            self.dead = (f"the picture reader is not installed: {args[0]} is not there - run xestrata --setup to "
                         "install it again" if isinstance(e, FileNotFoundError) else
                         f"the picture reader {args[0]} could not start ({e})")
            raise RuntimeError(self.dead) from e
        self.lines: queue.Queue = queue.Queue()    # its stdout, read on a thread so that a wait can time out
        threading.Thread(target=self._read, args=(self.proc, self.lines), daemon=True).start()
        strays: list[str] = []
        try:
            line = self._await_ready(VISION_READY_S, strays)
        except KeyboardInterrupt:
            self._stop("interrupted")
            raise
        except RuntimeError as e:                  # silent for VISION_READY_S: it was ended, not left half-started
            self._stop(str(e))
            message, room = self._start_failure(str(e), strays, log, since)
            raise (VisionNoRoom(message, room) if room else RuntimeError(message)) from None
        if line is None or line == "" or not line.startswith("READY"):
            proc = self.proc
            code = proc.poll() if proc is not None else None
            if code is None and proc is not None and (line is None or line == ""):   # output ended: status follows
                try:
                    code = proc.wait(timeout=2)
                except (subprocess.TimeoutExpired, OSError):
                    code = None
            why = (f"it exited ({engine_exit_words(code)})" if engine_exit_words(code) else "it exited") \
                if line is None or line == "" else line.strip()
            self._stop(why)
            message, room = self._start_failure(why, strays, log, since)
            raise (VisionNoRoom(message, room) if room else RuntimeError(message))
        self.stopped = False

    def _start_failure(self, said_text: str, strays, log, since: int):
        """(the error of a start that did not reach READY, the card's no-room report when the reader's own lines say
        its card was full).  The lines searched are the answer it gave (or its exit), its stray lines and the lines its
        stderr file gained since this start began (the log is shared with earlier starts and with the engines)."""
        said = [said_text, *strays, *vision_log_tail(log, since=since).splitlines()]
        room = reader_room.find(said)
        if room:
            return reader_room.start_error(room, said), room
        return "the vision encoder did not start: " + said_text + stray_words(strays), None

    #: how long a reader that has already ended may still hold its output pipe open (a debugger attached to it, a
    #: child it started) before the start is judged: the pipe's end does not come, the process's end is what counts
    # (defaults, so a bare Vision built for a test without __init__ is a reader with no fallback)
    fallback: tuple | None = None
    cpu_spawn: tuple | None = None
    cpu_label: str | None = None
    on_cpu = False
    elastic = False
    cpu_note: str | None = None
    fallback_why: str | None = None

    READY_GRACE_S = 2.0
    #: lines kept from a reader's output before its answer (and written to the log): enough to see what it said
    STRAY_KEEP = 20

    def _await_ready(self, timeout: float | None, strays: list) -> str | None:
        """The reader's answer to its start: a "READY ..." or "ERR ..." line (its two answers on stdout; everything
        else it says goes to stderr), None when its output ended, or "" when its process has ended while a debugger
        or a child still holds the pipe open.  Any other line is a stray line - a debugger a crashing reader started,
        a library's banner - not an answer: it is kept in `strays` (the last STRAY_KEEP), written to the log, and the
        wait goes on, so a reader that is only printing is never killed.  The wait has ONE deadline of `timeout` s
        (None: for ever); on it the reader is killed and the read raises RuntimeError."""
        proc = self.proc
        if proc is None:
            return ""
        deadline = None if timeout is None else time.monotonic() + timeout
        ended_at = None
        said = 0
        while True:
            now = time.monotonic()
            if deadline is not None and now >= deadline:
                try:
                    proc.kill()
                except OSError:
                    pass
                raise RuntimeError(f"it said nothing for {timeout:.0f} s")
            line = self._line(max(0.01, min(0.25, deadline - now)) if deadline is not None else 0.25)
            if line is None or line.startswith(("READY", "ERR")):
                return line
            if line == "":                                   # nothing yet: has the process ended under the pipe?
                code = proc.poll() if hasattr(proc, "poll") else None
                if code is not None:
                    ended_at = now if ended_at is None else ended_at
                    if now - ended_at >= self.READY_GRACE_S:
                        return ""
                continue
            stray = line.strip()
            if stray:
                strays.append(stray[:300])
                del strays[:-self.STRAY_KEEP]
                said += 1
                if said <= self.STRAY_KEEP:
                    print(f"[xestrata] the picture reader printed on its output, not an answer: {stray[:200]}",
                          flush=True)

    def alive(self) -> bool:
        """False after `unload` (and before a lazy encoder's first start): the next request starts it again.  An
        encoder that died or stopped answering stays marked dead (images off, with the reason) instead of being
        restarted at every request."""
        ev = getattr(self, "_bg_ready", None)
        if ev is not None and not ev.is_set():
            return True
        return not self.stopped

    def unload(self):
        """Stop the encoder process (its VRAM or RAM goes back); the encoded images stay cached on disk."""
        self.close()

    def restart(self):
        """Start the encoder again after an unload; the cache of encoded images is kept.  RuntimeError when it does
        not start (it is then marked dead, so images are off until the server restarts)."""
        self._wait_async_start()
        if self.proc is not None:
            end_gpu_process(self.proc)
            self._close_stdin()
        try:
            self._start()
        finally:
            self.stopped = False

    @staticmethod
    def _read(proc, lines):
        line_process.pump_lines(proc, lines)

    def _line(self, timeout: float | None) -> str | None:
        """Its next line; "" when none came within `timeout` (None: wait for ever), None when it exited."""
        try:
            return self.lines.get(timeout=timeout)
        except queue.Empty:
            return ""

    def _stop(self, why: str) -> None:
        self.dead = why
        proc = self.proc
        try:
            if proc is not None:
                end_gpu_process(proc)
                proc.wait(timeout=10)
        except Exception:
            pass
        self._close_stdin()

    def _close_stdin(self) -> None:
        proc = self.proc
        try:                                        # a line it never read stays buffered; closing drops it here
            if proc is not None and proc.stdin is not None:
                proc.stdin.close()
        except OSError:
            pass

    @staticmethod
    def load(source: str) -> bytes:
        if source.startswith("data:"):
            try:
                return images_api.decode_inline_image(source, strict=False)
            except (IndexError, ValueError) as e:                # no comma, or not base64
                raise ValueError(f"the image's data: URL could not be read ({e})") from None
        if source.startswith(("http://", "https://")):
            return Vision.download(source)
        path = source[7:] if source.startswith("file://") else source
        # refused before anything looks at the path: file://host/share/x.png is \\host\share\x.png ("file://C:/x.png",
        # a drive, is a client's spelling of file:///C:/x.png)
        host = re.split(r"[/\\]", path, maxsplit=1)[0] if source.startswith("file://") else ""
        if network_path(path) or host and not re.fullmatch(r"[A-Za-z]:|localhost", host, re.IGNORECASE):
            raise ValueError("an image file must be on this computer: network paths (\\\\host\\share, //host/share, "
                             "file://host/...) are not read")
        if os.name == "nt" and path and image_source.windows_path_refused(path):
            raise ValueError("an image path is not allowed on Windows (reserved device name, ADS, or unsafe form)")
        if path and os.path.isfile(path):
            import stat as _stat
            try:
                st = os.stat(path)
                if not _stat.S_ISREG(st.st_mode):
                    raise ValueError(f"the image path is not a regular file: {path}")
                if st.st_size > IMAGE_URL_MAX:   # #27: not pulled into memory whole (a model file, a log)
                    raise ValueError(f"the image file is over {IMAGE_URL_MAX >> 20} MiB")
                return Path(path).read_bytes()
            except ValueError:
                raise
            except OSError as e:
                raise ValueError(f"the image could not be read from {path} ({e})") from None
        raise ValueError("an image must be a data: URL, an http(s) URL or a local file path")

    @staticmethod
    def download(url: str) -> bytes:
        """An image URL's bytes, at most IMAGE_URL_MAX of them: the whole response was read, so a huge or endless one
        filled the memory.  One that cannot be read is a ValueError (a 400 that says so), not a dropped connection.
        Vision.download_public: neither the URL nor a redirect may reach a private address (#28)."""
        return Vision._fetch(url, False)

    @staticmethod
    def download_public(url: str) -> bytes:
        """#28: a request's image URL, fetched by a running server (Service.public_urls): only from a public address,
        redirects included, so the server is no proxy into its own network (XESTRATA_IMAGE_URL_PRIVATE=1 allows it)."""
        return Vision._fetch(url, True)

    @staticmethod
    def _fetch(url: str, public: bool) -> bytes:
        too_big = f"the image URL's file is over {IMAGE_URL_MAX >> 20} MiB"
        opener = urllib.request.build_opener(_PublicRedirects) if public else urllib.request.build_opener()
        if public and (addr := private_url_host(url)) is not None:
            raise ValueError(f"the image URL points to a private address ({addr}): the server does not fetch from "
                             "its own network for a request; XESTRATA_IMAGE_URL_PRIVATE=1 allows it")
        try:
            with opener.open(urllib.request.Request(url, headers={"User-Agent": "xestrata"}), timeout=60) as r:
                size = r.headers.get("Content-Length") or ""
                if size.isdigit() and int(size) > IMAGE_URL_MAX:
                    raise ValueError(too_big)
                data = r.read(IMAGE_URL_MAX + 1)
        except (OSError, HTTPException) as e:
            raise ValueError(f"the image URL could not be read: {e}") from None
        if len(data) > IMAGE_URL_MAX:
            raise ValueError(too_big)
        return data

    @staticmethod
    def _exif_rotated(data: bytes) -> bool:
        """A JPEG whose EXIF Orientation says it is stored turned (phones do this for portrait photos): the decoder
        (stb_image) ignores the tag.  False without Pillow, or when the tag is missing, 1 or unreadable (#1229)."""
        try:
            import io
            from PIL import Image
            with Image.open(io.BytesIO(data), formats=PICTURE_FORMATS) as im:
                return im.getexif().get(0x0112, 1) not in (None, 0, 1)
        except Exception:  # noqa: BLE001 - any failure leaves the image as it was sent
            return False

    def reader_kind(self) -> str:
        """Active picture reader kind ('gpu' or 'cpu'), accounting for GPU -> CPU fallback."""
        if getattr(self, "on_cpu", False):
            return "cpu"
        if hasattr(self, "configured_gpu"):
            return "gpu" if self.configured_gpu else "cpu"
        spawn = getattr(self, "spawn", None)
        if spawn:
            return "gpu" if "--gpu" in [str(a) for a in spawn[0]] else "cpu"
        return "gpu"

    def active_max_tokens(self) -> int:
        if getattr(self, "on_cpu", False) and hasattr(self, "cpu_max_tokens"):
            return self.cpu_max_tokens
        return getattr(self, "max_tokens", 0)

    def active_min_tokens(self) -> int:
        if getattr(self, "on_cpu", False) and hasattr(self, "cpu_min_tokens"):
            return self.cpu_min_tokens
        return getattr(self, "min_tokens", 0)

    def effective_budget(self, detail: str | None = None) -> tuple[int, int]:
        """Effective (max_tokens, min_tokens) for a picture on the active reader (downward-only from startup budget)."""
        start_max = self.active_max_tokens()
        start_min = self.active_min_tokens()
        if not detail or detail not in VISION_DETAIL_TIERS:
            return start_max, start_min
        tier_max, tier_min = VISION_DETAIL_TIERS[detail][self.reader_kind()]
        eff_max = min(tier_max, start_max) if start_max > 0 else tier_max
        eff_min = min(tier_min, start_min, eff_max) if eff_max > 0 else min(tier_min, start_min)
        return eff_max, eff_min

    @staticmethod
    def _cache_key(data: bytes, eff_max: int, eff_min: int, kind: str) -> tuple[str, str]:
        """-> (cache dict key, filename stem whose first 16 hex chars stay the normalized image's SHA-256 prefix)."""
        h = hashlib.sha256(data).hexdigest()[:32]
        return f"{h}:{eff_max}:{eff_min}:{kind}", f"{h}-{eff_max}-{eff_min}-{kind}"

    def _splice_hit(self, key: str, stem: str, kind: str) -> bool:
        if key in self.cache:
            return True
        splice = getattr(self, "splice", None)
        scope = getattr(self, "splice_scopes", {}).get(kind)
        if splice is None or scope is None:
            return False
        path = self.dir / f"{stem}.sve"
        n = splice.restore(scope, stem, path)
        if not n:
            return False
        self.cache[key] = (path, n)
        return True

    def remember_splices(self, encoded) -> list[str]:
        keys = []
        with self.lock:
            for path, n in encoded:
                scope = self.splice_scopes.get(path.stem.rsplit("-", 1)[-1])
                if scope is not None and self.splice is not None:
                    self.splice.remember(scope, path, n)
                    keys.append(hashlib.sha256((scope + path.stem).encode()).hexdigest()[:16])
                else:
                    keys.append(path.stem[:16])
        return keys

    def _evict_cache(self, held: set[str] | None = None) -> None:
        """Evict oldest cached .sve files (skipping `held`) until count <= 64 and total bytes <= cache_max_bytes."""
        max_bytes = getattr(self, "cache_max_bytes", VISION_CACHE_MAX_BYTES)
        held_paths = held or set()
        sizes: dict[str, int] = {}
        total = 0
        for k, (p, _) in self.cache.items():
            try:
                sz = p.stat().st_size
            except OSError:
                sz = 0
            sizes[k] = sz
            total += sz
        for old in list(self.cache):
            if len(self.cache) <= 64 and total <= max_bytes:
                break
            if str(self.cache[old][0]) in held_paths:
                continue
            p, _ = self.cache.pop(old)
            total -= sizes.get(old, 0)
            p.unlink(missing_ok=True)

    @contextlib.contextmanager
    def batch(self):
        """Hold the cache against eviction across one request's encode_all()."""
        with self.lock:
            self.cache_batches += 1
        try:
            yield
        finally:
            with self.lock:
                self.cache_batches = max(0, self.cache_batches - 1)
                if not self.cache_batches:
                    self._evict_cache()

    @staticmethod
    def normalize(data: bytes, keep_alpha: bool = False, force: bool = False) -> bytes:
        """The formats xestrata-vision's decoder (stb_image) reads pass through; anything else is converted to PNG (JPEG
        XL by libjxl's djxl, the rest by Pillow).
        A JPEG with an EXIF Orientation other than 1 is turned upright first (needs Pillow).  `keep_alpha` (an image
        edit's reference: the image model reads the alpha): a transparent image stays RGBA, else it goes on white."""
        if images_api.is_jxl(data):                       # JPEG XL (this server's jxl output sent back): djxl's PNG
            data = images_api.decode_jxl(data)
        jpeg = data[:3] == b"\xff\xd8\xff"
        if not force and ((jpeg and not Vision._exif_rotated(data)) or data[:8] == b"\x89PNG\r\n\x1a\n"
                          or data[:2] == b"BM" or data[:6] in (b"GIF87a", b"GIF89a")):
            return data
        try:
            import io
            from PIL import Image
        except ImportError:
            raise ValueError("this image format needs Pillow (python -m pip install pillow); JPEG, PNG, BMP and "
                             "GIF work without it") from None
        try:
            im = Image.open(io.BytesIO(data), formats=PICTURE_FORMATS)
            im.load()
            from PIL import ImageOps
            im = ImageOps.exif_transpose(im)             # the camera's orientation tag, applied (#1229)
        except Exception as e:
            raise ValueError(f"the image could not be read ({e})") from None
        if keep_alpha and (im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info):
            im = im.convert("RGBA")
        elif im.mode in ("RGBA", "LA", "P") and "transparency" in im.info or im.mode in ("RGBA", "LA"):
            im = im.convert("RGBA")
            bg = Image.new("RGB", im.size, (255, 255, 255))   # transparent areas become white, not black
            bg.paste(im, mask=im.split()[-1])
            im = bg
        elif im.mode != "RGB":
            im = im.convert("RGB")
        out = io.BytesIO()
        im.save(out, format="PNG")
        return out.getvalue()

    def encode_all(self, sources: list, cancel=None, *, details: list | None = None,
                   max_new_tokens: int | None = None) -> list[tuple[Path, int]]:
        """encode() for every image of one request: the files of this request's earlier images are never evicted to
        make room for a later one (#1072: with more than 64 unique images the first was deleted before the request
        had read it).  `cancel` (#1999): a request whose client left does not encode its next pictures.
        `max_new_tokens`: cap on newly encoded image tokens in this request (cached images are excluded; checked
        incrementally, rolling back keys added by this rejected request on overflow)."""
        if max_new_tokens is None and (details is None or all(d is None for d in details)):
            out: list[tuple[Path, int]] = []
            for src in sources:
                if cancel is not None and cancel.is_set():
                    raise ClientGone()
                out.append(self.encode(src, keep=[p for p, _ in out]))
            return out
        det_list = details if details is not None else [None] * len(sources)
        out = []
        added_keys: list[str] = []
        new_tokens = 0
        try:
            for src, det in zip(sources, det_list):
                if cancel is not None and cancel.is_set():
                    raise ClientGone()
                data = self.normalize(src if isinstance(src, bytes) else self.load(src))
                eff_max, eff_min = self.effective_budget(det)
                kind = self.reader_kind()
                key, stem = self._cache_key(data, eff_max, eff_min, kind)
                with self.lock:
                    self._ensure_dir()
                    was_cached = self._splice_hit(key, stem, kind)
                path, n = self._encode_normalized(data, keep=[p for p, _ in out], detail=det)
                if not was_cached:
                    added_keys.append(key)
                    new_tokens += n
                    if max_new_tokens is not None and new_tokens > max_new_tokens:
                        raise ImageTokenLimitError(
                            f"too many new image tokens in one request ({new_tokens} > {max_new_tokens}); "
                            "send fewer images or pages at once, or use a lower image detail setting")
                out.append((path, n))
        except ImageTokenLimitError:
            with self.lock:
                for k in added_keys:
                    entry = self.cache.pop(k, None)
                    if entry is not None:
                        entry[0].unlink(missing_ok=True)
            raise
        return out

    def use_cpu(self) -> bool:
        """The next start is the CPU reader's (the card has no room for the GPU one): False when there is no CPU reader.
        Upstream 9f0794e99's use_cpu."""
        if self.fallback is None:
            return False
        self.spawn, self.fallback, self.on_cpu = self.fallback, None, True
        cpu_label = getattr(self, "cpu_label", None)
        if isinstance(cpu_label, str):
            self.label = cpu_label
        if hasattr(self, "cpu_max_tokens"):
            self.max_tokens = self.cpu_max_tokens
        if hasattr(self, "cpu_min_tokens"):
            self.min_tokens = self.cpu_min_tokens
        return True

    def all_cached(self, sources: list, details: list | None = None) -> bool:
        """Every picture of `sources` was encoded already (a conversation sends its pictures with each turn): no reader
        has to start for them.  Upstream 9f0794e99.  False on any error (encode() then says what is wrong)."""
        try:
            det_list = details if details is not None else [None] * len(sources)
            kind = self.reader_kind()
            with self.lock:
                self._ensure_dir()
                for src, det in zip(sources, det_list):
                    data = self.normalize(src if isinstance(src, bytes) else self.load(src))
                    eff_max, eff_min = self.effective_budget(det)
                    key, stem = self._cache_key(data, eff_max, eff_min, kind)
                    if not self._splice_hit(key, stem, kind):
                        return False
                return True
        except (ValueError, OSError):
            return False

    def encode(self, source: str | bytes, keep=(), detail: str | None = None) -> tuple[Path, int]:
        """-> (embeddings file, number of image tokens).  `source`: what load() reads, or the image's bytes.
        `keep`: files the caller still needs (never evicted by this call)."""
        data = self.normalize(source if isinstance(source, bytes) else self.load(source))
        return self._encode_normalized(data, keep=keep, detail=detail)

    def _encode_normalized(self, data: bytes, keep=(), detail: str | None = None) -> tuple[Path, int]:
        self._wait_async_start()
        eff_max, eff_min = self.effective_budget(detail)
        kind = self.reader_kind()
        key, stem = self._cache_key(data, eff_max, eff_min, kind)
        with self.lock:
            self._ensure_dir()
            if self._splice_hit(key, stem, kind):
                self.cache[key] = self.cache.pop(key)                  # most recently used last
                return self.cache[key]
            if getattr(self, "_needs_restart", False) and getattr(self, "spawn", None) is not None:
                self._needs_restart = False
                try:
                    self._start()
                    self.restarts = getattr(self, "restarts", 0) + 1
                except (OSError, RuntimeError) as e:
                    if not self.dead:
                        self.dead = f"vision restart failed: {e}"
                    raise ValueError("images are unavailable: " + self.dead) from None
            if self.dead:
                raise ValueError("images are unavailable: " + self.dead)
            if self.proc is None or self.proc.stdin is None:   # an elastic encoder not started yet, or one unloaded
                raise ValueError("the picture reader is not running")
            img, out = self.dir / f"{stem}.img", self.dir / f"{stem}.sve"
            try:
                img.write_bytes(data)
            except OSError:                         # a file error of the server's (a full disk): no half-written file
                with contextlib.suppress(OSError):  # left; the request's handler answers it (a 500)
                    img.unlink(missing_ok=True)
                raise
            start_max, start_min = self.active_max_tokens(), self.active_min_tokens()
            use_encb = eff_max > 0 and (eff_max, eff_min) != (start_max, start_min)
            cmd = (f"ENCB {eff_max} {eff_min} {img.name} {out.name}\n" if use_encb
                   else f"ENC {img.name} {out.name}\n")
            try:
                if self.proc is None or self.proc.stdin is None:
                    raise OSError("the vision encoder is not running")
                self.proc.stdin.write(cmd)          # relative to the encoder's cwd (#480)
                self.proc.stdin.flush()
                line = self._line(VISION_ENCODE_S)
                if line is not None and line.strip().startswith("ERR cannot read the image"):
                    converted = self.normalize(data, force=True)
                    if converted != data:
                        img.write_bytes(converted)
                        self.proc.stdin.write(cmd)
                        self.proc.stdin.flush()
                        line = self._line(VISION_ENCODE_S)
            except OSError:                         # its stdin is closed: it exited
                line = None
            finally:                                # #352: also when the encoder's pipe is gone
                img.unlink(missing_ok=True)
            if line is None or line == "":
                timed_out = line == ""
                if timed_out:
                    self.timeouts = getattr(self, "timeouts", 0) + 1
                    with contextlib.suppress(OSError):
                        out.unlink(missing_ok=True)
                self._stop("the vision encoder stopped" if line is None else
                           "the vision encoder did not answer within %d s" % (VISION_ENCODE_S or 0))
                if timed_out and getattr(self, "spawn", None) is not None:
                    self._needs_restart = True
                raise ValueError(f"the image could not be read: {self.dead}")
            line = line.strip()
            if not line.startswith("OK"):
                if use_encb and line.startswith("ERR expected: ENC"):
                    raise ValueError("the picture reader is too old to change image detail per request "
                                     "(ENCB is not supported); update or rebuild xestrata-vision")
                raise ValueError("the image could not be read: " + (line[4:] if line.startswith("ERR") else line))
            self.cache[key] = (out, int(line.split()[1]))
            self.warn_if_over_limit(self.cache[key][1], limit=eff_max)
            if not getattr(self, "cache_batches", 0):
                self._evict_cache({str(p) for p in keep} | {str(out)})
            return self.cache[key]

    def warn_if_over_limit(self, tokens: int, limit: int | None = None) -> None:
        """I7: one picture that became more than 4 times the limit is logged with the numbers, so the next report has
        them (the reader's own stderr has the warm-up line).  A reader built before the limit was enforced inside it
        (xestrata-vision refuses these now) still lets them by."""
        cap = self.active_max_tokens() if limit is None else limit
        if cap and tokens > 4 * cap:
            print(f"[xestrata] images: one picture became {tokens} image tokens, more than 4 times the limit of "
                  f"{cap} (vision.max_tokens); the picture reader is not applying its limit. Update the engine, and "
                  "send the line 'xestrata-vision: warmed up at N image tokens' from the reader's log with the report",
                  flush=True)

    def _end(self):
        proc = self.proc
        line_process.shutdown(proc, 10, 10)
        self._close_stdin()
        stdout = getattr(proc, "stdout", None)
        if stdout is not None:
            with contextlib.suppress(OSError):
                stdout.close()

    def close(self):
        self._wait_async_start()
        if self.proc is not None:
            self._end()
        self.stopped = True
        if self.elastic and self.on_cpu:                # the next start tries the card again
            self.spawn, self.fallback, self.on_cpu = self.gpu_spawn, self.cpu_spawn, False
            self.label = self.gpu_label
            if hasattr(self, "gpu_max_tokens"):
                self.max_tokens = self.gpu_max_tokens
            if hasattr(self, "gpu_min_tokens"):
                self.min_tokens = self.gpu_min_tokens
            self.cpu_note = None

    def shutdown(self):
        """#914: close() for good: the server ends, so the encoder's directory (the pictures, their embeddings and the
        requests' combined files) goes with it.  unload() keeps it for the restart."""
        self.close()
        shutil.rmtree(self.dir, ignore_errors=True)


class Translation:
    """The translation model's engine (serve/translate.py's MODELS; the config's "translate" section): the text
    engine's program on the model's GGUF (`xestrata-engine --serve`, the same StrataEngine), started with the first
    translation and stopped after idle_s without one.  One translation at a time, on a lock of its own: the text
    model's engine and its FIFO are not touched.  Its card (translation_env): "auto", the image jobs' (where the
    config has images) or else the text model's; "same", the text model's; "cpu"; or a GPU's PCI address, separate
    from the text model's where no text engine takes it, and the text model's helper card handed over (HELPER off,
    the borrowers counted with the image jobs') while the engine runs there.  On a GPU the engine puts the blocks the
    free VRAM does not hold on the CPU.

    The GPU's VRAM is shared with the image engine through the GPU's ledger (serve/vram_ledger.py, the image jobs'
    GPU key): the engine starts with at most the ledger's room (--vram-free-mib; its blocks past it on the CPU) and
    its weights are entered for it.  An engine started with blocks on the CPU for want of room is started again, all
    on the GPU, before a translation that finds the room back (an image job ended): the move between requests, not
    within one (2026-11-09, the user's choice).  When an image job holds the room and says when it ends (its ledger
    entry's `until`), a translation waits for it where that ends sooner than translating with the blocks on the CPU
    would (wait_or_split)."""

    # Before the speeds are measured, a translation waits for an image job ending within this many seconds, else
    # makes do with the room left
    WAIT_UNMEASURED_S = 10.0

    def __init__(self, cfg: dict, exe: str, log_path: str | None, env: dict | None, svc=None, helper_card: str = ""):
        model = translate_mod.model_for(cfg.get("model"))
        if model is None:
            raise ValueError(f"translate.model: {cfg.get('model')!r} is not a translation model "
                             f"({', '.join(translate_mod.MODELS)})")
        self.model = model
        self.path = str(cfg.get("path") or "")
        if not os.path.isfile(self.path):
            raise ValueError(f"translate.path: {self.path!r} is not a file")
        self.exe = str(cfg.get("exe") or exe)
        self.gpu = str(cfg.get("gpu") or "auto")
        self.max_context = int(cfg.get("max_context") or 8192)
        self.idle_s = float(cfg.get("idle_s") or 600)
        self.threads = int(cfg.get("threads") or 0)
        self.log_path, self.env = log_path, env
        self.svc, self.helper_card = svc, helper_card
        self.helper_lock = threading.Lock()              # the helper's borrowers, where no image models count them
        self.helper_jobs = 0
        self.borrowed = False
        self.lock = threading.Lock()                     # one translation at a time
        self.engine: StrataEngine | None = None
        self.tok = None
        self.eos: set = set()
        self.last_used = 0.0
        self.error: str | None = None                    # the last start's failure (status)
        self.ledger: vram_ledger.Ledger | None = None
        self.entry: str | None = None                    # the engine's ledger entry
        self.entry_mib = 0
        self.partial = False                             # started with blocks on the CPU for want of room
        self.rates: dict = {"whole": None, "part": None}   # tokens a second (read and written), measured
        idle_watch.watch.add(min(30.0, max(1.0, self.idle_s / 4)), self._idle_stop, repeat=True)

    def args(self) -> list:
        # no conversation cache: a translation is one request, never continued (the engine sized 8 GiB of RAM for it)
        args = ["--native", self.path, "--max-context", str(self.max_context), "--conversation-cache-mib", "0"]
        if self.gpu == "cpu":
            args += ["--device", "cpu"]
        if self.threads > 0:
            args += ["--cpu-threads", str(self.threads)]
        return args

    def status(self) -> dict:
        return {"model": self.model.id, "loaded": self.engine is not None and self.engine.alive(),
                "gpu": self.gpu, "partial": self.partial, "error": self.error}

    def choices(self) -> dict:
        """The Translate panel's choices with the current state (status()): the models whose GGUF is beside this
        one (setup downloads them into one folder, TRANSLATE_DIR), and the machine's GPUs (the device tool's
        unfiltered list, as the image jobs' auto_cards reads it)."""
        from serve import gpu_select
        folder = Path(self.path).parent
        models = [{"id": m.id, "name": m.name, "present": os.path.isfile(folder / m.file)}
                  for m in translate_mod.MODELS.values()]
        gpus, seen = [], set()
        for row in gpu_select.selectors(self.exe, self._env()):
            pci = str(row.get("pci") or "").lower()
            if pci in seen or pci in ("", "?") or row.get("backend") not in gpu_select.BACKENDS:
                continue
            seen.add(pci)
            gpus.append({"pci": pci, "name": str(row.get("name") or pci)})
        return {**self.status(), "models": models, "gpus": gpus}

    def switch(self, model: translate_mod.TranslationModel, path: str, gpu: str, env: dict, helper_card: str) -> None:
        """The model and the place replaced between requests: the lock waits for a translation running now to end,
        then the engine is stopped (its ledger entry and the helper card given back) and the next translation starts
        the new model on the new place.  Nothing starts here; the caller writes the config back first."""
        with self.lock:
            self._stop()
            self.model, self.path, self.gpu = model, path, gpu
            self.env, self.helper_card = env, helper_card
            self.tok, self.eos = None, set()
            self.ledger, self.error = None, None
            self.rates = {"whole": None, "part": None}
            self.last_used = 0.0

    def need_mib(self) -> int:
        """The VRAM the whole model takes on a GPU: its weights, a reserve for its K/V, buffers and the runtime."""
        return self.model.file_mib + 1024

    def _room_back(self) -> bool:
        """Whether an engine started short of room would now have the room for the whole model."""
        if not self.partial or self.ledger is None:
            return False
        room = self.ledger.room(None)
        return room is None or room + self.entry_mib >= self.need_mib()

    def _stop(self) -> None:
        """The engine ended and its ledger entry given back (the caller holds the lock)."""
        if self.ledger is not None and self.entry is not None:
            self.ledger.releasing(self.entry)
        if self.engine is not None:
            with contextlib.suppress(EngineStuck):
                self.engine.close()
        self.engine = None
        if self.ledger is not None and self.entry is not None:
            self.ledger.remove(self.entry)
        self.entry, self.entry_mib, self.partial = None, 0, False
        if self.borrowed:
            self.borrowed = False
            images_api.helper_return_later(self.svc, self._helper_holder(), self._say)

    def _env(self) -> dict:
        return dict(self.env or os.environ)

    def _ledger(self) -> vram_ledger.Ledger:
        env = self._env()
        pci = envvars.get("GPU_PCI", env=env)
        total = None
        # Without a PCI address, a runtime selector may make its first GPU differ from telemetry's first GPU.
        selectors = ("CUDA_VISIBLE_DEVICES", "ONEAPI_DEVICE_SELECTOR", "HIP_VISIBLE_DEVICES", "ZE_AFFINITY_MASK")
        if pci or not any(env.get(name) for name in selectors):
            try:
                from serve.telemetry import total_vram_mib
                total = total_vram_mib(pci)
            except (OSError, ValueError):
                pass
        limit = envvars.get("VRAM_LIMIT_MIB", env=env)
        if total is not None and limit:
            try:
                limit_mib = int(limit)
                if limit_mib > 0:
                    total = min(total, limit_mib)
            except ValueError:
                pass
        return vram_ledger.Ledger(images_api.gpu_key(env), total_mib=total or 0)

    def _say(self, words: str) -> None:
        print(f"[xestrata] translation: {words}", flush=True)

    def _helper_holder(self):
        images = getattr(self.svc, "images", None)
        return images if images is not None else self

    def _tokenizer(self):
        if self.tok is None:
            from strata_plamo import PlamoTokenizer
            self.tok = PlamoTokenizer.from_gguf(self.path)
            self.eos = stop_token_ids(self.tok)
        return self.tok

    def wait_or_split(self, tokens: int, cancel: threading.Event) -> None:
        """Before a start short of room (the caller holds the lock): where image jobs hold the room and say when they
        end, wait for them if that and translating `tokens` (read and written) on the GPU end sooner than translating
        them with the blocks on the CPU now, at the speeds measured (before they are, a wait of WAIT_UNMEASURED_S at
        most).  An image engine idle on the card, kept warm after its job, is asked to let go of its VRAM."""
        if self.gpu == "cpu" or (self.engine is not None and self.engine.alive() and not self.partial):
            return
        led = self._ledger()
        need = self.need_mib()
        room = led.room(None)
        own = self.entry_mib if self.engine is not None and self.engine.alive() else 0
        if room is None or room + own >= need:
            return
        now = time.time()
        ends = [float(e["until"]) for e in led.entries() if e.get("purpose") == "image" and e.get("until")]
        imgs = self._images()
        if ends:
            wait = max(0.0, max(ends) - now)
            whole, part = self.rates["whole"], self.rates["part"]
            if whole and part:
                go = wait + tokens / whole < tokens / part
            else:
                go = wait <= self.WAIT_UNMEASURED_S
            if not go:
                return
            print(f"[xestrata] translation: waiting {wait:.0f} s for an image job to give the GPU's room back",
                  flush=True)
            deadline = time.monotonic() + wait + 30.0
            while time.monotonic() < deadline and not cancel.is_set():
                r = led.room(None)
                if r is None or r + own >= need:
                    return
                if imgs is not None and not imgs.busy():
                    break
                time.sleep(0.5)
        # an image engine idle on the card, kept warm after its job, holds the room: it lets go of it
        if imgs is not None and not imgs.busy() and not cancel.is_set():
            try:
                imgs.make_room(cancel)
            except images_api.ImageJobFailed:
                pass

    def _images(self):
        """The server's image models when their engines run on this engine's card, else None."""
        imgs = getattr(self.svc, "images", None) if self.svc is not None else None
        if not isinstance(imgs, images_api.ImageModels):
            return None
        same = images_api.gpu_key(imgs.default.engine.env) == images_api.gpu_key(self._env())
        return imgs if same else None

    def _start(self) -> None:
        """The tokenizer and the engine (the caller holds the lock); RuntimeError with the reason when it fails."""
        self._tokenizer()
        if self.engine is not None and self.engine.alive():
            if not self._room_back():
                return
            print("[xestrata] translation: the GPU has room for the whole model again, starting it there", flush=True)
            self._stop()
        elif self.engine is not None:
            self._stop()                                 # it ended: its entry goes
        env = self._env()
        args = self.args()
        need, cap = self.need_mib(), None
        if self.helper_card and self.svc is not None:   # the text model's helper card: closed while the engine runs
            self.borrowed = images_api.helper_borrow(self.svc, self.helper_card, self._helper_holder(), self._say,
                                                     card_env=env)
        if self.gpu != "cpu":
            self.ledger = self._ledger()
            cap = self.ledger.room(None)
            if cap is not None:
                args += ["--vram-free-mib", str(cap)]
            self.entry_mib = need if cap is None else min(need, cap)
            self.entry = self.ledger.reserve(self.entry_mib, "translation", None)
            self.partial = cap is not None and cap < need
        print(f"[xestrata] translation: starting {self.model.name} ({self.gpu}"
              + (f", {cap} MiB of VRAM for it" if cap is not None else "") + ") ...", flush=True)
        try:
            self.engine = StrataEngine(self.exe, args, log=self.log_path, env=env)
        except (OSError, RuntimeError, EngineDied) as e:
            self.engine = None
            self._stop()
            self.error = str(e)
            raise RuntimeError(f"the translation model did not start: {e}") from None
        if self.ledger is not None and self.entry is not None and self.engine.proc is not None:
            self.ledger.allocated(self.entry, pid=self.engine.proc.pid)
        self.engine.eos_ids = self.eos
        self.error = None

    def _idle_stop(self) -> None:
        if self.engine is None or time.time() - self.last_used < self.idle_s:
            return
        if self.lock.acquire(blocking=False):
            try:
                if self.engine is not None and time.time() - self.last_used >= self.idle_s:
                    print("[xestrata] translation: the model is idle, stopping it", flush=True)
                    self._stop()
            finally:
                self.lock.release()

    def close(self) -> None:
        """End the translation engine on server shutdown, waiting briefly for any in-flight translation."""
        if self.lock.acquire(timeout=5.0):
            try:
                self._stop()
            finally:
                self.lock.release()
        else:
            eng = self.engine
            if eng is not None:
                with contextlib.suppress(EngineStuck):
                    eng.close()

    def complete(self, prompts: list) -> list:
        """Translate for the APIs that return the text alone: a cut-off translation is an error, not an answer.
        With no caller's max_tokens the budget is what the context leaves, which can be shorter than the text; the
        APIs here have no finish_reason to tell the client, so refuse instead of returning half a translation.
        ValueError, answered 413/400 by the DeepL/LibreTranslate routes and by the translation tool."""
        got = self.translate(prompts)
        for r in got:
            if r["finish_reason"] == "length":
                raise ValueError(f"the text is {r['prompt_tokens']} tokens; the translation model's context leaves "
                                 f"no room for the whole translation; send a shorter text")
        return [r["text"] for r in got]

    def translate(self, prompts: list, sampling: dict | None = None, max_tokens: int | None = None,
                  cancel: threading.Event | None = None, on_text=None) -> list:
        """Each of `prompts` (PFML3 texts, the model's own) translated, in order: {"text", "prompt_tokens",
        "completion_tokens", "finish_reason" (stop or length)}.  on_text(i, delta): each prompt's text as it comes (a
        stream).  RuntimeError when the model cannot start, EngineDied when it ends meanwhile, ValueError for a text
        past the context."""
        cancel = cancel or threading.Event()
        out: list = []
        with self.lock:
            tok = self._tokenizer()
            all_ids = [tok.encode(p, parse_special=True) for p in prompts]
            self.wait_or_split(2 * sum(len(x) for x in all_ids), cancel)
            self._start()
            assert self.engine is not None and self.tok is not None
            t0, done_tokens = time.monotonic(), 0
            for i, ids in enumerate(all_ids):
                room = self.max_context - CTX_SLACK - len(ids)
                if room < 1:
                    raise ValueError(f"the text is {len(ids)} tokens, more than the translation model's context "
                                     f"({self.max_context})")
                want = min(int(max_tokens if max_tokens else 2 * len(ids) + 64), room)
                toks: list = []
                shown = ""
                finish = "length"
                for t in self.engine.generate(ids, want, sampling or {}, cancel):
                    if t is None:
                        continue
                    if t in self.eos:
                        finish = "stop"
                        break
                    toks.append(t)
                    if on_text is not None:
                        text = self.tok.decode(toks, errors="ignore")
                        if len(text) > len(shown):
                            on_text(i, text[len(shown):])
                            shown = text
                if finish == "length" and len(toks) < want:
                    finish = "stop"                      # the engine ended at its own end-of-text
                out.append({"text": self.tok.decode(toks), "prompt_tokens": len(ids), "completion_tokens": len(toks),
                            "finish_reason": finish})
                done_tokens += len(ids) + len(toks)
                self.last_used = time.time()
            took = time.monotonic() - t0
            if took > 0.05 and done_tokens:
                kind = "part" if self.partial else "whole"
                was = self.rates[kind]
                self.rates[kind] = done_tokens / took if was is None else (was + done_tokens / took) / 2
        return out


def gpu_list(cfg: dict) -> list[int]:
    """The config's "gpu": one card (2), or several for a layer split ([0, 2] or "0,2"), numbered as nvidia-smi
    numbers them; [] when it names none."""
    g = cfg.get("gpu")
    if g is None or g == "":
        return []
    items = g if isinstance(g, (list, tuple)) else str(g).split(",")
    return [int(str(x).strip()) for x in items if str(x).strip() != ""]


def effort_end_args(cfg: dict, exe: str, tok) -> list[str] | None:
    """#458 (opt-in): the engine arguments for "effort_position": "end" - the id of "system" as --tail-role-token, so
    the engine checkpoints in front of the trailing effort turn - or None when the config leaves it at the top (the
    default) or the engine is too old for it (said once; the prompt stays the default one).  ValueError for a value
    other than "start" / "end"."""
    pos = cfg.get("effort_position", "start")
    if pos not in ("start", "end"):
        raise ValueError(f'"effort_position" must be "start" (the default) or "end", not {pos!r}')
    if pos == "start":
        return None
    try:
        with open(exe, "rb") as f:
            known = b"--tail-role-token" in f.read()
    except OSError:
        known = False
    if ernie5_5_kind.is_ernie5_5(cfg):
        return None
    if inkling_kind.is_inkling(cfg):
        role = tok.encode(inkling_dialect.TAIL_ROLE_TEXT, parse_special=True)
        if not known or len(role) != 1:
            print("[xestrata] effort_position \"end\" for Inkling-2-Mini needs an engine that keeps a checkpoint "
                  "in front of the trailing level turn (--tail-role-token); this engine has none, so the thinking "
                  "level stays at the top of the prompt", flush=True)
            return None
        print("[xestrata] effort_position end: the thinking level of a request that is not the default goes right "
              "before the answer, so changing it keeps the cached conversation (the level then blends with the "
              "default one: it is not the same answer as at the top)", flush=True)
        return ["--tail-role-token", str(role[0])]
    role = tok.encode("system", parse_special=True)
    if not known or len(role) != 1:
        print("[xestrata] effort_position \"end\" needs an engine that knows --tail-role-token (build it again): the "
              "reasoning effort stays at the top of the prompt", flush=True)
        return None
    print("[xestrata] effort_position end: a request's non-default reasoning effort goes right before the answer, so "
          "changing it keeps the cached conversation", flush=True)
    return ["--tail-role-token", str(role[0])]


def engine_silence_s(cfg: dict) -> float:
    """#481: the config's "engine_silence_s" - seconds an engine may print nothing during a request before the server
    ends it (default ENGINE_SILENCE_S; 0 = wait forever).  ValueError for anything but a number >= 0."""
    v = cfg.get("engine_silence_s")
    if v is None:
        return ENGINE_SILENCE_S
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0:
        raise ValueError(f'"engine_silence_s" must be a number of seconds >= 0 (0 = no limit), not {v!r}')
    return float(v)


def layer_split_value(cfg: dict) -> str:
    """upstream #644: the config's "layer_split" as the engine's --layer-split value: "auto" (the default), or the
    FIRST LAYER of each later GPU's share - one rising number per GPU after the first, e.g. "24,36,42" for 4 GPUs
    (layers 0-23 on the first card, 24-35, 36-41, 42 to the end) - as a string or a JSON list ([24, 36, 42]).
    ValueError with the format and an example for anything else, such as per-card layer counts ("24,16,12,12").
    The GPUs: "gpu", or the first card and the Xe engine's later ones ("split_pci")."""
    v = cfg.get("layer_split")
    if v is None or (isinstance(v, str) and v.strip().lower() in ("", "auto")):
        return "auto"
    n = len(gpu_list(cfg))
    if n <= 1:
        n = 1 + len(cfg.get("split_pci") or [])
    items = v if isinstance(v, (list, tuple)) else str(v).split(",") if isinstance(v, (str, int)) else None
    vals: list[int] = []
    for x in items or []:
        try:
            if isinstance(x, bool) or isinstance(x, float):
                raise ValueError
            vals.append(int(str(x).strip()))
        except ValueError:
            vals = []
            break
    want = max(n - 1, 1)
    example = ",".join(str(round(48 * (i + 1) / (want + 1))) for i in range(want))
    hint = (f'"layer_split" is the first layer of each later GPU, one rising number per GPU after the first '
            f'({want} for {n} GPUs), not a count of layers per card - e.g. "{example}" '
            f'(or [{example.replace(",", ", ")}]) for an even share of 48 layers, or "auto" (the default) to place '
            'them by each card\'s free VRAM')
    if not vals:
        raise ValueError(f"{hint}; got {v!r}")
    if n > 1 and len(vals) != n - 1:
        raise ValueError(f"{hint}; got {len(vals)} number(s) ({v!r}) for {n} GPUs")
    if vals[0] < 2 or any(b <= a for a, b in zip(vals, vals[1:])):
        raise ValueError(f"{hint}; got {v!r}, which does not rise from 2 or more")
    return ",".join(str(x) for x in vals)


def vram_elastic_on(cfg: dict) -> bool:
    """#533: the expert cache in segments it gives back and maps again (--vram-elastic): the config's "vram_elastic",
    else on when something borrows the VRAM between requests - image generation, or a GPU vision encoder.  The engine
    keeps one allocation where it cannot (a runtime without virtual memory, a layer split, the resident low-RAM
    mode)."""
    v = cfg.get("vram_elastic")
    if isinstance(v, bool):
        return v
    vision = cfg.get("vision")
    return isinstance(cfg.get("images"), dict) or (isinstance(vision, dict) and vision.get("gpu") is True)


def vision_elastic_on(cfg: dict) -> bool:
    """Upstream ca41a6b9: a GPU vision encoder started with the first picture (and stopped when none came for a while)
    instead of with the model - the section's "elastic", else on with a GPU encoder and an elastic expert cache."""
    vision = cfg.get("vision")
    if not isinstance(vision, dict):
        return False
    v = vision.get("elastic")
    return v if isinstance(v, bool) else vision.get("gpu") is True and vram_elastic_on(cfg)


def _strip_vram_free_mib(args: list[str]) -> list[str]:
    """Drop --vram-free-mib <N> saved by an older setup run so the engine measures free VRAM fresh at every start."""
    out: list[str] = []
    i = 0
    while i < len(args):
        if args[i] == "--vram-free-mib":
            i += 2
            continue
        if args[i].startswith("--vram-free-mib="):
            i += 1
            continue
        out.append(args[i])
        i += 1
    return out


def engine_args(cfg: dict) -> list[str]:
    """The engine's arguments: the config's, and with several GPUs the layer split across them ("layer_split" in the
    config: "auto" by default, or the first layer of each later GPU's share, e.g. "18" or "16,32"; see
    layer_split_value)."""
    if ernie5_5_kind.is_ernie5_5(cfg):                 # ERNIE 5.5 Flash Preview's engine takes its own options
        return _strip_vram_free_mib(ernie5_5_kind.engine_args(cfg))
    if inkling_kind.is_inkling(cfg):                  # Inkling-2-Mini's engine takes its own options
        return _strip_vram_free_mib(inkling_kind.engine_args(cfg))
    args = _strip_vram_free_mib(list(cfg["args"]))
    # #1322: a config with a "vision" section but without --vision in its args (written by an older setup run, or edited
    # by hand) advertised images and then refused every picture ("this engine was started without --vision").  The
    # section says images are wanted: start the engine with them, and keep the encoder's VRAM free as setup does for a
    # GPU encoder (only when the config has no reserve of its own).
    if isinstance(cfg.get("vision"), dict) and "--vision" not in args:
        args.append("--vision")
        note = "added --vision"
        if cfg["vision"].get("gpu") and "--vram-reserve-mib" not in args:
            args += ["--vram-reserve-mib", "700"]
            note += " and --vram-reserve-mib 700"
        print(f'[xestrata] the config has a "vision" section but no --vision in its args: {note} (run setup again with '
              "--vision to write them)", flush=True)
    if len(gpu_list(cfg)) > 1 and "--layer-split" not in args:
        args += ["--layer-split", layer_split_value(cfg)]
    # the Xe engine's layer split (setup --gpus): the later GPUs by PCI address; XESTRATA_LAYER_SPLIT=off (setup --gpu N
    # for one start) runs on the first card alone
    if cfg.get("split_pci") and "--layer-split" not in args and envvars.get("LAYER_SPLIT") != "off":
        args += ["--layer-split", layer_split_value(cfg), "--split-device", ",".join(cfg["split_pci"])]
        # "gpu_order": "as_given": the auto split keeps the cards in the config's order (upstream be8db787)
        if cfg.get("gpu_order") == "as_given" and "--split-order" not in args:
            args += ["--split-order", "as-given"]
        # "split_skip_if_fits": true (opt-in, upstream 18ad40c0d): the first card alone when it holds every profiled
        # expert with the KV
        if cfg.get("split_skip_if_fits") and "--split-skip-if-fits" not in args:
            args.append("--split-skip-if-fits")
        # the image jobs on a later card of the text model's (image_helper_card): that card is a helper expert cache
        # or none, never a stage - the server closes a helper for each image job and opens it again after
        if image_helper_card(cfg) and "--split-roles" not in args:
            args += ["--split-roles", "helper"]
    if "coupled_draft" in cfg and "--coupled-draft" not in args and "--no-coupled-draft" not in args:
        args += ["--coupled-draft" if cfg["coupled_draft"] else "--no-coupled-draft"]
    # "drafting": which drafter proposes (setup writes it).  auto loads both the MTP and DFlash2 and each request
    # picks (the draft= key, else the engine's --draft-rule learn); dflash2 the DFlash2 pack alone; mtp/off as before.
    drafting = cfg.get("drafting")
    if drafting in ("auto", "mtp", "dflash2", "off") and "--draft" not in args:
        args += ["--draft", drafting]
        if drafting in ("auto", "dflash2") and cfg.get("draft_model") and "--draft-model" not in args:
            args += ["--draft-model", str(cfg["draft_model"])]
        if cfg.get("draft_rule") and "--draft-rule" not in args:
            args += ["--draft-rule", str(cfg["draft_rule"])]
    # "wide_window": "auto" (the engine's default), "off" or "on" - verify and batch windows of up to 16 rows
    # (--wide-window; auto takes them where a run's drafter measures them or a batch has more than 8 slots)
    wide = cfg.get("wide_window")
    if wide in ("auto", "off", "on") and "--wide-window" not in args:
        args += ["--wide-window", wide]
    # #533: the expert cache in segments (vram_elastic_on), so an image job, a vision encoder that starts with its
    # picture and POST /v1/vram can take VRAM and give it back; "vram_segment_mib" sets the segment size (the engine's
    # default: 512)
    if vram_elastic_on(cfg) and "--vram-elastic" not in args:
        args.append("--vram-elastic")
        seg = cfg.get("vram_segment_mib")
        if isinstance(seg, int) and not isinstance(seg, bool) and seg > 0 and "--vram-segment-mib" not in args:
            args += ["--vram-segment-mib", str(seg)]
    # upstream 73ed39ae: a conversation save that its RAM check refuses (an image job's unload, when the RAM is short)
    # first lets the caches it can build again go; "session_save_reclaim": false keeps the refusal
    if cfg.get("session_save_reclaim") is not False and "--session-save-reclaim" not in args:
        args.append("--session-save-reclaim")
    args += parallel_args(cfg, args)
    args += pool_cores_args(cfg, args)
    args = conversation_save_args(cfg, learned_profile_args(cfg, conversation_cache_args(cfg, args)))
    args = conversation_cache.conversation_exchange_args(cfg, args, engine_has_text=engine_has_text)
    args = conversation_cache.prompt_cache_spread_args(cfg, args)
    return draft_costs_args(cfg, args)


def conversation_cache_args(cfg: dict, args: list[str]) -> list[str]:
    """"conversation_cache_mib" in the config: the RAM budget of the engine's parked conversations, in MiB (0 turns
    them off).  Absent or "auto": the engine sizes it from the RAM free once the model is loaded - its own rule, the
    same in both engines (core's auto_conversation_cache_mib), which knows what the load left.  An engine argument of
    the config's own wins."""
    v = cfg.get("conversation_cache_mib")
    if v is None or v == autotune.AUTO or "--conversation-cache-mib" in args[:-1]:
        return args
    if isinstance(v, bool) or not isinstance(v, int) or v < 0:
        print(f'[xestrata] "conversation_cache_mib" must be a number of MiB (0 turns it off) or "auto", not {v!r}: the '
              "engine sizes it", flush=True)
        return args
    return args + ["--conversation-cache-mib", str(v)]


PARALLEL_MAX = 16     # the engine's batch window holds at most 16 rows (kWindowMaxT); --batch-mtp waves more through it
PARALLEL_NARROW = 8   # ... and 8 (kVerifyNarrowT) when its wide windows are off


def parallel_cap(args: list[str]) -> int:
    """The most requests the engine's batch window takes together: 8 when the run's wide windows are off (the engine's
    --wide-window off / 0, else XESTRATA_WIDE_WINDOW read as the engine reads it: a number that is 0), else 16.  The
    config's "wide_window" is in `args` by now (engine_args adds --wide-window before the batch slots)."""
    if "--wide-window" in args[:-1]:
        return PARALLEL_NARROW if args[args.index("--wide-window") + 1] in ("off", "0") else PARALLEL_MAX
    env = envvars.get("WIDE_WINDOW", "").strip()
    if env in ("", "auto"):
        return PARALLEL_MAX
    m = re.match(r"[+-]?\d+", env)
    return PARALLEL_MAX if m and int(m.group()) != 0 else PARALLEL_NARROW


def parallel_args(cfg: dict, args: list[str]) -> list[str]:
    """The engine's batch slots: "parallel": N in the config - up to N requests decode together (--batch N); more wait
    their turn.  1, false or absent: one request at a time, as before.  The server fills "parallel" in from the
    machine before the engine starts (serve/autotune.py: "auto" is the default), so an "auto" still here was not
    resolved by its caller and runs one at a time.  "batch_groups": a number, or "auto" for the engine's own choice of
    groups over a layer split's stages (the engine knows the slots that fit).  A value the engine cannot use is said
    and passed on: the engine warns and adjusts (recommend, never force)."""
    out: list[str] = []
    if "--batch" not in args and "--slots" not in args:
        n = cfg.get("parallel")
        if isinstance(n, bool) or n == autotune.AUTO:
            n = None
        elif n is not None and not isinstance(n, int):
            print(f'[xestrata] "parallel" must be a whole number of requests (2..{parallel_cap(args)}), not {n!r}: '
                  "ignored", flush=True)
            n = None
        if isinstance(n, int) and n >= 2:
            # --batch-mtp is on by default with --mtp (the engine's --no-batch-mtp / XESTRATA_BATCH_MTP=0 turn it off)
            env = envvars.get("BATCH_MTP", "")
            batch_mtp = "--batch-mtp" in args or env not in ("", "0") or (
                "--mtp" in args and "--no-batch-mtp" not in args and env != "0")
            cap = parallel_cap(args)
            if n > cap and not batch_mtp:
                print(f'[xestrata] "parallel": {n} - the engine runs at most {cap} requests together; it '
                      f"will use {cap}", flush=True)
            out += ["--batch", str(n)]
    g = cfg.get("batch_groups")
    if "--batch-groups" not in args and (g == autotune.AUTO or (
            isinstance(g, int) and not isinstance(g, bool) and g >= 1)):
        out += ["--batch-groups", str(g)]
    return out


_engine_texts: dict = {}


def engine_has_text(exe: str, needle: bytes) -> bool | None:
    """Does the engine program contain `needle` (an option it knows)?  None when it cannot be read.  Read once per
    path, size and time (upstream bb21ee1f5)."""
    import mmap
    try:
        st = os.stat(exe)
    except (OSError, ValueError):
        return None
    key = (exe, st.st_size, st.st_mtime_ns, needle)
    if key not in _engine_texts:
        try:
            with open(exe, "rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data:
                _engine_texts[key] = data.find(needle) >= 0
        except (OSError, ValueError):
            _engine_texts[key] = None
    return _engine_texts[key]


def draft_costs_args(cfg: dict, args: list[str]) -> list[str]:
    """"draft_costs": true in the config (opt-in, upstream 4c999bcde .. 1b11a76e8) has the engine fix its draft
    windows' costs to a table built on this computer from its own requests (--draft-costs): the same request then gives
    the same windows on every start.  Off by default on every GPU: upstream turned it on for Metal alone, having
    measured the table below live costs on CUDA (code and chat 1.5% slower), and XeStrata has no Metal.  The table is
    draft-costs/<model>-<hash of every engine argument>.costs in the engine's folder (the config's "cwd"), or in
    XESTRATA_DRAFT_COSTS_DIR; --draft-costs-key adds the engine file's size, so a new engine builds its table again
    (the engine itself checks the devices, the driver and the model).  An engine seen without the option is not given
    it."""
    if cfg.get("draft_costs") is not True or "--draft-costs" in args:
        return args
    exe = os.path.join(cfg.get("cwd") or ".", str(cfg["exe"])) if cfg.get("exe") else None
    if exe and engine_has_text(exe, b"--draft-costs") is False:
        return args
    name = re.sub(r"[^A-Za-z0-9._-]+", "-", str(cfg.get("model_name") or "model"))[:64]
    digest = hashlib.sha256("\0".join(map(str, args)).encode("utf-8", "replace")).hexdigest()[:12]
    folder = envvars.get("DRAFT_COSTS_DIR") or "draft-costs"
    out = args + ["--draft-costs", os.path.join(folder, f"{name}-{digest}.costs")]
    try:
        size = os.path.getsize(exe) if exe else 0
    except OSError:
        size = 0
    if size:
        out += ["--draft-costs-key", f"engine file {size} bytes"]
    return out


def conversation_save_args(cfg: dict, args: list[str]) -> list[str]:
    """"conversation_save": "<folder>" in the config (setup writes one for each model, setup.py's
    conversation_save_default) has the engine keep the conversations its RAM cache lets go there, and across
    restarts, with "conversation_save_checkpoints", "conversation_save_mib" and "conversation_save_hours" (whole
    numbers >= 0) for the engine's defaults, and "conversation_save_compress" (true: an engine built with libblosc2
    compresses the files).  A relative path is the engine's (the config's "cwd").  Without the key, or with false,
    the arguments are the config's, unchanged."""
    folder = cfg.get("conversation_save")
    if not isinstance(folder, str) or not folder.strip() or "--conversation-save" in args:
        return args
    args = args + ["--conversation-save", folder]
    compress = cfg.get("conversation_save_compress")
    if compress is not None and not isinstance(compress, bool):
        raise ValueError(f'"conversation_save_compress" must be true or false, not {compress!r}')
    if compress and "--conversation-save-compress" not in args:
        args += ["--conversation-save-compress"]
    for key in ("conversation_save_checkpoints", "conversation_save_mib", "conversation_save_hours"):
        v = cfg.get(key)
        if v is None:
            continue
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            raise ValueError(f'"{key}" must be a whole number >= 0, not {v!r}')
        flag = "--" + key.replace("_", "-")
        if flag not in args:
            args += [flag, str(v)]
    return args


_POOL_CORES_OK = re.compile(r"^[0-9]+(-[0-9]+(:[0-9]+)?)?(,[0-9]+(-[0-9]+(:[0-9]+)?)?)*$")


def pool_cores_args(cfg: dict, args: list[str]) -> list[str]:
    """Experimental, off by default (upstream 2aa1ec2d5): "pool_cores": "0,2,4,6" (or "2-14:2", or a list of numbers)
    in the config pins the CPU expert workers to exactly those logical processors (--pool-cores; docs/DETAILS.md, "Which
    logical processors the CPU workers use").  The engine warns about two entries on one core or the host's own and
    leaves out processors the process may not use; a text this cannot read is said here and ignored (recommend, never
    force).  An engine option already in the args wins."""
    value = cfg.get("pool_cores")
    if value is None or value is False or value == "" or value == []:
        return []
    if "--pool-cores" in args:
        return []
    if isinstance(value, list) and value and \
            all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in value):
        text = ",".join(str(v) for v in value)
    elif isinstance(value, str):
        text = value.replace(" ", "")
    else:
        text = ""
    if not _POOL_CORES_OK.match(text):
        print(f'[xestrata] "pool_cores" must be logical processor numbers like "0,2,4,6" or "2-14:2", not {value!r}: '
              "ignored (the CPU workers keep their default placement)", flush=True)
        return []
    return ["--pool-cores", text]


def profile_shape(path: str) -> tuple[int, int] | None:
    """An expert profile's (layers, experts per layer), from its header (tools/make_profile.py's format), or None
    when the file is missing, is not one or is shorter than the pairs its header promises."""
    try:
        with open(path, "rb") as f:
            head = f.read(24)
            size = os.fstat(f.fileno()).st_size
    except OSError:
        return None
    if len(head) < 24 or head[:4] != b"STRP":
        return None
    _, nl, ne, _, n = struct.unpack("<5I", head[4:])
    return (nl, ne) if size >= 24 + 4 * n else None


def learned_profile_args(cfg: dict, args: list[str]) -> list[str]:
    """#477: "expert_profile_save": "<path>" in the config has the engine save what its adaptive tier learned there -
    on QUIT and every "expert_profile_save_every" minutes (10 by default, 0 = at QUIT only) - and the next start
    begins from it instead of the config's --expert-profile, when it is a profile of the same model (its header's
    layers and experts match); otherwise from the config's own, as before.  A relative path is the engine's (the
    config's "cwd").  Without the key, expert-profile-<model>.bin there, for a config with an --expert-profile;
    "expert_profile_save": false keeps the config's arguments as they are."""
    save = cfg.get("expert_profile_save")
    if save is None and "--expert-profile" in args[:-1]:
        # under the model's name, or the one an earlier name (its aliases: setup's names before 2026-11-09) saved
        files = ["expert-profile-" + re.sub(r"[^\w.-]", "_", str(x)) + ".bin"
                 for x in [cfg.get("model_name") or "model", *(cfg.get("aliases") or [])] if isinstance(x, str)]
        here = cfg.get("cwd") or "."
        save = next((f for f in files if os.path.isfile(os.path.join(here, f))), files[0])
    if not isinstance(save, str) or not save.strip() or "--expert-profile-save" in args:
        return args
    args = args + ["--expert-profile-save", save]
    every = cfg.get("expert_profile_save_every")
    if isinstance(every, (int, float)) and not isinstance(every, bool) and every >= 0:
        args += ["--expert-profile-save-every", str(every)]
    if "--expert-profile" in args[:-1]:
        i = args.index("--expert-profile") + 1
        here = cfg.get("cwd") or "."
        learned = profile_shape(save if os.path.isabs(save) else os.path.join(here, save))
        base = profile_shape(args[i] if os.path.isabs(args[i]) else os.path.join(here, args[i]))
        if learned is not None and learned == base:
            args[i] = save
    return args


def child_env(cfg: dict) -> dict:
    """The engine's environment: the CUDA libraries setup installed (pip's nvidia packages, or the toolkit that
    compiled it) first on the library search path."""
    env = dict(os.environ)
    # issue #51: the GPU(s) to run on, numbered as nvidia-smi does; CUDA's own default order (fastest first) can number
    # the cards otherwise
    if gpu_list(cfg):
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in gpu_list(cfg))
    for k, v in (cfg.get("env") or {}).items():      # engine settings the config carries
        env[str(k)] = str(v)
    # Raise NVIDIA's 256 MiB PTX JIT cache limit to 4 GiB unless already set (matches src/core/device.cpp).
    env.setdefault("CUDA_CACHE_MAXSIZE", "4294967296")
    if cfg.get("route_tail_skip_default") is not None:
        envvars.put_default(env, "ROUTE_TAIL_SKIP", str(cfg["route_tail_skip_default"]))
    args = cfg.get("args")
    if isinstance(args, list) and "--ram-reserve-mib" in args[:-1]:   # setup's --ram-reserve-gib: the image engine too
        envvars.put(env, "RAM_RESERVE_MIB", str(args[args.index("--ram-reserve-mib") + 1]))
    if cfg.get("gpu_pci"):                           # the Xe engine: the GPU setup chose, by PCI address
        envvars.put_default(env, "GPU_PCI", str(cfg["gpu_pci"]))   # a --gpu for this start (setup sets it) wins
    dirs = [d for d in cfg.get("lib_dirs") or [] if Path(d).is_dir()]
    if dirs:
        var = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"   # Windows finds a program's DLLs on PATH
        env[var] = os.pathsep.join(dirs + ([env[var]] if env.get(var) else []))
    return env


SELECT_ENV = ("ONEAPI_DEVICE_SELECTOR", "ZE_AFFINITY_MASK", "HIP_VISIBLE_DEVICES")   # each narrows the GPUs listed


def image_helper_card(cfg: dict) -> str:
    """The "images" section's "gpu_pci" when it is one of the text engine's later cards ("split_pci", two cards in
    all) and no other text engine of the server takes it: the engine then gives that card a helper expert cache's role
    or none (--split-roles helper), and each image job runs there beside the chat while the helper is closed (images'
    separate_turn).  On a B70 + RTX 4070 a split's later stage shrunk for an image read prompts at half the speed of
    the first card alone (801 against 1,592 tok/s at 4K), and a helper closes in 29 ms and fills again in 1.9 s.
    "" otherwise."""
    images = cfg.get("images")
    return helper_card_for(cfg, str((images or {}).get("gpu_pci") or "") if isinstance(images, dict) else "")


def helper_card_for(cfg: dict, pci: str) -> str:
    """`pci` (lower case) when it is the text engine's helper card (image_helper_card's conditions), else ""."""
    want = str(pci or "").lower()
    later = [str(p).lower() for p in cfg.get("split_pci") or []]
    if not want or len(later) != 1 or want != later[0] or cfg.get("replicas") or cfg.get("split_serve"):
        return ""
    if envvars.get("LAYER_SPLIT") == "off" or cfg.get("layer_split") not in (None, "", "auto"):
        return ""
    return want


def gpu_files_missing(pci: str) -> str:
    """The card at this PCI address when its device files are not here (setup's gpu_files_missing): a container is
    given the host's config, whose image GPU can be a card the container was not passed.  "" when they are, or the
    card is not one sysfs knows (Windows)."""
    dev = Path("/sys/bus/pci/devices") / pci
    try:
        vendor = (dev / "vendor").read_text().strip()
    except OSError:
        return ""
    maker = "nvidia" if vendor == "0x10de" else "amd" if vendor == "0x1002" else "other"
    nodes = [] if maker == "nvidia" else sorted((dev / "drm").glob("renderD*"))
    render = f"/dev/dri/{nodes[0].name}" if nodes else None
    gone = hardware.missing_devices(maker, render)
    return "its device files are not here: " + ", ".join(gone) if gone else ""


def image_env(cfg: dict, env: dict) -> tuple[dict, bool, str]:
    """The image engine's environment, from the text engine's (`env`, child_env) -> (it, whether the image jobs have a
    card of their own (images_api.ImageModels' separate), the line the log says of it).  The "images" section's
    "gpu_pci" (setup --image-gpu) is that card unless a text engine of the server takes it (card_env)."""
    return card_env(cfg, env, str((cfg.get("images") or {}).get("gpu_pci") or ""), "image GPU", "the image jobs")


def translation_env(cfg: dict, gpu: str) -> tuple[dict, str, str]:
    """The translation engine's environment for its "gpu" (Translation's) -> (it, the text model's helper card when the
    engine takes it, "" else, the log's line)."""
    env = child_env(cfg)
    if gpu in ("cpu", "same"):
        return env, "", ""
    if gpu == "auto":
        if not cfg.get("images"):
            return env, "", ""
        tenv, _sep, _said = image_env(cfg, env)
        pci = str((cfg.get("images") or {}).get("gpu_pci") or "").lower()
        return tenv, helper_card_for(cfg, pci) if tenv is not env else "", ""
    tenv, sep, said = card_env(cfg, env, gpu, "translation GPU", "translations")
    return tenv, helper_card_for(cfg, gpu) if sep else "", said


def card_env(cfg: dict, env: dict, pci: str, what: str, who: str) -> tuple[dict, bool, str]:
    """An engine's environment on the card `pci` (the image engine's, the translation engine's), from the text
    engine's (`env`) -> (it, whether the card is its own, the log's line; `what` and `who` name the engine in it).  The
    card is the engine's unless a text engine of the server takes it: the server's card, a layer split's, the
    replicas' and a split serve's (the text engine's helper card is handed over: helper_card_for).  A helper GPU
    (--expert-cache-device1..3, by device number), an environment that narrows the GPUs the runtime lists, or a card
    whose device files are not here (gpu_files_missing) leaves the engine on the text engine's card."""
    want = str(pci or "").lower()
    if not want:
        return env, False, ""
    text = {str(envvars.get("GPU_PCI", env=env) or cfg.get("gpu_pci") or "").lower()}
    text |= {str(p).lower() for p in cfg.get("split_pci") or []}
    reps = cfg.get("replicas")
    for r in reps if isinstance(reps, list) else []:
        text |= {str(p).lower() for p in ((r.get("gpus") if isinstance(r, dict) else r) or [])}
    ss = cfg.get("split_serve")
    if isinstance(ss, dict):
        text |= {str(ss.get(k) or "").lower() for k in ("prefill_gpu", "decode_gpu")}
    text.discard("")
    if want == helper_card_for(cfg, want):        # the text engine's helper card, handed over for the engine's work
        text.discard(want)
    args = [str(a) for a in cfg.get("args") or []]
    from serve import gpu_select
    # issue #41: leaving Level Zero out (setup's selector where it failed the listing) hides no card of the others
    narrow = [k for k in SELECT_ENV
              if env.get(k) and not (k == "ONEAPI_DEVICE_SELECTOR" and gpu_select.without_level_zero(env))]
    why = ("a helper GPU (--expert-cache-device1..3) is named by its device number" if any(
        a.startswith("--expert-cache-device") for a in args) else
           f"{narrow[0]} narrows the GPUs" if narrow
           else "the text model takes it" if want in text else
           "no text card is named (the engine takes the first)" if not text else gpu_files_missing(want))
    if why:
        return env, False, f"{what}: {want} is not used ({why}); {who} share the text model's card"
    out = dict(env, XESTRATA_GPU_PCI=want)
    if cfg.get("gpu") not in (None, ""):          # CUDA_VISIBLE_DEVICES of the text card alone would hide this one
        out.pop("CUDA_VISIBLE_DEVICES", None)
    if want == helper_card_for(cfg, want):
        return out, True, (f"{what}: {want}, the text model's second card: a helper expert cache there is closed "
                           f"while {who} use it and opened again after")
    return out, True, f"{what}: {want} (separate from the text model's)"


def with_gpu(body: dict, moved: dict | None) -> dict:
    """An image tool's answer with images_api.place's word of the card in its "xestrata" figures, when the job left the
    image GPU."""
    if moved and isinstance(body, dict):
        body["xestrata"] = {**(body.get("xestrata") or {}), "gpu": moved}
    return body


def gpu_roles(cfg: dict, gpu_pci: str | None, groups: list | None = None, split_serve: dict | None = None,
              image_pci: str | None = None, helper_card: str = "") -> list[dict]:
    """The cards the server's engines run on and what each does, the Monitor's tabs (serve/telemetry.py's `gpus`):
    [{"pci", "roles", "stage", "replica"}], the text engine's cards first.  "roles": "text" (the text engine; with
    "prefill" or "decode" under split serving), "helper" (a layer split's later card holding a helper expert cache,
    image_helper_card), "image" (the image engine).  "stage": a layer split's card number, "replica": the replica's.
    `gpu_pci`: the text engine's first card (None: the one the engine takes; the config's "gpu" numbers, when they
    name the cards, come first); `groups`: the replicas' cards;
    `split_serve`: split serving's two; `image_pci`: the image engine's card of its own (image_env's), None when the
    jobs share the text model's; `helper_card`: image_helper_card's."""
    cards: list[dict] = []

    def add(pci, role, **more):
        key = str(pci).lower() if pci else None
        card = next((c for c in cards if (c["pci"] or "").lower() == (key or "")), None)
        if card is None:
            card = {"pci": pci or None, "roles": []}
            cards.append(card)
        if role not in card["roles"]:
            card["roles"].append(role)
        card.update({k: v for k, v in more.items() if v is not None})

    if groups:
        for r, g in enumerate(groups):
            for st, p in enumerate(g):
                add(p, "text", replica=r, stage=st if len(g) > 1 else None)
    elif split_serve:
        add(split_serve.get("prefill_gpu"), "text")
        add(split_serve.get("prefill_gpu"), "prefill")
        add(split_serve.get("decode_gpu"), "text")
        add(split_serve.get("decode_gpu"), "decode")
    else:
        later = [] if envvars.get("LAYER_SPLIT") == "off" else list(cfg.get("split_pci") or [])
        numbered = gpu_list(cfg)
        if len(numbered) > 1 or (numbered and not gpu_pci):
            # "gpu": the cards by nvidia-smi's numbers (the CUDA engine's layer split), their addresses from NVML
            from serve.telemetry import nvidia_pci
            found = [nvidia_pci(i) for i in numbered]
            if all(found):
                gpu_pci, later = found[0], found[1:]
        stages = [p for p in later if not (helper_card and str(p).lower() == helper_card)]
        add(gpu_pci, "text", stage=0 if stages else None)
        for p in later:
            if p in stages:
                add(p, "text", stage=stages.index(p) + 1)
            else:
                add(p, "helper")
    if cfg.get("images"):
        add(helper_card or image_pci or cards[0]["pci"], "image")
    return cards


class ByteTokenizer:
    """Tiny stand-in tokenizer for tests without the pack: one id per UTF-8 byte, specials as ids >= 256."""
    SPECIALS = ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>"]

    ALWAYS: tuple[str, ...] = ()                    # specials matched without parse_special (type 4, as <think>)

    @property
    def max_special_len(self):
        return max(len(s) for s in self.SPECIALS)

    @property
    def control_tokens(self):
        return [s for s in self.SPECIALS if s not in self.ALWAYS]

    def encode(self, text, parse_special=False, plain=()):
        return self.encode_marked(text, parse_special, plain)[0]

    def encode_marked(self, text, parse_special=False, plain=()):
        """encode() and its resume points (after each special), as strata_tokenizer's for PromptEncoder."""
        out, marks, i = [], [], 0
        while i < len(text):
            for k, s in enumerate(self.SPECIALS):
                if (parse_special or s in self.ALWAYS) and text.startswith(s, i) and not any(
                        a <= i < b for a, b in plain):
                    out.append(256 + k)
                    i += len(s)
                    marks.append((i, len(out)))
                    break
            else:
                out.extend(text[i].encode("utf-8"))
                i += 1
        return out, marks

    def decode(self, ids, errors="replace"):
        raw = bytearray()
        for t in ids:
            raw += self.SPECIALS[t - 256].encode() if t >= 256 else bytes([t])
        return raw.decode("utf-8", errors=errors)


# ------------------------------------------------------------------------------------------------ core
class Detokenizer:
    """Incremental decode: each token's bytes go through an incremental UTF-8 decoder, which emits the complete
    characters and holds a multi-byte character split across tokens until it is complete (invalid bytes become
    U+FFFD, as a whole decode with errors="replace" makes them).  Constant time per token - the old re-decode of
    every generated id cost 2 ms per token after 8K tokens and 4 ms after 16K (perf-review F-1).  A tokenizer
    without `token_bytes` (the tests' byte tokenizer) keeps the re-decode."""

    def __init__(self, tok):
        self.tok, self.ids, self.sent = tok, [], 0
        self.inc = codecs.getincrementaldecoder("utf-8")(errors="replace") if hasattr(tok, "token_bytes") else None

    def pending(self) -> bool:
        """A character is split across the tokens so far: its first bytes are held."""
        if self.inc is not None:
            return bool(self.inc.getstate()[0])
        return self.tok.decode(self.ids).endswith("\ufffd")

    def push(self, t: int) -> str:
        if self.inc is not None:
            return self.inc.decode(self.tok.token_bytes(t))
        self.ids.append(t)
        text = self.tok.decode(self.ids)
        if text.endswith("�"):
            return ""
        delta, self.sent = text[self.sent:], len(text)
        return delta


def model_switcher(svc, mode: str = "") -> dict:
    """The host's model swapper (config `model_switcher`, an RPC taking {"mode": m}): the models it serves on THIS
    port, which one holds the card, whether one is loading. With `mode`, asks for that one first; this server is
    then usually the one stopped, so the web app waits for /health to name the new model."""
    url = getattr(svc, "switcher", None)
    if not url:
        return {"enabled": False}
    try:
        body = json.dumps({"mode": mode} if mode else {}).encode()
        req = urllib.request.Request(url, body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as r:
            res = json.load(r)
        st = res.get("result", res)
    except (OSError, ValueError) as e:
        return {"enabled": True, "error": f"the model switcher did not answer ({e})"}
    port = f":{getattr(svc, 'port', '')}"
    urls = st.get("urls") or {}
    mine = {k: v for k, v in (st.get("choices") or {}).items() if not urls or str(urls.get(k, "")).endswith(port)}
    return {"enabled": True, "mode": st.get("mode"), "up": st.get("up"), "starting": st.get("starting"),
            "choices": mine, "model": svc.model}


OPENAI_MAX_STOP = 4                                  # OpenAI's limit on `stop`


def stop_strings(req: dict) -> list[str]:
    """The request's stop strings: OpenAI's `stop` (a string or a list of up to 4) or Anthropic's `stop_sequences`
    (a list).  Empty strings are left out.  A bad value is a ValueError, so a 400 before anything is generated."""
    req = req or {}
    if req.get("stop") is not None:
        stop = req["stop"]
        stop = [stop] if isinstance(stop, str) else stop
        if not isinstance(stop, list) or not all(isinstance(x, str) for x in stop):
            raise ValueError("stop must be a string or a list of strings")
        if len(stop) > OPENAI_MAX_STOP:
            raise ValueError(f"stop takes at most {OPENAI_MAX_STOP} strings")
    elif req.get("stop_sequences") is not None:
        stop = req["stop_sequences"]
        if not isinstance(stop, list) or not all(isinstance(x, str) for x in stop):
            raise ValueError("stop_sequences must be a list of strings")
    else:
        return []
    return [x for x in stop if x]


class StopMatcher:
    """Cuts the answer's text at the first stop string.  Text that could still be the start of a stop string is held
    back (only that tail, never more), so a stop string split across tokens or chunks is still found and never sent."""

    def __init__(self, stops: list[str]):
        self.stops, self.held = stops, ""
        self.hit: str | None = None

    def push(self, text: str) -> str:
        """-> the text that is safe to send now; after a match, self.hit is the stop string and nothing more comes."""
        if self.hit is not None:
            return ""
        buf = self.held + text
        first = None
        for s in self.stops:
            i = buf.find(s)
            if i >= 0 and (first is None or i < first[0]):
                first = (i, s)
        if first is not None:
            self.held, self.hit = "", first[1]
            return buf[:first[0]]
        keep = 0                                      # the longest end of buf that a stop string starts with
        for s in self.stops:
            for k in range(min(len(s) - 1, len(buf)), keep, -1):
                if buf.endswith(s[:k]):
                    keep = k
                    break
        self.held = buf[len(buf) - keep:] if keep else ""
        return buf[:len(buf) - keep]

    def flush(self) -> str:
        held, self.held = self.held, ""
        return held


# Windows names that open a device whatever their extension or folder (Microsoft, "Naming Files, Paths, and Namespaces")
_WIN_DEVICES = {"con", "prn", "aux", "nul", "conin$", "conout$", *(f"com{i}" for i in "123456789\u00b9\u00b2\u00b3"),
                *(f"lpt{i}" for i in "123456789\u00b9\u00b2\u00b3")}


def slot_filename_problem(name) -> str | None:
    """/slots/0 {"filename": NAME}: why NAME is not one plain file name inside the slot save path, on Linux and on
    Windows alike (None when it is).  No separator or drive (`D:x`), no stream (`a:b`), no device (`NUL.txt`), no
    trailing dot or space (Windows drops them), no control character, no leading dot (temporary files use it)."""
    if not isinstance(name, str) or not name:
        return "must be a non-empty string"
    if len(name.encode("utf-8", "surrogatepass")) > 200:
        return "is too long (at most 200 bytes)"
    if any(ord(c) < 32 or ord(c) == 127 for c in name):
        return "must not contain control characters"
    if any(c in name for c in '/\\:*?"<>|'):
        return "must be a plain file name (no / \\ : * ? \" < > |)"
    if name.startswith("."):
        return "must not start with a dot"
    if name.endswith((".", " ")):
        return "must not end with a dot or a space"
    if name.split(".")[0].rstrip(" ").lower() in _WIN_DEVICES:
        return "names a Windows device"
    try:
        name.encode("utf-8")
    except UnicodeEncodeError:
        return "is not valid Unicode"
    return None


def slot_save_dir(value, base: str | None = None) -> str:
    """The slot save path as one absolute, normalized directory (relative to `base`, else the server's working
    directory), created private to this user when missing.  ValueError for anything else."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("slot_save_path must be a directory path (a string)")
    if any(ord(c) < 32 for c in value):
        raise ValueError("slot_save_path must not contain control characters")
    path = os.path.abspath(os.path.join(base, value) if base and not os.path.isabs(value) else value)
    os.makedirs(path, mode=0o700, exist_ok=True)
    if not os.path.isdir(path):
        raise ValueError(f"slot_save_path {path} is not a directory")
    return path


class Service:
    def __init__(self, engine: Engine, tokenizer, template: ChatTemplate, model_name: str = "qwen3.8-flash-next",
                 vision: Vision | None = None, sampling_defaults: dict | None = None,
                 fit_max_tokens: bool = True):
        self.engine, self.tok, self.template, self.model, self.vision = engine, tokenizer, template, model_name, vision
        self.image_only = isinstance(engine, ImageOnlyEngine)
        self.vision_error: str | None = None           # why the configured encoder did not start (images off)
        self.text_only: str | None = None              # why this model reads no images by design (the CPU's forward)
        self.vision_fallback: str | None = None        # why a later encoder serves instead of the configured one
        self.literals = literal_tags(getattr(tokenizer, "control_tokens", ()))   # texts that stay text inside a message
        # default: clamp the output cap to the room left; False (--no-fit-max-tokens) = 400
        self.fit_max_tokens = fit_max_tokens
        self.draining = False                            # 台帳 0589: the stop closed admission
        self.aliases: list[str] = []                  # #297: other names of the model (the config's `aliases`)
        self.answer_room = True                       # 0.1.45: see ANSWER_ROOM_MIN_CAP ("answer_room": false: off)
        # upstream d353539037 (#6536), opt-in here (it changes the answers' default; OUT, 2026-11-23): with the MTP
        # drafts on, a request that names no sampling stays greedy instead of taking the model card's
        # ("mtp_greedy": true)
        self.mtp_greedy = False
        self.reasoning_close_retry = False            # #1053 (opt-in): close the thinking once when a reply ends in it
        self.reasoning_no_reopen = (                  # opt-in: ban single-token thinking opener after budget wrap-up
            (envvars.get("REASONING_NO_REOPEN") or "").strip().lower() in ("1", "true", "yes", "on")
        )
        self.reasoning_no_reopen_unsupported = False  # said once: this engine takes no logit_bias
        self.codex_compaction_cache = False           # #924 (opt-in): a Codex compaction rendered with its own tools
        self.codex_thread_titles = False              # #923 (opt-in): Codex's thread-title turns without the engine
        self.sampling_defaults = dict(sampling_defaults or {})   # the run config's `sampling` block
        self.shared: dict = {}                        # the web app's Chat settings for every client (POST /settings)
        self.shared_path: str | None = None           # where they are kept between starts (next to the config)
        # #1641: the config's "reasoning_effort": the level for requests with none
        self.config_effort = None
        # the model card whose sampling a request with none gets ("qwen4exp", "qwen35moe"): None = greedy as asked
        self.model_arch: str | None = None
        # default sampling policy: "card" on bare Service() (unit-test compatibility); main() sets "auto" for xestrata
        self.sampling_mode: str = option_values.SAMPLING_CARD
        self.custom_base_temp: float | None = None
        self.fifo = threading.Lock()
        self.vram_reserve: int | None = None           # #533: the last POST /v1/vram reserve (None: the start's)
        self.slot_save_path: str | None = None        # --slot-save-path: /slots/0?action=save|restore (off when None)
        self.conversation_cache_exchange: conversation_cache.ConversationCacheExchange | None = None
        self.conv_checkpoints = conversation_cache.CheckpointIndex(0)
        self.deep_sleep = deep_sleep.DeepSleepController(self)
        self.embeddings = threading.local()           # the current request's image embeddings file (GENI)
        self.api_key: str | list[str] = ""             # when set, /v1/* needs it (Bearer or x-api-key)
        self.key_limits: KeyLimits | None = None       # #5004 (the config's "api_keys"): per-key admission limits
        self.queue_timeout_s: float | None = None      # optional queue/api_keys wait deadline in seconds
        # #458 (opt-in, the config's "effort_position": "end"): a non-default reasoning effort goes in a short system
        # turn before the answer instead of the top of the prompt, so switching it keeps the cached conversation
        self.effort_end = False
        self.config_path = None                         # #564: the run config the web page's Settings view edits
        self.disk_paths: list[tuple[str, Path]] = []    # the folders the disk watcher reads, from the run config
        self.engine_exe: str | None = None              # the engine's file (About > Licenses: the parts beside it)
        self.terms_fetch = model_terms.TermsFetch()                 # About > Model terms: the texts not fetched yet
        self.config_lock = threading.Lock()
        self.settings_path = places.settings_path()     # the user's settings: GLOBAL keys for every model (runconfig)
        self.search_url: str | None = None              # web search: a SearXNG-compatible server's address
        # the web search's engine (search.py)
        self.search_backend: search_api.Searxng | search_api.DeepSeek | search_api.TinyFish | None = None
        self.switcher: str | None = None                # the host's model swapper RPC (config model_switcher)
        self.port = 0                                   # the port this server listens on (the switcher's models)
        # #321: browser pages of these origins may call /v1/* (CORS; "*" = any page - only with an api_key that
        # matters); empty = no CORS headers at all, as before
        self.cors_origins: list[str] = []
        self.conv_log = ConvCacheLog()                  # #596: the parked conversations, from the engine's log
        # #321: origins that count as Strata's own page for /settings and MCP tools, e.g. the web app reached through a
        # reverse proxy or tunnel whose Host differs ("https://xestrata.example.com"); never a wildcard
        self.trusted_origins: list[str] = []
        # DNS rebinding: extra Host names this server answers to (the config's allowed_hosts, $XESTRATA_ALLOWED_HOSTS;
        # "*" = any), and every name it answers to, which serve() works out from the address it listens on
        self.allowed_hosts: list[str] = []
        self.host_names: set[str] = set(LOOPBACK_NAMES)
        self.status: dict = {"busy": False, "queued": 0}   # GET /status: what the model is doing right now
        # (time, generated) samples for the live tok/s window
        self.rate: collections.deque = collections.deque(maxlen=32)
        # "parallel" (the engine's batch slots, #465): every running request's own status and rate window; self.status
        # then says busy while any runs and shows the newest one
        self.live_reqs: dict[int, tuple[dict, collections.deque]] = {}
        # #332: the API request monitor (/api-monitor) keeps the last 100 requests' prompts and answers in memory;
        # it is on by default, and "api_monitor": false in the config turns it off
        self.api_monitor = True
        # bounded I/O in memory; no headers or API keys
        self.api_requests: collections.deque[dict] = collections.deque(maxlen=100)
        self.request_trace = threading.local()
        self.debug_log: debuglog.DebugLog | None = None   # the debug chat log (serve/debuglog.py), when on
        # the last finished requests, newest last (GET /metrics)
        self.history: collections.deque[dict] = collections.deque(maxlen=500)
        # since the server started (the Monitor's totals, issue #35)
        self.totals = {"since": time.time(), "requests": 0, "prompt_tokens": 0, "reused": 0, "output_tokens": 0,
                       "prompt_ms": 0.0, "decode_ms": 0.0,
                       "drafts_offered": 0, "drafts_accepted": 0}   # #457: the MTP drafts, summed where reported
        self.totals_path: str | None = None
        self.cost_rates: tuple[float, float, float | None, float | None] | None = None
        self._totals_write_lock = threading.Lock()
        self._totals_warned = False
        self.live_requests = live_mod.LiveRequests()
        self.thinking_max_codeblocks: int = 0
        self.image_sources: image_source.ImageSources | None = None
        self.last_timings: dict | None = None           # the last finished request's, llama.cpp's names (/v1/status)
        # /metrics/prometheus' two throughput gauges need the totals as they stood at the last scrape, because
        # llama.cpp averages them over the window between two scrapes (#2341).
        self.scrape_bucket: tuple[float, float, float, float] = (0, 0.0, 0, 0.0)
        from serve.prometheus import Latencies
        self.latencies = Latencies()                     # GET /metrics in Prometheus text: the latency histograms
        self.last_request_at: float | None = None        # when a request last started or finished
        self.started_at = time.time()
        self.engine_failure: dict | None = None   # issue #10: the last engine that died in a request, for the web app
        self.gpu_pci: str | None = None      # the engine's card (the Monitor reads it)
        self.split_pci: list | None = None   # a layer split's other cards (the Monitor reads them too)
        self.gpu_roles: list | None = None   # every engine's cards and their roles (gpu_roles; the Monitor's tabs)
        self.updates = release_check.Checker()           # GET/POST /update: whether a newer release is out
        self.xe_kernel: str | None = None   # a kernel whose xe driver lacks a fix (serve/kernel_check.py; the web app)
        self.hags: str | None = None        # Windows' GPU scheduling off (serve/telemetry.py's hags; the web app)
        self.status_lock = threading.Lock()
        self.mcp: McpHub | None = None                   # serve/mcp.py's McpHub when MCP servers are configured
        self.skills = skills_api.Skills(None)           # the chat's skills (serve/skills.py): main sets the user's
        # sharing the GPU with other programs (all off by default): unload the engine after this many idle seconds,
        # only start it again when this much VRAM is free, and run this command first (e.g. to unload another
        # server's model); the next request after an unload starts the engine again
        self.idle_unload_s: float = 0
        self.keepwarm_s: float = 0.0
        self.keepwarm_stats: dict[str, Any] = {"count": 0, "last_ok_ts": None, "last_ms": None, "failures": 0}
        self.keep_awake: Any = None
        self.prep_timings = threading.local()
        self.min_free_vram_mib = 0
        self.before_load = None
        self.before_load_timeout_s = 120.0               # #1997: how long the before_load command may run
        self.before_load_ignore_failure = False          # #1997: load even when it fails, without a VRAM check
        self.vram_free_wait_s = 15.0                     # how long a full card is waited on (memory given back)
        self.before_load_strict = False                  # #1997: refuse (503) whenever it fails
        self.vram_reserve_asked = False                  # a POST /v1/vram was made (vram_reserve None is then asked)
        self.vision_held = False                         # an elastic encoder holds VRAM the expert cache gave it
        self.last_image_at = 0.0                         # when an image turn last ended (the elastic encoder's idle)
        self.reasoning_loop_recovery: bool | str = False
        # the loop guard (serve/loop_guard.py; XESTRATA_LOOP_GUARD=0 / "loop_guard": false: off) and what it did since
        # the start (the JSON /metrics and its Prometheus form)
        self.loop_guard = True
        self.loop_guard_counts = {"detected": 0, "penalised": 0, "thinking_closed": 0, "stopped": 0}
        # the script guard (serve/script_guard.py): the server's default ("script_guard" / XESTRATA_SCRIPT_GUARD; None:
        # off) and what it did since the start
        self.script_guard: dict | str | None = None
        self.script_guard_counts = {"requests": 0, "rewinds": 0, "passed": 0}
        self.script_guard_unsupported = False            # said once: this engine takes no logit_bias
        # context compression (serve/context_compress.py, BETA): opt-in deterministic tool-output compression
        self.context_compress: dict | str | None = None
        self.context_compress_counts = {"requests": 0, "compressed": 0, "chars_saved": 0, "errors": 0}
        self._cc_tok_cache: OrderedDict[str, int] = OrderedDict()
        self._cc_tok_cache_bytes = 0
        self._cc_tok_lock = threading.Lock()
        self.inkling = bool(getattr(template, "inkling", False))
        if self.inkling and engine is not None:
            setattr(engine, "inkling_engine", True)
        self.reasoning_budget_tokens = 0                 # #123: the config's default thinking budget (0: none)
        self.reasoning_budget_configured = False
        try:
            env_budget = (envvars.get("INKLING_THINKING_BUDGET") or "").strip()
            self.inkling_thinking_budget: int | None = max(0, int(env_budget)) if env_budget else None
        except ValueError:
            self.inkling_thinking_budget = None
        # #7133: hold Claude Code's default thinking budget (31999 on /v1/messages) to the Inkling level's default
        self.inkling_budget_cap = (envvars.get("INKLING_BUDGET_CAP") or "").strip().lower() not in (
            "0", "false", "no", "off",
        )
        self.inkling_budget_cap_said = False
        self.repeat_stop_tokens = REPEAT_STOP_TOKENS     # #606: one token this many times in a row ends a reply
        self.anthropic_think_unasked = False              # #278: "anthropic_thinking": "model" -> True
        # on unless the config's "tool_call_recovery" is false: tool calls in forms next to the template's
        self.tool_call_recovery = True
        self.normalize_tools = False
        # #4622: config "undeclared_tool_calls": "call" hands a call of an undeclared name to the client
        self.undeclared_tool_calls = "text"
        self.images: Any = None                           # serve/images.py's ImageModels when the config has "images"
        self.lora_jobs: Any = None                        # training jobs, recovered before serving requests
        self.translation: Any = None                      # Translation when the config has "translate"
        self.video_jobs: Any = None                       # serve/videos.py's VideoJobs, made at the first video request
        self.long_job: Any = None                         # a video job's state while it holds the image engine
        self.long_jobs: list = []                         # every video job's, one a card (videos.hold_long_job)
        self.restore_after_load = None                    # a session file an image job saved before it unloaded
        self.stop_ids = stop_token_ids(tokenizer)
        if hasattr(engine, "eos_ids"):
            engine.eos_ids = self.stop_ids
        # #567: a prompt re-encodes only what follows the last special token it shares with a recent prompt (the
        # same ids as a full encode: tools/strata_tokenizer.py PromptEncoder).  Tokenizers without resume points
        # encode in full.
        self.prompts = None
        if hasattr(tokenizer, "encode_marked") and hasattr(tokenizer, "max_special_len"):
            from strata_tokenizer import PromptEncoder
            # one kept prompt per conversation the engine's cache can hold (--conversation-cache-slots), at most
            # PROMPT_KEEP_MAX (the slots' default, 9999, leaves the count to the engine's RAM budget; a kept prompt
            # is its token list, which grows with the conversation); the encoder's own default without the setting
            slots = conversation_slots(engine)
            self.prompts = PromptEncoder(tokenizer, keep=min(slots, PROMPT_KEEP_MAX)) \
                if slots is not None and slots > 0 else PromptEncoder(tokenizer)

    # #28: the running server (main) sets it: a request's image URLs are fetched only from public addresses
    public_urls = False

    def download(self, url: str) -> bytes:
        """A request's image URL (the chat's pictures, a tool's, an edit's references): Vision.download_public on a
        running server, else Vision.download."""
        return Vision.download_public(url) if self.public_urls else Vision.download(url)

    def _totals_view(self) -> dict[str, Any]:
        """Copy of lifetime totals, enriched with equivalent API cost when pricing rates are configured."""
        out = dict(self.totals)
        if self.cost_rates is not None:
            totals_api.totals_with_cost(out, *self.cost_rates)
        return out

    def load_totals(self, path: str | None) -> None:
        """Bind a persistence file and merge any saved lifetime totals into this server's counters."""
        self.totals_path = path
        if not path:
            return
        saved = totals_api.totals_load_file(path)
        if saved:
            with self.status_lock:
                totals_api.totals_add_saved(self.totals, saved)

    def _save_totals(self, snapshot: dict[str, Any] | None = None) -> None:
        """Persist lifetime totals atomically when a totals file is configured."""
        path = self.totals_path
        if not path:
            return
        if snapshot is None:
            with self.status_lock:
                snapshot = self._totals_view()
        elif self.cost_rates is not None:
            snapshot = dict(snapshot)
            totals_api.totals_with_cost(snapshot, *self.cost_rates)
        with self._totals_write_lock:
            try:
                totals_api.totals_write_file(path, snapshot)
            except OSError as e:
                if not self._totals_warned:
                    self._totals_warned = True
                    print(f"[xestrata] warning: could not save totals to {path}: {e}", flush=True)

    def reset_totals(self) -> str | None:
        """Rotate the totals file to ``.prev.json`` and start a fresh costing window."""
        with self.status_lock:
            prev = totals_api.totals_reset_file(self.totals_path)
            self.totals = {
                "since": time.time(), "requests": 0, "prompt_tokens": 0, "reused": 0, "output_tokens": 0,
                "prompt_ms": 0.0, "decode_ms": 0.0, "drafts_offered": 0, "drafts_accepted": 0,
            }
            snap = self._totals_view()
        self._save_totals(snap)
        return str(prev) if prev is not None else None

    def loaded(self) -> bool:
        return not hasattr(self.engine, "alive") or self.engine.alive()

    def slot_action(self, slot: str, action: str, filename) -> tuple[int, dict]:
        """llama-server's POST /slots/{id}?action=save|restore {"filename": ...}: the conversation the engine holds,
        to or from a file in slot_save_path.  -> (HTTP status, body)."""
        def error(code, message):
            return code, {"error": {"code": code, "message": message,
                                    "type": "invalid_request_error" if code < 500 else "server_error"}}
        if not self.slot_save_path or not hasattr(self.engine, "session_file"):
            return error(501, "slot save/restore is disabled (start the server with --slot-save-path DIR)")
        if getattr(self.engine, "batch", 0):
            # #465 parallel requests do not hold the FIFO and share the engine's control lines: a session file
            # could interleave with a request being admitted, so the two are not combined (the engine refuses too)
            return error(501, "slot save/restore is not available with parallel requests (\"parallel\" / --batch)")
        if slot != "0":
            return error(400, "this server has one slot: 0")
        if action not in ("save", "restore"):
            return error(400, "action must be save or restore")
        why = slot_filename_problem(filename)
        if why:
            return error(400, f"filename {why}")
        path = os.path.join(self.slot_save_path, filename)
        if action == "restore":
            try:
                os.lstat(path)                              # the engine opens it without following a link
            except OSError:
                return error(404, f"no saved session named {filename}")
        self.last_request_at = time.time()                  # the idle unload counts this as activity
        with self.status_lock:
            self.status["queued"] += 1
        waiting = True
        try:
            with self.fifo:
                with self.status_lock:
                    self.status["queued"] -= 1
                waiting = False
                if not self.loaded():
                    return error(503, "the model is not loaded")
                with self.status_lock:
                    self.status.update(busy=True, phase="saving the session" if action == "save"
                                       else "restoring a session", started=time.time(), first_token=None,
                                       prompt_tokens=None, generated=None, max_tokens=None)
                try:
                    if action == 'save' and getattr(self.engine, 'session_save_reclaim', False):
                        from serve.session_save_retry import session_file
                        r = session_file(self, action, path, SessionRefused)
                    else:
                        r = self.engine.session_file(action, path)
                except SessionRefused as e:
                    body = error(e.status, str(e))
                    body[1]["error"]["kind"] = e.kind
                    if e.published:
                        body[1]["error"]["published"] = True
                    return body
                except ValueError as e:                     # the request itself (an invalid command)
                    return error(400, str(e))
                finally:
                    with self.status_lock:
                        self.status["busy"] = False
                    self.last_request_at = time.time()
        finally:
            if waiting:                                     # never reached the FIFO (an exception while waiting)
                with self.status_lock:
                    self.status["queued"] -= 1
        if action == "save":
            return 200, {"id_slot": 0, "filename": filename, "n_saved": r["tokens"], "n_written": r["bytes"],
                         "timings": {"save_ms": r["ms"]}}
        return 200, {"id_slot": 0, "filename": filename, "n_restored": r["tokens"], "n_read": r["bytes"],
                     "timings": {"restore_ms": r["ms"]}}

    def set_aliases(self, aliases) -> None:
        """#297: the config's `aliases` - a list of names (or one comma-separated string), like llama-server's --alias.
        ValueError for anything else."""
        if aliases is None:
            aliases = []
        if isinstance(aliases, str):
            aliases = aliases.split(",")
        if not isinstance(aliases, list) or not all(isinstance(x, str) for x in aliases):
            raise ValueError(f"aliases={aliases!r}: expected a list of model names")
        names = []
        for x in (x.strip() for x in aliases):
            if x and x != self.model and x not in names:
                names.append(x)
        self.aliases = names

    def model_names(self) -> list[str]:
        return [self.model, *self.aliases]

    def model_for(self, req) -> str:
        """The name to answer with: the request's own when it is the model's name or an alias (#297), else the model's.
        Other names are still served, as before."""
        asked = req.get("model") if isinstance(req, dict) else None
        return asked if isinstance(asked, str) and asked in self.aliases else self.model

    def reported_ctx(self) -> int:
        """The context the endpoints report (/v1/status, /v1/models, /props, /health, /slots, /metrics): the engine's,
        or the last one it reported while it restarts (max_context is 0 until READY, and a client that sizes its
        prompt from it would send nothing, #351).  Reporting only: requests are checked in prepare()."""
        return int(getattr(self.engine, "max_context", 0) or getattr(self.engine, "known_ctx", 0) or 0)

    def output_cap(self) -> int:
        """The answer token cap published on /v1/models (PR #6703)."""
        cap = int(self.shared.get("max_tokens") or 0)
        return cap if cap > 0 else self.reported_ctx()

    def has_vision(self) -> bool:
        """Whether this server can read images: separate vision encoder or in-process engine reporting images=1."""
        return self.vision is not None or str((getattr(self.engine, "info", None) or {}).get("images")) == "1"

    tokenizer_dir: str | None = None     # the model's tokenizer folder (main): the engine's grammars read it

    def attach_grammar(self, req: dict, grammar) -> bool:
        """`grammar` (structured.answer_grammar / tool_grammar) into the request, for an engine that constrains its
        decoding (INFO grammar=1: not with --batch-groups above 1).  STRATA_GRAMMAR=0 keeps
        every reply unconstrained (checked after it, as before).  -> whether it was attached."""
        info = getattr(self.engine, "info", None) or {}
        if grammar is None or str(info.get("grammar")) != "1" or not self.tokenizer_dir or \
                envvars.get("GRAMMAR") == "0":
            return False
        req["strata_grammar"] = {**grammar, "vocab": self.tokenizer_dir, "prefix": ""}
        return True

    def check_strict(self, req: dict, tools, strict: set) -> None:
        """The request's strict tools (`strict`: constrained_tools' names) have their calls checked against their
        parameters before they are sent (structured.checked_calls, in run), whether or not a grammar wrote them."""
        schemas = strict_schemas(tools, strict)
        if schemas:
            req["strata_strict_tools"] = schemas

    def inkling_default_budget(self, effort) -> int:
        """Inkling's default thinking budget at a level (XESTRATA_INKLING_THINKING_BUDGET / inkling_thinking_budget,
        else INKLING_BUDGET_BY_EFFORT)."""
        if self.inkling_thinking_budget is not None:
            return self.inkling_thinking_budget
        word = effort if isinstance(effort, str) and effort in INKLING_BUDGET_BY_EFFORT else None
        if word is None and effort is not None:
            try:
                x = float(effort)
                word = next(k for k, v in inkling_dialect.EFFORT_LEVEL.items() if v >= x)
            except (TypeError, ValueError, StopIteration):
                word = None
        return INKLING_BUDGET_BY_EFFORT.get(word or inkling_dialect.normalize_effort(None),
                                            INKLING_BUDGET_BY_EFFORT["low"])

    def reasoning_budget(self, req, announce: bool = False) -> int | None:
        """#123: the most tokens this request may think, or None: the request's `reasoning_budget_tokens` (or aliases
        `thinking_token_budget`, `thinking_budget`, `thinking_budget_tokens`), else the config's (or Inkling's level
        default).  0 (or less) means no budget, so a request can turn a configured one off."""
        req = req if isinstance(req, dict) else {}
        value = req.get("reasoning_budget_tokens")
        for alias in ("thinking_token_budget", "thinking_budget", "thinking_budget_tokens"):
            if value is None:                                # a null does not hide the other names
                value = req.get(alias)
        from_client = value is not None
        if value is None:
            value = self.reasoning_budget_tokens
            if (not value and not getattr(self, "reasoning_budget_configured", False)
                    and getattr(self, "inkling", False)):
                value = self.inkling_default_budget(req.get("xestrata_effort"))
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"reasoning_budget_tokens={value!r}: expected a whole number of tokens (0: no budget)")
        if (from_client and value > 0 and req.get("xestrata_default_thinking_budget") is True
                and getattr(self, "inkling", False) and getattr(self, "inkling_budget_cap", True)):
            # #7133 (option B): hold only Claude Code's default thinking budget (31999 on /v1/messages) to the
            # level's default; every other budget a client sends goes through as asked.
            cap = self.inkling_default_budget(req.get("xestrata_effort"))
            if cap and value > cap:
                if announce and not self.inkling_budget_cap_said:
                    self.inkling_budget_cap_said = True
                    print(f"[xestrata] the client's default thinking budget of {value} tokens is held to {cap} for "
                          "Inkling at this level (inkling_budget_cap false in the run config, or "
                          "XESTRATA_INKLING_BUDGET_CAP=0, keeps the full budget)", flush=True)
                value = cap
        return value if value > 0 else None

    def _vision_down(self) -> bool:
        """The encoder should run and does not (the engine's load starts it again).  An elastic encoder is down
        between pictures by design: it starts in the image turn (_vision_up), not with the engine."""
        return (self.vision is not None and hasattr(self.vision, "alive") and not self.vision.alive()
                and not getattr(self.vision, "elastic", False))

    def _engine_reserve(self) -> int | None:
        """The VRAM the engine keeps free for other programs outside an elastic encoder's turn: the last POST /v1/vram
        reserve, or 0 when none was asked (the cache grows back to its full size; None would leave the reserve the
        engine started with, a segment or more below the size it had)."""
        return self.vram_reserve if self.vram_reserve_asked else 0

    def _vision_up(self):
        """The image turn's start for an elastic encoder that is not running (the caller holds self.fifo): the expert
        cache first keeps the encoder's elastic_mib of VRAM free on top of the reserve, then the encoder starts (load
        and warm-up, a few seconds).  If the cache cannot shrink (an engine without --vram-elastic, the resident low-RAM
        mode) the encoder starts anyway, as a non-elastic one would."""
        v = self.vision
        if not getattr(v, "elastic", False) or v.alive():
            return
        if str((getattr(self.engine, "info", None) or {}).get("vram_elastic")) in ("0", "False") and self.loaded():
            # the engine cannot give VRAM back (a runtime that keeps an unmapped segment's VRAM: ROCm 7.x's HIP): the
            # encoder starts before the model from now on, as a non-elastic one does, the model loaded again once
            print("[xestrata] images: the expert cache cannot give VRAM back on this GPU's runtime, so the image "
                  "encoder starts before the model from now on (the model loads again once)", flush=True)
            v.elastic = False
            if getattr(self.engine, "kept_arena", None) is not None:
                self.engine.unload(keep_arena=True)
            else:
                self.engine.unload()
            self.ensure_loaded()
            return
        if hasattr(self.engine, "vram") and self.loaded():
            try:
                out = self.engine.vram((self._engine_reserve() or 0) + v.elastic_mib)
                self.vision_held = True
                print(f"[xestrata] images: the expert cache keeps {v.elastic_mib} MiB free for the image encoder "
                      f"({out.get('expert_cache_mib')} of {out.get('expert_cache_full_mib')} MiB left)", flush=True)
            except ValueError as e:
                # upstream 79dc46376: the cache could not make room, so the reader goes into the VRAM that is free; when
                # that is under what it needs and a CPU reader exists, the CPU reads this picture instead of a start
                # that would fail (the cache keeps its room)
                free = self.free_vram_mib()
                need = min(v.elastic_mib, getattr(v, "reader_needs_mib", READER_NEEDS_MIB))
                if free is not None and free < need and v.use_cpu():
                    print(f"[xestrata] images: the expert cache cannot make room ({e}) and only {free} MiB of VRAM is "
                          f"free (the image encoder needs about {need}): this picture is read on the CPU", flush=True)
                else:
                    print(f"[xestrata] images: the expert cache did not make room for the image encoder ({e}); "
                          "starting it anyway", flush=True)
        if self.vision_held:
            time.sleep(0.2)          # the driver's free-VRAM counter shows the cache's release a moment later
        free0, t0 = self.free_vram_mib(), time.time()
        try:
            v.restart()
        except Exception as e:      # a 503 as for a non-elastic encoder at a load, not a dropped connection (#2435)
            raise EngineDied(f"the image encoder failed to start: {e}") from e
        free1 = self.free_vram_mib()
        on_cpu = getattr(v, "on_cpu", False)
        took = f", {free0 - free1} MiB of VRAM" if free0 is not None and free1 is not None else ""
        print(f"[xestrata] images: the image encoder started in {time.time() - t0:.1f} s"
              f"{', on the CPU' if on_cpu else took}", flush=True)
        if on_cpu and self.vision_held and hasattr(self.engine, "vram") and self.loaded():
            # the CPU reader needs no VRAM: the cache takes back what it made room for (upstream 9f0794e99)
            try:
                self.engine.vram(self._engine_reserve())
            except ValueError as e:
                print(f"[xestrata] images: the expert cache did not grow back ({e})", flush=True)
            self.vision_held = False
        self._ledger_vision()

    def _ledger_vision(self) -> None:
        """An elastic encoder started on the text engine's card: its elastic_mib entered in the card's VRAM ledger
        (serve/vram_ledger.py) under its pid, until it stops; the expert cache's give-back for it is the cache's entry
        (StrataEngine._ledger_cache)."""
        v, key = self.vision, getattr(self.engine, "ledger_key", None)
        if v is None or not key or v.proc is None or "--gpu" not in [str(a) for a in v.spawn[0]]:
            return
        args, proc = [str(a) for a in v.spawn[0]], v.proc
        pci = args[args.index("--gpu-pci") + 1].lower() if "--gpu-pci" in args[:-1] else ""
        if pci and pci != str(getattr(self, "gpu_pci", "") or "").lower():
            return                                       # a card of its own
        with contextlib.suppress(OSError):
            vram_ledger.Ledger(key).hold("vision", v.elastic_mib, proc.pid, exact=False)

    def _vision_release_immediately(self) -> bool:
        """Whether an elastic image encoder stops synchronously right after encoding (elastic_idle_s == 0)."""
        v = self.vision
        if v is None or not getattr(v, "elastic", False):
            return False
        idle_s = getattr(v, "elastic_idle_s", None)
        return isinstance(idle_s, (int, float)) and not isinstance(idle_s, bool) and idle_s <= 0

    def _vision_release_locked(self, reason: str | None = None) -> bool:
        """Stop an elastic encoder and give its VRAM back to the expert cache (the caller holds self.fifo)."""
        v = self.vision
        if v is None or not getattr(v, "elastic", False) or not (self.vision_held or v.alive()):
            return False
        v.unload()
        back = ""
        if self.vision_held and hasattr(self.engine, "vram") and self.loaded():
            try:
                out = self.engine.vram(self._engine_reserve())
                back = (f"; the expert cache took its VRAM back ({out.get('expert_cache_mib')} of "
                        f"{out.get('expert_cache_full_mib')} MiB)")
            except ValueError as e:
                back = f"; the expert cache did not grow back ({e})"
        # also when the cache never made room (a layer split, an engine without --vram-elastic): the stop happened
        why = reason or f"after {v.elastic_idle_s:g} s without a picture"
        print(f"[xestrata] images: the image encoder stopped {why}{back}", flush=True)
        self.vision_held = False
        return True

    def _vision_release_if_immediate(self) -> None:
        """Release an immediate-stop elastic encoder if still running or holding VRAM."""
        v = self.vision
        if (self._vision_release_immediately() and v is not None
                and (self.vision_held or (hasattr(v, "alive") and v.alive()))):
            with self.fifo:
                self._vision_release_locked("right after encoding")

    def _vision_idle_down(self, force: bool = False) -> str:
        """An elastic encoder idle for elastic_idle_s (or force) stops, and the expert cache takes its VRAM back:
        "down", "busy" (a request holds the turn, or a picture came more recently) or "nothing" (not elastic or not
        holding anything)."""
        v = self.vision
        if v is None or not getattr(v, "elastic", False) or not (self.vision_held or v.alive()):
            return "nothing"
        if not force and time.time() - self.last_image_at < v.elastic_idle_s:
            return "busy"
        if not self.fifo.acquire(blocking=False):
            return "busy"
        try:
            return "down" if self._vision_release_locked() else "nothing"
        finally:
            self.fifo.release()

    def start_vision_idle(self):
        v = self.vision
        if not getattr(v, "elastic", False):
            return
        if v.elastic_idle_s <= 0:
            print(f"[xestrata] images: the image encoder starts with a picture and stops right after encoding; "
                  f"while it runs the expert cache keeps {v.elastic_mib} MiB free for it", flush=True)
            return
        print(f"[xestrata] images: the image encoder starts with the first picture and stops after "
              f"{v.elastic_idle_s:g} s without one; while it runs the expert cache keeps {v.elastic_mib} MiB free "
              "for it", flush=True)

        def check():
            try:
                self._vision_idle_down()
            except Exception as e:                     # tried again at the next turn
                print(f"[xestrata] images: stopping the idle image encoder: {e}", flush=True)
        idle_watch.watch.add(max(1.0, min(30.0, v.elastic_idle_s / 4)), check, repeat=True)

    def free_vram_mib(self) -> int | None:
        """Free VRAM on the engine's GPU (an Intel card by PCI address, read through Level Zero's sysman);
        None when it can't be read (then nothing is refused)."""
        try:
            from serve.telemetry import free_vram_mib
            return free_vram_mib(getattr(self, "gpu_pci", None))
        except Exception:
            return None

    CRASH_LOOP_MAX = 3           # deaths of the engine within CRASH_LOOP_WINDOW_S: stop restarting for a while (#6896)
    CRASH_LOOP_WINDOW_S = 600.0
    LAYER0_WORDS = ("layer 0 never rang", "operation not supported on global/shared address space")

    def _engine_last_words(self) -> str:
        """The last error line the engine left: its own ERR line, else the end of its log; '' when there is none."""
        eng = self.engine
        why = str(getattr(eng, "last_err", None) or "").strip()
        if not why:
            log = getattr(eng, "log_path", None)
            if log:
                try:
                    with open(log, "rb") as f:
                        f.seek(0, 2)
                        f.seek(max(0, f.tell() - 4096))
                        why = f.read().decode("utf-8", "replace").strip()
                except (OSError, TypeError, ValueError):
                    why = ""
        lines = [x.strip() for x in why.splitlines() if x.strip()]
        return lines[-1][:300] if lines else ""

    def _crash_loop_text(self, count: int, why: str) -> str:
        eng = self.engine
        log = getattr(eng, "log_path", None)
        window = f"{self.CRASH_LOOP_WINDOW_S / 60:g} minutes"
        text = (f"The engine stopped {count} times in {window}, so it is not started again for now (restarting does "
                f"not help when the same fault repeats). The last thing it said: {why or 'nothing (see the log)'}. ")
        if log:
            text += f"Its log: {log}. "
        seen = why
        if log:
            try:
                with open(log, "rb") as f:
                    f.seek(0, 2)
                    f.seek(max(0, f.tell() - 16384))
                    seen += " " + f.read().decode("utf-8", "replace")
            except (OSError, TypeError, ValueError):
                pass
        if any(w in seen for w in self.LAYER0_WORDS):
            text += ('Put XESTRATA_HC_Q8_TC=0 and XESTRATA_HC_Q8_BF16TC=0 in the model run config "env" and start '
                     "the model again. ")
        text += f"A request after {window} tries again; restarting the model from XeStrata does too."
        return text

    def _note_crash_loop(self, code) -> None:
        """#6896: stop restarting an engine process that keeps dying (missing binary with pid None is left alone)."""
        pid = getattr(getattr(self.engine, "proc", None), "pid", None)
        seen = self.__dict__.setdefault("_crash_pids", set())
        times = self.__dict__.setdefault("_crash_times", [])
        now = time.time()
        times[:] = [t for t in times if now - t < self.CRASH_LOOP_WINDOW_S]
        if pid is None:
            return
        if pid not in seen:
            seen.add(pid)
            times.append(now)
        if len(times) >= self.CRASH_LOOP_MAX:
            why = self._engine_last_words()
            print(f"[xestrata] the engine stopped {len(times)} times in {self.CRASH_LOOP_WINDOW_S / 60:g} minutes "
                  f"({exit_text(code)}); not starting it again for now. The last thing it said: {why or 'nothing'}",
                  flush=True)
            raise EngineDied(self._crash_loop_text(len(times), why))

    def ensure_loaded(self):
        """Start the engine if it is not running (unloaded, or it died - issue #27), after the before_load hook and
        the free-VRAM check.  The caller holds self.fifo."""
        ds = getattr(self, "deep_sleep", None)
        if ds is not None and ds.is_asleep():
            ds.before_request(hold_fifo=True)
        if self.loaded() and not self._vision_down():
            return
        if self.images is not None and hasattr(self.images, "give_back"):
            self.images.give_back()                  # an image engine kept warm holds the VRAM the model needs
        hook_failed = None
        if self.before_load:
            cmd = self.before_load
            print(f"[xestrata] before loading: {cmd if isinstance(cmd, str) else ' '.join(map(str, cmd))}", flush=True)
            why, reason = None, ""
            try:
                r = subprocess.run(cmd, shell=isinstance(cmd, str), timeout=self.before_load_timeout_s,
                                   stdin=subprocess.DEVNULL, capture_output=True)
                hook_echo(r.stdout)
                hook_echo(r.stderr, sys.stderr)
                if r.returncode != 0:
                    why = f"it exited with code {r.returncode}"
                    reason = hook_reason(r.stdout, stderr=r.stderr)
            except subprocess.TimeoutExpired as e:
                hook_echo(e.output)
                hook_echo(e.stderr, sys.stderr)
                why = f"it did not finish in {self.before_load_timeout_s:g} s (before_load_timeout_s)"
            except (OSError, subprocess.SubprocessError) as e:
                why = f"it could not run ({e})"
            if why is not None:
                # #1997: a failing hook (e.g. the other server's /unload that is still busy) may mean the GPU was not
                # given back.  A peer that is simply not running also makes `curl` fail (exit 7), so the exit code alone
                # does not refuse: the card's free VRAM decides (min_free_vram_mib, checked just below); "strict" always
                # refuses, "ignore" always loads.
                if self.before_load_strict and not self.before_load_ignore_failure:
                    print(f"[xestrata] the before_load command failed ({why}); the model stays unloaded and this "
                          "request is answered 503 - try again (before_load_strict)", flush=True)
                    raise GpuBusy(reason or f"the before_load command failed ({why}): the GPU was not given back, "
                                            "so the model was not loaded; try again in a moment", retry_after=15)
                hook_failed = why
                if self.before_load_ignore_failure or not self.min_free_vram_mib:
                    print(f"[xestrata] the before_load command failed ({why}); loading anyway"
                          + ("" if self.before_load_ignore_failure else
                             " (set min_free_vram_mib to have the free VRAM checked, or before_load_strict to refuse)"),
                          flush=True)
                else:
                    print(f"[xestrata] the before_load command failed ({why}); checking the free VRAM", flush=True)
        if self.min_free_vram_mib and not (hook_failed and self.before_load_ignore_failure):
            free = self.free_vram_mib()
            deadline = time.time() + self.vram_free_wait_s   # memory another process just gave back can take a moment
            while free is not None and free < self.min_free_vram_mib and time.time() < deadline:
                time.sleep(0.5)
                free = self.free_vram_mib()
            if free is not None and free < self.min_free_vram_mib:
                if hook_failed and not self.before_load_ignore_failure:
                    print(f"[xestrata] the before_load command failed ({hook_failed}) and only {free} MiB of VRAM is "
                          f"free (the model needs {self.min_free_vram_mib}): not loading; 503", flush=True)
                raise GpuBusy(f"the GPU is in use by another program: {free} MiB of VRAM free, the model needs "
                              f"{self.min_free_vram_mib} (min_free_vram_mib) - it stays unloaded until that is free"
                              + (f"; the before_load command failed ({hook_failed})" if hook_failed else ""),
                              retry_after=15)
            if hook_failed and not self.before_load_ignore_failure:
                print(f"[xestrata] the before_load command failed ({hook_failed}), but {free} MiB of VRAM is free: "
                      "loading", flush=True)
        vision_started = False
        if self._vision_down():                         # first, as at a start: a GPU encoder takes its VRAM before
            print("[xestrata] starting the vision encoder ...", flush=True)   # the engine sizes its cache
            try:
                self.vision.restart()
            except Exception as e:
                raise EngineDied(f"the vision encoder failed to start: {e}") from e
            vision_started = True
        if self.loaded():
            return
        if getattr(self.engine, "unloaded", False):
            print("[xestrata] loading the model again (it was unloaded) ...", flush=True)
        else:
            code = self.engine.exit_code() if hasattr(self.engine, "exit_code") else None
            if code == EXIT_GPU_FATAL:
                why = self._engine_last_words()
                print(f"[xestrata] the engine stopped with an unrecoverable GPU fault (exit code {code}); "
                      f"halting automatic restarts until reboot or --clear-hang. Last log: {why or 'none'}",
                      flush=True)
                raise EngineDied("The engine stopped with an unrecoverable GPU fault / device-lost (exit code 4); "
                                 "automatic restarts are halted to protect the system. Reboot (or run with "
                                 "--clear-hang after verifying GPU health) before retrying.")
            self._note_crash_loop(code)
            print(f"[xestrata] the engine had stopped ({exit_text(code)}); starting it again "
                  "(a minute or two) ...", flush=True)
        # what the web app's chat says while a request waits for it (/metrics live.loading): after an image job
        # (restore_after_load) the model comes back with the conversation it had
        with self.status_lock:
            self.status["loading"] = "after_image" if self.restore_after_load else "again"
        try:
            try:
                self.engine.restart()
            except Exception as e:
                if vision_started:
                    self.vision.unload()
                # the program could not be started at all (missing, not executable, or blocked by Windows - #735):
                # the request path answers EngineDied with a 503, but takes a bare OSError for a client that went
                # away (#2496)
                if isinstance(e, OSError):
                    raise EngineDied(f"the engine could not be started: {e}") from e
                raise
            print("[xestrata] the engine is running again", flush=True)
            if self.restore_after_load:                  # an image job unloaded it: its conversation comes back
                images_api.restore_session(self)
        finally:
            with self.status_lock:
                self.status.pop("loading", None)
        if self.vram_reserve is not None and hasattr(self.engine, "vram"):   # #533: the reserve asked for last
            try:
                self.engine.vram(self.vram_reserve)
            except (ValueError, EngineDied) as e:
                print(f"[xestrata] the VRAM reserve ({self.vram_reserve} MiB) was not applied: {e}", flush=True)

    vram_wait_s = 300.0                                  # #533: how long POST /v1/vram waits for a running request

    def vram(self, reserve_mib: int | None) -> dict:
        """#533, POST /v1/vram: keep `reserve_mib` of VRAM free for other programs (None: the reserve the engine
        started with), applied between requests - a request that is running finishes first (up to vram_wait_s).
        Only an engine started with --vram-elastic (vram_elastic_on) can do it; it never resizes
        on its own.  An unloaded engine applies it when it loads.  -> {"status": ..., and the engine's figures}."""
        if not hasattr(self.engine, "vram"):
            raise ValueError("this engine cannot resize its VRAM use")
        if not self.fifo.acquire(timeout=self.vram_wait_s):
            raise ModelBusy("a request is still running; try again when it has finished")
        # parallel requests do not hold the fifo: the engine's control lines (a prompt being admitted) are taken too,
        # and the engine refuses a resize while a slot decodes
        ctl = getattr(self.engine, "ctl", None) if getattr(self.engine, "batch", 0) else None
        if ctl is not None and not ctl.acquire(timeout=self.vram_wait_s):
            self.fifo.release()
            raise ModelBusy("a request is still running; try again when it has finished")
        try:
            if not self.loaded():
                self.vram_reserve, self.vram_reserve_asked = reserve_mib, True
                return {"status": "not loaded", "reserve_mib": reserve_mib,
                        "note": "applied when the model loads"}
            # an elastic encoder that runs keeps its VRAM on top of the asked reserve
            held = self.vision.elastic_mib if self.vision_held and self.vision is not None else None
            out = self.engine.vram((reserve_mib or 0) + held if held is not None else reserve_mib)
            self.vram_reserve, self.vram_reserve_asked = reserve_mib, True
            print(f"[xestrata] VRAM: {out.get('vram_free_mib')} MiB free, expert cache {out.get('expert_cache_mib')} "
                  f"of {out.get('expert_cache_full_mib')} MiB ({out.get('expert_slots')} experts)", flush=True)
            return {"status": "ok", **out}
        finally:
            if ctl is not None:
                ctl.release()
            self.fifo.release()

    def _say_died(self, e: Exception) -> None:
        """The server window's line for an engine that died (or was ended, #481) in the middle of a request; the web
        app shows it too (issue #10: engine_failure in /metrics and /v1/status)."""
        note = self.engine.death_note() if hasattr(self.engine, "death_note") else ""
        log = getattr(self.engine, "log_path", None)
        self.engine_failure = {"at": int(time.time()), "message": f"{e}. {note}".strip(), "log": log}
        print(f"[xestrata] {e}. {note} The next request starts the engine again."
              f"{' Its log: ' + log if log else ''}", flush=True)

    def load(self):
        """POST /load and every generation request: start the engine now if it is unloaded (raises GpuBusy)."""
        # a request is on its way: the idle thread must not unload between this and the request's own start
        self.last_request_at = time.time()
        job = self.long_job
        if job is not None and job.get("policy") == "unload":   # a video job's GPU, the engine unloaded for it
            left = images_api.long_job_left(self)
            raise GpuBusy(f"a video job has the GPU for about {left} s more (the model made way for it): ask again "
                          "then", retry_after=left)
        ds = getattr(self, "deep_sleep", None)
        if ds is not None and ds.is_asleep():
            ds.before_request(hold_fifo=False)
        if self.loaded() and not self._vision_down():
            return
        trace = getattr(self.request_trace, "record", None)
        waiting = time.perf_counter()
        # #1603: waiting for the fifo to start the engine is queued, not nothing
        with self.status_lock:
            self.status["queued"] += 1
        counted = True
        try:
            with self.fifo:
                with self.status_lock:
                    self.status["queued"] -= 1
                counted = False
                loading = time.perf_counter()
                if trace is not None:
                    with self.status_lock:
                        trace["queue_s"] += round(loading - waiting, 3)
                        trace["state"] = "loading"
                try:
                    try:
                        self.ensure_loaded()
                    except images_api.LongJobBusy as e:
                        raise GpuBusy(str(e), retry_after=e.retry_after) from e
                finally:
                    if trace is not None:
                        with self.status_lock:
                            trace["load_s"] += round(time.perf_counter() - loading, 3)
                            trace["state"] = "queued"
        finally:
            if counted:
                with self.status_lock:
                    self.status["queued"] -= 1

    UNLOAD_WAIT_S = 300.0       # #1997: POST /unload?wait=1 waits this long for the running turn (wait=<s> to choose)

    def unload_waiting(self, wait_s: float) -> str:
        """#1997: unload(), but a running or queued request is waited for (up to wait_s) instead of answering "busy":
        a peer server that needs this GPU can then free the card on the server's terms.  "busy" after wait_s."""
        deadline = time.monotonic() + max(0.0, wait_s)
        while True:
            r = self.unload()
            if r != "busy" or time.monotonic() >= deadline:
                return r
            time.sleep(0.25)

    def unload(self, idle_for: float | None = None) -> str:
        """Stop the engine between requests: "unloaded", "not loaded", "busy" (a request is running or waiting, or
        with idle_for: one ran more recently than that) or "unsupported"."""
        if not hasattr(self.engine, "unload"):
            return "unsupported"
        if not self.fifo.acquire(blocking=False):
            return "busy"
        try:
            if not self.loaded():
                if getattr(self, "deep_sleep", None) is not None:
                    self.deep_sleep.on_unload()
                return "not loaded"
            with self.status_lock:
                if self.status.get("busy") or self.status.get("queued"):
                    return "busy"
            if idle_for is not None and time.time() - (self.last_request_at or self.started_at) < idle_for:
                return "busy"
            self.engine.unload()
            if self.vision is not None and hasattr(self.vision, "unload"):
                self.vision.unload()
            self.vision_held = False
            if getattr(self, "deep_sleep", None) is not None:
                self.deep_sleep.on_unload()
            print(f"[xestrata] model unloaded{f' after {idle_for:.0f} s idle' if idle_for else ''}; "
                  "the next request loads it again", flush=True)
            return "unloaded"
        finally:
            self.fifo.release()

    def start_idle_unload(self):
        if not self.idle_unload_s or not hasattr(self.engine, "unload"):
            return
        print(f"[xestrata] the model unloads after {self.idle_unload_s} s without requests", flush=True)

        def check():
            try:
                self.unload(idle_for=self.idle_unload_s)
            except EngineStuck as e:                    # tried again at the next turn
                print(f"[xestrata] idle unload: {e}", flush=True)
        idle_watch.watch.add(max(1.0, min(30.0, self.idle_unload_s / 4)), check, repeat=True)

    def _keepwarm_token_ids(self) -> list[int]:
        try:
            ids = list(self.tok.encode("hi"))
            if ids:
                return ids[:1]
        except Exception:
            pass
        return [1]

    def _keepwarm_once(self) -> None:
        if (not self.keepwarm_s or self.draining or self.image_only or not self.loaded()
                or self.idle_unload_s or getattr(self.deep_sleep, "idle_sleep_s", 0)
                or getattr(self.deep_sleep, "asleep", False)):
            return
        with self.status_lock:
            if self.status.get("busy") or self.status.get("queued") or self.live_reqs:
                return
            last_act = max(self.last_request_at or self.started_at, self.keepwarm_stats.get("last_ok_ts") or 0.0)
        if time.time() - last_act < self.keepwarm_s:
            return
        if not self.fifo.acquire(blocking=False):
            return
        t0 = time.monotonic()
        try:
            if not self.loaded() or self.draining:
                return
            ids = self._keepwarm_token_ids()
            cancel = threading.Event()
            for _ in self.engine.generate(ids, 1, {"temperature": 0.0, KEEP_CKPT_KEY: True}, cancel):
                pass
            with self.status_lock:
                self.keepwarm_stats["count"] += 1
                self.keepwarm_stats["last_ok_ts"] = time.time()
                self.keepwarm_stats["last_ms"] = round((time.monotonic() - t0) * 1000.0, 1)
        except Exception:
            with self.status_lock:
                self.keepwarm_stats["failures"] += 1
        finally:
            self.fifo.release()

    def start_keepwarm(self) -> None:
        if not self.keepwarm_s or self.image_only:
            return
        if self.idle_unload_s or getattr(self.deep_sleep, "idle_sleep_s", 0):
            print("[xestrata] keepwarm skipped: idle_unload_s / idle_sleep_s is active", flush=True)
            return
        print(f"[xestrata] keepwarm: 1-token idle probe every {self.keepwarm_s:g} s", flush=True)
        idle_watch.watch.add(max(1.0, min(15.0, self.keepwarm_s / 4)), self._keepwarm_once, repeat=True)

    def set_shared(self, defaults) -> dict:
        """The Chat settings every client gets for what it leaves out; {} / None = clients use their own again."""
        self.shared = clean_shared_defaults(defaults)
        if self.shared_path:
            try:
                if self.shared:
                    Path(self.shared_path).write_text(json.dumps(self.shared, indent=1), encoding="utf-8")
                else:
                    Path(self.shared_path).unlink(missing_ok=True)
            except OSError as e:
                print(f"[xestrata] could not save the shared settings: {e}", flush=True)
        return self.shared

    def effort_default(self) -> str | None:
        """The thinking level of a request that names none: the Chat settings shared with apps first, then the config's
        "reasoning_effort" (#1641).  Every API reads it here (the Responses API did not: 0.1.44.1)."""
        return self.shared.get("reasoning_effort") or self.config_effort

    def with_shared(self, req: dict, api: str) -> dict:
        """The request with the shared thinking level and max tokens filled in where it has none of its own."""
        s = self.shared
        effort = self.effort_default()
        if not s and not effort:
            return req
        req = dict(req)
        if "max_tokens" in s and not req.get("max_tokens") and not req.get("max_completion_tokens"):
            req["max_tokens"] = s["max_tokens"]
        if effort:
            if api == "openai":
                ctk = req.get("chat_template_kwargs")
                ctk = ctk if isinstance(ctk, dict) else {}
                if req.get("reasoning_effort") in (None, "") and not req.get("reasoning") and \
                        "enable_thinking" not in ctk and "reasoning_effort" not in ctk and "reasoning" not in ctk:
                    req["reasoning_effort"] = effort
            elif not req.get("thinking") and not req.get("output_config"):
                if effort == "none":
                    req["thinking"] = {"type": "disabled"}
                else:
                    req["output_config"] = {"effort": effort}
        return req

    def start_telemetry(self):
        """The hardware sampler behind GET /metrics (serve/telemetry.py), recording this server's tok/s too."""
        if getattr(self, "telemetry", None) is None:
            from serve.telemetry import Telemetry
            cards = getattr(self, "gpu_roles", None) or gpu_roles({"split_pci": getattr(self, "split_pci", None)},
                                                                  getattr(self, "gpu_pci", None))
            # an image job's seconds on the text model's card are no tok/s: the speed history has a gap there, not
            # zeros; a job on a card of its own runs beside the chat, whose speed goes on
            self.telemetry = Telemetry(extra=lambda: {"tok_s": None if self._image_shares_text() else self._tok_s(),
                                                      "tok_s_mean": self._tok_s_mean(),
                                                      "prefill_tok_s_mean": self._prefill_tok_s_mean(),
                                                      "image_step_s": self._image_step_s()},
                                       gpus=cards)
            if getattr(self, "engine", None) is not None and hasattr(self.engine, "gpu_busy"):
                # #1317: the quick frozen-engine check does not end an engine whose GPU is busy (a long prompt chunk on
                # a slow card keeps the GPU at work while the host thread sleeps)
                self.engine.gpu_busy = lambda: (self.telemetry.snapshot()["now"].get("gpu_util") or 0) >= 10

    def _image_running(self) -> bool:
        return self.images is not None and self.images.live() is not None

    def image_gpu_mode(self) -> str:
        """Where the image jobs run beside the chat: "separate" (a card of their own: they run at the same time),
        "helper" (the text model's second card, its helper expert cache closed for each job: the chat goes on, on the
        first) or "shared" (the text model's card: they take turns); "" without images."""
        if self.images is None:
            return ""
        if getattr(self.images, "helper_card", ""):
            return "helper"
        return "separate" if getattr(self.images, "separate", False) else "shared"

    def _image_shares_text(self) -> bool:
        """An image job on the text model's card: the shared card's, or one on the text model's GPU lent to the images
        (images_api.place, use_text_gpu)."""
        live = self.images.live() if self.images is not None else None
        return live is not None and (self.image_gpu_mode() == "shared" or bool(live.get("on_text")))

    def _tok_s(self):
        """tok/s over the last RATE_WINDOW_S seconds.  Returns 0.0 while nothing is generating.  With parallel requests:
        the sum of theirs."""
        with self.status_lock:
            many = [(dict(st), list(rt)) for st, rt in self.live_reqs.values()]
        if many:
            return sum(self._rate_of(st, rt) for st, rt in many)
        with self.status_lock:
            s = dict(self.status)
            rate = list(self.rate)
        return self._rate_of(s, rate)

    @staticmethod
    def _rate_of(s, rate):
        if not s.get("busy") or not s.get("first_token"):
            return 0.0
        now = time.time()
        newest = rate[-1] if rate else None
        oldest = next(((t, g) for t, g in rate if now - t <= RATE_WINDOW_S), None)
        if newest and oldest and newest[0] - oldest[0] >= RATE_MIN_SPAN_S:
            return max(0.0, (newest[1] - oldest[1]) / (newest[0] - oldest[0]))
        return s["generated"] / max(RATE_MIN_SPAN_S, now - s["first_token"])

    def _tok_s_mean(self):
        """The whole-request mean since the first token (the old formula), kept so the two can be compared."""
        with self.status_lock:
            many = [dict(st) for st, _ in self.live_reqs.values()] or [dict(self.status)]
        return sum(s["generated"] / max(1e-6, time.time() - s["first_token"]) for s in many
                   if s.get("busy") and s.get("first_token"))

    def _image_step_s(self):
        """The running image job's seconds a step while it samples (the Monitor's speed on an image card's tab), else
        None: the history has a gap there, not zeros."""
        if not self._image_running():
            return None
        live = self.images.live()
        return live.get("step_s") if live and live.get("stage") == "sampling" else None

    def _prefill_tok_s_mean(self):
        """Engine-reported mean over newly read tokens, excluding the cached prefix."""
        with self.status_lock:
            reading = self.status.get("busy") and self.status.get("first_token") is None
        return getattr(self.engine, "prefill_tok_s_mean", None) if reading else 0.0

    def begin_request(self, path, req):
        """#332: a monitor record for this request, or None when the monitor is off (nothing is kept then)."""
        if not self.api_monitor:
            return None
        raw = json.dumps(req, ensure_ascii=False, indent=2)
        record = {"id": uuid.uuid4().hex[:12], "path": path, "model": req.get("model") or self.model,
                  "started_at": time.time(), "state": "queued", "stream": bool(req.get("stream")),
                  "response_format": (req.get("response_format") or {}).get("type")
                  if isinstance(req.get("response_format"), dict) else None,
                  "input": raw[:262144], "input_truncated": len(raw) > 262144,
                  "output": "", "reasoning": "", "output_truncated": False, "reasoning_truncated": False,
                  "queue_s": 0.0, "load_s": 0.0, "first_token_s": None,
                  "_clock": time.perf_counter()}
        with self.status_lock:
            self.api_requests.append(record)
        self.request_trace.record = record
        return record

    def debug_begin(self, path, req):
        """This request's debug chat log record (serve/debuglog.py), or None when the log is off.  It goes with the
        request on this thread (request_trace.debug): prepare() adds each prompt the engine reads to it, the tool
        loop each round, the handler the answer."""
        if self.debug_log is None:
            return None
        rec = {"id": uuid.uuid4().hex[:12], "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "path": path,
               "request": req, "prompts": [], "tools": [], "reasoning": "", "output": "", "tool_calls": {}}
        self.request_trace.debug = rec
        return rec

    def debug_end(self, rec) -> None:
        """The record written once (the reply's thread, or the handler when no answer started)."""
        if rec is not None and self.debug_log is not None and not rec.get("_written"):
            rec["_written"] = True
            rec["tool_calls"] = list(rec["tool_calls"].values())
            self.debug_log.request({k: v for k, v in rec.items() if not k.startswith("_")})

    def debug_prompt(self, ids, keys) -> None:
        """The prompt the engine reads, for the debug chat log: each picture's image tokens as one marker."""
        rec = getattr(self.request_trace, "debug", None)
        if rec is None:
            return
        try:
            pad = self.tok.encode(IMAGE_PAD, parse_special=True)[0]
            parts: list[str] = []
            run: list[int] = []
            k = 0
            i = 0
            while i < len(ids):
                if ids[i] == pad:
                    j = i
                    while j < len(ids) and ids[j] == pad:
                        j += 1
                    parts.append(self.tok.decode(run))
                    key = keys[k] if keys and k < len(keys) else "?"
                    parts.append(f"<|image_pad|>x{j - i} [picture {key}]")
                    run, k, i = [], k + 1, j
                else:
                    run.append(ids[i])
                    i += 1
            parts.append(self.tok.decode(run))
            rec["prompts"].append({"tokens": len(ids), "text": "".join(parts)})
        except Exception as e:  # noqa: BLE001 - the log must not fail a request
            rec["prompts"].append({"tokens": len(ids), "error": f"{type(e).__name__}: {e}"})

    @staticmethod
    def image_request_row(r: dict, detail: bool = False) -> dict:
        """One ended image job (serve/images.py ImageGen.end) as the API monitor's request row: its own model, id and
        endpoint beside the text requests', its state in their words.  The image bytes are not kept; the prompt and
        the stage timings are (detail)."""
        state = {"stop": "completed", "cancel": "cancelled"}.get(r.get("finish") or "", "error")
        row = {"kind": "image", "id": r.get("id"), "model": r.get("model"), "path": r.get("path"),
               "state": state, "started_at": r.get("time"), "wallclock_s": r.get("duration_s"),
               "stream": False, "http_status": 200 if state == "completed" else None,
               "size": r.get("size"), "n": r.get("n"), "steps": r.get("steps"), "refs": r.get("refs"),
               "edit": r.get("edit"), "error": {"message": r["error"]} if r.get("error") else None}
        return {**{k: v for k, v in r.items() if k != "error"}, **row} if detail else row

    def request_records(self, request_id=None):
        """The API monitor's requests: the text requests and every image model's jobs in one list, newest first,
        each row its own model's (no single "current model" frame)."""
        with self.status_lock:
            records = list(self.api_requests)
        images = self.images.recent() if self.images is not None else []
        if request_id:
            record = next((r for r in records if r["id"] == request_id), None)
            if record is not None:
                return {k: v for k, v in record.items() if not k.startswith("_")}
            row = next((r for r in images if r.get("id") == request_id), None)
            return None if row is None else self.image_request_row(row, detail=True)
        rows = [{k: v for k, v in r.items()
                 if k not in ("input", "output", "reasoning", "response") and not k.startswith("_")}
                | {"kind": "text", "wallclock_s": r.get("wallclock_s", round(time.perf_counter() - r["_clock"], 3))}
                for r in records]
        rows += [self.image_request_row(r) for r in images]
        rows.sort(key=lambda r: r.get("started_at") or 0, reverse=True)
        return rows

    def monitor_models(self) -> list[dict]:
        """The API monitor's model cards: every model this server serves, each its own state, request counts and
        errors - the text engine's model and each image model (its engine, its running job, its totals), so models
        running at the same time sit side by side instead of overwriting one frame."""
        with self.status_lock:
            s = dict(self.status)
            running = len(self.live_reqs)
            totals = self._totals_view()
        # an image job on the shared card holds the service's busy flag too; it is not the text model's request
        text_busy = bool(s.get("busy")) and s.get("phase") not in ("generating an image",
                                                                   "waiting for another server's image job")
        out = [{"kind": "text", "id": self.model, "aliases": list(self.aliases),
                "loaded": self.loaded(), "auto_load": hasattr(self.engine, "restart"),
                "loading": s.get("loading"), "in_flight": running or int(text_busy),
                "queued": int(s.get("queued") or 0),
                "slots": max(1, int(getattr(self.engine, "batch", 0) or 0)),
                "context": self.reported_ctx(), "totals": totals, "error": self.engine_failure}]
        if self.images is not None:
            live = {j["model"]: j for j in self.images.live_all()}
            for g in self.images.gens.values():
                st = g.status()
                out.append({"kind": "image", "id": g.model, "default": g is self.images.default,
                            "current": g is self.images.current, "running": st.get("running"),
                            "busy": g.job is not None, "live": live.get(g.model),
                            "totals": {k: st.get(k) for k in ("images", "jobs", "seconds", "failed")},
                            "stalls": st.get("stalls"), "last_stall": st.get("last_stall"),
                            "error": st.get("error"), "note": st.get("note"),
                            "quant": st.get("quant"), "gpu_policy": st.get("gpu_policy"),
                            "edits": images_api.can_edit(g.cfg)})
        return out

    def metrics(self, all_requests=False) -> dict:
        """GET /metrics: what the Monitor tab shows - the engine's facts, what it is doing, the last requests, and
        the hardware (with a minute of history per series)."""
        with self.status_lock:
            s = dict(self.status)
            if self.live_reqs:                          # parallel requests: the newest one's status
                s = {**s, **dict(list(self.live_reqs.values())[-1][0]), "queued": s.get("queued", 0)}
            hist = list(self.history)
            totals = self._totals_view()
        now = time.time()
        progress = getattr(self.engine, "progress", None)
        if s.get("busy") and s.get("first_token") is None:
            state = "reading"
        elif s.get("busy"):
            state = "generating"
        elif not self.loaded():
            state = "unloaded"
        else:
            state = "idle"
        live = {"state": state, "queued": s.get("queued", 0), "phase": s.get("phase") if s.get("busy") else None,
                "loading": s.get("loading"),
                "prompt_tokens": s.get("prompt_tokens") if s.get("busy") else None,
                "prompt_read": None, "prompt_total": None, "generated": s.get("generated") if s.get("busy") else None,
                "max_tokens": s.get("max_tokens") if s.get("busy") else None,
                "elapsed_s": round(now - s["started"], 1) if s.get("busy") and s.get("started") else None,
                "tok_s": round(self._tok_s(), 1) if state == "generating" else None,
                "tok_s_mean": round(self._tok_s_mean(), 1) if state == "generating" else None,
                "prefill_tok_s_mean": getattr(self.engine, "prefill_tok_s_mean", None) if s.get("busy") else None,
                "tok_s_window_s": RATE_WINDOW_S if state == "generating" else None}
        if state == "reading" and progress:
            live["prompt_read"], live["prompt_total"] = progress
        par = int(getattr(self.engine, "batch", 0) or 0)
        if par:                                         # #465: the requests running together, slot by slot
            with self.status_lock:
                running = len(self.live_reqs)
            slots = self.engine.slots_view() if hasattr(self.engine, "slots_view") else []
            # the requests in flight that are not in a slot: the one alone on the solo path, or waiting their turn
            in_slots = sum(1 for x in slots if x["state"] != "idle")
            live.update(parallel=par, running=running, slots=slots, outside_slots=max(0, running - in_slots),
                        waiting=int(getattr(self.engine, "waiting", 0) or 0),
                        admitting=int(getattr(self.engine, "admitting", 0) or 0))
            if running and state == "idle":
                live["state"] = "generating"
        if hasattr(self.engine, "replica_view"):        # opt-in replicas: each one's state and requests routed to it
            live["replicas"] = self.engine.replica_view()
        if hasattr(self.engine, "split_view"):          # opt-in split serving: the hand-overs so far (serve/split.py)
            live["split_serve"] = self.engine.split_view()
        image = self.images.live() if self.images is not None else None
        if image is not None:                           # an image job in the GPU's turn: its stage and steps
            live["image"] = image
        job = self.long_job
        if job is not None:   # a video job (videos.py): its frames, the seconds left, and whether the chat's requests
            # run at its chunks' ends or are refused (it has the GPU the text engine gave up)
            live["video"] = {"done": job["done"], "total": job["total"], "left_s": images_api.long_job_left(self),
                             "chat": "refused" if job.get("policy") == "unload" else "between_chunks",
                             "client": job.get("client")}
        # the image jobs that ended beside the chat's requests, newest first (the Monitor's Requests table); the
        # conversation cache counts the chat's only
        rows = sorted(hist + (self.images.recent() if self.images is not None else []), key=lambda r: r["time"])
        vision = self.vision
        engine = {"model": self.model, "max_context": self.reported_ctx(), "images": vision is not None,
                  # the About's other models: the picture reader that serves (the configured one or its fallback) and
                  # the image models
                  "vision": None if vision is None else {
                      "encoder": vision.label,
                      "kind": vision.reader_kind() if hasattr(vision, "reader_kind") else "gpu",
                      "max_tokens": vision.max_tokens,
                      "timeouts": getattr(vision, "timeouts", 0),
                      "restarts": getattr(vision, "restarts", 0),
                      "error": getattr(vision, "dead", None) or self.vision_error, "fallback": self.vision_fallback},
                  "image_models": self.images.about() if self.images is not None else [],
                  **dict(getattr(self.engine, "info", {}) or {})}
        person_note = getattr(vision, "cpu_note", None)    # why the processor reads, in the person's words
        if person_note:
            engine["vision_note"] = person_note
        tel = (self.telemetry.snapshot() if getattr(self, "telemetry", None)
               else {"now": {}, "history": {}, "static": {}})
        engine["image_gpu"] = self.image_gpu_mode()
        if tel["now"].get("gpus"):                      # what each card does right now (the Monitor's tabs light it)
            # a job on the text model's GPU, lent to the images (images_api.place): that card draws it, an image card
            # of its own only its own job
            lent = bool(image and image.get("on_text"))
            own = self.images is not None and (self.images.current.live() is not None if lent else image is not None)
            doing = {"text": live["state"] in ("reading", "generating"), "image": own}
            lend_pci = str(getattr(self.images, "lend_pci", None) or "").lower() if lent else ""

            def card(g: dict) -> dict:
                roles = list(g.get("roles") or ())
                active = [r for r in roles if doing.get(r)]
                if lend_pci and str(g.get("pci") or "").lower() == lend_pci:
                    roles += [] if "image" in roles else ["image"]
                    active += [] if "image" in active else ["image"]
                return dict(g, roles=roles, active=active)
            tel["now"] = dict(tel["now"], gpus=[card(g) for g in tel["now"]["gpus"]])
        parked = self.conv_log.poll(getattr(self.engine, "log_path", None), getattr(self.engine, "log_start", None))
        cc_view = conversation_cache_view(engine, hist, totals, parked)
        idx = getattr(self.engine, "conv_checkpoints", None) or getattr(self, "conv_checkpoints", None)
        if idx is not None:
            cc_view["checkpoints"] = idx.stats()
        ds = getattr(self, "deep_sleep", None)
        with self.status_lock:
            kw_stats = dict(self.keepwarm_stats, interval_s=self.keepwarm_s)
        return {"engine": engine, "live": live, "requests": rows[::-1][:None if all_requests else 12],
                "conversation_cache": cc_view,
                "deep_sleep": ds.status() if ds is not None else None,
                "latency_summary": self._latency_summary(hist),
                "keepwarm": kw_stats,
                "requests_kept": len(rows), "totals": totals, "hardware": tel["now"],
                "loop_guard": dict(self.loop_guard_counts, on=bool(self.loop_guard)),
                "script_guard": dict(self.script_guard_counts, default=script_guard_name(self.script_guard)),
                "context_compress": dict(self.context_compress_counts,
                                         default=context_compress.name(self.context_compress)),
                # the image tools' weights downloading (or failed): the page waits on them and asks again once done
                "image_aux": image_aux.every(),
                "hardware_static":
                tel["static"], "history": tel["history"], "time": now,
                "engine_failure": self.engine_failure, "xe_kernel": self.xe_kernel, "hags": self.hags,
                # the disk watcher runs in this process, not in an engine that can die: /metrics stays 200 then
                "disk": disk_watch.view()}

    def prometheus(self) -> str:
        """GET /metrics/prometheus: the totals and what is running in Prometheus' text format, under llama-server's
        metric names (llamacpp:*) so its dashboards work unchanged; the drafts and requests as strata:*."""
        with self.status_lock:
            s, t = dict(self.status), dict(self.totals)
            running = len(self.live_reqs) or int(bool(s.get("busy")))
            prompt_n = t["prompt_tokens"] - t["reused"]               # what was read, as llama.cpp counts it
            prompt_s, decode_s = t["prompt_ms"] / 1000, t["decode_ms"] / 1000
            # llama.cpp reads these two gauges from a bucket it resets on every scrape (server_metrics::bucket,
            # "the gauges are averaged over the window between two scrapes"), so an idle server reports 0 rather
            # than its lifetime average. Keep the same window here, or the names lie to llama.cpp dashboards.
            was_prompt_n, was_prompt_s, was_predicted_n, was_decode_s = self.scrape_bucket
            self.scrape_bucket = (prompt_n, prompt_s, t["output_tokens"], decode_s)
        d_prompt_n, d_prompt_s = prompt_n - was_prompt_n, prompt_s - was_prompt_s
        d_predicted_n, d_decode_s = t["output_tokens"] - was_predicted_n, decode_s - was_decode_s
        rows = [
            ("llamacpp:prompt_tokens_total", "counter", "Prompt tokens read", prompt_n),
            ("llamacpp:prompt_tokens_cached_total", "counter", "Prompt tokens the conversation cache already held",
             t["reused"]),
            ("llamacpp:prompt_seconds_total", "counter", "Prompt read time", prompt_s),
            ("llamacpp:tokens_predicted_total", "counter", "Tokens generated", t["output_tokens"]),
            ("llamacpp:tokens_predicted_seconds_total", "counter", "Generation time", decode_s),
            ("llamacpp:prompt_tokens_seconds", "gauge",
             "Average prompt read throughput in tokens/s, since the last scrape",
             d_prompt_n / d_prompt_s if d_prompt_s > 0 else 0),
            ("llamacpp:predicted_tokens_seconds", "gauge",
             "Average generation throughput in tokens/s, since the last scrape",
             d_predicted_n / d_decode_s if d_decode_s > 0 else 0),
            ("llamacpp:requests_processing", "gauge", "Requests running", running),
            ("llamacpp:requests_deferred", "gauge", "Requests waiting their turn", s.get("queued") or 0),
            ("strata:requests_total", "counter", "Requests finished", t["requests"]),
            ("strata:drafts_offered_total", "counter", "Speculative draft tokens offered", t["drafts_offered"]),
            ("strata:drafts_accepted_total", "counter", "Speculative draft tokens accepted", t["drafts_accepted"]),
            ("strata:tool_calls_unread_total", "counter",
             "<tool_call> blocks returned as text (an undeclared name or a form the template does not use)",
             t.get("tool_calls_unread", 0)),
            ("strata:tool_args_repaired_total", "counter",
             "Tool call arguments (a JSON array or object) that were damaged and read as written",
             t.get("tool_args_repaired", 0)),
            ("strata:model_loaded", "gauge", "1 while the model is loaded", int(self.loaded())),
        ]
        # 台帳 0706: 拒否された park を /metrics と Prometheus の両方に理由ごとに出す
        cc = self.conv_log.poll(getattr(self.engine, "log_path", None), getattr(self.engine, "log_start", None))
        rows += [
            ("strata:conversation_cache_parked", "gauge", "Conversations parked now", cc["parked"]),
            ("strata:conversation_cache_parks_total", "counter", "Conversations parked", cc["parks"]),
            ("strata:conversation_cache_restores_total", "counter", "Parked conversations restored", cc["restores"]),
            ("strata:conversation_cache_evictions_total", "counter", "Parked conversations evicted", cc["evictions"]),
        ]
        refused = "strata:conversation_cache_refused_total"
        return ("".join(f"# HELP {name} {help_}\n# TYPE {name} {kind}\n{name} {value}\n"
                        for name, kind, help_, value in rows) +
                f"# HELP {refused} Conversations the cache did not park, by reason\n# TYPE {refused} counter\n" +
                "".join(f'{refused}{{reason="{r}"}} {n}\n' for r, n in sorted(cc["refused"].items())))

    def v1_status(self) -> dict:
        """GET /v1/status: what this server is and does, for a client that would rather ask than guess (a front-end
        that polls its OpenAI-compatible server's status, collabosm's for one): the model and its window, images,
        the APIs, what is running, and the last request's timings in llama.cpp's names.  /metrics has the rest."""
        with self.status_lock:
            s, totals = dict(self.status), dict(self.totals)
            last_t, last_at = (dict(self.last_timings) if self.last_timings else None), self.last_request_at
        tel = self.telemetry.snapshot() if getattr(self, "telemetry", None) else {"now": {}, "static": {}}
        hw, static = tel.get("now") or {}, tel.get("static") or {}

        def scaled(v, unit, digits=0):
            return round(v / unit, digits) if isinstance(v, (int, float)) else None

        busy, ctx = bool(s.get("busy")), self.reported_ctx()
        images = self.vision is not None and not getattr(self.vision, "dead", None)
        vision_error = self.vision_error or (getattr(self.vision, "dead", None) if self.vision is not None else None)
        return {
            "service": "strata", "model": self.model,
            "loaded": self.loaded(), "auto_load": hasattr(self.engine, "restart"),
            "structured_output": {"formats": ["json_object", "json_schema"], "method": "prompt_and_validate",
                                  "constrained_decoding": False, "stream_buffered": True},
            "engine": (getattr(self.engine, "info", {}) or {}).get("version"),
            # the slower paths an engine fell back to (serve/downgrades.py): key -> the engine that reported it
            "downgrades": downgrades.snapshot(),
            "training": lora_train_api.status_row(self),
            "started": int(self.started_at), "uptime_s": int(time.time() - self.started_at),
            "cache_max_tokens": ctx,
            "context": {"native": ctx, "max_positions": ctx},
            # one request at a time (more wait their turn), or "parallel": N batch slots (#465)
            "concurrency": {"serving": max(1, int(getattr(self.engine, "batch", 0) or 0)),
                            "requested": max(1, int(getattr(self.engine, "batch", 0) or 0))},
            "dialects": ["/v1/chat/completions", "/v1/messages", "/v1/responses"],
            "vision": {"enabled": images or vision_error is not None, "available": images, "error": vision_error,
                       "encoder": getattr(self.vision, "label", None) if self.vision is not None else None,
                       "fallback": self.vision_fallback},
            "image_generation": self.images.status() if self.images is not None else {"enabled": False},
            "activity": {"requests": totals["requests"] + int(busy), "in_flight": int(busy) + int(s.get("queued") or 0),
                         "last_request_at": int(last_at) if last_at else None},
            "last_timings": last_t,
            "engine_failure": self.engine_failure,
            "vram": dict((getattr(self.engine, "info", {}) or {}).get("vram") or {},
                         elastic=bool((getattr(self.engine, "info", {}) or {}).get("vram_elastic"))),
            "deep_sleep": self.deep_sleep.status() if getattr(self, "deep_sleep", None) is not None else None,
            "machine": {
                "at": int(time.time()),
                "gpu": ({"name": static.get("gpu_name"), "used_mib": scaled(hw.get("gpu_mem_used"), 2 ** 20),
                         "total_mib": scaled(hw.get("gpu_mem_total"), 2 ** 20), "util_pct": hw.get("gpu_util"),
                         "temp_c": hw.get("gpu_temp"), "power_w": hw.get("gpu_power")}
                        if static.get("gpu_name") else None),
                "ram": {"used_gib": scaled(hw.get("ram_used"), 2 ** 30, 1),
                        "total_gib": scaled(hw.get("ram_total"), 2 ** 30, 1)} if hw.get("ram_total") else None}}

    def render_prompt(self, messages, tools, kwargs, *, forced: bool = False) -> str:
        """The template rendered.  #458: with `effort_end`, a request with a non-default effort (low, medium or no
        thinking) is rendered as a default one up to the answer - the same prompt start, so the conversation cache
        keeps it - and its effort follows in a short system turn right before the answer (thinking off: the template's
        empty thinking block).  The engine (--tail-role-token) checkpoints in front of that turn."""
        if getattr(self, "inkling", False):
            tk = inkling_dialect.template_kwargs(kwargs)
            on = bool(tk["enable_thinking"])
            tail = ""
            if getattr(self, "effort_end", False) and not (
                    messages and isinstance(messages[-1], dict) and messages[-1].get("role") == "assistant"):
                # #7241 (opt-in, "effort_position": "end"): history at constant level, request level as trailing turn
                head, tail = inkling_dialect.effort_tail(kwargs)
                if tail:
                    tk = {**tk, "reasoning_effort": head,
                          "enable_thinking": inkling_dialect.effort_of({"reasoning_effort": head})[1] > 0.0}
            return self.template.render(messages, tools=tools, _inkling_tail=tail, _inkling_forced=forced,
                                        _inkling_think=on, **tk)
        # thinking unless asked off, as the server counts it (encode_prompt): said to the template, since Unsloth's
        # Qwen3.5-9B template thinks only when enable_thinking is given true (the others think unless it is false)
        kwargs = {"enable_thinking": True, **kwargs}
        effort = kwargs.get("reasoning_effort")
        qwen4 = getattr(self.template, "qwen4_efforts", False)
        off = kwargs.get("enable_thinking") is False or (qwen4 and effort == "off")
        default_efforts = (None, "", "high") if qwen4 else (None, "", "xhigh", "high")
        if not self.effort_end or (not off and effort in default_efforts):
            return self.template.render(messages, tools=tools, **kwargs)
        base = {k: v for k, v in kwargs.items() if k not in ("reasoning_effort", "enable_thinking", "reasoning")}
        history = self.template.render(messages, tools=tools, add_generation_prompt=False, **base)
        full = self.template.render(messages, tools=tools, add_generation_prompt=True, **kwargs)
        mine = self.template.render(messages, tools=tools, add_generation_prompt=False, **kwargs)
        if not full.startswith(mine):                  # a template this cannot take apart: rendered as asked
            return full
        if off:
            tail = ""
        elif qwen4:
            q_effort = effort if effort in ("xhigh", "high", "low") else "high"
            tail = EFFORT_TURN.format(f"Reasoning effort is set to {q_effort}.")
        else:
            tail = EFFORT_TURN.format(EFFORT_TEXT.get(effort, EFFORT_TEXT["medium"]))
        return history + tail + full[len(mine):]

    @staticmethod
    def _latency_summary(hist: list[dict]) -> dict:
        """Aggregate TTFT percentiles, preparation averages, and prefix reuse over recorded chat requests."""
        ttft = [float(r["ttft_ms"]) for r in hist if r.get("ttft_ms") is not None]
        tok_ms = [float(r["tokenize_ms"]) for r in hist if r.get("tokenize_ms") is not None]
        vis_ms = [float(r["vision_ms"]) for r in hist if r.get("vision_ms")]
        ptoks = sum(int(r.get("prompt_tokens") or 0) for r in hist)
        reused = sum(int(r.get("reused") or 0) for r in hist)
        return {
            "samples": len(hist),
            "ttft_ms_p50": _percentile(ttft, 0.5),
            "ttft_ms_p95": _percentile(ttft, 0.95),
            "tokenize_ms_mean": round(sum(tok_ms) / len(tok_ms), 2) if tok_ms else 0.0,
            "vision_ms_mean": round(sum(vis_ms) / len(vis_ms), 2) if vis_ms else 0.0,
            "prefix_reuse_rate": round(reused / ptoks, 4) if ptoks else 0.0,
        }

    def encode_prompt(self, messages, tools, kwargs, store: bool = True, *, forced: bool = False) -> list[int]:
        """The request's prompt: the template rendered and tokenized.  #537: a <think> / </think> written inside a
        message's text is encoded as the text it is, not as the model's reasoning markers (the template's own are).
        A control token's text (<|im_start|>, <|im_end|>, <|endoftext|>, ...) inside a message is text as well: only
        the control tokens the template writes are control tokens.  `store=False` (a token count) reuses the kept
        prompts without adding or replacing one."""
        if tools and getattr(self, "normalize_tools", False):
            tools = normalize_tools(tools)
        if getattr(self.template, "ernie5_5", False):
            segs = getattr(self.template, "segments")(messages, tools=tools, **kwargs)
            e_prompt, e_plain = self.tok.segments_prompt(segs)
            if self.prompts is not None:
                return self.prompts.encode(e_prompt, e_plain, store)
            return self.tok.encode(e_prompt, parse_special=True, plain=e_plain) if e_plain else \
                self.tok.encode(e_prompt, parse_special=True)
        marked, marked_tools, changed = mark_think_literals(messages, tools, self.literals)
        prompt = self.render_prompt(marked, marked_tools, kwargs, forced=forced)
        plain: list[tuple[int, int]] | tuple[()] = ()
        if changed:
            prompt, plain = unmark_think_literals(prompt, self.literals)
        if self.prompts is not None:            # #567: only what follows the last special shared with a recent prompt
            return self.prompts.encode(prompt, plain, store)
        return self.tok.encode(prompt, parse_special=True, plain=plain) if plain else \
            self.tok.encode(prompt, parse_special=True)

    @contextlib.contextmanager
    def _turn(self, cancel=None):
        """The engine's single turn (self.fifo) for an image encode.  #1999: a client that leaves while this request
        waits for it gives its place up (ClientGone), as a queued generation does (#1619)."""
        if cancel is None:
            self.fifo.acquire()
        else:
            while not self.fifo.acquire(timeout=0.25):
                if cancel.is_set():
                    raise ClientGone()
        try:
            yield
        finally:
            self.fifo.release()

    def _note_unreadable_tool_images(self, messages, cancel=None):
        """A picture a tool returned (Claude Code's Read of an image file) that this server cannot read - it has no
        image encoder, or the encoder refuses that picture - becomes a short note in its place instead of a 400.
        Clients resend the whole history every turn, so one unreadable tool picture would fail every later request of
        the conversation; a picture the user sends keeps the 400.  A picture that encodes stays in the cache, so the
        prompt's own encode below finds it."""
        fetched = {}                     # a URL's bytes, so prepare() does not download the same picture again
        for m in messages:
            content = m.get("content")
            if m.get("role") != "tool" or not isinstance(content, list):
                continue
            for n, item in enumerate(content):
                if not isinstance(item, dict) or item.get("type") != "image":
                    continue
                why = None if self.vision is not None else self.text_only or "this server has no image encoder"
                if why is None:
                    src = item["source"]
                    try:
                        if cancel is not None and cancel.is_set():
                            raise ClientGone()
                        if src.startswith(("http://", "https://")):
                            src = fetched[item["source"]] = self.download(src)   # outside the FIFO, as in prepare()
                        with self._turn(cancel):  # the encoder takes its turn with the requests (see below)
                            self._vision_up()         # an elastic encoder is not running until a picture needs it
                            self.vision.encode(src)
                    except (ValueError, OSError, RuntimeError) as e:    # RuntimeError: the encoder did not start
                        # a file error's sentence without its path: the note goes into the model's prompt
                        why = (e.strerror or type(e).__name__) if isinstance(e, OSError) else str(e)
                if why is not None:
                    print(f"[xestrata] a picture a tool returned was left out of the prompt: {why}", flush=True)
                    content[n] = {"type": "text", "text": f"[image omitted: {why}]"}
        return fetched

    def forget_prompt(self, ids):
        if self.prompts is not None:
            self.prompts.forget(ids)

    def _new_image_token_cap(self) -> int:
        """Per-request cap on newly encoded image tokens: min(32768, frac * ctx), excluding already-cached images."""
        ctx = self.engine.max_context or getattr(self.engine, "known_ctx", 0) or 0
        if ctx > 0:
            return max(1, min(VISION_NEW_TOKENS_CAP, int(ctx * VISION_NEW_TOKENS_CTX_FRAC)))
        return VISION_NEW_TOKENS_CAP

    def _pdf_render_limits(self) -> tuple[int | None, int | None]:
        """-> (page_side, max_pages) derived from the active reader's effective budget and new-image token cap."""
        if self.vision is None:
            return None, None
        eff_max, eff_min = (self.vision.effective_budget(None) if hasattr(self.vision, "effective_budget")
                            else (getattr(self.vision, "max_tokens", 1024), getattr(self.vision, "min_tokens", 0)))
        side = pdf_page_side(eff_max)
        per_page = pdf_est_page_tokens(eff_max, eff_min)
        max_pages = min(PDF_PAGES_MAX, max(1, self._new_image_token_cap() // per_page))
        return side, max_pages

    def expand_files(self, messages, cancel=None):
        """The files of a request (frontend's "file" items) read into the content: a text file's text, a PDF's text
        page by page and, with the vision encoder, each page as a picture (read_file).  A file read once is kept for
        the next request (the client sends the conversation again).  The messages without files are returned as
        they are."""
        if not any(isinstance(m.get("content"), list) and any(isinstance(p, dict) and p.get("type") == "file"
                                                              for p in m["content"]) for m in messages):
            return messages
        cache = self.__dict__.setdefault("file_cache", collections.OrderedDict())
        page_side, max_pages = self._pdf_render_limits()
        allowed = image_source.current_sources()
        out = []
        for m in messages:
            content = m.get("content")
            if not isinstance(content, list):
                out.append(m)
                continue
            items: list = []
            for part in content:
                if not (isinstance(part, dict) and part.get("type") == "file"):
                    items.append(part)
                    continue
                if cancel is not None and cancel.is_set():
                    raise ClientGone()
                if part.get("data"):
                    data = Vision.load(part["data"])
                elif allowed is not None:
                    data = image_source.load_image(part["url"], allowed, kind=image_source.DOCUMENT)
                else:
                    src_url = part["url"]
                    data = (self.download(src_url) if src_url.startswith(("http://", "https://"))
                            else Vision.load(src_url))
                if len(data) > FILE_MAX:
                    raise ValueError(f"the file {part.get('name') or ''} is over {FILE_MAX >> 20} MiB")
                pages_spec = part.get("pages")
                key = (hashlib.sha256(data).hexdigest(), self.vision is not None, part.get("name"),
                       page_side, max_pages, repr(pages_spec))
                if key not in cache:
                    cache[key] = read_file(data, part.get("mime"), part.get("name") or "", self.vision is not None,
                                           page_side=page_side, max_pages=max_pages, pages=pages_spec)
                    while len(cache) > 8:
                        cache.popitem(last=False)
                cache.move_to_end(key)
                items += cache[key]
            out.append({**m, "content": items})
        return out

    def forced_ids(self, force, kwargs) -> list[int]:
        """The tokens of a forced call's opening (forced_call) that end the prompt: without thinking (or on Inkling,
        where the call opens the reply) the reply starts with it (see run); with thinking it is written after the
        thinking, as part of the reply."""
        return self.tok.encode(force, parse_special=True) \
            if force and (kwargs.get("enable_thinking", True) is False or self.inkling) else []

    def _cc_count_tokens(self, text: str) -> int:
        if not text:
            return 0
        if len(text) <= 65536:
            with self._cc_tok_lock:
                hit = self._cc_tok_cache.get(text)
                if hit is not None:
                    self._cc_tok_cache.move_to_end(text)
                    return hit
        try:
            n = len(self.tok.encode(text, parse_special=False))
        except TypeError:
            n = len(self.tok.encode(text))
        if len(text) <= 65536:
            with self._cc_tok_lock:
                if text not in self._cc_tok_cache:
                    self._cc_tok_cache[text] = n
                    self._cc_tok_cache_bytes += len(text)
                    while len(self._cc_tok_cache) > 512 or self._cc_tok_cache_bytes > 4 * 1024 * 1024:
                        old_k, _ = self._cc_tok_cache.popitem(last=False)
                        self._cc_tok_cache_bytes -= len(old_k)
        return n

    def _context_compress(self, messages, req, count_stats=True):
        """Compress tool outputs for this request (serve/context_compress.py, BETA) according to request,
        shared Chat settings, or server default."""
        want = (req or {}).get("context_compress")
        if want is None:
            want = self.shared.get("context_compress")
        if want is None:
            want = self.context_compress
        if not isinstance(want, dict):
            return messages
        ctx = self.engine.max_context or getattr(self.engine, "known_ctx", 0) or 0
        out, st = context_compress.compress_messages(
            messages, want, max_context=ctx, count_tokens=self._cc_count_tokens
        )
        if count_stats:
            with self.status_lock:
                self.context_compress_counts["requests"] += 1
                if st.get("error"):
                    self.context_compress_counts["errors"] += 1
                elif st["compressed"] > 0:
                    self.context_compress_counts["compressed"] += 1
                    self.context_compress_counts["chars_saved"] += st["chars_before"] - st["chars_after"]
        return out

    def prompt_ids(self, messages, tools, kwargs, force=None, cancel=None, store=True, wake=False, req=None):
        """The prompt the engine reads for these messages, as prepare() and Anthropic's count_tokens make it -> (the
        messages as read: files expanded, tool pictures resolved; the prompt's ids, each picture's marker expanded to
        its image tokens and the forced call's opening (forced_ids) at the end; the rendered text's ids; each
        picture's (embeddings file, tokens)).  The pictures are encoded here (in the FIFO's turn; one encoded before
        comes from the cache).  `store`: keep the rendering for the next request (encode_prompt).  `wake`: an encoder
        that is down (an idle unload's) is brought back by load(), as a request's own load does before prepare()."""
        # `cancel` (#1999): set when the client hangs up; the downloads, the wait for the turn and the encodes stop
        # between pictures and raise ClientGone
        messages = self.expand_files(messages, cancel)
        messages = self._context_compress(messages, req, count_stats=store)
        # Cached tool images are references in browser history, never arbitrary file paths or huge base64 strings.
        for message in messages:
            for part in message.get("content", []) if isinstance(message.get("content"), list) else []:
                source = part.get("source", "") if isinstance(part, dict) else ""
                if (isinstance(part, dict) and part.get("type") == "image" and isinstance(source, str)
                        and source.startswith("strata-tool-media:")):
                    name = source[len("strata-tool-media:"):]
                    if not re.fullmatch(r"[0-9a-f]{64}\.(png|jpg|webp)", name):
                        raise ValueError("invalid tool image reference")
                    # Clients resend old tool results. A removed cache or disabled feature must not poison
                    # every later turn; keep the other text and replace only the unavailable picture.
                    media_dir = self.mcp.media_dir if self.mcp is not None else None
                    image = Path(media_dir) / name if media_dir is not None else None
                    if image is None or not image.is_file():
                        why = ("tool image cache is disabled" if image is None
                               else "cached tool image is no longer available")
                        part.clear()
                        part.update(type="text", text=f"[image omitted: {why}]")
                    else:
                        part["source"] = str(image)
        # A stopped reader is not an unreadable tool picture.  Wake it before the tool-image probe can replace
        # that picture with an omission note; load failures keep their admission error, as on the generation path.
        if wake and images_of(messages) and self._vision_down():
            self.load()                 # its admission (before_load, the free VRAM) and the encoder's restart
        try:
            fetched = self._note_unreadable_tool_images(messages, cancel)
        except BaseException:
            self._vision_release_if_immediate()
            raise
        t_tok = time.monotonic()
        ids = encoded_ids = self.encode_prompt(messages, tools, kwargs, store=store, forced=bool(force))
        ids = ids + self.forced_ids(force, kwargs)
        self.prep_timings.tokenize_ms = round((time.monotonic() - t_tok) * 1000.0, 2)
        self.prep_timings.vision_ms = 0.0
        encoded: list = []
        images = images_of(messages)
        if not images:
            self._vision_release_if_immediate()
        if images:
            if self.vision is None:
                if self.text_only:
                    raise ValueError("images are not available: " + self.text_only)
                if self.vision_error:
                    raise ValueError("images are unavailable: " + self.vision_error)
                raise ValueError("this server was started without the vision encoder (run setup again and choose "
                                 "'vision'), so it cannot read images")
            pad = self.tok.encode(IMAGE_PAD, parse_special=True)[0]
            start = self.tok.encode(VISION_START, parse_special=True)[0]

            # An image URL is downloaded first, outside the FIFO: under it, a slow server held every other request
            # for as long as urlopen waited.  When an image_source policy is active, non-data sources are read under
            # that policy here too so remote requests never hand an arbitrary path to the vision encoder.
            allowed = image_source.current_sources()

            def fetch(src):
                if cancel is not None and cancel.is_set():
                    raise ClientGone()
                if allowed is not None and isinstance(src, str) and not src[:5].lower().startswith("data:"):
                    return fetched[src] if src in fetched else image_source.load_image(
                        src, allowed, kind=image_source.IMAGE)
                return fetched[src] if src in fetched else self.download(src) \
                    if src.startswith(("http://", "https://")) else src
            details = [item.get("detail") for m in messages if isinstance(m.get("content"), list)
                       for item in m["content"] if item.get("type") == "image"]
            try:
                images = [fetch(src) for src in images]
            except BaseException:
                self._vision_release_if_immediate()
                raise
            # Encode on the GPU only while the engine is idle: the engine and a GPU image encoder must not contend on
            # the GPU.  A resident non-elastic CPU encoder uses no GPU, so it can overlap with another request's GPU
            # work outside self.fifo (serialized on self.vision.lock).
            cap = self._new_image_token_cap()
            need_fifo = (getattr(self.vision, "elastic", False)
                         or (self.vision.reader_kind() if hasattr(self.vision, "reader_kind") else "gpu") != "cpu")
            turn_ctx = self._turn(cancel) if need_fifo else contextlib.nullcontext()
            t_vis = time.monotonic()
            with turn_ctx, (self.vision.batch() if hasattr(self.vision, "batch") else contextlib.nullcontext()):
                try:
                    cached = hasattr(self.vision, "all_cached") and self.vision.all_cached(images, details)
                    if need_fifo and not cached:
                        self._vision_up()
                    encoded = (self.vision.encode_all(images, cancel, details=details, max_new_tokens=cap)
                               if hasattr(self.vision, "encode_all")
                               else [self.vision.encode(src) for src in images])
                except ImageTokenLimitError:
                    self.forget_prompt(encoded_ids)
                    raise
                finally:
                    self.last_image_at = time.time()
                    if need_fifo and self._vision_release_immediately():
                        self._vision_release_locked("right after encoding")
            self.prep_timings.vision_ms = round((time.monotonic() - t_vis) * 1000.0, 2)
            # one <|image_pad|> per image -> one per image token.  Only the markers the template writes for an image
            # (right after <|vision_start|>) are images: the same text inside a message (an agent reading these docs,
            # #150) is kept as plain text, or it took an image's place and the counts no longer matched.
            literal = self.tok.encode(IMAGE_PAD, parse_special=False)
            out, k = [], 0
            for j, t in enumerate(ids):
                if t == pad and j > 0 and ids[j - 1] == start:
                    # more pairs than images: text parts that cut both markers apart (the literal marks keep whole
                    # ones text)
                    if k == len(encoded):
                        raise ValueError("the prompt and its images do not match")
                    out += [pad] * encoded[k][1]
                    k += 1
                elif t == pad:
                    out += literal
                else:
                    out.append(t)
            if k != len(encoded):
                raise ValueError("the prompt and its images do not match")
            ids = out
        return messages, ids, encoded_ids, encoded

    def begin_drain(self):
        """Close admission at the start of a stop (台帳 0589): new requests get 503 server_draining."""
        self.draining = True

    def prepare(self, messages, tools, kwargs, max_new=None, force=None, req=None, cancel=None):
        # Keep all of this request's SVE files alive through the copy to its private GENI file.
        hold = (self.vision.batch() if getattr(self.vision, "splice", None) is not None and images_of(messages)
                else contextlib.nullcontext())
        with hold:
            return self._prepare(messages, tools, kwargs, max_new, force, req, cancel)

    def _prepare(self, messages, tools, kwargs, max_new, force, req, cancel):
        """-> (ids, thinking, max_new). An unset or non-positive max_new (some clients send -1) means "unlimited":
        the rest of the context.  `force` (forced_call): without thinking the reply starts with it, so it ends the
        prompt; with thinking, Service.run writes it once the thinking is over."""
        if getattr(self, "draining", False):
            raise EngineClosing("the server is stopping; retry against another instance")
        self.embeddings.path = None
        self.embeddings.keys = None
        self.embeddings.head_tokens = 0
        self.embeddings.first_user = None
        if getattr(self.engine, "batch", 0) > 1 and envvars.get("ORPHAN_IMG_SPLICE") != "0":
            for message in messages:
                if message.get("role") == "user":
                    content = json.dumps(message.get("content"), ensure_ascii=True, sort_keys=True)
                    self.embeddings.first_user = hashlib.sha256(content.encode()).digest()
                    break
        messages, ids, encoded_ids, encoded = self.prompt_ids(messages, tools, kwargs, force, cancel, req=req)
        images = encoded
        ctx = self.engine.max_context
        if ctx <= 0:
            if getattr(self.engine, "starting", False):   # #344: (re)starting, not a prompt that is too long
                raise EngineStarting("the engine is starting (a minute or two); try again shortly")
            # a failed restart leaves max_context 0: check against the last known context, so the request reaches
            # run() - which starts the engine again - instead of failing with "exceeds the context (0)" forever
            ctx = getattr(self.engine, "known_ctx", 0)
            if ctx <= 0:
                raise EngineStarting("the engine is starting (a minute or two); try again shortly")
        room = ctx - CTX_SLACK - len(ids)
        if max_new is None or max_new <= 0 or (self.fit_max_tokens and room < 1):
            if room < 1:
                # A prompt refused for the context is not kept (#567): the client cannot resend it unchanged.  The
                # other refusals (engine starting, images) keep it: the same prompt comes back and its encode is reused.
                self.forget_prompt(encoded_ids)
                raise ContextOverflow("request exceeds the context window: "
                                      f"prompt ({len(ids)} tokens) leaves no room to answer in the context "
                                      f"({ctx}); requests are never truncated", prompt=len(ids), context=ctx)
            max_new = room
        elif max_new > room:
            floor = fit_floor(ctx)
            if self.fit_max_tokens and room < floor:
                # 台帳 0828: a clamp to a few hundred tokens left a thinking model no room to answer or call a tool.
                self.forget_prompt(encoded_ids)
                raise ContextOverflow("request exceeds the context window: "
                                      f"the prompt ({len(ids)} tokens) leaves {max(0, room)} of the {ctx}-token "
                                      f"context, fewer than the {floor} an answer needs; XeStrata never truncates "
                                      f"requests. Shorten the conversation, or send max_tokens {max(0, room)} or less",
                                      prompt=len(ids), context=ctx, max_new=max_new, min_room=floor)
            if not self.fit_max_tokens:
                self.forget_prompt(encoded_ids)
                raise ContextOverflow("request exceeds the context window: "
                                      f"prompt ({len(ids)} tokens) + max tokens ({max_new}) exceeds the context "
                                      f"({ctx}); requests are never truncated. Send a smaller "
                                      f"max_tokens (at most {max(0, room)} here), or add \"fit_max_tokens\": true to "
                                      "the model's xestrata-<model>.json to shorten it to the room left (#545)",
                                      prompt=len(ids), context=ctx, max_new=max_new)
            print(f"[xestrata] max_tokens {max_new} shortened to {max(1, room)}: the prompt ({len(ids)} tokens) "
                  f"leaves that much of the context ({ctx}); \"fit_max_tokens\": false answers 400 instead", flush=True)
            max_new = max(1, room)          # a shorter completion beats a 400 (the default; upstream f31b6efd6)
        if images:
            # The request's images in one file for GENI (~10 MB a picture), written once nothing above refuses the
            # request: one refused after it (the engine starting, no room) left it in the vision directory for good,
            # one more for every retry of a 503.  run() deletes it; drop_embeddings() if run() never starts.
            combined = combined_embeddings_path(self.vision.dir, sum(Path(p).stat().st_size for p, _ in encoded))
            self.embeddings.path = combined             # first, so a half-written one is found as well
            # #2228: each picture's key is its normalized bytes' hash (the encoder's file name), so the engine's
            # conversation cache matches a picture by what it is, not by its embedding floats: a picture encoded again
            # (an encoder restart, the cache's eviction) with other bits still matches its checkpoints
            self.embeddings.keys = [Path(p).stem[:16] for p, _ in encoded]
            write_temporary(combined, [p for p, _ in encoded])
            if getattr(self.vision, "splice", None) is not None:
                self.embeddings.keys = self.vision.remember_splices(encoded)
        self.debug_prompt(ids, getattr(self.embeddings, "keys", None))
        auto_prefix = False
        inkling_shared_ok = str((getattr(self.engine, "info", None) or {}).get("shared_prefix")) == "1"
        if (req is not None and "strata_prefix" not in req and self.inkling and not images
                and envvars.get("INKLING_SHARED_PREFIX") == "1" and inkling_shared_ok):
            count = 0
            for message in messages:
                if message.get("role") not in ("system", "developer"):
                    break
                count += 1
            if 0 < count < len(messages):
                req["strata_prefix"] = {"messages": count}
                auto_prefix = True
        if req is not None and req.get("strata_prefix") is not None:
            req["strata_prefix"] = self.resolve_prefix(req["strata_prefix"], messages, tools, kwargs, ids, bool(images))
            if self.inkling and not inkling_shared_ok:
                if req["strata_prefix"]:
                    print("[xestrata] strata_prefix ignored: this Inkling engine does not advertise shared_prefix=1",
                          flush=True)
                req["strata_prefix"] = {}
            elif auto_prefix:
                try:
                    chunk = int((getattr(self.engine, "info", None) or {}).get("chunk", 0))
                except (TypeError, ValueError):
                    chunk = 0
                n = req["strata_prefix"].get("tokens", 0)
                n = (n // chunk) * chunk if chunk > 0 else 0
                req["strata_prefix"] = {"tokens": n} if n > 0 else {}
        if req is not None and not images and hasattr(self, "conv_checkpoints"):
            turn_id = getattr(self.engine, "TURN_ID", StrataEngine.TURN_ID)
            if "xestrata_head_tokens" not in req and not self.inkling:
                head_n = conversation_cache.head_boundary_tokens(
                    ids,
                    messages,
                    tools,
                    turn_id=turn_id,
                    resolve_messages=(
                        (lambda k: int(
                            self.resolve_prefix({"messages": k}, messages, tools, kwargs, ids, False).get("tokens", 0)
                        ))
                        if hasattr(self, "resolve_prefix") else None
                    ),
                )
                if head_n > 0:
                    self.embeddings.head_tokens = head_n
            m = self.conv_checkpoints.best_mid_edit_checkpoint(ids, turn_id=turn_id)
            if m.mid_edit and "strata_prefix" not in req and not self.inkling:
                # #17: record the deepest reusable checkpoint before a mid-prompt edit for engine prefix pinning
                # when explicitly enabled via XESTRATA_MID_EDIT_PIN=1 (default off so request dicts stay untouched).
                if (envvars.get("MID_EDIT_PIN") or "").strip().lower() in ("1", "true", "on", "yes"):
                    req["strata_prefix"] = {"tokens": m.reuse}
        if getattr(self, "inkling", False):
            word, level = inkling_dialect.effort_of(kwargs)
            if isinstance(req, dict):
                req["xestrata_effort"] = word
            return ids, level > 0.0 and not force, max_new
        tmpl_thinking = getattr(self.template, "thinking", None)
        if isinstance(tmpl_thinking, dict) and not tmpl_thinking.get("levels"):
            return ids, False, max_new
        return ids, kwargs.get("enable_thinking", True) is not False, max_new

    PREFIX_END = "\u0001strata-prefix-end\u0001"   # where a message's shared part ends in the rendered prompt

    def resolve_prefix(self, spec, messages, tools, kwargs, ids, has_images=False) -> dict:
        """R1: `"strata_prefix"` marks the start of the prompt as a shared read-only prefix: a long document that many
        short questions follow.  Three ways to say where it ends: `{"messages": K}` (the first K messages), `{"message":
        I, "chars": N}` (the first N characters of message I's text: a document and its question in one message) or
        `{"tokens": N}`.  The engine reads the prompt in two parts there, keeps the checkpoint at the boundary pinned
        (never evicted) and does not park the branch it leaves, so N questions cost one prefix.  Returns
        {"tokens": N} (what the engine's `pin=N` takes: always a prefix of the prompt's ids, the tokenizer's merge
        across the boundary included), or {} when the prefix cannot be marked (said in the log: the request is never
        refused for it).  A malformed field is a 400."""
        keys = ("messages", "message", "chars", "tokens")
        if (not isinstance(spec, dict) or not spec or any(k not in keys for k in spec) or
                set(spec) not in ({"messages"}, {"tokens"}, {"message", "chars"})):
            raise ValueError('strata_prefix: {"messages": K} (the first K messages), {"message": I, "chars": N} '
                             '(the first N characters of message I) or {"tokens": N}')
        for k, v in spec.items():
            if not isinstance(v, int) or isinstance(v, bool) or v < (0 if k == "message" else 1):
                raise ValueError(f"strata_prefix.{k}: a whole number ({'0' if k == 'message' else '1'} or more)")
        if has_images:
            print("[xestrata] strata_prefix ignored: the request has images", flush=True)
            return {}
        what = ",".join(f"{k}={v}" for k, v in spec.items())

        def lcp(a, b):
            n = 0
            for x, y in zip(a, b):
                if x != y:
                    break
                n += 1
            return n

        def head_ids(msgs):
            """The ids the rendered `msgs` start with (a message's trailing marker cut at PREFIX_END when there)."""
            marked, marked_tools, changed = mark_think_literals(msgs, tools, self.literals)
            effort = kwargs.get("reasoning_effort")
            qwen4 = getattr(self.template, "qwen4_efforts", False)
            off = kwargs.get("enable_thinking") is False or (qwen4 and effort == "off")
            default_efforts = (None, "", "high") if qwen4 else (None, "", "xhigh", "high")
            kw = ({k: v for k, v in kwargs.items() if k not in ("reasoning_effort", "enable_thinking", "reasoning")}
                  if self.effort_end and (getattr(self, "inkling", False) or off
                                          or effort not in default_efforts) else dict(kwargs))
            kw["add_generation_prompt"] = False
            text = self.template.render(marked, tools=marked_tools, **kw)
            cut = text.find(self.PREFIX_END)
            if cut >= 0:
                text = text[:cut]
            if changed:
                text, plain = unmark_think_literals(text, self.literals)
                return self.tok.encode(text, parse_special=True, plain=plain)
            return self.tok.encode(text, parse_special=True)

        if "tokens" in spec:
            n = spec["tokens"]
        elif "messages" in spec:
            k = spec["messages"]
            if k >= len(messages):
                print(f"[xestrata] strata_prefix.messages={k} ignored: the request has {len(messages)} message(s) and "
                      "the prefix must leave at least the last one", flush=True)
                return {}
            head = head_ids(messages[:k])
            n = lcp(head, ids)
        else:
            i, chars = spec["message"], spec["chars"]
            text = messages[i].get("content") if 0 <= i < len(messages) else None
            if not isinstance(text, str) or chars > len(text):
                print(f"[xestrata] strata_prefix ignored: message {i} has no text of {chars} characters", flush=True)
                return {}
            cut = messages[:i] + [{**messages[i], "content": text[:chars] + self.PREFIX_END}]
            head = head_ids(cut)
            n = lcp(head, ids)
        if n < 1 or n >= len(ids) - 1:
            print(f"[xestrata] strata_prefix {what} ignored: it leaves no usable prefix of the {len(ids)}-token prompt "
                  f"(common start {n})", flush=True)
            return {}
        return {"tokens": n}

    def drop_embeddings(self) -> None:
        """Delete the combined image file prepare() wrote when no run() took it over (a run deletes its own as it
        ends): a request can end before its answer starts - its client gone, anything raised after prepare() - and
        then nothing else would.  The handler calls this when a request is done."""
        path, self.embeddings.path = getattr(self.embeddings, "path", None), None
        if path is not None:
            Path(path).unlink(missing_ok=True)

    def _next_pass(self, ids: list, nxt: list, raw_ids: list) -> list:
        """The next pass's prompt after the server wrote into the reply (a thinking budget's wrap-up, the thinking
        closed, a forced call's opening, the loop guard's note): the reply's text encoded whole, as the template
        renders it when the client sends the reply back, not the pieces as they were joined.  Joined, the model's
        last token and the inserted text can split differently ("  \n" + "\n\n" against "  \n\n\n"): the
        engine's state then is not the prompt the next turn sends, and a recurrent model reads that turn again
        from its checkpoint at the prompt (Mainplane, the chat's segments: 11,269 tokens after one wrap-up).
        `nxt` as it is where the reply is not exactly `raw_ids` after the prompt (a pass that cut it)."""
        if nxt[len(ids):] != raw_ids:
            return nxt
        return ids + list(self.tok.encode(self.tok.decode(raw_ids), parse_special=True))

    def _note(self, n, evs, st=None, rate=None):
        with self.status_lock:
            s = self.status if st is None else st
            s["generated"] = n
            if s.get("first_token") is None:
                s["first_token"] = time.time()
            (self.rate if rate is None else rate).append((time.time(), n))   # the live rate's window (RATE_WINDOW_S)
            for ev in evs:
                if ev.kind == "reasoning":
                    s["phase"] = "thinking"
                elif ev.kind == "content":
                    s["phase"] = "answering"
                elif ev.kind == "tool_start":
                    s["phase"], s["tool"] = f"writing a tool call: {ev.call.name}", ev.call.name
                elif ev.kind == "tool_call":
                    s["phase"] = "tool call complete"
                s["tail"] = ((s.get("tail") or "") + (ev.text or ""))[-600:]

    def _progress(self, last_print, every=1.0, st=None):
        """A progress line in the server window every `every` seconds while a request runs."""
        now = time.time()
        if now - last_print < every:
            return last_print
        with self.status_lock:
            s = dict(self.status if st is None else st)
        el = now - s.get("started", now)
        if s.get("first_token") is None:
            pr = getattr(self.engine, "progress", None)   # (position reached, prompt tokens): a reused prefix counts
            done = f"{pr[0]:,} of {pr[1]:,}" if pr and pr[1] else f"{s.get('prompt_tokens', 0):,}"   # as read (#29)
            print(f"[xestrata] reading the prompt: {done} tokens, {el:.0f} s so far", flush=True)
        else:
            rate = s["generated"] / max(RATE_MIN_SPAN_S, now - s["first_token"])
            # #984: while a thinking budget applies, the thinking line shows it, not the request's max_tokens
            limit = (f"budget {s['thinking_budget']} (max {s.get('max_tokens')})"
                     if s["phase"] == "thinking" and s.get("thinking_budget") else f"max {s.get('max_tokens')}")
            print(f"[xestrata] {s['phase']}: {s['generated']} of {limit} tokens, {rate:.1f} tok/s, "
                  f"{el:.0f} s", flush=True)
        return now

    def _loop_guard_on(self, sampling) -> bool:
        """The loop guard for this request: its own "loop_guard" when it sends one, else the server's."""
        own = (sampling or {}).get("loop_guard")
        return own if isinstance(own, bool) else bool(self.loop_guard)

    def _script_guard(self, sampling, ids, auto_ctx=None, *, tools=None, force=None, harmony=False):
        """This request's script guard (serve/script_guard.py): (Guard | None, AutoState | None).  Fixed languages
        return (Guard, None); "auto" returns (None, AutoState) when eligible on a script_table>=2 engine, else
        (None, None)."""
        want = (sampling or {}).get("script_guard")
        want = self.script_guard if want is None else want
        if not isinstance(want, dict):
            return None, None
        info = getattr(self.engine, "info", {}) or {}
        if info.get("logit_bias") != 1 or getattr(self.engine, "batch", 0):
            if not self.script_guard_unsupported:
                self.script_guard_unsupported = True
                print("[xestrata] script guard: not applied - it holds one request at a time (an engine without "
                      "logit_bias, or \"parallel\" batch slots)", flush=True)
            return None, None
        if want["lang"] == script_guard.AUTO:
            if int(info.get("script_table") or 0) < 2:
                return None, None
            eligible = auto_ctx.eligible if auto_ctx is not None else True
            if (not eligible or bool(tools) or force is not None or harmony
                    or isinstance((sampling or {}).get("strata_grammar"), dict)):
                return None, None
            return None, script_guard.AutoState(want, user_text=auto_ctx.user_text if auto_ctx is not None else "")
        with self.status_lock:
            self.script_guard_counts["requests"] += 1
        soft = want.get("soft_bias", script_guard.default_soft_bias(want["lang"]))
        voc = script_guard.vocab(self.tok, want["lang"], soft)
        table = None
        st_ver = int(info.get("script_table") or 0)
        tver = 0
        if st_ver >= 1 and voc.n_vocab and (voc.token_chars or voc.soft):   # the engine bans and masks itself
            tver = min(st_ver, 2)
            try:
                table = voc.table(places.user_dir("state") / "script-tables", version=tver)
            except OSError as e:
                print(f"[xestrata] script guard: cannot write its table ({e}); the server applies it", flush=True)
                tver = 0
        return script_guard.Guard(voc, ids, want["allow_context"], table, table_version=tver), None

    def _build_auto_guard(self, lang: str, want: dict, ids) -> script_guard.Guard | None:
        """Build a soft-only v2 Guard once `auto` resolves to a CJK language; None disables auto cleanly."""
        soft = script_guard.resolve_soft_bias(lang, want.get("soft_bias"))
        if soft == "off":
            return None
        info = getattr(self.engine, "info", {}) or {}
        if int(info.get("script_table") or 0) < 2:
            return None
        voc = script_guard.vocab(self.tok, lang, soft, soft_only=True)
        if not voc.n_vocab or not voc.soft:
            return None
        try:
            table = voc.table(places.user_dir("state") / "script-tables", version=2)
        except OSError as e:
            print(f"[xestrata] script guard (auto): cannot write its table ({e}); skipping", flush=True)
            return None
        if not table:
            return None
        with self.status_lock:
            self.script_guard_counts["requests"] += 1
        return script_guard.Guard(voc, ids, want["allow_context"], table, table_version=2)

    def _guard_pieces(self):
        """A fresh token-text reader for the loop guard's markers (a character split across tokens whole)."""
        return Detokenizer(self.tok).push

    @staticmethod
    def _reasoning_close_text(parser: Any, inkling: bool = False) -> str:
        """Dialect-aware closing sequence for an open thinking block (Qwen/GLM, Inkling, ERNIE 5.5)."""
        if inkling:
            return (getattr(parser, "wrap_up_short", None) or inkling_dialect.END_MSG) + INKLING_ANSWER_OPENER
        short = getattr(parser, "wrap_up_short", None)
        return short if isinstance(short, str) and short else REASONING_CLOSE

    def _thinking_opener_token(self, parser: Any, inkling: bool = False) -> int | None:
        """Single-token thinking opener id for the active template, or None if none or multi-token."""
        opener = getattr(parser, "think_open", None) or getattr(self.template, "think_open", None)
        if not isinstance(opener, str) or not opener:
            if inkling:
                opener = inkling_dialect.CONTENT_THINK
            elif getattr(self.template, "ernie5_5", False):
                opener = "<ernie:think>"
            elif getattr(self.template, "harmony", False):
                return None
            else:
                opener = "<think>"
        try:
            tids = self.tok.encode(opener, parse_special=True)
        except Exception:
            return None
        if not isinstance(tids, list) or len(tids) != 1 or not isinstance(tids[0], int):
            return None
        tid = tids[0]
        tokens = getattr(self.tok, "tokens", None)
        if tid < 0 or (tokens and tid >= len(tokens)):
            return None
        return tid

    def _reasoning_no_reopen_id(self, parser: Any, inkling: bool = False) -> int | None:
        """Token id to ban via per-request logit_bias after a thinking-budget wrap-up, or None."""
        info = getattr(self.engine, "info", {}) or {}
        if info.get("logit_bias") != 1:
            if not self.reasoning_no_reopen_unsupported:
                self.reasoning_no_reopen_unsupported = True
                print("[xestrata] reasoning_no_reopen: not applied - this engine does not support logit_bias",
                      flush=True)
            return None
        return self._thinking_opener_token(parser, inkling)

    def _single_special_token_id(self, marker: str) -> int | None:
        """Vocabulary ID if `marker` is registered as a single special/control token, else None."""
        if not isinstance(marker, str) or not marker or self.tok is None:
            return None
        tokens = getattr(self.tok, "tokens", None)
        n_vocab = len(tokens) if tokens else None
        special_map = getattr(self.tok, "special_tokens", None)
        if isinstance(special_map, dict):
            tid = special_map.get(marker)
            if isinstance(tid, int) and not isinstance(tid, bool) and tid >= 0 and (n_vocab is None or tid < n_vocab):
                return tid
            return None
        try:
            tids = self.tok.encode(marker, parse_special=True)
        except Exception:
            return None
        if not isinstance(tids, list) or len(tids) != 1 or not isinstance(tids[0], int) or isinstance(tids[0], bool):
            return None
        tid = tids[0]
        if tid < 0 or (n_vocab is not None and tid >= n_vocab):
            return None
        token_types = getattr(self.tok, "token_types", None)
        if isinstance(token_types, list) and token_types:
            return tid if tid < len(token_types) and token_types[tid] in (3, 4) else None
        specials = getattr(self.tok, "SPECIALS", None)
        if isinstance(specials, (list, tuple)):
            return tid if marker in specials else None
        return tid

    def _phase_token_ids(self, parser: Any, inkling: bool = False) -> dict[str, list[int]]:
        """Dialect-aware single special-token ID sets driving the C++ 3-phase sampler FSM."""
        if self.tok is None or getattr(self.template, "harmony", False):
            return {}
        think_m: tuple[str, ...]
        ans_m: tuple[str, ...]
        tool_m: tuple[str, ...]
        end_m: tuple[str, ...]
        if inkling:
            think_m = (inkling_dialect.CONTENT_THINK,)
            ans_m = (inkling_dialect.CONTENT_TEXT,)
            tool_m = (inkling_dialect.CONTENT_TOOL_JSON, inkling_dialect.CONTENT_TOOL_TEXT, inkling_dialect.CONTENT_XML)
            # Omit END_MSG (<|end_message|>): shared across channels with thinking quote lookahead (#6675).
            end_m = (inkling_dialect.END_SAMPLING, inkling_dialect.ENDOFTEXT)
        elif getattr(self.template, "ernie5_5", False):
            think_m = ("<ernie:think>",)
            ans_m = ("</ernie:think>",)
            tool_m = ("<ernie:tool_call>",)
            end_m = ("</ernie:tool_call>", "<|ernie:im_end|>")
        else:
            op = getattr(parser, "think_open", None) or getattr(self.template, "think_open", None) or "<think>"
            cl = getattr(parser, "think_close", None) or getattr(self.template, "think_close", None) or THINK_END
            think_m = (op,) if isinstance(op, str) and op else ("<think>",)
            ans_m = (cl,) if isinstance(cl, str) and cl else (THINK_END,)
            tool_m = (CALL_START, "<|tool_call|>", "<|call|>", "<function_calls>")
            end_m = ("</tool_call>", "<|/tool_call|>", "</function_calls>", "<|im_end|>", "<|endoftext|>")
        out: dict[str, list[int]] = {}
        for key, markers in (("phase_think_ids", think_m), ("phase_ans_ids", ans_m),
                             ("phase_tool_ids", tool_m), ("phase_end_ids", end_m)):
            ids: list[int] = []
            for m in markers:
                tid = self._single_special_token_id(m)
                if tid is not None and tid not in ids:
                    ids.append(tid)
            if ids:
                out[key] = ids
        return out

    _PHASE_OVERRIDE_KEYS = (
        "thinking_temperature", "think_temperature", "think_top_p", "think_penalty_present", "tool_temperature",
    )
    _EDT_OVERRIDE_KEYS = ("edt", "edt_min", "edt_max", "edt_kref")

    def _base_sampling_for_mode(self, mode: str, thinking: bool, greedy: bool) -> dict[str, Any]:
        if mode == option_values.SAMPLING_GREEDY:
            return {"temperature": 0.0}
        if mode == option_values.SAMPLING_AUTO:
            return auto_base_sampling(self.model_arch, thinking, greedy=greedy,
                                      custom_base_temp=self.custom_base_temp)
        return model_card_sampling(self.model_arch, thinking, greedy=greedy)

    def _strip_lower_phase_and_edt(self, acc: dict[str, Any], upper: dict[str, Any]) -> None:
        if upper.get("temperature") is None:
            return
        if upper.get("edt") is not True:
            for k in self._EDT_OVERRIDE_KEYS:
                acc.pop(k, None)
        for k in self._PHASE_OVERRIDE_KEYS:
            if k not in upper:
                acc.pop(k, None)

    def _default_sampling_for(self, thinking: bool, *layers,
                              top_layer: dict[str, Any] | None = None) -> dict[str, Any]:
        """Resolve merged default sampling layers (below `top_layer`) under the active sampling_mode."""
        all_layers = (top_layer, *layers) if top_layer is not None else layers
        if self.mtp_greedy and not request_asks_sampling(*all_layers):
            return {}
        valid = self.sampling_mode in option_values.SAMPLING_MODES
        base_mode = self.sampling_mode if valid else option_values.SAMPLING_CARD
        greedy = asks_greedy(*all_layers)
        acc = self._base_sampling_for_mode(base_mode, thinking, greedy)
        for raw_layer in reversed(layers):
            if not isinstance(raw_layer, dict):
                continue
            clean = {k: v for k, v in raw_layer.items() if v is not None}
            if not clean:
                continue
            l_mode = clean.get("sampling_mode")
            if l_mode in option_values.SAMPLING_MODES:
                acc = self._base_sampling_for_mode(l_mode, thinking, greedy)
            self._strip_lower_phase_and_edt(acc, clean)
            acc.update(clean)
        if isinstance(top_layer, dict):
            top_clean = {k: v for k, v in top_layer.items() if v is not None}
            t_mode = top_clean.get("sampling_mode")
            if t_mode in option_values.SAMPLING_MODES:
                acc = self._base_sampling_for_mode(t_mode, thinking, greedy)
            self._strip_lower_phase_and_edt(acc, top_clean)
        return acc

    def _tool_call_opener_ids(self) -> list[int]:
        """Single-token tool-call opener IDs to mask via logit_bias when tool_choice is 'none'."""
        info = getattr(self.engine, "info", {}) or {}
        if info.get("logit_bias") != 1 or self.tok is None:
            return []
        tokens = getattr(self.tok, "tokens", None)
        n_vocab = len(tokens) if tokens else None
        ids: list[int] = []
        for marker in (CALL_START, "<|tool_call|>", "<|call|>", "<function_calls>"):
            try:
                tids = self.tok.encode(marker, parse_special=True)
            except Exception:
                continue
            if isinstance(tids, list) and len(tids) == 1 and isinstance(tids[0], int):
                tid = tids[0]
                if tid >= 0 and (n_vocab is None or tid < n_vocab) and tid not in ids:
                    ids.append(tid)
        return ids

    def _loop_noted(self, act, written: int):
        """A loop the guard broke: a line in the server window, and the Monitor's count."""
        print(f"[xestrata] loop guard: {act.describe()}"
              f"{' (now ' + format(written, ',') + ' tokens)' if act.kind != loop_guard.STOP else ''}", flush=True)
        with self.status_lock:
            c = self.loop_guard_counts
            c["detected"] += 1
            c[{loop_guard.PENALTY: "penalised", loop_guard.CLOSE_THINKING: "thinking_closed",
               loop_guard.STOP: "stopped"}[act.kind]] += 1

    def run(self, ids, thinking, tools, max_new, sampling, cancel, force=None,
            declared_only=False, deferred=False, auto_ctx=None,
            live: live_mod.LiveRequest | None = None) -> Iterator[tuple[str, object]]:
        """Yields ("event", Event) as text arrives, then ("done", {"finish": .., "completion_tokens": ..}).
        `force` (forced_call): the opening of the call the reply must make - see prepare().  `deferred` (Anthropic's
        tool search): a call for an undeclared name is a call too - see anthropic_tools."""
        strict = (sampling or {}).get("strata_strict_tools")
        if strict:                     # the strict tools' calls, checked before they are sent (check_strict)
            rest = {k: v for k, v in sampling.items() if k != "strata_strict_tools"}
            yield from checked_calls(self.run(ids, thinking, tools, max_new, rest, cancel, force, declared_only,
                                              deferred, auto_ctx=auto_ctx, live=live),
                                     strict)
            return
        gate = self.key_limits
        counted = False
        try:
            if gate is not None:
                gate.acquire(getattr(cancel, "_xestrata_key", None), cancel=cancel,
                             deadline=None if self.queue_timeout_s is None else time.monotonic() + self.queue_timeout_s)
                counted = True
            yield from self._run(ids, thinking, tools, max_new, sampling, cancel, force, declared_only, deferred,
                                 auto_ctx=auto_ctx, live=live)
        finally:
            if counted and gate is not None:
                gate.release(getattr(cancel, "_xestrata_key", None))

    def _run(self, ids, thinking, tools, max_new, sampling, cancel, force=None,
             declared_only=False, deferred=False, auto_ctx=None,
             live: live_mod.LiveRequest | None = None) -> Iterator[tuple[str, object]]:
        # the model card's sampling for this thinking state, then the config's block, then the Chat settings shared with
        # apps; the request's own fields win over all of them
        defaults = self._default_sampling_for(thinking, self.shared, self.sampling_defaults, top_layer=sampling)
        if defaults:                   # the request's own fields win (explicit 0 stays greedy)
            req_values = {k: v for k, v in (sampling or {}).items() if v is not None}
            sampling = {**defaults, **req_values}
        # parallel_tool_calls: false (OpenAI) / tool_choice.disable_parallel_tool_use (Anthropic): the reply ends with
        # its first call, a whole one (finish "stop", so the call is the reply's tool_calls / tool_use)
        choice = (sampling or {}).get("tool_choice")
        one_call = (sampling or {}).get("parallel_tool_calls") is False or \
            isinstance(choice, dict) and choice.get("disable_parallel_tool_use") is True
        # a tool_choice that names a tool (its opening forced): the reply's one call is that tool's - a call of another
        # (one written in the thinking, or after the forced one) stays text, as an undeclared tool's does
        kind, only = tool_choice_of(choice)
        if force and kind == "named":
            if isinstance(choice, dict) and isinstance(choice.get("namespace"), str):   # Responses' namespace.name
                only = f"{choice['namespace']}.{only}"
            tools = [t for t in tools or [] if isinstance(t, dict) and t.get("name") == only]
            declared_only = one_call = True
        # #123: read after the merge, so a budget shared through POST /settings is seen like the other keys
        # the Harmony format writes its reasoning in a channel: the budget's and the loop recovery's closing text is
        # Qwen's <think> form, so neither applies to it
        harmony = getattr(self.template, "harmony", False)
        inkling = getattr(self, "inkling", False) or getattr(self.template, "inkling", False)
        think_budget = (thinking or inkling) and not harmony
        if live is not None:
            live.thinking = bool(think_budget)
            live.state = "queued"
        budget = self.reasoning_budget(sampling, announce=True) if think_budget else None
        room_cap = INKLING_ROOM_MIN_CAP if inkling else ANSWER_ROOM_MIN_CAP
        if think_budget and not budget and self.answer_room and max_new and max_new >= room_cap:
            # 0.1.45 (upstream d0e990ba): max_tokens counts the thinking too.  A client that caps the reply at 8192
            # (the desktop agent's harness sends max_completion_tokens: 8192 on every request) and a task the model
            # thinks long about got the cut-off in the middle of the thinking and NO answer.  So thinking is closed
            # early enough to leave the answer its quarter of the cap (the budget's wrap-up: a short closing sentence,
            # </think>, the answer).  A request with a budget of its own, or max_tokens below ANSWER_ROOM_MIN_CAP, is
            # left as it was.
            budget = max_new - min(max(ANSWER_RESERVE_MIN, max_new // 4), max_new // 2)
            if max_new <= 32768 and not inkling:
                print(f"[xestrata] thinking limited to {budget} of max_tokens {max_new} so the answer has room "
                      "(\"answer_room\": false in the config turns this off)", flush=True)
        if budget and max_new and max_new > 0:
            # #984: a budget at or near max_tokens never fires before the reply is cut off while still thinking, so
            # it has no answer.  Close the thinking early enough to leave room for one.
            reserve = min(max(ANSWER_RESERVE_MIN, max_new // 4), max_new // 2)
            if budget > max_new - reserve:
                if not inkling:
                    print(f"[xestrata] thinking capped at {max_new - reserve} of max_tokens {max_new} to leave room "
                          f"for the answer (budget {budget})", flush=True)
                budget = max(1, max_new - reserve)
        reader = GlmOutputParser if getattr(self.template, "call_form", "qwen") == "glm" else OutputParser
        # the Inkling reader wraps the parser and forwards its attributes; it shares no type with these two readers
        parser: Any = (HarmonyParser(thinking=thinking, tools=tools) if harmony else
                       reader(thinking=thinking, tools=with_history_tools(tools, sampling), stream_tools=True,
                              recover=self.tool_call_recovery, declared_only=declared_only,
                              # #4622: well-formed call of an undeclared name is a call too, opt-in as deferred tool
                              deferred=deferred or self.undeclared_tool_calls == "call"))
        if getattr(self.template, "inkling", False):    # Inkling-2-Mini's channel tokens (serve/inkling_dialect.py)
            parser = inkling_kind.Reader(parser)
        elif getattr(self.template, "ernie5_5", False):  # ERNIE 5.5's dialect (serve/ernie5_5_dialect.py)
            parser = ernie5_5_kind.Reader(parser)
        if isinstance(sampling, dict):
            eff_t = sampling.get("temperature")
            if isinstance(eff_t, (int, float)) and not isinstance(eff_t, bool) and float(eff_t) > 0.0:
                wants_phase = any(
                    sampling.get(k) is not None for k in (
                        "thinking_temperature", "think_temperature", "think_top_p", "think_penalty_present",
                        "tool_temperature"
                    )
                ) or sampling.get("edt") is True
                if wants_phase:
                    phase_ids = self._phase_token_ids(parser, inkling=inkling)
                    if phase_ids:
                        sampling = {**phase_ids, **sampling}
        detok, n, finish = Detokenizer(self.tok), 0, "length"
        run_tok, run_len, repeated = None, 0, False     # #606: the current run of one repeated token
        # the loop guard (serve/loop_guard.py): every id goes through it before the parser; it holds back a short
        # tail that could still be a loop's repeats.  Harmony's thinking is not closed by the server (its closing
        # text is channel-structured), so there a loop in the thinking only gets the penalty.
        in_think_start = parser.state == "reasoning" or getattr(parser, "reasoning_now", False)
        guard = loop_guard.ToolSafeGuard(
            in_think_start,
            pieces=self._guard_pieces,
            can_close=not harmony,
            think_penalties=loop_guard.think_penalties_setting(),
        ) if self._loop_guard_on(sampling) else None
        guard_stopped = False                           # the guard ended the answer (a loop that came back)
        # the script guard (serve/script_guard.py): its bias applies from where the thinking ends
        sg, auto_sg = self._script_guard(sampling, ids, auto_ctx, tools=tools, force=force, harmony=harmony)
        thinking_n = 0                                  # tokens written while thinking (Responses' reasoning_tokens)
        stop_list = stop_strings(sampling)
        stops = StopMatcher(stop_list) if stop_list else None

        def cut(evs):
            """The events with the answer's text cut at a stop string (OpenAI stop, Anthropic stop_sequences)."""
            if stops is None:
                return evs
            out = []
            for ev in evs:
                if stops.hit is not None:
                    break                               # nothing after the stop string is sent
                if ev.kind == "content":
                    text = stops.push(ev.text or "")
                    if text:
                        out.append(Event("content", text))
                    continue
                held = stops.flush()                    # a stop string does not run across a tool call or thinking
                if held:
                    out.append(Event("content", held))
                out.append(ev)
            return out
        opening, written = [], ""                       # without thinking the prompt ends with the forced opening:
        if force and not thinking:                      # the parser reads it as if the model had written it
            written = force                             # (a grammar's prefix: the reply starts with it)
            opening, force = parser.feed(force), None
        # a forced call waiting for the thinking to end: the model's own call opening (one token, Qwen's <tool_call>)
        # is not taken there, and the forced opening goes in its place - else the model's call, of a tool the force
        # does not name (one it made up), dropped the force and was refused as undeclared, and nothing was called
        enc = self.tok.encode(CALL_START, parse_special=True) if force else []
        call_tok = enc[0] if len(enc) == 1 else None
        tail = ""                                       # the last characters written (the newlines before a call)
        one_done = False                                # one_call: the reply's one call has been written
        answered, close_retried = False, False          # #1053: content or a call came out; the thinking was closed
        nf_retried = False                              # #879: the request was sent again after non-finite logits
        timings, before = None, None                    # this request's timings; the engine's `last` before it
        recovery_count, reasoning_text, repeat_coverage = 0, "", 0.0
        looped, next_loop_check = False, LOOP_CHECK_EVERY       # #728: reasoning that repeats whole passages
        raw_ids: list = []                              # every generated id (XESTRATA_DEBUG: dump raw model text)
        # upstream b3c633868 (#3040): the engine's batch slots refused the request before it read anything, so its
        # row is an error and no completed request
        admission_rejected = False
        emb, self.embeddings.path = getattr(self.embeddings, "path", None), None   # this run's to delete now
        img_keys, self.embeddings.keys = getattr(self.embeddings, "keys", None), None
        head_tokens, self.embeddings.head_tokens = getattr(self.embeddings, "head_tokens", 0), 0
        first_user = getattr(self.embeddings, "first_user", None)
        self.embeddings.first_user = None
        if first_user is not None:
            sampling = {**(sampling or {}), "xestrata_first_user": first_user}
        if emb and img_keys:
            sampling = {**(sampling or {}), "strata_img_keys": img_keys}   # #2228: sent beside the embeddings file
        if isinstance(head_tokens, int) and head_tokens > 0 and "xestrata_head_tokens" not in (sampling or {}):
            sampling = {**(sampling or {}), "xestrata_head_tokens": head_tokens}
        # Dual-coda Loop adapters with bypass_effort_off=1 bypass the recurrent passes when thinking/effort is off.
        engine_info = getattr(self.engine, "info", None) or {}
        if (not thinking and engine_info.get("loop_bypass_effort_off") == 1 and
                "loop_passes" not in (sampling or {}) and "xestrata_loop_passes" not in (sampling or {})):
            sampling = {**(sampling or {}), "xestrata_loop_passes": 1}
        # Only a DONE line replaces engine.last, so a request that died, errored or was disconnected must not have
        # the PREVIOUS request's decode figures recorded as its own: each pass keeps its own DONE (a segment) if
        # one arrived.  A reasoning-budget continuation is another native generation, not another API request,
        # so the generated reasoning must not become this request's cached input (#615).
        segments: list = []
        trace = getattr(self.request_trace, "record", None)
        waiting = time.perf_counter()
        tokenize_ms = getattr(self.prep_timings, "tokenize_ms", None)
        vision_ms = getattr(self.prep_timings, "vision_ms", 0.0)
        self.prep_timings.tokenize_ms = None
        self.prep_timings.vision_ms = 0.0
        ka = getattr(self, "keep_awake", None)
        ka_held = False
        # #465: with "parallel" (the engine's batch slots) requests run at once: each keeps its own status and rate
        # window (self.status says busy while any runs); one at a time they are self.status / self.rate, as before
        par = bool(getattr(self.engine, "batch", 0))
        st: dict = {} if par else self.status
        rate = collections.deque(maxlen=32) if par else self.rate
        with self.status_lock:
            self.status["queued"] += 1
        try:
            if ka is not None:
                ka.acquire()
                ka_held = True
            # --batch: the engine runs several requests at once (StrataEngine.generate_batched orders them)
            turn = contextlib.ExitStack()
            if not par:
                # #1619: a request waiting for the single turn sends a keep-alive every QUEUE_BEAT_S, so a client with
                # a stream idle timeout does not abort a healthy queued request (and its retry read the prompt again);
                # a client that left while queued gives its place up instead of taking the turn only to cancel there
                got = False
                try:
                    while not got:
                        got = self.fifo.acquire(timeout=QUEUE_BEAT_S)
                        if got:
                            turn.callback(self.fifo.release)
                        elif cancel.is_set():
                            break
                        else:
                            yield "ping", None
                except BaseException:                    # the consumer closed us at a ping: no longer queued
                    with self.status_lock:
                        self.status["queued"] -= 1
                    raise
                if not got:                              # cancelled while queued
                    with self.status_lock:
                        self.status["queued"] -= 1
                    yield "done", {"finish": "cancel", "completion_tokens": 0, "reused": 0, "timings": None,
                                   "reasoning_tokens": 0, "reasoning_recoveries": 0}
                    return
            with turn:
                try:
                    with self.status_lock:
                        if trace is not None:
                            trace["queue_s"] += round(time.perf_counter() - waiting, 3)
                            trace["state"] = "generating"
                        if not par:
                            self.status["queued"] -= 1
                    # issue #27: it died in an earlier request (or was unloaded) - start it again instead of failing
                    # (parallel requests do not hold the fifo: one of them starts it, the others wait for that).
                    # #1603: a parallel request stays counted as queued until it is registered as running below -
                    # waiting here for the fifo (an image encode, a /v1/vram resize) left it neither - and one on a
                    # loaded engine has nothing to start, so it does not wait for the fifo at all
                    try:
                        if not par:
                            self.ensure_loaded()
                        elif not (self.loaded() and not self._vision_down()):
                            with self.fifo:
                                self.ensure_loaded()
                    except BaseException:
                        if par:
                            with self.status_lock:
                                self.status["queued"] -= 1
                        raise
                    with self.status_lock:
                        if par:
                            self.status["queued"] -= 1
                        st.update(busy=True, phase="reading the prompt", prompt_tokens=len(ids),
                                  generated=0, started=time.time(), first_token=None, tool=None, tail="",
                                  max_tokens=max_new, reasoning_recoveries=0, thinking_budget=budget)
                        if par:
                            self.live_reqs[id(st)] = (st, rate)
                            self.status.update(st)
                        self.last_request_at = time.time()
                        rate.clear()                    # the previous request's samples must not leak into this one
                    before = getattr(self.engine, "last", None)
                    last_print = time.time()
                    if live is not None:
                        live.state = "prompt"
                    prompt, thought, wraps, pass_n = ids, 0, 0, 0  # thought: reasoning tokens; wraps: wrap-ups
                    think_fences, think_fence_carry = 0, ""        # --thinking-max-codeblocks counter
                    answer_now_done = False                        # POST /v1/answer_now already applied once
                    asked_answer_now, codeblock_capped = False, False
                    reopen_ban_id: int | None = None               # reasoning_no_reopen: banned opener token after wrap
                    if (not thinking and tools and not harmony
                            and (getattr(self.engine, "info", {}) or {}).get("logit_bias") == 1):
                        reopen_ban_id = self._thinking_opener_token(parser, inkling)
                    tool_ban_ids: list[int] = self._tool_call_opener_ids() if kind == "none" else []
                    for ev in opening:
                        yield "event", ev
                    while True:
                        segment_before = getattr(self.engine, "last", None)
                        segments_before = len(segments)     # (#879: a pass sent again leaves no segment)
                        if isinstance((sampling or {}).get("strata_grammar"), dict) and (raw_ids or written):
                            # a pass that continues the reply (a budget's wrap-up, a forced call's opening, the
                            # thinking closed): the grammar goes on from what the reply holds so far
                            sampling = {**sampling, "strata_grammar": {
                                **sampling["strata_grammar"], "prefix": written + self.tok.decode(raw_ids)}}
                        # the loop guard's short repetition penalty after a loop: an engine call of its own, which
                        # ends where it ends (the request's own sampling after it); else the request's sampling
                        # the room this pass has: the reply's own, and the context's (a pass after the server wrote
                        # into the reply - a forced call's opening, a wrap-up - reads it encoded whole, which can be a
                        # token or two longer than the pieces counted, and the engine refuses prompt + max_new + 8 over
                        # its context)
                        left = max_new - n
                        ctx = getattr(self.engine, "max_context", 0) or 0
                        if ctx:
                            left = min(left, ctx - CTX_SLACK - len(prompt))
                        if left < 1:
                            finish = "length"
                            break
                        if (sg is None and auto_sg is not None and auto_sg.state == "armed"
                                and auto_sg.lang is not None and not cancel.is_set()
                                and _auto_safe_boundary(parser, harmony) and not detok.pending()
                                and (stops is None or (stops.hit is None and not stops.held))
                                and script_guard.in_code_state(self.tok, raw_ids)[1] == 0):
                            built = self._build_auto_guard(auto_sg.lang, auto_sg.want, ids)
                            if built is not None:
                                sg = built
                                sg.active = True
                                auto_sg.state = "active"
                            else:
                                auto_sg.state = "off"
                        smp_call, n_call = guard.sampling(sampling, n, left) if guard is not None \
                            else (sampling, left)
                        if guard is not None and guard.events:
                            # after a loop the rest of the reply routes the experts exactly: the engine's
                            # XESTRATA_ROUTE_PRIOR bias towards the experts in VRAM can hold a loop
                            smp_call = {**(smp_call or {}), "strata_route_prior": False}
                        if sg is not None:
                            # (the thinking may have been closed by the server: a budget's wrap-up, the loop guard)
                            sg.active = sg.active or parser.state not in ("reasoning", "rcall")
                            sg.restart = False
                            smp_call, n_call = sg.sampling(smp_call, n_call, raw_ids)
                        if reopen_ban_id is not None or tool_ban_ids:
                            merged_bias = bias_api.normalize((smp_call or {}).get("logit_bias"))
                            if reopen_ban_id is not None:
                                merged_bias[reopen_ban_id] = -100.0
                            for tid in tool_ban_ids:
                                merged_bias[tid] = -100.0
                            smp_call = {**(smp_call or {}), "logit_bias": merged_bias}
                        if ((pass_n or envvars.get("INKLING_PROMPT_CKPT") == "0") and self.inkling
                                and str((getattr(self.engine, "info", None) or {}).get("ckpt_key")) == "1"):
                            smp_call = {**(smp_call or {}), KEEP_CKPT_KEY: True}
                        pass_n += 1
                        n_pass = n
                        gen = self.engine.generate(prompt, n_call, smp_call, cancel, embeddings=emb) if emb \
                            else self.engine.generate(prompt, n_call, smp_call, cancel)
                        stream = loop_guard.HeldStream(guard, gen, self.stop_ids, n) if guard is not None else None
                        recover_prompt = None
                        loop_close_think = False        # #12: passage-level thinking repetition auto-close
                        seg, wrap, leaving = [], False, False   # this pass's tokens; the budget is reached; closed
                        nonfinite = False               # #879: the engine ended this pass on non-finite logits
                        opens = False                   # the thinking is over: write the forced call's opening
                        try:
                            # A value the frontend holds back (a tool call's array or object argument is sent
                            # whole, once complete) can keep the stream silent for minutes while tokens are
                            # generated; a client's idle timeout then ends the request.  Send the same keep-alive
                            # the engine's heartbeat sends when nothing has gone out for KEEPALIVE_S.
                            last_out = time.perf_counter()
                            for t in (stream if stream is not None else gen):
                                if t is None:               # heartbeat while the engine is quiet
                                    last_print = self._progress(last_print, st=st)
                                    last_out = time.perf_counter()
                                    yield "ping", None
                                    continue
                                n += 1
                                if trace is not None and trace["first_token_s"] is None:
                                    with self.status_lock:
                                        trace["first_token_s"] = round(time.perf_counter() - trace["_clock"], 3)
                                if t in self.stop_ids:
                                    if force and parser.state == "reasoning" and parser.buf == THINK_END:
                                        opens = True    # #537: the held </think> was the end: the call opens there
                                        break
                                    finish = "stop"
                                    raw_ids.append(t)
                                    break
                                if force and t == call_tok and parser.state == "content":
                                    opens = True        # the model opens a call before the forced one: that one here
                                    break
                                raw_ids.append(t)
                                seg.append(t)
                                thinking_n += (
                                    parser.state in ("reasoning", "rcall")
                                    or getattr(parser, "reasoning_now", False)
                                )
                                run_len = run_len + 1 if t == run_tok else 1
                                run_tok = t
                                if self.repeat_stop_tokens and run_len >= self.repeat_stop_tokens:
                                    repeated = True     # #606: a degenerate output, not an answer: end it here
                                    break
                                was_pending = detok.pending()
                                piece = detok.push(t)
                                if sg is not None and sg.active:
                                    if piece and sg.banned(piece):
                                        start = sg.leak(was_pending, len(raw_ids) - 1, len(seg))
                                        with self.status_lock:
                                            self.script_guard_counts["passed" if start is None else "rewinds"] += 1
                                        if start is not None:
                                            # spelt in byte tokens, none of them sent yet: they are dropped and the
                                            # engine writes this place again with the first of them banned
                                            drop = len(raw_ids) - start
                                            sg.ban_next, sg.restart = raw_ids[start], True
                                            del raw_ids[start:], seg[-drop:]
                                            n -= drop
                                            detok = Detokenizer(self.tok)
                                            break
                                        print(f"[xestrata] script guard: let {piece!r} through at {n} tokens (after "
                                              f"{sg.rewinds} rewinds, or part of it was sent)", flush=True)
                                    sg.follow(was_pending, piece, detok.pending(), len(raw_ids) - 1)
                                tail = (tail + piece)[-2:]
                                evs = cut(parser.feed(piece))
                                self._note(n, evs, st, rate)
                                last_print = self._progress(last_print, st=st)
                                for ev in evs:
                                    if self.reasoning_loop_recovery and ev.kind == "reasoning":
                                        reasoning_text += ev.text or ""
                                    if ev.kind in ("content", "tool_start", "tool_call"):
                                        answered = True
                                    yield "event", ev
                                if evs:
                                    last_out = time.perf_counter()
                                elif time.perf_counter() - last_out >= KEEPALIVE_S:
                                    last_out = time.perf_counter()
                                    yield "ping", None
                                one_done = one_done or one_call and any(ev.kind == "tool_call" for ev in evs)
                                if stops is not None and stops.hit is not None or one_done:
                                    finish = "stop"         # gen.close() below STOPs the engine, as for a stop token
                                    break
                                if auto_sg is not None and auto_sg.state == "pending":
                                    auto_sg.observe(
                                        _auto_in_content(parser, harmony),
                                        [ev.text for ev in evs if ev.kind == "content" and ev.text],
                                    )
                                in_reasoning = parser.state == "reasoning" or getattr(parser, "reasoning_now", False)
                                if live is not None:
                                    live.state = "thinking" if in_reasoning else "answering"
                                if not in_reasoning:
                                    if think_fences or think_fence_carry:
                                        think_fences, think_fence_carry = 0, ""
                                elif think_budget and self.thinking_max_codeblocks and piece:
                                    scan = think_fence_carry + piece
                                    pos_f = 0
                                    while True:
                                        idx_f = scan.find("```", pos_f)
                                        if idx_f < 0:
                                            break
                                        think_fences += 1
                                        pos_f = idx_f + 3
                                    rem_f = scan[pos_f:]
                                    think_fence_carry = rem_f[-2:] if rem_f.endswith("`") else ""
                                    if ((think_fences // 2) >= self.thinking_max_codeblocks
                                            and (think_fences % 2) == 0
                                            and not parser.buf and not detok.pending()):
                                        wrap = codeblock_capped = True
                                        think_fences, think_fence_carry = 0, ""
                                        break
                                if (think_budget and live is not None and not answer_now_done
                                        and live.answer_now.is_set() and in_reasoning
                                        and not parser.buf and not detok.pending()):
                                    wrap = asked_answer_now = True
                                    break
                                if (self.reasoning_loop_recovery and not harmony and not recovery_count
                                        and in_reasoning
                                        and n >= next_loop_check and not parser.buf and not parser.pending
                                        and not detok.pending()):
                                    next_loop_check = n + LOOP_CHECK_EVERY
                                    repeat_coverage = reasoning_repeat_coverage(reasoning_text)
                                    if repeat_coverage >= LOOP_COVERAGE:
                                        if self.reasoning_loop_recovery == "stop":
                                            looped = True        # #728: end the reply here, as for a repeated token
                                            break
                                        if self.reasoning_loop_recovery == "close":
                                            loop_close_think = True   # #12: close thinking and continue to the answer
                                            break
                                        if not emb:              # "recover": not for a request with pictures
                                            recover_prompt = focused_recovery_prompt(self.tok, ids, raw_ids)
                                            if recover_prompt is not None:
                                                break
                                if budget and (parser.state == "reasoning" or getattr(parser, "reasoning_now", False)):
                                    thought += 1
                                    # at a clean point: no tag held back, no character split across tokens
                                    if thought >= budget and not parser.buf and not detok.pending():
                                        wrap = True
                                        break
                                if force:
                                    if any(ev.kind in ("tool_start", "tool_call") for ev in evs):
                                        force = None    # the model is writing a call of its own
                                    elif parser.state == "content" and not parser.buf and not detok.pending():
                                        opens = True
                                        break
                                if (sg is not None and not sg.active and parser.state not in ("reasoning", "rcall")
                                        and not parser.buf and not detok.pending()):
                                    sg.active = sg.restart = True   # the thinking is over: the answer with the bias
                                    break
                                if (sg is None and auto_sg is not None and auto_sg.state == "armed"
                                        and auto_sg.lang is not None and not cancel.is_set()
                                        and _auto_safe_boundary(parser, harmony) and not detok.pending()
                                        and (stops is None or (stops.hit is None and not stops.held))
                                        and (stream is None or not stream.draining)
                                        and n < max_new
                                        and (ctx == 0 or ctx - CTX_SLACK - len(prompt) - len(seg) >= 1)
                                        and script_guard.in_code_state(self.tok, raw_ids)[1] == 0):
                                    built = self._build_auto_guard(auto_sg.lang, auto_sg.want, ids)
                                    if built is not None:
                                        sg = built
                                        sg.active = sg.restart = True
                                        auto_sg.state = "active"
                                        break
                                    auto_sg.state = "off"
                        except EngineNonFinite:
                            nonfinite = True
                        except EngineDied as e:
                            finish = "error"
                            self._say_died(e)
                            raise
                        except ValueError as e:             # the engine's ERR line (it may have ended after it)
                            finish = "error"
                            print(f"[xestrata] the engine reported an error: {e}", flush=True)
                            raise
                        except GeneratorExit:               # the client went away: an engine that never acknowledges
                            leaving = True                  # the STOP below is ended, but no error replaces this
                            raise
                        finally:
                            try:
                                # STOP+drain to THIS request's DONE while still holding the fifo, so a stop-token
                                # break can't leave the shared engine queue mid-drain for the next request to read as
                                # its own DONE (getattr: the engine's generate is typed as a plain Iterator)
                                getattr(gen, "close")()
                            except EngineSilent as e:   # #481: the STOP was never acknowledged: the engine is ended
                                finish = "error"
                                self._say_died(e)
                                if not leaving and not cancel.is_set():
                                    raise
                            segment_done = getattr(self.engine, "last", None)
                            if segment_done is not None and segment_done is not segment_before:
                                segments.append(dict(segment_done))
                        act = stream.act if stream is not None and stream.finished else None
                        if stream is not None and not stream.finished:
                            # the pass ended for a reason of its own (a stop string, the budget, an error): the ids
                            # it held were never read, so the guard starts again from what the reply holds
                            stream.guard.rewind(raw_ids)
                        if nonfinite and not cancel.is_set():
                            # #879: the engine emitted none of the poisoned window's tokens and reads its next prompt
                            # from token 0.  Nothing sent yet: the same request once more, unseen by the client
                            if n == 0 and not nf_retried:
                                nf_retried = True
                                # the retry reads from token 0: its DONE, not this one's, says what was reused
                                del segments[segments_before:]
                                print("[xestrata] the engine's logits became non-finite before the first token "
                                      "(upstream Strata #879); it dropped its cached state: sending the request again "
                                      "once", flush=True)
                                continue
                            finish = "error"
                            if n == 0:
                                print("[xestrata] the engine's logits became non-finite again on the retry (upstream "
                                      "Strata #879): the request ends with an error", flush=True)
                                raise EngineNonFinite("the model's output became non-finite (NaN) twice in a row "
                                                      "(upstream Strata #879); the engine has dropped its cached "
                                                      "state - send the request again")
                            # an error, as vLLM and llama.cpp end a reply their engine broke off: a stream gets its
                            # error event after the text it already has, a whole answer is not sent; a "length"
                            # finish would read as a reply cut at max_tokens
                            print(f"[xestrata] the engine's logits became non-finite after {n} tokens (upstream Strata "
                                  "#879): the request ends with an error; the engine dropped its cached state, so the "
                                  "next request reads its prompt from the start", flush=True)
                            raise EngineNonFinite(f"the model's output became non-finite (NaN) after {n} tokens "
                                                  "(upstream Strata #879); the engine has dropped its cached state - "
                                                  "send the request again")
                        if (sg is not None and (sg.restart or sg.one_token) and act is None and finish == "length"
                                and n < max_new and not cancel.is_set()
                                and not (wrap or opens or repeated or looped or loop_close_think or one_done)
                                and recover_prompt is None and (stops is None or stops.hit is None)):
                            prompt = prompt + seg       # the script guard's pass: the answer's, a rewind, one token
                            continue
                        if stream is not None and act is not None and not cancel.is_set():
                            g = stream.guard
                            # a loop: its repeats the client did not get are gone (never in seg); the engine goes on
                            # from what is kept - after the thinking closed, or with the short penalty - or it ends
                            extra = []
                            # (closed only where the parser is in the thinking too; else as the penalty)
                            in_think_now = parser.state == "reasoning" or getattr(parser, "reasoning_now", False)
                            closing = act.kind == loop_guard.CLOSE_THINKING and in_think_now
                            if act.kind == loop_guard.CLOSE_THINKING and not closing:
                                act = act._replace(kind=loop_guard.PENALTY)
                            if closing:
                                close_txt = self._reasoning_close_text(parser, inkling) + (force or "")
                                extra = self.tok.encode(close_txt, parse_special=True)
                                if max_new - n - len(extra) < 1:
                                    extra = []
                                else:
                                    force = None
                                for t in extra:
                                    n += 1
                                    raw_ids.append(t)
                                    g.follow(t)
                                    thinking_n += (
                                        parser.state in ("reasoning", "rcall")
                                        or getattr(parser, "reasoning_now", False)
                                    )
                                    evs = cut(parser.feed(detok.push(t)))
                                    self._note(n, evs, st, rate)
                                    for ev in evs:
                                        yield "event", ev
                            g.resume(raw_ids, act)
                            self._loop_noted(act, n)
                            if trace is not None:
                                trace["loop_guard"] = g.summary()
                            if act.kind == loop_guard.STOP:
                                finish, guard_stopped = "stop", True
                                break
                            if (closing and not extra) or n >= max_new:
                                break                   # no room left to answer: "length", as without the guard
                            if stops is not None and stops.hit is not None:
                                finish = "stop"
                                break
                            prompt = self._next_pass(ids, prompt + seg + extra, raw_ids)
                            continue
                        if (stream is not None and stream.finished and n_call < max_new - n_pass and seg
                                and finish == "length" and n < max_new and not cancel.is_set()
                                and not (wrap or opens or repeated or looped or loop_close_think or one_done)
                                and recover_prompt is None and (stops is None or stops.hit is None)):
                            prompt = prompt + seg       # the guard's penalty call ended: on with the request's own
                            continue
                        if loop_close_think and not cancel.is_set() and n < max_new:
                            # #12: passage-level thinking loop auto-close: close the thinking block cleanly and
                            # continue generating the answer with a loop-breaking penalty (never mutating request).
                            recovery_count += 1
                            close_txt = self._reasoning_close_text(parser, inkling) + (force or "")
                            extra = self.tok.encode(close_txt, parse_special=True)
                            if max_new - n - len(extra) < 1:
                                break
                            force = None
                            for t in extra:
                                n += 1
                                raw_ids.append(t)
                                if guard is not None:
                                    guard.follow(t)
                                thinking_n += (
                                    parser.state in ("reasoning", "rcall")
                                    or getattr(parser, "reasoning_now", False)
                                )
                                evs = cut(parser.feed(detok.push(t)))
                                self._note(n, evs, st, rate)
                                for ev in evs:
                                    yield "event", ev
                            if stops is not None and stops.hit is not None:
                                finish = "stop"
                                break
                            rp = float((sampling or {}).get("repetition_penalty") or 1.0)
                            if rp < loop_guard.LOOP_PENALTY or not (sampling or {}).get("penalty_last_n"):
                                sampling = {
                                    **(sampling or {}),
                                    "repetition_penalty": max(rp, loop_guard.LOOP_PENALTY),
                                    "penalty_last_n": max(
                                        int((sampling or {}).get("penalty_last_n") or 0),
                                        loop_guard.PENALTY_MIN_N,
                                    ),
                                }
                            with self.status_lock:
                                st["reasoning_recoveries"] = recovery_count
                                self.loop_guard_counts["thinking_closed"] += 1
                            if trace is not None:
                                trace["reasoning_recoveries"] = recovery_count
                                trace["reasoning_repeat_coverage"] = round(repeat_coverage, 3)
                            print(f"[xestrata] repeated reasoning detected at {n} tokens "
                                  f"(coverage={repeat_coverage:.3f}); auto-closing thinking to answer "
                                  "(reasoning_loop_recovery: \"close\")", flush=True)
                            prompt = self._next_pass(ids, prompt + seg + extra, raw_ids)
                            finish = "length"
                            continue
                        if recover_prompt is not None and not cancel.is_set() and n < max_new:
                            recovery_count += 1
                            # Only the two settings that keep the same words coming are raised (temperature to at
                            # least 1.0, presence penalty to at least 1.5): a client's top_p and top_k are never
                            # touched, and its own request dict is copied, not changed.
                            want = (max(1.0, float((sampling or {}).get("temperature") or 0)),
                                    max(1.5, float((sampling or {}).get("presence_penalty") or 0)))
                            if want != tuple(float((sampling or {}).get(k) or 0)
                                             for k in ("temperature", "presence_penalty")):
                                sampling = {**(sampling or {}), "temperature": want[0], "presence_penalty": want[1]}
                            prompt = recover_prompt
                            with self.status_lock:
                                st["reasoning_recoveries"] = recovery_count
                            if trace is not None:
                                trace["reasoning_recoveries"] = recovery_count
                                trace["reasoning_repeat_coverage"] = round(repeat_coverage, 3)
                            print(f"[xestrata] repeated reasoning detected at {n} tokens "
                                  f"(coverage={repeat_coverage:.3f}); resuming the same output with the low-effort "
                                  "instruction (reasoning_loop_recovery)", flush=True)
                            continue
                        if (inkling and finish == "stop" and not close_retried and not answered and not wrap
                                and not opens and not repeated and not looped
                                and (stops is None or stops.hit is None) and not cancel.is_set()
                                and max_new - n > 8):
                            # #6612 / #6620: Inkling ended on its stop token with no visible answer or tool call.
                            # Close thinking if open, open the text turn, and continue once.
                            close_retried = True
                            in_think = getattr(parser, "reasoning_now", False)
                            extra = self.tok.encode(
                                ("<|end_message|>" if in_think else "") + INKLING_ANSWER_OPENER, parse_special=True)
                            if max_new - n - len(extra) >= 1:
                                print("[xestrata] the reply ended with no answer"
                                      + (" inside its thinking" if in_think else "")
                                      + ": opening the answer and continuing once", flush=True)
                                for t in extra:
                                    n += 1
                                    raw_ids.append(t)
                                    thinking_n += (
                                        parser.state in ("reasoning", "rcall")
                                        or getattr(parser, "reasoning_now", False)
                                    )
                                    evs = cut(parser.feed(detok.push(t)))
                                    self._note(n, evs, st, rate)
                                    for ev in evs:
                                        yield "event", ev
                                prompt = self._next_pass(ids, prompt + seg + extra, raw_ids)
                                finish = "length"
                                continue
                        if (self.reasoning_close_retry and thinking and not harmony and finish == "stop"
                                and not close_retried
                                and not answered and not wrap and not opens and parser.state == "reasoning"
                                and parser.buf != THINK_END         # #537: not after a held </think>, the end
                                and (stops is None or stops.hit is None) and not cancel.is_set()):
                            # #1053: the model wrote its reasoning and stopped before </think>: the client would get
                            # an empty answer.  Close the thinking once and let it answer.
                            close_retried = True
                            extra = self.tok.encode(self._reasoning_close_text(parser, inkling), parse_special=True)
                            if max_new - n - len(extra) >= 1:
                                print("[xestrata] the reply ended inside its thinking with no answer: closing the "
                                      "thinking once and continuing (reasoning_close_retry)", flush=True)
                                for t in extra:
                                    n += 1
                                    raw_ids.append(t)
                                    thinking_n += (
                                        parser.state in ("reasoning", "rcall")
                                        or getattr(parser, "reasoning_now", False)
                                    )
                                    evs = cut(parser.feed(detok.push(t)))
                                    self._note(n, evs, st, rate)
                                    for ev in evs:
                                        yield "event", ev
                                prompt = self._next_pass(ids, prompt + seg + extra, raw_ids)
                                finish = "length"
                                continue
                        if not (wrap or opens) or cancel.is_set():
                            break
                        # #123: the thinking reached reasoning_budget_tokens.  Close it the way the model would (a
                        # short wrap-up and </think>) and let it answer: the next pass's prompt is this one plus what
                        # was generated plus the wrap-up, so the engine continues from the prefix it already holds.
                        # A forced call (tool_choice) is opened the same way: after the wrap-up, or where the
                        # thinking ended, after the blank line the template puts before a call.
                        if wrap:
                            wraps += 1
                            reached = thinking_n if asked_answer_now else thought
                            opener = ""
                            if inkling and INKLING_REWRAP_BUDGET > 0 and budget and not asked_answer_now:
                                # #7084: keep Inkling's thinking budget armed if it opens a second thinking turn
                                budget = min(budget, INKLING_REWRAP_BUDGET)
                                st["thinking_budget"] = budget
                                thought = 0
                                if wraps >= 2 and not force:
                                    opener = INKLING_ANSWER_OPENER
                            else:
                                budget = st["thinking_budget"] = None
                            text = (getattr(parser, "wrap_up", None) or REASONING_WRAP_UP) + opener + (force or "")
                        else:
                            text = "\n" * (2 - (len(tail) - len(tail.rstrip("\n")))) + force
                        force = None
                        extra = self.tok.encode(text, parse_special=True)
                        short = getattr(parser, "wrap_up_short", None)
                        if wrap and short and max_new - n - len(extra) < max(8, (max_new - n) // 2):
                            extra = self.tok.encode(short + opener + (force or ""), parse_special=True)
                        if max_new - n - len(extra) < 1:
                            break                       # no room left to answer: "length", as without a budget
                        if wrap:
                            if self.reasoning_no_reopen and reopen_ban_id is None:
                                reopen_ban_id = self._reasoning_no_reopen_id(parser, inkling)
                            if asked_answer_now:
                                answer_now_done = True
                                asked_answer_now = False
                                if live is not None:
                                    live.state = "answering"
                                print(f"[xestrata] answer_now requested ({reached} thinking tokens): "
                                      "wrapping up the thinking", flush=True)
                            elif codeblock_capped:
                                codeblock_capped = False
                                print(f"[xestrata] thinking code-block limit reached "
                                      f"({self.thinking_max_codeblocks}): wrapping up the thinking", flush=True)
                            else:
                                print(f"[xestrata] thinking budget reached ({reached} tokens): wrapping up the thinking"
                                      + (" (a thinking turn the model opened again: the answer is opened too)"
                                         if opener else ""),
                                      flush=True)
                        for t in extra:
                            n += 1
                            raw_ids.append(t)
                            thinking_n += parser.state in ("reasoning", "rcall")
                            evs = cut(parser.feed(detok.push(t)))
                            self._note(n, evs, st, rate)
                            for ev in evs:
                                yield "event", ev
                        if stops is not None and stops.hit is not None:
                            finish = "stop"
                            break
                        prompt = self._next_pass(ids, prompt + seg + extra, raw_ids)
                    if cancel.is_set():
                        finish = "cancel"
                    elif not emb and hasattr(self, "conv_checkpoints"):
                        # #17: record completed conversation checkpoints for mid-prompt edit reuse
                        pin_tok = 0
                        pref = (sampling or {}).get("strata_prefix")
                        if isinstance(pref, dict) and isinstance(pref.get("tokens"), int):
                            pin_tok = pref["tokens"]
                        turn_id = getattr(self.engine, "TURN_ID", StrataEngine.TURN_ID)
                        self.conv_checkpoints.record_conversation(
                            list(ids) + raw_ids, turn_id=turn_id, prompt_len=len(ids), pin=pin_tok
                        )
                    if not cancel.is_set() and guard_stopped and not answered:
                        # the guard ended an answer that has no text yet: it says so instead of ending empty
                        for ev in cut([Event("content", LOOP_STOP_NOTE)]):
                            yield "event", ev
                    elif looped:
                        print(f"[xestrata] the thinking repeated the same passages (coverage={repeat_coverage:.3f}) at "
                              f"{n} tokens: ended as \"length\" (reasoning_loop_recovery: \"stop\" in "
                              "xestrata-<model>.json; remove it to turn this off)", flush=True)
                    elif repeated:
                        print(f"[xestrata] the reply repeated one token ({self.tok.decode([run_tok])!r}) "
                              f"{run_len} times in a row: ended as \"length\" (repeat_stop_tokens in "
                              "xestrata-<model>.json; 0 turns this off). If a new request with a short prompt does the "
                              "same, restart the server and report it (#606)", flush=True)
                except GpuBusy:
                    # upstream b3c633868 (#3040): a batch engine can use up its BGEN refusals before this request has
                    # been admitted.  The monitor keeps an error row, but it is not a completed generation: no prompt
                    # tokens and no part in the totals or the latencies.  A continuation after native work (a
                    # reasoning-budget pass) keeps the earlier accounting.
                    if not segments and n == 0:
                        admission_rejected = True
                        finish = "error"
                    raise
                except GeneratorExit:                   # the client disconnected mid-stream
                    finish = "disconnect"
                    raise
                finally:
                    # #266: settle this request's status, history and totals while still holding the fifo: once
                    # it is released the next request sets its own status, which this must not record or clear
                    totals_snap: dict[str, Any] | None = None
                    with self.status_lock:
                        if st.get("busy"):
                            last = request_stats(segments)          # only this request's own DONEs count
                            started = st.get("started", time.time())
                            cvec = (getattr(self.engine, "info", {}) or {}).get("cvec", 0)
                            loaded = str(cvec) not in ("0", "", "None")
                            hit_rate = round(last["hits"] / last["lookups"], 3) if last.get("lookups") else None
                            # #588: the share the GPU read over PCIe (--pcie-frac) or another GPU computed - not in
                            # the hit rate's lookups, which is the VRAM share of the rest (None: an older engine)
                            routed = (last.get("lookups") or 0) + (last.get("offloaded") or 0)
                            pcie_share = round(last["offloaded"] / routed, 3) \
                                if last.get("offloaded") is not None and routed else None
                            # #471: < len(ids) when cancelled mid-read; a refused admission read nothing (b3c633868)
                            seen = 0 if admission_rejected else prompt_tokens_seen(len(ids), last)
                            self.history.append({
                                "projection": ((sampling or {}).get("refusal_removal") is not False
                                               and (sampling or {}).get("experimental_speed_projection") is not False)
                                if loaded else None,
                                "time": started, "duration_s": round(time.time() - started, 1), "finish": finish,
                                "prompt_tokens": seen, "reused": last.get("reused"), "output_tokens": n,
                                # the request's whole prompt, and the tokens read of it (None: an older engine)
                                "prompt_total": len(ids), "prompt_read": last.get("prompt_read"),
                                "reasoning_recoveries": recovery_count,
                                "reasoning_repeat_coverage": round(repeat_coverage, 3),
                                "loop_guard": guard.summary() if guard is not None and guard.events else None,
                                "engine_generated": last.get("generated"),
                                "prompt_ms": last.get("prompt_ms"), "decode_ms": last.get("decode_ms"),
                                "ttft_ms": round((st["first_token"] - started) * 1000.0, 1)
                                if st.get("first_token") else None,
                                "tokenize_ms": tokenize_ms,
                                "vision_ms": vision_ms,
                                "decode_tok_s": round(last["generated"] / (last["decode_ms"] / 1000), 1)
                                if n and (last.get("generated") or 0) >= 2 and last.get("decode_ms") else None,
                                "hit_rate": hit_rate, "pcie_share": pcie_share, "ram_blobs": last.get("ram_blobs"),
                                "file_blobs": last.get("file_blobs"), "file_mb": last.get("file_mb"),
                                # #457: the speculative drafts from the DONE line (None: the engine did not say)
                                "drafts_offered": last.get("drafts_offered"),
                                "drafts_accepted": last.get("drafts_accepted")})
                            # upstream b3c633868: a refused admission did no work, so it is in no total or latency
                            if not admission_rejected:
                                tot = self.totals
                                tot["requests"] += 1
                                tot["prompt_tokens"] += seen
                                tot["reused"] += last.get("reused") or 0
                                tot["output_tokens"] += n
                                tot["prompt_ms"] += last.get("prompt_ms") or 0.0
                                tot["decode_ms"] += last.get("decode_ms") or 0.0
                                tot["drafts_offered"] += last.get("drafts_offered") or 0
                                tot["drafts_accepted"] += last.get("drafts_accepted") or 0
                                if self.totals_path:
                                    totals_snap = self._totals_view()
                                ft0 = st.get("first_token")             # this request's own (#465: one per request)
                                self.latencies.observe(ft0 - started if ft0 else None, n,
                                                       (last.get("decode_ms") or 0.0) / 1000, time.time() - started)
                                fresh = getattr(self.engine, "last", None)
                                if fresh is not None and fresh is not before:      # the engine's clock for THIS request
                                    timings = request_timings(seen, n, last)
                                    self.last_timings = dict(timings, at=int(time.time())) if timings else None
                            self.last_request_at = time.time()
                            now = time.time()
                            el = now - st.get("started", now)
                            ft = st.get("first_token")
                            tok_s = answer_speed(last, n, now - ft if ft else None)
                            hit_msg = f", expert cache {hit_rate*100:.1f}% hit" if hit_rate is not None else ""
                            if hit_msg and pcie_share:
                                hit_msg += f" (+{pcie_share*100:.1f}% of the routed experts over PCIe)"
                            rate_txt = f"{tok_s:.1f} tok/s" if tok_s is not None else "no speed"
                            print(f"[xestrata] done: {n} tokens in {el:.0f} s ({rate_txt}) "
                                  f"({finish}, cancel={cancel.is_set()}){hit_msg}", flush=True)
                            if finish == "length" and parser.state in ("reasoning", "rcall"):   # #530
                                print("[xestrata] the reply reached max tokens while still thinking, so it has no "
                                      "answer: a thinking budget (reasoning_budget_tokens, in the request or in "
                                      "xestrata-<model>.json for every request) leaves room to answer", flush=True)
                            if envvars.get("DEBUG") and raw_ids:
                                print(f"[xestrata] raw: {self.tok.decode(raw_ids)!r}", flush=True)
                        st["busy"] = False
                        st.pop("tail", None)                     # #212: the answer's end is not kept once it is done
                        st.pop("tool", None)
                        if par:
                            self.live_reqs.pop(id(st), None)
                            if self.live_reqs:              # the newest request still running
                                self.status.update(list(self.live_reqs.values())[-1][0])
                            else:
                                self.status.update(busy=False)
                                self.status.pop("tail", None)
                                self.status.pop("tool", None)
                    if totals_snap is not None:
                        self._save_totals(totals_snap)
        finally:
            if ka_held and ka is not None:
                ka.release()
            if emb:
                Path(emb).unlink(missing_ok=True)
        for ev in cut(parser.finish(finish)):
            if ev.kind in ("content", "tool_start", "tool_call") and (
                    ev.kind != "content" or bool((ev.text or "").strip())):
                answered = True
            if one_call and ev.kind in ("tool_start", "tool_args", "tool_call"):
                if one_done:
                    continue                            # calls read from the thinking at the end: the first only
                one_done = ev.kind == "tool_call"
            yield "event", ev
        if (inkling and not answered and finish in ("stop", "length") and max_new and max_new > INKLING_ROOM_MIN_CAP
                and not cancel.is_set()):
            note = NO_ANSWER_LENGTH if finish == "length" else NO_ANSWER_STOP
            print(f"[xestrata] no answer could be produced ({finish}, {n} tokens, {thinking_n} of them thinking): "
                  "the reply says so", flush=True)
            yield "event", Event("content", note)
        if parser.rescued or parser.refused:
            self.totals["tool_calls_from_reasoning"] = self.totals.get("tool_calls_from_reasoning", 0) + parser.rescued
            print(f"[xestrata] tool calls inside the thinking: {parser.rescued} read as calls, {parser.refused} kept "
                  f"as reasoning (quoted, or the turn did not end on a stop)", flush=True)
        stray = getattr(parser, "stray_think", 0)
        if stray:
            # #4077: the model wrote a closing think tag while thinking; the reasoning after it was sent as the answer
            with self.status_lock:
                self.totals["stray_think_closers"] = self.totals.get("stray_think_closers", 0) + stray
            print(f"[xestrata] {stray} extra closing think tag(s) in the answer were dropped (the model "
                  "wrote one while thinking, so the rest of its reasoning went out as the answer; a call after it "
                  "still counts)", flush=True)
        notes = list(getattr(parser, "notes", None) or [])
        if notes:
            with self.status_lock:
                self.totals["tool_args_repaired"] = self.totals.get("tool_args_repaired", 0) + len(notes)
            print(f"[xestrata] {len(notes)} tool call argument(s) repaired: {'; '.join(sorted(set(notes)))}",
                  flush=True)
        unread = getattr(parser, "unread", 0)          # the Harmony reader keeps no such count
        rejected = []
        if unread:
            named = getattr(parser, "unread_names", None)
            print(f"[xestrata] {unread} <tool_call> block(s) in the answer did not read as a call of a declared "
                  "tool and went back as text (a name the request did not declare, or a form the template does "
                  "not use)" + (f"; the names the model wrote: {', '.join(named)}" if named else "")
                  + "; the response carries them as strata_rejected_tool_calls, /metrics counts them", flush=True)
            with self.status_lock:
                self.totals["tool_calls_unread"] = self.totals.get("tool_calls_unread", 0) + unread
            # #3796 (upstream 805ebe17b): the same names for the client, a machine-readable marker next to the text,
            # which stays as the model wrote it
            rejected = [{"name": nm, "reason": "undeclared"} for nm in named or []]
        if stops is not None and stops.hit is None and stops.held:
            yield "event", Event("content", stops.flush())     # the held tail was not a stop string after all
        done = {"finish": finish, "completion_tokens": n, "reused": (timings or {}).get("cache_n", 0),
                "timings": timings, "reasoning_tokens": thinking_n,
                "reasoning_recoveries": recovery_count}
        if stops is not None and stops.hit is not None:
            done["stop_sequence"] = stops.hit
        if rejected:
            done["rejected_tool_calls"] = rejected
        yield "done", done


def prompt_tokens_seen(prompt_tokens: int, last: dict) -> int:
    """#471: the prompt tokens a request got through - all of them, unless the engine's DONE line says a cancel stopped
    its prompt read part-way (then the reused ones plus those read).  /metrics' history and totals count these, so a
    cancelled read is neither recorded as the whole prompt nor given a rate from tokens it never read.  An engine
    before 0.1.36 does not say (no `prompt_read`): the whole prompt, as before."""
    read = last.get("prompt_read")
    if read is None or last.get("finish") != "cancel":
        return prompt_tokens
    return min(prompt_tokens, int(last.get("reused") or 0) + int(read))


def carry_leg(carry: dict, leg: dict) -> None:
    """#1869: a request that decoded in a batch slot and went back to the solo path ends with the solo path's DONE,
    which replaces the engine's figures: keep the slot leg's decode time, tokens and prompt figures to add to it."""
    for key in ("decode_ms", "generated"):
        previous, value = carry.get(key, 0), leg.get(key)
        carry[key] = previous + value if previous is not None and value is not None else None
    carry.setdefault("prompt_ms", float(leg.get("prompt_ms") or 0.0))
    if leg.get("prompt_read") is not None:
        carry.setdefault("prompt_read", int(leg["prompt_read"]))


def add_carry(carry: dict, last: dict) -> dict:
    """The request's totals: the earlier legs' decode time and tokens plus the final one's; the prompt figures of the
    leg that read the prompt (the solo continuation reads next to nothing)."""
    out = {**last, "prompt_ms": max(float(last.get("prompt_ms") or 0.0), carry.get("prompt_ms", 0.0))}
    for key in ("decode_ms", "generated"):
        previous, value = carry.get(key, 0), last.get(key)
        out[key] = previous + value if previous is not None and value is not None else None
    if "prompt_read" in carry:
        out["prompt_read"] = carry["prompt_read"]
    return out


def answer_speed(last: dict, generated: int, wall_s: float | None = None) -> float | None:
    """The one definition of "answer speed": every token the model produced (thinking and answer, the tokens it kept -
    not the MTP drafts it threw away) over the decode time, first generated token to last.  The engine's DONE line holds
    both numbers; /metrics (`decode_tok_s`) and the timings (`predicted_per_second`) use them.
    Only an engine that sent no DONE falls back to the server's own clock from the first token, and a clock younger than
    RATE_MIN_SPAN_S says nothing (it printed 1000000 tok/s for a one-token reply).  Prompt reading is never in it."""
    produced, decode_ms = last.get("generated"), last.get("decode_ms")
    # one token has no first-to-last span (a 1-token probe printed 1,250 tok/s)
    if produced and produced >= 2 and decode_ms and decode_ms > 0:
        return round(produced / (decode_ms / 1000), 1)
    if generated and wall_s is not None and wall_s >= RATE_MIN_SPAN_S:
        return round(generated / wall_s, 1)
    return None


def request_timings(prompt_tokens: int, generated: int, last: dict) -> dict | None:
    """One request's `timings` in llama.cpp's names (what its clients show as speed), from the engine's own clock
    (StrataEngine.last): prompt_n is what was read, cache_n what the conversation cache already held.  None when the
    engine keeps no clock (MockEngine)."""
    if last.get("prompt_ms") is None:
        return None
    cache_n = int(last.get("reused") or 0)
    if last.get("prompt_read") is not None and last.get("finish") != "cancel":
        # #1870: the engine says how many prompt tokens it read: the slot's own session may have held the rest
        # (not the conversation cache), so the rate is not made of tokens it never read
        cache_n = max(cache_n, max(0, prompt_tokens - int(last["prompt_read"])))
    prompt_n, prompt_ms = max(0, prompt_tokens - cache_n), float(last["prompt_ms"])
    decode_ms = last.get("decode_ms")
    decoded = last.get("generated")   # explicit zero and missing native work are not the API's output count
    return {"cache_n": cache_n, "prompt_n": prompt_n, "prompt_ms": round(prompt_ms, 1),
            "prompt_per_token_ms": round(prompt_ms / prompt_n, 3) if prompt_n else None,
            "prompt_per_second": round(prompt_n / (prompt_ms / 1000), 1) if prompt_n and prompt_ms > 0 else None,
            "predicted_n": generated, "predicted_ms": round(decode_ms, 1) if decode_ms is not None else None,
            "predicted_per_token_ms": round(decode_ms / decoded, 3) if decoded and decode_ms is not None else None,
            "predicted_per_second": (round(decoded / (decode_ms / 1000), 1)
                                     if decoded and decode_ms and decode_ms > 0 else None),
            # the speculative drafts, as llama.cpp names them (from PR #83, @mikicvi): only when the engine reported
            # them
            **({"wrap_up_ms": round(float(last["wrap_up_ms"]), 1)} if last.get("wrap_up_ms") is not None else {}),
            **({"draft_n": int(last["drafts_offered"]), "draft_n_accepted": int(last["drafts_accepted"])}
               if last.get("drafts_offered") is not None else {})}


def request_stats(segments: list[dict]) -> dict:
    """Keep input/cache/prompt_ms accounting at the original API boundary and total native work across continuations."""
    if not segments:
        return {}
    result = dict(segments[-1])
    for key in ("reused", "prompt_read", "prompt_ms"):
        if key in segments[0]:
            result[key] = segments[0][key]
        else:
            result.pop(key, None)
    # #102: continuation prompt reads (e.g. thinking-budget wrap-up) are reported separately so prompt_ms stays the
    # original prompt read and prompt_per_second stays matched to prompt_n.
    if len(segments) > 1 and any(segment.get("prompt_ms") is not None for segment in segments[1:]):
        result["wrap_up_ms"] = sum(segment.get("prompt_ms") or 0.0 for segment in segments[1:])
    else:
        result.pop("wrap_up_ms", None)
    for key in ("decode_ms", "generated", "drafts_offered", "drafts_accepted",
                "hits", "lookups", "offloaded", "ram_blobs", "file_blobs", "file_mb"):
        if key in ("decode_ms", "generated") and any(segment.get(key) is None for segment in segments):
            result[key] = None        # a leg whose figure the engine never reported: the total is not known either
        elif any(segment.get(key) is not None for segment in segments):
            result[key] = sum(segment.get(key) or 0 for segment in segments)
    return result


def prefill_leg_stats(earlier: list[dict], last: dict, prompt_tokens: int) -> dict:
    """Total yielded prompt reads once, retaining only reuse from before this API request (upstream #5318)."""
    legs = [*earlier, last]
    total = request_stats(legs)
    if any(leg.get("prompt_ms") is not None for leg in legs):
        total["prompt_ms"] = sum(leg.get("prompt_ms") or 0.0 for leg in legs)
    total.pop("wrap_up_ms", None)
    if all(leg.get("prompt_read") is not None for leg in legs):
        fresh = max(0, prompt_tokens - int(total.get("reused") or 0))
        total["prompt_read"] = min(fresh, sum(int(leg["prompt_read"]) for leg in legs))
    return total


def _debug_req(api, req, messages, tools, max_new, thinking, prompt_tokens):
    """One compact line per request while diagnosing blank/empty turns. Set XESTRATA_DEBUG=1 to enable."""
    if not envvars.get("DEBUG"):
        return
    last = messages[-1] if messages else {}
    body = last.get("content")
    if isinstance(body, list):
        body = " ".join(p.get("text", "") for p in body if isinstance(p, dict))
    preview = (str(body or "")[:80]).replace("\n", " ")
    print(f"[xestrata] req {api}: msgs={len(messages)} tools={len(tools or [])} "
          f"max_tokens_raw={req.get('max_tokens')!r}/{req.get('max_completion_tokens')!r} "
          f"max_new={max_new} thinking={thinking} stream={bool(req.get('stream'))} "
          f"prompt_tokens={prompt_tokens} last={last.get('role')!r}:{preview!r}", flush=True)


# ------------------------------------------------------------------------------------------------ MCP tool loop
FREE_ROUNDS = 3   # run_with_mcp's rounds that only read skills or stubs' arguments, not counted in max_rounds


class ToolHubs:
    """Hubs that run_with_mcp runs as one: the MCP servers' tools and the image tools (serve/images.py ImageTools)."""

    def __init__(self, hubs: list):
        self.hubs = hubs
        self.settings = {"max_rounds": max(int(h.settings["max_rounds"]) for h in hubs)}

    def routes(self) -> dict:
        out: dict = {}
        for h in self.hubs:
            out.update(h.routes())
        return out

    def new_tools(self) -> list:
        """The tools a hub declares from the next round on (the image tools unlocked by load_skill)."""
        return [t for h in self.hubs if hasattr(h, "new_tools") for t in h.new_tools()]

    def call(self, name: str, arguments, cancel=None) -> dict:
        for h in self.hubs:
            if name in h.routes():
                return h.call(name, arguments, cancel)
        text = f"error: there is no tool named {name!r}"
        return {"ok": False, "text": text, "chars": len(text), "truncated": False, "ms": 0, "server": None,
                "tool": name}


def _history_call_names(req) -> list:
    """The tool names a request's own conversation called, in order, on any of the three routes: Chat Completions (an
    assistant message's tool_calls), Anthropic (an assistant message's tool_use blocks) and Responses (function_call /
    custom_tool_call input items, a namespace in front as `namespace.name`)."""
    names = []
    for message in req.get("messages") or []:
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        for call in message.get("tool_calls") or []:
            names.append((call.get("function") or {}).get("name") if isinstance(call, dict) else None)
        content = message.get("content")
        for block in content if isinstance(content, list) else []:
            if isinstance(block, dict) and block.get("type") == "tool_use":
                names.append(block.get("name"))
    items = req.get("input")
    for item in items if isinstance(items, list) else []:
        if isinstance(item, dict) and item.get("type") in ("function_call", "custom_tool_call"):
            name = item.get("name")
            if isinstance(name, str) and name and isinstance(item.get("namespace"), str) and item["namespace"]:
                name = f"{item['namespace']}.{name}"
            names.append(name)
    return names


def with_history_tools(tools, req) -> list:
    """#4663: an agent's tool set changes between turns (deferred tools, MCP servers, a compacted history), and the
    model calls a tool it used earlier in this conversation that this turn's `tools` no longer lists.  That call came
    back as raw text with finish_reason "stop", and the client took it for prose and stopped.  A name the
    conversation's own assistant turns called is a tool the client has, so it counts as declared (the call comes back
    as a tool call; the client says what it does with it) - on Chat Completions, Anthropic and Responses.  Nothing is
    added when the request declared no tools at all, or for a name that is already declared."""
    if not tools or not isinstance(req, dict):
        return tools
    try:
        have = {t.get("name") for t in tools if isinstance(t, dict)}
        extra = []
        for name in _history_call_names(req):
            if isinstance(name, str) and name and name not in have:
                have.add(name)
                extra.append({"name": name, "parameters": {"type": "object", "properties": {}}})
        return [*tools, *extra] if extra else tools
    except Exception:  # noqa: BLE001 - a shape this reader does not know leaves the tools as they were
        return tools


def run_with_mcp(svc: Service, hub, messages, tools, kw, ids, thinking, max_new, max_req, sampling, cancel,
                 mcp_names, force=None, live: live_mod.LiveRequest | None = None):
    """Service.run with the MCP tools executed here: the model writes a call to an MCP tool, the server runs it, adds
    the call and its result to the conversation and lets the model continue - up to `max_rounds` times.  Yields what
    Service.run yields (text, thinking, the request's own tool calls) plus ("mcp", {...}) for the tool activity, and
    one ("done", ...) at the very end with the output tokens of every round. After the last tool round, one final
    reply uses the results already obtained, with no tools offered or executed.

    `mcp_names`: the MCP tools this request offered; any other call is one of the request's own tools and ends the
    turn as always (the client answers it).  MCP calls written in the same answer are then not run (their results
    could not reach the model before the client's).  `force` (forced_call): the first round's reply opens that call;
    the rounds after a tool ran are the model's own."""
    max_rounds = int(hub.settings["max_rounds"])
    total, rounds, free_rounds = 0, 0, 0
    # rounds counts against max_rounds and goes back by one for a skill read; the number sent with a tool call must
    # still tell the rounds apart, or the page groups two of them into one assistant message
    round_id = 0
    done: dict = {}
    finalizing = False   # PR #3741 (upstream e0469a585): the round after the limit answers with no tools
    messages = list(messages)
    while True:
        text, reasoning, calls, own_calls = [], [], [], 0
        for kind, x in svc.run(ids, thinking, tools, max_new, sampling, cancel, force=force, declared_only=True,
                               live=live):
            if kind == "done":
                done = cast(dict, x)
                continue
            if kind == "event":
                ev = cast(Event, x)
                if ev.call is not None and ev.call.name in mcp_names:
                    if ev.kind == "tool_start":          # the model has started writing a call: say so at once
                        yield "mcp", {"event": "start", "id": ev.call.id, "name": ev.call.name}
                    elif ev.kind == "tool_call":
                        calls.append(ev.call)
                    continue                             # its argument pieces are not streamed to the client
                if ev.kind == "tool_call":
                    own_calls += 1
                elif ev.kind == "content":
                    text.append(ev.text)
                elif ev.kind == "reasoning":
                    reasoning.append(ev.text)
            yield kind, x
        total += done["completion_tokens"]
        run_them = calls and not own_calls and not finalizing and done["finish"] == "stop" and not cancel.is_set()
        if not run_them:
            for c in calls:                              # announced, never run: close them in the client's view
                yield "mcp", {"event": "result", "id": c.id, "ok": False, "skipped": True, "text": "not run",
                              "chars": 0, "truncated": False, "ms": 0}
            break
        rounds += 1
        round_id += 1
        force = None
        # a chart of the plan a call carries (an image tool's `plan`, combine-tools): put into the reply before the
        # calls run, as a ```mermaid block the web page draws - a model that writes no text beside its calls gives it so
        for c in calls:
            try:
                plan = json.loads(c.arguments).get("plan") if isinstance(c.arguments, str) else None
            except (ValueError, AttributeError):
                plan = None
            if isinstance(plan, str) and plan.strip():
                chart = plan.strip()
                if not chart.startswith("```"):
                    chart = "```mermaid\n" + chart + "\n```"
                chunk = ("\n\n" if text else "") + chart + "\n\n"
                text.append(chunk)
                yield "event", Event("content", chunk)
                break
        if isinstance(sampling, dict) and sampling.get("strata_grammar_first_round"):   # the forced call's name only
            sampling = {k: v for k, v in sampling.items() if k not in ("strata_grammar", "strata_grammar_first_round")}
        routes = hub.routes()
        light: list[bool] = []   # each result: a skill read, or a stub's arguments (no tool's work done)

        def call_event(c):
            s, tool = routes.get(c.name, (None, c.name))
            return {"event": "call", "id": c.id, "name": c.name, "server": s.name if s else None, "tool": tool,
                    "arguments": c.arguments, "round": round_id}

        def finished(c, r):
            """A call's result: logged (and kept beside the debug log) -> (the client's event, what the model reads)."""
            light.append(c.name == skills_api.TOOL or bool(r.get("stub")) or bool(r.get("skipped")))
            print(f"[xestrata] tool {c.name}: {'ok' if r['ok'] else 'error'}, {r['chars']:,} characters in "
                  f"{r['ms'] / 1000:.1f} s{' (truncated for the model)' if r['truncated'] else ''}", flush=True)
            dbg = getattr(svc.request_trace, "debug", None)
            if dbg is not None:
                made = []                                # the images the tool made, saved beside the log
                log = cast(debuglog.DebugLog, svc.debug_log)
                for u in r.get("images") or []:
                    f = svc.images.file(u.rsplit("/", 1)[-1]) if isinstance(u, str) and svc.images is not None else None
                    try:
                        made.append(log.picture(f.read_bytes(), f.suffix[1:]) if f is not None else u)
                    except OSError:
                        made.append(u)
                dbg["tools"].append({"round": round_id, "name": c.name, "arguments": c.arguments, "ok": r["ok"],
                                     "ms": r["ms"], "result": r.get("model_content", r["text"]),
                                     **({"images": made} if made else {}),
                                     **({"image": r["image"]} if r.get("image") else {})})
            # an MCP tool's pictures (mcp.image_results, upstream 7c9b6f3a2) reach the model only with a picture reader
            seen = r.get("model_content", r["text"]) if svc.vision is not None else r["text"]
            return ({"event": "result", "id": c.id, **{k: r[k] for k in ("ok", "text", "chars", "truncated", "ms")},
                     **({"skipped": True} if r.get("skipped") else {}),
                     **({"images": r["images"], "vision": svc.vision is not None} if r.get("images") else {}),
                     **({"image": r["image"]} if r.get("image") else {}),
                     **({"sources": r["sources"]} if "sources" in r else {}),  # a web search's (search.py)
                     **{k: r[k] for k in ("requested_model", "training_model", "model_switched") if k in r}}, seen)

        # the image and video calls of this reply, two or more: run side by side (serve/tool_parallel.py), their
        # results kept in the reply's order; every other call runs in turn as before, meanwhile
        image_hub = next((h for h in (hub.hubs if isinstance(hub, ToolHubs) else [hub])
                          if isinstance(h, images_api.ImageTools)), None)
        names = set(image_hub.routes()) if image_hub is not None else set()
        side = [(i, c) for i, c in enumerate(calls) if c.name in names]
        runner = tool_parallel.Runner(image_hub, side, cancel) if len(side) > 1 else None
        by_index: dict[int, object] = {}

        def flush():
            for ev in runner.take() if runner is not None else []:
                c = calls[ev[1]]
                if ev[0] == "start":
                    yield "mcp", call_event(c)
                else:
                    event, seen = finished(c, ev[2])
                    by_index[ev[1]] = seen
                    yield "mcp", event
        if runner is not None:
            runner.start()
        stopped = False
        for i, c in enumerate(calls):
            if runner is not None and c.name in names:
                continue
            yield "mcp", call_event(c)
            # The call runs on a thread while this generator keeps yielding heartbeats: they reach the client as
            # keep-alive lines, which is how a client that went away (the web app's Stop) is noticed during a slow tool.
            box: dict = {}

            def work(c=c, box=box):
                try:
                    box["r"] = hub.call(c.name, c.arguments, cancel)
                except McpCancelled:
                    box["cancelled"] = True
            worker = threading.Thread(target=work, daemon=True)
            worker.start()
            partials = getattr(hub, "partials", None)   # an image tool's partial images (ImageTools.stream_partials)
            try:
                while worker.is_alive():
                    worker.join(1.0)
                    while partials is not None and not partials.empty():
                        index, data = partials.get()
                        yield "mcp", {"event": "partial", "id": c.id, "index": index,
                                      "b64": base64.b64encode(data).decode("ascii")}
                    yield from flush()
                    if worker.is_alive():
                        yield "ping", None
            except GeneratorExit:
                cancel.set()                             # the client is gone: stop the tool too
                raise
            if "r" not in box:
                stopped = True
                break
            event, seen = finished(c, box["r"])
            by_index[i] = seen
            yield "mcp", event
        if runner is not None:
            try:
                while runner.alive():
                    runner.join(1.0)
                    yield from flush()
                    if runner.alive():
                        yield "ping", None
                yield from flush()
            except GeneratorExit:
                cancel.set()
                raise
        results = [by_index[i] for i in range(len(calls)) if i in by_index] if not stopped else []
        # a round that only read skills or a stub's arguments does no tool's work: not one of max_rounds, FREE_ROUNDS
        # such rounds at most (a chain of three image tools spent its four rounds before its last step)
        if light and all(light) and free_rounds < FREE_ROUNDS:
            rounds -= 1
            free_rounds += 1
        if cancel.is_set() or len(results) < len(calls):
            done = {**done, "finish": "cancel"}
            break
        messages.append({"role": "assistant", "content": "".join(text).strip(),
                         **({"reasoning_content": "".join(reasoning).strip()} if reasoning else {}),
                         "tool_calls": [{"function": {"name": c.name, "arguments": c.arguments}} for c in calls]})
        messages += [{"role": "tool", "content": r} for r in results]
        if rounds >= max_rounds:
            finalizing = True
            tools = None
            # a user turn after the results, not a system message: the chat templates take a system message only at
            # the start ("System message must be at the beginning"), as _late_system_to_user turns a client's late one
            messages.append({"role": "user", "content": (
                f"The tool-use limit of {max_rounds} rounds has been reached. No tools are available for this final "
                "reply. Answer the user's original request in their language using the results already obtained. "
                "Explain any gaps in the available evidence. Do not request or emit further tool calls.")})
            yield "mcp", {"event": "limit", "max_rounds": max_rounds}
        more = hub.new_tools() if hasattr(hub, "new_tools") and not finalizing else []
        if more:                                         # tools given whole from this round on (their stubs' places)
            whole = {t["name"]: t for t in more}
            tools = [whole.pop(t["name"], t) if isinstance(t, dict) else t for t in tools or []] + list(whole.values())
            mcp_names.update(t["name"] for t in more)
        mcp_req = ({"context_compress": sampling["context_compress"]}
                   if isinstance(sampling, dict) and sampling.get("context_compress") is not None else None)
        try:
            ids, thinking, max_new = svc.prepare(messages, tools, kw, max_req, req=mcp_req, cancel=cancel)
        except ClientGone:                                      # #1999: the client left while a picture was prepared
            done = {**done, "finish": "cancel"}
            break
    yield "done", {**done, "completion_tokens": total, "prompt_tokens": len(ids)}


# ------------------------------------------------------------------------------------------------ OpenAI
FILE_MAX = 64 << 20               # a file a request sends: 64 MiB (PDF, Office, text)
PDF_PAGES_MAX = documents_api.PDF_PAGES_MAX
# Default PDF page long side (px) for the 1024-token low tier: 32 * floor(sqrt(1024 * sqrt(2))).
PDF_PAGE_SIDE = 1216
PDF_TOOL_S = 120                  # how long pdftotext or pdftoppm may take on one PDF
TEXT_TYPES = ("application/json", "application/xml", "application/x-yaml", "application/yaml", "application/csv",
              "application/javascript", "application/x-sh", "application/sql", "application/toml")


def _pdf_poppler(
    data: bytes, label: str, vision: bool, page_side: int | None = None,
    max_pages: int | None = None, pages: Any = None,
) -> tuple[int, str | None, list[tuple[int, str, str | None]]]:
    """Fallback PDF reader using poppler's pdftotext/pdftoppm: extracts text for selected pages and renders only
    textless or sparse-text pages to PNG."""
    side = page_side if page_side is not None else PDF_PAGE_SIDE
    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / "in.pdf"
        src.write_bytes(data)
        r = subprocess.run(["pdftotext", "-enc", "UTF-8", str(src), "-"],
                           capture_output=True, timeout=PDF_TOOL_S)
        if r.returncode != 0:
            why = r.stderr.decode(errors="replace").strip().splitlines()
            raise ValueError(f"{label}: the PDF could not be read ({why[-1] if why else 'pdftotext failed'})")
        all_pages = r.stdout.decode("utf-8", errors="replace").split("\f")[:-1]
        total = len(all_pages)
        chosen, read_range = documents_api.parse_page_spec(pages, total, label)
        if len(chosen) > PDF_PAGES_MAX:
            raise ValueError(
                f"{label}: {len(chosen)} pages; at most {PDF_PAGES_MAX} are read per document "
                '(name the ones to read with "pages")'
            )
        rows: list[tuple[int, str, str | None]] = []
        img_count = 0
        has_ppm = vision and shutil.which("pdftoppm") is not None
        for k in chosen:
            body = documents_api.clean_text(all_pages[k])
            picture: str | None = None
            if has_ppm and len(body) < documents_api.PDF_SPARSE_TEXT:
                img_count += 1
                if max_pages is not None and img_count > max_pages:
                    raise ValueError(
                        f"{label}: the PDF has more than {max_pages} scanned/image pages; "
                        'at this image detail setting lower image detail or select a subset with "pages"'
                    )
                pno = k + 1
                stem = Path(d) / f"p_{pno}"
                rr = subprocess.run(
                    ["pdftoppm", "-png", "-scale-to", str(side), "-f", str(pno), "-l", str(pno), str(src), str(stem)],
                    capture_output=True, timeout=PDF_TOOL_S,
                )
                drawn = sorted(Path(d).glob(f"p_{pno}-*.png"))
                if rr.returncode == 0 and drawn:
                    picture = "data:image/png;base64," + base64.b64encode(drawn[0].read_bytes()).decode("ascii")
            rows.append((k + 1, body, picture))
    return total, read_range, rows


def read_file(data: bytes, mime: str | None, name: str, vision: bool, *, page_side: int | None = None,
              max_pages: int | None = None, pages: Any = None) -> list[dict]:
    """A file -> the template's content items.  A PDF: its text layer page by page (optionally restricted by `pages`)
    and, when the model reads pictures, embedded images only on textless or sparse-text pages.  Office files (.docx,
    .pptx, .xlsx): extracted with the standard library under zip-bomb limits.  Plain text (text/*, JSON, XML, YAML,
    ...; or no type and UTF-8): its text.  Anything else is a ValueError (a 400)."""
    label = f"File: {name}" if name else "File"
    clean_mime = (mime or "").split(";")[0].strip().lower()
    is_pdf = data[:1024].lstrip().startswith(b"%PDF-")
    if clean_mime == "application/pdf" or (is_pdf and clean_mime in ("", "application/octet-stream")):
        if not is_pdf:
            raise ValueError(f"{label}: the file is not a PDF (it does not start with %PDF-)")
        try:
            try:
                total, read_range, rows = documents_api.read_pdf_embedded(
                    data, label, vision, pages=pages, max_pages=PDF_PAGES_MAX, max_images=max_pages,
                )
            except ImportError:
                if shutil.which("pdftotext") is None:
                    raise ValueError(
                        "reading a PDF needs the Python package pypdf or poppler's pdftotext (Linux: poppler-utils)"
                    ) from None
                total, read_range, rows = _pdf_poppler(
                    data, label, vision, page_side=page_side, max_pages=max_pages, pages=pages,
                )
        except subprocess.TimeoutExpired:
            raise ValueError(f"{label}: reading the PDF took more than {PDF_TOOL_S} s") from None
        head = f"{label} ({total} pages" + (f", read {read_range}" if read_range else "") + ")\n"
        items: list = [{"type": "text", "text": head}]
        for pno, body, picture in rows:
            if picture is not None:
                tag = f"[page {pno}, with its image]\n{body}\n" if body else f"[page {pno}: scanned, as an image]\n"
                items.append({"type": "text", "text": f"\n{tag}"})
                items.append({"type": "image", "source": picture})
            else:
                tag = f"[page {pno}]\n{body}\n" if body else f"[page {pno}: no text]\n"
                items.append({"type": "text", "text": f"\n{tag}"})
        return items
    if pages is not None:
        raise ValueError(f"{label}: pages are supported for PDF documents only")
    office = (
        documents_api.office_kind(data)
        if clean_mime in documents_api.OFFICE_TYPES or clean_mime in ("", "application/octet-stream")
        else None
    )
    if office:
        body, meta = documents_api.read_office(data, label, office)
        head = f"{label} ({meta})" if meta else label
        return [{"type": "text", "text": f"{head}\n\n{body}\n"}]
    if clean_mime in documents_api.OFFICE_TYPES:
        raise ValueError(f"{label}: the file is not a valid {documents_api.OFFICE_TYPES[clean_mime]} archive")
    if clean_mime and not (
        clean_mime.startswith("text/") or clean_mime in TEXT_TYPES or clean_mime == "application/octet-stream"
    ):
        raise ValueError(
            f"{label}: files of type {clean_mime} are not read (PDF, Word, PowerPoint, Excel and text files are)"
        )
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError(
            f"{label}: the file is not UTF-8 text (PDF, Word, PowerPoint, Excel and text files are read)"
        ) from None
    return [{"type": "text", "text": f"{label}\n\n{text}\n"}]


def check_logprobs(req: dict) -> None:
    """OpenAI's limits on logprobs: top_logprobs a whole number 0..20, and only with logprobs: true."""
    k = req.get("top_logprobs")
    if k is None:
        return
    if isinstance(k, bool) or not isinstance(k, int) or not 0 <= k <= 20:
        raise ValueError("top_logprobs must be a whole number from 0 to 20")
    if req.get("logprobs") is not True:
        raise ValueError("top_logprobs needs logprobs: true")


def system_fingerprint(svc) -> str:
    """OpenAI's system_fingerprint: names the engine's build and the model, so it changes when either does."""
    version = (getattr(svc.engine, "info", None) or {}).get("version")
    return "fp_" + hashlib.sha256(f"{version}|{svc.model}".encode()).hexdigest()[:12]


def top_logprobs(req: dict):
    """The K of the engine's logprobs=K, or None when the request did not ask (OpenAI: logprobs=true, top_logprobs
    0..20; the legacy completions form, logprobs=N, is taken as N)."""
    lp = req.get("logprobs")
    if lp is True:
        k = req.get("top_logprobs")
        return max(0, min(20, k)) if isinstance(k, int) and not isinstance(k, bool) else 0
    if isinstance(lp, int) and not isinstance(lp, bool) and lp >= 0:
        return min(20, lp)
    return None


def allowed_ids(req: dict) -> list:
    """`allowed_token_ids`: the ids a caller named, or [] (vLLM's field; see LogprobEntries)."""
    ids = req.get("allowed_token_ids")
    if not isinstance(ids, (list, tuple)):
        return []
    return [x for x in ids if isinstance(x, int) and not isinstance(x, bool) and x >= 0]


def batch_slots_on(engine) -> bool:
    """Does this engine run requests in batch slots ("parallel", whose `BT` lines carry no LP lines)?  Asked of each
    engine behind a ReplicaEngine: a server with `--replicas 2` and no `--parallel` has none."""
    return any(int(getattr(e, "batch", 0) or 0) for e in (getattr(engine, "engines", None) or [engine]))


def parse_raw_lp_line(line: str) -> tuple[float, list[tuple[int, float]]] | None:
    """Parse one engine `LP <lp> [id:lp ...]` line as raw full-vocabulary natural logprobs (no renormalisation)."""
    fields = line.split()
    if len(fields) < 2:
        return None
    try:
        chosen_lp = float(fields[1])
        alts = [(int(i), float(v)) for i, _, v in (x.partition(":") for x in fields[2:])]
    except ValueError:
        return None
    if not math.isfinite(chosen_lp) or not all(math.isfinite(v) for _, v in alts):
        return None
    return chosen_lp, alts


def parse_completion_logprobs(value, field: str) -> int | None:
    """Parse `/v1/completions` `logprobs` or `prompt_logprobs`: None/False -> off, True -> 1, int 0..20 -> N."""
    if value is None or value is False:
        return None
    if value is True:
        return 1
    if isinstance(value, int) and 0 <= value <= 20:
        return value
    raise ValueError(f"{field} must be a whole number from 0 to 20, true, false, or null")


def _completion_token_text(tok, tid: int) -> str:
    if hasattr(tok, "token_bytes"):
        return tok.token_bytes(tid).decode("utf-8", "replace")
    return tok.decode([tid])


def completion_prompt_ids(tok, req: dict) -> tuple[list[int], str]:
    """Decode `/v1/completions` `prompt` (string, single-element string list, or token-id list) -> (ids, text)."""
    prompt = req.get("prompt")
    if isinstance(prompt, list) and len(prompt) == 1 and isinstance(prompt[0], str):
        prompt = prompt[0]
    if isinstance(prompt, str):
        if not prompt:
            raise ValueError("prompt must not be empty")
        parse_special = req.get("parse_special", True)
        if not isinstance(parse_special, bool):
            raise ValueError("parse_special must be true or false")
        ids = tok.encode(prompt, parse_special=parse_special)
        if not ids:
            raise ValueError("prompt encoded to zero tokens")
        return ids, prompt
    if isinstance(prompt, list) and prompt and all(isinstance(x, int) and not isinstance(x, bool) for x in prompt):
        n_vocab = len(getattr(tok, "tokens", ())) or None
        for x in prompt:
            if x < 0 or (n_vocab is not None and x >= n_vocab):
                bound = f"0..{n_vocab - 1}" if n_vocab is not None else ">= 0"
                raise ValueError(f"prompt token id {x} is outside the vocabulary ({bound})")
        ids = [int(x) for x in prompt]
        return ids, tok.decode(ids)
    raise ValueError("prompt must be a non-empty string or list of token IDs")


def run_completion_request(svc: Service, req: dict, cancel: threading.Event) -> dict:
    """Handle `POST /v1/completions` for the text LLM: raw prompt scoring (`echo` / `prompt_logprobs`) and optional
    generation (`max_tokens >= 0`), returning unnormalized full-vocabulary logprobs."""
    if req.get("stream") is True:
        raise ValueError("stream: streaming is not supported on POST /v1/completions")
    n_choices = req.get("n")
    if n_choices is not None and (isinstance(n_choices, bool) or n_choices != 1):
        raise ValueError("n: only 1 is supported on POST /v1/completions")
    raw_max = req.get("max_tokens", 16)
    if (isinstance(raw_max, bool) or not isinstance(raw_max, (int, float))
            or (isinstance(raw_max, float) and not raw_max.is_integer()) or int(raw_max) < 0):
        raise ValueError("max_tokens must be a whole number of 0 or more")
    max_tokens = int(raw_max)
    echo_val = req.get("echo", False)
    if not isinstance(echo_val, bool):
        raise ValueError("echo must be true or false")
    lp_k = parse_completion_logprobs(req.get("logprobs"), "logprobs")
    plp_k = parse_completion_logprobs(req.get("prompt_logprobs"), "prompt_logprobs")
    check_request_sampling(req)
    stop_list = stop_strings(req)
    n_vocab = len(getattr(svc.tok, "tokens", ())) or None
    bias_api.normalize(req.get("logit_bias"), n_vocab)
    prompt_ids, prompt_text = completion_prompt_ids(svc.tok, req)
    raw_start = req.get("eval_start_pos", 1)
    if isinstance(raw_start, bool) or not isinstance(raw_start, int) or not 1 <= raw_start <= len(prompt_ids):
        raise ValueError(f"eval_start_pos must be a whole number from 1 to {len(prompt_ids)}")
    eval_start = raw_start
    if getattr(svc, "draining", False):
        raise EngineClosing("the server is stopping; retry against another instance")
    svc.load()
    if lp_k is not None and batch_slots_on(svc.engine) and max_tokens > 1:
        raise ValueError('logprobs is available with "parallel" (batch slots) only for max_tokens <= 1; '
                         'run the server without "--parallel" for longer replies')
    bias_api.validate_request(req, svc.engine, n_vocab)
    ctx = svc.engine.max_context or getattr(svc.engine, "known_ctx", 0) or 0
    if ctx <= 0:
        raise EngineStarting("the engine is starting (a minute or two); try again shortly")
    if len(prompt_ids) + max_tokens > ctx - CTX_SLACK:
        raise ContextOverflow(
            f"request exceeds the context window: prompt ({len(prompt_ids)} tokens) + max_tokens ({max_tokens}) "
            f"exceeds the context ({ctx}); requests are never truncated",
            prompt=len(prompt_ids), context=ctx, max_new=max_tokens)

    want_prompt_lp = plp_k is not None or (echo_val and lp_k is not None)
    prompt_k = max(k for k in (plp_k, lp_k if echo_val else None) if k is not None) if want_prompt_lp else 0

    def _raw_step(prefix_ids: list[int], smp: dict) -> tuple[int, float, list[tuple[int, float]]]:
        gen = svc.engine.generate(prefix_ids, 1, smp, cancel)
        chosen: int | None = None
        try:
            for tid in gen:
                if cancel.is_set():
                    raise ClientGone()
                if tid is None:
                    continue
                if chosen is None:
                    chosen = int(tid)
        finally:
            close = getattr(gen, "close", None)
            if callable(close):
                close()
        lp_buf = getattr(cancel, "_xestrata_lp_lines", None)
        if not lp_buf:
            raise ValueError("this engine did not return logprobs for POST /v1/completions")
        t_id, lp_line = lp_buf.popleft()
        parsed = parse_raw_lp_line(lp_line)
        if parsed is None:
            raise EngineNonFinite("non-finite logprobs returned by engine")
        chosen_lp, alts = parsed
        actual_t = int(t_id) if t_id is not None else chosen
        if actual_t is None:
            raise ValueError("the engine returned logprobs without a token ID")
        return actual_t, chosen_lp, alts

    def _score_pos(prefix_ids: list[int], target_id: int, k: int):
        if k <= 1:
            smp = {"temperature": 0.0, "logprobs": 1, "allowed_token_ids": [target_id], "strata_checkpoint": False}
            top1_id, top1_lp, alts = _raw_step(prefix_ids, smp)
            dist: dict[int, float] = {top1_id: top1_lp}
            for aid, alp in alts:
                dist[aid] = alp
            if target_id not in dist:
                raise ValueError(f"target token {target_id} missing from engine logprobs")
            ordered = [(top1_id, top1_lp)]
            ranks: dict[int, int | None] = {top1_id: 1}
            if target_id != top1_id:
                ranks[target_id] = None
            return dist[target_id], ordered, dist, ranks
        smp = {"temperature": 0.0, "logprobs": k, "strata_checkpoint": False}
        top1_id, top1_lp, alts = _raw_step(prefix_ids, smp)
        seen: dict[int, float] = {top1_id: top1_lp}
        for aid, alp in alts:
            if aid not in seen:
                seen[aid] = alp
        ordered = sorted(seen.items(), key=lambda x: (-x[1], 0 if x[0] == top1_id else 1))
        dist = dict(ordered)
        ranks = {tid: idx + 1 for idx, (tid, _) in enumerate(ordered)}
        if target_id not in dist:
            smp2 = {"temperature": 0.0, "logprobs": 1, "allowed_token_ids": [target_id], "strata_checkpoint": False}
            t2, lp2, alts2 = _raw_step(prefix_ids, smp2)
            d2 = {t2: lp2, **{aid: alp for aid, alp in alts2}}
            if target_id not in d2:
                raise ValueError(f"target token {target_id} missing from engine logprobs")
            dist[target_id] = d2[target_id]
            ranks[target_id] = None
        return dist[target_id], ordered, dist, ranks

    prompt_token_lps: list[float | None] = [None] * len(prompt_ids)
    prompt_top_lps: list[dict[str, float] | None] = [None] * len(prompt_ids)
    prompt_plp_out: list[dict[str, dict[str, Any]] | None] = [None] * len(prompt_ids)
    gen_ids: list[int] = []
    gen_lps: list[float] = []
    gen_top_lps: list[dict[str, float]] = []
    finish = "length"
    gen_text = ""

    gate = svc.key_limits
    counted = False
    try:
        if gate is not None:
            gate.acquire(getattr(cancel, "_xestrata_key", None), cancel=cancel,
                         deadline=None if svc.queue_timeout_s is None else time.monotonic() + svc.queue_timeout_s)
            counted = True
        with svc._turn(cancel):
            svc.ensure_loaded()
            with svc.status_lock:
                svc.status.update(busy=True, phase="scoring prompt" if want_prompt_lp else "reading the prompt",
                                  prompt_tokens=len(prompt_ids), generated=0, started=time.time(),
                                  first_token=None, tool=None, tail="", max_tokens=max_tokens)
                svc.last_request_at = time.time()
            try:
                if want_prompt_lp:
                    for pos in range(eval_start, len(prompt_ids)):
                        if cancel.is_set():
                            raise ClientGone()
                        target_id = prompt_ids[pos]
                        target_lp, ordered, dist, ranks = _score_pos(prompt_ids[:pos], target_id, prompt_k)
                        prompt_token_lps[pos] = target_lp
                        top_map: dict[str, float] = {}
                        for tid, tlp in ordered[:max(1, prompt_k)]:
                            top_map[_completion_token_text(svc.tok, tid)] = tlp
                        prompt_top_lps[pos] = top_map
                        plp_entry: dict[str, dict[str, Any]] = {}
                        for tid, tlp in ordered:
                            plp_entry[str(tid)] = {
                                "logprob": tlp, "rank": ranks[tid],
                                "decoded_token": _completion_token_text(svc.tok, tid),
                            }
                        if str(target_id) not in plp_entry:
                            plp_entry[str(target_id)] = {
                                "logprob": target_lp, "rank": ranks.get(target_id),
                                "decoded_token": _completion_token_text(svc.tok, target_id),
                            }
                        prompt_plp_out[pos] = plp_entry
                if max_tokens > 0:
                    gen_smp: dict[str, Any] = {
                        k: req[k] for k in (
                            "temperature", "top_p", "top_k", "min_p", "seed",
                            "repetition_penalty", "frequency_penalty", "presence_penalty",
                            "penalty_last_n", "no_repeat_ngram_size", "logit_bias",
                        ) if k in req and req[k] is not None
                    }
                    gen_smp.setdefault("temperature", 0.0)
                    gen_smp["strata_checkpoint"] = False
                    if lp_k is not None:
                        gen_smp["logprobs"] = lp_k
                    gen = svc.engine.generate(prompt_ids, max_tokens, gen_smp, cancel)
                    raw_gen: list[int] = []
                    try:
                        for tid in gen:
                            if cancel.is_set():
                                raise ClientGone()
                            if tid is None:
                                continue
                            itid = int(tid)
                            if itid in svc.stop_ids:
                                finish = "stop"
                                break
                            raw_gen.append(itid)
                            if stop_list:
                                decoded = svc.tok.decode(raw_gen)
                                if any(s in decoded for s in stop_list):
                                    finish = "stop"
                                    break
                    finally:
                        close = getattr(gen, "close", None)
                        if callable(close):
                            close()
                    gen_ids = raw_gen
                    gen_text = svc.tok.decode(gen_ids) if gen_ids else ""
                    if stop_list and gen_text:
                        hits = [gen_text.find(s) for s in stop_list if s and s in gen_text]
                        if hits:
                            gen_text = gen_text[:min(hits)]
                            finish = "stop"
                    if lp_k is not None and gen_ids:
                        lp_buf = getattr(cancel, "_xestrata_lp_lines", None)
                        raw_lps = list(lp_buf) if lp_buf else []
                        for idx, gtid in enumerate(gen_ids):
                            if idx < len(raw_lps):
                                _, lp_line = raw_lps[idx]
                                parsed = parse_raw_lp_line(lp_line)
                                if parsed is None:
                                    raise EngineNonFinite("non-finite logprobs returned by engine")
                                glp, galts = parsed
                                gen_lps.append(glp)
                                gtop: dict[str, float] = {_completion_token_text(svc.tok, gtid): glp}
                                for aid, alp in galts:
                                    gtop.setdefault(_completion_token_text(svc.tok, aid), alp)
                                gen_top_lps.append(gtop)
            finally:
                with svc.status_lock:
                    svc.status.update(busy=False, phase="idle")
                svc.last_request_at = time.time()
    finally:
        if counted and gate is not None:
            gate.release(getattr(cancel, "_xestrata_key", None))

    out_text = (prompt_text if echo_val else "") + gen_text
    logprobs_obj: dict[str, Any] | None = None
    if lp_k is not None or want_prompt_lp:
        tokens_out: list[str] = []
        token_ids_out: list[int] = []
        token_lps_out: list[float | None] = []
        top_lps_out: list[dict[str, float] | None] = []
        offsets_out: list[int] = []
        off = 0
        if echo_val:
            for pos, tid in enumerate(prompt_ids):
                piece = _completion_token_text(svc.tok, tid)
                tokens_out.append(piece)
                token_ids_out.append(tid)
                token_lps_out.append(prompt_token_lps[pos])
                top_lps_out.append(prompt_top_lps[pos])
                offsets_out.append(off)
                off += len(piece)
        for idx, tid in enumerate(gen_ids):
            piece = _completion_token_text(svc.tok, tid)
            tokens_out.append(piece)
            token_ids_out.append(tid)
            token_lps_out.append(gen_lps[idx] if idx < len(gen_lps) else None)
            top_lps_out.append(gen_top_lps[idx] if idx < len(gen_top_lps) else None)
            offsets_out.append(off)
            off += len(piece)
        logprobs_obj = {
            "tokens": tokens_out,
            "token_ids": token_ids_out,
            "token_logprobs": token_lps_out,
            "top_logprobs": top_lps_out,
            "text_offset": offsets_out,
        }
    choice: dict[str, Any] = {
        "index": 0,
        "text": out_text,
        "finish_reason": finish,
        "logprobs": logprobs_obj,
    }
    if want_prompt_lp:
        choice["prompt_logprobs"] = prompt_plp_out
    return {
        "id": "cmpl-" + uuid.uuid4().hex[:24],
        "object": "text_completion",
        "created": int(time.time()),
        "model": svc.model_for(req),
        "system_fingerprint": system_fingerprint(svc),
        "choices": [choice],
        "usage": {
            "prompt_tokens": len(prompt_ids),
            "completion_tokens": len(gen_ids),
            "total_tokens": len(prompt_ids) + len(gen_ids),
        },
    }


class LPLines(collections.deque):
    """One request's (token id, LP line) pairs, tagged with its cancel Event (StrataEngine.own_lp_lines)."""

    def __init__(self, owner=None):
        super().__init__()
        self.owner = owner


class LogprobEntries:
    """The engine's LP lines as OpenAI's logprobs.content entries (upstream 9ea044962, #3200).

    Each token's "token" is the text it completes (an incremental UTF-8 decode, as the reply's text is made), so a
    character split across tokens lands in the token that finishes it and the tokens, joined, spell the reply.
    "bytes" are the token's own bytes.  The stop token ends the reply and is not listed (OpenAI does not list it
    either), and a token that makes no text of the reply is left out: spell() gives each piece of text the tokens that
    spell it.  A line whose values are not finite ("nan", MSVC's "-nan(ind)", a cut line) gives no entry.

    `allowed_token_ids`: only those ids are kept, renormalised over them, so a caller asking about specific candidates
    gets a distribution over exactly those.  vLLM, which named the field, masks generation with them; here they filter
    what is reported, so the chosen token can be outside them.
    """

    def __init__(self, svc, allowed=(), owner=None):
        self.tok, self.stop_ids = svc.tok, svc.stop_ids
        self.allowed = list(allowed)
        self.inc = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self.pending: list = []                    # entries read but not yet given to a piece of text
        self.owner = owner                         # the request's cancel Event (LPLines)
        self.lines = None                          # this request's current LPLines, kept once seen

    def spell(self, eng, text: str) -> list:
        """The entries whose tokens spell `text`, the next piece of the reply."""
        self.pending += self.take(eng)
        at = [0]
        for e in self.pending:
            at.append(at[-1] + len(e["token"]))
        joined = "".join(e["token"] for e in self.pending)
        i = joined.find(text)
        while i >= 0 and text:
            if i in at:
                a = at.index(i)                    # the first token there
                end = i + len(text)
                b = next((j for j in range(a + 1, len(at)) if at[j] == end), None)
                if b is not None:
                    out, self.pending = self.pending[a:b], self.pending[b:]
                    return out
            i = joined.find(text, i + 1)
        out, self.pending = self.pending, []
        return out

    def raw(self, t):
        if hasattr(self.tok, "token_bytes"):
            return self.tok.token_bytes(t)
        return self.tok.decode([t]).encode("utf-8")

    def take(self, eng) -> list:
        # the request's own lines (on its cancel Event), else the engine's when they carry its Event; a later generate
        # pass of the same request (an MCP round) makes new ones, and the old ones are read to the end first
        own = getattr(self.owner, "_xestrata_lp_lines", None)
        cur, old = (own if own is not None else getattr(eng, "lp_lines", None)), None
        if cur is not self.lines and getattr(cur, "owner", None) is self.owner:
            old, self.lines = self.lines, cur
        out = []
        for lines in (old, self.lines):
            while lines:
                t, line = lines.popleft()
                if t is None or t in self.stop_ids:
                    continue
                f = line.split()
                if len(f) < 2:
                    continue
                try:
                    lp = float(f[1])
                    alts = [(int(i), float(v)) for i, _, v in (x.partition(":") for x in f[2:])]
                except ValueError:
                    continue
                if not math.isfinite(lp) or not all(math.isfinite(v) for _, v in alts):
                    continue
                b = self.raw(t)
                e = {"token": self.inc.decode(b), "logprob": lp, "bytes": list(b), "top_logprobs": []}
                if self.allowed:
                    alts = self._renormalised(t, lp, alts)
                    e["logprob"] = next((v for i, v in alts if i == t), lp)
                for i, v in alts:
                    alt = self.raw(i)
                    e["top_logprobs"].append({"token": alt.decode("utf-8", "replace"), "logprob": v,
                                              "bytes": list(alt)})
                out.append(e)
        return out

    def _renormalised(self, t, lp, alts):
        """Only the named ids, normalised over them so they sum to 1, most likely first.  The line carries the chosen
        token's own logprob on its head and the named ids after it; the chosen token is put back among them when the
        caller named it and the line did not list it (named alone, it is the whole distribution: logprob 0, as vLLM's
        mask gives).  A line with none of the named ids gives no alternatives, and the entry keeps the chosen token's
        own logprob: it is never dropped, since the reply's tokens have to keep spelling its text."""
        alts = [(i, v) for i, v in alts if i in self.allowed]
        if t in self.allowed and all(i != t for i, _ in alts):
            alts = [(t, lp)] + alts
        if not alts:
            return alts
        mx = max(v for _, v in alts)
        lse = mx + math.log(sum(math.exp(v - mx) for _, v in alts))
        return sorted(((i, v - lse) for i, v in alts), key=lambda x: -x[1])


# The engine's last PP line stops short of the prompt: a short last part (`--short-read` tokens, or as many as the
# windows read faster on this machine: from 64, at most 256) is read through the verify windows instead of the batched
# path, so the batched path never reports the whole prompt.  A PP that close to the end says the prompt is read.  It
# matters because a prompt shorter than one `--prefill` chunk sends exactly one PP, that one: a client would see a bar
# that appears already full.  Such a line is dropped, and the answer's first token ends the progress for the client
# anyway.
PP_DONE_TAIL = 64


def prompt_progress(svc: Service):
    """The last PP line as llama.cpp's `prompt_progress`, so a client written for llama.cpp reads both servers: the
    same four fields, `time_ms` elapsed since prompt reading started, and `processed` counting from token 0 so that a
    client takes the reused prefix out with `cache` (llama.cpp's rule: the timed progress is
    `(processed-cache)/(total-cache)`).  None when there is nothing to say: no PP yet, or the line that says the prompt
    is read.  An engine too old to print RESUME gives `cache` 0, which only makes a reused prefix count as work."""
    engine = svc.engine
    if getattr(engine, "batch", 0):      # --batch: the engine's progress is one global line, not this request's
        return None
    progress = getattr(engine, "progress", None)
    if not progress:
        return None
    read, total = progress
    if total <= 0 or total - read <= PP_DONE_TAIL:
        return None
    return {"total": int(total), "cache": int(getattr(engine, "reused", 0) or 0), "processed": int(read),
            "time_ms": int(getattr(engine, "progress_ms", 0) or 0)}


def legacy_chunks(chunks):
    """A stream's chunks for a `functions` request (frontend.legacy_functions): each choice's call as the old
    function_call (legacy_function_call).  Closing it closes the stream it reads."""
    try:
        for c in chunks:
            for choice in (c or {}).get("choices") or ():
                legacy_function_call(choice)
            yield c
    finally:
        chunks.close()


def openai_chunks(svc: Service, req: dict, ids, thinking, tools, max_new, cancel, run=None, force=None,
                  auto_ctx=None, live: live_mod.LiveRequest | None = None, rid: str | None = None):
    """With `logprobs` asked (upstream's Intel port 4ba35fd), each chunk carries the log-probabilities of the tokens
    the engine wrote since the last one (the model's, before sampling, temperature and penalties; the stop token is
    not listed), under `content` or, while it thinks, `reasoning_content`."""
    chunks = _openai_chunks(svc, req, ids, thinking, tools, max_new, cancel, run, force, auto_ctx=auto_ctx,
                            live=live, rid=rid)
    if top_logprobs(req) is None:
        yield from chunks
        return
    lp = LogprobEntries(svc, allowed_ids(req), cancel)
    try:
        for c in chunks:
            if c and c.get("choices"):
                d = c["choices"][0].get("delta") or {}
                # the entries whose tokens spell this chunk's text (upstream 9ea044962): the thinking's under
                # reasoning_content, the answer's under content
                for key in ("reasoning_content", "content"):
                    if d.get(key):
                        got = lp.spell(svc.engine, d[key])
                        if got:
                            c["choices"][0].setdefault("logprobs", {})[key] = got
            yield c
    finally:
        chunks.close()                              # a client that went: the run stops now, as without logprobs


def _latest_user_text(messages) -> str:
    """Concatenate only the text parts of the latest normalized user message (no system, history, tools, images)."""
    if not isinstance(messages, list):
        return ""
    for msg in reversed(messages):
        if not isinstance(msg, dict) or msg.get("role") != "user":
            continue
        content = msg.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = [p.get("text", "") for p in content
                     if isinstance(p, dict) and p.get("type") in ("text", "input_text")
                     and isinstance(p.get("text"), str)]
            return "\n".join(p for p in parts if p)
        return ""
    return ""


def _build_auto_ctx(messages, *, has_tools: bool, has_format: bool, has_grammar: bool,
                    multi_choice: bool = False) -> script_guard.AutoContext:
    eligible = not (has_tools or has_format or has_grammar or multi_choice)
    return script_guard.AutoContext(eligible=eligible, user_text=_latest_user_text(messages) if eligible else "")


def _auto_in_content(parser, harmony: bool) -> bool:
    if harmony:
        return False
    own = getattr(parser, "auto_in_content", None)
    if own is not None:
        return bool(own)
    return parser.state == "content"


def _auto_safe_boundary(parser, harmony: bool) -> bool:
    if harmony:
        return False
    own = getattr(parser, "auto_safe_boundary", None)
    if own is not None:
        return bool(own)
    return parser.state == "content" and not parser.buf and not getattr(parser, "pending", False)


def _openai_chunks(svc: Service, req: dict, ids, thinking, tools, max_new, cancel, run=None, force=None,
                   auto_ctx=None, live: live_mod.LiveRequest | None = None, rid: str | None = None):
    """`run`: the events to send instead of Service.run's (run_with_mcp); its ("mcp", {...}) items become chunks with
    an empty delta and a `strata_mcp` field, which only the web app reads.  `force`: see Service.run."""
    cid, created = rid or ("chatcmpl-" + uuid.uuid4().hex[:24]), int(time.time())
    model = svc.model_for(req)
    # llama.cpp's flag, and its default: a client that wants prompt progress asks for it, and nothing changes for one
    # that does not.  Strata already sends a keep-alive comment on every PP line, so this only fills that line in.
    want_progress = bool(req.get("return_progress"))
    fingerprint = system_fingerprint(svc)
    customs = custom_tool_names(req)              # their calls: {"type": "custom", "custom": {"name", "input"}}

    def chunk(delta, finish=None):
        return {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                "system_fingerprint": fingerprint,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

    # 台帳 0832（upstream f7734779bd、#2391）: role-only chunk は最初の data の直前に出す。
    # prompt を読む前だと TTFR が 0 と計測されるため。keep-alive の comment は従来どおり先。
    opened = False

    def first():
        nonlocal opened
        if opened:
            return ()
        opened = True
        return (chunk({"role": "assistant", "content": ""}),)

    calls = 0
    streamed = {}                                  # tool call id -> index, for calls sent piece by piece
    finished = set()                               # ... and the ones whose final tool_call came (#211)
    run_kw: dict[str, Any] = {"auto_ctx": auto_ctx} if auto_ctx is not None else {}
    if live is not None:
        run_kw["live"] = live
    for kind, x in run if run is not None else svc.run(ids, thinking, tools, max_new, req, cancel, force=force,
                                                       declared_only=True, **run_kw):
        if kind == "ping":
            # a PP line: the prompt is being read and there is nothing to say yet.  It used to be only the SSE comment;
            # now it carries the progress when the client asked, and stays the comment when there is nothing to report.
            pp = prompt_progress(svc) if want_progress else None
            if pp is not None:
                yield from first()
            yield None if pp is None else {**chunk({}), "prompt_progress": pp}
        elif kind == "mcp":
            yield from first()
            c = chunk({})
            c["strata_mcp"] = x
            yield c
        elif kind == "event":
            ev = cast(Event, x)
            call = cast(ToolCall, ev.call)          # (every tool_* event carries its call)
            if ev.kind == "reasoning" and ev.text:
                # llama.cpp's reasoning_content and vLLM's reasoning: the same text, for a client that reads either
                yield from first()
                yield chunk({"reasoning_content": ev.text, "reasoning": ev.text})
            elif ev.kind == "content" and ev.text:
                yield from first()
                yield chunk({"content": ev.text})
            elif ev.kind in ("tool_start", "tool_args") and call.name in customs:
                pass                                # a custom tool's input is sent whole, with its tool_call
            elif ev.kind == "tool_call" and call.name in customs:
                yield from first()
                given = call.arguments
                text = given["input"] if isinstance(given, dict) and set(given) == {"input"} \
                    and isinstance(given["input"], str) else json.dumps(given, ensure_ascii=False)
                yield chunk({"tool_calls": [{"index": calls, "id": call.id, "type": "custom",
                                             "custom": {"name": call.name, "input": text}}]})
                calls += 1
            elif ev.kind == "tool_start":
                yield from first()
                streamed[call.id] = calls
                calls += 1
                yield chunk({"tool_calls": [{"index": streamed[call.id], "id": call.id, "type": "function",
                                             "function": {"name": call.name, "arguments": ""}}]})
            elif ev.kind == "tool_args":
                yield from first()
                yield chunk({"tool_calls": [{"index": streamed[call.id], "function": {"arguments": ev.text}}]})
            elif ev.kind == "tool_call" and call.id in streamed:
                finished.add(getattr(ev.call, "id", None))
            elif ev.kind == "tool_call":
                yield from first()
                args = json.dumps(call.arguments, ensure_ascii=False)
                yield chunk({"tool_calls": [{"index": calls, "id": call.id, "type": "function",
                                             "function": {"name": call.name, "arguments": args}}]})
                calls += 1
        else:
            # a streamed call without its final tool_call is one the output ended inside: not "tool_calls" (#211)
            yield from first()                     # 空の答えも role で始める
            whole = calls and streamed.keys() <= finished
            fin = cast(dict, x)                     # the run's last item: the DONE figures
            ended = fin["finish"]
            finish = "tool_calls" if whole and ended == "stop" else {"cancel": "stop"}.get(ended, ended)
            last = chunk({}, finish)
            pt = fin.get("prompt_tokens", len(ids))     # after MCP rounds: the last round's prompt
            last["usage"] = {"prompt_tokens": pt, "completion_tokens": fin["completion_tokens"],
                             "total_tokens": pt + fin["completion_tokens"],
                             # the part of the prompt the conversation cache already held (OpenAI's field)
                             "prompt_tokens_details": {"cached_tokens": fin.get("reused") or 0},
                             # the thinking's share of completion_tokens
                             "completion_tokens_details": {"reasoning_tokens": fin.get("reasoning_tokens") or 0}}
            if fin.get("timings"):
                last["timings"] = fin["timings"]          # llama.cpp's field: the speed its clients show
            if fin.get("rejected_tool_calls"):          # #3796: only when a call was refused as undeclared
                last["strata_rejected_tool_calls"] = fin["rejected_tool_calls"]
            yield last


def openai_choices(n: int, choice):
    """The chunks of n choices (`choice(k)`: choice k's chunks), one choice after another, each chunk under its
    choice's index.  The usage is the request's: the prompt once, every choice's completion tokens, on the last
    choice's finishing chunk.  Every chunk carries the first choice's id and created, as OpenAI's chunks of one
    completion do.  A choice that fails ends the whole request."""
    total: dict | None = None
    first: tuple | None = None
    for k in range(n):
        chunks = choice(k)
        try:
            for c in chunks:
                if c is not None and "id" in c:
                    if first is None:
                        first = c["id"], c.get("created")
                    c["id"], c["created"] = first
                if c is None or not c.get("choices"):
                    yield c
                    continue
                c["choices"][0]["index"] = k
                if "usage" in c:
                    u = c.pop("usage")
                    if total is None:
                        total = u
                    else:
                        done = total["completion_tokens"] + u["completion_tokens"]
                        thought = sum((x.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
                                      for x in (total, u))
                        total = {**total, "completion_tokens": done, "total_tokens": total["prompt_tokens"] + done,
                                 "completion_tokens_details": {"reasoning_tokens": thought}}
                    if k == n - 1:
                        c["usage"] = total
                yield c
        finally:
            chunks.close()


def openai_collect_choices(chunks) -> dict:
    """openai_collect for n choices: each choice's chunks collected on their own, then one response."""
    groups: dict = {}
    for c in chunks:
        if c is not None:
            groups.setdefault(c["choices"][0]["index"], []).append(c)
    outs = [openai_collect(groups[k]) for k in sorted(groups)]
    out = outs[-1]
    out["choices"] = [{**o["choices"][0], "index": k} for k, o in zip(sorted(groups), outs)]
    return out


def _is_json(text: str) -> bool:
    try:
        json.loads(text)
        return True
    except ValueError:
        return False


def cite_chunks(chunks, search_tools):
    """The chunks, with one more before the finishing one: the url_citation annotations of the addresses the answer
    writes from what the web search found (OpenAI's message.annotations)."""
    text: list[str] = []
    for c in chunks:
        choice = c["choices"][0] if c is not None and c.get("choices") else None
        if choice is not None:
            text.append(choice["delta"].get("content") or "")
            if choice.get("finish_reason") is not None:
                notes = [{"type": "url_citation", "url_citation": {"start_index": x["start"], "end_index": x["end"],
                                                                   "url": x["url"], "title": x["title"]}}
                         for x in search_api.cited("".join(text), search_tools.sources)]
                if notes:
                    yield {**{k: c[k] for k in ("id", "object", "created", "model", "system_fingerprint") if k in c},
                           "choices": [{"index": 0, "delta": {"annotations": notes}, "finish_reason": None}]}
        yield c


def openai_collect(chunks) -> dict:
    content, reasoning, last, mcp = [], [], None, []
    notes: list[dict] = []                         # a web search's url_citation annotations (cite_chunks)
    by_index: dict = {}
    lps: dict[str, list] = {"content": [], "reasoning_content": []}
    for c in chunks:
        if c is None:                              # a heartbeat
            continue
        for k, v in (c["choices"][0].get("logprobs") or {}).items():
            lps[k].extend(v)
        if c.get("strata_mcp"):
            mcp.append(c["strata_mcp"])
        d = c["choices"][0]["delta"]
        content.append(d.get("content") or "")
        reasoning.append(d.get("reasoning_content") or "")
        notes += d.get("annotations") or []
        for tc in d.get("tool_calls") or []:       # streamed calls arrive in pieces: merge them by index
            if tc.get("type") == "custom":         # a custom tool's call comes whole
                by_index[tc.get("index", len(by_index))] = {k: v for k, v in tc.items() if k != "index"}
                continue
            cur = by_index.setdefault(tc.get("index", len(by_index)),
                                      {"id": None, "type": "function", "function": {"name": "", "arguments": ""}})
            cur["id"] = tc.get("id") or cur["id"]
            fn = tc.get("function") or {}
            cur["function"]["name"] += fn.get("name") or ""
            cur["function"]["arguments"] += fn.get("arguments") or ""
        last = c
    calls = [by_index[i] for i in sorted(by_index)]
    assert last is not None                         # openai_chunks always ends with the finishing chunk
    if last["choices"][0]["finish_reason"] != "tool_calls":
        calls = [c for c in calls if c.get("type") == "custom"
                 or _is_json(c["function"]["arguments"])]   # a call the output ended inside (#211)
    msg: dict = {"role": "assistant", "content": "".join(content) or None}
    if "".join(reasoning):
        msg["reasoning_content"] = msg["reasoning"] = "".join(reasoning)
    if calls:
        msg["tool_calls"] = calls
    if notes:
        msg["annotations"] = notes
    if mcp:
        msg["strata_mcp"] = mcp
    out = {"id": last["id"], "object": "chat.completion", "created": last["created"], "model": last["model"],
           **({"system_fingerprint": last["system_fingerprint"]} if "system_fingerprint" in last else {}),
           "choices": [{"index": 0, "message": msg, "finish_reason": last["choices"][0]["finish_reason"]}],
           "usage": last.get("usage")}
    if last.get("timings"):
        out["timings"] = last["timings"]
    if last.get("strata_rejected_tool_calls"):
        out["strata_rejected_tool_calls"] = last["strata_rejected_tool_calls"]
    if lps["content"] or lps["reasoning_content"]:
        out["choices"][0]["logprobs"] = {"content": lps["content"],
                                         **({"reasoning_content": lps["reasoning_content"]}
                                            if lps["reasoning_content"] else {})}
    return out


def logprob_span(text: str, part: str, entries: list):
    """The entries whose tokens spell `part`, a piece of `text`, or None when the tokens do not spell `text` or no
    token boundary falls at both ends of `part`."""
    if "".join(e["token"] for e in entries) != text:
        return None
    start = text.find(part)
    if start < 0:
        return None
    at, first = 0, None
    for i, e in enumerate(entries):
        if at == start and first is None:
            first = i
        if at == start + len(part) and first is not None:
            return entries[first:i]
        at += len(e["token"])
    return entries[first:] if first is not None and at == start + len(part) else None


def _same_json(a: str, b: str) -> bool:
    """Are two strings the same JSON value (whitespace and key order aside)?"""
    try:
        return json.loads(a) == json.loads(b)
    except ValueError:
        return False


def _structured_logprobs(choice: dict, content: str):
    """(content, logprobs) of a validated json_schema / json_object reply (upstream 9ea044962, #3200).

    structured_chunks returns the canonical JSON the validator made, which the model never wrote, so its tokens do not
    spell it.  A run of tokens that spells what is returned is used as it is; tokens that spell the model's own JSON,
    the same JSON value (the fenced-with-spaces case, the common one), return the model's form, so the joined tokens
    are the content again.  Otherwise no logprobs: a caller joining the tokens must not get something that differs."""
    lps = choice.get("logprobs")
    if not lps or not lps.get("content"):
        return content, None
    raw = choice["message"]["content"] or ""
    entries = lps["content"]
    if raw == content:
        return content, _with_reasoning(lps, entries)
    span = logprob_span(raw, content, entries)
    if span is not None:
        return content, _with_reasoning(lps, span)
    inner = extract_json(raw)
    if inner and _same_json(inner, content):
        span = logprob_span(raw, inner, entries)
        if span is not None:
            return inner, _with_reasoning(lps, span)
    return content, None


def _with_reasoning(lps: dict, entries: list) -> dict:
    out = {"content": entries}
    if lps.get("reasoning_content"):
        out["reasoning_content"] = lps["reasoning_content"]
    return out


def structured_chunks(chunks, validator):
    """Buffer structured streams so a client never receives unvalidated content.  A turn that calls a tool goes out
    as written: the schema is for the final answer (#60, as on /v1/responses and Messages)."""
    buffered = []
    heartbeat = time.monotonic()
    try:
        for chunk in chunks:
            progress = chunk is not None and "prompt_progress" in chunk
            if chunk is not None and not progress:
                buffered.append(chunk)      # a progress chunk carries no content: there is nothing in it to validate
            if chunk is None or progress or time.monotonic() - heartbeat >= 1:
                heartbeat = time.monotonic()
                yield chunk if progress else None
        result = openai_collect(buffered)
        choice = result["choices"][0]
        if choice["finish_reason"] == "tool_calls":
            yield from buffered
            return
        content = validated_json(choice["message"]["content"], validator, choice["finish_reason"])
        # logprobs: the entries spell what the model wrote, which is replaced here with the canonical JSON;
        # _structured_logprobs gives back the form the tokens spell, or None
        content, logprobs = _structured_logprobs(choice, content)
        yield buffered[0]
        delta = {"content": content}
        if choice["message"].get("reasoning_content"):
            delta["reasoning_content"] = delta["reasoning"] = choice["message"]["reasoning_content"]
        piece = {"index": 0, "delta": delta, "finish_reason": None}
        if logprobs:
            piece["logprobs"] = logprobs
        yield {**buffered[0], "choices": [piece]}
        end = buffered[-1]
        if end["choices"][0].get("logprobs"):       # those went out in the piece above (or were dropped with it)
            end = {**end, "choices": [{k: v for k, v in end["choices"][0].items() if k != "logprobs"}]}
        yield end
    finally:
        chunks.close()


# ------------------------------------------------------------------------------------------------ Anthropic
def anthropic_usage(ids, reused, output_tokens: int) -> dict:
    """Anthropic's usage of a prompt the conversation cache held `reused` tokens of: those are cache reads, the rest
    a cache write (it stays for the next request); input_tokens keeps the last token, as 0 makes Claude Code count
    the prompt twice (#1013)."""
    reused = max(0, min(reused or 0, len(ids) - 1))
    return {"input_tokens": 1, "cache_creation_input_tokens": len(ids) - reused - 1,
            "cache_read_input_tokens": reused, "output_tokens": output_tokens}


def anthropic_search_blocks(x: dict, calls: dict) -> list[dict]:
    """A web search tool's activity (run_with_mcp's "mcp" events) as Anthropic's server tool blocks: its call a
    server_tool_use block (web_search or web_fetch), its result a web_search_tool_result (or web_fetch_tool_result)
    block.  `calls`: call id -> the tool's name, filled here.  The results' encrypted_content is the snippet, in
    base64: this server keeps nothing to decrypt it with, and a client only sends it back."""
    sid = "srvtoolu_" + str(x.get("id", "")).removeprefix("call_")
    if x.get("event") == "call":
        raw = x.get("arguments")
        args: dict = raw if isinstance(raw, dict) else {}
        fetch = x.get("name") == "fetch_page"
        calls[x.get("id")] = "web_fetch" if fetch else "web_search"
        return [{"type": "server_tool_use", "id": sid, "name": calls[x.get("id")],
                 "input": {"url": args.get("url")} if fetch else {"query": args.get("query")}}]
    if x.get("event") != "result" or x.get("id") not in calls:
        return []
    if calls[x.get("id")] == "web_fetch":
        src = (x.get("sources") or [{}])[0]
        content: dict | list = (
            {"type": "web_fetch_result", "url": src.get("url"), "content": {
                "type": "document", "title": src.get("title"),
                "source": {"type": "text", "media_type": "text/plain", "data": x.get("text", "")}}}
            if x.get("ok") else {"type": "web_fetch_tool_error", "error_code": "unavailable"})
        return [{"type": "web_fetch_tool_result", "tool_use_id": sid, "content": content}]
    content = ([{"type": "web_search_result", "url": r["url"], "title": r["title"], "page_age": None,
                 "encrypted_content": base64.b64encode(r["url"].encode()).decode("ascii")}
                for r in x.get("sources") or []] if x.get("ok") else
               {"type": "web_search_tool_result_error", "error_code": "unavailable"})
    return [{"type": "web_search_tool_result", "tool_use_id": sid, "content": content}]


def anthropic_events(svc: Service, req: dict, ids, thinking, tools, max_new, cancel, force=None, run=None,
                     deferred=False, auto_ctx=None, live: live_mod.LiveRequest | None = None,
                     rid: str | None = None):
    """`run`: the events to send instead of Service.run's (run_with_mcp with the web search tools): their activity
    becomes Anthropic's server tool blocks (anthropic_search_blocks) and usage.server_tool_use."""
    mid = rid or ("msg_" + uuid.uuid4().hex[:24])

    def start(reused):
        # sent with the reply's first piece, once the engine has said how much of the prompt its cache held (its
        # RESUME line), so message_start's usage names the cache reads and writes as message_delta's does; until
        # then the heartbeats go out as pings
        return "message_start", {"type": "message_start", "message": {
            "id": mid, "type": "message", "role": "assistant", "model": svc.model_for(req), "content": [],
            "stop_reason": None, "stop_sequence": None, "usage": anthropic_usage(ids, reused, 0)}}
    started = False
    index, open_kind, used_tool = -1, None, False
    thought: list[str] = []                        # the open thinking block's text: its signature at its end

    def closing():
        if open_kind == "thinking":
            yield "content_block_delta", {"type": "content_block_delta", "index": index, "delta": {
                "type": "signature_delta", "signature": thinking_signature("".join(thought))}}
            thought.clear()
        yield "content_block_stop", {"type": "content_block_stop", "index": index}

    streamed, finished = set(), set()              # calls sent piece by piece; those whose final tool_call came (#211)
    server_calls: dict = {}                        # the web search calls run here: id -> web_search / web_fetch
    run_kw: dict[str, Any] = {"auto_ctx": auto_ctx} if auto_ctx is not None else {}
    if live is not None:
        run_kw["live"] = live
    for kind, x in run if run is not None else svc.run(ids, thinking, tools, max_new, req, cancel, force=force,
                                                       declared_only=True, deferred=deferred, **run_kw):
        if kind == "ping":
            yield None
            continue
        if not started:
            started = True
            yield start(cast(dict, x).get("reused") if kind == "done" else
                        0 if getattr(svc.engine, "batch", 0) else getattr(svc.engine, "reused", 0))
        if kind == "mcp":
            for server_block in anthropic_search_blocks(cast(dict, x), server_calls):
                if open_kind is not None:
                    yield from closing()
                index += 1
                open_kind = server_block["type"]
                if open_kind == "server_tool_use":       # its input as one piece, as a tool_use's
                    yield "content_block_start", {"type": "content_block_start", "index": index,
                                                  "content_block": {**server_block, "input": {}}}
                    yield "content_block_delta", {"type": "content_block_delta", "index": index, "delta": {
                        "type": "input_json_delta",
                        "partial_json": json.dumps(server_block["input"], ensure_ascii=False)}}
                else:
                    yield "content_block_start", {"type": "content_block_start", "index": index,
                                                  "content_block": server_block}
            continue
        if kind == "event":
            ev = cast(Event, x)
            call = cast(ToolCall, ev.call)          # (None but for the tool_* events)
            if ev.kind == "tool_args":
                yield "content_block_delta", {"type": "content_block_delta", "index": index,
                                              "delta": {"type": "input_json_delta", "partial_json": ev.text}}
                continue
            if ev.kind == "tool_call" and call.id in streamed:
                finished.add(getattr(ev.call, "id", None))
                continue
            want = {"reasoning": "thinking", "content": "text", "tool_call": "tool_use",
                    "tool_start": "tool_use"}[ev.kind]
            if ev.kind not in ("tool_call", "tool_start") and not ev.text:
                continue
            if ev.kind == "tool_start":
                streamed.add(call.id)
                used_tool = True
            if open_kind != want or want == "tool_use":
                if open_kind is not None:
                    yield from closing()
                index += 1
                open_kind = want
                block = {"thinking": {"type": "thinking", "thinking": "", "signature": ""},
                         "text": {"type": "text", "text": ""},
                         # Anthropic's ids start "toolu_"; the client sends it back as tool_result.tool_use_id
                         "tool_use": {"type": "tool_use", "id": "toolu_" + ev.call.id.removeprefix("call_")
                                      if ev.call else "", "name":
                                      ev.call.name if ev.call else "", "input": {}}}[want]
                yield "content_block_start", {"type": "content_block_start", "index": index, "content_block": block}
            if want == "thinking":
                thought.append(ev.text)
                yield "content_block_delta", {"type": "content_block_delta", "index": index,
                                              "delta": {"type": "thinking_delta", "thinking": ev.text}}
            elif want == "text":
                yield "content_block_delta", {"type": "content_block_delta", "index": index,
                                              "delta": {"type": "text_delta", "text": ev.text}}
            elif ev.kind == "tool_start":
                pass                                # its input follows as tool_args pieces
            else:
                used_tool = True
                yield "content_block_delta", {"type": "content_block_delta", "index": index, "delta": {
                    "type": "input_json_delta", "partial_json": json.dumps(call.arguments, ensure_ascii=False)}}
        else:
            if open_kind is not None:
                yield from closing()
            assert isinstance(x, dict)                  # the run's last item: the DONE figures
            asked = req.get("max_tokens")
            stop = "stop_sequence" if x.get("stop_sequence") is not None else \
                "tool_use" if used_tool and streamed <= finished and x["finish"] == "stop" else \
                "model_context_window_exceeded" if x["finish"] == "length" and isinstance(asked, int) \
                and x["completion_tokens"] < asked else \
                {"stop": "end_turn", "length": "max_tokens", "cancel": "end_turn"}[x["finish"]]
            # the final counts: the engine's own figure of the prompt its cache held
            usage: dict = anthropic_usage(ids, x.get("reused"), x["completion_tokens"])
            if server_calls:
                usage["server_tool_use"] = {
                    "web_search_requests": sum(v == "web_search" for v in server_calls.values()),
                    "web_fetch_requests": sum(v == "web_fetch" for v in server_calls.values())}
            delta_event = {"type": "message_delta",
                           "delta": {"stop_reason": stop, "stop_sequence": x.get("stop_sequence")}, "usage": usage}
            if x.get("rejected_tool_calls"):
                delta_event["strata_rejected_tool_calls"] = x["rejected_tool_calls"]     # #3796
            yield "message_delta", delta_event
            yield "message_stop", {"type": "message_stop"}


def anthropic_collect(events) -> dict:
    msg, blocks = None, []
    for item in events:
        if item is None:                           # a heartbeat
            continue
        name, e = item
        if name == "message_start":
            msg = e["message"]
        elif name == "content_block_start":
            blocks.append(dict(e["content_block"]))
        elif name == "content_block_delta":
            d, b = e["delta"], blocks[-1]
            if d["type"] == "text_delta":
                b["text"] += d["text"]
            elif d["type"] == "thinking_delta":
                b["thinking"] += d["thinking"]
            elif d["type"] == "signature_delta":
                b["signature"] = d["signature"]
            else:                                  # input_json_delta pieces: parsed when complete
                b["_json"] = b.get("_json", "") + d["partial_json"]
        elif name == "content_block_stop" and blocks and "_json" in blocks[-1]:
            b = blocks[-1]
            raw = b.pop("_json") or "{}"
            try:
                b["input"] = json.loads(raw)
            except ValueError:                     # a call the output ended inside (#211): what it wrote, as text
                blocks[-1] = {"type": "text", "text": raw}
        elif name == "message_delta":
            assert msg is not None
            msg["stop_reason"] = e["delta"]["stop_reason"]
            msg["stop_sequence"] = e["delta"].get("stop_sequence")
            msg["usage"].update(e["usage"])
            if e.get("strata_rejected_tool_calls"):
                msg["strata_rejected_tool_calls"] = e["strata_rejected_tool_calls"]
    assert msg is not None                          # anthropic_events always starts with message_start
    msg["content"] = blocks
    return msg


def anthropic_prepare_format(req: dict, messages, tools):
    """prepare_format for Anthropic's output_config.format -> (messages, validator or None); its errors name the
    request's own field."""
    try:
        return prepare_format(anthropic_format(req), messages, with_tools=bool(tools))
    except ValueError as e:
        raise ValueError(str(e).replace("response_format", "output_config.format")) from None


def anthropic_structured(events, validator):
    """anthropic_events for a structured answer (output_config.format), buffered so a client never receives
    unvalidated text: the text blocks are checked against the schema and sent as one, after the thinking.  An answer
    that calls a tool goes out as written: the schema is for the final answer (as on /v1/responses, #782)."""
    buffered = []
    heartbeat = time.monotonic()
    try:
        for item in events:
            if item is not None:
                buffered.append(item)
            if item is None or time.monotonic() - heartbeat >= 1:
                heartbeat = time.monotonic()
                yield None
        msg = anthropic_collect(buffered)
        if msg["stop_reason"] == "tool_use":
            yield from buffered
            return
        text = "".join(b["text"] for b in msg["content"] if b["type"] == "text")
        finish = "length" if msg["stop_reason"] == "max_tokens" else "stop"
        content = validated_json(text, validator, finish)
        index, in_text = 0, False
        for name, e in buffered:
            if name == "content_block_start":
                in_text = e["content_block"]["type"] == "text"
            if name.startswith("content_block_"):
                if not in_text:
                    yield name, {**e, "index": index}
                    index += name == "content_block_stop"
                elif name == "content_block_stop":
                    in_text = False
                continue
            if name == "message_delta":
                yield "content_block_start", {"type": "content_block_start", "index": index,
                                              "content_block": {"type": "text", "text": ""}}
                yield "content_block_delta", {"type": "content_block_delta", "index": index,
                                              "delta": {"type": "text_delta", "text": content}}
                yield "content_block_stop", {"type": "content_block_stop", "index": index}
            yield name, e
    finally:
        events.close()


# ------------------------------------------------------------------------------------------------ HTTP
# Anthropic's error types by HTTP status (its "errors" page); a 5xx without its own is an api_error
ANTHROPIC_ERROR_TYPES = {400: "invalid_request_error", 401: "authentication_error", 403: "permission_error",
                         404: "not_found_error", 409: "conflict_error", 413: "request_too_large",
                         429: "rate_limit_error", 500: "api_error", 529: "overloaded_error"}


def api_error_body(path: str, status: int, obj, request_id: str | None = None):
    """An error body in the shape of the API its path belongs to: Anthropic's routes (/v1/messages...) answer
    {"type": "error", "error": {"type", "message"}}, the other /v1/ routes OpenAI's {"error": {"message", "type",
    "param", "code"}} (param and code null when the error has none).  Anything else is left as it is."""
    err = obj.get("error") if isinstance(obj, dict) else None
    if status < 400 or not isinstance(err, dict) or not path.startswith("/v1/"):
        return obj
    message = str(err.get("message") or "")
    if path.startswith("/v1/messages"):
        if obj.get("type") == "error" and request_id is None:
            return obj
        # 台帳 0804（upstream 25d88c4a5b）: 502/503 は overload と読ませないため既存の type を保つ
        kind = ANTHROPIC_ERROR_TYPES.get(status)
        if kind is None:
            kind = err.get("type") or "api_error" if status >= 500 else "invalid_request_error"
        error = {**err, "type": kind, "message": message}
        body = {"type": "error", **obj, "error": error}
        if request_id:
            body["request_id"] = request_id
        return body
    kind = err.get("type") or ("server_error" if status >= 500 else "invalid_request_error")
    return {**obj, "error": {**err, "message": message, "type": kind, "param": err.get("param"),
                             "code": err.get("code")}}


CHUNKED_BODY_MAX = 256 << 20                # #893: the most a Transfer-Encoding: chunked body may hold (in memory)


def body_limit() -> int:
    """The most a request body may hold, in bytes (read into memory): 256 MiB, which is a million-token conversation
    with room to spare; XESTRATA_MAX_BODY_MIB changes it (0 or an unreadable value: the default).  A larger one is
    answered 413 before it is read (a Content-Length of 10 TB used to be read until the client gave up)."""
    try:
        mib = int(envvars.get("MAX_BODY_MIB", "0"))
    except ValueError:
        mib = 0
    return mib << 20 if mib > 0 else CHUNKED_BODY_MAX


def parse_multipart(ctype: str, body: bytes) -> tuple[dict, list[bytes]]:
    """A multipart/form-data body (OpenAI's /v1/images/edits) -> (its text fields, the bytes of its image or image[]
    files in order); the numbers the JSON request takes as numbers (n, seed, steps, num_inference_steps,
    output_compression, partial_images whole; vLLM-Omni's guidance_scale and true_cfg_scale) as numbers, stream's true
    or false (as OpenAI's SDK writes a boolean in a form) as a bool, both as images.parse_number and parse_flag read
    them, the mask file's bytes as "mask" and the control's picture's as "control_image"."""
    from email.parser import BytesParser
    from email.policy import HTTP
    msg = BytesParser(policy=HTTP).parsebytes(b"Content-Type: " + ctype.encode("latin-1") + b"\r\n\r\n" + body)
    if not msg.is_multipart():
        raise ValueError("the multipart/form-data body could not be read")
    fields: dict = {}
    files: list[bytes] = []
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        raw = part.get_payload(decode=True)
        data = raw if isinstance(raw, bytes) else b""
        if name in ("image", "image[]"):
            files.append(data)
        elif name == "mask":
            fields["mask"] = data
        elif name == "control_image":   # the control's picture (serve/image_controls.py)
            fields["control_image"] = data
        elif isinstance(name, str) and name:
            value = data.decode("utf-8", "replace")
            fields[name] = value
            whole = name in ("n", "seed", "steps", "num_inference_steps", "output_compression", "partial_images")
            # read as the image entries read them (out of range, or not a number or a boolean: the request's own 400)
            with contextlib.suppress(images_api.ImageRequestError):
                if name == "stream":
                    fields[name] = images_api.parse_flag(value, name, value)
                elif whole or name in ("guidance_scale", "true_cfg_scale"):
                    fields[name] = images_api.parse_number(value, name, -math.inf, math.inf, value, whole)
    return fields, files


class BadBody(Exception):
    """A request body that cannot be read (a malformed or oversized chunked body): the status and the sentence."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def make_handler(svc: Service):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"                       # SSE ends by closing the connection

        record = None                                       # #332: this request's monitor record, if kept
        debug = None                                        # this request's debug chat log record, if kept
        watch_done = None                                   # #430 #431: stops this request's disconnect watcher
        live: live_mod.LiveRequest | None = None            # active live request for POST /v1/answer_now
        body_read = False                                   # whether a handler took this request's body
        DRAIN_SECONDS = 5                                   # the longest an unread body is read and dropped
        SESSION_HEADERS = (
            "x-opencode-session-id", "x-opencode-session", "x-llm-flow-id", "x-claude-code-session-id",
            "x-session-id", "x-session-affinity", "x-grok-conv-id", "x-grok-session-id",
        )

        def _session_id(self, req=None) -> str | None:
            """Conversation/session identity from standard session headers, then body session_id / prompt_cache_key."""
            for h in self.SESSION_HEADERS:
                v = (self.headers.get(h) or "").strip()
                if v:
                    return v
            if isinstance(req, dict):
                for key in ("session_id", "prompt_cache_key"):
                    val = req.get(key)
                    if isinstance(val, str) and val.strip():
                        return val.strip()
            return None

        def _client_request_id(self) -> str | None:
            return (self.headers.get("x-client-request-id") or "").strip()[:256] or None

        def _open_live(self, rid: str, req: dict) -> live_mod.LiveRequest:
            self.live = svc.live_requests.open(rid, self._session_id(req), self._client_request_id())
            return self.live

        def _image_access(self) -> image_source.ImageSources | None:
            if svc.image_sources is None:
                return None
            return image_source.policy_for_request(svc.image_sources, self.client_address, self.headers)

        def log_message(self, fmt, *args):
            pass

        def handle_one_request(self):
            self.answer_started = False
            super().handle_one_request()
            self._drain_body()

        def send_response(self, code, message=None):
            self.answer_started = True                 # a malformed-request answer can only replace one not yet begun
            super().send_response(code, message)

        def _chunked(self) -> bool:
            """#893: a body sent as Transfer-Encoding: chunked (a relay or proxy that does not buffer it).  By RFC 9112
            it wins over a Content-Length."""
            te = self.headers.get("Transfer-Encoding", "") or ""
            return te.split(",")[-1].strip().lower() == "chunked"

        def _read_chunked(self, limit: int, keep: bool = True, deadline: float | None = None) -> bytes:
            """Decode a chunked body: at most `limit` bytes (BadBody 413 beyond it - the size is checked before a chunk
            is read, so a huge announced chunk is never allocated), BadBody 400 for a malformed one.  keep=False reads
            and drops it (the drain); `deadline` (monotonic) ends the read early."""
            parts: list[bytes] = []
            total = 0
            while True:
                if deadline is not None:
                    wait = deadline - time.monotonic()
                    if wait <= 0:
                        return b"".join(parts)
                    self.connection.settimeout(wait)
                line = self.rfile.readline(1025)
                if not line.endswith(b"\n"):
                    raise BadBody(400, "malformed chunked request body")
                try:
                    size = int(line.split(b";", 1)[0].strip(), 16)
                except ValueError:
                    raise BadBody(400, "malformed chunk size in the request body") from None
                if size < 0:
                    raise BadBody(400, "malformed chunk size in the request body")
                if size == 0:
                    for _ in range(64):                       # the trailers, including the final blank line
                        trailer = self.rfile.readline(8193)
                        if trailer == b"\r\n":
                            return b"".join(parts)
                        if not trailer.endswith(b"\r\n"):
                            raise BadBody(400, "malformed or incomplete chunked request trailers")
                    raise BadBody(400, "too many chunked request trailers")
                total += size
                if total > limit:
                    self.close_connection = True
                    raise BadBody(413, f"the request body is larger than {limit >> 20} MiB")
                left = size
                while left > 0:
                    piece = self.rfile.read(min(left, 1 << 20))
                    if not piece:
                        raise BadBody(400, "the chunked request body ended early")
                    left -= len(piece)
                    if keep:
                        parts.append(piece)
                if self.rfile.read(2) != b"\r\n":
                    raise BadBody(400, "malformed chunked request body")

        def _body(self) -> bytes:
            self.body_read = True
            limit = body_limit()
            if self._chunked():
                return self._read_chunked(limit)
            try:
                length = int(self.headers.get("Content-Length", 0))
            except ValueError:
                raise BadBody(400, "invalid Content-Length") from None
            if length < 0:
                raise BadBody(400, "invalid Content-Length")
            if length > limit:
                self.close_connection = True               # the body is not read: the connection ends with the answer
                raise BadBody(413, f"the request body is larger than {limit >> 20} MiB "
                                   "(XESTRATA_MAX_BODY_MIB raises the limit)")
            return self.rfile.read(length)

        def _drain_body(self):
            """An answer sent before the body was read (a 401, a 403, /load, a method with no handler) must not close
            the connection on unread bytes: the close then sends a reset, and a client that sends its body after the
            headers (http.client, urllib, requests) gets a connection error instead of the answer.  So the body is
            read and dropped here, once, after an answer, in pieces so that its size is never held in memory.  What
            has not arrived DRAIN_SECONDS later is left unread: the limit is time, so that a conversation of many
            megabytes, at any speed the client has, still gets its answer."""
            headers = getattr(self, "headers", None)
            if self.body_read or headers is None:
                return
            if self._chunked():
                try:
                    self._read_chunked(body_limit(), keep=False, deadline=time.monotonic() + self.DRAIN_SECONDS)
                except (BadBody, OSError):
                    self.close_connection = True
                return
            try:
                left = int(headers.get("Content-Length", 0))
            except ValueError:
                return
            if left <= 0:
                return
            deadline = time.monotonic() + self.DRAIN_SECONDS
            try:
                while left > 0 and (wait := deadline - time.monotonic()) > 0:
                    self.connection.settimeout(wait)         # a client that never sends what it announced
                    piece = self.rfile.read1(min(left, 1 << 20))   # one socket read: read() would wait for it all
                    if not piece:
                        break
                    left -= len(piece)
            except OSError:
                pass

        def parse_request(self):
            """Without an API key, every request (any method) first passes the Host check: DNS rebinding protection
            (host_allowed).  With a key a rebinding page cannot authenticate, so the check is skipped: tunnels and
            proxies that pass their own name on keep working."""
            if not super().parse_request():
                return False
            host = self.headers.get("Host")
            if svc.api_key or host_allowed(host, svc.host_names, "*" in svc.allowed_hosts):
                return True
            print(f"[xestrata] refused a request for Host {host!r} from {self.client_address[0]}: not a name this "
                  f"server answers to (add it to \"allowed_hosts\" in the config or XESTRATA_ALLOWED_HOSTS, or set "
                  "an API key)",
                  flush=True)
            self._json(403, {"error": {"type": "forbidden", "message":
                             f"Host {host!r} is not allowed (DNS rebinding protection). Reaching XeStrata under this "
                             f"name on purpose? Add it to \"allowed_hosts\" in the config (xestrata-<model>.json) or "
                             f"to the XESTRATA_ALLOWED_HOSTS environment variable, or set an API key (\"api_key\"), "
                             f"which turns this check off"}})
            return False

        def _foreign_page(self) -> bool:
            """Without an API key, a /v1 POST from a browser page of another site (any site can POST text/plain
            there without a CORS preflight) would burn GPU time: an Origin header must name an allowed page, and
            then the body must be JSON (the Video tab's upload: a form with X-XeStrata-Upload).  No Origin (curl, the
            SDKs, other servers): any content type, as before."""
            origin = self.headers.get("Origin")
            if svc.api_key or not origin:
                return False
            if not origin_allowed(origin, self.headers.get("Host"), svc.host_names,
                                  [*svc.trusted_origins, *svc.cors_origins]):
                print(f"[xestrata] refused an API request from the web page {origin!r} (no API key; add its host to "
                      f"\"allowed_hosts\" or its origin to \"cors_origins\" in the config)", flush=True)
                msg = (f"web pages of {origin} may not use this server without an API key; set \"api_key\", "
                       f"or add the page's host to \"allowed_hosts\" (or its origin to \"cors_origins\") in the config")
                self._json(403, {"error": {"type": "forbidden", "message": msg}})
                return True
            ctype = self.headers.get("Content-Type", "")
            own = self.headers.get("X-XeStrata-Upload") or self.headers.get("X-Strata-Upload")   # its earlier name
            upath = self.path.split("?")[0].rstrip("/")
            if ctype.startswith("multipart/form-data") and own \
                    and (upath in ("/v1/videos", "/v1/videos/sync", "/v1/videos/files", "/v1/videos/segmentations",
                                   "/v1/lora/jobs")
                         or (upath.startswith("/v1/lora/jobs/") and upath.endswith("/images"))):
                return False   # the Video tab's and the LoRA panel's upload: a header of its own, which a page
                #                elsewhere cannot send without a CORS preflight (granted to cors_origins alone)
            if not ctype.startswith("application/json"):
                self._json(415, {"error": {"message": "send application/json"}})
                return True
            return False

        def end_headers(self):
            # HTTP/1.0 without keep-alive: the server closes the connection after every response.  Say so, or a
            # client that pools connections (.NET's SocketsHttpHandler) can put its next request on this socket
            # before the close reaches it, and that request fails with "response ended prematurely" without the
            # server ever reading it (a .NET agent app, 2026-10-03: 25 of ~1000 requests, 1-24 ms after the previous
            # answer).
            if self.live is not None:
                self.send_header("X-Request-Id", self.live.id)
            self.send_header("Connection", "close")
            super().end_headers()

        def _watch_client(self, cancel: threading.Event) -> None:
            """#430 #431: cancel the request as soon as its client hangs up.  A non-streamed request writes nothing
            until it ends, and a streamed one only a keep-alive per prompt chunk (and the first write after a hang-up
            usually still succeeds), so a dropped request kept the engine busy until its answer or the whole prompt
            was done.  Every 0.5 s: the socket readable with nothing to read (EOF) means the client closed it.  A
            request is HTTP/1.0 and fully read here, so no later bytes are expected - data is not a hang-up."""
            done = self.watch_done = threading.Event()
            setattr(cancel, "_xestrata_key", getattr(self, "key_id", None))  # #5004: per-key limits in Service.run()
            sock = self.connection

            def watch():
                while not done.wait(0.5) and not cancel.is_set():
                    try:
                        readable, _, _ = select.select([sock], [], [], 0)
                        gone = bool(readable) and sock.recv(1, socket.MSG_PEEK) == b""
                    except (ConnectionError, TimeoutError):
                        gone = True
                    except (OSError, ValueError):            # the socket was closed here: the request has ended
                        return
                    if gone:
                        self._note(outcome="disconnected")
                        cancel.set()
                        return

            threading.Thread(target=watch, daemon=True, name="xestrata-client-watch").start()

        def _note(self, **values):
            """#332: what the monitor shows about this request (nothing when the monitor is off)."""
            if self.record is not None:
                with svc.status_lock:
                    self.record.update(values)

        def _cors(self):
            """#321: CORS headers for an API path (/v1/*) and an origin the config lists in cors_origins - nothing
            otherwise, so a browser keeps every other page away from the API, /settings, /unload and the MCP tools."""
            if not svc.cors_origins or not self.path.split("?")[0].startswith("/v1/"):
                return
            origin = (self.headers.get("Origin") or "").rstrip("/")
            if "*" in svc.cors_origins:
                allow = "*"
            elif origin and origin in svc.cors_origins:
                allow = origin
                self.send_header("Vary", "Origin")
            else:
                return
            self.send_header("Access-Control-Allow-Origin", allow)
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            # the headers the preflight asks for (SDKs add their own; "*" does not cover Authorization)
            asked = self.headers.get("Access-Control-Request-Headers")
            self.send_header("Access-Control-Allow-Headers",
                             asked or "Authorization, Content-Type, x-api-key, anthropic-version, anthropic-beta")
            self.send_header("Access-Control-Expose-Headers", "X-Request-Id")
            self.send_header("Access-Control-Max-Age", "600")

        def do_DELETE(self):
            """DELETE /v1/responses/{id}: nothing is stored, so there is nothing to delete - OpenAI's 404, in JSON."""
            if not self._authorized():
                return
            path = self.path.split("?")[0].rstrip("/")
            if path.startswith("/v1/responses/"):
                self._json(404, responses_error_body("this server keeps no responses (stateless): there is nothing "
                                                     "to delete", code="not_found"))
            elif path.startswith("/v1/lora/jobs/"):   # a training job, its image, or a version of it
                if not self._authorized():
                    return
                parts = path.strip("/").split("/")
                jobs = self._lora_jobs()
                try:
                    if len(parts) == 4:
                        self._json(200, jobs.delete(parts[3]))
                    elif len(parts) == 6 and parts[4] == "images":
                        self._json(200, jobs.remove_image(parts[3], parts[5]))
                    elif len(parts) == 6 and parts[4] == "versions":
                        self._json(200, jobs.delete_version(parts[3], int(parts[5])))
                    else:
                        self._json(404, {"error": {"message": f"Invalid URL (DELETE {path})",
                                                   "type": "invalid_request_error"}})
                except (lora_train_api.TrainError, ValueError) as e:
                    self._json(*lora_train_api.explain(e))
            elif path.startswith("/v1/videos/") and path.count("/") == 3:   # a video job and its files
                got = self._video_jobs().delete(path[len("/v1/videos/"):]) if svc.images is not None else None
                if got is None:
                    self._json(404, {"error": {"type": "invalid_request_error", "code": "not_found",
                                               "message": "no such video"}})
                else:
                    self._json(200, got)
            else:
                self._json(404, {"error": {"message": f"Invalid URL (DELETE {path})", "type": "invalid_request_error"}})

        def do_PUT(self):
            """PUT /v1/lora/jobs/{id}/captions: the training images' captions, edited on the panel."""
            if not self._authorized():
                return
            path = self.path.split("?")[0].rstrip("/")
            parts = path.strip("/").split("/")
            if len(parts) == 5 and parts[:3] == ["v1", "lora", "jobs"] and parts[4] == "captions":
                try:
                    req = json.loads(self._body() or b"{}")
                    if not isinstance(req, dict):
                        raise ValueError("send a JSON object of image file name -> {caption, note}")
                    self._json(200, self._lora_jobs().set_captions(parts[3], req))
                except (lora_train_api.TrainError, ValueError) as e:
                    self._json(*lora_train_api.explain(e))
            else:
                self._json(404, {"error": {"message": f"Invalid URL (PUT {path})", "type": "invalid_request_error"}})

        def do_OPTIONS(self):
            # a CORS preflight: no credentials come with it, so no API key; the headers only for cors_origins
            self.send_response(204)
            self._cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _json(self, code, obj, headers=None):
            request_id = "req_" + (self.record["id"] if self.record is not None else uuid.uuid4().hex[:12])
            path = self.path.split("?")[0].rstrip("/")
            obj = api_error_body(path, code, obj, request_id)
            if code >= 400 and path.startswith("/v1/messages"):
                headers = {**(headers or {}), "request-id": request_id}
            if self.record is not None:
                with svc.status_lock:
                    self.record["http_status"] = code
                    raw = json.dumps(obj, ensure_ascii=False, indent=2)
                    self.record.update(response=raw[:262144], response_truncated=len(raw) > 262144)
                    for key in ("error", "usage", "timings"):
                        if key in obj:
                            self.record[key] = obj[key]
            body = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            for k, v in (headers or {}).items():
                self.send_header(k, str(v))
            self._cors()
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _has_key(self) -> bool:
            """Whether this request carries the server's key, without answering a 401 (an open /health)."""
            self.key_id = None
            if not svc.api_key:
                return True
            auth = self.headers.get("Authorization", "")
            given = auth[7:].strip() if auth.lower().startswith("bearer ") else self.headers.get("x-api-key", "")
            hit = matched_key(given, svc.api_key)
            if hit is not None:
                self.key_id = hit
                return True
            return False

        def _authorized(self) -> bool:
            if self._has_key():
                return True
            self._json(401, {"error": {"type": "authentication_error", "message": "missing or wrong API key"}})
            return False

        def do_GET(self):
            path = own_path(self.path.split("?")[0].rstrip("/"))
            if path.startswith("/v1/images/loras/fetch/"):   # a Hugging Face fetch of the Images view, as it goes
                if not self._authorized():
                    return
                f = lora_api.FETCHES.get(path[len("/v1/images/loras/fetch/"):])
                if f is None:
                    self._json(404, {"error": {"message": "no such fetch"}})
                    return
                self._json(200, f.view())
                return
            if path.startswith("/v1/xestrata/replies/"):      # a kept reply again, from its line `from`
                if not self._authorized():
                    return
                reply = REPLIES.get(path[len("/v1/xestrata/replies/"):])
                if reply is None:
                    self._json(404, {"error": {"message": "no such reply (it ended long ago, or never began)"}})
                    return
                try:
                    start = max(0, int(parse_qs(urlsplit(self.path).query).get("from", ["0"])[0]))
                except ValueError:
                    self._json(400, {"error": {"message": "from: a line number"}})
                    return
                self._sse()
                self._stream_reply(reply, start)
                return
            if path.startswith("/tool-media/"):
                if not self._authorized():
                    return
                name = path[len("/tool-media/"):]
                hub = svc.mcp
                if not re.fullmatch(r"[0-9a-f]{64}\.(png|jpg|webp)", name) or not hub or not hub.media_dir:
                    self._json(404, {"error": {"message": "not found"}})
                    return
                file = Path(hub.media_dir) / name
                if not file.is_file():
                    self._json(404, {"error": {"message": "not found"}})
                    return
                body = file.read_bytes()
                self.send_response(200)
                mime = {".png": "image/png", ".jpg": "image/jpeg", ".webp": "image/webp"}[file.suffix]
                self.send_header("Content-Type", mime)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Cache-Control", "private, max-age=86400")
                self.send_header("Cross-Origin-Resource-Policy", "same-origin")
                self.end_headers()
                self.wfile.write(body)
                return
            if path.startswith("/fonts/"):
                # the web app's font (Outfit, OFL 1.1, third_party/main/outfit); without it the page uses the
                # system font
                name = path[len("/fonts/"):]
                f = ROOT / "third_party" / "main" / "outfit" / name
                if "/" in name or "\\" in name or not name.endswith(".woff2") or not f.is_file():
                    self._json(404, {"error": {"message": "not found"}})
                    return
                body = f.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "font/woff2")
                self.send_header("Cache-Control", "max-age=86400")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path.startswith(("/web/locales/", "/web/vendor/")):
                # the page's translations (serve/web/locales/<lang>.json) and the vendored KaTeX
                # (third_party/main/katex): only whitelisted names and types, never a path out of those folders
                sub = web_subtree_file(path)
                if sub is None:
                    self._json(404, {"error": {"message": "not found"}})
                    return
                body = sub[0].read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", sub[1])
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path.startswith("/web/"):
                # the web app's own files (serve/web): styles, script, icon sprite - same origin, no CDN
                name = path[len("/web/"):]
                types = {".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8",
                         ".svg": "image/svg+xml"}
                f = ROOT / "serve" / "web" / name
                ext = os.path.splitext(name)[1]
                if "/" in name or "\\" in name or ext not in types or not f.is_file():
                    self._json(404, {"error": {"message": "not found"}})
                    return
                body = f.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", types[ext])
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path == "/metrics/prometheus":
                if self._authorized():
                    body = svc.prometheus().encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                return
            if path == "/metrics":
                from serve import prometheus
                if prometheus.wants_prometheus(self.headers.get("Accept", ""), urlsplit(self.path).query):
                    if self._authorized():   # a scraper: the text format, vLLM's names (serve/prometheus.py)
                        body = prometheus.render(svc.metrics(), svc.latencies.snapshot()).encode()
                        self.send_response(200)
                        self.send_header("Content-Type", prometheus.CONTENT_TYPE)
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                    return
                if self._authorized():
                    # the last 12 requests; `?requests=all` every one kept (the Monitor's "Show all", issue #35)
                    self._json(200, svc.metrics(all_requests="requests=all" in self.path))
                return
            if path == "/api/requests" and svc.api_monitor:
                if self._authorized():
                    request_id = parse_qs(urlsplit(self.path).query).get("id", [None])[0]
                    records = svc.request_records(request_id)
                    self._json(404 if records is None else 200,
                               {"error": {"message": "request no longer retained"}} if records is None else
                               records if request_id else {"requests": records, "models": svc.monitor_models(),
                                                           "retention": 100, "persistent": False,
                                                           "loaded": svc.loaded(),
                                                           "auto_load": hasattr(svc.engine, "restart")})
                return
            if path == "/settings":
                if self._authorized():
                    self._json(200, {"shared": bool(svc.shared), "defaults": svc.shared})
                return
            if path in ("/sleep", "/v1/sleep"):
                if self._authorized():
                    self._json(200, svc.deep_sleep.status())
                return
            if path == "/v1/xestrata/conversation-cache/exchange":
                if self._authorized():
                    ex = getattr(svc, "conversation_cache_exchange", None)
                    if ex is None:
                        self._json(501, {"error": {
                            "code": 501, "type": "server_error",
                            "message": "conversation cache exchange is disabled "
                                       "(start with --conversation-cache-exchange DIR)",
                        }})
                    else:
                        self._json(200, {"enabled": True, "files": ex.list_files()})
                return
            if path == "/config":                            # #564: the Settings view's keys of the run config
                if self._authorized():
                    self._config_get()
                return
            if path == "/v1/xestrata/translate":             # the Translate panel's model and place choices
                if self._authorized():
                    self._translate_settings_get()
                return
            if path == "/switcher":
                if self._authorized():
                    self._json(200, model_switcher(svc))
                return
            if path == "/skills" or path.startswith("/skills/"):   # the chat's skills (the web page's Skills)
                if self._authorized():
                    self._skills_get(path)
                return
            if path == "/mcp":
                # the MCP servers, their state and tools (the web app's switch and Monitor card)
                if self._authorized():
                    self._json(200, svc.mcp.status() if svc.mcp else {"servers": [], "tools": 0})
                return
            if path == "" or (path == "/api-monitor" and svc.api_monitor):
                body = (ROOT / "serve" / "web" / ("monitor.html" if path else "index.html")).read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                if not path:
                    # the chat's svg/html preview is a sandboxed frame; this keeps it from navigating away to a web
                    # page (a link or <meta refresh> inside a model's html), which no sandbox flag does
                    # (serve/web/preview.js)
                    self.send_header("Content-Security-Policy", PAGE_CSP)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path in ("/health", "/api/health"):
                tr_status = svc.translation.status() if svc.translation is not None else None
                if tr_status is not None and tr_status.get("error") and not self._has_key():
                    # the start failure holds the engine's log path and its last lines: for the key holder only
                    tr_status = {**tr_status, "error": "the translation model did not start"}
                self._json(200, {"status": "ok", "max_context": svc.reported_ctx(), "model": svc.model,
                                 "images": svc.vision is not None, "api_key": bool(svc.api_key),
                                 "image_generation": svc.images is not None,
                                 "image_only": bool(svc.image_only), "llm": not bool(svc.image_only),
                                 "web_search": svc.search_backend is not None,
                                 "image_note": svc.images.note() if svc.images is not None else None,
                                 "image_defaults": svc.images.default.defaults() if svc.images is not None else None,
                                 "image_models": svc.images.models() if svc.images is not None else None,
                                 # the text model's GPU lent to a reply's image calls (use_text_gpu): its setting, and
                                 # whether a job runs there now (the chat waits for it)
                                 "image_text_gpu": {"mode": images_api.text_gpu_mode(
                                     svc.images.default.cfg.get("use_text_gpu")), "lent": svc.images.lending()}
                                 if svc.images is not None and svc.images.lend_cfgs is not None else None,
                                 # the cards a request may choose for its image and video jobs (gpu): the image GPU
                                 # and the text model's; none where the images have one
                                 "image_gpus": images_api.image_cards(svc) if svc.images is not None else [],
                                 "video": videos_api.status(svc.images.default.cfg,
                                                            Path(svc.images.default.dir) / "video-jobs")
                                 if svc.images is not None else None,
                                 "thinking": getattr(svc.template, "thinking", None),
                                 # a streamed chat reply can be kept past its connection (xestrata_reply)
                                 "kept_replies": True,
                                 # the page shows this before its first /metrics poll; no volume path is exposed
                                 "disk_warning": disk_watch.warning_line(),
                                 "debug_chat_log": svc.debug_log is not None,
                                 "translation": tr_status,
                                 "loaded": svc.loaded(), "service": "strata"})
            elif path.startswith("/v1/images/licenses/"):   # a tool's weights' license to agree to (SAM 3's)
                if not self._authorized():
                    return
                self._image_license(path[len("/v1/images/licenses/"):], None)
            elif path in ("/v1/licenses/models", "/v1/licenses/software"):   # About > Model terms, Licenses
                if self._authorized():
                    self._json(200, self._model_terms() if path.endswith("/models") else
                               notices.software(svc.engine_exe, release_check.current_version()))
            elif path == "/update":                         # whether a newer release is out (About > Updates)
                if not self._authorized():
                    return
                self._json(200, svc.updates.check() if release_check.enabled() else svc.updates.info())
            elif path == "/v1/lora/models" or path.startswith("/v1/lora/jobs"):
                self._lora_get(path)
            elif path.startswith("/v1/videos/files/"):   # a chat's video: its name (32 random hex digits) is the access
                f = videos_api.file_path(self._video_jobs(), path[len("/v1/videos/files/"):]) \
                    if svc.images is not None else None
                if f is None:
                    self._json(404, {"error": {"message": "not found (the server keeps a chat's videos a week)"}})
                else:
                    self._send_video(f, videos_api.file_mime(f))
            elif path.startswith("/v1/videos/") and path.endswith("/content"):
                self._videos_get(path)    # as an image file's link: the job's id (32 random hex digits) is the access
            elif path == "/v1/videos" or path.startswith("/v1/videos/"):   # the video jobs (serve/videos.py)
                if self._authorized():
                    self._videos_get(path)
            elif path.startswith("/v1/images/files/"):
                # response_format url: the name (32 random hex digits) is the access, as an OpenAI image URL is
                f = svc.images.file(path[len("/v1/images/files/"):]) if svc.images is not None else None
                if f is None:
                    self._json(404, {"error": {"message": "not found (the server keeps the newest images only)"}})
                    return
                body = f.read_bytes()
                self.send_response(200)
                ext = f.suffix[1:]
                if ext == "svg":
                    self.send_header("Content-Type", "image/svg+xml; charset=utf-8")
                    self.send_header("Content-Security-Policy", "sandbox")
                    self.send_header("X-Content-Type-Options", "nosniff")
                else:
                    self.send_header("Content-Type", images_api.FORMATS[ext])
                self.send_header("Cache-Control", "private, max-age=86400")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/status":
                if not self._authorized():                  # #212: it shows the end of the last answer
                    return
                with svc.status_lock:
                    s = dict(svc.status)
                now = time.time()
                if s.get("busy"):
                    s["elapsed_s"] = round(now - s["started"], 1)
                    if s.get("first_token"):
                        s["tokens_per_s"] = round(svc._tok_s(), 1)
                        s["tokens_per_s_mean"] = round(svc._tok_s_mean(), 1)
                for k in ("started", "first_token"):
                    s.pop(k, None)
                training = lora_train_api.status_row(svc)
                if training is not None:
                    s["training"] = training
                if svc.key_limits is not None:      # #5004: per-key inflight counts and limits (names, never keys)
                    s["api_keys"] = svc.key_limits.snapshot()
                self._json(200, s)
            elif path in self.TRANSLATE_GET:
                self._translate_get(path, parse_qs(urlsplit(self.path).query))
            elif path in ("/v1/models", "/models"):
                if self._authorized():
                    self._json(200, {"object": "list", "data": self._models()})
            elif path.startswith("/v1/models/"):         # OpenAI's retrieve: one model by its id
                if self._authorized():
                    want = unquote(path[len("/v1/models/"):])
                    found = next((m for m in self._models() if m["id"] == want), None)
                    if found is None:
                        self._json(404, {"error": {"message": f"The model '{want}' does not exist",
                                                   "type": "invalid_request_error", "param": "model",
                                                   "code": "model_not_found"}})
                    else:
                        self._json(200, found)
            elif path == "/v1/skills" or path.startswith("/v1/skills/"):
                if self._authorized():
                    self._v1_skills_get(path)
            elif path == "/props":
                if self._authorized():
                    self._props()
            elif path == "/slots":
                if self._authorized():
                    loaded = not hasattr(svc.engine, "alive") or svc.engine.alive()
                    with svc.status_lock:
                        busy = bool(svc.status.get("busy"))
                        # llama.cpp's name for what the slot's context holds: the running request's prompt size,
                        # kept after it ends (the conversation cache carries it on).  A front-end's context meter
                        # divides it by n_ctx; without the key it reads 0 % against Strata forever (#562).
                        in_use = int(svc.status.get("prompt_tokens") or 0)
                    if getattr(svc.engine, "batch", 0) and hasattr(svc.engine, "slots_view"):
                        # --batch: one entry per slot (the same view /metrics has), not one for the whole engine
                        n_ctx = svc.reported_ctx()
                        slots = [{"id": s["slot"], "n_ctx": n_ctx, "is_processing": s["state"] != "idle",
                                  "n_prompt_tokens": int(s.get("prompt_tokens") or s.get("held_tokens") or 0)}
                                 for s in svc.engine.slots_view()]
                    else:
                        slots = [{"id": 0, "n_ctx": svc.reported_ctx(), "is_processing": busy,
                                  "n_prompt_tokens": in_use}]
                    self._json(200, slots if loaded else [])
            elif path == "/v1/status":
                if self._authorized():
                    self._json(200, svc.v1_status())
            else:
                self._json(404, {"error": {"message": f"Invalid URL (GET {path})", "type": "invalid_request_error"}})

        def _models(self) -> list[dict]:
            """GET /v1/models' list: the text model (its status: loaded, loading, or unloaded and loaded on use, as
            llama-server's router lists them), each alias under its own id (#297), and the image models.  OpenAI's
            created and owned_by: the server's start and "xestrata"."""
            status = "loaded" if svc.loaded() else "unloaded" \
                if svc.idle_unload_s or getattr(svc.engine, "unloaded", False) else "loading"
            common = {"object": "model", "created": int(svc.started_at), "owned_by": "xestrata"}
            ctx = svc.reported_ctx()
            out_cap = svc.output_cap()
            meta: dict[str, Any] = {"n_ctx": ctx}
            if out_cap:
                meta["llamaswap"] = {"max_output_tokens": out_cap}
            model: dict[str, Any] = {
                "id": svc.model, **common, "status": {"value": status},
                "meta": meta,
                "architecture": {"input_modalities": (["text", "image"] if svc.has_vision() else ["text"]),
                                 "output_modalities": ["text"]},
            }
            if ctx or out_cap:
                model["limit"] = {**({"context": ctx} if ctx else {}), **({"output": out_cap} if out_cap else {})}
            if svc.aliases:
                model["aliases"] = list(svc.aliases)
            data = [model, *({**model, "id": x, "alias_of": svc.model} for x in svc.aliases)]
            if svc.images is not None:                    # the image models: POST /v1/images/generations
                data += [{"id": m["id"], **common, "status": {"value": "loaded"},
                          "defaults": m["defaults"],
                          "architecture": {"input_modalities": ["text"], "output_modalities": ["image"]}}
                         for m in svc.images.models()]
                # the upscalers: POST /v1/images/upscale
                data += [{"id": name, **common, "status": {"value": "loaded"},
                          "architecture": {"input_modalities": ["image"], "output_modalities": ["image"]},
                          "upscale": {"method": method, **({"variant": variant} if variant else {}),
                                      "scale": 4 if method == "realesrgan" else None}}
                         for name, (method, variant) in images_api.UPSCALE_MODELS.items()]
                # the segmenters and BiRefNet: POST /v1/images/segmentations, /v1/images/remove-background
                data += [{**m, **common, "status": {"value": "loaded"}} for m in regions_api.models()]
                # Unlimited-SVG: POST /v1/images/vectorize
                data += [{**m, **common, "status": {"value": "loaded"}} for m in vectorize_api.models()]
            if svc.translation is not None:              # the translation model: chat, completions, DeepL, Libre
                tm = svc.translation.model
                data.append({"id": tm.id, **common,
                             "status": {"value": "loaded" if svc.translation.status()["loaded"] else "unloaded"},
                             "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
                             "translation": {"languages": list(tm.codes())}})
            return data

        # ------------------------------------------------------------------------------------------- translation
        # DeepL's (/v2/translate, /v2/languages) and LibreTranslate's (/translate, /languages, /detect,
        # /frontend/settings) APIs on the translation model, and OpenAI's chat and completions when a request names
        # it: serve/translate_api.py reads the requests and builds the answers, Translation translates.  The server's
        # one API key is taken in each API's own way as well (DeepL-Auth-Key, LibreTranslate's api_key); without a key
        # set, all pass.
        TRANSLATE_POST = ("/v2/translate", "/translate", "/detect")
        TRANSLATE_GET = ("/v2/languages", "/languages", "/frontend/settings")

        def _translate_error(self, path: str, status: int, message: str) -> None:
            if path.startswith("/v2/"):
                self._json(status, {"message": message})
            elif path.startswith("/v1/"):
                self._json(status, {"error": {"message": message, "type": "invalid_request_error"
                                              if status < 500 else "server_error"}})
            else:
                self._json(status, {"error": message})

        def _translate_key(self, params: dict | None) -> str | None:
            """The key a translation request gives: DeepL's header, a Bearer or x-api-key header, or (LibreTranslate)
            the body's api_key."""
            auth = self.headers.get("Authorization", "")
            for prefix in ("deepl-auth-key ", "bearer "):
                if auth.lower().startswith(prefix):
                    return auth[len(prefix):].strip()
            if self.headers.get("x-api-key"):
                return self.headers.get("x-api-key")
            if params is not None:
                k = translate_api.one(params, "api_key")
                return k if isinstance(k, str) else None
            return None

        def _translate_allowed(self, path: str, params: dict | None) -> bool:
            if not svc.api_key:
                return True
            given = self._translate_key(params)
            if given and key_matches(given, svc.api_key):
                return True
            if path.startswith("/v2/"):
                self._translate_error(path, 403, "Authorization failed. Please supply a valid DeepL-Auth-Key via the "
                                                 "Authorization header.")
            elif not given:
                self._translate_error(path, 400, "Please contact the server operator to get an API key")
            else:
                self._translate_error(path, 403, "Invalid API key")
            return False

        def _translate_run(self, path: str, req) -> list | None:
            """`req`'s translations (translate_api.translate_all), or None with the error answered."""
            tr = svc.translation
            try:
                return translate_api.translate_all(
                    req, lambda jobs: tr.complete([j.prompt(tr.model) for j in jobs]))
            except translate_api.ApiError as e:
                self._translate_error(path, e.status, str(e))
            except ValueError as e:                      # a text past the model's context
                self._translate_error(path, 413 if path.startswith("/v2/") else 400, str(e))
            except (RuntimeError, EngineDied) as e:
                self._translate_error(path, 503, str(e))
            return None

        def _translate_post(self, path: str) -> None:
            if svc.translation is None:
                self._translate_error(path, 404, "no translation model is set up (xestrata --setup --translate)")
                return
            # _foreign_page's check, the refusal in the API's own error shape
            origin = self.headers.get("Origin")
            if not svc.api_key and origin:
                if not origin_allowed(origin, self.headers.get("Host"), svc.host_names,
                                      [*svc.trusted_origins, *svc.cors_origins]):
                    print(f"[xestrata] refused a translation request from the web page {origin!r} (no API key)",
                          flush=True)
                    self._translate_error(path, 403, f"web pages of {origin} may not use this server without an "
                                                     "API key; set \"api_key\", or add the page's host to "
                                                     "\"allowed_hosts\"")
                    return
                if not self.headers.get("Content-Type", "").startswith("application/json"):
                    self._translate_error(path, 415, "send application/json")
                    return
            if path == "/v2/translate":
                # DeepL's key is in a header and its limit is smaller than the general body limit: check both before
                # reading a body that will be refused anyway
                if not self._translate_allowed(path, None):
                    return
                try:
                    declared = int(self.headers.get("Content-Length") or 0)
                except ValueError:
                    declared = 0
                if declared > translate_api.DEEPL_MAX_BODY:
                    self.close_connection = True
                    self._translate_error(path, 413, "Request Entity Too Large")
                    return
            model = svc.translation.model
            body = self._body()
            if path == "/v2/translate" and len(body or b"") > translate_api.DEEPL_MAX_BODY:
                self.close_connection = True
                self._translate_error(path, 413, "Request Entity Too Large")
                return
            try:
                params = translate_api.form_or_json(body, self.headers.get("Content-Type", ""))
            except translate_api.ApiError as e:
                self._translate_error(path, e.status, str(e))
                return
            if not self._translate_allowed(path, params):
                return
            try:
                if path == "/detect":
                    self._json(200, translate_api.libre_detect(params, model))
                    return
                if path == "/v2/translate":
                    req = translate_api.deepl_request(params, model)
                    got = self._translate_run(path, req)
                    if got is not None:
                        self._json(200, translate_api.deepl_answer(req, got))
                    return
                req, batch, detected = translate_api.libre_request(params, model)
            except translate_api.ApiError as e:
                self._translate_error(path, e.status, str(e))
                return
            got = self._translate_run(path, req)
            if got is not None:
                self._json(200, translate_api.libre_answer(req, got, batch, detected))

        def _translate_get(self, path: str, query: dict) -> None:
            if svc.translation is None:
                self._translate_error(path, 404, "no translation model is set up (xestrata --setup --translate)")
                return
            model = svc.translation.model
            if path == "/v2/languages":
                if self._translate_allowed(path, None):
                    kind = (query.get("type") or ["source"])[0]
                    self._json(200, translate_api.deepl_languages(model, "target" if kind == "target" else "source"))
            elif path == "/languages":
                self._json(200, translate_api.libre_languages(model))
            else:
                self._json(200, translate_api.libre_settings(model, bool(svc.api_key)))

        def _translate_openai(self, path: str, req: dict) -> None:
            """OpenAI's chat (/v1/chat/completions) and completions (/v1/completions) for the translation model: the
            chat rendered as the model's chat template renders it (chat_template_kwargs, the [plamo-translate] system
            block), the completions' prompt as written (PFML3); streamed or not."""
            tr = svc.translation
            chat = path == "/v1/chat/completions"
            try:
                if chat:
                    kwargs = req.get("chat_template_kwargs") or {}
                    if not isinstance(kwargs, dict):
                        raise translate_api.ApiError(400, "chat_template_kwargs must be an object")
                    known = {k: kwargs[k] for k in ("target_lang", "source_lang", "form", "context", "glossary")
                             if k in kwargs}
                    try:
                        prompt = translate_mod.pfml3(req.get("messages") or [], **known)
                    except translate_mod.PfmlError as e:
                        raise translate_api.ApiError(400, str(e)) from None
                else:
                    prompt = translate_api.completion_prompt(req)
            except translate_api.ApiError as e:
                self._translate_error(path, e.status, str(e))
                return
            sampling = {k: req[k] for k in ("temperature", "top_p", "top_k", "min_p", "seed") if k in req}
            limit = req.get("max_completion_tokens") or req.get("max_tokens")
            if isinstance(limit, (int, float)) and limit < 0:
                limit = None                             # llama.cpp's -1 means "the rest"; the engine takes a count
            stops = stop_strings(req)
            rid = ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex
            created = int(time.time())
            model_id = str(req.get("model") or tr.model.id)
            cancel = threading.Event()

            def cut(text: str) -> tuple:
                hits = [text.find(x) for x in stops if x and x in text]
                return (text[:min(hits)], True) if hits else (text, False)

            if not req.get("stream"):
                try:
                    r = tr.translate([prompt], sampling, limit, cancel)[0]
                except ValueError as e:
                    self._translate_error(path, 400, str(e))
                    return
                except (RuntimeError, EngineDied) as e:
                    self._translate_error(path, 503, str(e))
                    return
                text, stopped = cut(r["text"])
                finish = "stop" if stopped else r["finish_reason"]
                usage = {"prompt_tokens": r["prompt_tokens"], "completion_tokens": r["completion_tokens"],
                         "total_tokens": r["prompt_tokens"] + r["completion_tokens"]}
                if chat:
                    choice = {"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": finish}
                else:
                    choice = {"index": 0, "text": text, "finish_reason": finish, "logprobs": None}
                self._json(200, {"id": rid, "object": "chat.completion" if chat else "text_completion",
                                 "created": created, "model": model_id, "choices": [choice], "usage": usage})
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self._cors()
            self.end_headers()
            if STREAM_WRITE_TIMEOUT_S > 0:
                try:
                    self.connection.settimeout(STREAM_WRITE_TIMEOUT_S)     # (#4271) a stuck write: see _sse
                except OSError:
                    pass
            obj = "chat.completion.chunk" if chat else "text_completion"
            sent = {"text": ""}

            def send(choice: dict) -> None:
                try:
                    self.wfile.write(("data: " + json.dumps({"id": rid, "object": obj, "created": created,
                                                             "model": model_id, "choices": [choice]},
                                                            ensure_ascii=False) + "\n\n").encode())
                    self.wfile.flush()
                except OSError:
                    cancel.set()

            def delta(_i: int, d: str) -> None:
                whole, stopped = cut(sent["text"] + d)
                new = whole[len(sent["text"]):]
                sent["text"] = whole
                if new:
                    send({"index": 0, "delta": {"content": new}, "finish_reason": None} if chat else
                         {"index": 0, "text": new, "finish_reason": None})
                if stopped:
                    cancel.set()

            if chat:
                send({"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None})
            try:
                r = tr.translate([prompt], sampling, limit, cancel, on_text=delta)[0]
                finish = "stop" if cut(r["text"])[1] else r["finish_reason"]
            except (ValueError, RuntimeError, EngineDied) as e:
                send({"index": 0, "delta": {}, "finish_reason": "error"} if chat else
                     {"index": 0, "text": "", "finish_reason": "error"})
                print(f"[xestrata] translation: {e}", flush=True)
                finish = None
            if finish is not None:
                send({"index": 0, "delta": {}, "finish_reason": finish} if chat else
                     {"index": 0, "text": "", "finish_reason": finish})
            with contextlib.suppress(OSError):
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        def do_POST(self):
            # the page's mark of its own job (images.CLIENT_JOB), a short token or none: per request, since a
            # connection's requests share its thread
            mark = self.headers.get("X-XeStrata-Job") or ""
            images_api.CLIENT_JOB.set(mark if re.fullmatch(r"[A-Za-z0-9_-]{1,64}", mark) else None)
            try:
                self._post()
            except BadBody as e:                              # #893: a malformed or oversized chunked body
                self._json(e.status, {"error": {"type": "invalid_request_error", "message": str(e)}})

        def _post(self):
            path = own_path(self.path.split("?")[0].rstrip("/"))   # issue #55: Claude Code posts /v1/messages?beta=true
            if path in self.TRANSLATE_POST:                # their own keys (DeepL's header, LibreTranslate's body)
                self._translate_post(path)
                return
            if not self._authorized():
                return
            if path == "/v1/images/loras" or path.startswith("/v1/images/loras/"):   # the Images view's adapters:
                self._loras_post(path)                   # its own page checks (an upload is not JSON)
                return
            if (path.startswith("/v1/") or path in ("/tokenize", "/detokenize")) and self._foreign_page():
                return
            if path == "/metrics/reset":
                if self._control_body() and self._own_page("the metrics totals can be reset"):
                    prev = svc.reset_totals()
                    self._json(200, {"status": "reset", "previous": prev})
                return
            if path == "/settings":
                self._settings()
                return
            if path == "/switcher":                     # the web app's model menu: ask the host to swap models
                if not self._own_page("the model can be switched"):   # as /settings: a page elsewhere must not
                    return
                body = self._body()                     # #26: after the page check, and within body_limit()
                try:
                    req = json.loads(body or b"{}")
                except ValueError:
                    self._json(400, {"error": {"type": "invalid_request_error", "message": "send a JSON object"}})
                    return
                self._json(200, model_switcher(svc, str(req.get("mode") or "") if isinstance(req, dict) else ""))
                return
            if path == "/config":
                self._config_post()
                return
            if path == "/v1/xestrata/translate":
                self._translate_settings_post()
                return
            if path == "/skills":
                self._skills_post()
                return
            if path in ("/unload", "/load", "/wake") and not self._control_body():
                return
            # JSON from Strata's own page only, as /settings: else a plain form POST from any site unloads the model
            if path in ("/unload", "/load", "/sleep", "/wake") and not self._own_page(
                    "the model can be loaded, unloaded, put to sleep or woken"):
                return
            # the same for the slot files: else any site could overwrite a saved conversation or replace the live one
            if (path.startswith("/slots/") or path == "/v1/xestrata/conversation-cache/exchange") \
                    and not self._own_page("conversations can be saved or restored"):
                return
            if path == "/v1/xestrata/debug/chat":              # the web page's chat, for the debug chat log
                if svc.debug_log is None:
                    self._json(404, {"error": {"message": "the debug chat log is off"}})
                    return
                try:
                    chat = json.loads(self._body() or b"{}")
                except ValueError:
                    chat = None
                if not isinstance(chat, dict) or not svc.debug_log.chat(str(chat.get("id") or ""), chat):
                    self._json(400, {"error": {"type": "invalid_request_error", "message": "send a chat with its id"}})
                    return
                self._json(200, {"saved": True})
                return
            if path.startswith("/v1/xestrata/replies/") and path.endswith("/cancel"):   # the web app's Stop
                if not self._control_body():
                    return
                reply = REPLIES.get(path[len("/v1/xestrata/replies/"):-len("/cancel")])
                if reply is None:
                    self._json(404, {"error": {"message": "no such reply"}})
                    return
                reply.cancel.set()
                self._json(200, {"cancelled": not reply.done})
                return
            if path.startswith("/v1/xestrata/replies/") and path.endswith("/ack"):      # the web app has read it
                if not self._control_body():
                    return
                if not REPLIES.ack(path[len("/v1/xestrata/replies/"):-len("/ack")]):
                    self._json(404, {"error": {"message": "no such reply"}})
                    return
                self._json(200, {"released": True})
                return
            if path == "/update":                            # About's "Check now": ask GitHub again
                if self._control_body() and self._own_page("a check for a new release can be asked"):
                    self._json(200, svc.updates.check(force=True))
                return
            if path == "/unload":                            # give the GPU back now (between requests)
                try:
                    wait_s = unload_wait(parse_qs(urlsplit(self.path).query).get("wait", [None])[0],
                                         svc.UNLOAD_WAIT_S)
                    r = svc.unload_waiting(wait_s) if wait_s else svc.unload()
                except EngineStuck as e:
                    self._json(503, {"error": {"type": "server_error", "message": str(e)}})
                    return
                self._json(409 if r == "busy" else 200, {"status": r})
                return
            if path == "/load":                              # load now, e.g. ahead of a request
                try:
                    svc.load()
                    self._json(200, {"status": "loaded"})
                except GpuBusy as e:
                    ra = getattr(e, "retry_after", None)
                    self._json(503, {"error": {"type": "server_error", "message": str(e)}},
                               headers={"Retry-After": int(ra)} if ra else None)
                except (EngineStarting, EngineDied, EngineStuck) as e:
                    # 台帳 0793（upstream 085860e4f4）: 起動できない engine の /load も理由付きの 503
                    self._json(503, {"error": {"type": "server_error", "message": str(e)}})
                return
            if path == "/sleep":                             # #9: Native Deep Sleep (VRAM handoff without reload)
                try:
                    body = self._body()
                    req_s = json.loads(body or b"{}")
                    if not isinstance(req_s, dict):
                        raise ValueError("send a JSON object")
                    qs = parse_qs(urlsplit(self.path).query)
                    wait_s = unload_wait(qs.get("wait", [None])[0], svc.UNLOAD_WAIT_S)
                    lvl = req_s.get("level", qs.get("level", [None])[0])
                    r_sleep = svc.deep_sleep.sleep(
                        lvl,
                        wait_s=wait_s,
                        reserve_mib=req_s.get("reserve_mib"),
                        allow_unload=req_s.get("allow_unload", True),
                        auto_wake=req_s.get("auto_wake"),
                    )
                except ValueError as e:
                    self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                    return
                except (EngineDied, EngineStuck) as e:
                    self._json(503, {"error": {"type": "server_error", "message": str(e)}})
                    return
                self._json(409 if r_sleep.get("status") == "busy" else 200, r_sleep)
                return
            if path == "/wake":                              # #9: Wake from Native Deep Sleep
                try:
                    r_wake = svc.deep_sleep.wake(reason="api")
                except GpuBusy as e:
                    ra = getattr(e, "retry_after", None)
                    self._json(503, {"error": {"type": "server_error", "message": str(e)}},
                               headers={"Retry-After": int(ra)} if ra else None)
                    return
                except (EngineStarting, EngineDied, EngineStuck) as e:
                    self._json(503, {"error": {"type": "server_error", "message": str(e)}})
                    return
                self._json(409 if r_wake.get("status") == "busy" else 200, r_wake)
                return
            with image_source.sources_context(self._image_access()):
                self._post_dispatch(path)

        def _post_dispatch(self, path: str):
            try:
                if path == "/v1/images/edits":                # a form (OpenAI's multipart) or JSON: read there
                    self._images_edit()
                    return
                if path == "/v1/images/upscale":              # a form (LocalAI's multipart) or JSON: read there
                    self._images_upscale()
                    return
                if path == "/v1/lora/jobs" or path.startswith("/v1/lora/jobs/"):
                    self._lora_post(path)   # the browser's LoRA training (serve/lora_train.py)
                    return
                if path in ("/v1/videos", "/v1/videos/sync", "/v1/videos/segmentations"):
                    self._videos_post(path)   # a video's upscale or segmentation (vLLM-Omni's): its upload streamed
                    return
                if path == "/v1/videos/files":                # a video the chat's page attaches (upscale_video's)
                    self._videos_file()
                    return
                if path in ("/v1/images/segmentations", "/v1/images/remove-background",
                            "/v2beta/stable-image/edit/remove-background"):   # forms or JSON (image_regions)
                    self._images_regions(path)
                    return
                if path == "/v1/images/vectorize":   # raster image to SVG (image_vectorize)
                    self._images_vectorize()
                    return
                if path == "/v1/images/controls":   # a control image alone, to look at before sending (image_controls)
                    self._images_controls()
                    return
                if path.startswith("/v1/images/licenses/"):   # agreeing to a tool's weights' license (SAM 3's)
                    if self._own_page("a license can be agreed to"):
                        self._image_license(path[len("/v1/images/licenses/"):], json.loads(self._body() or b"{}"))
                    return
                req = json.loads(self._body() or b"{}")
                if not isinstance(req, dict):
                    raise ValueError("send a JSON object")
                if path in ("/v1/chat/completions", "/v1/completions") and svc.translation is not None \
                        and translate_mod.model_for(req.get("model")) is svc.translation.model:
                    self._translate_openai(path, req)      # the translation model's
                    return
                if path.startswith("/v1/responses/"):        # retrieve/delete/cancel/compact: nothing is stored
                    self._json(404, responses_error_body("this server keeps no responses (stateless); send the "
                                                         "whole conversation to POST /v1/responses", code="not_found"))
                    return
                if path == "/v1/vram":                       # #533: give VRAM back to other programs, or take it
                    if not self._own_page("the VRAM reserve can be changed"):
                        return
                    r = req.get("reserve_mib")
                    if r is not None and (isinstance(r, bool) or not isinstance(r, int) or r < 0):
                        raise ValueError("reserve_mib: a whole number of MiB (0 or more), or null for the start's")
                    try:
                        self._json(200, svc.vram(r))
                    except EngineDied as e:
                        self._json(503, {"error": {"type": "server_error", "message": str(e)}})
                    return
                if path in ("/v1/sleep", "/v1/wake"):
                    if not self._own_page("the model can be put to sleep or woken"):
                        return
                    if req.get("model") not in (None, svc.model):
                        self._json(404, {"error": {"message": "model not found"}})
                        return
                    if path == "/v1/sleep":
                        qs = parse_qs(urlsplit(self.path).query)
                        wait_s = unload_wait(qs.get("wait", [None])[0], svc.UNLOAD_WAIT_S)
                        lvl = req.get("level", qs.get("level", [None])[0])
                        r_sleep = svc.deep_sleep.sleep(
                            lvl,
                            wait_s=wait_s,
                            reserve_mib=req.get("reserve_mib"),
                            allow_unload=req.get("allow_unload", True),
                            auto_wake=req.get("auto_wake"),
                        )
                        if r_sleep.get("status") == "busy":
                            raise ModelBusy("a request is running or queued")
                        self._json(200, {**r_sleep, **svc.v1_status()})
                    else:
                        r_wake = svc.deep_sleep.wake(reason="api")
                        if r_wake.get("status") == "busy":
                            raise ModelBusy("the model is transitioning sleep state")
                        self._json(200, {**r_wake, **svc.v1_status()})
                    return
                if path == "/v1/xestrata/conversation-cache/exchange":
                    ex = getattr(svc, "conversation_cache_exchange", None)
                    if ex is None:
                        self._json(501, {"error": {
                            "code": 501, "type": "server_error",
                            "message": "conversation cache exchange is disabled "
                                       "(start with --conversation-cache-exchange DIR)",
                        }})
                        return
                    qs = parse_qs(urlsplit(self.path).query)
                    action = req.get("action") or (qs.get("action") or [""])[0]
                    try:
                        code, body = ex.action(
                            svc,
                            action,
                            req.get("filename"),
                            validate_filename=slot_filename_problem,
                            session_refused_type=SessionRefused,
                        )
                    except EngineDied as e:
                        code, body = 500, {"error": {"code": 500, "message": str(e) + "; the next request starts "
                                                     "the engine again", "type": "server_error"}}
                    self._json(code, body)
                    return
                if path in ("/v1/load", "/v1/unload"):
                    if not self._own_page("the model can be loaded or unloaded"):
                        return
                    if req.get("model") not in (None, svc.model):
                        self._json(404, {"error": {"message": "model not found"}})
                        return
                    if path == "/v1/unload":
                        wait_s = unload_wait(parse_qs(urlsplit(self.path).query).get("wait", [None])[0],
                                             svc.UNLOAD_WAIT_S)
                        result = svc.unload_waiting(wait_s) if wait_s else svc.unload()
                        if result == "busy":
                            raise ModelBusy("a request is running or queued")
                    else:
                        if not svc.fifo.acquire(blocking=False):
                            raise ModelBusy("a request is running or queued")
                        try:
                            with svc.status_lock:
                                if svc.status.get("busy") or svc.status.get("queued"):
                                    raise ModelBusy("a request is running or queued")
                            svc.ensure_loaded()
                            svc.last_request_at = time.time()
                        finally:
                            svc.fifo.release()
                        result = "loaded"
                    self._json(200, {"status": result, **svc.v1_status()})
                    return
                if path == "/v1/answer_now":
                    rid = req.get("request_id")
                    if rid is not None and not isinstance(rid, str):
                        raise ValueError("request_id: a string")
                    try:
                        self._json(200, svc.live_requests.answer_now(rid, None if rid else self._session_id(req)))
                    except live_mod.AnswerNowRefused as e:
                        self._json(e.status, e.body())
                    return
                if path in ("/tokenize", "/detokenize"):
                    if svc.image_only:
                        msg = "This XeStrata server is running in image-generation-only mode (no LLM loaded)."
                        self._json(503, {"error": {"message": msg, "type": "server_error", "code": "image_only_mode"}})
                        return
                    if path == "/tokenize":
                        self._tokenize(req)
                    else:
                        self._detokenize(req)
                    return
                if path in ("/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/responses",
                            "/v1/messages/count_tokens"):
                    if svc.image_only:
                        msg = "This XeStrata server is running in image-generation-only mode (no LLM loaded)."
                        self._json(503, responses_error_body(msg, "server_error") if path == "/v1/responses" else
                                   {"error": {"message": msg, "type": "server_error", "code": "image_only_mode"}})
                        return
                    if path != "/v1/completions":
                        # context compression (BETA) for clients that cannot add a body field; body wins
                        cc_header = self.headers.get("X-XeStrata-Context-Compress")
                        if cc_header and isinstance(req, dict) and req.get("context_compress") is None:
                            req["context_compress"] = context_compress.parse(cc_header, "X-XeStrata-Context-Compress")
                if path in ("/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/responses"):
                    if path != "/v1/completions":
                        # the script guard for a client that cannot add a field to the body; the body's own field wins
                        sg_header = self.headers.get("X-XeStrata-Script-Guard")
                        if sg_header and isinstance(req, dict) and req.get("script_guard") is None:
                            req["script_guard"] = script_guard.parse(sg_header, "X-XeStrata-Script-Guard")
                        if not (isinstance(req.get("prompt_cache_key"), str) and req["prompt_cache_key"]):
                            sid = self._session_id(req)
                            if sid:
                                req["prompt_cache_key"] = sid
                    self.record = svc.begin_request(path, req)
                    self.debug = svc.debug_begin(path, req)
                if path == "/v1/responses":
                    self._responses(req)
                elif path.startswith("/slots/"):
                    query = parse_qs(self.path.partition("?")[2])
                    try:
                        code, body = svc.slot_action(path[len("/slots/"):], (query.get("action") or [""])[0],
                                                     req.get("filename"))
                    except EngineDied as e:                  # EngineSilent included: the engine was ended
                        code, body = 500, {"error": {"code": 500, "message": str(e) + "; the next request starts "
                                                     "the engine again", "type": "server_error"}}
                    self._json(code, body)
                elif path == "/v1/chat/completions":
                    self._openai(req)
                elif path == "/v1/completions":
                    self._openai_completions(req)
                elif path == "/v1/messages":
                    self._anthropic(req)
                elif path == "/v1/messages/count_tokens":
                    self._count_tokens(req)
                elif path == "/v1/images/generations":
                    self._images(req)
                else:
                    self._json(404, {"error": {"message": f"Invalid URL (POST {path})",
                                               "type": "invalid_request_error"}})
            except EngineClosing as e:                      # 台帳 0589: a request that arrived during the stop
                self._json(503, {"error": {"type": "server_error", "code": "server_draining", "message": str(e)}},
                           headers={"Retry-After": 1})
            except EngineNonFinite as e:                    # #879, twice: not the request's fault
                print(f"[xestrata] 503: {e}", flush=True)
                self._json(503, responses_error_body(str(e), "server_error") if path == "/v1/responses"
                           else {"error": {"type": "server_error", "message": str(e)}})
            except image_source.ImageRefused as e:
                print(f"[xestrata] error: {e.log_line}", flush=True)
                if path == "/v1/responses":
                    self._json(400, responses_error_body(str(e)))
                else:
                    self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
            except ValueError as e:
                print(f"[xestrata] 400 invalid request: {e}", flush=True)
                if path == "/v1/responses":
                    self._json(400, responses_error_body(str(e)))
                elif path in ("/v1/chat/completions", "/v1/completions") and isinstance(e, ContextOverflow):
                    # OpenAI's own overflow error: clients that go by the code, not the words, see it as one
                    self._json(400, {"error": {"type": "invalid_request_error", "message": str(e),
                                               "param": "prompt" if path == "/v1/completions" else "messages",
                                               "code": "context_length_exceeded"}})
                else:
                    self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
            except ModelBusy as e:                           # the control routes (/v1/load, /v1/vram, ...): 409
                generation = path in ("/v1/chat/completions", "/v1/completions", "/v1/messages",
                                      "/v1/images/generations")
                self._json(529 if path == "/v1/messages" else 429 if generation else 409,
                           {"error": {"type": "rate_limit_exceeded" if generation else "model_busy",
                                      "code": "rate_limit_exceeded" if generation else "model_busy",
                                      "message": str(e)}}, headers={"Retry-After": 1} if generation else None)
            except StructuredOutputError as e:
                self._json(502, {"error": {"type": "structured_output_failed", "code": "structured_output_failed",
                                           "message": str(e)}})
            except (GpuBusy, EngineStarting) as e:
                ra = getattr(e, "retry_after", None)       # #1997 / #1994: a refusal that is worth retrying
                # Anthropic's clients (Claude Code) retry its 529 overloaded_error
                self._json(529 if path.startswith("/v1/messages") else 503,
                           {"error": {"type": "server_error", "message": str(e)}},
                           headers={"Retry-After": int(ra)} if ra else None)
            except (TypeError, KeyError, AttributeError, IndexError, UnicodeError) as e:
                # a body that is JSON but the wrong shape ("messages": 5, a content part that is a number): a 400 that
                # says so, with the traceback in the log, instead of a dropped connection - unless the answer began
                if getattr(self, "answer_started", False):
                    raise
                import traceback
                print(f"[xestrata] 400 malformed request ({type(e).__name__}: {e}):\n" + traceback.format_exc(),
                      flush=True)
                body = {"error": {"type": "invalid_request_error",
                                  "message": f"the request is malformed ({type(e).__name__}: {e})"}}
                self._json(400, responses_error_body(body["error"]["message"]) if path == "/v1/responses" else body)
            except EngineDied as e:                          # before the answer started (not streamed)
                self._json(503, {"error": {"type": "server_error", "message": f"{e}; the next request restarts it"}})
            except EngineStuck as e:                         # an unload or restart that could not end the engine
                self._json(503, {"error": {"type": "server_error", "message": str(e)}})

            except ClientGone:                               # #1999: the client left while the request was prepared
                self._note(outcome="disconnected")
            except OSError as e:
                # the client's socket gone (or anything once the answer began): a disconnect, as before #332.  Before
                # it began, another one is a file of the server's own (a picture's work file, a full disk): a 500 that
                # says so, with the traceback in the log - not a dropped connection, and without the file's path
                if isinstance(e, (ConnectionError, TimeoutError)) or getattr(self, "answer_started", False):
                    self._note(outcome="disconnected")
                    raise                                    # the server's own handling
                import traceback
                print(f"[xestrata] 500: a file error ({type(e).__name__}: {e}):\n" + traceback.format_exc(), flush=True)
                self._json(500, {"error": {"type": "server_error", "message": "the server could not read or write a "
                                           f"file of its own: {e.strerror or type(e).__name__}"}})
            finally:
                if self.live is not None:
                    svc.live_requests.close(self.live)
                    self.live = None
                svc.drop_embeddings()                        # the images' file of a request that never got to run()
                if self.watch_done is not None:
                    self.watch_done.set()
                record = self.record
                if record is not None:
                    with svc.status_lock:
                        record["wallclock_s"] = round(time.perf_counter() - record["_clock"], 3)
                        record["finished_at"] = time.time()
                        record["state"] = "error" if record.get("error") else record.get("outcome", "completed")
                    svc.request_trace.record = None
                if self.debug is not None and not self.debug.get("_streaming"):
                    svc.debug_end(self.debug)            # no answer started: what there was
                svc.request_trace.debug = None

        def _images_available(self) -> bool:
            if svc.images is not None:
                return True
            self._json(404, {"error": {"type": "invalid_request_error", "code": "images_not_set_up",
                                       "message": images_api.not_set_up_message()}})
            return False

        def _tokenize(self, req: dict) -> None:
            """POST /tokenize (llama.cpp compatible): encode `content` into model token IDs."""
            content = req.get("content")
            parse_special = req.get("parse_special", True)
            if not isinstance(content, str):
                raise ValueError("content: a string")
            if not isinstance(parse_special, bool):
                raise ValueError("parse_special: true or false")
            self._json(200, {"tokens": svc.tok.encode(content, parse_special=parse_special)})

        def _detokenize(self, req: dict) -> None:
            """POST /detokenize (llama.cpp compatible): decode a list of model token IDs to text."""
            ids = req.get("tokens")
            if not isinstance(ids, list) or not all(
                isinstance(t, int) and not isinstance(t, bool) and t >= 0 for t in ids
            ):
                raise ValueError("tokens: a list of token ids")
            try:
                text = svc.tok.decode(ids)
            except (IndexError, KeyError, ValueError):
                raise ValueError("tokens: an id outside the model's vocabulary") from None
            self._json(200, {"content": text})

        def _load_image_source(self, source: str) -> bytes:
            """A picture a request names: one this server kept, asked for by its own link, is read from the store that
            kept it (images_api.kept_link) - a chain hands the link a previous result gave straight back as the next
            input, and fetching one's own address is what the #28 guard refuses.  Any other source follows the active
            image_source policy when set, else svc.download / Vision.load."""
            name = images_api.kept_link(source, self.headers.get("Host") or "") if svc.images is not None else None
            if name is not None:
                kept = svc.images.file(name)
                if kept is None:
                    raise ValueError("the image link names no picture kept here (the server keeps the newest "
                                     f"images only): {source}")
                return kept.read_bytes()
            allowed = image_source.current_sources()
            if allowed is not None:
                return image_source.load_image(source, allowed, kind=image_source.IMAGE)
            return svc.download(source) if source.startswith(("http://", "https://")) else Vision.load(source)

        def _images(self, req):
            """POST /v1/images/generations (serve/images.py): one image job in the GPU's turn."""
            if not self._images_available():
                return
            gen = svc.images.pick(req.get("model"))             # the image model it names, else the default
            images_api.check_tool(gen.cfg, "generate_image")    # the config's image_tools, at every entry
            gen, moved = images_api.place(svc, gen, images_api.gpu_field(req))   # the GPU it chose (gpu)
            req = controls_api.gather(req)
            if req.get("control") is not None:                  # the composition from a picture (image_controls)
                images_api.check_tool(gen.cfg, "control")
                job = controls_api.parse_job(req, gen.cfg, picture=self._control_picture(req))
                self._image_job(gen, job, req.get("stream") is True, edit=job.get("refs") is not None, moved=moved)
                return
            job = images_api.parse_request(req, gen.cfg)        # ImageRequestError (a ValueError): 400
            self._image_job(gen, job, req.get("stream") is True, moved=moved)

        def _control_picture(self, req: dict) -> bytes | None:
            """The control's picture: the multipart control_image, else control.image given as an http(s) URL or a
            path (as an edit's images are read; a data: URL or base64 parse_control reads itself)."""
            picture = req.pop("control_image", None)
            c = req.get("control")
            src = c.get("image") if isinstance(c, dict) else None
            if isinstance(src, dict):
                src = src.get("image_url") or src.get("url")
            if isinstance(src, dict):
                src = src.get("url")
            if picture is None and isinstance(src, str) and not src.startswith("data:"):
                # bare base64 is an inline picture (JPEG's always starts with /9j/), not the path it resembles
                inline = src.startswith("/9j/") or not src.startswith("/") and \
                    re.fullmatch(r"[A-Za-z0-9+/]+={0,2}", src) is not None
                if not inline and (src.startswith(("http://", "https://", "/", "file:")) or "." in src[-6:]):
                    self._no_local_sources([src])
                    picture = self._load_image_source(src)
                    if isinstance(c, dict):
                        c.pop("image", None)
            return Vision.normalize(picture) if picture else None

        def _images_edit(self):
            """POST /v1/images/edits (serve/images.py): reference images and a prompt in OpenAI's multipart form (image
            or image[]), or JSON (images: [{"image_url": ...}], or image: a URL or a list), one image job in the GPU's
            turn.  The images are read as a chat's are (data: URLs, http(s) URLs, local paths; formats stb_image does
            not read converted to PNG)."""
            if not self._images_available():
                return
            body = self._body()
            ctype = self.headers.get("Content-Type", "") or ""
            if ctype.lower().startswith("multipart/form-data"):
                req, files = parse_multipart(ctype, body)
                mask = req.pop("mask", None) or None
            else:
                req = json.loads(body or b"{}")
                if not isinstance(req, dict):
                    raise ValueError("send a JSON object or a multipart form")
                srcs = req.pop("images", None) or req.pop("image", None) or []
                if isinstance(srcs, (str, dict)):
                    srcs = [srcs]
                files = []
                for src in srcs:
                    url = src.get("image_url") if isinstance(src, dict) else src
                    if isinstance(url, dict):
                        url = url.get("url")
                    if not isinstance(url, str) or not url:
                        raise ValueError("images: [{\"image_url\": a data: URL, an http(s) URL or a path}]")
                    self._no_local_sources([url])     # #27: as the chat routes, before anything is read
                    files.append(self._load_image_source(url))
                # the mask as an image is given ({"image_url": ...} or the URL), its alpha kept (not normalized)
                mask = req.pop("mask", None)
                if isinstance(mask, dict):
                    mask = mask.get("image_url") or mask.get("url")
                if isinstance(mask, dict):
                    mask = mask.get("url")
                if mask is not None:
                    if not isinstance(mask, str) or not mask:
                        raise ValueError("mask: {\"image_url\": a data: URL, an http(s) URL or a path}")
                    self._no_local_sources([mask])
                    mask = self._load_image_source(mask)
            # the image model it names; else the default, or where that one has no edits (MageTrail), the first that
            # edits - unless the request is img2img's (a strength or a mask), which the default takes
            region = req.pop("region", None)
            region_model = req.pop("region_model", None)
            gen = svc.images.pick_edit(req.get("model"), req.get("strength") is not None or mask is not None
                                       or region not in (None, ""))
            images_api.check_tool(gen.cfg, "edit_image")
            gen, moved = images_api.place(svc, gen, images_api.gpu_field(req))   # the GPU it chose (gpu)
            if region not in (None, ""):   # the words' mask (image_regions: SAM 3 or Florence-2) in the GPU's turn
                images_api.check_tool(gen.cfg, "edit_region")
                if mask is not None:
                    raise ValueError("region: a mask or a region, not both")
                if not files:
                    raise ValueError("region: an image to find it in")
                cancel = threading.Event()
                self._watch_client(cancel)
                try:
                    mask, found = regions_api.region_mask(svc, gen, Vision.normalize(files[0]), str(region),
                                                          region_model, cancel)
                except (images_api.AuxPending, images_api.ImageJobFailed) as e:
                    self._aux_failed(e)
                    return
                print(f"[xestrata] image: region {str(region)[:40]!r}: {len(found['instances'])} instance(s) by "
                      f"{found['model']}", flush=True)
            for key, tool in (("fix", "fix_image"), ("upscale", "upscale_image"), ("extend", "extend_image")):
                if req.get(key) is not None:
                    images_api.check_tool(gen.cfg, tool)
            req = controls_api.gather(req)
            if req.get("control") is not None:   # the composition from a picture (image_controls)
                images_api.check_tool(gen.cfg, "control")
                job = controls_api.parse_job(req, gen.cfg, [Vision.normalize(d, keep_alpha=True) for d in files],
                                             mask, self._control_picture(req), edit=True)
            else:
                job = images_api.parse_edit_request(req, [Vision.normalize(d, keep_alpha=True) for d in files],
                                                    gen.cfg, mask)
            self._image_job(gen, job, req.get("stream") is True, edit=True, moved=moved)

        def _images_upscale(self):
            """POST /v1/images/upscale (LocalAI's upscale; images_api.upscale_request): one image in a multipart form
            (image), or JSON (image: a data: URL, an http(s) URL or a path, or {"image_url": ...}), made larger by an
            upscaler and with extra_params' redraw drawn again by the image model, in the GPU's turn; the answer as
            OpenAI's images API gives one (created, data[].b64_json or url)."""
            if not self._images_available():
                return
            fields, picture = self._one_image()
            req, model = images_api.upscale_request(fields)
            gen = svc.images.pick_edit(model, True)
            images_api.check_tool(gen.cfg, "upscale_image")
            gen, moved = images_api.place(svc, gen, images_api.gpu_field(fields))   # the GPU it chose (gpu)
            job = images_api.parse_edit_request(req, [Vision.normalize(picture, keep_alpha=True)], gen.cfg)
            self._image_job(gen, job, edit=True, moved=moved)

        def _lora_jobs(self) -> lora_train_api.TrainJobs:
            return lora_train_api.jobs_of(svc)

        def _lora_get(self, path: str) -> None:
            """GET /v1/lora/models (the trainable models), /v1/lora/jobs (the jobs), /v1/lora/jobs/{id} (its record),
            /v1/lora/jobs/{id}/images|samples/{file} (a picture: the job's id, 32 random hex digits, is the access,
            as an image file's link)."""
            if path == "/v1/lora/models":
                if self._authorized():
                    self._json(200, {"models": lora_train_api.model_rows(svc)})
                return
            jobs = self._lora_jobs()
            if path == "/v1/lora/jobs":
                if self._authorized():
                    self._json(200, {"jobs": jobs.list_jobs()})
                return
            rest = path[len("/v1/lora/jobs/"):]
            jid, _, tail = rest.partition("/")
            rec = jobs.get(jid)
            if rec is None:
                self._json(404, {"error": {"type": "invalid_request_error", "code": "not_found",
                                           "message": "no such training job"}})
                return
            if tail == "":
                if self._authorized():
                    self._json(200, rec)
                return
            kind, _, name = tail.partition("/")
            if kind in ("images", "samples") and re.fullmatch(r"[0-9A-Za-z._-]+", name or ""):
                f = jobs.dir_of(jid) / kind / name
                if f.is_file():
                    body = f.read_bytes()
                    mimes = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                             ".webp": "image/webp", ".bmp": "image/bmp"}
                    mime = mimes.get(f.suffix.lower(), "application/octet-stream")
                    self.send_response(200)
                    self.send_header("Content-Type", mime)
                    self.send_header("Cache-Control", "private, max-age=86400")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
            self._json(404, {"error": {"type": "invalid_request_error", "code": "not_found", "message": "not found"}})

        def _lora_post(self, path: str) -> None:
            """POST /v1/lora/jobs (a draft: the images a multipart form, the fields name/kind/trigger/model),
            /v1/lora/jobs/{id}/images (more images), and the JSON actions caption / start / cancel / resume /
            register (serve/lora_train.py)."""
            if not self._authorized():
                return
            jobs = self._lora_jobs()
            folder = jobs.root / f"upload-{uuid.uuid4().hex}"
            try:
                parts = path.strip("/").split("/")
                if path == "/v1/lora/jobs" or (len(parts) == 5 and parts[4] == "images"):
                    ctype = self.headers.get("Content-Type", "") or ""
                    length = int(self.headers.get("Content-Length") or -1)
                    if not ctype.lower().startswith("multipart/form-data") or length < 0:
                        raise lora_train_api.TrainError("send the images in a multipart/form-data form (images)")
                    if length > lora_train_api.MAX_DATASET_BYTES + (1 << 20):
                        raise lora_train_api.TrainError(
                            f"the upload is past the limit of {lora_train_api.MAX_DATASET_BYTES >> 20} MiB", 413)
                    folder.mkdir()
                    fields, files = videos_api.stream_multipart(self.rfile, ctype, length, folder,
                                                                lora_train_api.MAX_IMAGE_BYTES)
                    pics = [(f.get("filename") or "image.png", Path(f["path"]).read_bytes())
                            for f in files if f["field"] in ("images", "images[]", "file")]
                    if path == "/v1/lora/jobs":
                        self._json(200, jobs.create(fields, pics))
                    else:
                        rec = jobs.get(parts[3])
                        if rec is None:
                            raise lora_train_api.TrainError(f"{parts[3]}: no such job", 404)
                        for fname, data in pics:
                            jobs.add_image(parts[3], fname, data)
                        self._json(200, jobs.get(parts[3]))
                    return
                req = json.loads(self._body() or b"{}")
                if not isinstance(req, dict):
                    raise ValueError("send a JSON object")
                if len(parts) != 5:
                    raise lora_train_api.TrainError(f"Invalid URL (POST {path})", 404)
                jid, action = parts[3], parts[4]
                if action == "caption":
                    self._json(200, jobs.caption(jid, req.get("style_words", "")))
                elif action == "start":
                    self._json(200, jobs.start(jid, req))
                elif action == "cancel":
                    self._json(200, jobs.cancel(jid))
                elif action == "resume":
                    self._json(200, jobs.resume(jid, req.get("steps")))
                elif action == "register":
                    step = req.get("step")
                    if step is not None:
                        step = int(step)
                    self._json(200, jobs.register(jid, step, req.get("name")))
                else:
                    raise lora_train_api.TrainError(f"Invalid URL (POST {path})", 404)
            except videos_api.VideoRequestError as e:
                self._json(e.status, {"error": {"type": "invalid_request_error", "code": "invalid_training",
                                                "message": str(e)}})
            except (lora_train_api.TrainError, ValueError) as e:
                self._json(*lora_train_api.explain(e))
            finally:
                shutil.rmtree(folder, ignore_errors=True)

        def _video_jobs(self) -> videos_api.VideoJobs:
            return videos_api.jobs_of(svc)

        def _videos_post(self, path: str) -> None:
            """POST /v1/videos (a job: its record answered at once, queued) and /v1/videos/sync (the file in the
            answer): a video upscaled (serve/videos.py), its source a multipart form's file (input_references or
            video), written to the job's folder as it arrives.  POST /v1/videos/segmentations: its objects found
            (vLLM-Omni's answer, or a job with job true); its source the form's file, or video_url, a chat's kept
            video (/v1/videos/files/...)."""
            if not self._images_available():
                return
            seg = path.endswith("/segmentations")
            sync = path.endswith("/sync")
            jobs = self._video_jobs()
            vid, folder = jobs.new_dir()
            keep = False
            try:
                ctype = self.headers.get("Content-Type", "") or ""
                if not ctype.lower().startswith("multipart/form-data"):
                    raise videos_api.VideoRequestError("send the video in a multipart/form-data form "
                                                       "(input_references)")
                length = int(self.headers.get("Content-Length") or -1)
                if length < 0:
                    raise videos_api.VideoRequestError("the form needs its Content-Length")
                limit = (videos_api.SYNC_MAX_BYTES if sync
                         else videos_api.upload_limit(svc.images.default.cfg, jobs.root))
                if length > limit + (1 << 20):
                    raise videos_api.VideoRequestError(f"the upload is past the limit of {limit >> 20} MiB"
                                                       + ("" if sync else " (video.max_upload_mib)"), 413)
                fields, files = videos_api.stream_multipart(self.rfile, ctype, length, folder, limit)
                src = next((f for f in files if f["field"] in videos_api.FILE_FIELDS), files[0] if files else None)
                if seg:
                    sync = not videos_api.flag_field(fields, "job")
                    if sync and length > videos_api.SYNC_MAX_BYTES + (1 << 20):
                        raise videos_api.VideoRequestError(
                            f"the upload is past the limit of {videos_api.SYNC_MAX_BYTES >> 20} MiB", 413)
                    m = videos_api.FILE_REF.search(str(fields.get("video_url") or ""))
                    if src is None and m and (kept := videos_api.file_path(jobs, m.group(1))) is not None:
                        if not sync:
                            rec = videos_api.start_from_file(svc, jobs, kept, fields, svc.images.default.cfg,
                                                             "segment")
                            self._json(200, rec)
                            return
                        src = {"path": kept}
                if src is None:
                    raise videos_api.VideoRequestError("video: the video to find the objects of" if seg
                                                       else "input_references: the video to upscale")
                info = videos_api.probe(src["path"])
                gen = svc.images.pick_edit(None, True)
                if seg:
                    images_api.check_tool(gen.cfg, "segment_video")
                    job = videos_api.segment_request(fields, info, sync)
                    images_api.card_of(svc, job["gpu"])   # a card that takes no image job: 400 before the job
                    model = str(fields.get("model") or "sam3.1")
                    if model not in ("auto", *regions_api.SEG_ALIASES) or \
                            regions_api.SEG_ALIASES.get(model, regions_api.SAM3) != regions_api.SAM3:
                        raise videos_api.VideoRequestError(f"model: sam3.1, not {model!r}")
                    svc.last_request_at = time.time()
                    print(f"[xestrata] video segmentation: {[w['prompt'] for w in job['segment']['words']]!r} "
                          f"{len(job['segment']['clicks'])} clicks, {info['frames']} frames", flush=True)
                    if not sync:
                        rec = jobs.create(vid, model, job, src["path"])
                        keep = True
                        self._json(200, rec)
                        return
                    cancel = threading.Event()
                    self._watch_client(cancel)
                    gen, _ = images_api.place(svc, gen, job["gpu"])
                    out = videos_api.segment(svc, gen, job, src["path"], folder / "out", model, None, cancel)
                    f = Path(out["path"])
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(f.stat().st_size))
                    self.send_header("X-Request-Id", vid)
                    self._cors()
                    self.end_headers()
                    with open(f, "rb") as fh:
                        while chunk := fh.read(1 << 20):
                            self.wfile.write(chunk)
                    return
                images_api.check_tool(gen.cfg, "upscale_image")
                job = videos_api.upscale_request(fields, info, gen.cfg, sync)
                images_api.card_of(svc, job["gpu"])   # a card that takes no image job: 400 before the job
                model = str(fields.get("model") or "auto")
                svc.last_request_at = time.time()
                if not sync:
                    rec = jobs.create(vid, model, job, src["path"])
                    keep = True
                    self._json(200, rec)
                    return
                cancel = threading.Event()
                self._watch_client(cancel)
                t0 = time.monotonic()
                gen, _ = images_api.place(svc, gen, job["gpu"])
                out = videos_api.upscale(svc, gen, job, src["path"], folder / "out", None, cancel)
                f = Path(out["path"])
                self.send_response(200)
                self.send_header("Content-Type", out["mime"])
                self.send_header("Content-Length", str(f.stat().st_size))
                self.send_header("X-Request-Id", vid)
                self.send_header("X-Model", model)
                self.send_header("X-Inference-Time-S", f"{time.monotonic() - t0:.3f}")
                self.send_header("X-Video-Frames", str(out["figures"]["frames"]))
                self.send_header("X-Video-Fps", f"{out['figures']['fps']:.6f}")
                if out["figures"]["vfr"]:   # read at its average rate: the frames dropped or repeated to it
                    self.send_header("X-Video-Vfr", "read at its average frame rate")
                self._cors()
                self.end_headers()
                with open(f, "rb") as fh:
                    while chunk := fh.read(1 << 20):
                        self.wfile.write(chunk)
            except images_api.AuxPending as e:
                self._aux_failed(e)
            except (videos_api.VideoRequestError, images_api.ImageRequestError) as e:
                status, body = videos_api.explain(e) if isinstance(e, videos_api.VideoRequestError) else \
                    (400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                self._json(status, body)
            except images_api.LongJobBusy as e:
                self._json(503, {"error": {"type": "server_error", "code": "busy", "message": str(e)}},
                           headers={"Retry-After": e.retry_after})
            except images_api.ImageJobFailed as e:
                self._json(500, {"error": {"type": "server_error", "code": "video_failed", "message": str(e)}})
            finally:
                if not keep:
                    shutil.rmtree(folder, ignore_errors=True)

        def _videos_file(self) -> None:
            """POST /v1/videos/files: a video the chat's page attaches, a multipart form's file, kept a week
            (videos.store_file) -> its link and what ffprobe says of it."""
            if not self._images_available():
                return
            jobs = self._video_jobs()
            folder = videos_api.files_dir(jobs) / f"upload-{uuid.uuid4().hex}"
            folder.mkdir()
            try:
                ctype = self.headers.get("Content-Type", "") or ""
                length = int(self.headers.get("Content-Length") or -1)
                if not ctype.lower().startswith("multipart/form-data") or length < 0:
                    raise videos_api.VideoRequestError("send the video in a multipart/form-data form (file)")
                limit = videos_api.upload_limit(svc.images.default.cfg, jobs.root)
                if length > limit + (1 << 20):
                    raise videos_api.VideoRequestError(f"the upload is past the limit of {limit >> 20} MiB "
                                                       "(video.max_upload_mib)", 413)
                _, files = videos_api.stream_multipart(self.rfile, ctype, length, folder, limit)
                if not files:
                    raise videos_api.VideoRequestError("file: the video")
                self._json(200, videos_api.store_file(jobs, Path(files[0]["path"]), files[0].get("filename") or ""))
            except videos_api.VideoRequestError as e:
                self._json(*videos_api.explain(e))
            finally:
                shutil.rmtree(folder, ignore_errors=True)

        def _videos_get(self, path: str) -> None:
            """GET /v1/videos (the jobs, newest first: limit, after, order), /v1/videos/{id} (its record) and
            /v1/videos/{id}/content (its file once completed)."""
            if not self._images_available():
                return
            jobs = self._video_jobs()
            if path == "/v1/videos":
                q = {k: v[-1] for k, v in parse_qs(urlsplit(self.path).query).items()}
                try:
                    limit = int(q.get("limit") or 20)
                except ValueError:
                    limit = 20
                self._json(200, jobs.list(limit, q.get("after"), q.get("order") or "desc"))
                return
            rest = path[len("/v1/videos/"):]
            vid, _, tail = rest.partition("/")
            rec = jobs.get(vid)
            if rec is None or tail not in ("", "content"):
                self._json(404, {"error": {"type": "invalid_request_error", "code": "not_found",
                                           "message": "no such video"}})
                return
            if tail == "":
                self._json(200, jobs.public(rec))
                return
            q = {k: v[-1] for k, v in parse_qs(urlsplit(self.path).query).items()}
            got = jobs.content(vid, q.get("variant") or "")
            if got is None and q.get("variant") and rec.get("status") == "completed":
                self._json(404, {"error": {"type": "invalid_request_error", "code": "not_found",
                                           "message": f"the job has no {q['variant']} (its files: "
                                                      f"{', '.join(rec.get('files') or {}) or 'none'})"}})
                return
            if got is None:
                still = rec.get("status") in ("queued", "in_progress")
                self._json(404 if still else 422, {"error": {
                    "type": "invalid_request_error", "code": "not_ready" if still else "video_failed",
                    "message": "the video is still being made" if still else "the job failed: see its record"}})
                return
            if got[1] == "application/json":
                body = got[0].read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self._cors()
                self.end_headers()
                self.wfile.write(body)
                return
            self._send_video(*got)

        def _send_video(self, f: Path, mime: str) -> None:
            """A video file, or the part a Range asks for (a player's seek: 206)."""
            size = f.stat().st_size
            first, last = 0, size - 1
            m = re.fullmatch(r"bytes=(\d*)-(\d*)", (self.headers.get("Range") or "").strip())
            if m and (m.group(1) or m.group(2)):   # a player's seek: the part asked for (one range)
                if m.group(1):
                    first, last = int(m.group(1)), min(int(m.group(2) or last), last)
                else:
                    first = max(0, size - int(m.group(2)))
                if first > last:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self._cors()
                    self.end_headers()
                    return
            self.send_response(206 if m and (m.group(1) or m.group(2)) else 200)
            self.send_header("Content-Type", mime)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(last - first + 1))
            if m and (m.group(1) or m.group(2)):
                self.send_header("Content-Range", f"bytes {first}-{last}/{size}")
            self.send_header("Content-Disposition", f'inline; filename="{f.name}"')
            self.send_header("Cache-Control", "private, max-age=86400")
            self._cors()
            self.end_headers()
            with open(f, "rb") as fh:
                fh.seek(first)
                left = last - first + 1
                while left > 0 and (chunk := fh.read(min(1 << 20, left))):
                    self.wfile.write(chunk)
                    left -= len(chunk)

        def _one_image(self) -> tuple[dict, bytes]:
            """A request of one image: a multipart form (its image file and text fields) or JSON (image: a data: URL,
            an http(s) URL or a path, or {"image_url": ...}) -> (the fields, the image's bytes)."""
            body = self._body()
            ctype = self.headers.get("Content-Type", "") or ""
            if ctype.lower().startswith("multipart/form-data"):
                fields, files = parse_multipart(ctype, body)
                fields.pop("mask", None)
            else:
                fields = json.loads(body or b"{}")
                if not isinstance(fields, dict):
                    raise ValueError("send a JSON object or a multipart form")
                src = fields.pop("image", None)
                url = src.get("image_url") if isinstance(src, dict) else src
                if isinstance(url, dict):
                    url = url.get("url")
                if not isinstance(url, str) or not url:
                    raise ValueError("image: a data: URL, an http(s) URL or a path")
                self._no_local_sources([url])
                files = [self._load_image_source(url)]
            if len(files) != 1:
                raise ValueError("image: one image")
            return fields, files[0]

        def _aux_failed(self, e: Exception) -> None:
            """An image tool's request that could not run: its weights downloading or failed (AuxPending: 503, 500),
            or the engine's failure (500)."""
            if isinstance(e, images_api.AuxPending):
                failed = any(d.get("status") == "failed" for d in e.downloads)
                body = {"error": {
                    "type": "server_error", "code": "weights_download_failed" if failed else "weights_downloading",
                    "message": str(e), "downloads": [{k: v for k, v in d.items() if k != "path"}
                                                     for d in e.downloads]}}
                self._json(500 if failed else 503, body, headers=None if failed else {"Retry-After": image_aux.RETRY_S})
                return
            if isinstance(e, images_api.LongJobBusy):
                self._json(503, {"error": {"type": "server_error", "code": "busy", "message": str(e)}},
                           headers={"Retry-After": e.retry_after})
                return
            self._json(500, {"error": {"type": "server_error", "code": "image_tool_failed", "message": str(e)}})

        def _images_regions(self, path: str) -> None:
            """POST /v1/images/segmentations (vLLM-Omni's), /v1/images/remove-background (fal's BiRefNet fields,
            vLLM-Omni's images answer) and Stability's /v2beta/stable-image/edit/remove-background (image_regions),
            synchronous, in the image jobs' GPU turn; on the image model the GPU has now (none: the default)."""
            if not self._images_available():
                return
            fields, picture = self._one_image()
            picture = Vision.normalize(picture)
            gen = next((g for g in svc.images.gens.values() if g.engine.alive()), svc.images.default)
            images_api.check_tool(gen.cfg, "find_region" if path.endswith("segmentations") else "remove_background")
            gen, moved = images_api.place(svc, gen, images_api.gpu_field(fields))   # the GPU it chose (gpu)
            svc.last_request_at = time.time()
            cancel = threading.Event()
            self._watch_client(cancel)
            try:
                if path == "/v1/images/segmentations":
                    print(f"[xestrata] segmentation: {str(fields.get('prompt') or '')[:60]!r}", flush=True)
                    self._json(200, with_gpu(regions_api.segmentation_response(svc, gen, fields, picture, cancel),
                                             moved))
                elif path == "/v1/images/remove-background":
                    req = regions_api.remove_background_request(fields)
                    print(f"[xestrata] remove background: BiRefNet {req['version']}", flush=True)
                    addr = cast(Any, self.server.server_address)
                    host = self.headers.get("Host") or f"{addr[0]}:{addr[1]}"
                    scheme = "https" if (self.headers.get("X-Forwarded-Proto") or "").lower() == "https" else "http"
                    self._json(200, with_gpu(regions_api.remove_background_response(svc, gen, req, picture,
                                                                                    f"{scheme}://{host}", cancel),
                                             moved))
                else:   # Stability's: the image's bytes, or with Accept application/json {"image": base64}
                    data, fmt = regions_api.stability_remove_background(svc, gen, fields, picture, cancel)
                    if "application/json" in (self.headers.get("Accept") or ""):
                        self._json(200, {"image": base64.b64encode(data).decode(), "finish_reason": "SUCCESS",
                                         "seed": 0})
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", images_api.FORMATS[fmt])
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("finish-reason", "SUCCESS")
                    self.send_header("seed", "0")
                    self.end_headers()
                    self.wfile.write(data)
            except (images_api.AuxPending, images_api.ImageJobFailed) as e:
                self._aux_failed(e)

        def _images_vectorize(self) -> None:
            """POST /v1/images/vectorize (image_vectorize): raster image -> validated SVG document (JSON or raw SVG)."""
            if not self._images_available():
                return
            fields, picture = self._one_image()
            picture = Vision.normalize(picture)
            gen = next((g for g in svc.images.gens.values() if g.engine.alive()), svc.images.default)
            images_api.check_tool(gen.cfg, "vectorize_image")
            req = vectorize_api.vectorize_request(fields)
            gen, moved = images_api.place(svc, gen, images_api.gpu_field(fields))
            svc.last_request_at = time.time()
            cancel = threading.Event()
            self._watch_client(cancel)
            addr = cast(Any, self.server.server_address)
            host = self.headers.get("Host") or f"{addr[0]}:{addr[1]}"
            scheme = "https" if (self.headers.get("X-Forwarded-Proto") or "").lower() == "https" else "http"
            try:
                print(f"[xestrata] vectorize: temp={req['temperature']} max_tokens={req['max_tokens']}", flush=True)
                res = with_gpu(vectorize_api.vectorize_response(svc, gen, req, picture, f"{scheme}://{host}", cancel),
                               moved)
                if req["response_format"] == "svg":
                    body = res["svg"].encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "image/svg+xml; charset=utf-8")
                    self.send_header("Content-Security-Policy", "sandbox")
                    self.send_header("X-Content-Type-Options", "nosniff")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self._json(200, res)
            except (images_api.AuxPending, images_api.ImageJobFailed) as e:
                self._aux_failed(e)

        def _images_controls(self) -> None:
            """POST /v1/images/controls (image_controls.preview_*): the control image a request's control would give
            the image model (canny, depth, pose...), synchronous, in the image jobs' GPU turn, on the image model the
            GPU has now (none: the default)."""
            if not self._images_available():
                return
            fields, picture = self._one_image()
            gen = next((g for g in svc.images.gens.values() if g.engine.alive()), svc.images.default)
            images_api.check_tool(gen.cfg, "control")
            gen, _ = images_api.place(svc, gen, images_api.gpu_field(fields))   # the GPU it chose (gpu)
            req = controls_api.preview_request(fields, Vision.normalize(picture))
            svc.last_request_at = time.time()
            cancel = threading.Event()
            self._watch_client(cancel)
            addr = cast(Any, self.server.server_address)
            host = self.headers.get("Host") or f"{addr[0]}:{addr[1]}"
            scheme = "https" if (self.headers.get("X-Forwarded-Proto") or "").lower() == "https" else "http"
            print(f"[xestrata] control image: {str(fields.get('type') or '')[:20]!r}", flush=True)
            try:
                self._json(200, controls_api.preview_response(svc, gen, req, f"{scheme}://{host}", cancel))
            except (images_api.AuxPending, images_api.ImageJobFailed) as e:
                self._aux_failed(e)

        def _model_terms(self) -> dict:
            """GET /v1/licenses/models: the terms of the models this server runs (serve/model_terms.py), each text
            whole; the texts not here yet (a model set up before setup fetched them) are fetched in the background, and
            the page asks again."""
            rows = model_terms.text_model_rows(svc.config_path, svc.vision is not None)
            if svc.images is not None:
                gens = list(svc.images.gens.values())
                rows += model_terms.image_rows([g.cfg for g in gens], image_aux.aux_dir(svc.images.default.cfg),
                                               [(g.model, Path(g.loras.dir) / e["path"]) for g in gens
                                                for e in g.loras.listing()])
            if svc.translation is not None:
                rows += model_terms.translation_rows(svc.translation.model)
            missing = [r["repo"] for r in rows if r.get("repo") and any(t["text"] is None for t in r.get("texts", ()))]
            fetching = bool(missing) and svc.terms_fetch.start(missing)
            return {"models": rows, "fetching": fetching}

        def _image_license(self, name: str, req: dict | None) -> None:
            """GET: a tool's weights' license (image_aux.license_text: SAM 3's, fetched to show) and whether it is
            agreed to; POST {"accept": true} (from the server's own page): agreed (image_aux.accept)."""
            if svc.images is None:
                self._json(404, {"error": {"message": "the image tools are not set up"}})
                return
            q = image_aux._qimage()
            if name not in q.AUX or not q.AUX[name].get("consent"):
                self._json(404, {"error": {"message": f"no license to agree to for {name!r}"}})
                return
            root = image_aux.aux_dir(svc.images.default.cfg)
            if req is not None:
                if req.get("accept") is not True:
                    raise ValueError('send {"accept": true} to agree to the license')
                image_aux.accept(name, root, "the web page")
                print(f"[xestrata] image tools: the {name} license agreed to on the web page", flush=True)
            got = image_aux.license_text(name, root, lambda m: print(f"[xestrata] {m}", flush=True))
            self._json(200, {**{k: v for k, v in got.items() if k != "path"},
                             "accepted": not image_aux.needs_consent(name, root)})

        def _image_job(self, gen, job, stream=False, edit=False, moved=None):
            """One image job (a generation or an edit) in the GPU's turn, answered as OpenAI's images API does: one
            JSON body, or with `stream` its events (_image_stream).  `moved`: images_api.place's word of the card,
            the figures' "gpu"."""
            svc.last_request_at = time.time()
            job["monitor_path"] = urlsplit(self.path).path   # the API monitor's row names the endpoint it came from
            cancel = threading.Event()
            self._watch_client(cancel)
            print(f"[xestrata] image: {job['width']}x{job['height']}, n={job['n']}, {job['steps']} steps, "
                  f"seed {job['seed']}" + (f", {len(job['refs'])} reference image(s)" if job.get("refs") else "")
                  + ("".join(f", adapter {u['name']} at {u['scale']:g}" for u in job.get("loras") or ())),
                  flush=True)
            if job.get("lora_unknown"):
                print(f"[xestrata] image: no such LoRA {', '.join(job['lora_unknown'])} in this model's folder: "
                      "left out of the prompt", flush=True)
            if moved:
                why = {"video": "has a video job",
                       "server": "has another server's image job"}.get(moved.get("busy") or "")
                print(f"[xestrata] image: on {moved['name']}, the text model's GPU"
                      + (f" ({moved['busy_name']} {why})" if why else ""), flush=True)
            if stream:
                return self._image_stream(gen, job, cancel, edit, moved)
            host = self.headers.get("Host") or f"{self.server.server_address[0]}:{self.server.server_address[1]}"
            scheme = "https" if (self.headers.get("X-Forwarded-Proto") or "").lower() == "https" else "http"
            try:
                images, figures, policy = images_api.make_images(svc, gen, job, cancel)
                figures["gpu_policy"] = policy
                if moved:
                    figures["gpu"] = moved
                print(f"[xestrata] image done in {figures['seconds']:.1f} s ({policy})", flush=True)
                auto = figures.get("gpu") or {}
                if auto.get("card") == "auto":
                    print(f"[xestrata] image: auto put it on {auto['name']} ({auto['pci']}), "
                          f"{auto['free_mib']} MiB free for {auto['need_mib']} MiB", flush=True)
                body = gen.response(images, job, figures, f"{scheme}://{host}")   # cjxl may fail (jxl)
            except images_api.LoraRejected as e:   # an adapter the request names, which the engine does not take
                self._json(400, {"error": {"type": "invalid_request_error", "code": "lora_rejected", "param": "lora",
                                           "message": str(e)}})
                return
            except images_api.AuxPending as e:   # a tool's weights downloading (image_aux): ask again later
                failed = any(d.get("status") == "failed" for d in e.downloads)
                self._json(500 if failed else 503, {"error": {
                    "type": "server_error", "code": "weights_download_failed" if failed else "weights_downloading",
                    "message": str(e), "downloads": [{k: v for k, v in d.items() if k != "path"}
                                                     for d in e.downloads]}})
                return
            except images_api.LongJobBusy as e:
                self._json(503, {"error": {"type": "server_error", "code": "busy", "message": str(e)}},
                           headers={"Retry-After": e.retry_after})
                return
            except images_api.ImageJobFailed as e:
                self._json(500, {"error": {"type": "server_error", "code": "image_generation_failed",
                                           "message": str(e)}})
                return
            self._json(200, body)

        def _image_stream(self, gen, job, cancel, edit, moved=None):
            """OpenAI's streamed images: image_generation.partial_image events (image_edit.* for an edit) as the
            engine makes the job's partial_images, then one .completed event an image (b64_json, with the usage on
            each; and as the JSON body has, its seed and the "xestrata" figures), as SSE.  A failure after the stream
            started is an error event."""
            kind = "image_edit" if edit else "image_generation"
            fmt, opaque = job["output_format"], job["background"] == "opaque"

            def common():
                # read at each event: a size "auto" is the model's choice once it has made it (the job's, by then)
                return {"size": f"{job['width']}x{job['height']}", "quality": job["quality"],
                        "background": job["background"], "output_format": fmt}
            events: queue.Queue = queue.Queue()
            result: dict = {}

            def preview(image, index, png):
                events.put((image, index, images_api.encode_image(png, fmt, job["output_compression"], opaque)))

            def work():
                try:
                    images, figures, policy = images_api.make_images(svc, gen, job, cancel,
                                                                     preview if job.get("partial_images") else None)
                    figures["gpu_policy"] = policy
                    if moved:
                        figures["gpu"] = moved
                    print(f"[xestrata] image done in {figures['seconds']:.1f} s ({policy}, stream)", flush=True)
                    result["images"], result["figures"] = images, figures
                except Exception as e:  # noqa: BLE001 - said in the stream: its status is sent already
                    result["error"] = e
                finally:
                    events.put(None)
            worker = threading.Thread(target=contextvars.copy_context().run, args=(work,), daemon=True)   # its mark
            worker.start()
            self._sse()

            def send(name, data):
                self.wfile.write(f"event: {name}\n".encode() + b"data: " +
                                 json.dumps({"type": name, **data}).encode() + b"\n\n")
                self.wfile.flush()
            try:
                while True:
                    try:
                        item = events.get(timeout=15)
                    except queue.Empty:
                        self.wfile.write(b": keep-alive\n\n")
                        self.wfile.flush()
                        continue
                    if item is None:
                        break
                    _, index, data = item
                    send(f"{kind}.partial_image", {"b64_json": base64.b64encode(data).decode("ascii"),
                                                   "created_at": int(time.time()), **common(),
                                                   "partial_image_index": index})
                if "error" in result:
                    if isinstance(result["error"], images_api.LoraRejected):   # the request's adapter: its own fault
                        err = {"type": "invalid_request_error", "code": "lora_rejected", "param": "lora",
                               "message": str(result["error"])}
                    else:
                        err = {"type": "server_error", "code": "image_generation_failed",
                               "message": str(result["error"])}
                    self._note(error=err)
                    send("error", {"error": err})
                    return
                for i, png in enumerate(result["images"]):
                    data = images_api.encode_image(png, fmt, job["output_compression"], opaque)
                    applied = [{"name": u["name"], "scale": u["scale"]} for u in job.get("loras") or ()]
                    send(f"{kind}.completed", {"b64_json": base64.b64encode(data).decode("ascii"),
                                               "created_at": int(time.time()), **common(),
                                               **({"lora": applied} if applied else {}),
                                               "usage": images_api.usage(job), "model": gen.model,
                                               "seed": job["seed"] + i, "xestrata": result["figures"]})
            except OSError:
                self._note(outcome="disconnected")
                cancel.set()

        def _props(self):
            model = parse_qs(urlsplit(self.path).query).get("model", [svc.model])[0]
            if model not in svc.model_names():
                self._json(404, {"error": {"message": "model not found"}})
                return
            if not svc.loaded() and not getattr(svc.engine, "unloaded", False):
                self._json(503, {"error": {"message": "the engine is not running"}})
                return
            tmpl_thinking = getattr(svc.template, "thinking", None)
            has_thinking = not (isinstance(tmpl_thinking, dict) and not tmpl_thinking.get("levels"))
            defaults = svc._default_sampling_for(has_thinking, svc.shared, svc.sampling_defaults)
            names = {"repetition_penalty": "repeat_penalty", "penalty_last_n": "repeat_last_n"}
            params = {names.get(k, k): v for k, v in defaults.items()
                      if k in ("temperature", "top_p", "top_k", "min_p", "seed", "repetition_penalty",
                               "presence_penalty", "frequency_penalty", "penalty_last_n", "no_repeat_ngram_size")}
            params["n_predict"] = svc.shared.get("max_tokens", -1)
            props = {"default_generation_settings": {"n_ctx": svc.reported_ctx(), "params": params},
                     "total_slots": max(1, int(getattr(svc.engine, "batch", 0) or 0)),   # #1004: the batch slots
                     "model_alias": svc.model, "chat_template": svc.template.source,
                     "chat_template_caps": svc.template.caps,
                     "modalities": {"vision": svc.vision is not None},
                     "models_autoload": hasattr(svc.engine, "restart"),
                     "is_sleeping": not svc.loaded(),
                     # XeStrata's: the script guard of a request that names none (serve/script_guard.py)
                     "script_guard": script_guard_name(svc.shared.get("script_guard") or svc.script_guard),
                     "context_compress": context_compress.name(
                         svc.shared.get("context_compress")
                         if svc.shared.get("context_compress") is not None else svc.context_compress)}
            if getattr(svc.engine, "model_path", None):
                props["model_path"] = svc.engine.model_path
            version = getattr(svc.engine, "info", {}).get("version")
            if version:
                props["build_info"] = "XeStrata " + str(version)
            props["xestrata"] = {
                "version": str(version or ""),
                "capabilities": ["answer_now", "documents", "tokenize", "logprobs"],
            }
            self._json(200, props)

        def _control_body(self) -> bool:
            """Consume the unused control body before replying/closing (Windows otherwise sends a TCP reset)."""
            if self._chunked():
                self.body_read = True
                try:
                    self.connection.settimeout(2.0)
                    self._read_chunked(65536, keep=False)
                except BadBody as e:
                    self._json(e.status, {"error": {"message": f"control request: {e}"}})
                    return False
                except OSError:
                    self._json(400, {"error": {"message": "incomplete control request body"}})
                    return False
                return True
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._json(400, {"error": {"message": "invalid Content-Length"}})
                return False
            if not 0 <= length <= 65536:
                self._json(413, {"error": {"message": "control request body is limited to 64 KiB"}})
                return False
            timeout = self.connection.gettimeout()
            try:
                self.connection.settimeout(2.0)
                complete = len(self.rfile.read(length)) == length
            except OSError:
                complete = False
            finally:
                self.connection.settimeout(timeout)
                self.body_read = True                    # nothing left for the drain to wait for (#594)
            if not complete:
                self._json(400, {"error": {"message": "incomplete control request body"}})
            return complete

        def _own_page(self, what) -> bool:
            """Only JSON (a form or a "simple" cross-site request can't send it without a CORS preflight, which this
            server never grants) and no foreign Origin: a web page elsewhere must not change settings or run tools."""
            if not self.headers.get("Content-Type", "").startswith("application/json"):
                self._json(415, {"error": {"message": "send application/json"}})
                return False
            if self._foreign_origin():
                self._json(403, {"error": {"message": f"{what} only from XeStrata's own page (or an origin in the "
                                                      f"config's trusted_origins)"}})
                return False
            return True

        def _v1_skills_get(self, path):
            """GET /v1/skills: the built-in skills' index for an external caller; GET /v1/skills/<name>: one skill's
            SKILL.md converted for outside use (skills_api.externalize), in markdown.  The web page's /skills, which
            serves the raw text and the user's skills, is untouched.  The key and the base URL follow /v1/models."""
            if path == "/v1/skills":
                data = [{"name": s.name, "description": s.description, "kind": s.kind, "chars": len(s.body)}
                        for s in svc.skills.external_all()]
                self._json(200, {"object": "list", "data": data})
                return
            name = unquote(path[len("/v1/skills/"):])
            s = svc.skills.external_get(name)
            if s is None or not s.builtin:
                self._json(404, {"error": {"type": "invalid_request_error", "code": "skill_not_found",
                                           "message": f"no skill named {name!r}"}})
                return
            addr = cast(Any, self.server.server_address)
            host = self.headers.get("Host") or f"{addr[0]}:{addr[1]}"
            scheme = "https" if (self.headers.get("X-Forwarded-Proto") or "").lower() == "https" else "http"
            ctx = skills_api.external_models(svc.images)
            text = skills_api.externalize((svc.skills.builtin_dir / name / "SKILL.md").read_text(encoding="utf-8"),
                                          ctx, f"{scheme}://{host}")
            body = text.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/markdown; charset=utf-8")
            self._cors()
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _skills_get(self, path):
            """GET /skills: every skill (XeStrata's and the user's), whether each is on, and the user's that do not
            read; GET /skills/<name>: a skill's SKILL.md (a built-in one's to read only)."""
            if path == "/skills":
                self._json(200, svc.skills.listing())
                return
            name = path[len("/skills/"):]
            s = svc.skills.get(name)
            if s is None:
                self._json(404, {"error": {"message": f"no skill named {name!r}"}})
                return
            text = (svc.skills.text(name) if not s.builtin else
                    (svc.skills.builtin_dir / name / "SKILL.md").read_text(encoding="utf-8"))
            self._json(200, {"name": s.name, "builtin": s.builtin, "on": svc.skills.on(s.name), "text": text})

        def _skills_post(self):
            """POST /skills {"action": "save", "text": SKILL.md, "old": the name it had} | {"action": "import",
            "filename", "data": base64 of a SKILL.md or a zip} | {"action": "switch", "name", "on"} | {"action":
            "delete", "name"}: the user's skills added, changed, removed, and any switched on or off - from this
            server's own page (or a trusted origin), as /settings."""
            if not self._own_page("skills can be changed"):
                return
            try:
                req = json.loads(self._body() or b"{}")
            except ValueError:
                req = None
            if not isinstance(req, dict):
                self._json(400, {"error": {"type": "invalid_request_error", "message": "send a JSON object"}})
                return
            act = req.get("action")
            try:
                if act == "save":
                    old = req.get("old")
                    got = svc.skills.save(str(req.get("text") or ""), old if isinstance(old, str) and old else None)
                    self._json(200, {"saved": got.name, **svc.skills.listing()})
                elif act == "import":
                    try:
                        data = base64.b64decode(str(req.get("data") or ""), validate=True)
                    except ValueError:
                        raise skills_api.SkillError("data: the file in base64") from None
                    got = svc.skills.import_file(data, str(req.get("filename") or "SKILL.md"))
                    self._json(200, {"saved": got.name, **svc.skills.listing()})
                elif act == "switch":
                    svc.skills.switch(str(req.get("name") or ""), req.get("on") is True)
                    self._json(200, svc.skills.listing())
                elif act == "delete":
                    svc.skills.delete(str(req.get("name") or ""))
                    self._json(200, svc.skills.listing())
                else:
                    raise skills_api.SkillError('action: "save", "import", "switch" or "delete"')
            except skills_api.SkillError as e:
                self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
            except OSError as e:
                self._json(500, {"error": {"message": f"the skills' folder could not be written ({e})"}})

        def _loras_post(self, path):
            """The Images view's adapters (serve/loras.py): an upload (POST /v1/images/loras?name=<file>, the file
            itself the body, application/octet-stream: a page elsewhere cannot send that without a CORS preflight,
            which this server never grants), a remove (/v1/images/loras/remove {"path"}) and a Hugging Face fetch
            (/v1/images/loras/fetch {"url"}, read with GET /v1/images/loras/fetch/<id>).  From this server's own page
            (or a trusted origin), as /settings."""
            folders = svc.images.folders() if svc.images is not None else []
            if path == "/v1/images/loras":
                if not self.headers.get("Content-Type", "").startswith("application/octet-stream"):
                    self._json(415, {"error": {"message": "send the file as application/octet-stream"}})
                    return
                if self._foreign_origin():
                    self._json(403, {"error": {"message": "LoRA files are added only from XeStrata's own page"}})
                    return
                name = parse_qs(urlsplit(self.path).query).get("name", [""])[0]
                try:
                    length = int(self.headers.get("Content-Length", ""))
                except ValueError:
                    self._json(411, {"error": {"message": "the upload needs a Content-Length"}})
                    return
                try:
                    lora_api.file_name(name)
                    tmp = lora_api.staging(folders, length)
                except (lora_api.LoraError, OSError) as e:
                    self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                    return
                left = length
                try:
                    with open(tmp, "wb") as out:
                        while left:
                            chunk = self.rfile.read(min(1 << 20, left))
                            if not chunk:
                                raise OSError("the upload ended before its Content-Length")
                            out.write(chunk)
                            left -= len(chunk)
                except OSError as e:
                    tmp.unlink(missing_ok=True)
                    self.close_connection = True
                    self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                    return
                finally:
                    self.body_read = True
                try:
                    added = lora_api.add(folders, tmp, name)
                except (lora_api.LoraError, OSError) as e:
                    self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                    return
                print(f"[xestrata] LoRA added: {added['path']} ({', '.join(added['models'])})", flush=True)
                self._json(200, {"added": added})
                return
            if not self._own_page("LoRA files can be added or removed"):
                return
            try:
                req = json.loads(self._body() or b"{}")
            except ValueError:
                self._json(400, {"error": {"type": "invalid_request_error", "message": "send a JSON object"}})
                return
            req = req if isinstance(req, dict) else {}
            try:
                if path == "/v1/images/loras/remove":
                    gone = lora_api.remove(folders, req.get("path"))
                    print(f"[xestrata] LoRA removed: {gone['removed']}", flush=True)
                    self._json(200, gone)
                elif path == "/v1/images/loras/fetch":
                    lora_api.staging(folders)                    # a model that takes one, before the download
                    f = lora_api.FETCHES.start(folders, req.get("url"))
                    print(f"[xestrata] LoRA fetch: {f.url}", flush=True)
                    self._json(202, f.view())
                else:
                    self._json(404, {"error": {"message": f"Invalid URL (POST {path})"}})
            except (lora_api.LoraError, OSError) as e:
                self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})

        def _config_get(self):
            if not svc.config_path:
                self._json(404, {"error": {"message": "this server was started without a run config"}})
                return
            try:
                cfg = runconfig.load(svc.config_path)
            except (OSError, ValueError) as e:
                self._json(500, {"error": {"type": "server_error", "message": f"the run config cannot be read: {e}"}})
                return
            try:
                settings = runconfig.load_settings(svc.settings_path)
            except (OSError, ValueError):
                settings = {}                           # shown as unset; a change to it is refused (POST)
            self._json(200, runconfig.view(cfg, svc.config_path, settings, svc.settings_path))

        def _config_post(self):
            """#564: change a few documented keys of the run config - JSON from XeStrata's own page only, as
            /settings (the key is checked before); every other key of the file stays as it is."""
            body = self._body()
            if not self._own_page("the run config can be changed"):
                return
            if not svc.config_path:
                self._json(404, {"error": {"message": "this server was started without a run config"}})
                return
            scope, settings = "model", {}
            try:
                req = json.loads(body or b"{}")
                if isinstance(req, dict) and req.get("scope") is not None:
                    scope = req["scope"]
                with svc.config_lock:
                    cfg = runconfig.load(svc.config_path)
                    try:
                        settings = runconfig.load_settings(svc.settings_path)
                    except (OSError, ValueError) as e:
                        if scope == "global":           # setup's keys are in there: never written over
                            raise ValueError(f"{svc.settings_path} cannot be read ({e}): fix or remove it first")
                    sets = req.get("set") if isinstance(req, dict) else None
                    if scope == "global":
                        settings, changed = runconfig.apply(settings, sets, "global")
                        if changed:
                            runconfig.save_settings(svc.settings_path, settings)
                        new = cfg
                    else:
                        new, changed = runconfig.apply(cfg, sets, scope)
                        if changed:
                            bak = runconfig.save(svc.config_path, new)
            except ValueError as e:
                self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                return
            except OSError as e:
                self._json(500, {"error": {"type": "server_error",
                                           "message": f"the run config cannot be written: {e}"}})
                return
            if changed:
                where = (f"{svc.settings_path} (every model)" if scope == "global" else
                         f"{Path(svc.config_path).name} (the earlier file: {bak.name})")
                print(f"[xestrata] the Settings view changed {', '.join(changed)} in {where}; used from the next start",
                      flush=True)
            self._json(200, {**runconfig.view(new, svc.config_path, settings, svc.settings_path), "changed": changed})

        def _translate_settings_get(self):
            if svc.translation is None:
                self._json(404, {"error": {"message": "no translation model is set up (xestrata --setup --translate)"}})
                return
            self._json(200, svc.translation.choices())

        def _translate_settings_post(self):
            """The Translate panel's model and place: switched between requests (Translation.switch waits for a
            running translation to end) and written back to the run config's "translate" section, as the Settings
            view's keys are (#564).  The model's GGUF must be beside the current one (setup --translate <size>
            downloads it); auto's resolution stays setup's, the panel names a concrete model."""
            body = self._body()
            if not self._own_page("the translation model can be switched"):
                return
            tr = svc.translation
            if tr is None:
                self._json(404, {"error": {"message": "no translation model is set up (xestrata --setup --translate)"}})
                return
            try:
                req = json.loads(body or b"{}")
                if not isinstance(req, dict):
                    raise ValueError("send a JSON object")
                model = tr.model
                if req.get("model") is not None:
                    model = translate_mod.model_for(req["model"])
                    if model is None:
                        raise ValueError(f"model: one of {', '.join(translate_mod.MODELS)}")
                gpu = tr.gpu
                if req.get("gpu") is not None:
                    gpu = str(req["gpu"]).strip().lower()
                    if gpu not in ("auto", "same", "cpu"):
                        gpus = sorted(g["pci"] for g in tr.choices()["gpus"])
                        if gpu not in gpus:
                            raise ValueError("gpu: auto, same, cpu, or a GPU of this machine"
                                             + (f" ({', '.join(gpus)})" if gpus else " (none is listed)"))
                path = str(Path(tr.path).parent / model.file)
                if not os.path.isfile(path):
                    raise ValueError(f"{model.name} is not downloaded ({path}); setup --translate {model.size} "
                                     "fetches it")
                changed = [k for k, a, b in (("model", tr.model.id, model.id), ("gpu", tr.gpu, gpu)) if a != b]
                if not changed:
                    self._json(200, {**tr.choices(), "changed": []})
                    return
                if not svc.config_path:
                    raise ValueError("this server was started without a run config: the switch cannot be saved")
                with svc.config_lock:
                    cfg = runconfig.load(svc.config_path)
                    tcfg = cfg.get("translate")
                    if not isinstance(tcfg, dict):
                        raise ValueError("the run config has no translate section to change")
                    env, helper, said = translation_env(cfg, gpu)
                    tcfg = {**tcfg, "model": model.id, "path": path, "gpu": gpu}
                    if model is not tr.model:
                        tcfg["choice"] = model.size    # setup's carried-over answer follows the panel's choice
                        tcfg.pop("lowered", None)
                    cfg["translate"] = tcfg
                    runconfig.save(svc.config_path, cfg)
                tr.switch(model, path, gpu, env, helper)
            except ValueError as e:
                self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                return
            except OSError as e:
                self._json(500, {"error": {"type": "server_error",
                                           "message": f"the run config cannot be written: {e}"}})
                return
            if said:
                print(f"[xestrata] {said}", flush=True)
            print(f"[xestrata] translation: switched to {model.name} ({gpu}); it starts with the next translation",
                  flush=True)
            self._json(200, {**tr.choices(), "changed": changed})

        def _foreign_origin(self) -> bool:
            """A web page of another origin sent this.  The Origin must be this server's own address (host and port),
            or an origin the config trusts (trusted_origins: the web app behind a reverse proxy or tunnel); no Origin
            is a client that is no browser.  Headers a proxy adds (X-Forwarded-*, CF-Ray, CF-Connecting-IP) prove
            nothing about the page that sent the request, so they open nothing."""
            origin = (self.headers.get("Origin") or "").rstrip("/")
            return bool(origin) and origin.split("://", 1)[-1] != self.headers.get("Host", "") and \
                origin not in svc.trusted_origins

        def _no_local_images(self, messages):
            """A web page of another origin must not have a file on this computer read as an image.  Without an
            api_key, _foreign_page refuses such a page unless cors_origins lets it in - and a page cors_origins lets
            in (["*"]: every page) could name any file and, CORS allowing, read what the model says about it.  data:
            and http(s) images are the page's own to send; files come from Strata's own page, a trusted origin or a
            client that is no browser.  ValueError (a 400)."""
            self._no_local_sources(images_of(messages))

        def _no_local_sources(self, sources):
            """_no_local_images for a list of image sources (the chat routes', and #27 /v1/images/edits')."""
            if self._foreign_origin() and any(not src.startswith(("data:", "http://", "https://")) for src in sources):
                raise ValueError("a web page of another origin cannot have a file on this computer read as an "
                                 "image: send it as a data: URL (or add the page's origin to the config's "
                                 "trusted_origins)")

        def _settings(self):
            # They change what every client gets, so only the app's own page may set them
            body = self._body()
            if not self._own_page("settings can be changed"):
                return
            try:
                req = json.loads(body or b"{}")
                if not isinstance(req, dict) or "defaults" not in req:
                    self._json(400, {"error": {"type": "invalid_request_error",
                                               "message": 'the body must be {"defaults": {...}} to set them, '
                                                          'or {"defaults": null} to clear them'}})
                    return
                shared = svc.set_shared(req["defaults"])
            except ValueError as e:
                self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                return
            print("[xestrata] other apps now use the Chat settings: " + ", ".join(f"{k}={v}" for k, v in shared.items())
                  if shared else "[xestrata] other apps use their own settings again", flush=True)
            self._json(200, {"shared": bool(shared), "defaults": shared})

        def _sse(self):
            self._note(http_status=200)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")   # nginx and similar proxies pass each event at once
            self._cors()
            self.end_headers()
            if STREAM_WRITE_TIMEOUT_S > 0:
                try:
                    # (#4271) a write to a client that stopped reading makes no progress: it ends as OSError, and the
                    # request ends as a disconnect (the engine is stopped, the turn given back)
                    self.connection.settimeout(STREAM_WRITE_TIMEOUT_S)
                except OSError:
                    pass

        def _capture(self, items, api):
            """Retain bounded input/output for the monitor without changing the API response (the items as they
            are when the monitor is off)."""
            if self.record is None and self.debug is None:
                return items
            if self.debug is not None:
                self.debug["_streaming"] = True          # the reply's end writes it (_captured)
            return self._captured(items, api)

        def _captured(self, items, api):
            try:
                for item in items:
                    if item is not None:
                        if api == "openai":
                            delta = item["choices"][0]["delta"]
                            content, reasoning = delta.get("content", ""), delta.get("reasoning_content", "")
                            usage, timings = item.get("usage"), item.get("timings")
                        elif api == "responses":
                            kind = item["type"]
                            content = item["delta"] if kind == "response.output_text.delta" else ""
                            reasoning = item["delta"] if kind == "response.reasoning_text.delta" else ""
                            usage, timings = (item.get("response") or {}).get("usage"), None
                        else:
                            _, event = item
                            delta = event.get("delta", {})
                            content, reasoning = delta.get("text", ""), delta.get("thinking", "")
                            usage, timings = event.get("usage"), None
                        if self.record is not None:
                            with svc.status_lock:
                                for name, value in (("output", content), ("reasoning", reasoning)):
                                    if value:
                                        combined = self.record[name] + value
                                        self.record[name] = combined[:262144]
                                        self.record[name + "_truncated"] |= len(combined) > 262144
                                if usage:
                                    self.record["usage"] = usage
                                if timings:
                                    self.record["timings"] = timings
                        if self.debug is not None:
                            self._debug_item(item, api, content, reasoning, usage, timings)
                    yield item
            except Exception as e:
                if self.debug is not None:
                    self.debug["error"] = f"{type(e).__name__}: {e}"
                raise
            finally:
                items.close()
                svc.debug_end(self.debug)

        def _debug_item(self, item, api, content, reasoning, usage, timings):
            d = self.debug
            d["output"] += content or ""
            d["reasoning"] += reasoning or ""
            if usage:
                d["usage"] = usage
            if timings:
                d["timings"] = timings
            if api == "openai":
                choice = item["choices"][0]
                for tc in choice.get("delta", {}).get("tool_calls") or []:
                    one = d["tool_calls"].setdefault(tc.get("index", 0), {"name": "", "arguments": ""})
                    fn = tc.get("function") or {}
                    one["name"] += fn.get("name") or ""
                    one["arguments"] += fn.get("arguments") or ""
                if choice.get("finish_reason"):
                    d["finish_reason"] = choice["finish_reason"]

        def _openai_completions(self, req):
            cancel = threading.Event()
            self._watch_client(cancel)
            out = run_completion_request(svc, req, cancel)
            if self.record is not None:
                usage = out.get("usage") or {}
                choice = (out.get("choices") or [{}])[0]
                self._note(prompt_tokens=usage.get("prompt_tokens"),
                           completion_tokens=usage.get("completion_tokens"),
                           finish_reason=choice.get("finish_reason"),
                           outcome="completed")
            self._json(200, out)

        def _openai(self, req):
            req = svc.with_shared(req, "openai")
            legacy = legacy_functions(req)                    # the old functions / function_call, as tools
            req = legacy or req
            modalities = req.get("modalities")
            if req.get("audio") is not None or modalities is not None and (
                    not isinstance(modalities, list) or any(m != "text" for m in modalities)):
                raise ValueError("modalities: this server answers in text only (no audio output)")
            for key in ("max_completion_tokens", "max_tokens"):   # OpenAI's integers: 2.9 is a 400, not 2
                v = req.get(key)
                if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float))
                                      or isinstance(v, float) and not v.is_integer()):
                    raise ValueError(f"{key} must be a whole number")
            bias_api.normalize(req.get("logit_bias"), len(getattr(svc.tok, "tokens", ())) or None)
            messages, tools, kw = openai_to_messages(req)
            require_messages(messages)   # an empty conversation is a 400, as OpenAI answers it, not a reply to nothing
            self._no_local_images(messages)
            prompt_tools = tools
            tool_none = tool_choice_of(req.get("tool_choice"))[0] == "none"
            if tool_none:   # keep system-prompt tools for prefix cache when logit_bias can mask tool openers
                tools = None
            tools, choice = allowed_tools(req.get("tool_choice"), tools)   # the tools it lists, and its mode
            force = forced_call(choice, tools,                      # a bad value is a 400 before anything is sent
                                getattr(svc.template, "call_form", "qwen"))
            # #60: with tools the schema is the final answer's, as on /v1/responses and Messages: a turn that calls a
            # tool goes out as it is, and the answer is checked after it is written (no answer grammar below)
            messages, validator = prepare_format(req.get("response_format"), messages,
                                                 with_tools=bool(tools) or req.get("strata_mcp") is True)
            svc.load()
            max_req = max_new = int(req.get("max_completion_tokens") or req.get("max_tokens") or 0)   # 0/-1: the rest
            if top_logprobs(req) is not None and batch_slots_on(svc.engine) and max_req != 1:
                # --parallel: a slot's "BT <slot> <id>" lines carry no LP line; an admission - a max_tokens 1
                # request - does.  Past that token a reply would hold entries for a prefix only, which a client cannot
                # tell from the model's own answer, so the longer one is refused (upstream 9ea044962, #3200)
                raise ValueError('logprobs is available with "parallel" (batch slots) only for max_tokens 1; '
                                 'run the server without "--parallel" for longer replies')
            n_vocab = len(getattr(svc.tok, "tokens", ())) or None
            if top_logprobs(req) is not None and n_vocab:
                # the engine indexes the logits row with each named id: one past the vocabulary is refused here
                bad = [i for i in allowed_ids(req) if i >= n_vocab]
                if bad:
                    raise ValueError(f"allowed_token_ids: {bad[0]} is outside the vocabulary (0..{n_vocab - 1})")
            bias_api.validate_request(req, svc.engine, len(getattr(svc.tok, "tokens", ())) or None)
            use_mcp = req.get("strata_mcp") is True and svc.mcp is not None      # the web app's opt-in (serve/mcp.py)
            own = {t.get("name") for t in tools or [] if isinstance(t, dict)}   # #592: a second line of defence
            extra: list = []
            hubs: list = []
            if use_mcp:
                if not self._own_page("MCP tools can be used"):   # tools run with the user's rights on this PC
                    return
                svc.mcp.wait(10)                                  # servers still starting (only right after start)
                extra = svc.mcp.template_tools(exclude=own)       # the request's own tools win a name clash
                if extra:
                    hubs.append(svc.mcp)
            # opt-in: the image tools (true, or {"model": name}); {"force": true} (the web page's image button): the
            # reply opens a call of one of them, as the Responses route's tool_choice image_generation does, and they
            # are the request's only tools
            want = own_field(req, "images")
            image_force = isinstance(want, dict) and want.get("force") is True
            image_force_names: list = []
            if image_force and (svc.images is None or force or tool_choice_of(req.get("tool_choice"))[0] == "none"):
                raise ValueError("xestrata_images.force: " + ("this server makes no images" if svc.images is None else
                                                              "it is a tool_choice of its own; send none beside it"))
            if (want is True or isinstance(want, dict)) and svc.images is not None:
                # what the user marked in the web page's preview: the mask over an image an edit takes, the boxes of
                # MOSS-Image's layout (images_api.user_marks)
                user = images_api.user_marks(want, Vision.load, lambda n: (
                    (f := svc.images.file(n)) and f.read_bytes())) if isinstance(want, dict) else None
                image_tools = images_api.ImageTools(svc, svc.images, messages, Vision.load,
                                                    lambda d: Vision.normalize(d, keep_alpha=True),
                                                    model=want.get("model") if isinstance(want, dict) else None,
                                                    user=user, skills="inline" if image_force else "index",
                                                    tools=want.get("tools") if isinstance(want, dict) else None,
                                                    text_gpu=want.get("use_text_gpu") if isinstance(want, dict)
                                                    else None,
                                                    all_tools=want.get("all_tools") if isinstance(want, dict)
                                                    else None,
                                                    gpu=want.get("gpu") if isinstance(want, dict) else None)
                if user:
                    images_api.note_marks(messages, user)
                more = image_tools.template_tools(exclude=own | {t["name"] for t in extra})
                if image_force:
                    if not more:
                        raise ValueError("xestrata_images.force: the image tools are not available for this request")
                    # the request's own tools stay declared (the page's memory tools: a call of them after the image
                    # is the page's to run, not text in the answer); the forced call is of an image tool, its name
                    # kept to them by a grammar where the engine takes one (call_names_grammar, the first round)
                    extra, hubs = list(more), []
                    force = forced_call("required", more, getattr(svc.template, "call_form", "qwen"))
                    image_force_names = [t["name"] for t in more]
                if more:
                    extra += [] if image_force else more
                    hubs.append(image_tools)
            # opt-in (xestrata_translate: true, the web page's while a translation model is set up): translate, the
            # translation model's (translate_api.TranslateTools), so that the chat hands translations to it
            other_tools: tuple = ()
            if own_field(req, "translate") is True and svc.translation is not None and not image_force:
                tr = svc.translation

                def run_jobs(jobs, tr=tr):
                    try:
                        return tr.complete([j.prompt(tr.model) for j in jobs])
                    except EngineDied as e:
                        raise RuntimeError(str(e)) from None

                translate_tools = translate_api.TranslateTools(run_jobs, tr.model)
                more = translate_tools.template_tools(exclude=own | {t["name"] for t in extra})
                if more:
                    extra += more
                    hubs.append(translate_tools)
                    other_tools = (translate_api.TOOL,)
            # load_skill (serve/skills.py): the image tools' rules and skills' list with them, the other tools' skills,
            # and the skills the web page's user added (xestrata_skills); one tool reads them all
            image_hub = next((h for h in hubs if isinstance(h, images_api.ImageTools)), None)
            want_skills = own_field(req, "skills") is True
            if (image_hub is not None and not image_force) or want_skills or other_tools:
                skill_tools = skills_api.SkillTools(svc.skills, None if image_force else image_hub, user=want_skills,
                                                    tools=other_tools)
                more = skill_tools.template_tools(exclude=own | {t["name"] for t in extra})
                if more:
                    extra += more
                    hubs.append(skill_tools)
            search_tools = None                               # web_search_options: the search tools (search.py)
            ws = req.get("web_search_options")
            if ws is not None and not isinstance(ws, dict):
                raise ValueError("web_search_options must be an object")
            if ws is not None and svc.search_backend is not None and not image_force:   # without one: unsearched
                size = ws.get("search_context_size")
                if size is not None and size not in search_api.CONTEXT:
                    raise ValueError('web_search_options.search_context_size is "low", "medium" or "high"')
                search_tools = search_api.SearchTools(svc.search_backend, {
                    "context": size,
                    "locale": search_api.locale(ws.get("user_location"), self.headers.get("Accept-Language"))})
                more = search_tools.template_tools(exclude=own | {t["name"] for t in extra})
                if more:
                    extra += more
                    hubs.append(search_tools)
            use_mcp = bool(hubs)
            if use_mcp:
                tools = (tools or []) + extra or None
            if force and use_mcp and not image_force:
                raise ValueError("a forced tool_choice with MCP tools is not supported")
            svc.reasoning_budget(req)                         # a bad value is a 400 before anything is sent
            stop_strings(req)                                 # ... and so is a bad stop / stop_sequences
            check_request_sampling(req)                       # ... and a sampling field of the wrong type
            check_logprobs(req)                               # ... and top_logprobs out of 0..20
            n = 1 if req.get("n") is None else req["n"]
            if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= 128:
                raise ValueError("n must be a whole number from 1 to 128")
            if n > 1 and use_mcp:
                raise ValueError("n above 1 with MCP or image tools is not supported")
            cancel = threading.Event()
            rid = reply_id(req)
            live_req = self._open_live("chatcmpl-" + uuid.uuid4().hex[:24], req)
            if rid is None:                                  # a kept reply is cancelled by its own cancel alone
                self._watch_client(cancel)                   # #430 #431 (#1999: before prepare, which can take long)
            # prepare writes the resolved prefix back into req, or {} when it cannot mark one. Keep the words the
            # request gave: a later choice prepares again and must not read that result as a new request.
            auto_ctx = _build_auto_ctx(
                messages,
                has_tools=bool(req.get("tools")) or bool(tools),
                has_format=validator is not None,
                has_grammar=req.get("strata_grammar") is not None,
                multi_choice=n > 1,
            )
            prefix_spec = req.get("strata_prefix")
            prepare_tools = prompt_tools if (tool_none and prompt_tools and svc._tool_call_opener_ids()) else tools
            ids, thinking, max_new = svc.prepare(messages, prepare_tools, kw, max_new, force=force, req=req,
                                                 cancel=cancel)
            form = getattr(svc.template, "call_form", "qwen")
            # the engine writes the answer, or a strict tool's call, under its schema when it can (structured.py): one
            # grammar cannot allow a call and hold the answer to the schema, so with tools only the calls have one
            strict, patterns = constrained_tools(req.get("tools"))
            grammar = answer_grammar(req.get("response_format"), thinking) if validator is not None and not tools \
                else tool_grammar(tools, strict, patterns, thinking, form)
            if grammar is None and image_force_names and len(image_force_names) > 1:
                grammar = call_names_grammar(image_force_names, thinking, form)
                req["strata_grammar_first_round"] = grammar is not None
            svc.attach_grammar(req, grammar)
            svc.check_strict(req, tools, strict)
            _debug_req("openai", req, messages, tools, max_new, thinking, len(ids))
            # with `force` (the image button's call): with thinking, the call opens where the thinking ends - without it
            # here the forced call of a thinking reply never opened, and the model wrote whatever it liked
            run = run_with_mcp(svc, hubs[0] if len(hubs) == 1 else ToolHubs(hubs), messages, tools, kw, ids,
                               thinking, max_new, max_req, req, cancel, {t["name"] for t in extra},
                               force=force, live=live_req) if use_mcp else None
            if n > 1:
                first = (ids, thinking, max_new)

                def choice(k):
                    # each choice its own run of the same prompt (the conversation cache holds it after the first);
                    # a request's seed gives each choice its own, seed + k
                    sub = {**req, "seed": req["seed"] + k} if k and type(req.get("seed")) is int else req
                    if k and prefix_spec is not None:
                        sub = {**sub, "strata_prefix": prefix_spec}
                    got = first if k == 0 else svc.prepare(messages, prepare_tools, kw, max_req, force=force, req=sub,
                                                           cancel=cancel)
                    c = openai_chunks(svc, sub, *got[:2], tools, got[2], cancel, force=force, auto_ctx=auto_ctx,
                                      live=live_req if k == 0 else None, rid=live_req.id)
                    return structured_chunks(c, validator) if validator is not None else c
                chunks = openai_choices(n, choice)
            else:
                chunks = openai_chunks(svc, req, ids, thinking, tools, max_new, cancel, run=run, force=force,
                                       auto_ctx=auto_ctx, live=live_req, rid=live_req.id)
                if validator is not None:
                    chunks = structured_chunks(chunks, validator)
                if search_tools is not None:
                    chunks = cite_chunks(chunks, search_tools)
            chunks = self._capture(chunks, "openai")
            if not req.get("stream"):
                body = openai_collect_choices(chunks) if n > 1 else openai_collect(chunks)
                for c in body["choices"] if legacy else ():
                    legacy_function_call(c)
                return self._json(200, body)
            if legacy:
                chunks = legacy_chunks(chunks)
            lines = self._openai_sse(chunks, req.get("stream_options"))
            if rid is not None:                              # kept: made on its own thread, read from the reply
                reply = REPLIES.open(rid, cancel)
                # the request's image embeddings, which prepare() keeps for its own thread: run() reads them on this
                # one, and the handler's drop_embeddings() at its end leaves them to it
                emb = (getattr(svc.embeddings, "path", None), getattr(svc.embeddings, "keys", None))
                svc.embeddings.path = svc.embeddings.keys = None
                dbg = getattr(svc.request_trace, "debug", None)   # ... and its debug chat log record

                def make():                              # its events, one a line: what a read `from` counts
                    svc.embeddings.path, svc.embeddings.keys = emb
                    svc.request_trace.debug = dbg
                    try:
                        for line in lines:
                            for event in line.split(b"\n\n"):
                                if event and not event.startswith(b":"):   # a keep-alive is _stream_reply's own
                                    reply.put(event + b"\n\n")
                    finally:
                        svc.live_requests.close(live_req)
                        svc.drop_embeddings()            # when the reply ended before run() took them
                        reply.finish()
                threading.Thread(target=make, daemon=True, name="xestrata-reply").start()
                self._sse()
                self.live = None                         # ownership transferred to background make() thread
                self._stream_reply(reply, 0)
                return
            self._sse()
            try:
                for line in lines:
                    self.wfile.write(line)
                    self.wfile.flush()
            except OSError:
                self._note(outcome="disconnected")
                cancel.set()                                 # client went away: stop the engine
                lines.close()
                chunks.close()

        def _openai_sse(self, chunks, options):
            """A streamed chat completion's SSE lines: the chunks (None a keep-alive), OpenAI's usage chunk when
            asked, [DONE]; an error after the stream started as an error event, then [DONE]."""
            last = None
            try:
                for c in chunks:
                    if c is None:
                        yield b": keep-alive\n\n"                # an SSE comment: clients ignore it
                    else:
                        yield b"data: " + json.dumps(c, ensure_ascii=False).encode() + b"\n\n"
                        last = c
                if isinstance(options, dict) and options.get("include_usage") and last and last.get("usage"):
                    # OpenAI's usage chunk, after the finishing one (which also keeps its usage, as llama.cpp's)
                    usage = {k: last[k] for k in ("id", "object", "created", "model", "system_fingerprint")
                             if k in last}
                    yield b"data: " + json.dumps({**usage, "choices": [], "usage": last["usage"]},
                                                 ensure_ascii=False).encode() + b"\n\n"
                yield b"data: [DONE]\n\n"
                return
            except EngineDied as e:                          # mid-stream: say so, then end the stream properly
                err = {"error": {"type": "server_error", "message": f"{e}; the next request restarts it"}}
            except StructuredOutputError as e:
                err = {"error": {"type": "structured_output_failed", "code": "structured_output_failed",
                                 "message": str(e)}}
            except ValueError as e:                          # the engine's ERR after the stream started: the
                err = {"error": {"type": "server_error", "message": str(e)}}   # headers are sent, so no 400 now
            except Exception as e:  # noqa: BLE001 - a bug after the stream started: said, and the stream ends
                err = {"error": {"type": "server_error", "message": self._stream_bug(e)}}
            self._note(error=err["error"])
            yield b"data: " + json.dumps(err).encode() + b"\n\ndata: [DONE]\n\n"

        def _stream_reply(self, reply: Reply, start: int) -> None:
            """Write a kept reply's lines from `start` as they come, a keep-alive while none does, until it ends.  A
            connection that breaks only ends this read: the reply goes on (GET /v1/xestrata/replies/<id> reads it
            again)."""
            at = start
            try:
                while True:
                    got, done = reply.read(at, 1.0)
                    for line in got:
                        self.wfile.write(line)
                    at += len(got)
                    if done and not got:
                        break
                    if not got:
                        self.wfile.write(b": keep-alive\n\n")
                    self.wfile.flush()
            except OSError:
                self._note(outcome="disconnected (the reply goes on)")

        def _responses_ready(self, req, events):
            """Send a finished Responses result that did not run on the engine."""
            if not req.get("stream"):
                return self._json(200, responses_api.collect(events))
            self._sse()
            try:
                for e in events:
                    self.wfile.write(f"event: {e['type']}\n".encode() + b"data: " +
                                     json.dumps(e, ensure_ascii=False).encode() + b"\n\n")
                    self.wfile.flush()
            except OSError:
                self._note(outcome="disconnected")

        def _responses(self, req):
            """#451: POST /v1/responses - OpenAI's Responses API, stateless (serve/responses.py), on the chat path.
            Errors use the Responses format; once the stream has started they arrive as a response.failed event."""
            try:
                title = (responses_api.thread_title_events(req, svc.model_for(req))
                         if svc.codex_thread_titles else None)
            except ResponsesError as e:
                return self._json(e.status, e.body())
            if title is not None:
                return self._responses_ready(req, title)
            req = responses_api.with_strict_defaults(req)    # a function tool without strict: strict where possible
            cancel = threading.Event()
            live_req = self._open_live(responses_api.new_id("resp"), req)
            self._watch_client(cancel)                       # #430 #431 (#1999: before prepare, which can take long)
            try:
                ids, thinking, tools, max_new, asm, validator, req, force = self._responses_prepare(req, cancel)
            except ClientGone:
                self._note(outcome="disconnected")
                return
            except ResponsesError as e:
                return self._json(e.status, e.body())
            except ModelBusy as e:
                return self._json(429, responses_error_body(str(e), "rate_limit_exceeded", code="rate_limit_exceeded"),
                                  headers={"Retry-After": 1})
            except (GpuBusy, EngineStarting, EngineStuck, EngineDied) as e:
                ra = getattr(e, "retry_after", None)         # 台帳 0803: as chat and messages; only GpuBusy carries one
                return self._json(503, responses_error_body(str(e), "server_error", code="server_error"),
                                  headers={"Retry-After": int(ra)} if ra else None)

            def check(text, finish):
                return validated_json(text, validator, finish)

            image_tools, search_tools = self.image_tools, self.search_tools
            hubs = [h for h in (image_tools, search_tools) if h is not None]
            hub = None if not hubs else hubs[0] if len(hubs) == 1 else ToolHubs(hubs)
            search_names = set(search_tools.routes()) if search_tools is not None else set()

            def image_b64(url: str) -> str | None:
                f = svc.images.file(url.rsplit("/", 1)[-1]) if svc.images is not None else None
                return base64.b64encode(f.read_bytes()).decode("ascii") if f is not None else None

            def events():
                if top_logprobs(req) is not None:          # include: message.output_text.logprobs
                    lp = LogprobEntries(svc, allowed_ids(req), cancel)
                    asm.spell = lambda text: lp.spell(svc.engine, text)
                yield from asm.start()
                done = None
                quiet = time.monotonic()                     # #7132: last time a byte went out
                if hub is not None:   # the image and search tools run here: image_generation_call, web_search_call
                    messages, kw = self.prepared
                    source = run_with_mcp(svc, hub, messages, tools, kw, ids, thinking, max_new,
                                          int(req.get("max_output_tokens") or 0), req, cancel,
                                          set(hub.routes()), force=force, live=live_req)
                else:
                    # Compaction may replay undeclared calls, but an explicit none still forbids calls, just as
                    # it does on the other routes.  Do not promote a quoted call to an executable output item.
                    resp_auto = getattr(self, "auto_ctx", None)
                    resp_kw: dict[str, Any] = {"auto_ctx": resp_auto} if resp_auto is not None else {}
                    resp_kw["live"] = live_req
                    source = svc.run(ids, thinking, tools, max_new, req, cancel, force=force,
                                     declared_only=not responses_api.codex_compaction(req)
                                     or tool_choice_of(req.get("tool_choice"))[0] == "none",
                                     **resp_kw)
                for kind, x in source:
                    if kind == "ping":
                        quiet = time.monotonic()
                        yield None
                    elif kind == "event":
                        out = asm.feed(x)
                        if out:
                            quiet = time.monotonic()
                            yield from out
                        elif time.monotonic() - quiet >= KEEPALIVE_S:   # #7132: custom tool input held until its end
                            quiet = time.monotonic()
                            yield None
                    elif kind == "mcp":
                        quiet = time.monotonic()
                        x = cast(dict, x)
                        held = asm.hosted.get(x.get("id")) if x.get("event") != "call" else None
                        if held is not None:
                            search = held["type"] == "web_search_call"
                        elif x.get("event") == "call":
                            search = x.get("name") in search_names
                        else:
                            search = asm.item is not None and asm.item["type"] == "web_search_call"
                        if search:
                            yield from asm.search_call(x)
                        else:
                            yield from asm.image_call(x, image_b64)
                    elif kind == "done":
                        done = x
                if done is not None and done["finish"] != "cancel" and not cancel.is_set():
                    yield from asm.finish(done, check)
                elif cancel.is_set() or (done or {}).get("finish") == "cancel":
                    # 台帳 0806: 最後の event が無い要求を collect() が途中の delta として読むのを防ぐ
                    if getattr(svc, "draining", False):
                        raise ServerStopping("this instance is draining; retry against the next instance")
                    raise ClientGone()
            items = self._capture(events(), "responses")
            if not req.get("stream"):
                try:
                    result = responses_api.collect(items)
                except StructuredOutputError as e:
                    return self._json(502, responses_error_body(str(e), "server_error",
                                                                code="structured_output_failed"))
                except ServerStopping as e:
                    return self._json(503, responses_error_body(str(e), "server_error", code="server_draining"),
                                      retry_after=1)
                except EngineDied as e:
                    return self._json(503, responses_error_body(f"{e}; the next request restarts it", "server_error",
                                                                code="server_error"))
                except EngineNonFinite as e:                 # #879, twice: not the request's fault
                    return self._json(503, responses_error_body(str(e), "server_error", code="server_error"))
                except ValueError as e:                      # the engine's ERR line
                    return self._json(500, responses_error_body(str(e), "server_error", code="server_error"))
                return self._json(200, result)
            self._sse()
            last = time.monotonic()

            def send(e):
                self.wfile.write(f"event: {e['type']}\n".encode() + b"data: " +
                                 json.dumps(e, ensure_ascii=False).encode() + b"\n\n")

            try:
                for item in items:
                    if item is None:
                        # Codex's idle timeout (5 minutes by default) counts events, not SSE comments: while a long
                        # prompt is read, a response.in_progress every 15 s tells it the server is still working
                        if time.monotonic() - last >= 15:
                            send(asm.in_progress())
                            last = time.monotonic()
                        else:
                            self.wfile.write(b": keep-alive\n\n")
                    else:
                        send(item)
                        last = time.monotonic()
                    self.wfile.flush()
            except OSError:
                self._note(outcome="disconnected")
                cancel.set()                                 # client went away: stop the engine
                items.close()
            except ServerStopping as e:                      # mid-stream: response.failed, then the stream ends
                self._responses_failed(asm, str(e), "server_error", send)
            except EngineDied as e:                          # mid-stream: response.failed, then the stream ends
                self._responses_failed(asm, f"{e}; the next request restarts it", "server_error", send)
            except StructuredOutputError as e:
                self._responses_failed(asm, str(e), "structured_output_failed", send)
            except ValueError as e:                          # the engine's ERR after the stream started
                self._responses_failed(asm, str(e), "server_error", send)
            except Exception as e:  # noqa: BLE001 - a bug after the stream started: response.failed, as above
                self._responses_failed(asm, self._stream_bug(e), "server_error", send)

        def _responses_failed(self, asm, message, code, send):
            # OpenAI's order: the error event, then response.failed - made in that order, as the sequence numbers
            # count as the events are made
            err = asm.error(message, code)
            e = asm.failed(message, code)
            self._note(error=e["response"]["error"])
            try:
                send(err)
                send(e)
                self.wfile.flush()
            except OSError:
                pass

        def _responses_prepare(self, req, cancel=None):
            responses_api.check_request(req)
            messages = responses_api.input_messages(        # an earlier answer's image is kept for edit_image
                req, (lambda d: f"/v1/images/files/{svc.images.keep(d)}") if svc.images is not None else None)
            tools, names, skipped = responses_api.request_tools(req)
            # OpenAI's hosted image_generation tool: this server's image tools, run here (serve/images.py)
            self.image_tools = None
            if "image_generation" in skipped and svc.images is not None and req.get("tool_choice") != "none":
                spec = next((t for t in req.get("tools") or [] if isinstance(t, dict)
                             and t.get("type") == "image_generation"), {})
                # its model: one of this server's image models by name (OpenAI's own, gpt-image-1: the default or the
                # one the words choose); its input_image_mask: the mask of the edits it makes (a data: or http(s)
                # URL; no file_id, which OpenAI's Files API gives)
                fixed = spec.get("model") if spec.get("model") in svc.images.gens else None
                mask = spec.get("input_image_mask")
                if mask is not None:
                    url = mask.get("image_url") if isinstance(mask, dict) else None
                    if not isinstance(url, str) or not url:
                        raise ValueError('input_image_mask: {"image_url": a data: URL or an http(s) URL} (no file_id)')
                    self._no_local_sources([url])
                    mask = self._load_image_source(url)
                self.image_tools = images_api.ImageTools(svc, svc.images, messages, Vision.load,
                                                         lambda d: Vision.normalize(d, keep_alpha=True),
                                                         spec, model=fixed, mask=mask, skills="inline")
                if req.get("stream") is True:            # the tool's partial_images, sent as the image is made
                    self.image_tools.stream_partials(spec.get("partial_images"))
                offered = self.image_tools.template_tools(exclude={t["name"] for t in tools or []})
                # the tool's action: "generate" offers generate_image alone, "edit" edit_image alone
                action = spec.get("action", "auto")
                if action not in ("auto", "generate", "edit"):
                    raise ResponsesError('the image_generation tool\'s action is "auto", "generate" or "edit"',
                                         "tools")
                if action != "auto":
                    keep = "generate_image" if action == "generate" else "edit_image"
                    offered = [t for t in offered if t["name"] == keep]
                    if not offered or action == "edit" and not self.image_tools.has_image():
                        raise ResponsesError(f'the image_generation tool\'s action "{action}" cannot be done here'
                                             + (": there is no image in the conversation to edit"
                                                if action == "edit" and offered else ""), "tools")
                image_names = [t["name"] for t in offered]
                tools = (tools or []) + offered
                skipped = [k for k in skipped if k != "image_generation"]
            else:
                image_names = []
            # OpenAI's hosted web_search tool (and web_search_preview): the search tools, run here (serve/search.py)
            self.search_tools, search_names = None, []
            hosted = [k for k in skipped if k.startswith("web_search")]
            if hosted and svc.search_backend is not None and req.get("tool_choice") != "none":
                spec = next((t for t in req.get("tools") or [] if isinstance(t, dict) and t.get("type") in hosted), {})
                domains = (spec.get("filters") or {}).get("allowed_domains") if isinstance(spec.get("filters"),
                                                                                           dict) else None
                self.search_tools = search_api.SearchTools(svc.search_backend, {
                    "context": spec.get("search_context_size"),
                    "include": domains if isinstance(domains, list) else [],
                    "locale": search_api.locale(spec.get("user_location"), self.headers.get("Accept-Language"))})
                offered = self.search_tools.template_tools(exclude={t["name"] for t in tools or []})
                search_names = [t["name"] for t in offered]
                tools = (tools or []) + offered
                skipped = [k for k in skipped if not k.startswith("web_search")]
            kw = responses_api.template_kwargs(req, {"reasoning_effort": svc.effort_default()})
            messages = responses_api.verbosity_messages(req, messages)
            if req.get("truncation") not in (None, "auto", "disabled"):
                raise ResponsesError('truncation is "auto" or "disabled"', "truncation")
            calls = req.get("max_tool_calls")
            if calls is not None and (isinstance(calls, bool) or not isinstance(calls, int) or calls < 1):
                raise ResponsesError("max_tool_calls must be a positive whole number", "max_tool_calls")
            if self.image_tools is not None:              # the hosted tools this server runs: the image tools
                self.image_tools.max_calls = calls
            if self.search_tools is not None and calls is not None:   # ... and the search tools
                self.search_tools.max_uses = calls
            include = req.get("include") if isinstance(req.get("include"), list) else []
            if "message.output_text.logprobs" in include:
                req = {**req, "logprobs": True}           # the engine's LP lines, read into output_text's logprobs
            try:
                check_logprobs(req) if req.get("logprobs") else None
            except ValueError as e:
                raise ResponsesError(str(e), "top_logprobs") from None
            # "required" or a named tool: the reply opens that call (forced_call), as on the chat route
            choice = responses_api.forced_choice(req)
            image_forced = isinstance(choice, dict) and choice.get("type") == "image_generation"
            try:
                if image_forced:
                    if not image_names:
                        raise ValueError("tool_choice image_generation: the request has no image_generation tool "
                                         "this server can run")
                    # as OpenAI's: the hosted tool's call is forced, the request's other tools stay declared (the
                    # forced call below, among the image tools alone)
                    choice = "auto"
                if isinstance(choice, dict) and str(choice.get("type")).startswith("web_search"):
                    if not search_names:
                        raise ValueError(f"tool_choice {choice.get('type')}: the request has no web search tool this "
                                         "server can run (search_engine, search_url)")
                    tools, choice = [t for t in tools or [] if t["name"] == "web_search"], "required"
                tools, choice = allowed_tools(choice, tools, {"image_generation": image_names,
                                                              **({k: search_names for k in hosted}
                                                                 if search_names else {})})
                force = forced_call(choice, tools, getattr(svc.template, "call_form", "qwen"))
                if image_forced:
                    force = forced_call("required", [t for t in tools or [] if t["name"] in image_names],
                                        getattr(svc.template, "call_form", "qwen"))
            except ValueError as e:
                raise ResponsesError(str(e), "tool_choice") from None
            try:
                self._no_local_images(messages)              # as on the chat route: no file read for a foreign page
            except ValueError as e:
                raise ResponsesError(str(e), "input") from None
            try:
                messages, validator = prepare_format(responses_api.text_format(req), messages, with_tools=bool(tools))
            except ValueError as e:
                raise ResponsesError(str(e).replace("response_format", "text.format"), "text.format") from None
            noted = svc.__dict__.setdefault("hosted_tools_noted", set())   # said once per tool, not per request
            if set(skipped) - noted:
                print(f"[xestrata] /v1/responses: left out the hosted tools {', '.join(sorted(set(skipped) - noted))} "
                      f"(this server cannot run them)", flush=True)
                noted.update(skipped)
            if req.get("max_output_tokens") is None and "max_tokens" in svc.shared:   # the shared Chat settings
                req = {**req, "max_output_tokens": svc.shared["max_tokens"]}
            try:
                svc.reasoning_budget(req)                    # a bad value is a 400 before anything is sent
            except ValueError as e:
                raise ResponsesError(str(e), "reasoning_budget_tokens") from None
            try:
                stop_strings(req)
            except ValueError as e:
                raise ResponsesError(str(e), "stop") from None
            try:
                check_request_sampling(req)                   # the request is also the sampling dict (see below)
            except ValueError as e:                           # its message starts with the field's name: the param
                raise ResponsesError(str(e), str(e).partition(":")[0]) from None
            svc.load()
            # #924 (opt-in): a Codex compaction request is rendered with its conversation's tools, so its prompt
            # starts as the cached one did; the parser and the response keep the request's own tools
            shown = responses_api.prompt_tools(req, tools) if svc.codex_compaction_cache else tools
            while True:
                try:
                    try:
                        ids, thinking, max_new = svc.prepare(messages, shown, kw, req.get("max_output_tokens") or 0,
                                                             force=force, req=req, cancel=cancel)
                    except ValueError:
                        if shown is tools:
                            raise
                        shown = tools                        # too long with the kept tools: the request as sent
                        ids, thinking, max_new = svc.prepare(messages, shown, kw, req.get("max_output_tokens") or 0,
                                                             force=force, req=req, cancel=cancel)
                    break
                except ResponsesError:
                    raise
                except ValueError as e:                      # too long for the context, an image without vision
                    # truncation "auto": the oldest items go (a call with its results), the instructions stay
                    fewer = responses_api.drop_oldest(messages) \
                        if req.get("truncation") == "auto" and "context" in str(e) else None
                    if fewer is None:
                        raise ResponsesError(str(e), "input",
                                             "context_length_exceeded" if "context" in str(e) else None) from None
                    messages = fewer
            if svc.codex_compaction_cache:
                responses_api.prompt_made(req, shown)
            req = dict(req)
            self.auto_ctx = _build_auto_ctx(
                messages,
                has_tools=bool(responses_api.given_tools(req)) or bool(tools),
                has_format=validator is not None,
                has_grammar=req.get("strata_grammar") is not None,
            )
            strict, patterns = constrained_tools(responses_api.given_tools(req))   # namespaces' and additional_tools'
            grammar = answer_grammar(responses_api.text_format(req), thinking) if validator is not None and not tools \
                else tool_grammar(tools, strict, patterns, thinking, getattr(svc.template, "call_form", "qwen"))
            if grammar is None and image_forced and len(image_names) > 1:   # the forced call's name: an image tool's
                grammar = call_names_grammar(image_names, thinking, getattr(svc.template, "call_form", "qwen"))
                req["strata_grammar_first_round"] = grammar is not None
            svc.attach_grammar(req, grammar)
            svc.check_strict(req, tools, strict)
            _debug_req("responses", req, messages, tools, max_new, thinking, len(ids))
            asm = responses_api.Assembler(req, svc.model_for(req), len(ids), names,
                                          "reasoning.encrypted_content" in include, validator is not None,
                                          response_id=self.live.id if self.live is not None else None)
            if self.search_tools is not None:
                asm.sources = self.search_tools.sources      # the same list: what the searches find, as they run
            self.prepared = (messages, kw)
            # the request is also the sampling dict, as on the chat path (temperature, top_p, top_k, seed, ...)
            return ids, thinking, tools, max_new, asm, validator, req, force

        def _count_tokens(self, req):
            """Anthropic's token count, which Claude Code asks for its context figures: the prompt this server would
            read for the same request, rendered and tokenized - the model does not run."""
            req = svc.with_shared(req, "anthropic")
            messages, tools, kw = anthropic_to_messages(req, svc.anthropic_think_unasked)
            if tool_choice_of(req.get("tool_choice"))[0] == "none":   # as the request itself: no tools offered
                tools = None
            force = forced_call(req.get("tool_choice"), tools, getattr(svc.template, "call_form", "qwen"))
            constrained_tools(req.get("tools"))               # a tool's strict of another type: the same 400
            messages, _ = anthropic_prepare_format(req, messages, tools)   # its instruction is part of the prompt
            self._no_local_images(messages)                   # the same 400s as the request itself would get
            stop_strings(req)
            check_request_sampling(req)                       # ... likewise a sampling field of the wrong type
            cancel = threading.Event()
            self._watch_client(cancel)
            # the prompt /v1/messages would read: a document's text and pages, each picture's image tokens (encoded
            # here, in the FIFO's turn, unless the cache has it; an encoder an idle unload stopped is loaded back, as
            # the request would) and a forced call's opening
            _, ids, _, _ = svc.prompt_ids(messages, tools, kw, force, cancel, store=False, wake=True, req=req)
            self._json(200, {"input_tokens": len(ids)})

        def _anthropic(self, req):
            asked = req.get("max_tokens")                     # Anthropic's required field (the shared settings' own
            if isinstance(asked, bool) or not isinstance(asked, int) or asked < 1:   # default does not stand in)
                raise ValueError("max_tokens: a whole number of 1 or more is required")
            svc.load()
            req = svc.with_shared(req, "anthropic")
            # Anthropic's server tools web_search and web_fetch (web_search_20250305, web_fetch_20250910): the search
            # tools, run here (serve/search.py); without a search server they stay the client tools they were
            given = req.get("tools") if isinstance(req.get("tools"), list) else []
            hosted = [t for t in given if isinstance(t, dict) and str(t.get("type", "")).startswith(("web_search_",
                                                                                                    "web_fetch_"))]
            search_tools = None
            if hosted and svc.search_backend is not None:
                req = {**req, "tools": [t for t in given if t not in hosted]}
                ws = next((t for t in hosted if t["type"].startswith("web_search_")), hosted[0])
                uses = [t.get("max_uses") for t in hosted if isinstance(t.get("max_uses"), int)]
                search_tools = search_api.SearchTools(svc.search_backend, {
                    "include": ws.get("allowed_domains"), "exclude": ws.get("blocked_domains"),
                    "max_uses": sum(uses) if uses else None,
                    "locale": search_api.locale(ws.get("user_location"), self.headers.get("Accept-Language"))})
            messages, tools, kw = anthropic_to_messages(req, svc.anthropic_think_unasked)
            self._no_local_images(messages)
            callable_tools, deferred = anthropic_tools(req)     # #4663: the deferred tools are callable, unlisted
            if search_tools is not None:
                want = {"web_search": any(t["type"].startswith("web_search_") for t in hosted),
                        "fetch_page": any(t["type"].startswith("web_fetch_") for t in hosted)}
                offered = [t for t in search_tools.template_tools(exclude={t["name"] for t in tools or []})
                           if want.get(t["name"])]
                tools = (tools or []) + offered or None
                callable_tools = (callable_tools or []) + offered
            if tool_choice_of(req.get("tool_choice"))[0] == "none":   # Anthropic's {"type": "none"}: no tools offered
                tools = callable_tools = None
            force = forced_call(req.get("tool_choice"), tools,        # "any" / {"type": "tool", "name": N}
                                getattr(svc.template, "call_form", "qwen"), callable_tools)
            messages, validator = anthropic_prepare_format(req, messages, tools)
            max_new = int(req.get("max_tokens") or 0)                  # 0/-1: the rest of the context
            svc.reasoning_budget(req)                         # a bad value is a 400 before anything is sent
            stop_strings(req)                                 # ... and so is a bad stop / stop_sequences
            check_request_sampling(req)                       # ... and a sampling field of the wrong type
            cancel = threading.Event()
            live_req = self._open_live("msg_" + uuid.uuid4().hex[:24], req)
            self._watch_client(cancel)                       # #430 #431 (#1999: before prepare, which can take long)
            try:
                ids, thinking, max_new = svc.prepare(messages, tools, kw, max_new, force=force, req=req,
                                                     cancel=cancel)
            except ContextOverflow as overflow:
                # #4838: Anthropic's own wording first, XeStrata's sentence after it
                raise ValueError(overflow.anthropic_text()) from None
            auto_ctx = _build_auto_ctx(
                messages,
                has_tools=bool(req.get("tools")) or bool(tools) or bool(callable_tools),
                has_format=validator is not None,
                has_grammar=req.get("strata_grammar") is not None,
            )
            strict, patterns = constrained_tools(req.get("tools"))
            # with tools only the calls have a grammar: the answer is checked after it is written (#60)
            svc.attach_grammar(req, answer_grammar(anthropic_format(req), thinking)
                               if validator is not None and not tools
                               else tool_grammar(tools, strict, patterns, thinking,
                                                 getattr(svc.template, "call_form", "qwen")))
            svc.check_strict(req, tools, strict)
            _debug_req("anthropic", req, messages, tools, max_new, thinking, len(ids))
            run = None
            if search_tools is not None and tools:
                if validator is not None:
                    raise ValueError("output_config.format with the web search tools is not supported")
                run = run_with_mcp(svc, search_tools, messages, tools, kw, ids, thinking, max_new,
                                   int(req.get("max_tokens") or 0), req, cancel,
                                   {t["name"] for t in tools} & set(search_tools.routes()), force=force,
                                   live=live_req)
            events = anthropic_events(svc, req, ids, thinking, callable_tools, max_new, cancel, force=force, run=run,
                                      deferred=deferred, auto_ctx=auto_ctx, live=live_req, rid=live_req.id)
            if validator is not None:
                events = anthropic_structured(events, validator)
            events = self._capture(events, "anthropic")
            if not req.get("stream"):
                try:
                    return self._json(200, anthropic_collect(events))
                except StructuredOutputError as exc:
                    return self._json(502, {"type": "error", "error": {"type": "api_error", "message": str(exc)}})
            self._sse()
            pinged = 0.0
            try:
                for item in events:
                    if item is None:
                        # Anthropic's keep-alive is a ping event; one a second at most (a prompt being read sends a
                        # heartbeat per chunk), SSE comments between them
                        if time.monotonic() - pinged >= 1:
                            pinged = time.monotonic()
                            self.wfile.write(b'event: ping\ndata: {"type": "ping"}\n\n')
                        else:
                            self.wfile.write(b": keep-alive\n\n")
                    else:
                        name, e = item
                        self.wfile.write(f"event: {name}\n".encode() + b"data: " +
                                         json.dumps(e, ensure_ascii=False).encode() + b"\n\n")
                    self.wfile.flush()
            except OSError:
                self._note(outcome="disconnected")
                cancel.set()
                events.close()
            except EngineDied as e:                          # mid-stream: Anthropic's error event
                err = {"type": "error", "error": {"type": "api_error", "message": f"{e}; the next request restarts it"}}
                self._note(error=err["error"])
                self.wfile.write(b"event: error\ndata: " + json.dumps(err).encode() + b"\n\n")
            except StructuredOutputError as e:
                err = {"type": "error", "error": {"type": "api_error", "message": str(e)}}
                self._note(error=err["error"])
                self.wfile.write(b"event: error\ndata: " + json.dumps(err).encode() + b"\n\n")
            except ValueError as e:                          # the engine's ERR after the stream started
                err = {"type": "error", "error": {"type": "api_error", "message": str(e)}}
                self._note(error=err["error"])
                self.wfile.write(b"event: error\ndata: " + json.dumps(err).encode() + b"\n\n")
            except Exception as e:  # noqa: BLE001 - a bug after the stream started: the error event, as above
                err = {"type": "error", "error": {"type": "api_error", "message": self._stream_bug(e)}}
                self._note(error=err["error"])
                self.wfile.write(b"event: error\ndata: " + json.dumps(err).encode() + b"\n\n")

        def _stream_bug(self, e: Exception) -> str:
            """An error no other handler expects, raised after a stream's headers went out (a bug): its traceback to
            the log, and the sentence its error event carries - a stream that only stopped read as an empty answer."""
            import traceback
            print(f"[xestrata] error in a stream ({type(e).__name__}: {e}):\n" + traceback.format_exc(), flush=True)
            return f"internal error ({type(e).__name__}: {e}); the server's log has the details"

    return Handler


class Server(ThreadingHTTPServer):
    svc: Service                       # set by serve()
    # On Windows SO_REUSEADDR lets a second server bind a port that is already serving, and requests then land on
    # either one (a forgotten second start of run-<model>.bat).  Without it the second start fails loudly instead.
    allow_reuse_address = os.name != "nt"
    # socketserver listens with a backlog of 5: a burst of 30-40 clients at once got "connection reset by peer" on the
    # first ones (measured on 4 x R9700, also with one request at a time); the requests wait in the server, not the
    # kernel (XESTRATA_HTTP_BACKLOG overrides it)
    request_queue_size = max(5, int(envvars.get("HTTP_BACKLOG") or 256))

    def __init__(self, server_address, RequestHandlerClass, bind_and_activate=True):
        if ":" in server_address[0]:                    # an IPv6 address (`::`): an IPv6 socket (upstream eba3106c0)
            self.address_family = socket.AF_INET6
        super().__init__(server_address, RequestHandlerClass, bind_and_activate)

    def server_bind(self):
        # http.server's server_bind also asks socket.getfqdn(host) for a server_name nothing here reads; a machine
        # whose reverse lookup stalls (GitHub's macOS runner: 35 s on the first lookup of every new process) then
        # listens that long after the start
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]

    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], ConnectionError):   # a client that hangs up needs no stack trace
            super().handle_error(request, client_address)

    def server_close(self):
        # the hardware sampler serve() started for this server stops with it (test isolation: every Service a test
        # started used to leave its sampler running, 21 of them after test_responses, which slowed test_parallel's
        # timing)
        tel = getattr(getattr(self, "svc", None), "telemetry", None)
        if tel is not None and hasattr(tel, "close"):
            tel.close()
        super().server_close()


# upstream #560 #516: below this, an AMD card that also drives a Linux desktop can run out
DESKTOP_FREE_MIB = 2048
DESKTOP_RESERVE_MIB = 3072       # what kept KDE/Wayland alive beside a full expert cache in both reports


linux_desktop = hardware.linux_desktop


def amd_card(pci) -> bool:
    """The card at PCI address `pci` is AMD's (sysfs vendor 0x1002)."""
    try:
        return bool(pci) and Path(f"/sys/bus/pci/devices/{pci}/vendor").read_text().strip() == "0x1002"
    except OSError:
        return False


def desktop_vram_note(amd: bool, vram_free_mib, args: list, desktop: bool) -> str:
    """upstream #560 #516: on Linux, when the desktop needs VRAM the AMD card does not have, amdgpu moves GPU memory
    (the expert cache) to system RAM, which the experts already fill - the OOM killer then ends the compositor.  The
    default reserve (700 MiB) is sized for a card without a desktop.  A recommendation, nothing changes: "" when it
    does not apply."""
    if not amd or not desktop or not isinstance(vram_free_mib, int) or vram_free_mib >= DESKTOP_FREE_MIB:
        return ""
    if "--resident-budget-gib" in args:
        # upstream 530a29ea2: on a unified-memory GPU the RAM budget's page-locked complement takes that room straight
        # back, so a larger --vram-reserve-mib cannot raise the free VRAM - the advice would only cost the cache
        return ""
    try:
        reserve = int(args[args.index("--vram-reserve-mib") + 1]) if "--vram-reserve-mib" in args else 700
    except (ValueError, IndexError):
        reserve = 700
    if reserve >= DESKTOP_RESERVE_MIB:
        return ""
    return (f"[xestrata] note: {vram_free_mib} MiB of VRAM free with the model loaded. If this AMD card also drives "
            "your desktop and the desktop or apps crash after the start (the driver moves the expert cache to RAM and "
            "the OOM killer ends the session), keep more VRAM free: setup with --vram-reserve-mib "
            f"{DESKTOP_RESERVE_MIB} (remembered; the expert cache gets "
            f"{(DESKTOP_RESERVE_MIB - reserve) / 1024:.1f} GB less, a few % of speed)")


def warn_tight_ram(arena_mib, experts_ram=None) -> None:
    """The model's experts live in RAM (INFO arena_mib, engine 0.1.10+).  With less than ~6 GB left beside them for the
    system, the engine and this server, Linux may end the engine mid-answer when memory runs out (issue #27);
    say so at start instead of after a lost answer.  #11: an engine that says `experts_ram` gives in arena_mib what it
    placed in RAM - the whole arena, or the resident copy of the experts the GPU does not hold (`resident`) - and an
    older one the whole arena."""
    if not isinstance(arena_mib, int) or arena_mib <= 0:
        return
    try:
        import psutil
        total = psutil.virtual_memory().total
    except Exception:  # noqa: BLE001 - psutil is optional here
        return
    left = total / 2**30 - arena_mib / 1024
    if left < 6:
        what = ("the RAM copy of the experts the GPU does not hold takes" if experts_ram == "resident"
                else "the model's experts take")
        print(f"[xestrata] WARNING: RAM is tight - {what} {arena_mib / 1024:.1f} GB of this PC's "
              f"{total / 2**30:.0f} GB, leaving {left:.1f} GB for everything else. "
              + "Linux may stop the engine in the middle of an answer. "
              + f"Close other programs, or run {SETUP_CMD} --setup and pick a smaller size (Q2_0 / IQ2_XS).",
              flush=True)


def warn_budget_over_ram(args) -> str | None:
    """#1080: an explicit `--resident-budget-gib N` bigger than the RAM this PC has free (or than its total beside
    ~6 GB for everything else) pushes experts into swap or the file tier: decode that is "dead slow" until the number is
    removed.  A warning at start, never a refusal (recommend, never force).  -> the sentence printed, or None."""
    try:
        budget = float(args[list(args).index("--resident-budget-gib") + 1])
    except (ValueError, IndexError):
        return None
    try:
        import psutil
        vm = psutil.virtual_memory()
        total, free = vm.total / 2**30, vm.available / 2**30
    except Exception:  # noqa: BLE001 - psutil is optional here
        return None
    if budget <= free and budget <= total - 6:
        return None
    msg = (f"WARNING: the RAM budget for experts is {budget:g} GiB (--resident-budget-gib), but this PC has "
           f"{free:.0f} GiB free of {total:.0f} GiB: what does not fit goes to swap or is read from disk, which can "
           "make decoding very slow. Lower it (setup sizes it for this PC) or remove the argument to let the engine "
           "choose.")
    print("[xestrata] " + msg, flush=True)
    return msg


def lan_addresses() -> list[str]:
    """This PC's IPv4 addresses on its networks (what another device types in), without loopback/link-local."""
    import socket
    first: str | None = None
    ips: set[str] = set()
    try:                                                # the address of the default route; sends nothing (UDP)
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            first = s.getsockname()[0]
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(str(info[4][0]))
    except OSError:
        pass

    def ok(ip: str) -> bool:
        return bool(ip) and not ip.startswith(("127.", "169.254.", "0."))
    return ([first] if first is not None and ok(first) else []) + sorted(ip for ip in ips if ok(ip) and ip != first)


def host_name(value) -> str:
    """The name in a Host header (or an origin's host[:port]): "Example.com:8080" -> "example.com",
    "[::1]:8095" -> "::1"; "" when it is malformed."""
    v = (value or "").strip().lower()
    if v.startswith("["):
        name, sep, rest = v[1:].partition("]")
        return name if sep and (not rest or (rest[:1] == ":" and rest[1:].isdigit())) else ""
    if v.count(":") == 1:
        v, port = v.split(":")
        if not port.isdigit():
            return ""
    elif ":" in v:                                       # a bare IPv6 address (a config entry)
        return v
    v = v.rstrip(".")
    return v if v and all(c.isalnum() or c in "-._" for c in v) else ""


def _is_ip(name: str) -> bool:
    import ipaddress
    try:
        ipaddress.ip_address(name)
        return True
    except ValueError:
        return False


def _name_in(name: str, names) -> bool:
    """`name` is one of `names`, or below an entry that starts with a dot (".example.com")."""
    return name in names or any(n.startswith(".") and (name.endswith(n) or name == n[1:]) for n in names)


def allowed_hosts_of(value, env: str = "") -> list[str]:
    """The config's allowed_hosts (a name or a list) plus $XESTRATA_ALLOWED_HOSTS (comma-separated): host names, "*" or
    ".example.com" (it and every name below it).  A scheme, port or path is dropped ("https://a.example.com:8443/"
    -> "a.example.com"); a wrong entry stops the start (ValueError)."""
    items = [] if value in (None, "") else [value] if isinstance(value, str) else value
    if not isinstance(items, list) or not all(isinstance(x, str) for x in items):
        raise ValueError("allowed_hosts: expected a host name or a list of them")
    out = []
    for raw in items + [x for x in env.split(",") if x.strip()]:
        x = raw.strip().lower()
        if x == "*":
            out.append(x)
            continue
        x = x.split("://", 1)[-1].split("/", 1)[0]
        dot = x.startswith(".")
        name = host_name(x[1:] if dot else x)
        if not name:
            raise ValueError(f"allowed_hosts: {raw!r} is not a host name like xestrata.example.com")
        out.append("." + name if dot else name)
    return list(dict.fromkeys(out))


def host_names_for(bind_host: str, allowed_hosts=(), trusted_origins=()) -> set[str]:
    """Every name this server answers to besides an IP address: localhost, the address it listens on, the config's
    allowed_hosts and trusted_origins' hosts, and - listening beyond this PC (0.0.0.0 or a LAN address) - this PC's
    name and LAN addresses (the LAN addresses matter for the Origin check, which takes no IP on trust)."""
    names = set(LOOPBACK_NAMES)
    bind = host_name(bind_host)
    if bind and bind not in ("0.0.0.0", "::"):
        names.add(bind)
    if bind not in LOOPBACK_NAMES:
        try:
            pc = socket.gethostname().lower()
            names.update((pc, pc + ".local"))
        except OSError:
            pass
        # the names a container reaches this PC by: Docker's and Podman's
        names.update(("host.docker.internal", "host.containers.internal", *lan_addresses()))
    names.update(x for x in allowed_hosts if x != "*")
    names.update(filter(None, (host_name(o.split("://", 1)[-1]) for o in trusted_origins)))
    return names


def host_allowed(host, names, any_host=False) -> bool:
    """DNS rebinding: a web page of another site whose name its DNS points at 127.0.0.1 reaches this server as the
    same origin, so the browser lets it read every answer.  Its requests carry that site's name in Host, so only
    the names this server answers to pass.  An IP address passes (a page served from an IP is that IP's own page;
    rebinding needs a name), as does "*.localhost" (browsers never ask DNS for it) and a request without a Host
    header (HTTP/1.0 clients; browsers always send one)."""
    if any_host or not (host or "").strip():
        return True
    name = host_name(host)
    return bool(name) and (_is_ip(name) or name == "localhost" or name.endswith(".localhost")
                           or _name_in(name, names))


def key_list(value) -> list[str]:
    """#1344: the keys a server accepts.  --api-key / XESTRATA_API_KEY / "api_key" take llama.cpp's form, several keys
    separated by commas ("k1,k2"; spaces around each are dropped), or a list in the config ("api_key": ["k1", "k2"],
    the way to give a key that contains a comma).  A list is taken as it is."""
    if value is None or value == "":
        return []
    if isinstance(value, (list, tuple)):
        return [str(k) for k in value if str(k)]
    return [k.strip() for k in str(value).split(",") if k.strip()]


def explicit_no_key(value) -> bool:
    """The owner chose to serve without a key: "api_key": "none" in the config, XESTRATA_API_KEY=none or --api-key none
    (or --no-api-key, handled by the caller).  Never a key called "none"."""
    return isinstance(value, str) and value.strip().lower() == "none"


def open_server_warning(port, tools=False) -> str:
    """The one plain warning for a server on the network with no API key (recommend, never force)."""
    msg = f"no API key: anyone who can reach port {port} can use the model" + (" and its tools" if tools else "") + "."
    if tools:
        msg += " The tools can read and change files on this computer."
    return msg + " Add \"api_key\": \"...\" to the config to keep others out (clients send it as their API key)."


def api_key_of(value):
    """The key as a client can send it (#725).  An HTTP header loses the spaces and line ends around its value, so a
    key kept with them (a config file or an environment file with CRLF line ends, a quoted " key ") matched no
    request: every client got 401 with the right key.  A value that is only such characters raises ValueError, it
    never means "no key" (#213).  #1344: a config list of keys returns the list (each key stripped, none empty); a
    string stays a string (its commas separate keys, see key_list)."""
    if isinstance(value, (list, tuple)):
        keys = [str(k).strip() for k in value]
        if not keys or any(not k for k in keys):
            raise ValueError("an API key was given but it is empty")
        return keys
    key = "" if value is None else str(value)
    if key and not key_list(key):
        raise ValueError("an API key was given but it is empty")
    return key.strip()


def matched_key(given: str, key) -> str | None:
    """The configured key that matches `given` (constant-time over all keys, #213/#1344/#5004), or None."""
    raw = given.encode("latin-1", "replace")
    hit: str | None = None
    for k in key_list(key):
        ok = hmac.compare_digest(raw, k.encode())
        try:
            ok |= hmac.compare_digest(raw, k.encode("latin-1"))
        except UnicodeEncodeError:
            pass
        if ok and hit is None:
            hit = k
    return hit


def key_matches(given: str, key) -> bool:
    """given: a header's value as http.server read it, each byte one character.  Constant-time (#213/#1344)."""
    return matched_key(given, key) is not None


class KeyLimits:
    """#5004 (the config's "api_keys"): per-key max_concurrent and reserved_capacity admission gate."""

    OTHER = "(other keys)"

    def __init__(self, policies, slots):
        self.policies = policies
        self.by_key = {p["key"]: p for p in policies}
        self.reserved_all = sum(p["reserved_capacity"] for p in policies)
        self.slots = slots
        self.held: collections.Counter = collections.Counter()
        self.cv = threading.Condition()

    def _row(self, key):
        pol = self.by_key.get(key) if key is not None else None
        return pol, self.OTHER if pol is None else pol["name"]

    def _reach(self, pol) -> int:
        return max(0, self.slots() - (self.reserved_all - (pol["reserved_capacity"] if pol else 0)))

    def _room(self, pol, name) -> bool:
        reach = self._reach(pol)
        if pol is not None and pol["max_concurrent"] is not None:
            reach = min(reach, pol["max_concurrent"])
        return self.held[name] < reach

    def acquire(self, key, cancel=None, deadline=None) -> None:
        pol, name = self._row(key)
        with self.cv:
            while not self._room(pol, name):
                if cancel is not None and cancel.is_set():
                    raise ClientGone(f"the client disconnected while {name} waited for its api_keys limit to free")
                left = deadline - time.monotonic() if deadline is not None else None
                if left is not None and left <= 0:
                    raise QueueWaitExpired(f"the inference queue wait deadline expired while {name} was at its "
                                           "api_keys limit; retry later")
                self.cv.wait(0.25 if left is None else min(0.25, left))
            self.held[name] += 1

    def release(self, key) -> None:
        pol, name = self._row(key)
        with self.cv:
            self.held[name] -= 1
            self.cv.notify_all()

    def snapshot(self) -> dict:
        return {"slots": self.slots(),
                "keys": [{"name": p["name"], "inflight": self.held[p["name"]],
                          "max_concurrent": p["max_concurrent"], "reserved_capacity": p["reserved_capacity"]}
                         for p in self.policies],
                "unlisted": {"inflight": self.held[self.OTHER], "max": self._reach(None)}}


def api_key_limits_of(value, slots: int) -> list[dict]:
    """#5004: parse config "api_keys" into [{"key", "name", "max_concurrent", "reserved_capacity"}]."""
    if value is None or value == "" or value == {}:
        return []
    if not isinstance(value, dict):
        raise ValueError('api_keys must be an object: {"the-key": {"max_concurrent": ..., "reserved_capacity": ...}}')
    out: list[dict[str, Any]] = []
    for i, (key, pol) in enumerate(value.items(), 1):
        key = str(key).strip()
        if not key or key.lower() == "none":
            raise ValueError(f'api_keys entry {i} is not a usable key (empty, or "none")')
        pol = {} if pol is None else pol
        if not isinstance(pol, dict):
            raise ValueError(f"api_keys entry {i} must be an object (or null)")
        unknown = sorted(set(pol) - {"name", "max_concurrent", "reserved_capacity"})
        if unknown:
            raise ValueError(f'api_keys entry {i} says {", ".join(map(repr, unknown))}, '
                             "which is not a limit (the fields are name, max_concurrent, reserved_capacity)")
        name = str(pol.get("name") or f"key {i}").strip() or f"key {i}"
        if name == KeyLimits.OTHER:
            raise ValueError(f'api_keys entry {i} may not be named "{KeyLimits.OTHER}"')
        mc = pol.get("max_concurrent")
        if mc is not None and (isinstance(mc, bool) or not isinstance(mc, int) or mc < 1):
            raise ValueError(f"api_keys entry {i}: max_concurrent must be a whole number of requests, at least 1")
        rc = pol.get("reserved_capacity")
        if rc is None:
            rc = 0
        if isinstance(rc, bool) or not isinstance(rc, int) or rc < 0:
            raise ValueError(f"api_keys entry {i}: reserved_capacity must be a whole number of slots, 0 or more")
        out.append({"key": key, "name": name, "max_concurrent": mc, "reserved_capacity": rc})
    if len({p["name"] for p in out}) != len(out):
        raise ValueError("api_keys: two entries share the same name")
    reserved = sum(p["reserved_capacity"] for p in out)
    if reserved > slots:
        raise ValueError(f"api_keys: reserved_capacity totals {reserved}, more than the {slots} parallel slot(s)")
    if any(slots - (reserved - p["reserved_capacity"]) < 1 for p in out):
        raise ValueError("api_keys: reserved_capacity leaves a key with no slot")
    return out


def origin_allowed(origin: str, host, names, origins=()) -> bool:
    """A browser page's Origin that may use the model without an API key: this server's own page (the Origin is the
    request's own Host), a page on one of the names this server answers to (any port), or an origin the config lists
    (trusted_origins, cors_origins).  Unlike the Host check no IP passes on trust: a page served from any other IP is
    another site.  "null" (a sandboxed frame, a file:// page) does not pass: any site can send it.  An origin of another
    scheme (chrome-extension://, moz-extension://, an Electron app's app://) does: no web site can send one."""
    origin = (origin or "").strip().rstrip("/")
    if origin in origins or "*" in origins:             # cors_origins ["*"]: the config lets every page in
        return True
    scheme, sep, rest = origin.lower().partition("://")
    if not sep or not scheme:
        return False
    if scheme not in ("http", "https"):
        return True
    if host and rest == host.strip().lower():
        return True
    name = host_name(rest)
    return bool(name) and (name in LOOPBACK_NAMES or name.endswith(".localhost") or _name_in(name, names))


def serve(svc: Service, host="127.0.0.1", port=8095) -> ThreadingHTTPServer:
    svc.host_names = host_names_for(host, svc.allowed_hosts, svc.trusted_origins)
    svc.start_telemetry()
    httpd = Server((host, port), make_handler(svc))
    httpd.svc = svc
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


def origins_of(value, key: str, wildcard: bool) -> list[str]:
    """#321: a config's origin list ("https://chat.example.com" or a list of them) - scheme://host[:port], no path;
    "*" only where `wildcard` allows it.  A wrong entry stops the start rather than opening less or more than meant."""
    if value is None or value == "" or value == []:
        return []
    items = [value] if isinstance(value, str) else value
    if not isinstance(items, list) or not all(isinstance(x, str) for x in items):
        raise SystemExit(f"[xestrata] {key}: expected an origin or a list of origins")
    out = []
    for x in items:
        x = x.strip().rstrip("/")
        if x == "*" and wildcard:
            out.append(x)
            continue
        scheme, sep, rest = x.partition("://")
        if scheme not in ("http", "https") or not sep or not rest or "/" in rest or "*" in rest:
            raise SystemExit(f"[xestrata] {key}: {x!r} is not an origin like https://chat.example.com"
                             + ("" if wildcard else " (no wildcards here)"))
        out.append(x)
    return out


SHARED_KEYS = ("sampling_mode", "reasoning_effort", "reasoning_budget_tokens", "temperature", "thinking_temperature",
               "top_p", "top_k", "min_p", "seed", "max_tokens", "refusal_removal",
               "experimental_speed_projection", "script_guard", "context_compress")


def script_guard_name(value) -> str:
    """A script guard setting as /props and /metrics show it: "off", "auto", "ja", or with extra non-default flags."""
    if not isinstance(value, dict):
        return "off"
    parts = [value["lang"]]
    if not value["allow_context"]:
        parts.append("allow_context: false")
    soft = value.get("soft_bias")
    if value["lang"] == script_guard.AUTO:
        if soft is not None:
            parts.append(f"soft_bias: {soft}")
    elif soft is not None and soft != script_guard.default_soft_bias(value["lang"]):
        parts.append(f"soft_bias: {soft}")
    return ", ".join(parts)


def clean_shared_defaults(d) -> dict:
    """The Chat settings other apps get (POST /settings): only known keys, each checked; ValueError names a bad one."""
    if d is None:
        return {}
    if not isinstance(d, dict):
        raise ValueError("defaults must be an object")
    out = {}
    for key, value in d.items():
        if value is None or value == "":
            continue
        if key == "sampling_mode":
            if value not in option_values.SAMPLING_MODES:
                raise ValueError("sampling_mode: auto, card or greedy")
        elif key == "reasoning_effort":
            if value not in ("none", "low", "medium", "high", "xhigh", "max"):
                raise ValueError("reasoning_effort: none, low, medium, high or max")
        elif key in ("temperature", "thinking_temperature"):
            if not sampling.number(value, lo=0, hi=2, require=True):
                raise ValueError(f"{key}: 0..2")
        elif key == "min_p":
            if not sampling.number(value, lo=0, hi=1, require=True):
                raise ValueError("min_p: 0 <= min_p <= 1")
        elif key == "top_p":
            if not sampling.number(value, lo=0, hi=1, lo_open=True, require=True):
                raise ValueError("top_p: 0 < top_p <= 1")
        elif key == "top_k":
            if not sampling.number(value, whole=True, lo=1, hi=64, require=True):
                raise ValueError("top_k: an integer 1..64")
            value = int(value)
        elif key in ("seed", "max_tokens"):
            if not sampling.number(value, whole=True, lo=0, lo_open=True):
                raise ValueError(f"{key}: a positive integer")
            value = int(value)
        elif key == "reasoning_budget_tokens":                 # #123: 0 means no budget, so 0 is allowed here
            if not sampling.number(value, whole=True, lo=0):
                raise ValueError("reasoning_budget_tokens: a whole number of tokens (0: no budget)")
            value = int(value)
        elif key in ("refusal_removal", "experimental_speed_projection"):
            if not isinstance(value, bool):
                raise ValueError(f"{key}: true or false")
        elif key == "script_guard":
            value = script_guard.parse(value)
        elif key == "context_compress":
            value = context_compress.parse(value)
        else:
            raise ValueError(f"unknown setting {key!r}")
        out[key] = float(value) if key in ("temperature", "thinking_temperature", "top_p", "min_p") else value
    return out


def split_joined_args(cfg: dict) -> None:
    """#2267: an engine option written as ONE element of the config's "args" - "--ple-io mmap" or "--ple-io=mmap" -
    reaches the engine as a single argument ("unknown argument: --ple-io mmap"; the usual form is two elements,
    "--ple-io", "mmap").  Recommend, never force: such an element is split into the flag and its value, and said at
    startup.  Only an element that starts with a flag name (--letters-digits-dashes) followed by a space or "=" is
    touched, and never one that sits in the value place of the flag before it."""
    args = cfg.get("args")
    if not isinstance(args, list):
        return
    out: list = []
    changed: list[str] = []
    for a in args:
        m = re.match(r"^(--[A-Za-z0-9][A-Za-z0-9-]*)(?:\s+|=)(\S.*)$", a) if isinstance(a, str) else None
        prev = out[-1] if out else None
        in_value_place = isinstance(prev, str) and re.match(r"^--[A-Za-z0-9][A-Za-z0-9-]*$", prev) is not None
        if m is None or in_value_place:
            out.append(a)
            continue
        out += [m.group(1), m.group(2).strip()]
        changed.append(a)
    if changed:
        cfg["args"] = out
        print("[xestrata] the config's args hold " + ", ".join(repr(c) for c in changed) + " as one element each: "
              'split into the flag and its value (write them as two elements, e.g. "--ple-io", "mmap")', flush=True)


def read_config(path) -> dict:
    """The run config's JSON.  A mistake in it (a missing comma between two args, a trailing comma) is said with its
    place in the file instead of a traceback (#2267: editing "args" by hand is where it happens)."""
    text = Path(path).read_text(encoding="utf-8-sig")   # Notepad adds a BOM
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        raise SystemExit(f"[xestrata] {path} is not valid JSON: {e.msg} at line {e.lineno}, column {e.colno}. Check "
                         'the commas between the entries of "args" (each option and each value is its own quoted '
                         'entry, e.g. "--ple-io", "mmap",) and that no entry is followed by a comma at the end of a '
                         'list.') from None


def api_monitor_of(cfg: dict, flag: bool) -> bool:
    """The request monitor is on unless the config says false; --api-monitor still turns it on."""
    return flag or cfg.get("api_monitor") is not False


def lift_reasoning_effort_arg(cfg: dict) -> None:
    """#1641: "--reasoning-effort high" in a config's "args" is meant for the thinking level, which is not an engine
    option (the engine stopped at the unknown flag).  It is the config's "reasoning_effort" (none, low, medium or high:
    the level for requests that name none), so the flag is taken out of the engine's arguments and becomes that key
    unless the config already has one; said at startup."""
    args = cfg.get("args")
    if not isinstance(args, list):
        return
    out, value, i = [], None, 0
    while i < len(args):
        a = args[i]
        if a == "--reasoning-effort" and i + 1 < len(args):
            value, i = args[i + 1], i + 2
        elif isinstance(a, str) and a.startswith("--reasoning-effort="):
            value, i = a.partition("=")[2], i + 1
        else:
            out.append(a)
            i += 1
    if value is None:
        return
    cfg["args"] = out
    if cfg.get("reasoning_effort") is None:
        cfg["reasoning_effort"] = value
    print("[xestrata] '--reasoning-effort' in the config's args is not an engine option: taken out of them. The "
          "thinking level is the config's 'reasoning_effort' key (outside 'args'); it is used as " +
          f"{cfg['reasoning_effort']!r}", flush=True)


# #1819: llama.cpp clients call the repetition penalty and its window repeat_penalty / repeat_last_n; they are the
# same settings as repetition_penalty / penalty_last_n (the /props answer already reports them under those names)
SAMPLING_ALIASES = {"repeat_penalty": "repetition_penalty", "repeat_last_n": "penalty_last_n"}
CONFIG_SAMPLING_ALIASES = {**SAMPLING_ALIASES, "think_temperature": "thinking_temperature"}


def sampling_defaults_from_config(cfg: dict) -> dict:
    """The run config's optional `sampling` block: defaults for the sampling fields a request leaves out, so
    a plain client gets configured sampling instead of greedy.  Supported: temperature, top_p, top_k, min_p,
    presence_penalty, repetition_penalty (also written repeat_penalty), frequency_penalty, penalty_last_n (also
    repeat_last_n), seed.  The request's own fields
    always win - an explicit temperature=0 still means greedy, a field set to null falls back to the default.
    A bad value refuses to start the server (a typo'd config should not quietly change sampling); unknown keys
    are named at startup and ignored."""
    out = {}
    block = dict(cfg.get("sampling") or {})
    for alias, canon in CONFIG_SAMPLING_ALIASES.items():   # #1819: llama.cpp's names + think_temperature alias
        if block.get(alias) is not None:
            if block.get(canon) is not None:
                raise SystemExit(f"[xestrata] config sampling: both {alias!r} and {canon!r} are set; they are the same "
                                 f"setting, keep one")
            block[canon] = block.pop(alias)
    for key, value in block.items():
        if value is None:
            continue
        if key == "temperature":
            if not sampling.number(value, lo=0):
                raise SystemExit(f"[xestrata] config sampling.temperature={value!r}: expected a number >= 0 "
                                 "(0 = greedy)")
            out[key] = float(value)
        elif key == "top_p":
            if not sampling.number(value, lo=0, hi=1, lo_open=True, require=True):
                raise SystemExit(f"[xestrata] config sampling.top_p={value!r}: expected 0 < top_p <= 1")
            out[key] = float(value)
        elif key == "min_p":
            if not sampling.number(value, lo=0, hi=1, require=True):
                raise SystemExit(f"[xestrata] config sampling.min_p={value!r}: expected 0 <= min_p <= 1")
            out[key] = float(value)
        elif key == "top_k":
            if not sampling.number(value, whole=True, lo=1, hi=64, require=True):
                raise SystemExit(f"[xestrata] config sampling.top_k={value!r}: the sampled path takes an integer 1..64")
            out[key] = int(value)
        elif key == "presence_penalty":
            if not sampling.number(value, lo=0):
                raise SystemExit(f"[xestrata] config sampling.presence_penalty={value!r}: expected a number >= 0")
            out[key] = float(value)
        elif key == "frequency_penalty":
            if not sampling.number(value, lo=0):
                raise SystemExit(f"[xestrata] config sampling.frequency_penalty={value!r}: expected a number >= 0")
            out[key] = float(value)
        elif key == "repetition_penalty":
            if not sampling.number(value, lo=0, lo_open=True):
                raise SystemExit(f"[xestrata] config sampling.repetition_penalty={value!r}: "
                                 "expected a number > 0 (1 = off)")
            out[key] = float(value)
        elif key == "penalty_last_n":
            if not sampling.number(value, whole=True, lo=0):
                raise SystemExit(f"[xestrata] config sampling.penalty_last_n={value!r}: expected a non-negative "
                                 "integer")
            out[key] = int(value)
        elif key == "no_repeat_ngram_size":
            if not sampling.number(value, whole=True, lo=0):
                raise SystemExit(f"[xestrata] config sampling.no_repeat_ngram_size={value!r}: expected a non-negative "
                                 "integer (0 = off, >= 2 = on)")
            out[key] = int(value)
        elif key == "seed":
            if not sampling.number(value, whole=True, lo=0, lo_open=True):
                raise SystemExit(f"[xestrata] config sampling.seed={value!r}: expected a positive integer")
            out[key] = int(value)
        elif key in ("thinking_temperature", "tool_temperature"):
            if not sampling.number(value, lo=0):
                raise SystemExit(f"[xestrata] config sampling.{key}={value!r}: expected a number >= 0")
            out[key] = float(value)
        elif key == "edt":
            if not isinstance(value, bool):
                raise SystemExit(f"[xestrata] config sampling.edt={value!r}: expected true or false")
            out[key] = value
        elif key in ("edt_min", "edt_max"):
            if not sampling.number(value, lo=0, lo_open=True):
                raise SystemExit(f"[xestrata] config sampling.{key}={value!r}: expected a number > 0")
            out[key] = float(value)
        elif key == "edt_kref":
            if not sampling.number(value, lo=1, lo_open=True):
                raise SystemExit(f"[xestrata] config sampling.edt_kref={value!r}: expected a number > 1")
            out[key] = float(value)
        elif key in ("refusal_removal", "experimental_speed_projection"):
            if not isinstance(value, bool):
                raise SystemExit(f"[xestrata] config sampling.{key}={value!r}: expected true or false "
                                 "(the default for requests that leave it out, when the engine has the vector)")
            out[key] = value
        else:
            print(f"[xestrata] config sampling.{key}={value!r}: unknown key, ignored", flush=True)
    return out


def loop_guard_setting(cfg: dict | None, env=None) -> bool:
    """The loop guard (serve/loop_guard.py), on unless XESTRATA_LOOP_GUARD says 0 / off / false / no or the run config
    has "loop_guard": false; the environment, when set, wins over the config."""
    off = ("0", "off", "false", "no", "none")
    env = os.environ if env is None else env
    v = envvars.get("LOOP_GUARD", env=env)
    if v is not None and str(v).strip():
        return str(v).strip().lower() not in off
    v = (cfg or {}).get("loop_guard")
    return str(v).strip().lower() not in off if isinstance(v, str) else v is not False and v != 0


def check_request_sampling(req) -> None:
    """A request's sampling field of the wrong JSON type ("temperature": "0.7", "top_k": 40.0, "seed": true) is a 400
    that names the field, as the same value is through POST /settings or the run config.  Unchecked, the value
    replaced the configured default in run()'s merge and sampling_keys dropped it, so the reply was greedy.  Only
    types are checked: a number (int or float, never bool) for temperature, top_p, min_p and the three penalties; an
    integer (never bool or float) for top_k, penalty_last_n and seed.  Ranges behave as before (a temperature <= 0 is
    greedy, top_k 0 or above 64 is clamped, a seed <= 0 is unset), and an absent or null field is not checked."""
    if isinstance(req, dict):      # #1819: llama.cpp's names; the OpenAI-style field wins when both are sent
        if req.get("repeat_penalty") is not None and req.get("repetition_penalty") is None:
            req["repetition_penalty"] = req["repeat_penalty"]
        if req.get("think_temperature") is not None and req.get("thinking_temperature") is None:
            req["thinking_temperature"] = req["think_temperature"]
        rl = req.get("repeat_last_n")
        if req.get("penalty_last_n") is None and isinstance(rl, int) and not isinstance(rl, bool) and rl > 0:
            req["penalty_last_n"] = rl      # 0 and -1 (off / the whole context) keep the engine's default window
    for key, integer in (("temperature", False), ("thinking_temperature", False), ("tool_temperature", False),
                         ("top_p", False), ("min_p", False), ("presence_penalty", False),
                         ("frequency_penalty", False), ("repetition_penalty", False),
                         ("edt_min", False), ("edt_max", False), ("edt_kref", False),
                         ("top_k", True), ("penalty_last_n", True), ("no_repeat_ngram_size", True), ("seed", True)):
        value = (req or {}).get(key)
        if value is None:
            continue
        if isinstance(value, str) and value.strip():      # some clients send numbers as strings: read and used
            try:
                f = float(value)
                num: float | None = int(f) if integer and f == int(f) else (f if not integer else None)
                if integer and num is None:
                    raise ValueError
                if not integer and re.fullmatch(r"\s*[+-]?\d+\s*", value):
                    num = int(value)
            except (ValueError, OverflowError):
                raise ValueError(f"{key}: {'an integer' if integer else 'a number'}") from None
            if num != num or num in (float("inf"), float("-inf")):
                raise ValueError(f"{key}: {'an integer' if integer else 'a number'}")
            req[key] = value = num
        if not sampling.number(value, integer=integer):
            raise ValueError(f"{key}: {'an integer' if integer else 'a number'}")
    guard = (req or {}).get("loop_guard")          # the loop guard for this request only (serve/loop_guard.py)
    if guard is not None and not isinstance(guard, bool):
        if isinstance(guard, str) and guard.strip().lower() in ("true", "false", "on", "off", "1", "0"):
            req["loop_guard"] = guard.strip().lower() in ("true", "on", "1")
        elif isinstance(guard, int) and guard in (0, 1):
            req["loop_guard"] = bool(guard)
        else:
            raise ValueError("loop_guard: true or false")
    if (req or {}).get("script_guard") is not None:  # the script guard for this request (serve/script_guard.py)
        req["script_guard"] = script_guard.parse(req["script_guard"])
    if (req or {}).get("context_compress") is not None:
        req["context_compress"] = context_compress.parse(req["context_compress"])
    edt_v = (req or {}).get("edt")
    if edt_v is not None and not isinstance(edt_v, bool):
        if isinstance(edt_v, str) and edt_v.strip().lower() in ("true", "false", "on", "off", "1", "0"):
            req["edt"] = edt_v.strip().lower() in ("true", "on", "1")
        elif isinstance(edt_v, int) and edt_v in (0, 1):
            req["edt"] = bool(edt_v)
        else:
            raise ValueError("edt: true or false")
    sm_v = (req or {}).get("sampling_mode")
    if sm_v is not None and sm_v not in option_values.SAMPLING_MODES:
        raise ValueError("sampling_mode: auto, card or greedy")


def start_replicas(cfg: dict, groups: list[list[str]], exe: str, effort_end: list[str], lazy: bool):
    """Opt-in data-parallel replicas (serve/replicas.py, upstream 8d276c19): one StrataEngine per card group, each with
    its own cards, log and CPU cores; the ReplicaEngine in front spreads the requests.  On Linux the replicas share one
    expert arena in RAM (upstream 3ccfd5aed, 378200894; "replica_shared_arena": false gives each its own copy), as
    split serving's engines do: the first replica fills it, the others start after it and map what it filled."""
    from serve import gpu_select
    from serve import replicas as rp
    from serve import split as sp
    n = len(groups)
    cpus = rp.cpu_sets(n, cfg.get("replica_cpus") is not False)
    arena, arena_fd, arena_note = sp.arena_path(cfg, {"shared_arena": cfg.get("replica_shared_arena", True)})
    print(f"[xestrata] {n} replicas on the cards {' | '.join(','.join(g) for g in groups)}"
          f"{' (own CPU cores each)' if cpus else ''}: requests go to the least busy one, "
          f"a conversation back to its own; {arena_note}",
          flush=True)
    engines: list = [None] * n
    errors: list = []

    def one(i: int):
        rc = rp.replica_cfg(cfg, i, groups[i])
        if arena:
            rc["args"] = list(rc.get("args") or []) + ["--shared-expert-arena", arena]
        try:
            env = child_env(rc)
            # #68: a selector inherited from the server can hide this replica's card; scope() drops the filters and
            # picks the card by PCI.  A selector the config names is the operator's choice, so it stays.  A group of
            # two or more cards is a layer split: one selector would hide the others from --split-device.
            if len(groups[i]) == 1 and not any(k in (rc.get("env") or {}) for k in gpu_select.FILTERS):
                env = gpu_select.scope(exe, env, groups[i][0])
            envvars.put(env, "GPU_PCI", rc["gpu_pci"])       # its own card, whatever the server's environment names
            engines[i] = StrataEngine(exe, engine_args(rc) + effort_end, cwd=rc.get("cwd"), log=rc.get("log"),
                                      env=env, lazy=lazy, cpus=cpus[i] if cpus else None,
                                      fds=(arena_fd,) if arena_fd is not None else ())
        except BaseException as e:        # noqa: BLE001
            errors.append((i, e))
    rc0 = rp.replica_cfg(cfg, 0, groups[0])
    warn_budget_over_ram(engine_args(rc0) if "args" in rc0 else [])
    if envvars.get("REPLICA_START", "") == "serial":
        for i in range(n):
            one(i)
    else:
        rest = range(n)
        if arena:                         # the arena filled once: the first replica, then the others beside each other
            one(0)
            rest = range(1, n) if not errors else range(0)
        ts = [threading.Thread(target=one, args=(i,)) for i in rest]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
    if errors:
        for e in engines:
            if e is not None:
                try:
                    e.close()
                except Exception:        # noqa: BLE001
                    pass
        if arena_fd is not None:
            os.close(arena_fd)
        i, e = errors[0]
        raise SystemExit(f"[xestrata] replica {i} did not start: {e}")
    load = int(cfg.get("replica_load_tokens") or rp.LOAD_TOKENS)
    return rp.ReplicaEngine(engines, load_tokens=load)


class KeptArena:
    """The one engine's expert arena in memory the server holds, when image jobs may unload the engine: started again
    after the image, it maps the arena instead of reading the experts from the model files (the SSD, when the page
    cache has let them go).  On Linux a memory file (--shared-expert-arena /proc/self/fd/N, as split.arena_path makes
    it), on Windows a page-file-backed section (section:<name>, SEC_RESERVE and as large as the RAM: the engine commits
    its arena in it).  Before such an unload, when the image needs the RAM, the engine marks its coldest experts
    dropped (arena_drop); once it has ended their pages are given back here - punched out of the file, or reset in the
    section (MEM_RESET: the system takes them without writing them to the page file) - and the next start reads those
    alone.  An unload for any other reason gives the whole arena back (a new, empty one in its place)."""

    PUNCH = 0x02 | 0x01                              # FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE
    PAGE = 4096

    def __init__(self, fd: int | None = None):
        self.fd = fd
        self.handle: int | None = None               # Windows: the section
        self.name = ""
        if fd is None:
            self.name = f"Local\\xestrata-arena-{os.getpid()}-{os.urandom(4).hex()}"
            self.handle = self._section()
            self.path = f"section:{self.name}"
        else:
            self.path = f"/proc/self/fd/{fd}"
        self.pending: str | None = None              # arena_drop's ranges file, given back after the unload

    @staticmethod
    def _k32():
        import ctypes
        from ctypes import wintypes
        k = ctypes.WinDLL("kernel32", use_last_error=True)        # type: ignore[attr-defined]
        k.CreateFileMappingW.restype = wintypes.HANDLE
        k.CreateFileMappingW.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD,
                                         wintypes.DWORD, wintypes.LPCWSTR]
        k.MapViewOfFile.restype = ctypes.c_void_p
        k.MapViewOfFile.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, ctypes.c_size_t]
        k.UnmapViewOfFile.argtypes = [ctypes.c_void_p]
        k.VirtualAlloc.restype = ctypes.c_void_p
        k.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD, wintypes.DWORD]
        k.CloseHandle.argtypes = [wintypes.HANDLE]
        return k

    def _section(self) -> int:
        """A new page-file-backed section of the RAM's size, reserved (committed by the engine's view as it fills)."""
        import ctypes
        import psutil
        size = psutil.virtual_memory().total
        h = self._k32().CreateFileMappingW(ctypes.c_void_p(-1).value, None, 0x04 | 0x4000000,   # PAGE_READWRITE |
                                           size >> 32, size & 0xFFFFFFFF, self.name)          # SEC_RESERVE
        if not h:
            raise OSError(ctypes.get_last_error(), "CreateFileMappingW")    # type: ignore[attr-defined]
        return h

    def after_unload(self, keep: bool) -> None:
        pending, self.pending = self.pending, None
        if not keep:
            self.reset()
        elif pending:
            try:
                n = self.punch(pending)
                print(f"[xestrata] expert arena: {n / 2 ** 30:.2f} GiB of the coldest experts given back to the RAM "
                      "(the next start reads them again)", flush=True)
            except OSError as e:
                print(f"[xestrata] expert arena: the dropped experts could not be given back ({e}); the whole arena "
                      "goes", flush=True)
                self.reset()
        with contextlib.suppress(OSError):
            if pending:
                os.unlink(pending)

    def punch(self, ranges_file: str) -> int:
        """The ranges ("offset bytes" lines) given back -> their bytes.  In a section only the whole pages inside each
        range can be reset (the page at each end stays, a few KiB an expert)."""
        import ctypes
        with open(ranges_file, encoding="ascii") as f:
            ranges = [tuple(int(x) for x in line.split()) for line in f if line.strip()]
        if self.fd is not None:
            libc = ctypes.CDLL(None, use_errno=True)
            libc.fallocate.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_long, ctypes.c_long]
            for off, n in ranges:
                if libc.fallocate(self.fd, self.PUNCH, off, n) != 0:
                    raise OSError(ctypes.get_errno(), os.strerror(ctypes.get_errno()))
            return sum(n for _, n in ranges)
        k = self._k32()
        view = k.MapViewOfFile(self.handle, 0xF001F, 0, 0, 0)       # FILE_MAP_ALL_ACCESS, the whole section
        if not view:
            raise OSError(ctypes.get_last_error(), "MapViewOfFile")         # type: ignore[attr-defined]
        total = 0
        try:
            for off, n in ranges:
                a, e = -(-off // self.PAGE) * self.PAGE, (off + n) // self.PAGE * self.PAGE
                if e > a:
                    if not k.VirtualAlloc(view + a, e - a, 0x80000, 0x04):   # MEM_RESET, PAGE_READWRITE
                        raise OSError(ctypes.get_last_error(), "VirtualAlloc MEM_RESET")   # type: ignore[attr-defined]
                    total += e - a
        finally:
            k.UnmapViewOfFile(view)
        return total

    def reset(self) -> None:
        """A new, empty arena under the same name (the engine's argument stays valid); the old one's RAM goes with it:
        a memory file at the same descriptor, or the section closed and made again."""
        if self.fd is None:
            self._k32().CloseHandle(self.handle)
            self.handle = self._section()
            return
        new = os.memfd_create("xestrata-arena")
        os.dup2(new, self.fd, inheritable=False)
        os.close(new)


def kept_arena(cfg: dict, args: list[str]) -> tuple[KeptArena | None, str]:
    """The one engine's KeptArena, or None and why not: only with image generation on the text model's card (an image
    job may unload it), not with a layer split or an engine that reads its experts from the files or keeps part of
    them in RAM, nor when the "images" section says "keep_arena": false."""
    from serve import split as sp
    images = cfg.get("images")
    if not isinstance(images, dict):
        return None, ""
    if images.get("keep_arena") is False:
        return None, "the experts are read again after an image job (\"keep_arena\": false)"
    if cfg.get("split_pci"):                         # a shared mapping is not moved into host USM for the PCIe share
        return None, "the experts are read again after an image job (a layer split)"
    tier = next((f for f in ("--mmap-experts", "--resident-experts", "--resident-budget-gib", "--shared-expert-arena")
                 if f in args), None)
    if tier:
        return None, f"the experts are read again after an image job ({tier})"
    said = "the experts stay in RAM across an image job that unloads the model (a shared arena)"
    if os.name == "nt":
        try:
            return KeptArena(), said
        except (OSError, ImportError) as e:
            return None, f"the experts are read again after an image job: no section for them ({e})"
    path, fd, note = sp.arena_path({"args": args}, {"shared_arena": True})
    if fd is None:
        return None, f"the experts are read again after an image job: {note}"
    return KeptArena(fd), said


def start_split(cfg: dict, spec: dict, exe: str, effort_end: list[str], lazy: bool):
    """Opt-in split serving (serve/split.py, upstream 690172c46): a prefill engine and a decode engine, one card each,
    the same model and the same session settings.  Started one after the other, so a shared expert arena is filled
    once; the SplitEngine in front hands a long prompt from the first to the second."""
    from serve import split as sp
    sp.check_cfg(cfg, spec)
    arena, arena_fd, arena_note = sp.arena_path(cfg, spec)
    work = sp.session_dir(spec)
    print(f"[xestrata] split serving: the prompt is read on card {spec['prefill_gpu']}, the answer is made on card "
          f"{spec['decode_gpu']} (prompts with {spec['min_prompt_tokens']}+ new tokens are handed over); {arena_note}",
          flush=True)
    engines = {}
    try:
        for role in ("prefill", "decode"):
            rc = sp.role_cfg(cfg, spec, role)
            if arena:
                rc["args"] = list(rc["args"]) + ["--shared-expert-arena", arena]
            if role == "prefill":
                warn_budget_over_ram(engine_args(rc) if "args" in rc else [])
            env = child_env(rc)
            envvars.put(env, "GPU_PCI", rc["gpu_pci"])       # its own card, whatever the server's environment names
            engines[role] = StrataEngine(exe, engine_args(rc) + effort_end, cwd=rc.get("cwd"), log=rc.get("log"),
                                         env=env, lazy=lazy, fds=(arena_fd,) if arena_fd is not None else ())
    except BaseException:
        for e in engines.values():
            try:
                e.close()
            except Exception:        # noqa: BLE001
                pass
        shutil.rmtree(work, ignore_errors=True)
        if arena_fd is not None:
            os.close(arena_fd)
        raise
    return sp.SplitEngine(engines["prefill"], engines["decode"], min_tokens=spec["min_prompt_tokens"], work_dir=work,
                          arena_fd=arena_fd)


# The sampling each model card recommends ("Best Practices"), used when neither the request, the Chat settings nor the
# run config's `sampling` block says otherwise.  Greedy is only for a request or config that asks for temperature 0.
# min_p 0, repetition_penalty 1 and presence_penalty 0 are the engine's own "off", so they are not listed.
MODEL_CARD_SAMPLING = {
    # Qwen3.8-Flash-Next (and Gyro, the same base model)
    "qwen4exp": {"thinking": {"temperature": 1.0, "top_p": 0.95, "top_k": 20},
                 "instruct": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}},
    # Qwen3.6-35B-A3B and Qwen3.5-9B: the general-task sets (the cards' precise-coding set is temperature 0.6,
    # presence_penalty 0)
    "qwen35moe": {"thinking": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5},
                  "instruct": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}},
    # HauhauCS's Qwen3.5-9B Uncensored Aggressive: its card's two sets
    "hauhaucs": {"thinking": {"temperature": 0.6, "top_p": 0.95, "top_k": 20},
                 "instruct": {"temperature": 0.7, "top_p": 0.8, "top_k": 20}},
    # Ornith-1.5: the card's set for general tasks (its benchmarks ran at temperature 1.0)
    "ornith": {"thinking": {"temperature": 0.6, "top_p": 0.95, "top_k": 20},
               "instruct": {"temperature": 0.6, "top_p": 0.95, "top_k": 20}},
    # dealignai's Ornith-1.5 (CRACK): its card's one set, with or without thinking
    "dealignai": {"thinking": {"temperature": 1.0, "top_p": 0.95, "top_k": 20},
                  "instruct": {"temperature": 1.0, "top_p": 0.95, "top_k": 20}},
    # GLM-5.3-Flash: its generation_config.json
    "glm5": {"thinking": {"temperature": 1.0, "top_p": 0.95}, "instruct": {"temperature": 1.0, "top_p": 0.95}},
    # GigaChat 4 37B-A4B: its model card's Instant and Reasoning sampling
    "gigachat4": {"thinking": {"temperature": 1.0, "top_p": 0.95}, "instruct": {"temperature": 1.0, "top_p": 0.95}},
    # Inkling-2-Mini (#7092, upstream 09d8afb1ab): generation_config.json specifies temperature 1.0
    "inkling2_loop": {"thinking": {"temperature": 1.0}, "instruct": {"temperature": 1.0}},
    "inkling2": {"thinking": {"temperature": 1.0}, "instruct": {"temperature": 1.0}},
    "inkling2_loop_text": {"thinking": {"temperature": 1.0}, "instruct": {"temperature": 1.0}},
    # ERNIE 5.5 Flash Preview: generation_config.json (do_sample=true, temperature=1.0, top_p=0.95)
    "ernie5_5_moe": {"thinking": {"temperature": 1.0, "top_p": 0.95},
                     "instruct": {"temperature": 1.0, "top_p": 0.95}},
    # Suzume-1Bv0: model card recommended sampling
    # (temperature=0.55, top_p=0.9, repetition_penalty=1.18, no_repeat_ngram_size=3)
    "suzume": {"thinking": {"temperature": 0.55, "top_p": 0.9, "repetition_penalty": 1.18, "no_repeat_ngram_size": 3},
               "instruct": {"temperature": 0.55, "top_p": 0.9, "repetition_penalty": 1.18, "no_repeat_ngram_size": 3}},
}


# #7070 (upstream 1e5070f739): families whose MTP drafts require greedy requests
GREEDY_FOR_DRAFTS = ("qwen35moe",)


def card_family(cfg: dict) -> str | None:
    """Which MODEL_CARD_SAMPLING set a config's model takes: Qwen3.8-Flash-Next and its variants (Swift, Gyro: upstream
    gives every qwen4exp file the set, "qwen4exp"), Qwen3.6-35B-A3B and Qwen3.5-9B ("qwen35moe"), HauhauCS's Qwen3.5-9B
    ("hauhaucs"), Ornith-1.5 ("ornith"), dealignai's Ornith-1.5 ("dealignai"), GLM-5.3-Flash ("glm5"),
    Inkling-2-Mini ("inkling2_loop"); None for llm-jp (its card names no sampling), which stays greedy unless the
    request or the config's `sampling` block says otherwise.  By the model's name (setup's served_name, or its name
    before 2026-11-09), as the architecture alone does not tell Qwen3.6 from Ornith."""
    if ernie5_5_kind.is_ernie5_5(cfg):
        return ernie5_5_kind.ARCH
    if inkling_kind.is_inkling(cfg):
        return "inkling2_loop"
    name = str(cfg.get("model_name") or "qwen3.8-flash-next").lower()
    if "ernie" in name:
        return ernie5_5_kind.ARCH
    if "inkling" in name:
        return "inkling2_loop"
    if name.startswith(("qwen3.8", "qwen4", "swift")) or "gyro" in name:
        return "qwen4exp"
    if name.startswith("qwen3.5") and ("uncensored" in name or "-hauhaucs-" in name):
        return "hauhaucs"
    if name.startswith(("qwen3.6", "qwen3.5")):
        return "qwen35moe"
    if name.startswith("ornith") and ("uncensored" in name or "-dealignai-" in name):
        return "dealignai"
    if name.startswith("ornith"):
        return "ornith"
    if name.startswith("glm"):
        return "glm5"
    if name.startswith("gigachat"):
        return "gigachat4"
    if name.startswith("suzume"):
        return "suzume"
    return None


# 台帳 0791（upstream d7ce708baf、issue #69）: greedy の要求にカードのペナルティを送らない
CARD_PENALTIES = ("presence_penalty", "frequency_penalty", "repetition_penalty", "no_repeat_ngram_size")


def model_card_sampling(arch, thinking, greedy: bool = False) -> dict:
    """The model card's sampling for the family `arch` and the thinking state ({} for an unknown or unset family).
    `greedy`: drop the card's penalties, which make the engine sample (and stop the greedy-only MTP drafts)."""
    sets = MODEL_CARD_SAMPLING.get(arch) if arch else None
    card = dict(sets["thinking" if thinking else "instruct"]) if sets else {}
    if greedy:
        for k in CARD_PENALTIES:
            card.pop(k, None)
    return card


DEFAULT_EDT_KREF = 8.0


def auto_base_sampling(arch: str | None, thinking: bool, *, greedy: bool = False,
                       custom_base_temp: float | None = None,
                       edt_kref: float = DEFAULT_EDT_KREF) -> dict[str, Any]:
    """Phase-linked + fixed-reference EDT defaults for `sampling_mode == 'auto'`."""
    if greedy:
        return {}
    sets = MODEL_CARD_SAMPLING.get(arch) if arch else None
    if sets:
        card_t = sets["thinking"]
        card_cur = sets["thinking" if thinking else "instruct"]
        t_base = float(card_t.get("temperature", card_cur.get("temperature", 1.0)))
    elif custom_base_temp is not None and custom_base_temp > 0.0:
        card_t = {}
        card_cur = {}
        t_base = float(custom_base_temp)
    else:
        return {}
    if t_base <= 0.0:
        return {}
    out: dict[str, Any] = {
        "temperature": round(0.60 * t_base, 6),
        "top_p": 1.0,
        "top_k": 64,
        "min_p": 0.05,
        "thinking_temperature": round(0.90 * t_base, 6),
        "tool_temperature": round(0.25 * t_base, 6),
        "edt": True,
        "edt_min": round(0.30 * t_base, 6),
        "edt_max": round(0.80 * t_base, 6),
        "edt_kref": float(edt_kref),
    }
    think_pp = card_t.get("presence_penalty")
    if isinstance(think_pp, (int, float)) and not isinstance(think_pp, bool) and float(think_pp) > 0.0:
        out["think_penalty_present"] = float(think_pp)
    if arch == "suzume":
        for k in ("repetition_penalty", "no_repeat_ngram_size"):
            if k in card_cur:
                out[k] = card_cur[k]
    return out


def custom_gguf_base_temp(cfg: dict) -> float | None:
    """For custom external `--gguf` configs with no MODEL_CARD_SAMPLING entry (excluding known greedy families such as
    llm-jp), read sibling `generation_config.json` temperature if positive, else default to 1.0."""
    if card_family(cfg) is not None:
        return None
    name = str(cfg.get("model_name") or "").lower()
    if "llm-jp" in name or "llmjp" in name:
        return None
    gguf = cfg.get("gguf")
    if not isinstance(gguf, str) or not gguf.strip():
        eargs = [str(x) for x in cfg.get("args", [])]
        gguf = eargs[eargs.index("--gguf") + 1] if "--gguf" in eargs[:-1] else None
    if not isinstance(gguf, str) or not gguf.strip():
        return None
    base_dir = Path(os.path.abspath(os.path.join(cfg.get("cwd") or ".", gguf))).parent
    gcfg = base_dir / "generation_config.json"
    if gcfg.is_file():
        try:
            data = json.loads(gcfg.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                if data.get("do_sample") is False:
                    return None
                t = data.get("temperature")
                if isinstance(t, (int, float)) and not isinstance(t, bool) and float(t) > 0.0:
                    return float(t)
        except (OSError, ValueError):
            pass
    return 1.0


def effective_sampling_mode(cfg: dict, user_settings: dict | None = None) -> str:
    """Resolve startup `sampling_mode` (model config > global settings.json > 'auto')."""
    raw = runconfig.effective(cfg, user_settings or {}, "sampling_mode")
    if raw is None or raw == "":
        return option_values.SAMPLING_AUTO
    if raw not in option_values.SAMPLING_MODES:
        raise SystemExit(f'[xestrata] config "sampling_mode" must be one of {list(option_values.SAMPLING_MODES)}, '
                         f"not {raw!r}")
    return str(raw)


SAMPLING_KEYS = ("temperature", "thinking_temperature", "think_temperature", "tool_temperature",
                 "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty",
                 "repetition_penalty", "no_repeat_ngram_size", "edt")


def request_asks_sampling(*layers) -> bool:
    """A layer (request, shared settings, config) names any sampling or penalty setting (upstream d353539037)."""
    return any(isinstance(layer, dict) and any(layer.get(k) is not None for k in SAMPLING_KEYS) for layer in layers)


def asks_greedy(*layers) -> bool:
    """The first layer that sets a temperature (request, shared settings, config) says 0: greedy was asked for."""
    for layer in layers:
        t = (layer or {}).get("temperature")
        if t is not None:
            return isinstance(t, (int, float)) and not isinstance(t, bool) and float(t) <= 0.0
    return False


def undeclared_tool_calls_setting(cfg: dict) -> str:
    """#4622: the config's "undeclared_tool_calls": "text" (the default, when the config does not name it) keeps a
    well-formed call of a tool the request did not declare as the text the model wrote, with
    strata_rejected_tool_calls beside it; "call" returns it as a tool call, for a client that has its own policy for
    unknown names (it answers the model with the tool names it has).  Anything else stops the start."""
    mode = cfg.get("undeclared_tool_calls")
    if mode is None:                 # the environment names it too (XESTRATA_UNDECLARED_TOOL_CALLS); the config wins
        mode = envvars.get("UNDECLARED_TOOL_CALLS") or "text"
    if mode not in ("text", "call"):
        raise SystemExit(f"[xestrata] config \"undeclared_tool_calls\" must be \"text\" or \"call\", not {mode!r}")
    return mode


def tool_call_recovery_setting(cfg: dict) -> bool:
    """The config's "tool_call_recovery" (see OutputParser's recover): on when the config does not name it,
    "tool_call_recovery": false turns it off.  Anything but true or false stops the start."""
    recovery = cfg.get("tool_call_recovery", True)
    if not isinstance(recovery, bool):
        raise SystemExit(f"[xestrata] config \"tool_call_recovery\" must be true or false, not {recovery!r}")
    return recovery


def _stdin_is_pipe() -> bool:
    """True when stdin is a live pipe (not a tty, /dev/null, NUL or a regular file)."""
    stdin = sys.stdin
    if stdin is None or stdin.closed:
        return False
    try:
        fd = stdin.fileno()
    except (AttributeError, OSError, ValueError):
        return False
    if sys.platform == "win32":
        try:
            import ctypes
            import msvcrt
            handle = msvcrt.get_osfhandle(fd)
            return int(ctypes.windll.kernel32.GetFileType(ctypes.c_void_p(handle))) == 3   # FILE_TYPE_PIPE
        except (OSError, ValueError, AttributeError):
            return False
    try:
        return stat.S_ISFIFO(os.fstat(fd).st_mode)
    except OSError:
        return False


def _start_stdin_eof_watcher(on_eof: Callable[[], None]) -> bool:
    """Watch redirected stdin for EOF when launched by the GUI (XESTRATA_STOP_ON_STDIN_EOF=1).

    Only armed when the launcher opts in AND stdin is a real pipe, so CLI runs, systemd services and
    backgrounded servers (such as setup.py warm_up with stdin=DEVNULL) are never affected.
    """
    if (envvars.get("STOP_ON_STDIN_EOF") or "").strip() != "1" or not _stdin_is_pipe():
        return False
    try:
        fd = sys.stdin.fileno()
    except (AttributeError, OSError, ValueError):
        return False

    def watch() -> None:
        while True:
            try:
                chunk = os.read(fd, 1024)
            except OSError:
                break
            if not chunk:
                break
        on_eof()

    threading.Thread(target=watch, daemon=True, name="stdin-eof-watch").start()
    return True


def _force_kill_engines(engine: Any, vision: Any) -> None:
    """Immediate kill fallback when the user interrupts graceful shutdown a second time."""
    targets = [engine, vision]
    for sub in getattr(engine, "engines", None) or ():
        targets.append(sub)
    for attr in ("prefill", "decode"):
        sub = getattr(engine, attr, None)
        if sub is not None:
            targets.append(sub)
    for item in targets:
        proc = getattr(item, "proc", None)
        if proc is not None:
            with contextlib.suppress(OSError):
                proc.kill()


def _shutdown_resources(state: dict[str, Any], *, shutdown_images: bool = False) -> None:
    """Drain the HTTP server and cleanly close every child engine (text, vision, translation, image, MCP)."""
    svc = state.get("svc")
    httpd = state.get("httpd")
    engine = state.get("engine")
    vision = state.get("vision")
    hub = state.get("hub")
    if not any((svc, httpd, engine, vision, hub)):
        return
    print("\n[xestrata] stopping (Ctrl+C again to end the engine at once) ...", flush=True)
    if svc is not None:
        svc.begin_drain()                   # 台帳 0589: refuse new requests while the engine is closing
    images_closer: Callable[[], Any] | None = None
    if svc is not None and svc.images is not None:
        images_closer = (lambda: svc.images.close(shutdown=True)) if shutdown_images else svc.images.close
    closers: list[Callable[[], Any] | None] = [
        httpd.shutdown if httpd is not None else None,
        httpd.server_close if httpd is not None else None,
        getattr(engine, "close", None) if engine is not None else None,
        vision.shutdown if vision is not None else None,
        svc.translation.close if svc is not None and svc.translation is not None else None,
        svc.lora_jobs.close if svc is not None and svc.lora_jobs is not None else None,
        images_closer,
        hub.close if hub is not None and getattr(svc, "mcp", None) is not None else None,
    ]
    for close in filter(None, closers):
        try:
            close()
        except KeyboardInterrupt:           # a second Ctrl+C: don't wait for the engine to free its memory
            _force_kill_engines(engine, vision)
        except Exception as e:              # noqa: BLE001 - keep closing the remaining children
            print(f"[xestrata] warning while stopping: {e}", flush=True)
    try:
        from serve import lifeline
        lifeline.reap()
    except Exception as e:                  # noqa: BLE001 - never block the exit
        print(f"[xestrata] warning while reaping children: {e}", flush=True)
    if engine is not None:
        try:
            from serve import cache_drop
            cache_drop.drop_after_exit(engine)   # opt-in (XESTRATA_DROP_CACHE_ON_EXIT=1), default unchanged
        except Exception as e:              # noqa: BLE001 - never block the exit
            print(f"[xestrata] could not release the model files' cache: {e}", flush=True)
    print("[xestrata] stopped", flush=True)


def main() -> int:
    """The server.  Its console output goes through a bounded queue (serve/nonblocking_out.py, upstream b776e1cd0): a
    console that stops taking output must not hold a request's turn, a cancel or an admission.
    XESTRATA_BLOCKING_CONSOLE=1 turns it off (testers)."""
    if envvars.get("BLOCKING_CONSOLE") == "1":
        return _main()
    from serve.nonblocking_out import decoupled_console
    with decoupled_console():
        return _main()


def _main() -> int:
    # #96: docker stop sends SIGTERM, which Python ignores by default, so the container's PID 1 would be killed after
    # the grace period with the engine still running. SIGTERM takes Ctrl+C's path below (QUIT to the engine).
    # SIGHUP (the terminal closed) ended Python without that path, so it is taken as well (not on Windows).
    # SIGINT keeps Python's own handler, so Ctrl+C and a second Ctrl+C work as before.
    # Register before loading vision/engine so a Stop/SIGTERM during startup also tears them down cleanly.
    state: dict[str, Any] = {"engine": None, "vision": None, "svc": None, "httpd": None, "hub": None}
    stop_requested = threading.Event()
    from_launcher = threading.Event()

    def on_sigterm(signum, frame):
        if stop_requested.is_set():
            return
        stop_requested.set()
        raise KeyboardInterrupt

    def on_stdin_eof() -> None:
        from_launcher.set()
        if stop_requested.is_set():
            return
        stop_requested.set()
        _thread.interrupt_main()

    for sig in (signal.SIGTERM, getattr(signal, "SIGHUP", None)):
        try:
            if sig is not None:
                signal.signal(sig, on_sigterm)
        except (ValueError, OSError, AttributeError):     # not the main thread
            pass
    _start_stdin_eof_watcher(on_stdin_eof)
    cleaned = False
    try:
        return _run_main(state, stop_requested)
    except KeyboardInterrupt:
        stop_requested.set()
        cleaned = True
        _shutdown_resources(state, shutdown_images=from_launcher.is_set())
        return 0
    finally:
        if not cleaned and any(state.values()):
            _shutdown_resources(state, shutdown_images=from_launcher.is_set())


def _run_main(state: dict[str, Any], stop_requested: threading.Event) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", choices=["mock", "xestrata", "strata"], default="mock")   # strata: upstream's name
    ap.add_argument("--config", help="xestrata engine config (JSON: exe, args, cwd, tokenizer, model_name), "
                                     "written by setup.py")
    ap.add_argument("--host", default=None,
                    help="the address to listen on: 127.0.0.1 = this PC only (the default), "
                         "0.0.0.0 = also other devices on your network, :: = all IPv6 interfaces (set an API key); "
                         "also \"host\" in the config")
    ap.add_argument("--script", action="append",
                    help="the mock engine's answer (default: a short greeting); given more than once, requests get "
                         "them in turn and the last one repeats")
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--gpu", help="the GPU to run on, as nvidia-smi numbers them, or several for a layer split "
                                  "(\"0,2\"; also \"gpu\" in the config)")
    ap.add_argument("--tokenizer", default=str(ROOT / "pack/full/tokenizer"),
                    help="pack tokenizer directory (falls back to a byte tokenizer if absent)")
    ap.add_argument("--open", action="store_true", help="open the local page in the browser once the model is ready")
    ap.add_argument("--fit-max-tokens", action="store_true",
                    help="clamp max_tokens to the remaining context instead of rejecting the request "
                         "(the default; kept so older scripts keep working)")
    ap.add_argument("--no-fit-max-tokens", action="store_true",
                    help="answer 400 when prompt + max_tokens does not fit the context, like llama.cpp "
                         "(also \"fit_max_tokens\": false in the config). A prompt that alone does not fit is "
                         "always 400")
    ap.add_argument("--api-key", default=envvars.get("API_KEY", ""),
                    help="require this key on /v1/* (Authorization: Bearer ... or x-api-key); also $XESTRATA_API_KEY. "
                         "Several keys: separate them with commas (key1,key2), as llama.cpp does")
    ap.add_argument("--no-api-key", action="store_true",
                    help="serve on the network without an API key on purpose (anyone who can reach the port can use "
                         "the model; also \"api_key\": \"none\" in the config): no warning about an empty key")
    ap.add_argument("--mcp-config", help="a JSON file with MCP servers in Claude Desktop's format ({\"mcpServers\": "
                                         "{...}}); the web app's chat can use their tools (also \"mcp_servers\" in "
                                         "the config)")
    ap.add_argument("--lazy", action="store_true",
                    help="start the API unloaded (the engine and the vision encoder start with the first request)")
    ap.add_argument("--api-monitor", action="store_true",
                    help="the API request monitor at /api-monitor: keeps the last 100 requests' prompts and answers in "
                         "memory (on by default; \"api_monitor\": false in the config turns it off)")
    ap.add_argument("--debug-chat-log", action="store_true",
                    help="write every chat request's prompt, tool rounds, answer and pictures, and the web page's "
                         "chats, to the state folder's debug-chat-log/ (also \"debug_chat_log\": true in the config "
                         "or the settings; off by default)")
    ap.add_argument("--reasoning-no-reopen", action="store_true",
                    help="after a thinking-budget wrap-up, ban the template's single-token thinking opener via "
                         "logit_bias on later passes of that reply (also \"reasoning_no_reopen\": true in the config "
                         "or XESTRATA_REASONING_NO_REOPEN=1; off by default)")
    ap.add_argument("--thinking-max-codeblocks", type=int, default=None, metavar="N",
                    help="close thinking once it completes N fenced code blocks (```); 0 turns it off "
                         "(also \"thinking_max_codeblocks\" in the config; default: 0)")
    ap.add_argument("--image-dir", action="append", default=[], metavar="DIR",
                    help="directory remote clients may read image/document paths from (repeatable; also "
                         "\"image_dirs\" in the config)")
    ap.add_argument("--image-url-host", action="append", default=[], metavar="HOST[:PORT]",
                    help="host[:port] remote clients may fetch image/document URLs from (repeatable, no wildcards; "
                         "also \"image_url_hosts\" in the config)")
    ap.add_argument("--image-remote-only", action="store_true",
                    help="treat every client as remote for image/document source access (use behind local forwarders "
                         "such as nginx, ssh -L, or LiteLLM; also \"image_remote_only\": true in the config)")
    ap.add_argument("--totals-file", default=None, metavar="FILE",
                    help="JSON file for persisting lifetime /metrics totals across restarts (default: "
                         "<config>.totals.json when --config is given; \"none\" or \"off\" disables)")
    ap.add_argument("--idle-unload", type=float, default=None, metavar="SECONDS",
                    help="unload the model after this many seconds without requests, so other programs (games, other "
                         "model servers) can use the VRAM; the next request loads it again (also \"idle_unload_s\" "
                         "in the config; default: never)")
    ap.add_argument("--keepwarm", type=float, default=None, metavar="SECONDS",
                    help="send a 1-token internal probe after this many idle seconds so the GPU keeps VRAM resident "
                         "(also \"keepwarm\" in the config: true = 25 s, or a number of seconds; default: off)")
    ap.add_argument("--prevent-sleep", action="store_true",
                    help="keep Windows awake while a request runs (also \"prevent_sleep\": true in the config; "
                         "Windows only)")
    ap.add_argument("--idle-sleep", type=float, default=None, metavar="SECONDS",
                    help="put the model into level-1 deep sleep after this many seconds without requests so VRAM is "
                         "freed without reloading weights (also \"idle_sleep_s\" in the config; default: off)")
    ap.add_argument("--min-free-vram-mib", type=int, default=None,
                    help="load an unloaded model only when this much VRAM is free, else answer 503 (also "
                         "\"min_free_vram_mib\" in the config; default: always load)")
    ap.add_argument("--before-load", help="a command run before the model is loaded again (e.g. to unload another "
                                          "server's model; also \"before_load\" in the config, a string or a list)")
    ap.add_argument("--slot-save-path", default=None, metavar="DIR",
                    help="enable POST /slots/0?action=save|restore {\"filename\": NAME} (llama-server's API): the "
                         "conversation the engine holds, to or from DIR/NAME (also \"slot_save_path\" in the config)")
    ap.add_argument("--conversation-cache-exchange", default=None, metavar="DIR",
                    help="enable external conversation cache exchange in DIR (/v1/xestrata/conversation-cache/exchange "
                         "save/load/delete; also \"conversation_cache_exchange\" in the config or "
                         "XESTRATA_CONVERSATION_CACHE_EXCHANGE)")
    ap.add_argument("--replicas", type=int, default=None, metavar="N",
                    help="data-parallel replicas: cut the cards (\"gpu_pci\" and \"split_pci\") into N equal groups "
                         "and run one engine on each, requests spread over them (also \"replicas\" in the config: a "
                         "number, [{\"gpus\": [\"0000:03:00.0\"]}, {\"gpus\": [\"0000:09:00.0\"]}]; \"auto\", the "
                         "default, runs none and the start log says how many this machine could run)")
    ap.add_argument("--split-serve", default=None, metavar="PREFILL,DECODE",
                    help="split serving: one engine on the card PREFILL reads the prompt, a second on the card DECODE "
                         "makes the answer, the session handed over in RAM; the cards by PCI address "
                         "(0000:03:00.0,0000:09:00.0; also \"split_serve\" in the config: {\"prefill_gpu\": "
                         "\"0000:03:00.0\", \"decode_gpu\": \"0000:09:00.0\"}; \"auto\", the default, runs none "
                         "and the start log says when two cards could; docs/MULTIGPU.md)")
    ap.add_argument("--diagnose", default=None, metavar="DIR",
                    help="run the self-measurement diagnose suite against this server once ready, write "
                         "DIR/diagnose.json and DIR/diagnose.md, and exit (also \"diagnose\" in the config)")
    ap.add_argument("--diagnose-runs", type=int, default=3, metavar="N",
                    help="measured runs per point in --diagnose mode after warmup (default: 3)")
    ap.add_argument("--diagnose-baseline", default=None, metavar="FILE",
                    help="earlier diagnose.json to compare workload fingerprint and exact token parity against")
    ap.add_argument("--diagnose-concurrency", default="1,2,4,8", metavar="LIST",
                    help="comma-separated concurrency sweep levels for --diagnose (default: 1,2,4,8)")
    ap.add_argument("--diagnose-prefill", default="1k,4k,16k,64k", metavar="LIST",
                    help="comma-separated prefill sweep token sizes for --diagnose (default: 1k,4k,16k,64k)")
    a = ap.parse_args()
    if a.engine == "strata":                            # the name upstream's scripts and older launchers pass
        a.engine = "xestrata"
    if a.engine == "xestrata" and (_rt := rttime_limit_note()):   # upstream #3238: said before the first unexplained -9
        print("[xestrata] WARNING: " + _rt, flush=True)
    cfg = read_config(a.config) if a.config else {}
    split_joined_args(cfg)
    if a.replicas is not None:
        cfg["replicas"] = a.replicas
    if a.split_serve is not None:
        pair = [x.strip() for x in a.split_serve.split(",")]
        if len(pair) != 2:
            ap.error("--split-serve takes two cards by PCI address: PREFILL,DECODE (for example "
                     "0000:03:00.0,0000:09:00.0)")
        given = cfg.get("split_serve")
        cfg["split_serve"] = {**(given if isinstance(given, dict) else {}), "prefill_gpu": pair[0],
                              "decode_gpu": pair[1]}
    lift_reasoning_effort_arg(cfg)
    if a.gpu is not None:
        cfg["gpu"] = int(a.gpu) if a.gpu.strip().isdigit() else a.gpu
    # the settings the machine decides (serve/autotune.py): "parallel", "batch_groups", "vram_elastic",
    # "conversation_cache_mib", "replicas", "split_serve" and "split_skip_if_fits" are "auto" unless the config says
    # otherwise.  The cards' VRAM, the RAM, their number and the model's size choose here, and the log says what each
    # choice is.  An explicit value in the config is the user's own and is left as it is.
    image_only = a.engine == "xestrata" and bool(
        cfg.get("image_only") or (cfg and cfg.get("exe") is None and cfg.get("images"))
    )
    diagnose_dir = a.diagnose or (cfg.get("diagnose") if isinstance(cfg.get("diagnose"), str) else None)
    diagnose_cfg = None
    if diagnose_dir:
        from serve import diagnose as diagnose_mod
        if image_only:
            ap.error("--diagnose requires an LLM engine (not image-only mode)")
        if a.diagnose_runs < 1:
            ap.error("--diagnose-runs must be at least 1")
        if a.diagnose_baseline and not Path(a.diagnose_baseline).is_file():
            ap.error(f"--diagnose-baseline file not found: {a.diagnose_baseline}")
        try:
            diagnose_cfg = diagnose_mod.DiagnoseConfig(
                runs=a.diagnose_runs,
                concurrency_levels=diagnose_mod.parse_int_list(a.diagnose_concurrency),
                prefill_tokens=diagnose_mod.parse_token_list(a.diagnose_prefill),
            )
        except ValueError as e:
            ap.error(f"--diagnose: {e}")
    plan = None
    if a.engine == "xestrata" and cfg and not image_only:
        plan = autotune.resolve(cfg, autotune.read(cfg))
        cfg = plan.cfg
        print("[xestrata] the machine's choices:", flush=True)
        for line in plan.notes:
            print(f"[xestrata]   {line}", flush=True)
    a.host = a.host or cfg.get("host") or "127.0.0.1"   # issue #26: the run scripts pass no --host, the config can
    try:                                                # before the minutes of loading: is the port free?
        Server((a.host, a.port), BaseHTTPRequestHandler).server_close()
    except OSError as e:
        ap.error(listen_problem(a.host, a.port, e))
    if cfg.get("tokenizer"):
        a.tokenizer = cfg["tokenizer"]
    elif ernie5_5_kind.is_ernie5_5(cfg):
        nd = ernie5_5_kind.native_dir(cfg)
        if nd is not None:
            a.tokenizer = str(nd)
    tok: Any = ByteTokenizer()
    tpath = Path(a.tokenizer)
    has_vocab = (tpath / "vocab.json").exists()
    has_hf = (tpath / "tokenizer.json").exists()
    has_rad = False
    if not image_only:
        import strata_tokenizer as ST
        has_rad = ST.is_rad_file(tpath)
    if a.engine == "xestrata" and not image_only and not (has_vocab or has_hf or has_rad):
        ap.error(f"the model's tokenizer is missing ({tpath / 'vocab.json'}); run setup again")
    if not image_only:
        if has_rad:
            import strata_tokenizer as ST
            tok = ST.Tokenizer.from_rad(tpath)
        elif has_vocab:
            import strata_tokenizer as ST
            tok = ST.Tokenizer.from_dir(tpath)
        elif has_hf:
            import strata_tokenizer as ST
            tok = ST.Tokenizer.from_hf(tpath / "tokenizer.json")
    hub = hub_from_config(cfg, a.mcp_config)            # before the minutes of loading: a bad entry stops here
    engine: Any
    if image_only:
        if not cfg.get("images"):
            ap.error('image-only config requires an "images" section')
        effort_end = None
        env = child_env(cfg)
        engine, vision, sampling_defaults = ImageOnlyEngine(), None, {}
        vision_error = vision_fallback = None
        print("[xestrata] image-generation-only mode: skipping LLM load", flush=True)
    elif a.engine == "xestrata":
        if not cfg:
            ap.error("--engine xestrata needs --config")
        vision = None
        env = child_env(cfg)
        if cfg.get("images") and not envvars.get("GPU_PCI", env=env):
            # The image and training ledgers need the text engine's actual card even when setup chose it automatically.
            from serve import gpu_select
            iexe = str(cfg["images"]["exe"])
            iexe = iexe if os.path.isabs(iexe) else os.path.abspath(os.path.join(cfg.get("cwd") or ".", iexe))
            try:
                envvars.put(env, "GPU_PCI", gpu_select.selected_pci(iexe, env))
            except ValueError as e:
                raise SystemExit(f"[xestrata] image GPU: {e}") from e
        sampling_defaults = sampling_defaults_from_config(cfg)
        if sampling_defaults:
            pretty = ", ".join(f"{k}={v}" for k, v in sampling_defaults.items())
            print(f"[xestrata] sampling defaults from the config: {pretty}", flush=True)
        vision_error = vision_fallback = None
        lazy = a.lazy or cfg.get("lazy_load") is True
        if cfg.get("vision"):
            elastic = vision_elastic_on(cfg) and vram_elastic_on(cfg)
            print("the vision encoder starts with the first picture (elastic) ..." if elastic else
                  "loading the vision encoder ..." if not lazy else
                  "vision encoder unloaded; it starts with the model ...", flush=True)
            # relative paths are the config's cwd's, as for the engine below
            vcfg = {k: (os.path.abspath(os.path.join(cfg.get("cwd") or ".", v))
                        if k in ("exe", "mmproj", "model") and isinstance(v, str) and not os.path.isabs(v) else v)
                    for k, v in cfg["vision"].items()}
            vcfg["elastic"] = vision_elastic_on(cfg)
            if vcfg["elastic"] and not vram_elastic_on(cfg):
                print('[xestrata] the vision section\'s "elastic" needs "vram_elastic": true (the expert cache gives '
                      "the encoder its VRAM): the encoder starts with the model instead", flush=True)
                vcfg["elastic"] = False
            elif vcfg.get("elastic") is True and (len(gpu_list(cfg)) > 1 or (
                    cfg.get("split_pci") and envvars.get("LAYER_SPLIT") != "off")):
                # the engine turns --vram-elastic off on a layer split (a cache per GPU): the encoder still starts
                # with the first picture and stops when idle, but its VRAM has to be free already (upstream 092c7d1ef)
                print('[xestrata] images: on a layer split the expert cache cannot make room for the image encoder '
                      '(the engine turns --vram-elastic off); keep its VRAM free with "--vram-reserve-mib" on the '
                      "encoder's GPU, or the first picture may not get it", flush=True)
            try:                                        # the GPU reader, or the processor's when it does not start
                if envvars.get("ORPHAN_IMG_SPLICE", env=env) != "0":
                    args = engine_args(cfg)
                    if "--conversation-save" in args:
                        i = args.index("--conversation-save") + 1
                        if i < len(args) and args[i]:
                            vcfg["splice_cache"] = str(Path(cfg.get("cwd") or ".") / args[i])
                v_env = vcfg.get("env")
                venv = ({**env, **{str(k): str(v) for k, v in v_env.items()}}
                        if isinstance(v_env, dict) else env)
                async_vision = (not lazy and not vcfg["elastic"] and not vcfg.get("gpu")
                                and envvars.get("VISION_SYNC_STARTUP", env=venv) != "1")
                vision = Vision(vcfg, log=open(cfg["log"], "a", encoding="utf-8") if cfg.get("log") else None,
                                env=venv, lazy=lazy, async_start=async_vision)
                state["vision"] = vision
            except (OSError, RuntimeError) as e:        # the model still serves text
                vision_error = f"{vision_label(vcfg)}: {e}"
                print(f"[xestrata] images are off: {vision_error}", flush=True)
            else:
                if vision.fallback_why:
                    vision_fallback = vision.fallback_why
                    print(f"[xestrata] images: {vision.label} serves them ({vision_fallback})", flush=True)
        if stop_requested.is_set():
            raise KeyboardInterrupt
        print("model unloaded; the first request loads it ..." if lazy else
              "loading the model (the first start takes a minute or two) ...", flush=True)
        try:
            split = layer_split_value(cfg)              # upstream #644: before the (minutes-long) start
        except ValueError as e:
            raise SystemExit(f"[xestrata] config {e}")
        warn_budget_over_ram(engine_args(cfg) if "args" in cfg else [])      # #1080
        if len(gpu_list(cfg)) > 1:
            print(f"[xestrata] layer split across GPUs {gpu_list(cfg)} ({split})", flush=True)
        # a relative "exe" is the config's cwd's, made absolute here
        exe = cfg["exe"] if os.path.isabs(cfg["exe"]) else \
            os.path.abspath(os.path.join(cfg.get("cwd") or ".", cfg["exe"]))
        if not os.path.isfile(exe):                     # e.g. a config older than the engine's name xestrata-engine
            raise SystemExit(f"[xestrata] the engine the config names (\"exe\": {exe}) is not there: run xestrata "
                             "--setup to write the config again")
        try:
            silence = engine_silence_s(cfg)             # #481: checked before the (minutes-long) start
        except ValueError as e:
            raise SystemExit(f"[xestrata] config {e}")
        try:
            effort_end = effort_end_args(cfg, exe, tok)  # #458
        except ValueError as e:
            raise SystemExit(f"[xestrata] config {e}")
        from serve import replicas as rp
        try:
            groups = rp.gpu_groups(cfg)
        except rp.ReplicaConfigError as e:
            raise SystemExit(f"[xestrata] config {e}")
        from serve import split as split_mod
        try:
            split_serve = split_mod.split_spec(cfg)
            if split_serve:
                split_mod.check_cfg(cfg, split_serve)
        except split_mod.SplitConfigError as e:
            raise SystemExit(f"[xestrata] config {e}")
        if groups:
            engine = start_replicas(cfg, groups, exe, effort_end or [], lazy)
        elif split_serve:
            engine = start_split(cfg, split_serve, exe, effort_end or [], lazy)
        else:
            eargs = engine_args(cfg) + (effort_end or [])
            kept, said = (None, "") if image_env(cfg, env)[1] else kept_arena(cfg, eargs)
            if said:
                print(f"[xestrata] {said}", flush=True)
            if kept is not None:
                eargs += ["--shared-expert-arena", kept.path]
            engine = StrataEngine(exe, eargs, cwd=cfg.get("cwd"), log=cfg.get("log"), env=env, lazy=lazy,
                                  fds=(kept.fd,) if kept is not None and kept.fd is not None else ())
            engine.kept_arena = kept                    # an attribute of its own: restart() keeps it
            engine.ledger_key = images_api.gpu_key(env)
        engine.silence_s = silence                      # an attribute of its own: restart() keeps it
        state["engine"] = engine
        warn_tight_ram(engine.info.get("arena_mib"), engine.info.get("experts_ram"))
        note = None if groups or split_serve else desktop_vram_note(amd_card(cfg.get("gpu_pci")),
                                                                    engine.info.get("vram_free_mib"),
                                                                    engine_args(cfg), linux_desktop())
        if note:                                        # upstream #560 #516: before --open starts a browser there
            print(note, flush=True)
    else:
        effort_end = None
        engine, vision, sampling_defaults = MockEngine(tok, a.script or [
            "Thinking about it.</think>\n\nHello from the mock engine."]), None, {}
        vision_error = vision_fallback = None
    # the model's own chat template (exported with its tokenizer), else the original model's, which is under the Qwen
    # Community License and so in third_party/nonfree (XeStrata runs without that folder)
    template: Any
    if image_only:
        template = None
    elif ernie5_5_kind.is_ernie5_5(cfg):
        template = ernie5_5_kind.Ernie5_5Template()
    elif has_rad:
        import strata_tokenizer as ST
        rad_tpl = ST.rad_chat_template(tpath)
        if rad_tpl:
            template = ChatTemplate(source=rad_tpl)
        else:
            tpl = ROOT / "third_party" / "nonfree" / "qwen3.8-flash-next" / "chat_template.jinja"
            if not tpl.exists():
                ap.error(f"no chat template in {tpath}")
            template = ChatTemplate(tpl)
    else:
        tpl = tpath / "chat_template.jinja"
        if not tpl.exists():
            tpl = ROOT / "third_party" / "nonfree" / "qwen3.8-flash-next" / "chat_template.jinja"
        if not tpl.exists():
            ap.error(f"no chat template: {tpath / 'chat_template.jinja'} is missing "
                     "(prepare the model again with setup)")
        template = ChatTemplate(tpl)
    svc = Service(engine, tok, template,
                  model_name=cfg.get("model_name", "qwen3.8-flash-next"), vision=vision,
                  sampling_defaults=sampling_defaults,
                  fit_max_tokens=a.fit_max_tokens or (not a.no_fit_max_tokens
                                                      and cfg.get("fit_max_tokens") is not False))
    state["svc"] = svc
    svc.vision_error = vision_error
    svc.vision_fallback = vision_fallback
    eargs = [str(x) for x in cfg.get("args", [])]
    if "--device" in eargs[:-1] and eargs[eargs.index("--device") + 1] == "cpu":   # setup's model without a GPU
        svc.text_only = "the model runs on the CPU, which reads text only (a GPU reads images)"
    if (tpath / "vocab.json").exists() or (tpath / "tokenizer.json").exists():
        svc.tokenizer_dir = str(tpath.resolve())
    svc.public_urls = True                             # #28: a request's image URL only from a public address
    if a.engine == "xestrata" and not image_only:       # the model card's / auto sampling when nothing else is said
        svc.model_arch = card_family(cfg)
        svc.custom_base_temp = custom_gguf_base_temp(cfg)
    svc.answer_room = cfg.get("answer_room") is not False
    svc.mtp_greedy = cfg.get("mtp_greedy") is True and "--mtp" in eargs   # opt-in, off by default
    svc.reasoning_close_retry = cfg.get("reasoning_close_retry") is True    # #1053: opt-in, off by default
    svc.reasoning_no_reopen = bool(svc.reasoning_no_reopen or a.reasoning_no_reopen
                                   or cfg.get("reasoning_no_reopen") is True)
    tmc = a.thinking_max_codeblocks if a.thinking_max_codeblocks is not None else cfg.get("thinking_max_codeblocks", 0)
    if isinstance(tmc, bool) or not isinstance(tmc, int) or tmc < 0:
        raise SystemExit("[xestrata] config \"thinking_max_codeblocks\" must be a whole number >= 0 (0: off), "
                         f"not {tmc!r}")
    svc.thinking_max_codeblocks = tmc
    if svc.thinking_max_codeblocks:
        print(f"[xestrata] thinking code-block limit: {svc.thinking_max_codeblocks} fenced blocks", flush=True)
    raw_dirs = cfg.get("image_dirs") or cfg.get("image_dir") or []
    raw_hosts = cfg.get("image_url_hosts") or cfg.get("image_url_host") or []
    cfg_dirs = [raw_dirs] if isinstance(raw_dirs, str) else list(raw_dirs) if isinstance(raw_dirs, list) else None
    cfg_hosts = [raw_hosts] if isinstance(raw_hosts, str) else list(raw_hosts) if isinstance(raw_hosts, list) else None
    if cfg_dirs is None:
        raise SystemExit('[xestrata] config "image_dirs" must be a directory path or list of paths')
    if cfg_hosts is None:
        raise SystemExit('[xestrata] config "image_url_hosts" must be a host or list of hosts')
    try:
        svc.image_sources = image_source.image_sources_of(
            [*cfg_hosts, *a.image_url_host],
            [*cfg_dirs, *a.image_dir],
            remote_only=bool(a.image_remote_only or cfg.get("image_remote_only") is True),
        )
    except ValueError as e:
        raise SystemExit(f"[xestrata] {e}") from None
    totals_given = a.totals_file if a.totals_file is not None else cfg.get("totals_file")
    if totals_given is not None and not isinstance(totals_given, str):
        raise SystemExit(f'[xestrata] config "totals_file" must be a path or "off", not {totals_given!r}')
    cost_keys = (
        "cost_input_per_million", "cost_output_per_million",
        "cost_cache_write_per_million", "cost_cache_hit_per_million",
    )
    if any(cfg.get(k) is not None for k in cost_keys):
        rates: list[float | None] = []
        for k in cost_keys:
            v = cfg.get(k)
            if v is None:
                rates.append(None)
            elif isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0:
                raise SystemExit(f'[xestrata] config "{k}" must be a non-negative number, not {v!r}')
            else:
                rates.append(float(v))
        svc.cost_rates = (rates[0] or 0.0, rates[1] or 0.0, rates[2], rates[3])
    svc.load_totals(totals_api.totals_path_of(totals_given, a.config))
    if cfg.get("images"):                               # image generation (serve/images.py), set up by setup --images
        # the default image model ("images") and the others a request can name ("image_models")
        extra = cfg.get("image_models") or []
        if not isinstance(extra, list) or not all(isinstance(m, dict) for m in extra):
            raise SystemExit('[xestrata] config: "image_models" must be a list of "images" sections')
        icfgs = [{k: (os.path.abspath(os.path.join(cfg.get("cwd") or ".", v))
                      if k in ("exe", "diffusion_model", "vae", "llm", "tokenizer", "system_prompt", "out_dir",
                               "lora_dir")
                      and isinstance(v, str)
                      and not os.path.isabs(v) else v)
                  for k, v in section.items()} for section in [cfg["images"], *extra]]
        try:
            ilog = open(cfg["log"], "a", encoding="utf-8") if cfg.get("log") else None
            # the text engine's environment: its libraries, and its GPU unless the images have a card of their own
            text_env = env if a.engine == "xestrata" else child_env(cfg)
            ienv, separate, said = image_env(cfg, text_env)
            if said:
                print(f"[xestrata] {said}", flush=True)
            from serve import gpu_select
            pci = envvars.get("GPU_PCI", env=ienv) or gpu_select.selected_pci(icfgs[0]["exe"], ienv)
            ienv = gpu_select.scope(icfgs[0]["exe"], ienv, pci)
            svc.images = images_api.ImageModels(icfgs, log=ilog, env=ienv, separate=separate)
            svc.images.helper_card = image_helper_card(cfg)
            if separate and not svc.images.helper_card:   # the text model's GPU may be lent to them (use_text_gpu)
                text_pci = envvars.get("GPU_PCI", env=text_env) or gpu_select.selected_pci(icfgs[0]["exe"], text_env)
                svc.images.lend_cfgs = (icfgs, ilog, gpu_select.scope(icfgs[0]["exe"], text_env, text_pci))
                svc.images.lend_pci = str(text_pci or "").lower() or None
            svc.images.gpu_pci = envvars.get("GPU_PCI", env=ienv) if separate else None   # the Monitor's image card
            if not str((cfg.get("images") or {}).get("gpu_pci") or ""):
                # no named card: an "auto" job may pick an unused card at request time (images_api.auto_pick)
                svc.images.auto_cfgs = (icfgs, ilog, text_env)
        except ValueError as e:
            raise SystemExit(f"[xestrata] config: {e}")
        gone = svc.images.missing()
        if gone:
            print(f"[xestrata] image generation: missing {', '.join(gone)} - requests fail until setup --images has "
                  "run again", flush=True)
        for g in svc.images.gens.values():
            print(f"[xestrata] image generation: {g.model} {g.cfg.get('quant') or ''} on xestrata-image "
                  f"(POST /v1/images/generations{'' if g is svc.images.default else ', model ' + g.model}; "
                  f"GPU policy {g.policy})", flush=True)
        if svc.images.note():
            print(f"[xestrata] image generation: {svc.images.note()}", flush=True)
        import atexit
        atexit.register(svc.images.close)               # the image engine ends with the server
        # Recover orphans before serving requests, outside status_lock, and stop our own trainer first on exit.
        svc.lora_jobs = lora_train_api.TrainJobs(lora_train_api.data_root() / "lora-jobs", svc)
        atexit.register(svc.lora_jobs.close)
    if isinstance(cfg.get("translate"), dict) and cfg["translate"].get("model"):   # the translation model, first used
        tcfg = {k: (os.path.abspath(os.path.join(cfg.get("cwd") or ".", v))
                    if k in ("exe", "path") and isinstance(v, str) and not os.path.isabs(v) else v)
                for k, v in cfg["translate"].items()}
        try:
            raw_exe = cfg.get("exe")
            if raw_exe:
                engine_exe = os.path.abspath(os.path.join(cfg.get("cwd") or ".", str(raw_exe)))
            elif isinstance(cfg.get("images"), dict) and cfg["images"].get("exe"):
                engine_exe = str(Path(cfg["images"]["exe"]).parent / (
                    "xestrata-engine.exe" if os.name == "nt" else "xestrata-engine"
                ))
            else:
                engine_exe = ""
            tenv, helper, said = translation_env(cfg, str(tcfg.get("gpu") or "auto"))
            if said:
                print(f"[xestrata] {said}", flush=True)
            svc.translation = Translation(tcfg, engine_exe, cfg.get("log"), tenv, svc, helper)
        except ValueError as e:
            raise SystemExit(f"[xestrata] config: {e}")
        print(f"[xestrata] translation: {svc.translation.model.name} starts with the first translation", flush=True)
    if cfg.get("reasoning_effort") is not None:         # #1641: the thinking level of requests that name none
        try:
            svc.config_effort = clean_shared_defaults({"reasoning_effort": cfg["reasoning_effort"]}).get(
                "reasoning_effort")
        except ValueError as e:
            raise SystemExit(f"[xestrata] config {e}")
        if svc.config_effort:
            print(f"[xestrata] thinking level: {svc.config_effort} (reasoning_effort in the config; a request, or the "
                  "Chat settings shared with other apps, can set its own)", flush=True)
    svc.codex_thread_titles = cfg.get("codex_thread_titles") is True    # #923: opt-in, off by default
    svc.codex_compaction_cache = cfg.get("codex_compaction_cache") is True   # #924: opt-in, off by default
    try:
        svc.set_aliases(cfg.get("aliases"))             # #297: other names the model answers to
    except ValueError as e:
        raise SystemExit(f"[xestrata] config {e}")
    if svc.aliases:
        print(f"[xestrata] model aliases: {', '.join(svc.aliases)}", flush=True)
    if (envvars.get("API_KEY") is not None and not str(envvars.get("API_KEY")).strip()) or \
            any(x == "--api-key" and i + 1 < len(sys.argv) and not sys.argv[i + 1].strip() or x.strip() == "--api-key="
                for i, x in enumerate(sys.argv)):
        # #213: an empty key would switch authentication off without a word
        print("[xestrata] an API key was given but it is empty: set a key, or leave --api-key / XESTRATA_API_KEY out",
              file=sys.stderr)
        return 2
    raw_key = a.api_key or cfg.get("api_key", "")
    no_key_chosen = a.no_api_key or explicit_no_key(raw_key)    # upstream 2f361a375: no key on purpose
    if explicit_no_key(raw_key):
        raw_key = ""
    try:
        svc.api_key = api_key_of(raw_key)
    except ValueError as e:
        print(f'[xestrata] {e}: set a key, or leave --api-key / XESTRATA_API_KEY / "api_key" out', file=sys.stderr)
        return 2
    # #569: written, but empty: the server has none (a warning, not a stop)
    if not svc.api_key and "api_key" in cfg and not no_key_chosen:
        print("[xestrata] the api_key in the config is empty: this server has no API key (anyone who can reach it can "
              "use it); set one, or leave api_key out", file=sys.stderr, flush=True)
    try:
        key_pols = api_key_limits_of(cfg.get("api_keys"), max(1, getattr(engine, "batch", 0) or 1))
    except ValueError as e:
        print(f"[xestrata] config {e}", file=sys.stderr)
        return 2
    if key_pols:
        all_keys = list(dict.fromkeys([*key_list(svc.api_key), *(p["key"] for p in key_pols)]))
        svc.api_key = all_keys
        svc.key_limits = KeyLimits(key_pols, lambda: max(1, getattr(svc.engine, "batch", 0) or 1))
    svc.cors_origins = origins_of(cfg.get("cors_origins"), "cors_origins", wildcard=True)
    svc.trusted_origins = origins_of(cfg.get("trusted_origins"), "trusted_origins", wildcard=False)
    try:
        svc.allowed_hosts = allowed_hosts_of(cfg.get("allowed_hosts"), envvars.get("ALLOWED_HOSTS", ""))
    except ValueError as e:
        raise SystemExit(f"[xestrata] config {e}")
    if svc.allowed_hosts:
        print("[xestrata] Host check off: any name reaches this server (allowed_hosts \"*\")"
              if "*" in svc.allowed_hosts
              else f"[xestrata] also answers to the host names {', '.join(svc.allowed_hosts)} (allowed_hosts)",
              flush=True)
    svc.api_monitor = api_monitor_of(cfg, a.api_monitor)
    if svc.api_monitor:
        print("[xestrata] API request monitor on (/api-monitor): the last 100 requests' prompts and answers are kept "
              "in memory" + ("" if svc.api_key else "; anyone who can reach this server can read them (no API key)"),
              flush=True)
    if svc.cors_origins:
        print(f"[xestrata] CORS on /v1/* for {', '.join(svc.cors_origins)}"
              + ("" if svc.api_key or "*" not in svc.cors_origins else
                 " - WARNING: any web page may use the model (no API key)"), flush=True)
    svc.idle_unload_s = a.idle_unload if a.idle_unload is not None else float(cfg.get("idle_unload_s") or 0)
    try:
        svc.keepwarm_s = keepwarm_setting(cfg, a.keepwarm)
    except ValueError as e:
        raise SystemExit(f"[xestrata] config {e}")
    svc.keep_awake = winjob.KeepAwake.create(bool(a.prevent_sleep or cfg.get("prevent_sleep") is True), say=print)
    svc.deep_sleep.auto_wake_default = svc.deep_sleep.auto_wake = deep_sleep.auto_wake_setting(cfg)
    svc.deep_sleep.idle_sleep_s = deep_sleep.idle_sleep_setting(cfg, a.idle_sleep)
    svc.min_free_vram_mib = a.min_free_vram_mib if a.min_free_vram_mib is not None else \
        int(cfg.get("min_free_vram_mib") or 0)
    svc.before_load = a.before_load or cfg.get("before_load") or None
    try:
        svc.before_load_timeout_s = float(cfg.get("before_load_timeout_s") or svc.before_load_timeout_s)
    except (TypeError, ValueError):
        print("[xestrata] \"before_load_timeout_s\" in the config is not a number; using "
              f"{svc.before_load_timeout_s:g} s", flush=True)
    svc.before_load_ignore_failure = cfg.get("before_load_ignore_failure") is True
    svc.before_load_strict = cfg.get("before_load_strict") is True
    # --slot-save-path is relative to the working directory the server was started in; the config's slot_save_path
    # to the config's "cwd" (the engine's folder) when it has one.  Either way the engine gets an absolute path.
    if a.slot_save_path or cfg.get("slot_save_path"):
        try:
            svc.slot_save_path = slot_save_dir(a.slot_save_path) if a.slot_save_path else \
                slot_save_dir(cfg["slot_save_path"], cfg.get("cwd"))
        except (ValueError, OSError) as e:
            raise SystemExit(f"[xestrata] {e}")
        print(f"[xestrata] slot save/restore on: {svc.slot_save_path} (session files are kept until deleted: "
              "about 1.2 GB per 63K-token conversation; restore only files this server wrote)", flush=True)
    ex_dir = conversation_cache.exchange_dir_setting(cfg, a.conversation_cache_exchange)
    if ex_dir:
        try:
            resolved_ex = slot_save_dir(ex_dir) if a.conversation_cache_exchange else slot_save_dir(
                ex_dir, cfg.get("cwd")
            )
        except (ValueError, OSError) as e:
            raise SystemExit(f"[xestrata] {e}")
        svc.conversation_cache_exchange = conversation_cache.ConversationCacheExchange(resolved_ex)
        print(f"[xestrata] conversation cache exchange on: {resolved_ex}", flush=True)
    mode = str(cfg.get("anthropic_thinking") or "on_request")   # #278: "model" thinks unasked too
    if mode not in ("model", "on_request"):
        raise SystemExit(f"[xestrata] config anthropic_thinking must be \"model\" or \"on_request\", not {mode!r}")
    svc.anthropic_think_unasked = mode == "model"
    svc.tool_call_recovery = tool_call_recovery_setting(cfg)
    svc.normalize_tools = cfg.get("normalize_tools") is True
    svc.undeclared_tool_calls = undeclared_tool_calls_setting(cfg)
    etu = cfg.get("env_to_user", False)                # opt-in: see frontend._env_to_user
    if not isinstance(etu, bool):
        raise SystemExit(f"[xestrata] config \"env_to_user\" must be true or false, not {etu!r}")
    import serve.frontend as _frontend
    _frontend.ENV_TO_USER = etu
    _frontend.set_family("inkling2" if svc.inkling else None)
    rs = cfg.get("repeat_stop_tokens", REPEAT_STOP_TOKENS)   # #606: opt-out with 0
    if isinstance(rs, bool) or not isinstance(rs, int) or rs < 0:
        raise SystemExit(f"[xestrata] config \"repeat_stop_tokens\" must be a whole number >= 0 (0 = off), not {rs!r}")
    svc.repeat_stop_tokens = rs
    svc.loop_guard = loop_guard_setting(cfg)            # (XESTRATA_LOOP_GUARD=0 or "loop_guard": false: off)
    if not svc.loop_guard:
        print("[xestrata] loop guard: off (a request's \"loop_guard\": true turns it on for that request)", flush=True)
    svc.effort_end = bool(effort_end)                   # #458: "effort_position": "end" with an engine that has it
    if cfg.get("reasoning_budget_tokens") is not None:  # #123: a default thinking budget for every request
        try:
            svc.reasoning_budget_tokens = cfg["reasoning_budget_tokens"]
            svc.reasoning_budget_configured = True
            budget = svc.reasoning_budget({})
        except ValueError as e:
            raise SystemExit(f"[xestrata] config {e}")
        if budget:
            print(f"[xestrata] thinking budget: {budget} tokens (reasoning_budget_tokens; a request can set its own)",
                  flush=True)
    if cfg.get("inkling_thinking_budget") is not None:  # upstream 39b8407c43: default budget for all Inkling levels
        v = cfg["inkling_thinking_budget"]
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            raise SystemExit("[xestrata] config \"inkling_thinking_budget\" must be a whole number of tokens "
                             f"(0: none), not {v!r}")
        svc.inkling_thinking_budget = v
    if cfg.get("inkling_budget_cap") is not None:       # #7133: false keeps Claude Code's 31,999 default uncapped
        if not isinstance(cfg["inkling_budget_cap"], bool):
            raise SystemExit("[xestrata] config \"inkling_budget_cap\" must be true or false, not "
                             f"{cfg['inkling_budget_cap']!r}")
        svc.inkling_budget_cap = cfg["inkling_budget_cap"]
    env_recovery = (envvars.get("REASONING_LOOP_RECOVERY") or "").strip().lower()
    recovery = env_recovery if env_recovery else cfg.get("reasoning_loop_recovery", False)
    if recovery in (True, "true", "1", "on"):
        recovery = "recover"
    elif recovery in (False, "false", "0", "off", "no"):
        recovery = False
    if recovery is not False and recovery not in ("stop", "recover", "close"):
        raise SystemExit("[xestrata] config \"reasoning_loop_recovery\" must be false, \"stop\", \"recover\" or "
                         f"\"close\", not {recovery!r}")
    svc.reasoning_loop_recovery = recovery
    svc.gpu_pci = envvars.get("GPU_PCI") or cfg.get("gpu_pci")   # the Monitor reads the engine's card
    svc.split_pci = cfg.get("split_pci") or None       # and a layer split's other cards
    if a.engine == "xestrata" and split_serve:          # split serving: the decode card, and the prefill card beside it
        svc.gpu_pci, svc.split_pci = split_serve["decode_gpu"], [split_serve["prefill_gpu"]]
    strata = a.engine == "xestrata"
    svc.gpu_roles = gpu_roles(cfg, svc.gpu_pci, groups if strata else None, split_serve if strata else None,
                              getattr(svc.images, "gpu_pci", None), getattr(svc.images, "helper_card", ""))
    if a.config:
        svc.config_path = a.config                      # #564: the web page's Settings view
    svc.disk_paths = disk_watch.paths(cfg, a.config)    # the folders the watcher reads, from this run's config
    if cfg.get("exe"):
        svc.engine_exe = os.path.abspath(os.path.join(cfg.get("cwd") or ".", str(cfg["exe"])))
    try:                                                # the user's settings: the keys every model shares (runconfig)
        user_settings = runconfig.load_settings(svc.settings_path)
    except (OSError, ValueError) as e:
        print(f"[xestrata] WARNING: {svc.settings_path} cannot be read ({e}); started without it", flush=True)
        user_settings = {}
    if a.engine == "xestrata" and not image_only:
        svc.sampling_mode = effective_sampling_mode(cfg, user_settings)
    try:                                                # the script guard: the model's config over the settings'
        svc.script_guard = script_guard.setting(
            {"script_guard": runconfig.effective(cfg, user_settings, "script_guard"),
             "script_guard_soft": runconfig.effective(cfg, user_settings, "script_guard_soft")}, os.environ)
    except ValueError as e:
        raise SystemExit(f"[xestrata] {e}") from None
    if isinstance(svc.script_guard, dict):
        print(f"[xestrata] script guard: {script_guard_name(svc.script_guard)} for every request that names none "
              "(a request's \"script_guard\": \"off\" turns it off for that request)", flush=True)
    try:                                                # context compression (context_compress.py, BETA)
        svc.context_compress = context_compress.setting(
            {"context_compress": runconfig.effective(cfg, user_settings, "context_compress")}, os.environ)
    except ValueError as e:
        raise SystemExit(f"[xestrata] {e}") from None
    if isinstance(svc.context_compress, dict):
        print(f"[xestrata] context compress (BETA): {context_compress.name(svc.context_compress)} for every "
              "request that names none (a request's \"context_compress\": \"off\" turns it off for that request)",
              flush=True)
    try:                                                # the debug chat log (debuglog.py): model over settings
        on = a.debug_chat_log or runconfig.check(
            "debug_chat_log", runconfig.effective(cfg, user_settings, "debug_chat_log"), cfg)
        mib = runconfig.check("debug_chat_log_mib", runconfig.effective(cfg, user_settings, "debug_chat_log_mib"), cfg)
    except ValueError as e:
        raise SystemExit(f"[xestrata] {e}") from None
    if on:
        svc.debug_log = debuglog.DebugLog(places.user_dir("state") / "debug-chat-log", mib or 1024)
        print(f"[xestrata] debug chat log on: every chat request's prompt, tool rounds, answer and pictures, and the "
              f"web page's chats, are written to {svc.debug_log.folder} (at most {mib or 1024:g} MiB)" +
              ("" if svc.api_key else "; set an API key if others can reach this server"), flush=True)
        svc.debug_log.pack_soon()                       # the days before today's and the idle chats, with xz
    searcher = None
    try:                                                # web search: the engine and its address (search.py)
        searcher = runconfig.check("search_engine", runconfig.effective(cfg, user_settings, "search_engine"),
                                   cfg) or "searxng"
        svc.search_url = runconfig.check("search_url", runconfig.effective(cfg, user_settings, "search_url"),
                                         cfg) or None
    except ValueError as e:
        print(f"[xestrata] WARNING: web search is off: {e}", flush=True)
    deepseek_key = user_settings.get("deepseek_api_key")   # the settings' only (runconfig.GLOBAL_ONLY): never logged
    tinyfish_key = user_settings.get("tinyfish_api_key")
    if searcher == "deepseek" and isinstance(deepseek_key, str) and deepseek_key.strip():
        svc.search_backend = search_api.DeepSeek(deepseek_key.strip())
        print("[xestrata] web search: DeepSeek's search API (for requests that ask for it; billed per search)",
              flush=True)
    elif searcher == "deepseek":
        print(f"[xestrata] WARNING: web search is off: search_engine is deepseek, but {svc.settings_path} has no "
              "deepseek_api_key", flush=True)
    elif searcher == "tinyfish" and isinstance(tinyfish_key, str) and tinyfish_key.strip():
        svc.search_backend = search_api.TinyFish(tinyfish_key.strip())
        print("[xestrata] web search: TinyFish's search API (for requests that ask for it; free up to a daily "
              "allowance)", flush=True)
    elif searcher == "tinyfish":
        print(f"[xestrata] WARNING: web search is off: search_engine is tinyfish, but {svc.settings_path} has no "
              "tinyfish_api_key", flush=True)
    elif searcher == "searxng" and svc.search_url:
        svc.search_backend = search_api.Searxng(svc.search_url)
        print(f"[xestrata] web search: {svc.search_url} (for requests that ask for it)", flush=True)
    # A host that runs one model at a time and swaps them (a GPU shared with other work) can name the RPC that does
    # the swap: the web app then offers the models served on this port. {"mode": m} switches, {} only reports.
    svc.switcher = cfg.get("model_switcher") or None
    svc.port = a.port
    if a.config:                                        # the Chat settings shared with other apps, from last time
        svc.shared_path = str(Path(a.config).with_suffix("")) + ".shared-settings.json"
        try:
            svc.shared = clean_shared_defaults(json.loads(Path(svc.shared_path).read_text(encoding="utf-8")))
            if svc.shared:
                print("[xestrata] other apps use the Chat settings: " +
                      ", ".join(f"{k}={v}" for k, v in svc.shared.items()), flush=True)
        except (OSError, ValueError):
            svc.shared = {}
    # the skills the web page's user adds (serve/skills.py): the config's "skills_dir" (setup writes the data folder's
    # skills/), else that of the data folder in the settings
    svc.skills = skills_api.Skills(cfg.get("skills_dir") or skills_api.default_dir())
    if hub is not None:
        import atexit
        state["hub"] = hub
        svc.mcp = hub
        if hub.settings["image_results"]:
            hub.media_dir = Path(a.config).with_suffix(".tool-media") if a.config else Path.cwd() / ".tool-media"
        print(f"[xestrata] starting {len(hub.servers)} MCP server{'s' * (len(hub.servers) != 1)} for the web app's "
              f"chat: {', '.join(hub.servers)}", flush=True)
        hub.start()
        atexit.register(hub.close)                      # the servers Strata started end with it
    disk_watch.start(svc.disk_paths,
                     say=lambda line: print(f"[xestrata] {disk_watch.severity(line)}: {line}", flush=True))
    httpd = serve(svc, host=a.host, port=a.port)
    state["httpd"] = httpd
    svc.start_idle_unload()
    svc.deep_sleep.start_idle_sleep()
    svc.start_keepwarm()
    svc.start_vision_idle()
    # an IPv6 address goes in brackets in a URL (upstream eba3106c0, #3212)
    here = ("[::1]" if a.host == "::" else "127.0.0.1" if a.host in ("0.0.0.0", "")
            else f"[{a.host}]" if ":" in a.host else a.host)
    bound_port = int(httpd.server_address[1])
    if diagnose_dir and diagnose_cfg is not None:
        from serve import diagnose as diagnose_mod
        diag_key = key_list(svc.api_key)[0] if svc.api_key else ""
        _report, rc = diagnose_mod.run_diagnose(
            f"http://{here}:{bound_port}",
            diagnose_dir,
            config=diagnose_cfg,
            api_key=diag_key,
            model=svc.model,
            baseline_path=a.diagnose_baseline,
        )
        return rc
    print(f"ready: http://{here}:{bound_port}/v1  (OpenAI: /v1/chat/completions, Anthropic: /v1/messages, "
          f"context {engine.max_context} tokens{', images on' if vision else ''}"
          f"{', API key required' if svc.api_key else ''})", flush=True)
    print(f"       open http://{here}:{a.port}/ in a browser to chat; close this window to stop the model", flush=True)
    if a.host not in ("127.0.0.1", "localhost", "::1"):
        # issue #26: reachable from other devices - say at which address, and what can still block it
        ips = [f"[{a.host}]"] if ":" in a.host and a.host != "::" else [] if a.host == "::" else lan_addresses()
        for ip in ips:
            print(f"       from other devices: http://{ip}:{a.port}/   (API: http://{ip}:{a.port}/v1)", flush=True)
        if not ips:
            address = "[<this PC's IPv6 address>]" if a.host == "::" else "<this PC's IP address>"
            print(f"       from other devices: http://{address}:{a.port}/", flush=True)
        if not svc.api_key:
            print("       WARNING: " + open_server_warning(a.port, tools=svc.mcp is not None), flush=True)

    svc.hags = telemetry.hags([c.get("pci") for c in svc.gpu_roles or ()])   # Windows only: the graphics kernel
    if svc.hags:
        print("[xestrata] WARNING: " + telemetry.hags_text(svc.hags), flush=True)

    def check_kernel():                                 # Debian's debsecan asks the security tracker: off the start
        svc.xe_kernel = kernel_check.unfixed_release()
        if svc.xe_kernel:
            print("[xestrata] WARNING: " + kernel_check.text(svc.xe_kernel), flush=True)
    threading.Thread(target=check_kernel, daemon=True, name="kernel-check").start()
    if release_check.enabled():                         # at the start and every six hours, said here once
        svc.updates.watch(lambda line: print("[xestrata] " + line, flush=True))
    if a.open and cfg.get("open_browser") is not False:   # #609: the config's "open_browser": false wins (an older
        import webbrowser                                  # run-<model>.sh still passes --open)
        webbrowser.open(f"http://{here}:{a.port}/")
    while not stop_requested.is_set():
        time.sleep(0.5)
    raise KeyboardInterrupt


if __name__ == "__main__":
    sys.exit(main())

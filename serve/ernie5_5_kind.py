# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""serve/ernie5_5_kind.py - ERNIE 5.5 Flash Preview's engine integration for serve/server.py.

Detects ERNIE 5.5 GGUF files (`general.architecture` in `{"ernie55", "ernie5_5"}`) and secondary checkpoint folders
(`config.json` `model_type == "ernie5_5_moe"`), passes plain-engine options through unchanged now that ERNIE 5.5 runs
inside `PlainModel`, renders prompts via `encoding_ernie.py` (`serve/ernie5_5_dialect.segments`), and wraps
`frontend.OutputParser` with `ernie5_5_dialect.Reader` so streamed reasoning, content, and schema-typed tool calls flow
through the server's standard OpenAI/Anthropic handlers.
"""
from __future__ import annotations

import json
import os
import struct
from pathlib import Path
from typing import Any

from serve import envvars, ernie5_5_dialect

ARCH = "ernie5_5_moe"
ARCH_NAMES = frozenset((ARCH, "ernie55", "ernie5_5"))
EOS_IDS = frozenset((2, 8))
END_TEXTS = (ernie5_5_dialect.MASK, ernie5_5_dialect.END)
REASONING_EFFORTS = ("low", "medium", "high")

_RENDER_KWARGS = frozenset((
    "continue_final_message", "enable_thinking", "reasoning_effort", "system_settings",
    "agent_storage", "examples", "options", "chat_template_kwargs", "sort_keys",
))


def is_ernie5_5_dir(path: str | Path | None) -> bool:
    """Whether `path` is a checkpoint directory whose config.json names ERNIE 5.5 (`ernie5_5_moe`)."""
    if not path:
        return False
    cfg_path = Path(path) / "config.json"
    if not cfg_path.is_file():
        return False
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and data.get("model_type") == ARCH


def _gguf_architecture(path: str | Path | None) -> str:
    """Read `general.architecture` from a GGUF file header without loading tensors."""
    if not path:
        return ""
    p = Path(path)
    if not p.is_file() or p.suffix.lower() != ".gguf":
        return ""
    try:
        with p.open("rb") as f:
            hdr = f.read(24)
            if len(hdr) < 24 or hdr[:4] != b"GGUF":
                return ""
            _, _, n_kv = struct.unpack("<IQQ", hdr[4:24])
            # Scan the first KV entries for general.architecture (always near the start of the metadata table)
            for _ in range(min(int(n_kv), 64)):
                kl_b = f.read(8)
                if len(kl_b) < 8:
                    return ""
                (kl,) = struct.unpack("<Q", kl_b)
                if kl > 4096:
                    return ""
                key = f.read(kl).decode("utf-8", errors="ignore")
                vt_b = f.read(4)
                if len(vt_b) < 4:
                    return ""
                (vt,) = struct.unpack("<I", vt_b)
                if key == "general.architecture" and vt == 8:
                    sl_b = f.read(8)
                    if len(sl_b) < 8:
                        return ""
                    (sl,) = struct.unpack("<Q", sl_b)
                    if sl > 256:
                        return ""
                    return f.read(sl).decode("utf-8", errors="ignore")
                # Skip scalar/string/simple values; stop on nested arrays if we have not seen general.architecture yet
                scalar_sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
                if vt in scalar_sz:
                    f.seek(scalar_sz[vt], os.SEEK_CUR)
                elif vt == 8:
                    sl_b = f.read(8)
                    if len(sl_b) < 8:
                        return ""
                    (sl,) = struct.unpack("<Q", sl_b)
                    f.seek(sl, os.SEEK_CUR)
                else:
                    return ""
    except OSError:
        return ""
    return ""


def is_ernie5_5_gguf(path: str | Path | None) -> bool:
    """Whether `path` is an ERNIE 5.5 GGUF file (`ernie55` Maya-GGUF or `ernie5_5` XQ-Uncensored)."""
    return _gguf_architecture(path) in ("ernie55", "ernie5_5")


def native_dir(cfg: dict | None) -> Path | None:
    """Resolve the --native (or model) checkpoint path named in a server run config."""
    if not isinstance(cfg, dict):
        return None
    cwd = cfg.get("cwd") or "."
    args = [str(x) for x in (cfg.get("args") or ())]
    raw = None
    for i in range(len(args) - 1):
        if args[i] == "--native":
            raw = args[i + 1]
            break
    if not raw and isinstance(cfg.get("model"), str):
        raw = cfg["model"]
    if not raw:
        return None
    return Path(raw if os.path.isabs(raw) else os.path.abspath(os.path.join(cwd, raw)))


def is_ernie5_5(cfg: dict | None) -> bool:
    """Whether a run config targets ERNIE 5.5 Flash Preview (GGUF or safetensors directory)."""
    if not isinstance(cfg, dict):
        return False
    if cfg.get("arch") in ARCH_NAMES or cfg.get("model_type") in ARCH_NAMES:
        return True
    nd = native_dir(cfg)
    if is_ernie5_5_dir(nd) or is_ernie5_5_gguf(nd):
        return True
    tok = cfg.get("tokenizer")
    return isinstance(tok, (str, Path)) and is_ernie5_5_dir(tok)


def engine_args(cfg: dict) -> list[str]:
    """Return cfg['args'] intact: ERNIE 5.5 runs through the unified PlainModel plain-engine CLI."""
    return [str(x) for x in (cfg.get("args") or ())]


def end_ids(tokenizer) -> set[int]:
    """The EOS token ids for ERNIE 5.5 (`<|ERNIE_MASK|>`=2, `<|ernie:im_end|>`=8)."""
    ids: set[int] = set()
    for text in END_TEXTS:
        try:
            got = tokenizer.encode(text, parse_special=True)
        except (KeyError, ValueError):
            continue
        if len(got) == 1:
            ids.add(int(got[0]))
    return ids or set(EOS_IDS)


def _normalize_tools(tools: list[dict] | None) -> list[dict] | None:
    if not tools:
        return None
    out: list[dict] = []
    for t in tools:
        if not isinstance(t, dict):
            continue
        if "function" in t:
            out.append(t)
        else:
            out.append({"type": "function", "function": t})
    return out or None


class Ernie5_5Template:
    """ChatTemplate-compatible renderer backed by ERNIE 5.5's encoding_ernie.py (`ernie5_5_dialect.segments`)."""

    ernie5_5 = True
    harmony = False
    inkling = False
    call_form = "qwen"
    wrapped_tools = True
    source = ""

    def __init__(self) -> None:
        self.caps = {"thinking": True, "tools": True, "reasoning_effort": True, "system": True}
        self.thinking = {"levels": ["none", "low", "medium", "high"], "default": "high"}

    def segments(self, messages: list[dict], tools: list[dict] | None = None,
                 add_generation_prompt: bool = True, **kwargs: Any) -> list[tuple[str, bool]]:
        keep_empty = envvars.get("KEEP_EMPTY_TURNS") == "1"
        cleaned = []
        for i, m in enumerate(messages):
            if (i < len(messages) - 1 and not keep_empty and isinstance(m, dict)
                    and m.get("role") == "assistant" and not m.get("tool_calls")):
                c = m.get("content")
                if (c is None or (isinstance(c, str) and not c.strip())) and not m.get("reasoning_content"):
                    continue
            cleaned.append(m)

        filtered: dict[str, Any] = {k: v for k, v in kwargs.items() if k in _RENDER_KWARGS}
        effort = filtered.get("reasoning_effort")
        if effort is None or effort == "":
            filtered.pop("reasoning_effort", None)
        elif str(effort).lower() == "none":
            filtered.pop("reasoning_effort", None)
            filtered["enable_thinking"] = False
        elif str(effort).lower() in ("xhigh", "max"):
            filtered["reasoning_effort"] = "high"
        elif str(effort).lower() in REASONING_EFFORTS:
            filtered["reasoning_effort"] = str(effort).lower()
        else:
            filtered["reasoning_effort"] = "high"
        if filtered.get("enable_thinking") is False:
            filtered.pop("reasoning_effort", None)

        return ernie5_5_dialect.segments(
            cleaned, tools=_normalize_tools(tools),
            add_generation_prompt=add_generation_prompt, **filtered,
        )

    def render(self, messages: list[dict], tools: list[dict] | None = None,
               add_generation_prompt: bool = True, **kwargs: Any) -> str:
        return "".join(t for t, _ in self.segments(
            messages, tools=tools, add_generation_prompt=add_generation_prompt, **kwargs
        ))


class Reader:
    """Streaming server output reader wrapping frontend.OutputParser behind serve/ernie5_5_dialect.Reader.

    Reasoning and content deltas emit directly (so literal `<think>` or `<tool_call>` inside prose never collides
    with ERNIE's `<ernie:think>` / `<ernie:tool_call>` markers), while each completed tool call is translated via
    `ernie5_5_dialect.server_text` into `OutputParser.feed`, which applies `frontend.parse_tool_call` schema
    argument typing and declared-tool validation.
    """

    def __init__(self, parser: Any) -> None:
        self._parser = parser
        self._parser.state = "content"
        self._dialect = ernie5_5_dialect.Reader(thinking=bool(getattr(parser, "thinking", True)))
        self.wrap_up = (
            "\nConsidering the limited time by the user, I have to give the solution based on the thinking "
            "directly now.\n</ernie:think>\n"
        )
        self.wrap_up_short = "\n</ernie:think>\n"

    @property
    def state(self) -> str:
        return "reasoning" if self._dialect.state == "think" else "content"

    @property
    def reasoning_now(self) -> bool:
        return self._dialect.state == "think"

    @property
    def auto_in_content(self) -> bool:
        return self._dialect.state == "content" and self._parser.state == "content"

    @property
    def auto_safe_boundary(self) -> bool:
        return (self._dialect.state == "content" and not self._dialect.buf
                and self._parser.state == "content"
                and not self._parser.buf and not getattr(self._parser, "pending", False))

    def __getattr__(self, name: str) -> Any:
        return getattr(self._parser, name)

    def _dispatch(self, events: list[tuple]) -> list[Any]:
        from serve.frontend import Event
        out: list[Any] = []
        for ev in events:
            kind = ev[0]
            if kind == "reasoning":
                if ev[1]:
                    out.append(Event("reasoning", ev[1]))
            elif kind == "content":
                if ev[1]:
                    out.append(Event("content", ev[1]))
            elif kind == "call":
                xml = ernie5_5_dialect.server_text([ev])
                out.extend(self._parser.feed(xml))
        return out

    def feed(self, text: str) -> list[Any]:
        from serve.frontend import Event
        try:
            return self._dispatch(self._dialect.feed(text))
        except ernie5_5_dialect.ProtocolError as e:
            notes = getattr(self._parser, "notes", None)
            if isinstance(notes, list):
                notes.append(f"ernie5_5 protocol error: {e}")
            rem = self._dialect.buf
            self._dialect.buf = ""
            self._dialect.state = "content"
            return [Event("content", rem)] if rem else []

    def finish(self, reason: str | None = None, *args: Any, **kwargs: Any) -> list[Any]:
        out = self._dispatch(self._dialect.finish())
        out.extend(self._parser.finish(reason, *args, **kwargs))
        return out

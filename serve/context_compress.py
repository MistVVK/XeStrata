# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""serve/context_compress.py - opt-in BETA compression of large tool outputs on API requests.

Every transform is a deterministic, position-independent function of `(text, tool_name)` so earlier
turns' compressed tool results stay byte-identical on follow-up turns and preserve KV-cache prefix reuse.
"""
from __future__ import annotations

import json
import re
from collections import OrderedDict
from html.parser import HTMLParser
import threading
from collections.abc import Callable
from typing import Any

from serve import envvars, option_values

MODES = option_values.COMPRESS_MODES
OFF = option_values.COMPRESS_OFF
AUTO = option_values.COMPRESS_AUTO
AUTO_WATERMARK_RATIO = 0.75
USAGE = 'context_compress: "off", "auto", "lossless", "tool", or {"mode": one of them}'

EXCLUDED_TOOLS = frozenset({
    "read", "read_file", "view", "view_file", "cat",
    "read_mcp_resource", "artifact_read", "lsp",
    "edit", "edit_file", "multiedit", "multi_edit",
    "write", "write_file",
    "patch", "apply_patch",
    "replace_file_content", "multi_replace_file_content",
    "str_replace", "str_replace_editor",
    "copy",
    "skill", "load_skill",
    "artifact_create", "artifact_update", "artifact_delete",
    "todo", "todowrite", "board", "team",
})

_MIN_COMPRESS_CHARS = 512
_MIN_LOSSY_CHARS = 4000
_MIN_PLAIN_CHARS = 8000
_ERROR_PROTECT_MAX_CHARS = 12000
_MIN_SAVINGS_CHARS = 64

_ANSI_RE = re.compile(r"\x1b(?:\][^\x07\x1b]*(?:\x07|\x1b\\)|\[[0-9;?]*[ -/]*[@-~])")
_EXIT_NONZERO_RE = re.compile(r"^exit\s+[1-9]\d*(?:\s|$)")
_SEARCH_LINE_RE = re.compile(r"^([^\s:][^:\n]*):(\d+):(.*)$")
_LOG_LINE_RE = re.compile(
    r"^(?:\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}|\[\d+/\d+\]|\s*(?:warning|note|info|debug|trace)\b"
    r"|\s*(?:Compiling|Building|Linking|Installing|Fetching|Downloading|Running|Collecting)\b"
    r"|\s*test .+ \.\.\. (?:ok|PASSED|FAILED|ignored|skipped)\b)",
    re.IGNORECASE,
)
_ERROR_LINE_RE = re.compile(
    r"(?:\berror\b[:\[]|\bfailed\b|\bfatal\b|\bpanic:|\btraceback\b"
    r"|\bexception\b|\bassert(?:ion)?(?:error)?\b|\bsummary\b)",
    re.IGNORECASE,
)
_DIFF_STAT_ADD_RE = re.compile(r"^\+[^+]")
_DIFF_STAT_DEL_RE = re.compile(r"^-[^-]")
_HTML_DIV_RE = re.compile(r"</div", re.IGNORECASE)
_HTML_BODY_OR_SCRIPT_RE = re.compile(r"</(?:body|script)", re.IGNORECASE)

# Bounded LRU cache for deterministic compress_text() results so multi-turn conversations do not
# re-scan historical tool outputs on every turn.
_CACHE_MAX_ENTRIES = 256
_CACHE_MAX_BYTES = 8 * 1024 * 1024
_CACHE_LOCK = threading.Lock()
_CACHE: OrderedDict[tuple[str, str, str], str] = OrderedDict()
_CACHE_BYTES = 0


def _parse_mode_token(value: Any) -> str | None:
    if isinstance(value, bool):
        return "tool" if value else OFF
    if isinstance(value, str):
        v = value.strip().lower()
        if v in (OFF, "false", "0", "none"):
            return OFF
        if v == AUTO:
            return AUTO
        if v == "lossless":
            return "lossless"
        if v in ("tool", "on", "true", "1"):
            return "tool"
    return None


def parse(value: Any, where: str = "context_compress") -> dict[str, str] | str | None:
    """Parse a request, header, shared setting, or config value -> "off" or {"mode": ...}; None if unset."""
    if value is None or value == "":
        return None
    if isinstance(value, dict) and set(value) <= {"mode"}:
        mode = _parse_mode_token(value.get("mode"))
        if mode is not None:
            return OFF if mode == OFF else {"mode": mode}
    else:
        mode = _parse_mode_token(value)
        if mode is not None:
            return OFF if mode == OFF else {"mode": mode}
    raise ValueError(USAGE.replace("context_compress", where, 1))


def setting(cfg: dict[str, Any] | None, env: Any) -> dict[str, str] | str | None:
    """Server default: XESTRATA_CONTEXT_COMPRESS when set, else the run config's "context_compress"."""
    v = envvars.get("CONTEXT_COMPRESS", env=env)
    if v is not None and str(v).strip():
        return parse(v, "XESTRATA_CONTEXT_COMPRESS")
    return parse((cfg or {}).get("context_compress"), 'config "context_compress"')


def name(value: Any) -> str:
    """Display name for /props and /metrics."""
    return value["mode"] if isinstance(value, dict) else OFF


def _is_excluded(tool_name: str | None) -> bool:
    if not tool_name:
        return False
    low = tool_name.strip().lower()
    if low in EXCLUDED_TOOLS:
        return True
    if "__" in low and low.rsplit("__", 1)[-1] in EXCLUDED_TOOLS:
        return True
    if "." in low and low.rsplit(".", 1)[-1] in EXCLUDED_TOOLS:
        return True
    return False


def _strip_ansi_and_cr(text: str) -> str:
    cleaned = _ANSI_RE.sub("", text).replace("\r\n", "\n")
    if "\r" not in cleaned:
        return cleaned
    return "\n".join(line.rsplit("\r", 1)[-1] if "\r" in line else line for line in cleaned.split("\n"))


def _collapse_lines(text: str) -> str:
    lines = [line.rstrip(" \t") for line in text.split("\n")]
    out: list[str] = []
    blank_run = 0
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        if line == "":
            blank_run += 1
            if blank_run <= 1:
                out.append(line)
            i += 1
            continue
        blank_run = 0
        j = i + 1
        while j < n and lines[j] == line:
            j += 1
        run = j - i
        if run >= 4:
            out.append(line)
            out.append(f"[... repeated {run - 1} more times]")
        else:
            out.extend(lines[i:j])
        i = j
    return "\n".join(out)


def _cell(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _compact_json(text: str) -> str:
    stripped = text.strip()
    if not stripped or stripped[0] not in "[{":
        return text
    try:
        obj = json.loads(stripped)
    except ValueError:
        return text
    if (
        isinstance(obj, list)
        and len(obj) >= 5
        and all(isinstance(row, dict) for row in obj)
    ):
        keys = list(obj[0].keys())
        key_set = set(keys)
        if len(keys) >= 2 and all(set(row.keys()) == key_set for row in obj):
            primitive = True
            for row in obj:
                for k in keys:
                    v = row[k]
                    if v is not None and not isinstance(v, (bool, int, float, str)):
                        primitive = False
                        break
                    if isinstance(v, str) and ("\n" in v or "\r" in v or "\t" in v):
                        primitive = False
                        break
                if not primitive:
                    break
            if primitive and all("\n" not in str(k) and "\t" not in str(k) for k in keys):
                header = f"[{len(obj)} items: " + "\t".join(str(k) for k in keys) + "]"
                rows = ["\t".join(_cell(row[k]) for k in keys) for row in obj]
                tsv = header + "\n" + "\n".join(rows)
                if len(tsv) < len(text):
                    return tsv
    minified = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    if len(minified) <= int(len(text) * 0.85):
        return minified
    return text


def _lossless(text: str) -> str:
    cur = _strip_ansi_and_cr(text)
    cur = _collapse_lines(cur)
    cur = _compact_json(cur)
    return cur


def _looks_like_error(text: str) -> bool:
    head = text[:2000]
    return bool(_EXIT_NONZERO_RE.match(head) or _ERROR_LINE_RE.search(head))


class _HtmlTextExtractor(HTMLParser):
    _SKIP_TAGS = frozenset({"script", "style", "svg", "noscript"})
    _BLOCK_TAGS = frozenset({
        "p", "div", "br", "li", "tr", "td", "th", "h1", "h2", "h3", "h4", "h5", "h6",
        "section", "article", "header", "footer", "nav", "pre", "blockquote", "hr",
    })

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        low = tag.lower()
        if low in self._SKIP_TAGS:
            self._skip_depth += 1
        elif self._skip_depth == 0 and low in self._BLOCK_TAGS:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        low = tag.lower()
        if low in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif self._skip_depth == 0 and low in self._BLOCK_TAGS:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0 and data:
            self._parts.append(data)

    def extracted(self) -> str:
        raw = "".join(self._parts)
        lines = [re.sub(r"[ \t]+", " ", line).strip() for line in raw.splitlines()]
        compact: list[str] = []
        for line in lines:
            if line or (compact and compact[-1] != ""):
                compact.append(line)
        return "\n".join(compact).strip()


def _compress_html(text: str) -> str | None:
    low = text[:4096].lstrip().lower()
    is_html = low.startswith(("<!doctype html", "<html")) or (
        _HTML_DIV_RE.search(text) is not None and _HTML_BODY_OR_SCRIPT_RE.search(text) is not None
    )
    if not is_html:
        return None
    parser = _HtmlTextExtractor()
    parser.feed(text)
    parser.close()
    extracted = parser.extracted()
    if not extracted:
        return None
    return "[HTML text extracted (context_compress BETA)]\n" + extracted


def _compress_diff(text: str) -> str | None:
    lines = text.splitlines()
    if len(lines) <= 200:
        return None
    if not ("diff --git " in text or ("--- a/" in text and "+++ b/" in text)):
        return None
    sections: list[list[str]] = []
    cur: list[str] = []
    for line in lines:
        if line.startswith("diff --git ") and cur:
            sections.append(cur)
            cur = [line]
        else:
            cur.append(line)
    if cur:
        sections.append(cur)

    out: list[str] = []
    for sec in sections:
        header_end = 0
        while header_end < len(sec) and not sec[header_end].startswith("@@"):
            header_end += 1
        body = sec[header_end:]
        changed = [ln for ln in body if _DIFF_STAT_ADD_RE.match(ln) or _DIFF_STAT_DEL_RE.match(ln)]
        if len(changed) > 100 and len(body) > 70:
            adds = sum(1 for ln in body if _DIFF_STAT_ADD_RE.match(ln))
            dels = sum(1 for ln in body if _DIFF_STAT_DEL_RE.match(ln))
            omitted = len(body) - 65
            out.extend(sec[:header_end])
            out.extend(body[:40])
            out.append(f"[... {omitted} diff lines omitted (+{adds}/-{dels}) (context_compress BETA)]")
            out.extend(body[-25:])
        else:
            out.extend(sec)
    return "\n".join(out)


def _compress_search(text: str) -> str | None:
    lines = text.splitlines()
    if len(lines) < 40:
        return None
    parsed = [_SEARCH_LINE_RE.match(line) for line in lines]
    matches = sum(1 for m in parsed if m is not None)
    if matches < int(len(lines) * 0.6):
        return None

    groups: dict[str, list[str]] = {}
    order: list[str] = []
    trailing: list[str] = []
    for line, m in zip(lines, parsed):
        if m is None:
            if line.strip():
                trailing.append(line)
            continue
        path, lineno, content = m.group(1), m.group(2), m.group(3)
        if path not in groups:
            groups[path] = []
            order.append(path)
        groups[path].append(f"{lineno}:{content}")

    out: list[str] = []
    for path in order[:40]:
        hits = groups[path]
        out.append(f"## {path}")
        out.extend(hits[:15])
        if len(hits) > 15:
            out.append(f"[... {len(hits) - 15} more matches in {path}]")
    if len(order) > 40:
        out.append(f"[... {len(order) - 40} more files omitted (context_compress BETA)]")
    if trailing:
        out.extend(trailing[:5])
    return "\n".join(out)


def _compress_log(text: str) -> str | None:
    lines = text.splitlines()
    n = len(lines)
    if n < 60:
        return None
    log_hits = sum(1 for ln in lines if _LOG_LINE_RE.search(ln) or _ERROR_LINE_RE.search(ln))
    if log_hits < max(5, int(n * 0.2)):
        return None

    keep = [False] * n
    for i in range(min(25, n)):
        keep[i] = True
    for i in range(max(0, n - 35), n):
        keep[i] = True
    for i, ln in enumerate(lines):
        if _ERROR_LINE_RE.search(ln):
            for k in range(max(0, i - 3), min(n, i + 4)):
                keep[k] = True

    out: list[str] = []
    i = 0
    while i < n:
        if keep[i]:
            out.append(lines[i])
            i += 1
            continue
        j = i
        while j < n and not keep[j]:
            j += 1
        span = j - i
        if span >= 5:
            out.append(f"[... {span} lines omitted (context_compress BETA)]")
        else:
            out.extend(lines[i:j])
        i = j
    return "\n".join(out)


def _compress_plain(text: str) -> str | None:
    if len(text) < _MIN_PLAIN_CHARS:
        return None
    head_cut = text.rfind("\n", 0, 2500)
    if head_cut < 800:
        head_cut = 2500
    tail_start = len(text) - 2500
    tail_cut = text.find("\n", tail_start)
    if tail_cut == -1 or len(text) - tail_cut < 800:
        tail_cut = tail_start
    if head_cut >= tail_cut:
        return None

    middle = text[head_cut:tail_cut]
    middle_lines = middle.splitlines()
    highlights = [ln for ln in middle_lines if _ERROR_LINE_RE.search(ln)][:15]
    parts = [text[:head_cut].rstrip("\n")]
    parts.append(
        f"[... {len(middle_lines)} lines / {len(middle)} chars omitted (context_compress BETA)]"
    )
    if highlights:
        parts.append("\n".join(highlights))
    parts.append(text[tail_cut:].lstrip("\n"))
    return "\n".join(parts)


def compress_text(text: str, mode: str, tool_name: str | None = None) -> str:
    """Compress one tool output deterministically according to `mode` ("lossless" or "tool")."""
    global _CACHE_BYTES
    if mode == OFF or not text or len(text) < _MIN_COMPRESS_CHARS:
        return text
    if _is_excluded(tool_name):
        return text

    key = (mode, tool_name or "", text)
    with _CACHE_LOCK:
        cached = _CACHE.get(key)
        if cached is not None:
            _CACHE.move_to_end(key)
            return cached

    cur = _lossless(text)
    if mode == "tool" and len(cur) >= _MIN_LOSSY_CHARS:
        if not (len(cur) <= _ERROR_PROTECT_MAX_CHARS and _looks_like_error(cur)):
            for fn in (_compress_diff, _compress_html, _compress_search, _compress_log, _compress_plain):
                candidate = fn(cur)
                if candidate is not None:
                    cur = candidate
                    break

    saved = len(text) - len(cur)
    if saved <= 0 or (saved < _MIN_SAVINGS_CHARS and len(cur) > int(len(text) * 0.95)):
        result = text
    else:
        result = cur

    entry_bytes = len(text) + len(result)
    if entry_bytes <= _CACHE_MAX_BYTES // 2:
        with _CACHE_LOCK:
            if key not in _CACHE:
                _CACHE[key] = result
                _CACHE_BYTES += entry_bytes
                while len(_CACHE) > _CACHE_MAX_ENTRIES or _CACHE_BYTES > _CACHE_MAX_BYTES:
                    old_k, old_v = _CACHE.popitem(last=False)
                    _CACHE_BYTES -= len(old_k[2]) + len(old_v)
    return result


def _resolve_tool_names(messages: list[dict[str, Any]]) -> list[str | None]:
    """Resolve the tool name for each message (via _call_id, message name, or positional call pairing)."""
    by_id: dict[str, str] = {}
    for msg in messages:
        if msg.get("role") != "assistant":
            continue
        calls = msg.get("tool_calls")
        if not isinstance(calls, list):
            continue
        for call in calls:
            if not isinstance(call, dict):
                continue
            cid = call.get("_call_id")
            fn = call.get("function")
            tname = fn.get("name") if isinstance(fn, dict) else None
            if isinstance(cid, str) and cid and isinstance(tname, str) and tname:
                by_id[cid] = tname

    resolved: list[str | None] = [None] * len(messages)
    i = 0
    n = len(messages)
    while i < n:
        if messages[i].get("role") != "tool":
            i += 1
            continue
        j = i
        while j < n and messages[j].get("role") == "tool":
            j += 1
        # _order_chat_tool_results / _order_tool_results drop _call_id after aligning each tool run
        # positionally with the preceding assistant turn's tool_calls.
        run_calls: list[str | None] = []
        k = i - 1
        while k >= 0 and messages[k].get("role") == "assistant":
            calls = messages[k].get("tool_calls")
            if isinstance(calls, list):
                prefix: list[str | None] = []
                for call in calls:
                    fn = call.get("function") if isinstance(call, dict) else None
                    tname = fn.get("name") if isinstance(fn, dict) else None
                    prefix.append(tname if isinstance(tname, str) and tname else None)
                run_calls[:0] = prefix
            k -= 1
        positional_ok = len(run_calls) == (j - i)
        for offset, idx in enumerate(range(i, j)):
            msg = messages[idx]
            cid = msg.get("_call_id")
            if isinstance(cid, str) and cid in by_id:
                resolved[idx] = by_id[cid]
            elif isinstance(msg.get("name"), str) and msg["name"]:
                resolved[idx] = msg["name"]
            elif positional_ok:
                resolved[idx] = run_calls[offset]
        i = j
    return resolved


def _estimate_text_tokens(text: str, count_tokens: Callable[[str], int] | None = None) -> int:
    if not text:
        return 0
    if count_tokens is not None:
        return max(0, int(count_tokens(text)))
    return max(1, (len(text.encode("utf-8")) + 2) // 3)


def _estimate_message_tokens(
    msg: dict[str, Any], count_tokens: Callable[[str], int] | None = None
) -> int:
    """Deterministic, position-independent uncompressed token estimate for a single message."""
    total = 4
    content = msg.get("content")
    if isinstance(content, str):
        total += _estimate_text_tokens(content, count_tokens)
    elif isinstance(content, list):
        for part in content:
            if isinstance(part, str):
                total += _estimate_text_tokens(part, count_tokens)
            elif isinstance(part, dict):
                if isinstance(part.get("text"), str):
                    total += _estimate_text_tokens(part["text"], count_tokens)
                elif isinstance(part.get("content"), str):
                    total += _estimate_text_tokens(part["content"], count_tokens)
    for rkey in ("reasoning_content", "reasoning"):
        rval = msg.get(rkey)
        if isinstance(rval, str) and rval:
            total += _estimate_text_tokens(rval, count_tokens)
    calls = msg.get("tool_calls")
    if isinstance(calls, list):
        for call in calls:
            if not isinstance(call, dict):
                continue
            fn = call.get("function")
            if isinstance(fn, dict):
                if isinstance(fn.get("name"), str):
                    total += _estimate_text_tokens(fn["name"], count_tokens)
                args = fn.get("arguments")
                if isinstance(args, str):
                    total += _estimate_text_tokens(args, count_tokens)
                elif args is not None:
                    total += _estimate_text_tokens(
                        json.dumps(args, ensure_ascii=False, separators=(",", ":"), sort_keys=True),
                        count_tokens,
                    )
    return total


def auto_watermark_index(
    messages: list[dict[str, Any]],
    max_context: int,
    count_tokens: Callable[[str], int] | None = None,
) -> int:
    """First message index i* where cumulative uncompressed tokens exceed 75% of `max_context`.

    Because each message's uncompressed estimate depends only on that message itself and clients
    resend historical messages verbatim, i* is invariant across all subsequent turns once crossed,
    keeping both the 0..75% uncompressed prefix and the >= i* compressed suffix byte-identical in KV.
    """
    if max_context <= 0 or not messages:
        return len(messages)
    limit = int(max_context * AUTO_WATERMARK_RATIO)
    cum = 0
    for idx, msg in enumerate(messages):
        if isinstance(msg, dict):
            cum += _estimate_message_tokens(msg, count_tokens)
        if cum > limit:
            return idx
    return len(messages)


def compress_messages(
    messages: list[dict[str, Any]],
    cfg: dict[str, str] | str | None,
    *,
    max_context: int | None = None,
    count_tokens: Callable[[str], int] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return `(new_messages, stats)` with tool results compressed; fail-open on any unexpected error."""
    if not isinstance(cfg, dict):
        return messages, {"applied": False, "compressed": 0, "chars_before": 0, "chars_after": 0}
    mode = cfg.get("mode", OFF)
    if mode not in MODES:
        return messages, {"applied": False, "compressed": 0, "chars_before": 0, "chars_after": 0}
    try:
        start_idx = (
            auto_watermark_index(messages, int(max_context or 0), count_tokens)
            if mode == AUTO
            else 0
        )
        eff_mode = "tool" if mode == AUTO else mode
        if start_idx >= len(messages):
            return messages, {
                "applied": True,
                "compressed": 0,
                "chars_before": 0,
                "chars_after": 0,
                "watermark_index": start_idx,
            }
        tool_names = _resolve_tool_names(messages)
        out: list[dict[str, Any]] = []
        compressed = 0
        chars_before = 0
        chars_after = 0
        for idx, msg in enumerate(messages):
            if idx < start_idx or msg.get("role") != "tool":
                out.append(msg)
                continue
            tname = tool_names[idx]
            content = msg.get("content")
            if isinstance(content, str):
                new_text = compress_text(content, eff_mode, tname)
                if new_text != content:
                    compressed += 1
                    chars_before += len(content)
                    chars_after += len(new_text)
                    out.append({**msg, "content": new_text})
                else:
                    out.append(msg)
            elif isinstance(content, list):
                new_parts: list[Any] = []
                changed = False
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                        orig = part["text"]
                        new_text = compress_text(orig, eff_mode, tname)
                        if new_text != orig:
                            changed = True
                            compressed += 1
                            chars_before += len(orig)
                            chars_after += len(new_text)
                            new_parts.append({**part, "text": new_text})
                            continue
                    new_parts.append(part)
                out.append({**msg, "content": new_parts} if changed else msg)
            else:
                out.append(msg)
        return out, {
            "applied": True,
            "compressed": compressed,
            "chars_before": chars_before,
            "chars_after": chars_after,
        }
    except Exception:  # noqa: BLE001 - fail-open: never break an API request during compression
        return messages, {"applied": False, "compressed": 0, "chars_before": 0, "chars_after": 0, "error": True}

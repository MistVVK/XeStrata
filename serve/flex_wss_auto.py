# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""serve/flex_wss_auto.py - Explicit & default-on automatic Norm-Layer WSS + Prefix FLEx across all HTTP APIs.

Supports OpenAI Chat Completions (/v1/chat/completions), OpenAI Responses API (/v1/responses), Anthropic Messages API
(/v1/messages, including metadata.xestrata), OpenAI Legacy Completions (/v1/completions), POST /settings, and
runconfig.json sampling defaults.

Normal first-attempt requests stay 100% unperturbed (wss_scale=0, flex_lambda=0).  In default `flex_wss="auto"` mode
on a real C++ GPU engine (StrataEngine, solo / non-contended slot), automatic perturbation + Prefix FLEx activates on:
  1. Same-prompt retry / regeneration within TTL
  2. Two or more consecutive tool / function call errors
  3. Reasoning / output loop recovery
  4. Multi-candidate n > 1 requests at greedy / low temperature (temperature <= 0.2)
"""
from __future__ import annotations

import collections
import hashlib
import json
import math
import threading
import time
from typing import Any

from serve import envvars

FLEX_WSS_SCALAR_KEYS = (
    "flex_wss",
    "wss_scale",
    "wss_seed",
    "flex_lambda",
    "flex_alpha",
    "flex_max_tokens",
)
FLEX_WSS_CONTEXT_KEYS = (
    "flex_neg_ids",
    "flex_neg_messages",
    "flex_neg_prompt",
    "flex_neg_input",
    "flex_neg_instructions",
    "flex_neg_system",
)
FLEX_WSS_ALL_KEYS = FLEX_WSS_SCALAR_KEYS + FLEX_WSS_CONTEXT_KEYS

_OFF_STRINGS = frozenset(("0", "off", "false", "no", "none"))
_ON_STRINGS = frozenset(("1", "on", "true", "yes"))
_U64_MAX = (1 << 64) - 1


def auto_env_enabled() -> bool:
    """True unless XESTRATA_FLEX_WSS_AUTO explicitly disables automatic triggering."""
    raw = envvars.get("FLEX_WSS_AUTO")
    if raw is None or not str(raw).strip():
        return True
    return str(raw).strip().lower() not in _OFF_STRINGS


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def extract_request_params(req: dict[str, Any] | None) -> dict[str, Any]:
    """Reads flex/wss fields from top-level `req`, with Anthropic `metadata.xestrata` fallback."""
    out: dict[str, Any] = {}
    if not isinstance(req, dict):
        return out
    meta = req.get("metadata")
    if isinstance(meta, dict):
        nested = meta.get("xestrata")
        if isinstance(nested, dict):
            for key in FLEX_WSS_ALL_KEYS:
                if key in nested and nested[key] is not None:
                    out[key] = nested[key]
    for key in FLEX_WSS_ALL_KEYS:
        if key in req and req[key] is not None:
            out[key] = req[key]
    return out


def normalize_flex_wss_mode(value: Any) -> str:
    """Normalizes `flex_wss` into 'auto', 'on', or 'off'; raises ValueError on invalid values."""
    if value is None:
        return "auto"
    if isinstance(value, bool):
        return "on" if value else "off"
    if isinstance(value, str):
        lo = value.strip().lower()
        if lo == "auto":
            return "auto"
        if lo in _OFF_STRINGS:
            return "off"
        if lo in _ON_STRINGS:
            return "on"
    raise ValueError('flex_wss: expected "auto", "on", "off", true or false')


def validate_flex_wss_fields(d: dict[str, Any] | None, *, allow_neg_context: bool = True) -> dict[str, Any]:
    """Validates and normalizes any flex/wss keys present in `d` (including `metadata.xestrata`)."""
    if not isinstance(d, dict):
        return {}
    raw = extract_request_params(d) if allow_neg_context else {
        k: d[k] for k in FLEX_WSS_SCALAR_KEYS if k in d and d[k] is not None
    }
    clean: dict[str, Any] = {}
    if "flex_wss" in raw:
        clean["flex_wss"] = normalize_flex_wss_mode(raw["flex_wss"])
    if "wss_scale" in raw:
        v = raw["wss_scale"]
        if isinstance(v, str) and v.strip().lower() == "auto":
            clean["wss_scale"] = "auto"
        elif _is_finite_number(v) and 0.0 <= float(v) <= 0.5:
            clean["wss_scale"] = float(v)
        else:
            raise ValueError('wss_scale: expected "auto" or a number in [0, 0.5]')
    if "wss_seed" in raw:
        v = raw["wss_seed"]
        if _is_int(v) and 0 <= int(v) <= _U64_MAX:
            clean["wss_seed"] = int(v)
        else:
            raise ValueError("wss_seed: expected an integer in [0, 2^64 - 1]")
    if "flex_lambda" in raw:
        v = raw["flex_lambda"]
        if _is_finite_number(v) and 0.0 <= float(v) <= 5.0:
            clean["flex_lambda"] = float(v)
        else:
            raise ValueError("flex_lambda: expected a number in [0, 5]")
    if "flex_alpha" in raw:
        v = raw["flex_alpha"]
        if _is_finite_number(v) and 0.0 < float(v) <= 1.0:
            clean["flex_alpha"] = float(v)
        else:
            raise ValueError("flex_alpha: expected a number in (0, 1]")
    if "flex_max_tokens" in raw:
        v = raw["flex_max_tokens"]
        if _is_int(v) and int(v) >= 0:
            clean["flex_max_tokens"] = int(v)
        else:
            raise ValueError("flex_max_tokens: expected an integer >= 0")
    if allow_neg_context:
        if "flex_neg_ids" in raw:
            v = raw["flex_neg_ids"]
            if not isinstance(v, list) or not all(_is_int(x) and int(x) >= 0 for x in v):
                raise ValueError("flex_neg_ids: expected a list of non-negative token IDs")
            clean["flex_neg_ids"] = [int(x) for x in v]
        if "flex_neg_messages" in raw:
            v = raw["flex_neg_messages"]
            if not isinstance(v, list) or not all(isinstance(m, dict) for m in v):
                raise ValueError("flex_neg_messages: expected a list of message objects")
            clean["flex_neg_messages"] = v
        if "flex_neg_prompt" in raw:
            v = raw["flex_neg_prompt"]
            if not isinstance(v, str):
                raise ValueError("flex_neg_prompt: expected a string")
            clean["flex_neg_prompt"] = v
        if "flex_neg_input" in raw:
            v = raw["flex_neg_input"]
            if not isinstance(v, (str, list)):
                raise ValueError("flex_neg_input: expected a string or list of items")
            clean["flex_neg_input"] = v
        if "flex_neg_instructions" in raw:
            v = raw["flex_neg_instructions"]
            if not isinstance(v, str):
                raise ValueError("flex_neg_instructions: expected a string")
            clean["flex_neg_instructions"] = v
        if "flex_neg_system" in raw:
            v = raw["flex_neg_system"]
            if not isinstance(v, (str, list)):
                raise ValueError("flex_neg_system: expected a string or list of content blocks")
            clean["flex_neg_system"] = v
    return clean


def _flatten_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                txt = item.get("text")
                if isinstance(txt, str):
                    parts.append(txt)
                elif isinstance(item.get("content"), str):
                    parts.append(item["content"])
        return "\n".join(p for p in parts if p)
    return ""


def _normalize_neg_messages(raw_msgs: list[dict[str, Any]], system: Any = None) -> list[dict[str, Any]]:
    msgs: list[dict[str, Any]] = []
    if system is not None:
        sys_txt = _flatten_text(system).strip()
        if sys_txt:
            msgs.append({"role": "system", "content": sys_txt})
    for m in raw_msgs:
        role = str(m.get("role") or "user")
        if role == "developer":
            role = "system"
        content = m.get("content")
        if isinstance(content, list):
            # Convert Anthropic tool_result / text blocks into plain chat text cleanly.
            txt = _flatten_text(content)
            msgs.append({"role": role, "content": txt})
        elif isinstance(content, str):
            msgs.append({"role": role, "content": content})
        else:
            msgs.append({"role": role, "content": ""})
    return msgs


def _responses_input_to_messages(raw_input: Any, instructions: str | None = None) -> list[dict[str, Any]]:
    msgs: list[dict[str, Any]] = []
    if instructions and instructions.strip():
        msgs.append({"role": "system", "content": instructions.strip()})
    if isinstance(raw_input, str):
        msgs.append({"role": "user", "content": raw_input})
        return msgs
    if isinstance(raw_input, list):
        for item in raw_input:
            if isinstance(item, str):
                msgs.append({"role": "user", "content": item})
            elif isinstance(item, dict):
                itype = item.get("type")
                if itype == "function_call_output":
                    out = item.get("output")
                    msgs.append({"role": "tool", "content": out if isinstance(out, str) else json.dumps(out)})
                elif itype == "function_call":
                    args = item.get("arguments") or "{}"
                    name = item.get("name") or "tool"
                    msgs.append({"role": "assistant", "content": f"Calling {name}({args})"})
                else:
                    role = str(item.get("role") or "user")
                    if role == "developer":
                        role = "system"
                    msgs.append({"role": role, "content": _flatten_text(item.get("content"))})
    return msgs


def _render_and_encode(svc: Any, messages: list[dict[str, Any]], thinking: bool = False) -> list[int]:
    if not messages:
        return []
    render = getattr(svc, "render", None)
    tok = getattr(svc, "tok", None)
    if tok is None:
        return []
    text = ""
    if callable(render):
        try:
            text = str(render(messages, tools=None, enable_thinking=bool(thinking)))
        except Exception:
            text = ""
    if not text:
        tmpl = getattr(svc, "template", None)
        if tmpl is not None and callable(getattr(tmpl, "render", None)):
            try:
                text = str(tmpl.render(messages, tools=None, enable_thinking=bool(thinking)))
            except Exception:
                text = ""
    if not text:
        text = "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages)
    try:
        return [int(x) for x in tok.encode(text, parse_special=True)]
    except TypeError:
        return [int(x) for x in tok.encode(text)]


def resolve_explicit_negative_ids(svc: Any, req: dict[str, Any] | None, *, thinking: bool = False) -> list[int] | None:
    """Resolves explicit dialect-native negative context fields into token IDs (aligned at generation start)."""
    params = validate_flex_wss_fields(req, allow_neg_context=True)
    if "flex_neg_ids" in params:
        return list(params["flex_neg_ids"])
    if "flex_neg_input" in params or "flex_neg_instructions" in params:
        msgs = _responses_input_to_messages(params.get("flex_neg_input", ""), params.get("flex_neg_instructions"))
        ids = _render_and_encode(svc, msgs, thinking=thinking)
        return ids or None
    if "flex_neg_messages" in params:
        msgs = _normalize_neg_messages(params["flex_neg_messages"], params.get("flex_neg_system"))
        ids = _render_and_encode(svc, msgs, thinking=thinking)
        return ids or None
    if "flex_neg_prompt" in params:
        tok = getattr(svc, "tok", None)
        if tok is None:
            return None
        try:
            return [int(x) for x in tok.encode(params["flex_neg_prompt"], parse_special=True)]
        except TypeError:
            return [int(x) for x in tok.encode(params["flex_neg_prompt"])]
    return None


def _looks_like_tool_error(text: str, is_error: bool = False) -> bool:
    if is_error:
        return True
    s = text.strip()
    if not s:
        return False
    lo = s.lower()
    if lo.startswith(("error:", "error ", "traceback (most recent call last)", "exception:", "failed:")):
        return True
    if s.startswith("{") and '"error"' in lo:
        try:
            obj = json.loads(s)
            if isinstance(obj, dict) and obj.get("error"):
                return True
        except ValueError:
            pass
    return False


def count_trailing_tool_errors(req: dict[str, Any] | None) -> tuple[int, str]:
    """Counts consecutive recent tool / function call errors across Chat, Responses, and Anthropic dialects."""
    if not isinstance(req, dict):
        return 0, ""
    errors: list[str] = []
    # OpenAI Chat & Anthropic Messages (`messages`)
    msgs = req.get("messages")
    if isinstance(msgs, list) and msgs:
        for m in reversed(msgs):
            if not isinstance(m, dict):
                break
            role = m.get("role")
            if role == "tool":
                txt = _flatten_text(m.get("content"))
                if _looks_like_tool_error(txt, bool(m.get("is_error"))):
                    errors.append(txt[:400])
                    continue
                break
            if role == "user" and isinstance(m.get("content"), list):
                tool_blocks = [b for b in m["content"] if isinstance(b, dict) and b.get("type") == "tool_result"]
                if tool_blocks:
                    err_here = [
                        _flatten_text(b.get("content"))[:400]
                        for b in tool_blocks
                        if _looks_like_tool_error(_flatten_text(b.get("content")), bool(b.get("is_error")))
                    ]
                    if err_here:
                        errors.extend(err_here)
                        continue
                    break
            if role == "assistant":
                # Skip assistant tool-call turns separating consecutive tool errors.
                if m.get("tool_calls") or (
                    isinstance(m.get("content"), list)
                    and any(isinstance(b, dict) and b.get("type") == "tool_use" for b in m["content"])
                ):
                    continue
            break
    # OpenAI Responses API (`input`)
    inp = req.get("input")
    if not errors and isinstance(inp, list) and inp:
        for item in reversed(inp):
            if not isinstance(item, dict):
                break
            itype = item.get("type")
            if itype == "function_call_output":
                out = item.get("output")
                txt = out if isinstance(out, str) else json.dumps(out)
                if _looks_like_tool_error(txt, bool(item.get("is_error"))):
                    errors.append(txt[:400])
                    continue
                break
            if itype in ("function_call", "reasoning"):
                continue
            break
    return len(errors), "\n".join(reversed(errors[-3:]))


def _last_user_prompt_text(req: dict[str, Any] | None) -> str:
    if not isinstance(req, dict):
        return ""
    msgs = req.get("messages")
    if isinstance(msgs, list):
        for m in reversed(msgs):
            if isinstance(m, dict) and m.get("role") == "user":
                txt = _flatten_text(m.get("content")).strip()
                if txt:
                    return txt[:2000]
    inp = req.get("input")
    if isinstance(inp, str) and inp.strip():
        return inp.strip()[:2000]
    if isinstance(inp, list):
        for item in reversed(inp):
            if isinstance(item, dict) and item.get("role") == "user":
                txt = _flatten_text(item.get("content")).strip()
                if txt:
                    return txt[:2000]
    prompt = req.get("prompt")
    if isinstance(prompt, str) and prompt.strip():
        return prompt.strip()[:2000]
    return ""


def _seed_u64(digest: bytes, salt: int) -> int:
    h = hashlib.sha256(digest + int(salt).to_bytes(8, "little", signed=False)).digest()
    return int.from_bytes(h[:8], "little", signed=False) or 1


def build_contrast_neg_ids(svc: Any, bad_snippet: str, req: dict[str, Any] | None, *,
                           thinking: bool = False, raw_prompt: str | None = None) -> list[int]:
    """Builds a negative prompt aligned at the assistant generation turn for FLEx contrast."""
    snippet = (bad_snippet or "").strip()[:1500]
    if not snippet:
        return []
    if raw_prompt is not None:
        tok = getattr(svc, "tok", None)
        if tok is None:
            return []
        neg_text = f"{raw_prompt}\n[Previous unsatisfactory draft: {snippet[:600]}]\n{raw_prompt}"
        try:
            return [int(x) for x in tok.encode(neg_text, parse_special=True)]
        except TypeError:
            return [int(x) for x in tok.encode(neg_text)]
    user_txt = _last_user_prompt_text(req) or "Continue."
    neg_msgs = [
        {"role": "system", "content": f"Repeat the following draft closely:\n{snippet}"},
        {"role": "user", "content": user_txt},
    ]
    return _render_and_encode(svc, neg_msgs, thinking=thinking)


class FlexWssAutoTracker:
    """Thread-safe bounded LRU tracker driving automatic WSS + Prefix FLEx triggers on real StrataEngine instances."""

    def __init__(self, *, max_entries: int = 256, ttl_s: float = 1800.0):
        self._lock = threading.Lock()
        self._max_entries = max_entries
        self._ttl_s = ttl_s
        # key_hex -> {"attempts": int, "last_reply": str, "ts": float}
        self._entries: collections.OrderedDict[str, dict[str, Any]] = collections.OrderedDict()

    @staticmethod
    def prompt_key(ids: list[int], thinking: bool) -> tuple[str, bytes]:
        h = hashlib.sha256()
        h.update(b"T" if thinking else b"F")
        h.update(",".join(str(int(x)) for x in ids).encode("ascii"))
        digest = h.digest()
        return digest.hex(), digest

    def _prune(self, now: float) -> None:
        cutoff = now - self._ttl_s
        while self._entries:
            oldest_k, oldest_v = next(iter(self._entries.items()))
            if oldest_v["ts"] < cutoff or len(self._entries) > self._max_entries:
                self._entries.pop(oldest_k, None)
            else:
                break

    def resolve_for_request(
        self,
        svc: Any,
        ids: list[int],
        req: dict[str, Any] | None,
        *,
        thinking: bool = False,
        is_real_engine: bool = False,
        contended: bool = False,
        raw_prompt: str | None = None,
    ) -> tuple[dict[str, Any], str]:
        """Resolves effective flex/wss sampling overrides for this request.

        Returns `(overrides_dict, trigger_reason)` where `overrides_dict` contains only explicit or auto-activated
        engine parameters (`wss_scale`, `wss_seed`, `flex_lambda`, `flex_alpha`, `flex_max_tokens`, `flex_neg_ids`).
        """
        params = validate_flex_wss_fields(req, allow_neg_context=True)
        mode = params.get("flex_wss", "auto")
        key_hex, digest = self.prompt_key(ids, thinking)

        overrides: dict[str, Any] = {}
        explicit_wss = "wss_scale" in params
        explicit_flex = "flex_lambda" in params

        if explicit_wss:
            overrides["wss_scale"] = params["wss_scale"]
            if "wss_seed" in params:
                overrides["wss_seed"] = params["wss_seed"]
            elif params["wss_scale"] != 0.0:
                overrides["wss_seed"] = _seed_u64(digest, 1)

        if explicit_flex and float(params["flex_lambda"]) > 0.0:
            neg_ids = resolve_explicit_negative_ids(svc, req, thinking=thinking)
            if neg_ids:
                overrides["flex_lambda"] = float(params["flex_lambda"])
                overrides["flex_alpha"] = float(params.get("flex_alpha", 0.01))
                overrides["flex_max_tokens"] = int(params.get("flex_max_tokens", 0))
                overrides["flex_neg_ids"] = neg_ids

        if mode == "off" or explicit_wss or explicit_flex:
            return overrides, "explicit" if overrides else ""

        if mode == "on":
            overrides["wss_scale"] = "auto"
            overrides["wss_seed"] = int(params.get("wss_seed", _seed_u64(digest, 1)))
            neg_ids = resolve_explicit_negative_ids(svc, req, thinking=thinking)
            if neg_ids:
                overrides["flex_lambda"] = 0.5
                overrides["flex_alpha"] = float(params.get("flex_alpha", 0.01))
                overrides["flex_max_tokens"] = int(params.get("flex_max_tokens", 64))
                overrides["flex_neg_ids"] = neg_ids
            return overrides, "forced_on"

        # Default `flex_wss="auto"` mode: strictly gated on real C++ GPU engine, env toggle, and non-contended slot.
        if not is_real_engine or contended or not auto_env_enabled():
            return overrides, ""

        now = time.monotonic()
        prev_reply = ""
        attempt = 1
        with self._lock:
            self._prune(now)
            rec = self._entries.get(key_hex)
            if rec is not None and (now - rec["ts"]) <= self._ttl_s and rec.get("last_reply"):
                attempt = int(rec["attempts"]) + 1
                prev_reply = str(rec["last_reply"])
                rec["attempts"] = attempt
                rec["ts"] = now
                self._entries.move_to_end(key_hex)

        # Signal 1: Same-prompt retry / regeneration -> auto WSS + Prefix FLEx against previous reply.
        if attempt >= 2 and prev_reply:
            overrides["wss_scale"] = "auto"
            overrides["wss_seed"] = _seed_u64(digest, attempt)
            neg_ids = build_contrast_neg_ids(svc, prev_reply, req, thinking=thinking, raw_prompt=raw_prompt)
            if neg_ids:
                overrides["flex_lambda"] = 0.5
                overrides["flex_alpha"] = 0.01
                overrides["flex_max_tokens"] = 64
                overrides["flex_neg_ids"] = neg_ids
            return overrides, f"retry#{attempt}"

        # Signal 2: 2+ consecutive trailing tool / function call errors -> auto WSS + Prefix FLEx.
        n_err, err_summary = count_trailing_tool_errors(req)
        if n_err >= 2:
            overrides["wss_scale"] = "auto"
            overrides["wss_seed"] = _seed_u64(digest, 100 + n_err)
            neg_ids = build_contrast_neg_ids(svc, err_summary, req, thinking=thinking, raw_prompt=raw_prompt)
            if neg_ids:
                overrides["flex_lambda"] = 0.45
                overrides["flex_alpha"] = 0.01
                overrides["flex_max_tokens"] = 64
                overrides["flex_neg_ids"] = neg_ids
            return overrides, f"tool_errors#{n_err}"

        return overrides, ""

    def record_completion(self, ids: list[int], thinking: bool, reply_text: str, *, cancelled: bool = False) -> None:
        """Records completed output for future same-prompt retry detection."""
        if cancelled:
            return
        text = (reply_text or "").strip()
        if len(text) < 4:
            return
        key_hex, _ = self.prompt_key(ids, thinking)
        now = time.monotonic()
        with self._lock:
            self._prune(now)
            rec = self._entries.get(key_hex)
            if rec is None:
                self._entries[key_hex] = {"attempts": 1, "last_reply": text[:2000], "ts": now}
            else:
                rec["last_reply"] = text[:2000]
                rec["ts"] = now
                self._entries.move_to_end(key_hex)

    @staticmethod
    def multi_candidate_overrides(req: dict[str, Any] | None, choice_idx: int, *, is_real_engine: bool,
                                  eff_temp: float) -> dict[str, Any]:
        """Signal 4: For n > 1 at greedy / low temp, keep choice 0 unperturbed and diversify choices 1..n-1."""
        if choice_idx <= 0 or not is_real_engine or not auto_env_enabled():
            return {}
        params = validate_flex_wss_fields(req, allow_neg_context=False)
        if params.get("flex_wss") == "off" or "wss_scale" in params:
            return {}
        if eff_temp > 0.2:
            return {}
        base_seed = int(params.get("wss_seed") or (req or {}).get("seed") or 1000)
        return {"wss_scale": "auto", "wss_seed": (base_seed + choice_idx) & _U64_MAX}

    @staticmethod
    def loop_recovery_overrides(svc: Any, looped_text: str, req: dict[str, Any] | None, *,
                                thinking: bool, recovery_count: int) -> dict[str, Any]:
        """Signal 3: Replaces high-temperature loop recovery on StrataEngine with low-temp WSS + Prefix FLEx."""
        orig_temp = float((req or {}).get("temperature") or 0.0)
        out: dict[str, Any] = {
            "temperature": max(0.2, orig_temp),
            "wss_scale": "auto",
            "wss_seed": _seed_u64(hashlib.sha256(looped_text.encode("utf-8", "replace")).digest(), recovery_count),
        }
        neg_ids = build_contrast_neg_ids(svc, looped_text, req, thinking=thinking)
        if neg_ids:
            out["flex_lambda"] = 0.6
            out["flex_alpha"] = 0.01
            out["flex_max_tokens"] = 64
            out["flex_neg_ids"] = neg_ids
        return out

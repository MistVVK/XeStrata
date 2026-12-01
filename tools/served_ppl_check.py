#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Served vs offline perplexity (PPL) parity gate for XeStrata OpenAI-compatible servers.

Queries `POST /v1/completions` (`echo=true`, `logprobs=K`, `prompt_logprobs=K`, `max_tokens=0|1`) on a running
XeStrata server (or another OpenAI/vLLM-compatible server) to collect exact full-vocabulary per-token prompt
logprobs and compute served perplexity over arbitrary corpora (plain text, JSONL, JSON, `quant_quality` ID files,
or inline prompts), with optional `--chat-template` wrapping, `--eval-start-pos`, and explicit BOS verification.

Compares against an offline baseline JSON (`--ref-json`) or a second running baseline server (`--ref-base`):
  - Fail-closed relative PPL error gate (`--tol-pct`, default 1.0%; exits 1 on violation).
  - When per-token reference logprobs are present: mean KL divergence (nats/token), KL p99, top-1 agreement rate,
    and paired 32-token block-bootstrap 95% confidence intervals.
  - Writes a reusable JSON receipt (`--out`) and prints a concise summary table to stdout.

Examples:
  python tools/served_ppl_check.py --base http://127.0.0.1:8095 --corpus wt2=corpus.txt --out ref.json
  python tools/served_ppl_check.py --base http://127.0.0.1:8096 --corpus wt2=corpus.txt --ref-json ref.json \\
      --tol-pct 1.0 --out check.json
  python tools/served_ppl_check.py --base http://127.0.0.1:8096 --ref-base http://127.0.0.1:8095 \\
      --corpus data/quant_quality/v1/set.ids.json --max-prompt-tokens 128 --out ab.json
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import pathlib
import random
import re
import sys
import time
import urllib.error
import urllib.request
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serve import envvars  # noqa: E402

SCHEMA_VERSION = "xestrata.served_ppl_check.v1"
KNOWN_BOS_TOKENS = frozenset({"<bos>", "<s>", "<|begin_of_text|>", "<|startoftext|>"})
DEFAULT_CHAT_USER_PROMPT = "Continue the following passage verbatim."


class GateError(RuntimeError):
    """Fail-closed error during served PPL collection, alignment, or verification."""


def _normalize_base(url: str) -> str:
    cleaned = url.strip().rstrip("/")
    if cleaned.endswith("/v1"):
        cleaned = cleaned[:-3]
    if not cleaned.startswith(("http://", "https://")):
        raise GateError(f"invalid server URL (expected http:// or https://): {url!r}")
    return cleaned


def _resolve_api_key(explicit: str | None) -> str:
    if explicit is not None:
        return explicit.strip()
    return (envvars.get("API_KEY") or "").strip()


class ServerClient:
    """Minimal stdlib HTTP client for OpenAI-compatible `/v1/completions` and metadata probes."""

    def __init__(self, base: str, model: str | None = None, api_key: str = "", timeout_s: float = 600.0) -> None:
        self.base = _normalize_base(base)
        self.api_key = api_key
        self.timeout_s = timeout_s
        self.info = self._probe_info()
        self.model = model or self._discover_model()

    def _headers(self, json_body: bool = False) -> dict[str, str]:
        hdrs: dict[str, str] = {}
        if json_body:
            hdrs["Content-Type"] = "application/json"
        if self.api_key:
            hdrs["Authorization"] = f"Bearer {self.api_key}"
        return hdrs

    def _get_json(self, path: str, timeout_s: float = 15.0) -> Any | None:
        req = urllib.request.Request(self.base + path, headers=self._headers())
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8", errors="replace"))
        except Exception:  # noqa: BLE001 - optional metadata probe
            return None

    def _probe_info(self) -> dict[str, Any]:
        info: dict[str, Any] = {}
        health = self._get_json("/health")
        if isinstance(health, dict):
            if health.get("model"):
                info["health_model"] = str(health["model"])
            if health.get("max_context"):
                info["max_context"] = int(health["max_context"])
        props = self._get_json("/props")
        if isinstance(props, dict):
            if props.get("build_info"):
                info["build_info"] = str(props["build_info"])
            if props.get("model_alias"):
                info["model_alias"] = str(props["model_alias"])
            if isinstance(props.get("chat_template"), str):
                info["chat_template"] = props["chat_template"]
            dgs = props.get("default_generation_settings")
            if isinstance(dgs, dict) and dgs.get("n_ctx"):
                info["n_ctx"] = int(dgs["n_ctx"])
        return info

    def _discover_model(self) -> str:
        models = self._get_json("/v1/models")
        if isinstance(models, dict) and isinstance(models.get("data"), list) and models["data"]:
            first = models["data"][0]
            if isinstance(first, dict) and first.get("id"):
                return str(first["id"])
        if self.info.get("model_alias"):
            return str(self.info["model_alias"])
        if self.info.get("health_model"):
            return str(self.info["health_model"])
        return "default"

    def post_completions(self, payload: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            self.base + "/v1/completions",
            data=body,
            headers=self._headers(json_body=True),
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            raise GateError(f"POST {self.base}/v1/completions failed with HTTP {exc.code}: {detail}") from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise GateError(f"POST {self.base}/v1/completions transport error: {exc}") from None
        if not isinstance(data, dict):
            raise GateError("POST /v1/completions did not return a JSON object")
        return data

    def probe_token_count(self, text: str) -> int:
        resp = self.post_completions({
            "model": self.model,
            "prompt": text,
            "max_tokens": 0,
            "echo": False,
            "temperature": 0.0,
        })
        usage = resp.get("usage")
        if isinstance(usage, dict) and isinstance(usage.get("prompt_tokens"), int):
            return int(usage["prompt_tokens"])
        raise GateError("server response missing usage.prompt_tokens during prefix probe")

    def sanitized_info(self) -> dict[str, Any]:
        return {k: v for k, v in self.info.items() if k != "chat_template"}


# ------------------------------------------------------------------------------------------------ corpus loading
def _parse_corpus_spec(spec: str) -> tuple[str | None, pathlib.Path]:
    if "=" in spec:
        head, tail = spec.split("=", 1)
        if head and not pathlib.Path(spec).exists():
            return head.strip(), pathlib.Path(tail)
    return None, pathlib.Path(spec)


def _split_plain_text(text: str, window_chars: int) -> list[str]:
    stripped = text.strip()
    if not stripped:
        return []
    if window_chars > 0:
        out: list[str] = []
        for i in range(0, len(stripped), window_chars):
            chunk = stripped[i:i + window_chars].strip()
            if chunk:
                out.append(chunk)
        return out
    parts = [p.strip() for p in re.split(r"\n\s*\n+", stripped) if p.strip()]
    return parts if parts else [stripped]


def _window_from_obj(
    obj: Any,
    default_domain: str,
    idx: int,
    default_eval_start: int | None = None,
) -> dict[str, Any]:
    if isinstance(obj, str):
        return {
            "id": f"{default_domain}/{idx}",
            "domain": default_domain,
            "text": obj,
            "token_ids": None,
            "eval_start_pos": default_eval_start,
        }
    if isinstance(obj, list) and obj and all(isinstance(x, int) and not isinstance(x, bool) for x in obj):
        return {
            "id": f"{default_domain}/{idx}",
            "domain": default_domain,
            "text": None,
            "token_ids": [int(x) for x in obj],
            "eval_start_pos": default_eval_start,
        }
    if isinstance(obj, dict):
        dom = str(obj.get("domain") or obj.get("name") or default_domain)
        wid = str(obj.get("id") or f"{dom}/{idx}")
        ev_start = obj.get("eval_start_pos", default_eval_start)
        if ev_start is not None:
            if isinstance(ev_start, bool) or not isinstance(ev_start, int) or ev_start < 1:
                raise GateError(f"window {wid}: invalid eval_start_pos {ev_start!r}")
        raw_ids = obj.get("token_ids") if "token_ids" in obj else obj.get("ids")
        if raw_ids is not None:
            if not (isinstance(raw_ids, list) and raw_ids
                    and all(isinstance(x, int) and not isinstance(x, bool) for x in raw_ids)):
                raise GateError(f"window {wid}: token_ids/ids must be a non-empty list of integers")
            return {
                "id": wid,
                "domain": dom,
                "text": None,
                "token_ids": [int(x) for x in raw_ids],
                "eval_start_pos": ev_start,
            }
        text = obj.get("text") if "text" in obj else obj.get("prompt")
        if isinstance(text, str) and text:
            return {
                "id": wid,
                "domain": dom,
                "text": text,
                "token_ids": None,
                "eval_start_pos": ev_start,
            }
        msgs = obj.get("messages")
        if isinstance(msgs, list) and msgs:
            rendered = _render_messages_chatml(msgs)
            return {
                "id": wid,
                "domain": dom,
                "text": rendered,
                "token_ids": None,
                "eval_start_pos": ev_start,
            }
    raise GateError(f"unsupported corpus window entry at {default_domain}[{idx}]")


def _render_messages_chatml(messages: list[Any]) -> str:
    parts: list[str] = []
    for m in messages:
        if not isinstance(m, dict) or not isinstance(m.get("role"), str):
            raise GateError("messages entries must be objects with string 'role'")
        role = m["role"]
        content = m.get("content") or ""
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    return "".join(parts)


def load_corpus(
    corpus_specs: list[str],
    inline_prompts: list[str],
    window_chars: int = 0,
    max_windows: int = 0,
    max_prompt_tokens: int = 0,
) -> list[dict[str, Any]]:
    """Load evaluation windows from plain text, JSONL, JSON (`segments`/domain dict/list), or inline prompts."""
    windows: list[dict[str, Any]] = []
    for idx, p in enumerate(inline_prompts):
        if not p:
            continue
        dom = "default"
        text = p
        if "=" in p:
            head, tail = p.split("=", 1)
            if head and re.fullmatch(r"[A-Za-z0-9._-]+", head) and tail:
                dom, text = head, tail
        windows.append({
            "id": f"{dom}/prompt-{idx}",
            "domain": dom,
            "text": text,
            "token_ids": None,
            "eval_start_pos": None,
        })

    for spec in corpus_specs:
        dom_override, path = _parse_corpus_spec(spec)
        if not path.is_file():
            raise GateError(f"corpus file not found: {path}")
        default_dom = dom_override or path.stem
        suffix = path.suffix.lower()
        if suffix == ".jsonl":
            for i, raw in enumerate(path.read_text(encoding="utf-8").splitlines()):
                line = raw.strip()
                if not line:
                    continue
                obj = json.loads(line)
                windows.append(_window_from_obj(obj, default_dom, i))
        elif suffix == ".json":
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                for i, item in enumerate(data):
                    windows.append(_window_from_obj(item, default_dom, i))
            elif isinstance(data, dict):
                raw_meta = data.get("meta")
                meta: dict[str, Any] = raw_meta if isinstance(raw_meta, dict) else {}
                meta_start = meta.get("eval_start_pos")
                if "segments" in data and isinstance(data["segments"], list):
                    for i, seg in enumerate(data["segments"]):
                        w = _window_from_obj(seg, default_dom, i, default_eval_start=meta_start)
                        if dom_override:
                            w["domain"] = dom_override
                        windows.append(w)
                elif "windows" in data and isinstance(data["windows"], list):
                    for i, item in enumerate(data["windows"]):
                        w = _window_from_obj(item, default_dom, i, default_eval_start=meta_start)
                        if dom_override:
                            w["domain"] = dom_override
                        windows.append(w)
                elif "rows" in data and isinstance(data["rows"], list):
                    for i, item in enumerate(data["rows"]):
                        w = _window_from_obj(item, default_dom, i, default_eval_start=meta_start)
                        if dom_override:
                            w["domain"] = dom_override
                        windows.append(w)
                else:
                    found_any = False
                    for key, val in data.items():
                        if key == "meta" or not isinstance(val, list):
                            continue
                        dom = dom_override or str(key)
                        for i, item in enumerate(val):
                            windows.append(_window_from_obj(item, dom, i, default_eval_start=meta_start))
                            found_any = True
                    if not found_any:
                        raise GateError(f"{path}: unrecognized JSON corpus structure")
            else:
                raise GateError(f"{path}: JSON corpus must be a list or object")
        else:
            chunks = _split_plain_text(path.read_text(encoding="utf-8"), window_chars)
            for i, chunk in enumerate(chunks):
                windows.append({
                    "id": f"{default_dom}/{i}",
                    "domain": default_dom,
                    "text": chunk,
                    "token_ids": None,
                    "eval_start_pos": None,
                })

    if not windows:
        raise GateError("corpus is empty (pass --corpus FILE and/or --prompt TEXT)")

    if max_windows > 0:
        counts: dict[str, int] = {}
        trimmed: list[dict[str, Any]] = []
        for w in windows:
            d = w["domain"]
            counts[d] = counts.get(d, 0) + 1
            if counts[d] <= max_windows:
                trimmed.append(w)
        windows = trimmed

    if max_prompt_tokens > 0:
        for w in windows:
            if w["token_ids"] is not None and len(w["token_ids"]) > max_prompt_tokens:
                w["token_ids"] = w["token_ids"][:max_prompt_tokens]

    return windows


# ------------------------------------------------------------------------------------------------ chat template & BOS
def resolve_chat_template_wrap(
    mode: str,
    server_template: str | None,
    user_prompt: str,
    think: bool,
    custom_prefix: str | None,
    custom_suffix: str,
) -> tuple[str, str]:
    """Return `(prefix, suffix)` to wrap text windows when `--chat-template` is enabled."""
    if mode == "none":
        return "", ""
    if mode == "custom":
        if not custom_prefix:
            raise GateError("--chat-template custom requires --chat-template-prefix")
        return custom_prefix, custom_suffix
    if mode == "chatml":
        head = f"<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n"
        if not think:
            head += "<think>\n\n</think>\n\n"
        return head, custom_suffix
    if mode == "server":
        src = server_template or ""
        if "<|im_start|>" in src:
            head = f"<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n"
            if not think and "<think>" in src:
                head += "<think>\n\n</think>\n\n"
            return head, custom_suffix
        if "<start_of_turn>" in src:
            head = f"<bos><start_of_turn>user\n{user_prompt}<end_of_turn>\n<start_of_turn>model\n"
            return head, custom_suffix
        if "<|start_header_id|>" in src:
            head = (f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{user_prompt}"
                    "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n")
            return head, custom_suffix
        if "<|start|>" in src and "<|message|>" in src:
            head = f"<|start|>user<|message|>{user_prompt}<|end|><|start|>assistant"
            if not think:
                head += "<|channel|>analysis<|message|><|end|>"
            head += "<|channel|>final<|message|>"
            return head, custom_suffix
        raise GateError("cannot infer wrapper from server chat_template; pass --chat-template chatml or "
                        "--chat-template custom --chat-template-prefix ...")
    raise GateError(f"unsupported --chat-template mode: {mode!r}")


def verify_bos_policy(
    scored_windows: list[dict[str, Any]],
    bos_mode: str,
    bos_id: int | None,
    bos_token: str | None,
) -> dict[str, Any]:
    """Explicit BOS presence / absence / double-BOS check across all evaluated windows."""
    issues: list[str] = []
    first_tokens: list[dict[str, Any]] = []
    bos_present_count = 0
    double_bos_count = 0

    def is_bos(tid: int | None, tok: str | None) -> bool:
        if bos_id is not None:
            return tid == bos_id
        if bos_token is not None:
            return tok == bos_token
        return tok in KNOWN_BOS_TOKENS if tok is not None else False

    for w in scored_windows:
        tids = w.get("token_ids") or []
        toks = w.get("tokens") or []
        t0 = tids[0] if tids else None
        s0 = toks[0] if toks else None
        t1 = tids[1] if len(tids) > 1 else None
        s1 = toks[1] if len(toks) > 1 else None
        has_bos = is_bos(t0, s0)
        is_double = has_bos and is_bos(t1, s1)
        if has_bos:
            bos_present_count += 1
        if is_double:
            double_bos_count += 1
            issues.append(f"{w['id']}: duplicate BOS token at positions 0 and 1 ({t0!r}/{s0!r})")
        if bos_mode == "require" and not has_bos:
            issues.append(f"{w['id']}: expected BOS at position 0, got id={t0!r} token={s0!r}")
        elif bos_mode == "forbid" and has_bos:
            issues.append(f"{w['id']}: forbidden BOS at position 0 (id={t0!r} token={s0!r})")
        first_tokens.append({"id": w["id"], "first_token_id": t0, "first_token": s0, "has_bos": has_bos})

    return {
        "mode": bos_mode,
        "expected_bos_id": bos_id,
        "expected_bos_token": bos_token,
        "n_windows": len(scored_windows),
        "bos_present_windows": bos_present_count,
        "double_bos_windows": double_bos_count,
        "pass": len(issues) == 0,
        "issues": issues,
        "windows": first_tokens,
    }


# ------------------------------------------------------------------------------------------------ scoring
def _extract_window_scores(
    resp: dict[str, Any],
    expected_eval_start: int,
    input_ids: list[int] | None,
) -> dict[str, Any]:
    """Extract aligned token IDs, decoded tokens, per-position target logprobs, top-1, and top-K maps."""
    choices = resp.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise GateError("completions response missing choices[0]")
    choice = choices[0]
    raw_usage = resp.get("usage")
    usage: dict[str, Any] = raw_usage if isinstance(raw_usage, dict) else {}
    prompt_tokens = usage.get("prompt_tokens")

    plp = choice.get("prompt_logprobs")
    raw_lps = choice.get("logprobs")
    lps_obj: dict[str, Any] = raw_lps if isinstance(raw_lps, dict) else {}

    tokens: list[str] = []
    token_ids: list[int] | None = None
    if isinstance(lps_obj.get("tokens"), list):
        tokens = [str(x) for x in lps_obj["tokens"]]
    if isinstance(lps_obj.get("token_ids"), list) and all(isinstance(x, int) for x in lps_obj["token_ids"]):
        token_ids = [int(x) for x in lps_obj["token_ids"]]
    elif input_ids is not None:
        token_ids = list(input_ids)

    if isinstance(plp, list) and plp:
        n_prompt = len(plp)
        if token_ids is not None:
            token_ids = token_ids[:n_prompt]
        if tokens:
            tokens = tokens[:n_prompt]
        else:
            tokens = [""] * n_prompt
        if input_ids is not None and len(input_ids) != n_prompt:
            raise GateError(f"prompt_logprobs length {n_prompt} != input token count {len(input_ids)}")
        if expected_eval_start >= n_prompt:
            raise GateError(f"eval_start_pos ({expected_eval_start}) >= prompt token length ({n_prompt})")

        scored_lps: list[float] = []
        top1_keys: list[str | None] = []
        dists: list[dict[str, float]] = []
        scored_keys: list[str] = []
        for pos in range(expected_eval_start, n_prompt):
            entry = plp[pos]
            if not isinstance(entry, dict) or not entry:
                raise GateError(f"position {pos}: missing prompt_logprobs entry")
            if token_ids is not None:
                tkey = str(token_ids[pos])
                if tkey not in entry:
                    raise GateError(f"position {pos}: target token id {tkey} missing from prompt_logprobs")
                target_info = entry[tkey]
                target_lp = float(target_info["logprob"])
                if not tokens[pos] and isinstance(target_info.get("decoded_token"), str):
                    tokens[pos] = target_info["decoded_token"]
            else:
                if pos >= len(tokens):
                    raise GateError(f"position {pos}: missing token text to match prompt_logprobs")
                tok_str = tokens[pos]
                found = None
                for k_id, v_info in entry.items():
                    if isinstance(v_info, dict) and v_info.get("decoded_token") == tok_str:
                        found = (str(k_id), float(v_info["logprob"]))
                        break
                if found is None:
                    raise GateError(f"position {pos}: target token {tok_str!r} missing from prompt_logprobs")
                tkey, target_lp = found

            if not math.isfinite(target_lp):
                raise GateError(f"position {pos}: non-finite target logprob {target_lp!r}")

            dist: dict[str, float] = {}
            best_key: str | None = None
            best_lp = -math.inf
            for k_id, v_info in entry.items():
                if not isinstance(v_info, dict) or "logprob" not in v_info:
                    continue
                val = float(v_info["logprob"])
                if not math.isfinite(val):
                    raise GateError(f"position {pos}: non-finite logprob for token {k_id}")
                sk = str(k_id)
                dist[sk] = val
                if v_info.get("rank") == 1:
                    best_key, best_lp = sk, math.inf
                elif val > best_lp:
                    best_key, best_lp = sk, val
            if tkey not in dist:
                dist[tkey] = target_lp
            scored_lps.append(target_lp)
            top1_keys.append(best_key)
            dists.append(dist)
            scored_keys.append(tkey)
        return {
            "n_prompt_tokens": n_prompt,
            "eval_start_pos": expected_eval_start,
            "token_ids": token_ids,
            "tokens": tokens,
            "scored_keys": scored_keys,
            "scored_logprobs": scored_lps,
            "top1_keys": top1_keys,
            "distributions": dists,
        }

    # Fallback: standard OpenAI `echo=true, logprobs=K` without vLLM `prompt_logprobs`
    tok_lps = lps_obj.get("token_logprobs")
    top_lps = lps_obj.get("top_logprobs")
    if not isinstance(tok_lps, list) or not tok_lps:
        raise GateError("server returned neither prompt_logprobs nor logprobs.token_logprobs")
    n_prompt = int(prompt_tokens) if isinstance(prompt_tokens, int) and prompt_tokens > 0 else len(tok_lps)
    if n_prompt > len(tok_lps):
        raise GateError(f"usage.prompt_tokens ({n_prompt}) > len(token_logprobs) ({len(tok_lps)})")
    if expected_eval_start >= n_prompt:
        raise GateError(f"eval_start_pos ({expected_eval_start}) >= prompt token length ({n_prompt})")
    tokens = tokens[:n_prompt] if tokens else [f"<{i}>" for i in range(n_prompt)]
    if token_ids is not None:
        token_ids = token_ids[:n_prompt]

    scored_lps = []
    top1_keys = []
    dists = []
    scored_keys = []
    for pos in range(expected_eval_start, n_prompt):
        raw_lp = tok_lps[pos]
        if raw_lp is None or not math.isfinite(float(raw_lp)):
            raise GateError(f"position {pos}: missing or non-finite token_logprob {raw_lp!r}")
        target_lp = float(raw_lp)
        tkey = tokens[pos]
        dist = {tkey: target_lp}
        best_key = None
        best_lp = -math.inf
        if isinstance(top_lps, list) and pos < len(top_lps) and isinstance(top_lps[pos], dict):
            for alt_tok, alt_lp in top_lps[pos].items():
                val = float(alt_lp)
                if not math.isfinite(val):
                    raise GateError(f"position {pos}: non-finite top_logprob for {alt_tok!r}")
                dist[str(alt_tok)] = val
                if val > best_lp:
                    best_key, best_lp = str(alt_tok), val
        scored_lps.append(target_lp)
        top1_keys.append(best_key)
        dists.append(dist)
        scored_keys.append(tkey)
    return {
        "n_prompt_tokens": n_prompt,
        "eval_start_pos": expected_eval_start,
        "token_ids": token_ids,
        "tokens": tokens,
        "scored_keys": scored_keys,
        "scored_logprobs": scored_lps,
        "top1_keys": top1_keys,
        "distributions": dists,
    }


def evaluate_server(
    client: ServerClient,
    windows: list[dict[str, Any]],
    *,
    chat_template: str,
    chat_user_prompt: str,
    think: bool,
    chat_prefix: str | None,
    chat_suffix: str,
    eval_start_override: int | None,
    max_tokens: int,
    top_k: int,
) -> list[dict[str, Any]]:
    """Score every corpus window through `client`'s `POST /v1/completions`."""
    prefix, suffix = resolve_chat_template_wrap(
        chat_template,
        client.info.get("chat_template"),
        chat_user_prompt,
        think,
        chat_prefix,
        chat_suffix,
    )
    inferred_start: int | None = None
    if prefix and eval_start_override is None:
        inferred_start = max(1, client.probe_token_count(prefix))

    out: list[dict[str, Any]] = []
    for w in windows:
        t0 = time.perf_counter()
        input_ids: list[int] | None = w["token_ids"]
        if input_ids is not None:
            if prefix or suffix:
                raise GateError(f"{w['id']}: cannot apply --chat-template to pre-tokenized token_ids")
            prompt_payload: Any = input_ids
        else:
            prompt_payload = f"{prefix}{w['text']}{suffix}"

        ev_start = (eval_start_override if eval_start_override is not None
                    else w["eval_start_pos"] if w["eval_start_pos"] is not None
                    else inferred_start if inferred_start is not None
                    else 1)
        if ev_start < 1:
            raise GateError(f"{w['id']}: eval_start_pos must be >= 1, got {ev_start}")

        req_body: dict[str, Any] = {
            "model": client.model,
            "prompt": prompt_payload,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "echo": True,
            "logprobs": top_k,
            "prompt_logprobs": top_k,
        }
        if client.info.get("build_info", "").startswith("XeStrata") and ev_start > 1:
            req_body["eval_start_pos"] = ev_start
        resp = client.post_completions(req_body)
        parsed = _extract_window_scores(resp, ev_start, input_ids)
        scored_lps = parsed["scored_logprobs"]
        if not scored_lps:
            raise GateError(f"{w['id']}: zero scored tokens (prompt={parsed['n_prompt_tokens']}, "
                            f"eval_start_pos={ev_start})")
        mean_nll = -sum(scored_lps) / len(scored_lps)
        ppl = math.exp(mean_nll)
        elapsed_s = time.perf_counter() - t0
        out.append({
            "id": w["id"],
            "domain": w["domain"],
            "n_prompt_tokens": parsed["n_prompt_tokens"],
            "eval_start_pos": parsed["eval_start_pos"],
            "n_scored": len(scored_lps),
            "mean_nll": mean_nll,
            "served_ppl": ppl,
            "elapsed_s": round(elapsed_s, 3),
            "token_ids": parsed["token_ids"],
            "tokens": parsed["tokens"],
            "scored_keys": parsed["scored_keys"],
            "scored_logprobs": scored_lps,
            "top1_keys": parsed["top1_keys"],
            "distributions": parsed["distributions"],
        })
    return out


# ------------------------------------------------------------------------------------------------ stats & KL
def compute_position_kl(
    ref_dist: dict[str, float],
    cand_dist: dict[str, float],
    target_key: str,
) -> float:
    """Coarse-partition KL(P_ref || P_cand) in nats over observed ref support plus explicit residual tail mass.

    By the log-sum inequality this is non-negative, equals 0 iff distributions match on the observed support,
    and converges monotonically upward to full-vocabulary KL as top-K grows (without collapsing to 0 at K=1).
    """
    eps = 1e-12
    support = list(ref_dist.keys())
    if target_key not in ref_dist:
        return 0.0
    p_raw = {k: math.exp(min(0.0, float(ref_dist[k]))) for k in support}
    p_sum = sum(p_raw.values())
    if p_sum > 1.0:
        p_raw = {k: v / p_sum for k, v in p_raw.items()}
        p_sum = 1.0
    p_rest = max(0.0, 1.0 - p_sum)

    cand_probs = {k: math.exp(min(0.0, float(v))) for k, v in cand_dist.items()}
    cand_obs_sum = sum(cand_probs.values())
    if cand_obs_sum > 1.0:
        cand_probs = {k: v / cand_obs_sum for k, v in cand_probs.items()}
        cand_obs_sum = 1.0
    cand_min_p = min(cand_probs.values()) if cand_probs else eps
    missing = [k for k in support if k not in cand_probs]
    cand_rem = max(eps, 1.0 - cand_obs_sum)
    floor_p = max(eps, min(cand_min_p, cand_rem / (len(missing) + 1))) if missing else eps

    q_raw: dict[str, float] = {}
    for k in support:
        q_raw[k] = max(eps, cand_probs[k] if k in cand_probs else floor_p)
    q_sum = sum(q_raw.values())
    if p_rest > 0.0 and q_sum >= 1.0 - eps:
        scale = (1.0 - eps) / q_sum
        q_raw = {k: max(eps, v * scale) for k, v in q_raw.items()}
        q_sum = sum(q_raw.values())
    elif q_sum > 1.0:
        q_raw = {k: v / q_sum for k, v in q_raw.items()}
        q_sum = 1.0
    q_rest = max(eps, 1.0 - q_sum)

    kl = 0.0
    for k in support:
        pk = p_raw[k]
        if pk > 0.0:
            kl += pk * math.log(pk / max(q_raw[k], eps))
    if p_rest > 0.0:
        kl += p_rest * math.log(p_rest / q_rest)
    return max(0.0, kl)


def _percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return float("nan")
    idx = q * (len(sorted_vals) - 1)
    lo = int(math.floor(idx))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = idx - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def paired_block_bootstrap(
    window_series: list[tuple[list[float], list[float], list[float] | None]],
    *,
    block_size: int = 32,
    iters: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired contiguous block-bootstrap 95% confidence intervals (default 32-token blocks)."""
    blocks: list[tuple[int, float, float, float | None]] = []
    total_tokens = 0
    has_top1 = all(top1 is not None for _, _, top1 in window_series) and bool(window_series)
    for dnlls, kls, top1s in window_series:
        n = len(dnlls)
        total_tokens += n
        for start in range(0, n, block_size):
            end = min(n, start + block_size)
            cnt = end - start
            s_dnll = sum(dnlls[start:end])
            s_kl = sum(kls[start:end])
            s_t1 = sum(top1s[start:end]) if (has_top1 and top1s is not None) else None
            blocks.append((cnt, s_dnll, s_kl, s_t1))

    n_blocks = len(blocks)
    if n_blocks == 0 or total_tokens == 0:
        return {"block_size": block_size, "n_blocks": 0, "n_tokens": 0, "iters": iters, "seed": seed}

    rng = random.Random(seed)
    boot_dnll: list[float] = []
    boot_kl: list[float] = []
    boot_t1: list[float] = []
    for _ in range(iters):
        tot_n = 0
        tot_dnll = 0.0
        tot_kl = 0.0
        tot_t1 = 0.0
        for _ in range(n_blocks):
            cnt, s_dnll, s_kl, s_t1 = blocks[rng.randrange(n_blocks)]
            tot_n += cnt
            tot_dnll += s_dnll
            tot_kl += s_kl
            if has_top1 and s_t1 is not None:
                tot_t1 += s_t1
        boot_dnll.append(tot_dnll / tot_n)
        boot_kl.append(tot_kl / tot_n)
        if has_top1:
            boot_t1.append(tot_t1 / tot_n)

    boot_dnll.sort()
    boot_kl.sort()
    dnll_lo, dnll_hi = _percentile(boot_dnll, 0.025), _percentile(boot_dnll, 0.975)
    kl_lo, kl_hi = _percentile(boot_kl, 0.025), _percentile(boot_kl, 0.975)
    res: dict[str, Any] = {
        "block_size": block_size,
        "n_blocks": n_blocks,
        "n_tokens": total_tokens,
        "iters": iters,
        "seed": seed,
        "nll_diff_ci95": [round(dnll_lo, 6), round(dnll_hi, 6)],
        "nll_diff_excludes_zero": bool(dnll_lo > 0.0 or dnll_hi < 0.0),
        "ppl_rel_diff_pct_ci95": [
            round(100.0 * (math.exp(dnll_lo) - 1.0), 4),
            round(100.0 * (math.exp(dnll_hi) - 1.0), 4),
        ],
        "kl_nats_ci95": [round(kl_lo, 6), round(kl_hi, 6)],
    }
    if has_top1:
        boot_t1.sort()
        t1_lo, t1_hi = _percentile(boot_t1, 0.025), _percentile(boot_t1, 0.975)
        res["top1_agree_pct_ci95"] = [round(100.0 * t1_lo, 3), round(100.0 * t1_hi, 3)]
    return res


# ------------------------------------------------------------------------------------------------ reference parsing
def load_reference_json(path: pathlib.Path, arm: str | None) -> dict[str, Any]:
    """Load an offline reference JSON (prior receipt, `v2_gptq_kl.json` style, `quant_quality`, or flat baseline)."""
    if not path.is_file():
        raise GateError(f"reference JSON not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise GateError(f"{path}: reference JSON must be an object")

    # 1. Prior served_ppl_check.py receipt (with optional per-window token logprobs)
    if data.get("schema_version") == SCHEMA_VERSION or ("domains" in data and "windows" in data):
        domain_ppls: dict[str, float] = {}
        for dom, info in (data.get("domains") or {}).items():
            if isinstance(info, dict) and info.get("served_ppl") is not None:
                domain_ppls[str(dom)] = float(info["served_ppl"])
        overall_ppl = None
        if isinstance(data.get("overall"), dict) and data["overall"].get("served_ppl") is not None:
            overall_ppl = float(data["overall"]["served_ppl"])
        return {
            "kind": "receipt",
            "source": str(path),
            "domain_ppls": domain_ppls,
            "overall_ppl": overall_ppl,
            "windows": data.get("windows") if isinstance(data.get("windows"), list) else None,
        }

    # 2. vllm-hf-int4-g16-xpu `v2_gptq_kl.json` style: {"results": {"<arm>": {"<dom>": {"ppl": ...}}}}
    if isinstance(data.get("results"), dict):
        results = data["results"]
        if arm is not None:
            if arm not in results or not isinstance(results[arm], dict):
                raise GateError(f"{path}: --ref-arm {arm!r} not found in results keys {sorted(results)}")
            arm_data = results[arm]
        elif len(results) == 1:
            only_key = next(iter(results))
            arm_data = results[only_key]
        else:
            raise GateError(f"{path}: multiple arms in results {sorted(results)}; specify --ref-arm")
        domain_ppls = {}
        for dom, info in arm_data.items():
            if isinstance(info, dict) and info.get("ppl") is not None:
                domain_ppls[str(dom)] = float(info["ppl"])
        if not domain_ppls:
            raise GateError(f"{path}: no domain PPL entries found under selected arm")
        return {
            "kind": "offline_arm",
            "source": str(path),
            "arm": arm,
            "domain_ppls": domain_ppls,
            "overall_ppl": None,
            "windows": None,
        }

    # 3. `tools/quant_quality.py compare --json` style: {"<run>": {"<seg>": {"ppl": ..., "ppl_ref": ...}}}
    if arm is not None and arm in data and isinstance(data[arm], dict):
        seg_map = data[arm]
        domain_ppls = {}
        overall_ppl = None
        for seg, info in seg_map.items():
            if isinstance(info, dict) and info.get("ppl") is not None:
                if seg == "all":
                    overall_ppl = float(info["ppl"])
                else:
                    domain_ppls[str(seg)] = float(info["ppl"])
        if domain_ppls or overall_ppl is not None:
            return {
                "kind": "quant_quality",
                "source": str(path),
                "arm": arm,
                "domain_ppls": domain_ppls,
                "overall_ppl": overall_ppl,
                "windows": None,
            }

    # 4. Flat offline baseline JSON: {"ppl": ...} or {"domains": {"wt2": {"ppl": ...}}}
    domain_ppls = {}
    if isinstance(data.get("domains"), dict):
        for dom, info in data["domains"].items():
            if isinstance(info, (int, float)):
                domain_ppls[str(dom)] = float(info)
            elif isinstance(info, dict):
                val = info.get("ppl") if info.get("ppl") is not None else info.get("served_ppl")
                if val is not None:
                    domain_ppls[str(dom)] = float(val)
    overall_ppl = None
    for key in ("ppl", "offline_ppl", "served_ppl"):
        if data.get(key) is not None and isinstance(data[key], (int, float)):
            overall_ppl = float(data[key])
            break
    if not domain_ppls and overall_ppl is None:
        raise GateError(f"{path}: no recognizable PPL baseline fields found")
    return {
        "kind": "flat",
        "source": str(path),
        "domain_ppls": domain_ppls,
        "overall_ppl": overall_ppl,
        "windows": data.get("windows") if isinstance(data.get("windows"), list) else None,
    }


# ------------------------------------------------------------------------------------------------ comparison
def _align_windows(
    cand_windows: list[dict[str, Any]],
    ref_windows: list[dict[str, Any]],
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    if len(cand_windows) != len(ref_windows):
        raise GateError(f"window count mismatch: candidate has {len(cand_windows)}, reference has {len(ref_windows)}")
    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for cw, rw in zip(cand_windows, ref_windows):
        if cw["domain"] != rw["domain"]:
            raise GateError(f"domain mismatch at {cw['id']}: candidate={cw['domain']!r} vs ref={rw['domain']!r}")
        if cw["eval_start_pos"] != rw["eval_start_pos"]:
            raise GateError(f"eval_start_pos mismatch at {cw['id']}: "
                            f"candidate={cw['eval_start_pos']} vs ref={rw['eval_start_pos']}")
        if len(cw["scored_logprobs"]) != len(rw["scored_logprobs"]):
            raise GateError(f"scored token count mismatch at {cw['id']}: "
                            f"candidate={len(cw['scored_logprobs'])} vs ref={len(rw['scored_logprobs'])}")
        c_ids = cw.get("token_ids")
        r_ids = rw.get("token_ids")
        if c_ids is not None and r_ids is not None:
            if c_ids != r_ids:
                raise GateError(f"token_ids mismatch at {cw['id']}: candidate and reference tokenized differently")
        elif cw.get("tokens") and rw.get("tokens") and cw["tokens"] != rw["tokens"]:
            raise GateError(f"token text mismatch at {cw['id']}: candidate and reference tokenized differently")
        pairs.append((cw, rw))
    return pairs


def aggregate_and_compare(
    cand_windows: list[dict[str, Any]],
    ref: dict[str, Any] | None,
    *,
    tol_pct: float,
    max_kl: float | None,
    min_top1_pct: float | None,
    block_size: int,
    bootstrap_iters: int,
    bootstrap_seed: int,
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    """Aggregate per-domain and overall metrics and evaluate fail-closed gates."""
    domains_order: list[str] = []
    by_dom: dict[str, list[dict[str, Any]]] = {}
    for w in cand_windows:
        d = w["domain"]
        if d not in by_dom:
            domains_order.append(d)
            by_dom[d] = []
        by_dom[d].append(w)

    ref_by_id: dict[str, dict[str, Any]] | None = None
    if ref is not None and ref.get("windows") is not None:
        pairs = _align_windows(cand_windows, ref["windows"])
        ref_by_id = {cw["id"]: rw for cw, rw in pairs}

    fail_reasons: list[str] = []
    domain_reports: dict[str, Any] = {}

    def summarize(label: str, group: list[dict[str, Any]], ref_ppl_scalar: float | None) -> dict[str, Any]:
        all_lps = [lp for w in group for lp in w["scored_logprobs"]]
        n_tok = len(all_lps)
        mean_nll = -sum(all_lps) / n_tok
        served_ppl = math.exp(mean_nll)
        entry: dict[str, Any] = {
            "n_windows": len(group),
            "n_tokens": n_tok,
            "mean_nll": round(mean_nll, 6),
            "served_ppl": round(served_ppl, 6),
            "pass": True,
        }

        if ref_by_id is not None:
            ref_lps_all: list[float] = []
            kls_all: list[float] = []
            dnlls_all: list[float] = []
            abs_diffs: list[float] = []
            t1_matches = 0
            t1_total = 0
            win_series: list[tuple[list[float], list[float], list[float] | None]] = []
            for cw in group:
                rw = ref_by_id[cw["id"]]
                c_lps = cw["scored_logprobs"]
                r_lps = rw["scored_logprobs"]
                c_keys = cw.get("scored_keys") or [str(i) for i in range(len(c_lps))]
                c_dists = cw.get("distributions")
                r_dists = rw.get("distributions")
                c_t1 = cw.get("top1_keys")
                r_t1 = rw.get("top1_keys")
                w_dnlls: list[float] = []
                w_kls: list[float] = []
                w_t1s: list[float] = []
                has_w_t1 = (isinstance(c_t1, list) and isinstance(r_t1, list)
                            and len(c_t1) == len(c_lps) and len(r_t1) == len(r_lps)
                            and all(x is not None for x in c_t1) and all(x is not None for x in r_t1))
                for idx in range(len(c_lps)):
                    cl = float(c_lps[idx])
                    rl = float(r_lps[idx])
                    ref_lps_all.append(rl)
                    dnll = (-cl) - (-rl)
                    w_dnlls.append(dnll)
                    dnlls_all.append(dnll)
                    abs_diffs.append(abs(cl - rl))
                    tkey = c_keys[idx]
                    cd = c_dists[idx] if (isinstance(c_dists, list) and idx < len(c_dists)) else {tkey: cl}
                    rd = r_dists[idx] if (isinstance(r_dists, list) and idx < len(r_dists)) else {tkey: rl}
                    kl_val = compute_position_kl(rd, cd, tkey)
                    w_kls.append(kl_val)
                    kls_all.append(kl_val)
                    if has_w_t1 and c_t1 is not None and r_t1 is not None:
                        matched = 1.0 if str(c_t1[idx]) == str(r_t1[idx]) else 0.0
                        w_t1s.append(matched)
                        t1_matches += int(matched)
                        t1_total += 1
                win_series.append((w_dnlls, w_kls, w_t1s if has_w_t1 else None))

            ref_mean_nll = -sum(ref_lps_all) / len(ref_lps_all)
            ref_ppl = math.exp(ref_mean_nll)
            rel_diff_pct = 100.0 * abs(served_ppl - ref_ppl) / ref_ppl
            mean_kl = sum(kls_all) / len(kls_all)
            sorted_kls = sorted(kls_all)
            kl_p99 = _percentile(sorted_kls, 0.99)
            mean_dnll = sum(dnlls_all) / len(dnlls_all)
            mean_abs_diff = sum(abs_diffs) / len(abs_diffs)
            entry.update({
                "ref_mean_nll": round(ref_mean_nll, 6),
                "ref_ppl": round(ref_ppl, 6),
                "rel_diff_pct": round(rel_diff_pct, 4),
                "mean_nll_diff_nats": round(mean_dnll, 6),
                "mean_abs_logprob_diff": round(mean_abs_diff, 6),
                "mean_kl_nats": round(mean_kl, 6),
                "kl_p99_nats": round(kl_p99, 6),
                "bootstrap_ci95": paired_block_bootstrap(
                    win_series,
                    block_size=block_size,
                    iters=bootstrap_iters,
                    seed=bootstrap_seed,
                ),
            })
            if t1_total > 0:
                entry["top1_agree_pct"] = round(100.0 * t1_matches / t1_total, 3)
            if rel_diff_pct > tol_pct:
                entry["pass"] = False
                fail_reasons.append(f"{label}: rel PPL diff {rel_diff_pct:.4f}% > tol {tol_pct:.4f}% "
                                    f"(served {served_ppl:.4f} vs ref {ref_ppl:.4f})")
            if max_kl is not None and mean_kl > max_kl:
                entry["pass"] = False
                fail_reasons.append(f"{label}: mean KL {mean_kl:.6f} nats > max {max_kl:.6f}")
            if min_top1_pct is not None and t1_total > 0:
                t1_pct = 100.0 * t1_matches / t1_total
                if t1_pct < min_top1_pct:
                    entry["pass"] = False
                    fail_reasons.append(f"{label}: top-1 agree {t1_pct:.2f}% < min {min_top1_pct:.2f}%")
        elif ref_ppl_scalar is not None:
            if ref_ppl_scalar <= 0.0 or not math.isfinite(ref_ppl_scalar):
                raise GateError(f"{label}: invalid reference PPL {ref_ppl_scalar!r}")
            rel_diff_pct = 100.0 * abs(served_ppl - ref_ppl_scalar) / ref_ppl_scalar
            entry.update({
                "ref_ppl": round(ref_ppl_scalar, 6),
                "rel_diff_pct": round(rel_diff_pct, 4),
            })
            if rel_diff_pct > tol_pct:
                entry["pass"] = False
                fail_reasons.append(f"{label}: rel PPL diff {rel_diff_pct:.4f}% > tol {tol_pct:.4f}% "
                                    f"(served {served_ppl:.4f} vs ref {ref_ppl_scalar:.4f})")
        return entry

    ref_dom_ppls = (ref or {}).get("domain_ppls") or {}
    ref_overall_ppl = (ref or {}).get("overall_ppl")
    if ref is not None and ref_by_id is None:
        # Fail closed when a scalar reference JSON matches zero evaluated domains and has no overall PPL.
        matched = [d for d in domains_order if d in ref_dom_ppls]
        if not matched and ref_overall_ppl is None:
            raise GateError(f"reference JSON has no matching domains for {domains_order} "
                            f"(reference domains: {sorted(ref_dom_ppls)})")
        if matched and len(matched) < len(domains_order):
            missing = [d for d in domains_order if d not in ref_dom_ppls]
            raise GateError(f"reference JSON missing evaluated domains: {missing}")

    for dom in domains_order:
        scalar = ref_dom_ppls.get(dom)
        if scalar is None and len(domains_order) == 1:
            scalar = ref_overall_ppl
        domain_reports[dom] = summarize(dom, by_dom[dom], scalar)

    overall = summarize("overall", cand_windows, ref_overall_ppl)
    if any(not d["pass"] for d in domain_reports.values()):
        overall["pass"] = False
    return domain_reports, overall, fail_reasons


def _corpus_fingerprint(windows: list[dict[str, Any]]) -> str:
    h = hashlib.sha256()
    for w in windows:
        h.update(f"{w['id']}|{w['domain']}|{w['eval_start_pos']}|".encode("utf-8"))
        if w.get("token_ids") is not None:
            h.update(",".join(str(x) for x in w["token_ids"]).encode("ascii"))
        else:
            h.update("".join(w.get("tokens") or []).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()[:16]


def _print_summary(
    domains: dict[str, Any],
    overall: dict[str, Any],
    bos_check: dict[str, Any],
    verdict: bool,
    fail_reasons: list[str],
) -> None:
    hdr = (f"{'domain':16s} {'tokens':>7s} {'served_ppl':>11s} {'ref_ppl':>11s} {'rel_err%':>9s} "
           f"{'mean_kl':>9s} {'top1%':>7s} {'dNLL 95% CI':>21s} {'status':>6s}")
    print(hdr)
    print("-" * len(hdr))
    rows = [(d, domains[d]) for d in domains]
    if len(domains) > 1:
        rows.append(("overall", overall))
    for name, info in rows:
        ref_s = f"{info['ref_ppl']:11.4f}" if "ref_ppl" in info else f"{'-':>11s}"
        rel_s = f"{info['rel_diff_pct']:8.4f}%" if "rel_diff_pct" in info else f"{'-':>9s}"
        kl_s = f"{info['mean_kl_nats']:9.6f}" if "mean_kl_nats" in info else f"{'-':>9s}"
        t1_s = f"{info['top1_agree_pct']:6.2f}%" if "top1_agree_pct" in info else f"{'-':>7s}"
        ci = (info.get("bootstrap_ci95") or {}).get("nll_diff_ci95")
        ci_s = f"[{ci[0]:+.5f}, {ci[1]:+.5f}]" if ci else f"{'-':>21s}"
        st_s = "PASS" if info.get("pass", True) else "FAIL"
        print(f"{name[:16]:16s} {info['n_tokens']:7d} {info['served_ppl']:11.4f} {ref_s} {rel_s} "
              f"{kl_s} {t1_s} {ci_s:>21s} {st_s:>6s}")
    bos_s = "PASS" if bos_check["pass"] else "FAIL"
    print(f"BOS check ({bos_check['mode']}): {bos_s} "
          f"(present {bos_check['bos_present_windows']}/{bos_check['n_windows']}, "
          f"duplicate {bos_check['double_bos_windows']})")
    print(f"GATE: {'PASS' if verdict else 'FAIL'}", flush=True)
    for reason in fail_reasons:
        print(f"  - {reason}", file=sys.stderr, flush=True)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Served vs offline PPL parity gate for XeStrata / OpenAI-compatible servers.",
    )
    ap.add_argument("--base", required=True, help="Target server base URL (e.g. http://127.0.0.1:8095)")
    ap.add_argument("--model", default=None, help="Target model ID (auto-discovered via /v1/models when omitted)")
    ap.add_argument("--api-key", default=None, help="Target Bearer API key (falls back to XESTRATA_API_KEY)")
    ap.add_argument("--corpus", action="append", default=[], metavar="[DOMAIN=]PATH",
                    help="Corpus file (.txt, .jsonl, .json, or quant_quality set.ids.json); repeatable")
    ap.add_argument("--prompt", action="append", default=[], metavar="[DOMAIN=]TEXT",
                    help="Inline prompt text to evaluate; repeatable")
    ap.add_argument("--window-chars", type=int, default=0,
                    help="Split plain-text corpus files into fixed char chunks (0: paragraph split)")
    ap.add_argument("--max-windows", type=int, default=0,
                    help="Maximum windows per domain to score (0: all)")
    ap.add_argument("--max-prompt-tokens", type=int, default=0,
                    help="Truncate pre-tokenized token_ids windows to at most N tokens (0: unlimited)")
    ap.add_argument("--chat-template", choices=["none", "chatml", "server", "custom"], default="none",
                    help="Wrap plain-text windows in a chat template before scoring (default: none)")
    ap.add_argument("--chat-user-prompt", default=DEFAULT_CHAT_USER_PROMPT,
                    help="User message text when --chat-template wraps text windows")
    ap.add_argument("--chat-template-prefix", default=None,
                    help="Explicit prefix string for --chat-template custom")
    ap.add_argument("--chat-template-suffix", default="",
                    help="Optional suffix string appended after text when --chat-template is active")
    ap.add_argument("--think", action="store_true",
                    help="Keep thinking open in chatml/server template wrap (default: closed empty think block)")
    ap.add_argument("--eval-start-pos", type=int, default=None,
                    help="Explicit first scored token index (>= 1; overrides corpus/template default)")
    ap.add_argument("--bos-mode", choices=["ignore", "require", "forbid"], default="ignore",
                    help="Explicit BOS verification policy on position 0 (default: ignore; duplicate BOS always fails)")
    ap.add_argument("--bos-id", type=int, default=None, help="Expected BOS token ID for --bos-mode")
    ap.add_argument("--bos-token", default=None, help="Expected BOS token text for --bos-mode")
    ap.add_argument("--max-tokens", type=int, choices=[0, 1], default=0,
                    help="max_tokens sent to /v1/completions (default: 0; use 1 for servers requiring >= 1)")
    ap.add_argument("--top-logprobs", type=int, default=5,
                    help="Top-K logprobs per prompt position for KL estimation (1..20, default: 5)")
    ap.add_argument("--timeout", type=float, default=600.0, help="Per-request HTTP timeout in seconds (default: 600)")

    ref_grp = ap.add_mutually_exclusive_group()
    ref_grp.add_argument("--ref-json", default=None, metavar="PATH",
                         help="Offline baseline JSON or prior served_ppl_check.py receipt JSON")
    ref_grp.add_argument("--ref-base", default=None, metavar="URL",
                         help="Second baseline server base URL for live side-by-side comparison")
    ap.add_argument("--ref-model", default=None, help="Baseline model ID for --ref-base")
    ap.add_argument("--ref-api-key", default=None, help="Baseline Bearer API key for --ref-base")
    ap.add_argument("--ref-arm", default=None, help="Arm name inside multi-arm --ref-json (e.g. V2_GPTQ_AUTO)")

    ap.add_argument("--tol-pct", type=float, default=1.0,
                    help="Maximum allowed relative PPL error in percent (default: 1.0)")
    ap.add_argument("--max-kl", type=float, default=None,
                    help="Optional fail-closed ceiling on mean KL divergence in nats/token")
    ap.add_argument("--min-top1-pct", type=float, default=None,
                    help="Optional fail-closed floor on top-1 agreement in percent")
    ap.add_argument("--block-size", type=int, default=32,
                    help="Contiguous token block size for paired block-bootstrap 95%% CI (default: 32)")
    ap.add_argument("--bootstrap-iters", type=int, default=2000,
                    help="Bootstrap resample iterations (default: 2000)")
    ap.add_argument("--bootstrap-seed", type=int, default=42, help="Deterministic RNG seed for bootstrap (default: 42)")
    ap.add_argument("--compact-out", action="store_true",
                    help="Omit per-token top-K distributions from --out JSON to shrink receipt size")
    ap.add_argument("--out", default=None, metavar="PATH", help="Output JSON receipt path")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if not 1 <= args.top_logprobs <= 20:
        ap.error("--top-logprobs must be between 1 and 20")
    if args.tol_pct < 0.0 or not math.isfinite(args.tol_pct):
        ap.error("--tol-pct must be a finite number >= 0")
    if args.block_size < 1:
        ap.error("--block-size must be >= 1")
    if args.eval_start_pos is not None and args.eval_start_pos < 1:
        ap.error("--eval-start-pos must be >= 1")

    try:
        windows = load_corpus(
            args.corpus,
            args.prompt,
            window_chars=args.window_chars,
            max_windows=args.max_windows,
            max_prompt_tokens=args.max_prompt_tokens,
        )
        client = ServerClient(
            args.base,
            model=args.model,
            api_key=_resolve_api_key(args.api_key),
            timeout_s=args.timeout,
        )
        cand_scored = evaluate_server(
            client,
            windows,
            chat_template=args.chat_template,
            chat_user_prompt=args.chat_user_prompt,
            think=args.think,
            chat_prefix=args.chat_template_prefix,
            chat_suffix=args.chat_template_suffix,
            eval_start_override=args.eval_start_pos,
            max_tokens=args.max_tokens,
            top_k=args.top_logprobs,
        )
        bos_check = verify_bos_policy(cand_scored, args.bos_mode, args.bos_id, args.bos_token)

        ref: dict[str, Any] | None = None
        ref_meta: dict[str, Any] | None = None
        if args.ref_json:
            ref = load_reference_json(pathlib.Path(args.ref_json), args.ref_arm)
            ref_meta = {"kind": ref["kind"], "source": ref["source"], "arm": ref.get("arm")}
        elif args.ref_base:
            ref_client = ServerClient(
                args.ref_base,
                model=args.ref_model,
                api_key=_resolve_api_key(args.ref_api_key),
                timeout_s=args.timeout,
            )
            ref_scored = evaluate_server(
                ref_client,
                windows,
                chat_template=args.chat_template,
                chat_user_prompt=args.chat_user_prompt,
                think=args.think,
                chat_prefix=args.chat_template_prefix,
                chat_suffix=args.chat_template_suffix,
                eval_start_override=args.eval_start_pos,
                max_tokens=args.max_tokens,
                top_k=args.top_logprobs,
            )
            ref_bos = verify_bos_policy(ref_scored, args.bos_mode, args.bos_id, args.bos_token)
            if not ref_bos["pass"]:
                raise GateError("reference server failed BOS check: " + "; ".join(ref_bos["issues"]))
            ref = {
                "kind": "live_server",
                "source": ref_client.base,
                "domain_ppls": {},
                "overall_ppl": None,
                "windows": ref_scored,
            }
            ref_meta = {
                "kind": "live_server",
                "base": ref_client.base,
                "model": ref_client.model,
                "server_info": ref_client.sanitized_info(),
            }

        domains, overall, fail_reasons = aggregate_and_compare(
            cand_scored,
            ref,
            tol_pct=args.tol_pct,
            max_kl=args.max_kl,
            min_top1_pct=args.min_top1_pct,
            block_size=args.block_size,
            bootstrap_iters=args.bootstrap_iters,
            bootstrap_seed=args.bootstrap_seed,
        )
        if not bos_check["pass"]:
            fail_reasons.extend(bos_check["issues"])
        verdict = bool(overall["pass"] and bos_check["pass"] and not fail_reasons)

        windows_out: list[dict[str, Any]] = []
        for w in cand_scored:
            row = dict(w)
            if args.compact_out:
                row.pop("distributions", None)
            windows_out.append(row)

        receipt: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "base": client.base,
            "model": client.model,
            "server_info": client.sanitized_info(),
            "corpus_sha256_16": _corpus_fingerprint(cand_scored),
            "reference": ref_meta,
            "config": {
                "tol_pct": args.tol_pct,
                "max_kl": args.max_kl,
                "min_top1_pct": args.min_top1_pct,
                "max_tokens": args.max_tokens,
                "top_logprobs": args.top_logprobs,
                "chat_template": args.chat_template,
                "eval_start_pos": args.eval_start_pos,
                "bos_mode": args.bos_mode,
                "bos_id": args.bos_id,
                "bos_token": args.bos_token,
                "block_size": args.block_size,
                "bootstrap_iters": args.bootstrap_iters,
                "bootstrap_seed": args.bootstrap_seed,
            },
            "bos_check": bos_check,
            "domains": domains,
            "overall": overall,
            "pass": verdict,
            "fail_reasons": fail_reasons,
            "windows": windows_out,
        }
        if args.out:
            out_path = pathlib.Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        _print_summary(domains, overall, bos_check, verdict, fail_reasons)
        return 0 if verdict else 1
    except GateError as exc:
        print(f"[xestrata-served-ppl] ERROR: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

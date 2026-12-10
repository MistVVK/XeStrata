# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Thin coding-agent harness launcher (`xestrata agent <harness>`).

Probes a running XeStrata server via GET /v1/capabilities (falling back to /v1/status or /v1/models),
validates protocol requirements fail-closed, and runs the chosen harness using environment variables and
CLI arguments only (never modifying the user's harness config files).
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from serve import envvars

DEFAULT_URL = "http://127.0.0.1:8095"
DEFAULT_API_KEY = "xestrata"


@dataclass(frozen=True)
class HarnessSpec:
    name: str
    binary: str
    required_endpoint: str
    protocol: str  # "anthropic" | "responses" | "openai"
    description: str


HARNESSES: dict[str, HarnessSpec] = {
    "claude": HarnessSpec("claude", "claude", "/v1/messages", "anthropic", "Claude Code (/v1/messages)"),
    "codex": HarnessSpec("codex", "codex", "/v1/responses", "responses", "Codex CLI (/v1/responses)"),
    "opencode": HarnessSpec(
        "opencode", "opencode", "/v1/chat/completions", "openai", "OpenCode (/v1/chat/completions)"),
    "aider": HarnessSpec("aider", "aider", "/v1/chat/completions", "openai", "Aider (/v1/chat/completions)"),
    "cline": HarnessSpec("cline", "cline", "/v1/chat/completions", "openai", "Cline (/v1/chat/completions)"),
    "pi": HarnessSpec("pi", "pi", "/v1/chat/completions", "openai", "Pi (/v1/chat/completions)"),
    "droid": HarnessSpec("droid", "droid", "/v1/chat/completions", "openai", "Droid (/v1/chat/completions)"),
}


def _http_get_json(url: str, api_key: str | None = None, timeout: float = 3.0) -> dict[str, Any]:
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, headers=headers, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def probe_server(base_url: str, api_key: str | None = None, *, getter=_http_get_json) -> dict[str, Any]:
    """Query /v1/capabilities (falling back to /v1/status) and normalize to a capabilities dict."""
    base = base_url.rstrip("/")
    try:
        caps = getter(f"{base}/v1/capabilities", api_key)
        if isinstance(caps, dict) and isinstance(caps.get("endpoints"), list):
            return caps
    except Exception:
        pass
    try:
        st = getter(f"{base}/v1/status", api_key)
        if isinstance(st, dict):
            return {
                "service": st.get("service", "xestrata"),
                "model": st.get("model"),
                "loaded": bool(st.get("loaded", True)),
                "max_context": st.get("cache_max_tokens") or (st.get("context") or {}).get("native") or 0,
                "endpoints": list(st.get("dialects") or ["/v1/chat/completions", "/v1/messages", "/v1/responses"]),
                "features": {},
            }
    except Exception as exc:
        raise RuntimeError(f"cannot reach XeStrata server at {base}: {exc}") from exc
    raise RuntimeError(f"unexpected response from XeStrata server at {base}")


def check_harness_requirements(harness: str, caps: dict[str, Any]) -> HarnessSpec:
    if harness not in HARNESSES:
        supported = ", ".join(sorted(HARNESSES))
        raise ValueError(f"unknown harness {harness!r} (supported: {supported})")
    spec = HARNESSES[harness]
    endpoints = set(caps.get("endpoints") or ())
    if endpoints and spec.required_endpoint not in endpoints:
        raise RuntimeError(
            f"server does not advertise {spec.required_endpoint} required by {spec.name} "
            f"(advertised: {sorted(endpoints)})"
        )
    return spec


def build_harness_launch(
    harness: str,
    base_url: str,
    *,
    model: str | None = None,
    api_key: str | None = None,
    extra_args: list[str] | None = None,
    caps: dict[str, Any] | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Build (argv, env_overrides) for launching a coding harness against XeStrata."""
    spec = check_harness_requirements(harness, caps or {})
    base = base_url.rstrip("/")
    v1 = f"{base}/v1"
    resolved_model = model or (caps or {}).get("model") or "local"
    key = api_key if api_key else DEFAULT_API_KEY
    extra = list(extra_args or ())

    env: dict[str, str] = {}
    argv: list[str] = [spec.binary]

    if spec.name == "claude":
        env.update({
            "ANTHROPIC_BASE_URL": base,
            "ANTHROPIC_API_KEY": key,
            "ANTHROPIC_MODEL": resolved_model,
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        })
        if "--model" not in extra:
            argv.extend(["--model", resolved_model])
    elif spec.name == "codex":
        env.update({
            "OPENAI_BASE_URL": v1,
            "OPENAI_API_KEY": key,
        })
        if "--model" not in extra and "-m" not in extra:
            argv.extend(["--model", resolved_model])
    elif spec.name == "aider":
        env.update({
            "OPENAI_API_BASE": v1,
            "OPENAI_BASE_URL": v1,
            "OPENAI_API_KEY": key,
        })
        if "--model" not in extra:
            argv.extend(["--model", f"openai/{resolved_model}"])
    elif spec.name in ("pi", "droid"):
        env.update({
            "OPENAI_BASE_URL": v1,
            "OPENAI_API_KEY": key,
        })
        if "--model" not in extra:
            argv.extend(["--model", resolved_model])
    else:
        env.update({
            "OPENAI_BASE_URL": v1,
            "OPENAI_API_KEY": key,
        })

    argv.extend(extra)
    return argv, env


def format_shell_env(env: dict[str, str], argv: list[str]) -> str:
    lines = [f"export {k}={shlex.quote(v)}" for k, v in sorted(env.items())]
    lines.append("# " + " ".join(shlex.quote(a) for a in argv))
    return "\n".join(lines) + "\n"


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="xestrata agent",
        description="Connect a coding-agent harness to a running XeStrata server without editing harness config files.",
    )
    ap.add_argument("harness", choices=sorted(HARNESSES), help="Target harness (" + ", ".join(sorted(HARNESSES)) + ")")
    ap.add_argument("--url", default=envvars.get("URL") or DEFAULT_URL,
                    help=f"XeStrata server base URL (default: {DEFAULT_URL})")
    ap.add_argument("--model", default=None, help="Override model ID (default: server's active model)")
    ap.add_argument("--api-key", default=envvars.get("API_KEY"),
                    help="API key for the server (default: $XESTRATA_API_KEY or placeholder)")
    ap.add_argument("--print-env", action="store_true",
                    help="Print export statements and launch command instead of executing the harness")
    ap.add_argument("--no-probe", action="store_true",
                    help="Skip probing /v1/capabilities before building launch environment")
    return ap


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if "--" in raw:
        sep = raw.index("--")
        head, tail = raw[:sep], raw[sep + 1:]
    else:
        head, tail = raw, []
    ap = _build_parser()
    ns, unknown = ap.parse_known_args(head)
    extra = [*unknown, *tail]

    caps: dict[str, Any] = {}
    if not ns.no_probe:
        try:
            caps = probe_server(ns.url, ns.api_key)
        except RuntimeError as exc:
            print(f"[xestrata agent] {exc}", file=sys.stderr)
            return 1

    try:
        cmd, env_overrides = build_harness_launch(
            ns.harness, ns.url, model=ns.model, api_key=ns.api_key, extra_args=extra, caps=caps,
        )
    except (ValueError, RuntimeError) as exc:
        print(f"[xestrata agent] {exc}", file=sys.stderr)
        return 1

    if ns.print_env:
        sys.stdout.write(format_shell_env(env_overrides, cmd))
        return 0

    binary = shutil.which(cmd[0])
    if binary is None:
        print(f"[xestrata agent] '{cmd[0]}' not found in PATH. Run with --print-env to inspect settings.",
              file=sys.stderr)
        return 127

    merged_env = {**os.environ, **env_overrides}
    return subprocess.call([binary, *cmd[1:]], env=merged_env)


if __name__ == "__main__":
    raise SystemExit(main())

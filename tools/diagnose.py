#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""tools/diagnose.py - CLI entry point for XeStrata's self-measurement and parity verification mode.

    python tools/diagnose.py --url http://127.0.0.1:8000 --out DIR [--runs 3] [--baseline FILE]
    python tools/diagnose.py --config xestrata-<model>.json --out DIR [--runs 3] [--baseline FILE]

Runs the four-point diagnose suite (decode by category, concurrency sweep, prefill sweep, interference) against an
already-running XeStrata server (`--url`) or starts a local server for the duration of the run (`--config`), then
writes `DIR/diagnose.json` and `DIR/diagnose.md`.
"""
from __future__ import annotations

import argparse
import json
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serve import diagnose as diag  # noqa: E402
from serve import envvars  # noqa: E402


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _usable_key(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        value = value[0] if value else ""
    text = "" if value is None else str(value).strip()
    return "" if text.lower() == "none" else text


def _wait_server_ready(base_url: str, proc: subprocess.Popen[bytes], api_key: str, timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            raise RuntimeError(f"auto-started server exited before ready (exit code {rc})")
        req = urllib.request.Request(base_url + "/health", headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8", errors="replace"))
                    if isinstance(data, dict) and data.get("status") == "ok":
                        return
        except Exception:  # noqa: BLE001
            pass
        time.sleep(1.0)
    raise TimeoutError(f"server at {base_url} did not become ready within {timeout_s:.0f} s")


def _stop_server(proc: subprocess.Popen[bytes]) -> None:
    """Stop an auto-started server gracefully so GPU engines finish QUIT cleanly."""
    if proc.poll() is not None:
        return
    try:
        if sys.platform == "win32":
            proc.terminate()
        else:
            proc.send_signal(signal.SIGTERM)
    except OSError:
        return
    try:
        proc.wait(timeout=60)
    except subprocess.TimeoutExpired:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Run XeStrata's self-measurement and reproducibility verification suite.",
    )
    target = ap.add_mutually_exclusive_group(required=True)
    target.add_argument("--url", help="base URL of a running XeStrata server (e.g. http://127.0.0.1:8000)")
    target.add_argument("--config", help="XeStrata server config JSON to auto-start a local server for this run")
    ap.add_argument("--out", required=True, metavar="DIR", help="output directory for diagnose.json and diagnose.md")
    ap.add_argument("--runs", type=int, default=diag.DEFAULT_RUNS,
                    help=f"measured runs per point after warmup (default: {diag.DEFAULT_RUNS})")
    ap.add_argument("--baseline", default=None, metavar="FILE",
                    help="earlier diagnose.json to verify workload compatibility and exact token parity")
    ap.add_argument("--api-key", default=None,
                    help="API key for the server (defaults to $XESTRATA_API_KEY or config api_key)")
    ap.add_argument("--model", default=None, help="model name override (default: auto-detected from server)")
    ap.add_argument("--port", type=int, default=0,
                    help="port for --config auto-started server (default: 0 = free ephemeral port)")
    ap.add_argument("--concurrency", default=",".join(str(x) for x in diag.DEFAULT_CONCURRENCY),
                    help="comma-separated concurrency sweep levels (default: 1,2,4,8)")
    ap.add_argument("--prefill", default="1k,4k,16k,64k",
                    help="comma-separated prefill sweep token sizes (default: 1k,4k,16k,64k)")
    ap.add_argument("--category-max-tokens", type=int, default=diag.DEFAULT_CATEGORY_MAX_TOKENS,
                    help="safety max_tokens cap for EOS category prompts "
                         f"(default: {diag.DEFAULT_CATEGORY_MAX_TOKENS})")
    ap.add_argument("--concurrency-tokens", type=int, default=diag.DEFAULT_CONCURRENCY_TOKENS,
                    help=f"fixed decode length for concurrency sweep (default: {diag.DEFAULT_CONCURRENCY_TOKENS})")
    ap.add_argument("--prefill-decode-tokens", type=int, default=diag.DEFAULT_PREFILL_DECODE_TOKENS,
                    help=f"short decode length for prefill sweep (default: {diag.DEFAULT_PREFILL_DECODE_TOKENS})")
    ap.add_argument("--interference-decode-tokens", type=int, default=diag.DEFAULT_INTERFERENCE_DECODE_TOKENS,
                    help="background stream decode length for interference "
                         f"(default: {diag.DEFAULT_INTERFERENCE_DECODE_TOKENS})")
    ap.add_argument("--interference-prefill-tokens", type=int, default=diag.DEFAULT_INTERFERENCE_PREFILL_TOKENS,
                    help="arriving prompt token target for interference "
                         f"(default: {diag.DEFAULT_INTERFERENCE_PREFILL_TOKENS})")
    ap.add_argument("--temperature", type=float, default=diag.DEFAULT_TEMPERATURE,
                    help=f"sampling temperature (default: {diag.DEFAULT_TEMPERATURE})")
    ap.add_argument("--seed-base", type=int, default=diag.DEFAULT_SEED_BASE,
                    help=f"positive base seed for deterministic per-request seeds (default: {diag.DEFAULT_SEED_BASE})")
    ap.add_argument("--tag-prefix", default=diag.DEFAULT_TAG_PREFIX,
                    help=f"deterministic per-request tag prefix (default: {diag.DEFAULT_TAG_PREFIX})")
    ap.add_argument("--timeout", type=float, default=diag.DEFAULT_TIMEOUT_S,
                    help=f"per-request HTTP timeout in seconds (default: {diag.DEFAULT_TIMEOUT_S:.0f})")
    ap.add_argument("--ready-timeout", type=float, default=900.0,
                    help="startup readiness timeout in seconds when using --config (default: 900)")
    ap.add_argument("--no-warmup", action="store_true",
                    help="skip the unmeasured warmup run before each point")
    ap.add_argument("--quiet", action="store_true", help="suppress progress lines")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    a = ap.parse_args(argv)
    if a.runs < 1:
        ap.error("--runs must be at least 1")
    if a.seed_base < 1:
        ap.error("--seed-base must be at least 1")
    try:
        conc = diag.parse_int_list(a.concurrency)
        pref = diag.parse_token_list(a.prefill)
    except ValueError as e:
        ap.error(str(e))
    if a.baseline and not Path(a.baseline).is_file():
        ap.error(f"--baseline file not found: {a.baseline}")

    cfg = diag.DiagnoseConfig(
        runs=a.runs,
        concurrency_levels=conc,
        prefill_tokens=pref,
        category_max_tokens=a.category_max_tokens,
        concurrency_tokens=a.concurrency_tokens,
        prefill_decode_tokens=a.prefill_decode_tokens,
        interference_decode_tokens=a.interference_decode_tokens,
        interference_prefill_tokens=a.interference_prefill_tokens,
        temperature=a.temperature,
        seed_base=a.seed_base,
        tag_prefix=a.tag_prefix,
        timeout_s=a.timeout,
        warmup=not a.no_warmup,
    )

    api_key = _usable_key(a.api_key if a.api_key is not None else envvars.get("API_KEY", ""))
    log_fn = (lambda _msg: None) if a.quiet else None

    proc: subprocess.Popen[bytes] | None = None
    try:
        if a.config:
            cfg_path = Path(a.config)
            if not cfg_path.is_file():
                ap.error(f"--config file not found: {a.config}")
            if not api_key:
                try:
                    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                    if isinstance(raw_cfg, dict):
                        api_key = _usable_key(raw_cfg.get("api_key"))
                except (OSError, ValueError):
                    pass
            port = a.port if a.port > 0 else _free_port()
            base_url = f"http://127.0.0.1:{port}"
            cmd = [
                sys.executable,
                str(ROOT / "serve" / "server.py"),
                "--engine", "xestrata",
                "--config", str(cfg_path),
                "--host", "127.0.0.1",
                "--port", str(port),
            ]
            proc = subprocess.Popen(cmd, cwd=str(ROOT))
            _wait_server_ready(base_url, proc, api_key, a.ready_timeout)
        else:
            base_url = str(a.url)

        _report, rc = diag.run_diagnose(
            base_url,
            a.out,
            config=cfg,
            api_key=api_key,
            model=a.model,
            baseline_path=a.baseline,
            log=log_fn,
        )
        return rc
    except (OSError, RuntimeError, TimeoutError, ValueError) as e:
        print(f"[xestrata-diagnose] ERROR: {e}", file=sys.stderr, flush=True)
        return 2
    finally:
        if proc is not None:
            _stop_server(proc)


if __name__ == "__main__":
    sys.exit(main())

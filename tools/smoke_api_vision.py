#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ArcHitecture contributors
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
"""Standard-library OpenAI API & Vision smoke test (health/metrics, SSE streaming, tool calling, vision).

Usage:
  python3 tools/smoke_api_vision.py --self-test
  python3 tools/smoke_api_vision.py --url http://127.0.0.1:8095 --model default
"""
from __future__ import annotations

import argparse
import http.server
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Any

# Minimal 1x1 transparent PNG (Base64)
TINY_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk"
    "+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


def _headers(api_key: str, json_body: bool = False) -> dict[str, str]:
    h: dict[str, str] = {}
    if json_body:
        h["Content-Type"] = "application/json"
    if api_key:
        h["Authorization"] = f"Bearer {api_key}"
    return h


def _http_get_json(url: str, timeout: float, api_key: str = "") -> tuple[int, Any]:
    req = urllib.request.Request(url, headers=_headers(api_key), method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return int(resp.status), json.loads(resp.read().decode("utf-8", "replace"))


def _http_post_json(url: str, payload: dict[str, Any], timeout: float, api_key: str = "") -> tuple[int, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=_headers(api_key, json_body=True), method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return int(resp.status), json.loads(resp.read().decode("utf-8", "replace"))


def _http_post_sse(url: str, payload: dict[str, Any], timeout: float, api_key: str = "") -> tuple[int, dict[str, Any]]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=_headers(api_key, json_body=True), method="POST")
    chunks = 0
    saw_done = False
    saw_usage = False
    saw_text = False
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        status = int(resp.status)
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                saw_done = True
                break
            try:
                obj = json.loads(data)
            except ValueError:
                continue
            chunks += 1
            if obj.get("usage"):
                saw_usage = True
            for ch in obj.get("choices", []):
                delta = ch.get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content"):
                    saw_text = True
    return status, {"chunks": chunks, "saw_done": saw_done, "saw_usage": saw_usage, "saw_text": saw_text}


def run_smoke(base_url: str, model: str = "default", timeout: float = 25.0,
              skip_vision: bool = False, api_key: str = "") -> dict[str, Any]:
    base = base_url.rstrip("/")
    t_start = time.time()
    steps: list[dict[str, Any]] = []

    def record(name: str, ok: bool, detail: dict[str, Any]) -> None:
        steps.append({"step": name, "ok": bool(ok), "detail": detail})

    try:
        st_h, h = _http_get_json(base + "/health", timeout, api_key)
        st_m, m = _http_get_json(base + "/metrics", timeout, api_key)
        loaded = h.get("loaded") is True or h.get("status") == "ok"
        ok = (
            st_h == 200
            and loaded
            and st_m == 200
            and "engine" in m
            and "totals" in m
            and m.get("engine_failure") is None
        )
        record("health_metrics", ok, {
            "health_status": st_h, "loaded": loaded, "metrics_status": st_m, "engine_failure": m.get("engine_failure"),
        })
    except Exception as e:
        record("health_metrics", False, {"error": str(e)})

    try:
        payload = {
            "model": model,
            "stream": True,
            "temperature": 0,
            "max_tokens": 8,
            "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": "Reply with OK only."}],
        }
        st, info = _http_post_sse(base + "/v1/chat/completions", payload, timeout, api_key)
        ok = st == 200 and info["saw_done"] and info["chunks"] >= 1 and info["saw_text"]
        record("chat_stream", ok, {"status": st, **info})
    except Exception as e:
        record("chat_stream", False, {"error": str(e)})

    try:
        payload = {
            "model": model,
            "stream": False,
            "temperature": 0,
            "max_tokens": 256,
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "add_numbers",
                        "description": "Add two integers",
                        "parameters": {
                            "type": "object",
                            "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                            "required": ["a", "b"],
                        },
                    },
                }
            ],
            "tool_choice": "auto",
            "messages": [{"role": "user", "content": "Use add_numbers to add 2 and 3."}],
        }
        st, resp = _http_post_json(base + "/v1/chat/completions", payload, timeout, api_key)
        choices = resp.get("choices") or []
        msg = (choices[0].get("message") if choices else None) or {}
        tool_calls = msg.get("tool_calls") or []
        valid_struct = isinstance(msg, dict) and (len(tool_calls) > 0 or isinstance(msg.get("content"), str))
        if tool_calls:
            fn = tool_calls[0].get("function") or {}
            valid_struct = bool(fn.get("name")) and isinstance(fn.get("arguments"), str)
        ok = st == 200 and len(choices) >= 1 and valid_struct
        record("tool_calling", ok, {
            "status": st,
            "tool_calls_count": len(tool_calls),
            "finish_reason": choices[0].get("finish_reason") if choices else None,
        })
    except Exception as e:
        record("tool_calling", False, {"error": str(e)})

    if skip_vision:
        record("vision_input", True, {"skipped": True})
    else:
        try:
            payload = {
                "model": model,
                "stream": False,
                "temperature": 0,
                "max_tokens": 16,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Acknowledge the image in one short word."},
                            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{TINY_PNG_B64}"}},
                        ],
                    }
                ],
            }
            st, resp = _http_post_json(base + "/v1/chat/completions", payload, timeout, api_key)
            choices = resp.get("choices") or []
            msg = (choices[0].get("message") if choices else None) or {}
            txt = (msg.get("content") or "") + (msg.get("reasoning_content") or "")
            ok = st == 200 and len(choices) >= 1 and len(txt.strip()) > 0
            record("vision_input", ok, {"status": st, "reply_len": len(txt.strip())})
        except Exception as e:
            record("vision_input", False, {"error": str(e)})

    try:
        st_m, m = _http_get_json(base + "/metrics", timeout, api_key)
        ok = st_m == 200 and m.get("engine_failure") is None
        record("post_metrics_health", ok, {"status": st_m, "engine_failure": m.get("engine_failure")})
    except Exception as e:
        record("post_metrics_health", False, {"error": str(e)})

    elapsed = round(time.time() - t_start, 3)
    return {"ok": all(s["ok"] for s in steps), "elapsed_s": elapsed, "url": base, "steps": steps}


def _run_self_test() -> int:
    class MockHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            pass

        def do_GET(self) -> None:
            if self.path == "/health":
                data: dict[str, Any] = {"loaded": True, "status": "ok"}
            elif self.path == "/metrics":
                data = {"engine": {"version": "mock"}, "totals": {"requests": 1}, "engine_failure": None}
            else:
                self.send_response(404)
                self.end_headers()
                return
            raw = json.dumps(data).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            if body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                c1 = json.dumps({"choices": [{"delta": {"content": "OK"}}]}).encode("utf-8")
                c2 = json.dumps({"choices": [], "usage": {"prompt_tokens": 4, "completion_tokens": 1}}).encode("utf-8")
                self.wfile.write(b"data: " + c1 + b"\n\n")
                self.wfile.write(b"data: " + c2 + b"\n\n")
                self.wfile.write(b"data: [DONE]\n\n")
                return
            if body.get("tools"):
                resp: dict[str, Any] = {
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {"name": "add_numbers", "arguments": '{"a":2,"b":3}'},
                                    }
                                ],
                            },
                        }
                    ]
                }
            else:
                resp = {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "Image"}}]}
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        res = run_smoke(f"http://127.0.0.1:{port}", model="mock", timeout=5.0)
    finally:
        srv.shutdown()
        srv.server_close()
    print(json.dumps(res, indent=2))
    return 0 if res["ok"] else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="OpenAI API & Vision smoke regression test")
    ap.add_argument("--url", default="http://127.0.0.1:8095", help="base URL (default: http://127.0.0.1:8095)")
    ap.add_argument("--model", default="default", help="model name (default: default)")
    ap.add_argument("--api-key", default="", help="optional Bearer API key")
    ap.add_argument("--timeout", type=float, default=25.0, help="per-request timeout in seconds")
    ap.add_argument("--skip-vision", action="store_true", help="skip the Vision image_url step")
    ap.add_argument("--json-out", default="", help="write JSON report to this file")
    ap.add_argument("--self-test", action="store_true", help="run self-test against a built-in mock server")
    args = ap.parse_args(argv)

    if args.self_test:
        return _run_self_test()

    res = run_smoke(args.url, model=args.model, timeout=args.timeout,
                    skip_vision=args.skip_vision, api_key=args.api_key)
    text = json.dumps(res, indent=2)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    print(text)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())

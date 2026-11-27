# SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
"""Request inspection through HTTP; no native model or GPU is required."""
import json
import re
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, EngineDied, MockEngine, Service, serve


class ReloadableEngine(MockEngine):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.running, self.unloaded = True, False

    def alive(self):
        return self.running

    def unload(self):
        self.running, self.unloaded = False, True

    def restart(self):
        self.running, self.unloaded = True, False


class MonitorDisabled(unittest.TestCase):
    """An explicit "api_monitor": false keeps #332 off: no prompt or answer is kept, no endpoint."""

    @staticmethod
    def service():
        tok = ByteTokenizer()
        return Service(MockEngine(tok, "Hello.", max_context=4096), tok,
                       ChatTemplate(Path(__file__).parent / "test_chat_template.jinja"))

    def chat(self, base):
        req = urllib.request.Request(base + "/v1/chat/completions", headers={"Content-Type": "application/json"},
                                     data=json.dumps({"messages": [{"role": "user",
                                                                    "content": "secret"}]}).encode())
        with urllib.request.urlopen(req, timeout=10) as r:
            self.assertEqual(r.status, 200)

    def test_off_when_disabled(self):
        svc = self.service()
        svc.api_monitor = False
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            self.chat(base)
            self.assertEqual(len(svc.api_requests), 0)
            for path in ("/api/requests", "/api-monitor"):
                with self.assertRaises(urllib.error.HTTPError) as e:
                    urllib.request.urlopen(base + path, timeout=10)
                self.assertEqual(e.exception.code, 404, path)
                e.exception.close()
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_on_by_default(self):
        svc = self.service()
        self.assertTrue(svc.api_monitor)
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            self.chat(base)
            self.assertEqual(len(svc.api_requests), 1)
            with urllib.request.urlopen(base + "/api/requests", timeout=10) as r:
                self.assertEqual(r.status, 200)
        finally:
            httpd.shutdown()
            httpd.server_close()


class ApiMonitorConfig(unittest.TestCase):
    """The run config is read from JSON the same way as at startup."""

    def test_default_and_explicit_false(self):
        from serve.server import api_monitor_of, read_config
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "xestrata-test.json"
            for body, want in (("{}", True), ('{"api_monitor": true}', True), ('{"api_monitor": false}', False)):
                path.write_text(body, encoding="utf-8")
                with self.subTest(body=body):
                    self.assertEqual(api_monitor_of(read_config(path), False), want)
            path.write_text('{"api_monitor": false}', encoding="utf-8")
            self.assertTrue(api_monitor_of(read_config(path), True))   # --api-monitor still turns it on


class MonitorLinks(unittest.TestCase):
    """The chat page's Settings and /api-monitor point at each other."""

    def test_chat_settings_link_to_api_monitor(self):
        web = Path(__file__).parent / "web"
        html = (web / "index.html").read_text(encoding="utf-8")
        self.assertIn('<a href="/api-monitor" data-i18n="about.monitorLink">', html)
        for code in ("en", "ja", "de", "es", "fr", "ko", "pt", "ru", "zh"):
            catalog = json.loads((web / "locales" / f"{code}.json").read_text(encoding="utf-8"))
            self.assertIn("about.monitorLink", catalog, code)

    def test_api_monitor_link_to_chat(self):
        html = (Path(__file__).parent / "web" / "monitor.html").read_text(encoding="utf-8")
        self.assertIn('<a href="/" class="back"', html)


class Monitor(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = ReloadableEngine(self.tok, "Thought.</think>\nHello <script>alert(1)</script>.",
                                       max_context=16384)
        self.svc = Service(self.engine, self.tok, ChatTemplate(Path(__file__).parent / "test_chat_template.jinja"))
        self.svc.api_monitor = True                       # on by default; true in the config / --api-monitor too
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def request(self, path, body=None, headers=None):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode() if body is not None else None,
                                     headers={"Content-Type": "application/json", **(headers or {})})
        try:
            response = urllib.request.urlopen(req, timeout=10)
        except urllib.error.HTTPError as error:
            response = error
        with response:
            raw = response.read().decode()
            is_json = "application/json" in response.headers.get("Content-Type", "")
            return response.status, json.loads(raw) if is_json else raw

    def chat(self, api="openai", **kwargs):
        # Anthropic thinks only when asked (#278): "thinking" there, reasoning_effort for OpenAI
        think = {"thinking": {"type": "enabled", "budget_tokens": 1024}} if api == "anthropic" else \
            {"reasoning_effort": "low"}
        return self.request("/v1/messages" if api == "anthropic" else "/v1/chat/completions",
                            {"messages": [{"role": "user", "content": "Say hello."}],
                             "max_tokens": 256, **think, **kwargs})

    def latest(self):
        summary = self.request("/api/requests")[1]["requests"][0]
        return self.request("/api/requests?id=" + summary["id"])[1]

    def test_output_and_reasoning_for_both_dialects_and_stream_modes(self):
        for api in ("openai", "anthropic"):
            for stream in (False, True):
                with self.subTest(api=api, stream=stream):
                    code, reply = self.chat(api, stream=stream)
                    self.assertEqual(code, 200)
                    record = self.latest()
                    self.assertEqual(record["state"], "completed")
                    self.assertEqual(record["http_status"], 200)
                    self.assertIn("Say hello.", record["input"])
                    self.assertIn("<script>alert(1)</script>", record["output"])
                    self.assertIn("Thought.", record["reasoning"])
                    usage = record["usage"]
                    self.assertGreater(usage.get("completion_tokens", usage.get("output_tokens", 0)), 0)
                    self.assertGreaterEqual(record["wallclock_s"], record["first_token_s"])
                    self.assertNotIn("_clock", record)
                    if not stream:
                        self.assertEqual(json.loads(record["response"]), reply)
                    else:
                        self.assertNotIn("response", record)

    def test_error_and_engine_death_are_not_successes(self):
        # a request the server refuses is an error record: the strict mode (fit_max_tokens off) refuses a max_tokens
        # that overshoots the context, the default shortens it (serve/test_server.py MaxTokens)
        self.svc.fit_max_tokens = False
        self.assertEqual(self.chat(max_tokens=20000)[0], 400)
        self.svc.fit_max_tokens = True
        self.assertEqual(self.latest()["state"], "error")
        for api in ("openai", "anthropic"):
            for stream in (False, True):
                with self.subTest(api=api, stream=stream), \
                        mock.patch.object(self.engine, "generate", side_effect=EngineDied("stopped")):
                    self.chat(api, stream=stream)
                    record = self.latest()
                    self.assertEqual(record["state"], "error")
                    self.assertIn("stopped", record["error"]["message"])
                    self.assertEqual(record["output"], "")
                    self.assertNotIn("timings", record)

    def test_history_is_authorized_and_does_not_capture_headers(self):
        self.svc.api_key = "secret"
        auth = {"Authorization": "Bearer secret"}
        self.assertEqual(self.request("/api/requests")[0], 401)
        self.assertEqual(self.request("/api/requests?id=missing")[0], 401)
        self.assertEqual(len(self.svc.api_requests), 0)
        hi = {"messages": [{"role": "user", "content": "hi"}]}
        self.assertEqual(self.request("/v1/chat/completions", hi, auth)[0], 200)
        summary = self.request("/api/requests", headers=auth)[1]["requests"][0]
        self.assertNotIn("input", summary)
        self.assertNotIn("output", summary)
        self.assertEqual(self.request("/api/requests?id=" + summary["id"])[0], 401)
        detail = self.request("/api/requests?id=" + summary["id"], headers=auth)[1]
        self.assertNotIn("secret", json.dumps(detail))

    def test_capture_is_bounded_and_eviction_returns_404(self):
        huge = "x" * 262200
        first = self.svc.begin_request("/v1/chat/completions", {"messages": [{"content": huge}]})
        self.assertEqual(len(first["input"]), 262144)
        self.assertTrue(first["input_truncated"])
        for _ in range(100):
            self.svc.begin_request("/v1/chat/completions", {"messages": []})
        self.assertEqual(len(self.request("/api/requests")[1]["requests"]), 100)
        self.assertEqual(self.request("/api/requests?id=" + first["id"])[0], 404)
        # Exercise output capture without making a mock engine emit 262K tokens.
        handler = object.__new__(self.httpd.RequestHandlerClass)
        handler.record = self.svc.api_requests[-1]
        chunk = {"choices": [{"delta": {"content": huge, "reasoning_content": huge}}]}
        list(handler._capture((item for item in [chunk]), "openai"))
        for field in ("output", "reasoning"):
            self.assertEqual(len(handler.record[field]), 262144)
            self.assertTrue(handler.record[field + "_truncated"])

    def test_queue_wait_and_loading_are_attributed_separately(self):
        self.engine.unload()
        entered, release = threading.Event(), threading.Event()
        original = self.engine.restart

        def restart():
            entered.set()
            self.assertTrue(release.wait(5))
            original()
        with mock.patch.object(self.engine, "restart", side_effect=restart), ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(self.chat)
            self.assertTrue(entered.wait(5))
            second = pool.submit(self.chat)
            deadline = time.monotonic() + 5
            while len(self.svc.api_requests) < 2 and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertEqual(len(self.svc.api_requests), 2)
            history = self.request("/api/requests")[1]
            self.assertEqual({r["state"] for r in history["requests"]}, {"queued", "loading"})
            self.assertFalse(history["loaded"])
            self.assertTrue(history["auto_load"])
            time.sleep(0.03)
            release.set()
            self.assertEqual(first.result()[0], 200)
            self.assertEqual(second.result()[0], 200)
        # the server writes the final state in the handler's finally, which can run just after the HTTP answer:
        # errors and disconnects get a state too, and a stream is only done when its last line was written.  A reader
        # of the monitor therefore sees a brief lag; wait for it rather than asking the server to report "completed"
        # before the request is actually over.
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            records = list(self.svc.api_requests)
            if len(records) == 2 and all(r["state"] == "completed" for r in records):
                break
            time.sleep(0.01)
        records = list(self.svc.api_requests)
        self.assertGreater(records[0]["load_s"], 0.02)
        self.assertGreater(records[1]["queue_s"], 0.02)
        self.assertLess(records[1]["load_s"], records[0]["load_s"])
        self.assertTrue(all(r["state"] == "completed" for r in records))

    def test_page_and_relative_assets_are_served(self):
        code, html = self.request("/api-monitor")
        self.assertEqual(code, 200)
        self.assertIn('src="/web/monitor.js"', html)
        code, script = self.request("/web/monitor.js")
        self.assertEqual(code, 200)
        self.assertIn("textContent", script)
        self.assertNotIn("innerHTML", script)
        self.assertEqual(self.request("/web/../server.py")[0], 404)


class ConversationCacheCard(unittest.TestCase):
    """#596: /metrics' "conversation_cache": the parked conversations from the engine's log lines, the budget and
    slots from its INFO line, and how much of the prompts the cache gave back."""

    PARK = ("xestrata serve: conversation cache: parked 5000 tokens in 12.0 ms; parked=1 bytes=104857600 evictions=0 "
            "snapshot_bytes=104857600 reused_kv_bytes=0\n")
    RESTORE = "xestrata serve: conversation cache: restored 4000 tokens (exact) in 30.0 ms; parked=2 bytes=209715200\n"

    def test_the_log(self):
        import tempfile

        from serve.server import ConvCacheLog
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "strata.log"
            log.write_text("an earlier run\n" + self.PARK, encoding="utf-8")
            start = log.stat().st_size                 # this run starts here: the earlier run's park is not counted
            c = ConvCacheLog()
            self.assertEqual(c.poll(str(log), start)["parked"], 0)
            with open(log, "a", encoding="utf-8") as f:
                f.write("xestrata serve: something else\n" + self.PARK + self.RESTORE
                        + "xestrata serve: conversation ca")
            st = c.poll(str(log), start)
            self.assertEqual((st["parked"], st["bytes"], st["parks"], st["restores"]), (2, 209715200, 1, 1))
            self.assertEqual((st["last_event"], st["last_tokens"]), ("restored", 4000))
            with open(log, "a", encoding="utf-8") as f:   # the cut line is read once it is whole
                f.write("che: dropped 1 superseded copy of this conversation; parked=1\n")
            self.assertEqual(c.poll(str(log), start)["parked"], 1)
            self.assertEqual(c.poll(str(log), log.stat().st_size)["parked"], 0)   # the engine started again
            self.assertEqual(c.poll(None, None)["parked"], 0)

    def test_metrics(self):
        tok = ByteTokenizer()
        engine = MockEngine(tok, "Thought.</think>\nHello.", max_context=4096)
        engine.info = {"conversation_cache_mib": 8192, "conversation_cache_slots": 4}
        svc = Service(engine, tok, ChatTemplate(Path(__file__).parent / "test_chat_template.jinja"))
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            with urllib.request.urlopen(base + "/metrics", timeout=10) as r:
                c = json.loads(r.read())["conversation_cache"]
            self.assertEqual((c["enabled"], c["budget_mib"], c["slots"], c["parked"], c["requests"]),
                             (True, 8192, 4, 0, 0))
            req = urllib.request.Request(base + "/v1/chat/completions", headers={"Content-Type": "application/json"},
                                         data=json.dumps({"messages": [{"role": "user", "content": "hi"}]}).encode())
            with urllib.request.urlopen(req, timeout=10) as r:
                r.read()
            with urllib.request.urlopen(base + "/metrics", timeout=10) as r:
                c = json.loads(r.read())["conversation_cache"]
            self.assertEqual(c["requests"], 1)
            self.assertGreater(c["last_prompt"], 0)
            engine.info = {}
            with urllib.request.urlopen(base + "/metrics", timeout=10) as r:
                self.assertFalse(json.loads(r.read())["conversation_cache"]["enabled"])   # off: the reuse lines only
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_the_card_is_on_the_page(self):
        web = Path(__file__).parent / "web"
        html, js = (web / "index.html").read_text(encoding="utf-8"), (web / "app.js").read_text(encoding="utf-8")
        for el in ("cc-card", "cc-slots-text", "cc-mem-text", "cc-facts", "cc-note"):
            self.assertIn(f'id="{el}"', html)
            self.assertIn(f'"{el}"', js)

    SKIPS = [  # noqa: RUF012
        "strata serve: conversation cache: skip parking (12 tokens, below the 512 minimum ...)\n",
        "strata serve: conversation cache: skip parking (snapshot 9000 MiB exceeds available budget)\n",
        ("strata serve: conversation cache: skip parking (physical RAM admission; need 4000 MiB plus 2560 MiB floor, "
         "MemAvailable 5000 MiB; evicted 4, 0 still parked)\n"),
        ("strata serve: conversation cache: skip parking (physical RAM admission; need 4000 MiB plus 2560 MiB floor, "
         "MemAvailable 5000 MiB; evicted 1, 3 still parked; the last eviction gave no memory back, so the rest "
         "stay parked)\n"),
        ("strata serve: conversation cache: skip parking (RAM floor after capture: 2560 MiB needed, "
         "MemAvailable 2000 MiB)\n"),
        "strata serve: conversation cache: allocation failed; skip parking\n",
        "strata serve: conversation cache: allocation failed; skip parking slot 2\n",
        "strata serve: conversation cache: skip parking (stage CUDA1: invalid session running-state targets)\n",
        "strata serve: conversation cache: skip parking (conversation snapshot: invalid live token/image metadata)\n",
        ("strata serve: conversation cache: skipped 5000 tokens in 3.0 ms; parked=0 bytes=0 "
         "evictions=2 snapshot_bytes=1 "
         "reused_kv_bytes=0\n"),
    ]

    def test_refused_parks_by_reason(self):
        """#6081: every refusal the engine logs is counted once, under a stable reason; a poll that reads nothing new
        counts nothing; another start of the engine starts at zero."""
        import tempfile

        from serve.server import ConvCacheLog
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "strata.log"
            log.write_text("", encoding="utf-8")
            c = ConvCacheLog()
            self.assertEqual((c.poll(str(log), 0)["refused"], c.poll(str(log), 0)["refused_total"]), ({}, 0))
            with open(log, "a", encoding="utf-8") as f:
                f.write("".join(self.SKIPS) + self.PARK)
            st = c.poll(str(log), 0)
            self.assertEqual(st["refused"], {"short": 1, "budget": 1, "ram_floor": 1, "ram_no_progress": 1,
                                             "ram_after_capture": 1, "alloc": 2, "estimate": 2, "put": 1})
            self.assertEqual((st["refused_total"], st["parks"], st["last_refused"]), (10, 1, "put"))
            st["refused"]["budget"] = 99                    # the caller's copy
            again = c.poll(str(log), 0)
            self.assertEqual((again["refused"]["budget"], again["refused_total"]),
                             (1, 10))  # nothing new: nothing counted
            start = log.stat().st_size
            with open(log, "a", encoding="utf-8") as f:
                f.write(self.SKIPS[1])
            self.assertEqual(c.poll(str(log), start)["refused"], {"budget": 1})   # the engine started again

    def test_prometheus_counts_the_cache(self):
        tok = ByteTokenizer()
        engine = MockEngine(tok, "Hello.", max_context=4096)
        svc = Service(engine, tok, ChatTemplate(Path(__file__).parent / "test_chat_template.jinja"))
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "strata.log"
            log.write_text(self.PARK + "".join(self.SKIPS[1:3]), encoding="utf-8")
            engine.log_path, engine.log_start = str(log), 0
            text = svc.prometheus()
        self.assertIn('strata:conversation_cache_refused_total{reason="budget"} 1\n', text)
        self.assertIn('strata:conversation_cache_refused_total{reason="ram_floor"} 1\n', text)
        self.assertIn("strata:conversation_cache_parks_total 1\n", text)
        self.assertIn("# TYPE strata:conversation_cache_refused_total counter\n", text)
        self.assertEqual(text.count("# TYPE strata:conversation_cache_refused_total"), 1)


class FakeImageGen:
    """One image model's recorder, the interface serve.server reads (status, live, recent, job, cfg)."""

    def __init__(self, model):
        self.model = model
        self.cfg = {"family": "qwen-image", "vision": "mmproj.gguf"}
        self.job = None
        self.ended = []

    def status(self):
        return {"model": self.model, "running": self.job is not None, "quant": "Q8_0", "gpu_policy": "auto",
                "stalls": 0, "images": len(self.ended), "jobs": len(self.ended), "seconds": 1.0, "failed": 0}

    def live(self):
        return None if self.job is None else {"model": self.model, "stage": "sampling", "step": 2, "steps": 8,
                                              "image": 1, "images": 1, "size": "64x64", "progress": 0.3}

    def recent(self):
        return list(self.ended)


class FakeImages:
    def __init__(self, *gens):
        self.gens = {g.model: g for g in gens}
        self.default = self.current = gens[0]

    def recent(self):
        return sorted((r for g in self.gens.values() for r in g.recent()), key=lambda r: r["time"])

    def live_all(self):
        return [g.live() for g in self.gens.values() if g.job is not None]


class ImageRequests(unittest.TestCase):
    """The image side of the API monitor: every model's jobs keep their own rows (model, id, endpoint, prompt),
    sit beside the text requests in one list, and the model cards show every model at once."""

    def setUp(self):
        self.tok = ByteTokenizer()
        self.svc = Service(MockEngine(self.tok, "Hello.", max_context=4096), self.tok,
                           ChatTemplate(Path(__file__).parent / "test_chat_template.jinja"))
        self.a, self.b = FakeImageGen("image-turbo"), FakeImageGen("image-base")
        self.svc.images = FakeImages(self.a, self.b)
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def get(self, path):
        with urllib.request.urlopen(self.base + path, timeout=10) as r:
            return json.loads(r.read())

    def job_row(self, gen, when, finish="stop", error=None, path="/v1/images/generations"):
        row = {"kind": "image", "time": when, "duration_s": 2.5, "finish": finish, "error": error,
               "model": gen.model, "id": f"{gen.model}-{when}", "path": path, "prompt": "a cat",
               "size": "64x64", "n": 1, "steps": 8, "refs": 0, "edit": False,
               "seconds": 2.4, "text_encode_ms": 100.0, "sampling_s": 2.0, "vae_decode_s": 0.3}
        gen.ended.append(row)
        return row

    def test_the_recorder_keeps_model_id_endpoint_and_prompt(self):
        from serve import images as images_api
        gen = object.__new__(images_api.ImageGen)
        gen.model, gen.job, gen.last = "image-turbo", None, None
        import collections
        gen.ended = collections.deque(maxlen=100)
        gen.begin({"n": 1, "width": 64, "height": 64, "steps": 8, "prompt": "a cat",
                   "monitor_path": "/v1/images/generations"})
        job_id = gen.job["id"]
        self.assertIsNotNone(job_id)
        gen.end(None)
        row = gen.ended[0]
        self.assertEqual(row["model"], "image-turbo")
        self.assertEqual(row["path"], "/v1/images/generations")
        self.assertEqual(row["prompt"], "a cat")
        self.assertEqual(row["id"], job_id)
        self.assertEqual(row["finish"], "stop")

    def test_every_models_rows_in_one_list_and_detail(self):
        self.job_row(self.a, 100.0)
        self.job_row(self.b, 200.0, finish="error", error="out of memory", path="/v1/images/edits")
        self.job_row(self.a, 300.0, finish="cancel")
        history = self.get("/api/requests")
        rows = history["requests"]
        self.assertEqual([r["id"] for r in rows], ["image-turbo-300.0", "image-base-200.0", "image-turbo-100.0"])
        self.assertEqual([r["state"] for r in rows], ["cancelled", "error", "completed"])
        self.assertEqual({r["model"] for r in rows}, {"image-turbo", "image-base"})
        self.assertTrue(all(r["kind"] == "image" for r in rows))
        detail = self.get("/api/requests?id=image-base-200.0")
        self.assertEqual(detail["model"], "image-base")
        self.assertEqual(detail["prompt"], "a cat")
        self.assertEqual(detail["error"], {"message": "out of memory"})
        self.assertEqual(detail["sampling_s"], 2.0)
        self.assertEqual(self.get("/api/requests?id=image-turbo-100.0")["path"], "/v1/images/generations")

    def test_text_and_image_requests_share_the_list(self):
        self.svc.begin_request("/v1/chat/completions", {"messages": [], "model": "text-model"})
        self.job_row(self.a, time.time() + 10)   # newer than the text request just begun
        rows = self.get("/api/requests")["requests"]
        self.assertEqual({r["kind"] for r in rows}, {"text", "image"})
        self.assertEqual(rows[0]["kind"], "image")   # the newer one first, whichever model's
        self.assertEqual(rows[1]["model"], "text-model")

    def test_model_cards_are_per_model_not_one_frame(self):
        self.job_row(self.a, 100.0)
        self.b.job = {"stage": "sampling"}
        models = self.get("/api/requests")["models"]
        by_id = {m["id"]: m for m in models}
        self.assertEqual(set(by_id), {self.svc.model, "image-turbo", "image-base"})
        self.assertEqual(by_id[self.svc.model]["kind"], "text")
        self.assertEqual(by_id["image-turbo"]["totals"]["jobs"], 1)
        self.assertEqual(by_id["image-base"]["totals"]["jobs"], 0)
        self.assertTrue(by_id["image-base"]["busy"])
        self.assertEqual(by_id["image-base"]["live"]["stage"], "sampling")
        self.assertIsNone(by_id["image-turbo"]["live"])
        self.assertTrue(by_id["image-turbo"]["default"])
        self.assertFalse(by_id["image-base"]["default"])
        self.assertTrue(by_id["image-turbo"]["edits"])

    def test_missing_id_is_404(self):
        with self.assertRaises(urllib.error.HTTPError) as e:
            self.get("/api/requests?id=nope")
        self.assertEqual(e.exception.code, 404)
        e.exception.close()


class MonitorI18n(unittest.TestCase):
    """The page rides the locales mechanism: its source is Japanese, every catalog has its keys; en and zh
    are translated (placeholders kept), the rest wait as pending pairs (key + ja text), not invented translations."""

    def test_page_marks_japanese_source_and_loads_i18n(self):
        web = Path(__file__).parent / "web"
        html = (web / "monitor.html").read_text(encoding="utf-8")
        self.assertIn('data-i18n-source="ja"', html)
        self.assertIn('src="/web/i18n.js"', html)
        js = (web / "monitor.js").read_text(encoding="utf-8")
        self.assertIn("// i18n-source: ja", js)

    def test_catalogs_carry_the_keys_ja_complete_en_zh_translated_rest_pending(self):
        web = Path(__file__).parent / "web"
        ja = json.loads((web / "locales" / "ja.json").read_text(encoding="utf-8"))
        keys = [k for k in ja if k.startswith("monitor.")]
        self.assertGreater(len(keys), 50)

        def ph(s):
            return set(re.findall(r"\{(\w+)\}", s))
        for code in ("en", "zh"):
            catalog = json.loads((web / "locales" / f"{code}.json").read_text(encoding="utf-8"))
            for key in keys:
                self.assertIn(key, catalog, f"{code}: {key}")
                self.assertIsInstance(catalog[key], str, f"{code}: {key}")
                self.assertTrue(catalog[key].strip(), f"{code}: {key}")
                self.assertEqual(ph(catalog[key]), ph(ja[key]), f"{code}: {key}")
        for code in ("de", "es", "fr", "ko", "pt", "ru"):
            catalog = json.loads((web / "locales" / f"{code}.json").read_text(encoding="utf-8"))
            for key in keys:
                self.assertIn(key, catalog, f"{code}: {key}")
                self.assertEqual(catalog[key], {"pending": ja[key]}, f"{code}: {key}")
        for key in keys:
            self.assertIsInstance(ja[key], str)


if __name__ == "__main__":
    unittest.main()

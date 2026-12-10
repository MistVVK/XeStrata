# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Unit tests for serve/agent_launcher.py."""
import io
import unittest
from contextlib import redirect_stdout

from serve import agent_launcher


class AgentLauncherTests(unittest.TestCase):
    def test_claude_and_codex_env_and_argv(self):
        caps = {
            "model": "qwen4-35b-a3b",
            "endpoints": ["/v1/chat/completions", "/v1/messages", "/v1/responses"],
        }
        cmd, env = agent_launcher.build_harness_launch(
            "claude", "http://127.0.0.1:8095/", api_key="secret", caps=caps)
        self.assertEqual(cmd, ["claude", "--model", "qwen4-35b-a3b"])
        self.assertEqual(env["ANTHROPIC_BASE_URL"], "http://127.0.0.1:8095")
        self.assertEqual(env["ANTHROPIC_API_KEY"], "secret")
        self.assertEqual(env["ANTHROPIC_MODEL"], "qwen4-35b-a3b")

        cmd2, env2 = agent_launcher.build_harness_launch(
            "codex", "http://127.0.0.1:8095", caps=caps, extra_args=["--full-auto"])
        self.assertEqual(cmd2, ["codex", "--model", "qwen4-35b-a3b", "--full-auto"])
        self.assertEqual(env2["OPENAI_BASE_URL"], "http://127.0.0.1:8095/v1")

    def test_fail_closed_missing_endpoint(self):
        caps = {"model": "m", "endpoints": ["/v1/chat/completions"]}
        with self.assertRaises(RuntimeError):
            agent_launcher.check_harness_requirements("claude", caps)
        with self.assertRaises(RuntimeError):
            agent_launcher.check_harness_requirements("codex", caps)

    def test_probe_fallback_to_status(self):
        def fake_get(url, _key):
            if url.endswith("/v1/capabilities"):
                raise OSError("404")
            return {"service": "strata", "model": "fallback-m", "dialects": ["/v1/chat/completions", "/v1/messages"]}

        caps = agent_launcher.probe_server("http://127.0.0.1:8095", getter=fake_get)
        self.assertEqual(caps["model"], "fallback-m")
        self.assertIn("/v1/messages", caps["endpoints"])

    def test_print_env_cli(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = agent_launcher.main(["aider", "--no-probe", "--print-env", "--model", "qwen4"])
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("export OPENAI_API_BASE=http://127.0.0.1:8095/v1", out)
        self.assertIn("aider --model openai/qwen4", out)


if __name__ == "__main__":
    unittest.main()

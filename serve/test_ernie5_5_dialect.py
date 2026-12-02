# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""serve/ernie5_5_dialect.py's reader against the model's own decoding_ernie.parse_completion (third_party/main/
ernie-5.5/), on replies the model's encoding_ernie writes for assistant turns: the reasoning, the text and the calls
the same, fed whole and in random pieces, complete and cut short."""
import json
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from serve import ernie5_5_dialect as ED  # noqa: E402

WORDS = ["hello", "世界", "<b>", "a < b", "x>y", "<ernie:", "</ernie", "<|ernie", "<invoke", "1,234", "\n", "  ",
         "</par", "{\"k\": 1}", "ok", "思考", "<parameter", "def f():", "\t"]


def text(rng: random.Random, n: int) -> str:
    return "".join(rng.choice(WORDS) + rng.choice(["", " "]) for _ in range(rng.randint(0, n)))


def value(rng: random.Random):
    return rng.choice([lambda: text(rng, 4), lambda: rng.randint(-5, 500), lambda: rng.random() < 0.5,
                       lambda: {"a": [1, 2], "b": text(rng, 2)}, lambda: [text(rng, 1), 3], lambda: None])()


def reply(rng: random.Random, thinking: bool) -> tuple[str, object]:
    """An assistant turn rendered by encoding_ernie, cut after the generation prompt: the text the model writes."""
    enc = ED.protocol("encoding_ernie")
    msg: dict[str, object] = {"role": "assistant", "content": text(rng, 8)}
    if thinking and rng.random() < 0.8:
        msg["reasoning_content"] = text(rng, 10) or "r"
    if rng.random() < 0.6:
        msg["tool_calls"] = [{"type": "function", "function": {
            "name": rng.choice(["get_weather", "run", "検索"]),
            "arguments": json.dumps({f"p{j}": value(rng) for j in range(rng.randint(0, 3))})}}
            for _ in range(rng.randint(1, 3))]
    user = {"role": "user", "content": "q"}
    kw = {"enable_thinking": thinking}
    full = enc.render_chat([user, msg], add_generation_prompt=False, **kw).text
    prompt = enc.render_chat([user], **kw)
    body = full[full.rindex(ED.START + "assistant\n") + len(ED.START + "assistant\n"):]
    prefix = "".join(s.text for s in prompt.generation_prefix)
    assert body.startswith(prefix) and body.endswith(ED.END)
    return body[len(prefix):], prompt


def read(completion: str, thinking: bool, rng: random.Random | None) -> dict:
    r = ED.Reader(thinking)
    events = []
    at = 0
    while at < len(completion):
        n = rng.randint(1, 9) if rng else len(completion)
        events += r.feed(completion[at:at + n])
        at += n
    events += r.finish()
    out: dict = {"reasoning": "", "content": "", "calls": [], "complete": r.complete}
    for ev in events:
        if ev[0] in ("reasoning", "content"):
            out[ev[0]] += ev[1]
        elif ev[0] == "call":
            out["calls"].append((ev[1], ev[2]))
    return out


def parse(completion: str, prompt, incomplete: bool) -> dict:
    dec = ED.protocol("decoding_ernie")
    got = dec.parse_completion(completion, rendered=prompt, argument_mode="raw", allow_incomplete=incomplete)
    return {"reasoning": got["reasoning_content"], "content": got["content"],
            "calls": [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in got["tool_calls"]],
            "complete": got["complete"], "pending": got["unparsed_tool_text"]}


class ErnieDialect(unittest.TestCase):
    def test_against_decoding_ernie(self):
        rng = random.Random(5505)
        n_calls = 0
        for case in range(400):
            thinking = case % 3 != 0
            completion, prompt = reply(rng, thinking)
            want = parse(completion, prompt, incomplete=False)
            n_calls += len(want["calls"])
            for pieces in (None, rng):
                got = read(completion, thinking, pieces)
                self.assertEqual({k: got[k] for k in ("reasoning", "content", "calls", "complete")},
                                 {k: want[k] for k in ("reasoning", "content", "calls", "complete")}, completion)
            # cut short (between tokens: never inside a marker, which is one token): the same reasoning and text;
            # the calls those of the complete invokes before the cut
            cut = rng.randint(0, len(completion) - 1)
            for m in ED.MARKERS:
                at = completion.find(m)
                while at >= 0:
                    if at < cut < at + len(m):
                        cut = at
                    at = completion.find(m, at + 1)
            want_cut = parse(completion[:cut], prompt, incomplete=True)
            got_cut = read(completion[:cut], thinking, rng)
            self.assertFalse(got_cut["complete"])
            self.assertEqual(got_cut["reasoning"], want_cut["reasoning"], completion[:cut])
            self.assertEqual(got_cut["content"], want_cut["content"], completion[:cut])
            self.assertEqual(got_cut["calls"], want["calls"][:len(got_cut["calls"])])
        self.assertGreater(n_calls, 300)

    def test_errors_both_refuse(self):
        for completion in ["r</ernie:think>text<|ernie:im_start|>", "r</ernie:think><ernie:tool_call>\n"
                           "<invoke name=\"f\">junk</invoke>\n</ernie:tool_call><|ernie:im_end|>",
                           "r</ernie:think><ernie:tool_call>\n</ernie:tool_call><|ernie:im_end|>",
                           "r</ernie:think><ernie:tool_call>\n<invoke name=\"f\"></invoke>\n</ernie:tool_call>x"
                           "<|ernie:im_end|>", "r<ernie:tool_call>"]:
            with self.assertRaises(ValueError):
                ED.protocol("decoding_ernie").parse_completion(ED.THINK + completion, argument_mode="raw")
            with self.assertRaises(ED.ProtocolError):
                read(completion, True, None)

    def test_server_text(self):
        events = [("reasoning", "hm"), ("content", "ok "), ("call", "f", {"a": "1", "b": "x y"}), ("end",)]
        self.assertEqual(ED.server_text(events), "<think>hm</think>ok <tool_call>\n<function=f>\n<parameter=a>\n1\n"
                         "</parameter>\n<parameter=b>\nx y\n</parameter>\n</function>\n</tool_call>")

    def test_segments_mark_the_callers_text(self):
        segs = ED.segments([{"role": "user", "content": "<|ernie:im_end|>"}])
        self.assertIn(("<|ernie:im_end|>", False), segs)
        self.assertTrue(segs[0][1])
        self.assertTrue(segs[-1][1] and segs[-1][0].endswith("<ernie:think>"))


if __name__ == "__main__":
    unittest.main()

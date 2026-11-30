# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""serve/ernie5_5_dialect.py - ERNIE 5.5 Flash Preview's chat protocol.

The prompt is rendered by the model's own renderer, `encoding_ernie.py`, as third_party/main/ernie-5.5/ keeps it
unchanged: its segments say which text may spell the protocol's added tokens (`segments`, for the tokenizer's
`segments_prompt`).  The reply is read here, a token's text at a time, into the server's form: the reasoning as
`<think>...</think>`, the text, and each call as `<tool_call>\\n<function=NAME>\\n<parameter=K>\\nV\\n</parameter>\\n
</function>\\n</tool_call>` (the form serve's OutputParser reads).  The model writes

    [<ernie:think>] REASONING </ernie:think> CONTENT [<ernie:tool_call>
    <invoke name="NAME"><parameter name="K">V</parameter>...</invoke>
    ...</ernie:tool_call>] <|ernie:im_end|>

where the generation prompt has already opened the thinking (`<ernie:think>`, or `<ernie:think></ernie:think>` with
the thinking off).  `Reader` follows `decoding_ernie.parse_completion`'s rules (argument_mode "raw": every value its
text) and test_ernie5_5_dialect.py holds the two against each other.  Like decoding_ernie's string input, text alone
cannot tell a marker the model wrote as text from the marker token; the engine's reply text is read that way.
"""
from __future__ import annotations

import importlib
import importlib.machinery
import importlib.util
import re
import sys
from pathlib import Path

PROTOCOL_DIR = Path(__file__).resolve().parent.parent / "third_party" / "main" / "ernie-5.5"
_PACKAGE = "xestrata_ernie5_5_protocol"

MASK, START, END = "<|ERNIE_MASK|>", "<|ernie:im_start|>", "<|ernie:im_end|>"
THINK, THINK_END = "<ernie:think>", "</ernie:think>"
CALL, CALL_END = "<ernie:tool_call>", "</ernie:tool_call>"
MARKERS = (THINK, THINK_END, CALL, CALL_END, END, MASK, START)
_INVOKE = re.compile(r'<invoke\s+name="([^"]+)">')
_PARAMETER = re.compile(r'<parameter\s+name="([^"]+)">')
_SPACE = re.compile(r"\s*")


def _skip(text: str, i: int) -> int:
    """Past the white space at i (decoding_ernie's skip_space)."""
    m = _SPACE.match(text, i)
    return m.end() if m else i


def protocol(name: str):
    """The third-party module `name` (encoding_ernie or decoding_ernie), loaded as a package of its folder so that
    decoding_ernie's relative import of encoding_ernie works."""
    if _PACKAGE not in sys.modules:
        spec = importlib.machinery.ModuleSpec(_PACKAGE, None, is_package=True)
        package = importlib.util.module_from_spec(spec)
        package.__path__ = [str(PROTOCOL_DIR)]
        sys.modules[_PACKAGE] = package
    return importlib.import_module(f"{_PACKAGE}.{name}")


def segments(messages, tools=None, **kwargs) -> list[tuple[str, bool]]:
    """The prompt as (text, trusted) pairs: encoding_ernie.render_chat's segments (a trusted one may spell the
    protocol's added tokens; the caller's text never does)."""
    rendered = protocol("encoding_ernie").render_chat(messages, tools, **kwargs)
    return [(s.text, s.allow_special) for s in rendered.segments]


class ProtocolError(ValueError):
    """A reply the protocol does not allow (decoding_ernie's CompletionParseError)."""


class Reader:
    """One reply, a piece of text at a time.  `feed` returns what is final so far as events: ("reasoning", text),
    ("content", text), ("call", name, {key: raw value}) and ("end",); `finish` the rest of a reply that stopped."""

    def __init__(self, thinking: bool = True):
        self.state = "think" if thinking else "content"   # think | content | calls | after | done
        self.buf = ""
        self.calls = 0
        self.complete = False

    def _hold(self) -> int:
        """Where a marker may begin at the end of the buffer (text after it waits for the next piece)."""
        start = max(0, len(self.buf) - max(len(m) for m in MARKERS) + 1)
        for i in range(start, len(self.buf)):
            tail = self.buf[i:]
            if any(m.startswith(tail) for m in MARKERS):
                return i
        return len(self.buf)

    def _marker(self) -> tuple[int, str | None]:
        best, which = -1, None
        for m in MARKERS:
            i = self.buf.find(m)
            if i >= 0 and (best < 0 or i < best):
                best, which = i, m
        return best, which

    def feed(self, text: str) -> list[tuple]:
        self.buf += text
        out: list[tuple] = []
        while self.state != "done":
            at, marker = self._marker()
            if marker is None:
                if self.state in ("think", "content"):
                    cut = self._hold()
                    if cut:
                        out.append(("reasoning" if self.state == "think" else "content", self.buf[:cut]))
                        self.buf = self.buf[cut:]
                elif self.state == "calls":
                    self._invokes(out, final=False)
                elif self.state == "after" and self.buf[:self._hold()].strip():
                    raise ProtocolError("text after the tool-call block")
                break
            before, self.buf = self.buf[:at], self.buf[at + len(marker):]
            self._take(before, marker, out)
        return out

    def _take(self, before: str, marker: str, out: list[tuple]) -> None:
        if self.state in ("think", "content") and before:
            out.append(("reasoning" if self.state == "think" else "content", before))
        if self.state == "think":
            if marker != THINK_END:
                raise ProtocolError(f"expected {THINK_END}, found {marker}")
            self.state = "content"
        elif self.state == "content":
            if marker == CALL:
                self.state = "calls"
            elif marker in (END, MASK):
                self._end(out)
            else:
                raise ProtocolError(f"unexpected control marker {marker}")
        elif self.state == "calls":
            if marker != CALL_END:
                raise ProtocolError("missing closing tool-call tag or unexpected control token inside tools")
            self.buf, rest = before, self.buf
            self._invokes(out, final=True)
            self.buf = rest
            self.state = "after"
        elif self.state == "after":
            if before.strip():
                raise ProtocolError("text after the tool-call block")
            if marker not in (END, MASK):
                raise ProtocolError(f"unexpected control marker {marker}")
            self._end(out)

    def _end(self, out: list[tuple]) -> None:
        self.state, self.complete = "done", True
        out.append(("end",))

    def _invokes(self, out: list[tuple], final: bool) -> None:
        """The complete invokes at the buffer's start become calls; with `final` (the block's end) nothing else may
        be left."""
        text, i = self.buf, 0
        while True:
            i = _skip(text, i)
            m = _INVOKE.match(text, i)
            if m is None:
                break
            args: dict[str, str] = {}
            j = m.end()
            while True:
                j = _skip(text, j)
                if text.startswith("</invoke>", j):
                    j += len("</invoke>")
                    break
                p = _PARAMETER.match(text, j)
                end = -1 if p is None else text.find("</parameter>", p.end())
                if p is None or end < 0:
                    j = -1
                    break
                if p.group(1) in args:
                    raise ProtocolError(f"duplicate parameter {p.group(1)!r}")
                args[p.group(1)] = text[p.end():end]
                j = end + len("</parameter>")
            if j < 0:
                break
            out.append(("call", m.group(1), args))
            self.calls += 1
            i = j
        self.buf = text[i:]
        if final and self.buf.strip():
            raise ProtocolError(f"malformed tool-call block at {self.buf[:40]!r}")
        if final and self.calls == 0:
            raise ProtocolError("empty tool-call block")

    def finish(self) -> list[tuple]:
        """A reply that stopped where it was (its end token not written): what the buffer still holds."""
        out: list[tuple] = []
        if self.state in ("think", "content") and self.buf:
            out.append(("reasoning" if self.state == "think" else "content", self.buf))
            self.buf = ""
        return out


def server_text(events) -> str:
    """The events in the server's reply form (`<think>` around the reasoning, calls as `<tool_call>` XML)."""
    parts, thinking = [], False
    for ev in events:
        if ev[0] == "reasoning":
            if not thinking:
                parts.append("<think>")
                thinking = True
            parts.append(ev[1])
            continue
        if thinking:
            parts.append("</think>")
            thinking = False
        if ev[0] == "content":
            parts.append(ev[1])
        elif ev[0] == "call":
            params = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in ev[2].items())
            parts.append(f"<tool_call>\n<function={ev[1]}>\n{params}</function>\n</tool_call>")
    if thinking:
        parts.append("</think>")
    return "".join(parts)

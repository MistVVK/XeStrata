# SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
"""tools/strata_tokenizer.py - the tokenizer, as the reference implementation of record.

WHY THIS EXISTS AND WHERE IT SITS.  The GGUF carries the whole tokenizer in metadata: `tokenizer.ggml.model`
= `gpt2`, 248,320 `tokens`, 247,587 `merges`, `token_type`, `pre` = `qwen35`, and a Jinja `chat_template`.
None of that needs the 35 GB of weights, so it is extracted into the pack's `tokenizer/` directory
(docs/pack-format.md §6) and this module is what reads it back.  A C++ port follows and is tested against
this one.

THE DECISIVE PROPERTY IS THE ROUND TRIP.  Byte-level BPE maps each BYTE to a printable unicode character so
that any UTF-8 input is representable with no UNK token.  Every failure mode of that mapping - the wrong
offset for a byte, a merge applied in the wrong order, a pre-tokenizer split that drops a character - still
produces plausible token ids.  `decode(encode(s)) == s` is the check that sees them, and it is exact because
the byte layer is lossless.  It is asserted over a corpus chosen to hit the boundaries: multi-byte UTF-8,
emoji (4-byte), combining marks, whitespace runs, and C0 control bytes.
"""
from __future__ import annotations

import bisect
import json
import pathlib
import struct
import sys
import unicodedata
import threading

import regex


# ------------------------------------------------------------------ byte <-> unicode (GPT-2 byte-level BPE)
_RAD_MAGIC = 0x31444152  # "RAD1" little-endian
_MIX_MAGIC = 0x3158494D  # "MIX1" little-endian
_RAD_HEADER_FMT = "<IIQ5Q16Q8Q"
_RAD_VOCAB_FMT = "<IIIIQQQQQiiiiiiIIQQ3Q"
_RAD_STEP_FMT = "<IIQQq"


def _container_family_from_header(magic: int, ver: int) -> str | None:
    if magic == _RAD_MAGIC and ver == 2:
        return "RadV2"
    if magic == _MIX_MAGIC and ver == 1:
        return "MixV1"
    if magic == _MIX_MAGIC and ver == 2:
        return "MixV2"
    return None


def is_rad_file(path) -> bool:
    """Return True if `path` is a readable .rad v2, MIX1 v1, or MIX2 v2 container file."""
    p = pathlib.Path(path)
    if not p.is_file():
        return False
    try:
        with p.open("rb") as f:
            head = f.read(8)
        if len(head) < 8:
            return False
        magic, ver = struct.unpack("<II", head)
        return _container_family_from_header(magic, ver) is not None
    except OSError:
        return False


def _read_rad_vocab(path, want_merges: bool = True):
    p = pathlib.Path(path)
    with p.open("rb") as f:
        hdr_raw = f.read(248)
        if len(hdr_raw) < 248:
            raise ValueError(f"{p}: truncated .rad/.mix header")
        hdr = struct.unpack(_RAD_HEADER_FMT, hdr_raw)
        if _container_family_from_header(hdr[0], hdr[1]) is None:
            raise ValueError(f"{p}: not a .rad v2, MIX1 v1, or MIX2 v2 container")
        str_off, str_bytes = hdr[8], hdr[9]
        vocab_off, vocab_bytes = hdr[18], hdr[19]
        if vocab_off == 0 or vocab_bytes < 128:
            raise ValueError(f"{p}: .rad container has no embedded vocabulary")
        f.seek(str_off)
        sblob = f.read(str_bytes)

        def get_s(off: int) -> str:
            if off == 0 or off >= len(sblob):
                return ""
            end = sblob.find(b"\x00", off)
            if end < 0:
                end = len(sblob)
            return sblob[off:end].decode("utf-8", errors="surrogateescape")

        f.seek(vocab_off)
        vh_raw = f.read(128)
        if len(vh_raw) < 128:
            raise ValueError(f"{p}: truncated .rad vocab header")
        vh = struct.unpack(_RAD_VOCAB_FMT, vh_raw)
        kind, n_tok, n_mrg, n_stp = vh[:4]
        tok_text_off, _tok_score_off, tok_type_off, merge_off, step_off = vh[4:9]
        bos, eos, eot, pad_id, unk, sep = vh[9:15]
        chat_tmpl = get_s(vh[17])
        flags = vh[18]
        if not want_merges:
            return [], [], None, "qwen35", {}, chat_tmpl
        if kind != 1:
            raise ValueError(f"{p}: unsupported .rad tokenizer kind {kind} (expected BPE=1)")
        f.seek(tok_text_off)
        toffs = struct.unpack(f"<{n_tok}Q", f.read(n_tok * 8))
        tokens = [get_s(o) for o in toffs]
        types = None
        if tok_type_off:
            f.seek(tok_type_off)
            types = list(f.read(n_tok))
        merges: list[str] = []
        if n_mrg and merge_off:
            f.seek(merge_off)
            mpairs = struct.unpack(f"<{n_mrg * 2}I", f.read(n_mrg * 8))
            merges = [f"{tokens[mpairs[2 * i]]} {tokens[mpairs[2 * i + 1]]}" for i in range(n_mrg)]
        regex_str = None
        if n_stp and step_off:
            f.seek(step_off)
            for _ in range(n_stp):
                sk, _sf, a0, _a1, _iarg = struct.unpack(_RAD_STEP_FMT, f.read(32))
                if sk == 33:  # kRadPreSplit
                    regex_str = get_s(a0)
        ignore_merges = bool(flags & 1)
        pre = Tokenizer._hf_pre(regex_str, ignore_merges) if regex_str else "qwen35"
        special: dict[str, int] = {}
        for name, val in (("bos", bos), ("eos", eos), ("eot", eot), ("pad", pad_id), ("unk", unk), ("sep", sep)):
            if 0 <= val < n_tok:
                special[f"tokenizer.ggml.{name}_token_id"] = val
        return tokens, merges, types, pre, special, chat_tmpl


def rad_chat_template(path) -> str:
    """Return the embedded Jinja chat template from a .rad v2 container (empty string if absent)."""
    _toks, _mrg, _ty, _pre, _sp, tmpl = _read_rad_vocab(path, want_merges=False)
    return tmpl


def bytes_to_unicode() -> dict[int, str]:
    """The GPT-2 byte encoder: 256 bytes -> 256 printable characters, reversibly.

    Bytes 33..126, 161..172 and 174..255 map to themselves; the remaining 68 (space, newline, the C0
    controls and the high range that would be invisible) are shifted into 256+n so that no byte is
    unprintable.  The shift is the whole trick and getting its ORDER wrong is invisible in the output ids.
    """
    bs = (list(range(0x21, 0x7F)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


BYTE_TO_UNICODE = bytes_to_unicode()
_BYTE_MAP = tuple(BYTE_TO_UNICODE[b] for b in range(256))
UNICODE_TO_BYTE = {v: k for k, v in BYTE_TO_UNICODE.items()}

# The `qwen35` pre-tokenizer, transcribed from the ORACLE rather than from the family resemblance:
# `.ref/llama.cpp/src/llama-vocab.cpp` L396, `case LLAMA_VOCAB_PRE_TYPE_QWEN35`.  The commented-out line
# above it is the `tokenizer.json` original, and llama.cpp's active version differs from it - it spells the
# contraction classes out instead of using `(?i:...)`, which is behaviourally the same.
#
# THE `\p{M}` IS THE WHOLE POINT OF THIS BEING TRANSCRIBED.  The QWEN3 pattern two cases earlier (L389) is
# the same shape with `\p{L}` where this has `[\p{L}\p{M}]` and without `\p{M}` in the punctuation negation.
# Writing the QWEN3 pattern for `qwen35` looks right, round-trips perfectly, and is wrong: a combining mark
# is `\p{M}`, so without it the mark gets swallowed into the following punctuation run and a token like `_j`
# never forms.  It cost 3 strings out of 1875 and only `tokenize_oracle_check` could see it.
QWEN35_PATTERN = (
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

# `qwen2` (Qwen3-VL-8B, the image model's text encoder): llama.cpp's LLAMA_VOCAB_PRE_TYPE_QWEN2 (`src/llama-vocab.cpp`
# L389 at de7fa0a3), the qwen35 shape with `\p{L}` alone (no combining marks).
QWEN2_PATTERN = (
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"
    r"|[^\r\n\p{L}\p{N}]?\p{L}+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

# `glm4` and `glm5` (GLM-5.3-Flash): llama.cpp's LLAMA_VOCAB_PRE_TYPE_CHATGLM4 (`src/llama-vocab.cpp` L406 at
# de7fa0a3), the llama3 shape with `\p{L}` alone, and `ignore_merges` (L2407): a pre-token piece that is itself in
# the vocabulary is that one token, without running the merges.
CHATGLM4_PATTERN = (
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"
    r"|[^\r\n\p{L}\p{N}]?\p{L}+"
    r"|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

# `hunyuanimage3` (HunyuanImage 3.0, the image model that reads its own prompt): the regex its HF
# `tokenizer.json` carries is QWEN2's shape (`\p{N}` alone, no combining marks) - 20 probe strings split the same
# way with the two patterns, measured 2026-10-24 - but the file sets `model.ignore_merges`, which `qwen2` does not.
# So it is its own entry rather than a reuse of `qwen2`: the same pieces, and a piece that is itself a vocabulary
# token (a CJK string, a whole word) taken as that one token instead of run through the merges.
HUNYUANIMAGE3_PRE = "hunyuanimage3"

# `gpt2` (Florence-2's BART tokenizer: RoBERTa's, GPT-2's vocabulary): Hugging Face's ByteLevel pre-tokenizer with
# its regex on (`use_regex`, the default; tokenizers' `byte_level.rs`, GPT-2's encoder.py), `add_prefix_space` off.
GPT2_PATTERN = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"

# `inkling2` (Inkling-2-Mini, Thinking Machines): o200k's split as its `tokenizer.json` writes it (Unsloth's GGUF names
# it `inkling2`), with `model.ignore_merges` set.
INKLING2_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

# `tekken` / `pixtral` (Nemotron-Labs-Image-30B-A3B): Tekken single-digit `\p{N}` split with `model.ignore_merges` set.
# AtomicChat GGUFs tag `tokenizer.ggml.pre = "pixtral"` while HF `tokenizer.json` uses this exact Tekken regex.
TEKKEN_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

# `ernie5` (ERNIE 5.5 Flash Preview): not one regex but the chain of Hugging Face pre-tokenizers its `tokenizer.json`
# carries, each applied to every piece the one before it left (`Sequence`): `Digits` (runs of numeric characters apart
# from the rest: Rust's `char::is_numeric`, the categories Nd, Nl and No, so "１1" and "١1" stay one run), five `Split`s
# with behavior `Isolated` (a match is a piece of its own, and so is the text between two), then `ByteLevel` without its
# regex (the byte mapping alone, which _encode_plain does).  Numbers end up in groups of three counted from the right
# ("1234567" -> "1", "234", "567"), and runs of kana and the common kanji are pieces of their own.  `\A`, `\z` and `\G`
# are the piece's start, its end and where the search resumed (Oniguruma's, as the `regex` module reads them).
# Transcribed from the file and compared with it whole (`from_hf`), never classified by probes: a step left out still
# round-trips.
#
# ONE SPELLING DIFFERS BETWEEN THE TWO ENGINES.  In Oniguruma's Ruby syntax (Hugging Face's) `\p{Nd}{3}+` repeats the
# group of three; in the `regex` module `{3}+` is possessive, exactly three.  Read as the module reads it, "1234567"
# keeps "1" with "23" and splits 123 / 456 / 7 instead of 1 / 234 / 567 (the oracle check saw it).  _ONIG_SPELLING
# rewrites it before compiling; the file's text stays what `from_hf` compares.
ERNIE5_SEQUENCE = (
    ("digits", ""),
    ("split", r"\p{Nd}{1,510}(?=(?>\p{Nd}{510})*(?:\P{Nd}|$))|\G\p{Nd}{510}"),
    ("split", r"\A\p{Nd}{1,2}(?=\p{Nd}{3}+\z)"),
    ("split", r"\A\p{Nd}{3}|\G\p{Nd}{3}"),
    ("split", "[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+"),
    ("split", "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+"
              "| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+"),
)


def _ernie5_hf_pre_tokenizer() -> dict:
    """ERNIE5_SEQUENCE as a tokenizer.json writes it (what `from_hf` compares the file's `pre_tokenizer` with)."""
    steps: list[dict] = []
    for kind, pattern in ERNIE5_SEQUENCE:
        if kind == "digits":
            steps.append({"type": "Digits", "individual_digits": False})
        else:
            steps.append({"type": "Split", "pattern": {"Regex": pattern}, "behavior": "Isolated", "invert": False})
    steps.append({"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False})
    return {"type": "Sequence", "pretokenizers": steps}


_ONIG_SPELLING = {r"\p{Nd}{3}+": r"(?:\p{Nd}{3})+"}


class _PreSequence:
    """A chain of pre-tokenizer steps with the one method the tokenizer asks of a compiled regex: `findall`."""

    _DIGIT_RUNS = regex.compile(r"\p{N}+|\P{N}+")

    def __init__(self, steps):
        self.steps = [(kind, regex.compile(self._module_spelling(pattern)) if kind == "split" else None)
                      for kind, pattern in steps]

    @staticmethod
    def _module_spelling(pattern: str) -> str:
        for onig, module in _ONIG_SPELLING.items():
            pattern = pattern.replace(onig, module)
        return pattern

    def findall(self, text: str) -> list[str]:
        pieces = [text] if text else []
        for kind, pat in self.steps:
            out: list[str] = []
            for p in pieces:
                if kind == "digits":
                    out.extend(self._DIGIT_RUNS.findall(p))
                    continue
                pos = 0
                for m in pat.finditer(p):
                    if m.end() == m.start():
                        continue
                    if m.start() > pos:
                        out.append(p[pos:m.start()])
                    out.append(m.group(0))
                    pos = m.end()
                if pos < len(p):
                    out.append(p[pos:])
            pieces = out
        return pieces


# The GGUF's `tokenizer.ggml.pre` -> (pattern, ignore_merges, where the pattern was transcribed from).  A `pre` not
# listed is refused: tokenizing it with another type's pattern gives plausible tokens the model was not trained on.
PRE_TYPES = {
    "qwen35": (QWEN35_PATTERN, False, ".ref/llama.cpp src/llama-vocab.cpp L396 (LLAMA_VOCAB_PRE_TYPE_QWEN35)"),
    "qwen4": (QWEN35_PATTERN, True, "unsloth/Qwen4-35B-A3B-GGUF / llama.cpp 74e7f446 (LLAMA_VOCAB_PRE_TYPE_QWEN4)"),
    "qwen2": (QWEN2_PATTERN, False, "llama.cpp de7fa0a3 src/llama-vocab.cpp L389 (LLAMA_VOCAB_PRE_TYPE_QWEN2)"),
    "glm4": (CHATGLM4_PATTERN, True, "llama.cpp de7fa0a3 src/llama-vocab.cpp L406 (LLAMA_VOCAB_PRE_TYPE_CHATGLM4)"),
    "glm5": (CHATGLM4_PATTERN, True, "llama.cpp de7fa0a3 src/llama-vocab.cpp L406 (LLAMA_VOCAB_PRE_TYPE_CHATGLM4)"),
    HUNYUANIMAGE3_PRE: (QWEN2_PATTERN, True, "tencent/HunyuanImage-3.0*'s tokenizer.json, 2026-10-24"),
    "gpt2": (GPT2_PATTERN, False, "Hugging Face tokenizers' ByteLevel pre-tokenizer (byte_level.rs), GPT-2's"),
    "inkling2": (INKLING2_PATTERN, True, "strata-engine/Inkling-2-Mini-Strata's tokenizer.json (04996a1e), 2026-11-23"),
    "gigachat4": (INKLING2_PATTERN, False,
                  "ai-sage/GigaChat4-37B-A4B-bf16 tokenizer.json (c1b16435), llama.cpp PR #32767"),
    "ernie5": (ERNIE5_SEQUENCE, False, "baidu/ERNIE-5.5-Flash-Preview's tokenizer.json (ace1100d), 2026-11-24"),
    "tekken": (TEKKEN_PATTERN, True, "llama.cpp src/llama-vocab.cpp (LLAMA_VOCAB_PRE_TYPE_TEKKEN)"),
    "pixtral": (TEKKEN_PATTERN, True, "Nemotron-Labs-Image-30B-A3B / Tekken GGUF (tokenizer.ggml.pre=pixtral)"),
}

# The strings a file's pre-tokenizer regex is compared against another shape's on: enough of the classes
# (contractions, letters, digits, punctuation runs, every kind of whitespace run, CJK, marks, emoji) that two
# regexes which agree here agree on the shapes that differ.  The comparison is by what they split, not by their
# text: `(?i:'s|'t|...)` and the spelled-out alternatives of the same machine are written differently.
_PRE_PROBES = (
    "A red fox in the snow", "日本語 abc123", "hello, world!", "x  y\n\nz", "don't stop",
    "2026-10-24 12:34:56", "(a+b)*c", "éclair naïve", "1 23 456 7890", "  leading", "trailing  ",
    "\U0001f642 emoji", "tab\there", "\r\n crlf", "User: hi\n\nAssistant: ok", "e.g. i.e. etc.",
    "MiXeD_CaSe and-dash", "かな漢字カナカンジ", "\u1eb0\u1eb1 with macrons", "\u0660\u0661 arabic-indic digits",
)


class Tokenizer:
    def __init__(self, tokens: list[str], merges: list[str], token_types: list[int] | None = None,
                 pre: str = "qwen35", special_ids: dict[str, int] | None = None,
                 normalizer: str | None = None):
        self.tokens = tokens
        self.pre = pre
        self.token_types = token_types
        self.special_ids = special_ids or {}
        self.normalizer = normalizer
        self.ids = {t: i for i, t in enumerate(tokens)}
        if len(self.ids) != len(tokens):
            raise ValueError("vocabulary has duplicate tokens: %d entries, %d unique"
                             % (len(tokens), len(self.ids)))
        # Merge rules as (left, right) -> rank.  A merge list that is not a total order over its pairs, or one
        # naming a token that is not in the vocabulary, would make BPE silently produce different ids than the
        # model was trained with, so both are checked here rather than discovered as a bad answer later.
        self.ranks: dict[tuple[str, str], int] = {}
        for i, m in enumerate(merges):
            parts = m.split(" ")
            if len(parts) != 2:
                raise ValueError("merge %d is not a pair: %r" % (i, m))
            if parts[0] not in self.ids or parts[1] not in self.ids:
                raise ValueError("merge %d names a token outside the vocabulary: %r" % (i, m))
            self.ranks[(parts[0], parts[1])] = i
        if pre not in PRE_TYPES:
            raise ValueError("pre-tokenizer %r is not supported (%s)" % (pre, ", ".join(sorted(PRE_TYPES))))
        pattern, self.ignore_merges, _ = PRE_TYPES[pre]
        self._re = regex.compile(pattern) if isinstance(pattern, str) else _PreSequence(pattern)

        # The literals matched directly instead of being run through BPE.  GGUF token types: 3 = CONTROL,
        # 4 = USER_DEFINED.  The two classes behave DIFFERENTLY and llama.cpp's own tokenizer settled which:
        #
        #   * type 4 (USER_DEFINED: `<think>`, `<tool_call>`, `<tool_response>`, ...) is matched ALWAYS,
        #     with or without parse_special.
        #   * type 3 (CONTROL: `<|im_start|>`, `<|im_end|>`, `<|endoftext|>`, ...) is matched ONLY when
        #     parse_special is set.
        #
        # Measured, not assumed: with parse_special=False the oracle still emitted `<tool_response>` as one
        # token and mine emitted four, and the three disagreements were exactly the type-4 cases while every
        # type-3 case agreed.  Treating both classes alike costs 3 strings in 1229 and silently changes a chat
        # prompt, because `<|im_end|>` decomposed into ordinary pieces is not the token the model expects.
        self._vis_base: int | None = None
        self._vis_count = 0
        self._vis_always = False
        vis0 = self.ids.get("<|vis_0|>")
        if vis0 is not None and token_types and vis0 < len(token_types) and token_types[vis0] in (3, 4):
            vis_ty = token_types[vis0]
            c = 0
            n_tok = len(tokens)
            while vis0 + c < n_tok and token_types[vis0 + c] == vis_ty and tokens[vis0 + c] == f"<|vis_{c}|>":
                c += 1
            if c > 0:
                self._vis_base = vis0
                self._vis_count = c
                self._vis_always = vis_ty == 4

        self.special_tokens: dict[str, int] = {}
        vis_lo = self._vis_base if self._vis_base is not None else -1
        vis_hi = vis_lo + self._vis_count if vis_lo >= 0 else -1
        if token_types:
            for i, ty in enumerate(token_types):
                if ty in (3, 4):
                    if vis_lo <= i < vis_hi:
                        continue
                    self.special_tokens[tokens[i]] = i
        always = [t for t, i in self.special_tokens.items() if token_types and token_types[i] == 4]
        self.control_tokens = [t for t, i in self.special_tokens.items() if token_types and token_types[i] == 3]
        vis_extra = [r"<\|vis_\d+\|>"] if self._vis_count > 0 else []
        # Longest literal first, or `<|im_end|>` could match a shorter prefix of itself.  `regex.escape` so a
        # token containing regex metacharacters (several do: `<|`, `[`, `(`) is matched literally.
        self._always_re = self._alt(always, vis_extra if self._vis_always else ())
        self._special_re = self._alt(list(self.special_tokens), vis_extra)
        # Initialize once, rather than allocating a default dict and looking it up
        # through __dict__.setdefault on each encoded segment or decoded token.
        self._piece_ids: dict[str, list[int]] = {}
        self._bytes_cache: dict[int, bytes] = {}
        # How far a special-token match can look ahead of where it starts (PromptEncoder's margin).
        self.max_special_len = max((len(t) for t in self.special_tokens), default=1)
        if self._vis_count > 0:
            self.max_special_len = max(self.max_special_len, len(f"<|vis_{self._vis_count - 1}|>"))

    @staticmethod
    def _alt(literals: list[str], extra=()):
        parts = [regex.escape(s) for s in sorted(literals, key=len, reverse=True)]
        parts.extend(extra)
        if not parts:
            return None
        return regex.compile("|".join(parts))

    # -------------------------------------------------------------- constructors
    @classmethod
    def from_gguf(cls, path) -> "Tokenizer":
        sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
        from gguf_reader import GGUFFile
        md = GGUFFile(pathlib.Path(path)).metadata
        need = ["tokenizer.ggml.tokens", "tokenizer.ggml.merges"]
        missing = [k for k in need if k not in md]
        if missing:
            raise ValueError("GGUF is missing %s; it does not carry a tokenizer" % ", ".join(missing))
        model = md.get("tokenizer.ggml.model")
        if model != "gpt2":
            raise ValueError("expected a byte-level BPE tokenizer (model 'gpt2'), got %r" % model)
        special = {k: int(md[k]) for k in md
                   if k.startswith("tokenizer.ggml.") and k.endswith("_token_id")}
        return cls(list(md["tokenizer.ggml.tokens"]), list(md["tokenizer.ggml.merges"]),
                   list(md.get("tokenizer.ggml.token_type") or []) or None,
                   md.get("tokenizer.ggml.pre", "qwen35"), special)

    # -------------------------------------------------------------- Hugging Face's tokenizer.json
    @staticmethod
    def _hf_regex(pre_tokenizer) -> str:
        """The file's pre-tokenizer regex, out of the `Split` (or the `Sequence` that starts with one)."""
        pt = pre_tokenizer
        while isinstance(pt, dict) and pt.get("type") == "Sequence":
            pt = (pt.get("pretokenizers") or [None])[0]
        if not isinstance(pt, dict) or pt.get("type") != "Split":
            raise ValueError("tokenizer.json has no Split pre-tokenizer (got %r)" % (pre_tokenizer,))
        pat = pt.get("pattern")
        regex_str = pat.get("Regex") if isinstance(pat, dict) else pat
        if not isinstance(regex_str, str):
            raise ValueError("tokenizer.json's Split pre-tokenizer has no Regex: %r" % (pat,))
        return regex_str

    @classmethod
    def _hf_pre(cls, regex_str: str, ignore_merges: bool) -> str:
        """Which `pre` of PRE_TYPES the file's regex is: the shape whose pattern splits the probe strings the same
        way, preferring the one whose ignore_merges agrees with the file's (two shapes can share a pattern:
        `qwen2` and `hunyuanimage3` do, and they differ only in that).  Unknown is refused, as an unlisted `pre`
        is: pieces the model was not trained with give plausible tokens."""
        try:
            theirs = regex.compile(regex_str)
        except regex.error as e:
            raise ValueError("tokenizer.json's pre-tokenizer regex does not compile: %s" % e)
        hits = []
        for name, (pattern, im, _where) in PRE_TYPES.items():
            if im != ignore_merges or not isinstance(pattern, str):
                continue
            if all(theirs.findall(s) == regex.compile(pattern).findall(s) for s in _PRE_PROBES):
                hits.append(name)
        if not hits:
            raise ValueError("tokenizer.json's pre-tokenizer is not a shape XeStrata knows (%s)" % regex_str[:80])
        return sorted(hits)[0]

    @classmethod
    def from_hf(cls, path) -> "Tokenizer":
        """Hugging Face's `tokenizer.json` (a byte-level BPE: HunyuanImage 3.0 ships one, and no GGUF): `model.vocab`
        and `model.merges` the vocabulary and the merge list, `added_tokens` the literals (a `special` one a CONTROL,
        matched only with parse_special, as llama.cpp's GGUF types say), the `pre_tokenizer`'s Regex classified
        against PRE_TYPES by what it splits.  `path` is the file or the folder that holds it."""
        f = pathlib.Path(path)
        if f.is_dir():
            f = f / "tokenizer.json"
        j = json.loads(f.read_text(encoding="utf-8"))
        model = j.get("model") or {}
        vocab = model.get("vocab")
        if not isinstance(vocab, dict):
            raise ValueError("%s: no model.vocab (a BPE tokenizer.json is expected)" % f)
        added = j.get("added_tokens") or []
        # the ids the vocabulary and the added tokens use (an added token may already be in the vocabulary, as
        # RoBERTa's <s> and </s> are)
        n = max([int(i) + 1 for i in vocab.values()] + [int(a["id"]) + 1 for a in added] + [0])
        tokens = [""] * n
        for t, i in vocab.items():
            tokens[int(i)] = t
        types = [1] * n
        special_ids: dict[str, int] = {}
        for a in added:
            i = int(a["id"])
            tokens[i] = a["content"]
            special_ids[a["content"]] = i
            types[i] = 3 if a.get("special") else 1
        raw_merges = model.get("merges") or []
        merges = [m if isinstance(m, str) else " ".join(m) for m in raw_merges]
        pt = j.get("pre_tokenizer") or {}
        if pt == _ernie5_hf_pre_tokenizer():
            pre = "ernie5"
            # ErnieChatTokenizer's rule (the model folder's tokenization_ernie.py): in the text its renderer marks
            # trusted every added token is a literal, special or not (`<ernie:think>` and `<ernie:tool_call>` are not
            # "special"), and in ordinary text none is.  That is parse_special exactly, so every added token is a
            # CONTROL here.
            added_ids = set(special_ids.values())
            types = [3 if t in added_ids else 1 for t in range(n)]
        elif pt.get("type") == "ByteLevel":   # GPT-2's own regex inside the byte layer (Florence-2's, RoBERTa's)
            if pt.get("add_prefix_space") or pt.get("use_regex") is False or model.get("ignore_merges"):
                raise ValueError("%s: a ByteLevel pre-tokenizer with a prefix space or without its regex" % f)
            pre = "gpt2"
        else:
            pre = cls._hf_pre(cls._hf_regex(pt), bool(model.get("ignore_merges")))
        if model.get("dropout") not in (None, 0, 0.0):
            raise ValueError("%s: a BPE dropout of %r is not supported" % (f, model["dropout"]))
        if model.get("continuing_subword_prefix") or model.get("end_of_word_suffix"):
            raise ValueError("%s: word-suffix / subword-prefix BPE is not this shape" % f)
        norm = j.get("normalizer")
        norm_type = None
        if norm is not None:
            norm_type = norm.get("type") if isinstance(norm, dict) else None
            if norm_type != "NFC":
                raise ValueError("%s: a normalizer (%s) is not applied here" % (f, norm_type))
        # Record eos/bos token IDs from adjacent config.json / tokenizer_config.json so serve's stop_token_ids()
        # recognizes model-specific stop tokens such as Suzume-1Bv0's `<eos>` (id 3).
        for sidecar_name in ("config.json", "tokenizer_config.json"):
            sc = f.parent / sidecar_name
            if not sc.is_file():
                continue
            try:
                sj = json.loads(sc.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(sj, dict):
                continue
            eos_id = sj.get("eos_token_id")
            if isinstance(eos_id, int) and not isinstance(eos_id, bool) and 0 <= eos_id < n:
                special_ids.setdefault("tokenizer.ggml.eos_token_id", eos_id)
            elif isinstance(sj.get("eos_token"), str) and sj["eos_token"] in special_ids:
                special_ids.setdefault("tokenizer.ggml.eos_token_id", special_ids[sj["eos_token"]])
            bos_id = sj.get("bos_token_id")
            if isinstance(bos_id, int) and not isinstance(bos_id, bool) and 0 <= bos_id < n:
                special_ids.setdefault("tokenizer.ggml.bos_token_id", bos_id)
            elif isinstance(sj.get("bos_token"), str) and sj["bos_token"] in special_ids:
                special_ids.setdefault("tokenizer.ggml.bos_token_id", special_ids[sj["bos_token"]])
        return cls(tokens, merges, types, pre, special_ids, normalizer=norm_type)

    @classmethod
    def from_rad(cls, path) -> "Tokenizer":
        """Read the embedded byte-level BPE tokenizer from a .rad v2 container without external files."""
        tokens, merges, types, pre, special, _tmpl = _read_rad_vocab(path, want_merges=True)
        return cls(tokens, merges, types, pre, special)

    @classmethod
    def from_dir(cls, path):
        """The tokenizer `extract` wrote into a pack's `tokenizer/` folder, with the `pre` it declared (an export
        older than the field is Qwen3.8's, `qwen35`); a Unigram one (`model` t5: llm-jp-4.1) is strata_unigram's, a
        PLaMo one (`model` plamo3: PLaMo 3 Translate) strata_plamo's."""
        path = pathlib.Path(path)
        cfg_file = path / "tokenizer.json"
        cfg = json.loads(cfg_file.read_text(encoding="utf-8")) if cfg_file.exists() else {}
        if cfg.get("model") == "t5":
            sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
            from strata_unigram import UnigramTokenizer
            return UnigramTokenizer.from_dir(path, cfg)
        if cfg.get("model") in ("plamo2", "plamo3"):
            sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
            from strata_plamo import PlamoTokenizer
            return PlamoTokenizer.from_dir(path, cfg)
        vocab = json.loads((path / "vocab.json").read_text(encoding="utf-8"))
        tokens = [""] * len(vocab)
        for t, i in vocab.items():
            tokens[i] = t
        merges = (path / "merges.txt").read_text(encoding="utf-8").split("\n")
        types = json.loads((path / "token_type.json").read_text())
        return cls(tokens, merges, types, cfg.get("pre", "qwen35"), cfg.get("special_ids"))

    # -------------------------------------------------------------- the algorithm
    def _bpe(self, word: str) -> list[str]:
        """Merge `word` (already byte-mapped) by LOWEST RANK first, repeatedly - not left to right.

        Applying merges in list order rather than rank order is the classic BPE bug: it produces a different
        segmentation and a plausible token count.

        A word longer than HEAP_MIN symbols (a long CJK run, a minified blob: one pre-token piece of thousands of
        bytes) goes to _bpe_heap, which applies the same merges in the same order without rescanning every pair
        after each merge (#268: that rescan is O(n^2) and took seconds on an 8K-character CJK run).
        """
        if len(word) > self.HEAP_MIN:
            return self._bpe_heap(word)
        # `self` is read ONCE, here.  #1385: an interpreter (CPython 3.14.4) was seen handing this frame an int
        # for `self` partway through the scan (`'int' object has no attribute 'ranks'`).  Nothing in this class
        # can do that (no cache, decorator, slots or callback; a thread hammering test cannot make it happen),
        # so the scan below works on a local and no longer re-reads `self` once per symbol pair.
        ranks_get = self.ranks.get
        parts = list(word)
        while len(parts) > 1:
            best, best_rank = None, None
            for i in range(len(parts) - 1):
                r = ranks_get((parts[i], parts[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best, best_rank = i, r
            if best is None:
                break
            parts[best:best + 2] = [parts[best] + parts[best + 1]]
        return parts

    HEAP_MIN = 64       # words up to this many symbols keep the scan above, unchanged

    def _bpe_heap(self, word: str) -> list[str]:
        """_bpe's result in O(n log n): the symbols as a linked list, every adjacent pair with a rank in a heap
        keyed (rank, position).  Popping the lowest rank and then the lowest position is exactly the order the
        scan picks (its strict `<` keeps the leftmost of equal ranks), and a symbol's position is where it starts
        in the word, which only its left neighbour's merge can change - so a popped pair whose two symbols are
        no longer the ones it was pushed with is stale and skipped."""
        import heapq
        parts = list(word)
        n = len(parts)
        gone = [False] * n                              # merged into its left neighbour
        nxt = list(range(1, n)) + [-1]
        prv = list(range(-1, n - 1))
        ranks = self.ranks
        heap = []
        for i in range(n - 1):
            r = ranks.get((parts[i], parts[i + 1]))
            if r is not None:
                heap.append((r, i, parts[i], parts[i + 1]))
        heapq.heapify(heap)
        while heap:
            r, i, left, right = heapq.heappop(heap)
            j = nxt[i]
            if gone[i] or parts[i] != left or j < 0 or parts[j] != right:
                continue                                # stale: one of its symbols has merged since
            parts[i] = left + right
            gone[j] = True                              # j is gone: i takes its place in the list
            k = nxt[j]
            nxt[i] = k
            if k >= 0:
                prv[k] = i
                r2 = ranks.get((parts[i], parts[k]))
                if r2 is not None:
                    heapq.heappush(heap, (r2, i, parts[i], parts[k]))
            p = prv[i]
            if p >= 0:
                r2 = ranks.get((parts[p], parts[i]))
                if r2 is not None:
                    heapq.heappush(heap, (r2, p, parts[p], parts[i]))
        return [s for s, g in zip(parts, gone) if not g]

    PIECE_CACHE_MAX = 200_000    # pre-tokenizer pieces remembered (an agent resends its whole history every turn)

    def _encode_plain(self, text: str) -> list[int]:
        if self.normalizer == "NFC":
            text = unicodedata.normalize("NFC", text)
        out: list[int] = []
        # A piece's ids depend on the piece alone, so repeated pieces (most of a resent conversation) are looked up
        # instead of merged again.  The ids are the ones _bpe gives: this only skips the work.
        cache = self._piece_ids
        for piece in self._re.findall(text):
            got = cache.get(piece)
            if got is None:
                mapped = piece.encode("utf-8").decode("latin-1").translate(_BYTE_MAP)
                whole = self.ids.get(mapped) if self.ignore_merges else None
                if whole is not None:
                    got = [whole]
                else:
                    got = []
                    for tok in self._bpe(mapped):
                        i = self.ids.get(tok)
                        if i is None:
                            raise KeyError("BPE produced a token outside the vocabulary: %r" % tok)
                        got.append(i)
                if len(cache) < self.PIECE_CACHE_MAX:
                    cache[piece] = got
            out.extend(got)
        return out

    def _encode_matching(self, text: str, pat, plain=(), marks: list | None = None) -> list[int]:
        """Encode `text`, emitting any literal `pat` matches as single tokens and BPE-ing the rest.

        The split happens on the RAW text, before the byte mapping, because a special token's string is a
        literal to match rather than bytes to decompose.  Everything between the matches is tokenized
        normally - which is why a near-miss like `<|im_star` still costs ordinary tokens.  A match that starts
        inside one of the `plain` (start, end) spans is left to the text around it (#537).

        `marks`, when given, receives (end of the match in `text`, ids so far) for every match: the points where
        the encoding of a longer text with the same beginning can resume (PromptEncoder).
        """
        if pat is None:
            return self._encode_plain(text)
        out: list[int] = []
        pos = 0
        # Matches arrive in text order. For reusable span sequences, consume each
        # span once instead of scanning the entire list for every literal match.
        # Sorting a copy handles unsorted/overlapping input without mutating it.
        # Other iterables keep the original consumption semantics below.
        span_sequence = isinstance(plain, (list, tuple)) and bool(plain)
        if span_sequence:
            spans = iter(sorted(plain))
            upcoming = next(spans, None)
            plain_end = 0
        for m in pat.finditer(text):
            start = m.start()
            if span_sequence:
                while upcoming is not None and upcoming[0] <= start:
                    plain_end = max(plain_end, upcoming[1])
                    upcoming = next(spans, None)
                if start < plain_end:
                    continue
            elif plain and any(a <= start < b for a, b in plain):
                continue
            if start > pos:
                out.extend(self._encode_plain(text[pos:start]))
            tok_text = m.group(0)
            tid = self.special_tokens.get(tok_text)
            if tid is None and self._vis_base is not None and tok_text.startswith("<|vis_") and tok_text.endswith("|>"):
                idx_s = tok_text[6:-2]
                if idx_s == "0" or (idx_s and not idx_s.startswith("0")):
                    idx = int(idx_s)
                    if 0 <= idx < self._vis_count:
                        tid = self._vis_base + idx
            if tid is None:
                out.extend(self._encode_plain(tok_text))
            else:
                out.append(tid)
            pos = m.end()
            if marks is not None:
                marks.append((pos, len(out)))
        if pos < len(text):
            out.extend(self._encode_plain(text[pos:]))
        return out

    def encode(self, text: str, parse_special: bool = False, plain=()) -> list[int]:
        """Tokenize `text`.

        `parse_special` controls only the type-3 CONTROL literals such as `<|im_end|>`; the type-4
        USER_DEFINED ones such as `<think>` are matched either way.  See the note in `__init__`.
        `plain`: (start, end) spans of `text` that are ordinary text even where they spell a literal - a
        `</think>` quoted in a message (#537) - and are tokenized with the text around them.
        """
        return self._encode_matching(text, self._special_re if parse_special else self._always_re, plain)

    def encode_marked(self, text: str, parse_special: bool = False,
                      plain=()) -> tuple[list[int], list[tuple[int, int]]]:
        """encode() and its resume points: (end offset in `text`, ids so far) after every special-token match."""
        marks: list[tuple[int, int]] = []
        return self._encode_matching(text, self._special_re if parse_special else self._always_re, plain, marks), marks

    def segments_prompt(self, segments) -> tuple[str, list[tuple[int, int]]]:
        """A prompt a renderer gives as segments - (text, trusted) pairs, ERNIE 5.5's `EncodeSegment` - as the text and
        the `plain` spans encode(text, parse_special=True, plain=...) takes: every untrusted segment's span.  That is
        ErnieChatTokenizer.encode_segments' rule (the literals matched only inside a trusted segment, the ordinary text
        between two literals encoded as one run across segments) wherever no literal crosses a segment boundary, which
        the renderer never writes; one that does is refused, not encoded another way."""
        text: list[str] = []
        plain: list[tuple[int, int]] = []
        bounds: list[int] = []
        pos = 0
        for seg_text, trusted in segments:
            if not seg_text:
                continue
            if not trusted:
                plain.append((pos, pos + len(seg_text)))
            text.append(seg_text)
            pos += len(seg_text)
            bounds.append(pos)
        joined = "".join(text)
        if self._special_re is not None:
            cuts = bounds[:-1]
            for m in self._special_re.finditer(joined):
                k = bisect.bisect_right(cuts, m.start())
                if k < len(cuts) and cuts[k] < m.end():
                    raise ValueError("the literal %r at %d crosses a segment boundary" % (m.group(0), m.start()))
        return joined, plain

    def token_bytes(self, i: int) -> bytes:
        """The raw bytes of one token (a multi-byte character can be split across tokens)."""
        cache = self._bytes_cache
        b = cache.get(i)
        if b is None:
            if i < 0 or i >= len(self.tokens):
                raise IndexError("token id %d is outside the vocabulary (%d)" % (i, len(self.tokens)))
            raw = bytearray()
            for ch in self.tokens[i]:
                v = UNICODE_TO_BYTE.get(ch)
                if v is None:
                    raise KeyError("token %d contains a character outside the byte alphabet: %r" % (i, ch))
                raw.append(v)
            b = cache[i] = bytes(raw)
        return b

    def decode(self, ids: list[int], errors: str = "replace") -> str:
        return b"".join(self.token_bytes(i) for i in ids).decode("utf-8", errors=errors)


# ------------------------------------------------------------------ CLIP's BPE (SAM 3's words)
class ClipTokenizer:
    """CLIP's tokenizer as its Hugging Face `tokenizer.json` describes it (openai/clip-vit-large-patch14's; SAM 3's
    text tower reads the same vocabulary): the text NFC-normalized, its whitespace runs one space, lowercased; split
    by CLIP's regex (contractions, letter runs, single digits, other runs), each piece through the byte layer and a
    BPE whose words end in `</w>`, a piece the merges cannot spell the unknown token; <|startoftext|> first and
    <|endoftext|> last, the content cut so the whole fits `max_len`."""

    PATTERN = r"'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+"
    GPT2 = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"

    def __init__(self, vocab: dict[str, int], merges: list[str], bos: int, eos: int, unk: int):
        self.vocab = vocab
        self.ranks = {tuple(m.split(" ")): i for i, m in enumerate(merges) if m and not m.startswith("#version")}
        self.bos, self.eos, self.unk = bos, eos, unk
        self.byte = bytes_to_unicode()
        self.pat = regex.compile(self.PATTERN)
        self.gpt2 = regex.compile(self.GPT2)
        self.cache: dict[str, list[int]] = {}

    @classmethod
    def from_hf(cls, path) -> "ClipTokenizer":
        f = pathlib.Path(path)
        if f.is_dir():
            f = f / "tokenizer.json"
        j = json.loads(f.read_text(encoding="utf-8"))
        model = j.get("model") or {}
        if model.get("type") != "BPE" or model.get("end_of_word_suffix") != "</w>":
            raise ValueError("%s: not CLIP's BPE (end_of_word_suffix </w>)" % f)
        added = {a["content"]: int(a["id"]) for a in j.get("added_tokens") or []}
        vocab = {t: int(i) for t, i in model["vocab"].items()}
        merges = [m if isinstance(m, str) else " ".join(m) for m in model.get("merges") or []]
        unk = vocab.get(model.get("unk_token") or "<|endoftext|>", added.get("<|endoftext|>", 0))
        return cls(vocab, merges, added["<|startoftext|>"], added["<|endoftext|>"], unk)

    def _bpe(self, piece: str) -> list[int]:
        hit = self.cache.get(piece)
        if hit is not None:
            return hit
        word = list(piece[:-1]) + [piece[-1] + "</w>"]
        while len(word) > 1:
            best, at = None, -1
            for i in range(len(word) - 1):
                r = self.ranks.get((word[i], word[i + 1]))
                if r is not None and (best is None or r < best):
                    best, at = r, i
            if best is None:
                break
            a, b = word[at], word[at + 1]
            out, i = [], 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == a and word[i + 1] == b:
                    out.append(a + b)
                    i += 2
                else:
                    out.append(word[i])
                    i += 1
            word = out
        ids = [self.vocab.get(w, self.unk) for w in word]
        if len(self.cache) < 4096:
            self.cache[piece] = ids
        return ids

    def encode(self, text: str, max_len: int = 32) -> list[int]:
        import unicodedata
        t = regex.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).lower()
        ids: list[int] = []
        for piece in self.pat.findall(t):
            for sub in self.gpt2.findall(piece):
                ids.extend(self._bpe("".join(self.byte[b] for b in sub.encode("utf-8"))))
        return [self.bos] + ids[:max(0, max_len - 2)] + [self.eos]


# ------------------------------------------------------------------ incremental prompts (#567)
def common_prefix_len(a: str, b: str) -> int:
    """Length of the longest common prefix, by slices (C speed) rather than a loop over characters."""
    n = min(len(a), len(b))
    lo, step = 0, 4096
    while lo < n:                                       # whole chunks first, doubling
        hi = min(n, lo + step)
        if a[lo:hi] != b[lo:hi]:
            break
        lo, step = hi, min(step * 2, 1 << 20)
    else:
        return n
    while hi - lo > 1:                                  # the first difference is in [lo, hi): bisect it
        mid = (lo + hi) // 2
        if a[lo:mid] == b[lo:mid]:
            lo = mid
        else:
            hi = mid
    return lo


def plain_agree_until(a, b, limit: int) -> int:
    """The first position below `limit` where the `plain` spans (#537) of two texts differ - a position inside a
    span in one and not in the other - or `limit`.  Spans are (start, end), sorted and disjoint."""
    def clip(spans):
        return [(x, min(y, limit)) for x, y in spans if x < limit and y > x]
    ca, cb = clip(a), clip(b)
    for (xa, ya), (xb, yb) in zip(ca, cb):
        if (xa, ya) != (xb, yb):
            return min(xa, xb) if xa != xb else min(ya, yb)
    if len(ca) != len(cb):
        return (ca if len(ca) > len(cb) else cb)[min(len(ca), len(cb))][0]
    return limit


class PromptEncoder:
    """`tok.encode(text, parse_special=True, plain=...)` for chat prompts, reusing the ids of an earlier prompt.

    A chat client sends the whole conversation every turn, and the rendered prompt of turn n+1 starts with most of
    turn n's.  Running BPE over all of it again costs hundreds of milliseconds at 100K tokens, even when the engine
    reuses the whole prefix.  So the ids up to a SPECIAL-TOKEN BOUNDARY both prompts share are taken as they were,
    and only the rest is encoded.

    WHY THAT IS EXACT.  Encoding splits the text at special-token matches and BPE-encodes each stretch between two
    matches on its own (`_encode_matching`): nothing crosses a match.  Whether a match is taken at position q
    depends only on text[q : q + max_special_len] and on whether q lies inside a `plain` span (#537: a </think>
    quoted in a message is text).  So if the two texts agree up to L and their plain spans agree below L, every
    decision the scan makes at a position before c = the end of some match, with c + max_special_len - 1 <= L, is
    the same for both - the same matches, the same stretches, the same ids up to c - and from c the scan starts
    afresh, exactly as it does on text[c:] with the spans shifted by c.  Hence encode(new) == ids_old[:ids at c] +
    encode(new[c:]).  The margin matters only for a vocabulary where a literal overlaps another's end; it costs
    re-encoding one short stretch.

    A few recent prompts are kept (one per conversation: a prompt replaces the one it continues, that is, one whose
    text it reuses for more than half; a prompt that shares only the template's head with every entry is a new
    entry), so a second client does not evict the first.  `encode(..., store=False)` reads the kept prompts without
    writing one (a token count is not a conversation's turn).  The tokenizer needs `encode_marked` and
    `max_special_len`.
    """

    def __init__(self, tok, keep: int = 4):
        self.tok, self.keep = tok, keep
        # (text, plain spans, ids, mark ends, mark counts)
        self.entries: list[tuple[str, tuple, list[int], list[int], list[int]]] = []
        self.lock = threading.Lock()
        self.last_reused = 0                            # characters taken from an earlier prompt (for tests)

    def encode(self, text: str, plain=(), store: bool = True) -> list[int]:
        plain = tuple(sorted(plain))
        with self.lock:
            entries = self.entries                      # replaced, never changed in place
        margin = self.tok.max_special_len - 1
        src, cut_k = None, -1
        for e in entries:
            same = plain_agree_until(e[1], plain, common_prefix_len(e[0], text))
            k = bisect.bisect_right(e[3], same - margin) - 1   # the last boundary c with c <= same - margin
            if k >= 0 and (src is None or e[3][k] > src[3][cut_k]):
                src, cut_k = e, k
        if src is None:
            ids, marks = self.tok.encode_marked(text, parse_special=True, plain=plain)
            ends, counts = [m[0] for m in marks], [m[1] for m in marks]
            self.last_reused = 0
        else:
            c, n = src[3][cut_k], src[4][cut_k]
            rest = tuple((max(x - c, 0), y - c) for x, y in plain if y > c)
            tail, marks = self.tok.encode_marked(text[c:], parse_special=True, plain=rest)
            ids = src[2][:n] + tail
            ends = src[3][:cut_k + 1] + [c + m[0] for m in marks]
            counts = src[4][:cut_k + 1] + [n + m[1] for m in marks]
            self.last_reused = c
        if not store:
            return ids
        # every rendered prompt starts with the template's header, so sharing a special boundary does not make two
        # prompts one conversation: only the entry whose text is mostly reused is replaced
        old = src if src is not None and 2 * src[3][cut_k] > len(src[0]) else None
        with self.lock:
            kept = [e for e in self.entries if e is not old][:self.keep - 1]
            self.entries = [(text, plain, ids, ends, counts)] + kept
        return list(ids)

    def forget(self, ids: list[int]) -> None:
        """The prompt with these ids was refused: it is not kept."""
        with self.lock:
            self.entries = [e for e in self.entries if e[2] != ids]


# ------------------------------------------------------------------ the pack's tokenizer/ directory
def extract(gguf_path, out_dir) -> dict:
    """Write the tokenizer into `<out_dir>/tokenizer/` so the engine never opens the weight shards for it."""
    out = pathlib.Path(out_dir) / "tokenizer"
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    from gguf_reader import GGUFFile
    md = GGUFFile(pathlib.Path(gguf_path)).metadata
    if md.get("tokenizer.ggml.model") == "t5":   # SentencePiece Unigram (llm-jp-4.1)
        from strata_unigram import UnigramTokenizer
        cfg = UnigramTokenizer.from_gguf(gguf_path).write_dir(out)
        (out / "tokenizer.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
        tpl = md.get("tokenizer.chat_template")
        if tpl:
            (out / "chat_template.jinja").write_text(tpl, encoding="utf-8", newline="\n")
        return cfg
    if md.get("tokenizer.ggml.model") in ("plamo2", "plamo3"):   # PLaMo 3 Translate
        from strata_plamo import PlamoTokenizer
        cfg = PlamoTokenizer.from_gguf(gguf_path).write_dir(out)
        (out / "tokenizer.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
        tpl = md.get("tokenizer.chat_template")
        if tpl:
            (out / "chat_template.jinja").write_text(tpl, encoding="utf-8", newline="\n")
        return cfg
    return write_bpe(Tokenizer.from_gguf(gguf_path), out, md.get("tokenizer.chat_template"))


def write_bpe(tk: Tokenizer, out: pathlib.Path, tpl: str | None) -> dict:
    """A byte-level BPE tokenizer into `out` (a pack's `tokenizer/`), with the model's chat template where it has one
    (fine-tunes change it: Swift 1.5 differs from Qwen3.8-Flash-Next's)."""
    out.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model": "gpt2",
        "pre": tk.pre,
        "vocab_size": len(tk.tokens),
        "n_merges": len(tk.ranks),
        "special_ids": tk.special_ids,
        "add_bos_token": False,
        # The pattern is SHIPPED, not recomputed by the reader: it is transcribed from llama.cpp for the
        # declared `pre` type, and a C++ port that re-derived it would be free to get `\p{M}` wrong again.
        "pre_pattern": PRE_TYPES[tk.pre][0],
        "pre_pattern_source": PRE_TYPES[tk.pre][2],
        "ignore_merges": tk.ignore_merges,
    }
    (out / "vocab.json").write_text(json.dumps(tk.ids, ensure_ascii=False), encoding="utf-8")
    (out / "merges.txt").write_text("\n".join("%s %s" % k for k, _ in
                                              sorted(tk.ranks.items(), key=lambda kv: kv[1])), encoding="utf-8")
    (out / "token_type.json").write_text(json.dumps(tk.token_types), encoding="utf-8")
    (out / "tokenizer.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    if tpl:
        (out / "chat_template.jinja").write_text(tpl, encoding="utf-8", newline="\n")
    return cfg


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--gguf")
    src.add_argument("--tokenizer-json", help="Hugging Face's tokenizer.json (a model without a GGUF: Inkling-2-Mini's "
                                              ".strata), with --chat-template")
    ap.add_argument("--chat-template", help="the chat template beside --tokenizer-json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--check", action="store_true", help="round-trip a corpus and report")
    args = ap.parse_args()
    if args.tokenizer_json:
        tpl = pathlib.Path(args.chat_template).read_text(encoding="utf-8") if args.chat_template else None
        cfg = write_bpe(Tokenizer.from_hf(args.tokenizer_json), pathlib.Path(args.out) / "tokenizer", tpl)
    else:
        cfg = extract(args.gguf, args.out)
    if cfg["model"] == "t5":
        print("tokenizer/: Unigram, vocab %d, specials %s" % (cfg["vocab_size"], cfg["special_ids"]))
        if args.check:   # the round trip is byte-level BPE's property: Unigram normalizes its input
            print("--check: a Unigram tokenizer has no exact round trip (its input is normalized)")
        return 0
    if cfg["model"] in ("plamo2", "plamo3"):
        print("tokenizer/: PLaMo (%s), vocab %d, specials %s" % (cfg["model"], cfg["vocab_size"], cfg["special_ids"]))
        return 0
    print("tokenizer/: vocab %d, merges %d, pre %s, specials %s"
          % (cfg["vocab_size"], cfg["n_merges"], cfg["pre"], cfg["special_ids"]))
    if args.check:
        tk = Tokenizer.from_hf(args.tokenizer_json) if args.tokenizer_json else Tokenizer.from_gguf(args.gguf)
        corpus = ["", "Hello, world!", "  leading and trailing  ", "a\n\n\nb",
                  "def f(x):\n\treturn x  # comment\n", "\u4f60\u597d\uff0c\u4e16\u754c",
                  "\u0645\u0631\u062d\u0628\u0627",
                  "\U0001f600\U0001f680\U0001f1fa\U0001f1f8", "e\u0301\u0301 combining", "\x00\x01\x7f control",
                  "\u00a0non-breaking\u00a0space", "1234567890", "MixedCASE_and-dashes", "\r\n\r\n", "\u2028\u2029",
                  "x" * 5000]
        bad = 0
        for s in corpus:
            ids = tk.encode(s)
            back = tk.decode(ids)
            if back != s:
                print("  *** ROUND TRIP FAILED *** %r -> %d ids -> %r" % (s[:40], len(ids), back[:40]))
                bad += 1
        print("round trip: %d strings, %d failed" % (len(corpus), bad))
        return 0 if bad == 0 else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

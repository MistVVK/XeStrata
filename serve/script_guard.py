# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""serve/script_guard.py - the script guard: the characters of other languages kept out of an answer.

Asked for by a request's "script_guard" (a language below, "off", or {"lang": "ja", "allow_context": false}), by the
header X-XeStrata-Script-Guard (the same values, for clients that cannot add a field to the body), by the Chat settings
shared with other apps, or for every request by the run config's "script_guard" / XESTRATA_SCRIPT_GUARD (the
environment wins); off when none of them says so.

"ja" bans the Han characters of GB2312 (Simplified Chinese's character set) that JIS X 0213 does not have - the forms
only Simplified Chinese writes (这, 们, 说, 时), not the ones Japanese shares with it (没, 来) - every Hangul
character, and the letters only Vietnamese writes (ả, ệ, ơ, ư, đ; not the á, à and é pinyin and French share too).
The tokens that hold one get logit_bias -100 in the answer; the thinking is left as the model writes it (the answer's
pass starts with the bias where the thinking ends).  With "allow_context" (the default) a character the prompt already
holds is not banned, so a Chinese, Korean or Vietnamese text the user pasted can be quoted back.  "en" bans the same
way every Han character, Japanese's kana, Hangul, Bopomofo, the CJK punctuation, symbols and full-width forms, and the
letters only Vietnamese writes: it is for the languages that write none of them (English and the like).  "ko" bans the
kana and the Han characters KS X 1001 (Korean's character set, its Hanja) does not have.  "zh-cn" and "zh-tw" ban the
kana, Hangul and the forms only Japanese writes (in JIS X 0208 and in neither GB2312 nor Big5: 気, 駅, 込), and
"zh-cn" the traditional forms (in Big5, not in GB2312: 這, 說, 國), "zh-tw" the simplified ones (in GB2312, not in
Big5: 这, 说, 国).  Every language but "en" also bans the letters only Vietnamese writes.

A byte-level vocabulary can still spell a banned character in byte tokens, which no single token's bias stops.  An
engine that says script_table=1 stops it itself: the server writes the vocabulary's table once (Vocab.table, read by
src/core/script_guard.cpp) and names it on the GEN line in place of the bans' logit_bias, and the engine bans, after the
bytes of a character the reply has begun, the tokens that would complete a banned one.  Where that is not so (an older
engine, --pipeline-windows 2's windows) the server sees the character as it completes, before it is sent: the tokens
that spell it are dropped and the engine writes that place again with the first of them banned for one token (at most
REWIND_MAX times an answer; after that, or when part of it has gone out already, it is let through and counted).
"""
from __future__ import annotations

import gzip
import hashlib
import os
import re
import threading
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from serve import logit_bias as bias_api
from serve import envvars, option_values

LANGS = option_values.GUARD_LANGS
AUTO = option_values.GUARD_AUTO
AUTO_NON_CJK = "non-cjk"
AUTO_NON_CJK_MIN_LETTERS = 12
SOFT_LANGS = option_values.GUARD_SOFT_LANGS
JA_SOFT_MODES = option_values.GUARD_SOFT_JA_MODES
SOFT_MODES = option_values.GUARD_SOFT_MODES
STRONG_SOFT_MODES = ("strong-strict-dic", "strong-dic", "strong-strict", "strong")
STRICT_SOFT_MODES = ("strong-strict-dic", "strong-strict")
DIC_SOFT_MODES = ("strong-strict-dic", "strong-dic")
DEFAULT_SOFT = {lang: option_values.GUARD_SOFT_DEFAULTS.get(lang, option_values.GUARD_SOFT_DEFAULT)
                for lang in SOFT_LANGS}
SOFT_MILD_BOOST = 1.0
SOFT_STRONG_BOOST = 0.5
SOFT_STRONG_EN = -1.3
SOFT_STRONG_EN_BASIC = -1.3
SOFT_STRONG_EN_OTHER = -1.0
SOFT_STRONG_EN_AFTER_JA_BASIC_DELTA = -0.9
SOFT_STRONG_EN_AFTER_JA_OTHER_DELTA = -0.5
SOFT_STRONG_HAN = -1.3
SOFT_AUTO_FOREIGN = -1.3
AUTO_PROBE_MAX_IDS = 24
_EN_PROSE_RE = re.compile(
    r"""(?:[ \r\n]|\*\*|-[ ]|[“‘—–、。！？「『（【])*([A-Za-z][a-z]+(?:'[a-z]+)?)(?:[ ,.!?“”’—–]|\*\*)*"""
)
_JA_CTX_PUNCT = frozenset("、。！？…・，．")
_FENCE_RE = re.compile(r"```[\s\S]*?(?:```|$)")
_INLINE_CODE_RE = re.compile(r"`[^`\n]*(?:`|$)")
_HEADING_RE = re.compile(r"(?m)^[ \t]*#{1,6}[ \t]+[^\n]*(?:\n|$)")
_URL_RE = re.compile(r"https?://\S+")
_JA_KANJI_DIC_PATH = (Path(__file__).resolve().parents[1]
                      / "third_party" / "main" / "sudachidict" / "ja_kanji_words.txt.gz")
_EN_BASIC_DIC_PATH = (Path(__file__).resolve().parents[1]
                      / "third_party" / "main" / "scowl" / "en_basic_words.txt.gz")
REWIND_MAX = 8
BAN = -100.0
USAGE = ('script_guard: "off", "auto", "ja", "en", "ko", "zh-cn", "zh-tw", or {"lang": one of them, "allow_context": '
         'true | false, "soft_bias": "strong-strict-dic" | "strong-dic" | "strong-strict" | "strong" | "mild" | "off"}')

# Hangul: the jamo, the compatibility jamo, the jamo extensions A and B, the syllables and the halfwidth forms
HANGUL = ((0x1100, 0x11FF), (0x3130, 0x318F), (0xA960, 0xA97F), (0xAC00, 0xD7A3), (0xD7B0, 0xD7FF), (0xFFA0, 0xFFDC))
# Vietnamese: Latin Extended Additional's Vietnamese letters (ạ to ỹ) and ă, đ, ĩ, ũ, ơ, ư with their capitals, and ƣ
# (OI), which old Vietnamese fonts wrote for ư and which Qwen3.8 wrote in its place once ư was banned
VIETNAMESE = ((0x1EA0, 0x1EF9), (0x0102, 0x0103), (0x0110, 0x0111), (0x0128, 0x0129), (0x0168, 0x0169),
              (0x01A0, 0x01A3), (0x01AF, 0x01B0))
# CJK for "en": the radicals, the ideographic description characters, the CJK symbols and punctuation, the kana,
# Bopomofo, kanbun, the strokes, the enclosed and compatibility characters, the Han blocks (extension A, the unified
# ideographs, the compatibility ideographs, extensions B to H), the vertical and the full-width forms, and the kana
# supplements
CJK = ((0x2E80, 0x2FDF), (0x2FF0, 0x2FFF), (0x3000, 0x312F), (0x3190, 0x33FF), (0x3400, 0x4DBF), (0x4E00, 0x9FFF),
       (0xF900, 0xFAFF), (0xFE30, 0xFE4F), (0xFF00, 0xFFEF), (0x1B000, 0x1B16F), (0x20000, 0x2FA1F),
       (0x30000, 0x323AF))
# the kana: Hiragana, Katakana and its phonetic extensions, the half-width Katakana, the kana supplements
KANA = ((0x3040, 0x30FF), (0x31F0, 0x31FF), (0xFF66, 0xFF9F), (0x1B000, 0x1B16F))
HAN = ((0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFAFF))   # the Han blocks the national character sets draw from


def _encodes(ch: str, codec: str) -> bool:
    try:
        ch.encode(codec)
    except UnicodeEncodeError:
        return False
    return True


def _han(keep) -> set[str]:
    """The Han characters of HAN for which keep(ch) is false."""
    return {chr(c) for lo, hi in HAN for c in range(lo, hi + 1) if not keep(chr(c))}


def _banned(lang: str) -> frozenset:
    """The characters `lang` bans.  The codecs are Python's: gb2312 (GB2312), cp950 (Big5), euc_jis_2004 (JIS X 0213),
    shift_jis (JIS X 0208), euc_kr (KS X 1001)."""
    if lang == AUTO_NON_CJK:
        # Soft-only non-CJK auto mode suppresses CJK leakage without penalizing Vietnamese letters.
        return frozenset(chr(c) for lo, hi in CJK + HANGUL for c in range(lo, hi + 1))
    ranges = {"en": CJK + HANGUL, "ja": HANGUL, "ko": KANA, "zh-cn": KANA + HANGUL, "zh-tw": KANA + HANGUL}[lang]
    out = {chr(c) for lo, hi in ranges + VIETNAMESE for c in range(lo, hi + 1)}
    gb, big5 = (lambda ch: _encodes(ch, "gb2312")), (lambda ch: _encodes(ch, "cp950"))
    if lang == "ja":                                    # the forms only Simplified Chinese writes
        out |= _han(lambda ch: not gb(ch) or _encodes(ch, "euc_jis_2004"))
    elif lang == "ko":                                  # what Korean's Hanja are not
        out |= _han(lambda ch: _encodes(ch, "euc_kr"))
    elif lang in ("zh-cn", "zh-tw"):
        out |= _han(lambda ch: not _encodes(ch, "shift_jis") or gb(ch) or big5(ch))     # the forms only Japanese writes
        if lang == "zh-cn":
            out |= _han(lambda ch: not big5(ch) or gb(ch))                              # the traditional forms
        else:
            out |= _han(lambda ch: not gb(ch) or big5(ch))                              # the simplified forms
    return frozenset(out)


def begun(raw: bytes) -> bytes:
    """The bytes of the character `raw` ends in the middle of (b"": none)."""
    for back in range(1, min(4, len(raw)) + 1):
        c = raw[-back]
        if c & 0xC0 == 0x80:
            continue
        need = 4 if c >= 0xF0 else 3 if c >= 0xE0 else 2 if c >= 0xC0 else 1
        return raw[-back:] if back < need else b""
    return b""


def _is_kana(ch: str) -> bool:
    o = ord(ch)
    return (0x3041 <= o <= 0x3096) or (0x30A1 <= o <= 0x30FA) or o == 0x30FC


def _is_hiragana(ch: str) -> bool:
    o = ord(ch)
    return 0x3041 <= o <= 0x3096


def _is_ja_ctx_end(s: str) -> bool:
    return bool(s) and (_is_hiragana(s[-1]) or s[-1] in _JA_CTX_PUNCT)


def _is_hangul(ch: str) -> bool:
    o = ord(ch)
    return (0xAC00 <= o <= 0xD7A3) or (0x1100 <= o <= 0x11FF) or (0x3130 <= o <= 0x318F)


def _is_han(ch: str) -> bool:
    o = ord(ch)
    return (0x4E00 <= o <= 0x9FFF) or (0x3400 <= o <= 0x4DBF) or (0xF900 <= o <= 0xFAFF)


def _han_in_codec_range(codec: str, lo_code: int, hi_code: int) -> frozenset[str]:
    out: set[str] = set()
    for lo, hi in HAN:
        for cp in range(lo, hi + 1):
            ch = chr(cp)
            try:
                b = ch.encode(codec)
            except UnicodeEncodeError:
                continue
            if len(b) == 2 and (lo_code <= ((b[0] << 8) | b[1]) <= hi_code):
                out.add(ch)
    return frozenset(out)


_SOFT_HAN_CACHE: dict[str, frozenset[str]] = {}
_SOFT_PEN_HAN_CACHE: dict[str, frozenset[str]] = {}
_JA_KANJI_DIC_CACHE: frozenset[str] | None = None
_EN_BASIC_DIC_CACHE: frozenset[str] | None = None


def _soft_han(lang: str) -> frozenset[str]:
    """Common Han set boosted by soft_bias: JIS X 0208 L1 (ja), Big5 common (zh-tw), GB2312 L1 (zh-cn)."""
    hit = _SOFT_HAN_CACHE.get(lang)
    if hit is None:
        if lang == "ja":
            hit = _han_in_codec_range("shift_jis", 0x889F, 0x9872)
        elif lang == "zh-tw":
            hit = _han_in_codec_range("cp950", 0xA440, 0xC67E)
        elif lang == "zh-cn":
            hit = _han_in_codec_range("gb2312", 0xB0A1, 0xD7F9)
        else:
            hit = frozenset()
        _SOFT_HAN_CACHE[lang] = hit
    return hit


def _soft_pen_han(lang: str) -> frozenset[str]:
    """Han characters kept out of hard bans (they exist in rarer national-charset levels) but predominantly
    Simplified Chinese in practice; given a mild negative bias in strong modes instead of a hard ban."""
    hit = _SOFT_PEN_HAN_CACHE.get(lang)
    if hit is None:
        if lang == "ja":
            # GB2312 chars that survive _banned("ja") only via JIS X 0213 L3/L4 (not in shift_jis: 么, 你, 两,
            # 关, 养, 减, 步, 每, 黑...) or JIS X 0208 L2 outside Big5 (Simplified forms differing from both
            # Traditional and Japanese Shinjitai: 个, 从, 决, 无, 梦, 泪, 烟, 盖, 迹...).
            out: set[str] = set()
            for lo, hi in HAN:
                for cp in range(lo, hi + 1):
                    ch = chr(cp)
                    if not (_encodes(ch, "gb2312") and _encodes(ch, "euc_jis_2004")):
                        continue
                    try:
                        sj = ch.encode("shift_jis")
                    except UnicodeEncodeError:
                        out.add(ch)
                        continue
                    if len(sj) == 2 and ((sj[0] << 8) | sj[1]) > 0x9872 and not _encodes(ch, "cp950"):
                        out.add(ch)
            hit = frozenset(out)
        else:
            hit = frozenset()
        _SOFT_PEN_HAN_CACHE[lang] = hit
    return hit


def _ja_kanji_dic() -> frozenset[str]:
    """2+ character pure-Han Japanese headwords extracted from SudachiDict core (loaded once)."""
    global _JA_KANJI_DIC_CACHE
    if _JA_KANJI_DIC_CACHE is None:
        try:
            _JA_KANJI_DIC_CACHE = frozenset(
                gzip.decompress(_JA_KANJI_DIC_PATH.read_bytes()).decode("utf-8").splitlines()
            )
        except OSError:
            _JA_KANJI_DIC_CACHE = frozenset()
    return _JA_KANJI_DIC_CACHE


def _en_basic_dic() -> frozenset[str]:
    """Common lowercase English basic words/contractions extracted from SCOWL levels 10-20 (loaded once)."""
    global _EN_BASIC_DIC_CACHE
    if _EN_BASIC_DIC_CACHE is None:
        try:
            _EN_BASIC_DIC_CACHE = frozenset(
                gzip.decompress(_EN_BASIC_DIC_PATH.read_bytes()).decode("ascii").splitlines()
            )
        except OSError:
            _EN_BASIC_DIC_CACHE = frozenset()
    return _EN_BASIC_DIC_CACHE


def default_soft_bias(lang: str) -> str:
    return DEFAULT_SOFT.get(lang, "off")


def resolve_soft_bias(lang: str, requested: str | None) -> str:
    """Resolve an optional `soft_bias` preference for a concrete target language `lang`."""
    if lang == AUTO_NON_CJK:
        if requested is None or requested in STRONG_SOFT_MODES:
            return option_values.GUARD_SOFT_DEFAULT
        return "off"
    if lang not in SOFT_LANGS:
        return "off"
    if requested is None:
        return default_soft_bias(lang)
    if requested in JA_SOFT_MODES and lang != "ja":
        return option_values.GUARD_SOFT_DEFAULT
    return requested


def parse(value, where="script_guard"):
    """A request's, the header's, a shared setting's or the config's value -> "off" or
    {"lang", "allow_context", "soft_bias"}; None for no value.  For "auto", an omitted soft_bias stays None until a
    language is resolved.  ValueError for anything else."""
    if value is None or value == "":
        return None
    if isinstance(value, str):
        v = value.strip().lower()
        if v == option_values.GUARD_OFF:
            return "off"
        if v == AUTO:
            return {"lang": AUTO, "allow_context": True, "soft_bias": None}
        if v in LANGS:
            return {"lang": v, "allow_context": True, "soft_bias": default_soft_bias(v)}
    elif isinstance(value, dict) and set(value) <= {"lang", "allow_context", "soft_bias"}:
        lang = value.get("lang")
        ctx = value.get("allow_context", True)
        soft = value.get("soft_bias")
        if isinstance(ctx, bool) and isinstance(lang, str) and \
                lang.strip().lower() in (option_values.GUARD_OFF, AUTO) + LANGS:
            lang = lang.strip().lower()
            if lang == "off":
                if soft is not None and (not isinstance(soft, str) or soft.strip().lower() != "off"):
                    raise ValueError(USAGE.replace("script_guard", where, 1))
                return "off"
            if lang == AUTO:
                if soft is None:
                    return {"lang": AUTO, "allow_context": ctx, "soft_bias": None}
                if isinstance(soft, str) and soft.strip().lower() in SOFT_MODES:
                    return {"lang": AUTO, "allow_context": ctx, "soft_bias": soft.strip().lower()}
                raise ValueError(USAGE.replace("script_guard", where, 1))
            if soft is None:
                soft_val = default_soft_bias(lang)
            elif isinstance(soft, str) and soft.strip().lower() in SOFT_MODES:
                soft_val = soft.strip().lower()
            else:
                raise ValueError(USAGE.replace("script_guard", where, 1))
            if lang not in SOFT_LANGS and soft_val != "off":
                raise ValueError(f'{where}: "soft_bias" is only supported for {", ".join(SOFT_LANGS)}')
            if lang != "ja" and soft_val in JA_SOFT_MODES:
                raise ValueError(f'{where}: "soft_bias" "{soft_val}" is only supported for ja')
            return {"lang": lang, "allow_context": ctx, "soft_bias": soft_val}
    raise ValueError(USAGE.replace("script_guard", where, 1))


def setting(cfg: dict | None, env) -> dict | str | None:
    """The server's default: XESTRATA_SCRIPT_GUARD when set, else the run config's "script_guard".
    When a CJK guard has no explicit soft_bias, XESTRATA_SCRIPT_GUARD_SOFT or config "script_guard_soft" sets it."""
    v = envvars.get("SCRIPT_GUARD", env=env)
    if v is not None and str(v).strip():
        out = parse(v, "XESTRATA_SCRIPT_GUARD")
    else:
        out = parse((cfg or {}).get("script_guard"), "config \"script_guard\"")
    if isinstance(out, dict) and out["lang"] == AUTO:
        sv = envvars.get("SCRIPT_GUARD_SOFT", env=env)
        if sv is not None and str(sv).strip():
            sval = str(sv).strip().lower()
            if sval not in SOFT_MODES:
                raise ValueError(f'XESTRATA_SCRIPT_GUARD_SOFT: expected one of {", ".join(SOFT_MODES)}')
            return {**out, "soft_bias": sval}
        if out.get("soft_bias") is not None:
            return out
        sv = (cfg or {}).get("script_guard_soft")
        if sv is not None and str(sv).strip():
            sval = str(sv).strip().lower()
            if sval not in SOFT_MODES:
                raise ValueError(f'config "script_guard_soft": expected one of {", ".join(SOFT_MODES)}')
            return {**out, "soft_bias": sval}
        return out
    if isinstance(out, dict) and out["lang"] in SOFT_LANGS:
        sv = envvars.get("SCRIPT_GUARD_SOFT", env=env)
        where = "XESTRATA_SCRIPT_GUARD_SOFT"
        from_env = bool(sv is not None and str(sv).strip())
        if not from_env:
            sv = (cfg or {}).get("script_guard_soft")
            where = "config \"script_guard_soft\""
        if sv is not None and str(sv).strip():
            sval = str(sv).strip().lower()
            if sval not in SOFT_MODES:
                raise ValueError(f'{where}: expected one of {", ".join(SOFT_MODES)}')
            if sval in JA_SOFT_MODES and out["lang"] != "ja":
                if from_env:
                    raise ValueError(f'{where}: "{sval}" is only supported for ja')
                sval = default_soft_bias(out["lang"])
            out = {**out, "soft_bias": sval}
    return out


class Vocab:
    """One tokenizer's banned tokens (and optional soft biases) for one language.
    When `soft_only=True` (used by `auto`), no hard bans are produced: `chars` and `token_chars` stay empty and
    foreign-script tokens receive a finite negative soft bias in `strong*` modes instead."""

    def __init__(self, tok, lang: str, soft_bias: str | None = None, soft_only: bool = False):
        self.lang = lang
        self.soft_bias = default_soft_bias(lang) if soft_bias is None else soft_bias
        self.soft_only = bool(soft_only)
        self.n_vocab = len(getattr(tok, "tokens", ()))
        foreign = _banned(lang)
        self.chars: frozenset = frozenset() if self.soft_only else foreign
        self.token_chars: dict[int, frozenset] = {}
        self.partial: dict[int, bytes] = {}             # the tokens that split a character: their bytes
        self.soft: dict[int, float] = {}                # soft biases outside fenced code blocks (CJK)
        self.soft_alt: dict[int, float] = {}            # v3 extra soft deltas after ctx_tokens (ja strong*)
        self.ctx_tokens: set[int] = set()               # v3 context-trigger tokens (hiragana / full-width punct)
        self.ticks: dict[int, bytes] = {}               # tokens containing '`' (for ``` fence tracking)
        want_soft = ((lang in SOFT_LANGS or (self.soft_only and lang == AUTO_NON_CJK))
                     and self.soft_bias != "off" and self.soft_bias in SOFT_MODES)
        is_strong = self.soft_bias in STRONG_SOFT_MODES
        is_strict = lang == "ja" and self.soft_bias in STRICT_SOFT_MODES
        use_dic = lang == "ja" and self.soft_bias in DIC_SOFT_MODES
        han_set = _soft_han(lang) if want_soft else frozenset()
        pen_han = _soft_pen_han(lang) if (want_soft and is_strong) else frozenset()
        ja_dic = _ja_kanji_dic() if (want_soft and use_dic) else frozenset()
        en_dic = _en_basic_dic() if (want_soft and is_strong and lang == "ja") else frozenset()
        boost_val = SOFT_MILD_BOOST if self.soft_bias == "mild" else SOFT_STRONG_BOOST
        token_bytes = getattr(tok, "token_bytes", None)
        if token_bytes is not None:
            for i in range(self.n_vocab):
                try:
                    raw = token_bytes(i)
                except (KeyError, IndexError):          # a token outside the byte alphabet: never one to ban
                    continue
                # a token's whole characters: the bytes of one split across tokens are not one of them
                hit = frozenset(c for c in raw.decode("utf-8", "ignore") if c in foreign)
                if not self.soft_only:
                    if hit:
                        self.token_chars[i] = hit
                    if raw and (raw[0] & 0xC0 == 0x80 or begun(raw)):
                        self.partial[i] = raw
                if want_soft and raw:
                    if b"`" in raw:
                        self.ticks[i] = raw
                    if hit:
                        if self.soft_only and is_strong:
                            self.soft[i] = SOFT_AUTO_FOREIGN
                    elif lang != AUTO_NON_CJK:
                        try:
                            s = raw.decode("utf-8")
                        except UnicodeDecodeError:
                            s = ""
                        if s:
                            if lang == "ja" and is_strong and _is_ja_ctx_end(s):
                                self.ctx_tokens.add(i)
                            if pen_han and any(c in pen_han for c in s):
                                self.soft[i] = SOFT_STRONG_HAN
                            elif lang == "ja" and len(s) >= 2 and all(_is_han(c) for c in s):
                                if use_dic and ja_dic:
                                    if s not in ja_dic:
                                        self.soft[i] = SOFT_STRONG_HAN
                                    elif not is_strict:
                                        self.soft[i] = boost_val
                                elif not is_strict and all(c in han_set for c in s):
                                    self.soft[i] = boost_val
                            else:
                                boosted = False
                                if lang == "ja":
                                    boosted = any(_is_kana(c) for c in s) or (len(s) == 1 and s in han_set)
                                elif lang == "ko":
                                    boosted = any(_is_hangul(c) for c in s)
                                elif lang in ("zh-tw", "zh-cn"):
                                    boosted = all(c in han_set for c in s)
                                if boosted:
                                    self.soft[i] = boost_val
                                elif is_strong:
                                    m = _EN_PROSE_RE.fullmatch(s)
                                    if m:
                                        if lang == "ja":
                                            if en_dic and m.group(1).lower() in en_dic:
                                                self.soft[i] = SOFT_STRONG_EN_BASIC
                                                self.soft_alt[i] = SOFT_STRONG_EN_AFTER_JA_BASIC_DELTA
                                            else:
                                                self.soft[i] = SOFT_STRONG_EN_OTHER
                                                self.soft_alt[i] = SOFT_STRONG_EN_AFTER_JA_OTHER_DELTA
                                        else:
                                            self.soft[i] = SOFT_STRONG_EN
        self.bias = dict(self.soft) if self.soft_only else {**self.soft, **{i: BAN for i in self.token_chars}}
        self._tables: dict[int, str] = {}
        self._table_lock = threading.Lock()

    def table(self, folder: Path, version: int = 2) -> str:
        """The engine's table (include/strata/core/script_guard.hpp has the format) in `folder`, written once: path."""
        if self.soft_only and (version < 2 or not self.soft):
            return ""
        has_v3 = bool(self.soft_alt and self.ctx_tokens)
        ver = 3 if (version >= 3 and has_v3) else (2 if (version >= 2 and self.soft) else 1)
        with self._table_lock:
            cached = self._tables.get(ver)
            if cached is not None:
                return cached
            lines = [f"xestrata-script-table {ver} {self.n_vocab}"]
            if not self.soft_only:
                lines += [f"k {i} " + ",".join(f"{ord(c):x}" for c in sorted(cs))
                          for i, cs in sorted(self.token_chars.items())]
                lines += [f"t {i} {raw.hex()}" for i, raw in sorted(self.partial.items())]
                starts = defaultdict(list)                  # a token's first continuation bytes -> the tokens
                for i, raw in sorted(self.partial.items()):
                    run = 0
                    while run < min(3, len(raw)) and raw[run] & 0xC0 == 0x80:
                        run += 1
                    for k in range(1, run + 1):
                        starts[raw[:k]].append(i)
                for ch in sorted(self.chars):
                    code = ch.encode()
                    for split in range(1, len(code)):       # the begun bytes, and the tokens that complete them as `ch`
                        ids = starts.get(code[split:])
                        if ids:
                            lines.append(f"b {code[:split].hex()} {ord(ch):x} " + ",".join(map(str, ids)))
            if ver >= 2:
                by_val: dict[float, list[int]] = defaultdict(list)
                for i, val in sorted(self.soft.items()):
                    by_val[val].append(i)
                for val, ids in sorted(by_val.items()):
                    lines.append(f"s {val:g} " + ",".join(map(str, ids)))
                lines += [f"q {i} {raw.hex()}" for i, raw in sorted(self.ticks.items())]
            if ver >= 3:
                alt_by_val: dict[float, list[int]] = defaultdict(list)
                for i, val in sorted(self.soft_alt.items()):
                    alt_by_val[val].append(i)
                for val, ids in sorted(alt_by_val.items()):
                    lines.append(f"a {val:g} " + ",".join(map(str, ids)))
                lines.append("c " + ",".join(map(str, sorted(self.ctx_tokens))))
            text = "\n".join(lines) + "\n"
            tag = self.lang if ver == 1 else (
                f"{self.lang}-{self.soft_bias}-soft" if self.soft_only else f"{self.lang}-{self.soft_bias}"
            )
            name = f"{tag}-{hashlib.sha256(text.encode()).hexdigest()[:16]}.txt"
            path = folder / name
            if not path.exists():                       # written whole under another name, then moved in place
                folder.mkdir(parents=True, exist_ok=True)
                tmp = folder / f".{name}.{os.getpid()}.tmp"
                tmp.write_text(text, encoding="ascii")
                os.replace(tmp, path)
            self._tables[ver] = str(path)
            return self._tables[ver]


_vocabs: dict = {}                                       # (id(tok), lang, soft_bias, soft_only) -> (tok, Vocab)
_lock = threading.Lock()


def vocab(tok, lang: str, soft_bias: str | None = None, soft_only: bool = False) -> Vocab:
    sb = default_soft_bias(lang) if soft_bias is None else soft_bias
    key = (id(tok), lang, sb, bool(soft_only))
    with _lock:
        hit = _vocabs.get(key)
        if hit is None or hit[0] is not tok:
            hit = _vocabs[key] = (tok, Vocab(tok, lang, sb, soft_only=soft_only))
        return hit[1]


def in_code_state(tok, reply_ids) -> tuple[bool, int]:
    """Track fenced code block state and trailing backtick run from generated token ids (matches C++ ScriptGuard)."""
    token_bytes = getattr(tok, "token_bytes", None)
    if token_bytes is None:
        return False, 0
    in_code = False
    run = 0
    for t in reply_ids:
        try:
            raw = token_bytes(t)
        except (KeyError, IndexError):
            run = 0
            continue
        if not raw or b"`" not in raw:
            run = 0
            continue
        for b in raw:
            if b == 0x60:                               # '`'
                run += 1
                if run == 3:
                    in_code = not in_code
            else:
                run = 0
    return in_code, run


class Guard:
    """One request's guard.  `active`: the answer is being written (the bias applies); the server sets it."""

    def __init__(self, voc: Vocab, prompt_ids, allow_context: bool, table: str | None = None,
                 table_version: int = 0):
        self.voc = voc
        self.table = table                              # the engine's table (it bans and masks itself), or None
        self.table_version = table_version
        self.seen: frozenset = frozenset()
        if allow_context:
            seen: set[str] = set()
            for i in voc.token_chars.keys() & set(prompt_ids):
                seen.update(voc.token_chars[i])
            self.seen = frozenset(seen)
        self.bias: dict[int, float] = {}
        if table is None:
            if not self.seen:
                self.bias = voc.bias
            else:
                hard = {i: BAN for i in voc.token_chars if not voc.token_chars[i] <= self.seen}
                self.bias = {**voc.soft, **hard} if voc.soft else hard
        elif table_version < 2 and voc.soft:            # older v1 engine: apply soft biases via logit_bias
            self.bias = dict(voc.soft)
        self.active = False
        self.restart = False                            # the pass ended to go on with the bias, or after a rewind
        self.ban_next: int | None = None                # the token the next pass, of one token, must not write
        self.one_token = False                          # this pass is that one-token pass
        self.pend_from, self.pend_clean = 0, True       # where the bytes the detokenizer holds began
        self.rewinds = self.passed = 0

    def banned(self, text: str) -> bool:
        if not self.voc.chars:
            return False
        return any(c in self.voc.chars and c not in self.seen for c in text)

    def _in_code(self, reply_ids) -> bool:
        if not self.voc.ticks:
            return False
        in_code = False
        run = 0
        for t in reply_ids:
            raw = self.voc.ticks.get(t)
            if raw is None:
                run = 0
                continue
            for b in raw:
                if b == 0x60:                           # '`'
                    run += 1
                    if run == 3:
                        in_code = not in_code
                else:
                    run = 0
        return in_code

    def sampling(self, smp: dict | None, n_call: int, reply_ids=()):
        """The pass's sampling and token count in the answer: the engine's table and what it needs (the code points the
        conversation holds, the bytes of a character `reply_ids` end in the middle of), or the request's logit_bias
        with the bans over it."""
        self.one_token = False
        if not self.active:
            return smp, n_call
        own = (smp or {}).get("logit_bias")
        out = {**(smp or {})}
        if self.table is not None:
            state = b""
            for t in list(reply_ids)[-8:]:              # (a character is 4 bytes at most)
                raw = self.voc.partial.get(t)
                state = begun(state + raw) if raw is not None else b""
            sgt: dict = {"table": self.table, "pending": state.hex(),
                         "allow": ",".join(f"{ord(c):x}" for c in sorted(self.seen))}
            if self.table_version >= 2 and self.voc.soft and self._in_code(reply_ids):
                sgt["code"] = True
            if self.table_version >= 3 and self.voc.soft_alt and reply_ids and reply_ids[-1] in self.voc.ctx_tokens:
                sgt["alt"] = True
            out["strata_script"] = sgt
        bans = self.bias
        if self.ban_next is not None:
            bias = {**bias_api.normalize(own), **bans, self.ban_next: BAN}
            self.ban_next, self.one_token, n_call = None, True, min(n_call, 1)
        else:
            bias = {**bias_api.normalize(own), **bans} if own else bans   # (the same object: its engine key is kept)
        if bias:
            out["logit_bias"] = bias
        return out, n_call

    def follow(self, was_pending: bool, piece: str, still_pending: bool, index: int) -> None:
        """After a token that was let through: where the bytes the detokenizer now holds began, and whether that
        token sent text before them (then a character they complete cannot be taken back)."""
        if still_pending and (not was_pending or piece):
            self.pend_from, self.pend_clean = index, not piece

    def leak(self, was_pending: bool, index: int, pass_len: int) -> int | None:
        """A banned character completed at token `index`: the first token to drop, or None to let it through."""
        start, clean = (self.pend_from, self.pend_clean) if was_pending else (index, True)
        if clean and self.rewinds < REWIND_MAX and index + 1 - start <= pass_len:
            self.rewinds += 1
            return start
        self.passed += 1
        return None


_AUTO_SC_STRICT_CACHE: frozenset[str] | None = None
_AUTO_SC_CACHE: frozenset[str] | None = None
_AUTO_TC_CACHE: frozenset[str] | None = None
_VI_CHARS: frozenset[str] = frozenset(chr(c) for lo, hi in VIETNAMESE for c in range(lo, hi + 1))


def _auto_sc_tc() -> tuple[frozenset[str], frozenset[str], frozenset[str]]:
    """Simplified-only (strict = outside shift_jis, general = gb2312\\cp950) and Traditional-only (cp950\\gb2312)."""
    global _AUTO_SC_STRICT_CACHE, _AUTO_SC_CACHE, _AUTO_TC_CACHE
    if _AUTO_SC_STRICT_CACHE is None or _AUTO_SC_CACHE is None or _AUTO_TC_CACHE is None:
        sc_strict: set[str] = set()
        sc: set[str] = set()
        tc: set[str] = set()
        for lo, hi in HAN:
            for cp in range(lo, hi + 1):
                ch = chr(cp)
                in_gb = _encodes(ch, "gb2312")
                in_b5 = _encodes(ch, "cp950")
                if in_gb and not in_b5:
                    sc.add(ch)
                    if not _encodes(ch, "shift_jis"):
                        sc_strict.add(ch)
                elif in_b5 and not in_gb:
                    tc.add(ch)
        _AUTO_SC_STRICT_CACHE = frozenset(sc_strict)
        _AUTO_SC_CACHE = frozenset(sc)
        _AUTO_TC_CACHE = frozenset(tc)
    return _AUTO_SC_STRICT_CACHE, _AUTO_SC_CACHE, _AUTO_TC_CACHE


def _strip_auto_noise(text: str, *, keep_headings: bool = False) -> str:
    s = unicodedata.normalize("NFC", text)
    s = _FENCE_RE.sub(" ", s)
    s = _INLINE_CODE_RE.sub(" ", s)
    if not keep_headings:
        s = _HEADING_RE.sub(" ", s)
    s = _URL_RE.sub(" ", s)
    return s


def _count_scripts(prose: str) -> tuple[int, int, int, int, int, int, int]:
    sc_strict_set, sc_set, tc_set = _auto_sc_tc()
    kana = hangul = han = han_sc_strict = han_sc = han_tc = vi = 0
    for ch in prose:
        if _is_kana(ch):
            kana += 1
        elif _is_hangul(ch):
            hangul += 1
        elif _is_han(ch):
            han += 1
            if ch in sc_strict_set:
                han_sc_strict += 1
                han_sc += 1
            elif ch in sc_set:
                han_sc += 1
            elif ch in tc_set:
                han_tc += 1
        elif ch in _VI_CHARS:
            vi += 1
    return kana, hangul, han, han_sc_strict, han_sc, han_tc, vi


def _count_non_cjk_letters(prose: str) -> int:
    return sum(1 for ch in prose if ch.isalpha() and not (_is_kana(ch) or _is_hangul(ch) or _is_han(ch)))


def _user_has_cjk(user_text: str) -> bool:
    if not user_text:
        return False
    prose = _strip_auto_noise(user_text)
    return any(_is_kana(ch) or _is_hangul(ch) or _is_han(ch) for ch in prose)


def _prompt_tiebreak(user_text: str) -> str | None:
    """Unambiguous CJK tie-breaker from the latest user prose (only used when answer window has shared Han only)."""
    if not user_text:
        return None
    kana, hangul, _, han_sc_strict, han_sc, han_tc, vi = _count_scripts(_strip_auto_noise(user_text))
    if vi > 0 or hangul > 0:
        return None
    if kana >= 2:
        return None if han_sc_strict > 0 else "ja"
    if kana == 0:
        if han_sc > 0 and han_tc == 0:
            return "zh-cn"
        if han_tc > 0 and han_sc == 0:
            return "zh-tw"
    return None


@dataclass(frozen=True)
class AutoContext:
    """Request-level immutable eligibility and latest-user prose hint for script_guard="auto"."""
    eligible: bool = True
    user_text: str = ""


class AutoState:
    """Monotonic per-generation state machine for script_guard="auto": pending -> armed(lang) -> active | off."""

    def __init__(self, want: dict, user_text: str = "", max_ids: int = AUTO_PROBE_MAX_IDS):
        self.want = want
        self.user_text = user_text
        self.max_ids = max_ids
        self.state = "pending"
        self.lang: str | None = None
        self.seen_ids = 0
        self.prose_ids = 0
        self.started = False
        self._window: list[str] = []

    def observe(self, in_content: bool, content_chunks: list[str]) -> None:
        if self.state != "pending":
            return
        if in_content or content_chunks:
            self.started = True
        if not self.started:
            return
        self.seen_ids += 1
        if content_chunks:
            self._window.extend(content_chunks)
        raw = "".join(self._window)
        prose = _strip_auto_noise(raw)
        # Do not burn the prose probe budget on a leading Markdown heading before body text starts.
        in_leading_heading = not prose.strip() and bool(_HEADING_RE.search(raw)) and not _FENCE_RE.search(raw)
        if not in_leading_heading:
            self.prose_ids += 1
        kana, hangul, han, han_sc_strict, han_sc, han_tc, vi = _count_scripts(prose)
        if (kana > 0 and hangul > 0) or (vi >= 1 and (kana > 0 or hangul > 0 or han > 0)):
            self.state = "off"
            return
        if vi == 0:
            if kana >= 2:
                self.lang, self.state = "ja", "armed"
                return
            if hangul >= 2:
                self.lang, self.state = "ko", "armed"
                return
            if han >= 4 and kana == 0 and hangul == 0 and han_sc_strict >= 1 and han_tc == 0:
                self.lang, self.state = "zh-cn", "armed"
                return
        if self.prose_ids >= self.max_ids or self.seen_ids >= self.max_ids * 3:
            if in_leading_heading:
                prose = _strip_auto_noise(raw, keep_headings=True)
                kana, hangul, han, han_sc_strict, han_sc, han_tc, vi = _count_scripts(prose)
                if (kana > 0 and hangul > 0) or (vi >= 1 and (kana > 0 or hangul > 0 or han > 0)):
                    self.state = "off"
                    return
            if vi == 0 and kana >= 1:
                self.lang, self.state = "ja", "armed"
            elif vi == 0 and hangul >= 1:
                self.lang, self.state = "ko", "armed"
            elif vi == 0 and han >= 4:
                if han_sc > 0 and han_tc > 0:
                    self.state = "off"
                elif han_sc > 0:
                    self.lang, self.state = "zh-cn", "armed"
                elif han_tc > 0:
                    self.lang, self.state = "zh-tw", "armed"
                else:
                    tb = _prompt_tiebreak(self.user_text)
                    if tb is not None:
                        self.lang, self.state = tb, "armed"
                    else:
                        self.state = "off"
            elif kana == 0 and hangul == 0 and han == 0:
                if not _user_has_cjk(self.user_text) and _count_non_cjk_letters(prose) >= AUTO_NON_CJK_MIN_LETTERS:
                    self.lang, self.state = AUTO_NON_CJK, "armed"
                else:
                    self.state = "off"
            else:
                self.state = "off"

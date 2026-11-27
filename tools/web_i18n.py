# SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
"""The web page's translations: read the source text out of serve/web, write the catalogs, check them.

    python tools/web_i18n.py            # check every catalog against the text in the code (exit 1 on a problem)
    python tools/web_i18n.py --write    # also rewrite the catalogs from the code (see below)

The source text lives in the code (see serve/web/i18n.js):
    tr("key", "English text", vars)                          in serve/web/*.js
    tr("key", {one: "{n} chat", other: "{n} chats"}, vars)   a plural
    <span data-i18n="key">English text</span>                in serve/web/*.html
                                                             (also data-i18n-title, -label, -placeholder)
Both must be plain string literals (no template strings, no joined strings), so that this reader and a translator see
the same text.

A page's source language is English unless it marks another: a JS file with a "// i18n-source: ja" line, an HTML page
with data-i18n-source="ja" on its html tag (the API monitor, whose source is Japanese).  The source language's catalog
carries the code's text for those keys; en.json carries it for the English-source keys.

A key awaiting translation is {"pending": "<the ja text>"} in any catalog but ja's (the source is complete).  --write
places these for the keys a catalog lacks, pairs them with the ja catalog's text, and keeps the translations already
there; a translator replaces them with the translation.  The page shows the ja text with a "[pending]" mark.
"""
from __future__ import annotations

import html.parser
import json
import re
import sys
from pathlib import Path

WEB = Path(__file__).resolve().parents[1] / "serve" / "web"
LOCALES = WEB / "locales"
PLACEHOLDER = re.compile(r"\{(\w+)\}")
CALL = re.compile(r"(?<![\w.$])tr\(\s*\"([\w.\-]+)\"\s*,\s*")
JS_SOURCE = re.compile(r"^//\s*i18n-source:\s*([a-z]{2})\s*$", re.M)
PLURAL_CATEGORIES = ("zero", "one", "two", "few", "many", "other")


class Problem(Exception):
    pass


def _string(src: str, i: int):
    """A double-quoted JS string literal at src[i]: (the text, the index after it)."""
    if src[i] != '"':
        raise Problem(f"expected a string literal at: {src[i:i + 40]!r}")
    j = i + 1
    while j < len(src):
        if src[j] == "\\":
            j += 2
            continue
        if src[j] == '"':
            try:
                return json.loads(src[i:j + 1]), j + 1
            except ValueError as e:
                raise Problem(f"not a plain string literal ({e}): {src[i:j + 1]!r}")
        j += 1
    raise Problem("unterminated string literal")


def _plural(src: str, i: int):
    """{one: "...", other: "..."} at src[i]."""
    j = i + 1
    out = {}
    while True:
        m = re.compile(r"\s*(\w+)\s*:\s*").match(src, j)
        if not m:
            raise Problem(f"expected a plural form at: {src[j:j + 40]!r}")
        text, j = _string(src, m.end())
        out[m.group(1)] = text
        m = re.compile(r"\s*([,}])").match(src, j)
        if not m:
            raise Problem(f"expected , or }} after a plural form at: {src[j:j + 40]!r}")
        j = m.end()
        if m.group(1) == "}":
            break
    if "other" not in out:
        raise Problem(f"a plural needs an 'other' form: {out}")
    return out, j


def js_strings(src: str, name: str = "?") -> dict:
    found = {}
    for m in CALL.finditer(src):
        key = m.group(1)
        i = m.end()
        try:
            value, _ = _plural(src, i) if src[i] == "{" else _string(src, i)
        except Problem as e:
            line = src.count("\n", 0, m.start()) + 1
            raise Problem(f"{name}:{line}: tr({key!r}): {e}")
        found[key] = value
    return found


class _Html(html.parser.HTMLParser):
    ATTRS = {"data-i18n-title": "title", "data-i18n-label": "aria-label", "data-i18n-placeholder": "placeholder"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.found: dict = {}
        self.source = None      # data-i18n-source on the html tag: the page's source language
        self.open = []          # [(tag, key, [text])]

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if "data-i18n-source" in a:
            self.source = a["data-i18n-source"]
        for mark, attr in self.ATTRS.items():
            if mark in a:
                self.found[a[mark]] = a.get(attr) or ""
        if "data-i18n" in a:
            self.open.append((tag, a["data-i18n"], []))
        elif self.open:
            self.open.append((tag, None, self.open[-1][2]))

    def handle_data(self, data):
        if self.open:
            self.open[-1][2].append(data)

    def handle_endtag(self, tag):
        if self.open and self.open[-1][0] == tag:
            _, key, text = self.open.pop()
            if key:
                self.found[key] = " ".join("".join(text).split())


def html_strings(src: str):
    p = _Html()
    p.feed(src)
    return p.found, p.source


def code_strings():
    """Every key in serve/web with its source text: (the English-source keys, the Japanese-source keys).  The same
    key twice must have the same text."""
    en: dict = {}
    ja: dict = {}

    def add(found, source, name):
        out = ja if source == "ja" else en
        for key, value in found.items():
            if (key in en and en[key] != value) or (key in ja and ja[key] != value):
                raise Problem(f"{key!r} has two different source texts (one is in {name})")
            out[key] = value

    for p in sorted(WEB.glob("*.js")):
        if p.name == "i18n.js":
            continue
        src = p.read_text(encoding="utf-8")
        m = JS_SOURCE.search(src)
        add(js_strings(src, p.name), m.group(1) if m else "en", p.name)
    for p in sorted(WEB.glob("*.html")):
        found, source = html_strings(p.read_text(encoding="utf-8"))
        add(found, source or "en", p.name)
    return dict(sorted(en.items())), dict(sorted(ja.items()))


def languages() -> list:
    src = (WEB / "i18n.js").read_text(encoding="utf-8")
    found = re.search(r"const LANGUAGES = (\[.*?\]);", src, re.S)
    if not found:
        raise Problem("serve/web/i18n.js has no LANGUAGES")
    return [m for m in re.findall(r'\["([\w-]+)",', found.group(1))]


def placeholders(value) -> set:
    forms = value.values() if isinstance(value, dict) else [value]
    return {name for form in forms for name in PLACEHOLDER.findall(form)}


def check_catalog(code: str, catalog: dict, texts: dict, ja: dict, ja_source: dict) -> list:
    """One catalog against the code's text (texts: every key, both source languages), the ja catalog (the pending
    entries pair with it) and the Japanese-source keys (whose text the ja catalog carries, as en.json the English)."""
    problems = []
    for key in sorted(set(texts) - set(catalog)):
        problems.append(f"{code}: missing {key!r}")
    for key in sorted(set(catalog) - set(texts)):
        problems.append(f"{code}: {key!r} is not in the page (renamed or removed?)")
    for key, value in catalog.items():
        if key not in texts:
            continue
        if isinstance(value, dict) and set(value) == {"pending"}:
            text = value["pending"]
            if code == "ja":
                problems.append(f"ja: {key!r}: the source catalog is complete, not pending")
            elif not isinstance(text, str) or not text.strip():
                problems.append(f"{code}: {key!r}: the pending text is empty or not a string")
            elif ja.get(key) != text:
                problems.append(f"{code}: {key!r}: the pending text is not the ja catalog's")
            elif placeholders(text) != placeholders(texts[key]):
                problems.append(f"{code}: {key!r} uses {sorted(placeholders(text))}, "
                                f"the code uses {sorted(placeholders(texts[key]))}")
            continue
        forms = value if isinstance(value, dict) else {"": value}
        if isinstance(value, dict):
            bad = [c for c in value if c not in PLURAL_CATEGORIES]
            if bad or "other" not in value:
                problems.append(f"{code}: {key!r}: plural forms must be CLDR names with an 'other' form, "
                                f"got {sorted(value)}")
            if not isinstance(texts[key], dict):
                problems.append(f"{code}: {key!r} is a plural here but not in the code")
        elif isinstance(texts[key], dict):
            problems.append(f"{code}: {key!r} is a plain text here but a plural in the code")
        for form, text in forms.items():
            if not isinstance(text, str) or not text.strip():
                problems.append(f"{code}: {key!r} {form} is empty or not a string")
        if placeholders(value) != placeholders(texts[key]) and not (
                isinstance(value, dict) and isinstance(texts[key], dict)
                and all(placeholders(f) <= placeholders(texts[key]) for f in value.values())):
            problems.append(f"{code}: {key!r} uses {sorted(placeholders(value))}, "
                            f"the code uses {sorted(placeholders(texts[key]))}")
        if code == "en" and key not in ja_source and value != texts[key]:
            problems.append(f"en: {key!r} is not the text in the code (python tools/web_i18n.py --write)")
        if code == "ja" and key in ja_source and value != texts[key]:
            problems.append(f"ja: {key!r} is not the text in the code (python tools/web_i18n.py --write)")
    return problems


def _write(path: Path, catalog: dict):
    # the keys keep their order (the catalogs are kept in insertion order); new keys come at the end.  en.json is
    # machine-written (json.dumps); the translated catalogs keep their plural forms on one line, as they are kept.
    if path.stem == "en":
        text = json.dumps(catalog, ensure_ascii=False, indent=2)
    else:
        lines = ["{"]
        items = list(catalog.items())
        for i, (k, v) in enumerate(items):
            comma = "," if i < len(items) - 1 else ""
            if isinstance(v, dict):
                inner = ", ".join(f"{json.dumps(ik)}: {json.dumps(iv, ensure_ascii=False)}" for ik, iv in v.items())
                lines.append(f"  {json.dumps(k)}: {{{inner}}}{comma}")
            else:
                lines.append(f"  {json.dumps(k)}: {json.dumps(v, ensure_ascii=False)}{comma}")
        lines.append("}")
        text = "\n".join(lines)
    path.write_text(text + "\n", encoding="utf-8")


def _read(code: str) -> dict:
    f = LOCALES / f"{code}.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.is_file() else {}


def check(write: bool = False) -> list:
    en_src, ja_src = code_strings()
    texts = {**en_src, **ja_src}
    ja = _read("ja")
    if write:
        LOCALES.mkdir(exist_ok=True)
        # ja: the code's text for the Japanese-source keys, the translations already there for the rest
        ja = {**{k: v for k, v in ja.items() if k not in ja_src}, **ja_src}
        _write(LOCALES / "ja.json", ja)
        # en: the code's English text; the Japanese-source keys keep their translation, or wait as pending
        en_old = _read("en")
        en = dict(en_src)
        for k in ja_src:
            en[k] = en_old.get(k, {"pending": ja[k]})
        _write(LOCALES / "en.json", en)
        # the other catalogs: the keys they lack wait as pending, paired with the ja text
        for code in languages():
            if code in ("en", "ja"):
                continue
            cat = _read(code)
            for k in texts:
                if k not in cat:
                    if k not in ja:
                        raise Problem(f"{code}: {k!r} has no ja text to wait for")
                    cat[k] = {"pending": ja[k]}
            _write(LOCALES / f"{code}.json", cat)
    problems = []
    if not (LOCALES / "en.json").is_file():
        problems.append("en.json is missing (python tools/web_i18n.py --write)")
    else:
        problems += check_catalog("en", _read("en"), texts, ja, ja_src)
    for code in languages():
        if code == "en":
            continue
        f = LOCALES / f"{code}.json"
        if not f.is_file():
            problems.append(f"{code}: serve/web/locales/{code}.json is missing")
            continue
        problems += check_catalog(code, _read(code), texts, ja, ja_src)
    for f in sorted(LOCALES.glob("*.json")):
        if f.stem not in languages():
            problems.append(f"{f.name}: not in LANGUAGES of serve/web/i18n.js")
    return problems


if __name__ == "__main__":
    try:
        problems = check(write="--write" in sys.argv)
    except Problem as e:
        print(f"web_i18n: {e}")
        sys.exit(1)
    for p in problems:
        print("web_i18n:", p)
    sys.exit(1 if problems else 0)

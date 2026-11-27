// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// serve/web/i18n.js - the web page's translations.
//
// The English text sits in the code, next to the key:  tr("chat.rewind", "Rewind to here")  and
// tr("chat.hidden", {one: "{n} message hidden", other: "{n} messages hidden"}, {n: 3}).  Static page text is marked
// data-i18n="key" (also data-i18n-title, data-i18n-label, data-i18n-placeholder) and holds its English text in the HTML.
// So the page reads fine with no catalog at all.  Every other language is a catalog, serve/web/locales/<lang>.json
// (a flat {"key": "text"} object; a plural is {"one": "...", "other": "..."}, the CLDR names of the language).
// tools/web_i18n.py checks that the catalogs are complete: same keys as the English text in the code, same {placeholders}.
//
// A page whose source language is not English marks <html data-i18n-source="ja"> (the API monitor, whose source is
// Japanese); its in-code text is that language's, and its own language needs no catalog.  A catalog entry may be
// {"pending": "<the ja text>"}: a key awaiting translation (tools/web_i18n.py --write places these).  The page shows
// the ja text with a "[pending]" mark, so an untranslated key is visible, not silently another language's.
//
// The language is the user's choice (About > Settings), kept in this browser.  Until they choose one, or after they
// choose "Automatic", it is the first of the browser's languages (navigator.languages) the page has, else English.
/* global module, globalThis */   // module: Node, when a script loads this file
"use strict";
(function (root) {
  // [code, the language's own name].  A new language is a locales/<code>.json file plus one line here.
  const LANGUAGES = [["en", "English"], ["de", "Deutsch"], ["fr", "Français"], ["es", "Español"], ["ja", "日本語"], ["ko", "한국어"],
                     ["pt", "Português"], ["ru", "Русский"], ["zh", "中文"]];
  let lang = "en", catalog = null, rules = null;
  // the page's source language: the text in its code and HTML (English, unless the page marks another)
  const SOURCE = (root.document && root.document.documentElement &&
                  root.document.documentElement.dataset.i18nSource) || "en";

  const fill = (s, vars) => String(s).replace(/\{(\w+)\}/g, (m, k) => (vars && k in vars ? String(vars[k]) : m));
  function pick(entry, vars) {
    if (entry && typeof entry === "object") {
      if (typeof entry.pending === "string") return "[pending] " + entry.pending;   // awaiting translation: the ja text
      const n = vars && vars.n != null ? Number(vars.n) : 1;
      let cat = "other";
      try { cat = (rules || new Intl.PluralRules(lang === "en" ? "en" : lang)).select(n); } catch (e) { /* other */ }
      return entry[cat] != null ? entry[cat] : entry.other != null ? entry.other : entry.one;
    }
    return entry;
  }
  // tr(key, source, vars): the catalog's text for the chosen language, else the source text in the code
  function tr(key, source, vars) {
    const own = catalog && Object.prototype.hasOwnProperty.call(catalog, key) ? catalog[key] : undefined;
    const text = pick(own != null ? own : source, vars);
    return fill(text == null ? key : text, vars);
  }

  // marked page text: the source text is read once from the HTML and kept, so switching back restores it
  const ATTRS = [["data-i18n", null], ["data-i18n-title", "title"], ["data-i18n-label", "aria-label"],
                 ["data-i18n-placeholder", "placeholder"]];
  function apply(scope) {
    const doc = scope || root.document;
    if (!doc || !doc.querySelectorAll) return;
    for (const [mark, attr] of ATTRS) {
      for (const el of doc.querySelectorAll(`[${mark}]`)) {
        const key = el.getAttribute(mark);
        const slot = "src_" + mark.replace(/[^a-z]/g, "");
        if (el.dataset[slot] === undefined) el.dataset[slot] = attr ? (el.getAttribute(attr) || "") : el.textContent;
        const text = tr(key, el.dataset[slot]);
        if (attr) el.setAttribute(attr, text); else el.textContent = text;
      }
    }
    if (root.document && root.document.documentElement) root.document.documentElement.lang = lang;
  }

  const known = (code) => LANGUAGES.some((l) => l[0] === code);
  // the page's language: ?lang= of this visit, then the user's saved choice, then the first of the browser's languages
  // the page has (ja-JP is ja, pt-BR is pt: the region is dropped when the whole tag is not one), then the source
  function choose(urlLang, saved, browser) {
    for (const code of [urlLang, saved]) if (known(code)) return code;
    for (const tag of browser || []) {
      const t = String(tag || "").toLowerCase();
      if (known(t)) return t;
      if (known(t.split("-")[0])) return t.split("-")[0];
    }
    return SOURCE;
  }
  // load a catalog; the source language, or a catalog that cannot be read, leaves the text in the code
  async function setLanguage(code) {
    code = known(code) ? code : SOURCE;
    let next = null;
    if (code !== SOURCE) {
      try {
        const r = await root.fetch(`web/locales/${code}.json`);
        const j = r.ok ? await r.json() : null;
        if (j && typeof j === "object" && !Array.isArray(j)) next = j;
      } catch (e) { /* the source text stays */ }
      if (!next) code = SOURCE;
    }
    lang = code; catalog = next; rules = null;
    try { rules = new Intl.PluralRules(lang); } catch (e) { /* other */ }
    apply();
    return lang;
  }

  const api = {LANGUAGES, tr, apply, setLanguage, choose, get lang() { return lang; }, fill, pick};
  root.StrataI18n = api;
  root.tr = tr;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof globalThis !== "undefined" ? globalThis : this);

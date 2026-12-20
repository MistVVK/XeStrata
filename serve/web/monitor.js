// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// i18n-source: ja
/* global tr, StrataI18n */
// The API monitor (/api-monitor): every model this server serves side by side (the text engine's model and each
// image model), each its own state, requests and errors, and the requests of all of them in one list.  The source
// text is Japanese (serve/web/i18n.js, data-i18n-source); the other languages come from serve/web/locales/.
"use strict";
const $ = id => document.getElementById(id);
let selected = null, detail = null, pane = "input", records = [], models = [], operating = false;
let stamp = "", modelStamp = "", actionError = "", modelFilter = "all";
let refreshEpoch = 0, appliedRefreshEpoch = 0;
let apiKey = sessionStorage.getItem("xestrata.monitor.key") || "";
document.documentElement.dataset.theme = localStorage.getItem("xestrata.theme") || "dark";
const seconds = n => typeof n === "number" ? `${n.toFixed(2)} s` : "—";
const speed = n => typeof n === "number" ? n.toFixed(1) : "—";
const INACTIVE = ["completed", "error", "disconnected", "cancelled"];
const active = r => !INACTIVE.includes(r.state);
const kindText = k => k === "image" ? tr("monitor.kindImage", "画像") : tr("monitor.kindText", "テキスト");
const stateText = s => ({
  queued: tr("monitor.state.queued", "待機"), loading: tr("monitor.state.loading", "読み込み中"),
  generating: tr("monitor.state.generating", "生成中"), completed: tr("monitor.state.completed", "完了"),
  error: tr("monitor.state.error", "エラー"), disconnected: tr("monitor.state.disconnected", "切断"),
  cancelled: tr("monitor.state.cancelled", "中止"),
}[s] || s);
const stageText = s => ({
  waiting: tr("monitor.stage.waiting", "待機"), size: tr("monitor.stage.size", "サイズ決め"),
  refs: tr("monitor.stage.refs", "参照画像"), text: tr("monitor.stage.text", "テキストエンコード"),
  sampling: tr("monitor.stage.sampling", "サンプリング"), decode: tr("monitor.stage.decode", "デコード"),
  upscale: tr("monitor.stage.upscale", "アップスケール"), segment: tr("monitor.stage.segment", "セグメント"),
  load: tr("monitor.stage.load", "重みの読み込み"), detect: tr("monitor.stage.detect", "パーツ検出"),
  "gpu-turn": tr("monitor.stage.gpuTurn", "GPU の順番待ち"),
}[s] || s);
// The run's average decode speed: every token produced over the run divided by the run's decode time, from each
// finished request's engine timings (predicted_n over predicted_ms).  Token-weighted, so a short request does not
// outweigh a long one - the same figure the engine's DONE lines and the server's totals report.  Per model.
function averageDecodeSpeed(rows) {
  let tokens = 0, ms = 0;
  for (const r of rows) {
    const t = r.timings;
    if (!t) continue;
    const n = t.predicted_n, d = t.predicted_ms;
    if (typeof n === "number" && typeof d === "number" && n >= 2 && d > 0) { tokens += n; ms += d; }
  }
  return ms > 0 ? tokens / (ms / 1000) : null;
}
// The image models' average seconds a sampling step, over the finished jobs that report both (the stage timings
// serve/images.py keeps per job).  Per model.
function averageStepSeconds(rows) {
  let s = 0, steps = 0;
  for (const r of rows) {
    if (typeof r.sampling_s === "number" && typeof r.steps === "number" && r.steps > 0) { s += r.sampling_s; steps += r.steps; }
  }
  return steps > 0 ? s / steps : null;
}
function text(id, value) { const el = $(id); if (el.textContent !== String(value)) el.textContent = value; }
async function api(path, body) {
  const response = await fetch(path, {cache:"no-store", headers:{...(apiKey ? {Authorization:`Bearer ${apiKey}`} : {}), ...(body !== undefined ? {"Content-Type":"application/json"} : {})}, ...(body !== undefined ? {method:"POST", body:JSON.stringify(body)} : {})});
  const value = await response.json();
  if (!response.ok) {
    if (response.status === 401) $("auth").hidden = false;
    throw new Error(value.error?.message || `HTTP ${response.status}`);
  }
  return value;
}
function notice(message) { $("error").hidden = !message; text("error", message || ""); }
function el(tag, className, content) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (content !== undefined) node.textContent = content;
  return node;
}
// ------------------------------------------------------------------ the model cards (one per model, side by side)
function modelState(m) {
  if (m.kind === "image") {
    if (m.live) return {label: stageText(m.live.stage), cls: "busy"};
    return m.running ? {label: tr("monitor.state.idle", "アイドル"), cls: "loaded"}
                     : {label: tr("monitor.state.cold", "未起動"), cls: ""};
  }
  if (m.loading) return {label: tr("monitor.state.loading", "読み込み中"), cls: "busy"};
  if (m.in_flight) return {label: tr("monitor.state.busy", "使用中"), cls: "busy"};
  return m.loaded ? {label: tr("monitor.state.loaded", "読み込み済み"), cls: "loaded"}
                  : {label: tr("monitor.state.unloaded", "未読み込み"), cls: ""};
}
function modelError(m) {
  if (m.kind === "text" && m.error) {
    return tr("monitor.engineFailure", "{at} にエンジンが停止: {message}",
              {at: new Date(m.error.at * 1000).toLocaleString(), message: m.error.message});
  }
  if (m.last_stall) return tr("monitor.lastStall", "直近の停止: {error}", {error: m.last_stall.error});
  return m.error && typeof m.error === "string" ? m.error : (m.note || "");
}
function renderModels() {
  const nextStamp = JSON.stringify([models, modelFilter, StrataI18n.lang]);
  if (modelStamp === nextStamp) return;
  modelStamp = nextStamp;
  const box = $("models");
  box.replaceChildren();
  for (const m of models) {
    const rows = records.filter(r => r.model === m.id);
    const last = rows.find(r => !active(r));
    const state = modelState(m);
    const card = el("button", `card ${state.cls}${modelFilter === m.id ? " selected" : ""}`);
    card.setAttribute("aria-pressed", String(modelFilter === m.id));
    const label = el("div", "label");
    label.append(el("span", "tag", kindText(m.kind)));
    if (m.default) label.append(el("span", "tag", tr("monitor.default", "既定")));
    if (m.kind === "image" && m.current && !m.default) label.append(el("span", "tag", tr("monitor.onGpu", "GPU 常駐")));
    card.append(label);
    const value = el("div", "value");
    value.append(el("span", "dot"), document.createTextNode(state.label));
    card.append(value);
    card.append(el("div", "model", m.id));
    if (m.kind === "image") {
      const t = m.totals || {};
      card.append(el("div", "small", tr("monitor.imageTotals", "{jobs} 件 · {images} 枚生成 · {failed} 失敗",
                                        {jobs: t.jobs ?? 0, images: t.images ?? 0, failed: t.failed ?? 0})));
      if (m.live) {
        const j = m.live;
        card.append(el("div", "small", tr("monitor.imageProgress", "画像 {image}/{images} · ステップ {step}/{steps} · {size}",
                                          {image: j.image, images: j.images, step: j.step, steps: j.steps, size: j.size})));
        const bar = el("div", "bar");
        const fill = el("i");
        fill.style.width = `${Math.round((j.progress || 0) * 100)}%`;
        bar.append(fill);
        card.append(bar);
        card.append(el("div", "small", tr("monitor.imageLive", "経過 {elapsed} · {step_s} 秒/ステップ",
                                          {elapsed: seconds(j.elapsed_s), step_s: j.step_s != null ? j.step_s.toFixed(2) : "—"})));
      } else {
        card.append(el("div", "small", tr("monitor.imageStats", "直近 {wall} · 平均 {step} 秒/ステップ",
                                          {wall: seconds(last?.wallclock_s), step: speed(averageStepSeconds(rows))})));
      }
    } else {
      const small = m.in_flight || m.queued
        ? tr("monitor.activeCount", "{n} 件が実行中 / 待機中", {n: (m.in_flight || 0) + (m.queued || 0)})
        : m.auto_load ? tr("monitor.autoLoad", "次の要求で自動的に読み込む") : tr("monitor.noActive", "実行中の要求なし");
      card.append(el("div", "small", m.slots > 1 ? `${small} · ${tr("monitor.slots", "{n} スロット並行", {n: m.slots})}` : small));
      card.append(el("div", "small", tr("monitor.textStats", "直近 {wall} · 平均 {speed} tok/s",
                                        {wall: seconds(last?.wallclock_s), speed: speed(averageDecodeSpeed(rows.filter(r => !active(r))))})));
      const kids = Array.isArray(m.children) ? m.children : [];
      if (kids.length > 1 || kids.some(c => (c.tp_degree || 0) > 1 || (c.pipeline_windows || 0) > 0)) {
        const desc = kids.map(c => {
          const bits = [c.child_id || "E0", c.role || "alone"];
          if ((c.tp_degree || 0) > 1) bits.push(`TP=${c.tp_degree}`);
          if ((c.pipeline_windows || 0) > 0) bits.push(`PW=${c.pipeline_windows}`);
          if (c.lease_state && c.lease_state !== "active") bits.push(c.lease_state);
          return bits.join(" ");
        }).join(" · ");
        card.append(el("div", "small", desc));
      }
      card.append(el("div", "small", tr("monitor.retained", "{n} 件を保持", {n: rows.length})));
    }
    const err = modelError(m);
    if (err) card.append(el("div", "card-error", err));
    card.onclick = () => { modelFilter = modelFilter === m.id ? "all" : m.id; $("model-filter").value = modelFilter; modelStamp = ""; renderModels(); list(); };
    box.append(card);
  }
  const select = $("model-filter");
  const wanted = ["all", ...models.map(m => m.id)];
  const have = [...select.options].map(o => o.value);
  if (JSON.stringify(wanted) !== JSON.stringify(have)) {
    select.replaceChildren(new Option(tr("monitor.filterAllModels", "すべてのモデル"), "all"),
                           ...models.map(m => new Option(m.id, m.id)));
    select.value = wanted.includes(modelFilter) ? modelFilter : "all";
    modelFilter = select.value;
  }
}
// ------------------------------------------------------------------ the request list (every model's, one list)
function list() {
  const query = $("search").value.toLowerCase(), filter = $("filter").value;
  const visible = records.filter(r => `${r.id} ${r.path} ${r.model}`.toLowerCase().includes(query)
    && (modelFilter === "all" || r.model === modelFilter)
    && (filter === "all" || (filter === "active" ? active(r) : r.state === filter)));
  const nextStamp = JSON.stringify([visible, selected, StrataI18n.lang]);
  if (stamp === nextStamp) return;
  stamp = nextStamp;
  const focusId = document.activeElement?.dataset.request;
  $("requests").replaceChildren();
  if (!visible.length) {
    $("requests").append(el("div", "empty", records.length ? tr("monitor.noMatch", "一致する要求がありません。")
      : tr("monitor.noRequests", "まだ要求がありません。API 呼び出しがここに自動で表示されます。")));
  }
  for (const r of visible) {
    const button = el("button", `request${selected === r.id ? " selected" : ""}`);
    button.dataset.request = r.id;
    button.setAttribute("aria-label", tr("monitor.requestAria", "要求 {id}", {id: r.id}));
    button.setAttribute("aria-pressed", String(selected === r.id));
    if (!r.id) button.disabled = true;
    const row = el("div", "row");
    row.append(el("span", "", new Date(r.started_at * 1000).toLocaleTimeString()), el("span", `tag ${r.state}`, stateText(r.state)));
    const endpoint = el("div", "endpoint");
    endpoint.append(el("span", "tag", kindText(r.kind)), document.createTextNode(r.path ? `POST ${r.path}` : "—"));
    const meta = el("div", "small", `${r.id || "—"} · ${seconds(r.wallclock_s)} · `
      + (r.kind === "image" ? tr("monitor.imageMeta", "{n} 枚 · {size} · {steps} ステップ", {n: r.n ?? "—", size: r.size || "—", steps: r.steps ?? "—"})
         : `${r.stream ? tr("monitor.stream", "ストリーム") : tr("monitor.json", "JSON 応答")}${r.http_status ? ` · HTTP ${r.http_status}` : ""}`));
    button.append(row, endpoint, el("div", "small", r.model || "—"), meta);
    button.onclick = async () => { selected = r.id; detail = null; list(); await showDetail(); };
    $("requests").append(button);
    if (focusId === r.id) button.focus({preventScroll:true});
  }
}
// ------------------------------------------------------------------ the detail (facts and tabs per kind)
function fact(label, value) {
  const box = el("div", "fact");
  box.append(el("span", "", label), el("b", "", value));
  return box;
}
function renderFacts(value) {
  const facts = $("facts");
  facts.replaceChildren();
  if (value.kind === "image") {
    facts.append(
      fact(tr("monitor.factWall", "所要時間"), seconds(value.wallclock_s)),
      fact(tr("monitor.factSize", "サイズ"), value.size || "—"),
      fact(tr("monitor.factImages", "枚数"), value.n ?? "—"),
      fact(tr("monitor.factSteps", "ステップ"), value.steps ?? "—"),
      fact(tr("monitor.factRefs", "参照画像"), value.refs ?? "—"),
      fact(tr("monitor.factTextEncode", "テキストエンコード"), seconds(typeof value.text_encode_ms === "number" ? value.text_encode_ms / 1000 : null)),
      fact(tr("monitor.factSampling", "サンプリング"), seconds(value.sampling_s)),
      fact(tr("monitor.factVae", "VAE デコード"), seconds(value.vae_decode_s)));
    return;
  }
  facts.append(
    fact(tr("monitor.factWall", "所要時間"), seconds(value.wallclock_s ?? ((Date.now() / 1000) - value.started_at))),
    fact(tr("monitor.factLoad", "モデル読み込み"), seconds(value.load_s)),
    fact(tr("monitor.factQueue", "キュー待ち"), seconds(value.queue_s)),
    fact(tr("monitor.factFirst", "最初のトークン"), seconds(value.first_token_s)),
    fact(tr("monitor.factPrompt", "プロンプトトークン"), value.usage?.prompt_tokens ?? value.usage?.input_tokens ?? "—"),
    fact(tr("monitor.factTokens", "出力トークン"), value.usage?.completion_tokens ?? value.usage?.output_tokens ?? "—"),
    fact(tr("monitor.factSpeed", "デコード速度"), speed(value.timings?.predicted_per_second)),
    fact(tr("monitor.factFormat", "応答形式"), value.response_format || "text"));
}
function renderTabs(value) {
  const panes = value.kind === "image" ? [["input", tr("monitor.tabInput", "入力")], ["record", tr("monitor.tabRecord", "記録")]]
    : [["input", tr("monitor.tabInput", "入力")], ["output", tr("monitor.tabOutput", "出力")],
       ["reasoning", tr("monitor.tabReasoning", "思考")], ["response", tr("monitor.tabResponse", "API 応答")]];
  if (!panes.some(([p]) => p === pane)) pane = "input";
  const tabs = $("tabs");
  tabs.replaceChildren(...panes.map(([p, label]) => {
    const button = el("button", "", label);
    button.setAttribute("role", "tab");
    button.dataset.pane = p;
    button.setAttribute("aria-selected", String(p === pane));
    button.onclick = () => { pane = p; renderTabs(detail); content(); };
    return button;
  }));
}
function content() {
  if (!detail) return;
  let value, note;
  if (detail.kind === "image") {
    if (pane === "record") {
      value = JSON.stringify(detail, null, 2);
      note = tr("monitor.noteImageRecord", "記録された行（モデル・状態・各段階の時間）。");
    } else {
      value = detail.prompt || tr("monitor.noContent", "内容なし。");
      note = tr("monitor.noteImageInput", "記録されたプロンプト。画像のバイトは保持しない。");
    }
  } else {
    value = detail[pane] || (pane === "response" && detail.stream
      ? tr("monitor.streamNote", "ストリーミング応答: 出力と、あれば要求エラーを参照。") : tr("monitor.noContent", "内容なし。"));
    if (pane === "output") { try { value = JSON.stringify(JSON.parse(value), null, 2); } catch (_) { /* not JSON: shown as it is */ } }
    note = pane === "output" && detail.error ? tr("monitor.noteOutputError", "診断のため生のモデル出力を保持。API はエラーを返した。")
      : pane === "input" ? tr("monitor.noteInput", "元の要求本文。")
      : pane === "output" ? tr("monitor.noteOutput", "モデルの答え。JSON は読みやすく整形。")
      : pane === "reasoning" ? tr("monitor.noteReasoning", "有効な場合の、独立した思考内容。")
      : tr("monitor.noteResponse", "API 応答本文。");
    if (detail[`${pane}_truncated`]) note += tr("monitor.truncated", " モニタの捕捉は 256K 文字で打ち切り。API 応答は短縮されていない。");
  }
  text("content", value);
  text("content-note", note);
}
async function showDetail() {
  if (!selected) return;
  const id = selected;
  const value = await api(`/api/requests?id=${encodeURIComponent(id)}`);
  if (selected !== id) return;
  detail = value; $("selection").hidden = false; $("no-selection").hidden = true;
  text("detail-title", `${value.id} · ${value.path || "—"}`);
  text("detail-status", stateText(value.state)); $("detail-status").className = `tag ${value.state}`;
  text("detail-time", new Date(value.started_at * 1000).toLocaleString());
  text("detail-model", `${kindText(value.kind)} · ${value.model || "—"}`);
  renderFacts(value); renderTabs(value);
  $("detail-error").hidden = !value.error; text("detail-error", value.error?.message || "");
  content();
}
// ------------------------------------------------------------------ the poll
async function refresh() {
  const epoch = ++refreshEpoch;
  try {
    const history = await api("/api/requests");
    if (epoch < appliedRefreshEpoch) return;
    appliedRefreshEpoch = epoch;
    records = history.requests;
    models = history.models || [];
    if (!models.length) {   // a server from before the per-model view: one text frame from what it reports
      models = [{kind: "text", id: records.find(r => r.model)?.model || "text", loaded: history.loaded,
                 auto_load: history.auto_load, in_flight: records.filter(active).length, queued: 0, slots: 1}];
    }
    if (selected && !records.some(r => r.id === selected)) {
      selected = detail = null; $("selection").hidden = true; $("no-selection").hidden = false;
    }
    const textModel = models.find(m => m.kind === "text") || {};
    const inflight = (textModel.in_flight || 0) + (textModel.queued || 0);
    $("load").disabled = operating || Boolean(inflight) || textModel.loaded;
    $("unload").disabled = operating || Boolean(inflight) || !textModel.loaded;
    renderModels();
    list(); if (selected) await showDetail();
    text("updated", tr("monitor.updated", "ライブ · {time} 更新", {time: new Date().toLocaleTimeString()}));
    if (!operating) notice(actionError || modelError(textModel));
  } catch (error) {
    notice(error.message); text("updated", tr("monitor.disconnected", "切断 · 再試行中"));
    $("load").disabled = $("unload").disabled = true;
  }
}
async function control(load) {
  actionError = "";
  operating = true; $("load").disabled = $("unload").disabled = true;
  try { await api(load ? "/load" : "/unload", {}); notice(""); }
  catch (error) { actionError = error.message; notice(actionError); }
  finally { operating = false; await refresh(); }
}
$("load").onclick = () => control(true); $("unload").onclick = () => control(false);
$("key").onclick = () => { $("auth").hidden = !$("auth").hidden; if (!$("auth").hidden) $("api-key").focus(); };
$("auth").onsubmit = async event => { event.preventDefault(); apiKey = $("api-key").value.trim(); sessionStorage.setItem("xestrata.monitor.key", apiKey); $("auth").hidden = true; await refresh(); };
$("theme").onclick = () => { const theme = document.documentElement.dataset.theme === "dark" ? "light" : "dark"; document.documentElement.dataset.theme = theme; localStorage.setItem("xestrata.theme", theme); };
$("search").oninput = list; $("filter").onchange = list;
$("model-filter").onchange = () => { modelFilter = $("model-filter").value; modelStamp = ""; renderModels(); list(); };
$("copy").onclick = async () => {
  try { await navigator.clipboard.writeText($("content").textContent); text("copy", tr("monitor.copied", "コピーしました")); setTimeout(() => text("copy", tr("monitor.copy", "コピー")), 1500); }
  catch (_) { notice(tr("monitor.clipboardError", "クリップボードを使えません。テキストを選択してコピーしてください。")); }
};
// ------------------------------------------------------------------ language (the same choice as the chat page)
const urlLang = new URLSearchParams(location.search).get("lang");
const savedLang = () => { try { return JSON.parse(localStorage.getItem("xestrata.lang") || '""'); } catch (_) { return ""; } };
function langChoices() {
  const select = $("lang");
  select.replaceChildren(new Option(tr("monitor.langAuto", "自動（ブラウザの言語）"), "auto"),
                         ...StrataI18n.LANGUAGES.map(([code, name]) => new Option(name, code)));
  const saved = savedLang();
  select.value = urlLang && urlLang === StrataI18n.lang ? StrataI18n.lang
    : StrataI18n.LANGUAGES.some(([code]) => code === saved) ? saved : "auto";
}
function redraw() { stamp = ""; modelStamp = ""; refresh(); }
$("lang").onchange = async () => {
  const v = $("lang").value;
  try { if (v === "auto") localStorage.removeItem("xestrata.lang"); else localStorage.setItem("xestrata.lang", JSON.stringify(v)); } catch (_) { /* this visit only */ }
  await StrataI18n.setLanguage(v === "auto" ? StrataI18n.choose(null, null, navigator.languages || [navigator.language]) : v);
  langChoices(); redraw();
};
async function poll() { await refresh(); setTimeout(poll, 2000); }
(async () => {
  await StrataI18n.setLanguage(StrataI18n.choose(urlLang, savedLang(), navigator.languages || [navigator.language]));
  langChoices();
  poll();
})();

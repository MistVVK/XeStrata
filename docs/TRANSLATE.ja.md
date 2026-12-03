<!--
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later
-->
# 翻訳

[English](TRANSLATE.md) | 日本語

XeStrata はテキストモデルとは別の翻訳モデルを同じサーバーから提供します。
翻訳は `xestrata-engine` を使い、Intel・AMD・NVIDIA の GPU または CPU で動きます。
初回の翻訳要求で起動し、一定時間使われないと自動で停止します。テキストモデルの待ち行列には影響しません。

> **目次:** [モデル](#モデル) · [導入](#導入) · [GPU とメモリ](#gpu-とメモリ) · [Web UI](#web-ui) · [API](#api) · [設定](#設定) · [ライセンス](#ライセンス)

## モデル

Preferred Networks の **PLaMo 3 Translate**（53 言語対応）を使います。日本語訳では常体（である・だ）と敬体（です・ます）を選べます。

| `--translate` | モデル（Q4_K_M） | ダウンロード | 目安 |
| --- | --- | ---: | --- |
| `auto`（既定） | RAM に余裕があれば `2b`、足りなければ `0.8b` | — | 迷ったらこれ |
| `2b` | [PLaMo 3 Translate 2B](https://huggingface.co/pfnet/plamo-3-translate-2b-GGUF) | 1.8 GB | 標準の翻訳（おすすめ） |
| `0.8b` | [PLaMo 3 Translate 0.8B](https://huggingface.co/pfnet/plamo-3-translate-0.8b-GGUF) | 0.6 GB | 小 RAM / 小 VRAM 環境向け |
| `8b` | [PLaMo 3 Translate 8B](https://huggingface.co/pfnet/plamo-3-translate-8b-GGUF) | 5.3 GB | 最高品質（低速） |
| `no` | 導入しない | — | 翻訳を無効化 |

## 導入

```bash
xestrata --setup --translate auto     # ソース版は ./setup.sh --setup --translate auto
```

- モデルのファイルはデータフォルダの `models/translate/` に保存され、リビジョン固定と SHA-256 で検証します。
- 対話導入では画像モデルの次に翻訳モデルを尋ねます。GUI（Windows の `xestrata.exe` / Linux の `xestrata gui`）でも同じ項目を選べます。
- 翻訳を外すときは `--translate no` を指定します。

## GPU とメモリ

`--translate-gpu` で実行先を選べます。

| 値 | 実行先 |
| --- | --- |
| `auto`（既定） | 画像用 GPU があればそちら、なければテキストモデルの GPU |
| `same` | テキストモデルの GPU |
| `cpu` | CPU |
| `<PCI アドレス>` | `xestrata --check` が表示する指定 GPU |

- GPU の空き VRAM に収まる層だけを GPU に載せ、残りは CPU で実行します（テキストモデルの VRAM は削りません）。
- 画像ジョブと GPU の VRAM 帳簿を共有し、画像処理が終わって VRAM が空いたら次の翻訳前に全層を GPU へ載せ直します。

## Web UI

翻訳モデルを導入すると、`http://127.0.0.1:8095` に **Translate** タブが表示されます。
原文言語（自動判定対応）・訳先言語・日本語の文体（常体 / 敬体）・文脈・用語集（`原語 => 訳語`）を指定でき、訳文はストリーミング表示されます。

## API

認証鍵はサーバーの `api_key`（`--api-key`）を共有します。DeepL は `Authorization: DeepL-Auth-Key <鍵>`、LibreTranslate は本文の `api_key`、全 API で `Authorization: Bearer <鍵>` と `x-api-key` を受け付けます。原文言語の自動判定には同梱の [py3langid](https://github.com/adbar/py3langid) を使います（53 言語のうちセブアノ語のみ手動指定が必要）。

### DeepL 互換（`POST /v2/translate`、`GET /v2/languages`）

```bash
curl http://127.0.0.1:8095/v2/translate -H 'Content-Type: application/json' \
  -d '{"text": ["Hello, world."], "target_lang": "JA", "formality": "more"}'
```

- JSON または `application/x-www-form-urlencoded`（最大 128 KiB）を受け付けます。
- `text`、`target_lang`、`source_lang`、`formality`（`more`/`prefer_more` = 敬体、`less`/`prefer_less` = 常体）、`context`、`tag_handling`（`html`/`xml`）、`glossary_entries`（`{"原語": "訳語"}`）に対応します（`glossary_id` は 400）。
- 中国語は `ZH` / `ZH-HANS`（簡体字）、`ZH-HANT`（繁体字）で区別します。

### LibreTranslate 互換（`POST /translate`、`POST /detect`、`GET /languages`、`GET /frontend/settings`）

```bash
curl http://127.0.0.1:8095/translate -H 'Content-Type: application/json' \
  -d '{"q": "Bonjour le monde", "source": "auto", "target": "ja"}'
```

- `q`（文字列または配列）、`source`（`auto` で自動判定）、`target`、`format`（`text`/`html`）、`api_key` に対応します。
- HTML モード（DeepL `tag_handling` / LibreTranslate `format=html`）ではタグを保持し、`<code>`・`<pre>`・`<script>`・`<style>`・`translate="no"` 内は訳しません。

### OpenAI 互換（`POST /v1/chat/completions`、`POST /v1/completions`）

`model` に翻訳モデル名（`plamo-3-translate-2b` 等、`GET /v1/models` で確認可能）を指定すると翻訳エンジンへ振り分けられます。

```bash
curl http://127.0.0.1:8095/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "plamo-3-translate-2b",
  "messages": [{"role": "user", "content": "The weather is nice today."}],
  "chat_template_kwargs": {"target_lang": "ja", "form": "polite"}}'
```

- `chat_template_kwargs` で `target_lang`・`source_lang`・`form`・`context`・`glossary` を指定できます。
- 稼働状態は `GET /health` の `translation` フィールドで確認できます。

## 設定

モデル設定 JSON の `"translate"` で以下の項目を調整できます。

| キー | 既定 | 意味 |
| --- | --- | --- |
| `gpu` | `auto` | 実行先（`--translate-gpu` と同じ） |
| `max_context` | `8192` | 1 回の翻訳の最大トークン数（原文 + 訳文） |
| `idle_s` | `600` | アイドル停止までの秒数 |
| `threads` | `0` | CPU 実行時のスレッド数（`0` は自動） |

## ライセンス

- PLaMo 3 Translate の重みは **PLaMo Community License**（非自由ライセンス。個人・非商用は無料、年商 10 億円以下の商用は登録が必要、超過時は別途契約）です。利用前に [PLaMo Community License](https://plamo.preferredai.jp/info/plamo-community-license-en) を確認してください。
- 言語判定用の `py3langid` は BSD-3-Clause で同梱しています（`third_party/main/py3langid/`）。

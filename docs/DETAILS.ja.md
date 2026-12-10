<!--
SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
-->
# XeStrata リファレンス（API・機能詳細・トラブルシューティング）

[English](DETAILS.md) | 日本語

API・Web 検索・MCP・画像入力・拒否除去・手元 GGUF・省 RAM・トラブルシューティング・エンジン内部構造・クレジットをまとめたリファレンスです。
導入手順は [INSTALL.ja.md](INSTALL.ja.md)、モデル一覧は [MODELS.ja.md](MODELS.ja.md)、画像生成は [IMAGE.ja.md](IMAGE.ja.md)、翻訳は [TRANSLATE.ja.md](TRANSLATE.ja.md) を参照してください。

> **目次:** [API](#api) · [Web 検索](#web-検索) · [MCP 連携](#mcp-連携) · [画像](#画像) ·
> [拒否の方向の除去（`--refusal-removal`）](#拒否の方向の除去--refusal-removal) ·
> [手元の GGUF と省 RAM モード](#手元の-gguf-と省-ram-モード) · [困ったとき](#困ったとき) · [しくみ](#しくみ) ·
> [クレジットとライセンス](#クレジットとライセンス)

## API

既定アドレスは `http://127.0.0.1:8095` です。別 PC・スマートフォンから使う場合は `xestrata --host 0.0.0.0 --api-key <秘密文字列>` で起動します。

| エンドポイント | 互換仕様・用途 |
| --- | --- |
| `POST /v1/chat/completions` | OpenAI Chat Completions 互換（ストリーミング・ツール呼び出し・`response_format` JSON Schema 対応） |
| `POST /v1/completions` | OpenAI Completions 互換 |
| `POST /v1/responses` | OpenAI Responses API 互換（Codex CLI 等で利用） |
| `POST /v1/messages` | Anthropic Messages API 互換（Claude Code 等で利用） |
| `GET /v1/models` | 読み込み済みテキスト・翻訳モデル一覧 |
| `GET /v1/skills` / `GET /v1/skills/<name>` | 内蔵スキル一覧・本文取得 |
| `GET /health` / `GET /v1/status` / `GET /metrics` | 稼働状態・VRAM・スロット・推論メトリクス |
| `POST /v1/images/*`・`/v1/videos*`・`/v2/translate`・`/v1/lora/*` | 画像・SVG・動画・翻訳・LoRA 学習（各専用文書を参照） |

### 思考の深さとサンプリング

- **思考の深さ**: Web UI・端末（`/think off|low|medium|high`）・API（`reasoning_effort` または Anthropic `output_config.effort`）で **Off / Low / Medium / High** を切り替えられます。
- **JSON Schema（構造化出力）**: `response_format: {"type": "json_schema", ...}` はエンジン内蔵の XGrammar（`STRATA_GRAMMAR`）でトークンレベル制約し、スキーマ検証に `jsonschema` を使用します。
- **会話キャッシュと退避**: サーバーはプロンプトキャッシュ（`--prompt-cache`）と複数会話の RAM / ディスク退避（`--conversation-cache-mib`、`--conversation-save`）を管理します。KV キャッシュは既定で圧縮形式（`i4r` / `i6r` / `int8`）を使用し、長文時は `--kv-resident auto` でホスト RAM とストリーミングします。
- **セキュリティ**: `api_key` 未設定時は `localhost` / IP アドレス / `XESTRATA_ALLOWED_HOSTS` 以外の `Host` ヘッダーとクロスオリジン要求を拒否します（DNS リバインディング対策）。

## Web 検索

モデル設定 JSON に SearXNG 互換サーバーの URL を設定すると、チャットから Web 検索ツールを利用できます。

```json
"web_search": {
  "url": "http://127.0.0.1:8888",
  "max_results": 5
}
```

## MCP 連携

- **MCP クライアント**: 設定 JSON に外部 MCP サーバー（stdio / HTTP）を登録すると、チャットからそのツールを呼び出せます。
- **MCP サーバー（`strata_mcp`）**: XeStrata 自身を MCP サーバーとして外部の AI アシスタントから操作できます（モデル状態確認・チャット・画像生成・翻訳など）。

## 画像

`[画像入力対応]` モデル（Qwen3.8-Flash-Next、Edge0、Inkling-2-Mini、Usuzumi-Inkling-2-Mini-A2.5B (v2)、Qwen3.8-27B、Ornith-1.5、Qwen3.6-35B-A3B、Qwen3.5-9B/2B/0.8B、SenseNova-Loop-9B）は、Web UI・端末（`/image <パス>`）・OpenAI/Anthropic API の画像ブロック経由で画像を読み取れます（CPU 専用時はテキスト限定）。

- **精細さ（`--vision-detail`）**: `low` / `high` / `xhigh` から選びます（既定は文脈 128K 以上で `high`、それ以外は `low`）。Web UI や API のリクエストごとに既定以下へ下げることも可能です。
- **Dynamic Vision Loan（`--vision dynamic`）**: 画像待機時の VRAM 消費を 0 に抑え、テキストエンジンのエキスパートキャッシュへ GPU VRAM を全量割り当てます。画像付きリクエスト時のみ RAM に複製がある末尾スロット（または分割 USM ピース）を一時借用して GPU で画像エンコードを実行し、完了直後に RAM から復元します。VRAM が不足する環境では CPU 画像エンコーダへ自動でフォールバックします。
- **画像エンベッドとビジュアルプレフィックスの再利用**: エンコード済みの画像埋め込みをリクエスト間でキャッシュ（エンジン内ハンドルによる `SVM1` マニフェスト対応）し、会話チェックポイントを最終画像の直前・直後にも配置することで、画像差し替え時に置換前の画像プレフィックスを再計算せずに再利用します。

## 拒否の方向の除去（`--refusal-removal`）

非検閲未済の対応モデル（Qwen3.8-Flash-Next・Edge0・Qwen3.8-27B・Inkling-2-Mini・Qwen4-35B-A3B）では、`xestrata --setup` が既定で拒否の方向の除去を有効にし、対応する制御ベクトル（`.gguf` `cvec`）を Hugging Face からリビジョン固定・SHA-256 検証付きで `<data>/models/cvec/` へ取得します。

- **4 層ガード**: すでに非検閲済みのモデル（SC117・huihui-ai・Usuzumi・IndrasMirror 等）では、モデル名・ファミリ属性・メタデータ・チェックにより二重適用を自動で抑止します。
- **無効化・調整**: `--refusal-removal off` で無効化、`:スケール` で強度を調整できます（既定スケールは Qwen3.8-27B が `1.3`、Qwen4-35B-A3B の SC117 `P3` Rank-2 split 制御ベクトルを含むその他は `1.0`）。

## 手元の GGUF と省 RAM モード

- **手元の GGUF（`--gguf`）**: 任意の GGUF ファイルを `xestrata --setup --gguf <ファイル> --name <名前>`（GUI では「Install from files on this PC」）で登録できます。読み込み前に同梱の `gguf-radar` で構造・Jinja2 テンプレートの静的セキュリティ検査を行います。
- **省 RAM モード（`--low-ram` / `--mmap-experts`）**: モデル全体が RAM に収まらない場合、エキスパートを SSD から `mmap` / ストリーミング読み込みして動作させます（NVMe SSD を推奨）。
- **他アプリとのメモリ共有**: Web UI の Unload や `idle_s` 自動停止、画像生成時の `--image-gpu-policy`（`shrink` / `unload`）により、アイドル時や他タスク実行時に VRAM / RAM を解放できます。

## 困ったとき

| 症状・ログ | 原因と対処 |
| --- | --- |
| `IGC's GEP simplification is off` | Intel Graphics Compiler（IGC）2.27〜2.30（Ubuntu 26.04 の 2.28.4 等）で Xe2 以降 GPU の誤コンパイルを回避するため最適化を自動無効化しています（1K decode が 5〜10% 低下）。本来の速度で使うには Fedora 44 / 45、Podman（[INSTALL](INSTALL.ja.md#podman)）、または Ubuntu HWE カーネル + Intel graphics PPA を使ってください |
| `lacks the fix of the xe driver's CVE-2026-68264` | 稼働カーネルの `xe` ドライバーに CVE-2026-68264 修正がありません。カーネルを更新して再起動してください（コンテナはホストカーネルを使うためホスト側を更新） |
| Ubuntu 26.04 カーネル 7.0.0 ABI 40+ でクラッシュ / メモリリーク | `drm/pagemap` の不具合です。Ubuntu HWE カーネル（`linux-hwe-7.3`）、Fedora 44 / 45、または 7.0.0-38 以前を使ってください |
| Intel GPU で VRAM 確保が拒否される | `compute-runtime` 26.22 未満（Ubuntu 26.04 既定 26.05）の不具合です。エンジンは小分け確保で自動再試行しますが、再起動が必要な場合があります。26.22 以降（Fedora 44 / 45、Podman、HWE + PPA）へ更新してください |
| `Resizable BAR looks off` | BIOS で Above 4G Decoding と Resizable BAR を有効にしてください |
| `... rocBLAS ... has no code for gfx...` | 使用中の ROCm に該当 GPU のコードがありません。[AMD の GPU 表](../README.ja.md#amd-の-gpu)を確認し、Fedora 44 / 45・Podman（ROCm 10.1）・または AMD 公式 `/opt/rocm` を使用してください |
| `the engine stopped unexpectedly` | 多くは RAM 不足です。他アプリを閉じるか小さい量子化・`--low-ram` を使用してください |
| ポート 8095 が使用中 | 既に XeStrata が動いているか別アプリが占有しています。`xestrata --port 8081` で別ポートを指定してください |

## しくみ

- **2 つのテキストエンジン＋共通部品**: Qwen3.8-Flash-Next 系は `src/program/generate.cpp`、その他 LLM は plain エンジン（`src/program/plain_generate.cpp` / `src/core/plain_model.cpp`）で動きますが、注意（XeFlash 共有 KV 復号）・行列積（`prefill::Gemm` / `iq_mmq` / `i8_gemm`）・行演算・QK norm / RoPE・Walsh-Hadamard 変換・KV 圧縮・VRAM 予算管理・GPU フェイルセーフは画像エンジンを含め共通です。
- **適応型エキスパートキャッシュ**: ホットエキスパートを VRAM に常駐させ、未配置分を CPU（AVX2 / AVX-512）または PCIe 経由で処理します。学習した配置はプロファイルとして再起動後も再利用されます。
- **ハードウェア独立性**: ベンダー名や製品名ではなく、CPUID・SYCL 行列拡張・sub-group・ローカルメモリ・VRAM 容量など実行時のデバイス報告から最適経路とタイルサイズを自動決定します。

## クレジットとライセンス

- **本体ライセンス**: MistVVK と XeStrata 貢献者のコードおよび結合著作物全体は **LGPL-3.0-or-later**（`COPYING.LESSER` / `COPYING`）。GPU・CPU ベンダー計算ライブラリおよび OS ランタイムとのリンクに関する GPL 第 3 版第 7 条追加許可は [NOTICE](../NOTICE) に記載しています。
- **上流・主要基盤**: Niko1221 と Strata 貢献者による [Strata](https://github.com/Niko1221/Strata)（MIT）、ggml / llama.cpp（MIT）、oneMath / oneDNN / intel/llvm、XGrammar、AOTriton、YASAKANI、Sync-Strata、Edge0、radiance、vllm-hf-int4-g16-xpu、SageAttention、ai-toolkit、vLLM-Omni、py3langid、gguf-radar、mermaid、KaTeX（詳細一覧: [third_party/main/README.md](../third_party/main/README.md)）。
- **モデル作者**: Qwen チーム、ISTA-DASLab、UkisAI、Unsloth、agentionai、hiruhiru2005、SC117、yasakani-dev、StillDeadcode、Thinking Machines、shibadogcap（Usuzumi）、Edge0、Baidu（ERNIE-5.5・Unlimited-SVG）、SaluteDevices（GigaChat 4）、Ornith AI、LLM-jp、SenseNova、Z.ai、Preferred Networks（PLaMo 3 Translate）、alesha-pro、sliderforthewin、higa2515、tamanekokoro、Microsoft、Tencent、OpenMOSS、CircleStone Labs、PrunaAI、NVIDIA、ByteDance Seed ほか各モデル配布元（各モデルの重みには配布元のライセンスが適用されます）。

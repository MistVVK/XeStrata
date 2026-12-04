<!--
SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
-->
# XeStrata

[English](README.md) | 日本語

**XeStrata は、自分の PC 1 台で ChatGPT 級の体験を完結させるローカル AI プラットフォームです。**
チャット、コーディングエージェント向け API、画像の読み取り・生成・編集・SVG ベクター化、動画の拡大・物体追跡、
翻訳、LoRA 学習を、Intel Arc・AMD Radeon（RDNA2 以降）・NVIDIA の GPU 1 枚（または複数枚）にまとめます。

中心になるのは 1,250 億パラメーターの **[Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)** で、
ほかにも Qwen3.8-27B、Inkling-2-Mini、SenseNova-Loop-9B、ERNIE-5.5 などのテキストモデルと、
Qwen-Image-2.1、Mage-Flow、HunyuanImage 3.0、P-H3-Image などの画像モデルが同じサーバーで動きます。
上流の [Strata](https://github.com/Niko1221/Strata) 0.2.23 までの変更を取り込んでいます。

> **目次:** [できること](#できること) · [必要な環境](#必要な環境) · [モデルの選び方](#モデルの選び方) ·
> [インストール](#インストール) · [使い方](#使い方) · [困ったとき](#困ったとき) · [しくみ](#しくみ) ·
> [ドキュメント一覧](#ドキュメント一覧) · [ライセンスとクレジット](#ライセンスとクレジット)

## できること

- **1 回の導入ですべて揃う**: `xestrata --setup`（GUI では導入画面）で Enter を押すだけで、PC に合うテキストモデル・画像モデル・翻訳モデルを選び、ダウンロードから起動まで完了します。テキストモデルを入れずに画像・動画・道具だけを使う `image-only` モードも選べます。
- **1 つのアドレスで 7 タブ＋各種 API**: `http://127.0.0.1:8095` に **Chat / Images / Tools（拡大・修復・マスク・背景除去・Unlimited-SVG）/ Video / Translate / Monitor / About** の 7 タブがあり、OpenAI 互換・Responses API・Anthropic 互換・画像/動画 API（vLLM-Omni 互換）・DeepL/LibreTranslate 互換の翻訳 API を同時に提供します。
- **文章と画像で GPU を賢く共有**: 1 枚の GPU では `gpu_policy auto` が空き VRAM に応じて `keep` / `shrink` / 層ストリーミング / `unload` を自動選択します。複数 GPU では `--image-gpu auto` が空き GPU に画像生成を回し、画像生成中もチャットを止めません（[MULTIGPU](docs/MULTIGPU.ja.md)）。
- **スキル・MCP・LoRA 学習**: 内蔵スキル（`load_skill` / `GET /v1/skills`）、MCP クライアント・サーバー連携、SearXNG 連携の Web 検索、ブラウザからの LoRA 学習（[LORA_TRAIN](docs/LORA_TRAIN.ja.md)）を標準で備えます。
- **1 つの SYCL コードベースで 3 社 GPU に対応**: Intel（XMX / DP4a）・AMD（WMMA / DP4a）・NVIDIA（Tensor Core / DP4a）を単一の SYCL 実装で動かします。自由ソフトウェアだけで構成した `xestrata-free`（Intel・AMD・CPU）は OBS リポジトリで 10 ディストリビューション向けに配布しています。

## 必要な環境

| 項目 | 要件・目安 |
| --- | --- |
| **GPU** | Intel Arc（A / B シリーズ）、AMD Radeon（RDNA2 以降、[AMD の GPU](#amd-の-gpu)）、または NVIDIA（Pascal 以降。Tensor Core のない Pascal は低速経路）。VRAM 12 GB 以上を推奨（それ未満でも動作） |
| **CPU** | x86-64 + AVX2（AVX-512F/BW/VL/VNNI/VBMI があれば CPU 計算で自動使用） |
| **RAM** | 目安 32〜62 GB（Sync-XS は 24 GiB から、大規模量子化は 100 GB 以上。[モデル一覧](docs/MODELS.ja.md)） |
| **ディスク** | モデル本体 60〜110 GB（最大 190 GB）＋ MTP 層約 5 GB。NVMe SSD を強く推奨 |
| **OS** | Linux（OBS パッケージは 10 ディストリビューション対応。NVIDIA GPU やその他環境は [Podman](docs/INSTALL.ja.md#podman)・GitHub Releases・[ソースビルド](docs/BUILD.ja.md#ソースから入れる)）、Windows 10 / 11（x64、[Windows 7z](docs/INSTALL.ja.md#3-windows7z)） |
| **BIOS** | 単体 GPU では Above 4G Decoding と Resizable BAR を有効、CSM を無効 |

- **動作確認済みの GPU**: Intel Arc Pro B70（32 GB、主開発機）、Arc A380（計算検証）、NVIDIA RTX 4070 / RTX 3070 / RTX 3050 Laptop（Windows）、AMD RX 9060 XT（RDNA4）。小容量 GPU は B70 の VRAM 上限・XMX 無効構成で検証しています。CPU 内蔵 GPU は起動と prefill まで確認済みです。

### AMD の GPU

AMD GPU の prefill 密行列積は ROCm の rocBLAS / hipBLASLt を使うため、ディストリビューションの rocBLAS（または AMD 公式の `/opt/rocm/core-<版>`）がコードを持つ GPU で動作します。自分の GPU の `gfx` は `xestrata --check` で確認できます。

| GPU | gfx | Ubuntu 26.04 | Fedora 44・45 / Windows |
| --- | --- | :-: | :-: |
| RX 6800 / 6900 | `gfx1030` | ○ | ○ |
| RX 6700 | `gfx1031` | × | ○ |
| Ryzen 内蔵 GPU（RDNA2） | `gfx1035`, `gfx1036` | × | ○ |
| RX 7900 | `gfx1100` | ○ | ○ |
| RX 7800 / 7700 | `gfx1101` | ○ | ○ |
| RX 7600 | `gfx1102` | × | ○ |
| Ryzen 内蔵 GPU（780M など） | `gfx1103` | × | ○ |
| Ryzen AI 内蔵 GPU | `gfx1150` | × | ○ |
| Ryzen AI Max 内蔵 GPU | `gfx1151` | ○ | ○ |
| RX 9060 | `gfx1200` | ○ | ○ |
| RX 9070 | `gfx1201` | ○ | ○ |

- RX 6700 / RX 7600 では Fedora 44 / 45 または Podman（ROCm 10.1）を使ってください。
- RX 6600（`gfx1032`）、RX 6500 / 6400（`gfx1034`）、`gfx1152` / `gfx1153` は対象外です。

## モデルの選び方

**迷ったら `xestrata --setup` でそのまま Enter を押してください。**
複数 GPU 構成（2 枚以上で収容可能なとき）は **SC117 Swift**（`IQ3_S` / `IQ3_XXS`）を最優先し、通常構成では PC に収まる最初のモデルを次の順で勧めます。

| 優先順 | モデル | パラメーター | 目安 |
| --- | --- | --- | --- |
| 複数 GPU 最優先 | **SC117 Swift** | 125B（MoE） | 2 枚以上の GPU で収容可能なとき（`IQ3_S` → `IQ3_XXS`） |
| 1 | **Sync**（XS / S / M） | 125B（MoE） | RAM 24 GiB〜（例: VRAM 12 GB + RAM 64 GB で Sync-M） |
| 2 | **Qwen3.8-27B YASAKANI Loop QSA** | 27B（密・3 周ループ + QSA） | VRAM 12〜32 GB、RAM 8 GB 以上。画像入力・MTP・拒否除去既定 ON |
| 3 | **SenseNova-Loop-9B (QSA)** | 9B（密） | 画像入力対応。20 GB GPU で Q5_K_M |
| 4 | **Qwen3.5-2B** | 2B（密） | 小容量 GPU・CPU 専用環境向け |

ほかに Qwen4-35B-A3B、Inkling-2-Mini、Usuzumi-Inkling-2-Mini-A2.5B (v2)、ERNIE-5.5、GigaChat 4 37B-A4B、Edge0、Ornith-1.5、llm-jp-4.1、Qwen3.6-35B-A3B、Qwen3.5-9B/0.8B、GLM-5.3-Flash、手元の GGUF（`--gguf`）、およびテキストモデルなしの `image-only` モードを選べます。全モデルのスペック表は **[docs/MODELS.ja.md](docs/MODELS.ja.md)** を参照してください。

- **画像生成・編集・SVG（任意）**: Qwen-Image-2.1、Mage-Flow、MageTrail、HunyuanImage 3.0、MOSS-Image、Anima、P-H3-Image、Nemotron-Labs-Image-30B-A3B、Tools タブの **Unlimited-SVG**（[docs/IMAGE.ja.md](docs/IMAGE.ja.md)）。
- **翻訳（任意）**: PLaMo 3 Translate（2B / 0.8B / 8B、既定は RAM に応じて自動選択。[docs/TRANSLATE.ja.md](docs/TRANSLATE.ja.md)）。

## インストール

ディストリビューションごとのコマンド、初回セットアップ、常駐、更新、削除の完全な手順は **[docs/INSTALL.ja.md](docs/INSTALL.ja.md)** にあります。

1. **Linux（NVIDIA GPU なし：OBS リポジトリ）** — Intel Arc・AMD Radeon（RDNA2 以降）・CPU 向け。
   OBS（`home:MistVVKs:xestrata`）から自由ソフトウェア版 **`xestrata-free`**（Ubuntu 24.04 / 26.04 / 26.10、Debian 13、Fedora 44 / 45、openSUSE Leap 16.1 / Slowroll / Tumbleweed、Arch Linux の 10 系統）を入れます。GUI も使う場合は **`xestrata-gui`** を一緒に入れます（Ubuntu 24.04 / 26.04 / 26.10、Fedora 44 / 45、Arch Linux）。入れたあと `xestrata --setup` を実行します（[手順](docs/INSTALL.ja.md#1-linuxnvidia-gpu-なしobs)）。
1. **Linux（NVIDIA GPU あり・OBS 非対象ディストリビューション）** — **[Podman](docs/INSTALL.ja.md#podman)**（推奨）または [GitHub Releases](https://github.com/MistVVK/XeStrata/releases) の **`contrib-llvm` パッケージ**（Ubuntu 26.04、Fedora 44 / 45）を使います（[手順](docs/INSTALL.ja.md#2-linuxnvidia-gpu-ありobs-非対象ディストリビューション)）。
1. **Windows（7z）** — [GitHub Releases](https://github.com/MistVVK/XeStrata/releases) の `XeStrata-<版>-windows-x64.7z` を展開し、`xestrata.exe` を起動します（端末からは `xestrata-cli.exe`。[手順](docs/INSTALL.ja.md#3-windows7z)）。

ソースから `./setup.sh` で導入・ビルドする手順は [docs/BUILD.ja.md](docs/BUILD.ja.md#ソースから入れる) を参照してください。

## 使い方

- **ブラウザ**: `http://127.0.0.1:8095`（起動時に自動で開きます）。Chat / Images / Tools / Video / Translate / Monitor / About の 7 タブがあります。
- **端末チャット**: `xestrata chat`（`/think low` で思考量調整、`/image <パス>` で画像添付）。
- **OpenAI / Anthropic 互換 API**: ベース URL に `http://127.0.0.1:8095/v1` を指定します（API キー・モデル名は任意）。`/v1/responses`、`/v1/messages`、`/v1/images/generations`、`/v1/images/vectorize`、`/v1/videos`、`/v2/translate`、`/v1/lora/jobs`、`/v1/skills` を提供します。
- **外部端末からの接続**: `xestrata --host 0.0.0.0 --api-key <秘密文字列>` で LAN 内のスマートフォンや別 PC から接続できます。
- **常駐**: `systemctl --user enable --now xestrata` でログイン中バックグラウンド起動できます。

## 困ったとき

- **初回起動で PC が重くなる**: 23〜50 GB を RAM に読み込み、GPU カーネルを初回コンパイルしています。1〜3 分待っても改善しない場合は、より小さい量子化を選んでください。
- **ダウンロードが途中で止まった**: `xestrata` を再実行すると途中から再開します。
- **GPU が見つからない**: `xestrata --setup` で不足ドライバー・`render` グループを確認してください。NVIDIA GPU には `contrib-llvm` 版が必要です。
- **Ubuntu 26.04 カーネル 7.0.0 ABI 40 以降（Intel Arc）**: `drm/pagemap` 不具合により SVM が壊れることがあります。HWE カーネル（`linux-hwe-7.3`）、Fedora 44 / 45、または 7.0.0-38 以前を使ってください（コンテナでは回避できません）。
- **IGC 2.27〜2.30 / 古い compute-runtime（Intel GPU）**: `xestrata --setup` の案内に従い、Fedora 44 / 45・Podman・または HWE カーネル + Intel graphics PPA を使ってください。
- **さらに調べる**: [トラブルシューティング網羅表](docs/DETAILS.ja.md#困ったとき)・[画像のトラブル](docs/IMAGE.ja.md#困ったとき)・[LLM エージェント向け診断手順](docs/DIAGNOSE.ja.md)を参照してください。

## しくみ

XeStrata は **GPU・RAM・CPU・SSD で計算と記憶を分担** し、125B クラスの MoE モデルを 1 枚の GPU に収めます。

- **GPU**: 全トークン共通の注意・密計算と、よく使われる数千個のエキスパートを保持。
- **RAM / CPU**: 残りのエキスパートを保持し、未配置分を CPU（AVX2 / AVX-512）で計算するか PCIe 経由で GPU へ転送。
- **SSD**: 大容量埋め込み表を保持し、トークンごとに必要行だけを読み込み。
- **投機デコード（MTP / DFlash 2 / DSpark）**: 小さな助手が複数トークンを下書きし、本体が一括検証して品質を保ったまま高速化。
- **共通計算エンジン**: 2 つの LLM エンジン（Qwen3.8-Flash-Next 系・plain エンジン）と画像 DiT / VAE / 拡大モデルが、行列積・注意（XeFlash）・Walsh-Hadamard 変換・KV 圧縮・VRAM 予算管理を共有しています。

詳しくは [docs/DETAILS.ja.md](docs/DETAILS.ja.md) と [docs/XE.ja.md](docs/XE.ja.md) を参照してください。

## ドキュメント一覧

| 分類 | ドキュメント | 内容 |
| --- | --- | --- |
| 導入・モデル | [INSTALL](docs/INSTALL.ja.md) · [MODELS](docs/MODELS.ja.md) | 3 系統インストール手順、全モデル一覧とスペック |
| 機能ガイド | [IMAGE](docs/IMAGE.ja.md) · [LORA_TRAIN](docs/LORA_TRAIN.ja.md) · [TRANSLATE](docs/TRANSLATE.ja.md) · [LLAMA_SWAP](docs/LLAMA_SWAP.ja.md) | 画像・動画・SVG、LoRA 学習、翻訳、llama-swap 連携 |
| 高度な運用 | [MULTIGPU](docs/MULTIGPU.ja.md) · [BATCHING](docs/BATCHING.ja.md) · [KVA](docs/KVA.ja.md) · [DETAILS](docs/DETAILS.ja.md) | 複数 GPU、同時処理、長文近似、API・オプション・トラブル網羅 |
| 開発・計測 | [BUILD](docs/BUILD.ja.md) · [DEVTOOLS](docs/DEVTOOLS.ja.md) · [BENCH](docs/BENCH.ja.md) · [DIAGNOSE](docs/DIAGNOSE.ja.md) · [XE](docs/XE.ja.md) | ビルド・OBS/Podman パッケージ、開発ツール、ベンチマーク、診断、SYCL 実装詳細 |
| 貢献 | [CONTRIBUTING](CONTRIBUTING.ja.md) · [AGENTS.md](AGENTS.md) | 報告方法、プルリクエスト要件、開発規約 |

## ライセンスとクレジット

XeStrata は自由ソフトウェアです。MistVVK と XeStrata 貢献者の独自コードおよび結合著作物全体は
[GNU LGPL v3 以降](COPYING.LESSER)（`COPYING.LESSER` / `COPYING`）で配布します。
上流の [Strata](https://github.com/Niko1221/Strata) および ggml / llama.cpp 由来コード（MIT）や
`third_party/` 以下の部品（[third_party/main/README.md](third_party/main/README.md)）は元のライセンスを保持します。
GPU・CPU メーカーの計算ライブラリおよび OS ランタイムとのリンクに関する GPL 第 3 版第 7 条の追加許可は [NOTICE](NOTICE) に記載しています。
各モデルの重みにはそれぞれのライセンスが適用されます（[クレジットとライセンス](docs/DETAILS.ja.md#クレジットとライセンス)）。

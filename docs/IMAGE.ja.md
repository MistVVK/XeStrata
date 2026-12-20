<!--
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later
-->
# 画像・動画・道具（`xestrata-image`）

[English](IMAGE.md) | 日本語

XeStrata はテキストモデルと同じ PC・同じサーバー上で、画像の生成・編集・拡大・修復・マスク・背景除去・SVG ベクター化・動画処理を行います。
専用エンジン `xestrata-image` はテキストエンジンと同じ SYCL カーネルを共有し、Intel・AMD・NVIDIA の各 GPU で動作します。
テキストモデルを入れずに画像・道具・動画だけを使う **`image-only`** モードも選べます。

> **目次:** [対応モデル](#対応モデル) · [導入とオプション](#導入とオプション) · [Web UI・チャット・スキル](#web-uiチャットスキル) ·
> [API](#api) · [動画と 5 つの道具](#動画と-5-つの道具) · [LoRA（推論）](#lora推論) ·
> [GPU のメモリの分け合い](#gpu-のメモリの分け合い) · [困ったとき](#困ったとき) · [ライセンス](#ライセンス)

## 対応モデル

| `--images` | モデル | ステップ | 特徴 |
| --- | --- | ---: | --- |
| `qwen-image-turbo`（既定） | [Qwen-Image-2.1-Turbo](https://huggingface.co/unsloth/Qwen-Image-2.1-Turbo-GGUF) | 8 | 日常の生成・編集（参照 10 枚・透過対応） |
| `qwen-image-base` | [Qwen-Image-2.1](https://huggingface.co/unsloth/Qwen-Image-2.1-GGUF) | 40 | Turbo のベース版（約 5 倍の時間） |
| `mage-flow-turbo` | [Mage-Flow-Turbo](https://huggingface.co/Comfy-Org/Mage-Flow) | 4 | 最速の 4B モデル。小 RAM / 小 VRAM 向け |
| `mage-flow` / `mage-flow-base` | [Mage-Flow](https://huggingface.co/Comfy-Org/Mage-Flow) | 20 / 30（CFG） | 指示追従・文字描画を強化した版 / ベース版（編集は参照 3 枚まで） |
| `magetrail` | [MageTrail](https://huggingface.co/RicemanT/MageTrail) | 30（CFG） | Danbooru / e621 微調整イラスト向け（img2img・マスク対応、編集なし） |
| `hunyuan-image-3-distil` | [HunyuanImage 3.0 Instruct-Distil](https://huggingface.co/tencent/HunyuanImage-3.0-Instruct-Distil) | 8 | 80B MoE（w4a8 約 52.8 GB / int8 約 87.7 GB）。高精細・参照 3 枚・`image_size="auto"` 対応 |
| `moss-image-sft` / `base` / `sft-4-step` | [MOSS-Image](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT) | 50（CFG） / 4〜8 | 5B モデル。文字描画・枠配置（`layout`）・プロンプト拡張（`enhance`）・参照 4 枚編集対応 |
| `anima-base` / `aesthetic` / `turbo` / `2.9b` / `anima:<名>` | [Anima](https://huggingface.co/circlestone-labs/Anima) | 30（CFG） / 10 | 2B（2.9B）アニメ調モデル。`(語:強さ)` 強調・`models/anima/` 派生読込対応 |
| `p-h3-image` | **P-H3-Image**（PrunaAI P-Image-OSS pruned 20.15B） | 8 | 50 層 DiT + 36 層タイル化 ViT VAE。専用 Qwen3.5-9B 拡張（Mode C 既定 ON）、参照 8 枚・最大 8 MP（2912×2912）、内蔵スキル `p-h3-image` |
| `nemotron-labs-image-30b` | [Nemotron-Labs-Image-30B-A3B](https://huggingface.co/nvidia/Nemotron-Labs-Image-30B-A3B) | 自己回帰 | NVIDIA 30B-A3B Mamba-2/MoE + L24SQ デコーダ。**英語専用・生成専用**（編集/マスク/LoRA 非対応）、**非商用ライセンス**、内蔵スキル `nemotron-labs-image` |

- **`-uncensored`**: `qwen-image-turbo-uncensored`・`mage-flow-turbo-uncensored`・`moss-image-sft-uncensored` のように末尾に付けると、文の読み手（テキストエンコーダー）を非検閲版へ切り替えます（対話導入の既定は Mage-Flow-Turbo・Qwen-Image-2.1-Turbo・MOSS-Image の `-uncensored` 3 種）。
- **メモリと自動調整**: テキストモデルとは別に 8〜20 GB（HunyuanImage 3.0 は 52〜87 GB）の RAM を使います。RAM が不足すると setup がテキストエンコーダーや量子化（`Q8_0` → `Q6_K` → `Q4_K_M`、`int8` → `w4a8`）を自動で下げます（`--image-ssd-offload on` で下げずに SSD オフロード）。VRAM に収まらない層は RAM からストリーミングします。
- **画像の注意バックエンド**: Intel GPU は oneDNN、AMD GPU は AOTriton、NVIDIA GPU は cuDNN（導入時）を使い、未対応環境では XeStrata 独自カーネルへフォールバックします。

## 導入とオプション

```bash
# 例: 複数モデルをカンマ区切りで導入（先頭が既定）
xestrata --setup --images qwen-image-turbo:Q8_0,mage-flow-turbo,p-h3-image
# あとから追加（GUI の「Images ...」からも設定可能）
xestrata images --config ~/.config/xestrata/xestrata-<model>.json
# 画像を無効化
xestrata --setup --images no
```

### setup オプション

| オプション | 既定 | 意味 |
| --- | --- | --- |
| `--images <モデル一覧\|no>` | — | 導入する画像モデル（`:量子化` で個別指定可） |
| `--image-quant` | `Q8_0`（HunyuanImage 3.0 は `w4a8`） | Qwen-Image-2.1（`Q8_0`/`Q6_K`/`Q4_K_M`）・HunyuanImage 3.0（`w4a8`/`int8`）の量子化 |
| `--image-ssd-offload on\|off` | `off` | RAM 不足時に量子化を下げず SSD オフロード |
| `--image-dit-q8 auto\|on\|off` | `auto` | Mage-Flow / MOSS-Image / Anima の DiT 8 bit 化 |
| `--image-dit-keep on\|off` | `on` | Mage-Flow の非アクティブ側 DiT を RAM に保持 |
| `--image-gpu-policy auto\|keep\|shrink\|unload` | `auto` | 同一 GPU 利用時のテキストモデルの扱い |
| `--image-gpu auto\|same\|<PCI>` | `auto` | 画像処理を実行する GPU |
| `--image-lora-training` | `off` | LoRA 学習用のベースモデルも合わせて取得（[LORA_TRAIN](LORA_TRAIN.ja.md)） |

### 設定 JSON（`"images"`）の主な項目

| キー | 既定 | 意味 |
| --- | --- | --- |
| `max_n` / `max_side` | `16` / `2048` | 1 要求の最大枚数 / 最大一辺ピクセル数 |
| `budget_s` / `timeout_s` | `600` / `3600` | 推定処理時間上限 / 1 ジョブの最大待機秒数 |
| `silence_s` / `daemon_idle_s` | `900` / `1800` | 無応答ハング検知秒数 / アイドル終了秒数 |
| `reload` | `lazy` | `unload` 後のテキストモデル復帰タイミング（`lazy` / `eager`） |
| `crop_edit` / `lora_bake` | `true` / `true` | マスク領域の切り出し拡大編集 / LoRA の重み焼き込み |
| `lora_dir` | `<data>/models/loras` | LoRA 配置ディレクトリ（全モデル共有） |

## Web UI・チャット・スキル

- **Web UI**: `http://127.0.0.1:8095` の **Images**・**Tools**・**Video** タブから利用できます。2 枚以上の GPU がある環境ではタブ上から要求ごとに「作る GPU」を切り替えられます。
- **チャット連携**: チャットから `generate_image` / `edit_image` / 各種道具を呼び出せます。
- **スキル（`GET /v1/skills`）**: `p-h3-image`・`nemotron-labs-image`・`vectorize-image`・`hunyuan-image-3`・`moss-image`・`anima`・`booru`・`edit-image`・`lora-train` などの内蔵スキルをチャット内の `load_skill` や外部クライアントの `GET /v1/skills/<name>` から参照できます。

## API

vLLM-Omni / OpenAI 互換の画像・動画 API を提供します。認証はサーバー共通の `api_key` を使用します。

| エンドポイント | 用途 |
| --- | --- |
| `POST /v1/images/generations` | テキストからの画像生成（`model`, `prompt`, `size`, `n`, `steps`, `seed`, `loras`, `control`, `output_format`, `gpu`） |
| `POST /v1/images/edits` | 参照画像編集・img2img・マスク再描画（`image[]`, `mask`, `strength`, `crop_edit`） |
| `POST /v1/images/upscale` | 画像拡大（SeedVR2 7B / 7B sharp / 3B、RealESRGAN x4plus） |
| `POST /v1/images/segmentations` | テキスト指定によるマスク生成（SAM 3.1 / Florence-2） |
| `POST /v1/images/remove-background` | 背景除去（BiRefNet 7 バリアント） |
| `POST /v1/images/controls` | 構図制御マップ生成（深度・姿勢・HED・線画・M-LSD・法線・領域分割） |
| `POST /v1/images/vectorize` | ラスター画像から編集可能な SVG へ変換（**Unlimited-SVG**） |
| `POST /v1/videos` / `POST /v1/videos/sync` | 動画拡大（非同期ジョブ / 同期） |
| `POST /v1/videos/segmentations` | 動画内の物体追跡・セグメンテーション（SAM 3.1） |
| `GET /v1/skills` / `GET /v1/skills/<name>` | 内蔵スキル一覧・本文の取得 |

- 出力形式（`output_format`）は `png`（既定）・`jpeg`・`webp`・`jxl`（`cjxl` / `djxl` 導入時）に対応します。

## 動画と 5 つの道具

**Tools** タブには次の 5 つの道具があります（チャットや API からも利用可能）。

1. **拡大（Upscale）**: SeedVR2（7B / 7B sharp / 3B）と RealESRGAN x4plus。
1. **部分修復（Fix / ADetailer）**: YOLOv8 検出器（顔・手・人物）で領域を検出し、切り出して再描画。
1. **マスク（Mask / Segmentation）**: SAM 3.1（利用規約同意後に取得）または Florence-2 で言葉からマスクを生成。
1. **背景除去（Remove Background）**: BiRefNet（7 バリアント）。
1. **SVG ベクター化（Vectorize）**: **Unlimited-SVG**（MIT）で画像を編集可能な SVG コードへ変換。

**Video** タブでは SeedVR2 による動画拡大と SAM 3.1 による動画内物体の追跡が行えます。

## LoRA（推論）

- `.safetensors` ファイルを `lora_dir`（既定 `<data>/models/loras/`）に置くと、対象モデルごとに一覧表示されます。
- API の `loras`（最大 4 本）またはプロンプト内タグで適用します。素の LoRA・DoRA・LoKr に対応し、可能な層は DiT 重みへ自動焼き込み（`lora_bake: true`）して推論速度を落とさずに適用します。
- ブラウザや API からの LoRA 学習手順は **[docs/LORA_TRAIN.ja.md](LORA_TRAIN.ja.md)** を参照してください。

## GPU のメモリの分け合い

- **未使用・待機中の別 GPU（`SEPARATE_FREE`、`--image-gpu auto`）**: テキストモデルが使っていない単体 GPU に画像処理を割り当て、貸出制御なしでチャットと完全並列に実行します。2 枚目が弾性待機レプリカ（`ElasticPoolEngine`、`STANDBY_FREE` / `REPLICA_OPEN`）として動作している場合も、`CardLeaseManager` v2 がその待機子プロセスだけを安全に退避させて `xestrata-image` へ貸し出し（`REPLICA_LOANED`）、完了後に `STANDBY_FREE` へ戻すため、主テキストエンジン（`E0`）は一度も再起動せずに応答を続けられます。
- **補助キャッシュ用 GPU（`SEPARATE_HELPER`、`--split-roles auto-elastic`）**: 2 枚目がテキストモデルの検証済み補助キャッシュを担う場合、`CardLeaseManager` が世代照合付き `HELPER off`（内部目標 `<30 ms`）で閉じて画像を実行し（チャットは主 GPU＋CPU で継続）、最終返却から 2.0 秒後に再開を予約します。
- **同一 GPU または Split 段（`SHARED_STAGE`、`--image-gpu-policy`）**: テキストエンジンと排他実行します。トポロジー情報が欠落している場合や解放未確認の異常時は `Isolated` 閉鎖状態となり、再同期まで並列貸出を行いません。

| ポリシー | 動作 |
| --- | --- |
| `keep` | テキストモデルを維持し、台帳照合済みの空き VRAM＋再利用可能キャッシュに収まる層だけ載せて残りを RAM からストリーミング |
| `shrink` | 単体 GPU かつ `--vram-elastic` 有効時のみテキストモデルの VRAM を一時解放して終了後に復元（複数段の Split 構成や ROCm 7.x など返却非対応時は不使用） |
| `unload` | 復元可能な場合に会話を保存してテキストエンジンを停止し、次回の要求（`lazy`）または直後（`eager`）に復元（エキスパートは memfd / ページファイルに保持し高速復帰） |
| `auto`（既定） | 全層が収まれば `keep` → 単体 elastic で空けられれば `shrink` → 最低限入ればストリーミング `keep` → 収まらなければ `unload` |

## 困ったとき

| 症状・メッセージ | 原因と対処 |
| --- | --- |
| `images_not_set_up`（404） | 画像モデル未導入。`xestrata --setup --images <モデル>` を実行 |
| `this image needs at least X GiB of VRAM`（400） | VRAM 不足。解像度または参照画像枚数を下げる |
| `the VRAM budget ... is below the weights that always stay`（400） | HunyuanImage 3.0 の常駐重み（約 10 GB）が GPU に入り切らない |
| `the image engine did not start` / `ended` | `out_dir/xestrata-image.log` を確認。900 秒無応答でハング検知・自動再起動 |
| `faster with NVIDIA's ... cuDNN` | NVIDIA GPU で cuDNN 未導入（独自カーネルで動作中）。案内のコマンドで導入すると高速化 |
| `lora_rejected`（400） | 非対応形式・キー衝突。メッセージ内の対象キーを確認 |

## ライセンス

各モデルと補助ツールの重みには配布元のライセンスが適用されます（XeStrata はモデル重みを同梱せず、setup / サーバーが SHA-256 検証付きで取得します）。

- **Qwen-Image-2.1 / Fun ControlNet Union**: Qwen Research License（非自由・商用利用前に要確認）
- **Mage-Flow / MageTrail**: MIT（MageTrail の VAE は Apache-2.0 の FLUX.2-klein-4B Flux2 VAE）
- **HunyuanImage 3.0**: Tencent Hunyuan Community License Agreement（EU・英国・韓国対象外）
- **MOSS-Image / 4-step LoRA / 制御 LoRA**: Apache-2.0（編集 LoRA の ComfyUI 単一版は GPL-3.0 表記）
- **Anima**: CircleStone Labs 非商用ライセンス + NVIDIA Open Model License（非商用）
- **P-H3-Image**: PrunaAI 公開元のライセンス条件に従う
- **Nemotron-Labs-Image-30B-A3B**: **NVIDIA 非商用研究ライセンス**（商用不可・英語特化）
- **Unlimited-SVG / Florence-2 / BiRefNet / CLIP tokenizer**: MIT
- **SeedVR2 / Depth Anything V2 Small / DWPose / YOLOX-L / HED / M-LSD**: Apache-2.0
- **RealESRGAN x4plus**: BSD-3-Clause
- **YOLOv8 adetailer 検出器**: 配布元 Apache-2.0 / Ultralytics 学習物 AGPL-3.0 表記（両方を確認）
- **SAM 3.1**: Meta SAM License（非オープンソース・利用規約同意後に取得）
- **BAE（ScanNet）/ UniFormer（ADE20K）**: 配布元 MIT（ScanNet は非商用研究・教育限定）

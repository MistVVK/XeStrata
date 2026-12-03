<!--
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later
-->
# 画像の LoRA 学習

[English](LORA_TRAIN.md) | 日本語

XeStrata はブラウザ・チャット・API・CLI から画像モデル向けの LoRA / DoRA / LoKr を学習できます。
学習はサーバーの VRAM 帳簿（`serve/vram_ledger.py`）に参加し、チャットや画像生成の邪魔をせずに空き VRAM で伸縮・一時停止しながら進みます。

> **目次:** [対応モデル](#対応モデル) · [ブラウザからの作成と API](#ブラウザからの作成と-api) ·
> [保存形式と互換性](#保存形式と互換性) · [データセット・キャプション・ディスクキャッシュ](#データセットキャプションディスクキャッシュ) ·
> [VRAM の予算と譲り合い](#vram-の予算と譲り合い)

## 対応モデル

次の 4 系統のベースモデル（および蒸留版への適用）に対応します。学習用ベース重みは `xestrata --setup --images <モデル> --image-lora-training`（または GUI の同じ項目）で取得します。

| モデル | 学習用ベース | VAE | テキストエンコーダー | 対象線形層数 |
| --- | --- | --- | --- | ---: |
| **Mage-Flow** | `mage-flow`（RL・12 ブロック） | Mage-VAE（32ch・1/8） | Qwen3-VL-4B | 168（12 × 14） |
| **MageTrail** | `magetrail`（12 ブロック、低ランク変調除く） | FLUX.2-klein-4B VAE | Qwen3-VL-4B | 144（12 × 12） |
| **MOSS-Image** | `moss-image-sft`（42 ブロック、`layers.22` 除く） | FLUX.2 系（32ch・1/8） | Qwen3.5-9B | 246（41 × 6） |
| **Qwen-Image-2.1** | `qwen-image-base`（F16・32 ブロック） | Qwen-Image-2.1 VAE（16ch・1/8） | Qwen3-VL-8B | 224（32 × 7） |

- 蒸留モデル（Qwen-Image-2.1 Turbo / Mage-Flow Turbo / MOSS-Image 4-step / Anima Turbo）を指定した場合は自動的に対応するベースモデルで学習し、生成した LoRA は蒸留モデルにもそのまま適用できます。
- 既定の対象は DiT ブロック内の線形層です（入出力射影・共有変調・テキストエンコーダーは対象外）。

## ブラウザからの作成と API

1. **Images タブの「LoRA を学習…」**、またはチャットで「LoRA を作りたい」と伝える（内蔵スキル `lora-train` → 道具 `train_lora`）と作成パネルが開きます。
1. **画像追加と設定**: 画像（最大 200 枚・1 枚 32 MiB・計 2 GiB）を追加し、種別（`character` / `style` / `other`）・名前・トリガー語（既存概念と衝突しない短い造語を推奨）・対象モデルを選びます。
1. **自動キャプション**: ビジョン対応チャットモデルでキャプションを自動生成し（`tools/image/lora_caption.py`）、画面上で修正します。
1. **学習と版比較**: ジョブは `<data>/lora-jobs/<id>/` で「前処理 → 学習 → 同一 seed 見本生成 → 版の選択」を順番に実行します（同時実行は 1 件）。選んだ版を `models/loras/` へ登録すると即座に生成へ使えます。
1. **再開と追加学習**: 正常終了時は最適化器・乱数状態を含む `state.bin` を保存するため、最大ステップを増やして追加学習を続けられます。サーバー再起動で中断したジョブも未完了段から再開できます。

### 主な学習パラメータと API

- **既定の目安**: 解像度上限は `512` / `768` / `1024`（既定 `1024`）、`rank` は 1〜256（既定 16、`alpha = rank`）、`caption_dropout` 既定 `0`。Qwen-Image-2.1 のキャラ学習では 8〜15 層・1500 ステップが既定です（絵柄ごと強く移す場合は全層を選択）。
- **API エンドポイント**: `GET /v1/lora/models`（学習可能ベース一覧）、`POST /v1/lora/jobs`・`GET /v1/lora/jobs/<id>`（作成・状態取得）、`POST .../images`・`PUT .../captions`・`POST .../caption`（画像・キャプション操作）、`POST .../start`・`cancel`・`resume`・`register`・`DELETE .../versions/<step>`（実行制御と登録）。

## 保存形式と互換性

1 アダプター = 1 `.safetensors` ファイルで、`diffusion_model.<対象名>.<役割>` の dot 形式（F32）で保存します。

| 方式 | キー構成 | 補足 |
| --- | --- | --- |
| **LoRA** | `lora_A.weight`, `lora_B.weight`, `alpha` | デルタは `(alpha / rank) * B @ A`。既定は `alpha = rank` |
| **DoRA** | LoRA の 3 本 + `dora_scale` (`[out]`) | PEFT 互換の行ノルム正規化（`eps = 1.1920929e-07`）。FP16 ベース専用 |
| **LoKr** | `lokr_w1`, `lokr_w2_a`, `lokr_w2_b`, `alpha` | sd-scripts 互換の因子分解形のみ出力（full matrix・Tucker 核は出力しない） |

- **Qwen-Image-2.1 の MLP**: `diffusers` 互換のため `img_mlp.gate_layer` と `img_mlp.proj` に分割して保存します（MOSS-Image は束ねた `proj.ffn_up_gate`）。
- **外部読み込み互換**: `diffusers` の Qwen-Image 経路は dot 形式の `.alpha` を無視するため、互換性を保つ場合は `alpha = rank` で学習します。sd-scripts の `lora_unet_` 形式の外部ファイルも推論側で読み込めます。

## データセット・キャプション・ディスクキャッシュ

- **比率バケット**: 入力画像を 16 ピクセル単位（`SIZE_STEP = 16`）のアスペクト比バケットへ自動分類します。
- **latent と文埋め込みのディスク・キャッシュ**: 前処理（`mf_pre.py` / `mf_pre_export.py`）で VAE 潜在とテキストエンコーダー埋め込みをディスクへキャッシュし、学習本体では VAE とテキストエンコーダーを VRAM に載せずに高速に反復します。再開時もキャッシュが揃っていれば前処理をスキップします。
- **キャプション方針**: トリガー語を先頭に置き、変えたい要素（背景・ポーズ・服装）を具体的に記述し、固定したい要素（キャラ固有の特徴）はトリガー語に委ねます。

## VRAM の予算と譲り合い

学習ジョブは **サーバー内で最も低い優先度** で動作します。

- **動的予算制御**: `serve/train_budget.py` が空き VRAM と実測帯域から予算（MiB）を計算し、制御ファイル（`--vram-budget` / `--vram-control`）経由で学習器へ渡します。
- **チャット・画像生成の優先**: チャット中は空き VRAM だけで縮小実行し、画像生成ジョブが来るとステップ境界で縮小または一時停止して画像生成を先に通します。GPU が空くと自動的に予算を広げて再開します。

<!--
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later
-->
# 複数 GPU での実行

[English](MULTIGPU.md) | 日本語

1 台の PC に載せた 2 枚以上の GPU を組み合わせてモデルを動かします。Intel・AMD・NVIDIA の異種 GPU 混在にも対応します（NVIDIA を含む場合は `contrib-llvm` ビルド）。
2 枚以上の GPU で収容可能な構成では、`xestrata --setup` は初回おすすめとして **SC117 Swift**（`IQ3_S` / `IQ3_XXS`）を最優先します。

> **目次:** [使い分け](#使い分け) · [層の分割と補助キャッシュ](#層の分割と補助キャッシュ) · [レプリカと split serving](#レプリカと-split-serving) · [パイプライン実行と制限](#パイプライン実行と制限)

## 使い分け

| 方式 | 設定 | 向いている用途 |
| --- | --- | --- |
| **層の分割（Layer Split）** | `--gpus 1,2` / `--layer-split auto` | 1 枚に入り切らないモデルのエキスパートを複数 GPU に載せ、CPU オフロードを減らす |
| **補助エキスパートキャッシュ（Helper）** | `--split-roles helper` / `--expert-cache-device1` | 2 枚目を画像生成と共有しつつ、空き時間に未配置エキスパートだけ計算する |
| **レプリカ（Replicas）** | 設定 JSON `"replicas": N` | 1 枚に収まるモデルを複数 GPU で独立起動し、同時要求を並列処理する |
| **Split Serving** | 設定 JSON `"split_serve": true` | 1 枚目で prefill、別 GPU で decode を担当し、長文読み込み中でも応答を止めない |

## 層の分割と補助キャッシュ

```bash
xestrata --setup --gpus 1,2                    # 分割点は自動決定（--layer-split auto）
xestrata --setup --gpus 1,2 --layer-split 36   # 層 36 から 2 枚目へ手動分割
xestrata --gpu 1                               # 保存した分割を残したまま今回だけ 1 枚で起動
```

- **GPU 番号**: 0 番が主 GPU（`XESTRATA_GPU_PCI` / `--gpu`）、残りは単体 GPU・大容量・高計算ユニット順に採番されます（CPU 内蔵 GPU は明示指定時のみ使用）。ログ上の `CUDA0` / `CUDA1` 表記はメーカーを問わずこの連番を指します。
- **自動分割（`--layer-split auto`）**: 各 GPU の VRAM 帯域・空き VRAM・PCIe 転送速度・CPU RAM 帯域を事前計測し、1 ウィンドウ時間が最短になる分割点と GPU 順（`--split-order auto`）を選びます。2 枚構成では補助キャッシュ（Helper）や 1 枚単独とも比較し、5% 以上速い場合（`XESTRATA_SPLIT_GAIN_PCT`）だけ 2 枚目を使います。
- **GPU 間の受け渡し**: prefill チャンクは既定 8 分割パイプライン（`XESTRATA_HANDOFF_PIPE=2..16`、`0` で無効）で PCIe 転送を重ね、共有ホストメモリ登録（`XESTRATA_TP2_PEER=0` で無効）で余分なホストコピーを省きます。
- **plain エンジン**: Qwen3.6-35B-A3B・Ornith-1.5 等も共通の層分割・補助キャッシュを持ちます（既定は空きメモリ比率分割、`XESTRATA_SPLIT_ROLE=split|helper` で役割固定可）。
- **画像用 GPU との併用**: `--image-gpu auto` で 2 枚目を画像用に選んだ場合、テキストモデルは 2 枚目を補助キャッシュとしてのみ使い、画像ジョブの間だけ数十 ms で解放します（[IMAGE](IMAGE.ja.md#gpu-のメモリの分け合い)）。

### 主なエンジンオプション・環境変数

| オプション / 変数 | 意味 |
| --- | --- |
| `--layer-split auto\|K[,K2..]` | 自動分割、または 2 枚目以降の開始層番号を指定（例: 4 枚で `24,36,42`） |
| `--split-device D[,D2..]` | 各段に割り当てる GPU 番号または PCI アドレス |
| `--split-order auto\|as-given` | 2 枚目以降の配置順を自動最適化するか指定順を保つか |
| `--split-skip-if-fits` | 1 枚目に全プロファイルが収まる場合は分割を省略（既定 `auto`） |
| `--batch-groups G\|auto` | `--batch N` と併用し、スロットを G 組に分けて段間で並列化（[BATCHING](BATCHING.ja.md)） |
| `XESTRATA_DECODE_TIMING=1` | `GPU-reach wait` と層あたり CPU エキスパート数をログ出力 |

## レプリカと split serving

- **レプリカ（`"replicas"`）**: モデルが 1 枚に収まる場合、各 GPU に独立したエンジンを起動して同時リクエストを並列処理します。1 要求単独の速度を落とさずにスループットを増やせます。
- **Split Serving（`"split_serve"`）**: prefill 専用 GPU と decode 専用 GPU を分離し、KV / GDN 状態を転送して応答します。長いプロンプトの読み込み中に別リクエストの decode が止まるのを防ぎます。

## パイプライン実行と制限

- **`--pipeline-windows 2`**: 1 つの会話でも、後段 GPU が現ウィンドウを検証する間に前段 GPU が次ウィンドウを先行計算します。
- **会話保存ファイル**: `--conversation-save` のファイルは同じ分割点のエンジンでのみ読み込めます。
- **Windows 複数 GPU**: 非ローカルメモリの予算分割・アトミック確保・CPU 内蔵 GPU のティア抑止を自動で行います。
- **補助キャッシュの制約**: BF16 エキスパートを持つモデルや Inkling-2-Mini では `--expert-cache-device1..3` は使用できません。

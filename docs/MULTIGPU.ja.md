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
| **自動マルチ GPU** | `--gpus auto` | GGUF・plain・`.mix` 構成で利用可能な単体 GPU のトポロジーを自動選択する |
| **テンソル並列（TP）** | `--tp auto\|2\|4` | 同種・同一バックエンドの P2P 対応 2/4 枚 GPU で各層の計算と重みを並列分割する |
| **層の分割（Layer Split）** | `--gpus 1,2` / `--layer-split auto` | 1 枚に入り切らないモデルのエキスパートを複数 GPU に載せ、CPU オフロードを減らす |
| **補助エキスパートキャッシュ（Helper）** | `--split-roles auto-elastic\|helper` / `--expert-cache-device1` / `--mix-helper-device` | 2 枚目を画像生成と共有しつつ、空き時間に未配置エキスパートだけ計算する |
| **弾性待機プール・レプリカ** | `--orchestration auto\|throughput` / `"replicas": N` | 1 枚に収まるモデルで同時要求が重なった時だけ待機 GPU へ自動並列拡張する |
| **Split Serving** | 設定 JSON `"split_serve": true` | 1 枚目で prefill、別 GPU で decode を担当し、長文読み込み中でも応答を止めない |

## 層の分割と補助キャッシュ

```bash
xestrata --setup --gpus auto                   # 単体 GPU 群からトポロジーを自動選択
xestrata --setup --gpus 1,2                    # 分割点は自動決定（--layer-split auto）
xestrata --setup --gpus 1,2 --layer-split 36   # 層 36 から 2 枚目へ手動分割
xestrata --gpu 1                               # 保存した分割を残したまま今回だけ 1 枚で起動
```

- **優先順位**: `XESTRATA_LAYER_SPLIT=off` は setup・server・エンジン CLI のすべてで最上位の単体強制スイッチとして働き、元設定を書き換えずに分割・Helper・remote 指定を一括抑止します。`--gpu` と `--gpus` の同時指定はエラーになります。
- **GPU 番号**: 0 番が主 GPU（`XESTRATA_GPU_PCI` / `--gpu`）、残りは単体 GPU・大容量・高計算ユニット順に採番されます（CPU 内蔵 GPU は `XESTRATA_REMOTE_IGPU` または明示指定時のみ補助候補となり、Layer Split の段には使いません）。ログ上の `CUDA0` / `CUDA1` 表記はメーカーを問わずこの連番を指します。
- **自動編成（`--layer-split auto`）**: `TopologyProbe` v2 が各 GPU の VRAM 帯域・空き VRAM・PCIe H2D/D2H 帯域・P2P 可否・CPU RAM 帯域・補助 GPU 往復時間（`<data>/topology-probe.json` に保存）を計測し、`choose_execution_plan` が GGUF・plain・`.mix`（MIX2）共通で単体・ネイティブ SYCL TP=2/4（同種 P2P）・Helper・非対称 Layer Split から最短方式を選びます。1 枚に収まる場合も、prefill ピースパイプライン（Case 1）、弾性待機レプリカ・`--batch-groups auto`（Case 2）、`--pipeline-windows auto` 重畳（Case 3）、非同期 prefill や待機 GPU での画像共存（Case 4）を自動で活用します。
- **ネイティブ SYCL テンソル並列（`--tp auto|off|2|4`）**: Attention（Q/K/V/O）・GDN・Dense FFN・MoE エキスパート（EP-TP）を 2 枚または 4 枚へ並列分割し、FP32/BF16 集団 AllReduce（`XESTRATA_TP_CODEC=auto|fp32|bf16`）とロックステップのコミット合意で整合性を保ちます。`--tp auto` は同一バックエンド P2P かつ VRAM・アライメント・予測速度向上ゲートを満たす環境でのみ有効化され、異種 GPU 混在では明示指定しない限り自動 TP を選びません。
- **役割制約（`--split-roles`）**: `any` は全候補を評価、`helper` は Split を禁止、`auto-elastic` は画像共存時に弾性 Helper を優先しつつ主 GPU に全層 dense＋KV が入らない場合は安全な Split へ昇格します。
- **GPU 間の受け渡し**: prefill チャンクは既定 8 分割パイプライン（`XESTRATA_HANDOFF_PIPE=2..16`、`0` で無効）で転送を重ねます。`XESTRATA_P2P=0`・`XESTRATA_TP2_PEER=0`・`XESTRATA_SHARED_PINNED=0` で直接 P2P・peer 登録・共有 pinned staging を個別に無効化できます。`XESTRATA_HANDOFF_BF16=1`（Split 境界 BF16）および `XESTRATA_REMOTE_FP16=1` / `XESTRATA_REMOTE_REDUCE=1`（Helper FP16・Helper 内縮約）で転送量を削減できます。
- **plain・`.mix` エンジン**: Qwen3.6-35B-A3B・Ornith-1.5・Dense / Loop 系 plain モデルおよび Qwen4-35B-A3B `.mix` も共通の役割選択、`MixHelperGpu`、非対称層分割、世代照合付き `HELPER` 制御に対応します。
- **画像用 GPU との併用**: `--image-gpu auto` で 2 枚目を画像用に選んだ場合、サーバーは `XESTRATA_TOPO_GEN` を含む 8 キー `INFO` 行を検証した上で `HELPER off/on topo_gen=G req_seq=Q` により数十 ms で貸出・復帰します（[IMAGE](IMAGE.ja.md#gpu-のメモリの分け合い)）。解放未確認や通信異常時は安全側で `Isolated` 閉鎖へ遷移し再同期まで貸出を止めます。

### 主なエンジンオプション・環境変数

| オプション / 変数 | 意味 |
| --- | --- |
| `--gpus auto\|D1,D2[,..]` | 利用可能な単体 GPU 群を自動選択、または段順の GPU 番号列を明示指定 |
| `--tp auto\|off\|2\|4` | ネイティブ SYCL テンソル並列度（`auto` は検証済み同種 P2P GPU で自動有効化） |
| `--layer-split auto\|K[,K2..]` | 自動分割、または 2 枚目以降の開始層番号を指定（例: 4 枚で `24,36,42`） |
| `--pipeline-windows auto\|0\|1\|2` | 検証ウィンドウの段間重畳（`auto` は分割段で利得がある場合に `2` を選択） |
| `--orchestration auto\|latency\|throughput\|off` | サーバー層の自動マルチ GPU 編成方針（弾性待機プール・画像共存制御） |
| `--split-device D[,D2..]` | 各段に割り当てる GPU 番号または PCI アドレス |
| `--split-order auto\|as-given` | 2 枚目以降の配置順を自動最適化するか指定順を保つか |
| `--split-roles any\|helper\|auto-elastic` | `--layer-split auto` の役割方針（画像併用時はサーバーが `auto-elastic` を付与） |
| `--split-skip-if-fits` | 1 枚目に全プロファイルが収まる場合は分割を省略（既定 `auto`） |
| `--mix-helper-device D` | `.mix` の `MixHelperGpu` に割り当てる GPU 番号または PCI アドレス |
| `--batch-groups G\|auto` | `--batch N` と併用し、スロットを G 組に分けて段間で並列化（[BATCHING](BATCHING.ja.md)） |
| `XESTRATA_LAYER_SPLIT=off` | すべての入口で分割・Helper・remote を抑止して主 GPU 単体で実行 |
| `XESTRATA_TP_CODEC=auto\|fp32\|bf16` | ネイティブ SYCL TP の AllReduce 転送精度 |
| `XESTRATA_MULTI_COMPUTE_GAIN_PCT` | 弾性待機レプリカを起動する最小 ETA 改善率（%、既定 `8`） |
| `XESTRATA_PREFILL_LAMBDA` | `choose_execution_plan` の prefill / decode 評価重み比率 |
| `XESTRATA_TOPO_GEN=G` | `INFO` と `HELPER` 往復で照合する単調増加のトポロジー世代番号 |
| `XESTRATA_P2P=0` / `XESTRATA_TP2_PEER=0` / `XESTRATA_SHARED_PINNED=0` | 直接 P2P・peer 登録・共有 pinned staging を個別に無効化 |
| `XESTRATA_HANDOFF_BF16=1` / `XESTRATA_REMOTE_FP16=1` | Split 境界 BF16 転送 / Helper IEEE FP16 転送を有効化 |
| `XESTRATA_TOPOLOGY_PROBE=fresh` | `<data>/topology-probe.json` のキャッシュを無視して再計測 |
| `XESTRATA_DECODE_TIMING=1` | `GPU-reach wait` と層あたり CPU エキスパート数をログ出力 |

## レプリカと split serving

- **弾性待機プール（`--orchestration auto|throughput`）**: モデルが主 GPU 1 枚に収まる構成（`topo_role=alone`）で別の単体 GPU が空いている場合、`ElasticPoolEngine` は単発応答の遅延を主 GPU（`E0`）に固定しつつ、同時要求が重なり ETA 改善率が `XESTRATA_MULTI_COMPUTE_GAIN_PCT` を超えた時だけ待機 GPU に並列レプリカを起動します。画像生成が待機 GPU を必要とした場合も、`CardLeaseManager` v2 が待機レプリカだけを安全に退避し、`E0` の再起動ゼロで画像を実行します。
- **レプリカ（`"replicas"`）**: 各 GPU に固定で独立したエンジンを起動し、同時リクエストを並列処理します。1 要求単独の速度を落とさずにスループットを増やせます。
- **Split Serving（`"split_serve"`）**: prefill 専用 GPU と decode 専用 GPU を分離し、KV / GDN 状態を転送して応答します。長いプロンプトの読み込み中に別リクエストの decode が止まるのを防ぎます。

## パイプライン実行と制限

- **`--pipeline-windows auto|2`**: 1 つの会話でも、後段 GPU が現ウィンドウを検証する間に前段 GPU が次ウィンドウを先行計算します。`auto` は分割段で利得が見込める場合に `2` を選択し、非有限 logit を検出した場合はコミット前に単体パスへ安全に巻き戻します。
- **会話保存ファイル**: `--conversation-save` のファイルは同じ分割点のエンジンでのみ読み込めます。
- **Windows 複数 GPU**: 非ローカルメモリの予算分割・アトミック確保・CPU 内蔵 GPU のティア抑止を自動で行います。
- **補助キャッシュの制約**: BF16 エキスパートを持つモデルは `--expert-cache-device1..3` を拒否します。旧形式バイナリや解放確認に失敗したカードは `Isolated` 状態になり、再同期まで並列貸出を行いません。

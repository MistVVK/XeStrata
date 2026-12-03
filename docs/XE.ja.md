<!--
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later
-->
# SYCL 計算エンジンと実行時設計（XE）

[English](XE.md) | 日本語

XeStrata の SYCL バックエンド（Intel Level Zero・AMD HIP・NVIDIA CUDA）のアーキテクチャ、実行時契約、CPU / PCIe 分担、視覚エンコーダー、検証構成をまとめています。

> **目次:** [共通計算エンジン](#共通計算エンジン) · [実行時の契約と再現性](#実行時の契約と再現性) ·
> [未配置エキスパートの CPU / PCIe 分担](#未配置エキスパートの-cpu--pcie-分担) · [視覚エンコーダー](#視覚エンコーダー) ·
> [混合量子化テンソル（IQ2_XS 例）](#混合量子化テンソルiq2_xs-例) · [検証とテスト構成](#検証とテスト構成)

## 共通計算エンジン

すべてのテキストモデル（Qwen3.8-Flash-Next 系・plain エンジン）と画像モデル（DiT / VAE / テキストエンコーダー / 拡大器）は、1 組の共通 SYCL / CPU 部品の上で動きます。

| 領域 | 共通部品 | 概要 |
| --- | --- | --- |
| **密行列積** | `src/prefill/gemm.cpp`、`mma_gemm` | `free` は Intel 独自カーネル / AMD rocBLAS、`contrib-llvm` は oneMKL / rocBLAS / cuBLAS（oneMath 経由）と独自カーネルを形状ごとに自動選択 |
| **量子化積** | `iq_mmq`、`i8_gemm`、`s_gemv` / `s2_gemv` | XMX / WMMA / Tensor Core をデバイス報告の行列拡張から自動選択し、未搭載 GPU は DP4a へフォールバック |
| **注意・KV** | `flash_attn`（XeFlash）、`kv_q8` / `kv_q4` / `kv_stream` | 圧縮 KV（i4r / i6r / int8）を復号しながら計算。画像は Intel oneDNN / AMD AOTriton / NVIDIA cuDNN（または独自カーネル） |
| **行演算・前処理** | `dit_rows.hpp`、`rms_norm_rows`、`qk_norm_rope.hpp` | レジスタ完結の Walsh-Hadamard 変換、QK norm + RoPE、活性化量子化 |
| **CPU 経路** | `src/kernels/cpu/`（AVX2 / AVX-VNNI / AVX-512） | CPUID 判定で AVX-512（F/BW/VL/VNNI/VBMI）へ自動切替。非 AVX-512 開発機では Intel SDE（`-icx`）で検証 |
| **保護機能** | `--spill-scan`、GPU フェイルセーフ | レジスタスピル検査とハング検知を 3 社 GPU 共通で提供 |

## 実行時の契約と再現性

- **既定の高速経路と揺れ**: 起動時に形状ごとの密行列積（oneMath 対 独自カーネル）やウィンドウ長（`--spec-window auto`）、短い prefill の CPU/GPU 比率を実測して選ぶため、最後の数ビットの丸め差で greedy 出力が分岐することがあります。
- **ビット再現が必要な比較（A/A 検証等）**: `XESTRATA_NO_BLAS=1`（密行列積を独自カーネルに固定）、`--spec-window min-p --spec-min-p 0` と `--suffix-draft 0`（ウィンドウ長固定）、および `XESTRATA_EXACT=1`（エキスパート行を CPU/GPU 共通の固定小数点和で計算。1K prefill 約 7%・decode 約 3% 減速のため opt-in）を組み合わせます。
- **小容量 GPU での VRAM 予約**: 既定予約は VRAM の 1/32（700〜768 MiB）。小容量 GPU で 256 トークンの prefill チャンク用スロットが不足する場合は下限 300 MiB（`--vram-reserve-mib` 未満には下げない）まで自動調整し、それでも不足なら必要量を明示して停止します。
- **READY 前のページ移行待ち（Linux）**: モデル読み込み直後のメモリ圧縮によるページ移動が収まるまで `/proc/vmstat` の `pgmigrate_success` を最大 30 秒監視します（`XESTRATA_SETTLE_S=0` で無効化）。

## 未配置エキスパートの CPU / PCIe 分担

VRAM キャッシュにないエキスパートは、起動時の実測（CPU プール 1 個時間・PCIe 転送 `fetch_blobs` 時間・VRAM 計算時間・ホストメモリ帯域）に基づき、CPU と PCIe の遅い方が最短になる配分を自動計算します。

- **メモリ帯域競合の考慮**: CPU 計算と PCIe DMA が同じホストメモリ帯域を奪い合う比率をモデル化し、CPU 単独より 10% 以上速い見積もりの場合のみ PCIe へ回します。
- **実行時補正**: decode 中の実測 CPU 時間が初期見積もりと 15% 以上ずれた場合、512 / 1,024 / 2,048 回目のタイミングで最大 3 回まで自動再調整します（`XESTRATA_PCIE_SPLIT_REFINE=0` で無効化）。
- **Level Zero のホスト USM 選択**: PCIe 直接読み取りが必要な場合のみエキスパート領域をホスト USM へ移行します（`XESTRATA_ARENA_HOST_USM=0|1` で固定可能）。

## 視覚エンコーダー

テキストモデルと画像エンジンで共通の視覚エンコーダー `xestrata-vision`（`src/core/vision.cpp`）を使用します。

- **優先順**: GPU エンコーダー（PCI アドレス指定）→ CPU エンコーダー（int8 量子化 + AVX2 / AVX-VNNI / AVX-512 VNNI、`XESTRATA_VISION_CPU_I8=0` で BF16）。
- **フェイルセーフ**: 視覚エンコーダーが起動失敗・途中終了してもテキスト応答は継続し、`/v1/status` の `vision.error` に理由を記録します。

## 混合量子化テンソル（IQ2_XS 例）

`IQ2_XS` 配布物は単一型ではなく 12 種類の格納形式が混在します（`IQ2_XS` 型テンソル自体は含まれません）。

| テンソル役割 | 格納形式の例 |
| --- | --- |
| ルーティングエキスパート gate / up | `IQ2_S`（34 層）・`IQ2_XXS`（11 層）・`IQ1_M`（3 層） |
| ルーティングエキスパート down | `Q2_0`（全 48 層） |
| 密重み・共有エキスパート | `IQ3_S`・`IQ4_XS`・`IQ4_NL`・`Q6_K`・`Q8_0`・`Q2_0` |
| 埋め込み・出力ヘッド / PLE n-gram | `IQ4_XS` / `IQ4_NL` |
| HC・ルーター・SSM・インデクサー / ノルム | `BF16` / `F32`（PLE 畳み込み `F16`） |

## 検証とテスト構成

- **CTest（`ctest -j$(nproc) -LE slow` / 全実行）**: `xestrata-device --selftest`、`elementwise_parity`、`s_gemv*`、`s2_gemv*`、`rope_parity`、`router_top10_parity`、`bf16_gemv_parity`、`quantize_act_parity`、`qsa_parity`、`kv_q8/q4/stream_parity`、`gdn_parity`、`gr_parity`、`cvec_parity`、`shared_expert_parity`、`sampler_parity`、`gguf_reader_test`、`suffix_drafter_test`、`controller_test`、`conv_cache_test` 等。
- **モデル依存プローブ**: `native_expert_parity`、`iq_parity`、`qsa_prompt_attn_parity`、`ple_parity` は実モデルシャードやフィクスチャを使って手動実行します。
- **小容量・非 XMX 検証**: `XESTRATA_VRAM_LIMIT_MIB=8192 XESTRATA_MAX_ALLOC_MIB=4096 XESTRATA_NO_XMX=1` で小容量・非行列エンジン経路を再現検証します。
- **Python / GUI テスト**: `python -m unittest`（`serve/`・`tools/`）、`dotnet test launcher/Tests`、`python tools/launcher_i18n.py`。

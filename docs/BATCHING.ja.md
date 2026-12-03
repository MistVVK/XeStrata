<!--
SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
-->
# 同時処理（バッチスロット）

[English](BATCHING.md) | 日本語

`"parallel"`（エンジンの `--batch N` / `--slots N`）は、最大 N 個の会話を同時に開いたまままとめて decode する機能です。
密な重み・共有エキスパート・出力ヘッド・共通エキスパートを 1 回のウィンドウで共有するため、複数クライアントの待ち時間を減らせます。

既定は `"auto"`（1 つずつ）です。スロット用セッションはエキスパートキャッシュから VRAM を確保するため、1 人利用時の速度を守る目的で自動有効化はしません。

## 有効化とオプション

```json
"parallel": "auto"   // 既定: 1 つずつ（スロットなし）
"parallel": 2        // 2 スロットで起動（xestrata --setup --parallel 2 でも同じ）
"parallel": 1        // 1 つずつに固定
```

| オプション / 環境変数 | 意味 |
| --- | --- |
| `--batch N` / `--slots N`（2〜16） | 最大 N 会話を同時 decode（9 以上は `--wide-window` 16 行を自動使用、VRAM 上限に合わせて自動縮小） |
| `--batch-groups G\|auto` | 層分割時にスロットを G 組に分けて段間で並列化（[MULTIGPU](MULTIGPU.ja.md)） |
| `--batch-mtp` / `--no-batch-mtp` | `--mtp` 有効時は既定 ON。各スロットが MTP 下書き 1 つを同時検証（`XESTRATA_BATCH_MTP=0` で無効） |
| `XESTRATA_PIPED_MTP=N` | opt-in。`--batch-groups` 2 以上で組の流れ作業を保ったまま各スロットの下書きを最大 N 個検証（推奨 `=1`） |
| `XESTRATA_PIPE_ADAPT_EVERY=N` | opt-in。パイプライン組でも N ウィンドウごとにエキスパートキャッシュを適応入れ替え |
| `XESTRATA_BATCH_DECODE_SHARE` | prefill チャンク間に割り当てる decode 時間の比率（既定 `0.5`） |
| `XESTRATA_PARALLEL_SOLO=0` | 残り 1 スロットになった際の単独経路（MTP フル検証）への復帰を無効化 |

- 実効スロット数は起動ログの `INFO batch_slots=N` と `GET /v1/status` の `concurrency.serving` で確認できます。
- 1 スロットあたり 32K 文脈・int8 KV で約 0.6 GB の VRAM を使用します（`--kv-resident N` 指定時はピン留め RAM を使用）。

## 動作の仕組み

- **1 要求のみ**: 通常の単独経路（MTP 投機デコード）で最速実行します。
- **2 要求目以降の到着**: 1 要求目をプロンプトキャッシュから再読み取りなしでスロットへ移行し、2 要求目と並列 decode します（`--prompt-cache 0` では再読み込みが発生）。
- **チャンク間インターリーブと譲り合い**: 新規 prefill のチャンク間で既存スロットを decode し、半分以下の短いプロンプトが待機している場合は `BYIELD` で長い prefill を一時中断して短い要求を先に通します（1 要求最大 2 回）。
- **スロットキャッシュ**: 完了済みスロットはセッションとチェックポイントを保持し、同じ会話や `prompt_cache_key` を持つ後続ターンを再利用します。
- **キャッシュ適応**: バッチ実行中も `--adapt-every`（既定 4）ごとにホットエキスパートを VRAM へ入れ替えます。決定論的な比較が必要な場合は `--adapt-every 1000000` で固定します。
- **plain エンジン**: Qwen3.6-35B-A3B・Ornith-1.5 等でも同じ `--batch` プロトコル（`BGEN` / `BSTOP` / `BYIELD`）で動作します。

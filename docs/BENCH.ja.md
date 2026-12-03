<!--
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later
-->
# 速さの測り方

[English](BENCH.md) | 日本語

XeStrata は共通のベンチマーク実装（`tools/bench_core.py`）で、テキスト 3 種類（generate / serve / 通常使用）と画像生成を計測します。利用者の計測と開発機の計測で同じプロンプト・設定を使うため、そのまま比較できます。

## xestrata --bench

導入済みモデルの速度と基本帯域（RAM・PCIe・SSD）を計測し、データフォルダの `records/bench-<日時>/` に出力します（外部送信はしません）。

```bash
xestrata --bench                                  # 標準計測（約 40 分）
xestrata --bench-verbose                          # 段階・カーネル別時間、GPU 負荷/温度、出力指紋を追加
xestrata --bench --bench-rounds 3                 # 反復回数（既定 2）
xestrata --bench --bench-temperature 1.0          # serve・通常使用の温度（既定 0.7）
xestrata --bench --model IQ2_XS                   # IQ3_XXS 以外のモデル（例: --model IQ1_M --family coder）
xestrata --bench --original-strata v0.2.23        # 指定タグの upstream Strata と交互比較
```

| 計測種別 | 方式 | 測るもの |
| --- | --- | --- |
| `generate` | `xestrata-engine` 単発起動（1K / 32K / 64K、256 トークン、greedy） | カーネルと投機デコードの純粋速度 |
| `serve` | `xestrata-engine --serve` で 4 ターン対話 | サーバー出力ループとチェックポイント復帰時間 |
| 通常使用 | `serve/server.py` の `/v1/chat/completions`（日本語・英語 5 ターン + エージェント 7 ステップ） | テンプレート・思考・ツール呼び出しを含む実運用速度 |
| 画像生成 | `"images"` 設定時に 1024×1024・8 ステップ・seed 42 を計測 | サンプリング時間・VAE 時間・合計時間 |

- 実行中は稼働中のサーバーを事前に止める必要があります。出力の `summary.md` が報告用の要約です。
- `--original-strata` は NVIDIA（公式配布物）・AMD（HIP ソースビルド）・Intel（Podman コンテナ）で upstream エンジンを用意し交互計測します（`free` ビルドでは非自由な NVIDIA / Intel 比較はスキップ）。

## xestrata --bench-original-compat

upstream Strata 互換のベンチマーク（`tools/strata_bench.py`）をそのまま実行し、upstream コミュニティの記録と比較できます。

```bash
xestrata --setup --bench-original-compat --long --clients 4
xestrata --setup --bench-original-compat --compare <前回結果フォルダ>
```

- 所要時間はモデル読み込み後 3〜10 分。結果は個人情報を伏せて `records/<日付>-community-<GPU>-<モデル>/` に保存されます。

## upstream 追従とリリースの計測

- **upstream 追従**: `.claude/skills/upstream-sync/scripts/` の `bench_generate.py`・`bench_serve.py`・`bench_usage.py`・`ab_pair.py` で B70 / RTX 4070 / RX 9060 XT を交互計測し、`judge.py` で回帰判定します（prefill 1% 未満、その他 5% 未満の劣化を許容上限）。
- **リリース表**: `.claude/skills/release/scripts/bench.sh` でモデル別の 1K〜64K（および 262K）と最新 upstream 比較表を作成します。

## Served PPL の一致ゲート（`tools/served_ppl_check.py`）

稼働中のサーバー（`POST /v1/completions`、`echo=true`・`prompt_logprobs`）に対してコーパスを送り、基準 JSON または基準サーバーとの **Served PPL 相対誤差**（既定 1.0% 以内）、**mean KL**、**top-1 一致率**、および **32-token block-bootstrap 95% 信頼区間**を検証します（超過・BOS 不一致・トークン整列失敗時は終了コード 1）。

```bash
python3 tools/served_ppl_check.py --base http://127.0.0.1:8095 --corpus wt2=corpus.txt --out ref.json
python3 tools/served_ppl_check.py --base http://127.0.0.1:8096 --corpus wt2=corpus.txt --ref-json ref.json --tol-pct 1.0
```

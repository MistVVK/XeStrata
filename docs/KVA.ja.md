<!--
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later
-->
# KVA: 長文 prefill の後半層近似（opt-in）

[English](KVA.md) | 日本語

**KVA** は長いプロンプトの prefill で、前半層を厳密計算し、後半層では状態（GDN 再帰状態・畳み込み履歴・QSA の KV ページ・インデクサーキー）のみを更新して出力射影と MoE 計算・転送を省く近似手法です。末尾トークンは全層を厳密に計算し、decode は通常どおり全層で実行します。

出力が変わり得る近似のため **既定はオフ** です。`XESTRATA_KVA=1` で有効になります（層 36〜47 を近似し、末尾 2,048 トークンを厳密計算）。

## 適用条件

次のすべてを満たす prefill にのみ適用されます（適用されない場合は 1 行ログを出力します）。

- モデルが Qwen3.8-Flash-Next（48 層・512 エキスパート）。他モデルは研究用の `XESTRATA_KVA_ANY_MODEL=1` でのみ許可。
- 単一 GPU（層分割なし）かつ `--batch` スロット未使用。
- 会話の位置 0 からの読み取り（2 ターン目以降の差分読み取りは厳密計算）、画像なし。
- 読み取り長が `XESTRATA_KVA_MIN_PROMPT`（既定 4,096）以上、かつ `suffix + 64` より長い。

- チャンク単位で末尾より前のチャンクのみ近似します（`XESTRATA_PREFILL_LAYER_MAJOR=1` と併用不可）。
- **MTP（投機デコード）**: 近似チャンクでは境界層の残差から MTP の KV を生成します。本体モデルが全トークンを検証するため、影響は下書き的中率（速度）のみで品質は変わりません。
- **会話キャッシュ**: 2 ターン目以降は近似済みセルを保持したまま新規トークンだけを厳密計算します。

## 環境変数

| 環境変数 | 既定 | 意味 |
| --- | --- | --- |
| `XESTRATA_KVA` | オフ | `1` で有効化（層 36〜、末尾 2,048） |
| `XESTRATA_KVA_SPLIT` | `36` | 近似開始層（0 始まり） |
| `XESTRATA_KVA_SUFFIX` | `2048` | 厳密計算する末尾トークン数 |
| `XESTRATA_KVA_MIN_PROMPT` | `4096` | 適用する最小プロンプト長 |
| `XESTRATA_KVA_SKIP` | `state` | `moe` にすると注意出力を残差へ加算し MoE のみ省略 |
| `XESTRATA_KVA_ONLY` | `all` | `gdn` または `qsa` の層のみ近似 |
| `XESTRATA_KVA_MODE` | `identity` | `identity` または `oracle` |
| `XESTRATA_KVA_ANY_MODEL` | オフ | `1` で対象外モデルにも警告付きで適用（研究用） |
| `XESTRATA_KVA_CAPTURE` / `XESTRATA_KVA_ORACLE` | — | 研究用: 真の残差 `L<層>.bin` の書き出し / 読み込み先ディレクトリ（`*_FP32=1` で FP32） |

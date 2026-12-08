<!--
SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
-->
# モデルの一覧と選び方

[English](MODELS.md) | 日本語

`xestrata --setup` が扱うすべてのモデルと、自動推薦の決まり・必要メモリの目安をまとめています。
**迷ったら `xestrata --setup` の質問でそのまま Enter を押してください。**

## 自動推薦の優先順と尋ね方

1. **複数 GPU 構成（2 枚以上で収容可能なとき）**: **SC117 Swift**（`IQ3_S` → `IQ3_XXS`）を最優先します。
1. **通常の構成**: PC に収まる最初の系統を、次の順で勧めます（Hugging Face が 401 を返す系統は自動スキップします）。
   1. **Sync**（XS / S / M）
   1. **Qwen3.8-27B YASAKANI Loop QSA**（`qwen38-yasakani-loop-qsa`）
   1. **SenseNova-Loop-9B (QSA)**
   1. **Qwen3.5-2B**（GPU なし・CPU のみでも動作）
1. **手動選択専用（初回自動推薦には含めない）**: Signal-2-Flash-Next、ERNIE-5.5、GigaChat 4 37B-A4B、Edge0、Usuzumi-Inkling-2-Mini-A2.5B (v2)、Suzume-1Bv0（Original / SFT）。

- **3 種バッジ**: モデル一覧は **`[画像入力対応]`** / **`[テキスト専用]`** / **`[画像生成専用・LLMなし]`** で機能を表示します。テキストモデルを入れずに画像・動画・道具だけを使う **`image-only`** も選べます。
- **既定 ON の拡張**: 適用可能なモデルでは、QSA・Loop・LLKV・拒否の方向の除去（`--refusal-removal`）・Twindex（`.twx`）自動チューニングがいずれも既定で有効になります。すでに非検閲済みのモデルでは 4 層ガードが `cvec` の二重適用を防ぎます。
- **量子化サイズの選び方**: モデル → 版 → 配布元 → サイズの順に尋ねます。GSQ-RCO 系は収まれば `IQ3_S`、次に `IQ3_XXS`、それ以外は収まるうち最高品質を選びます（Ryzen AI Max + RAM 80 GB 以上では `UD-IQ4_XS`）。
- **追加導入と手元 GGUF**: 別のモデルの追加も `xestrata --setup` で行います。手元の GGUF は `xestrata --setup --gguf <ファイル> --name <名前>` で登録できます（[DETAILS](DETAILS.ja.md#手元の-gguf-と省-ram-モード)）。

## Qwen3.8-Flash-Next（125B MoE）

エキスパートは RAM に置き、GPU・CPU・SSD で分担します（[しくみ](../README.ja.md#しくみ)）。ダウンロードと RAM の単位は GB（Sync のみ GiB）。

| 系統 | サイズ | ダウンロード | RAM 目安 | 特徴 |
| --- | --- | ---: | ---: | --- |
| 元のモデル / Swift 1.5 | **Q2_0** | 66 GB | 48 GB | 最速・高品質 |
| 元のモデル / Swift 1.5 | **IQ2_XS** | 68 GB | 48 GB | Q2_0 に近い速度でやや高品質 |
| 元のモデル / Swift 1.5 | **IQ3_XXS** | 76 GB | 60 GB | バランス良好・非常に高品質 |
| 元のモデル / Swift 1.5 | **IQ3_S** | 84 GB | 62 GB | 元モデル同等品質 |
| Coder | **IQ1_M** | 58 GB | 32 GB | コード特化・高速（コード外は弱め） |
| Signal-2（Gyro） | **S** | 59.5 GB | 36 GB（合計 38 GB） | 手動選択専用・画像入力対応（TQK6/7） |
| Sync | **Sync-XS / S / M** | 58 / 62 / 68 GB | 24 / 32 / 48 GiB | `bih3` 混合ビットパック。通常推薦 1 位 |
| Gyro | **Gyro-S / M / L** | 58 / 92 / 108 GB | 36 / 43 / 59 GB | RAM 不足分を VRAM で補完 |
| Gyro-Coder | **Coder / Coder-L** | 76 / 84 GB | 26 / 35 GB | コード特化の Gyro 量子化 |
| Unsloth | **UD-Q2_0〜UD-Q3_K_XL** | 71〜90 GB | 48 GB | Dynamic v3.1。RAM 61〜80 GB 未満で減速 |
| Unsloth | **UD-IQ4_XS** | 94 GB | 48 GB | RAM 84 GB 未満で減速。IQ3_S より高品質 |
| Unsloth（実験的） | **UD-Q4_K_XL〜Q8_0** | 111〜188 GB | 48〜136 GB | 大容量 RAM 向け |
| AtomicChat | **AD-4.27bpw / AD-5.00bpw** | 94 / 110 GB | 61 GB | IQ3_S 相当の速度・品質（AD-3.84bpw は非対応） |

- **主な配布元**: [ISTA-DASLab（元モデル / Coder）](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF)、[UkisAI（Swift 1.5）](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF)、[hiruhiru2005 / sync-strata（Sync）](https://huggingface.co/sync-strata/Sync-M)、[agentionai（Signal-2 / Gyro）](https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF)、[Unsloth](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF)、[AtomicChat](https://huggingface.co/AtomicChat/Qwen3.8-Flash-Next-GGUF)。
- **非検閲済み版**: [SC117（Swift 1.5 / 元モデル）](https://huggingface.co/SC117/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF)・[huihui-ai](https://huggingface.co/huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated-GGUF) は重みに非検閲が反映済みのため、`cvec` は自動で抑止されます。
- **自動取得される補助ファイル**: 非検閲未済の系統では [MistVVK/Qwen3.8-Flash-Next-Refusal-Removal](https://huggingface.co/MistVVK/Qwen3.8-Flash-Next-Refusal-Removal)（`cvec`）と [MistVVK/Qwen3.8-Flash-Next-Twindex](https://huggingface.co/MistVVK/Qwen3.8-Flash-Next-Twindex)（`.twx`）を SHA-256 検証付きで自動取得します。

## Qwen3.8-27B（通常・QSA・Looped・Looped + QSA）

Qwen の 27B 密モデル（64 層: GatedDeltaNet 48 層 + 全注意 16 層、256K 文脈、**`[画像入力対応]`**、Apache-2.0）。
`xestrata --setup` の `qwen3.8-27b` 配下で **4 配布元**（YASAKANI `.yskn` / IQR-V4 `.rad` v2 / Unsloth GGUF / ConceptCountry GGUF）× **4 系統**（`original` / `qsa` / `loop` / `loop-qsa`）を選べ、同じベース重みを共有します。**YASAKANI Loop QSA** が通常推薦 2 位です。

| 系統 | 構成 | 追加ファイル | 特徴 |
| --- | --- | --- | --- |
| **original** | 通常の 64 層密モデル | なし | ベースライン（MTP / DFlash 2 下書き対応） |
| **qsa** | 全注意 16 層に QSA を適用 | `qsa-indexers.safetensors`（約 210 MB） | 長文 prefill / decode を高速化 |
| **loop** | 核の 16 層（24..39）を 3 周実行 | `ckpt_200.safetensors` + `model-mtp.safetensors` | Looped-Qwen3.8-27B アダプター + 較正済み MTP |
| **loop-qsa** | Looped（3 周）+ QSA 併用（既定） | 上の両方 | pass 独立の KV / GDN / QSA 状態 + Twindex `.twx` |

- 全系統で MTP・Twindex `.twx`（[MistVVK/Qwen3.8-27B-QSA-Twindex](https://huggingface.co/MistVVK/Qwen3.8-27B-QSA-Twindex)）・拒否除去 `cvec`（[MistVVK/Qwen3.8-27B-Refusal-Removal](https://huggingface.co/MistVVK/Qwen3.8-27B-Refusal-Removal)、既定スケール `:1.3`）が有効になります。
- 直接エンジンを指定する場合は `--qsa-indexer`、`--loop-ckpt`、`--loop-passes <1|2|3>`、`--mtp-safetensors`、`XESTRATA_QSA_MODE=all|pre_loop|off` を使います。Looped モードは KV が約 +50% 増え、長文で収まらない場合は `--kv-resident auto` でストリーミングします。

## Inkling-2-Mini

Thinking Machines の 1.8B 稼働モデル（128 エキスパート、3 周ループ、混合注意、**`[画像入力対応]`**）。
5 配布元を選べ、いずれも **QSA**・**Twindex `.twx`**（[MistVVK/Inkling-2-Mini-QSA-Twindex](https://huggingface.co/MistVVK/Inkling-2-Mini-QSA-Twindex)）・拒否除去 `cvec`（[MistVVK/Inkling-2-Mini-Refusal-Removal](https://huggingface.co/MistVVK/Inkling-2-Mini-Refusal-Removal)）が既定 ON です。

| 配布元 | 形式・大きさ | 特徴 |
| --- | --- | --- |
| **[IQR-V4](https://huggingface.co/StillDeadcode/inkling-2-mini-iq4r-v4)** | `.rad` v2（14.43 GiB） | トークナイザ・テンプレート・Vision を単一ファイルに収録 |
| **[YASAKANI](https://huggingface.co/yasakani-dev/Inkling-2-Mini-YASAKANI-quality)** | `.yskn` v2 | トレリス量子化 + Vision + `mtp_d4` 投機 + QSA |
| **[Unsloth](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)** | GGUF（`UD-Q4_K_XL` 等） | `dspark` 下書き + `mmproj` 画像入力 |
| **[ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF)** | GSQ-RCO GGUF | `dspark` 下書き + `mmproj` 画像入力 |
| **[公式 `.strata`](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata)** | `SQ-20`（22.5 GiB〜） / `SQ-15`（17.9 GiB〜） / `SQ-10`（14.3 GiB〜） | NVFP4 / MXFP8・4〜5 bit・2〜3 bit パック |

## そのほかの主要モデル

| モデル | パラメーター | RAM / VRAM 目安 | 特徴・備考 |
| --- | --- | --- | --- |
| **SenseNova-Loop-9B (QSA)** | 9B（密・32 層 × 56 通過） | VRAM 20 GB で Q5_K_M | **`[画像入力対応]`**・512K 文脈・Apache-2.0。通常推薦 3 位。公式 QSA GGUF + Twindex `.twx` |
| **Qwen4-35B-A3B** | 35B（稼働 3B・40 層・256 エキスパート） | RAM 16〜48 GB（MIX1 `.mix`: 4〜16 GB VRAM ハイブリッド〜32 GB 全常駐 / `UD-Q4_K_XL` で 30 GB） | **`[画像入力対応]`**・256K 文脈・Apache-2.0（`qwen4exp`: PLE + GDN + QSA + HC）。[MIX1 `.mix`](https://huggingface.co/MistVVK/Qwen4-35B-A3B-MIX1)（`mix-xs` 10.4 GiB / `mix-s` 12.4 GiB / `mix-m` 15.2 GiB は `PLE-IQ4_NL`、`mix-l` 18.9 GiB / `mix-xl` 27.0 GiB は `PLE-Q8_0` を自動ペアリング）・[Unsloth GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)・[AtomicChat AD GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-GGUF)（`Quality` / `v2` 含む）+ 専用 MTP / DFly2-KV + [Twindex `.twx`](https://huggingface.co/MistVVK/Qwen4-35B-A3B-Twindex) + 拒否除去 `cvec`（[MistVVK/Qwen4-35B-A3B-Refusal-Removal](https://huggingface.co/MistVVK/Qwen4-35B-A3B-Refusal-Removal)、SC117 `P3` Rank-2 split・L8–L33・既定スケール `:1.0`）+ [Loop アダプター](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata)（`--loop`、MTP 有効/無効は起動時計測と実行時ガードで自動調整） |
| **Usuzumi-Inkling-2-Mini-A2.5B (v2)** | MoE（CED-MoE） | 8 GB RAM + VRAM | 手動選択専用・Apache-2.0・**`[画像入力対応]`**。`CED θ=0.22` + Coda-Preserving LLKV + QSA v3 既定 ON（非検閲済みのため `cvec` 非適用） |
| **ERNIE-5.5** | MoE | NVMe 3 階層ストリーミング対応 | 手動選択専用。Maya-XS/S/M（Maya-GGUF + DSpark）・IndrasMirror（10 分割非検閲 GGUF）・公式 MXFP4 safetensors |
| **Edge0** | 145B / 120B（Latent MoE） | ディスク 86〜105 GB | 手動選択専用（`--family edge0 --agree-edge0`）。**`[画像入力対応]`** + 拒否除去 `cvec` 既定 ON |
| **GigaChat 4 37B-A4B** | 37B（稼働 4B） | RAM 24〜77 GB | 手動選択専用。GDN + MLA/DSA 混在・1M 文脈・MTP 対応（個人非商用ライセンス） |
| **Ornith-1.5** | 35B（稼働 3B） | RAM 21〜80 GB | **`[画像入力対応]`**。小 RAM PC 向け |
| **llm-jp-4.1** | 32B（稼働 3B） | RAM 30〜73 GB | 日本語・英語向け思考モデル |
| **Qwen3.6-35B-A3B** | 35B（稼働 3B） | RAM 31〜46 GB | **`[画像入力対応]`**。小 RAM PC 向け思考モデル |
| **Qwen3.5-9B** | 9B（密） | RAM 8 GB + VRAM 8〜20 GB | **`[画像入力対応]`**。全重みを GPU 常駐 |
| **Qwen3.5-2B / 0.8B** | 2B / 0.8B（密） | RAM 4〜8 GB / VRAM 2〜6 GB | **`[画像入力対応]`**（CPU 専用時はテキスト限定）。通常推薦 4 位 |
| **Suzume-1Bv0 / Suzume-1Bv0-SFT** | 1.2B（密・18 層） | VRAM 約 3 GB | 手動選択専用・**`[テキスト専用]`**・MIT。[Suzume-1Bv0](https://huggingface.co/summerAIO/Suzume-1Bv0) / [Suzume-1Bv0-SFT](https://huggingface.co/summerAIO/Suzume-1Bv0-SFT) の公式 BF16 safetensors を直接読込。Reservoir 12 層 + SWA-512 6 層 + CausalSDAMemory + TokenBinding、日英バイリンガル、推奨サンプリング（`no_repeat_ngram_size=3` 含む）既定適用 |
| **GLM-5.3-Flash** | 320B（稼働 18B） | RAM + VRAM 101〜165 GB | 大容量 RAM PC 向け思考モデル |

## 画像・動画・翻訳モデル

- **画像生成・編集・SVG**: Qwen-Image-2.1、Mage-Flow、MageTrail、HunyuanImage 3.0、MOSS-Image、Anima、P-H3-Image（Mode C 既定 ON）、Nemotron-Labs-Image-30B-A3B（英語特化・NVIDIA 非商用）、Tools タブの **Unlimited-SVG**（MIT）。詳細は [IMAGE.ja.md](IMAGE.ja.md)。
- **翻訳**: PLaMo 3 Translate（2B / 0.8B / 8B）。詳細は [TRANSLATE.ja.md](TRANSLATE.ja.md)。
- **ライセンス**: 各モデルには配布元のライセンスが適用されます（[DETAILS のクレジット](DETAILS.ja.md#クレジットとライセンス)・[NOTICE](../NOTICE)）。

<!--
SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
-->
# モデルの一覧と選び方

この文書は [README の「モデルの選び方」](../README.ja.md#モデルの選び方)を補う一覧です。
`xestrata --setup` は、この中から PC に合うものを尋ねます。**迷ったら Enter を押してください。**

## 初回の勧めと尋ね方

初回の勧めは、複数 GPU 構成（GPU が 2 枚以上で収容可能なとき）では **SC117 Swift**（`IQ3_S` / `IQ3_XXS`）を最優先し、通常の構成ではこの PC で動く最初のものを次の順で選びます（`setup.py` の `FIRST_CHOICE`）。Hugging Face が 401 を返す系統は飛ばして次に進みます。

1. Sync（XS、S、M）
1. Qwen3.8-27B YASAKANI Loop QSA（`qwen38-yasakani-loop-qsa`）
1. SenseNova-Loop-9B（QSA）
1. Qwen3.5-2B（GPU のない PC では CPU だけでも動く）

Signal-2-Flash-Next、ERNIE-5.5、GigaChat 4 37B-A4B、Edge0、Usuzumi-Inkling-2-Mini-A2.5B (v2) は手動選択専用で、初回の勧め（`FIRST_CHOICE`）には入りません。

モデル一覧のバッジは **`[画像入力対応]`** / **`[テキスト専用]`** / **`[画像生成専用・LLMなし]`** の 3 種に統一しています（文章のモデルを入れずに画像生成・道具・動画だけを使う **`image-only`** モードも選べます）。
適用可能なモデルでは、別付けのオプション（QSA・Loop・LLKV・拒否の方向の除去 `--refusal-removal`・Twindex `.twx` 自動調整）がいずれも既定で有効になります。すでに非検閲済みのモデルでは、4 層ガードにより拒否除去 `cvec` の二重適用を自動で防ぎます。

setup はモデル、版、量子化（ファイルを作った人）、大きさの順に尋ねます。
大きさは品質で選びます。GSQ-RCO の版は IQ3_S が入ればそれを、次に IQ3_XXS、どちらも入らなければ
入るうちで品質の高いものを選びます。Ryzen AI Max で RAM が 80 GB 以上なら UD-IQ4_XS です。
[尋ね方の決まり](DETAILS.ja.md#setup-の尋ね方と勧め方)、
RAM が足りないときの[省 RAM モード](DETAILS.ja.md#ram-がモデルより少ないとき省-ram-モード)もあります。

あとから別のモデルを足すときも `xestrata --setup` を実行します。手元の GGUF は
`xestrata --setup --gguf <ファイル> --name <名前>` で入れられます
（[DETAILS](DETAILS.ja.md#手元の-gguf-から入れる--gguf)）。

## Qwen3.8-Flash-Next の版と大きさ

同じモデルをどれだけ圧縮するかの違いです。ダウンロードと RAM の単位は GB（Sync だけ GiB）。

| 版 | 大きさ | ダウンロード | RAM の目安 | 速さと品質 |
| --- | --- | ---: | ---: | --- |
| 元のモデル、Swift 1.5 | **Q2_0** | 66 GB | 48 GB | いちばん速い。品質は良い |
| 元のモデル、Swift 1.5 | **IQ2_XS** | 68 GB | 48 GB | Q2_0 に近い速さで、少し良い |
| 元のモデル、Swift 1.5 | **IQ3_XXS** | 76 GB | 60 GB | 遅め。とても良い |
| 元のモデル、Swift 1.5 | **IQ3_S** | 84 GB | 62 GB | 遅い。元のモデルと同等 |
| Coder | **IQ1_M** | 58 GB | 32 GB | 速い。コードでは良く、ほかは弱い |
| Signal-2（Gyro） | **S** | 59.5 GB | 36 GB（RAM と VRAM で 38 GB） | 48 層 × 512 エキスパートの調整版。TQK6 / TQK7 |
| Sync | **Sync-XS** | 58 GB | 24 GiB | bih3 の混合ビットの pack |
| Sync | **Sync-S** | 62 GB | 32 GiB、VRAM 12 GiB 以上 | bih3 の混合ビットの pack |
| Sync | **Sync-M** | 68 GB | 48 GiB | bih3 の混合ビットの pack |
| Gyro | **Gyro-S** | 58 GB | 36 GB（RAM と VRAM で 38 GB） | 遅い。2〜3 ビットの大きさより低い |
| Gyro | **Gyro-M** | 92 GB | 43 GB（RAM と VRAM で 45 GB） | 遅い。IQ3_XXS くらい |
| Gyro | **Gyro-L** | 108 GB | 59 GB（RAM と VRAM で 61 GB） | Gyro-M より遅い。Gyro の中でいちばん良い |
| Gyro-Coder | **Gyro-Coder-L** | 84 GB | 35 GB（RAM と VRAM で 37 GB） | Gyro-M より遅い。コードでは良く、ほかは弱い |
| Gyro-Coder | **Gyro-Coder** | 76 GB | 26 GB（RAM と VRAM で 28 GB） | Gyro-M くらいの速さ。Gyro-Coder-L より低い |
| Unsloth | **UD-Q2_0**、**UD-IQ2_XS**、**UD-Q2_K_XL**、**UD-IQ3_XXS**、**UD-Q3_K_XL** | 71〜90 GB | 48 GB | Unsloth Dynamic v3.1 の 2〜3 ビット。RAM が約 61〜80 GB より少ないと遅い |
| Unsloth | **UD-IQ4_XS** | 94 GB | 48 GB | RAM が約 84 GB より少ないと遅い。IQ3_S より良い |
| Unsloth（実験的） | **UD-Q4_K_XL** | 111 GB | 48 GB | RAM 64 GB の PC では遅い。さらに良い |
| Unsloth（実験的） | **UD-Q5_K_XL**、**UD-Q6_K_XL**、**Q8_0** | 158〜188 GB | 108〜136 GB | RAM の多い PC 向け。Q8_0 が元のモデルにいちばん近い |
| AtomicChat | **AD-4.27bpw**、**AD-5.00bpw** | 94・110 GB | 61 GB | IQ3_S と同じくらいの速さと品質 |

- **元のモデル**: Qwen の [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) を、
  ISTA-DASLab が[圧縮](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF)したものです。
- **[Swift 1.5](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF)**: UkisAI による調整版です。
  答える前の思考が短く、答えが早く出ます。品質はほぼ同じです。
- **[Coder](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF)**: ISTA-DASLab によるコード向けの版です。
  エキスパートが半分なので、コード以外や英語以外の言語では弱くなります。
- **[Signal-2](https://huggingface.co/agentionai/Signal-2-Flash-Next-Gyro-GGUF)**: agentionai の調整版を Gyro 形式で
  量子化したものです。画像も読みます。動作時は RAM 36 GB（RAM と VRAM で 38 GB）で、手動選択専用です。
- **Sync**: hiruhiru2005 の [Sync-XS](https://huggingface.co/hiru2005/Sync-XS)、[Sync-S](https://huggingface.co/hiru2005/Sync-S)、
  [Sync-M](https://huggingface.co/sync-strata/Sync-M) の pack です。[共通部品](https://huggingface.co/hiru2005/Sync-shared)は
  一度だけ取得し、画像を読む場合は元のモデルの画像読み手も取得します。通常の初回おすすめ 1 位です。
- **[Gyro](https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF)** と
  **[Gyro-Coder](https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-Coder-GGUF)**: agentionai による量子化です。
  RAM が足りなければ VRAM が補います（括弧の中は RAM と VRAM の合計）。
- **[Unsloth](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF)**: 元のモデルの 2〜8 ビットの版です。
  RAM に入りきらないエキスパートは、答えている間に SSD から読みます。
  UD-Q4_K_XL より大きなものは実験的で、XeStrata では動かしていません。
- **[huihui-ai](https://huggingface.co/huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated-GGUF)**、
  **[SC117](https://huggingface.co/SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF)**、
  [SC117 の Swift 1.5 版](https://huggingface.co/SC117/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF)は、
  重みから拒否の方向を取り除いた版です（SC117 Swift は複数 GPU 構成の最優先おすすめ）。非検閲済みのため拒否除去 `cvec` は自動で抑止されます。
- **[AtomicChat](https://huggingface.co/AtomicChat/Qwen3.8-Flash-Next-GGUF)**: n-gram の表が 5 ビット
  （AD-4.27bpw）か 8 ビット（AD-5.00bpw）です。AD-3.84bpw はカーネルにない形式（MXFP4）なので入れられません。

非検閲未済の各系統（Sync・元のモデル・Swift 1.5・Coder・Signal-2・Unsloth・Gyro・AtomicChat）では、拒否の方向の除去ベクトル（[MistVVK/Qwen3.8-Flash-Next-Refusal-Removal](https://huggingface.co/MistVVK/Qwen3.8-Flash-Next-Refusal-Removal)）が既定で自動取得・適用されます。また QSA インデクサ向けの Twindex `.twx`（[MistVVK/Qwen3.8-Flash-Next-Twindex](https://huggingface.co/MistVVK/Qwen3.8-Flash-Next-Twindex)）も自動取得され、起動時の自動チューニング（既定 ON）で使われます。
モデルのエキスパート（[しくみ](../README.ja.md#しくみ)）はすべて RAM に置きます。
版ごとの詳しい説明は [DETAILS](DETAILS.ja.md#モデルの選び方) にあります。

## Inkling-2-Mini

Thinking Machines の 1.8B 稼働の言語モデルです。128 のエキスパート、3 周のループ、混合注意を使います。
**`[画像入力対応]`**（IQR-V4 `.rad` の同梱ビジョンタワー、YASAKANI `.yskn` v2 のビジョンタワー、または `mmproj` 経由）に対応します。

ベース系統として次の 5 配布元を選べます。いずれの系統でも **QSA**・**Twindex `.twx`**（[MistVVK/Inkling-2-Mini-QSA-Twindex](https://huggingface.co/MistVVK/Inkling-2-Mini-QSA-Twindex)）・拒否の方向の除去ベクトル（[MistVVK/Inkling-2-Mini-Refusal-Removal](https://huggingface.co/MistVVK/Inkling-2-Mini-Refusal-Removal)）が既定で有効になります（旧 SC117 `.strata` / `FIT-GGUF` ファミリーは廃止し、後方互換エイリアスでベース＋拒否除去 `cvec` へ誘導します）。

| 配布元 | 形式・大きさ | 特徴 |
| --- | --- | --- |
| **[IQR-V4](https://huggingface.co/StillDeadcode/inkling-2-mini-iq4r-v4)** | `.rad` v2（14.43 GiB） | トークナイザ・チャットテンプレート・Vision を単一ファイルに収録。エキスパートは VRAM 優先、収まらない分は RAM に配置。内蔵 DFlash 2 は使用せず通常 decode |
| **[YASAKANI](https://huggingface.co/yasakani-dev/Inkling-2-Mini-YASAKANI-quality)** | `.yskn` v2 | トレリス量子化 + Vision + `mtp_d4` 投機 + QSA に対応 |
| **[Unsloth](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)** | GGUF（`UD-Q4_K_XL` 等） | `dspark` 下書き + `mmproj` 画像入力に対応 |
| **[ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF)** | GSQ-RCO GGUF | `dspark` 下書き + `mmproj` 画像入力に対応 |
| **[公式 `.strata`](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata)** | `SQ-20`（22.5 GiB〜）・`SQ-15`（17.9 GiB〜）・`SQ-10`（14.3 GiB〜） | NVFP4 / MXFP8・4〜5 bit・2〜3 bit の各パック |

カードの目安は 32K 文脈でエキスパートをすべて VRAM に載せられる大きさです（RAM 8 GB 以上が必要）。小さいカードでも動きますが、一部のエキスパートをホストのメモリから読むため decode が遅くなります（12 GiB 相当の B70 で SQ-10 19.5、SQ-15 14.2 tok/s）。
**QSA**（既定 ON）は長い会話の prefill を速くするブロック sparsity のインデクサを足したもので、B70 では 4K・16K・30K の文脈で 9/9 の針当たりを保ち 30K の prefill が 21% 速くなりました。QSA なしも選べます。

## Usuzumi-Inkling-2-Mini-A2.5B (v2)

**[shibadogcap/Usuzumi-Inkling-2-Mini-A2.5B](https://huggingface.co/shibadogcap/Usuzumi-Inkling-2-Mini-A2.5B)**（v2、Apache-2.0）は、Edge0 と同じく `Inkling-2-Mini` 配下ではなく**独立した手動選択モデル**です（初回の勧めには入りません。Apache-2.0 のため独自の利用同意は不要です）。**`[画像入力対応]`**（`mmproj-Inkling-2-Mini-Q8_0.gguf`）に対応します。

- **量子化**: `DenseQ8_0`・`DenseQ5_K`・`DenseQ4_K`（`Q8_0` `token_embd` 対応）。
- **Multi-Gear Non-Renormalized CED-MoE**: 既定ギアは **`CED θ=0.22`**（`--moe-ced-theta 0.22 --moe-ced-native-k 8` + `MOE_TOPK=4/3/3`）。しきい値未満のエキスパートを実際に計算・転送ごとスキップし、用途に応じて `K=3` や基準の `K=8` へも切り替えられます。
- **Coda-Preserving LLKV + QSA v3**: 学習済みの `usuzumi_v2_llkv24_qsa.bin`（`24/48L`、既定 ON）・`usuzumi_v2_llkv36_qsa.bin`（`36/48L`）を `--llkv-path` で読み込み、最終プロンプトチャンクと全 decode ステップを 48 層厳密維持しながら長文 prefill を高速化します。`inkling2-qsa-indexer-v3.bin`（QSA v3）も既定 ON です。
- **拒否除去**: 非検閲の重みが焼き込み済みのため、4 層ガードにより拒否除去 `cvec` は自動で非適用になります。

## SenseNova-Loop-9B（QSA）

SenseNova の 9B dense モデルです。32 層を 2 筋の mHC で 56 回通し、block-sparse の QSA 注意を使います。
文章と画像（**`[画像入力対応]`**）を読み、512K の文脈を受けます。学習済みの QSA indexer 入りの公式 GGUF と自動取得の Twindex `.twx`（[MistVVK/SenseNova-Loop-9B-QSA-GGUF](https://huggingface.co/MistVVK/SenseNova-Loop-9B-QSA-GGUF)）を使います。
通常の初回おすすめ 3 位です（setup が RAM と VRAM から大きさを選びます）。
ライセンスは Apache-2.0 です。

## Qwen3.8-27B（通常・QSA・Looped・Looped + QSA）

Qwen の 27B 密モデル（64 層: GatedDeltaNet 48 層 + 全注意 16 層、24 Q / 4 KV ヘッド、head_dim 256）です。
文章と画像（**`[画像入力対応]`**、Unsloth の `mmproj-BF16.gguf`）を読み、256K の文脈を受けます。ライセンスは Apache-2.0 です。

`xestrata --setup` の `qwen3.8-27b` の下で、**YASAKANI**（`.yskn`）・**IQR-V4**（`.rad` v2、`StillDeadcode/qwen3.8-27b-iqr-v4` の全 15 サイズ：`iq2r-v4`〜`iq8r-v4`、BF16 ビジョンタワーと DFlash 2 下書き同梱）・**Unsloth**（GGUF）・**ConceptCountry**（重み編集 GGUF）の 4 配布元 × 4 系統（`original` / `qsa` / `loop` / `loop-qsa`）を選べ、同じベースファイルを重複ダウンロードせずに共有します（旧 HauhauCS・huihui-ai の GGUF ファミリーは廃止し互換エイリアスを維持）。
全系統で **MTP**（IQR-V4 / YASAKANI の素・QSA 系では同梱または専用 DFlash 2 下書き）・**Twindex `.twx`**（[MistVVK/Qwen3.8-27B-QSA-Twindex](https://huggingface.co/MistVVK/Qwen3.8-27B-QSA-Twindex)）・拒否の方向の除去ベクトル（[MistVVK/Qwen3.8-27B-Refusal-Removal](https://huggingface.co/MistVVK/Qwen3.8-27B-Refusal-Removal)、推奨スケール `:1.3`）が既定で有効になります。
**Qwen3.8-27B YASAKANI Loop QSA**（`qwen38-yasakani-loop-qsa`）は通常の初回おすすめ 2 位です。

| 系統 | 構成 | 追加ファイル | 特徴 |
| --- | --- | --- | --- |
| **original** | 通常の 64 層密モデル | なし | ベースライン（MTP / YASAKANI は `bdraft2_k8`、IQR-V4 は `.rad` 同梱 DFlash 2 を使用可） |
| **qsa** | 全注意 16 層に QSA を適用 | `qsa-indexers.safetensors`（約 210 MB） | 長文の prefill / decode を高速化（higa2515 の外部 indexer） |
| **loop** | 核の 16 層（24..39）を 3 周実行 | `ckpt_200.safetensors` + `model-mtp.safetensors` | Looped-Qwen3.8-27B アダプター + 較正済み MTP 層（sliderforthewin） |
| **loop-qsa** | Looped（3 周）と QSA の併用（既定おすすめ） | 上の両方 | pass 独立の KV・GDN・QSA インデクサ状態 + Twindex `.twx` で併用 |

- 直接エンジンを呼ぶ場合は `--qsa-indexer <path>`、`--loop-ckpt <path>`、`--loop-passes <1|2|3>`、
  `--mtp-safetensors <path>`、および `XESTRATA_QSA_MODE=all|pre_loop|off` で制御できます。
- Looped モード（`T=3`）は重みを複製せず 64 層を共有し、追加の KV・GDN 状態（全注意 24 訪問、KV 約 +50%）と
  アダプター・MTP の重み（約 1.2〜1.5 GB）を VRAM 上に確保します。長文脈で収まらない場合は
  `--kv-resident auto` による KV ストリーミングを使います。

## ERNIE-5.5

Baidu の **ERNIE-5.5**（`ERNIE-5.5-Flash-Preview`）は、手動選択専用の MoE モデルです（初回の勧めには入りません）。共有カーネルと Track H の 3 階層 NVMe `O_DIRECT` エキスパートストリーミング、および HCA/MLA の長文高速化経路の上で動きます。

| 配布元・版 | 形式 | 特徴 |
| --- | --- | --- |
| **Maya-XS / Maya-S / Maya-M** | Maya-GGUF（`IQ1_S` / `IQ2_XXS` / `IQ3_S` + DSpark 下書き） | RAM・ディスクを抑えつつ NVMe オフロードと共有カーネルで動作 |
| **IndrasMirror** | 10 分割 GGUF（setup が自動結合） | 非検閲版（`abliterated=True` のため拒否除去 `cvec` 非適用） |
| **公式 MXFP4** | Baidu 公式 safetensors ディレクトリ | MXFP4 / FP8 の公式重みを直接読み込み |

## そのほかの文章のモデル

どれも `xestrata --setup` で選べます。画像を読むかどうかは [DETAILS](DETAILS.ja.md#qwen38-flash-next-以外のモデルornith-15llm-jp-41qwen36-35b-a3bqwen35-9bglm-53-flash) にも書いてあります。

| モデル | パラメーター | RAM の目安 | 向いていること |
| --- | --- | ---: | --- |
| **Qwen3.8-27B** | 270 億（密） | 8 GB（VRAM は 16〜32 GB） | 画像も読む 27B 密モデル。QSA・Looped・Looped + QSA を同一ベースで切替可能 |
| **Qwen3.8-27B（YASAKANI）** | 270 億（密） | 8 GB（VRAM は 12〜32 GB） | 画像も読む `.yskn` トレリス量子化（`lightweight` 8.4 GB・`fastest` 10.3 GB・`quality` 12.4 GB・`max-quality` 15.7 GB）。`Loop QSA` は初回おすすめ 2 位 |
| **Qwen3.8-27B（IQR-V4）** | 270 億（密） | 8 GB（VRAM は 12〜32 GB） | 単一 `.rad` コンテナ（`iq2r-v4` 10.9 GB〜`iq8r-v4` 29.6 GB の全 15 サイズ）。トークナイザ・BF16 ビジョン・DFlash 2 下書き同梱、QSA / Looped / `cvec` 併用可 |
| **Ornith-1.5** | 350 億（1 トークンで 30 億） | 21〜80 GB | 画像も読む。RAM の少ない PC 向け |
| **llm-jp-4.1** | 320 億（1 トークンで 30 億） | 30〜73 GB | 日本語と英語の思考するモデル |
| **Qwen3.6-35B-A3B** | 350 億（1 トークンで 30 億） | 31〜46 GB | 画像も読む思考するモデル。RAM の少ない PC 向け |
| **Qwen3.5-9B** | 90 億（密） | 8 GB（VRAM は 8〜20 GB） | 画像も読む思考するモデル。重みを GPU に全部載せる |
| **Qwen3.5-2B・0.8B** | 20 億・8 億（密） | 8 GB（VRAM は 2〜6 GB）、GPU なしでは 4〜6 GB | 小さな GPU や GPU のない PC 向け |
| **GLM-5.3-Flash** | 3,200 億（1 トークンで 180 億） | RAM と VRAM で 101〜165 GB | 思考する大きなモデル。RAM の多い PC 向け |
| **GigaChat 4 37B-A4B** | 370 億（1 トークンで 40 億） | 24〜77 GB | 手動選択専用。GDN と MLA/DSA 混在の思考モデル。1M 文脈と MTP に対応（個人非商用ライセンス） |

`[画像入力対応]` は Qwen3.8-Flash-Next、Edge0、Inkling-2-Mini、Usuzumi-Inkling-2-Mini-A2.5B (v2)、Qwen3.8-27B、Ornith-1.5、Qwen3.6-35B-A3B、Qwen3.5-9B・2B・0.8B、SenseNova-Loop-9B です（CPU 専用時はテキスト限定）。GPU があれば画像の生成も足せ、文章のモデルを入れない **`image-only`**（`[画像生成専用・LLMなし]`）も選べます（[画像の生成](../README.ja.md#画像の生成任意)）。

## Edge0

Edge0 の latent MoE の蒸留版（`Edge0-120B-NVFP4` など 145B・120B、Q3_K または NVFP4）です。
独立した手動選択モデルで、初回の勧めと選択画面の既定には**入りません**。入れるときは
`xestrata --setup --family edge0 --agree-edge0`（ライセンス同意が必要）を指定します。ディスクに約 86〜105 GB 要ります。
**`[画像入力対応]`**（ビジョン ON）と、Qwen3.8-Flash-Next 用の拒否の方向の除去ベクトル（[MistVVK/Qwen3.8-Flash-Next-Refusal-Removal](https://huggingface.co/MistVVK/Qwen3.8-Flash-Next-Refusal-Removal)）が既定で有効になります。

prefill と decode は B70・RTX 4070・RX 9060 XT で測れています。
常駐と小さいカード（VRAM の上限を設定）の結果は
[docs/XE.ja.md の表](XE.ja.md#strata-0220-の取り込み)にあります。
小さい構成では D/U の形式が常駐と異なるため、答えも異なります。

## 画像と翻訳のモデル

画像は Qwen-Image-2.1、Mage-Flow、MageTrail、HunyuanImage 3.0、MOSS-Image、Anima、**P-H3-Image**（Mode C 既定 ON）、**Nemotron-Labs-Image-30B-A3B**（英語特化・NVIDIA 非商用ライセンス）から選びます。Tools タブでは画像から SVG へ変換する **Unlimited-SVG**（MIT）も使えます。文章のモデルなしで使う **`image-only`** モードや、ブラウザからの LoRA 学習にも対応します。翻訳は PLaMo 3 Translate の 2B・0.8B・8B です。
選び方、使い方、API、内蔵スキルは [IMAGE.ja.md](IMAGE.ja.md) と [TRANSLATE.ja.md](TRANSLATE.ja.md) にあります。

モデルのファイルには、それぞれのライセンスが適用されます。個別のライセンスは
[DETAILS のクレジット](DETAILS.ja.md#クレジットとライセンス) と [NOTICE](../NOTICE) にあります。

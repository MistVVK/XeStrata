<!--
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later
-->
# XeStrata のインストール

[English](INSTALL.md) | 日本語

XeStrata の入れ方は、使う OS と GPU に合わせて 3 系統に分かれます。

> **目次:** [1. Linux（NVIDIA GPU なし：OBS）](#1-linuxnvidia-gpu-なしobs) ·
> [2. Linux（NVIDIA GPU あり・OBS 非対象ディストリビューション）](#2-linuxnvidia-gpu-ありobs-非対象ディストリビューション) ·
> [3. Windows（7z）](#3-windows7z) ·
> [初回セットアップと運用](#初回セットアップと運用)

## 1. Linux（NVIDIA GPU なし：OBS）

Intel Arc、AMD Radeon（RDNA2 以降、[対応する GPU](../README.ja.md#amd-の-gpu)）、または CPU だけで使う場合は、
openSUSE Build Service（OBS）の `home:MistVVKs:xestrata` リポジトリから、自由ソフトウェアだけで構成された
`xestrata-free` を入れられます。ディストリビューションの通常のパッケージ更新（`apt` / `dnf` / `zypper` / `pacman`）で
新しい版へ更新できます。

- **GUI（任意）**: 導入・起動・設定を画面で行う GUI パッケージ `xestrata-gui` は、ディストリビューションが公式に
  .NET 10 を提供している 6 つ（Ubuntu 24.04 / 26.04 / 26.10、Fedora 44 / 45、Arch Linux）で同じリポジトリから入ります。
  GUI も使う場合は `xestrata-gui` を一緒に入れます（.NET 10 のランタイムも自動で入ります）。
  GUI を入れなくても、端末の `xestrata` とブラウザで全部使えます。
- パッケージを入れたあと、端末で `xestrata --setup` を実行します。足りない GPU のドライバーやライブラリ、`render`
  グループは、入れるコマンドを表示して止まるので、それを実行してからもう一度 `xestrata --setup` を実行します。

### Ubuntu（26.04 / 26.10 / 24.04）

`<REPO>` を自分の版に合わせて `xUbuntu_26.04`、`xUbuntu_26.10`、`xUbuntu_24.04` のいずれかに置き換えて実行します。

```bash
REPO=xUbuntu_26.04   # または xUbuntu_26.10 / xUbuntu_24.04
curl -fsSL "https://download.opensuse.org/repositories/home:/MistVVKs:/xestrata/${REPO}/Release.key" \
  | sudo gpg --dearmor -o /etc/apt/keyrings/xestrata-obs.gpg
echo "deb [signed-by=/etc/apt/keyrings/xestrata-obs.gpg] https://download.opensuse.org/repositories/home:/MistVVKs:/xestrata/${REPO}/ /" \
  | sudo tee /etc/apt/sources.list.d/xestrata-obs.list
sudo apt update
sudo apt install xestrata-free
# GUI も使う場合は xestrata-gui を一緒に入れます
sudo apt install xestrata-free xestrata-gui
```

- **Ubuntu 24.04**: アーカイブに ROCm 7 や新しい Intel compute-runtime がないため、Intel GPU では HWE カーネルと
  Intel の graphics PPA、AMD GPU では AMD 公式の `/opt/rocm`（`amdrocm`）を使います（`xestrata --setup` が確認して案内します）。

### Debian 13（trixie）

```bash
curl -fsSL https://download.opensuse.org/repositories/home:/MistVVKs:/xestrata/Debian_13/Release.key \
  | sudo gpg --dearmor -o /etc/apt/keyrings/xestrata-obs.gpg
echo "deb [signed-by=/etc/apt/keyrings/xestrata-obs.gpg] https://download.opensuse.org/repositories/home:/MistVVKs:/xestrata/Debian_13/ /" \
  | sudo tee /etc/apt/sources.list.d/xestrata-obs.list
sudo apt update
sudo apt install xestrata-free
```

- Debian 13 には公式の .NET 10 パッケージがないため、`xestrata-gui` はありません（端末の `xestrata` とブラウザで使います）。
- Debian 13 のアーカイブには Intel の `intel-compute-runtime` と ROCm 7 がありません。CPU 実行はそのまま動き、
  AMD GPU は AMD 公式の `/opt/rocm`（`amdrocm`）を入れると使えます。Intel GPU で動かす場合は [Podman](#podman) を使ってください。

### Fedora（45 / 44）

```bash
REPO=Fedora_45   # または Fedora_44
sudo dnf config-manager addrepo \
  --from-repofile="https://download.opensuse.org/repositories/home:/MistVVKs:/xestrata/${REPO}/home:MistVVKs:xestrata.repo"
sudo dnf install xestrata-free
# GUI も使う場合は xestrata-gui を一緒に入れます
sudo dnf install xestrata-free xestrata-gui
```

### openSUSE（Tumbleweed / Slowroll / Leap 16.1）

`<REPO>` を `openSUSE_Tumbleweed`、`openSUSE_Slowroll`、`openSUSE_Leap_16.1` のいずれかに置き換えて実行します。

```bash
REPO=openSUSE_Tumbleweed   # または openSUSE_Slowroll / openSUSE_Leap_16.1
sudo zypper addrepo \
  "https://download.opensuse.org/repositories/home:/MistVVKs:/xestrata/${REPO}/home:MistVVKs:xestrata.repo"
sudo zypper --gpg-auto-import-keys refresh
sudo zypper install xestrata-free
```

- openSUSE には現在公式の .NET 10 パッケージがないため、`xestrata-gui` はありません。
- **openSUSE Leap 16.1**: `libblosc2` が標準リポジトリにないため、`Archiving/16.1` リポジトリも追加してください
  （`sudo zypper addrepo https://download.opensuse.org/repositories/Archiving/16.1/Archiving.repo`）。
  AMD GPU を使う場合は、ROCm 7.2 を提供する `science:GPU:ROCm/16.1` リポジトリも追加してください。

### Arch Linux

`/etc/pacman.conf` の末尾に OBS リポジトリを追記します。

```ini
[home_MistVVKs_xestrata_Arch_Extra]
Server = https://download.opensuse.org/repositories/home:/MistVVKs:/xestrata/Arch_Extra/$arch
```

OBS の署名鍵を取り込んで署名し、パッケージを入れます。

```bash
key=$(curl -fsSL https://download.opensuse.org/repositories/home:/MistVVKs:/xestrata/Arch_Extra/x86_64/home_MistVVKs_xestrata_Arch_Extra.key)
keyid=$(gpg --quiet --show-keys --with-colons <<< "$key" | awk -F: '$1 == "pub" {print $5; exit}')
sudo pacman-key --add - <<< "$key"
sudo pacman-key --lsign-key "$keyid"
sudo pacman -Syu xestrata-free
# GUI も使う場合は xestrata-gui を一緒に入れます
sudo pacman -Syu xestrata-free xestrata-gui
```

## 2. Linux（NVIDIA GPU あり・OBS 非対象ディストリビューション）

NVIDIA の GPU を使う場合や、上の 10 ディストリビューション以外の Linux では、Podman か
[GitHub の Releases](https://github.com/MistVVK/XeStrata/releases) の `contrib-llvm` パッケージを使います。

### Podman

NVIDIA GPU を使う場合や、OBS 非対象のディストリビューションでは Podman を勧めます。
ホストに入れるのは Podman と `podman-compose` だけです。XeStrata は Fedora 45 のコンテナの中に、Releases の rpm から入ります（rootless）。

```bash
git clone https://github.com/MistVVK/XeStrata && cd XeStrata/container
mkdir -p ~/.config/xestrata ~/.local/state/xestrata ~/.local/share/xestrata
export PODMAN_COMPOSE_PROVIDER=podman-compose
podman compose build                         # 最新のリリースと GPU のライブラリを入れたイメージを作ります
podman compose run --rm xestrata --setup     # 質問に答えてモデルを取ってきます
podman compose up -d                         # http://127.0.0.1:8095（止めるときは podman compose down）
```

- **podman-compose**: `PODMAN_COMPOSE_PROVIDER` で、`podman compose` に `podman-compose` を使わせます。Docker の compose プラグインも
  入った PC では、指定しないとそちらが選ばれ、Podman の API のソケットが動いていないと止まります。
- **GPU**: Intel はこのままです。AMD は `-f compose.yaml -f compose.amd.yaml`、NVIDIA は `-f compose.yaml -f compose.nvidia.yaml` を
  `podman compose` の後に付けます（`export COMPOSE_FILE=compose.yaml:compose.nvidia.yaml` でも同じです）。NVIDIA の指定でも、Intel の GPU は一緒に使えます。
  NVIDIA はホストに NVIDIA Container Toolkit の CDI の設定が要ります（[docs/BUILD.ja.md](BUILD.ja.md#podman)）。
  コンテナの中は `cuda13.5` なので、Pascal と Volta（P100、P40、GTX 10 シリーズ、V100 など）は使えません。
- **ホストに要るもの**: GPU のドライバーと、自分が `render` グループに入っていること（`sudo usermod -aG render $USER`）です。
- **置き場所**: 設定・ログ・モデルのファイルはホストの同じ場所（下のパッケージと同じ）を使うので、パッケージ版とコンテナを入れ替えても、そのまま使えます。
- **ほかのコマンド**: `podman compose run --rm xestrata --bench`、`chat` のように、`xestrata` の後に付けるものを並べます。
- **更新**: `podman compose build --pull --no-cache` で最新のリリースを入れ直し、`podman compose up -d` で起動し直します。

### GitHub Releases の deb / rpm パッケージ（contrib-llvm）

Ubuntu 26.04 と Fedora 44・45 でホストに直接 `contrib-llvm` 版を入れる場合は、GitHub の Releases からパッケージを取ってきます。

1. GPU に合うパッケージを下の表から選んで、[GitHub の Releases](https://github.com/MistVVK/XeStrata/releases) から取ってきます（`SHA256SUMS` も一緒に）。
1. `sha256sum -c SHA256SUMS --ignore-missing` で確かめます。
1. 入れます: `sudo apt install ./xestrata-contrib-cuda13.1_*.deb`（Ubuntu）か `sudo dnf install ./xestrata-contrib-cuda13.*-*.rpm`（Fedora）。
1. 端末で `xestrata --setup` を実行します。足りない GPU のライブラリと `render` グループは、入れるコマンドを表示して止まるので、それを実行してからもう一度 `xestrata --setup` を実行します。

> [!NOTE]
> NVIDIA の GPU を使わない場合は、OBS の `xestrata-free` を使えます。`contrib-llvm` 版でも NVIDIA を使わないならどちらの CUDA 版を選んでも変わりありません。

| GPU | Ubuntu 26.04 | Fedora 44 / 45 |
| --- | --- | --- |
| **おすすめ**: Intel、AMD（RDNA2 以降）、NVIDIA（Turing 以降） | `xestrata-contrib-cuda13.1` | `xestrata-contrib-cuda13.4`（44）/ `cuda13.5`（45） |
| Intel、AMD（RDNA2 以降）、NVIDIA の Pascal と Volta（P100、P40、GTX 10 シリーズ、V100 など） | `xestrata-contrib-cuda12.4` | なし（[ソースから](BUILD.ja.md#ソースから入れる)） |

- パッケージは一度に 1 つだけ入ります。CUDA 13 の版には Pascal と Volta のコードがなく、これらを扱う NVIDIA のドライバーも 580 の系列（CUDA 12.4 に対応）までです。
- **GUI（任意）**: GUI も使う場合は、Releases にある `xestrata-gui`（Ubuntu 26.04、Fedora 44・45）を本体と一緒に入れます
  （`sudo apt install ./xestrata-gui_*.deb` か `sudo dnf install ./xestrata-gui-*.rpm`）。ディストリビューションの .NET 10 ランタイムも一緒に入ります。

## 3. Windows（7z）

1. [GitHub の Releases](https://github.com/MistVVK/XeStrata/releases) から `XeStrata-<版>-windows-x64.7z` を取ってきて（`SHA256SUMS` も一緒に）、好きなフォルダーに展開します。
1. `xestrata.exe` を起動します。導入（GPU とモデルの選択、ダウンロード）と起動を画面で進めます。setup の質問とオプション、較正、速さの計測、データの削除も画面から使えます。手元の GGUF からの導入（`--gguf`）は「Install from files on this PC」です。画面は Windows の表示言語（英語・ドイツ語・フランス語・スペイン語・日本語・韓国語・ポルトガル語・ロシア語・中国語。ほかは英語）で出し、`xestrata.exe --lang ja` のように言語を選べます。setup が出す手順やモデルの説明は英語です。端末で使うときは `xestrata-cli.exe`（Linux の `xestrata` と同じ使い方で、`xestrata-cli chat`・`xestrata-cli images`・`xestrata-cli gui` も）です。

- **要るもの**: [.NET 10 のランタイム](https://dotnet.microsoft.com/download/dotnet/10.0)と [Visual C++ の再頒布可能パッケージ](https://aka.ms/vs/17/release/vc_redist.x64.exe)、GPU のドライバー。
  Visual C++ の再頒布可能パッケージがなければ、`xestrata.exe` が知らせて止まります。
- **GPU**: Intel、NVIDIA（Pascal 以降、`cuda12.4` のパッケージと同じコード）、AMD（RDNA2 以降、[対応する GPU](../README.ja.md#amd-の-gpu)の Fedora 44・45 と Windows の列の gfx）です。AMD は Adrenalin 26.5.1 以降のドライバーが要ります（`amdhip64_7.dll`）。
- **計算ライブラリ**: Intel の oneMKL、NVIDIA の cuBLAS と cuDNN、AMD の rocBLAS と hipBLASLt は 7z に入っていません。
  入っていなければ、setup が入れるかを聞き、答えが y なら 7z の Python に `pip install` で入れます。`--check` のときと 7z のフォルダーに書き込めないときは、入れるコマンドを示すだけです。なくても XeStrata 自身のカーネルで動きます。
- **置き場所**: 7z のフォルダーに書き込むのは、上の計算ライブラリ（7z の `python\`）だけです。設定は `%APPDATA%\xestrata`、ログなどは `%LOCALAPPDATA%\xestrata`、モデルはデータのフォルダー（既定は `%LOCALAPPDATA%\xestrata\data`）に置きます。ウィンドウが思わぬエラーで止まったときは、理由を `%LOCALAPPDATA%\xestrata\state\launcher.log` に残します。そこに何も残らずにウィンドウが落ちるときは、コマンドプロンプトから `xestrata.exe --software-render` で起動すると、GPU を使わずに描きます。
- **更新**: 新しい 7z を別のフォルダーに展開して、そちらの `xestrata.exe` を起動します。設定とモデルはそのまま使います。計算ライブラリは新しい 7z の Python にはないので、setup がまた入れるかを聞きます。

## 初回セットアップと運用

### `xestrata --setup` の流れ

`xestrata --setup` は GPU と RAM と CPU を確かめてから尋ねます。Enter を押せばおすすめの選択になります。

- **モデルと大きさ**: [モデルの選び方](../README.ja.md#モデルの選び方)を見てください。
- **文脈の長さ**: 一度に覚えておける文章の量です。GPU に合った長さを勧めます。
- **画像**: 画像も読ませるかどうか（`--vision yes|gpu|dynamic|cpu|no`）。`--vision dynamic` は待機時の画像用 VRAM を 0 に保ち、画像付きリクエストのときだけエキスパートキャッシュ末尾を一時借用して GPU エンコードします（収まらない場合は CPU へ自動フォールバック）。精細さは `--vision-detail low|high|xhigh` で選べます（既定は文脈 128K 以上で `high`、それ以外は `low`。既定以下なら Web UI や API で画像ごとに下げられます。[詳細](DETAILS.ja.md#画像)）。
- **画像を作るモデル**: どのモデルを入れるか。既定は 3 つ（ダウンロードは合わせて約 60 GB）で、`none` で入れません（[画像の生成](IMAGE.ja.md)）。
- **翻訳のモデル**: 既定は `auto`（RAM に合わせて PLaMo 3 Translate の 2B か 0.8B）で、`no` で入れません（[翻訳](TRANSLATE.ja.md)）。
- **拒否の方向の除去（`--refusal-removal`）**: 適用可能な非検閲未済のモデル（Qwen3.8-Flash-Next・Edge0・Qwen3.8-27B・Inkling-2-Mini・Qwen4-35B-A3B）では既定で有効になり、対応する制御ベクトルを Hugging Face からリビジョン固定・SHA-256 検証付きで自動取得します。すでに非検閲済みのモデルでは 4 層ガードで二重適用を自動防止します（[説明](DETAILS.ja.md#拒否の方向の除去--refusal-removal)）。

ドライバーが古いときや、速くするために入れられるもの（oneMKL、cuBLAS、cuDNN）があるときは、setup がそのことと入れるコマンドを示します。
そのあとモデルをダウンロードして起動し、ブラウザで `http://127.0.0.1:8095` が開きます。

- **時間**: 初回はダウンロード（60〜110 GB）に時間がかかります。途中で止めても、次は続きから始まります。
  GPU のコードは初めて使うときにドライバーがコンパイルするので、最後にモデルを一度動かしてそれを済ませます。
- **起動中は PC が重くなります**: モデルを起動すると、RAM に 23〜50 GB を読み込みます。初回はとくに時間がかかり、
  1〜3 分ほど PC の反応が遅くなることがあります。ウィンドウを閉じずに待ってください。
- **置き場所**: モデルのファイルは `~/.local/share/xestrata`（`--data-dir` で変えられます）、設定は `~/.config/xestrata`、
  ログは `~/.local/state/xestrata` に置きます。

### 起動・常駐・GUI

- **次からは** `xestrata` を実行すると、すぐに起動します。止めるときはそのウィンドウを閉じます。
- **ログインしている間ずっと動かす**: `systemctl --user enable --now xestrata` で、最後に設定したモデルを起動しておきます
  （ブラウザは開きません）。先に `xestrata` で一度設定しておきます。
  そのモデルをもう一度起動すると（`xestrata`、GUI の「Start」）、2 つ目のサーバーは立てずに、動いているものにつなぎます。
- **GUI（任意）**: `xestrata-gui` を入れている場合は、`xestrata gui` かアプリケーションメニューの XeStrata で開きます。
  GUI がなくても、端末の `xestrata` とブラウザで全部使えます。.NET 10 が要るのは GUI だけです。
  .NET 10 の公式パッケージがないディストリビューション（Debian や openSUSE など）では GUI は使えず、`xestrata gui` はそう言って止まります。

### 更新・調整・切り替え・削除

- **更新**: 新しいリリースが出ると、起動したときと、動いている間は 6 時間ごとに調べて、端末とチャットのページの About に表示します（`xestrata --check-update` でも調べられます）。
  OBS で入れた場合は、普段のパッケージ更新（`sudo apt update && sudo apt upgrade`、`sudo dnf upgrade`、`sudo zypper dup` / `up`、`sudo pacman -Syu`）で更新されます。
  GitHub Releases から直接入れた場合は、新しいパッケージを取ってきて、インストールと同じく `sudo apt install ./<ファイル>.deb` か `sudo dnf install ./<ファイル>.rpm` で入れます。
  モデルの設定は次の起動で更新します。
- **自分の PC に合わせる**: エンジンと setup が、この PC で測った値から設定を合わせるので、ふつうは何もしなくて大丈夫です。
  `xestrata --calibrate` は、エンジンの設定のいくつかをこの PC で測り直し、速いものを残します（15〜30 分ほど、遅いカードではもっと。始める前に、それでも測るかを聞きます）。
- **速さを測る**: `xestrata --bench` は、この PC での速さと、どこに時間がかかっているかを測り、データフォルダの `records/` に記録を書きます（40 分ほど。動いている xestrata は先に止めます）。
  記録はどこにも送りません。測るものと記録の中身は [docs/BENCH.ja.md](BENCH.ja.md) にあります。
- **別のパッケージに替える**: Ubuntu では入れたい方を `sudo apt install` すると入れ替わります。
  Fedora では `sudo dnf swap xestrata-contrib-cuda13.4 xestrata-free` のように、入っているものと入れたいものを指定します。
- **消す**: `xestrata --remove-data` でモデルのファイル・設定・ログを消してから（大きさを見せて確かめます）、パッケージを消します。

```bash
xestrata --remove-data
sudo apt purge xestrata-free                 # Ubuntu / Debian（入れたパッケージの名前）
sudo dnf remove xestrata-free                # Fedora（同じ）
sudo zypper remove xestrata-free             # openSUSE（同じ）
sudo pacman -Rns xestrata-free               # Arch Linux（同じ）
```

`xestrata --remove-data` をせずにパッケージを消すと、ホームのモデルのファイルと設定は残ります。

ソースから `./setup.sh` で入れる方法は [docs/BUILD.ja.md](BUILD.ja.md#ソースから入れる) にあります。

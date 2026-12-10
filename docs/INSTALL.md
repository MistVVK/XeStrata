<!--
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later
-->
# Installing XeStrata

English | [日本語](INSTALL.ja.md)

XeStrata has three installation paths depending on your OS and GPU.

> **Contents:** [1. Linux without an NVIDIA GPU (OBS)](#1-linux-without-an-nvidia-gpu-obs) ·
> [2. Linux with an NVIDIA GPU or a distribution not on OBS](#2-linux-with-an-nvidia-gpu-or-a-distribution-not-on-obs) ·
> [3. Windows (7z)](#3-windows-7z) ·
> [First-time setup and day-to-day use](#first-time-setup-and-day-to-day-use)

## 1. Linux without an NVIDIA GPU (OBS)

On Intel Arc, AMD Radeon (RDNA2 or later, [supported GPUs](../README.md#amd-gpus)), or CPU-only systems, install the
free-software-only `xestrata-free` package from the openSUSE Build Service (OBS) repository `home:MistVVKs:xestrata`.
Updates arrive through your distribution's normal package manager (`apt`, `dnf`, `zypper`, or `pacman`).

- **GUI (optional):** the optional GUI package `xestrata-gui` (for installing, starting, and configuring models in a
  window) is published in the same repository for the six distributions that ship official .NET 10 packages (Ubuntu
  24.04 / 26.04 / 26.10, Fedora 44 / 45, and Arch Linux). Install `xestrata-gui` alongside `xestrata-free` if you want
  the GUI (the distribution's .NET 10 runtime is pulled in automatically). Everything works from `xestrata` in a
  terminal and the browser without it.
- After installing the package, run `xestrata --setup` in a terminal. If a GPU driver, runtime library, or `render`
  group membership is missing, it prints the command to fix it and stops; run that command, then run `xestrata --setup`
  again.

### Ubuntu (26.04 / 26.10 / 24.04)

Replace `<REPO>` with `xUbuntu_26.04`, `xUbuntu_26.10`, or `xUbuntu_24.04` for your release.

```bash
REPO=xUbuntu_26.04   # or xUbuntu_26.10 / xUbuntu_24.04
curl -fsSL "https://download.opensuse.org/repositories/home:/MistVVKs:/xestrata/${REPO}/Release.key" \
  | sudo gpg --dearmor -o /etc/apt/keyrings/xestrata-obs.gpg
echo "deb [signed-by=/etc/apt/keyrings/xestrata-obs.gpg] https://download.opensuse.org/repositories/home:/MistVVKs:/xestrata/${REPO}/ /" \
  | sudo tee /etc/apt/sources.list.d/xestrata-obs.list
sudo apt update
sudo apt install xestrata-free
# To use the GUI as well, install xestrata-gui alongside it
sudo apt install xestrata-free xestrata-gui
```

- **Ubuntu 24.04:** Ubuntu 24.04's archive has no ROCm 7 or current Intel compute-runtime; Intel GPUs need the HWE
  kernel with Intel's graphics PPA, and AMD GPUs need AMD's `/opt/rocm` (`amdrocm`) packages (`xestrata --setup` checks
  and prints the steps).

### Debian 13 (trixie)

```bash
curl -fsSL https://download.opensuse.org/repositories/home:/MistVVKs:/xestrata/Debian_13/Release.key \
  | sudo gpg --dearmor -o /etc/apt/keyrings/xestrata-obs.gpg
echo "deb [signed-by=/etc/apt/keyrings/xestrata-obs.gpg] https://download.opensuse.org/repositories/home:/MistVVKs:/xestrata/Debian_13/ /" \
  | sudo tee /etc/apt/sources.list.d/xestrata-obs.list
sudo apt update
sudo apt install xestrata-free
```

- Debian 13 has no official .NET 10 package, so `xestrata-gui` is not published for it (use `xestrata` in a terminal
  and the browser).
- Debian 13's archive does not ship Intel's `intel-compute-runtime` or ROCm 7. CPU execution works as is, and AMD GPUs
  work with AMD's `/opt/rocm` (`amdrocm`) packages. For an Intel GPU on Debian 13, use [Podman](#podman).

### Fedora (45 / 44)

```bash
REPO=Fedora_45   # or Fedora_44
sudo dnf config-manager addrepo \
  --from-repofile="https://download.opensuse.org/repositories/home:/MistVVKs:/xestrata/${REPO}/home:MistVVKs:xestrata.repo"
sudo dnf install xestrata-free
# To use the GUI as well, install xestrata-gui alongside it
sudo dnf install xestrata-free xestrata-gui
```

### openSUSE (Tumbleweed / Slowroll / Leap 16.1)

Replace `<REPO>` with `openSUSE_Tumbleweed`, `openSUSE_Slowroll`, or `openSUSE_Leap_16.1`.

```bash
REPO=openSUSE_Tumbleweed   # or openSUSE_Slowroll / openSUSE_Leap_16.1
sudo zypper addrepo \
  "https://download.opensuse.org/repositories/home:/MistVVKs:/xestrata/${REPO}/home:MistVVKs:xestrata.repo"
sudo zypper --gpg-auto-import-keys refresh
sudo zypper install xestrata-free
```

- openSUSE currently has no official .NET 10 package, so `xestrata-gui` is not published for it.
- **openSUSE Leap 16.1:** `libblosc2` is not in the base Leap 16.1 repository, so add `Archiving/16.1` as well
  (`sudo zypper addrepo https://download.opensuse.org/repositories/Archiving/16.1/Archiving.repo`).
  For an AMD GPU, also add `science:GPU:ROCm/16.1` for ROCm 7.2.

### Arch Linux

Append the OBS repository to `/etc/pacman.conf`:

```ini
[home_MistVVKs_xestrata_Arch_Extra]
Server = https://download.opensuse.org/repositories/home:/MistVVKs:/xestrata/Arch_Extra/$arch
```

Import and locally sign the OBS repository key, then install the package:

```bash
key=$(curl -fsSL https://download.opensuse.org/repositories/home:/MistVVKs:/xestrata/Arch_Extra/x86_64/home_MistVVKs_xestrata_Arch_Extra.key)
keyid=$(gpg --quiet --show-keys --with-colons <<< "$key" | awk -F: '$1 == "pub" {print $5; exit}')
sudo pacman-key --add - <<< "$key"
sudo pacman-key --lsign-key "$keyid"
sudo pacman -Syu xestrata-free
# To use the GUI as well, install xestrata-gui alongside it
sudo pacman -Syu xestrata-free xestrata-gui
```

## 2. Linux with an NVIDIA GPU or a distribution not on OBS

With an NVIDIA GPU, or on a Linux distribution not covered by OBS above, use Podman or the `contrib-llvm` packages on
[GitHub Releases](https://github.com/MistVVK/XeStrata/releases).

### Podman

Podman is recommended for NVIDIA GPUs and distributions not on OBS.
Only Podman and `podman-compose` go on the host. XeStrata runs in a rootless Fedora 45 container built from the
release's rpm.

```bash
git clone https://github.com/MistVVK/XeStrata && cd XeStrata/container
mkdir -p ~/.config/xestrata ~/.local/state/xestrata ~/.local/share/xestrata
export PODMAN_COMPOSE_PROVIDER=podman-compose
podman compose build                         # build the image with the latest release and GPU libraries
podman compose run --rm xestrata --setup     # answer the questions; it downloads the model
podman compose up -d                         # http://127.0.0.1:8095 (podman compose down stops it)
```

- **podman-compose:** `PODMAN_COMPOSE_PROVIDER` makes `podman compose` run `podman-compose`. Where Docker's compose
  plugin is installed too, it is picked otherwise and stops unless Podman's API socket is running.
- **GPU:** Intel works as is. For AMD, add `-f compose.yaml -f compose.amd.yaml` after `podman compose`; for NVIDIA,
  add `-f compose.yaml -f compose.nvidia.yaml` (or `export COMPOSE_FILE=compose.yaml:compose.nvidia.yaml`). With
  NVIDIA's compose file, an Intel GPU can be used alongside it.
  NVIDIA requires the NVIDIA Container Toolkit's CDI specification on the host ([docs/BUILD.md](BUILD.md#podman)).
  The container uses `cuda13.5`, so Pascal and Volta (P100, P40, GTX 10 series, V100) are not supported there.
- **What the host needs:** the GPU driver and your user in the `render` group (`sudo usermod -aG render $USER`).
- **Where things go:** settings, logs, and model files live at the same host paths as the native packages below, so you
  can switch between packages and the container without moving data.
- **Other commands:** append arguments after `xestrata`, as in `podman compose run --rm xestrata --bench` or `chat`.
- **Updating:** run `podman compose build --pull --no-cache` to pull the latest release, then `podman compose up -d`.

### GitHub Releases deb and rpm packages (contrib-llvm)

To install a `contrib-llvm` package directly on Ubuntu 26.04 or Fedora 44 / 45, download it from GitHub Releases.

1. Pick the package for your GPU from the table below and download it from
   [GitHub Releases](https://github.com/MistVVK/XeStrata/releases) (with `SHA256SUMS`).
1. Verify it: `sha256sum -c SHA256SUMS --ignore-missing`.
1. Install it: `sudo apt install ./xestrata-contrib-cuda13.1_*.deb` (Ubuntu) or
   `sudo dnf install ./xestrata-contrib-cuda13.*-*.rpm` (Fedora).
1. Run `xestrata --setup` in a terminal. If a GPU library or `render` group membership is missing, it prints the
   command to install it and stops; run that command, then `xestrata --setup` again.

> [!NOTE]
> Without an NVIDIA GPU, you can use `xestrata-free` from OBS instead. On `contrib-llvm` without an NVIDIA GPU, either
> CUDA version works the same.

| GPU | Ubuntu 26.04 | Fedora 44 / 45 |
| --- | --- | --- |
| **Recommended:** Intel, AMD (RDNA2 or later), NVIDIA (Turing or later) | `xestrata-contrib-cuda13.1` | `xestrata-contrib-cuda13.4` (44) / `cuda13.5` (45) |
| Intel, AMD (RDNA2 or later), NVIDIA Pascal and Volta (P100, P40, GTX 10 series, V100 and others) | `xestrata-contrib-cuda12.4` | none ([from the source](BUILD.md#installing-from-the-source)) |

- One main package is installed at a time. The CUDA 13 packages have no code for Pascal and Volta, and NVIDIA's drivers
  for them end with the 580 series (CUDA 12.4 works with it).
- **GUI (optional):** to use the GUI as well, install `xestrata-gui` from Releases (Ubuntu 26.04, Fedora 44 / 45)
  alongside the main package (`sudo apt install ./xestrata-gui_*.deb` or `sudo dnf install ./xestrata-gui-*.rpm`). The
  distribution's .NET 10 runtime is installed automatically.

## 3. Windows (7z)

1. Download `XeStrata-<version>-windows-x64.7z` (with `SHA256SUMS`) from
   [GitHub Releases](https://github.com/MistVVK/XeStrata/releases) and extract it to a folder of your choice.
1. Start `xestrata.exe`. The GUI walks you through installation (GPU and model selection, download) and starting the
   server. Setup's questions and options, calibration, benchmarking, and data removal are all available from the GUI.
   Installing from your own GGUF files (`--gguf`) is "Install from files on this PC". The GUI follows Windows' display
   language (English, German, French, Spanish, Japanese, Korean, Portuguese, Russian, Chinese; others fall back to
   English), or pick one with `xestrata.exe --lang ja`. Setup's own prompts and model descriptions are in English.
   For the terminal, use `xestrata-cli.exe` (same usage as `xestrata` on Linux, including `xestrata-cli chat`,
   `xestrata-cli images`, and `xestrata-cli gui`).

- **What you need:** the [.NET 10 runtime](https://dotnet.microsoft.com/download/dotnet/10.0), the
  [Visual C++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe), and your GPU driver.
  If the Visual C++ Redistributable is missing, `xestrata.exe` says so and stops.
- **GPUs:** Intel, NVIDIA (Pascal or later, same code as the `cuda12.4` package), and AMD (RDNA2 or later, the gfx
  targets in the Fedora 44 / 45 and Windows column of [AMD GPUs](../README.md#amd-gpus)). AMD requires Adrenalin 26.5.1
  or later (`amdhip64_7.dll`).
- **Math libraries:** Intel oneMKL, NVIDIA cuBLAS and cuDNN, and AMD rocBLAS and hipBLASLt are not bundled in the 7z.
  When they are missing, setup asks whether to install them and runs `pip install` into the 7z's Python if you answer
  `y`. On `--check` or when the 7z folder is read-only, it only prints the command. Without them, XeStrata runs on its
  own kernels.
- **Where things go:** the only thing written inside the 7z folder is the math libraries above (`python\` inside the
  7z). Settings go in `%APPDATA%\xestrata`, logs in `%LOCALAPPDATA%\xestrata`, and models in the data folder
  (`%LOCALAPPDATA%\xestrata\data` by default). If the GUI stops with an unexpected error, it logs the reason to
  `%LOCALAPPDATA%\xestrata\state\launcher.log`. If it exits without logging anything there, run
  `xestrata.exe --software-render` from Command Prompt to draw without the GPU.
- **Updating:** extract the new 7z to another folder and run its `xestrata.exe`. Settings and models are kept as they
  are. Since the math libraries are not in the new 7z's Python, setup asks to install them again.

## First-time setup and day-to-day use

### Running `xestrata --setup`

`xestrata --setup` checks the GPU, RAM, and CPU, then asks its questions. Pressing Enter takes the recommended choice.

- **The model and its size:** see [Choosing a model](../README.md#choosing-a-model).
- **The context:** how much text it keeps in mind at once. It suggests one for your GPU.
- **Images:** whether it should also read pictures (`--vision yes|gpu|dynamic|cpu|no`). `--vision dynamic` keeps idle
  vision VRAM at 0 by borrowing expert-cache tail slots on demand and falling back to CPU when VRAM cannot fit. Detail
  is chosen with `--vision-detail low|high|xhigh` (defaults to `high` from 128K context and `low` below; the Web UI and
  API can lower detail per image below the model's default; see [details](DETAILS.md#images)).
- **Image models:** which image-generation models to install: three models by default (about 60 GB total), `none` for
  none ([Image generation](IMAGE.md)).
- **Translation model:** `auto` by default (PLaMo 3 Translate 2B or 0.8B based on RAM), `no` for none
  ([Translation](TRANSLATE.md)).
- **Refusal-direction removal (`--refusal-removal`):** ON by default for supported non-abliterated models
  (Qwen3.8-Flash-Next, Edge0, Qwen3.8-27B, Inkling-2-Mini, and Qwen4-35B-A3B). Setup automatically fetches the matching
  control vector from Hugging Face with a pinned revision and SHA-256 verification, and a 4-layer guard prevents double
  application on already-uncensored models ([details](DETAILS.md#refusal-direction-removal---refusal-removal)).

When the driver is old or optional math libraries (oneMKL, cuBLAS, cuDNN) can speed things up, setup says so and shows
the command. It then downloads the model, starts it, and opens `http://127.0.0.1:8095` in your browser.

- **Time:** the first download (60-110 GB) takes a while. If interrupted, the next run resumes where it stopped.
  The driver compiles GPU kernels on first use, so setup finishes by running the model once.
- **The PC is slow while the model starts:** it loads 23-50 GB into RAM. The first start takes longest, and the PC can
  respond slowly for 1-3 minutes. Wait without closing the terminal.
- **Where things go:** model files in `~/.local/share/xestrata` (`--data-dir` picks another folder), settings in
  `~/.config/xestrata`, logs in `~/.local/state/xestrata`.

### Starting, background service, and GUI

- **Next time:** run `xestrata` to start right away. Close its window to stop the model.
- **Running while logged in:** `systemctl --user enable --now xestrata` keeps the last configured model running (no
  browser opens). Run `xestrata` once first to configure it.
  Starting that model again (`xestrata` or Start in the GUI) connects to the running server instead of starting a
  second one.
- **GUI (optional):** with `xestrata-gui` installed, open it with `xestrata gui` or from the application menu.
  Without it, everything works through `xestrata` in a terminal and the browser; only the GUI needs .NET 10.
  On distributions without an official .NET 10 package (such as Debian and openSUSE), the GUI is unavailable and
  `xestrata gui` says so and stops.

### Updating, calibrating, switching, and removing

- **Updating:** when a new release is out, XeStrata shows it in the terminal and on the chat page's About tab (it
  checks on start and every six hours while running; `xestrata --check-update` checks immediately).
  If installed from OBS, update with your package manager (`sudo apt update && sudo apt upgrade`, `sudo dnf upgrade`,
  `sudo zypper dup` / `up`, `sudo pacman -Syu`).
  If installed directly from GitHub Releases, download the new package and install it with
  `sudo apt install ./<file>.deb` or `sudo dnf install ./<file>.rpm`.
  Model settings are updated on the next start.
- **Fitting it to your PC:** the engine and setup tune settings from measurements on this PC, so usually nothing is
  needed. `xestrata --calibrate` re-measures some engine settings and keeps the fastest (about 15-30 minutes, longer on
  a slow card; it asks before starting).
- **Measuring its speed:** `xestrata --bench` measures speed and where time goes, writing a record under `records/` in
  the data folder (about 40 minutes; stop any running xestrata first). Nothing is sent anywhere; see
  [docs/BENCH.md](BENCH.md).
- **Changing the package:** on Ubuntu, `sudo apt install` the other package to replace the current one.
  On Fedora, use `sudo dnf swap xestrata-contrib-cuda13.4 xestrata-free`.
- **Removing it:** delete model files, settings, and logs with `xestrata --remove-data` (it shows sizes and asks), then
  remove the package.

```bash
xestrata --remove-data
sudo apt purge xestrata-free                 # Ubuntu / Debian (the package you installed)
sudo dnf remove xestrata-free                # Fedora (the same)
sudo zypper remove xestrata-free             # openSUSE (the same)
sudo pacman -Rns xestrata-free               # Arch Linux (the same)
```

Removing the package without `xestrata --remove-data` leaves the model files and settings in your home folder.

Installing from source with `./setup.sh` is in [docs/BUILD.md](BUILD.md#installing-from-the-source).

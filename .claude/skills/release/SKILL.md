---
name: release
description: Make a GitHub release (and OBS free-package update) of XeStrata in stages - the version, main fast-forwarded to dev, the tag (xe and the version, e.g. xe0.1.39); first the three contrib-llvm packages (Ubuntu 26.04 cuda13.1/cuda12.4, Fedora 45 cuda13.5), the xestrata-gui deb and rpm, and the Windows 7z published on GitHub Releases alongside OBS xestrata-free / xestrata-gui updates with the notes (English then Japanese) and the older releases marked as old, then speed tables on Intel, NVIDIA and AMD GPUs (upstream Strata on all three; Sync-Strata and YASAKANI on NVIDIA and AMD; ComfyUI for images). Only when the user asks for a release (/release).
disable-model-invocation: true
argument-hint: "[VERSION, e.g. 0.1.39 or 0.1.39.1]"
---

# Releasing XeStrata

A release is the annotated tag `xe<VERSION>` on `main`, pushed to origin, a published GitHub release on it, and an OBS (`home:MistVVKs:xestrata`) update for the free packages, made in two stages:

- the preliminary release (先行報): the three contrib-llvm packages (Ubuntu 26.04 `cuda13.1` / `cuda12.4`, Fedora 45 `cuda13.5`), the `xestrata-gui` deb and rpm (Ubuntu 26.04, Fedora 45), the Windows 7z, `SHA256SUMS` and the notes on GitHub Releases, plus `xestrata-free` and `xestrata-gui` updated on OBS (`home:MistVVKs:xestrata`);
- the final release (確定報): the speed tables on an Intel, an NVIDIA and an AMD GPU (against upstream Strata on all three, plus Sync-Strata and YASAKANI on NVIDIA and AMD, and ComfyUI for images) added to the notes.

Rules for the whole run:

- Invoking /release is the user's go-ahead for pushing `main` and the tag and for publishing and updating the release at each stage (the user's decision, 2026-10-09): do not stop to ask.
  Stop and report only when the scan of step 7 finds something not clearly public (then push nothing), a package build fails, or an engine of the speed table does not run.
- `gh` only as `gh release ...` (the one exception to "git commands only" in the user's global instructions); everything else with git.
  Every `gh release` names `--repo MistVVK/XeStrata`: without it gh takes the `upstream` remote (Niko1221/Strata).
  Never print or read gh's token (`gh auth status` shows the account; leave its token lines out).
- GitHub Releases ships the three contrib-llvm deb/rpm packages (`ubuntu26.04` `cuda13.1` and `cuda12.4`, `fedora45` `cuda13.5`; the user's decision, 2026-12-04 — `fedora44` is dropped from GitHub Releases deb/rpm builds), the Windows 7z (a contrib-llvm build for Windows; the user's decision, 2026-10-14), and the Linux GUI `xestrata-gui` for Ubuntu 26.04 and Fedora 45 (one package for every variant, free included). All free Linux packages (`xestrata-free` across 10 distributions and `xestrata-gui` across the 6 .NET 10 distributions) are published on openSUSE Build Service (`home:MistVVKs:xestrata`) only, never built as local `free` deb/rpm packages for GitHub Releases.
- The check of the packages and the 7z is their build alone (the user's decision, 2026-10-07): no CTest, no incus run, no Windows run, unless the user asks for them.
- Work and commits are on `dev` (Japanese commit messages, one logical change per commit, `git add` and `git commit` joined with `&&`). `dev` itself is never pushed; `main` is.
- A tag that has been pushed is never moved or deleted. A mistake after the push is fixed by a new version (the fourth number).

## 1. Check the starting point

```sh
git status --short --untracked-files=no   # must be empty, on dev
gh auth status 2>&1 | grep -v -i token    # logged in to github.com as MistVVK
podman info --format '{{.Version.Version}}' # the package builds run in rootless Podman
git fetch origin main --tags
git merge-base --is-ancestor main dev     # main must fast-forward to dev
git tag -l 'xe*' --sort=-v:refname | head -n 1; git ls-remote --tags origin 'xe*'
```

Stop and report if a tracked file has changes, gh is not logged in, Podman does not answer, or `main` has commits `dev` lacks.
Untracked files (a record not yet committed, for example) may stay: the packages are built from the tag, and the push takes only commits.
The newest `xe*` tag is the previous release (none before the first one).

### Pre-release full gate (before tagging)

Ordinary `dev` landings use the lightweight gate (affected targets, touched Windows `.obj` compile checks, affected tests, and diff lints; see `AGENTS.md`). Before creating the release tag in step 3, run the full gate once on the exact `dev` tip commit (skip if already verified on that exact commit):

- Full builds with `-DSTRATA_WERROR=ON`: `build/free`, `build/contrib-llvm`, and `build/windows` cross full link (`free` may be offloaded to `xestrata-ROCm10`).
- Full test suites: `ctest -j$(nproc)` (including `slow`) on `free` and `contrib-llvm`, `python -m unittest` for `serve/` and `tools/` (the data folder's venv), `dotnet test launcher/Tests`, and `python tools/launcher_i18n.py`.
- Full repository license check: `.lint/venv/bin/reuse --no-multiprocessing lint`.

Note: this gate verifies `dev` prior to tagging; the built release packages and Windows 7z themselves still follow the rule above (build check alone, no CTest/incus/Windows run inside the release packages unless asked).

## 2. The version

The version is `$ARGUMENTS` when given, else the one `CMakeLists.txt` makes from `STRATA_UPSTREAM_VERSION` and `XESTRATA_REVISION` (AGENTS.md, "Packages and versions"); the tag is `xe<VERSION>` (the name the program shows, `STRATA_VERSION_NAME`).
It must not exist yet, locally or on origin.

- A release after integrating a new upstream version takes that version: the integration changes `STRATA_UPSTREAM_VERSION` and sets `XESTRATA_REVISION` back to 1 (`xe0.1.43.1-1`, the packages `0.1.43.1-1`).
- Another release on the same upstream version raises `XESTRATA_REVISION` by one: `xe0.1.43.1-1`, then `xe0.1.43.1-2` (packages `0.1.43.1-2`). Tags before 2026-10-13 have the earlier form (`xe0.1.40.2.1` was 0.1.40.2's second release; AGENTS.md, "Packages and versions").

When the version changes, change `XESTRATA_REVISION` and every place that shows the version name (`git grep -n 'xe<OLD>'`: docs/XE), Japanese and English files in the same commit, and commit on `dev` (`版を xe<VERSION> にする`).
A new version makes conversations saved by `--conversation-save` under the old one unreadable (the engine version is part of their identity): the notes say so.

## 3. main and the tag

```sh
git fetch . dev:main                      # fast-forwards main to dev without checking it out
git tag -a xe<VERSION> -m "XeStrata xe<VERSION>" main
```

Both stay local until step 8.

## 4. The contrib-llvm packages

```sh
setsid nohup .claude/skills/release/scripts/build-packages.sh xe<VERSION> contrib >/dev/null 2>&1 </dev/null &
```

It builds the three contrib-llvm deb/rpm variants, the Windows 7z and the window's packages from the tag one after another (`ubuntu26.04` `cuda13.1` and `cuda12.4`, `fedora45` `cuda13.5`, `windows` `cuda12.4`: the 7z all cross-built in Ubuntu 26.04; `ubuntu26.04` `gui` and `fedora45` `gui`: a minute each; docs/BUILD.md), each in a clean container, and gathers them with `SHA256SUMS` in `build/release/xe<VERSION>/`. Free Linux packages are published via OBS (`home:MistVVKs:xestrata`) only.
Wait on the PID in `build/release/xe<VERSION>/build-contrib.pid` (`kill -0`) and follow `summary-contrib.txt` (a Monitor that prints its new lines, re-armed every 30 minutes); never wait on `pgrep -f`, which matches the waiting shell.
On `FAILED`, report the end of the variant's log in `logs/`; the fix is an ordinary change on `dev`, after which delete the local tag (`git tag -d xe<VERSION>`) and go back to step 3 (only while the tag has not been pushed).

Steps 5 and 6 are done while it builds.

## 5. The release notes

Write `build/release/xe<VERSION>/NOTES.md`: the English section first, then the same content in Japanese (the user's decision, 2026-10-12), under a first line linking the two: `[English](#english) | [日本語](#日本語)`.

- What changed for users since the previous release tag (`git log --no-merges <previous>..xe<VERSION>`; for the first release, since `origin/main`), grouped by what a user notices, not a list of commits.
- How to install: aligned with `docs/INSTALL.md` / `docs/INSTALL.ja.md` and README's install section (the user's decision, 2026-12-02), in this three-way order (a change to one goes into the other):
  1. **Linux without an NVIDIA GPU (OBS — `xestrata-free` + optional GUI `xestrata-gui`)**: openSUSE Build Service repository (`https://download.opensuse.org/repositories/home:/MistVVKs:/xestrata/`) for Debian 13, Ubuntu 24.04 / 26.04 / 26.10, Fedora 44 / 45, openSUSE Leap 16.1 / Slowroll / Tumbleweed and Arch Linux. Install `xestrata-free` (and `xestrata-gui` as well when using the GUI: in Japanese, 「GUI も使う場合は `xestrata-gui` を一緒に入れます」 — use "GUI", not 「窓」), then run `xestrata --setup`. Point to `docs/INSTALL.md` / `docs/INSTALL.ja.md` for each distribution's repository registration commands.
  1. **Linux with an NVIDIA GPU or a distribution not on OBS**: first **Podman** (recommended for NVIDIA GPUs and distributions not on OBS: the Podman commands, `export PODMAN_COMPOSE_PROVIDER=podman-compose` among them, then its podman-compose, GPU and host lines; do not add a note recommending Podman/contrib-llvm for Intel oneMKL), then **apt / dnf (GitHub Releases `contrib-llvm` direct packages)** (the four numbered steps: download from the table with `SHA256SUMS`, `sha256sum -c SHA256SUMS --ignore-missing`, `sudo apt install ./…deb` or `sudo dnf install ./…rpm` with the release's file names, `xestrata --setup`, which shows the GPU makers' packages that are missing and the command that installs them: AGENTS.md, "Packages and versions", the notes do not list them; then the package table: Intel, AMD (RDNA2 or later), NVIDIA (Turing or later): `xestrata-contrib-cuda13.1` on Ubuntu 26.04 and `xestrata-contrib-cuda13.5` on Fedora 45; Intel, AMD (RDNA2 or later), NVIDIA Pascal and Volta: `xestrata-contrib-cuda12.4` on Ubuntu 26.04; then the optional GUI `xestrata-gui`: installed with `sudo apt install ./xestrata-gui_…deb` or `sudo dnf install ./xestrata-gui-…rpm` beside the main package, the distribution's .NET 10 runtime coming with it; `xestrata gui` opens it).
  1. **Windows**: download `XeStrata-<VERSION>-windows-x64.7z`, start `xestrata.exe`; what it needs, the GPUs, where things go.
- When the version changed: saved conversations from another version are not read.

Shape the notes with the user's `i-have-adhd` skill (the user's decision, 2026-10-09): read its `SKILL.md` in the user's skills folder (`~/.claude/skills/i-have-adhd/` or `~/.codex/skills/i-have-adhd/`; it cannot be invoked as a tool) and follow its rules for the reader of the notes.
In short, for when it is not there:

- The first lines are what to do: which package to download for which GPU, and the install commands, as a numbered list.
- What changed, as what now works or is faster, in concrete terms (numbers where measured), ranked, at most five items a group.
- No preamble, recap or closing, no tangents; facts only, no plans or alternatives (the stage line excepted).

Each section starts with the warnings below (the user's decision, 2026-10-21; AGENTS.md, "Intel Graphics Compiler"), then a line of the stage: 先行報: upstream との速さの比較は後で足す / Preliminary: the speed comparison with upstream follows.
The first paragraph is the IGC bug, the second the Level Zero driver's, the third Ubuntu's 7.0.0 kernel from ABI 40 on: they stay while Ubuntu 26.04 or Debian 13 ships an IGC from 2.27 to 2.30, while Ubuntu 26.04 ships a compute-runtime older than 26.22, and while Ubuntu 26.04's resolute kernel carries the one-sided drm/pagemap backport; the user decides when they go.
They name Podman, Fedora 44 or 45 and - on Ubuntu 24.04/26.04 with the HWE kernel - Intel's graphics PPA (xestrata --setup prints its commands) as the way out; the third paragraph's way out is Ubuntu 26.04's HWE kernel (`linux-hwe-7.3`), Fedora 44 or 45, or an older kernel instead, since a container runs on the host's kernel and is no escape there.

```markdown
> [!WARNING]
> **Intel Arc B-series, Lunar Lake and Panther Lake on Linux:** the Intel graphics compiler (IGC) 2.27 to 2.30, which Ubuntu 26.04 and Debian 13 ship, miscompiles some GPU code. XeStrata turns the affected optimization off by itself, at a cost of up to 10% in the decode of short prompts. For full speed, install with **Podman** (below; its image brings a fixed IGC), use **Fedora 44 or 45** (Fedora 45's IGC is 2.41), or - on Ubuntu 24.04/26.04 with the HWE kernel - update the driver from Intel's graphics PPA: `xestrata --setup` prints the commands.
>
> **Every Intel GPU, a separate bug:** a compute-runtime older than 26.22 (Ubuntu 26.04 ships 26.05) can refuse device memory while the card's VRAM is free: the engine then fails to start, and only a reboot brings the card back. This release makes the engine retry the cache in pieces when the driver refuses the one big allocation, and start with what the card gives. The way out is the same: update the driver (26.22 or later), or use Fedora 44 or 45 / Podman. On Ubuntu 24.04/26.04 with the HWE kernel, `xestrata --setup` stops before starting and prints the PPA commands; `--old-driver` starts anyway.
>
> **Ubuntu 26.04's kernel 7.0.0 from ABI 40 on, on Intel Arc GPUs:** the kernel's drm/pagemap bug can crash the kernel (Oops) or leak memory silently when the xe driver's SVM moves a page. XeStrata works around nothing; switch to Ubuntu 26.04's **HWE kernel (`linux-hwe-7.3`)**, use **Fedora 44 or 45**, or stay on a kernel without the error (Ubuntu's 7.0.0-38 or earlier). A container (Podman, incus) runs on the host's kernel, so it is no escape.
```

```markdown
> [!WARNING]
> **Linux の Intel Arc B シリーズ・Lunar Lake・Panther Lake:** Ubuntu 26.04 と Debian 13 が入れる Intel のグラフィックスのコンパイラー（IGC）2.27〜2.30 は、GPU のコードの一部を誤ってコンパイルします。XeStrata は該当する最適化を自動で切るので動きますが、短い prompt の decode が最大 10% 遅くなります。本来の速さで使うには、**Podman** で入れる（下の手順。中の IGC は直った版です）、**Fedora 44 か 45**（45 は 2.41 です）を使う、または Ubuntu 24.04/26.04 で HWE カーネルなら Intel の graphics PPA でドライバーを更新してください（`xestrata --setup` がコマンドを出します）。
>
> **すべての Intel GPU に、別の不具合:** 26.22 より古い compute-runtime（Ubuntu 26.04 は 26.05 を入れます）は、カードの VRAM に空きがあっても GPU メモリの確保を断ることがあります。エンジンは起動に失敗し、カードは再起動しないと戻りません。この版から、エンジンは一括の確保を断られたときに expert cache を小分けで取り直し、確保できた分だけで起動します。抜け道は同じで、ドライバーを 26.22 以降に更新するか、Fedora 44 か 45 / Podman を使ってください。Ubuntu 24.04/26.04 で HWE カーネルなら、`xestrata --setup` は起動の前に止まって PPA のコマンドを出します（`--old-driver` でそのまま起動できます）。
>
> **Ubuntu 26.04 のカーネル 7.0.0 の ABI 40 以降、Intel Arc GPU で:** カーネルの drm/pagemap の誤りにより、xe ドライバーの SVM がページを移すとカーネルが落ちたり（Oops）、メモリーが黙って漏れたりします。XeStrata は何も回避しません。Ubuntu 26.04 の **HWE カーネル（`linux-hwe-7.3`）** に切り替えるか、**Fedora 44 か 45**、または誤りのないカーネル（Ubuntu の 7.0.0-38 以前）を使ってください。コンテナ（Podman、incus）はホストのカーネルで動くので抜け道になりません。
```

Show the notes to the user.

## 6. The AMD machine

The AMD GPU is in another machine, so its part of the speed table (step 9) is prepared now; its container (step 9, "The container") is made there as soon as the Fedora 45 rpm is in `build/release/xe<VERSION>/` (the packages are built one after another, so it is there before `ALLDONE`), and it measures while the development machine waits for the packages.
Where the AMD machine is, where its Podman runs, its data folder and a folder with room for the container's work: `LOCAL.md` in the repository root, kept out of git; when it is missing, ask the user and write the answer there.
Copy over now what the container takes besides the rpm: the tag's tree (`git archive xe<VERSION>`, as a tar), upstream's tree at its newest release tag (`git ls-remote --tags --refs upstream 'v*' | sed 's#.*refs/tags/##' | sort -V | tail -n 1`; not `git tag -l 'v*'`, which also lists other remotes' tags (Project Maya's `upstream-maya` has v1.0.x)), Sync-Strata's engine tree (`hiruhiru2005/sync-strata-engine` at its newest Linux release tag, or the newest Radeon release/tag when AMD fixes are ahead of it), YASAKANI's tree (`yasakani-dev/yasakani` at its newest release tag once it ships a runnable AMD HIP runtime), and the prompts and continuations (step 9).

## 7. Scan what the push would publish

```sh
git fetch origin main
.claude/skills/release/scripts/prepush-scan.sh origin/main..main
```

It runs gitleaks over each commit's changes and looks in every added line for this PC's paths, user and host names, private IP addresses, e-mail addresses other than the public author address, and for recordings and files over 5 MB.
Judge each finding: third-party license texts, upstream's code and version numbers are public; a real secret or anything of this PC is not.
For anything not clearly public, stop and report it with the commit and file; do not push.

## 8. The preliminary release (先行報)

When `summary-contrib.txt` ends with `ALLDONE`: `build/release/xe<VERSION>/` holds the three contrib-llvm packages (two `.deb` for Ubuntu 26.04 `cuda13.1`/`cuda12.4`, one `.rpm` for Fedora 45 `cuda13.5`), the two `xestrata-gui` packages (a `.deb`, a `.rpm`), the Windows `.7z` and `SHA256SUMS`, and `(cd build/release/xe<VERSION> && sha256sum -c SHA256SUMS)` passes.

```sh
git push origin main
git push origin xe<VERSION>
d=build/release/xe<VERSION>
gh release create xe<VERSION> --repo MistVVK/XeStrata --verify-tag --title "XeStrata xe<VERSION>" --notes-file "$d/NOTES.md" \
  "$d"/*.deb "$d"/*.rpm "$d"/*.7z "$d/SHA256SUMS"
gh release view xe<VERSION> --repo MistVVK/XeStrata --json url,isDraft
```

Retry a push only for a network failure (up to four times, waiting 2, 4, 8, 16 s).
`--verify-tag` makes gh refuse rather than create a tag of its own.
Report the release's URL, then make the development machine's container for step 9.
A wrong asset or note is fixed with `gh release upload --clobber`, `gh release delete-asset` or `gh release edit --notes-file`.

### The older releases

Once the new release is published (it is then the latest), mark every older one:

```sh
gh release list --repo MistVVK/XeStrata --limit 1000 --json tagName,isLatest -q '.[] | select(.isLatest | not) | .tagName' |
  while read -r t; do .claude/skills/release/scripts/mark-old.sh "$t"; done
```

`mark-old.sh` puts a warning at the top of a release's notes, in English and Japanese, that sends the reader to the latest release (`releases/latest`, so a note put in before stays right); a release that has it already is left as it is, so in practice only the previous release changes.

### OBS (`xestrata-free` and `xestrata-gui`)

Update the OBS project `home:MistVVKs:xestrata` from the release tag `xe<VERSION>` so all 10 Linux distributions publish the new `xestrata-free` and `xestrata-gui` packages (`xestrata-intel-llvm` is also published and stays untouched unless `tools/intel_llvm_build.py` or `third_party/main/intel-llvm/patches/` changed; only `xestrata-rocm7-stubs` keeps `<publish><disable/></publish>`):

```sh
python3 tools/package/obs/prepare.py --ref xe<VERSION> --only free gui
for pkg in xestrata-gui xestrata-free; do
  co="build/obs/osc-checkout/$pkg"
  rm -rf "$co"
  osc co -o "$co" home:MistVVKs:xestrata "$pkg"
  find "$co" -maxdepth 1 -type f ! -name '.*' -delete
  for f in "build/obs/$pkg"/*; do [ "$(basename "$f")" = "_meta" ] && continue; cp -a "$f" "$co/"; done
  (cd "$co" && osc addremove && osc commit -m "$pkg <VERSION>")
done
osc results home:MistVVKs:xestrata
```

Keep all `osc` checkouts under `build/obs/` (ignored by git), never read or display `~/.config/osc/oscrc`, and verify no non-public e-mail address appears in the generated `.spec`, `.dsc`, `debian.changelog` or `PKGBUILD`.

## 9. The speed table

The release measured on each maker's GPU, on Linux (the Windows 7z is not measured): the Intel Arc Pro B70 and the RTX 4070 in the development machine, the RX 9060 XT in the AMD machine (step 6).
Each model compares against the reference engine for that GPU (the user's decision of 2026-12-04):

- **IQ3_XXS (`generate`, `serve` and everyday use)**: XeStrata against upstream Strata's newest release tag at release time (even for a revision release whose integrated upstream version did not change) on all three GPUs (`sycl/` on Intel B70, CUDA on NVIDIA RTX 4070, HIP on AMD RX 9060 XT).
- **Sync-M (`generate`)**: XeStrata alone on Intel B70 (Sync-Strata does not support Intel GPUs); XeStrata against **Sync-Strata** (`hiruhiru2005/sync-strata-engine`, newest Linux release tag) on NVIDIA RTX 4070 (CUDA) and AMD RX 9060 XT (HIP).
- **Qwen3.8-27B YASAKANI + Loop + QSA**: XeStrata alone on Intel B70 (YASAKANI does not support Intel GPUs); XeStrata (`+ Loop + QSA`) against **YASAKANI** (`yasakani-dev/yasakani`, newest release tag, running its supported `+ Loop` without QSA) on NVIDIA RTX 4070 (CUDA) and AMD RX 9060 XT (HIP once YASAKANI ships a runnable AMD HIP host runtime; until then, XeStrata alone with `-` in YASAKANI's columns).
- **image generation**: XeStrata against **ComfyUI** on all three GPUs.

If a comparison engine's newest release tag (upstream Strata, Sync-Strata, or YASAKANI) is the same tag already measured under the same container and script conditions in a previous release record, that engine's recorded medians (from its raw logs) may be reused and only XeStrata measured (`UP=true` for `bench.sh`, `UP=none` / `UP_ROOT=none` for the Python scripts).
The four tiers (`1K`, `4K`, `32K`, `262K`, unified across all three models by the user's decision of 2026-12-03 so Twindex activates on all three GPUs while keeping the run to four tiers) and the settings of the 2026-10-04-speed-matrix record (what setup writes for each context, 256 greedy tokens), with one change (the user's decision of 2026-10-12): KV streaming (`--kv-resident`) only where setup writes it on the machine, from 64K when the RAM holds the KV cache beside the model; its `prompts.py`, now `.claude/skills/release/scripts/prompts.py`, writes the prompts (`python .claude/skills/release/scripts/prompts.py <pack> <ids folder>`).
From 2026-10-16 (the user's decision) both engines follow the same continuation of each prompt (`--spec-follow <ids folder>/<tier>.follow`): an engine's own greedy text splits from another's within tens of tokens, and the drafts' acceptance on the text it splits into moved decode by up to 20%, so a table of each engine's own text measured which text it fell into.
The continuations are written once, with the prompts, by `scripts/follow.sh` (`XE=... DATA=<data> IDS=<ids folder> XE_PROFILE=... follow.sh`: XeStrata's 256 greedy tokens with the BF16 hyper-connection read) and kept, so every release compares on the same text; copy them with the prompts to the AMD machine. `bench.sh` refuses to run without them.
The tables of releases before xe0.1.44.1 timed each engine's own text and do not compare with later ones in decode. The serve and everyday tables below keep each engine's own text (`--spec-follow` is not for `--serve`).
The table's method stays fixed from release to release so the releases compare: the upstream merge's measurements (/upstream-sync) have scripts of their own, and a change to them does not change this table.

### The container

Every table of this step runs in a disposable Fedora 45 container of rootless Podman (the user's decision of 2026-11-05; Fedora 44 until the release that first moved it, 2026-11-18), one on each machine, made for the release by `scripts/podman-bench.sh` and removed with its images and its work folder once all three GPUs' tables are done (step 10), or as soon as something fails (made again from the start after the fix).
The container moved from Fedora 44 to 45 with this skill's change (2026-11-18): the first release measured in it says so in its notes (Fedora 45 の入れ物 / the Fedora 45 container), and its tables do not compare one to one with the 44 container's releases - when such a comparison is wanted, measure the previous release once in both containers (the user's decision, 2026-11-18). It holds:

- XeStrata: the release's Fedora 45 rpm (`build/release/xe<VERSION>/xestrata-contrib-cuda13.5-*.rpm`) installed by `container/` as a user's Podman install gets it, with the GPU makers' libraries its `BUILD.json` records: the engine `/usr/lib64/xestrata/engine/xestrata-engine`, its tree (`serve/`, `setup.py`) `/usr/share/xestrata`, its profile `/usr/share/xestrata/data/expert-profile.bin`.
  One GPU at a time with `ONEAPI_DEVICE_SELECTOR` (`level_zero:*` for the B70, `cuda:*` for the RTX 4070).
- upstream: a copy of its newest release tag's tree, built in the same container (`scripts/podman/up_build.py`) by its own setup.py's functions: `build_engine` (CUDA, with NVIDIA's toolkit from its Fedora 44 repository - the only one so far, which the Fedora 45 image uses as well; switch when NVIDIA publishes one of Fedora 45's own) or `build_engine_hip` (HIP, with the development packages of the ROCm the image runs).
  On Intel its `sycl/` port, built by its `sycl/tools/build.sh` with the oneAPI DPC++ its docs/INTEL.md names (from Intel's repository; `AOT=<device>`: `LOCAL.md`) and run through `scripts/up-sycl.sh` with `UP_SYCL_DIRECT=1`: without its own image, but as its setup configures an Intel card (the arguments get what its `sycl/setup_intel.py` writes: the xe cards' expert profile, the streamed experts, KV streaming from 64K, the VRAM reserve, the prompt chunks; the engine the run-time switches of its `sycl/serve/strata-sycl.sh`).
- Sync-Strata (NVIDIA and AMD): a copy of `hiruhiru2005/sync-strata-engine`'s newest Linux release tag's tree, built in the same container (`scripts/podman-bench.sh sync-strata <tree> nvidia|amd`, calling `up_build.py --no-image`) by its own `setup.py`'s `build_engine` (CUDA) or `build_engine_hip` (HIP), writing `$WORK/sync-strata-<maker>/UP.env`.
- YASAKANI (NVIDIA, and AMD once it ships a runnable HIP host runtime): a copy of `yasakani-dev/yasakani`'s newest release tag's tree, built in the same container (`scripts/podman-bench.sh yasakani <tree> nvidia`) with CMake and the container's CUDA toolkit into `libyskn.so` for the card's compute capability, writing `$WORK/yasakani-<maker>/YSKN.env`.

Why one container for all engines, not upstream's own `sycl/` image: the tables compare the engines, so they run on the same OS with the same GPU drivers' user space (Level Zero and the IGC, ROCm, the CUDA runtime; NVIDIA's driver libraries are the host's through CDI, the same for every engine).
Upstream's `sycl/` image is another OS with its own IGC and compute-runtime; the tables of the releases before this change ran XeStrata on each machine's own drivers, and do not compare with these one to one.

The machine's facts the commands take (`LOCAL.md`): `<data>`, a folder on a disk with room for the work (about 50 GB: the images' build and upstream's builds), upstream's `AOT` device for the B70, and on the AMD machine where its Podman runs.
Set the machine's measuring mark (`LOCAL.md`) before `image` and remove it after `clean`; no other work on a machine while it measures (no build, no other engine).

```sh
o=<data>/records/bench-results/<date>-release-xe<VERSION>   # outside git (the user's decision of 2026-10-11)
s=<tag tree>/.claude/skills/release/scripts                 # the tag's tree: a worktree of xe<VERSION>, or its git archive on the AMD machine
export ID=xe<VERSION> WORK=<work>/xestrata-bench-xe<VERSION> MAKERS="intel nvidia"   # the AMD machine: MAKERS=amd
$s/podman-bench.sh image build/release/xe<VERSION>/xestrata-contrib-cuda13.5-*.rpm
DATA=<data> OUT=$o MOUNTS="<ids> <ids-serve>" $s/podman-bench.sh start
$s/podman-bench.sh xe                                                # prints XE=... XE_PROFILE=... (also $WORK/XE.env)
AOT=<device> $s/podman-bench.sh upstream <upstream's tree> intel      # prints UP=... UP_PROFILE=... (also $WORK/upstream-intel/UP.env)
$s/podman-bench.sh upstream <upstream's tree> nvidia
$s/podman-bench.sh sync-strata <sync-strata-engine tree> nvidia        # the AMD machine: ... amd ($WORK/sync-strata-<maker>/UP.env)
$s/podman-bench.sh yasakani <yasakani tree> nvidia                     # NVIDIA (and AMD once runnable; $WORK/yasakani-<maker>/YSKN.env)
$s/podman-bench.sh run env XE=... UP=... ... bash $s/bench.sh $o B70   # each of the tables below, so
$s/podman-bench.sh clean                                             # after the last GPU, or after a failure
```

In the container, `XE`, `XE_PROFILE`, `XE_ROOT` and `XE_LIB_DIRS` as `xe` printed them (the installed engine `/usr/lib64/xestrata/engine/xestrata-engine` with the library folders setup gives it, oneMKL's among them: without them oneMath falls back to XeStrata's own kernels on Intel), and `PY=python3`; `UP`, `UP_PROFILE`, `UP_ROOT` (and `UP_TREE`, `UP_SYCL_DIRECT` for the sycl/ port) as `upstream` printed them, each maker's in its own `$WORK/upstream-<maker>/`.
`run` starts the command in the running container (`podman exec`): run each table's command through it, in the background as before (`setsid nohup ... &`), and follow its output; a run stopped from outside is stopped by `clean`, not by killing the `podman exec`.

```sh
$s/podman-bench.sh run env XE=... UP=... XE_PROFILE=... UP_PROFILE=... DATA=<data> IDS=<ids> bash $s/bench.sh $o B70
python $s/bench-collect.py $o xe<VERSION> <upstream tag>
```

`bench.sh` runs a warm-up per engine, then each tier twice per engine with the engines alternating; `bench-collect.py` writes `matrix.json` and the tables (the medians), one pair per GPU. It also lists, per GPU, the downgrades XeStrata's runs said (`xestrata: downgrade KEY:`: a library the build and the GPU promise that the engine could not take, so it ran a slower path): a release does not go out with one nobody expected - find why first.
A cell that does not fit the GPU's or the machine's memory stays `-` with the reason in the record; an engine that does not start at all stops the run (report it).
`bench.sh` stops upstream once it is plainly at 10 tok/s or less; such a cell is `too slow`: not measurable, written 計測不能（低速）/ not measurable (too slow) in the notes, with a line saying upstream was stopped at 10 tok/s or less.

### serve and everyday use

Beside that table, two smaller ones on the same GPUs and engines, closer to what a user meets, by the upstream merge's scripts (`tools/bench_core.py`), cut down to about 40 minutes a GPU (the AMD machine measures meanwhile): `xestrata-engine --serve` at 32K, sampled at temperature 0.7, and the engines' own `serve/server.py` with the Japanese chat and the coding agent; two rounds each, the engines alternating, each engine writing its own text.
They go into `$o/serve/`, apart from the table's `matrix.json`; the prompts come from the merge's `sync_prompts.py` (its 32K is the table's 32K, and it writes the follow-up questions).

```sh
u=<tag tree>/.claude/skills/upstream-sync/scripts; r="$s/podman-bench.sh run env"
python $u/sync_prompts.py <pack> <ids-serve>                                   # once
$r XE=... UP=... XE_PROFILE=... UP_PROFILE=... DATA=<data> IDS=<ids-serve> TIERS=32k MODES=t07 ROUNDS=2 \
  python3 $u/bench_serve.py $o/serve <GPU>
$r XE=... UP=... XE_ROOT=/usr/share/xestrata UP_ROOT=... XE_PROFILE=... UP_PROFILE=... DATA=<data> PY=python3 \
  ROUNDS=2 CONVS="chat-ja agent" python3 $u/bench_usage.py $o/serve <GPU>
python $u/sync_collect.py $o/serve xe<VERSION> <upstream tag>                 # matrix-serve.json, matrix-usage.json
```

`XE` and `UP` are as above, and so are `XE_ROOT` and `UP_ROOT` (their `serve/server.py`); everyday use runs at a 262144 context with what setup writes for it.

### Sync-M

And one more on the same three GPUs (replacing Gyro-M, the user's decision of 2026-12-03; `<data>/models/sync/{sync-m,sync-shared}` is kept permanently on both the development machine and the AMD machine): Qwen3.8-Flash-Next Sync-M (`<data>/models/sync/sync-m` with `<data>/models/sync/sync-shared/native-gguf/Qwen3.8-Flash-Next-Sync-common.gguf` and `mtp-rt`), generate at `1K`, `4K`, `32K` and `262K` by the upstream merge's `bench_generate.py`, two rounds:

- **Intel (B70)**: XeStrata alone (`UP=none`; Sync-Strata does not support Intel GPUs).
- **NVIDIA (RTX 4070) & AMD (RX 9060 XT)** (the user's decision of 2026-12-04): alternating with **Sync-Strata** (`UP` and `UP_PROFILE` from `$WORK/sync-strata-<maker>/UP.env`, built in the same container with CUDA on NVIDIA and HIP on AMD; `UP=none` if reusing recorded Sync-Strata medians for the same tag).

```sh
S=<data>/models/sync/sync-shared/native-gguf/Qwen3.8-Flash-Next-Sync-common.gguf
# Intel (B70): UP=none UP_PROFILE=$XE_PROFILE; NVIDIA/AMD: UP and UP_PROFILE from $WORK/sync-strata-<maker>/UP.env
$r XE=... UP=... XE_PROFILE=... UP_PROFILE=... DATA=<data> \
  IDS=<ids-serve> PACK=<data>/models/sync/sync-m NATIVE=$S PLE=$S EXTRA="--mtp <data>/models/sync/sync-shared/mtp-rt" \
  TIERS="1k 4k 32k 262k" ROUNDS=2 python3 $u/bench_generate.py $o/sync-m <GPU>
python $u/sync_collect.py $o/sync-m xe<VERSION> <sync-strata tag or none>       # matrix.json, the tables
```

### Qwen3.8-27B YASAKANI + Loop + QSA

And one more on the same three GPUs (the user's decision of 2026-12-03, updated 2026-12-04 for NVIDIA and AMD comparison against YASAKANI): Qwen3.8-27B YASAKANI (`.yskn`).

- **XeStrata (all three GPUs)**: launched via its sibling wrapper `.gguf` carrying `xestrata.yskn.file` with both the Looped-Qwen3.8-27B adapter (`v3.1/ckpt_200.safetensors`, `--loop-passes 3`, `model-mtp.safetensors`) and the QSA indexer (`qsa-indexers.safetensors`, `--qsa on`).
- **Intel (B70)**: XeStrata alone (YASAKANI does not support Intel GPUs).
- **NVIDIA (RTX 4070) & AMD (RX 9060 XT)**: compare side by side against **YASAKANI** (`yasakani-dev/yasakani`, newest release tag, built in the same container as `libyskn.so` via `podman-bench.sh yasakani`), with YASAKANI running its supported scope (**Loop on (`--loop 3`), without QSA**, as YASAKANI does not implement QSA).
  On AMD, while YASAKANI's HIP backend lacks a runnable host runtime (e.g. `v0.6.0` ships experimental HIP kernels only), measure XeStrata alone and record `-` in YASAKANI's columns (noting AMD unsupported in the record and release notes); once YASAKANI ships a runnable AMD HIP runtime, build and run it in the AMD container.
  If the same YASAKANI tag was already measured under the same container and script conditions in a previous release record, its medians may be reused and only XeStrata measured.

Run `qwen38_27b_quality` on cards with 16 GB or more VRAM and `qwen38_27b_light` on 12 GB cards (e.g. RTX 4070; fallback to `light` if `quality` does not fit), at `1K`, `4K`, `32K` and `262K` (`<ids>/1k.ids`, `4k.ids`, `32k.ids`, `262k.ids`), 256 greedy tokens, warm-up then two rounds (alternating where compared with YASAKANI; median; any tier that does not fit stays `-` with the reason in the record), into `$o/qwen38-27b-yskn-loop-qsa/`.

### image generation (vs ComfyUI)

And one more on the same GPUs (the user's decision of 2026-12-03): two 1024x1024 image models compared against **ComfyUI** (not upstream `sd-cli`):

- **Qwen-Image-2.1-Turbo** (8 steps, `Q8_0`, `Q6_K` on a 12 GB card) — XeStrata (`bench_image.py`, `UP_ROOT=none`) vs ComfyUI (`bench_comfy.py`, `int8_convrot`).
- **P-H3 (`p-h3-image`)** (`p-image-oss_w4a8.safetensors` + `p-image-oss_text_encoder_w4a8.safetensors` + `p-image-oss_vae_int8_convrot.safetensors`) — XeStrata vs ComfyUI (using its workflow under `<data>/models/p-h3-image/workflows/`).

Each engine runs warm (one warm-up image, then two measured images; median). Because Fedora 45's Python 3.15 lacks prebuilt wheels for several ComfyUI dependencies, run the ComfyUI arm on the host (`~/ComfyUI` with `.venv-intel` / `.venv-cuda`, without XeStrata's `LD_LIBRARY_PATH`); on a machine without ComfyUI installed, record XeStrata alone and mark ComfyUI `-`.

The record goes into `$o/`, in the data folder and never into git (XeStrata's own measurements are not shared, the user's decision of 2026-10-11): a README (the machines, the container (its Fedora 45 and the versions of the GPU libraries in it: the IGC, the compute-runtime, ROCm, the CUDA toolkit), all measured engines' tags, commits and builds (XeStrata, upstream Strata, Sync-Strata, YASAKANI, ComfyUI), the method, the tables and what the numbers say), `matrix.json`, `serve/` (its `matrix-serve.json`, `matrix-usage.json` and runs), `sync-m/` (its `matrix.json` and runs), `qwen38-27b-yskn-loop-qsa/` (its summary and runs), `image/` and `image-ph3/` (their `matrix-image.json`, runs and images, ComfyUI's commit), and the logs in `runs/` with this PC's paths written as `<repo>` and `<data>` (as the speed-matrix record does).
It is not committed; the release notes carry the tables.

## 10. The final release (確定報)

The final release is reached a GPU at a time (the user's decision, 2026-10-11): as soon as one GPU's tables are complete (its `IQ3_XXS` generate table, its `Sync-M` table, its serve and everyday table, its Qwen3.8-27B YASAKANI + Loop + QSA table, and its image table against ComfyUI), add them to the notes (English and Japanese sections) and update the release (`gh release edit`, below), without waiting for the other GPUs.

- The comparison section comes after the notes' other sections: its opening lines (the engines' versions, the model, the method), then the note on temperatures and what counts as equal (below) right after them, once, then the GPUs in a fixed order, the B70, the RTX 4070, the RX 9060 XT, each as its tables are done.
- While some are missing, one line under the done ones names them: B70・RTX 4070: 計測中（後で足す） / B70, RTX 4070: being measured (added later).
- The first update replaces the preliminary stage line with that section; when the last GPU is in, the line of the missing GPUs goes too.
- When all three GPUs' tables are in, remove the containers on both machines (`podman-bench.sh clean`, which ends with `clean: ... removed` and lists anything left), then the tag's tree each used (the worktree with `git worktree remove`, the archive on the AMD machine).
- Report the release's URL and the GPU's tables at each update.

The tables:

The notes' `generate` table is one per GPU, from `bench-collect.py`'s medians (the record's README keeps `bench-collect.py`'s own tables): a row per tier, named by the model's weight type and the length (`IQ3_XXS 1K`), and for prefill and then decode three columns (the LLM terms, in both languages; the user's decision, 2026-10-11): XeStrata's value, upstream's, and the difference (the value columns named with the engine and its version, `XeStrata xe0.1.43.1-1`, `upstream v0.1.41`), marked ✅ where XeStrata is faster and ❌ where it is slower: prefill as a ratio (`✅ 2.1 倍`, `✅ ×2.1`), decode as a percentage (`✅ +14%`; slower: `❌ −3%`).
Below `IQ3_XXS`, **Sync-M** has its own table from `sync-m/`'s medians (`Sync-M 1K`, `Sync-M 4K`, `Sync-M 32K`, `Sync-M 262K`): on NVIDIA and AMD, the same 7-column comparison format against `Sync-Strata <tag>`; on Intel B70, a 3-column XeStrata-only table (Sync-Strata does not support Intel).
Within ±1% (either way) the two count as equal: `≒ 同等（−0.1%）` / `≈ equal (−0.1%)`, for prefill as well.
A value upstream was stopped in is 計測不能（低速） / not measurable (too slow), its difference `✅`, with the line saying upstream was stopped at 10 tok/s or less; a value that does not fit or an unsupported backend stays `-`.
Above each GPU's tables: the GPU (and its memory) and which builds of the comparison engines it ran (`sycl/`, CUDA, HIP; naming `upstream`, and on NVIDIA/AMD also `Sync-Strata` and `YASAKANI`).
Each table has a heading line with its temperature and comparison target:

- **generate**（IQ3_XXS、温度 0、トークン/秒、対 upstream） / **generate** (IQ3_XXS, temperature 0, tokens/s, vs upstream)
- **Sync-M**（温度 0、トークン/秒、対 Sync-Strata） / **Sync-M** (temperature 0, tokens/s, vs Sync-Strata) on NVIDIA and AMD; **Sync-M**（温度 0、トークン/秒、XeStrata 単独） / **Sync-M** (temperature 0, tokens/s, XeStrata only) on Intel
- **serve と通常使用**（IQ3_XXS、温度 0.7） / **serve and everyday use** (IQ3_XXS, temperature 0.7)
- **Qwen3.8-27B YASAKANI + Loop + QSA**（温度 0、トークン/秒、対 YASAKANI） / **Qwen3.8-27B YASAKANI + Loop + QSA** (temperature 0, tokens/s, vs YASAKANI) on NVIDIA and AMD; **Qwen3.8-27B YASAKANI + Loop + QSA**（温度 0、トークン/秒、XeStrata 単独） / **Qwen3.8-27B YASAKANI + Loop + QSA** (temperature 0, tokens/s, XeStrata only) on Intel

```markdown
**AMD Radeon RX 9060 XT (16 GB)**: upstream v0.2.24・Sync-Strata sync-0.1.4 は HIP 版（YASAKANI は AMD 未対応のため XeStrata 単独）

**generate**（IQ3_XXS、温度 0、トークン/秒、対 upstream）

| 形式・長さ | prefill XeStrata xe0.2.24-1 | prefill upstream v0.2.24 | 差 | decode XeStrata xe0.2.24-1 | decode upstream v0.2.24 | 差 |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| IQ3_XXS 1K | 509 | 295 | ✅ 1.7 倍 | 48.8 | 46.8 | ✅ +4% |

**Sync-M**（温度 0、トークン/秒、対 Sync-Strata）

| 形式・長さ | prefill XeStrata xe0.2.24-1 | prefill Sync-Strata sync-0.1.4 | 差 | decode XeStrata xe0.2.24-1 | decode Sync-Strata sync-0.1.4 | 差 |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| Sync-M 1K | 600 | 550 | ✅ 1.1 倍 | 55.0 | 52.0 | ✅ +6% |
```

Below each GPU's table, its serve and everyday table from `serve/`'s medians, with the same columns (XeStrata, upstream, difference): a row per measure, prefill as a ratio, the rest as percentages, the wait and the first token better when shorter.
Equal there is the upstream merge's check (`judge.py`): prefill within ±1%, the rest within ±5%, both engines writing their own texts. A wait or a first token is judged as a speed, upstream's time over XeStrata's (372 ms against 354 ms: −4.8%, equal), and its column shows the time's own difference: `≒ 同等（+5%）` / `≈ equal (+5%)`.

```markdown
**serve と通常使用**（温度 0.7）

| 計測 | XeStrata xe0.1.43.1-1 | upstream v0.1.41 | 差 |
| --- | ---: | ---: | --- |
| serve 32K 最初の prefill (tok/s) | 839 | 380 | ✅ 2.2 倍 |
| serve 32K 会話の続きの待ち (ms) | 372 | 354 | ≒ 同等（+5%） |
| serve 32K decode (tok/s) | 45.3 | 40.3 | ✅ +12% |
| chat-ja 最初のトークン (s) | 0.68 | 1.05 | ✅ −35% |
| chat-ja decode (tok/s) | 42.8 | 41.0 | ≒ 同等（+4%） |
| agent 最初のトークン (s) | 5.74 | 11.97 | ✅ −52% |
| agent prefill (tok/s) | 691 | 334 | ✅ 2.1 倍 |
| agent decode (tok/s) | 46.2 | 45.0 | ≒ 同等（+3%） |
```

Below that, its Qwen3.8-27B YASAKANI + Loop + QSA table from `qwen38-27b-yskn-loop-qsa/`'s medians (`1K`, `4K`, `32K`, `262K`; naming whether `quality` or `light` was run): on Intel B70, a 3-column XeStrata-only table; on NVIDIA and AMD, a 7-column side-by-side comparison table against `YASAKANI <tag>` (XeStrata with `Loop+QSA`, YASAKANI with `Loop` only as it has no QSA; `-` in YASAKANI's columns on AMD while YASAKANI has no runnable AMD HIP runtime):

```markdown
**Qwen3.8-27B YASAKANI + Loop + QSA**（温度 0、トークン/秒、対 YASAKANI）

| 量子化・長さ | prefill XeStrata xe0.2.24-1（Loop+QSA） | prefill YASAKANI v0.6.0（Loop） | 差 | decode XeStrata xe0.2.24-1（Loop+QSA） | decode YASAKANI v0.6.0（Loop） | 差 |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| light 1K | 1,200 | 1,100 | ✅ 1.1 倍 | 35.0 | 33.0 | ✅ +6% |
```

And on Intel B70 (XeStrata only):

```markdown
**Qwen3.8-27B YASAKANI + Loop + QSA**（温度 0、トークン/秒、XeStrata 単独）

| 量子化・長さ | prefill (tok/s) | decode (tok/s) |
| --- | ---: | ---: |
| quality 1K | 1,200 | 35.0 |
| quality 4K | 1,800 | 34.0 |
| quality 32K | 2,100 | 30.0 |
| quality 262K | 1,900 | 26.0 |
```

Below that, its image table from `image/` and `image-ph3/` medians (Qwen-Image-2.1-Turbo and P-H3, XeStrata vs ComfyUI, seconds per 1024x1024 image; ComfyUI's rows are shown as they are and do not gate the release):

```markdown
**画像の生成**（1024×1024、秒、対 ComfyUI）

| モデル | エンジン | 1 枚 | サンプリング | VAE | XeStrata との差（1 枚） |
| --- | --- | ---: | ---: | ---: | --- |
| Qwen-Image-2.1-Turbo（8 ステップ） | XeStrata xe0.2.23-1（Q8_0） | 3.6 | 3.3 | 0.2 | |
| | ComfyUI <commit>（int8） | 9.7 | 8.1 | - | ✅ 2.7 倍 |
| P-H3（w4a8） | XeStrata xe0.2.23-1（w4a8） | 5.0 | 4.5 | 0.3 | |
| | ComfyUI <commit>（w4a8） | 8.0 | 7.2 | - | ✅ 1.6 倍 |
```

Right after the section's opening lines, once (not repeated for each GPU), one note in each language section, with the temperatures and what counts as equal:

```markdown
> [!NOTE]
> - **generate**（IQ3_XXS、対 upstream Strata）：温度 0（greedy）。差が ±1% 以内なら ≒ 同等です。
> - **Sync-M**：温度 0（greedy）。NVIDIA・AMD は Sync-Strata と比較し、Intel は非対応のため XeStrata 単独計測です。差が ±1% 以内なら ≒ 同等です。
> - **serve と通常使用**（IQ3_XXS、対 upstream Strata）：温度 0.7 で、それぞれのエンジンが自分の文を書くので、1 回ごとに中央値から 10% 前後ずれることがあります。差が prefill は ±1% 以内、待ち・decode・最初のトークンは ±5% 以内なら ≒ 同等です。
> - **Qwen3.8-27B YASAKANI + Loop + QSA**：温度 0（greedy、12 GB カードは `light`、16 GB 以上は `quality`）。Intel は非対応のため XeStrata 単独計測、NVIDIA・AMD は YASAKANI と併記します（XeStrata は Loop + QSA 有効、YASAKANI は QSA 非対応のため Loop のみ。AMD は YASAKANI の HIP ランタイム未対応の版では `-` 表記）。差が ±1% 以内なら ≒ 同等です。
> - **画像の生成**（Qwen-Image-2.1-Turbo・P-H3）：決まったプロンプトと種で 1 枚ずつ作った時間です（XeStrata と ComfyUI をそれぞれ暖機後 2 枚の中央値）。差が ±1% 以内なら ≒ 同等です。
> - どれも、2 回ずつ測った中央値です（比較項目は交互実行）。
```

```markdown
> [!NOTE]
> - **generate** (IQ3_XXS, vs upstream Strata): temperature 0 (greedy). Within ±1% counts as ≈ equal.
> - **Sync-M**: temperature 0 (greedy). Compared against Sync-Strata on NVIDIA and AMD; XeStrata only on Intel (not supported by Sync-Strata). Within ±1% counts as ≈ equal.
> - **serve and everyday use** (IQ3_XXS, vs upstream Strata): temperature 0.7, each engine writing its own text, so a run can land about 10% off the median. Within ±1% for prefill and ±5% for the wait, decode and first token counts as ≈ equal.
> - **Qwen3.8-27B YASAKANI + Loop + QSA**: temperature 0 (greedy; `light` on 12 GB cards, `quality` on 16 GB+ cards). XeStrata only on Intel (not supported by YASAKANI); shown side by side with YASAKANI on NVIDIA and AMD (XeStrata runs with Loop + QSA, while YASAKANI runs Loop only as it has no QSA; `-` on AMD while YASAKANI has no runnable AMD HIP runtime). Within ±1% counts as ≈ equal.
> - **image generation** (Qwen-Image-2.1-Turbo, P-H3): time of a 1024x1024 image from a fixed prompt and seed (median of two warm runs, XeStrata vs ComfyUI). Within ±1% counts as ≈ equal.
> - All are the median of two runs (alternating where compared with another engine).
```

```sh
gh release edit xe<VERSION> --repo MistVVK/XeStrata --notes-file build/release/xe<VERSION>/NOTES.md
```

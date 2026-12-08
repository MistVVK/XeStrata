#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""tools/release_notes_check.py - validate or emit XeStrata bilingual GitHub release notes (NOTES.md).

Replaces prose formatting rules and warning templates for release notes with an executable check:
    python3 tools/release_notes_check.py NOTES.md [--stage preliminary|final]
    python3 tools/release_notes_check.py --skeleton 0.2.24-1 [--stage preliminary|final]
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

FORBIDDEN_DRIVER_PKGS = (
    "intel-opencl-icd",
    "libze-intel-gpu1",
    "intel-compute-runtime",
    "rocm-hip-runtime",
    "librocblas5",
    "libhipblaslt1",
    "intel-oneapi-mkl-sycl-blas",
)

EN_WARNINGS = (
    "> [!WARNING]\n"
    "> **Intel Arc B-series, Lunar Lake and Panther Lake on Linux:** the Intel graphics compiler (IGC) 2.27 to 2.30, "
    "which Ubuntu 26.04 and Debian 13 ship, miscompiles some GPU code. XeStrata turns the affected optimization off "
    "by itself, at a cost of up to 10% in the decode of short prompts. For full speed, install with **Podman** "
    "(below; its image brings a fixed IGC), use **Fedora 44 or 45** (Fedora 45's IGC is 2.41), or - on Ubuntu "
    "24.04/26.04 with the HWE kernel - update the driver from Intel's graphics PPA: `xestrata --setup` prints the "
    "commands.\n"
    ">\n"
    "> **Every Intel GPU, a separate bug:** a compute-runtime older than 26.22 (Ubuntu 26.04 ships 26.05) can refuse "
    "device memory while the card's VRAM is free: the engine then fails to start, and only a reboot brings the card "
    "back. XeStrata retries the cache in pieces when the driver refuses the one big allocation, and starts with what "
    "the card gives. The way out is the same: update the driver (26.22 or later), or use Fedora 44 or 45 / Podman. "
    "On Ubuntu 24.04/26.04 with the HWE kernel, `xestrata --setup` stops before starting and prints the PPA commands; "
    "`--old-driver` starts anyway.\n"
    ">\n"
    "> **Ubuntu 26.04's kernel 7.0.0 from ABI 40 on, on Intel Arc GPUs:** the kernel's drm/pagemap bug can crash the "
    "kernel (Oops) or leak memory silently when the xe driver's SVM moves a page. XeStrata works around nothing; "
    "switch to Ubuntu 26.04's **HWE kernel (`linux-hwe-7.3`)**, use **Fedora 44 or 45**, or stay on a kernel without "
    "the error (Ubuntu's 7.0.0-38 or earlier). A container (Podman, incus) runs on the host's kernel, so it is no "
    "escape."
)

JA_WARNINGS = (
    "> [!WARNING]\n"
    "> **Linux の Intel Arc B シリーズ・Lunar Lake・Panther Lake:** Ubuntu 26.04 と Debian 13 が入れる Intel の"
    "グラフィックスのコンパイラー（IGC）2.27〜2.30 は、GPU のコードの一部を誤ってコンパイルします。XeStrata は該当する"
    "最適化を自動で切るので動きますが、短い prompt の decode が最大 10% 遅くなります。本来の速さで使うには、"
    "**Podman** で入れる（下の手順。中の IGC は直った版です）、**Fedora 44 か 45**（45 は 2.41 です）を使う、または "
    "Ubuntu 24.04/26.04 で HWE カーネルなら Intel の graphics PPA でドライバーを更新してください"
    "（`xestrata --setup` がコマンドを出します）。\n"
    ">\n"
    "> **すべての Intel GPU に、別の不具合:** 26.22 より古い compute-runtime（Ubuntu 26.04 は 26.05 を入れます）は、"
    "カードの VRAM に空きがあっても GPU メモリの確保を断ることがあります。エンジンは起動に失敗し、カードは再起動"
    "しないと戻りません。エンジンは一括の確保を断られたときに expert cache を小分けで取り直し、確保できた分だけで"
    "起動します。抜け道は同じで、ドライバーを 26.22 以降に更新するか、Fedora 44 か 45 / Podman を使ってください。"
    "Ubuntu 24.04/26.04 で HWE カーネルなら、`xestrata --setup` は起動の前に止まって PPA のコマンドを出します"
    "（`--old-driver` でそのまま起動できます）。\n"
    ">\n"
    "> **Ubuntu 26.04 のカーネル 7.0.0 の ABI 40 以降、Intel Arc GPU で:** カーネルの drm/pagemap の誤りにより、"
    "xe ドライバーの SVM がページを移すとカーネルが落ちたり（Oops）、メモリーが黙って漏れたりします。XeStrata は"
    "何も回避しません。Ubuntu 26.04 の **HWE カーネル（`linux-hwe-7.3`）** に切り替えるか、**Fedora 44 か 45**、"
    "または誤りのないカーネル（Ubuntu の 7.0.0-38 以前）を使ってください。コンテナ（Podman、incus）はホストの"
    "カーネルで動くので抜け道になりません。"
)


def skeleton(version: str, stage: str = "preliminary") -> str:
    ver = version.removeprefix("xe")
    if stage == "preliminary":
        en_stage = "Preliminary: the speed comparison with upstream follows."
        ja_stage = "先行報: upstream との速さの比較は後で足す"
    else:
        en_stage = (
            "> [!NOTE]\n"
            "> - **generate** (IQ3_XXS, vs upstream Strata): temperature 0 (greedy). Within ±1% counts as ≈ equal.\n"
            "> - **serve and everyday use** (IQ3_XXS, vs upstream Strata): temperature 0.7. Within ±1% for prefill "
            "and ±5% for wait, decode and first token counts as ≈ equal."
        )
        ja_stage = (
            "> [!NOTE]\n"
            "> - **generate**（IQ3_XXS、対 upstream Strata）：温度 0（greedy）。差が ±1% 以内なら ≒ 同等です。\n"
            "> - **serve と通常使用**（IQ3_XXS、対 upstream Strata）：温度 0.7。prefill は ±1% 以内、"
            "待ち・decode・最初のトークンは ±5% 以内なら ≒ 同等です。"
        )
    return (
        "[English](#english) | [日本語](#日本語)\n\n"
        f"## English\n\n{EN_WARNINGS}\n\n{en_stage}\n\n"
        "### Install\n\n"
        "1. **Linux without an NVIDIA GPU (OBS)**: install `xestrata-free` (and `xestrata-gui` for the GUI) from "
        "`home:MistVVKs:xestrata`, then run `xestrata --setup`.\n"
        "2. **Linux with an NVIDIA GPU or a distribution not on OBS**: run with **Podman** "
        "(`export PODMAN_COMPOSE_PROVIDER=podman-compose`) or install the `xestrata-contrib-cuda*` deb/rpm with "
        "`SHA256SUMS`, then run `xestrata --setup`.\n"
        f"3. **Windows**: extract `XeStrata-{ver}-windows-x64.7z` and start `xestrata.exe`.\n\n"
        f"## 日本語\n\n{JA_WARNINGS}\n\n{ja_stage}\n\n"
        "### インストール\n\n"
        "1. **Linux（NVIDIA GPU なし：OBS）**: `home:MistVVKs:xestrata` から `xestrata-free`"
        "（GUI も使う場合は `xestrata-gui` を一緒に入れます）を入れ、`xestrata --setup` を実行します。\n"
        "2. **Linux（NVIDIA GPU あり・OBS 非対象）**: **Podman**（`export PODMAN_COMPOSE_PROVIDER=podman-compose`）"
        "または `SHA256SUMS` 検証後に `xestrata-contrib-cuda*` の deb/rpm を入れ、`xestrata --setup` を実行します。\n"
        f"3. **Windows**: `XeStrata-{ver}-windows-x64.7z` を展開し、`xestrata.exe` を起動します。\n"
    )


def validate(text: str, stage: str = "preliminary") -> list[str]:
    problems: list[str] = []
    lines = text.strip().splitlines()
    if not lines or lines[0].strip() != "[English](#english) | [日本語](#日本語)":
        problems.append("first line must be '[English](#english) | [日本語](#日本語)'")
    en_pos = text.find("## English")
    ja_pos = text.find("## 日本語")
    if en_pos < 0 or ja_pos < 0 or en_pos > ja_pos:
        problems.append("must contain '## English' followed by '## 日本語'")
    required = (
        "2.27", "26.22", "linux-hwe-7.3", "xestrata --setup", "xestrata-free", "xestrata-gui", "windows-x64.7z",
    )
    for needle in required:
        if text.count(needle) < 2:
            problems.append(f"both English and Japanese sections must include '{needle}'")
    for pkg in FORBIDDEN_DRIVER_PKGS:
        if pkg in text:
            problems.append(f"do not list driver/runtime package '{pkg}' in release notes; direct to xestrata --setup")
    if re.search(r'\bunverified\b|未検証', text, re.IGNORECASE):
        problems.append("release notes must not contain 'unverified' / '未検証'")
    if stage == "preliminary":
        if "Preliminary:" not in text or "先行報:" not in text:
            problems.append("preliminary notes must include both 'Preliminary:' and '先行報:' stage lines")
    elif stage == "final":
        if "Preliminary:" in text or "先行報:" in text:
            problems.append("final notes must replace preliminary stage lines")
        if "[!NOTE]" not in text or "±1%" not in text or "±5%" not in text:
            problems.append("final notes must include the [!NOTE] temperature and ±1%/±5% threshold summary")
        for sec_name, sec in (("English", text[en_pos:ja_pos]), ("Japanese", text[ja_pos:])):
            positions = [sec.find(g) for g in ("B70", "RTX 4070", "RX 9060 XT") if sec.find(g) >= 0]
            if positions != sorted(positions):
                problems.append(f"{sec_name} speed tables must appear in fixed order: B70, RTX 4070, RX 9060 XT")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("notes", nargs="?", type=Path, help="NOTES.md file to validate")
    ap.add_argument("--skeleton", metavar="VERSION", help="print canonical NOTES.md skeleton for VERSION")
    ap.add_argument("--stage", choices=("preliminary", "final"), default="preliminary")
    args = ap.parse_args(argv)
    if args.skeleton:
        sys.stdout.write(skeleton(args.skeleton, args.stage))
        return 0
    if not args.notes:
        ap.error("provide NOTES.md or --skeleton VERSION")
    problems = validate(args.notes.read_text(encoding="utf-8"), args.stage)
    for p in problems:
        print(f"{args.notes}: {p}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

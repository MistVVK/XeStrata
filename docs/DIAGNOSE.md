<!--
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later
-->
# Recovery and Diagnosis Instructions for LLM Agents

English | [日本語](DIAGNOSE.ja.md)

Hand this guide to a terminal-capable LLM agent when diagnosing or recovering a XeStrata issue.
Covers source builds, packages (OBS and GitHub Releases: deb, rpm, Arch), Podman, and Windows 7z.

## Operating rules

1. **Protect secrets and capture evidence first:** never include API keys, tokens, personal paths, hostnames, or IP
   addresses in reports. Save current commands, configs, and logs before changing or restarting anything.
1. **Evidence-based hypothesis testing:** change one variable at a time and mark anything unverified as `unverified`.
1. **Do not damage the installation:** do not try to rebuild a packaged install as if it were a source tree, and never
   delete model files without explicit confirmation.

## 1. Identify installation type and version

Locate the executable with `command -v xestrata` (or `where xestrata-cli.exe` on Windows):

- **deb (Ubuntu / Debian):** `dpkg-query -W -f '${binary:Package} ${Version} ${Architecture}\n' 'xestrata*'`
- **rpm (Fedora / openSUSE):** `rpm -qa --qf '%{NAME} %{VERSION}-%{RELEASE} %{ARCH}\n' | rg '^xestrata'`
- **Arch Linux:** `pacman -Qs '^xestrata'`
- **Source:** `git rev-parse HEAD`, `git status --short`, and `CMakeCache.txt` (`STRATA_LICENSE`, `STRATA_CUDA_ARCHS`,
  `STRATA_HIP_ARCHS`)
- **Podman:** `podman ps -a`, `podman images`, and active `compose*.yaml` files
- **Common:** check `BUILD.json` (found via `PACKAGED` on packaged installs) and `xestrata-engine --version` for build
  mode (`free` / `contrib-llvm`), compiler, and GPU targets.

## 2. Gather environment, config, and logs

- **Configs and logs:** `~/.config/xestrata/xestrata-<model>.json`, `~/.local/state/xestrata/xestrata-<model>.log`,
  `xestrata-image.log` for images, and `%LOCALAPPDATA%\xestrata\state\launcher.log` for Windows GUI crashes.
- **Hardware and OS:** OS/kernel (`uname -a`), CPU ISA, RAM/swap, free disk, `xestrata --check`, GPU drivers/runtimes
  (Level Zero, IGC, ROCm, CUDA), and `render` group membership.

## 3. Narrow down by symptom

| Symptom | Check first |
| --- | --- |
| Fails to start / GPU missing | `xestrata --check`, `render` group, driver version, Ubuntu 7.0.0 ABI 40+ kernel, IGC 2.27-2.30, compute-runtime < 26.22 |
| Mid-run crash / OOM | Tail of engine log, `dmesg` (OOM killer / GPU reset), RAM/VRAM usage, quantization size / `--low-ram` |
| Garbled output / very slow | Reproduce with `XESTRATA_NO_BLAS=1` and `--spec-window min-p`; check Resizable BAR, XMX/WMMA/Tensor Cores |
| API / Web UI connection error | Port 8095 conflict, `XESTRATA_ALLOWED_HOSTS`, `api_key`, reverse-proxy `Host` header (e.g., llama-swap) |

## Report format

Redact all personal/secret data before pasting into a GitHub issue:

```markdown
# XeStrata Recovery and Diagnosis Report

## Result
- Status: restored / workaround / unresolved
- Expected behavior and actual symptom:
- Root cause, evidence, and confidence:

## Execution conditions
- Installation method (source / OBS / GitHub Releases / Podman / Windows 7z) and version:
- Build mode (free / contrib-llvm), compiler, and key dependency versions:
- OS, kernel, CPU, RAM, GPU, and driver:
- Model, quantization, key settings, and secret-free environment variables:

## Reproduction and evidence
- Steps to reproduce and frequency:
- Relevant redacted log excerpts:

## Actions taken and open items
- Changes tried and outcomes:
- Remaining issues and next checks:
```

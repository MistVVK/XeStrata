<!--
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later
-->
# LLM エージェントへの復旧と原因調査の指示

[English](DIAGNOSE.md) | 日本語

XeStrata の障害調査・復旧を端末操作可能な LLM エージェントに依頼するときに渡す指示書です。
ソース版・パッケージ版（OBS / GitHub Releases の deb・rpm・Arch）・Podman・Windows 7z のすべてを対象にします。

## 進め方の原則

1. **秘密を守り、変更前に証拠を残す**: API キー・認証トークン・個人パス・ホスト名・IP アドレスは報告に出しません。設定変更や再起動の前に、現行コマンド・ログ・設定の写しを退避します。
1. **証拠に基づく仮説検証**: 1 つずつ変えて再現性を確かめ、未検証の推測は「未検証」と明記します。
1. **利用者の環境を壊さない**: パッケージ版をソース版と思い込んで再ビルドしたり、モデルファイルを無断削除したりしないでください。

## 1. 導入形態と版の特定

まず `command -v xestrata`（Windows は `where xestrata-cli.exe`）で実行体を特定します。

- **deb（Ubuntu / Debian）**: `dpkg-query -W -f '${binary:Package} ${Version} ${Architecture}\n' 'xestrata*'`
- **rpm（Fedora / openSUSE）**: `rpm -qa --qf '%{NAME} %{VERSION}-%{RELEASE} %{ARCH}\n' | rg '^xestrata'`
- **Arch Linux**: `pacman -Qs '^xestrata'`
- **ソース版**: `git rev-parse HEAD`・`git status --short`・ビルドフォルダの `CMakeCache.txt`（`STRATA_LICENSE`・`STRATA_CUDA_ARCHS`・`STRATA_HIP_ARCHS`）
- **Podman**: `podman ps -a`・`podman images`・使用した `compose*.yaml`
- **共通確認**: 同梱の `BUILD.json`（パッケージは `PACKAGED` から辿る）と `xestrata-engine --version` でビルド方式（`free` / `contrib-llvm`）・コンパイラ・GPU ターゲットを記録します。

## 2. 環境・設定・ログの収集

- **設定とログ**: `$XDG_CONFIG_HOME/xestrata/xestrata-<model>.json`（既定 `~/.config/xestrata/`）、`$XDG_STATE_HOME/xestrata/xestrata-<model>.log`（既定 `~/.local/state/xestrata/`）、画像は `xestrata-image.log`、Windows GUI は `%LOCALAPPDATA%\xestrata\state\launcher.log`。
- **ハードウェアと OS**: OS・カーネル版（`uname -a`）、CPU 命令対応、RAM / swap、ディスク空き、GPU（`xestrata --check`）、ドライバーと計算ライブラリ（Level Zero / IGC / ROCm / CUDA）、`render` グループ所属。

## 3. 症状ごとの切り分け

| 症状 | 最初に確認する点 |
| --- | --- |
| 起動しない / GPU が見えない | `xestrata --check`、`render` グループ、ドライバ版、Ubuntu 7.0.0 ABI 40+ カーネル、IGC 2.27〜2.30、compute-runtime < 26.22 |
| 途中で落ちる / OOM | エンジンログ末尾、`dmesg`（OOM killer / GPU reset）、RAM・VRAM 消費量、`--low-ram` や量子化サイズ |
| 出力が壊れる / 極端に遅い | `XESTRATA_NO_BLAS=1`・`--spec-window min-p` での再現、Resizable BAR、XMX/WMMA/Tensor Core の有無、CPU スレッド競合 |
| API / Web UI 接続エラー | ポート競合（8095）、`XESTRATA_ALLOWED_HOSTS`、`api_key`、リバースプロキシ（llama-swap 等）の `Host` ヘッダー |

## 報告の形式

GitHub issue へ貼る際は個人情報を伏せ、以下の形式でまとめてください。

```markdown
# XeStrata の復旧と原因調査の報告

## 結果
- 状態: 復旧済み / 回避策あり / 未解決
- 期待した動作と実際の症状:
- 原因・根拠・確信度:

## 実行条件
- 導入形態（ソース / OBS / GitHub Releases / Podman / Windows 7z）と版:
- ビルド方式（free / contrib-llvm）・コンパイラ・主要依存版:
- OS・カーネル・CPU・RAM・GPU・ドライバー:
- モデル・量子化・主な設定・秘密を除いた環境変数:

## 再現と証拠
- 再現手順と頻度:
- 該当ログ抜粋（秘密除去済み）:

## 試したことと未解決事項
- 実施した変更と結果:
- 残っている課題・次の確認事項:
```

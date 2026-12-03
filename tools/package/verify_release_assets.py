#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Pre-release verification for Linux (.deb, .rpm) and Windows (.7z) XeStrata assets.

Checks that every packaged engine carries the expected git commit in BUILD.json and contains the required
fix markers (including the #78 engine detection literals and #41 setup.py literals that were missing from
the xe0.2.20-1 Linux packages).
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

REQUIRED_ENGINE_STRINGS = (
    # #78 detection fixes (verify batch event + MTP draft event/timeout)
    "mtp draft: timed out waiting for draft ",
    "verify: batch event record: ",
    "mtp draft: event record: ",
)

REQUIRED_SETUP_STRINGS = (
    # #41 Level Zero listing fallback
    "LISTING_SELECTOR",
    "failed to list the GPUs, which hid the others",
)

REQUIRED_ENGINE_EXES = (
    "xestrata-engine",
    "xestrata-device",
    "xestrata-image",
    "xestrata-vision",
    "xestrata-image-qi-train",
    "xestrata-image-mf-train",
    "xestrata-image-mf-pre",
    "xestrata-image-moss-train",
    "xestrata-image-anima-train",
    "xestrata-image-p-h3-image-train",
)


@dataclass
class AssetResult:
    path: Path
    commit: str = ""
    errors: list[str] = field(default_factory=list)


def _extract_deb(asset: Path, dst: Path) -> None:
    p1 = subprocess.Popen(["dpkg-deb", "--fsys-tarfile", str(asset)], stdout=subprocess.PIPE)
    assert p1.stdout is not None
    p2 = subprocess.run(
        ["tar", "-x", "-C", str(dst), "--wildcards",
         "*/engine/xestrata-engine", "*/engine/BUILD.json", "*/xestrata/setup.py"],
        stdin=p1.stdout, capture_output=True, text=True, check=False,
    )
    p1.stdout.close()
    rc1 = p1.wait()
    if rc1 != 0 or p2.returncode != 0:
        raise RuntimeError(f"dpkg-deb/tar failed (rc={rc1}/{p2.returncode}): {p2.stderr.strip()}")


def _extract_rpm(asset: Path, dst: Path) -> None:
    cpio_cmd = ["cpio", "-id", "--quiet"] if shutil.which("cpio") else ["busybox", "cpio", "-i", "-d"]
    patterns = [
        "./usr/lib*/xestrata/engine/xestrata-engine",
        "./usr/lib*/xestrata/engine/BUILD.json",
        "./usr/share/xestrata/setup.py",
    ]
    p1 = subprocess.Popen(["rpm2cpio", str(asset)], stdout=subprocess.PIPE)
    assert p1.stdout is not None
    p2 = subprocess.run(cpio_cmd + patterns, cwd=dst, stdin=p1.stdout, capture_output=True, text=True, check=False)
    p1.stdout.close()
    rc1 = p1.wait()
    if rc1 != 0 or p2.returncode != 0:
        raise RuntimeError(f"rpm2cpio/cpio failed (rc={rc1}/{p2.returncode}): {p2.stderr.strip()}")


def _extract_7z(asset: Path, dst: Path) -> None:
    sevenz = shutil.which("7z") or shutil.which("7zz")
    if not sevenz:
        raise RuntimeError("7z/7zz not installed on PATH")
    res = subprocess.run(
        [sevenz, "x", "-y", f"-o{dst}", str(asset),
         "*/app/engine/xestrata-engine.exe", "*/app/engine/BUILD.json", "*/app/setup.py"],
        capture_output=True, text=True, check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(f"{sevenz} failed (rc={res.returncode}): {res.stderr.strip()}")


def _list_deb(asset: Path) -> list[str]:
    p1 = subprocess.Popen(["dpkg-deb", "--fsys-tarfile", str(asset)], stdout=subprocess.PIPE)
    assert p1.stdout is not None
    p2 = subprocess.run(["tar", "-t"], stdin=p1.stdout, capture_output=True, text=True, check=False)
    p1.stdout.close()
    rc1 = p1.wait()
    if rc1 != 0 or p2.returncode != 0:
        raise RuntimeError(f"dpkg-deb/tar -t failed (rc={rc1}/{p2.returncode}): {p2.stderr.strip()}")
    return [line.strip() for line in p2.stdout.splitlines() if line.strip()]


def _list_rpm(asset: Path) -> list[str]:
    cpio_cmd = ["cpio", "-t", "--quiet"] if shutil.which("cpio") else ["busybox", "cpio", "-t"]
    p1 = subprocess.Popen(["rpm2cpio", str(asset)], stdout=subprocess.PIPE)
    assert p1.stdout is not None
    p2 = subprocess.run(cpio_cmd, stdin=p1.stdout, capture_output=True, text=True, check=False)
    p1.stdout.close()
    rc1 = p1.wait()
    if rc1 != 0 or p2.returncode != 0:
        raise RuntimeError(f"rpm2cpio/cpio -t failed (rc={rc1}/{p2.returncode}): {p2.stderr.strip()}")
    return [line.strip() for line in p2.stdout.splitlines() if line.strip()]


def _list_7z(asset: Path) -> list[str]:
    sevenz = shutil.which("7z") or shutil.which("7zz")
    if not sevenz:
        raise RuntimeError("7z/7zz not installed on PATH")
    res = subprocess.run([sevenz, "l", "-slt", str(asset)], capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"{sevenz} l failed (rc={res.returncode}): {res.stderr.strip()}")
    return [line[len("Path = "):].strip() for line in res.stdout.splitlines() if line.startswith("Path = ")]


def _find_one(root: Path, names: tuple[str, ...]) -> Path | None:
    for name in names:
        found = sorted(root.rglob(name))
        if found:
            return found[0]
    return None


def inspect_extracted(
    asset: Path,
    root: Path,
    *,
    expected_commit: str = "",
    allow_missing_commit: bool = False,
    engine_strings: tuple[str, ...] = REQUIRED_ENGINE_STRINGS,
    setup_strings: tuple[str, ...] = REQUIRED_SETUP_STRINGS,
    required_exes: tuple[str, ...] = REQUIRED_ENGINE_EXES,
    archive_members: list[str] | None = None,
) -> AssetResult:
    res = AssetResult(path=asset)

    build_json = _find_one(root, ("BUILD.json",))
    if build_json is None:
        res.errors.append("missing BUILD.json")
    else:
        try:
            meta = json.loads(build_json.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            res.errors.append(f"invalid BUILD.json: {e}")
            meta = {}
        commit = str(meta.get("commit", "") or "").strip()
        res.commit = commit
        if expected_commit:
            if not commit:
                res.errors.append(f"BUILD.json has no commit (expected {expected_commit})")
            elif not (commit.startswith(expected_commit) or expected_commit.startswith(commit)):
                res.errors.append(f"BUILD.json commit {commit} does not match expected {expected_commit}")
        elif not commit and not allow_missing_commit:
            res.errors.append("BUILD.json has empty/missing commit")

    engine = _find_one(root, ("xestrata-engine", "xestrata-engine.exe"))
    if engine is None:
        res.errors.append("missing xestrata-engine")
    else:
        blob = engine.read_bytes()
        for lit in engine_strings:
            if lit.encode("utf-8") not in blob:
                res.errors.append(f"engine missing string: {lit!r}")

    members = [m.replace("\\", "/") for m in archive_members] if archive_members is not None else None
    for exe in required_exes:
        if exe == "xestrata-engine":
            continue
        if members is not None:
            present = any(m.endswith((f"/engine/{exe}", f"/engine/{exe}.exe")) for m in members)
        else:
            present = _find_one(root, (exe, f"{exe}.exe")) is not None
        if not present:
            res.errors.append(f"missing {exe}")

    setup_py = _find_one(root, ("setup.py",))
    if setup_py is None:
        res.errors.append("missing setup.py")
    else:
        text = setup_py.read_text(encoding="utf-8", errors="replace")
        for lit in setup_strings:
            if lit not in text:
                res.errors.append(f"setup.py missing string: {lit!r}")

    return res


def inspect_asset(
    asset: Path,
    *,
    expected_commit: str = "",
    allow_missing_commit: bool = False,
    engine_strings: tuple[str, ...] = REQUIRED_ENGINE_STRINGS,
    setup_strings: tuple[str, ...] = REQUIRED_SETUP_STRINGS,
) -> AssetResult:
    with tempfile.TemporaryDirectory(prefix="xestrata-verify-") as td:
        dst = Path(td)
        try:
            suf = asset.suffix.lower()
            if suf == ".deb":
                _extract_deb(asset, dst)
                members = _list_deb(asset)
            elif suf == ".rpm":
                _extract_rpm(asset, dst)
                members = _list_rpm(asset)
            elif suf == ".7z":
                _extract_7z(asset, dst)
                members = _list_7z(asset)
            else:
                return AssetResult(path=asset, errors=[f"unsupported asset type: {asset.name}"])
        except RuntimeError as e:
            return AssetResult(path=asset, errors=[str(e)])
        return inspect_extracted(
            asset, dst, expected_commit=expected_commit, allow_missing_commit=allow_missing_commit,
            engine_strings=engine_strings, setup_strings=setup_strings, archive_members=members,
        )


def collect_assets(inputs: list[Path]) -> list[Path]:
    out: list[Path] = []
    for p in inputs:
        if p.is_dir():
            for ext in ("*.deb", "*.rpm", "*.7z"):
                out.extend(sorted(p.glob(ext)))
        else:
            out.append(p)
    # skip GUI-only packages that carry no engine
    return [p for p in out if "xestrata-gui" not in p.name]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("assets", nargs="+", type=Path, help="package files (.deb, .rpm, .7z) or directories")
    ap.add_argument("--commit", default="", help="expected git commit hash in BUILD.json")
    ap.add_argument("--allow-missing-commit", action="store_true",
                    help="do not fail when BUILD.json lacks a commit field")
    ap.add_argument("--require-engine-str", action="append", default=[],
                    help="extra literal string required in xestrata-engine (repeatable)")
    ap.add_argument("--require-setup-str", action="append", default=[],
                    help="extra literal string required in setup.py (repeatable)")
    args = ap.parse_args(argv)

    assets = collect_assets(args.assets)
    if not assets:
        print("verify_release_assets: no .deb, .rpm, or .7z engine assets found", file=sys.stderr)
        return 1

    eng_strs = REQUIRED_ENGINE_STRINGS + tuple(args.require_engine_str)
    set_strs = REQUIRED_SETUP_STRINGS + tuple(args.require_setup_str)
    results = [
        inspect_asset(a, expected_commit=args.commit, allow_missing_commit=args.allow_missing_commit,
                      engine_strings=eng_strs, setup_strings=set_strs)
        for a in assets
    ]

    commits = {r.commit for r in results if r.commit}
    mismatch = len(commits) > 1

    ok = True
    for r in results:
        status = "OK" if not r.errors else "FAIL"
        if r.errors:
            ok = False
        cdisp = r.commit[:12] if r.commit else "(none)"
        print(f"[{status}] {r.path.name}  commit={cdisp}")
        for err in r.errors:
            print(f"       - {err}")
    if mismatch:
        ok = False
        print(f"[FAIL] assets were built from different commits: {', '.join(sorted(commits))}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

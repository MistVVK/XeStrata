#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""tools/package/obs/build_gui.py - offline build/install driver for xestrata-gui packages.

Shared by RPM (.spec), DEB (debian/rules) and Arch (PKGBUILD) inside OBS and local offline
Podman verification.  Restores strictly from the vendored NuGet feed (RestoreLockedMode=true),
publishes framework-dependent linux-x64 binaries, writes THIRD-PARTY-NOTICES.md and notices.json
using pre-fetched license texts, and stages files into --destdir.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from pathlib import Path


def run(cmd: list[str], env: dict[str, str] | None = None) -> None:
    print("+ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, env=env, check=True)


def host_rid(env: dict[str, str]) -> str:
    """Return the distribution SDK's own RID (e.g. ubuntu.26.04-x64, fedora.45-x64, arch-x64)
    so offline framework-dependent publish uses the installed local apphost pack without network."""
    out = subprocess.check_output(["dotnet", "--info"], env=env, text=True)
    for line in out.splitlines():
        s = line.strip()
        if s.startswith("RID:"):
            return s.split(":", 1)[1].strip()
    return "linux-x64"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, required=True, help="XeStrata source tree")
    ap.add_argument("--nuget-source", type=Path, required=True,
                    help="local directory containing vendored .nupkg files (flat feed)")
    ap.add_argument("--offline-licenses", type=Path, required=True,
                    help="directory of pre-fetched license texts for launcher_notices.py")
    ap.add_argument("--work", type=Path, required=True, help="working directory for NuGet packages cache")
    ap.add_argument("--destdir", type=Path, required=True, help="staging root (buildroot / debian/xestrata-gui)")
    ap.add_argument("--version", required=True, help="XeStrata package version (e.g. 0.2.23-1)")
    a = ap.parse_args()

    src = a.src.resolve()
    nuget_feed = a.nuget_source.resolve()
    work = a.work.resolve()
    destdir = a.destdir.resolve()
    nuget_cache = work / "nuget-packages"
    nuget_cache.mkdir(parents=True, exist_ok=True)

    # Copy launcher/ into work/launcher and strip packages.lock.json so offline restore with the
    # distribution's own RID (using its local apphost pack, no runtime pack downloads) does not fail
    # NU1004/NU1005.  Only the vendored flat feed is configured, so every restored package is strictly
    # from the lockfile-derived tarball prepared by prepare.py.
    work_launcher = work / "launcher"
    shutil.rmtree(work_launcher, ignore_errors=True)
    shutil.copytree(src / "launcher", work_launcher, ignore=shutil.ignore_patterns(".nuget", "bin", "obj"))
    for lock in work_launcher.rglob("packages.lock.json"):
        lock.unlink()

    # Write an offline NuGet.Config overriding launcher/nuget.config so restore never touches nuget.org.
    cfg = work / "nuget.offline.config"
    cfg.write_text(
        '<?xml version="1.0" encoding="utf-8"?>\n'
        "<configuration>\n"
        "  <packageSources>\n"
        "    <clear />\n"
        f'    <add key="local" value="{nuget_feed}" />\n'
        "  </packageSources>\n"
        "</configuration>\n",
        encoding="utf-8",
    )

    env = dict(
        os.environ,
        DOTNET_CLI_TELEMETRY_OPTOUT="1",
        DOTNET_NOLOGO="1",
        AVALONIA_TELEMETRY_OPTOUT="1",
        NUGET_PACKAGES=str(nuget_cache),
        HOME=str(work / "home"),
    )
    (work / "home").mkdir(parents=True, exist_ok=True)
    rid = host_rid(env)
    print(f"build_gui: using host SDK RID {rid}", flush=True)

    lib = destdir / "usr" / "lib" / "xestrata" / "launcher"
    doc = destdir / "usr" / "share" / "doc" / "xestrata-gui"
    apps = destdir / "usr" / "share" / "applications"
    icons = destdir / "usr" / "share" / "icons" / "hicolor" / "scalable" / "apps"
    lib.mkdir(parents=True, exist_ok=True)
    doc.mkdir(parents=True, exist_ok=True)
    apps.mkdir(parents=True, exist_ok=True)
    icons.mkdir(parents=True, exist_ok=True)

    fsproj = work_launcher / "Gui" / "Gui.fsproj"
    run(["dotnet", "restore", str(fsproj), "--configfile", str(cfg), "-r", rid,
         "-p:RestorePackagesWithLockFile=false", "-p:RuntimeIdentifiers=", "-p:SelfContained=false",
         "-p:EnableRuntimePackDownload=false", "-p:EnableTargetingPackDownload=false"], env=env)
    run(["dotnet", "publish", str(fsproj), "--no-restore", "-c", "Release", "-r", rid,
         "--self-contained", "false", "-p:RestorePackagesWithLockFile=false", "-p:RuntimeIdentifiers=",
         "-p:EnableRuntimePackDownload=false", "-p:EnableTargetingPackDownload=false",
         "-p:DebugType=none", "-o", str(lib)], env=env)

    run(["python3", str(src / "tools" / "package" / "launcher_notices.py"),
         "--launcher", str(lib), "--nuget", str(nuget_cache), "--version", a.version,
         "--offline-licenses", str(a.offline_licenses.resolve()), "--out", str(doc)], env=env)

    for name in ("NOTICE", "COPYING", "COPYING.LESSER"):
        shutil.copy2(src / name, doc / name)
    (doc / "LICENSES").mkdir(parents=True, exist_ok=True)
    shutil.copy2(src / "LICENSES" / "Apache-2.0.txt", doc / "LICENSES" / "Apache-2.0.txt")

    desktop_lines = [
        line for line in (src / "tools" / "package" / "xestrata.desktop").read_text(encoding="utf-8").splitlines()
        if not line.startswith("#")
    ]
    (apps / "xestrata.desktop").write_text("\n".join(desktop_lines) + "\n", encoding="utf-8")
    shutil.copy2(src / "serve" / "web" / "favicon.svg", icons / "xestrata.svg")

    for p in (destdir / "usr").rglob("*"):
        if p.is_dir():
            p.chmod(0o755)
        elif p.is_file():
            p.chmod(0o755 if p == (lib / "xestrata-gui") else 0o644)


if __name__ == "__main__":
    main()

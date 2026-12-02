#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""tools/package/obs/prepare.py - generate offline source tarballs and OBS recipes.

Reads every pinned dependency directly from the repository's own sources (CMakeLists.txt,
setup.py, tools/intel_llvm_build.py, launcher/*/packages.lock.json, tools/package/launcher_notices.py),
downloads and caches upstream archives with SHA-256 / SHA-512 verification, and writes ready-to-upload
OBS package directories under --out (default: build/obs/):

  xestrata-rocm7-stubs/  (build-only ROCm 7.2 headers + ELF link stubs for Debian 13 & Ubuntu 24.04)
  xestrata-intel-llvm/   (build-only intel/llvm DPC++ toolchain for all 10 targets)
  xestrata-free/         (published XeStrata free package for all 10 targets)
  xestrata-gui/          (published optional GUI for the 6 .NET 10 targets)
  project.meta.xml       (OBS project _meta)
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for _p in (Path(__file__).resolve().parent, ROOT / "tools" / "package", ROOT / "tools"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import intel_llvm_build as llvm_mod  # noqa: E402
import launcher_notices  # noqa: E402
import recipes  # noqa: E402

ROCM7_STUBS_TAG = "rocm-7.2.0"
# (local folder name, GitHub repo, subpaths to extract under that folder)
ROCM7_STUBS_REPOS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("hip", "ROCm/HIP", ("include/hip", "LICENSE.txt")),
    ("clr", "ROCm/clr", ("hipamd/include/hip", "hipamd/src/hip_hcc.map.in", "LICENSE.txt")),
    ("rocr", "ROCm/ROCR-Runtime", ("runtime/hsa-runtime/inc", "LICENSE.txt")),
    ("rocblas", "ROCm/rocBLAS", ("library/include", "LICENSE.md")),
    ("hipblaslt", "ROCm/hipBLASLt", ("library/include/hipblaslt", "LICENSE.md")),
    ("hipblas-common", "ROCm/hipBLAS-common", ("library/include/hipblas-common", "LICENSE.md")),
)

GUI_SOURCE_PATHS: tuple[str, ...] = (
    "launcher",
    "tools/package/launcher_notices.py",
    "tools/package/obs/build_gui.py",
    "tools/package/xestrata.desktop",
    "serve/web/favicon.svg",
    "NOTICE",
    "COPYING",
    "COPYING.LESSER",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, expected_sha256: str | None = None) -> Path:
    """Download `url` to `dest` (reusing cached file if digest matches)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file():
        if expected_sha256 and sha256_file(dest) == expected_sha256:
            return dest
        if not expected_sha256 and dest.stat().st_size > 0:
            return dest
        dest.unlink()
    print(f"  fetch {url} -> {dest.name}", flush=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "XeStrata-OBS-Prepare/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out, length=1 << 20)
    if expected_sha256:
        got = sha256_file(tmp)
        if got != expected_sha256:
            tmp.unlink(missing_ok=True)
            raise SystemExit(f"SHA-256 mismatch for {url}: got {got}, expected {expected_sha256}")
    tmp.replace(dest)
    return dest


def git_show(ref: str, rel_path: str) -> str:
    return subprocess.check_output(["git", "-C", str(ROOT), "show", f"{ref}:{rel_path}"], text=True)


def git_rev_parse(ref: str) -> str:
    return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", f"{ref}^{{commit}}"], text=True).strip()


def _tar_filter(ti: tarfile.TarInfo) -> tarfile.TarInfo:
    ti.uid = 0
    ti.gid = 0
    ti.uname = "root"
    ti.gname = "root"
    ti.mtime = 0
    return ti


def write_tar_gz_from_dir(root_dir: Path, out_tar: Path, prefix: str = "") -> None:
    """Create a deterministic .tar.gz from `root_dir` (optionally placed under `prefix/`)."""
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_tar.with_suffix(".tar.gz.part")
    with tarfile.open(tmp, "w:gz", format=tarfile.PAX_FORMAT, compresslevel=6) as tf:
        if prefix:
            dinfo = tarfile.TarInfo(name=prefix)
            dinfo.type = tarfile.DIRTYPE
            dinfo.mode = 0o755
            dinfo.mtime = 0
            dinfo.uname = "root"
            dinfo.gname = "root"
            tf.addfile(dinfo)
        for p in sorted(root_dir.rglob("*")):
            rel = p.relative_to(root_dir).as_posix()
            arcname = f"{prefix}/{rel}" if prefix else rel
            tf.add(p, arcname=arcname, recursive=False, filter=_tar_filter)
    tmp.replace(out_tar)


def write_debian_tar_gz(files: dict[str, str], out_tar: Path) -> None:
    """Create a deterministic `*.debian.tar.gz` containing `debian/<rel>` entries."""
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_tar.with_suffix(".tar.gz.part")
    with tarfile.open(tmp, "w:gz", format=tarfile.PAX_FORMAT, compresslevel=6) as tf:
        dirs: set[str] = {"debian"}
        for rel in files:
            parts = Path("debian", rel).parent.parts
            for i in range(1, len(parts) + 1):
                dirs.add("/".join(parts[:i]))
        for d in sorted(dirs):
            di = tarfile.TarInfo(name=d)
            di.type = tarfile.DIRTYPE
            di.mode = 0o755
            di.mtime = 0
            di.uname = "root"
            di.gname = "root"
            tf.addfile(di)
        for rel in sorted(files):
            raw = files[rel].encode("utf-8")
            ti = tarfile.TarInfo(name=f"debian/{rel}")
            ti.size = len(raw)
            ti.mode = 0o755 if rel == "rules" else 0o644
            ti.mtime = 0
            ti.uname = "root"
            ti.gname = "root"
            tf.addfile(ti, io.BytesIO(raw))
    tmp.replace(out_tar)


def extract_subpaths_from_tar(tar_path: Path, dest_dir: Path, subpaths: tuple[str, ...] | None = None) -> None:
    """Extract `tar_path` (stripping its single top-level directory) into `dest_dir`.
    If `subpaths` is set, only files/dirs under one of those relative subpaths are extracted.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path) as tf:
        for m in tf.getmembers():
            parts = Path(m.name).parts
            if len(parts) < 2:
                continue
            rel = "/".join(parts[1:])
            if subpaths is not None:
                matched = any(rel == sp or rel.startswith(sp + "/") for sp in subpaths)
                if not matched:
                    continue
            out = dest_dir / rel
            if m.isdir():
                out.mkdir(parents=True, exist_ok=True)
            elif m.isfile():
                out.parent.mkdir(parents=True, exist_ok=True)
                src_f = tf.extractfile(m)
                if src_f is not None:
                    with src_f, out.open("wb") as dst_f:
                        shutil.copyfileobj(src_f, dst_f)
                    out.chmod(m.mode & 0o777 or 0o644)
            elif m.issym():
                out.parent.mkdir(parents=True, exist_ok=True)
                if out.is_symlink() or out.exists():
                    out.unlink()
                out.symlink_to(m.linkname)


def parse_cmake_pins(cmake_text: str) -> dict[str, object]:
    """Extract XeStrata version, revision and FetchContent/aotriton URLs + SHA-256s from CMakeLists.txt."""
    def grab(pat: str, label: str) -> str:
        m = re.search(pat, cmake_text, re.S)
        if not m:
            raise SystemExit(f"prepare: could not parse {label} from CMakeLists.txt")
        return m.group(1)

    upstream = grab(r'set\(STRATA_UPSTREAM_VERSION\s+"([^"]+)"\)', "STRATA_UPSTREAM_VERSION")
    rev = grab(r'set\(XESTRATA_REVISION\s+(\d+)\)', "XESTRATA_REVISION")
    pkg_upstream = upstream.replace("-", "~")

    def grab_url_hash(var: str) -> tuple[str, str]:
        m = re.search(
            rf"set\({re.escape(var)}\s+URL\s+(\S+)\s+URL_HASH\s+SHA256=([0-9a-f]{{64}})\)",
            cmake_text,
            re.S,
        )
        if not m:
            raise SystemExit(f"prepare: could not parse URL/SHA256 for {var} from CMakeLists.txt")
        return m.group(1), m.group(2)

    deps: dict[str, tuple[str, str]] = {
        "oneMath": grab_url_hash("_strata_onemath_url"),
        "oneDNN": grab_url_hash("_strata_onednn_url"),
        "xgrammar": grab_url_hash("_strata_xgrammar_url"),
        "dlpack": grab_url_hash("_strata_dlpack_url"),
        "comfy-kitchen": grab_url_hash("_strata_kitchen_url"),
    }

    aot_src_m = re.search(
        r"ExternalProject_Add\(strata_aotriton_win\s+URL\s+(\S+)\s+URL_HASH\s+SHA256=([0-9a-f]{64})",
        cmake_text,
        re.S,
    )
    if not aot_src_m:
        raise SystemExit("prepare: could not parse aotriton source URL/SHA256 from CMakeLists.txt")
    aot_base = grab(r"set\(_strata_aot_base\s+(\S+)\)", "_strata_aot_base")
    aot_images: dict[str, tuple[str, str]] = {}
    for fam in ("gfx110x", "gfx115x", "gfx120x"):
        h = grab(rf"set\(_strata_aot_{fam}\s+([0-9a-f]{{64}})\)", f"_strata_aot_{fam}")
        aot_images[fam] = (f"{aot_base}-images-amd-{fam}.tar.gz", h)

    return {
        "upstream": pkg_upstream,
        "rev": rev,
        "deps": deps,
        "aot_src": (aot_src_m.group(1), aot_src_m.group(2)),
        "aot_images": aot_images,
    }


def parse_llama_commit(setup_text: str) -> str:
    m = re.search(r'^LLAMA_CPP_COMMIT\s*=\s*"([0-9a-f]{40})"', setup_text, re.M)
    if not m:
        raise SystemExit("prepare: could not parse LLAMA_CPP_COMMIT from setup.py")
    return m.group(1)


# ---- 1. xestrata-rocm7-stubs ----

def prepare_rocm7_stubs(out_root: Path, cache: Path, project: str, version: str) -> None:
    print(f"[1/4] Preparing xestrata-rocm7-stubs ({version}-1) ...", flush=True)
    pkg_dir = out_root / "xestrata-rocm7-stubs"
    shutil.rmtree(pkg_dir, ignore_errors=True)
    pkg_dir.mkdir(parents=True)

    with tempfile.TemporaryDirectory(prefix="obs-rocm7-stubs-") as td:
        stage = Path(td)
        shutil.copy2(ROOT / "tools" / "package" / "obs" / "rocm7_stubs_build.py", stage / "rocm7_stubs_build.py")
        sources_dir = stage / "sources"
        for folder, repo, subpaths in ROCM7_STUBS_REPOS:
            url = f"https://github.com/{repo}/archive/refs/tags/{ROCM7_STUBS_TAG}.tar.gz"
            tar_path = download(url, cache / "rocm7-stubs" / f"{folder}-{ROCM7_STUBS_TAG}.tar.gz")
            extract_subpaths_from_tar(tar_path, sources_dir / folder, subpaths=subpaths)
        orig = pkg_dir / f"xestrata-rocm7-stubs_{version}.orig.tar.gz"
        write_tar_gz_from_dir(stage, orig)

    deb_files = recipes.rocm7_stubs_deb_files(version)
    deb_tar = pkg_dir / f"xestrata-rocm7-stubs_{version}-1.debian.tar.gz"
    write_debian_tar_gz(deb_files, deb_tar)
    dsc = recipes.render_dsc(
        source="xestrata-rocm7-stubs",
        binary="xestrata-rocm7-stubs",
        version=f"{version}-1",
        build_depends="debhelper-compat (= 13), gcc, python3",
        files=[orig, deb_tar],
    )
    (pkg_dir / "xestrata-rocm7-stubs.dsc").write_text(dsc, encoding="utf-8")
    (pkg_dir / "_meta").write_text(
        recipes.render_package_meta(
            project, "xestrata-rocm7-stubs",
            "Build-only ROCm 7.2 headers and ELF link stubs",
            "MIT/NCSA ROCm 7.2 headers and minimal ELF link stubs for Debian 13 and Ubuntu 24.04 builds.",
            publish=False, only_repos=recipes.STUB_ROCM_REPOS,
        ),
        encoding="utf-8",
    )


# ---- 2. xestrata-intel-llvm ----

def export_git_or_download(
    local_git: Path,
    ref: str,
    github_repo: str,
    dest_dir: Path,
    cache_tar: Path,
    sparse_subpath: str | None = None,
) -> None:
    """Populate `dest_dir` cleanly from a local git clone at `ref` (via git archive) if available,
    otherwise download GitHub's archive tarball into `cache_tar` and extract it."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    if (local_git / ".git").exists():
        chk = subprocess.run(["git", "-C", str(local_git), "cat-file", "-e", f"{ref}^{{commit}}"],
                             capture_output=True)
        if chk.returncode == 0:
            print(f"  git archive {local_git.name}@{ref[:12]} -> {dest_dir.name}", flush=True)
            cmd = ["git", "-C", str(local_git), "archive", "--format=tar", ref]
            if sparse_subpath:
                cmd.append(sparse_subpath)
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
            assert proc.stdout is not None
            with tarfile.open(fileobj=proc.stdout, mode="r|") as tf:
                strip = len(Path(sparse_subpath).parts) if sparse_subpath else 0
                for m in tf:
                    parts = Path(m.name).parts
                    if len(parts) <= strip:
                        continue
                    rel = "/".join(parts[strip:])
                    out = dest_dir / rel
                    if m.isdir():
                        out.mkdir(parents=True, exist_ok=True)
                    elif m.isfile():
                        out.parent.mkdir(parents=True, exist_ok=True)
                        src_f = tf.extractfile(m)
                        if src_f is not None:
                            with src_f, out.open("wb") as dst_f:
                                shutil.copyfileobj(src_f, dst_f)
                            out.chmod(m.mode & 0o777 or 0o644)
                    elif m.issym():
                        out.parent.mkdir(parents=True, exist_ok=True)
                        if out.is_symlink() or out.exists():
                            out.unlink()
                        out.symlink_to(m.linkname)
            if proc.wait() != 0:
                raise SystemExit(f"git archive failed for {local_git}@{ref}")
            return

    # Fallback: GitHub archive tarball (for sparse_subpath we strip both top-level dir and sparse_subpath)
    url = f"{github_repo.rstrip('/')}/archive/{ref}.tar.gz"
    tar_path = download(url, cache_tar)
    if sparse_subpath:
        with tempfile.TemporaryDirectory(prefix="obs-sparse-") as td:
            tmp_dir = Path(td)
            extract_subpaths_from_tar(tar_path, tmp_dir, subpaths=(sparse_subpath,))
            shutil.copytree(tmp_dir / sparse_subpath, dest_dir, dirs_exist_ok=True, symlinks=True)
    else:
        extract_subpaths_from_tar(tar_path, dest_dir)


def prepare_intel_llvm(out_root: Path, cache: Path, project: str, ref: str, rev: str) -> None:
    ver = llvm_mod.TAG.lstrip("v")
    llvm_ref = llvm_mod.UNTAGGED.get(llvm_mod.TAG, llvm_mod.TAG)
    print(f"[2/4] Preparing xestrata-intel-llvm ({ver}-{rev}, commit {llvm_ref[:12]}) ...", flush=True)
    pkg_dir = out_root / "xestrata-intel-llvm"
    shutil.rmtree(pkg_dir, ignore_errors=True)
    pkg_dir.mkdir(parents=True)

    # orig.tar.gz: tools/intel_llvm_build.py + third_party/main/intel-llvm/patches/
    orig = pkg_dir / f"xestrata-intel-llvm_{ver}.orig.tar.gz"
    with tempfile.TemporaryDirectory(prefix="obs-llvm-orig-") as td:
        stage = Path(td)
        (stage / "tools").mkdir()
        (stage / "tools" / "intel_llvm_build.py").write_text(
            git_show(ref, "tools/intel_llvm_build.py"), encoding="utf-8"
        )
        pdir = stage / "third_party" / "main" / "intel-llvm" / "patches"
        pdir.mkdir(parents=True)
        ls_out = subprocess.check_output(
            ["git", "-C", str(ROOT), "ls-tree", "-r", "--name-only", ref, "third_party/main/intel-llvm/patches"],
            text=True,
        )
        for rel in sorted(ls_out.splitlines()):
            if rel.endswith(".patch"):
                (stage / rel).write_text(git_show(ref, rel), encoding="utf-8")
        write_tar_gz_from_dir(stage, orig)

    # orig-src.tar.gz: single top-level `src/` containing intel-llvm/, rocm-device-libs/, and all OFFLINE_DEPS
    orig_src = pkg_dir / f"xestrata-intel-llvm_{ver}.orig-src.tar.gz"
    src_cache_tar = cache / f"intel-llvm-src-{ver}-{llvm_ref[:12]}-{llvm_mod.DEVICE_LIBS_TAG[:12]}.tar.gz"
    if src_cache_tar.is_file():
        print(f"  reusing cached {src_cache_tar.name}", flush=True)
        shutil.copy2(src_cache_tar, orig_src)
    else:
        with tempfile.TemporaryDirectory(prefix="obs-llvm-src-") as td:
            src_root = Path(td)
            export_git_or_download(
                ROOT / ".tools" / "intel-llvm" / "src",
                llvm_ref,
                "https://github.com/intel/llvm",
                src_root / "intel-llvm",
                cache / "llvm-deps" / f"intel-llvm-{llvm_ref[:12]}.tar.gz",
            )
            export_git_or_download(
                ROOT / ".tools" / "intel-llvm" / "rocm-device-libs",
                llvm_mod.DEVICE_LIBS_TAG,
                "https://github.com/ROCm/llvm-project",
                src_root / "rocm-device-libs",
                cache / "llvm-deps" / f"rocm-llvm-{llvm_mod.DEVICE_LIBS_TAG[:12]}.tar.gz",
                sparse_subpath="amd/device-libs",
            )
            for folder, _var, repo_url, dep_ref, sparse_subpath in llvm_mod.OFFLINE_DEPS:
                tar_cache = cache / "llvm-deps" / f"{folder}-{dep_ref[:16]}.tar.gz"
                export_git_or_download(
                    Path("/nonexistent"),
                    dep_ref,
                    repo_url,
                    src_root / folder,
                    tar_cache,
                    sparse_subpath=sparse_subpath,
                )
            print(f"  packing {src_cache_tar.name} (this takes ~15s) ...", flush=True)
            write_tar_gz_from_dir(src_root, src_cache_tar, prefix="src")
        shutil.copy2(src_cache_tar, orig_src)

    (pkg_dir / "xestrata-intel-llvm.spec").write_text(recipes.intel_llvm_spec(ver, rev), encoding="utf-8")
    deb_files, bdeps = recipes.intel_llvm_deb_files(ver, rev)
    deb_tar = pkg_dir / f"xestrata-intel-llvm_{ver}-{rev}.debian.tar.gz"
    write_debian_tar_gz(deb_files, deb_tar)
    dsc = recipes.render_dsc(
        source="xestrata-intel-llvm",
        binary="xestrata-intel-llvm",
        version=f"{ver}-{rev}",
        build_depends=bdeps,
        files=[orig, orig_src, deb_tar],
    )
    (pkg_dir / "xestrata-intel-llvm.dsc").write_text(dsc, encoding="utf-8")
    (pkg_dir / "PKGBUILD").write_text(recipes.intel_llvm_pkgbuild(ver, rev), encoding="utf-8")
    (pkg_dir / "_constraints").write_text(recipes.render_constraints(16, 40, 4), encoding="utf-8")
    (pkg_dir / "_meta").write_text(
        recipes.render_package_meta(
            project, "xestrata-intel-llvm",
            "intel/llvm DPC++ toolchain for XeStrata (build-only)",
            "Build-only intel/llvm DPC++ toolchain with XeStrata patches and ROCm device libraries.",
            publish=False,
        ),
        encoding="utf-8",
    )


# ---- 3. xestrata-free ----

def prepare_free(
    out_root: Path,
    cache: Path,
    project: str,
    commit: str,
    pins: dict[str, object],
    llama_commit: str,
) -> None:
    upstream = str(pins["upstream"])
    rev = str(pins["rev"])
    print(f"[3/4] Preparing xestrata-free ({upstream}-{rev}, commit {commit[:12]}) ...", flush=True)
    pkg_dir = out_root / "xestrata-free"
    shutil.rmtree(pkg_dir, ignore_errors=True)
    pkg_dir.mkdir(parents=True)

    orig = pkg_dir / f"xestrata-free_{upstream}.orig.tar.gz"
    subprocess.run(
        ["git", "-C", str(ROOT), "archive", "--format=tar.gz", "-o", str(orig), commit],
        check=True,
    )

    deps_map = pins["deps"]
    assert isinstance(deps_map, dict)
    aot_src = pins["aot_src"]
    assert isinstance(aot_src, tuple)
    aot_images = pins["aot_images"]
    assert isinstance(aot_images, dict)

    orig_deps = pkg_dir / f"xestrata-free_{upstream}.orig-deps.tar.gz"
    with tempfile.TemporaryDirectory(prefix="obs-free-deps-") as td:
        droot = Path(td)
        llama_tar = download(
            f"https://github.com/ggml-org/llama.cpp/archive/{llama_commit}.tar.gz",
            cache / "free-deps" / f"llama.cpp-{llama_commit[:12]}.tar.gz",
        )
        shutil.copy2(llama_tar, droot / llama_tar.name)
        for name, (url, sha) in deps_map.items():
            fname = f"{name}-{Path(url).name}"
            p = download(url, cache / "free-deps" / fname, expected_sha256=sha)
            shutil.copy2(p, droot / fname)
        aot_src_name = f"aotriton-{Path(aot_src[0]).name}"
        p = download(aot_src[0], cache / "free-deps" / aot_src_name, expected_sha256=aot_src[1])
        shutil.copy2(p, droot / aot_src_name)
        for _fam, (url, sha) in sorted(aot_images.items()):
            fname = Path(url).name
            p = download(url, cache / "free-deps" / fname, expected_sha256=sha)
            shutil.copy2(p, droot / fname)
        write_tar_gz_from_dir(droot, orig_deps, prefix="deps")

    (pkg_dir / "xestrata-free.spec").write_text(recipes.free_spec(upstream, rev, commit), encoding="utf-8")
    deb_files, bdeps = recipes.free_deb_files(upstream, rev, commit)
    deb_tar = pkg_dir / f"xestrata-free_{upstream}-{rev}.debian.tar.gz"
    write_debian_tar_gz(deb_files, deb_tar)
    dsc = recipes.render_dsc(
        source="xestrata-free",
        binary="xestrata-free",
        version=f"{upstream}-{rev}",
        build_depends=bdeps,
        files=[orig, orig_deps, deb_tar],
    )
    (pkg_dir / "xestrata-free.dsc").write_text(dsc, encoding="utf-8")
    (pkg_dir / "PKGBUILD").write_text(recipes.free_pkgbuild(upstream, rev, commit), encoding="utf-8")
    (pkg_dir / "_constraints").write_text(recipes.render_constraints(16, 35, 4), encoding="utf-8")
    (pkg_dir / "_meta").write_text(
        recipes.render_package_meta(
            project, "xestrata-free",
            "XeStrata (free software)",
            "Run Qwen3.8-Flash-Next, other LLMs and image models locally on Intel and AMD GPUs and CPUs.",
            publish=True,
        ),
        encoding="utf-8",
    )


# ---- 4. xestrata-gui ----

def collect_nuget_packages(ref: str) -> tuple[dict[tuple[str, str], str], str]:
    """Read launcher/{Gui,Core}/packages.lock.json at `ref` and return
    ({(pkg_id_lower, resolved_ver): contentHash_sha512_b64}, avalonia_version)."""
    pkgs: dict[tuple[str, str], str] = {}
    avalonia_ver = ""
    for lock_rel in ("launcher/Gui/packages.lock.json", "launcher/Core/packages.lock.json"):
        data = json.loads(git_show(ref, lock_rel))
        for _tfm, entries in data.get("dependencies", {}).items():
            for pkg_id, info in entries.items():
                if info.get("type") == "Project":
                    continue
                ver = info.get("resolved")
                chash = info.get("contentHash")
                if not ver or not chash:
                    continue
                key = (pkg_id.lower(), ver)
                if key in pkgs and pkgs[key] != chash:
                    raise SystemExit(f"prepare: conflicting NuGet contentHash for {key}")
                pkgs[key] = chash
                if pkg_id.lower() == "avalonia":
                    avalonia_ver = ver
    if not avalonia_ver:
        raise SystemExit("prepare: could not find Avalonia version in packages.lock.json")
    return pkgs, avalonia_ver


def prepare_gui(out_root: Path, cache: Path, project: str, commit: str, pins: dict[str, object]) -> None:
    upstream = str(pins["upstream"])
    rev = str(pins["rev"])
    print(f"[4/4] Preparing xestrata-gui ({upstream}-{rev}, commit {commit[:12]}) ...", flush=True)
    pkg_dir = out_root / "xestrata-gui"
    shutil.rmtree(pkg_dir, ignore_errors=True)
    pkg_dir.mkdir(parents=True)

    orig = pkg_dir / f"xestrata-gui_{upstream}.orig.tar.gz"
    subprocess.run(
        ["git", "-C", str(ROOT), "archive", "--format=tar.gz", "-o", str(orig), commit, "--", *GUI_SOURCE_PATHS],
        check=True,
    )

    nuget_pkgs, avalonia_ver = collect_nuget_packages(commit)
    orig_nuget = pkg_dir / f"xestrata-gui_{upstream}.orig-nuget.tar.gz"
    with tempfile.TemporaryDirectory(prefix="obs-gui-nuget-") as td:
        nroot = Path(td)
        pdir = nroot / "pkgs"
        ldir = nroot / "licenses"
        pdir.mkdir()
        ldir.mkdir()
        for (pid, ver), chash in sorted(nuget_pkgs.items()):
            ver_l = ver.lower()
            fname = f"{pid}.{ver_l}.nupkg"
            # NuGet's contentHash in packages.lock.json is computed over the signature-stripped package
            # (verified strictly by `dotnet restore -p:RestoreLockedMode=true` during the offline build).
            # Reuse launcher/.nuget/packages when its .nupkg.metadata matches contentHash, else fetch nuget.org.
            local_dir = ROOT / "launcher" / ".nuget" / "packages" / pid / ver_l
            local_pkg = local_dir / fname
            local_meta = local_dir / ".nupkg.metadata"
            if local_pkg.is_file() and local_meta.is_file():
                meta = json.loads(local_meta.read_text(encoding="utf-8"))
                if meta.get("contentHash") == chash:
                    shutil.copy2(local_pkg, pdir / fname)
                    continue
            url = f"https://api.nuget.org/v3-flatcontainer/{pid}/{ver_l}/{fname}"
            p = download(url, cache / "nuget" / fname)
            if not zipfile.is_zipfile(p):
                p.unlink(missing_ok=True)
                raise SystemExit(f"prepare: downloaded {fname} is not a valid nupkg zip")
            shutil.copy2(p, pdir / fname)
        # Pre-fetch every HTTP license text that launcher_notices.py needs for linux-x64
        for name, _ver_key, _lic, _src, texts, _globs in launcher_notices.components("linux-x64"):
            slug = "".join(c if c.isalnum() else "-" for c in name.split(" (")[0].lower()).strip("-")
            for t in texts:
                if t.startswith("http"):
                    url = t.format(avalonia=avalonia_ver)
                    fname = f"{slug}-{Path(url).name}"
                    p = download(url, cache / "gui-licenses" / f"{avalonia_ver}-{fname}")
                    shutil.copy2(p, ldir / fname)
        write_tar_gz_from_dir(nroot, orig_nuget, prefix="nuget")

    (pkg_dir / "xestrata-gui.spec").write_text(recipes.gui_spec(upstream, rev), encoding="utf-8")
    deb_files, bdeps = recipes.gui_deb_files(upstream, rev)
    deb_tar = pkg_dir / f"xestrata-gui_{upstream}-{rev}.debian.tar.gz"
    write_debian_tar_gz(deb_files, deb_tar)
    dsc = recipes.render_dsc(
        source="xestrata-gui",
        binary="xestrata-gui",
        version=f"{upstream}-{rev}",
        build_depends=bdeps,
        files=[orig, orig_nuget, deb_tar],
    )
    (pkg_dir / "xestrata-gui.dsc").write_text(dsc, encoding="utf-8")
    (pkg_dir / "PKGBUILD").write_text(recipes.gui_pkgbuild(upstream, rev), encoding="utf-8")
    (pkg_dir / "_constraints").write_text(recipes.render_constraints(4, 8, 2), encoding="utf-8")
    (pkg_dir / "_meta").write_text(
        recipes.render_package_meta(
            project, "xestrata-gui",
            "XeStrata optional GUI launcher",
            "Optional GUI launcher for XeStrata (Avalonia / .NET 10).",
            publish=True, only_repos=recipes.GUI_REPOS,
        ),
        encoding="utf-8",
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "build" / "obs", help="output directory (default: build/obs)")
    ap.add_argument("--cache", type=Path, default=ROOT / "build" / "obs-cache",
                    help="download cache (default: build/obs-cache)")
    ap.add_argument("--ref", default="HEAD", help="git ref to package (default: HEAD)")
    ap.add_argument("--project", default="home:MistVVKs:xestrata", help="OBS project name")
    ap.add_argument("--user", default="MistVVKs", help="OBS maintainer userid")
    ap.add_argument("--repos", nargs="+", default=None,
                    help="subset of OBS repository names for project.meta.xml (default: all 10)")
    ap.add_argument("--only", nargs="+", choices=("rocm7-stubs", "intel-llvm", "free", "gui"), default=None,
                    help="subset of packages to prepare (default: all 4)")
    ap.add_argument("--llvm-rev", default="1", help="Release/revision for xestrata-intel-llvm (default: 1)")
    ap.add_argument("--rocm-stubs-ver", default="7.2.0", help="Version for xestrata-rocm7-stubs (default: 7.2.0)")
    a = ap.parse_args()

    out = a.out.resolve()
    cache = a.cache.resolve()
    out.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)

    commit = git_rev_parse(a.ref)
    pins = parse_cmake_pins(git_show(commit, "CMakeLists.txt"))
    llama_commit = parse_llama_commit(git_show(commit, "setup.py"))

    (out / "project.meta.xml").write_text(
        recipes.render_project_meta(a.project, a.user, repos=a.repos), encoding="utf-8"
    )

    wanted = set(a.only) if a.only else {"rocm7-stubs", "intel-llvm", "free", "gui"}
    if "rocm7-stubs" in wanted:
        prepare_rocm7_stubs(out, cache, a.project, a.rocm_stubs_ver)
    if "intel-llvm" in wanted:
        prepare_intel_llvm(out, cache, a.project, commit, a.llvm_rev)
    if "free" in wanted:
        prepare_free(out, cache, a.project, commit, pins, llama_commit)
    if "gui" in wanted:
        prepare_gui(out, cache, a.project, commit, pins)

    print(f"Done. OBS staging written to {out}", flush=True)


if __name__ == "__main__":
    main()

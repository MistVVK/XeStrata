#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""tools/package/obs/build_free.py - offline build/install driver for xestrata-free packages.

Shared by RPM (.spec), DEB (debian/rules) and Arch (PKGBUILD) inside OBS and local offline
Podman verification.  Builds aotriton (NOIMAGE mode from source, plus MIT GPU kernel images),
configures and builds XeStrata in free package mode using local offline dependency archives,
writes NOTICES.json and runs `cmake --install` into --destdir.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tarfile
from pathlib import Path

# Full RDNA2-RDNA4 architecture list for stub-ROCm builds (matching Fedora 44/45's rocBLAS set
# minus gfx1152/1153 which intel/llvm 7.2 lacks targets for).
STUB_HIP_ARCHS = (
    "gfx1030;gfx1031;gfx1035;gfx1036;gfx1100;gfx1101;gfx1102;gfx1103;gfx1150;gfx1151;gfx1200;gfx1201"
)
# Pinned aotriton 0.15b commit/tree SHAs matching CMakeLists.txt (signed into the kernel images).
AOTRITON_CI_SHA1 = "ebcd732348ed216d98e71a18c0ae341c7742a935"
AOTRITON_GIT_TREESHA1 = "162eacc0555cea7afd748764d51d474b84797f61"


def run(cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    print("+ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def build_aotriton(
    aot_src_tar: Path,
    images_tars: list[Path],
    work: Path,
    rocm_prefix: Path | None,
    jobs: int,
) -> Path:
    """Build libaotriton_v2.so from source in NOIMAGE mode and unpack MIT GPU kernel images."""
    src_parent = work / "aotriton-src"
    build_dir = work / "aotriton-build"
    install_dir = work / "aotriton"
    if not (install_dir / "lib" / "libaotriton_v2.so").exists():
        shutil.rmtree(src_parent, ignore_errors=True)
        src_parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(aot_src_tar) as tf:
            tf.extractall(src_parent)
        src_dir = next(p for p in src_parent.iterdir() if p.is_dir())
        env = dict(
            os.environ,
            AOTRITON_CI_SUPPLIED_SHA1=AOTRITON_CI_SHA1,
            AOTRITON_GIT_TREESHA1=AOTRITON_GIT_TREESHA1,
        )
        cfg = [
            "cmake", "-G", "Ninja", "-S", str(src_dir), "-B", str(build_dir),
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DCMAKE_INSTALL_PREFIX={install_dir}",
            "-DCMAKE_INSTALL_LIBDIR=lib",
            "-DAOTRITON_NOIMAGE_MODE=ON",
            "-DAOTRITON_NO_PYTHON=ON",
        ]
        if rocm_prefix is not None:
            cfg.append(f"-DCMAKE_PREFIX_PATH={rocm_prefix}")
        elif Path("/opt/rocm/lib/cmake").is_dir():
            cfg.append("-DCMAKE_PREFIX_PATH=/opt/rocm")
        run(cfg, env=env)
        run(["cmake", "--build", str(build_dir), "-j", str(jobs)], env=env)
        run(["cmake", "--install", str(build_dir)], env=env)
    # Unpack kernel image tarballs (each contains aotriton/lib/aotriton.images/...)
    img_root = work / "aotriton-images-unpack"
    img_root.mkdir(parents=True, exist_ok=True)
    for tar_path in images_tars:
        with tarfile.open(tar_path) as tf:
            tf.extractall(img_root)
    unpacked_images = img_root / "aotriton" / "lib" / "aotriton.images"
    if unpacked_images.is_dir():
        dest_images = install_dir / "lib" / "aotriton.images"
        shutil.copytree(unpacked_images, dest_images, dirs_exist_ok=True)
    return install_dir


def collect_rocm_licenses(distro: str, rocm_prefix: Path | None, dest: Path) -> None:
    """Gather ROCm BLAS header license texts for engine_notices.py --rocm."""
    dest.mkdir(parents=True, exist_ok=True)
    if rocm_prefix is not None and (rocm_prefix / "share" / "licenses").is_dir():
        for f in sorted((rocm_prefix / "share" / "licenses").glob("LICENSE-*.txt")):
            shutil.copy2(f, dest / f.name)
        return
    if distro in ("debian", "ubuntu"):
        for pkg in ("librocblas-dev", "libhipblaslt-dev", "libhipblas-common-dev"):
            src = Path(f"/usr/share/doc/{pkg}/copyright")
            if src.is_file():
                shutil.copy2(src, dest / f"LICENSE-{pkg}.txt")
    elif distro in ("fedora", "opensuse"):
        for pkg in ("rocblas", "hipblaslt", "hipblas-common"):
            for d in sorted(Path("/usr/share/licenses").glob(f"*{pkg}*")):
                for f in sorted(d.iterdir()):
                    if f.is_file():
                        shutil.copy2(f, dest / f"LICENSE-{pkg}-{f.name}.txt")
    elif distro == "arch":
        for pkg in ("rocblas", "hipblaslt", "hipblas-common"):
            for d in sorted(Path("/usr/share/licenses").glob(f"*{pkg}*")):
                for f in sorted(d.iterdir()):
                    if f.is_file():
                        shutil.copy2(f, dest / f"LICENSE-{pkg}-{f.name}.txt")
    if not list(dest.glob("LICENSE-*.txt")):
        raise SystemExit(f"build_free: no ROCm BLAS license texts found for distro={distro}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, required=True, help="XeStrata source tree")
    ap.add_argument("--deps", type=Path, required=True, help="directory with offline dependency archives")
    ap.add_argument("--llvm", type=Path, required=True, help="installed xestrata-intel-llvm prefix")
    ap.add_argument("--build", type=Path, required=True, help="working build directory")
    ap.add_argument("--destdir", type=Path, required=True, help="DESTDIR for cmake --install")
    ap.add_argument("--distro", choices=("debian", "ubuntu", "fedora", "opensuse", "arch"), required=True)
    ap.add_argument("--libdir", default="lib", help="CMAKE_INSTALL_LIBDIR (e.g. lib, lib64, lib/x86_64-linux-gnu)")
    ap.add_argument("--rocm-prefix", type=Path, default=None,
                    help="explicit ROCm prefix (e.g. /usr/lib/xestrata-rocm7 for stub builds)")
    ap.add_argument("--hip-archs", default="rocblas",
                    help="STRATA_HIP_ARCHS (default: rocblas; stub builds use STUB_HIP_ARCHS)")
    ap.add_argument("--runtime-json", required=True,
                    help="JSON object for STRATA_PACKAGE_RUNTIME (BUILD.json's runtime field)")
    ap.add_argument("--commit", default="", help="git commit hash for BUILD.json")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    a = ap.parse_args()

    src = a.src.resolve()
    deps = a.deps.resolve()
    llvm = a.llvm.resolve()
    build = a.build.resolve()
    destdir = a.destdir.resolve()
    build.mkdir(parents=True, exist_ok=True)

    # Validate runtime JSON early
    json.loads(a.runtime_json)

    # Unpack llama.cpp into build/llama.cpp
    llama_dir = build / "llama.cpp"
    if not (llama_dir / "CMakeLists.txt").is_file():
        llama_tar = next(deps.glob("llama.cpp-*.tar.*"))
        tmp = build / "llama-unpack"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        with tarfile.open(llama_tar) as tf:
            tf.extractall(tmp)
        unpacked = next(p for p in tmp.iterdir() if p.is_dir())
        shutil.move(str(unpacked), str(llama_dir))
        shutil.rmtree(tmp, ignore_errors=True)

    # Build aotriton NOIMAGE from source + unpack GPU kernel images
    aot_tar = next(p for p in sorted(deps.glob("aotriton-*.tar.*")) if "-images-" not in p.name)
    img_tars = sorted(deps.glob("aotriton-*-images-amd-*.tar.gz"))
    aot_root = build_aotriton(aot_tar, img_tars, build, a.rocm_prefix, a.jobs)

    # Locate pinned source archives in --deps
    def find_dep(glob_pat: str) -> Path:
        found = sorted(deps.glob(glob_pat))
        if not found:
            raise SystemExit(f"build_free: missing offline archive matching {glob_pat} in {deps}")
        return found[0]

    hip_archs = STUB_HIP_ARCHS if (a.rocm_prefix is not None and a.hip_archs == "rocblas") else a.hip_archs

    eng_build = build / "engine"
    cmake_args = [
        "cmake", "-G", "Ninja", "-S", str(src), "-B", str(eng_build),
        "-DCMAKE_BUILD_TYPE=Release",
        "-DCMAKE_INSTALL_PREFIX=/usr",
        f"-DCMAKE_INSTALL_LIBDIR={a.libdir}",
        f"-DCMAKE_C_COMPILER={llvm / 'bin' / 'clang'}",
        f"-DCMAKE_CXX_COMPILER={llvm / 'bin' / 'clang++'}",
        "-DSTRATA_LICENSE=free",
        "-DSTRATA_ENABLE_XE=ON",
        "-DSTRATA_NATIVE_EXPERTS=ON",
        "-DSTRATA_BUILD_TESTS=OFF",
        "-DSTRATA_PORTABLE=ON",
        f"-DSTRATA_GGML_DIR={llama_dir}",
        "-DSTRATA_PACKAGE=ON",
        "-DSTRATA_PACKAGE_NAME=xestrata-free",
        f"-DSTRATA_HIP_ARCHS={hip_archs}",
        f"-DSTRATA_PACKAGE_RUNTIME={a.runtime_json}",
        f"-DSTRATA_PACKAGE_COMMIT={a.commit}",
        f"-DSTRATA_ONEMATH_SOURCE={find_dep('oneMath-*.tar.*')}",
        f"-DSTRATA_ONEDNN_SOURCE={find_dep('oneDNN-*.tar.*')}",
        f"-DSTRATA_XGRAMMAR_SOURCE={find_dep('xgrammar-*.tar.*')}",
        f"-DSTRATA_DLPACK_SOURCE={find_dep('dlpack-*.tar.*')}",
        f"-DSTRATA_KITCHEN_SOURCE={find_dep('comfy-kitchen-*.tar.*')}",
        f"-DSTRATA_AOTRITON_ROOT={aot_root}",
    ]
    if a.rocm_prefix is not None:
        cmake_args.append(f"-DCMAKE_PREFIX_PATH={a.rocm_prefix}")
    run(cmake_args)
    run(["cmake", "--build", str(eng_build), "--target",
         "strata", "strata-image", "strata-vision", "onemath_backend_libs", "-j", str(a.jobs)])

    rocm_lic = build / "rocm-texts"
    collect_rocm_licenses(a.distro, a.rocm_prefix, rocm_lic)
    run([
        "python3", str(src / "tools" / "package" / "engine_notices.py"),
        "--src", str(src), "--build", str(eng_build), "--rocm", str(rocm_lic),
        "--out", str(eng_build / "package" / "NOTICES.json"),
    ])

    install_env = dict(os.environ, DESTDIR=str(destdir))
    run(["cmake", "--install", str(eng_build), "--strip"], env=install_env)


if __name__ == "__main__":
    main()

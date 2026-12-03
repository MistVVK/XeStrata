#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""tools/package/obs/rocm7_stubs_build.py - build-only ROCm 7.2 headers and ELF link stubs.

Runs completely offline inside OBS / Podman for distributions whose archive lacks ROCm 7
(Ubuntu 24.04, Debian 13).  Installs MIT/NCSA-licensed ROCm 7.2 headers, CMake package configs,
license texts, and minimal ELF stub shared libraries (libamdhip64.so.7, librocblas.so.5,
libhipblaslt.so.1) under --prefix (e.g. /usr/lib/xestrata-rocm7) so xestrata-intel-llvm and
xestrata-free build cleanly against the ROCm 7 / 10 ABI.  Never shipped to end users.
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

ROCM_VERSION = "7.2.0"
HIP_MAJOR, HIP_MINOR, HIP_PATCH = 7, 2, 0
ROCBLAS_VERSION = (5, 2, 0)
HIPBLASLT_VERSION = (1, 2, 0)


def copy_tree(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.copytree(src, dst, dirs_exist_ok=True, symlinks=True)
    else:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, dst, symlinks=True)


def parse_hip_map(map_in: Path) -> tuple[str, list[str]]:
    """Convert ROCm/clr hipamd/src/hip_hcc.map.in into a concrete linker version script and
    return (script_text, sorted_c_symbol_names)."""
    raw = map_in.read_text(encoding="utf-8")
    # hip_hcc.map.in uses version blocks like:
    #   hip_4.2 { global: sym1; extern "C++" { ... }; local: *; };
    # Strip C++ blocks and comments; keep exact version node names and inheritance (`} hip_4.2;`).
    cleaned_lines: list[str] = []
    symbols: set[str] = set()
    in_global = False
    in_local = False
    in_extern_cpp = False
    for line in raw.splitlines():
        s = re.sub(r"#.*$", "", line).strip()
        if not s:
            continue
        if in_extern_cpp:
            if "}" in s:
                in_extern_cpp = False
                continue
            # Entries like `hipCreateSurfaceObject*;` inside extern "C++" also export the plain C symbol
            # under the enclosing hip_X.Y version block.
            m = re.fullmatch(r"([A-Za-z_][A-Za-z0-9_]*)\*?\s*;", s)
            if m:
                symbols.add(m.group(1))
                cleaned_lines.append(f"    {m.group(1)};")
            continue
        if s.startswith('extern "C++"'):
            if "}" not in s:
                in_extern_cpp = True
            continue
        if s.startswith("global:"):
            in_global = True
            in_local = False
            cleaned_lines.append(s)
            continue
        if s.startswith("local:"):
            in_global = False
            in_local = True
            cleaned_lines.append(s)
            continue
        if "{" in s or "}" in s:
            if "}" in s:
                in_global = False
                in_local = False
            cleaned_lines.append(s)
            continue
        if in_local:
            cleaned_lines.append(f"    {s}")
            continue
        if in_global:
            # Keep plain C identifier symbols (and base names of `foo*;` wildcards).
            m = re.fullmatch(r"([A-Za-z_][A-Za-z0-9_]*)\*?\s*;", s)
            if m:
                symbols.add(m.group(1))
                cleaned_lines.append(f"    {m.group(1)};")
    return "\n".join(cleaned_lines) + "\n", sorted(symbols)


def parse_exported_c_funcs(headers: list[Path], export_macro: str, prefixes: tuple[str, ...]) -> list[str]:
    """Extract exported C function names declared with `export_macro` across `headers`."""
    syms: set[str] = set()
    # Match declarations like:
    #   ROCBLAS_EXPORT rocblas_status rocblas_create_handle(
    #   HIPBLASLT_EXPORT hipblasStatus_t hipblasLtCreate(
    pat = re.compile(
        rf"\b{re.escape(export_macro)}\b[^;{{}}]*?\b((?:"
        + "|".join(re.escape(p) for p in prefixes)
        + r")[A-Za-z0-9_]*)\s*\(",
        re.S,
    )
    for h in headers:
        text = h.read_text(encoding="utf-8", errors="replace")
        # Strip // ... and /* ... */ comments in one pass
        text = re.sub(r"//[^\n]*|/\*.*?\*/", " ", text, flags=re.S)
        for m in pat.finditer(text):
            syms.add(m.group(1))
    return sorted(syms)


def build_stub_so(
    cc: str,
    symbols: list[str],
    soname: str,
    out_so: Path,
    version_script: str | None = None,
) -> None:
    """Compile a minimal ELF shared library exporting `symbols` with `soname`."""
    out_so.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="rocm7-stub-") as td:
        tdir = Path(td)
        c_src = tdir / "stubs.c"
        lines = ["/* Generated build-only ABI link stub; never executed at run time. */\n"]
        for s in symbols:
            lines.append(f"void {s}(void) {{}}\n")
        c_src.write_text("".join(lines), encoding="utf-8")
        cmd = [cc, "-shared", "-fPIC", "-O2", f"-Wl,-soname,{soname}", "-o", str(out_so), str(c_src)]
        if version_script is not None:
            vmap = tdir / "vers.map"
            vmap.write_text(version_script, encoding="utf-8")
            cmd.append(f"-Wl,--version-script={vmap}")
        subprocess.run(cmd, check=True)


def write_hip_version_header(inc: Path) -> None:
    out = inc / "hip" / "hip_version.h"
    out.parent.mkdir(parents=True, exist_ok=True)
    hip_ver_int = HIP_MAJOR * 10000000 + HIP_MINOR * 100000 + HIP_PATCH
    out.write_text(
        "#ifndef HIP_VERSION_H\n"
        "#define HIP_VERSION_H\n"
        f"#define HIP_VERSION_MAJOR {HIP_MAJOR}\n"
        f"#define HIP_VERSION_MINOR {HIP_MINOR}\n"
        f"#define HIP_VERSION_PATCH {HIP_PATCH}\n"
        f"#define HIP_VERSION_GITHASH \"rocm-{ROCM_VERSION}\"\n"
        f"#define HIP_VERSION_BUILD_ID 0\n"
        f"#define HIP_VERSION_BUILD_NAME \"\"\n"
        f"#define HIP_VERSION {hip_ver_int}\n"
        "#define __HIP_HAS_GET_PCH 0\n"
        "#endif\n",
        encoding="utf-8",
    )


def write_hip_version_markers(prefix: Path) -> None:
    """Write share/hip/version and bin/.hipVersion so clang++ -x hip --rocm-path=<prefix>
    detects ROCm 7.2 and auto-includes __clang_hip_runtime_wrapper.h (__device__, etc.)."""
    body = (
        f"HIP_VERSION_MAJOR={HIP_MAJOR}\n"
        f"HIP_VERSION_MINOR={HIP_MINOR}\n"
        f"HIP_VERSION_PATCH={HIP_PATCH}\n"
        f"HIP_VERSION_GITHASH=rocm-{ROCM_VERSION}\n"
    )
    for rel in ("share/hip/version", "bin/.hipVersion"):
        p = prefix / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body, encoding="utf-8")


def write_rocblas_generated_headers(inc: Path) -> None:
    maj, mn, pat = ROCBLAS_VERSION
    rdir = inc / "rocblas" / "internal"
    rdir.mkdir(parents=True, exist_ok=True)
    (rdir / "rocblas-version.h").write_text(
        "#ifndef ROCBLAS_VERSION_H\n"
        "#define ROCBLAS_VERSION_H\n"
        f"#define ROCBLAS_VERSION_MAJOR {maj}\n"
        f"#define ROCBLAS_VERSION_MINOR {mn}\n"
        f"#define ROCBLAS_VERSION_PATCH {pat}\n"
        "#define ROCBLAS_VERSION_TWEAK rocm-7.2.0\n"
        "#endif\n",
        encoding="utf-8",
    )
    (rdir / "rocblas-export.h").write_text(
        "#ifndef ROCBLAS_EXPORT_H\n"
        "#define ROCBLAS_EXPORT_H\n"
        "#define ROCBLAS_EXPORT __attribute__((visibility(\"default\")))\n"
        "#define ROCBLAS_NO_EXPORT __attribute__((visibility(\"hidden\")))\n"
        "#define ROCBLAS_DEPRECATED __attribute__((__deprecated__))\n"
        "#define ROCBLAS_DEPRECATED_EXPORT ROCBLAS_EXPORT ROCBLAS_DEPRECATED\n"
        "#define ROCBLAS_DEPRECATED_NO_EXPORT ROCBLAS_NO_EXPORT ROCBLAS_DEPRECATED\n"
        "#endif\n",
        encoding="utf-8",
    )


def write_hipblaslt_generated_headers(inc: Path) -> None:
    maj, mn, pat = HIPBLASLT_VERSION
    hdir = inc / "hipblaslt"
    hdir.mkdir(parents=True, exist_ok=True)
    (hdir / "hipblaslt-version.h").write_text(
        "#ifndef HIPBLASLT_VERSION_H\n"
        "#define HIPBLASLT_VERSION_H\n"
        f"#define HIPBLASLT_VERSION_MAJOR {maj}\n"
        f"#define HIPBLASLT_VERSION_MINOR {mn}\n"
        f"#define HIPBLASLT_VERSION_PATCH {pat}\n"
        "#define HIPBLASLT_VERSION_TWEAK rocm-7.2.0\n"
        "#endif\n",
        encoding="utf-8",
    )
    (hdir / "hipblaslt-export.h").write_text(
        "#ifndef HIPBLASLT_EXPORT_H\n"
        "#define HIPBLASLT_EXPORT_H\n"
        "#define HIPBLASLT_EXPORT __attribute__((visibility(\"default\")))\n"
        "#define HIPBLASLT_NO_EXPORT __attribute__((visibility(\"hidden\")))\n"
        "#define HIPBLASLT_DEPRECATED __attribute__((__deprecated__))\n"
        "#define HIPBLASLT_DEPRECATED_EXPORT HIPBLASLT_EXPORT HIPBLASLT_DEPRECATED\n"
        "#define HIPBLASLT_DEPRECATED_NO_EXPORT HIPBLASLT_NO_EXPORT HIPBLASLT_DEPRECATED\n"
        "#endif\n",
        encoding="utf-8",
    )


def write_cmake_configs(prefix: Path) -> None:
    cmake_dir = prefix / "lib" / "cmake"
    inc = "${_XESTRATA_ROCM_PREFIX}/include"
    lib = "${_XESTRATA_ROCM_PREFIX}/lib"

    def write_pkg(name: str, version: str, body: str) -> None:
        d = cmake_dir / name
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{name}-config.cmake").write_text(
            "get_filename_component(_XESTRATA_ROCM_PREFIX \"${CMAKE_CURRENT_LIST_DIR}/../../..\" ABSOLUTE)\n"
            + body,
            encoding="utf-8",
        )
        (d / f"{name}-config-version.cmake").write_text(
            f"set(PACKAGE_VERSION \"{version}\")\n"
            "set(PACKAGE_VERSION_COMPATIBLE TRUE)\n"
            "if(\"${PACKAGE_FIND_VERSION}\" STREQUAL \"${PACKAGE_VERSION}\")\n"
            "  set(PACKAGE_VERSION_EXACT TRUE)\n"
            "endif()\n",
            encoding="utf-8",
        )

    write_pkg(
        "hip",
        ROCM_VERSION,
        f"set(HIP_VERSION \"{ROCM_VERSION}\")\n"
        f"set(hip_VERSION \"{ROCM_VERSION}\")\n"
        f"set(hip_VERSION_MAJOR {HIP_MAJOR})\n"
        f"set(hip_VERSION_MINOR {HIP_MINOR})\n"
        f"set(hip_VERSION_PATCH {HIP_PATCH})\n"
        f"set(HIP_INCLUDE_DIRS \"{inc}\")\n"
        f"set(HIP_LIBRARIES \"{lib}/libamdhip64.so\")\n"
        "if(NOT TARGET hip::amdhip64)\n"
        "  add_library(hip::amdhip64 SHARED IMPORTED)\n"
        "  set_target_properties(hip::amdhip64 PROPERTIES\n"
        f"    IMPORTED_LOCATION \"{lib}/libamdhip64.so.7\"\n"
        f"    IMPORTED_SONAME \"libamdhip64.so.7\"\n"
        f"    INTERFACE_INCLUDE_DIRECTORIES \"{inc}\"\n"
        "    INTERFACE_COMPILE_DEFINITIONS \"__HIP_PLATFORM_AMD__=1\")\n"
        "endif()\n"
        "if(NOT TARGET hip::host)\n"
        "  add_library(hip::host INTERFACE IMPORTED)\n"
        "  set_target_properties(hip::host PROPERTIES\n"
        "    INTERFACE_LINK_LIBRARIES \"hip::amdhip64\"\n"
        f"    INTERFACE_INCLUDE_DIRECTORIES \"{inc}\"\n"
        "    INTERFACE_COMPILE_DEFINITIONS \"__HIP_PLATFORM_AMD__=1\")\n"
        "endif()\n",
    )
    write_pkg(
        "hipblas-common",
        ROCM_VERSION,
        "if(NOT TARGET roc::hipblas-common)\n"
        "  add_library(roc::hipblas-common INTERFACE IMPORTED)\n"
        "  set_target_properties(roc::hipblas-common PROPERTIES\n"
        f"    INTERFACE_INCLUDE_DIRECTORIES \"{inc}\")\n"
        "endif()\n",
    )
    write_pkg(
        "rocblas",
        ".".join(str(x) for x in ROCBLAS_VERSION),
        "find_package(hip REQUIRED)\n"
        "if(NOT TARGET roc::rocblas)\n"
        "  add_library(roc::rocblas SHARED IMPORTED)\n"
        "  set_target_properties(roc::rocblas PROPERTIES\n"
        f"    IMPORTED_LOCATION \"{lib}/librocblas.so.5\"\n"
        f"    IMPORTED_SONAME \"librocblas.so.5\"\n"
        f"    INTERFACE_INCLUDE_DIRECTORIES \"{inc}\"\n"
        "    INTERFACE_LINK_LIBRARIES \"hip::host\")\n"
        "endif()\n",
    )
    write_pkg(
        "hipblaslt",
        ".".join(str(x) for x in HIPBLASLT_VERSION),
        "find_package(hip REQUIRED)\n"
        "find_package(hipblas-common REQUIRED)\n"
        "if(NOT TARGET roc::hipblaslt)\n"
        "  add_library(roc::hipblaslt SHARED IMPORTED)\n"
        "  set_target_properties(roc::hipblaslt PROPERTIES\n"
        f"    IMPORTED_LOCATION \"{lib}/libhipblaslt.so.1\"\n"
        f"    IMPORTED_SONAME \"libhipblaslt.so.1\"\n"
        f"    INTERFACE_INCLUDE_DIRECTORIES \"{inc}\"\n"
        "    INTERFACE_LINK_LIBRARIES \"hip::host;roc::hipblas-common\")\n"
        "endif()\n",
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sources", type=Path, required=True,
                    help="directory containing unpacked hip/, clr/, rocblas/, hipblaslt/, hipblas-common/, rocr/")
    ap.add_argument("--prefix", type=Path, required=True,
                    help="installation prefix (e.g. debian/xestrata-rocm7-stubs/usr/lib/xestrata-rocm7)")
    ap.add_argument("--cc", default="gcc", help="C compiler used to build stub shared libraries")
    a = ap.parse_args()

    src = a.sources.resolve()
    prefix = a.prefix.resolve()
    inc = prefix / "include"
    lib = prefix / "lib"
    lic = prefix / "share" / "licenses"
    inc.mkdir(parents=True, exist_ok=True)
    lib.mkdir(parents=True, exist_ok=True)
    lic.mkdir(parents=True, exist_ok=True)

    # 1. Headers
    copy_tree(src / "hip" / "include" / "hip", inc / "hip")
    copy_tree(src / "clr" / "hipamd" / "include" / "hip", inc / "hip")
    copy_tree(src / "rocr" / "runtime" / "hsa-runtime" / "inc", inc / "hsa")
    copy_tree(src / "rocblas" / "library" / "include", inc / "rocblas")
    # rocblas headers are included as <rocblas/rocblas.h> and <rocblas/internal/...>
    copy_tree(src / "hipblaslt" / "library" / "include" / "hipblaslt", inc / "hipblaslt")
    copy_tree(src / "hipblas-common" / "library" / "include" / "hipblas-common", inc / "hipblas-common")
    write_hip_version_header(inc)
    write_hip_version_markers(prefix)
    write_rocblas_generated_headers(inc)
    write_hipblaslt_generated_headers(inc)

    # 2. License texts (for engine_notices.py --rocm)
    for name, rel in (
        ("LICENSE-hip.txt", "hip/LICENSE.txt"),
        ("LICENSE-rocblas.txt", "rocblas/LICENSE.md"),
        ("LICENSE-hipblaslt.txt", "hipblaslt/LICENSE.md"),
        ("LICENSE-hipblas-common.txt", "hipblas-common/LICENSE.md"),
    ):
        cand = src / rel
        if not cand.is_file():
            matches = sorted((src / rel.split("/", 1)[0]).glob("LICENSE*"))
            if not matches:
                raise SystemExit(f"missing license text under {src / rel.split('/', 1)[0]}")
            cand = matches[0]
        shutil.copy2(cand, lic / name)

    # 3. Build stub shared libraries with exact upstream SONAMEs and HIP symbol versions
    hip_script, hip_syms = parse_hip_map(src / "clr" / "hipamd" / "src" / "hip_hcc.map.in")
    if len(hip_syms) < 100:
        raise SystemExit(f"unexpectedly few HIP symbols parsed from hip_hcc.map.in: {len(hip_syms)}")
    hip_so = lib / "libamdhip64.so.7"
    build_stub_so(a.cc, hip_syms, "libamdhip64.so.7", hip_so, version_script=hip_script)
    (lib / "libamdhip64.so").symlink_to("libamdhip64.so.7")

    rocblas_headers = sorted((inc / "rocblas").rglob("*.h"))
    rocblas_syms = parse_exported_c_funcs(rocblas_headers, "ROCBLAS_EXPORT", ("rocblas_",))
    if len(rocblas_syms) < 50:
        raise SystemExit(f"unexpectedly few rocBLAS symbols parsed: {len(rocblas_syms)}")
    rocblas_so = lib / "librocblas.so.5"
    build_stub_so(a.cc, rocblas_syms, "librocblas.so.5", rocblas_so)
    (lib / "librocblas.so").symlink_to("librocblas.so.5")

    hipblaslt_headers = sorted((inc / "hipblaslt").rglob("*.h"))
    hipblaslt_syms = parse_exported_c_funcs(hipblaslt_headers, "HIPBLASLT_EXPORT", ("hipblasLt", "hipblaslt_"))
    if len(hipblaslt_syms) < 20:
        raise SystemExit(f"unexpectedly few hipBLASLt symbols parsed: {len(hipblaslt_syms)}")
    hipblaslt_so = lib / "libhipblaslt.so.1"
    build_stub_so(a.cc, hipblaslt_syms, "libhipblaslt.so.1", hipblaslt_so)
    (lib / "libhipblaslt.so").symlink_to("libhipblaslt.so.1")

    # 4. CMake package configs
    write_cmake_configs(prefix)
    print(f"rocm7_stubs_build: installed {len(hip_syms)} HIP, {len(rocblas_syms)} rocBLAS, "
          f"{len(hipblaslt_syms)} hipBLASLt stub symbols into {prefix}")


if __name__ == "__main__":
    main()

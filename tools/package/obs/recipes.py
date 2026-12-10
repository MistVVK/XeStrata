# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""tools/package/obs/recipes.py - OBS metadata, _constraints, RPM .spec, Debian control/rules/dsc
and Arch PKGBUILD generators for xestrata-rocm7-stubs, xestrata-intel-llvm, xestrata-free and
xestrata-gui.
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

MAINTAINER = "MistVVK <jffyc82pzv@privaterelay.appleid.com>"
HOMEPAGE = "https://github.com/MistVVK/XeStrata"

# All 10 target OBS repositories (x86_64, all rebuild="local").
# Each entry: (obs_repo_name, [(path_project, path_repo), ...])
OBS_REPOS: tuple[tuple[str, tuple[tuple[str, str], ...]], ...] = (
    ("Debian_13", (("Debian:13", "update"),)),
    ("xUbuntu_24.04", (("Ubuntu:24.04", "update"), ("Ubuntu:24.04", "universe-update"))),
    ("xUbuntu_26.04", (("Ubuntu:26.04", "update"), ("Ubuntu:26.04", "universe-update"))),
    ("xUbuntu_26.10", (("Ubuntu:26.10", "update"), ("Ubuntu:26.10", "universe-update"))),
    ("Fedora_44", (("Fedora:44", "update"),)),
    ("Fedora_45", (("Fedora:45", "update"),)),
    ("openSUSE_Leap_16.1", (("Archiving", "16.1"), ("openSUSE:Leap:16.1", "standard"), ("science:GPU:ROCm", "16.1"))),
    ("openSUSE_Slowroll", (("openSUSE:Slowroll", "standard"),)),
    ("openSUSE_Tumbleweed", (("openSUSE:Factory", "snapshot"),)),
    ("Arch_Extra", (("Arch:Extra", "standard"),)),
)

STUB_ROCM_REPOS = ("Debian_13", "xUbuntu_24.04")
GUI_REPOS = ("xUbuntu_24.04", "xUbuntu_26.04", "xUbuntu_26.10", "Fedora_44", "Fedora_45", "Arch_Extra")


def render_project_meta(project: str, user: str, repos: list[str] | None = None) -> str:
    """OBS project _meta XML: rebuild='local' on every repo and debuginfo disabled globally."""
    wanted = set(repos) if repos else {r[0] for r in OBS_REPOS}
    repo_blocks = []
    for name, paths in OBS_REPOS:
        if name not in wanted:
            continue
        p_lines = "\n".join(f'    <path project="{proj}" repository="{repo}"/>' for proj, repo in paths)
        repo_blocks.append(
            f'  <repository name="{name}" rebuild="local">\n'
            f"{p_lines}\n"
            "    <arch>x86_64</arch>\n"
            "  </repository>"
        )
    return (
        f'<project name="{project}">\n'
        "  <title>XeStrata (free software packages)</title>\n"
        "  <description>Free-software builds of XeStrata (Intel GPU, AMD GPU and CPU) and its optional GUI."
        "</description>\n"
        f'  <person userid="{user}" role="maintainer"/>\n'
        "  <debuginfo>\n"
        "    <disable/>\n"
        "  </debuginfo>\n"
        + "\n".join(repo_blocks)
        + "\n</project>\n"
    )


def render_package_meta(
    project: str,
    pkg: str,
    title: str,
    description: str,
    publish: bool = True,
    only_repos: tuple[str, ...] | None = None,
) -> str:
    """OBS package _meta XML."""
    parts = [
        f'<package name="{pkg}" project="{project}">',
        f"  <title>{title}</title>",
        f"  <description>{description}</description>",
    ]
    if only_repos is not None:
        parts.append("  <build>")
        parts.append("    <disable/>")
        for r in only_repos:
            parts.append(f'    <enable repository="{r}"/>')
        parts.append("  </build>")
    if not publish:
        parts.append("  <publish>")
        parts.append("    <disable/>")
        parts.append("  </publish>")
    parts.append("</package>")
    return "\n".join(parts) + "\n"


def render_constraints(mem_gb: int, disk_gb: int, cpus: int | None = None) -> str:
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        "<constraints>",
        "  <hardware>",
        f'    <memory><size unit="G">{mem_gb}</size></memory>',
        f'    <disk><size unit="G">{disk_gb}</size></disk>',
    ]
    if cpus is not None:
        lines.append(f"    <processors>{cpus}</processors>")
    lines += ["  </hardware>", "</constraints>"]
    return "\n".join(lines) + "\n"


def dsc_file_entries(files: list[Path]) -> tuple[str, str, str]:
    """Return (Checksums-Sha1, Checksums-Sha256, Files/MD5) lines for a Debian .dsc."""
    sha1s, sha256s, md5s = [], [], []
    for p in files:
        data = p.read_bytes()
        sz = len(data)
        sha1s.append(f" {hashlib.sha1(data).hexdigest()} {sz} {p.name}")
        sha256s.append(f" {hashlib.sha256(data).hexdigest()} {sz} {p.name}")
        md5s.append(f" {hashlib.md5(data).hexdigest()} {sz} {p.name}")
    return "\n".join(sha1s), "\n".join(sha256s), "\n".join(md5s)


def render_dsc(
    source: str,
    binary: str,
    version: str,
    build_depends: str,
    files: list[Path],
    arch: str = "amd64",
) -> str:
    sha1, sha256, md5 = dsc_file_entries(files)
    return (
        "Format: 3.0 (quilt)\n"
        f"Source: {source}\n"
        f"Binary: {binary}\n"
        f"Architecture: {arch}\n"
        f"Version: {version}\n"
        f"Maintainer: {MAINTAINER}\n"
        f"Homepage: {HOMEPAGE}\n"
        "Standards-Version: 4.7.0\n"
        f"Build-Depends: {build_depends}\n"
        "Checksums-Sha1:\n"
        f"{sha1}\n"
        "Checksums-Sha256:\n"
        f"{sha256}\n"
        "Files:\n"
        f"{md5}\n"
    )


def render_deb_changelog(pkg: str, version: str, message: str) -> str:
    now = time.strftime("%a, %d %b %Y %H:%M:%S +0000", time.gmtime())
    return (
        f"{pkg} ({version}) unstable; urgency=medium\n\n"
        f"  * {message}\n\n"
        f" -- {MAINTAINER}  {now}\n"
    )


def render_rpm_changelog(version: str, message: str) -> str:
    now = time.strftime("%a %b %d %Y", time.gmtime())
    return f"%changelog\n* {now} {MAINTAINER} - {version}\n- {message}\n"


# ---- 1. xestrata-rocm7-stubs (Ubuntu 24.04 & Debian 13 build-only DEB) ----

def rocm7_stubs_deb_files(version: str) -> dict[str, str]:
    control = (
        "Source: xestrata-rocm7-stubs\n"
        "Section: devel\n"
        "Priority: optional\n"
        f"Maintainer: {MAINTAINER}\n"
        "Build-Depends: debhelper-compat (= 13), gcc, python3\n"
        "Standards-Version: 4.7.0\n"
        f"Homepage: {HOMEPAGE}\n\n"
        "Package: xestrata-rocm7-stubs\n"
        "Architecture: amd64\n"
        "Description: Build-only ROCm 7.2 headers and link stubs for XeStrata\n"
        " MIT/NCSA ROCm 7.2 headers and minimal ELF ABI stubs (libamdhip64.so.7,\n"
        " librocblas.so.5, libhipblaslt.so.1) used only while building XeStrata\n"
        " packages on distributions without ROCm 7.\n"
    )
    rules = (
        "#!/usr/bin/make -f\n"
        "%:\n"
        "\tdh $@\n\n"
        "override_dh_auto_build:\n"
        "\ttrue\n\n"
        "override_dh_auto_install:\n"
        "\tpython3 rocm7_stubs_build.py --sources sources "
        "--prefix $(CURDIR)/debian/xestrata-rocm7-stubs/usr/lib/xestrata-rocm7\n\n"
        "override_dh_shlibdeps:\n"
        "\ttrue\n\n"
        "override_dh_strip:\n"
        "\ttrue\n"
    )
    return {
        "control": control,
        "rules": rules,
        "changelog": render_deb_changelog("xestrata-rocm7-stubs", f"{version}-1",
                                          "Build-only ROCm 7.2 headers and ELF link stubs."),
        "source/format": "3.0 (quilt)\n",
    }


# ---- 2. xestrata-intel-llvm (build-only toolchain for all 10 distros) ----

def intel_llvm_spec(ver: str, rev: str) -> str:
    return f"""%global debug_package %{{nil}}
%global _build_id_links none
%global __strip /bin/true
%global __brp_check_rpaths %{{nil}}

Name:           xestrata-intel-llvm
Version:        {ver}
Release:        {rev}
Summary:        intel/llvm DPC++ toolchain for building XeStrata (build-only)
License:        Apache-2.0 WITH LLVM-exception AND NCSA AND MIT AND BSD-3-Clause
URL:            {HOMEPAGE}
Source0:        xestrata-intel-llvm_{ver}.orig.tar.gz
Source1:        xestrata-intel-llvm_{ver}.orig-src.tar.gz
AutoReqProv:    no

BuildRequires:  cmake
BuildRequires:  gcc-c++
BuildRequires:  git-core
BuildRequires:  hwloc-devel
BuildRequires:  libzstd-devel
BuildRequires:  lld
BuildRequires:  opencl-headers
BuildRequires:  python3
BuildRequires:  rocm-hip-devel
%if 0%{{?suse_version}}
BuildRequires:  libzstd-devel-static
BuildRequires:  ninja
%else
BuildRequires:  libzstd-static
BuildRequires:  ninja-build
%endif

%description
Build-only intel/llvm DPC++ toolchain with XeStrata patches and ROCm device
libraries for compiling xestrata-free.

%prep
%setup -q -c -n xestrata-intel-llvm-{ver} -a 1

%build
unset CFLAGS CXXFLAGS FFLAGS FCFLAGS LDFLAGS
export NO_BRP_CHECK_RPATH=true
mkdir -p "%{{_builddir}}/llvm-build" "%{{_builddir}}/llvm-install"
python3 tools/intel_llvm_build.py --free --yes --no-probe \\
  --offline-sources "$PWD/src" \\
  --build-dir "%{{_builddir}}/llvm-build" \\
  --install-prefix "%{{_builddir}}/llvm-install" \\
  --ram-per-link-job 12000 \\
  --jobs "%{{?_smp_build_ncpus}}%{{!?_smp_build_ncpus:4}}"

%install
mkdir -p "%{{buildroot}}%{{_libdir}}/xestrata-llvm"
cp -a "%{{_builddir}}/llvm-install/." "%{{buildroot}}%{{_libdir}}/xestrata-llvm/"

%files
%{{_libdir}}/xestrata-llvm

{render_rpm_changelog(f"{ver}-{rev}", "Build-only intel/llvm DPC++ toolchain for XeStrata.")}"""


def intel_llvm_deb_files(ver: str, rev: str) -> tuple[dict[str, str], str]:
    bdeps = (
        "debhelper-compat (= 13), cmake, ninja-build, g++, git, lld, "
        "libhwloc-dev, libzstd-dev, opencl-headers, python3, "
        "libamdhip64-dev (>= 7) | xestrata-rocm7-stubs"
    )
    control = (
        "Source: xestrata-intel-llvm\n"
        "Section: devel\n"
        "Priority: optional\n"
        f"Maintainer: {MAINTAINER}\n"
        f"Build-Depends: {bdeps}\n"
        "Standards-Version: 4.7.0\n"
        f"Homepage: {HOMEPAGE}\n\n"
        "Package: xestrata-intel-llvm\n"
        "Architecture: amd64\n"
        "Description: intel/llvm DPC++ toolchain for building XeStrata (build-only)\n"
        " Build-only intel/llvm DPC++ toolchain with XeStrata patches and ROCm device\n"
        " libraries for compiling xestrata-free.\n"
    )
    rules = (
        "#!/usr/bin/make -f\n"
        "JOBS := $(shell nproc)\n\n"
        "%:\n"
        "\tdh $@\n\n"
        "override_dh_auto_build:\n"
        "\tunset CFLAGS CXXFLAGS CPPFLAGS LDFLAGS; \\\n"
        "\texport HIP_PLATFORM=amd; \\\n"
        "\tROCM_ARGS=\"\"; \\\n"
        "\tif [ -d /usr/lib/xestrata-rocm7/include/hip ]; then \\\n"
        "\t  ROCM_ARGS=\"--rocm-dir /usr/lib/xestrata-rocm7 --rocm-lib-dir /usr/lib/xestrata-rocm7/lib\"; \\\n"
        "\tfi; \\\n"
        "\tpython3 tools/intel_llvm_build.py --free --yes --no-probe \\\n"
        "\t  --offline-sources $(CURDIR)/src \\\n"
        "\t  --build-dir $(CURDIR)/_build \\\n"
        "\t  --install-prefix $(CURDIR)/_install \\\n"
        "\t  --ram-per-link-job 12000 \\\n"
        "\t  --jobs $(JOBS) $$ROCM_ARGS\n\n"
        "override_dh_auto_install:\n"
        "\tmkdir -p $(CURDIR)/debian/xestrata-intel-llvm/usr/lib/xestrata-llvm\n"
        "\tcp -a $(CURDIR)/_install/. $(CURDIR)/debian/xestrata-intel-llvm/usr/lib/xestrata-llvm/\n\n"
        "override_dh_shlibdeps:\n"
        "\ttrue\n\n"
        "override_dh_strip:\n"
        "\ttrue\n"
    )
    files = {
        "control": control,
        "rules": rules,
        "changelog": render_deb_changelog("xestrata-intel-llvm", f"{ver}-{rev}",
                                          "Build-only intel/llvm DPC++ toolchain for XeStrata."),
        "source/format": "3.0 (quilt)\n",
    }
    return files, bdeps


def intel_llvm_pkgbuild(ver: str, rev: str) -> str:
    return f"""# Maintainer: {MAINTAINER}
pkgname=xestrata-intel-llvm
pkgver={ver}
pkgrel={rev}
pkgdesc="intel/llvm DPC++ toolchain for building XeStrata (build-only)"
arch=('x86_64')
url="{HOMEPAGE}"
license=('Apache-2.0 WITH LLVM-exception' 'NCSA' 'MIT' 'BSD-3-Clause')
makedepends=('cmake' 'ninja' 'gcc' 'git' 'lld' 'hwloc' 'zstd' 'opencl-headers' 'python' 'hip-runtime-amd')
options=('!strip' '!debug' '!lto')
source=(
  "xestrata-intel-llvm_${{pkgver}}.orig.tar.gz"
  "xestrata-intel-llvm_${{pkgver}}.orig-src.tar.gz"
)
sha256sums=('SKIP' 'SKIP')

build() {{
  unset CFLAGS CXXFLAGS LDFLAGS
  cd "${{srcdir}}"
  python3 tools/intel_llvm_build.py --free --yes --no-probe \\
    --offline-sources "${{srcdir}}/src" \\
    --build-dir "${{srcdir}}/_build" \\
    --install-prefix "${{srcdir}}/_install" \\
    --ram-per-link-job 12000 \\
    --jobs "$(nproc)"
}}

package() {{
  install -dm755 "${{pkgdir}}/usr/lib/xestrata-llvm"
  cp -a "${{srcdir}}/_install/." "${{pkgdir}}/usr/lib/xestrata-llvm/"
}}
"""


# ---- 3. xestrata-free (published main package for all 10 distros) ----

def free_spec(upstream: str, rev: str, commit: str) -> str:
    # RPM version uses ~ for pre-releases if any (same as packaging.cmake)
    req_excl = (
        "libxestrata_dev|libsycl|libur_|libumf|libonemath|libdnnl|libaotriton|"
        "libcudnn|libcuda|libnvidia-ml|libcublas|libmkl_|"
        "libamdhip64|libhsa-runtime64|libamd_comgr|librocblas|libhipblaslt"
    )
    lic = (
        "LGPL-3.0-or-later AND MIT AND Apache-2.0 AND Apache-2.0 WITH LLVM-exception "
        "AND BSD-3-Clause AND BSD-2-Clause AND NCSA AND OFL-1.1"
    )
    rt_line = (
        'RUNTIME="{\\"intel\\": $(json_list "$INTEL_L0"), '
        '\\"onednn\\": $(json_list "$INTEL_OCL"), '
        '\\"amd\\": $(json_list "$ROCM_PKGS")}"'
    )
    return f"""%global debug_package %{{nil}}
%global _build_id_links none
%global __strip /bin/true
%global __brp_python_bytecompile %{{nil}}
%global __brp_check_rpaths %{{nil}}
%global xestrata_rev {rev}
%global __provides_exclude_from ^%{{_libdir}}/xestrata/engine/.*$
%global __requires_exclude ^({req_excl})

Name:           xestrata-free
Version:        {upstream}
Release:        {rev}
Summary:        Run Qwen3.8-Flash-Next and image models on Intel and AMD GPUs (free software)
License:        {lic}
URL:            {HOMEPAGE}
Source0:        xestrata-free_{upstream}.orig.tar.gz
Source1:        xestrata-free_{upstream}.orig-deps.tar.gz

BuildRequires:  blosc2-devel
BuildRequires:  cmake
BuildRequires:  gcc-c++
BuildRequires:  git-core
BuildRequires:  hipblas-common-devel
BuildRequires:  hipblaslt-devel
BuildRequires:  hwloc-devel
BuildRequires:  libzstd-devel
BuildRequires:  lld
BuildRequires:  opencl-headers
BuildRequires:  patchelf
BuildRequires:  python3
BuildRequires:  rocblas-devel
BuildRequires:  rocm-clang
BuildRequires:  rocm-clang-runtime-devel
BuildRequires:  rocm-device-libs
BuildRequires:  rocm-hip-devel
BuildRequires:  xestrata-intel-llvm
BuildRequires:  xz-devel
%if 0%{{?suse_version}}
BuildRequires:  ninja
%else
BuildRequires:  ninja-build
%endif

Requires:       python3 >= 3.10
Requires:       python3-jsonschema
Requires:       python3-numpy
Requires:       python3-psutil
Requires:       python3-regex
Requires:       python3-requests
Requires:       python3-tqdm
%if 0%{{?suse_version}}
Requires:       python3-Jinja2
Requires:       python3-Pillow
Requires:       python3-PyYAML
Recommends:     libjxl-tools
Recommends:     poppler-tools
Recommends:     ffmpeg
Recommends:     level-zero
Recommends:     libze_intel_gpu1
Recommends:     intel-opencl
Recommends:     libOpenCL1
Recommends:     rocm-hip
Recommends:     librocblas5
Recommends:     libhipblaslt1
%else
Requires:       python3-jinja2
Requires:       python3-pillow
Requires:       python3-pyyaml
Recommends:     libjxl-utils
Recommends:     poppler-utils
Recommends:     ffmpeg-free
Recommends:     oneapi-level-zero
Recommends:     intel-level-zero
Recommends:     intel-opencl
Recommends:     OpenCL-ICD-Loader
Recommends:     rocm-hip
Recommends:     rocblas
Recommends:     hipblaslt
%endif
Suggests:       xestrata-gui
Provides:       xestrata-engine = %{{version}}-%{{xestrata_rev}}
Conflicts:      xestrata-engine

%description
XeStrata runs Qwen3.8-Flash-Next, other language models, image generation and
translation locally on Intel Arc GPUs, AMD Radeon GPUs (RDNA2 and later) and
CPUs, built exclusively from free software.

%prep
%setup -q -c -n xestrata-free-{upstream} -a 1

%build
unset CFLAGS CXXFLAGS FFLAGS FCFLAGS LDFLAGS
export NO_BRP_CHECK_RPATH=true
pkg_of() {{
  f=$(readlink -f "$(find /usr/lib /usr/lib64 -name "$1" 2>/dev/null | head -n 1)")
  rpm -qf --qf '%%{{NAME}}' "$f"
}}
ROCM_PKGS="$(pkg_of libamdhip64.so), $(pkg_of librocblas.so), $(pkg_of libhipblaslt.so)"
json_list() {{ printf '["%s"]' "$(echo "$1" | sed 's/, */", "/g')"; }}
%if 0%{{?suse_version}}
DISTRO=opensuse
INTEL_L0="level-zero, libze_intel_gpu1"
INTEL_OCL="intel-opencl, libOpenCL1"
%else
DISTRO=fedora
INTEL_L0="oneapi-level-zero, intel-level-zero"
INTEL_OCL="intel-opencl, OpenCL-ICD-Loader"
%endif
{rt_line}
python3 tools/package/obs/build_free.py \\
  --src "$PWD" \\
  --deps "$PWD/deps" \\
  --llvm "%{{_libdir}}/xestrata-llvm" \\
  --build "%{{_builddir}}/xestrata-build" \\
  --destdir "%{{_builddir}}/xestrata-stage" \\
  --distro "$DISTRO" \\
  --libdir "%{{_lib}}" \\
  --runtime-json "$RUNTIME" \\
  --commit "{commit}" \\
  --jobs "%{{?_smp_build_ncpus}}%{{!?_smp_build_ncpus:4}}"

%install
mkdir -p "%{{buildroot}}"
cp -a "%{{_builddir}}/xestrata-stage/." "%{{buildroot}}/"

%files
%{{_bindir}}/xestrata
/usr/lib/systemd/user/xestrata.service
%{{_datadir}}/xestrata
%{{_libdir}}/xestrata
%{{_datadir}}/doc/xestrata-free

{render_rpm_changelog(f"{upstream}-{rev}", f"XeStrata {upstream}-{rev} free package.")}"""


def free_deb_files(upstream: str, rev: str, commit: str) -> tuple[dict[str, str], str]:
    bdeps = (
        "debhelper-compat (= 13), cmake, ninja-build, g++, git, lld, "
        "libhwloc-dev, libzstd-dev, libblosc2-dev, liblzma-dev, opencl-headers, "
        "patchelf, python3, xestrata-intel-llvm, "
        "libamdhip64-dev (>= 7) | xestrata-rocm7-stubs, "
        "librocblas-dev (>= 7) | xestrata-rocm7-stubs, "
        "libhipblaslt-dev | xestrata-rocm7-stubs, "
        "libhipblas-common-dev | xestrata-rocm7-stubs, "
        "rocm-device-libs-21 | rocm-device-libs-22 | xestrata-rocm7-stubs, "
        "clang-21 | clang-22 | xestrata-rocm7-stubs, "
        "libclang-rt-21-dev | libclang-rt-22-dev | xestrata-rocm7-stubs"
    )
    control = (
        "Source: xestrata-free\n"
        "Section: science\n"
        "Priority: optional\n"
        f"Maintainer: {MAINTAINER}\n"
        f"Build-Depends: {bdeps}\n"
        "Standards-Version: 4.7.0\n"
        f"Homepage: {HOMEPAGE}\n\n"
        "Package: xestrata-free\n"
        "Architecture: amd64\n"
        "Depends: ${shlibs:Depends}, ${misc:Depends}, python3 (>= 3.10), python3-numpy, "
        "python3-jinja2, python3-regex, python3-yaml, python3-tqdm, python3-requests, "
        "python3-pil, python3-psutil, python3-jsonschema\n"
        "Recommends: libjxl-tools, poppler-utils, ffmpeg, ${xestrata:Recommends}\n"
        "Suggests: xestrata-gui, ${xestrata:Suggests}\n"
        f"Provides: xestrata-engine (= {upstream}-{rev})\n"
        "Conflicts: xestrata-engine\n"
        "Replaces: xestrata-engine\n"
        "Description: Run Qwen3.8-Flash-Next and image models on Intel and AMD GPUs (free)\n"
        " XeStrata runs Qwen3.8-Flash-Next, other language models, image generation and\n"
        " translation locally on Intel Arc GPUs, AMD Radeon GPUs (RDNA2 and later) and\n"
        " CPUs, built exclusively from free software.\n"
    )
    rules = f"""#!/usr/bin/make -f
JOBS := $(shell nproc)
STAGE := $(CURDIR)/debian/xestrata-free

%:
\tdh $@

override_dh_auto_clean:
\ttrue

override_dh_auto_configure:
\ttrue

override_dh_auto_test:
\ttrue

override_dh_auto_build:
\tset -e; \\
\tunset CFLAGS CXXFLAGS CPPFLAGS LDFLAGS; \\
\texport HIP_PLATFORM=amd; \\
\tDISTRO=ubuntu; \\
\tif grep -q '^ID=debian' /etc/os-release 2>/dev/null; then DISTRO=debian; fi; \\
\tjson_list() {{ printf '["%s"]' "$$(echo "$$1" | sed 's/, */", "/g')"; }}; \\
\tpkg_of() {{ \\
\t  f=$$(readlink -f "$$(find /usr/lib /usr/lib64 -name "$$1" 2>/dev/null | head -n 1)"); \\
\t  dpkg -S "$$f" | cut -d: -f1; \\
\t}}; \\
\tif [ -d /usr/lib/xestrata-rocm7/lib/cmake ]; then \\
\t  ROCM_ARG="--rocm-prefix /usr/lib/xestrata-rocm7"; \\
\t  ROCM_JSON="[]"; \\
\telse \\
\t  ROCM_ARG=""; \\
\t  ROCM_PKGS="$$(pkg_of libamdhip64.so), $$(pkg_of librocblas.so), $$(pkg_of libhipblaslt.so)"; \\
\t  ROCM_JSON=$$(json_list "$$ROCM_PKGS"); \\
\tfi; \\
\tif [ "$$DISTRO" = debian ]; then \\
\t  INTEL_L0="[]"; \\
\t  INTEL_OCL='["ocl-icd-libopencl1"]'; \\
\telse \\
\t  INTEL_L0='["libze1", "libze-intel-gpu1", "libigc2", "libigdfcl2"]'; \\
\t  INTEL_OCL='["intel-opencl-icd", "ocl-icd-libopencl1"]'; \\
\tfi; \\
\tRUNTIME="{{\\"intel\\": $$INTEL_L0, \\"onednn\\": $$INTEL_OCL, \\"amd\\": $$ROCM_JSON}}"; \\
\tpython3 tools/package/obs/build_free.py \\
\t  --src "$(CURDIR)" \\
\t  --deps "$(CURDIR)/deps" \\
\t  --llvm /usr/lib/xestrata-llvm \\
\t  --build "$(CURDIR)/_build" \\
\t  --destdir "$(CURDIR)/_stage" \\
\t  --distro "$$DISTRO" \\
\t  --libdir lib/x86_64-linux-gnu \\
\t  --runtime-json "$$RUNTIME" \\
\t  --commit "{commit}" \\
\t  --jobs "$(JOBS)" $$ROCM_ARG

override_dh_auto_install:
\tmkdir -p "$(STAGE)"
\tcp -a "$(CURDIR)/_stage/." "$(STAGE)/"

override_dh_shlibdeps:
\tset -e; \\
\tENG=$$(find "$(STAGE)" -type d -path '*/xestrata/engine' | head -n 1); \\
\tdpkg-shlibdeps --ignore-missing-info -Tdebian/xestrata-free.substvars -l"$$ENG/lib" \\
\t  "$$ENG"/xestrata-engine "$$ENG"/xestrata-device "$$ENG"/xestrata-image "$$ENG"/xestrata-vision \\
\t  "$$ENG"/xestrata-image-qi-train "$$ENG"/xestrata-image-mf-train "$$ENG"/xestrata-image-mf-pre \\
\t  "$$ENG"/xestrata-image-moss-train "$$ENG"/xestrata-image-anima-train "$$ENG"/xestrata-image-p-h3-image-train \\
\t  $$(find "$$ENG/lib" -type f \\( -name 'libsycl.so*' -o -name 'libumf.so*' \\
\t    -o -name 'libur_adapter_level_zero*' -o -name 'libonemath.so*' \\)); \\
\tDISTRO=ubuntu; \\
\tif grep -q '^ID=debian' /etc/os-release 2>/dev/null; then DISTRO=debian; fi; \\
\tRECS=""; SUGS=""; \\
\tif [ "$$DISTRO" = debian ]; then \\
\t  RECS="ocl-icd-libopencl1"; \\
\t  SUGS="libze1, libze-intel-gpu1, intel-opencl-icd"; \\
\telse \\
\t  RECS="libze1, libze-intel-gpu1, libigc2, libigdfcl2, intel-opencl-icd, ocl-icd-libopencl1"; \\
\tfi; \\
\tif [ ! -d /usr/lib/xestrata-rocm7/lib/cmake ]; then \\
\t  pkg_of() {{ \\
\t    f=$$(readlink -f "$$(find /usr/lib /usr/lib64 -name "$$1" 2>/dev/null | head -n 1)"); \\
\t    dpkg -S "$$f" | cut -d: -f1; \\
\t  }}; \\
\t  RECS="$$RECS, $$(pkg_of libamdhip64.so), $$(pkg_of librocblas.so), $$(pkg_of libhipblaslt.so)"; \\
\tfi; \\
\techo "xestrata:Recommends=$$RECS" >> debian/xestrata-free.substvars; \\
\techo "xestrata:Suggests=$$SUGS" >> debian/xestrata-free.substvars

override_dh_dwz:
\ttrue

override_dh_strip:
\ttrue
"""
    files = {
        "control": control,
        "rules": rules,
        "changelog": render_deb_changelog("xestrata-free", f"{upstream}-{rev}",
                                          f"XeStrata {upstream}-{rev} free package."),
        "source/format": "3.0 (quilt)\n",
    }
    return files, bdeps


def free_pkgbuild(upstream: str, rev: str, commit: str) -> str:
    pkgver = upstream.replace("-", ".")
    lics = (
        "'LGPL-3.0-or-later' 'MIT' 'Apache-2.0' 'Apache-2.0 WITH LLVM-exception' "
        "'BSD-3-Clause' 'BSD-2-Clause' 'NCSA' 'OFL-1.1'"
    )
    arch_rt = (
        '{"intel": ["level-zero-loader", "intel-compute-runtime"], '
        '"onednn": ["intel-compute-runtime", "ocl-icd"], '
        '"amd": ["hip-runtime-amd", "rocblas", "hipblaslt"]}'
    )
    return f"""# Maintainer: {MAINTAINER}
pkgname=xestrata-free
pkgver={pkgver}
pkgrel={rev}
pkgdesc="Run Qwen3.8-Flash-Next and image models on Intel and AMD GPUs (free software)"
arch=('x86_64')
url="{HOMEPAGE}"
license=({lics})
depends=(
  'python' 'python-numpy' 'python-jinja' 'python-regex' 'python-yaml'
  'python-tqdm' 'python-requests' 'python-pillow' 'python-psutil' 'python-jsonschema'
  'hwloc' 'zstd' 'blosc2' 'xz'
)
makedepends=(
  'xestrata-intel-llvm' 'cmake' 'ninja' 'gcc' 'git' 'lld' 'opencl-headers' 'patchelf'
  'hip-runtime-amd' 'rocm-device-libs' 'rocm-llvm' 'rocblas' 'hipblaslt' 'hipblas-common'
)
optdepends=(
  'xestrata-gui: optional launcher GUI'
  'level-zero-loader: Intel GPU Level Zero loader'
  'intel-compute-runtime: Intel GPU Level Zero and OpenCL driver'
  'ocl-icd: OpenCL ICD loader for Intel GPU oneDNN attention'
  'hip-runtime-amd: AMD GPU HIP runtime'
  'rocblas: AMD GPU dense matrix products'
  'hipblaslt: AMD GPU 16-bit and int8 matrix products'
  'libjxl: JPEG XL output for generated images'
  'poppler: PDF input for chat requests'
  'ffmpeg: video tools input and output'
)
provides=("xestrata-engine={upstream}-{rev}")
conflicts=('xestrata-engine')
options=('!strip' '!debug' '!lto')
source=(
  "xestrata-free_{upstream}.orig.tar.gz"
  "xestrata-free_{upstream}.orig-deps.tar.gz"
)
sha256sums=('SKIP' 'SKIP')

build() {{
  unset CFLAGS CXXFLAGS LDFLAGS
  cd "${{srcdir}}"
  RUNTIME='{arch_rt}'
  python3 tools/package/obs/build_free.py \\
    --src "${{srcdir}}" \\
    --deps "${{srcdir}}/deps" \\
    --llvm /usr/lib/xestrata-llvm \\
    --build "${{srcdir}}/_build" \\
    --destdir "${{srcdir}}/_stage" \\
    --distro arch \\
    --libdir lib \\
    --runtime-json "$RUNTIME" \\
    --commit "{commit}" \\
    --jobs "$(nproc)"
}}

package() {{
  cp -a "${{srcdir}}/_stage/." "${{pkgdir}}/"
}}
"""


# ---- 4. xestrata-gui (published optional GUI for the 6 .NET 10 distros) ----

def gui_spec(upstream: str, rev: str) -> str:
    lic = (
        "LGPL-3.0-or-later AND MIT AND BSD-3-Clause AND FTL AND Libpng AND Zlib "
        "AND IJG AND Apache-2.0 AND LicenseRef-Adobe-DNG-SDK"
    )
    return f"""%global debug_package %{{nil}}
%global _build_id_links none
%global __strip /bin/true
%global xestrata_rev {rev}

Name:           xestrata-gui
Version:        {upstream}
Release:        {rev}
Summary:        XeStrata optional GUI launcher
License:        {lic}
URL:            {HOMEPAGE}
Source0:        xestrata-gui_{upstream}.orig.tar.gz
Source1:        xestrata-gui_{upstream}.orig-nuget.tar.gz
AutoReqProv:    no

BuildRequires:  dotnet-sdk-10.0
BuildRequires:  python3

Requires:       dotnet-runtime-10.0
Requires:       fontconfig
Requires:       libICE
Requires:       libSM
Requires:       libX11
Requires:       xestrata-engine = %{{version}}-%{{xestrata_rev}}
Recommends:     google-noto-sans-cjk-fonts

%description
Optional GUI launcher for XeStrata: install a model, start it and configure
options drawn from setup.py. Opens with `xestrata gui` or from the desktop menu.

%prep
%setup -q -c -n xestrata-gui-{upstream} -a 1

%build
python3 tools/package/obs/build_gui.py \\
  --src "$PWD" \\
  --nuget-source "$PWD/nuget/pkgs" \\
  --offline-licenses "$PWD/nuget/licenses" \\
  --work "%{{_builddir}}/gui-work" \\
  --destdir "%{{_builddir}}/gui-stage" \\
  --version "{upstream}-{rev}"

%install
mkdir -p "%{{buildroot}}"
cp -a "%{{_builddir}}/gui-stage/." "%{{buildroot}}/"

%files
/usr/lib/xestrata/launcher
/usr/share/doc/xestrata-gui
/usr/share/applications/xestrata.desktop
/usr/share/icons/hicolor/scalable/apps/xestrata.svg

{render_rpm_changelog(f"{upstream}-{rev}", f"XeStrata {upstream}-{rev} GUI package.")}"""


def gui_deb_files(upstream: str, rev: str) -> tuple[dict[str, str], str]:
    bdeps = "debhelper-compat (= 13), dotnet-sdk-10.0, python3"
    control = (
        "Source: xestrata-gui\n"
        "Section: science\n"
        "Priority: optional\n"
        f"Maintainer: {MAINTAINER}\n"
        f"Build-Depends: {bdeps}\n"
        "Standards-Version: 4.7.0\n"
        f"Homepage: {HOMEPAGE}\n\n"
        "Package: xestrata-gui\n"
        "Architecture: amd64\n"
        f"Depends: dotnet-runtime-10.0, xestrata-engine (= {upstream}-{rev}), "
        "libx11-6, libice6, libsm6, libfontconfig1\n"
        "Recommends: fonts-noto-cjk\n"
        "Description: XeStrata optional GUI launcher\n"
        " Optional GUI launcher for XeStrata: install a model, start it and configure\n"
        " options drawn from setup.py. Opens with `xestrata gui` or from the desktop menu.\n"
    )
    rules = (
        "#!/usr/bin/make -f\n"
        "%:\n"
        "\tdh $@\n\n"
        "override_dh_auto_build:\n"
        "\tpython3 tools/package/obs/build_gui.py \\\n"
        "\t  --src $(CURDIR) \\\n"
        "\t  --nuget-source $(CURDIR)/nuget/pkgs \\\n"
        "\t  --offline-licenses $(CURDIR)/nuget/licenses \\\n"
        "\t  --work $(CURDIR)/_work \\\n"
        "\t  --destdir $(CURDIR)/_stage \\\n"
        f"\t  --version {upstream}-{rev}\n\n"
        "override_dh_auto_install:\n"
        "\tmkdir -p $(CURDIR)/debian/xestrata-gui\n"
        "\tcp -a $(CURDIR)/_stage/. $(CURDIR)/debian/xestrata-gui/\n\n"
        "override_dh_shlibdeps:\n"
        "\ttrue\n\n"
        "override_dh_strip:\n"
        "\ttrue\n"
    )
    files = {
        "control": control,
        "rules": rules,
        "changelog": render_deb_changelog("xestrata-gui", f"{upstream}-{rev}",
                                          f"XeStrata {upstream}-{rev} GUI package."),
        "source/format": "3.0 (quilt)\n",
    }
    return files, bdeps


def gui_pkgbuild(upstream: str, rev: str) -> str:
    pkgver = upstream.replace("-", ".")
    return f"""# Maintainer: {MAINTAINER}
pkgname=xestrata-gui
pkgver={pkgver}
pkgrel={rev}
pkgdesc="XeStrata optional GUI launcher"
arch=('x86_64')
url="{HOMEPAGE}"
license=('LGPL-3.0-or-later' 'MIT' 'BSD-3-Clause' 'Apache-2.0')
depends=('dotnet-runtime-10.0' "xestrata-engine={upstream}-{rev}" 'libx11' 'libice' 'libsm' 'fontconfig')
makedepends=('dotnet-sdk-10.0' 'aspnet-targeting-pack-10.0' 'aspnet-runtime-10.0' 'python')
optdepends=('noto-fonts-cjk: CJK font rendering')
options=('!strip' '!debug')
source=(
  "xestrata-gui_{upstream}.orig.tar.gz"
  "xestrata-gui_{upstream}.orig-nuget.tar.gz"
)
sha256sums=('SKIP' 'SKIP')

build() {{
  cd "${{srcdir}}"
  python3 tools/package/obs/build_gui.py \\
    --src "${{srcdir}}" \\
    --nuget-source "${{srcdir}}/nuget/pkgs" \\
    --offline-licenses "${{srcdir}}/nuget/licenses" \\
    --work "${{srcdir}}/_work" \\
    --destdir "${{srcdir}}/_stage" \\
    --version "{upstream}-{rev}"
}}

package() {{
  cp -a "${{srcdir}}/_stage/." "${{pkgdir}}/"
}}
"""

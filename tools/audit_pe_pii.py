#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ArcHitecture contributors
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
"""Pure-Python PE32/PE32+ import auditor, git-history PII/secret scanner, and Markdown link checker.

Usage:
  python3 tools/audit_pe_pii.py --pe build/win/xestrata-vision.exe --forbid-gpu-dlls
  python3 tools/audit_pe_pii.py --git-range origin/dev..HEAD
  python3 tools/audit_pe_pii.py --check-md-links
  python3 tools/audit_pe_pii.py --self-test
"""
from __future__ import annotations

import argparse
import getpass
import json
import pathlib
import re
import socket
import struct
import subprocess
import sys
import tempfile
import urllib.parse

BINARY_EXT = {
    ".exe", ".dll", ".lib", ".a", ".o", ".obj", ".so", ".bin", ".png", ".jpg",
    ".jpeg", ".gif", ".ico", ".pdf", ".pyc", ".gguf", ".bundle", ".zip", ".gz",
    ".7z", ".zst", ".webp", ".jxl", ".mp4", ".wav", ".ttf", ".woff2",
}

DEFAULT_FORBIDDEN_GPU_DLLS = (
    "sycl", "ze_loader", "opencl", "level_zero", "igc", "d3d", "dxgi", "vulkan", "nvcuda", "cublas",
)

PII_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("win_user_path", re.compile(
        r"[A-Za-z]:[/\\]Users[/\\](?!Public\b|Default\b|YourName\b|user\b|username\b|<user>)[A-Za-z0-9._-]{2,}[/\\]",
        re.I,
    )),
    ("unix_home_path", re.compile(
        r"(?<![A-Za-z0-9_])/home/(?!user\b|ubuntu\b|runner\b|ci\b|<user>)[A-Za-z0-9._-]{2,}/"
    )),
    ("lan_ip", re.compile(r"\b192\.168\.(?!1\.(?:10|20|99)\b)\d{1,3}\.\d{1,3}\b")),
    ("ssh_key_file", re.compile(r"[A-Za-z0-9._-]+_ed25519\b")),
    ("api_key_sk", re.compile(r"(?<![A-Za-z0-9])" + "sk" + r"-[A-Za-z0-9]{20,}")),
    ("api_key_aiza", re.compile("AI" + "za" + r"[0-9A-Za-z\-_]{35}")),
    ("token_ghp", re.compile("gh" + "p_" + r"[A-Za-z0-9]{36}")),
    ("private_key", re.compile("BEGIN " + r"[A-Z ]*" + "PRIVATE KEY")),
]

SAFE_EMAILS = {
    "jffyc82pzv@privaterelay.appleid.com",
}
SAFE_EMAIL_SUFFIXES = (
    "@users.noreply.github.com",
    "noreply@github.com",
    "noreply@anthropic.com",
)
GENERIC_WORDS = {
    "user", "admin", "administrator", "root", "runner", "github", "public", "default", "localhost", "desktop",
}

_MD_LINK = re.compile(r"\[[^\]]*\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)")
_URI_SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")


def parse_pe_imports(exe_path: pathlib.Path) -> list[str]:
    """Pure-Python PE32 / PE32+ import DLL parser (zero external tools required)."""
    data = exe_path.read_bytes()
    if len(data) < 0x40 or data[:2] != b"MZ":
        raise ValueError(f"not a valid PE file: {exe_path}")
    pe_off = struct.unpack_from("<I", data, 0x3C)[0]
    if data[pe_off:pe_off + 4] != b"PE\x00\x00":
        raise ValueError(f"missing PE signature: {exe_path}")
    num_sections = struct.unpack_from("<H", data, pe_off + 6)[0]
    opt_size = struct.unpack_from("<H", data, pe_off + 20)[0]
    opt_off = pe_off + 24
    magic = struct.unpack_from("<H", data, opt_off)[0]
    if magic == 0x20B:      # PE32+
        dd_off = opt_off + 112
    elif magic == 0x10B:    # PE32
        dd_off = opt_off + 96
    else:
        raise ValueError(f"unknown PE optional header magic: 0x{magic:x}")

    import_rva, import_size = struct.unpack_from("<II", data, dd_off + 8)
    if import_rva == 0 or import_size == 0:
        return []

    sec_off = opt_off + opt_size
    sections: list[tuple[int, int, int]] = []
    for i in range(num_sections):
        s = sec_off + i * 40
        vsize, va, raw_size, raw_ptr = struct.unpack_from("<IIII", data, s + 8)
        sections.append((va, max(vsize, raw_size), raw_ptr))

    def rva_to_off(rva: int) -> int | None:
        for va, span, raw_ptr in sections:
            if va <= rva < va + span:
                off = raw_ptr + (rva - va)
                return off if off < len(data) else None
        return None

    dlls: list[str] = []
    desc_off = rva_to_off(import_rva)
    if desc_off is None:
        return []
    while desc_off + 20 <= len(data):
        orig_first, ts, fwd, name_rva, first_thunk = struct.unpack_from("<IIIII", data, desc_off)
        if orig_first == 0 and ts == 0 and fwd == 0 and name_rva == 0 and first_thunk == 0:
            break
        name_off = rva_to_off(name_rva)
        if name_off is not None:
            end = data.find(b"\x00", name_off)
            if end > name_off:
                dlls.append(data[name_off:end].decode("ascii", errors="replace"))
        desc_off += 20
    return sorted(set(dlls), key=str.lower)


def check_pe_files(pe_paths: list[pathlib.Path], forbidden_substrs: list[str]) -> list[dict]:
    findings: list[dict] = []
    low_forbid = [s.lower() for s in forbidden_substrs if s]
    for p in pe_paths:
        try:
            dlls = parse_pe_imports(p)
        except (OSError, ValueError) as e:
            findings.append({"kind": "pe_error", "path": str(p), "detail": str(e)})
            continue
        bad = [d for d in dlls if any(sub in d.lower() for sub in low_forbid)]
        if bad:
            findings.append({"kind": "pe_forbidden_dll", "path": str(p), "dlls": bad, "all_dlls": dlls})
    return findings


def dynamic_host_patterns(allowed_handles: list[str] | tuple[str, ...] = ()) -> list[tuple[str, re.Pattern[str]]]:
    """Build case-insensitive whole-word patterns for the current local username and hostname."""
    patterns: list[tuple[str, re.Pattern[str]]] = []
    seen: set[str] = set()
    skip = GENERIC_WORDS | {h.strip().lower() for h in allowed_handles if h.strip()}

    def add(label: str, val: str) -> None:
        k = val.strip().lower()
        if len(k) < 4 or k in skip or k in seen:
            return
        seen.add(k)
        patterns.append((label, re.compile(r"(?<![A-Za-z0-9])" + re.escape(val.strip()) + r"(?![A-Za-z0-9])", re.I)))

    try:
        add("local_user", getpass.getuser())
    except Exception:
        pass
    try:
        add("local_host", socket.gethostname())
    except OSError:
        pass
    return patterns


def scan_text_for_pii(text: str, patterns: list[tuple[str, re.Pattern[str]]], location: str) -> list[dict]:
    findings: list[dict] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        for label, pat in patterns:
            if pat.search(line):
                findings.append({"kind": "pii", "rule": label, "location": f"{location}:{lineno}"})
                break
    return findings


def _git_out(repo: pathlib.Path, args: list[str]) -> bytes:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True).stdout


def scan_git_range(repo: pathlib.Path, rev_range: str, allowed_handles: list[str] | tuple[str, ...] = (),
                   include_working_tree: bool = True) -> list[dict]:
    """Scan every file blob in each commit in `rev_range`, commit author/committer emails, and working-tree diffs."""
    patterns = list(PII_PATTERNS) + dynamic_host_patterns(allowed_handles)
    findings: list[dict] = []
    commits = _git_out(repo, ["rev-list", rev_range]).decode("utf-8", errors="replace").splitlines()
    for sha in commits:
        meta = _git_out(repo, ["show", "-s", "--format=%ae%n%ce", sha]).decode("utf-8", errors="replace").splitlines()
        for email in meta:
            e = email.strip().lower()
            if not e or e in SAFE_EMAILS or any(e.endswith(suf) for suf in SAFE_EMAIL_SUFFIXES):
                continue
            if not e.endswith(("@example.com", "@localhost")):
                findings.append({"kind": "git_email", "commit": sha[:12], "email": e})
        changed = _git_out(
            repo, ["diff-tree", "--no-commit-id", "--name-only", "-r", "--diff-filter=AM", sha]
        ).decode("utf-8", errors="replace").splitlines()
        for rel in changed:
            if not rel or pathlib.Path(rel).suffix.lower() in BINARY_EXT:
                continue
            try:
                blob = _git_out(repo, ["show", f"{sha}:{rel}"])
            except subprocess.CalledProcessError:
                continue
            if b"\0" in blob[:4096]:
                continue
            text = blob.decode("utf-8", errors="replace")
            findings.extend(scan_text_for_pii(text, patterns, f"{sha[:12]}:{rel}"))
    if include_working_tree:
        wt_files = _git_out(repo, ["diff", "--name-only", "--diff-filter=AM", "HEAD"]).decode(
            "utf-8", errors="replace"
        ).splitlines()
        for rel in wt_files:
            p = repo / rel
            if not p.is_file() or p.suffix.lower() in BINARY_EXT:
                continue
            raw = p.read_bytes()
            if b"\0" in raw[:4096]:
                continue
            findings.extend(scan_text_for_pii(raw.decode("utf-8", errors="replace"), patterns, f"worktree:{rel}"))
    return findings


def check_md_links(repo: pathlib.Path, files: list[str] | None = None) -> list[dict]:
    if files is None:
        files = _git_out(repo, ["ls-files", "*.md"]).decode("utf-8", errors="replace").splitlines()
    findings: list[dict] = []
    for rel in files:
        if not rel.lower().endswith(".md"):
            continue
        md_path = repo / rel
        if not md_path.is_file():
            continue
        base = md_path.parent
        in_fence = False
        for lineno, ln in enumerate(md_path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if ln.lstrip().startswith(("```", "~~~")):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            for m in _MD_LINK.finditer(ln):
                target = m.group(1).strip()
                if not target or target.startswith("#") or _URI_SCHEME.match(target):
                    continue
                path_part = urllib.parse.unquote(target.split("#", 1)[0].split("?", 1)[0])
                if not path_part:
                    continue
                resolved = (base / path_part).resolve()
                if not resolved.exists():
                    findings.append({"kind": "broken_md_link", "location": f"{rel}:{lineno}", "target": target})
    return findings


def _build_minimal_pe64(dll_names: list[str]) -> bytes:
    """Build a minimal synthetic PE32+ image with an import table for --self-test."""
    buf = bytearray(0x400)
    buf[0:2] = b"MZ"
    pe_off = 0x80
    struct.pack_into("<I", buf, 0x3C, pe_off)
    buf[pe_off:pe_off + 4] = b"PE\x00\x00"
    struct.pack_into("<H", buf, pe_off + 6, 1)      # num_sections = 1
    opt_size = 240
    struct.pack_into("<H", buf, pe_off + 20, opt_size)
    opt_off = pe_off + 24
    struct.pack_into("<H", buf, opt_off, 0x20B)     # PE32+
    rdata_va = 0x1000
    rdata_raw = 0x200
    struct.pack_into("<II", buf, opt_off + 112 + 8, rdata_va, 0x100)  # import dir RVA/size
    sec_off = opt_off + opt_size
    buf[sec_off:sec_off + 6] = b".rdata"
    struct.pack_into("<IIII", buf, sec_off + 8, 0x200, rdata_va, 0x200, rdata_raw)
    desc_pos = rdata_raw
    str_pos = rdata_raw + (len(dll_names) + 1) * 20
    for name in dll_names:
        raw_name = name.encode("ascii") + b"\x00"
        name_rva = rdata_va + (str_pos - rdata_raw)
        struct.pack_into("<IIIII", buf, desc_pos, 1, 0, 0, name_rva, 1)
        buf[str_pos:str_pos + len(raw_name)] = raw_name
        desc_pos += 20
        str_pos += len(raw_name)
    return bytes(buf)


def run_self_test() -> int:
    with tempfile.TemporaryDirectory(prefix="xestrata-audit-test-") as td:
        tmp = pathlib.Path(td)
        pe_path = tmp / "sample.exe"
        pe_path.write_bytes(_build_minimal_pe64(["KERNEL32.dll", "sycl8.dll", "ucrtbase.dll"]))
        dlls = parse_pe_imports(pe_path)
        assert dlls == ["KERNEL32.dll", "sycl8.dll", "ucrtbase.dll"], f"unexpected dlls: {dlls}"
        bad = check_pe_files([pe_path], list(DEFAULT_FORBIDDEN_GPU_DLLS))
        assert len(bad) == 1 and bad[0]["dlls"] == ["sycl8.dll"], f"unexpected PE findings: {bad}"

        sample = "path=" + "/ho" + "me/alice/secret\nip=" + "192.168." + "42.9\nok=192.168.1.10\n"
        pii = scan_text_for_pii(sample, PII_PATTERNS, "mem")
        rules = [f["rule"] for f in pii]
        assert rules == ["unix_home_path", "lan_ip"], f"unexpected PII findings: {pii}"

        (tmp / "ok.md").write_text("target\n", encoding="utf-8")
        (tmp / "doc.md").write_text("[good](ok.md)\n[bad](missing.md)\n", encoding="utf-8")
        md_bad = check_md_links(tmp, ["doc.md"])
        assert len(md_bad) == 1 and md_bad[0]["target"] == "missing.md", f"unexpected md findings: {md_bad}"
    print("audit_pe_pii: self-test PASS")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="PE import, git-history PII/secret, and Markdown link auditor")
    ap.add_argument("--repo", default=".", help="repository root (default: .)")
    ap.add_argument("--pe", action="append", default=[], help="PE32/PE32+ executable or DLL to inspect")
    ap.add_argument("--forbid-dll", default="", help="comma-separated forbidden DLL substrings")
    ap.add_argument("--forbid-gpu-dlls", action="store_true",
                    help="forbid GPU runtime DLLs (sycl, ze_loader, opencl, nvcuda, etc.)")
    ap.add_argument("--git-range", default="",
                    help="git revision range to scan for PII/secrets (e.g. origin/dev..HEAD)")
    ap.add_argument("--allow-handle", action="append", default=[],
                    help="public handle excluded from host-word PII scan")
    ap.add_argument("--no-worktree", action="store_true", help="skip working-tree files during --git-range scan")
    ap.add_argument("--check-md-links", action="store_true", help="verify relative Markdown links in tracked .md files")
    ap.add_argument("--json", action="store_true", help="print JSON report")
    ap.add_argument("--self-test", action="store_true", help="run built-in self-tests and exit")
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()

    repo = pathlib.Path(args.repo).resolve()
    findings: list[dict] = []
    pe_summary: dict[str, list[str]] = {}

    if args.pe:
        forbid = [s.strip() for s in args.forbid_dll.split(",") if s.strip()]
        if args.forbid_gpu_dlls:
            forbid.extend(DEFAULT_FORBIDDEN_GPU_DLLS)
        pe_paths = [pathlib.Path(p) for p in args.pe]
        for p in pe_paths:
            try:
                pe_summary[str(p)] = parse_pe_imports(p)
            except (OSError, ValueError):
                pe_summary[str(p)] = []
        if forbid:
            findings.extend(check_pe_files(pe_paths, forbid))
    if args.git_range:
        findings.extend(scan_git_range(repo, args.git_range, args.allow_handle, not args.no_worktree))
    if args.check_md_links:
        findings.extend(check_md_links(repo))

    if args.json:
        print(json.dumps({"ok": not findings, "findings": findings, "pe_imports": pe_summary}, indent=2))
    else:
        for path, dlls in pe_summary.items():
            print(f"PE {path}: {len(dlls)} imports ({', '.join(dlls)})")
        for f in findings:
            print(f"FINDING {f['kind']}: {f}", file=sys.stderr)
        if not findings:
            print("audit_pe_pii: OK (0 findings)")
    return 1 if findings else 0


if __name__ == "__main__":
    raise SystemExit(main())

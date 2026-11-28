# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Lightweight static security checks for GGUF files and chat templates via vendored gguf-radar.

Checks GGUF header integrity, duplicate metadata keys, header/inter-tensor slack padding, trailing
EOF overlays, and Jinja2 chat-template AST rules without running templates or scanning full weight
tensors (`inspect_dead_blocks=False`). Remote files can pass their extracted `tokenizer.chat_template`
to `scan_template_text`.
"""
from __future__ import annotations

import importlib
import importlib.util
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
RADAR_DIR = ROOT / "third_party" / "main" / "gguf-radar"

_VERDICT_ORDER = {
    "CLEAN": 0,
    "SKIPPED": 1,
    "ERROR": 2,
    "SUSPICIOUS": 3,
    "MALICIOUS": 4,
}


@dataclass
class SecurityReport:
    target: str
    verdict: str
    findings: list[str] = field(default_factory=list)
    unknown_quant_types: list[int] = field(default_factory=list)
    scope: str = "local"
    error: str | None = None


@dataclass
class _RadarModules:
    hf_scanner: ModuleType
    parser: ModuleType
    safe_text: ModuleType
    template_ast: ModuleType


def _escape_fallback(text: str) -> str:
    out: list[str] = []
    for ch in text:
        o = ord(ch)
        if ch == "\t":
            out.append(ch)
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif o < 0x20 or 0x7F <= o <= 0x9F:
            out.append(f"\\x{o:02x}")
        elif o in (0x2028, 0x2029) or 0x200B <= o <= 0x200F or 0x202A <= o <= 0x202E or 0x2066 <= o <= 0x2069:
            out.append(f"\\u{o:04x}")
        else:
            out.append(ch)
    return "".join(out)


def _esc(text: object, mods: _RadarModules | None = None) -> str:
    s = str(text)
    if mods is not None:
        return str(mods.safe_text.escape_control(s))
    return _escape_fallback(s)


def _load_radar() -> tuple[_RadarModules | None, str | None]:
    if not (RADAR_DIR / "gguf_radar").is_dir():
        return None, "gguf-radar package is not present"
    missing = [pkg for pkg in ("numpy", "jinja2") if importlib.util.find_spec(pkg) is None]
    if missing:
        return None, "needs " + " and ".join(missing)
    radar_str = str(RADAR_DIR)
    if radar_str not in sys.path:
        sys.path.insert(0, radar_str)
    try:
        mods = _RadarModules(
            hf_scanner=importlib.import_module("gguf_radar.hf_scanner"),
            parser=importlib.import_module("gguf_radar.parser"),
            safe_text=importlib.import_module("gguf_radar.safe_text"),
            template_ast=importlib.import_module("gguf_radar.template_ast"),
        )
    except ImportError as exc:
        return None, f"missing dependency ({exc})"
    return mods, None


def _template_finding_lines(res: Any, mods: _RadarModules) -> list[str]:
    return [
        f"chat template [{_esc(f.severity, mods)}] {_esc(f.category, mods)}: {_esc(f.description, mods)}"
        for f in res.template_findings
    ]


def scan_local_file(path: Path) -> SecurityReport:
    """Inspect a local GGUF file's header, slack/EOF overlay, and chat template without full tensor reads."""
    p = Path(path)
    mods, skip_reason = _load_radar()
    if mods is None:
        return SecurityReport(target=str(p), verdict="SKIPPED", scope="local", error=skip_reason)
    try:
        rep = mods.parser.parse_gguf_file(p, inspect_slack=True, inspect_dead_blocks=False)
        res = mods.hf_scanner.FileScanResult(target=str(p), source_type="local")
        res.file_size = rep.file_size
        res.bytes_inspected = rep.file_size or 0
        res.gguf_version = rep.version
        res.alignment = rep.alignment
        res.expected_eof = rep.expected_eof_offset
        res.duplicate_keys = list(rep.duplicate_keys.keys())
        res.anomalies = list(rep.parser_anomalies)

        kv = rep.get_kv_dict_last_wins()
        res.architecture = str(kv.get("general.architecture", ""))

        for sf in rep.slack_findings:
            if sf.region == "eof_overlay":
                res.overlay_bytes = sf.byte_length
                res.overlay_magic = list(sf.magic_hits)
                res.overlay_entropy = sf.entropy
            else:
                res.slack_nonzero_bytes += sf.nonzero_bytes

        tmpl = kv.get("tokenizer.chat_template")
        t_rep = mods.template_ast.analyze_chat_template(tmpl if isinstance(tmpl, str) else None)
        res.template_risk_score = t_rep.risk_score
        res.template_sha256 = t_rep.sha256
        res.template_findings = list(t_rep.findings)
        verdict = str(mods.hf_scanner.compute_verdict(res))

        findings = _template_finding_lines(res, mods)
        if res.overlay_bytes > 0:
            magic = f" (magic: {', '.join(_esc(m, mods) for m in res.overlay_magic)})" if res.overlay_magic else ""
            findings.append(f"trailing EOF overlay: {res.overlay_bytes:,} B{magic}")
        if res.slack_nonzero_bytes > 0:
            findings.append(f"non-zero padding slack: {res.slack_nonzero_bytes:,} B")
        if res.duplicate_keys:
            keys = ", ".join(_esc(k, mods) for k in res.duplicate_keys)
            findings.append(f"duplicate metadata key(s): {keys}")
        for anom in res.anomalies:
            if res.overlay_bytes > 0 and anom.startswith("Trailing EOF overlay detected:"):
                continue
            if res.slack_nonzero_bytes > 0 and anom.startswith("Non-zero hidden bytes ("):
                continue
            findings.append(_esc(anom, mods))

        return SecurityReport(
            target=str(p),
            verdict=verdict,
            findings=findings,
            unknown_quant_types=list(rep.unknown_quant_types),
            scope="local",
        )
    except Exception as exc:
        return SecurityReport(
            target=str(p),
            verdict="ERROR",
            scope="local",
            error=_esc(exc, mods),
        )


def scan_local_shards(paths: Sequence[Path]) -> list[SecurityReport]:
    """Run `scan_local_file` on each `.gguf` file in `paths`."""
    return [scan_local_file(Path(p)) for p in paths if Path(p).suffix.lower() == ".gguf"]


def scan_template_text(source_name: str, template: str | None) -> SecurityReport:
    """Audit an already-fetched `tokenizer.chat_template` string (for remote header inspections)."""
    mods, skip_reason = _load_radar()
    if mods is None:
        return SecurityReport(target=source_name, verdict="SKIPPED", scope="template", error=skip_reason)
    try:
        res = mods.hf_scanner.FileScanResult(target=source_name, source_type="remote")
        t_rep = mods.template_ast.analyze_chat_template(template)
        res.template_risk_score = t_rep.risk_score
        res.template_sha256 = t_rep.sha256
        res.template_findings = list(t_rep.findings)
        verdict = str(mods.hf_scanner.compute_verdict(res))
        return SecurityReport(
            target=source_name,
            verdict=verdict,
            findings=_template_finding_lines(res, mods),
            scope="template",
        )
    except Exception as exc:
        return SecurityReport(
            target=source_name,
            verdict="ERROR",
            scope="template",
            error=_esc(exc, mods),
        )


def combined_verdict(reports: Sequence[SecurityReport]) -> str:
    """Combine verdicts by severity: MALICIOUS > SUSPICIOUS > ERROR > SKIPPED > CLEAN."""
    if not reports:
        return "CLEAN"
    return max((r.verdict for r in reports), key=lambda v: _VERDICT_ORDER.get(v, 2))


def format_lines(reports: Sequence[SecurityReport]) -> list[str]:
    """Format concise, control-escaped human-readable lines for CLI and GUI output."""
    if not reports:
        return ["Security: CLEAN"]
    verdict = combined_verdict(reports)
    if verdict == "SKIPPED":
        reason = next((r.error for r in reports if r.error), "unavailable")
        return [f"Security: SKIPPED ({_esc(reason)})"]
    if all(r.scope == "template" for r in reports):
        lines = [f"Security: {verdict} (chat template only; full file structure is checked on local files)"]
    else:
        lines = [f"Security: {verdict} (header, padding/EOF overlay, and chat template)"]

    multi = len(reports) > 1
    for r in reports:
        name = _esc(Path(r.target).name if r.scope == "local" else r.target)
        prefix = f"{name}: " if multi else ""
        if r.verdict == "ERROR" and r.error:
            lines.append(f"  {name}: ERROR ({_esc(r.error)})")
        for finding in r.findings:
            lines.append(f"  {prefix}{_esc(finding)}")
        if r.unknown_quant_types:
            qlist = ", ".join(str(q) for q in r.unknown_quant_types)
            lines.append(
                f"  {prefix}note: EOF/inter-tensor size check skipped for unknown quantization type(s) {qlist}"
            )
    return lines

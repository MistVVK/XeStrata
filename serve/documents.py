# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Document extraction helpers for Office Open XML (.docx/.pptx/.xlsx) and PDFs.

Office formats are parsed using only the Python standard library (``zipfile`` and
``xml.etree.ElementTree``) with strict archive entry, XML part, per-part size,
and cumulative unpacked-byte caps to guard against zip bombs and repeated
relationship loops.

PDF helpers support 1-based ``pages`` range selection (e.g. ``"1-5,8"``) and
selective embedded-image extraction restricted to textless or sparse-text pages.
"""
from __future__ import annotations

import base64
import io
import logging
import posixpath
import re
import zipfile
from typing import Any
from xml.etree import ElementTree

OFFICE_TYPES: dict[str, str] = {
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": "Word (.docx)",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation": "PowerPoint (.pptx)",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": "Excel (.xlsx)",
}

MAX_OFFICE_ENTRIES = 10000
MAX_OFFICE_PARTS = 1000
MAX_PART_BYTES = 64 << 20
MAX_OFFICE_BYTES = 64 << 20

PDF_PAGES_MAX = 600
PDF_SPARSE_TEXT = 200
PDF_MIN_SCAN_PIXELS = 64 * 64
PDF_MIN_PICTURE_PIXELS = 512 * 512

_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
_S = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
_PR = "{http://schemas.openxmlformats.org/package/2006/relationships}"


def clean_text(text: str) -> str:
    """Normalize line endings, strip NULs, trailing whitespace, and excessive blank lines."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\0", "")
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", text).strip()


# ------------------------------------------------------------------------------------------------ PDF helpers
def parse_page_spec(want: Any, total: int, label: str) -> tuple[list[int], str | None]:
    """Parse a 1-based page specification (e.g. ``"1-5,8"`` or ``3``) into sorted 0-based indices."""
    if want is None:
        return list(range(total)), None
    if isinstance(want, int) and not isinstance(want, bool):
        want = str(want)
    usage = f'{label}: pages must name pages and ranges such as "1-5,8", not {want!r}'
    if not isinstance(want, str) or not want.strip():
        raise ValueError(usage)
    chosen: set[int] = set()
    for piece in want.split(","):
        m = re.fullmatch(r"\s*(\d+)\s*(?:-\s*(\d+)\s*)?", piece)
        if not m:
            raise ValueError(usage)
        first = int(m.group(1))
        last = int(m.group(2) or m.group(1))
        if first < 1 or last < first:
            raise ValueError(usage)
        if last > total:
            raise ValueError(f"{label}: page {last} is past its end ({total} pages)")
        chosen.update(range(first - 1, last))
    pages = sorted(chosen)
    runs: list[str] = []
    start: int | None = pages[0]
    for a, b in zip(pages, [*pages[1:], None]):
        if b != a + 1:
            assert start is not None
            runs.append(f"{start + 1}" if start == a else f"{start + 1}-{a + 1}")
            start = b
    return pages, ",".join(runs)


def extract_page_image(page: Any, min_pixels: int) -> str | None:
    """Return the largest embedded image on a ``pypdf`` page as a ``data:`` URL, or None if below ``min_pixels``."""
    try:
        images = list(page.images)
    except Exception:  # noqa: BLE001 - image filter pypdf cannot decode
        return None
    best: tuple[Any, Any] | None = None
    best_pixels = 0
    for img in images:
        try:
            pil = img.image
        except Exception:  # noqa: BLE001
            continue
        if pil is None:
            continue
        pixels = int(pil.width) * int(pil.height)
        if pixels > best_pixels:
            best, best_pixels = (img, pil), pixels
    if best is None or best_pixels < min_pixels:
        return None
    img, pil = best
    if (pil.format or "").upper() == "JPEG" and getattr(img, "data", b"")[:2] == b"\xff\xd8":
        raw, media = img.data, "image/jpeg"
    else:
        out = io.BytesIO()
        if pil.mode not in ("RGB", "L", "RGBA", "LA"):
            pil = pil.convert("RGB")
        pil.save(out, format="PNG")
        raw, media = out.getvalue(), "image/png"
    return f"data:{media};base64,{base64.b64encode(raw).decode('ascii')}"


def read_pdf_embedded(
    data: bytes,
    label: str,
    vision: bool,
    *,
    pages: Any = None,
    max_pages: int = PDF_PAGES_MAX,
    max_images: int | None = None,
) -> tuple[int, str | None, list[tuple[int, str, str | None]]]:
    """Read a PDF with ``pypdf``: text layer plus embedded images only on textless or sparse-text pages."""
    import pypdf

    logging.getLogger("pypdf").setLevel(logging.ERROR)
    try:
        reader = pypdf.PdfReader(io.BytesIO(data), strict=False)
        if reader.is_encrypted and not reader.decrypt(""):
            raise ValueError(f"{label}: the PDF is encrypted")
        total = len(reader.pages)
    except ValueError:
        raise
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"{label}: the PDF could not be read ({type(e).__name__}: {e})") from None

    chosen, read_range = parse_page_spec(pages, total, label)
    if len(chosen) > max_pages:
        raise ValueError(
            f"{label}: {len(chosen)} pages; at most {max_pages} are read per document "
            '(name the ones to read with "pages")'
        )

    rows: list[tuple[int, str, str | None]] = []
    image_count = 0
    for k in chosen:
        try:
            page = reader.pages[k]
            body = clean_text(page.extract_text() or "")
        except Exception as e:  # noqa: BLE001
            raise ValueError(f"{label}: page {k + 1} could not be read ({type(e).__name__}: {e})") from None
        image: str | None = None
        if vision and len(body) < PDF_SPARSE_TEXT:
            min_px = PDF_MIN_PICTURE_PIXELS if body else PDF_MIN_SCAN_PIXELS
            image = extract_page_image(page, min_px)
            if image is not None:
                image_count += 1
                if max_images is not None and image_count > max_images:
                    raise ValueError(
                        f"{label}: the PDF has more than {max_images} scanned/image pages; "
                        'at this image detail setting lower image detail or select a subset with "pages"'
                    )
        rows.append((k + 1, body, image))
    return total, read_range, rows


# ------------------------------------------------------------------------------------------------ Office (OOXML)
def office_kind(data: bytes) -> str | None:
    """Sniff a ZIP payload for ``docx``, ``pptx``, or ``xlsx``; raises ``ValueError`` on entry-count bomb."""
    if not data.startswith(b"PK\x03\x04"):
        return None
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            infos = z.infolist()
            if len(infos) > MAX_OFFICE_ENTRIES:
                raise ValueError(f"an Office archive has too many entries (more than {MAX_OFFICE_ENTRIES})")
            names = {i.filename for i in infos}
    except zipfile.BadZipFile:
        return None
    except ValueError as e:
        if "too many entries" in str(e):
            raise
        return None
    for part, kind in (("word/document.xml", "docx"), ("ppt/presentation.xml", "pptx"), ("xl/workbook.xml", "xlsx")):
        if part in names:
            return kind
    return None


def _xml(z: zipfile.ZipFile, path: str, state: list[int]) -> ElementTree.Element:
    state[1] += 1
    if state[1] > MAX_OFFICE_PARTS:
        raise ValueError(f"an Office file has more than {MAX_OFFICE_PARTS} XML parts")
    info = z.getinfo(path)
    if info.file_size > MAX_PART_BYTES:
        raise ValueError(f"an Office part is larger than {MAX_PART_BYTES >> 20} MiB unpacked")
    remaining = MAX_OFFICE_BYTES - state[0]
    if info.file_size > remaining:
        raise ValueError(f"an Office file is larger than {MAX_OFFICE_BYTES >> 20} MiB unpacked")
    cap = min(MAX_PART_BYTES, remaining)
    with z.open(info) as f:
        raw = f.read(cap + 1)
    if len(raw) > MAX_PART_BYTES:
        raise ValueError(f"an Office part is larger than {MAX_PART_BYTES >> 20} MiB unpacked")
    if len(raw) > remaining:
        raise ValueError(f"an Office file is larger than {MAX_OFFICE_BYTES >> 20} MiB unpacked")
    state[0] += len(raw)
    return ElementTree.fromstring(raw)


def _resolve_ooxml_target(base: str, target: str) -> str:
    """Resolve an OOXML relationship target against ``base`` safely within the archive."""
    target = target.replace("\\", "/")
    raw = target.lstrip("/") if target.startswith("/") else base + target
    norm = posixpath.normpath(raw).lstrip("/")
    if norm in ("", ".", "..") or norm.startswith("../"):
        return ""
    return norm


def _targets(
    z: zipfile.ZipFile, state: list[int], main: str, rels: str, base: str, rel_tag: str, list_tag: str,
) -> list[tuple[str, str]]:
    links = {
        r.get("Id"): r.get("Target", "")
        for r in _xml(z, rels, state).iter(rel_tag)
        if (r.get("TargetMode") or "").lower() != "external"
    }
    container = next(
        (n for n in _xml(z, main, state).iter() if n.tag.endswith("}" + list_tag)),
        ElementTree.Element("x"),
    )
    out: list[tuple[str, str]] = []
    for node in container:
        target = links.get(node.get(f"{_R}id"), "")
        if target:
            resolved = _resolve_ooxml_target(base, target)
            if resolved:
                out.append((node.get("name") or "", resolved))
    return out


def _text_of_node(node: ElementTree.Element, tag: str) -> str:
    return "".join(t.text or "" for t in node.iter(tag))


def _paragraphs(root: ElementTree.Element, p_tag: str, t_tag: str) -> str:
    return "\n".join(line for line in (_text_of_node(p, t_tag) for p in root.iter(p_tag)) if line.strip())


def _docx(root: ElementTree.Element) -> str:
    def para(p: ElementTree.Element) -> str:
        out: list[str] = []
        for node in p.iter():
            if node.tag == f"{_W}t":
                out.append(node.text or "")
            elif node.tag == f"{_W}tab":
                out.append("\t")
            elif node.tag in (f"{_W}br", f"{_W}cr"):
                out.append("\n")
        return "".join(out)

    body = root.find(f"{_W}body")
    lines: list[str] = []
    for block in (body if body is not None else ()):
        if block.tag == f"{_W}p":
            lines.append(para(block))
        elif block.tag == f"{_W}tbl":
            for row in block.iter(f"{_W}tr"):
                lines.append(" | ".join(
                    " ".join(para(p) for p in cell.iter(f"{_W}p")).strip()
                    for cell in row.iter(f"{_W}tc")
                ))
    return clean_text("\n".join(lines))


def _sheet(root: ElementTree.Element, shared: list[str]) -> str:
    rows: list[str] = []
    for row in root.iter(f"{_S}row"):
        cells: list[str] = []
        for c in row.iter(f"{_S}c"):
            kind, v = c.get("t"), c.find(f"{_S}v")
            if kind == "s" and v is not None and (v.text or "").isdigit() and int(v.text or "0") < len(shared):
                cells.append(shared[int(v.text or "0")])
            elif kind == "inlineStr":
                cells.append(_text_of_node(c, f"{_S}t"))
            elif kind == "b" and v is not None:
                cells.append("TRUE" if v.text == "1" else "FALSE")
            else:
                cells.append((v.text or "") if v is not None else "")
        if any(cells):
            rows.append(" | ".join(cells))
    return "\n".join(rows)


def read_office(data: bytes, label: str, kind: str) -> tuple[str, str]:
    """Extract text and count summary from a ``docx``, ``pptx``, or ``xlsx`` archive."""
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            infos = z.infolist()
            if len(infos) > MAX_OFFICE_ENTRIES:
                raise ValueError(f"{label}: too many entries in the {kind} archive (limit {MAX_OFFICE_ENTRIES})")
            names = {i.filename for i in infos}
            state = [0, 0]  # [cumulative unpacked bytes, XML parts read]
            if kind == "docx":
                return _docx(_xml(z, "word/document.xml", state)), ""
            if kind == "pptx":
                slides = _targets(
                    z, state, "ppt/presentation.xml", "ppt/_rels/presentation.xml.rels",
                    "ppt/", f"{_PR}Relationship", "sldIdLst",
                )
                body = "\n\n".join(
                    f"[slide {k}]\n" + _paragraphs(_xml(z, path, state), f"{_A}p", f"{_A}t")
                    for k, (_, path) in enumerate(slides, 1)
                )
                return body, f"{len(slides)} slides"
            sheets = _targets(
                z, state, "xl/workbook.xml", "xl/_rels/workbook.xml.rels",
                "xl/", f"{_PR}Relationship", "sheets",
            )
            shared = (
                [_text_of_node(si, f"{_S}t") for si in _xml(z, "xl/sharedStrings.xml", state).iter(f"{_S}si")]
                if "xl/sharedStrings.xml" in names else []
            )
            body = "\n\n".join(
                f"[sheet {title}]\n" + _sheet(_xml(z, path, state), shared)
                for title, path in sheets
            )
            return body, f"{len(sheets)} sheets"
    except ValueError:
        raise
    except Exception as e:  # noqa: BLE001 - damaged archive or XML part
        raise ValueError(f"{label}: could not be read as a {kind} file ({e})") from None

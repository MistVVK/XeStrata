"""Lossless GGUF Content Disarm & Reconstruction (CDR) canonicalizer.

Rebuilds GGUF v2/v3 files into a canonical form while preserving exact neural
network weights (`max |W - W'| == 0.0`):
- Deduplicates repeated metadata keys
- Enforces standard 32-byte alignment (`general.alignment = 32`)
- Zero-wipes header-to-data and inter-tensor alignment slack
- Truncates trailing EOF overlays (raw PE, Deflate, ZIP polyglots)
- Normalizes IEEE-754 negative-zero (-0.0 / 0x8000) scales to +0.0 in the types whose
  quantizer never writes them, and wipes unused bytes inside zero-scale quantization blocks
- Optionally replaces or strips an untrusted `tokenizer.chat_template`
"""

from __future__ import annotations

import io
import struct
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .parser import (
    GGUF_DEFAULT_ALIGNMENT,
    GGUF_MAGIC,
    SCALAR_FORMATS,
    ZERO_SCALE_CHUNK_BYTES,
    ZERO_SCALE_LAYOUTS,
    GGMLQuantType,
    GGUFValueType,
    align_offset,
    classify_blocks,
    parse_gguf_stream,
    unused_data_blocks,
)


@dataclass
class CDRSanitizationResult:
    input_path: str
    output_path: str
    input_size: int
    output_size: int
    bytes_reclaimed: int
    duplicate_keys_removed: int
    original_alignment: int
    slack_nonzero_bytes_wiped: int
    eof_overlay_bytes_removed: int
    dead_blocks_canonicalized: int
    neg_zero_scales_normalized: int
    template_action: str
    tensor_sha256_preserved: bool


def _pack_string(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _pack_kv(key: str, vtype: int, val: Any, elem_type: int | None = None) -> bytes:
    buf = bytearray(_pack_string(key))
    buf.extend(struct.pack("<I", vtype))
    if vtype in SCALAR_FORMATS:
        fmt, _ = SCALAR_FORMATS[vtype]
        buf.extend(struct.pack(fmt, int(val) if vtype == GGUFValueType.BOOL else val))
    elif vtype == GGUFValueType.STRING:
        buf.extend(_pack_string(val))
    elif vtype == GGUFValueType.ARRAY:
        assert elem_type is not None
        buf.extend(struct.pack("<IQ", elem_type, len(val)))
        if elem_type in SCALAR_FORMATS:
            fmt, _ = SCALAR_FORMATS[elem_type]
            for item in val:
                buf.extend(struct.pack(fmt, item))
        elif elem_type == GGUFValueType.STRING:
            for item in val:
                buf.extend(_pack_string(item))
        else:
            raise ValueError(f"Unsupported nested array element type {elem_type}")
    else:
        raise ValueError(f"Unsupported GGUF value type {vtype}")
    return bytes(buf)


def _pack_tensor_info(name: str, dims: tuple[int, ...], ggml_type: int, rel_offset: int) -> bytes:
    buf = bytearray(_pack_string(name))
    buf.extend(struct.pack("<I", len(dims)))
    for d in dims:
        buf.extend(struct.pack("<Q", d))
    buf.extend(struct.pack("<IQ", ggml_type, rel_offset))
    return bytes(buf)


def canonicalize_tensor_bytes(raw: bytes, ggml_type: int) -> tuple[bytes, int, int]:
    """Zeroes unused bytes inside zero-scale blocks and normalizes -0.0 scales to +0.0.

    The unused bytes are the ones that no dequantized weight depends on, see `ZERO_SCALE_LAYOUTS`.
    Only whole blocks are accepted, and every block is changed on its own, so a tensor can be
    passed in chunks.
    """
    layout = ZERO_SCALE_LAYOUTS.get(ggml_type)
    if layout is None:
        return raw, 0, 0
    arr = np.frombuffer(raw, dtype=np.uint8).copy().reshape(-1, layout.block_bytes)
    neg_zero, all_zero, only_d = classify_blocks(arr, layout)
    n_dead = int(unused_data_blocks(arr, layout, all_zero, only_d).size)
    n_neg = int(np.sum(neg_zero))
    if n_neg > 0:
        for offset in (layout.d, layout.dmin):
            if offset is not None:
                scale = arr[:, offset].astype(np.uint16) | (arr[:, offset + 1].astype(np.uint16) << 8)
                arr[scale == 0x8000, offset : offset + 2] = 0
    if n_dead > 0:
        arr[np.flatnonzero(all_zero), layout.unused_all] = 0
        arr[np.flatnonzero(only_d), layout.unused_values] = 0
    return arr.tobytes(), n_dead, n_neg


def sanitize_gguf_file(
    input_path: str | Path,
    output_path: str | Path,
    keep_first_on_duplicate: bool = True,
    replace_template: str | None = None,
    strip_template: bool = False,
) -> CDRSanitizationResult:
    """Performs lossless Content Disarm & Reconstruction (CDR) on a local GGUF file."""
    in_p = Path(input_path)
    out_p = Path(output_path)
    if in_p.resolve() == out_p.resolve():
        raise ValueError("Output path must differ from input path to prevent in-place corruption.")
    in_size = in_p.stat().st_size

    with in_p.open("rb") as f_in:
        rep = parse_gguf_stream(
            f_in,
            source_name=str(in_p),
            total_file_size=in_size,
            is_partial_buffer=False,
            summarize_large_arrays=False,
            inspect_slack=True,
            inspect_dead_blocks=False,
        )
        if rep.unknown_quant_types:
            raise ValueError(
                f"Cannot safely reconstruct unknown GGML quantization type(s): {rep.unknown_quant_types}"
            )

        seen_keys: set[str] = set()
        clean_kvs: list[tuple[str, int, Any, int | None]] = []
        dup_removed = 0
        template_action = "preserved"
        template_replaced = False

        entries = rep.kv_entries if keep_first_on_duplicate else list(reversed(rep.kv_entries))
        for kv in entries:
            if kv.key in seen_keys:
                dup_removed += 1
                continue
            seen_keys.add(kv.key)
            if kv.key == "general.alignment":
                continue  # omit non-default alignment so canonical 32-byte alignment applies
            if kv.key == "tokenizer.chat_template":
                if strip_template:
                    template_action = "stripped"
                    continue
                if replace_template is not None:
                    clean_kvs.append((kv.key, int(GGUFValueType.STRING), replace_template, None))
                    template_action = "replaced"
                    template_replaced = True
                    continue
            clean_kvs.append((kv.key, kv.value_type, kv.value, kv.array_elem_type))

        if not keep_first_on_duplicate:
            clean_kvs.reverse()
        if replace_template is not None and not template_replaced and not strip_template:
            clean_kvs.append(("tokenizer.chat_template", int(GGUFValueType.STRING), replace_template, None))
            template_action = "inserted"

        new_rel_offsets: list[int] = []
        cur_rel = 0
        for te in rep.tensors:
            cur_rel = align_offset(cur_rel, GGUF_DEFAULT_ALIGNMENT)
            new_rel_offsets.append(cur_rel)
            cur_rel += te.byte_size

        header_buf = bytearray()
        header_buf.extend(GGUF_MAGIC)
        header_buf.extend(struct.pack("<IQQ", 3, len(rep.tensors), len(clean_kvs)))
        for k, vt, val, et in clean_kvs:
            header_buf.extend(_pack_kv(k, vt, val, et))
        for te, nrel in zip(rep.tensors, new_rel_offsets, strict=True):
            header_buf.extend(_pack_tensor_info(te.name, te.dims, te.ggml_type, nrel))

        data_start = align_offset(len(header_buf), GGUF_DEFAULT_ALIGNMENT)
        header_buf.extend(b"\x00" * (data_start - len(header_buf)))

        total_dead_fixed = 0
        total_neg_zero_fixed = 0
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with out_p.open("wb") as f_out:
            f_out.write(header_buf)
            cur_written = 0
            for te, nrel in zip(rep.tensors, new_rel_offsets, strict=True):
                if nrel > cur_written:
                    f_out.write(b"\x00" * (nrel - cur_written))
                    cur_written = nrel
                f_in.seek(te.abs_offset)
                layout = ZERO_SCALE_LAYOUTS.get(te.ggml_type)
                step = ZERO_SCALE_CHUNK_BYTES
                if layout is not None:
                    step = max(1, step // layout.block_bytes) * layout.block_bytes
                for done in range(0, te.byte_size, step):
                    want = min(step, te.byte_size - done)
                    raw_t = f_in.read(want)
                    if len(raw_t) != want:
                        raise ValueError(f"Tensor {te.name} is cut off by the end of the file.")
                    clean_t, nd, nn = canonicalize_tensor_bytes(raw_t, te.ggml_type)
                    total_dead_fixed += nd
                    total_neg_zero_fixed += nn
                    f_out.write(clean_t)
                    cur_written += len(clean_t)

    out_size = out_p.stat().st_size
    slack_nz = sum(sf.nonzero_bytes for sf in rep.slack_findings if sf.region != "eof_overlay")
    eof_extra = max(0, in_size - rep.expected_eof_offset) if rep.expected_eof_offset > 0 else 0

    return CDRSanitizationResult(
        input_path=str(in_p),
        output_path=str(out_p),
        input_size=in_size,
        output_size=out_size,
        bytes_reclaimed=in_size - out_size,
        duplicate_keys_removed=dup_removed,
        original_alignment=rep.alignment,
        slack_nonzero_bytes_wiped=slack_nz,
        eof_overlay_bytes_removed=eof_extra,
        dead_blocks_canonicalized=total_dead_fixed,
        neg_zero_scales_normalized=total_neg_zero_fixed,
        template_action=template_action,
        tensor_sha256_preserved=(total_dead_fixed == 0 and total_neg_zero_fixed == 0),
    )


def build_test_gguf(
    path: str | Path,
    chat_template: str = "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}",
    alignment: int = 32,
    slack_fill_bytes: bytes | None = None,
    trailing_overlay_bytes: bytes | None = None,
    inject_dead_block_marker: bytes | None = None,
    rng_seed: int = 42,
) -> Path:
    """Builds a compact valid GGUF v3 fixture for unit tests and scanner validation."""
    rng = np.random.default_rng(rng_seed)
    kvs: list[tuple[str, int, Any]] = [
        ("general.architecture", int(GGUFValueType.STRING), "llama"),
        ("general.name", int(GGUFValueType.STRING), "gguf-radar-fixture"),
        ("tokenizer.chat_template", int(GGUFValueType.STRING), chat_template),
    ]
    if alignment != GGUF_DEFAULT_ALIGNMENT:
        kvs.append(("general.alignment", int(GGUFValueType.UINT32), alignment))

    n_blocks = 16
    q8_bytes_list: list[bytes] = []
    for t_i in range(2):
        blks = np.zeros((n_blocks, 34), dtype=np.uint8)
        scales = rng.uniform(0.01, 0.25, size=n_blocks).astype(np.float16)
        blks[:, 0:2] = scales.view(np.uint8).reshape(-1, 2)
        blks[:, 2:] = rng.integers(-120, 121, size=(n_blocks, 32), dtype=np.int8).view(np.uint8)

        if inject_dead_block_marker and t_i == 0:
            blks[0, 0:2] = 0
            marker_padded = inject_dead_block_marker[:32].ljust(32, b"\x00")
            blks[0, 2:] = np.frombuffer(marker_padded, dtype=np.uint8)
            blks[1, 0] = 0x00
            blks[1, 1] = 0x80  # IEEE-754 binary16 -0.0 = 0x8000
            blks[1, 2:] = 0
        q8_bytes_list.append(blks.tobytes())

    tensors_meta = [
        ("blk.0.attn_q.weight", (32, 16), int(GGMLQuantType.Q8_0), q8_bytes_list[0]),
        ("blk.0.ffn_down.weight", (32, 16), int(GGMLQuantType.Q8_0), q8_bytes_list[1]),
    ]

    rel_offsets: list[int] = []
    cur = 0
    for _, _, _, raw_b in tensors_meta:
        cur = align_offset(cur, alignment)
        rel_offsets.append(cur)
        cur += len(raw_b)

    buf = bytearray()
    buf.extend(GGUF_MAGIC)
    buf.extend(struct.pack("<IQQ", 3, len(tensors_meta), len(kvs)))
    for k, vt, v in kvs:
        buf.extend(_pack_kv(k, vt, v))
    for (tname, dims, gtype, _), roff in zip(tensors_meta, rel_offsets, strict=True):
        buf.extend(_pack_tensor_info(tname, dims, gtype, roff))

    hdr_end = len(buf)
    data_start = align_offset(hdr_end, alignment)
    gap_len = data_start - hdr_end
    if gap_len > 0:
        if slack_fill_bytes:
            buf.extend(slack_fill_bytes[:gap_len].ljust(gap_len, b"\x00"))
        else:
            buf.extend(b"\x00" * gap_len)

    written = 0
    for (_, _, _, raw_b), roff in zip(tensors_meta, rel_offsets, strict=True):
        if roff > written:
            buf.extend(b"\x00" * (roff - written))
            written = roff
        buf.extend(raw_b)
        written += len(raw_b)

    if trailing_overlay_bytes:
        buf.extend(trailing_overlay_bytes)

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(bytes(buf))
    return out


def build_benign_zip_overlay() -> bytes:
    """Creates a harmless in-memory ZIP archive for polyglot detection testing."""
    bio = io.BytesIO()
    with zipfile.ZipFile(bio, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("probe.py", 'STATUS = "POLYGLOT_TEST"\n')
    return bio.getvalue()

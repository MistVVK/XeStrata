# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""serve/image_vectorize.py - raster image to SVG vectorization (baidu/Unlimited-SVG, MIT): runs through the image
engine's VECTORIZE command (Stage 1 DeepEncoder -> VRAM 0 -> Stage 2 DeepSeek-V2 non-MLA BF16 -> VRAM 0), its
weights managed by image_aux (on demand, or ahead with --image-tools all).

Preprocessing matches upstream Unlimited-SVG: EXIF orientation -> alpha composited over white (255, 255, 255) ->
aspect-preserving BICUBIC pad to 2048x2048 on grey (127, 127, 127).  Token decoding reads tokenizer.json directly
in pure Python (ByteLevel + 4,279 added_tokens), extracts <svg ...>...</svg>, and validates XML syntax with
xml.etree.ElementTree before returning or storing the .svg file.
"""
from __future__ import annotations

import functools
import io
import json
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from serve import image_regions as regions
from serve import images as img

VECTORIZE_WEIGHTS = ["unlimited-svg", "unlimited-svg-config", "unlimited-svg-tokenizer", "unlimited-svg-license"]
DEFAULT_MAX_TOKENS = 30000
MIN_MAX_TOKENS = 64
MAX_MAX_TOKENS = 30000
VECTORIZE_TIMEOUT_S = 1800
_SVG_RE = re.compile(r"<svg\b.*?</svg>", re.DOTALL)


def _byte_level_inverse() -> dict[str, int]:
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_U2B = _byte_level_inverse()


class UnlimitedSvgDecoder:
    """Pure-Python decoder for Unlimited-SVG's tokenizer.json (ByteLevel BPE + literal added_tokens)."""

    def __init__(self, path: str) -> None:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        self.vocab: dict[int, str] = {int(i): t for t, i in (raw.get("model") or {}).get("vocab", {}).items()}
        self.added: dict[int, tuple[str, bool]] = {
            int(a["id"]): (str(a["content"]), bool(a.get("special")))
            for a in (raw.get("added_tokens") or [])
        }

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        out: list[str] = []
        buf = bytearray()
        for tid in ids:
            entry = self.added.get(tid)
            if entry is not None:
                if buf:
                    out.append(buf.decode("utf-8", errors="replace"))
                    buf.clear()
                text, is_special = entry
                if not (skip_special_tokens and is_special):
                    out.append(text)
                continue
            tok = self.vocab.get(tid, "")
            for ch in tok:
                b = _U2B.get(ch)
                if b is not None:
                    buf.append(b)
        if buf:
            out.append(buf.decode("utf-8", errors="replace"))
        return "".join(out)


@functools.lru_cache(maxsize=2)
def _decoder(path: str, mtime_ns: int) -> UnlimitedSvgDecoder:
    del mtime_ns
    return UnlimitedSvgDecoder(path)


def decode_tokens(tokenizer_path: str, ids: list[int]) -> str:
    st = Path(tokenizer_path).stat()
    return _decoder(tokenizer_path, st.st_mtime_ns).decode(ids, skip_special_tokens=True)


def prepare_image(picture: bytes) -> tuple[bytes, int, int]:
    """EXIF transpose -> flatten alpha on white -> aspect-preserving 2048x2048 BICUBIC pad on (127, 127, 127)."""
    from PIL import Image, ImageOps
    with Image.open(io.BytesIO(picture)) as opened:
        im = ImageOps.exif_transpose(opened)
        orig_w, orig_h = im.size
        if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:
            rgba = im.convert("RGBA")
            rgb = Image.new("RGB", rgba.size, (255, 255, 255))
            rgb.paste(rgba, mask=rgba.getchannel("A"))
        else:
            rgb = im.convert("RGB")
        padded = ImageOps.pad(rgb, (2048, 2048), method=Image.Resampling.BICUBIC, color=(127, 127, 127))
        buf = io.BytesIO()
        padded.save(buf, format="PNG")
        return buf.getvalue(), orig_w, orig_h


def extract_svg(raw_text: str) -> str:
    """Extract the <svg ...>...</svg> document from decoded text and validate its XML structure."""
    m = _SVG_RE.search(raw_text or "")
    if m is None:
        raise img.ImageJobFailed(
            "vectorize: output did not contain a complete <svg>...</svg> document "
            "(try a higher max_tokens or a different temperature)")
    svg = m.group(0)
    try:
        ET.fromstring(svg)
    except ET.ParseError as e:
        raise img.ImageJobFailed(f"vectorize: generated SVG is not valid XML ({e})") from e
    return svg


def _float_kv(got: dict[str, Any], key: str) -> float:
    try:
        return round(float(got.get(key) or 0.0), 3)
    except (TypeError, ValueError):
        return 0.0


@img.on_free_gpu
def vectorize(svc, gen, picture: bytes, temperature: float = 0.0, top_p: float = 1.0, top_k: int = 0,
              max_tokens: int = DEFAULT_MAX_TOKENS, seed: int = 0, cancel=None) -> dict[str, Any]:
    """Vectorize `picture` into a validated SVG string via Unlimited-SVG."""
    paths = regions.weights(gen, VECTORIZE_WEIGHTS)
    model_dir = str(Path(paths[0]).parent)
    tok_path = paths[2]
    prepared, orig_w, orig_h = prepare_image(picture)
    t0 = time.monotonic()
    job = regions.aux_job(gen, "vectorize", model_dir, prepared, (int(max_tokens),))

    def on_step(done: int, total: int) -> None:
        part = min(0.99, float(done) / float(max(1, total)))
        gen._live(stage="vectorize", step=done, steps=total, part=part)

    with img.gpu_turn(svc, gen, job, cancel):
        gen._live(stage="vectorize", part=0.0)
        with regions._work(gen) as work:
            pic = work / "picture.png"
            pic.write_bytes(prepared)
            out_ids = work / "ids.txt"
            cmd = (f"VECTORIZE {model_dir} {pic} {out_ids} {float(temperature)!r} {float(top_p)!r} "
                   f"{int(top_k)} {int(max_tokens)} {int(seed)}")
            try:
                got = gen.aux_ask(cmd, "VECTORIZED", timeout=VECTORIZE_TIMEOUT_S, cancel=cancel, step=on_step)
            except img.ImageJobFailed as e:
                if str(e).startswith("memory: "):
                    raise regions.MemoryShort(str(e)[8:]) from e
                raise
            raw_ids = re.split(r"[,\s]+", out_ids.read_text(encoding="utf-8").strip()) if out_ids.is_file() else []
            ids = [int(x) for x in raw_ids if x]

    raw_text = decode_tokens(tok_path, ids)
    svg = extract_svg(raw_text)
    elapsed = time.monotonic() - t0
    gen.last = {"seconds": round(elapsed, 2)}
    gen.end(None)
    return {
        "model": "unlimited-svg",
        "svg": svg,
        "tokens": len(ids),
        "width": orig_w,
        "height": orig_h,
        "seconds": round(elapsed, 3),
        "engine": {
            "encode_s": _float_kv(got, "encode_s"),
            "load_s": _float_kv(got, "load_s"),
            "prefill_s": _float_kv(got, "prefill_s"),
            "decode_s": _float_kv(got, "decode_s"),
        },
    }


def vectorize_request(fields: dict[str, Any]) -> dict[str, Any]:
    """Validate POST /v1/images/vectorize parameters."""
    rf = str(fields.get("response_format") or "json").lower()
    if rf not in ("json", "svg"):
        raise img.ImageRequestError(f"response_format: json or svg, not {rf!r}")
    return {
        "temperature": float(img.parse_number(fields.get("temperature"), "temperature", 0.0, 2.0, 0.0)),
        "top_p": float(img.parse_number(fields.get("top_p"), "top_p", 0.01, 1.0, 1.0)),
        "top_k": int(img.parse_number(fields.get("top_k"), "top_k", 0, 10000, 0, whole=True)),
        "max_tokens": int(img.parse_number(fields.get("max_tokens"), "max_tokens", MIN_MAX_TOKENS, MAX_MAX_TOKENS,
                                           DEFAULT_MAX_TOKENS, whole=True)),
        "seed": int(img.parse_number(fields.get("seed"), "seed", 0, (1 << 31) - 1, 0, whole=True)),
        "response_format": rf,
    }


def vectorize_response(svc, gen, req: dict[str, Any], picture: bytes, base_url: str, cancel=None) -> dict[str, Any]:
    """Run vectorize and format the JSON answer (also storing the .svg file under /v1/images/files/)."""
    got = vectorize(svc, gen, picture, req["temperature"], req["top_p"], req["top_k"], req["max_tokens"],
                    req["seed"], cancel)
    name = gen.store(got["svg"].encode("utf-8"), "svg")
    url = f"{base_url}/v1/images/files/{name}"
    return {
        "created": int(time.time()),
        "model": got["model"],
        "width": got["width"],
        "height": got["height"],
        "svg": got["svg"],
        "url": url,
        "data": [{"url": url, "svg": got["svg"]}],
        "xestrata": {
            **({"gpu": got["gpu"]} if got.get("gpu") else {}),
            "seconds": got["seconds"],
            "tokens": got["tokens"],
            **got["engine"],
        },
    }


def models() -> list[dict[str, Any]]:
    """/v1/models entry for Unlimited-SVG."""
    return [{
        "id": "unlimited-svg",
        "architecture": {"input_modalities": ["image"], "output_modalities": ["text"]},
        "vectorize": {"format": "image/svg+xml", "max_tokens": DEFAULT_MAX_TOKENS},
    }]

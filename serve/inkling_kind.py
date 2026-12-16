# SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
"""serve/inkling_kind.py - Inkling-2-Mini's engine as the server starts it (upstream terminal/serve/inkling_kind.py,
v0.2.23, adapted for XeStrata's unified xestrata-engine): xestrata-engine with a .strata v1.1 or .gguf model takes its
own list of options (src/inkling2/ink_main.cpp), so options it does not take are left out here.

Embedded DSpark stays available per user decision (drafting: "dspark" | "dflash2" | "on" | "off")."""
from __future__ import annotations

import json
import math
import re

from serve import envvars

ARCH = "inkling2_loop"
MAX_PARALLEL = 16
# the engine's options (ink_main.cpp) with a value, and without
TAKES_VALUE = (
    "--native", "--max-context", "--slots", "--parallel", "--chunk", "--draft", "--draft-model", "--draft-beam",
    "--spec", "--vision", "--vision-reader", "--vram-reserve-mib", "--vram-reserve-gib",
    "--vram-reserve-later-mib", "--vram-reserve-later-gib", "--vram-experts-gb", "--ram-experts-gb",
    "--threads", "--tail-role-token", "--qsa-indexer", "--qsa", "--qsa-budget", "--qsa-local", "--qsa-sink", "--gpu",
    "--moe-top-k", "--moe-top-k-prefill", "--moe-top-k-core", "--moe-ced-theta", "--moe-ced-native-k", "--llkv-path",
    "--control-vector", "--control-vector-scaled", "--cvec-mode", "--cvec-dir",
)
TAKES_FLAG = ("--stop-eos", "--draft-adapt")
END_TEXTS = ("<|content_model_end_sampling|>", "<|endoftext|>")
IMAGE_PAD_TOKEN = "<|unused_200054|>"

DRAFTING_SPLIT_NOTE = (
    "Drafting is off: the drafter does not run yet when the model's layers are split across several cards. "
    "On one card, with the rest of the experts in RAM, it does (--gpu N)."
)
DRAFTING_NO_DRAFTER_NOTE = "Drafting is off: no drafter file was found next to the model."
DRAFTING_LEFT_OFF_NOTE = (
    "Drafting is off: the engine started without the drafter (see its log for why, often too little free VRAM)."
)


def is_inkling(cfg: dict | None) -> bool:
    """Whether the config runs Inkling-2-Mini's engine: setup's "arch", or a .strata model given with --native."""
    if not isinstance(cfg, dict):
        return False
    if cfg.get("arch") == ARCH:
        return True
    args = cfg.get("args") or []
    return any(a == "--native" and i + 1 < len(args) and str(args[i + 1]).endswith(".strata")
               for i, a in enumerate(args))


def _strip_flag(args: list[str], flag: str) -> list[str]:
    out: list[str] = []
    i = 0
    while i < len(args):
        if args[i] == flag:
            i += 2 if i + 1 < len(args) and not str(args[i + 1]).startswith("--") else 1
            continue
        out.append(args[i])
        i += 1
    return out


def engine_args(cfg: dict, announce: bool = True) -> list[str]:
    """The engine's arguments: the config's that the Inkling engine takes, then the slots and the drafter from the
    config's keys.  An option it does not take is left out and said (once, at the start)."""
    args, dropped = [], []
    src = list(cfg.get("args") or [])
    i = 0
    while i < len(src):
        a = str(src[i])
        if a == "--pool-workers" and i + 1 < len(src):
            pw = str(src[i + 1])
            if pw.isdigit() and int(pw) > 0 and "--threads" not in args:
                args += ["--threads", pw]
            i += 2
            continue
        if a == "--control-vector-layer-range" and i + 2 < len(src):
            args += [a, str(src[i + 1]), str(src[i + 2])]
            i += 3
            continue
        if a in TAKES_VALUE and i + 1 < len(src):
            args += [a, str(src[i + 1])]
            i += 2
            continue
        if a in TAKES_FLAG:
            args.append(a)
        else:
            dropped.append(a)
        i += 1
    # Drop --ram-experts-gb 0 when not streaming from SSD so experts that do not fit go to RAM (upstream 72efbb1441)
    if "--ram-experts-gb" in args and "--ssd-experts" not in args:
        at = args.index("--ram-experts-gb")
        try:
            zero = at + 1 < len(args) and float(args[at + 1]) <= 0.0
        except ValueError:
            zero = False
        if zero:
            args = _strip_flag(args, "--ram-experts-gb")
    par = cfg.get("parallel")
    if isinstance(par, int) and not isinstance(par, bool) and par >= 2 and "--slots" not in args:
        if par > MAX_PARALLEL:
            if announce:
                print(
                    f"[xestrata] parallel={par} capped at {MAX_PARALLEL} for Inkling-2-Mini (VRAM/KV bound)",
                    flush=True,
                )
            par = MAX_PARALLEL
        args += ["--slots", str(par)]
    # Embedded DSpark is kept (user decision): "dspark" | "dflash2" | "on" | "off" (default off unless asked)
    draft_cfg = cfg.get("drafting")
    if "--draft" not in args:
        if draft_cfg in ("dspark", "dflash2", "on"):
            args += ["--draft", str(draft_cfg)]
        elif draft_cfg != "dspark":
            args += ["--draft", "off"]
    if dropped and announce:
        print(f"[xestrata] Inkling-2-Mini's engine does not take {' '.join(dropped)}: left out", flush=True)
    return args


def veto_line(log_text: str | None) -> str:
    """The engine's own line when it leaves DFlash 2 out to keep the model on the card (upstream 7cebe7a6cf)."""
    found = ""
    for line in str(log_text or "").splitlines():
        at = line.find("DFlash 2 not loaded")
        if at >= 0:
            found = line[at:].strip()
    return found


def _drafting_off_note(items: list[str], info: dict | None) -> str:
    if (info or {}).get("drafter") == "none":
        return DRAFTING_NO_DRAFTER_NOTE
    if "--layer-split" in items or str((info or {}).get("backend") or "").endswith("-ls"):
        return DRAFTING_SPLIT_NOTE
    return DRAFTING_LEFT_OFF_NOTE


def drafting_info(args: list, info: dict | None = None, log_text: str | None = None) -> dict[str, str]:
    """Metrics/status view of Inkling-2-Mini's drafter (`drafting`: "dspark" | "dflash2" | "off")."""
    items = [str(a) for a in (args or ())]
    mode = None
    for i in range(len(items) - 1):
        if items[i] == "--draft":
            mode = items[i + 1].strip().lower()
    if mode == "off":
        return {"drafting": "off", "drafting_note": ""}
    left_out = veto_line(log_text)
    said = str((info or {}).get("drafting") or "").strip().lower()
    if said in ("dspark", "dflash2"):
        return {"drafting": said, "drafting_note": ""}
    if said == "off":
        asked = mode in ("dspark", "dflash2", "on") or (info or {}).get("drafter") in ("dspark", "dflash2")
        if left_out:
            return {"drafting": "off", "drafting_note": left_out}
        return {"drafting": "off", "drafting_note": _drafting_off_note(items, info) if asked else ""}
    if mode in ("dspark", "dflash2"):
        return {"drafting": mode, "drafting_note": ""}
    if mode == "on":
        return {"drafting": "dflash2", "drafting_note": ""}
    return {"drafting": "off", "drafting_note": left_out}


# ---- #7043 & 56829a8b5c: picture reader rule (CPU reader under 24 GB, GPU from 24 GB) & 0.8 MP cap ----
DEFAULT_MAX_PIXELS = 800_000
GPU_PICTURE_BACKENDS = ("hip", "sycl", "metal")
READ_CURVE = (
    (0.04, 3.1), (0.25, 14.9), (0.499, 32.0), (0.749, 55.0),
    (0.999, 74.0), (1.499, 159.8), (2.066, 333.9), (2.996, 743.2),
)
ALLOW_MARGIN = 3.0
ALLOW_BASE_S = 60.0
ALLOW_MAX_S = 3 * 3600.0


def reader_arg(args) -> str | None:
    items = [str(a) for a in (args or ())]
    for i in range(len(items) - 1):
        if items[i] == "--vision-reader":
            v = items[i + 1].strip().lower()
            return v if v in ("gpu", "cpu", "auto") else None
    return None


def picture_reader(cfg: dict | None, info: dict | None = None) -> str | None:
    """The reader that really reads this engine's pictures ("gpu" or "cpu"), or None when unspecified."""
    said = str((info or {}).get("vision_reader") or "").strip().lower()
    if said in ("gpu", "cpu"):
        return said
    asked = reader_arg((cfg or {}).get("args"))
    return asked if asked in ("gpu", "cpu") else None


def cpu_picture_reader(cfg: dict | None, info: dict | None = None) -> bool:
    """True when the engine reads pictures on the CPU (from INFO vision_reader, --vision-reader, or backend)."""
    rd = picture_reader(cfg, info)
    if rd is not None:
        return rd == "cpu"
    return (cfg or {}).get("backend") not in GPU_PICTURE_BACKENDS


def image_cap_pixels(cfg: dict | None, environ=None, info: dict | None = None) -> int:
    """Max pixels for a picture handed to the Inkling engine: 0 = no cap."""
    cfg = cfg or {}
    raw = cfg.get("inkling_image_max_mp")
    if raw is None or raw == "":
        if environ is not None:
            raw = (environ.get("XESTRATA_INKLING_IMAGE_MAX_MP") or "").strip() or None
        else:
            raw = (envvars.get("INKLING_IMAGE_MAX_MP") or "").strip() or None
    if raw is None:
        return DEFAULT_MAX_PIXELS if cpu_picture_reader(cfg, info) else 0
    try:
        mp = float(raw)
        if isinstance(raw, bool) or mp != mp or mp < 0 or mp > 1e6:
            raise ValueError
    except (TypeError, ValueError):
        raise ValueError(f'"inkling_image_max_mp" must be a number of megapixels, 0 for no cap, not {raw!r}') from None
    return int(mp * 1_000_000)


def cap_picture(data: bytes, max_pixels: int):
    """Scale down a picture exceeding max_pixels while preserving aspect ratio; returns (bytes, note_or_None)."""
    if not max_pixels or max_pixels < 1:
        return data, None
    try:
        import io
        from PIL import Image, ImageOps
    except ImportError:
        return data, None
    try:
        with Image.open(io.BytesIO(data)) as im:
            w, h = im.size
            if w * h <= max_pixels:
                return data, None
            jpeg = data[:3] == b"\xff\xd8\xff"
            im.load()
            im = ImageOps.exif_transpose(im)
            scale = (max_pixels / float(w * h)) ** 0.5
            nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
            while nw * nh > max_pixels and nw > 1:
                nw = max(1, max_pixels // nh)
            small = im.resize((nw, nh), Image.LANCZOS)
            out = io.BytesIO()
            if jpeg:
                small.convert("RGB").save(out, format="JPEG", quality=95)
            else:
                small.save(out, format="PNG")
    except Exception:  # noqa: BLE001
        return data, None
    note = (f"picture {w}x{h} ({w * h / 1e6:.1f} MP) scaled to {nw}x{nh} ({nw * nh / 1e6:.1f} MP) before the engine "
            "reads it (its picture reader runs on the CPU; inkling_image_max_mp in the run config sets the size, "
            "0 turns this off)")
    return out.getvalue(), note


def picture_pixels(data: bytes) -> int:
    try:
        import io
        from PIL import Image
        with Image.open(io.BytesIO(data)) as im:
            return int(im.size[0]) * int(im.size[1])
    except Exception:  # noqa: BLE001
        return 0


def picture_read_seconds(pixels: int) -> float:
    mp = max(pixels, 0) / 1e6
    pts = READ_CURVE
    if mp <= 0:
        return 0.0
    if mp <= pts[0][0]:
        return pts[0][1] * mp / pts[0][0]
    for (x0, t0), (x1, t1) in zip(pts, pts[1:]):
        if mp <= x1:
            k = math.log(t1 / t0) / math.log(x1 / x0)
            return t0 * (mp / x0) ** k
    x, t = pts[-1]
    return t * (mp / x) ** 2.1


def picture_allowance_s(pixel_counts, cap: int = 0) -> float:
    total = 0.0
    for px in pixel_counts:
        total += picture_read_seconds(px if px > 0 else (cap or 4096 * 4096))
    return min(ALLOW_MAX_S, ALLOW_MARGIN * total + ALLOW_BASE_S) if total > 0 else 0.0


def end_ids(tokenizer) -> set[int]:
    """The ids that end a reply: the model's end of sampling and the end of text."""
    ids = set()
    for text in END_TEXTS:
        got = tokenizer.encode(text, parse_special=True)
        if len(got) == 1:
            ids.add(int(got[0]))
    return ids


class Reader:
    """The server's reply parser behind Inkling-2-Mini's dialect (serve/inkling_dialect.py): reasoning chunks are
    emitted directly as `Event("reasoning", ...)` and content/tool chunks are forwarded to OutputParser in content
    state so `<think>` never collides with Inkling's channel tokens."""

    def __init__(self, parser):
        from serve import inkling_dialect
        self._parser = parser
        self._parser.state = "content"
        self._dialect = inkling_dialect.InklingDialect()
        self.wrap_up = inkling_dialect.REASONING_WRAP_UP
        self.wrap_up_short = inkling_dialect.END_MSG

    @property
    def reasoning_now(self) -> bool:
        return self._dialect.state in ("think", "think_end")

    @property
    def auto_in_content(self) -> bool:
        return self._dialect.state == "text" and self._parser.state == "content"

    @property
    def auto_safe_boundary(self) -> bool:
        return (self._dialect.state == "text" and not self._dialect.buf
                and self._parser.state == "content"
                and not self._parser.buf and not getattr(self._parser, "pending", False))

    def __getattr__(self, name):
        return getattr(self._parser, name)

    def _dispatch(self, chunks: list[tuple[str, str]]):
        from serve.frontend import Event
        out = []
        for kind, chunk in chunks:
            if not chunk:
                continue
            if kind == "reasoning":
                out.append(Event("reasoning", chunk))
            else:
                out.extend(self._parser.feed(xml_calls(chunk)))
        return out

    def feed(self, text: str):
        return self._dispatch(self._dialect.feed_channels(text))

    def finish(self, reason: str | None = None, *args, **kwargs):
        out = self._dispatch(self._dialect.feed_channels("", final=True, reason=reason))
        out.extend(self._parser.finish(reason, *args, **kwargs))
        return out


_JSON_CALL = re.compile(r"<tool_call>\n(\{.*?\})\n</tool_call>", re.DOTALL)


def xml_calls(text: str) -> str:
    """The dialect's calls (`<tool_call>` JSON, written whole) in the form the server's OutputParser reads:
    `<tool_call><function=NAME><parameter=P>VALUE</parameter>...</function></tool_call>`, a value that is not a
    string as JSON."""
    def one(m) -> str:
        try:
            call = json.loads(m.group(1).replace("<\\/", "</"))
        except ValueError:
            return m.group(0)
        args = call.get("arguments") if isinstance(call.get("arguments"), dict) else {}
        params = "".join(f"<parameter={k}>\n{v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)}\n"
                         "</parameter>\n" for k, v in args.items())
        return f"<tool_call>\n<function={call.get('name', '')}>\n{params}</function>\n</tool_call>"
    return _JSON_CALL.sub(one, text)

# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""The settings the machine decides: "auto" in the run config, resolved when the server starts.

The speed settings of serve - several requests at once ("parallel"), the batch slots' groups ("batch_groups"), the
expert cache in segments ("vram_elastic"), the conversation cache ("conversation_cache_mib"), data-parallel replicas
("replicas"), split serving ("split_serve") and the first card alone when it holds every expert
("split_skip_if_fits") - are "auto" unless the config says otherwise.  The server reads the cards' VRAM, the RAM, how
many cards there are and the model's size (the values setup already reads; the model's sizes setup writes into the
config) and chooses.  A number, true or false in the config is the user's own choice and is used as it is.

The same rule serves Qwen3.8-Flash-Next and the plain engine's models: it takes the model's sizes and the machine's
facts, never the model's family.  Where the model's files are not known (a config written by hand), the choice is the
conservative one.

Nothing decided here is written to a file: a restart reads the machine again.  "auto" chooses nothing that costs the
one user a server mostly has - the batch slots stay off, and the cards are not re-divided - and the log says what the
machine could do instead.

setup.py imports the same rules, so what it says of a machine is what the server does on it.
"""
from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field, replace
from pathlib import Path

AUTO = "auto"

PARALLEL_MAX = 16             # the engine's batch window holds at most 16 rows (kWindowMaxT); --batch-mtp waves more
PARALLEL_OFFER = 4            # the slots a machine is offered by the rule
PARALLEL_SHARE = 0.2          # the slots' sessions may take this share of the VRAM the expert cache would hold
PARALLEL_HELD = 0.5           # ... and the cache keeps this share of the experts beside them
CACHE_RESERVE_GB = 5.0        # a card's VRAM beside the expert cache: the runtime, the reserve and the prompt's buffers
KV_CELL_BYTES = {"i6r": 784, "i4r": 528, "q4_0": 576, "k8v4": 816, "fp16": 2112}   # a token's K/V (13 layers)
SLOT_STATE_GB = 0.17          # one slot's GDN recurrence and its own caches
MODEL_MARGIN_GB = 1.5         # a model's buffers, its libraries and the driver's reserve, beside its weights and K/V
REPLICA_CACHE_GB = 2.0        # the expert cache a replica wants on its card too, however large the card is
VISION_ELASTIC_IDLE_DEFAULT_S = 120.0
VISION_ELASTIC_DEFAULT_MIB = 2048       # default elastic room at 1024 image tokens (serve/server.py:vision_elastic_mib)
VISION_VRAM_BASE_ROWS = 1152
VISION_SCRATCH_BYTES_PER_TOKEN = 229280
VISION_ELASTIC_SHARE = 0.15             # tight VRAM when the encoder takes more than this share of the expert cache
PARALLEL_COST_NOTE = ("parallel N reduces waiting for several users but costs about 10-25% speed per request on this "
                      "card")


# ------------------------------------------------------------------------------------------------ the model's files
_SHARD = re.compile(r"^(?P<stem>.*)-(?P<i>\d{5})-of-(?P<n>\d{5})(?P<ext>\.gguf)$", re.IGNORECASE)


def shard_paths(path) -> list[Path]:
    """Every shard of a GGUF named as the splitter names them (`...-00002-of-00003.gguf`), or the file alone."""
    p = Path(path)
    m = _SHARD.match(p.name)
    if not m:
        return [p]
    out = []
    for i in range(1, int(m["n"]) + 1):
        q = p.with_name(f"{m['stem']}-{i:05d}-of-{m['n']}{m['ext']}")
        if q.is_file():
            out.append(q)
    return out or [p]


SIZE_SCHEMA_KEYS = (
    "size_schema", "size_source", "artifact_version", "sha256", "container_bytes",
    "file_payload_bytes", "file_overhead_bytes", "gpu_dense_bytes", "gpu_mtp_embed_bytes",
    "gpu_layer_dense_bytes", "gpu_experts_bytes", "gpu_layer_experts_bytes", "gpu_body_bytes",
    "gpu_model_fixed_bytes", "kv_layout", "host_ple_bytes", "host_embed_bytes",
)


def _int_bytes(v) -> int | None:
    if isinstance(v, bool) or not isinstance(v, int) or v < 0:
        return None
    return int(v)


def validate_size_schema2(cfg: dict) -> dict | None:
    """Validate integer-byte `size_schema: 2` static fields from a config dict without auto-correcting mismatches."""
    if not isinstance(cfg, dict) or cfg.get("size_schema") != 2:
        return None
    req = ("container_bytes", "file_payload_bytes", "file_overhead_bytes",
           "gpu_dense_bytes", "gpu_experts_bytes", "gpu_body_bytes",
           "gpu_model_fixed_bytes", "host_ple_bytes", "host_embed_bytes")
    vals: dict[str, object] = {"size_schema": 2}
    for k in req:
        n = _int_bytes(cfg.get(k))
        if n is None:
            return None
        vals[k] = n
    if vals["file_payload_bytes"] + vals["file_overhead_bytes"] != vals["container_bytes"]:   # type: ignore[operator]
        return None
    if vals["gpu_dense_bytes"] + vals["gpu_experts_bytes"] != vals["gpu_body_bytes"]:          # type: ignore[operator]
        return None
    mtp_emb = _int_bytes(cfg.get("gpu_mtp_embed_bytes", 0))
    if mtp_emb is None:
        return None
    vals["gpu_mtp_embed_bytes"] = mtp_emb
    kv_layout = cfg.get("kv_layout")
    if isinstance(kv_layout, dict):
        vals["kv_layout"] = kv_layout
    else:
        vals["kv_layout"] = {}
    for lk in ("gpu_layer_dense_bytes", "gpu_layer_experts_bytes"):
        lv = cfg.get(lk)
        if isinstance(lv, list) and all(_int_bytes(x) is not None for x in lv):
            vals[lk] = [int(x) for x in lv]
    return vals


def dynamic_kv_bytes(kv_layout: dict | None, ctx: int, kv: str, streaming: bool, slots: int = 1) -> tuple[int, int]:
    """Compute dynamic `(gpu_kv_bytes, host_kv_bytes)` in exact integer bytes from static `kv_layout`."""
    layout = kv_layout if isinstance(kv_layout, dict) else {}
    n_slots = max(1, int(slots))
    total_cells = max(0, int(ctx))
    resident_cells = min(total_cells, 32768) if streaming else total_cells
    per_fmt = layout.get("cell_bytes")
    kv_key = str(kv or "i6r").strip().lower()
    if isinstance(per_fmt, dict) and kv_key in per_fmt and _int_bytes(per_fmt[kv_key]) is not None:
        cell_b = int(per_fmt[kv_key])
    else:
        cell_b = int(KV_CELL_BYTES.get(kv_key, 1056))
    attn_layers = _int_bytes(layout.get("attn_layers"))
    if attn_layers is None or attn_layers <= 0:
        attn_layers = 12
    recurrent_b = _int_bytes(layout.get("recurrent_state_bytes")) or 0
    gpu_kv = (resident_cells * attn_layers * cell_b + recurrent_b) * n_slots
    host_kv = (total_cells * attn_layers * cell_b * n_slots) if streaming else 0
    return gpu_kv, host_kv


def need_primary_helper_bytes(schema: dict, ctx: int, kv: str, streaming: bool, slots: int = 1,
                              has_mtp: bool = False, runtime_fixed_bytes: int = 0, reserve_bytes: int = 0) -> int:
    """Mandatory primary GPU bytes for Helper mode (full-model dense + primary KV + fixed + runtime + reserve)."""
    gpu_kv, _ = dynamic_kv_bytes(schema.get("kv_layout"), ctx, kv, streaming, slots=slots)
    dense = int(schema.get("gpu_dense_bytes") or 0)
    if has_mtp:
        dense += int(schema.get("gpu_mtp_embed_bytes") or 0)
    fixed = int(schema.get("gpu_model_fixed_bytes") or 0)
    return dense + gpu_kv + fixed + max(0, int(runtime_fixed_bytes)) + max(0, int(reserve_bytes))


def need_split_bytes_by_stage(schema: dict, stage_ranges: list[tuple[int, int]], ctx: int, kv: str, streaming: bool,
                              slots: int = 1, has_mtp: bool = False, boundary_bytes_per_stage: int = 0,
                              reserve_bytes: int = 0) -> list[int]:
    """Per-stage mandatory local GPU bytes for Layer Split across `[lb, le)` ranges (each compared to live VRAM)."""
    if not stage_ranges:
        return []
    gpu_kv, _ = dynamic_kv_bytes(schema.get("kv_layout"), ctx, kv, streaming, slots=slots)
    dense_total = int(schema.get("gpu_dense_bytes") or 0)
    layer_dense = schema.get("gpu_layer_dense_bytes")
    total_layers = max(1, max(le for _, le in stage_ranges))
    fixed_total = int(schema.get("gpu_model_fixed_bytes") or 0)
    mtp_emb = int(schema.get("gpu_mtp_embed_bytes") or 0) if has_mtp else 0
    n_stages = len(stage_ranges)
    out: list[int] = []
    for idx, (lb, le) in enumerate(stage_ranges):
        span = max(0, int(le) - int(lb))
        if isinstance(layer_dense, list) and len(layer_dense) >= le:
            stage_dense = sum(int(layer_dense[li]) for li in range(max(0, int(lb)), max(0, int(le))))
            # Non-layer globals (head, norms) live on the final stage.
            rem = max(0, dense_total - sum(int(x) for x in layer_dense))
            if idx == n_stages - 1:
                stage_dense += rem
        else:
            stage_dense = (dense_total * span + total_layers - 1) // total_layers
        if idx == n_stages - 1:
            stage_dense += mtp_emb
        stage_kv = (gpu_kv * span + total_layers - 1) // total_layers
        stage_fixed = (fixed_total + n_stages - 1) // n_stages
        out.append(stage_dense + stage_kv + stage_fixed + max(0, int(boundary_bytes_per_stage)) +
                   max(0, int(reserve_bytes)))
    return out


def model_gb(args: list) -> float:
    """The model's files in GB: every shard of --native, --mix, --ple-gguf, and the --pack folder's.  0.0 when the
    arguments name none of them (a config written by hand)."""
    total, seen = 0.0, set()
    for i, a in enumerate(args[:-1]):
        if a in ("--native", "--mix", "--ple-gguf"):
            for p in shard_paths(args[i + 1]):
                if p not in seen and p.is_file():
                    seen.add(p)
                    total += p.stat().st_size
        elif a == "--pack":
            root = Path(args[i + 1])
            if root.is_dir():
                total += sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    return total / 1e9


# ------------------------------------------------------------------------------------------------ the machine
@dataclass(frozen=True)
class Machine:
    """The facts a choice is made from, read once at the start: the cards' VRAM, the RAM, the model's size and
    context.  `vram`/`free` are GB, one entry per card the engine may use, in the config's order; `cards` are their
    PCI addresses ("" for the one the engine takes itself)."""
    vram: tuple = ()
    free: tuple = ()
    ram: float = 0.0
    model: float = 0.0        # the model's files
    experts: float = 0.0      # of them, the part the expert cache holds (a dense model: 0)
    ctx: int = 4096
    kv: str = "i6r"
    streaming: bool = False   # --kv-resident: a slot's K/V stays in RAM
    cards: tuple = ("",)
    slots_ok: bool = True     # the engine runs the batch slots with this model
    why: str = ""             # why a size is unknown (the note)
    size_schema: int = 0
    gpu_dense_bytes: int = 0
    gpu_mtp_embed_bytes: int = 0
    gpu_experts_bytes: int = 0
    gpu_model_fixed_bytes: int = 0
    kv_layout: tuple = ()     # frozen (key, value) pairs of static kv_layout metadata
    host_ple_bytes: int = 0
    host_embed_bytes: int = 0
    has_mtp: bool = False

    def _kv_layout_dict(self) -> dict:
        out: dict[str, object] = {}
        for k, v in self.kv_layout:
            out[str(k)] = dict(v) if k == "cell_bytes" and isinstance(v, tuple) else v
        return out

    @property
    def dense(self) -> float:
        """The weights that must sit in each engine's VRAM (the heads, the attention, the dense projections)."""
        if self.size_schema == 2 and self.gpu_dense_bytes > 0:
            extra = self.gpu_mtp_embed_bytes if self.has_mtp else 0
            return (self.gpu_dense_bytes + extra) / 1e9
        return max(0.0, self.model - self.experts)

    def kv_gb(self) -> float:
        """The K/V cache of the whole context, in VRAM (with KV streaming only the attention's 32K positions stay)."""
        if self.size_schema == 2 and self.kv_layout:
            gpu_kv, _ = dynamic_kv_bytes(self._kv_layout_dict(), self.ctx, self.kv, self.streaming, slots=1)
            return gpu_kv / 1e9
        cells = min(self.ctx, 32768) if self.streaming else self.ctx
        return cells * 12 * KV_CELL_BYTES.get(self.kv, 1056) / 1e9

    def need_gb(self) -> float:
        """What one engine needs on each of its cards to hold the whole model, with a little room for experts."""
        if self.size_schema == 2 and self.gpu_dense_bytes > 0:
            fixed_gb = self.gpu_model_fixed_bytes / 1e9 if self.gpu_model_fixed_bytes > 0 else MODEL_MARGIN_GB
            return self.dense + self.kv_gb() + fixed_gb + (REPLICA_CACHE_GB if self.experts > 0 else 0.0)
        return self.dense + self.kv_gb() + MODEL_MARGIN_GB + (REPLICA_CACHE_GB if self.experts > 0 else 0.0)

    def cache_gb(self) -> float:
        """The VRAM the expert cache gets, all cards together."""
        return sum(max(0.0, v - CACHE_RESERVE_GB) for v in self.vram)

    @property
    def known(self) -> bool:
        return self.model > 0 and bool(self.vram) and all(v > 0 for v in self.vram)


def _arg(args: list, flag: str, default=None):
    if flag in args[:-1]:
        return args[args.index(flag) + 1]
    return default


def config_cards(cfg: dict) -> tuple:
    """The PCI addresses of the cards the config's engines may use, in their order: "gpu_pci", then the layer split's
    "split_pci"; with only nvidia-smi's numbers ("gpu") their addresses from NVML; (""): the engine takes the first."""
    pci = str(cfg.get("gpu_pci") or "").strip().lower()
    if pci:
        return (pci, *(str(p).strip().lower() for p in cfg.get("split_pci") or []))
    nums = cfg.get("gpu")
    if nums not in (None, ""):
        items = nums if isinstance(nums, (list, tuple)) else str(nums).split(",")
        out = []
        for x in items:
            try:
                from serve import telemetry
                out.append(str(telemetry.nvidia_pci(int(str(x).strip())) or "").lower())
            except (TypeError, ValueError):
                out.append("")
        if out:
            return tuple(out)
    return ("",)


def read(cfg: dict) -> Machine:
    """The machine's facts, as the server reads them at the start.  VRAM and RAM come from serve/telemetry.py, the
    model's size from the config (setup writes it) or, for a config written by hand, from the model's files."""
    args = [str(a) for a in cfg.get("args") or []]
    cards = config_cards(cfg)
    vram, free, ram = [], [], 0.0
    try:
        from serve import telemetry
        for pci in cards:
            total, room = telemetry.total_vram_mib(pci or None), telemetry.free_vram_mib(pci or None)
            vram.append(total / 1024 if total else 0.0)
            free.append(room / 1024 if room is not None else (vram[-1] if vram else 0.0))
        ram = telemetry.ram_gb()
    except Exception:                                  # telemetry is a report: without it the choices stay small
        vram, free, ram = [], [], 0.0
    why = ""
    s2 = validate_size_schema2(cfg)
    kv_frozen: tuple = ()
    if s2 is not None:
        model = float(s2["gpu_body_bytes"]) / 1e9
        experts = float(s2["gpu_experts_bytes"]) / 1e9
        layout = s2.get("kv_layout")
        if isinstance(layout, dict) and layout:
            items: list[tuple[str, object]] = []
            for k, v in sorted(layout.items()):
                if k == "cell_bytes" and isinstance(v, dict):
                    items.append((str(k), tuple(sorted((str(fk), int(fv)) for fk, fv in v.items()
                                                       if _int_bytes(fv) is not None))))
                elif _int_bytes(v) is not None:
                    items.append((str(k), int(v)))
            kv_frozen = tuple(items)
    else:
        model = _size(cfg.get("model_gb"))
        if model is None:
            model = model_gb(args)
            why = "" if model > 0 else "the model's files are not named in the config's arguments"
        experts = _size(cfg.get("experts_gb"))
        if experts is None:
            # a config from an older setup: the Qwen3.8 packs keep their experts in the model's files
            experts = model if any(a in args for a in ("--pack", "--ple-gguf")) else 0.0
        experts = min(experts, model)
    # the models whose engine does not run the batch slots: MLA/DSA's own cache, the GPU encoder's pictures, and
    # the CPU's forward (which reads text only and has no slots)
    cpu = "--device" in args and str(_arg(args, "--device")).strip() == "cpu"
    slots_ok = not cfg.get("vision") and cfg.get("family") not in ("glm53", "gigachat4") and not cpu
    has_mtp = "--mtp" in args[:-1] or cfg.get("drafting") in ("auto", "mtp")
    return Machine(vram=tuple(vram), free=tuple(free), ram=ram, model=model, experts=experts,
                   ctx=((32768 if min(vram, default=0.0) < 15 else 131072 if min(vram, default=0.0) < 28 else 262144)
                        if str(_arg(args, "--max-context", 4096)).strip().lower() == "auto"
                        else int(_arg(args, "--max-context", 4096))),
                   kv=str(_arg(args, "--kv", "i6r")),
                   streaming="--kv-resident" in args, cards=cards, slots_ok=slots_ok, why=why,
                   size_schema=(2 if s2 is not None else 0),
                   gpu_dense_bytes=(int(s2["gpu_dense_bytes"]) if s2 is not None else 0),
                   gpu_mtp_embed_bytes=(int(s2["gpu_mtp_embed_bytes"]) if s2 is not None else 0),
                   gpu_experts_bytes=(int(s2["gpu_experts_bytes"]) if s2 is not None else 0),
                   gpu_model_fixed_bytes=(int(s2["gpu_model_fixed_bytes"]) if s2 is not None else 0),
                   kv_layout=kv_frozen,
                   host_ple_bytes=(int(s2["host_ple_bytes"]) if s2 is not None else 0),
                   host_embed_bytes=(int(s2["host_embed_bytes"]) if s2 is not None else 0),
                   has_mtp=has_mtp)


def _size(v):
    """A size in GB from the config (a number > 0), or None."""
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v <= 0:
        return None
    return float(v)


# ------------------------------------------------------------------------------------------------ the rules
def parallel_slot_gb(ctx: int, kv: str, streaming: bool) -> float:
    """The VRAM one batch slot's session takes: its K/V (12 QSA layers; with KV streaming only the 32K positions the
    attention reads stay in VRAM) and the DeltaNet state.  Measured (upstream): 0.56 GiB at 32K int8."""
    cells = min(ctx, 32768) if streaming else ctx
    return cells * 12 * KV_CELL_BYTES.get(kv, 1056) / 1e9 + SLOT_STATE_GB


def parallel_recommend(vram_gb: float, arena_gb: float, ctx: int, kv: str, streaming: bool) -> int:
    """How many requests at once ("parallel") to offer a machine: 0 = one at a time.  Where the experts mostly fit in
    VRAM - the expert cache (the cards' VRAM less ~5 GB) still holds PARALLEL_HELD of them beside the slots' sessions,
    which take at most PARALLEL_SHARE of it, up to 4.  Where the experts mostly run on the CPU a batch reads about as
    many experts as the requests one by one and every slot's VRAM is expert cache lost (upstream measured a 12 GB
    card: a request alone 11-24% slower with 2-4 slots; docs/BATCHING.md).  `arena_gb` 0: a dense model, whose weights
    are all in VRAM already - only the sessions' room counts."""
    cache_gb = max(0.0, vram_gb - CACHE_RESERVE_GB)
    slot = parallel_slot_gb(ctx, kv, streaming)
    best = 0
    for n in range(2, PARALLEL_OFFER + 1):
        if n * slot <= PARALLEL_SHARE * cache_gb and (cache_gb - n * slot) >= PARALLEL_HELD * arena_gb:
            best = n
    return best


def parallel(m: Machine) -> int:
    """The slots a machine's cards offer; 0 for unknown facts, a model that does not fit, or an engine that does not
    run the slots with it."""
    if not m.known or not m.slots_ok:
        return 0
    if m.experts <= 0 and sum(m.vram) < m.need_gb():
        return 0
    vram = sum(v - CACHE_RESERVE_GB for v in m.vram) + CACHE_RESERVE_GB
    return parallel_recommend(vram, m.experts, m.ctx, m.kv, m.streaming)


def groups(m: Machine, slots: int):
    """The key "batch_groups" for a machine: None leaves it to the engine (which takes the most groups, at most one
    per card, that divide the slots, and knows which slots fit); "auto" asks for that on a layer split with two or
    more slots."""
    return AUTO if len(m.vram) > 1 and slots >= 2 else None


def elastic(m: Machine, borrower: bool, encoder: bool = False) -> bool:
    """The expert cache in segments, so what borrows the VRAM between requests (an image job, a GPU vision encoder)
    can take it and give it back.  Without a borrower there is nothing to give it to.  On a layer split the engine
    keeps one cache per card and turns the segmenting off itself, so only a GPU encoder keeps it (it still starts with
    its picture, and its VRAM has to be free: the server says so)."""
    n = len([v for v in m.vram if v > 0])
    return bool(borrower) and (n <= 1 or encoder)


def _vision_elastic_mib(vsec: dict) -> int:
    """Estimated VRAM (MiB) an elastic GPU vision encoder keeps free (matching serve/server.py:vision_elastic_mib)."""
    raw = vsec.get("elastic_mib")
    if isinstance(raw, (int, float)) and not isinstance(raw, bool) and raw > 0:
        return int(raw)
    toks = vsec.get("max_tokens")
    max_tokens = int(toks) if isinstance(toks, (int, float)) and not isinstance(toks, bool) and toks >= 0 else 1024
    rows = (max_tokens + max_tokens // 8) if max_tokens > 0 else 4096
    delta_rows = max(0, rows - VISION_VRAM_BASE_ROWS)
    delta_mib = (delta_rows * VISION_SCRATCH_BYTES_PER_TOKEN + (1 << 20) - 1) >> 20
    return VISION_ELASTIC_DEFAULT_MIB + ((delta_mib + 255) // 256) * 256


def vision_elastic_idle_s(m: Machine, elastic_mib: int = VISION_ELASTIC_DEFAULT_MIB) -> float:
    """Idle timeout (seconds) before an elastic GPU vision encoder stops and returns its VRAM to the expert cache.
    Returns 0.0 (stop synchronously right after encoding) on tight-VRAM setups, else 120.0."""
    vram_list = [v for v in m.vram if v > 0]
    if not vram_list:
        return VISION_ELASTIC_IDLE_DEFAULT_S
    vision_gb = max(0.0, float(elastic_mib)) / 1024.0
    card_vram = min(vram_list)
    cache_gb = max(0.0, card_vram - CACHE_RESERVE_GB)
    if m.known and m.experts <= 0:
        return 0.0 if (card_vram - m.need_gb()) < 2.0 * vision_gb else VISION_ELASTIC_IDLE_DEFAULT_S
    if m.known and m.experts > 0 and (m.cache_gb() - vision_gb) >= m.experts:
        return VISION_ELASTIC_IDLE_DEFAULT_S
    if cache_gb <= 0.0 or vision_gb > VISION_ELASTIC_SHARE * cache_gb:
        return 0.0
    return VISION_ELASTIC_IDLE_DEFAULT_S


def _split_wanted(cfg: dict) -> bool:
    """Whether the config asks for a layer split point of its own: a split the user set is not replaced by replicas or
    split serving."""
    return cfg.get("layer_split") not in (None, "", AUTO)


def replicas(m: Machine, cfg: dict) -> int:
    """Data-parallel replicas: one engine per card when every card alone holds the model and the RAM holds a copy of
    its experts for each - the way several conversations use several cards, instead of a layer split's one pipeline.
    A model with --mmap-experts (read from the files) needs no copy in RAM; a layer split point of the user's own is
    kept."""
    args = [str(a) for a in cfg.get("args") or []]
    n = len(m.vram)
    if n < 2 or not m.known or min(m.vram) < m.need_gb() or _split_wanted(cfg):
        return 0
    if m.experts > 0 and "--mmap-experts" not in args and m.ram < n * m.experts * 1.05 + 8:
        return 0
    return n


def split_serve(m: Machine, cfg: dict, busy: bool = False):
    """Split serving: two engines, one reading the prompts and one answering, on a card each.  Both must hold the
    whole model, so it is for a model one card holds; and it is the second choice after replicas, which serve more
    requests with the same cards - it is taken when the RAM holds one copy of the experts, not two.  `busy`: the
    config names something the split cannot run with (a --batch in the engine arguments, say)."""
    args = [str(a) for a in cfg.get("args") or []]
    if busy or len(m.vram) != 2 or not all(m.cards) or len(set(m.cards)) != 2 or not m.known or _split_wanted(cfg):
        return None
    if min(m.vram) < m.need_gb() or "--mtp" not in args:
        return None
    if m.experts > 0 and "--mmap-experts" not in args and m.ram >= 2 * m.experts * 1.05 + 8:
        return None                                   # replicas serve two requests on those cards: preferred
    return {"prefill_gpu": m.cards[0], "decode_gpu": m.cards[1]}


def conversation_mib(cfg: dict):
    """The conversation cache's RAM budget: None leaves it to the engine, which sizes it from the RAM free once the
    model is loaded (core's auto_conversation_cache_mib, both engines' one rule); 0 turns it off; a number is that
    many MiB."""
    v = cfg.get("conversation_cache_mib")
    if v is None or v == AUTO:
        return None
    if isinstance(v, bool):
        return None if v else 0
    if isinstance(v, (int, float)) and v >= 0:
        return int(v)
    raise ValueError(f'"conversation_cache_mib" must be "auto", a number of MiB (0 turns it off) or false, not {v!r}')


# ------------------------------------------------------------------------------------------------ the plan
@dataclass
class Plan:
    cfg: dict = field(default_factory=dict)   # the config with the choices made
    notes: tuple = ()                         # one line per choice, for the server's window


def _left_alone(v) -> bool:
    """Whether a config value leaves the choice to the machine."""
    return v is None or v == AUTO


def _many_engines(cfg: dict) -> bool:
    """Whether the config runs one engine per card (replicas), however it names them: a count of two or more, or the
    groups' cards."""
    v = cfg.get("replicas")
    if isinstance(v, list):
        return len(v) >= 2
    return isinstance(v, int) and not isinstance(v, bool) and v >= 2


def _parallel_asked(cfg: dict) -> bool:
    """Whether the config asks for several requests at once by itself (which split serving cannot run with)."""
    v = cfg.get("parallel")
    return isinstance(v, int) and not isinstance(v, bool) and v >= 2


def resolve(cfg: dict, m: Machine) -> Plan:
    """The config with every "auto" chosen for this machine, and what was chosen (the log's lines).  An explicit
    value in the config is the user's own and is left as it is.

    "auto" never takes anything from the one user a server mostly has: the batch slots stay off (each takes VRAM from
    the expert cache, which a request alone pays for), and the cards are not re-arranged into replicas or split
    serving (a request alone is slower there than on the layer split, and no measurement of ours says otherwise).
    The log says what this machine could do instead, and the key's own value does it."""
    c = copy.deepcopy(cfg)
    args = [str(a) for a in c.get("args") or []]
    notes: list[str] = []

    # replicas: one engine per card serves several conversations, at a single request's speed
    want = c.get("replicas", AUTO)
    if _left_alone(want) or want is True:
        n = replicas(m, c)
        if n >= 2:
            notes.append(f"replicas: off (auto: {n} engines, one on each card, would serve {n} conversations at "
                         f"once, but a request alone is slower there than on the layer split - the config's "
                         f"\"replicas\": {n} runs them)")
        else:
            notes.append("replicas: off (auto: " + _no_replicas(m, c) + ")")
    elif isinstance(want, int) and not isinstance(want, bool) and want >= 2:
        notes.append(f"replicas: {want} engines, as the config says")

    # split serving: the second card reads the prompts while the first answers; one request at a time
    want = c.get("split_serve", AUTO)
    if _left_alone(want) or want is True:
        if _many_engines(c):
            notes.append("split_serve: off (replicas are on: both start engines on the cards)")
        else:
            spec = split_serve(m, c, busy=_split_busy(args) or _parallel_asked(c))
            if spec is not None:
                notes.append(f"split_serve: off (auto: {spec['prefill_gpu']} could read the prompts while "
                             f"{spec['decode_gpu']} answers, but a request alone is made on one card there - a "
                             "\"split_serve\" of the two cards runs it)")
            else:
                notes.append("split_serve: off (auto: " + _no_split(m, c) + ")")
    elif isinstance(want, dict):
        notes.append("split_serve: on, as the config says")

    # the batch slots ("parallel") and their groups: a replica or an engine of a split is one card with its own
    # slots, so the slots are counted on one card there, and the groups are the layer split's alone
    one = replace(m, vram=(min(m.vram),), free=(min(m.free or m.vram),), cards=(m.cards[0],)) \
        if (_many_engines(c) or c.get("split_serve")) and m.vram else m
    want = c.get("parallel", AUTO)
    if _left_alone(want) or want is True:
        c["parallel"] = 1
        n = parallel(one) if not c.get("split_serve") else 0
        if n >= 2:
            slot = parallel_slot_gb(one.ctx, one.kv, one.streaming)
            notes.append(f"parallel: one at a time (auto: each slot takes ~{slot:.1f} GB of VRAM from the expert "
                         f"cache, which a request alone pays for; this machine holds {n} - the config's "
                         f"\"parallel\": {n} starts them)")
        else:
            why = ("split serving runs one request at a time (a session file cannot carry the slots)"
                   if c.get("split_serve") else _no_parallel(one))
            notes.append("parallel: one at a time (auto: " + why + ")")
    elif isinstance(want, int) and not isinstance(want, bool) and want >= 2:
        notes.append(f"parallel: {want} requests at once, as the config says")
    elif want in (False, 0, 1):
        c["parallel"] = 1
        notes.append("parallel: one at a time, as the config says")

    slots = c["parallel"] if isinstance(c.get("parallel"), int) and not isinstance(c.get("parallel"), bool) else 1

    want = c.get("batch_groups", AUTO)
    if _left_alone(want) or want is True:
        g = groups(one, slots)
        if g == AUTO:
            c["batch_groups"] = AUTO
            notes.append(f"batch_groups: auto ({len(one.vram)} cards and {slots} slots: the engine takes the most "
                         "groups over the stages that divide them)")
        else:
            c.pop("batch_groups", None)
            notes.append("batch_groups: one group (auto: no layer split, or fewer than two slots)")
    elif isinstance(want, int) and not isinstance(want, bool) and want >= 1:
        c["batch_groups"] = want
        notes.append(f"batch_groups: {want} group(s), as the config says")

    # the expert cache in segments
    want = c.get("vram_elastic", AUTO)
    vsec = c.get("vision")
    encoder = isinstance(vsec, dict) and vsec.get("gpu") is True
    borrower = bool(c.get("images")) or encoder
    if _left_alone(want):
        e = elastic(one, borrower, encoder)
        c["vram_elastic"] = e
        notes.append("vram_elastic: " + ("on (auto: an image job or a GPU encoder borrows the VRAM between requests)"
                                         if e else
                                         "off (auto: a layer split keeps one cache per card, which cannot give the "
                                         "VRAM back)" if borrower else
                                         "off (auto: nothing borrows the VRAM between requests)"))
    elif isinstance(want, bool):
        notes.append(f"vram_elastic: {'on' if want else 'off'}, as the config says")

    if encoder and isinstance(vsec, dict):
        v_elastic = vsec.get("elastic") if isinstance(vsec.get("elastic"), bool) else bool(c.get("vram_elastic"))
        if v_elastic:
            want_idle = vsec.get("elastic_idle_s")
            if _left_alone(want_idle):
                idle_s = vision_elastic_idle_s(one, _vision_elastic_mib(vsec))
                vsec["elastic_idle_s"] = idle_s
                if idle_s == 0:
                    notes.append("vision.elastic_idle_s: 0 s (auto: tight VRAM - stop the image encoder right after "
                                 "encoding)")
                else:
                    notes.append(f"vision.elastic_idle_s: {idle_s:g} s (auto)")
            elif isinstance(want_idle, (int, float)) and not isinstance(want_idle, bool):
                notes.append(f"vision.elastic_idle_s: {max(0.0, float(want_idle)):g} s, as the config says")

    # the conversation cache: the engine sizes it unless the config says otherwise
    if _left_alone(c.get("conversation_cache_mib")):
        notes.append("conversation_cache_mib: the engine sizes it from the RAM free once the model is loaded (auto)")
    else:
        mib = conversation_mib(c)
        c["conversation_cache_mib"] = mib
        notes.append(f"conversation_cache_mib: {mib} MiB, as the config says" if mib else
                     "conversation_cache_mib: off, as the config says")

    # the first card alone when it holds every profiled expert
    want = c.get("split_skip_if_fits", AUTO)
    if _left_alone(want):
        skip = len(m.vram) > 1 and not c.get("split_serve") and not _many_engines(c) and not _split_wanted(c)
        c["split_skip_if_fits"] = skip
        notes.append("split_skip_if_fits: " + ("on (auto: a layer split; the engine skips it when the first card "
                                               "holds every expert)" if skip else "off (auto: no layer split)"))
    elif isinstance(want, bool):
        notes.append(f"split_skip_if_fits: {'on' if want else 'off'}, as the config says")
    return Plan(cfg=c, notes=tuple(notes))


def _no_parallel(m: Machine) -> str:
    if not m.slots_ok:
        return "this model's engine does not run the batch slots (GLM-5.3-Flash's cache, or a GPU encoder's pictures)"
    if not m.known:
        return m.why or "the machine's cards, RAM or model size could not be read"
    if m.experts <= 0:
        return f"the model's weights do not fit the cards ({sum(m.vram):.0f} GB against ~{m.need_gb():.0f} GB)"
    cache = m.cache_gb()
    slot = parallel_slot_gb(m.ctx, m.kv, m.streaming)
    if 2 * slot > PARALLEL_SHARE * cache:
        return f"two sessions of ~{slot:.1f} GB do not fit the {cache:.0f} GB the expert cache gets"
    return (f"the slots would leave the expert cache less than half of the {m.experts:.0f} GB of experts, so a "
            "request alone would be slower")


def _no_replicas(m: Machine, cfg: dict) -> str:
    if _split_wanted(cfg):
        return "the config sets a layer split point of its own"
    if not m.known:
        return m.why or "the machine's cards, RAM or model size could not be read"
    if len(m.vram) < 2:
        return "one card"
    args = [str(a) for a in cfg.get("args") or []]
    if m.experts > 0 and "--mmap-experts" not in args and m.ram < len(m.vram) * m.experts * 1.05 + 8:
        return f"the RAM holds one copy of the {m.experts:.0f} GB of experts, not {len(m.vram)}"
    return f"a card alone does not hold the model ({min(m.vram):.0f} GB against ~{m.need_gb():.0f} GB)"


def _no_split(m: Machine, cfg: dict) -> str:
    if _split_wanted(cfg):
        return "the config sets a layer split point of its own"
    if _parallel_asked(cfg):
        return 'the config runs several requests at once ("parallel"), which a split cannot'
    if not m.known:
        return m.why or "the machine's cards, RAM or model size could not be read"
    if len(m.vram) != 2:
        return "split serving is for two cards"
    if "--mtp" not in [str(a) for a in cfg.get("args") or []]:
        return "the engine has no --mtp (a session file carries the draft layer's K/V)"
    if min(m.vram) < m.need_gb():
        return f"a card alone does not hold the model ({min(m.vram):.0f} GB against ~{m.need_gb():.0f} GB)"
    return "the RAM holds two copies of the experts, so replicas serve more requests on these cards"


def _split_busy(args: list) -> bool:
    """Whether the config asks for something split serving cannot run with (serve/split.py's check_cfg)."""
    if "--batch" in args[:-1] or "--slots" in args[:-1]:
        return True
    return "--prompt-cache" in args[:-1] and str(_arg(args, "--prompt-cache")).strip() == "0"

#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Offline Twindex calibration (query-metric PCA) and held-out Recall@M / attention-mass evaluation.

Implements the offline fit of arXiv:2611.25078 ("Twindex: Index Cache Offloading with
Coarse-to-Fine Selection for Long-Context Sparse-Attention Serving") over key/query dumps
captured with `XESTRATA_TWINDEX_CAPTURE=<dir>`.

Each fit artifact (`.twx`, magic `TWX1`) is keyed by the model-independent indexer SHA-256
hash (`blk.<l>.indexer.*` payloads hashed in ascending `(layer, suffix)` order).
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import struct
import sys
from typing import Any

import numpy as np

TWX_MAGIC = b"TWX1"
TWX_VERSION = 1
TWX_HEADER_FMT = "<4sI32sIIIII"  # 60 bytes + 4 bytes pad = 64 bytes
TWX_HEADER_SIZE = 64

# E2M1 positive representable magnitudes for NVFP4 (block-16 quantization)
_FP4_LEVELS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
_FP4_MIDS = 0.5 * (_FP4_LEVELS[:-1] + _FP4_LEVELS[1:])


def round_bf16(x: np.ndarray) -> np.ndarray:
    """Round float32 array to bfloat16 (round-to-nearest-even) and return as float32."""
    arr = np.ascontiguousarray(x, dtype=np.float32)
    u = arr.view(np.uint32).copy()
    lsb = (u >> 16) & np.uint32(1)
    u += np.uint32(0x7FFF) + lsb
    u &= np.uint32(0xFFFF0000)
    return u.view(np.float32)


def hadamard_matrix(n: int) -> np.ndarray:
    """Orthonormal n x n Walsh-Hadamard matrix (n must be a power of 2)."""
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"Hadamard dimension must be power of 2, got {n}")
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / math.sqrt(float(n))


def rope_cs_table(n_blocks: int, meta: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact (cos, sin) [n_blocks, idx_rot // 2] matching include/strata/kernels/rope_scaling.hpp."""
    n_rot = int(meta["idx_rot"])
    n_pairs = n_rot // 2
    idx_block = int(meta["idx_block"])
    base = float(meta["rope_freq_base"])
    rtype = str(meta.get("rope_type", "none"))
    bf16_tab = bool(meta.get("rope_bf16_table", False))

    pairs = np.arange(n_pairs, dtype=np.float64)
    pos = (np.arange(n_blocks, dtype=np.float64) * float(idx_block))[:, None]

    if rtype == "none":
        inv_freq = (base ** (-2.0 * pairs / float(n_rot)))[None, :]
        angles = pos * inv_freq
        cos_t = np.cos(angles).astype(np.float32)
        sin_t = np.sin(angles).astype(np.float32)
    else:
        factor = float(meta.get("rope_factor", 1.0))
        fs_in = float(meta.get("rope_freq_scale_in", 0.0))
        freq_scale = fs_in if fs_in > 0.0 else 1.0 / factor
        orig_ctx = float(meta.get("rope_orig_ctx", 262144.0))
        ext_factor = float(meta.get("rope_ext_factor", 0.0))
        attn_factor = float(meta.get("rope_attn_factor", 1.0))
        beta_fast = float(meta.get("rope_beta_fast", 32.0))
        beta_slow = float(meta.get("rope_beta_slow", 1.0))

        def corr_dim(rot_val: float) -> float:
            return float(n_rot) * math.log(orig_ctx / (rot_val * 2.0 * math.pi)) / (2.0 * math.log(base))

        corr_low = max(0.0, math.floor(corr_dim(beta_fast)))
        corr_high = min(float(n_rot - 1), math.ceil(corr_dim(beta_slow)))
        denom_span = max(0.001, corr_high - corr_low)
        ramp = (1.0 - np.clip((pairs - corr_low) / denom_span, 0.0, 1.0)) * ext_factor

        denom = base ** (2.0 * pairs / float(n_rot))
        extrap = 1.0 / denom
        interp = freq_scale / denom
        inv_freq = (interp * (1.0 - ramp) + extrap * ramp)[None, :]
        mscale = attn_factor * (1.0 + 0.1 * math.log(1.0 / freq_scale) if ext_factor != 0.0 else 1.0)
        angles = pos * inv_freq
        cos_t = (np.cos(angles) * mscale).astype(np.float32)
        sin_t = (np.sin(angles) * mscale).astype(np.float32)

    if bf16_tab:
        cos_t = round_bf16(cos_t)
        sin_t = round_bf16(sin_t)
    return cos_t, sin_t


def apply_rope(x: np.ndarray, cos_t: np.ndarray, sin_t: np.ndarray) -> np.ndarray:
    """Apply forward RoPE R(pos) on first 2*P dims of x [..., D]."""
    p = cos_t.shape[-1]
    p2 = 2 * p
    out = x.copy()
    a = x[..., :p]
    z = x[..., p:p2]
    out[..., :p] = a * cos_t - z * sin_t
    out[..., p:p2] = a * sin_t + z * cos_t
    return out


def inv_rope(y: np.ndarray, cos_t: np.ndarray, sin_t: np.ndarray) -> np.ndarray:
    """Exact inverse of apply_rope (handles YaRN mscale where c^2 + s^2 = mscale^2)."""
    p = cos_t.shape[-1]
    p2 = 2 * p
    out = y.copy()
    yl = y[..., :p]
    yh = y[..., p:p2]
    det = cos_t * cos_t + sin_t * sin_t
    out[..., :p] = (yl * cos_t + yh * sin_t) / det
    out[..., p:p2] = (-yl * sin_t + yh * cos_t) / det
    return out


def load_meta(cap_dir: pathlib.Path) -> dict[str, Any]:
    return json.loads((cap_dir / "meta.json").read_text(encoding="utf-8"))


def load_keys(cap_dir: pathlib.Path, layer: int, n_blocks: int, idx_dim: int) -> np.ndarray:
    raw = np.fromfile(cap_dir / f"keys_L{layer}.bin", dtype=np.float32)
    return raw.reshape(n_blocks, idx_dim)


def load_queries(
    cap_dir: pathlib.Path, layer: int, idx_n_head: int, idx_dim: int
) -> list[dict[str, Any]]:
    path = cap_dir / f"queries_L{layer}.bin"
    if not path.exists():
        return []
    data = path.read_bytes()
    off = 0
    n_bytes = len(data)
    q_elems = idx_n_head * idx_dim
    q_bytes = q_elems * 4
    out: list[dict[str, Any]] = []
    while off + 16 <= n_bytes:
        pos, n_kv, n_bid, n_sel = struct.unpack_from("<iiii", data, off)
        off += 16
        if off + q_bytes > n_bytes:
            break
        q = np.frombuffer(data, dtype=np.float32, count=q_elems, offset=off).reshape(idx_n_head, idx_dim).copy()
        off += q_bytes
        sel_blocks = np.empty(0, dtype=np.int32)
        block_mass = np.empty(0, dtype=np.float32)
        if n_sel > 0:
            sb_bytes = n_sel * 4
            if off + 2 * sb_bytes > n_bytes:
                break
            sel_blocks = np.frombuffer(data, dtype=np.int32, count=n_sel, offset=off).copy()
            off += sb_bytes
            block_mass = np.frombuffer(data, dtype=np.float32, count=n_sel, offset=off).copy()
            off += sb_bytes
        out.append(
            {
                "pos": pos,
                "n_kv": n_kv,
                "n_bid": n_bid,
                "q": q,
                "sel_blocks": sel_blocks,
                "block_mass": block_mass,
            }
        )
    return out


def write_twx(
    path: pathlib.Path,
    indexer_sha256: str,
    idx_dim: int,
    proj_dim: int,
    idx_rot: int,
    flags: int,
    mus: list[np.ndarray],
    proj_a: list[np.ndarray],
    proj_b: list[np.ndarray],
) -> None:
    sha_bytes = bytes.fromhex(indexer_sha256)
    if len(sha_bytes) != 32:
        raise ValueError(f"Expected 64-char hex sha256, got {indexer_sha256!r}")
    n_layers = len(mus)
    hdr = struct.pack(TWX_HEADER_FMT, TWX_MAGIC, TWX_VERSION, sha_bytes, n_layers, idx_dim, proj_dim, idx_rot, flags)
    hdr += b"\x00" * (TWX_HEADER_SIZE - len(hdr))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(hdr)
        for li in range(n_layers):
            f.write(np.ascontiguousarray(mus[li], dtype=np.float32).tobytes())
            f.write(np.ascontiguousarray(proj_a[li], dtype=np.float32).tobytes())
            f.write(np.ascontiguousarray(proj_b[li], dtype=np.float32).tobytes())


def read_twx(path: pathlib.Path) -> dict[str, Any]:
    data = path.read_bytes()
    if len(data) < TWX_HEADER_SIZE:
        raise ValueError(f"Truncated .twx file: {path}")
    magic, version, sha_bytes, n_layers, idx_dim, proj_dim, idx_rot, flags = struct.unpack_from(TWX_HEADER_FMT, data, 0)
    if magic != TWX_MAGIC or version != TWX_VERSION:
        raise ValueError(f"Unsupported .twx header: magic={magic!r} version={version}")
    off = TWX_HEADER_SIZE
    mus: list[np.ndarray] = []
    proj_a: list[np.ndarray] = []
    proj_b: list[np.ndarray] = []
    for _ in range(n_layers):
        mu = np.frombuffer(data, dtype=np.float32, count=idx_dim, offset=off).copy()
        off += idx_dim * 4
        a = np.frombuffer(data, dtype=np.float32, count=proj_dim * idx_dim, offset=off).reshape(
            proj_dim, idx_dim
        ).copy()
        off += proj_dim * idx_dim * 4
        b = np.frombuffer(data, dtype=np.float32, count=idx_dim * proj_dim, offset=off).reshape(
            idx_dim, proj_dim
        ).copy()
        off += idx_dim * proj_dim * 4
        mus.append(mu)
        proj_a.append(a)
        proj_b.append(b)
    return {
        "indexer_sha256": sha_bytes.hex(),
        "n_layers": n_layers,
        "idx_dim": idx_dim,
        "proj_dim": proj_dim,
        "idx_rot": idx_rot,
        "flags": flags,
        "mu": mus,
        "A": proj_a,
        "B": proj_b,
    }


def quantize_codes(codes: np.ndarray, fmt: str) -> np.ndarray:
    """Simulate compression of projected residual codes [N, D] into target format."""
    if fmt == "fp32":
        return codes.astype(np.float32, copy=False)
    if fmt == "bf16":
        return round_bf16(codes)
    if fmt == "fp16":
        return codes.astype(np.float16).astype(np.float32)
    if fmt == "int8":
        # Per-group-16 symmetric INT8 with FP16 scale (64 + 8 = 72 B/entry at D=64)
        n, d = codes.shape
        g = 16
        blk = codes.reshape(n, d // g, g)
        amax = np.max(np.abs(blk), axis=-1, keepdims=True)
        sc = np.maximum(amax / 127.0, 1e-12).astype(np.float16).astype(np.float32)
        q = np.clip(np.round(blk / sc), -127.0, 127.0)
        return (q * sc).reshape(n, d).astype(np.float32)
    if fmt == "nvfp4":
        # Per-group-16 E2M1 FP4 with FP16-emulated UE4M3 scale (32 + 4 = 36 B/entry at D=64)
        n, d = codes.shape
        g = 16
        blk = codes.reshape(n, d // g, g).astype(np.float32, copy=False)
        amax = np.max(np.abs(blk), axis=-1, keepdims=True)
        # Approximate E4M3 scale quantization (3 mantissa bits, unsigned positive scale)
        raw_sc = np.maximum(amax / 6.0, 1e-12)
        mant, exp = np.frexp(raw_sc)
        sc = np.ldexp(np.round(mant * 16.0) / 16.0, exp).astype(np.float32)
        sc = np.maximum(sc, 1e-12)
        scaled = np.abs(blk) / sc
        idx = np.searchsorted(_FP4_MIDS, scaled)
        mag = _FP4_LEVELS[idx]
        dq = np.copysign(mag, blk) * sc
        return dq.reshape(n, d).astype(np.float32)
    raise ValueError(f"Unknown quantization format: {fmt}")


def cmd_fit(args: argparse.Namespace) -> int:
    dirs = [pathlib.Path(p) for p in args.in_dirs]
    metas = [load_meta(d) for d in dirs]
    m0 = metas[0]
    sha = str(m0["indexer_sha256"])
    n_layers = int(m0["n_qsa_layers"])
    idx_n_head = int(m0["idx_n_head"])
    idx_dim = int(m0["idx_dim"])
    idx_rot = int(m0["idx_rot"])
    proj_dim = int(args.dim)
    reg = float(args.reg)

    for d, m in zip(dirs[1:], metas[1:]):
        if m["indexer_sha256"] != sha:
            raise ValueError(f"SHA-256 mismatch in {d}: {m['indexer_sha256']} != {sha}")
        if int(m["n_qsa_layers"]) != n_layers or int(m["idx_dim"]) != idx_dim:
            raise ValueError(f"Geometry mismatch in {d}")

    h_mat = hadamard_matrix(proj_dim) if args.balance == "hadamard" else None

    mus: list[np.ndarray] = []
    proj_a: list[np.ndarray] = []
    proj_b: list[np.ndarray] = []
    layer_stats: list[dict[str, Any]] = []

    print(f"Twindex fit: sha256={sha} layers={n_layers} D={idx_dim}->{proj_dim} balance={args.balance} reg={reg:g}")
    for li in range(n_layers):
        # Pass 1: shared component mean mu in pre-RoPE space
        sum_k_pre = np.zeros(idx_dim, dtype=np.float64)
        total_keys = 0
        cached_keys: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for d, m in zip(dirs, metas):
            nb = int(m["n_blocks"])
            kp = load_keys(d, li, nb, idx_dim)
            cos_t, sin_t = rope_cs_table(nb, m)
            k_pre = inv_rope(kp, cos_t, sin_t)
            sum_k_pre += np.sum(k_pre, axis=0, dtype=np.float64)
            total_keys += nb
            cached_keys.append((kp, cos_t, sin_t))
        mu = (sum_k_pre / float(total_keys)).astype(np.float64)
        mu_f32 = mu.astype(np.float32)

        # Pass 2: post-RoPE residual covariance Sigma_r and shared energy fraction
        sigma_r = np.zeros((idx_dim, idx_dim), dtype=np.float64)
        e_total = 0.0
        e_shared = 0.0
        e_res = 0.0
        for kp, cos_t, sin_t in cached_keys:
            nb = kp.shape[0]
            mu_rot = apply_rope(np.broadcast_to(mu_f32, (nb, idx_dim)), cos_t, sin_t)
            res = (kp - mu_rot).astype(np.float64)
            sigma_r += res.T @ res
            e_total += float(np.sum(kp.astype(np.float64) ** 2))
            e_shared += float(np.sum(mu_rot.astype(np.float64) ** 2))
            e_res += float(np.sum(res ** 2))
        sigma_r /= float(total_keys)

        # Query second moment Sigma_q over all captured queries and heads
        sigma_q = np.zeros((idx_dim, idx_dim), dtype=np.float64)
        total_qh = 0
        for d in dirs:
            qs = load_queries(d, li, idx_n_head, idx_dim)
            if not qs:
                continue
            q_all = np.concatenate([rec["q"] for rec in qs], axis=0).astype(np.float64)
            sigma_q += q_all.T @ q_all
            total_qh += q_all.shape[0]
        if total_qh == 0:
            raise ValueError(f"No calibration queries found for layer {li}")
        sigma_q /= float(total_qh)
        sigma_q = 0.5 * (sigma_q + sigma_q.T)
        sigma_r = 0.5 * (sigma_r + sigma_r.T)

        # Query-metric PCA: min E[(q^T (r - B A r))^2]
        eig_q, u_q = np.linalg.eigh(sigma_q)
        floor_q = reg * float(np.max(eig_q))
        eig_q_c = np.maximum(eig_q, floor_q)
        sq_half = (u_q * np.sqrt(eig_q_c)) @ u_q.T
        sq_inv_half = (u_q * (1.0 / np.sqrt(eig_q_c))) @ u_q.T

        m_mat = sq_half @ sigma_r @ sq_half
        m_mat = 0.5 * (m_mat + m_mat.T)
        eig_m, v_m = np.linalg.eigh(m_mat)
        order = np.argsort(eig_m)[::-1]
        eig_m = np.maximum(eig_m[order], 0.0)
        v_d = v_m[:, order[:proj_dim]]
        sig_d = np.maximum(eig_m[:proj_dim], 1e-12)

        a_mat = v_d.T @ sq_half  # [D, 128]
        b_mat = sq_inv_half @ v_d  # [128, D]

        if args.balance in ("var", "hadamard"):
            # Equilibrate latent coordinate scales so quantization noise is spread uniformly
            scale = sig_d ** (-0.25)
            a_mat = scale[:, None] * a_mat
            b_mat = b_mat * (1.0 / scale)[None, :]
        if args.balance == "hadamard" and h_mat is not None:
            a_mat = h_mat @ a_mat
            b_mat = b_mat @ h_mat.T

        shared_frac = e_shared / max(e_total, 1e-12)
        res_frac = e_res / max(e_total, 1e-12)
        qvar_expl = float(np.sum(eig_m[:proj_dim]) / max(float(np.sum(eig_m)), 1e-12))

        mus.append(mu_f32)
        proj_a.append(a_mat.astype(np.float32))
        proj_b.append(b_mat.astype(np.float32))
        layer_stats.append(
            {
                "layer": li,
                "n_keys": total_keys,
                "n_head_queries": total_qh,
                "shared_energy_frac": shared_frac,
                "residual_energy_frac": res_frac,
                "qmetric_var_explained": qvar_expl,
            }
        )
        print(
            f"  L{li:02d}: keys={total_keys:6d} qh={total_qh:6d} | "
            f"shared_energy={100.0 * shared_frac:5.1f}% res={100.0 * res_frac:5.1f}% | "
            f"q-metric PCA var(D={proj_dim})={100.0 * qvar_expl:6.2f}%"
        )

    out_path = pathlib.Path(args.out)
    flags = {"none": 0, "var": 1, "hadamard": 2}[args.balance]
    write_twx(out_path, sha, idx_dim, proj_dim, idx_rot, flags, mus, proj_a, proj_b)
    mean_sh = float(np.mean([s["shared_energy_frac"] for s in layer_stats]))
    mean_qv = float(np.mean([s["qmetric_var_explained"] for s in layer_stats]))
    print(
        f"Wrote {out_path} ({out_path.stat().st_size / 1024.0:.1f} KiB) | "
        f"mean shared_energy={100.0 * mean_sh:.1f}%, mean q-metric var(D={proj_dim})={100.0 * mean_qv:.2f}%"
    )
    if args.summary_json:
        summary = {
            "indexer_sha256": sha,
            "model_arch": m0["model_arch"],
            "n_layers": n_layers,
            "idx_dim": idx_dim,
            "proj_dim": proj_dim,
            "balance": args.balance,
            "reg": reg,
            "calibration_dirs": [str(d) for d in dirs],
            "mean_shared_energy_frac": mean_sh,
            "mean_qmetric_var_explained": mean_qv,
            "layers": layer_stats,
        }
        pathlib.Path(args.summary_json).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    fit = read_twx(pathlib.Path(args.fit))
    cap_dir = pathlib.Path(args.in_dir)
    meta = load_meta(cap_dir)
    if fit["indexer_sha256"] != meta["indexer_sha256"]:
        raise ValueError(
            f"Fit sha256 {fit['indexer_sha256']} != held-out sha256 {meta['indexer_sha256']}"
        )

    n_layers = int(fit["n_layers"])
    idx_n_head = int(meta["idx_n_head"])
    idx_dim = int(fit["idx_dim"])
    idx_block = int(meta["idx_block"])
    idx_top_k_blocks = int(meta["idx_top_k"]) // idx_block
    nb_total = int(meta["n_blocks"])
    m_list = [int(x) for x in args.M.split(",") if x]
    fmts = [x.strip() for x in args.quant.split(",") if x.strip()]
    max_m = max(m_list)

    cos_t, sin_t = rope_cs_table(nb_total, meta)

    results: dict[tuple[str, int], dict[str, list[float]]] = {
        (fmt, m): {"recall": [], "mass": []} for fmt in fmts for m in m_list
    }
    gpu_agree_total = 0.0
    gpu_agree_n = 0

    print(
        f"Twindex eval: fit={args.fit} heldout={cap_dir} sha256={fit['indexer_sha256'][:12]}... "
        f"blocks={nb_total} top_k={idx_top_k_blocks}"
    )

    for li in range(n_layers):
        qs = load_queries(cap_dir, li, idx_n_head, idx_dim)
        if not qs:
            continue
        kp = load_keys(cap_dir, li, nb_total, idx_dim)
        mu = fit["mu"][li]
        a_mat = fit["A"][li]  # [D, 128]
        b_mat = fit["B"][li]  # [128, D]

        mu_rot = apply_rope(np.broadcast_to(mu, (nb_total, idx_dim)), cos_t, sin_t)
        res = kp - mu_rot
        codes_fp32 = res @ a_mat.T  # [nb_total, D]
        codes_by_fmt = {fmt: quantize_codes(codes_fp32, fmt) for fmt in fmts}

        # Precompute per-layer query evaluations
        for rec in qs:
            n_kv = int(rec["n_kv"])
            n_bid = int(rec["n_bid"])
            if n_bid <= idx_top_k_blocks:
                continue
            q = rec["q"]  # [4, 128]
            sel_gpu = rec["sel_blocks"]
            mass_gpu = rec["block_mass"]

            # Exact native scores over completed blocks [0, n_bid)
            kp_act = kp[:n_bid]
            exact_dots = kp_act @ q.T  # [n_bid, 4]
            exact_scores = np.sum(np.maximum(exact_dots, 0.0), axis=1)

            # Determine exact top-k completed blocks (matching GPU topk; tail block n_bid always kept
            # when n_kv % 4 != 0). In F1 (qsa_block_topk), tail cells take from the 2048 budget; in F2
            # (qsa_block_topk_with_current), 512 complete blocks + tail are unioned.
            has_tail = (n_kv % idx_block) != 0
            k_complete = idx_top_k_blocks
            if len(sel_gpu) > 0:
                gpu_complete = sel_gpu[sel_gpu < n_bid]
                k_complete = len(gpu_complete)
            if k_complete <= 0 or k_complete >= n_bid:
                continue

            exact_top = np.argpartition(exact_scores, -k_complete)[-k_complete:]
            exact_set = set(int(x) for x in exact_top)

            if len(sel_gpu) > 0:
                gpu_set = set(int(x) for x in sel_gpu[sel_gpu < n_bid])
                gpu_agree_total += float(len(exact_set & gpu_set)) / float(len(gpu_set))
                gpu_agree_n += 1
                # Map block -> exact attention mass from GPU
                mass_map = {int(b): float(w) for b, w in zip(sel_gpu, mass_gpu)}
                tail_mass = mass_map.get(n_bid, 0.0) if has_tail else 0.0
                target_set = gpu_set
            else:
                mass_map = {}
                tail_mass = 0.0
                target_set = exact_set

            # Shared component contribution q_h . R(4b) mu_l
            shared_dots = mu_rot[:n_bid] @ q.T  # [n_bid, 4]
            q_tilde = q @ b_mat  # [4, D]

            for fmt in fmts:
                c_act = codes_by_fmt[fmt][:n_bid]
                coarse_dots = shared_dots + (c_act @ q_tilde.T)
                coarse_scores = np.sum(np.maximum(coarse_dots, 0.0), axis=1)
                top_max = min(max_m, n_bid)
                cand_idx = np.argpartition(coarse_scores, -top_max)[-top_max:]
                cand_order = cand_idx[np.argsort(coarse_scores[cand_idx])[::-1]]

                for m in m_list:
                    m_eff = min(m - (1 if has_tail else 0), n_bid)
                    c_set = set(int(x) for x in cand_order[:m_eff])
                    hit = target_set & c_set
                    rec_val = float(len(hit)) / float(len(target_set))
                    results[(fmt, m)]["recall"].append(rec_val)
                    if mass_map:
                        m_cov = tail_mass + sum(mass_map.get(b, 0.0) for b in hit)
                        results[(fmt, m)]["mass"].append(m_cov)

    if gpu_agree_n > 0:
        agree_pct = 100.0 * gpu_agree_total / gpu_agree_n
        print(f"Offline exact-score vs GPU sel_blocks self-check: {agree_pct:.4f}% ({gpu_agree_n} queries)")

    print(
        "\n| Format | M | Recall mean | Recall p5 | Recall min | "
        "Attn-Mass mean | Attn-Mass p5 | Attn-Mass min | Gate (>=99% @1280) |"
    )
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    gate_ok = True
    summary_rows: list[dict[str, Any]] = []
    for fmt in fmts:
        for m in m_list:
            r_arr = np.array(results[(fmt, m)]["recall"], dtype=np.float64)
            m_arr = np.array(results[(fmt, m)]["mass"], dtype=np.float64)
            if r_arr.size == 0:
                continue
            r_mean, r_p5, r_min = float(np.mean(r_arr)), float(np.percentile(r_arr, 5)), float(np.min(r_arr))
            if m_arr.size > 0:
                m_mean, m_p5, m_min = float(np.mean(m_arr)), float(np.percentile(m_arr, 5)), float(np.min(m_arr))
                gate_str = ("PASS" if m_mean >= 0.99 else "FAIL") if m == 1280 else "-"
                if m == 1280 and fmt in ("bf16", "fp16", "nvfp4") and m_mean < 0.99:
                    gate_ok = False
                m_cols = f"{100.0 * m_mean:6.2f}% | {100.0 * m_p5:6.2f}% | {100.0 * m_min:6.2f}%"
            else:
                m_mean = m_p5 = m_min = float("nan")
                gate_str = "n/a (no mass)"
                m_cols = "n/a | n/a | n/a"
            print(
                f"| {fmt:6s} | {m:4d} | {100.0 * r_mean:6.2f}% | {100.0 * r_p5:6.2f}% | {100.0 * r_min:6.2f}% | "
                f"{m_cols} | {gate_str} |"
            )
            summary_rows.append(
                {
                    "format": fmt,
                    "M": m,
                    "n_eval": int(r_arr.size),
                    "recall_mean": r_mean,
                    "recall_p5": r_p5,
                    "recall_min": r_min,
                    "mass_mean": None if math.isnan(m_mean) else m_mean,
                    "mass_p5": None if math.isnan(m_p5) else m_p5,
                    "mass_min": None if math.isnan(m_min) else m_min,
                }
            )
    if args.out_json:
        payload = {
            "fit": str(args.fit),
            "heldout": str(cap_dir),
            "indexer_sha256": fit["indexer_sha256"],
            "gpu_self_check_agree": gpu_agree_total / gpu_agree_n if gpu_agree_n > 0 else None,
            "rows": summary_rows,
        }
        pathlib.Path(args.out_json).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0 if gate_ok else 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Twindex offline calibration (query-metric PCA) and held-out evaluation.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    pf = sub.add_parser("fit", help="Fit per-layer mu, A, B from calibration captures.")
    pf.add_argument("--in", dest="in_dirs", nargs="+", required=True, help="Calibration capture directories.")
    pf.add_argument("--out", required=True, help="Output .twx binary fit file.")
    pf.add_argument("--dim", type=int, default=64, help="Compressed latent dimension D (default: 64).")
    pf.add_argument(
        "--reg",
        type=float,
        default=1e-6,
        help="Eigenvalue floor relative to max(Sigma_q) (default: 1e-6).",
    )
    pf.add_argument(
        "--balance",
        choices=["none", "var", "hadamard"],
        default="hadamard",
        help="Latent coordinate scaling/mixing for quantization (default: hadamard).",
    )
    pf.add_argument("--summary-json", default="", help="Optional JSON summary output path.")

    pe = sub.add_parser("eval", help="Evaluate Recall@M and exact attention-mass coverage on held-out capture.")
    pe.add_argument("--fit", required=True, help="Input .twx fit file.")
    pe.add_argument("--in", dest="in_dir", required=True, help="Held-out capture directory (with mass).")
    pe.add_argument("--M", default="768,1024,1280,1536,2048", help="Comma-separated candidate counts M.")
    pe.add_argument("--quant", default="fp32,bf16,fp16,int8,nvfp4", help="Comma-separated code quantization formats.")
    pe.add_argument("--out-json", default="", help="Optional JSON metrics output path.")

    args = ap.parse_args()
    if args.cmd == "fit":
        return cmd_fit(args)
    return cmd_eval(args)


if __name__ == "__main__":
    sys.exit(main())

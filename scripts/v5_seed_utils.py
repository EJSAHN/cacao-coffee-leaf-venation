#!/usr/bin/env python3
"""
v5_seed_utils.py — Deterministic SHA-256 seed derivation & OS-agnostic path resolution (Revision v5).
Zero built-in Python hash() calls; bit-identical across PYTHONHASHSEED values and OS platforms.
"""
from __future__ import annotations

import csv
import hashlib
import os
from pathlib import Path

BASE_SEED_V4 = "DVT_V4_JRSI_20261211"
BASE_SEED_V5 = "DVT_V5_JRSI_20261211"


def stable_seed(*parts) -> int:
    """Derive a deterministic 32-bit unsigned integer seed from arbitrary parts via SHA-256."""
    h = hashlib.sha256()
    for p in parts:
        h.update(str(p).encode("utf-8"))
        h.update(b"|")
    return int.from_bytes(h.digest()[:4], "big")


class SeedLogger:
    def __init__(self, script_name: str, base_seed: str = BASE_SEED_V5):
        self.script_name = script_name
        self.base_seed = base_seed
        self.rows: list[dict] = []

    def derive(self, purpose: str, *parts) -> int:
        s = stable_seed(self.base_seed, self.script_name, purpose, *parts)
        self.rows.append({
            "script": self.script_name,
            "purpose": purpose,
            "key": "|".join(str(p) for p in parts),
            "seed_uint32": s,
        })
        return s

    def save(self, out_csv: Path) -> None:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["script", "purpose", "key", "seed_uint32"])
            w.writeheader()
            w.writerows(self.rows)


def resolve_graph_root(proj_root: Path, cli_arg: str | None = None) -> Path | None:
    cands = []
    if cli_arg:
        cands.append(Path(cli_arg))
    for ev in ("VASCULAR_TWIN_GRAPH_ROOT", "DVT_GRAPH_ROOT"):
        val = os.environ.get(ev, "").strip()
        if val:
            cands.append(Path(val))
    cands += [
        proj_root / "data" / "vascular_twins" / "graphs",
        proj_root / "data" / "vascular_graphs_npz",
        proj_root / "data" / "graphs",
        proj_root / "graphs_npz",
    ]
    for c in cands:
        if c.exists() and len(list(c.glob("*.npz"))) >= 706:
            return c.resolve()
    return None


def resolve_raw_root(cli_arg: str | None = None) -> Path | None:
    if cli_arg:
        p = Path(cli_arg)
        return p.resolve() if p.exists() and p.is_dir() else None
    for ev in ("VASCULAR_TWIN_RAW_ROOT", "DVT_RAW_ROOT"):
        val = os.environ.get(ev, "").strip()
        if val:
            p = Path(val)
            if p.exists() and p.is_dir():
                return p.resolve()
    return None

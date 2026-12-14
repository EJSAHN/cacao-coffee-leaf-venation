#!/usr/bin/env python3
"""
run_all.py — Tier-separated reproducibility entrypoint for cacao-coffee-leaf-venation.

Modes:
  --tier table     (Default, offline): Replays provenance verification, multigraph Robin solver
                   unit tests, Section S4 exploratory contrasts, statistical consolidation +
                   33-sheet Supplementary_Data_S1.xlsx, Figures 2-7 & Figure S1 regeneration,
                   and tests/test_pipeline.py. Never modifies frozen config or provenance files.
  --tier graph     Requires 706 .npz multigraph files (--graph-root); exits code 5 if absent.
  --tier full_raw  Requires raw photographs (--raw-root) and 706 .npz files (--graph-root);
                   exits code 5 if absent.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))
from v5_seed_utils import resolve_graph_root, resolve_raw_root


def run_step(rel_script: str, extra_args: list[str] | None = None):
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    cmd = [sys.executable, "-B", str(ROOT / rel_script)] + (extra_args or [])
    print(f"\n>>> RUNNING: {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, env=env, check=False)
    if res.returncode != 0:
        print(f"ERROR: {rel_script} exited with code {res.returncode}", file=sys.stderr)
        sys.exit(res.returncode)


def run_table_tier():
    run_step("scripts/v5_hydraulics_core.py")
    run_step("scripts/v5_2_04b_exploratory_contrasts.py")
    run_step("scripts/v5_04_stats_claims_and_xlsx.py")
    run_step("scripts/v5_05_generate_v5_figures.py", ["--skip-raw-fig1"])
    run_step("scripts/v5_2_05b_generate_si_fig_s1.py")
    run_step("tests/test_pipeline.py")


def main():
    ap = argparse.ArgumentParser(description="Tier-separated reproducibility runner.")
    ap.add_argument("--tier", choices=["table", "graph", "full_raw"], default="table")
    ap.add_argument("--graph-root", default=None)
    ap.add_argument("--raw-root", default=None)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    verify_args = ["--mode", "verify", "--tier", args.tier]
    if args.graph_root:
        verify_args += ["--graph-root", args.graph_root]
    if args.raw_root:
        verify_args += ["--raw-root", args.raw_root]
    run_step("scripts/v5_00_init_provenance.py", verify_args)

    if args.tier == "table":
        run_table_tier()
        print("\n=== TABLE-TIER REPLAY & SCIENTIFIC TESTS COMPLETE ===", flush=True)
        return

    graph_root = resolve_graph_root(ROOT.parent, args.graph_root)
    if graph_root is None or len(list(graph_root.glob("*.npz"))) != 706:
        print("NOT_RUN_MISSING_INPUT: --tier graph / full_raw requires 706 .npz graphs (--graph-root).", file=sys.stderr)
        sys.exit(5)

    if args.tier == "graph":
        run_step("scripts/v4_02_multigraph_hydraulics_and_damage.py", ["--graph-root", str(graph_root), "--workers", str(args.workers)])
        run_step("scripts/v4_03_counterfactuals_bypass_exposure_and_finite_cut.py", ["--graph-root", str(graph_root), "--workers", str(args.workers)])
        run_step("scripts/v5_03_near_severing_and_stratum_controls.py", ["--graph-root", str(graph_root), "--workers", str(args.workers)])
        run_table_tier()
        print("\n=== GRAPH-TIER REPLAY COMPLETE ===", flush=True)
        return

    raw_root = resolve_raw_root(args.raw_root)
    if raw_root is None:
        print("NOT_RUN_MISSING_INPUT: --tier full_raw requires --raw-root pointing to raw leaf images.", file=sys.stderr)
        sys.exit(5)

    run_step("scripts/v4_01_observability_h1_areole_and_de.py", ["--raw-root", str(raw_root), "--graph-root", str(graph_root), "--workers", str(args.workers)])
    run_step("scripts/v4_02_multigraph_hydraulics_and_damage.py", ["--graph-root", str(graph_root), "--workers", str(args.workers)])
    run_step("scripts/v4_03_counterfactuals_bypass_exposure_and_finite_cut.py", ["--graph-root", str(graph_root), "--workers", str(args.workers)])
    run_step("scripts/v5_03_near_severing_and_stratum_controls.py", ["--graph-root", str(graph_root), "--workers", str(args.workers)])
    run_table_tier()
    print("\n=== FULL RAW-TIER REPLAY COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()

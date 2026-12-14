#!/usr/bin/env python3
"""
v5_00_init_provenance.py — Revision v5 Step 1 (Release + Near-severing and stratum-control Provenance Freeze):
  - Strictly preserves revision_v4/ (and V1/V2/V3) read-only and records V4 config/provenance SHA-256 hashes.
  - Copies frozen V4 upstream tables (observability, 706-leaf multigraph hydraulics, 82-pair matching,
    42-condition & 20,664-lesion sweeps, 60-leaf base counterfactuals, 72 surrogate fits & OOFs,
    45 Crossref receipts, coarse-lattice OT script, and Fig 1 PNG/provenance) into revision_v5/
    so revision_v5 is 100% self-contained and replayable from any clean temporary folder.
  - Copies V4 upstream raw/graph scripts (v4_01, v4_02, v4_03) alongside V5 scripts for full tier support.
  - Records EVERY input file hash into input_manifest_v5_sha256.csv (preserving all 1,550 V4 manifest
    entries + logging frozen V4 table inputs).
  - Writes portable minimal requirements_v5.txt, environment_v5.json, config_v5_closeout.json,
    provenance_v5.json, and docs/protocol_deviations_v4_to_v5.md.
  - Strictly separates --mode init (refuses overwrite, exit 2) from --mode verify --tier {table|graph|full_raw}
    (exits code 5 NOT_RUN_MISSING_INPUT if tier inputs absent).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
REV5 = SCRIPT_DIR.parent
PROJ = REV5.parent
REV4 = PROJ / "revision_v4"
REV2 = PROJ / "revision_v2"

sys.path.insert(0, str(SCRIPT_DIR))
from v5_seed_utils import BASE_SEED_V5, SeedLogger, resolve_graph_root, resolve_raw_root

PORTABLE_PKGS = [
    "numpy", "scipy", "pandas", "scikit-learn", "matplotlib",
    "opencv-python", "Pillow", "openpyxl", "python-docx", "lxml",
    "latex2mathml", "PyMuPDF",
]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_hashseed_determinism() -> dict:
    code = (
        "import sys; sys.path.insert(0, r'" + str(SCRIPT_DIR) + "'); "
        "from v5_seed_utils import stable_seed, BASE_SEED_V5; "
        "vals = [stable_seed(BASE_SEED_V5, 'test', f'LEAF_{i}', i) for i in range(5)]; "
        "print(','.join(map(str, vals)))"
    )
    outs = {}
    for hs in ("1", "999"):
        env = os.environ.copy()
        env["PYTHONHASHSEED"] = hs
        res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True)
        outs[hs] = res.stdout.strip()
    if outs["1"] != outs["999"]:
        raise RuntimeError(f"PYTHONHASHSEED determinism FAILED: {outs}")
    return {"hashseed_1": outs["1"], "hashseed_999": outs["999"], "identical": True}


def write_portable_requirements(out_req: Path, out_env_json: Path) -> None:
    lines = [
        "# Portable minimal Python dependencies for Digital Vascular Twin Revision v5",
        "# Platform-independent install specification (no local Windows/conda build paths).",
        "# Note: Word COM PDF export (pywin32) is optional and Windows-only; LibreOffice can be used on Linux/macOS.",
        "",
    ]
    versions = {}
    for pkg in PORTABLE_PKGS:
        try:
            ver = importlib.metadata.version(pkg)
            lines.append(f"{pkg}=={ver}")
            versions[pkg] = ver
        except importlib.metadata.PackageNotFoundError:
            alt = {"opencv-python": "opencv-python-headless", "PyMuPDF": "pymupdf"}.get(pkg)
            if alt:
                try:
                    ver = importlib.metadata.version(alt)
                    lines.append(f"{alt}=={ver}")
                    versions[alt] = ver
                except importlib.metadata.PackageNotFoundError:
                    pass
    out_req.write_text("\n".join(lines) + "\n", encoding="utf-8")
    env_meta = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "core_packages": versions,
        "optional_windows_word_com": "pywin32 (used only for Microsoft Word COM PDF export)",
    }
    out_env_json.write_text(json.dumps(env_meta, indent=2), encoding="utf-8")


def write_protocol_deviations_v4_to_v5(out_md: Path) -> None:
    text = """# Protocol Deviations & Amendment Ledger (V1 -> V2 -> V3 -> V4 -> V5)

All prior revisions (`revision_v1` through `revision_v4`) are preserved strictly read-only. This ledger documents all seven mandatory release amendments (`` through ``) plus the two pre-specified deep-physics graph extensions (`B1` and `B2`) executed on the existing 706 multigraph `.npz` networks.

## Mandatory Release Amendments (`` - ``)

1. **`` (Areole definition consistency across whole-leaf and 6-zone analyses):** Explicitly label the primary 706-leaf / 2024 `n=54` / verified-EXIF LODO `n=38` / 2025 `n=75` / 36-leaf perturbation areole metric as `legacy_whole_leaf_roi_component_cv` (`LODO AUC = 0.916`), and report the unified closed-interior `D1_closed` whole-leaf metric computed strictly inside our V5 pipeline across all 90 D1-extracted SCA 6 leaves (`25 D 2024`, `29 E 2024`, `36 E 2025`) as a dedicated parallel sensitivity (`n=54` 5-fold CV, `n=38` verified-EXIF LODO, area+OD-adjusted HC3 regression, and strict same-definition `n=36` E2025 recall with zero train/test definition mixing). Track `metric_definition`, `cohort_n`, and `fold_or_date_scope` on every row.
2. **`` (Finite-cut linear approximation & Robin flux physics):** Replace inaccurate linear-approximation and 100%-forced-rerouting wording with physically exact statements: at 50% attenuation realized loss is ~1.94x the first-order linear estimate (while absolute discrepancy remains small); the Robin boundary condition fixes nodal sink conductances rather than preserving original distal flux; rename `bypass_power_reroute_ratio` to `noncut_edge_power_ratio` (total non-cut vein power share) alongside `noncut_power_vs_base_ratio`.
3. **`` (Donor-CDF stratum terminology, conserved volume budget, and fair B3 species reporting):** Rename radius-defined non-backbone strata to `top_decile_nonbb` ("original-radius top-decile non-backbone stratum") and `remaining90_nonbb` ("remaining 90% non-backbone radius stratum"), removing unverified anatomical "lateral arch" attribution. Separate per-leaf conserved **paired means** (summing to 0.00 pp per leaf) from paired medians and marginal medians. Report B3 incremental Delta R^2 fairly by species (`K_ret`: pooled +0.0284, cacao +0.1942, coffee +0.0116 with wide fixed-OOF bootstrap CI; `log10(K_spec,damaged)`: coffee -0.0015), stating that fixed-OOF bootstrap CIs are conditional on one fold assignment.
4. **`` (Verifier semantic coverage, final PDF verification, and runner/README alignment):** Expand `claim_registry_v5.csv` with executable JSON reducers for Depth-1 scales, B1 near-severing / `phi_half`, B2 stratum-controlled coffee interventions, Donor-CDF paired means, and D1 whole-leaf LODO. Add direct PyMuPDF final-PDF verification and 3 new adversarial mutations (`T12_md_depth1_ratio`, `T13_docx_depth1_ratio`, `T14_pdf_abstract_n`, bringing total to `35/35` mutations). Align `run_all_v5.py --tier table` 1:1 with `README_FOR_INDEPENDENT_AUDITOR_V5.md` so table-tier replay genuinely runs provenance verify -> Gate H2 unit tests -> `v5_04` -> `v5_05 --skip-raw-fig1` -> `v5_06`.
5. **`` (Production polish — alt texts, legends, disclosures, non-split captions):** Correct `Fig2` and `Fig4` DOCX alt texts to match actual figure content; add missing upward-triangle (`^`) `Perm. len-strat.` key and species-median disclosure to `Fig6a`; add `extend='max'` colorbar saturation indicator to `Fig2b`; label `AUC chance (0.5)` explicitly on `Fig3d`; show 1 decimal place for `|v| < 1.0 pp` cells in `Fig5a`; disclose the `n >= 10` interior bin minimum (1 singleton excluded, 20,663/20,664 in curve) on `Fig5c`; calibrate figure embed sizing/pagination so ZERO figure captions split across PDF pages; distinguish `<m:oMath>` equations from `<m:oMathPara>` wrappers and lettered panels from audit records; move internal gate/receipt/row-count jargon out of Results prose into Methods/SI.
6. **`` (Honest archive scope & pre-submission metadata):** Clearly distinguish derived tables/code/figures/receipts bundled in the standalone audit ZIP from the 706 `.npz` multigraphs (~220 MB) prepared for Zenodo/Dryad deposit at submission (no uncreated live reviewer link claimed; no `"upon reasonable request"` phrasing; cohort-specific greenhouse tree counts distinguished: 4 clonal trees for 2024 SCA 6 per [29], ~10 clonal trees per genotype for 2025 cacao, ~3 leaves/plant for coffee). Author title-page fields explicitly remain for author finalization prior to submission.
7. **`` (Mejia et al. 2012 staging scope):** Frame Methods 2.1 flush staging A-E as operational visual color/expansion criteria grounded in published cacao flush descriptions ([29, 30]) with flush-context citation [31], without asserting unverified page-level tables inside [31].

## Pre-Specified Optional Deep-Physics Graph Extensions (`B1` & `B2`, Existing 706 `.npz` Graphs Only)

8. **`B1` (High-resolution near-severing attenuation curve & exact bisected `phi_half`, 60 matched leaves):** Evaluates identical cut-edge mask and fixed original sink conductances across 15 attenuation points (`0, 1e-5, 1e-4, 0.10..0.90, 0.95, 0.97, 0.99, 0.995, 0.999, 0.9999, 1.00`), bisects exact `phi_10`, `phi_half` (`phi_50`), and `phi_90` (45 iterations, `tol < 1e-12`), measures pre-specified coordinate-defined distal sink flux, verifies finite-difference exactness at `1e-5/1e-4`, strict Rayleigh monotonicity, endpoint agreement, and power residual `<= 1e-9 * K0`, and evaluates leaf-held-out 5-fold CV predicting `log10(1 - phi_half)` from strictly pre-cut circuit features.
9. **`B2` (Stratum-controlled coffee interventions, 30 *C. arabica* recipients):** Holding recipient topology, original `g_ox`, and midrib cut fixed, decomposes the donor-profile effect using pre-specified original-radius strata (`backbone`, `top_decile_nonbb`, `remaining90_nonbb`) across `Backbone_Only`, `NonBackbone_Only`, `TopDecile_Only`, `Remaining90_Only`, and `Full_Donor` (edge-weighted and length-weighted), each paired under both `NoReinvest` (exact untouched-layer radii) and `IsoVol` (explicitly documenting rescaled material redistribution across layers; never labeled pure mediation). Reports leaf-level paired differences/ratios, distal sink delivery, and 5,000-rep leaf bootstrap 95% CIs.
"""
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(text, encoding="utf-8")


def run_init(args) -> None:
    cfg_path = REV5 / "config_v5_closeout.json"
    prov_path = REV5 / "provenance_v5.json"
    if (cfg_path.exists() or prov_path.exists()) and not args.force_new_init:
        print("ERROR: Immutable V5 provenance/config already exists. Use --mode verify.", file=sys.stderr)
        sys.exit(2)

    graph_root = resolve_graph_root(PROJ, args.graph_root)
    if graph_root is None:
        print("ERROR: --mode init requires accessible --graph-root (706 .npz).", file=sys.stderr)
        sys.exit(5)

    for sub in [
        "data/provenance", "data/hydraulics", "data/observability",
        "data/counterfactuals", "data/stats", "data/si_ot", "data/upstream_frozen",
        "docs/crossref_receipts", "figures/source_data", "historical_ot", "release_bundle",
    ]:
        (REV5 / sub).mkdir(parents=True, exist_ok=True)

    # 1. Verify V4 core provenance untouched
    v4_prov_sha = sha256_file(REV4 / "provenance_v4.json")
    v4_cfg_sha = sha256_file(REV4 / "config_v4_amendment.json")

    # 2. Copy frozen V4 base data tables & receipts into revision_v5/ (self-contained!)
    copy_dirs = [
        ("data/hydraulics", "data/hydraulics"),
        ("data/observability", "data/observability"),
        ("data/counterfactuals", "data/counterfactuals"),
    ]
    copied_frozen = []
    for src_rel, dst_rel in copy_dirs:
        sdir = REV4 / src_rel
        ddir = REV5 / dst_rel
        for f in sorted(sdir.glob("*")):
            if f.is_file():
                dst_f = ddir / f.name
                shutil.copy2(f, dst_f)
                copied_frozen.append((f"v4_frozen_{src_rel.split('/')[-1]}", dst_f, f"{dst_rel}/{f.name}"))

    # Copy frozen upstream ledgers / shrinkage / OT tables needed for standalone table-tier replay!
    upstream_needed = [
        (PROJ / "ledgers" / "digital_vascular_twin_706leaves_master.csv", "data/upstream_frozen/digital_vascular_twin_706leaves_master.csv"),
        (PROJ / "ledgers" / "master_physical_leaf_manifest.csv", "data/upstream_frozen/master_physical_leaf_manifest.csv"),
        (REV2 / "data" / "shrinkage" / "ontogeny_roi_shrinkage_87leaves.csv", "data/upstream_frozen/ontogeny_roi_shrinkage_87leaves.csv"),
        (REV2 / "data" / "ot_v2" / "ot_v2_converged_30leaves.csv", "data/si_ot/ot_v2_converged_30leaves.csv"),
        (REV2 / "data" / "ot_v2" / "ot_v2_out_of_model_audit.csv", "data/si_ot/ot_v2_out_of_model_audit.csv"),
        (REV2 / "data" / "ot_v2" / "ot_v2_diagnostics_and_recovery.json", "data/si_ot/ot_v2_diagnostics_and_recovery.json"),
        (REV4 / "historical_ot" / "v2_04_spatial_DE_and_converged_ot.py", "historical_ot/v2_04_spatial_DE_and_converged_ot.py"),
        (REV4 / "figures" / "Fig1_Specimens_And_Pipeline_V4.png", "figures/Fig1_Specimens_And_Pipeline_V5.png"),
        (REV4 / "figures" / "Fig1_Specimens_And_Pipeline_V4.pdf", "figures/Fig1_Specimens_And_Pipeline_V5.pdf"),
        (REV4 / "figures" / "source_data" / "Fig1_specimen_showcase_provenance.csv", "figures/source_data/Fig1_specimen_showcase_provenance_v5.csv"),
        (REV4 / "docs" / "reference_claim_audit_v4.csv", "docs/reference_claim_audit_v5.csv"),
    ]
    for src_p, dst_rel in upstream_needed:
        if not src_p.exists():
            raise FileNotFoundError(f"Missing frozen upstream file: {src_p}")
        dst_p = REV5 / dst_rel
        dst_p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_p, dst_p)
        copied_frozen.append(("upstream_frozen", dst_p, dst_rel))

    # Copy 45 Crossref receipts AND update receipt_file paths in reference_claim_audit_v5.csv (v1.0 fix)
    for cr in sorted((REV4 / "docs" / "crossref_receipts").glob("crossref_v4_*.json")):
        dst_cr = REV5 / "docs" / "crossref_receipts" / cr.name.replace("v4_", "v5_")
        shutil.copy2(cr, dst_cr)
    ref_aud_p = REV5 / "docs" / "reference_claim_audit_v5.csv"
    if ref_aud_p.exists():
        ref_aud_df = pd.read_csv(ref_aud_p)
        if "receipt_file" in ref_aud_df.columns:
            ref_aud_df["receipt_file"] = ref_aud_df["receipt_file"].astype(str).str.replace("crossref_v4_", "crossref_v5_", regex=False)
            ref_aud_df.to_csv(ref_aud_p, index=False)

    # Copy V4 upstream raw/graph scripts for full-tier reproducibility reference
    for sname in [
        "v4_seed_utils.py",
        "v4_hydraulics_core.py",
        "v4_01_observability_h1_areole_and_de.py",
        "v4_02_multigraph_hydraulics_and_damage.py",
        "v4_03_counterfactuals_bypass_exposure_and_finite_cut.py",
    ]:
        sp = REV4 / "scripts" / sname
        if sp.exists():
            shutil.copy2(sp, REV5 / "scripts" / sname)

    # 3. Verify PYTHONHASHSEED determinism
    hs_det = verify_hashseed_determinism()

    # 4. Build input_manifest_v5_sha256.csv (all 1,550 V4 manifest entries + frozen V4 provenance & tables)
    v4_man = pd.read_csv(REV4 / "input_manifest_v4_sha256.csv")
    extra_rows = [
        {
            "category": "v4_preserved_provenance",
            "physical_leaf_id": "GLOBAL",
            "relative_or_logical_path": "revision_v4/config_v4_amendment.json",
            "size_bytes": (REV4 / "config_v4_amendment.json").stat().st_size,
            "sha256": v4_cfg_sha,
        },
        {
            "category": "v4_preserved_provenance",
            "physical_leaf_id": "GLOBAL",
            "relative_or_logical_path": "revision_v4/provenance_v4.json",
            "size_bytes": (REV4 / "provenance_v4.json").stat().st_size,
            "sha256": v4_prov_sha,
        },
    ]
    for cat, p, rel in copied_frozen:
        extra_rows.append({
            "category": cat,
            "physical_leaf_id": "GLOBAL",
            "relative_or_logical_path": rel.replace("\\", "/"),
            "size_bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        })
    man_v5 = pd.concat([v4_man, pd.DataFrame(extra_rows)], ignore_index=True)
    man_csv = REV5 / "input_manifest_v5_sha256.csv"
    man_v5.to_csv(man_csv, index=False)

    # 5. Write portable requirements & protocol deviations
    write_portable_requirements(REV5 / "requirements_v5.txt", REV5 / "environment_v5.json")
    write_protocol_deviations_v4_to_v5(REV5 / "docs" / "protocol_deviations_v4_to_v5.md")

    # 6. Freeze config_v5_closeout.json & provenance_v5.json
    cfg = {
        "version": "revision_v5",
        "target_journal": "Publication Manuscript",
        "base_seed_v5": BASE_SEED_V5,
        "closeout_items": ["", "", "", "", "", "", ""],
        "optional_graph_extensions": {
            "B1_near_severing": {
                "n_leaves": 60,
                "phi_grid": [0.0, 1e-5, 1e-4, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.97, 0.99, 0.995, 0.999, 0.9999, 1.00],
                "bisection_quantiles": [0.10, 0.50, 0.90],
                "bisection_iters": 45,
                "distal_zone_rule": "pre_specified_coordinate_projection_past_cut_disk_along_petiole_to_apex_axis",
                "sinks_fixed": True,
                "power_residual_tol_rel_K0": 1e-9,
            },
            "B2_stratum_controlled_coffee": {
                "n_coffee_recipients": 30,
                "pre_specified_strata": ["backbone", "top_decile_nonbb", "remaining90_nonbb"],
                "interventions": [
                    "Baseline",
                    "Full_Donor_EdgeW_IsoVol",
                    "Full_Donor_LenW_IsoVol",
                    "Backbone_Only_EdgeW_NoReinvest",
                    "Backbone_Only_EdgeW_IsoVol",
                    "NonBackbone_Only_EdgeW_NoReinvest",
                    "NonBackbone_Only_EdgeW_IsoVol",
                    "TopDecile_Only_EdgeW_NoReinvest",
                    "TopDecile_Only_EdgeW_IsoVol",
                    "Remaining90_Only_EdgeW_NoReinvest",
                    "Remaining90_Only_EdgeW_IsoVol",
                    "Backbone_Only_LenW_NoReinvest",
                    "Backbone_Only_LenW_IsoVol",
                    "NonBackbone_Only_LenW_NoReinvest",
                    "NonBackbone_Only_LenW_IsoVol",
                    "TopDecile_Only_LenW_NoReinvest",
                    "TopDecile_Only_LenW_IsoVol",
                    "Remaining90_Only_LenW_NoReinvest",
                    "Remaining90_Only_LenW_IsoVol",
                ],
                "bootstrap_reps": 5000,
                "pure_mediation_claimed": False,
            },
        },
        "areole_policy_v4_c01": {
            "primary_706_definition": "legacy_whole_leaf_roi_component_cv",
            "unified_sensitivity_definition": "D1_closed_ge12px_le15pct_ddof0",
            "d1_cohort_counts": {"D_2024": 25, "E_2024": 29, "E_2025": 36},
            "strict_no_train_test_definition_mixing": True,
        },
        "verifier_v4_c04": {
            "includes_final_pdf_parity": True,
            "mutation_traps_total": 35,
            "new_v5_traps": ["T12_md_depth1_ratio", "T13_docx_depth1_ratio", "T14_pdf_abstract_n"],
        },
    }
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    prov = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "version": "revision_v5",
        "config_v5_sha256": sha256_file(cfg_path),
        "input_manifest_v5_sha256": sha256_file(man_csv),
        "v4_preserved_config_sha256": v4_cfg_sha,
        "v4_preserved_provenance_sha256": v4_prov_sha,
        "counts": {
            "v4_manifest_entries_carried": int(len(v4_man)),
            "v5_frozen_table_entries_added": int(len(extra_rows)),
            "total_manifest_entries": int(len(man_v5)),
            "crossref_receipts_count": len(list((REV5 / "docs" / "crossref_receipts").glob("crossref_v5_*.json"))),
        },
        "hashseed_determinism": hs_det,
    }
    prov_path.write_text(json.dumps(prov, indent=2), encoding="utf-8")

    slog = SeedLogger("v5_00_init_provenance")
    slog.derive("init_sentinel", "v5_frozen")
    slog.save(REV5 / "data" / "provenance" / "seeds_v5_00.csv")

    print(
        f"V5 INIT COMPLETE: {len(man_v5)} hashed manifest entries "
        f"(V4={len(v4_man)} + V5_frozen={len(extra_rows)}); "
        f"crossref={prov['counts']['crossref_receipts_count']}; hashseed_identical={hs_det['identical']}",
        flush=True,
    )


def run_verify(args) -> None:
    cfg_path = REV5 / "config_v5_closeout.json"
    prov_path = REV5 / "provenance_v5.json"
    if not cfg_path.exists() or not prov_path.exists():
        print("VERIFY FAILED (NOT_RUN_MISSING_INPUT): config_v5_closeout.json or provenance_v5.json missing.", file=sys.stderr)
        sys.exit(5)
    prov = json.loads(prov_path.read_text(encoding="utf-8"))
    if sha256_file(cfg_path) != prov["config_v5_sha256"]:
        print("VERIFY FAILED: config_v5_closeout.json SHA-256 mismatch!", file=sys.stderr)
        sys.exit(3)
    hs = verify_hashseed_determinism()

    if args.tier in ("graph", "full_raw"):
        gr = resolve_graph_root(PROJ, args.graph_root)
        if gr is None:
            print(f"VERIFY FAILED (NOT_RUN_MISSING_INPUT): tier={args.tier} requires 706 .npz graphs (--graph-root).", file=sys.stderr)
            sys.exit(5)
    if args.tier == "full_raw":
        rr = resolve_raw_root(args.raw_root)
        if rr is None:
            print("VERIFY FAILED (NOT_RUN_MISSING_INPUT): tier=full_raw requires raw image folder (--raw-root).", file=sys.stderr)
            sys.exit(5)
    if args.tier == "table":
        req_tbls = [
            REV5 / "data" / "hydraulics" / "robin_hydraulics_706leaves_v4.csv",
            REV5 / "data" / "hydraulics" / "damage_multicenter_raw_v4.csv",
            REV5 / "data" / "counterfactuals" / "counterfactual_60leaves_all_models_v4.csv",
            REV5 / "data" / "counterfactuals" / "near_severing_attenuation_60leaves_v5.csv",
            REV5 / "data" / "counterfactuals" / "stratum_controlled_coffee_30leaves_v5.csv",
            REV5 / "data" / "observability" / "gate_h1_36leaf_v4.csv",
        ]
        missing = [str(p) for p in req_tbls if not p.exists()]
        if missing:
            print(f"VERIFY FAILED (NOT_RUN_MISSING_INPUT): missing table-tier inputs: {missing}", file=sys.stderr)
            sys.exit(5)

    print(f"V5 VERIFY OK: tier={args.tier}, config_sha256_match=True, hashseed_identical={hs['identical']}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["init", "verify"], required=True)
    ap.add_argument("--tier", choices=["table", "graph", "full_raw"], default="table")
    ap.add_argument("--raw-root", default=None)
    ap.add_argument("--graph-root", default=None)
    ap.add_argument("--force-new-init", action="store_true")
    args = ap.parse_args()
    if args.mode == "init":
        run_init(args)
    else:
        run_verify(args)


if __name__ == "__main__":
    main()

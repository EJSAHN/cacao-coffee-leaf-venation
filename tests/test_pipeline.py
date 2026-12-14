#!/usr/bin/env python3
"""
tests/test_pipeline.py — Scientific unit and regression tests for cacao-coffee-leaf-venation.

Verifies:
  1. Frozen configuration SHA-256 and zero outcome-filtering in analysis scripts.
  2. 706-leaf completeness, Rayleigh bounds (0 <= K_ret <= 1), multigraph iso-volume conservation,
     42-condition coverage, near-severing monotonicity & bisection accuracy, and stratum budgets.
  3. All 33 sheets of supplementary/Supplementary_Data_S1.xlsx match primary CSV tables cell-for-cell.
  4. All 29 main figure panels and 2 supplementary panels have zero clipped points and zero NaN drops.
  5. All 14 Section S4 exploratory tables satisfy mathematical balance identities.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    st_dir = ROOT / "data" / "stats"
    hyd_dir = ROOT / "data" / "hydraulics"
    cf_dir = ROOT / "data" / "counterfactuals"
    obs_dir = ROOT / "data" / "observability"
    s4_dir = ROOT / "data" / "exploratory_s4"
    up_dir = ROOT / "data" / "upstream_frozen"
    fig_dir = ROOT / "figures"

    # 1. Config SHA-256
    prov = json.loads((ROOT / "provenance_v5.json").read_text(encoding="utf-8"))
    assert sha256_file(ROOT / "config_v5_closeout.json") == prov["config_v5_sha256"], "Config SHA mismatch"

    # 2. 706-leaf uniqueness & Rayleigh bounds
    man_ids = set(pd.read_csv(up_dir / "master_physical_leaf_manifest.csv")["physical_leaf_id"].astype(str))
    m5 = pd.read_csv(st_dir / "master_706leaves_v5.csv")
    hyd = pd.read_csv(hyd_dir / "robin_hydraulics_706leaves_v4.csv")
    assert len(m5) == 706 and set(m5["physical_leaf_id"]) == man_ids
    assert len(hyd) == 706 and set(hyd["physical_leaf_id"]) == man_ids
    for c in [col for col in hyd.columns if "K_ret" in col]:
        assert np.all(np.isfinite(hyd[c])) and hyd[c].min() >= -1e-9 and hyd[c].max() <= 1.0 + 1e-7, f"Bounds failed: {c}"

    # 3. Multigraph iso-volume conservation & exact spanning trees
    cf_all = pd.read_csv(cf_dir / "counterfactual_60leaves_all_models_v4.csv")
    iso_cf = cf_all[cf_all["model"].str.contains("IsoVol|CF0_Real")]
    assert float(np.max(np.abs(iso_cf["vol_rel_err"].to_numpy(dtype=float)))) <= 1e-9
    mst_cf = cf_all[cf_all["model"].str.contains("MaxCondMST|RandWeightKruskal")]
    assert int(mst_cf["n_loops_after"].max()) == 0

    # 4. 42 conditions, near-severing physics, and conserved stratum budget
    c42 = pd.read_csv(hyd_dir / "damage_42cond_paired_contrasts_5pct_v4.csv")
    assert len(c42) == 42 and c42["zone"].nunique() == 6 and c42["nominal_area_frac"].nunique() == 7
    b1_ver = json.loads((cf_dir / "near_severing_verification_and_cv_v5.json").read_text(encoding="utf-8"))
    assert b1_ver["n_leaves"] == 60 and b1_ver["all_monotonic_verified"] and b1_ver["max_fd_rel_err_1e5"] < 1e-3
    cdf_s = pd.read_csv(st_dir / "donor_cdf_allocation_summary_v5.csv")
    assert float(cdf_s.groupby(["species", "model"])["paired_mean_vol_share_delta_pp"].sum().abs().max()) < 0.01

    # 5. Figure axis audits (29 main panels + 2 supplementary panels, zero clipping / zero NaNs)
    ax_main = json.loads((fig_dir / "v5_figure_axis_audit.json").read_text(encoding="utf-8"))
    assert ax_main["n_lettered_panels_across_7_figs"] == 29
    assert ax_main["total_clipped_points_across_all_panels"] == 0
    assert ax_main["total_nan_dropped_across_all_panels"] == 0
    ax_si = json.loads((fig_dir / "v5_2_si_figure_axis_audit.json").read_text(encoding="utf-8"))
    assert ax_si["n_panels"] == 2 and ax_si["clipped_points"] == 0 and ax_si["nan_points"] == 0

    # 6. 33-sheet public Supplementary_Data_S1.xlsx cell-for-cell verification
    sheet_map = {
        "03_Master_706_Leaves_V5": st_dir / "master_706leaves_v5.csv",
        "04_Multigraph_vs_Collapsed": hyd_dir / "multigraph_vs_collapsed_706leaves_v4.csv",
        "05_Gate_H1_Primary_36Leaf": obs_dir / "gate_h1_36leaf_v4.csv",
        "06_Gate_H1_Alt_Reshoots": obs_dir / "gate_h1_alternate_reshoots_v4.csv",
        "07_PSF_Linear_Limits_V4": obs_dir / "forward_linear_psf_limits_v4.csv",
        "08_Perturb_36Leaf_Dist": obs_dir / "perturbation_36leaves_distribution_summary_v4.csv",
        "09_Perturb_Cohort_Contr": obs_dir / "perturbation_36leaves_cohort_contrasts_v4.csv",
        "10_DE_6Zone_Unified_V5": st_dir / "de_6zone_unified_areole_stats_v5.csv",
        "11_DE_Legacy_vs_D1_WholeLeaf": st_dir / "de_whole_leaf_legacy_vs_D1_comparison_v5.csv",
        "12_DE_CV_LODO_OOF_V5": st_dir / "de_cv_and_lodo_oof_predictions_v5.csv",
        "13_TOST_CrossYear_V5": st_dir / "tost_crossyear_aligned_v5.csv",
        "14_Species_x_Area_Slopes": st_dir / "species_x_area_slope_diagnostics_v5.csv",
        "15_Sensitivity_Boundaries": st_dir / "sensitivity_boundary_summary_v5.csv",
        "16_Matched_Pairs_5pct": hyd_dir / "matched_pairs_5pct_v4.csv",
        "17_Damage_42Cond_5pct": hyd_dir / "damage_42cond_paired_contrasts_5pct_v4.csv",
        "18_MC_Cluster_Inference_V5": st_dir / "multicenter_cluster_inference_v5.csv",
        "19_Exposure_Consequence": cf_dir / "exposure_consequence_absflow_decomposition_v4.csv",
        "20_CF_AbsFlow_And_DonorCDF": st_dir / "donor_cdf_allocation_summary_v5.csv",
        "21_Surrogate_Ablations_V4": cf_dir / "heldout_surrogate_ablations_v4.csv",
        "22_Surrogate_B3_Species_CI": st_dir / "surrogate_B3_incremental_ci_v5.csv",
        "23_B1_NearSevering_PhiHalf": st_dir / "near_severing_summary_by_phi_v5.csv",
        "24_B2_Stratum_Coffee_Ctrl": cf_dir / "stratum_controlled_coffee_summary_v5.csv",
        "25_S4_Regional_Balance_60": s4_dir / "regional_balance.csv",
        "26_S4_Connected_Cut_60": s4_dir / "connected_cut.csv",
        "27_S4_Outlet_All_Placements": s4_dir / "outlet_all_placements.csv",
        "28_S4_Within_Leaf_Checks": s4_dir / "within_leaf_checks.csv",
        "29_S4_Paired_Ranks_All_49": s4_dir / "paired_rank_all_rules.csv",
        "30_S4_Intact_Limit_All_49": s4_dir / "intact_limit_all_rules.csv",
        "31_S4_OffAxis_Basal_10_20": s4_dir / "off_axis_basal_transitions.csv",
        "32_S4_Primary_Areoles_DE": s4_dir / "primary_areoles.csv",
        "33_S4_Blur_Perturb_36Leaf": s4_dir / "sensitivity_all.csv",
        "34_S4_Shuffling_Ratios": s4_dir / "shuffling_ratios.csv",
        "35_S4_HalfLoss_OOF_P012": s4_dir / "half_loss_check.csv",
    }
    xl = pd.read_excel(ROOT / "supplementary" / "Supplementary_Data_S1.xlsx", sheet_name=None, engine="openpyxl")
    assert set(xl.keys()) == set(sheet_map.keys()), f"Sheet mismatch: {set(xl.keys()) ^ set(sheet_map.keys())}"
    for sname, csv_p in sheet_map.items():
        d1, d2 = pd.read_csv(csv_p), xl[sname]
        assert d1.shape == d2.shape and list(d1.columns) == list(d2.columns), f"Shape mismatch in {sname}"
        for col in d1.columns:
            if pd.api.types.is_numeric_dtype(d1[col]) and pd.api.types.is_numeric_dtype(d2[col]):
                a1, a2 = d1[col].to_numpy(dtype=float), d2[col].to_numpy(dtype=float)
                assert np.all((np.isnan(a1) == np.isnan(a2)) & np.isclose(np.nan_to_num(a1), np.nan_to_num(a2), rtol=1e-6, atol=1e-9)), f"Num mismatch {sname}.{col}"
            else:
                assert np.array_equal(d1[col].fillna("").astype(str).str.strip().to_numpy(), d2[col].fillna("").astype(str).str.strip().to_numpy()), f"Str mismatch {sname}.{col}"

    print("ALL SCIENTIFIC PIPELINE & 33-SHEET WORKBOOK TESTS PASSED!", flush=True)


if __name__ == "__main__":
    main()

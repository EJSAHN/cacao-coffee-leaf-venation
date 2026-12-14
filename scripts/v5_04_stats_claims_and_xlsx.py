#!/usr/bin/env python3
"""
v5_04_stats_claims_and_xlsx.py — Revision v5 Table-Tier Reproducible Consolidation:
  Resolves , , , + integrates deep-physics extensions B1 & B2 cleanly:
    - Native V5 computation of unified closed-interior D1 whole-leaf sensitivity alongside
      legacy primary ROI-component CV (medians, area+OD HC3 beta/CI/P, 5-fold CV n=54, verified-EXIF
      LODO n=38 across 7 dates, and strict same-definition D1 Stage E 2025 recall on n=36 D1 leaves;
      zero train/test definition mixing; metric_definition/cohort_n/scope tracked on every row).
    - + B1: Summarizes 15-point dense near-severing attenuation (noncut_edge_power_ratio,
      50% attenuation realized/linear ~1.94x ratio, exact bisected phi_half & curve width, distal
      sink flux, and pre-cut 5-fold CV predicting log10(1 - phi_half)).
    - + B2: Separates conserved per-leaf paired means (summing to 0.000 pp) from paired
      medians & marginal medians under radius-defined stratum names (backbone, top_decile_nonbb,
      remaining90_nonbb); computes exact B3 incremental Delta R^2 & fixed-OOF bootstrap 95% CIs per
      species from heldout_surrogate_oof_predictions_v4.csv; integrates B2 stratum-controlled coffee
      interventions (30 recipients, paired NoReinvest vs IsoVol).
    - Builds expanded 38-claim executable claim_registry_v5.csv (JSON source reducers),
      analysis_changelog.csv, and 24-sheet Supplementary_Data_v5.xlsx.
  100% self-contained inside revision_v5/ (runs strictly from frozen tables in --tier table).
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
REV5 = SCRIPT_DIR.parent
OUT_ST = REV5 / "data" / "stats"
OUT_OT = REV5 / "data" / "si_ot"
OUT_DOCS = REV5 / "docs"
for d in (OUT_ST, OUT_OT, OUT_DOCS):
    d.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(SCRIPT_DIR))
from v5_seed_utils import BASE_SEED_V4, BASE_SEED_V5, SeedLogger


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q_raw = ranked * m / np.arange(1, m + 1)
    q_mon = np.minimum.accumulate(q_raw[::-1])[::-1]
    q = np.empty(m, dtype=float)
    q[order] = np.clip(q_mon, 0.0, 1.0)
    return q


def warton_sma_ci(x: np.ndarray, y: np.ndarray, alpha: float = 0.05):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = len(x)
    sx = np.std(x, ddof=1)
    sy = np.std(y, ddof=1)
    r = float(np.corrcoef(x, y)[0, 1])
    b_sma = float(np.sign(r) * (sy / sx))
    fc = float(stats.f.ppf(1.0 - alpha, 1, n - 2))
    B = fc * (1.0 - r * r) / (n - 2)
    lo = b_sma * (np.sqrt(B + 1.0) - np.sqrt(B))
    hi = b_sma * (np.sqrt(B + 1.0) + np.sqrt(B))
    _, p_pm = stats.pearsonr(y - x, y + x)
    return {
        "slope": round(b_sma, 4), "ci_lo": round(float(lo), 4), "ci_hi": round(float(hi), 4),
        "r": round(r, 4), "n": n, "p_beta_eq_1_two_sided": float(p_pm),
    }


def ols_hc3_fit(y: np.ndarray, X: np.ndarray, col_names: list[str]) -> dict:
    y = np.asarray(y, dtype=np.float64)
    X = np.asarray(X, dtype=np.float64)
    n, p = X.shape
    df_r = n - p
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta
    h = np.sum((X @ XtX_inv) * X, axis=1)
    w = (resid / np.maximum(1.0 - h, 1e-12)) ** 2
    cov = XtX_inv @ ((X * w[:, None]).T @ X) @ XtX_inv
    se = np.sqrt(np.maximum(np.diag(cov), 1e-30))
    tvals = beta / se
    pvals = 2.0 * stats.t.sf(np.abs(tvals), max(df_r, 1))
    tcrit = float(stats.t.ppf(0.975, max(df_r, 1)))
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-30)
    return {
        "params": {c: float(beta[i]) for i, c in enumerate(col_names)},
        "bse": {c: float(se[i]) for i, c in enumerate(col_names)},
        "ci_lo": {c: float(beta[i] - tcrit * se[i]) for i, c in enumerate(col_names)},
        "ci_hi": {c: float(beta[i] + tcrit * se[i]) for i, c in enumerate(col_names)},
        "tvalues": {c: float(tvals[i]) for i, c in enumerate(col_names)},
        "pvalues": {c: float(pvals[i]) for i, c in enumerate(col_names)},
        "df_resid": int(df_r), "rsquared": float(r2), "n": int(n),
    }


def ols_cr1_cluster_fit(y: np.ndarray, X: np.ndarray, clusters: np.ndarray, col_names: list[str]) -> dict:
    y = np.asarray(y, dtype=np.float64)
    X = np.asarray(X, dtype=np.float64)
    cl = np.asarray(clusters)
    n, p = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta
    uniq_g = np.unique(cl)
    G = len(uniq_g)
    meat = np.zeros((p, p), dtype=np.float64)
    for g in uniq_g:
        m_g = cl == g
        sg = X[m_g].T @ resid[m_g]
        meat += np.outer(sg, sg)
    scale = (G / max(G - 1, 1)) * ((n - 1) / max(n - p, 1))
    cov = scale * (XtX_inv @ meat @ XtX_inv)
    se = np.sqrt(np.maximum(np.diag(cov), 1e-30))
    df_c = max(G - 1, 1)
    tvals = beta / se
    pvals = 2.0 * stats.t.sf(np.abs(tvals), df_c)
    tcrit = float(stats.t.ppf(0.975, df_c))
    return {
        "params": {c: float(beta[i]) for i, c in enumerate(col_names)},
        "bse": {c: float(se[i]) for i, c in enumerate(col_names)},
        "tvalues": {c: float(tvals[i]) for i, c in enumerate(col_names)},
        "pvalues": {c: float(pvals[i]) for i, c in enumerate(col_names)},
        "ci_lo": {c: float(beta[i] - tcrit * se[i]) for i, c in enumerate(col_names)},
        "ci_hi": {c: float(beta[i] + tcrit * se[i]) for i, c in enumerate(col_names)},
        "n_obs": int(n), "n_clusters": int(G), "df_cluster": int(df_c),
    }


def pair_cluster_bootstrap_ols(df: pd.DataFrame, y_col: str, x_cols: list[str], cluster_col: str, target_col: str, seed: int, n_boot: int = 5000) -> dict:
    names = ["const"] + list(x_cols)
    t_idx = names.index(target_col)
    uniq = sorted(df[cluster_col].unique())
    G = len(uniq)
    p = len(names)
    XtX_list = np.zeros((G, p, p), dtype=np.float64)
    Xty_list = np.zeros((G, p), dtype=np.float64)
    for gi, g in enumerate(uniq):
        sub = df[df[cluster_col] == g]
        Xg = np.column_stack([np.ones(len(sub), dtype=np.float64)] + [sub[c].to_numpy(dtype=np.float64) for c in x_cols])
        yg = sub[y_col].to_numpy(dtype=np.float64)
        XtX_list[gi] = Xg.T @ Xg
        Xty_list[gi] = Xg.T @ yg
    beta_pt = np.linalg.solve(XtX_list.sum(axis=0), Xty_list.sum(axis=0))
    rng = np.random.default_rng(seed)
    b_betas = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, G, size=G), minlength=G).astype(np.float64)
        XtX_b = np.tensordot(w, XtX_list, axes=(0, 0))
        Xty_b = np.tensordot(w, Xty_list, axes=(0, 0))
        b_betas[b] = np.linalg.solve(XtX_b, Xty_b)[t_idx]
    lo, hi = np.percentile(b_betas, [2.5, 97.5])
    return {"beta_point": float(beta_pt[t_idx]), "boot_se": float(np.std(b_betas, ddof=1)), "ci_lo": float(lo), "ci_hi": float(hi), "n_clusters": int(G), "n_boot": int(n_boot)}


def ols_hc3_df(df: pd.DataFrame, y_col: str, x_cols: list[str], cat_col: str | None = None, interaction: tuple[str, str] | None = None) -> dict:
    d = df.copy()
    names = ["const"] + list(x_cols)
    cols = [np.ones(len(d), dtype=np.float64)] + [d[c].to_numpy(dtype=np.float64) for c in x_cols]
    if interaction is not None:
        a, b = interaction
        names.append(f"{a}:{b}")
        cols.append(d[a].to_numpy(dtype=np.float64) * d[b].to_numpy(dtype=np.float64))
    if cat_col is not None:
        dummies = pd.get_dummies(d[cat_col].astype(str), drop_first=True, dtype=float)
        for dc in dummies.columns:
            names.append(f"C({cat_col})[{dc}]")
            cols.append(dummies[dc].to_numpy(dtype=np.float64))
    X = np.column_stack(cols)
    y = d[y_col].to_numpy(dtype=np.float64)
    ok = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    return ols_hc3_fit(y[ok], X[ok], names)


def ols_hc3_slope_test_beta1(x: np.ndarray, y: np.ndarray):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    X = np.column_stack([np.ones(len(x)), x])
    fit = ols_hc3_fit(y, X, ["const", "x"])
    b, se, df_r = fit["params"]["x"], fit["bse"]["x"], fit["df_resid"]
    t_b1 = (b - 1.0) / max(se, 1e-18)
    t_crit = float(stats.t.ppf(0.975, df_r))
    return {
        "n": int(len(x)), "ols_slope": round(b, 4), "hc3_se": round(se, 4),
        "ci_lo": round(b - t_crit * se, 4), "ci_hi": round(b + t_crit * se, 4),
        "r2": round(fit["rsquared"], 4), "t_vs_beta1": round(t_b1, 3),
        "p_beta_gt_1_onesided": float(stats.t.sf(t_b1, df_r)),
        "p_beta_eq_1_twosided": float(2.0 * stats.t.sf(abs(t_b1), df_r)),
    }


def deff_p_from_t(t_stat: float, df_r: int, m_cluster: int, rho: float) -> float:
    deff = 1.0 + (m_cluster - 1.0) * rho
    return float(2.0 * stats.t.sf(abs(t_stat) / np.sqrt(deff), max(df_r, 1)))


def classify_date_provenance(s: pd.Series) -> pd.Series:
    def _one(val):
        if pd.isna(val):
            return "missing_date"
        st = str(val).strip()
        if len(st) < 8:
            return "missing_date"
        if st == "2023-01-01":
            return "default_placeholder_2023_01_01"
        return "verified_exif_date"
    return s.apply(_one)


def compute_b3_incremental_cis(oof_df: pd.DataFrame, seed_log: SeedLogger, n_boot: int = 5000) -> pd.DataFrame:
    """
    Compute exact per-cohort incremental Delta R^2 and Delta MAE of adding B3 (post-cut bypass)
    to B2 (K_ret / log10_K_ret) and to B4a (log10_K_spec_damaged), using fixed-OOF paired bootstraps
    explicitly documented as conditional on one 5-fold split assignment.
    """
    rng = np.random.default_rng(seed_log.derive("surrogate_B3_incremental_boot", "5000"))
    rows = []
    comparisons = [
        ("midrib33_K_ret", "B2_PreCut_Energy_CutPlane", "B2B3_Energy_And_Bypass", "B2+B3 minus B2"),
        ("log10_K_ret", "B2_PreCut_Energy_CutPlane", "B2B3_Energy_And_Bypass", "B2+B3 minus B2"),
        ("log10_K_spec_damaged", "B4a_B0_Plus_PreCut", "B4b_B0_Plus_PreCut_PostCut", "B4b (B0+B2+B3) minus B4a (B0+B2)"),
    ]
    for cohort in ["Pooled_Overlap_332", "Within_Cacao_Overlap", "Within_Coffee_Overlap"]:
        for target, f_base, f_plus, comp_lbl in comparisons:
            gb = oof_df[(oof_df["cohort"] == cohort) & (oof_df["target"] == target) & (oof_df["feature_set"] == f_base)].sort_values("physical_leaf_id")
            gp = oof_df[(oof_df["cohort"] == cohort) & (oof_df["target"] == target) & (oof_df["feature_set"] == f_plus)].sort_values("physical_leaf_id")
            assert np.array_equal(gb["physical_leaf_id"].to_numpy(), gp["physical_leaf_id"].to_numpy())
            y = gb["y_true"].to_numpy(dtype=float)
            pb = gb["y_oof_pred"].to_numpy(dtype=float)
            pp = gp["y_oof_pred"].to_numpy(dtype=float)
            r2_b = float(r2_score(y, pb))
            r2_p = float(r2_score(y, pp))
            dr2 = r2_p - r2_b
            mae_b = float(mean_absolute_error(y, pb))
            mae_p = float(mean_absolute_error(y, pp))
            dmae = mae_p - mae_b

            n = len(y)
            b_idx = rng.integers(0, n, size=(n_boot, n))
            yb = y[b_idx]
            ss_tot = np.sum((yb - yb.mean(axis=1, keepdims=True)) ** 2, axis=1)
            r2_bb = 1.0 - np.sum((yb - pb[b_idx]) ** 2, axis=1) / np.maximum(ss_tot, 1e-30)
            r2_pp = 1.0 - np.sum((yb - pp[b_idx]) ** 2, axis=1) / np.maximum(ss_tot, 1e-30)
            ci_r2 = np.percentile(r2_pp - r2_bb, [2.5, 97.5])
            ci_mae = np.percentile(np.mean(np.abs(yb - pp[b_idx]), axis=1) - np.mean(np.abs(yb - pb[b_idx]), axis=1), [2.5, 97.5])

            rows.append({
                "cohort": cohort, "n_leaves": int(n), "target": target, "comparison": comp_lbl,
                "base_model": f_base, "plus_B3_model": f_plus,
                "base_oof_r2": round(r2_b, 5), "plus_B3_oof_r2": round(r2_p, 5),
                "delta_r2_B3": round(dr2, 5), "delta_r2_ci95_lo": round(float(ci_r2[0]), 5), "delta_r2_ci95_hi": round(float(ci_r2[1]), 5),
                "base_oof_mae": round(mae_b, 5), "plus_B3_oof_mae": round(mae_p, 5),
                "delta_mae_B3": round(dmae, 5), "delta_mae_ci95_lo": round(float(ci_mae[0]), 5), "delta_mae_ci95_hi": round(float(ci_mae[1]), 5),
                "ci_scope": "conditional_on_fixed_5fold_oof_predictions",
            })
    return pd.DataFrame(rows)


def main():
    # Preserve exact V4 seeds for carried V4 regressions/CV/bootstraps so V4 numbers stay bit-exact!
    seed_log_v4 = SeedLogger("v4_04_stats_claims_and_xlsx.py", base_seed=BASE_SEED_V4)
    seed_log_v5 = SeedLogger("v5_04_stats_claims_and_xlsx.py", base_seed=BASE_SEED_V5)

    # 1. Load frozen base tables strictly inside revision_v5/ (100% standalone table-tier!)
    up_dir = REV5 / "data" / "upstream_frozen"
    m_v1 = pd.read_csv(up_dir / "digital_vascular_twin_706leaves_master.csv")
    man = pd.read_csv(up_dir / "master_physical_leaf_manifest.csv")
    shr = pd.read_csv(up_dir / "ontogeny_roi_shrinkage_87leaves.csv")

    hyd = pd.read_csv(REV5 / "data" / "hydraulics" / "robin_hydraulics_706leaves_v4.csv")
    mg_cmp = pd.read_csv(REV5 / "data" / "hydraulics" / "multigraph_vs_collapsed_706leaves_v4.csv")
    mg_sum = json.loads((REV5 / "data" / "hydraulics" / "multigraph_vs_collapsed_summary_v4.json").read_text(encoding="utf-8"))
    psf = pd.read_csv(REV5 / "data" / "observability" / "forward_linear_psf_limits_v4.csv")
    h1_prim = pd.read_csv(REV5 / "data" / "observability" / "gate_h1_36leaf_v4.csv")
    h1_alt = pd.read_csv(REV5 / "data" / "observability" / "gate_h1_alternate_reshoots_v4.csv")
    pert_dist = pd.read_csv(REV5 / "data" / "observability" / "perturbation_36leaves_distribution_summary_v4.csv")
    pert_cont = pd.read_csv(REV5 / "data" / "observability" / "perturbation_36leaves_cohort_contrasts_v4.csv")
    aff_sum = json.loads((REV5 / "data" / "observability" / "affine_and_joint_stress_test_summary_v4.json").read_text(encoding="utf-8"))
    de_uni = pd.read_csv(REV5 / "data" / "observability" / "spatial_6zone_DE_unified_areole_90leaves_v4.csv")
    p5 = pd.read_csv(REV5 / "data" / "hydraulics" / "matched_pairs_5pct_v4.csv")
    mbal = json.loads((REV5 / "data" / "hydraulics" / "matching_balance_v4.json").read_text(encoding="utf-8"))
    c42_5 = pd.read_csv(REV5 / "data" / "hydraulics" / "damage_42cond_paired_contrasts_5pct_v4.csv")
    mc_raw = pd.read_csv(REV5 / "data" / "hydraulics" / "damage_multicenter_raw_v4.csv")
    mc_leaf = pd.read_csv(REV5 / "data" / "hydraulics" / "damage_multicenter_leaf_summary_v4.csv")
    cf_abs = pd.read_csv(REV5 / "data" / "counterfactuals" / "counterfactual_absolute_flow_summary_v4.csv")
    cf_fac = json.loads((REV5 / "data" / "counterfactuals" / "counterfactual_factorial_and_absflow_v4.json").read_text(encoding="utf-8"))
    cf_cdf = pd.read_csv(REV5 / "data" / "counterfactuals" / "donor_cdf_redistribution_60leaves_v4.csv")
    exp_df = pd.read_csv(REV5 / "data" / "counterfactuals" / "exposure_consequence_absflow_decomposition_v4.csv")
    sur_cv = pd.read_csv(REV5 / "data" / "counterfactuals" / "heldout_surrogate_ablations_v4.csv")
    sur_oof = pd.read_csv(REV5 / "data" / "counterfactuals" / "heldout_surrogate_oof_predictions_v4.csv")
    h2_js = json.loads((REV5 / "data" / "hydraulics" / "gate_h2_unit_tests.json").read_text(encoding="utf-8"))

    # Load NEW V5 B1 & B2 outputs!
    b1_grid = pd.read_csv(REV5 / "data" / "counterfactuals" / "near_severing_attenuation_60leaves_v5.csv")
    b1_leaf = pd.read_csv(REV5 / "data" / "counterfactuals" / "near_severing_phi_half_60leaves_v5.csv")
    b1_verif = json.loads((REV5 / "data" / "counterfactuals" / "near_severing_verification_and_cv_v5.json").read_text(encoding="utf-8"))
    b2_sum = pd.read_csv(REV5 / "data" / "counterfactuals" / "stratum_controlled_coffee_summary_v5.csv")

    # Merge master_706leaves_v5.csv
    man_extra = [c for c in ["capture_date", "iso", "f_number", "exposure_time_s", "qa_flag", "n_camera_shots", "multi_shot_type"] if c not in m_v1.columns]
    master = m_v1.merge(man[["physical_leaf_id"] + man_extra], on="physical_leaf_id", how="left")
    master = master.merge(hyd, on="physical_leaf_id", how="inner")
    assert len(master) == 706 and master["physical_leaf_id"].nunique() == 706
    master = master.copy()
    master["date_provenance"] = classify_date_provenance(master["capture_date"])
    master["is_pristine"] = (master["leaf_solidity"] >= 0.90) & (~master["qa_flag"].fillna("").astype(str).str.startswith("check_"))
    master["log10_area"] = np.log10(np.maximum(master["inner_area_mm2"], 1.0))
    master["log10_K_spec"] = np.log10(np.maximum(master["K_spec_eta050"], 1e-18))
    master["log10_K_spec_damaged"] = np.log10(np.maximum(master["K_spec_damaged_mid33_eta050"], 1e-18))
    master["log10_K_ret"] = np.log10(np.maximum(master["midrib33_K_ret_eta050"], 1e-18))
    master["loopiness_mg"] = master["beta1_multigraph"] / np.maximum(master["n_edges_orig"], 1)
    master["areole_cv_definition"] = "legacy_whole_leaf_roi_component_cv"
    # Attach unified D1 whole-leaf CV for the 90 SCA 6 leaves (NaN elsewhere) so definition is explicit!
    wl_d1 = de_uni.drop_duplicates("physical_leaf_id")[["physical_leaf_id", "whole_areole_cv_D1_closed", "whole_areole_cv_D2_v3open", "whole_areole_cv_D3_closed002"]]
    master = master.merge(wl_d1, on="physical_leaf_id", how="left")
    master.to_csv(OUT_ST / "master_706leaves_v5.csv", index=False)

    stats_out = {
        "cohort_counts": {
            "total_leaves": int(len(master)),
            "cacao_total": int((master["species"] == "Theobroma_cacao").sum()),
            "coffee_total": int((master["species"] == "Coffea_arabica").sum()),
            "pristine_leaves": int(master["is_pristine"].sum()),
            "ontogeny_n": int((master["dataset"] == "cacao_ontogeny").sum()),
            "cacao_3genotypes_n": int((master["dataset"] == "cacao_3genotypes").sum()),
            "overlap_mature_n": int((((master["species"] == "Theobroma_cacao") & (master["stage"] == "E")) | (master["species"] == "Coffea_arabica")).where(master["inner_area_mm2"].between(2500, 8500), False).sum()),
            "date_provenance_counts": master["date_provenance"].value_counts().to_dict(),
        },
        "multigraph_conservation": mg_sum,
        "gates": {
            "gate_h2": h2_js,
            "gate_h1_primary_36leaf": {
                "n_primary_leaves": int(len(h1_prim)),
                "exact_zero_count": int((h1_prim["abs_diff_K_ret_pp"] < 1e-9).sum()),
                "max_abs_diff_K_ret_pp": round(float(h1_prim["abs_diff_K_ret_pp"].max()), 8),
                "n_alternate_reshoot_exposures": int(len(h1_alt)),
                "n_alternate_reshoot_leaves": int(h1_alt["physical_leaf_id"].nunique()) if len(h1_alt) else 0,
                "alternate_reshoot_median_abs_diff_K_ret_pp": round(float(h1_alt["abs_diff_K_ret_pp"].median()), 4) if len(h1_alt) else 0.0,
                "alternate_reshoot_max_abs_diff_K_ret_pp": round(float(h1_alt["abs_diff_K_ret_pp"].max()), 4) if len(h1_alt) else 0.0,
            },
            "gate_m1": mbal["gate_m1"],
        },
    }

    # 2. Ontogeny superlinearity & shrinkage anisotropy
    shr_add = [c for c in ["betti_1_loops", "beta1_multigraph", "dv_total_mm_per_mm2", "dv_minor_mm_per_mm2", "loop_density_per_cm2"] if c not in shr.columns]
    shr_m = shr.merge(master[["physical_leaf_id"] + shr_add], on="physical_leaf_id", how="inner")
    ad = shr_m[shr_m["stage"].isin(["A", "B", "C", "D"])].copy()
    ae = shr_m[shr_m["stage"].isin(["A", "B", "C", "D", "E"])].copy()
    y_ad = np.log10(np.maximum(ad["betti_1_loops"], 1.0))
    y_ae = np.log10(np.maximum(ae["betti_1_loops"], 1.0))
    stA = shr_m[shr_m["stage"] == "A"]
    stE = shr_m[shr_m["stage"] == "E"]
    s_aniso = shr_m["s_length"] / np.maximum(shr_m["s_width"], 1e-6)
    _, p_aniso = stats.wilcoxon(s_aniso - 1.0)
    _, p_aniso_stage = stats.spearmanr(shr_m["stage"].map({"A": 1, "B": 2, "C": 3, "D": 4, "E": 5}), s_aniso)

    stats_out["ontogeny_and_shrinkage"] = {
        "n_paired_leaves": int(len(shr_m)),
        "s_L_median": round(float(shr_m["s_length"].median()), 4),
        "s_W_median": round(float(shr_m["s_width"].median()), 4),
        "s_L_over_s_W_median": round(float(s_aniso.median()), 4),
        "s_L_over_s_W_iqr": [round(float(np.percentile(s_aniso, 25)), 4), round(float(np.percentile(s_aniso, 75)), 4)],
        "p_anisotropy_wilcoxon": float(p_aniso),
        "p_anisotropy_stage_trend": float(p_aniso_stage),
        "s_lin_stageA_median": round(float(stA["s_linear_iso"].median()), 4),
        "s_lin_stageE_median": round(float(stE["s_linear_iso"].median()), 4),
        "AD_cleared_inner_ols": ols_hc3_slope_test_beta1(np.log10(ad["cleared_inner13_area_mm2"]), y_ad),
        "AD_cleared_inner_sma": warton_sma_ci(np.log10(ad["cleared_inner13_area_mm2"]), y_ad),
        "AD_fresh_whole_ols": ols_hc3_slope_test_beta1(np.log10(ad["fresh_area_mm2"]), y_ad),
        "AD_fresh_whole_sma": warton_sma_ci(np.log10(ad["fresh_area_mm2"]), y_ad),
        "AE_cleared_inner_ols": ols_hc3_slope_test_beta1(np.log10(ae["cleared_inner13_area_mm2"]), y_ae),
        "AE_fresh_whole_ols": ols_hc3_slope_test_beta1(np.log10(ae["fresh_area_mm2"]), y_ae),
        "EA_ratio_total_loops": round(float(stE["betti_1_loops"].median() / stA["betti_1_loops"].median()), 2),
        "EA_ratio_dv_total_raw": round(float(stE["dv_total_mm_per_mm2"].median() / stA["dv_total_mm_per_mm2"].median()), 2),
        "EA_ratio_dv_minor_raw": round(float(stE["dv_minor_mm_per_mm2"].median() / stA["dv_minor_mm_per_mm2"].median()), 2),
        "affine_and_joint_stress_test": aff_sum,
    }

    # 3. Stage D -> E: 6-Zone Unified D1/D2/D3 + Parallel Whole-Leaf Legacy Primary vs D1 Closed-Interior Sensitivity!
    z_rows = []
    areole_specs = [
        ("D1_closed_primary", "zone_areole_cv_D1_closed", False),
        ("D1_closed_pos_contrast_only", "zone_areole_cv_D1_closed", True),
        ("D2_v3open_sensitivity", "zone_areole_cv_D2_v3open", False),
        ("D3_closed_min0p02mm2", "zone_areole_cv_D3_closed002", False),
    ]
    for def_name, cv_col, drop_neg_c in areole_specs:
        for comp_lbl, g0, g1 in [("D24_vs_E24", "SCA6_D_2024", "SCA6_E_2024"), ("D24_vs_E25", "SCA6_D_2024", "SCA6_E_2025")]:
            sub_c = de_uni[de_uni["cohort_de"].isin([g0, g1])].copy()
            if drop_neg_c:
                sub_c = sub_c[sub_c["zone_neg_contrast_flag"] == 0].copy()
            sub_c["is_E"] = (sub_c["cohort_de"] == g1).astype(float)
            for zn, grp in sub_c.groupby("zone"):
                g = grp.dropna(subset=[cv_col, "zone_area_mm2", "zone_mean_od", "zone_vein_meso_delta_od", "zone_meso_sigma_hf"]).copy()
                g["log_z_area"] = np.log10(np.maximum(g["zone_area_mm2"], 1.0))
                fit_adj = ols_hc3_df(g, cv_col, ["is_E", "log_z_area", "zone_mean_od", "zone_vein_meso_delta_od", "zone_meso_sigma_hf"])
                z_rows.append({
                    "metric_definition": def_name, "comparison": comp_lbl, "zone": zn, "cohort_n": int(len(g)),
                    "n_neg_contrast_in_zone": int(g["zone_neg_contrast_flag"].sum()),
                    "n_hf_fallback_in_zone": int(g["zone_hf_fallback_used"].sum()),
                    "median_D": round(float(g[g["is_E"] == 0][cv_col].median()), 4),
                    "median_E": round(float(g[g["is_E"] == 1][cv_col].median()), 4),
                    "beta_E_adj": round(fit_adj["params"]["is_E"], 4),
                    "se_E_adj": round(fit_adj["bse"]["is_E"], 4),
                    "p_hc3_adj": fit_adj["pvalues"]["is_E"],
                })
    z_df = pd.DataFrame(z_rows)
    for (dn, cl), idx_g in z_df.groupby(["metric_definition", "comparison"]).groups.items():
        z_df.loc[idx_g, "q_bh6_adj"] = bh_fdr(z_df.loc[idx_g, "p_hc3_adj"].to_numpy())
    z_df.to_csv(OUT_ST / "de_6zone_unified_areole_stats_v5.csv", index=False)

    # Whole-leaf Stage D vs E: compute BOTH Legacy Primary (n=54 / n=38 / E25 n=75) AND Unified D1 Closed Sensitivity (n=54 / n=38 / E25 n=36 strict same-definition!)
    de24 = master[(master["dataset"] == "cacao_ontogeny") & (master["stage"].isin(["D", "E"]))].copy().sort_values("physical_leaf_id").reset_index(drop=True)
    de24["is_E"] = (de24["stage"] == "E").astype(int)
    assert de24["whole_areole_cv_D1_closed"].notna().all(), "All 54 2024 D/E leaves must have D1 closed whole-leaf CV"
    e25_all = master[(master["dataset"] == "cacao_3genotypes") & (master["genotype"] == "SCA6")].copy().sort_values("physical_leaf_id").reset_index(drop=True)
    e25_d1 = e25_all[e25_all["whole_areole_cv_D1_closed"].notna()].copy().reset_index(drop=True)
    assert len(e25_all) == 75 and len(e25_d1) == 36

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed_log_v4.derive("de_5fold_cv", "SCA6_2024", 0))
    splits = list(skf.split(de24, de24["is_E"]))
    fold_ids = np.zeros(len(de24), dtype=int)
    for f_i, (_, te) in enumerate(splits):
        fold_ids[te] = f_i + 1

    oof_df = de24[["physical_leaf_id", "stage", "is_E", "capture_date", "date_provenance", "areole_cv", "whole_areole_cv_D1_closed", "g_med", "diag_od_major"]].copy()
    oof_df["cv_fold_id"] = fold_ids
    perm_rng = np.random.default_rng(seed_log_v4.derive("de_cv_perm", "SCA6_2024", 0))

    kd_mask = (de24["date_provenance"] == "verified_exif_date").to_numpy()
    kd = de24[kd_mask].copy().reset_index(drop=True)
    kd_dates = sorted(kd["capture_date"].unique().tolist())
    all_date_groups = sorted(de24["capture_date"].astype(str).unique().tolist())
    n_placeholder_d = int(((de24["date_provenance"] == "default_placeholder_2023_01_01") & (de24["is_E"] == 0)).sum())
    n_placeholder_e = int(((de24["date_provenance"] == "default_placeholder_2023_01_01") & (de24["is_E"] == 1)).sum())

    def eval_de_definition(def_tag: str, cv_col: str, e25_sub: pd.DataFrame, run_perm_rng):
        fit_de = ols_hc3_df(de24, cv_col, ["is_E", "log10_area", "diag_od_major", "g_med"])
        d_vals = de24[de24["is_E"] == 0][cv_col].to_numpy()
        e_vals = de24[de24["is_E"] == 1][cv_col].to_numpy()
        sd_pool = np.sqrt(((len(d_vals) - 1) * np.var(d_vals, ddof=1) + (len(e_vals) - 1) * np.var(e_vals, ddof=1)) / (len(d_vals) + len(e_vals) - 2))
        hedges_g = float((np.mean(e_vals) - np.mean(d_vals)) / sd_pool * (1.0 - 3.0 / (4.0 * (len(d_vals) + len(e_vals)) - 9.0)))

        mspecs = {
            "areole_cv_only": [cv_col],
            "geometry_only": [cv_col, "areole_median_mm2", "loop_density_per_cm2", "dv_minor_mm_per_mm2", "dv_major_mm_per_mm2", "cost_vol_per_area_um"],
            "od_only": ["diag_od_major", "g_med"],
            "combined": [cv_col, "areole_median_mm2", "loop_density_per_cm2", "dv_minor_mm_per_mm2", "dv_major_mm_per_mm2", "cost_vol_per_area_um", "diag_od_major", "g_med"],
        }
        cv_sum = {}
        comp_rows = []
        for mname, cols in mspecs.items():
            X = de24[cols].to_numpy(dtype=float)
            y = de24["is_E"].to_numpy(dtype=int)
            oof_p = np.zeros(len(de24), dtype=float)
            for tr, te in splits:
                pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
                pipe.fit(X[tr], y[tr])
                oof_p[te] = pipe.predict_proba(X[te])[:, 1]
            auc_obs = float(roc_auc_score(y, oof_p))
            oof_df[f"oof5fold_{def_tag}_{mname}"] = oof_p

            p_aucs = []
            for _ in range(500):
                yp = run_perm_rng.permutation(y)
                op = np.zeros(len(y), dtype=float)
                for tr, te in splits:
                    pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
                    pipe.fit(X[tr], yp[tr])
                    op[te] = pipe.predict_proba(X[te])[:, 1]
                p_aucs.append(float(roc_auc_score(yp, op)))
            p_perm = float((1 + sum(a >= auc_obs for a in p_aucs)) / 501.0)

            full_pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
            full_pipe.fit(X, y)
            e25_recall = float(np.mean(full_pipe.predict(e25_sub[cols].to_numpy(dtype=float)) == 1))

            Xk = kd[cols].to_numpy(dtype=float)
            yk = kd["is_E"].to_numpy(dtype=int)
            gk = kd["capture_date"].to_numpy()
            lodo_ver_p = np.full(len(kd), np.nan)
            for dt in kd_dates:
                te_m = gk == dt
                tr_m = ~te_m
                if len(np.unique(yk[tr_m])) == 2:
                    pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
                    pipe.fit(Xk[tr_m], yk[tr_m])
                    lodo_ver_p[te_m] = pipe.predict_proba(Xk[te_m])[:, 1]
            lodo_ver_auc = float(roc_auc_score(yk[np.isfinite(lodo_ver_p)], lodo_ver_p[np.isfinite(lodo_ver_p)]))
            full_lodo_col = np.full(len(de24), np.nan)
            full_lodo_col[kd_mask] = lodo_ver_p
            oof_df[f"lodo38_{def_tag}_{mname}"] = full_lodo_col

            ga = de24["capture_date"].astype(str).to_numpy()
            lodo_all_p = np.full(len(de24), np.nan)
            for dt in all_date_groups:
                te_m = ga == dt
                tr_m = ~te_m
                if len(np.unique(y[tr_m])) == 2:
                    pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
                    pipe.fit(X[tr_m], y[tr_m])
                    lodo_all_p[te_m] = pipe.predict_proba(X[te_m])[:, 1]
            lodo_all_auc = float(roc_auc_score(y[np.isfinite(lodo_all_p)], lodo_all_p[np.isfinite(lodo_all_p)]))

            cv_sum[mname] = {
                "metric_definition": def_tag,
                "oof_auc_5fold_n54": round(auc_obs, 6),
                "p_perm_500": round(p_perm, 4),
                "verified_date_lodo_n": int(np.isfinite(lodo_ver_p).sum()),
                "verified_date_lodo_n_dates": int(len(kd_dates)),
                "verified_date_lodo_auc": round(lodo_ver_auc, 6),
                "aux_incl_placeholder_lodo_n": int(np.isfinite(lodo_all_p).sum()),
                "aux_incl_placeholder_lodo_auc": round(lodo_all_auc, 6),
                "stageE2025_recall_same_def_n": int(len(e25_sub)),
                "stageE2025_recall_same_def": round(e25_recall, 4),
            }
            comp_rows.append({
                "metric_definition": def_tag,
                "areole_column": cv_col,
                "model": mname,
                "train_cohort_n": int(len(de24)),
                "lodo_verified_n": int(np.isfinite(lodo_ver_p).sum()),
                "lodo_verified_dates": int(len(kd_dates)),
                "e2025_test_n_same_def": int(len(e25_sub)),
                "D24_median": round(float(np.median(d_vals)), 5),
                "E24_median": round(float(np.median(e_vals)), 5),
                "E25_same_def_median": round(float(e25_sub[cv_col].median()), 5),
                "hedges_g_D24_E24": round(hedges_g, 4),
                "hc3_beta_E_adj": round(fit_de["params"]["is_E"], 5),
                "hc3_ci95_lo": round(fit_de["ci_lo"]["is_E"], 5),
                "hc3_ci95_hi": round(fit_de["ci_hi"]["is_E"], 5),
                "hc3_p_E_adj": fit_de["pvalues"]["is_E"],
                "deff_m10_rho02_p": deff_p_from_t(fit_de["tvalues"]["is_E"], fit_de["df_resid"], 10, 0.2),
                "oof_auc_5fold_n54": round(auc_obs, 6),
                "p_perm_500": round(p_perm, 4),
                "verified_lodo_auc_n38": round(lodo_ver_auc, 6),
                "aux_lodo_auc_n54": round(lodo_all_auc, 6),
                "stageE2025_recall_same_def": round(e25_recall, 4),
                "train_test_def_matched": True,
            })
        meta_reg = {
            "metric_definition": def_tag,
            "D24_median": round(float(np.median(d_vals)), 5),
            "E24_median": round(float(np.median(e_vals)), 5),
            "E25_same_def_n": int(len(e25_sub)),
            "E25_same_def_median": round(float(e25_sub[cv_col].median()), 5),
            "hedges_g_D24_vs_E24": round(hedges_g, 4),
            "hc3_beta_E": round(fit_de["params"]["is_E"], 5),
            "hc3_ci95": [round(fit_de["ci_lo"]["is_E"], 5), round(fit_de["ci_hi"]["is_E"], 5)],
            "hc3_p_E": fit_de["pvalues"]["is_E"],
            "deff_m10_rho02_p": deff_p_from_t(fit_de["tvalues"]["is_E"], fit_de["df_resid"], 10, 0.2),
            "cv_and_lodo_and_E2025_recall": cv_sum,
        }
        return meta_reg, comp_rows

    leg_de, leg_rows = eval_de_definition("legacy_whole_leaf_roi_component_cv", "areole_cv", e25_all, perm_rng)
    perm_rng_d1 = np.random.default_rng(seed_log_v5.derive("de_cv_perm_D1", "SCA6_2024", 0))
    d1_de, d1_rows = eval_de_definition("D1_closed_ge12px_le15pct_ddof0", "whole_areole_cv_D1_closed", e25_d1, perm_rng_d1)

    de_comp_df = pd.DataFrame(leg_rows + d1_rows)
    de_comp_df.to_csv(OUT_ST / "de_whole_leaf_legacy_vs_D1_comparison_v5.csv", index=False)
    oof_df.to_csv(OUT_ST / "de_cv_and_lodo_oof_predictions_v5.csv", index=False)

    wl_de = de_uni.drop_duplicates("physical_leaf_id")
    stats_out["stage_DE_heterogeneity"] = {
        "n_D24": int((de24["is_E"] == 0).sum()), "n_E24": int((de24["is_E"] == 1).sum()),
        "n_E25_legacy": int(len(e25_all)), "n_E25_D1_unified": int(len(e25_d1)),
        "n_verified_exif_2024": int(len(kd)), "n_verified_dates_2024": int(len(kd_dates)),
        "n_placeholder_2023_01_01": {"D": n_placeholder_d, "E": n_placeholder_e, "total": n_placeholder_d + n_placeholder_e},
        "legacy_primary": leg_de,
        "D1_closed_whole_leaf_sensitivity": d1_de,
        "zone_neg_contrast_total": int(de_uni["zone_neg_contrast_flag"].sum()),
        "zone_hf_fallback_total": int(de_uni["zone_hf_fallback_used"].sum()),
        "zone_q_lt_005_counts": {
            f"{dn}__{cl}": int((grp["q_bh6_adj"] < 0.05).sum())
            for (dn, cl), grp in z_df.groupby(["metric_definition", "comparison"])
        },
        "whole_leaf_proxy_medians": wl_de.groupby("cohort_de")[["whole_areole_cv_D1_closed", "whole_mean_od", "whole_meso_sigma_hf", "whole_vein_meso_delta_od", "whole_image_contrast_hf_ratio"]].median().round(5).to_dict(),
    }

    # 4. Intraspecific cacao (n=279), same-day ICS1 vs SCA6 (n=122), aligned TOST (n=104)
    c3g = master[master["dataset"] == "cacao_3genotypes"].copy()
    dm_mat = pd.get_dummies(c3g[["genotype", "capture_date"]].astype(str), drop_first=True).to_numpy(dtype=float)
    rank_full = int(np.linalg.matrix_rank(np.column_stack([np.ones(len(c3g)), dm_mat])))
    ncols_full = int(dm_mat.shape[1] + 1)

    shared_dates = ["2025-05-30", "2025-05-31", "2025-06-08"]
    sd_sub = c3g[(c3g["genotype"].isin(["ICS1", "SCA6"])) & (c3g["capture_date"].isin(shared_dates))].copy()
    sd_sub["is_SCA6"] = (sd_sub["genotype"] == "SCA6").astype(float)
    same_day_res = {}
    for col in ["log10_K_spec", "dv_minor_mm_per_mm2", "midrib33_K_ret_eta050", "log10_K_spec_damaged"]:
        f_sd = ols_hc3_df(sd_sub, col, ["is_SCA6", "log10_area"], cat_col="capture_date")
        same_day_res[col] = {"beta_SCA6": round(f_sd["params"]["is_SCA6"], 4), "hc3_se": round(f_sd["bse"]["is_SCA6"], 4), "p_hc3": f_sd["pvalues"]["is_SCA6"]}

    sca_cy = master[((master["dataset"] == "cacao_ontogeny") & (master["stage"] == "E")) | ((master["dataset"] == "cacao_3genotypes") & (master["genotype"] == "SCA6"))].copy()
    sca_cy["is_2025"] = (sca_cy["dataset"] == "cacao_3genotypes").astype(float)
    tost_rows = []
    for col, delta, unit_lbl in [
        ("midrib33_K_ret_eta050", 0.05, "fraction (+-5 pp)"),
        ("dv_total_mm_per_mm2", 0.25, "mm/mm^2 (+-0.25)"),
        ("loop_density_per_cm2", 20.0, "loops/cm^2 (+-20)"),
        ("log10_K_spec", 0.15, "log10 units (~+-41% factor)"),
        ("areole_cv", 0.15, "legacy CV units (+-0.15)"),
    ]:
        for est_lbl, xcols in [("unadjusted_hc3", ["is_2025"]), ("area_adjusted_hc3", ["is_2025", "log10_area"])]:
            fit_obj = ols_hc3_df(sca_cy, col, xcols)
            b, se, dfr = fit_obj["params"]["is_2025"], fit_obj["bse"]["is_2025"], fit_obj["df_resid"]
            p_tost = max(float(stats.t.sf((b + delta) / max(se, 1e-18), dfr)), float(stats.t.cdf((b - delta) / max(se, 1e-18), dfr)))
            t90 = float(stats.t.ppf(0.95, dfr))
            tost_rows.append({
                "metric": col, "estimand": est_lbl, "equiv_bound_delta": delta, "bound_meaning": unit_lbl,
                "beta_2025_minus_2024": round(b, 5), "hc3_se": round(se, 5),
                "ci90_lo": round(b - t90 * se, 5), "ci90_hi": round(b + t90 * se, 5),
                "p_diff_twosided": fit_obj["pvalues"]["is_2025"], "p_tost": p_tost,
                "equiv_supported_alpha005": bool(p_tost < 0.05),
            })
    tost_df = pd.DataFrame(tost_rows)
    tost_df.to_csv(OUT_ST / "tost_crossyear_aligned_v5.csv", index=False)

    stats_out["intraspecific_and_crossyear"] = {
        "n_cacao_3genotypes": int(len(c3g)), "genotype_counts": c3g["genotype"].value_counts().to_dict(),
        "design_matrix_rank": rank_full, "design_matrix_cols": ncols_full, "rank_deficient": bool(rank_full < ncols_full),
        "same_day_ICS1_vs_SCA6_n": int(len(sd_sub)), "same_day_ICS1_vs_SCA6": same_day_res,
        "sca6_crossyear_n": int(len(sca_cy)),
        "tost_summary": tost_df[tost_df["estimand"] == "area_adjusted_hc3"].set_index("metric")[["beta_2025_minus_2024", "p_diff_twosided", "p_tost", "equiv_supported_alpha005"]].to_dict("index"),
    }

    # 5. Two-species overlap (n=332) + Species x Area slopes + Rank-Preservation Sensitivity Table
    ov = master[(((master["species"] == "Theobroma_cacao") & (master["stage"] == "E")) | (master["species"] == "Coffea_arabica")) & master["inner_area_mm2"].between(2500, 8500)].copy()
    ov["is_cacao"] = (ov["species"] == "Theobroma_cacao").astype(float)
    ov_prist = ov[ov["is_pristine"]].copy()

    slope_rows = []
    ov_summary = {}
    for col in [
        "midrib33_K_ret_eta050", "midrib33_K_ret_eta005", "midrib33_K_ret_eta200",
        "midrib33_K_ret_r3", "midrib33_K_ret_edgelen", "midrib33_K_ret_common_gox", "midrib33_K_ret_fixed25",
        "midrib20_K_ret_eta050", "midrib50_K_ret_eta050", "midrib67_K_ret_eta050",
        "log10_K_spec", "log10_K_spec_damaged", "leaf_aspect_ratio", "dv_minor_mm_per_mm2", "loop_density_per_cm2",
    ]:
        f_add = ols_hc3_df(ov, col, ["is_cacao", "log10_area"])
        f_int = ols_hc3_df(ov, col, ["is_cacao", "log10_area"], interaction=("is_cacao", "log10_area"))
        f_pri = ols_hc3_df(ov_prist, col, ["is_cacao", "log10_area"])
        b_a, se_a, dfr = f_add["params"]["is_cacao"], f_add["bse"]["is_cacao"], f_add["df_resid"]
        tcrit = float(stats.t.ppf(0.975, dfr))
        b0, bi = f_int["params"]["is_cacao"], f_int["params"]["is_cacao:log10_area"]
        row_s = {
            "endpoint": col, "n_all": int(len(ov)),
            "cacao_median": round(float(ov[ov["is_cacao"] == 1][col].median()), 4),
            "coffee_median": round(float(ov[ov["is_cacao"] == 0][col].median()), 4),
            "additive_beta_cacao": round(b_a, 5), "additive_se_hc3": round(se_a, 5),
            "additive_ci_lo": round(b_a - tcrit * se_a, 5), "additive_ci_hi": round(b_a + tcrit * se_a, 5),
            "additive_p_hc3": f_add["pvalues"]["is_cacao"],
            "pristine_p_hc3": f_pri["pvalues"]["is_cacao"],
            "deff_m10_rho02_p": deff_p_from_t(f_add["tvalues"]["is_cacao"], dfr, 10, 0.2),
            "interaction_slope_beta": round(bi, 4), "interaction_p_hc3": f_int["pvalues"]["is_cacao:log10_area"],
            "contrast_at_3000mm2": round(b0 + bi * np.log10(3000.0), 4),
            "contrast_at_5000mm2": round(b0 + bi * np.log10(5000.0), 4),
            "contrast_at_7500mm2": round(b0 + bi * np.log10(7500.0), 4),
        }
        slope_rows.append(row_s)
        ov_summary[col] = row_s
    pd.DataFrame(slope_rows).to_csv(OUT_ST / "species_x_area_slope_diagnostics_v5.csv", index=False)

    f_ks_int = ov_summary["log10_K_spec"]
    f_ks_dmg = ov_summary["log10_K_spec_damaged"]
    adj_ratio_dmg = float(10.0 ** f_ks_dmg["additive_beta_cacao"])
    adj_ratio_dmg_lo = float(10.0 ** f_ks_dmg["additive_ci_lo"])
    adj_ratio_dmg_hi = float(10.0 ** f_ks_dmg["additive_ci_hi"])
    adj_ratio_int_cof_over_cac = float(10.0 ** (-f_ks_int["additive_beta_cacao"]))
    adj_ratio_int_lo = float(10.0 ** (-f_ks_int["additive_ci_hi"]))
    adj_ratio_int_hi = float(10.0 ** (-f_ks_int["additive_ci_lo"]))

    sens_rows = []
    for lbl, col_k, scope in [
        ("Canonical (eta_nom=0.50, r^4, Voronoi, s=0.33, local_caliber)", "midrib33_K_ret_eta050", "All 332 overlap"),
        ("Low outside-xylem (eta_nom=0.05)", "midrib33_K_ret_eta005", "All 332 overlap"),
        ("High outside-xylem (eta_nom=2.00)", "midrib33_K_ret_eta200", "All 332 overlap"),
        ("Conductance exponent p=3 (r^3 multigraph)", "midrib33_K_ret_r3", "All 332 overlap"),
        ("Edge-length demand weights", "midrib33_K_ret_edgelen", "All 332 overlap"),
        ("Common absolute g_ox per mm^2", "midrib33_K_ret_common_gox", "All 332 overlap"),
        ("Fixed 2.5% backbone-length cut radius", "midrib33_K_ret_fixed25", "All 332 overlap"),
        ("Cut position s=0.20 (proximal)", "midrib20_K_ret_eta050", "All 332 overlap"),
        ("Cut position s=0.50 (mid-blade)", "midrib50_K_ret_eta050", "All 332 overlap"),
        ("Cut position s=0.67 (distal)", "midrib67_K_ret_eta050", "All 332 overlap"),
    ]:
        s = ov_summary[col_k]
        sens_rows.append({
            "sensitivity_axis": lbl, "scope": scope,
            "cacao_median": s["cacao_median"], "coffee_median": s["coffee_median"],
            "cacao_minus_coffee_beta_pp": round(s["additive_beta_cacao"] * 100.0, 2),
            "ci95_lo_pp": round(s["additive_ci_lo"] * 100.0, 2),
            "ci95_hi_pp": round(s["additive_ci_hi"] * 100.0, 2),
            "p_hc3": s["additive_p_hc3"], "p_pristine": s["pristine_p_hc3"], "p_deff_m10_rho02": s["deff_m10_rho02_p"],
            "direction": "Cacao > Coffee" if s["additive_beta_cacao"] > 0 else "Coffee > Cacao",
        })
    b10 = c42_5[(c42_5["zone"] == "basal_lamina") & (np.isclose(c42_5["nominal_area_frac"], 0.10))].iloc[0]
    sens_rows.append({
        "sensitivity_axis": "Reversal boundary: 10% basal-lamina lesion (82 tight pairs)", "scope": "Matched <=5% (n=82 pairs)",
        "cacao_median": b10["cacao_median_Kret"], "coffee_median": b10["coffee_median_Kret"],
        "cacao_minus_coffee_beta_pp": b10["paired_median_diff_pp"],
        "ci95_lo_pp": b10["paired_median_ci_lo_pp"], "ci95_hi_pp": b10["paired_median_ci_hi_pp"],
        "p_hc3": b10["p_wilcoxon"], "p_pristine": np.nan, "p_deff_m10_rho02": np.nan,
        "direction": "Coffee > Cacao (REVERSAL)",
    })
    worst_p_row = pert_cont.loc[pert_cont["cacao_minus_coffee_Kret_median_pp"].idxmin()]
    sens_rows.append({
        "sensitivity_axis": f"Worst-case optical perturbation ({worst_p_row['perturbation']})", "scope": "36-leaf audit subset",
        "cacao_median": worst_p_row["cacao_Kret_median"], "coffee_median": worst_p_row["coffee_Kret_median"],
        "cacao_minus_coffee_beta_pp": worst_p_row["cacao_minus_coffee_Kret_median_pp"],
        "ci95_lo_pp": worst_p_row["cacao_minus_coffee_boot_ci_lo_pp"], "ci95_hi_pp": worst_p_row["cacao_minus_coffee_boot_ci_hi_pp"],
        "p_hc3": np.nan, "p_pristine": np.nan, "p_deff_m10_rho02": np.nan,
        "direction": "Cacao > Coffee" if worst_p_row["cacao_minus_coffee_Kret_median_pp"] > 0 else "Coffee > Cacao",
    })
    pd.DataFrame(sens_rows).to_csv(OUT_ST / "sensitivity_boundary_summary_v5.csv", index=False)

    k_ratio_cof_cac = float(ov[ov["is_cacao"] == 0]["K_spec_eta050"].median() / ov[ov["is_cacao"] == 1]["K_spec_eta050"].median())
    kdmg_ratio_cac_cof = float(ov[ov["is_cacao"] == 1]["K_spec_damaged_mid33_eta050"].median() / ov[ov["is_cacao"] == 0]["K_spec_damaged_mid33_eta050"].median())
    stats_out["two_species_overlap"] = {
        "n_all": int(len(ov)), "n_cacao": int((ov["is_cacao"] == 1).sum()), "n_coffee": int((ov["is_cacao"] == 0).sum()),
        "n_pristine": int(len(ov_prist)),
        "coffee_over_cacao_intact_Kspec_median_ratio": round(k_ratio_cof_cac, 3),
        "coffee_over_cacao_intact_Kspec_adj_geom_ratio": round(adj_ratio_int_cof_over_cac, 3),
        "coffee_over_cacao_intact_Kspec_adj_ci95": [round(adj_ratio_int_lo, 3), round(adj_ratio_int_hi, 3)],
        "cacao_over_coffee_damaged_Kspec_median_ratio": round(kdmg_ratio_cac_cof, 3),
        "cacao_over_coffee_damaged_Kspec_adj_geom_ratio": round(adj_ratio_dmg, 4),
        "cacao_over_coffee_damaged_Kspec_adj_ci95": [round(adj_ratio_dmg_lo, 4), round(adj_ratio_dmg_hi, 4)],
        "f_sup_median_cacao": round(float(ov[ov["is_cacao"] == 1]["midrib33_f_sup_eta050"].median()), 4),
        "f_sup_median_coffee": round(float(ov[ov["is_cacao"] == 0]["midrib33_f_sup_eta050"].median()), 4),
        "R_ox_over_R_vein_intact_median_cacao": round(float(ov[ov["is_cacao"] == 1]["R_ox_over_R_vein_intact_eta050"].median()), 3),
        "R_ox_over_R_vein_intact_median_coffee": round(float(ov[ov["is_cacao"] == 0]["R_ox_over_R_vein_intact_eta050"].median()), 3),
        "endpoints": ov_summary,
    }

    # 6. Multi-center breach probability, PAIR-CLUSTERED CR1 inference, & Same-Basis Nested Spline CV
    leaf_to_pair = {}
    for _, pr in p5.iterrows():
        leaf_to_pair[str(pr["cacao_id"])] = str(pr["pair_id"])
        leaf_to_pair[str(pr["coffee_id"])] = str(pr["pair_id"])

    mc_m = mc_raw.merge(master[["physical_leaf_id", "bypass_cond_share", "cut_energy_burden", "leaf_aspect_ratio"]], on="physical_leaf_id", how="left")
    mc_m["pair_id"] = mc_m["physical_leaf_id"].map(leaf_to_pair)
    assert mc_m["pair_id"].notna().all() and mc_m["pair_id"].nunique() == len(p5)
    mc_m["is_cacao"] = (mc_m["species"] == "Theobroma_cacao").astype(float)
    mc_m["log_dist_bb"] = np.log10(np.maximum(mc_m["dist_to_backbone_mm"], 0.1))

    no_hit = mc_m[mc_m["backbone_hit"] == 0].copy()
    hit_df = mc_m[mc_m["backbone_hit"] == 1].copy()

    cl_rows = []
    mc_cl_store = {}
    for subset_lbl, sub_df in [("pre_hit_backbone_spared", no_hit), ("post_hit_backbone_breached", hit_df)]:
        xcols = ["is_cacao", "realized_area_frac", "log_dist_bb"]
        X_s = np.column_stack([np.ones(len(sub_df))] + [sub_df[c].to_numpy(dtype=float) for c in xcols])
        y_s = sub_df["K_ret"].to_numpy(dtype=float)
        cnames = ["const"] + xcols
        fit_pair = ols_cr1_cluster_fit(y_s, X_s, sub_df["pair_id"].to_numpy(), cnames)
        fit_leaf = ols_cr1_cluster_fit(y_s, X_s, sub_df["physical_leaf_id"].to_numpy(), cnames)
        boot_pair = pair_cluster_bootstrap_ols(sub_df, "K_ret", xcols, "pair_id", "is_cacao",
                                               seed_log_v4.derive("mc_pair_boot5000", subset_lbl), n_boot=5000)
        mc_cl_store[subset_lbl] = {"pair_cr1": fit_pair, "leaf_cr1": fit_leaf, "pair_boot5000": boot_pair}
        for est_lbl, b_pp, se_pp, lo_pp, hi_pp, pval, ncl, df_c in [
            ("Pair_CR1_Primary_82pairs", fit_pair["params"]["is_cacao"] * 100, fit_pair["bse"]["is_cacao"] * 100, fit_pair["ci_lo"]["is_cacao"] * 100, fit_pair["ci_hi"]["is_cacao"] * 100, fit_pair["pvalues"]["is_cacao"], fit_pair["n_clusters"], fit_pair["df_cluster"]),
            ("Pair_Bootstrap_5000reps", boot_pair["beta_point"] * 100, boot_pair["boot_se"] * 100, boot_pair["ci_lo"] * 100, boot_pair["ci_hi"] * 100, np.nan, boot_pair["n_clusters"], boot_pair["n_clusters"] - 1),
            ("Leaf_CR1_Sensitivity_164leaves", fit_leaf["params"]["is_cacao"] * 100, fit_leaf["bse"]["is_cacao"] * 100, fit_leaf["ci_lo"]["is_cacao"] * 100, fit_leaf["ci_hi"]["is_cacao"] * 100, fit_leaf["pvalues"]["is_cacao"], fit_leaf["n_clusters"], fit_leaf["df_cluster"]),
        ]:
            cl_rows.append({
                "subset": subset_lbl, "n_simulated_lesions": int(len(sub_df)),
                "estimator": est_lbl, "n_clusters": int(ncl), "df": int(df_c),
                "beta_cacao_pp": round(float(b_pp), 4), "se_pp": round(float(se_pp), 4),
                "ci95_lo_pp": round(float(lo_pp), 4), "ci95_hi_pp": round(float(hi_pp), 4),
                "p_value": float(pval) if np.isfinite(pval) else np.nan,
            })
    pd.DataFrame(cl_rows).to_csv(OUT_ST / "multicenter_cluster_inference_v5.csv", index=False)

    hit_by_scale = []
    idx_mcl = mc_leaf.set_index(["physical_leaf_id", "nominal_area_frac"])
    for sc in sorted(mc_leaf["nominal_area_frac"].unique()):
        hc_v = np.array([float(idx_mcl.loc[(r["cacao_id"], sc), "hit_prob"]) for _, r in p5.iterrows()])
        hf_v = np.array([float(idx_mcl.loc[(r["coffee_id"], sc), "hit_prob"]) for _, r in p5.iterrows()])
        kc_v = np.array([float(idx_mcl.loc[(r["cacao_id"], sc), "mean_Kret"]) for _, r in p5.iterrows()])
        kf_v = np.array([float(idx_mcl.loc[(r["coffee_id"], sc), "mean_Kret"]) for _, r in p5.iterrows()])
        dh = hc_v - hf_v
        dk = (kc_v - kf_v) * 100.0
        hit_by_scale.append({
            "nominal_area_frac": float(sc), "n_pairs": int(len(p5)),
            "cacao_mean_hit_prob": round(float(hc_v.mean()), 4), "coffee_mean_hit_prob": round(float(hf_v.mean()), 4),
            "paired_diff_hit_prob_mean": round(float(dh.mean()), 4),
            "p_wilcoxon_hit_prob": float(stats.wilcoxon(dh).pvalue) if np.any(np.abs(dh) > 1e-12) else 1.0,
            "cacao_mean_Kret": round(float(kc_v.mean()), 4), "coffee_mean_Kret": round(float(kf_v.mean()), 4),
            "paired_diff_mean_Kret_pp": round(float(dk.mean()), 3),
            "p_wilcoxon_mean_Kret": float(stats.wilcoxon(dk).pvalue) if np.any(np.abs(dk) > 1e-12) else 1.0,
        })

    gkf = GroupKFold(n_splits=5)
    y_mc = mc_m["K_ret"].to_numpy(dtype=float)
    groups = mc_m["physical_leaf_id"].to_numpy()
    mc_splits = list(gkf.split(mc_m, y_mc, groups))
    spline_cols = ["realized_area_frac", "log_dist_bb", "r_lesion_mm"]
    nested_specs = [
        ("N1_SplineBase_GeomOnly", spline_cols, []),
        ("N2_SplineBase_Plus_BackboneHit", spline_cols, ["backbone_hit"]),
        ("N3_SplineBase_Plus_Hit_Species_Bypass", spline_cols, ["backbone_hit", "is_cacao", "bypass_cond_share", "cut_energy_burden"]),
    ]
    mc_cv = {}
    fold_rows = []
    mc_oof_df = mc_m[["physical_leaf_id", "pair_id", "species", "center_id", "nominal_area_frac", "backbone_hit", "K_ret"]].copy()
    fold_vec = np.zeros(len(mc_m), dtype=int)
    for fi, (_, te) in enumerate(mc_splits):
        fold_vec[te] = fi + 1
    mc_oof_df["group_fold"] = fold_vec
    for m_lbl, s_cols, extra_cols in nested_specs:
        use_cols = s_cols + extra_cols
        X_df = mc_m[use_cols].copy()
        oof_m = np.zeros(len(mc_m), dtype=float)
        for fi, (tr, te) in enumerate(mc_splits):
            tfs = [("spline", make_pipeline(StandardScaler(), SplineTransformer(n_knots=5, degree=3)), list(range(len(s_cols))))]
            if extra_cols:
                tfs.append(("extra", StandardScaler(), list(range(len(s_cols), len(use_cols)))))
            pipe = make_pipeline(ColumnTransformer(tfs), RidgeCV(alphas=np.logspace(-3, 3, 25)))
            pipe.fit(X_df.iloc[tr].to_numpy(dtype=float), y_mc[tr])
            pred_te = pipe.predict(X_df.iloc[te].to_numpy(dtype=float))
            oof_m[te] = pred_te
            fold_rows.append({
                "model": m_lbl, "fold": fi + 1, "n_test_lesions": int(len(te)),
                "n_test_leaves": int(len(np.unique(groups[te]))),
                "fold_r2": float(r2_score(y_mc[te], pred_te)),
                "fold_rmse": float(np.sqrt(mean_squared_error(y_mc[te], pred_te))),
            })
        mc_oof_df[f"oof_{m_lbl}"] = oof_m
        mc_cv[m_lbl] = {"oof_r2": round(float(r2_score(y_mc, oof_m)), 6), "oof_rmse": round(float(np.sqrt(mean_squared_error(y_mc, oof_m))), 6)}
    pd.DataFrame(fold_rows).to_csv(OUT_ST / "multicenter_nested_cv_folds_v5.csv", index=False)
    mc_oof_df.to_csv(OUT_ST / "multicenter_nested_cv_oof_v5.csv", index=False)

    post_cr1 = mc_cl_store["post_hit_backbone_breached"]["pair_cr1"]
    post_boot = mc_cl_store["post_hit_backbone_breached"]["pair_boot5000"]
    pre_cr1 = mc_cl_store["pre_hit_backbone_spared"]["pair_cr1"]
    mc_summary = {
        "n_matched_pairs_5pct": int(len(p5)), "n_leaves": int(mc_m["physical_leaf_id"].nunique()),
        "n_centers_total": int(mc_m[["physical_leaf_id", "center_id"]].drop_duplicates().shape[0]),
        "n_total_simulated_lesions": int(len(mc_m)),
        "no_hit_n": int(len(no_hit)),
        "no_hit_Kret_le_090_count": int((no_hit["K_ret"] <= 0.90).sum()),
        "no_hit_Kret_le_090_pct": round(float((no_hit["K_ret"] <= 0.90).mean() * 100.0), 2),
        "no_hit_cacao_median_Kret": round(float(no_hit[no_hit["is_cacao"] == 1]["K_ret"].median()), 4),
        "no_hit_coffee_median_Kret": round(float(no_hit[no_hit["is_cacao"] == 0]["K_ret"].median()), 4),
        "hit_n": int(len(hit_df)),
        "hit_cacao_median_Kret": round(float(hit_df[hit_df["is_cacao"] == 1]["K_ret"].median()), 4),
        "hit_coffee_median_Kret": round(float(hit_df[hit_df["is_cacao"] == 0]["K_ret"].median()), 4),
        "pre_hit_pair_cr1_beta_pp": round(pre_cr1["params"]["is_cacao"] * 100.0, 3),
        "pre_hit_pair_cr1_p": pre_cr1["pvalues"]["is_cacao"],
        "post_hit_pair_cr1_beta_pp": round(post_cr1["params"]["is_cacao"] * 100.0, 3),
        "post_hit_pair_cr1_ci95_pp": [round(post_cr1["ci_lo"]["is_cacao"] * 100.0, 3), round(post_cr1["ci_hi"]["is_cacao"] * 100.0, 3)],
        "post_hit_pair_cr1_p": post_cr1["pvalues"]["is_cacao"],
        "post_hit_pair_cr1_df": post_cr1["df_cluster"],
        "post_hit_pair_boot5000_ci95_pp": [round(post_boot["ci_lo"] * 100.0, 3), round(post_boot["ci_hi"] * 100.0, 3)],
        "hit_prob_by_scale_5pct_pairs": hit_by_scale,
        "same_basis_nested_groupkfold_cv": mc_cv,
    }
    (OUT_ST / "multicenter_breach_models_v5.json").write_text(json.dumps(mc_summary, indent=2), encoding="utf-8")

    # 7. + B1 Near-Severing Summary, Donor CDF Conserved Paired Means + B3 Incremental CIs, & B2 Stratum Controls
    b1_sum = b1_grid.groupby(["species", "attenuation_phi"]).agg(
        n_leaves=("physical_leaf_id", "count"),
        median_K_over_K0=("K_over_K0", "median"),
        median_realized_loss_frac=("realized_loss_frac", "median"),
        median_linear_energy_pred=("first_order_energy_pred_loss", "median"),
        median_realized_over_linear_ratio=("realized_over_linear_ratio", "median"),
        median_nonlinear_excess_loss=("nonlinear_excess_loss", "median"),
        median_noncut_edge_power_ratio=("noncut_edge_power_ratio", "median"),
        median_noncut_power_vs_base_ratio=("noncut_power_vs_base_ratio", "median"),
        median_distal_sink_flux_rel_base=("distal_sink_flux_rel_base", "median"),
        median_distal_source_connected_frac=("distal_source_connected_frac", "median"),
        max_solver_residual_over_K0=("solver_residual_over_K0", "max"),
    ).reset_index()
    b1_sum.to_csv(OUT_ST / "near_severing_summary_by_phi_v5.csv", index=False)

    # Donor CDF allocation summary (radius-defined stratum names + conserved paired means SEPARATED from paired & marginal medians!)
    stratum_rename = {
        "backbone": "backbone",
        "lateral_top10pct_nonbb": "top_decile_nonbb",
        "minor_bot90pct_nonbb": "remaining90_nonbb",
    }
    cf_cdf_v5 = cf_cdf.copy()
    cf_cdf_v5["stratum"] = cf_cdf_v5["stratum"].map(stratum_rename)
    cf_cdf_v5["exact_vol_delta_pp"] = (cf_cdf_v5["vol_share_after"] - cf_cdf_v5["vol_share_before"]) * 100.0
    cdf_sum = cf_cdf_v5.groupby(["species", "model", "stratum"]).agg(
        n_leaves=("physical_leaf_id", "count"),
        paired_mean_vol_share_before=("vol_share_before", "mean"),
        paired_mean_vol_share_after=("vol_share_after", "mean"),
        paired_mean_vol_share_delta_pp=("exact_vol_delta_pp", "mean"),
        marginal_median_vol_share_before=("vol_share_before", "median"),
        marginal_median_vol_share_after=("vol_share_after", "median"),
        paired_median_vol_share_delta_pp=("exact_vol_delta_pp", "median"),
        median_r_um_before=("median_r_um_before", "median"),
        median_r_um_after=("median_r_um_after", "median"),
        median_postcut_energy_before=("postcut_energy_share_before", "median"),
        median_postcut_energy_after=("postcut_energy_share_after", "median"),
    ).reset_index()
    for col_r in ["paired_mean_vol_share_before", "paired_mean_vol_share_after", "marginal_median_vol_share_before", "marginal_median_vol_share_after", "median_postcut_energy_before", "median_postcut_energy_after"]:
        cdf_sum[col_r] = cdf_sum[col_r].round(5)
    for col_r in ["paired_mean_vol_share_delta_pp", "paired_median_vol_share_delta_pp"]:
        cdf_sum[col_r] = cdf_sum[col_r].round(4)
    for col_r in ["median_r_um_before", "median_r_um_after"]:
        cdf_sum[col_r] = cdf_sum[col_r].round(2)
    # Verify conserved zero-sum paired means across the 3 strata!
    for (sp, md), grp in cdf_sum.groupby(["species", "model"]):
        s_pp = float(grp["paired_mean_vol_share_delta_pp"].sum())
        assert abs(s_pp) < 0.01, f"Donor paired-mean budget not zero-sum for {sp}/{md}: {s_pp}"
    cdf_sum.to_csv(OUT_ST / "donor_cdf_allocation_summary_v5.csv", index=False)

    # B3 per-species incremental Delta R^2 & fixed-OOF bootstrap 95% CIs (!)
    b3_ci_df = compute_b3_incremental_cis(sur_oof, seed_log_v5, n_boot=5000)
    b3_ci_df.to_csv(OUT_ST / "surrogate_B3_incremental_ci_v5.csv", index=False)

    stats_out["multicenter_and_42cond"] = {
        "matching": mbal, "multicenter": mc_summary,
        "exposure_consequence_decomposition": exp_df.to_dict("records"),
        "key_42cond_5pct": c42_5[c42_5["nominal_area_frac"].isin([0.05, 0.10, 0.20])].to_dict("records"),
    }
    stats_out["counterfactuals_surrogate_and_b1_b2"] = {
        "factorial_and_absflow": cf_fac,
        "b1_near_severing_summary": b1_sum.to_dict("records"),
        "b1_verification_and_cv": b1_verif,
        "donor_cdf_allocation_summary": cdf_sum.to_dict("records"),
        "b2_stratum_controlled_coffee": b2_sum.to_dict("records"),
        "heldout_surrogate_ablations": sur_cv.to_dict("records"),
        "b3_incremental_by_species": b3_ci_df.to_dict("records"),
    }

    # 8. SI OT Diagnostics RECOMPUTED STRICTLY FROM RETAINED CSVs inside revision_v5/data/si_ot/
    ot_all = pd.read_csv(OUT_OT / "ot_v2_converged_30leaves.csv")
    v2_ot_diag = json.loads((OUT_OT / "ot_v2_diagnostics_and_recovery.json").read_text(encoding="utf-8"))
    v2_ot_out = pd.read_csv(OUT_OT / "ot_v2_out_of_model_audit.csv")
    v2_ot_m = v2_ot_out.merge(hyd[["physical_leaf_id", "midrib33_K_ret_fixed25"]], on="physical_leaf_id", how="left")
    n_out_k_matched = int(((v2_ot_m["midrib33_K_ret_fixed25"] < v2_ot_m["ot_midrib33_K_ret_min"]) | (v2_ot_m["midrib33_K_ret_fixed25"] > v2_ot_m["ot_midrib33_K_ret_max"])).sum())

    prim_ot = ot_all[ot_all["sweep_type"] == "primary_fixed_gamma_0.667"]
    s137_ot = ot_all[ot_all["sweep_type"] == "seed_137_check"]
    v_lb_min = int((ot_all["ot_n_active_edges"] - ot_all["ot_betti_1"] + 1).min())
    v_lb_max = int((ot_all["ot_n_active_edges"] - ot_all["ot_betti_1"] + 1).max())
    n_conv_ot = int(prim_ot["converged"].sum())
    n_tot_ot = int(len(prim_ot))

    grid_l = np.linspace(0.0, 1.0, 201)
    tr_errs, tr_true, tr_est = [], [], []
    for lid, g137 in s137_ot.groupby("physical_leaf_id"):
        gp = prim_ot[prim_ot["physical_leaf_id"] == lid].sort_values("lambda")
        lams, lp, kr = gp["lambda"].to_numpy(), gp["ot_loopiness"].to_numpy(), gp["ot_midrib33_K_ret"].to_numpy()
        glp, gkr = np.interp(grid_l, lams, lp), np.interp(grid_l, lams, kr)
        for _, r in g137.iterrows():
            d = ((glp - r["ot_loopiness"]) / max(np.ptp(lp), 1e-4)) ** 2 + ((gkr - r["ot_midrib33_K_ret"]) / max(np.ptp(kr), 1e-4)) ** 2
            est = float(grid_l[np.argmin(d)])
            tr_true.append(float(r["lambda"]))
            tr_est.append(est)
            tr_errs.append(abs(est - float(r["lambda"])))
    xfer_mae = float(np.mean(tr_errs))
    xfer_rho = float(stats.spearmanr(tr_true, tr_est).statistic)

    si_ot = {
        "placement": "Supplementary Information (implementation-scoped coarse-lattice benchmark)",
        "historical_generator_script": "historical_ot/v2_04_spatial_DE_and_converged_ot.py",
        "lattice_geometry": "Perturbed hexagonal-grid Delaunay mesh inside real leaf outlines (rasterized at 4 px/mm, n_grid_pts=1100)",
        "active_vertex_lower_bound_from_csv": [v_lb_min, v_lb_max],
        "seeds_present_in_csv": sorted(int(x) for x in ot_all["seed"].unique()),
        "volume_cost_exponent_gamma_cost": 0.5,
        "fixed_update_exponent_alpha_upd": round(2.0 / 3.0, 4),
        "primary_sweep_runs": n_tot_ot,
        "primary_converged_runs": n_conv_ot,
        "convergence_pct": round(100.0 * n_conv_ot / n_tot_ot, 1),
        "seed137_check_runs": int(len(s137_ot)),
        "post_damping_budget_max_err": float(prim_ot["budget_rel_err"].max()),
        "out_of_Kret_range_matched_fixed25_cut_n": n_out_k_matched,
        "out_of_Kret_range_matched_fixed25_cut": f"{n_out_k_matched}/30",
        "self_roundtrip_5pct_noise_MAE": float(v2_ot_diag["synthetic_recovery_5pct_noise"]["combined_loop_Kret_MAE"]),
        "seed137_to_seed42_transfer_MAE": round(xfer_mae, 4),
        "seed137_to_seed42_transfer_rho": round(xfer_rho, 4),
    }
    (OUT_OT / "si_ot_benchmark_summary_v5.json").write_text(json.dumps(si_ot, indent=2), encoding="utf-8")
    stats_out["si_ot_benchmark"] = si_ot

    (OUT_ST / "v5_master_statistics.json").write_text(json.dumps(stats_out, indent=2), encoding="utf-8")

    # 9. Build Expanded 38-Claim Executable claim_registry_v5.csv (!)
    src_hashes = {}
    def get_hash(rel_p: str) -> str:
        if rel_p not in src_hashes:
            src_hashes[rel_p] = sha256_file(REV5 / rel_p)
        return src_hashes[rel_p]

    claims = []
    def add_c(cid, section, estimand, val, num_val, tol, ci_or_range, p_or_q, src_rel, reducer_spec: dict, status="EXECUTED_PASS", note=""):
        claims.append({
            "claim_id": cid, "section": section, "estimand": estimand,
            "value": str(val), "numeric_val": num_val, "tol": tol,
            "ci_or_range": str(ci_or_range), "p_or_q": str(p_or_q),
            "source_file": src_rel, "source_sha256": get_hash(src_rel),
            "reducer_spec": json.dumps(reducer_spec, separators=(",", ":")),
            "audit_status": status, "scope_note": note,
        })

    # C01-C28 (core locked claims)
    add_c("C01_TOTAL_LEAVES", "Cohort", "Total curated physical leaves", 706, 706.0, 0.0, "366 cacao / 340 coffee", "NA",
          "data/stats/master_706leaves_v5.csv", {"op": "csv_row_count"})
    add_c("C02_QC_SENSITIVITY_SUBSET", "Cohort", "QC sensitivity subset (solidity>=0.90, no check_ image-review flag; stitching flags retained)", int(master["is_pristine"].sum()), float(master["is_pristine"].sum()), 0.0, f"{int(master['is_pristine'].sum())}/706", "NA",
          "data/stats/master_706leaves_v5.csv", {"op": "csv_filter_count", "col": "is_pristine", "eq": True})
    add_c("C03_MULTIGRAPH_PARALLEL_VOL_MAX", "Physics", "Max |volume drift| caused by legacy r^4 parallel collapse across 706 leaves (%)",
          f"{mg_sum['vol_rel_diff_pct_max_abs']:.2f}%", float(mg_sum["vol_rel_diff_pct_max_abs"]), 0.02,
          f"median={mg_sum['vol_rel_diff_pct_median']:.3f}%; n_leaves_with_parallel={mg_sum['n_leaves_with_parallel_edges']}/706; K4_max={mg_sum['K4_intact_rel_diff_pct_max_abs']:.4f}%",
          "NA", "data/hydraulics/multigraph_vs_collapsed_706leaves_v4.csv",
          {"op": "csv_col_max_abs", "col": "vol_rel_diff_pct"}, "METHOD_FIXED")
    add_c("C04_GATE_H1_PRIMARY_IDENTITY", "Observability", "Same-primary-shot saved .npz vs raw re-extraction max |diff K_ret| (pp)",
          f"{h1_prim['abs_diff_K_ret_pp'].max():.6f}", float(h1_prim["abs_diff_K_ret_pp"].max()), 1e-6,
          f"{int((h1_prim['abs_diff_K_ret_pp']<1e-9).sum())}/{len(h1_prim)} exact zero; {len(h1_alt)} distinct alternate reshoots med {h1_alt['abs_diff_K_ret_pp'].median():.2f} pp",
          "NA", "data/observability/gate_h1_36leaf_v4.csv", {"op": "csv_col_max", "col": "abs_diff_K_ret_pp"}, "METHOD_FIXED")
    add_c("C05_GATE_H2_MULTIGRAPH", "Physics", "Multigraph equal-parallel-edge analytical K4 error",
          f"{h2_js['multigraph_equal_pair_K4_err']:.2e}", float(h2_js["multigraph_equal_pair_K4_err"]), 1e-12,
          f"vol_err={h2_js['multigraph_equal_pair_vol_err']:.1e}; K3_err={h2_js['multigraph_equal_pair_K3_err']:.1e}",
          "NA", "data/hydraulics/gate_h2_unit_tests.json", {"op": "json_key", "keys": ["multigraph_equal_pair_K4_err"]})
    add_c("C06_MAX_KRET_706", "Physics", "Max midrib33 K_ret across all 706 leaves (zero exclusions)",
          f"{hyd['midrib33_K_ret_eta050'].max():.4f}", float(hyd["midrib33_K_ret_eta050"].max()), 1e-4,
          f"min={hyd['midrib33_K_ret_eta050'].min():.4f}", "NA",
          "data/hydraulics/robin_hydraulics_706leaves_v4.csv", {"op": "csv_col_max", "col": "midrib33_K_ret_eta050"})

    psf_nom = psf[(psf["orientation_deg"] == 0.0) & (psf["subpixel_phase_px"] == 0.0) & (psf["psf_sigma_px"] == 1.0) & (psf["stain_contrast"] == "nominal_0.85")]
    p180 = float(psf_nom[psf_nom["true_diam_um"] == 180]["width_bias_pct"].iloc[0])
    add_c("C07_PSF_180UM_BIAS", "Observability", "Linear-intensity assumed-PSF (sigma=1.0px, nominal) width bias at 180 um (%)",
          f"+{p180:.1f}%", p180, 0.1,
          f"320um: +{float(psf_nom[psf_nom['true_diam_um']==320]['width_bias_pct'].iloc[0]):.1f}%; 520um: +{float(psf_nom[psf_nom['true_diam_um']==520]['width_bias_pct'].iloc[0]):.1f}%",
          "FP=0.0", "data/observability/forward_linear_psf_limits_v4.csv",
          {"op": "csv_cell", "filters": {"orientation_deg": 0.0, "subpixel_phase_px": 0.0, "psf_sigma_px": 1.0, "stain_contrast": "nominal_0.85", "true_diam_um": 180}, "col": "width_bias_pct"}, "METHOD_FIXED")

    for mc_tag, cid_p in [("midrib33_K_ret_robin", "C08_PERT_KRET_ABS"), ("areole_cv", "C09_PERT_AREOLE_ABS"), ("loop_density", "C10_PERT_LOOPD_ABS")]:
        sp = pert_dist[pert_dist["metric"] == mc_tag]
        med_abs_max = float(sp["median_abs_pct"].max())
        p90_abs_max = float(sp["p90_abs_pct"].max())
        worst_p = str(sp.loc[sp["median_abs_pct"].idxmax(), "perturbation"])
        add_c(cid_p, "Observability", f"36-leaf multigraph worst-condition median |drift| for {mc_tag} (%)",
              f"{med_abs_max:.2f}%", med_abs_max, 0.05, f"max P90 |drift|={p90_abs_max:.2f}% (worst: {worst_p})", "NA",
              "data/observability/perturbation_36leaves_distribution_summary_v4.csv",
              {"op": "csv_filter_max", "filters": {"metric": mc_tag}, "col": "median_abs_pct"}, "METHOD_FIXED")

    add_c("C11_AFFINE_LOOP_LOSS", "Ontogeny", "Affine downscaling (Stage E -> Stage A area) median loop count lost (%)",
          f"{aff_sum['affine_null_median_lost_loop_count_pct']:.2f}%", float(aff_sum["affine_null_median_lost_loop_count_pct"]), 0.05,
          f"Joint stress test vs actual Stage A: dv_minor {aff_sum['joint_over_stageA_dv_minor_ratio']:.2f}x, loop_dens {aff_sum['joint_over_stageA_loop_density_ratio']:.2f}x",
          "NA", "data/observability/affine_and_joint_stress_test_summary_v4.json",
          {"op": "json_key", "keys": ["affine_null_median_lost_loop_count_pct"]}, "CLAIM_NARROWED")

    ad_c = stats_out["ontogeny_and_shrinkage"]["AD_cleared_inner_ols"]
    ad_f = stats_out["ontogeny_and_shrinkage"]["AD_fresh_whole_ols"]
    add_c("C12_ALLOM_AD_CLEARED", "Ontogeny", "Stage A-D loop vs cleared inner-area OLS slope (H0: beta=1)",
          f"{ad_c['ols_slope']:.2f}", float(ad_c["ols_slope"]), 0.01, f"95% CI [{ad_c['ci_lo']:.2f}, {ad_c['ci_hi']:.2f}]",
          f"P(beta>1)={ad_c['p_beta_gt_1_onesided']:.2e}", "data/stats/v5_master_statistics.json",
          {"op": "json_key", "keys": ["ontogeny_and_shrinkage", "AD_cleared_inner_ols", "ols_slope"]})
    add_c("C13_ALLOM_AD_FRESH", "Ontogeny", "Stage A-D loop vs fresh whole-area OLS slope (H0: beta=1)",
          f"{ad_f['ols_slope']:.2f}", float(ad_f["ols_slope"]), 0.01, f"95% CI [{ad_f['ci_lo']:.2f}, {ad_f['ci_hi']:.2f}]",
          f"P(beta>1)={ad_f['p_beta_gt_1_onesided']:.2e}", "data/stats/v5_master_statistics.json",
          {"op": "json_key", "keys": ["ontogeny_and_shrinkage", "AD_fresh_whole_ols", "ols_slope"]})

    de_s = stats_out["stage_DE_heterogeneity"]
    d1_24_sig = int(de_s["zone_q_lt_005_counts"]["D1_closed_primary__D24_vs_E24"])
    d1_25_sig = int(de_s["zone_q_lt_005_counts"]["D1_closed_primary__D24_vs_E25"])
    add_c("C14_DE_6ZONE_UNIFIED_D1", "StageDE", "Zones with q<0.05 under unified closed-areole definition D1 (noise+contrast adj)",
          f"{d1_24_sig}/6 (2024)", float(d1_24_sig), 0.0,
          f"D24 vs E25: {d1_25_sig}/6; D1 pos-contrast only: {de_s['zone_q_lt_005_counts']['D1_closed_pos_contrast_only__D24_vs_E24']}/6; neg_contrast={de_s['zone_neg_contrast_total']}/540",
          "BH-FDR 6 zones", "data/stats/de_6zone_unified_areole_stats_v5.csv",
          {"op": "csv_filter_lt_count", "filters": {"metric_definition": "D1_closed_primary", "comparison": "D24_vs_E24"}, "col": "q_bh6_adj", "lt": 0.05}, "METHOD_FIXED")

    cv_leg = leg_de["cv_and_lodo_and_E2025_recall"]["areole_cv_only"]
    add_c("C15_DE_VERIFIED_LODO_N38_LEGACY", "StageDE", "Verified-EXIF known-date LODO (n=38, 7 dates) legacy whole-leaf ROI-component areole_cv AUC",
          f"{cv_leg['verified_date_lodo_auc']:.3f}", float(cv_leg["verified_date_lodo_auc"]), 0.002,
          f"n={cv_leg['verified_date_lodo_n']} (excludes 16 placeholder 2023-01-01); 5-fold(n=54)={cv_leg['oof_auc_5fold_n54']:.3f}; E25(n=75) recall={cv_leg['stageE2025_recall_same_def']*100:.1f}%",
          f"P_perm={cv_leg['p_perm_500']:.4f}", "data/stats/de_cv_and_lodo_oof_predictions_v5.csv",
          {"op": "csv_auc", "filter_col": "date_provenance", "filter_eq": "verified_exif_date", "y_col": "is_E", "p_col": "lodo38_legacy_whole_leaf_roi_component_cv_areole_cv_only"}, "METHOD_FIXED",
          "Primary 706-leaf legacy definition; paired with D1 whole-leaf sensitivity in C38")

    add_c("C16_OPT_MATCH_5PCT", "Matching", "Optimal two-stage Hungarian matched pairs (<=5% caliper)",
          int(mbal["match_5pct_n_pairs"]), float(mbal["match_5pct_n_pairs"]), 0.0,
          f"median mismatch={mbal['match_5pct_median_ratio_mismatch_pct']:.3f}%; 15%={mbal['match_15pct_n_pairs']} pairs",
          "Gate M1 pass", "data/hydraulics/matched_pairs_5pct_v4.csv", {"op": "csv_row_count"})
    add_c("C17_OVERLAP_MIDRIB_KRET_CACAO", "TwoSpecies", "Mature overlap (n=332) Cacao median midrib33 K_ret (multigraph, eta_nom=0.50)",
          f"{ov_summary['midrib33_K_ret_eta050']['cacao_median']:.3f}", float(ov_summary["midrib33_K_ret_eta050"]["cacao_median"]), 0.002,
          f"Coffee={ov_summary['midrib33_K_ret_eta050']['coffee_median']:.3f}; common_gox={ov_summary['midrib33_K_ret_common_gox']['cacao_median']:.3f} vs {ov_summary['midrib33_K_ret_common_gox']['coffee_median']:.3f}",
          f"P_HC3={ov_summary['midrib33_K_ret_eta050']['additive_p_hc3']:.2e}; P_DEFF={ov_summary['midrib33_K_ret_eta050']['deff_m10_rho02_p']:.2e}",
          "data/stats/species_x_area_slope_diagnostics_v5.csv",
          {"op": "csv_cell", "filters": {"endpoint": "midrib33_K_ret_eta050"}, "col": "cacao_median"})
    add_c("C18_OVERLAP_DAMAGED_KSPEC_ADJ_RATIO", "TwoSpecies", "Area-adjusted damaged K_spec geometric-mean ratio (Cacao / Coffee, NOT equalized)",
          f"{adj_ratio_dmg:.3f}", adj_ratio_dmg, 0.005,
          f"95% CI [{adj_ratio_dmg_lo:.3f}, {adj_ratio_dmg_hi:.3f}]; intact Coffee/Cacao median={k_ratio_cof_cac:.2f}x",
          f"P_HC3={f_ks_dmg['additive_p_hc3']:.3f}", "data/stats/v5_master_statistics.json",
          {"op": "json_key", "keys": ["two_species_overlap", "cacao_over_coffee_damaged_Kspec_adj_geom_ratio"]}, "CLAIM_NARROWED")

    mc_10 = [x for x in hit_by_scale if abs(x["nominal_area_frac"] - 0.10) < 1e-6][0]
    add_c("C19_MULTICENTER_HIT_PROB_10PCT", "DamageGeometry", "18-center Cacao midrib hit probability at 10% lesion area (<=5% pairs)",
          f"{mc_10['cacao_mean_hit_prob']*100:.1f}%", float(mc_10["cacao_mean_hit_prob"] * 100.0), 0.1,
          f"Coffee={mc_10['coffee_mean_hit_prob']*100:.1f}%", f"P_wilcoxon={mc_10['p_wilcoxon_hit_prob']:.2e}",
          "data/stats/multicenter_breach_models_v5.json",
          {"op": "json_list_match", "keys": ["hit_prob_by_scale_5pct_pairs"], "match_col": "nominal_area_frac", "match_val": 0.1, "val_col": "cacao_mean_hit_prob", "mult": 100.0})
    add_c("C20_POSTHIT_PAIR_CLUSTER_BETA", "DamageGeometry", "Post-hit residual Cacao K_ret advantage (82-pair CR1 df=81 & 5,000-rep pair bootstrap)",
          f"+{mc_summary['post_hit_pair_cr1_beta_pp']:.2f} pp", float(mc_summary["post_hit_pair_cr1_beta_pp"]), 0.05,
          f"Pair CR1 CI [{mc_summary['post_hit_pair_cr1_ci95_pp'][0]:.2f}, {mc_summary['post_hit_pair_cr1_ci95_pp'][1]:.2f}] pp; Boot5000 CI [{mc_summary['post_hit_pair_boot5000_ci95_pp'][0]:.2f}, {mc_summary['post_hit_pair_boot5000_ci95_pp'][1]:.2f}] pp",
          f"P_CR1_df81={mc_summary['post_hit_pair_cr1_p']:.2e}", "data/stats/multicenter_cluster_inference_v5.csv",
          {"op": "csv_cell", "filters": {"subset": "post_hit_backbone_breached", "estimator": "Pair_CR1_Primary_82pairs"}, "col": "beta_cacao_pp"}, "METHOD_FIXED")
    add_c("C21_NESTED_SPLINE_CV_PLUS_HIT", "DamageGeometry", "Same-basis 5-knot spline GroupKFold R^2 after adding backbone_hit indicator",
          f"{mc_cv['N2_SplineBase_Plus_BackboneHit']['oof_r2']:.4f}", float(mc_cv["N2_SplineBase_Plus_BackboneHit"]["oof_r2"]), 0.001,
          f"Base spline={mc_cv['N1_SplineBase_GeomOnly']['oof_r2']:.4f}; Full +bypass={mc_cv['N3_SplineBase_Plus_Hit_Species_Bypass']['oof_r2']:.4f}",
          "5-fold leaf GroupKFold", "data/stats/multicenter_breach_models_v5.json",
          {"op": "json_key", "keys": ["same_basis_nested_groupkfold_cv", "N2_SplineBase_Plus_BackboneHit", "oof_r2"]}, "METHOD_FIXED")

    exp10 = exp_df[np.isclose(exp_df["nominal_area_frac"], 0.10)].iloc[0]
    add_c("C22_EXPOSURE_CONSEQUENCE_10PCT", "DepthAnalysis1", "18-center expected post-damage K_spec ratio (Cacao / Coffee) at 10% lesion",
          f"{exp10['ratio_E_Kspec_cacao_over_coffee']:.3f}x", float(exp10["ratio_E_Kspec_cacao_over_coffee"]), 0.005,
          f"82-pair boot CI [{exp10['ratio_E_Kspec_ci_lo']:.3f}, {exp10['ratio_E_Kspec_ci_hi']:.3f}]; E[K_ret] diff={exp10['diff_E_Kret_pp']:+.2f} pp [{exp10['diff_E_Kret_ci_lo_pp']:+.2f}, {exp10['diff_E_Kret_ci_hi_pp']:+.2f}]",
          "5,000-rep pair bootstrap", "data/counterfactuals/exposure_consequence_absflow_decomposition_v4.csv",
          {"op": "csv_cell", "filters": {"nominal_area_frac": 0.10}, "col": "ratio_E_Kspec_cacao_over_coffee"}, "EXECUTED_PASS")

    ah = cf_fac["absolute_flow_highlights"]
    f_ew = cf_fac["edge_weighted_profile__midrib33_K_ret_pp"]
    add_c("C23_CF1_RETENTION_ILLUSION", "Counterfactual", "Flattened cacao (CF1 multigraph): relative K_damaged vs original damaged",
          f"{ah['flattened_cacao_Kdamaged_rel_orig_dmg_median']:.3f}x", float(ah["flattened_cacao_Kdamaged_rel_orig_dmg_median"]), 0.005,
          f"K_ret={ah['flattened_cacao_Kret_median']:.3f}", "n=30 pairs",
          "data/counterfactuals/counterfactual_absolute_flow_summary_v4.csv",
          {"op": "csv_cell", "filters": {"species": "Theobroma_cacao", "model": "CF1_FlatCaliber_IsoVol"}, "col": "median_K_damaged_mid33_rel_orig_dmg"})
    add_c("C24_CF5_COFFEE_ABS_GAIN", "Counterfactual", "Cacao donor profile into coffee recipient: relative K_damaged gain (edge-W)",
          f"{ah['cacao_profile_into_coffee_edgeW_Kdamaged_rel_median']:.3f}x", float(ah["cacao_profile_into_coffee_edgeW_Kdamaged_rel_median"]), 0.005,
          f"Len-W={ah['cacao_profile_into_coffee_lenW_Kdamaged_rel_median']:.3f}x; 2x2 Rec={f_ew['mean_recipient_pkg_effect']:.2f} pp + Prof={f_ew['mean_donor_profile_effect']:.2f} pp",
          "n=30 pairs (model-conditional)", "data/counterfactuals/counterfactual_absolute_flow_summary_v4.csv",
          {"op": "csv_cell", "filters": {"species": "Coffea_arabica", "model": "CF5a_DonorProfile_EdgeWeighted_IsoVol"}, "col": "median_K_damaged_mid33_rel_orig_dmg"})

    b0_abs = sur_cv[(sur_cv["cohort"] == "Pooled_Overlap_332") & (sur_cv["target"] == "log10_K_spec_damaged") & (sur_cv["feature_set"] == "B0_Intact_Kspec_Baseline")].iloc[0]
    b4a_abs = sur_cv[(sur_cv["cohort"] == "Pooled_Overlap_332") & (sur_cv["target"] == "log10_K_spec_damaged") & (sur_cv["feature_set"] == "B4a_B0_Plus_PreCut")].iloc[0]
    b4b_abs = sur_cv[(sur_cv["cohort"] == "Pooled_Overlap_332") & (sur_cv["target"] == "log10_K_spec_damaged") & (sur_cv["feature_set"] == "B4b_B0_Plus_PreCut_PostCut")].iloc[0]
    b2_kr = sur_cv[(sur_cv["cohort"] == "Pooled_Overlap_332") & (sur_cv["target"] == "midrib33_K_ret") & (sur_cv["feature_set"] == "B2_PreCut_Energy_CutPlane")].iloc[0]
    b23_kr = sur_cv[(sur_cv["cohort"] == "Pooled_Overlap_332") & (sur_cv["target"] == "midrib33_K_ret") & (sur_cv["feature_set"] == "B2B3_Energy_And_Bypass")].iloc[0]
    add_c("C25_SURROGATE_B0_INTACT_ABS", "Mechanism", "Held-out 5-fold R^2 predicting log10(K_spec,damaged): intact baseline B0 alone",
          f"{b0_abs['oof_r2']:.3f}", float(b0_abs["oof_r2"]), 0.002,
          f"B0+PreCut={b4a_abs['oof_r2']:.3f} (Delta={b4a_abs['delta_r2_vs_ref']:+.3f}); B0+Pre+Post={b4b_abs['oof_r2']:.3f} (Delta={b4b_abs['delta_r2_vs_ref']:+.3f}, fixed-OOF CI [{b4b_abs['delta_r2_ci_lo']:+.3f}, {b4b_abs['delta_r2_ci_hi']:+.3f}])",
          "Identical 5-fold CV", "data/counterfactuals/heldout_surrogate_ablations_v4.csv",
          {"op": "csv_cell", "filters": {"cohort": "Pooled_Overlap_332", "target": "log10_K_spec_damaged", "feature_set": "B0_Intact_Kspec_Baseline"}, "col": "oof_r2"}, "METHOD_FIXED")
    b3_pool_kr = b3_ci_df[(b3_ci_df["cohort"] == "Pooled_Overlap_332") & (b3_ci_df["target"] == "midrib33_K_ret")].iloc[0]
    b3_cac_kr = b3_ci_df[(b3_ci_df["cohort"] == "Within_Cacao_Overlap") & (b3_ci_df["target"] == "midrib33_K_ret")].iloc[0]
    b3_cof_kr = b3_ci_df[(b3_ci_df["cohort"] == "Within_Coffee_Overlap") & (b3_ci_df["target"] == "midrib33_K_ret")].iloc[0]
    b3_cof_abs = b3_ci_df[(b3_ci_df["cohort"] == "Within_Coffee_Overlap") & (b3_ci_df["target"] == "log10_K_spec_damaged")].iloc[0]
    add_c("C26_SURROGATE_KRET_PRE_VS_POST", "Mechanism", "Held-out 5-fold R^2 predicting midrib33 K_ret: Pre-cut B2 vs Pre+Post B2B3 (B3 gain concentrates in cacao)",
          f"{b23_kr['oof_r2']:.3f}", float(b23_kr["oof_r2"]), 0.002,
          f"Pre-cut B2 alone={b2_kr['oof_r2']:.3f}; B3 incremental Delta R^2: pooled {b3_pool_kr['delta_r2_B3']:+.3f}, cacao {b3_cac_kr['delta_r2_B3']:+.3f}, coffee {b3_cof_kr['delta_r2_B3']:+.3f} [{b3_cof_kr['delta_r2_ci95_lo']:+.3f}, {b3_cof_kr['delta_r2_ci95_hi']:+.3f}]",
          "Circuit surrogate (fixed-OOF CI conditional on 1 fold split)", "data/counterfactuals/heldout_surrogate_ablations_v4.csv",
          {"op": "csv_cell", "filters": {"cohort": "Pooled_Overlap_332", "target": "midrib33_K_ret", "feature_set": "B2B3_Energy_And_Bypass"}, "col": "oof_r2"}, "CLAIM_NARROWED")
    add_c("C27_SI_OT_RECOMPUTED", "SI_OT", "Coarse-lattice OT benchmark recomputed from retained CSV (seed137->seed42 transfer MAE)",
          f"{si_ot['seed137_to_seed42_transfer_MAE']:.4f}", float(si_ot["seed137_to_seed42_transfer_MAE"]), 0.001,
          f"rho={si_ot['seed137_to_seed42_transfer_rho']:.3f}; {si_ot['primary_converged_runs']}/{si_ot['primary_sweep_runs']} converged; active vertices >={v_lb_min}-{v_lb_max}; out-of-range={si_ot['out_of_Kret_range_matched_fixed25_cut']}",
          "SI only (seeds 42 & 137)", "data/si_ot/si_ot_benchmark_summary_v5.json",
          {"op": "json_key", "keys": ["seed137_to_seed42_transfer_MAE"]}, "METHOD_FIXED")
    add_c("C28_PRESUBMISSION_METADATA", "Provenance", "Author-confirmed 2024 archive & greenhouse cohorts; Title Page & external repository deposit pending final submission",
          "TITLE_PAGE_AND_DEPOSIT_PENDING", np.nan, np.nan, "SI Table S1 (2024 archive closed)", "NA",
          "data/stats/master_706leaves_v5.csv", {"op": "csv_row_count", "expected": 706}, "UNVERIFIED_AUTHOR_INPUT")

    # NEW V5 EXECUTABLE CLAIMS (C29 - C38: Depth-1 scales, B1 near-severing & CV, B2 stratum controls, Donor paired means, D1 whole-leaf!)
    add_c("C29_DEPTH1_10PCT_KRET_DIFF", "DepthAnalysis1", "18-center expected fractional retention E[K_ret] difference (Cacao - Coffee, pp) at 10% lesion",
          f"+{exp10['diff_E_Kret_pp']:.2f} pp", float(exp10["diff_E_Kret_pp"]), 0.05,
          f"82-pair boot CI [{exp10['diff_E_Kret_ci_lo_pp']:+.2f}, {exp10['diff_E_Kret_ci_hi_pp']:+.2f}] pp",
          "5,000-rep pair bootstrap", "data/counterfactuals/exposure_consequence_absflow_decomposition_v4.csv",
          {"op": "csv_cell", "filters": {"nominal_area_frac": 0.10}, "col": "diff_E_Kret_pp"}, "EXECUTED_PASS")

    exp05 = exp_df[np.isclose(exp_df["nominal_area_frac"], 0.05)].iloc[0]
    exp20 = exp_df[np.isclose(exp_df["nominal_area_frac"], 0.20)].iloc[0]
    exp35 = exp_df[np.isclose(exp_df["nominal_area_frac"], 0.35)].iloc[0]
    add_c("C30_DEPTH1_5PCT_RATIO", "DepthAnalysis1", "18-center expected post-damage K_spec ratio (Cacao / Coffee) at 5% lesion",
          f"{exp05['ratio_E_Kspec_cacao_over_coffee']:.3f}x", float(exp05["ratio_E_Kspec_cacao_over_coffee"]), 0.005,
          f"CI [{exp05['ratio_E_Kspec_ci_lo']:.3f}, {exp05['ratio_E_Kspec_ci_hi']:.3f}]", "5,000-rep pair bootstrap",
          "data/counterfactuals/exposure_consequence_absflow_decomposition_v4.csv",
          {"op": "csv_cell", "filters": {"nominal_area_frac": 0.05}, "col": "ratio_E_Kspec_cacao_over_coffee"})
    add_c("C31_DEPTH1_20PCT_RATIO", "DepthAnalysis1", "18-center expected post-damage K_spec ratio (Cacao / Coffee) at 20% lesion",
          f"{exp20['ratio_E_Kspec_cacao_over_coffee']:.3f}x", float(exp20["ratio_E_Kspec_cacao_over_coffee"]), 0.005,
          f"CI [{exp20['ratio_E_Kspec_ci_lo']:.3f}, {exp20['ratio_E_Kspec_ci_hi']:.3f}]", "5,000-rep pair bootstrap",
          "data/counterfactuals/exposure_consequence_absflow_decomposition_v4.csv",
          {"op": "csv_cell", "filters": {"nominal_area_frac": 0.20}, "col": "ratio_E_Kspec_cacao_over_coffee"})
    add_c("C32_DEPTH1_35PCT_RATIO", "DepthAnalysis1", "18-center expected post-damage K_spec ratio (Cacao / Coffee) at 35% lesion (CI spans 1)",
          f"{exp35['ratio_E_Kspec_cacao_over_coffee']:.3f}x", float(exp35["ratio_E_Kspec_cacao_over_coffee"]), 0.005,
          f"CI [{exp35['ratio_E_Kspec_ci_lo']:.3f}, {exp35['ratio_E_Kspec_ci_hi']:.3f}]", "5,000-rep pair bootstrap",
          "data/counterfactuals/exposure_consequence_absflow_decomposition_v4.csv",
          {"op": "csv_cell", "filters": {"nominal_area_frac": 0.35}, "col": "ratio_E_Kspec_cacao_over_coffee"})

    b1_50_cac = b1_sum[(b1_sum["species"] == "Theobroma_cacao") & np.isclose(b1_sum["attenuation_phi"], 0.50)].iloc[0]
    b1_50_cof = b1_sum[(b1_sum["species"] == "Coffea_arabica") & np.isclose(b1_sum["attenuation_phi"], 0.50)].iloc[0]
    add_c("C33_B1_50PCT_LINEAR_RATIO", "B1_NearSevering", "50% attenuation realized-to-linear loss ratio (T. cacao; C. arabica 1.97x across 60 matched leaves)",
          f"{b1_50_cac['median_realized_over_linear_ratio']:.2f}x", float(b1_50_cac["median_realized_over_linear_ratio"]), 0.02,
          f"C. arabica={b1_50_cof['median_realized_over_linear_ratio']:.2f}x; abs discrepancy {b1_50_cac['median_nonlinear_excess_loss']*100:.2f} pp / {b1_50_cof['median_nonlinear_excess_loss']*100:.2f} pp",
          "calibrated", "data/stats/near_severing_summary_by_phi_v5.csv",
          {"op": "csv_cell", "filters": {"species": "Theobroma_cacao", "attenuation_phi": 0.50}, "col": "median_realized_over_linear_ratio"}, "CLAIM_NARROWED")

    ph_cof = b1_verif["species_distributions"]["Coffea_arabica"]["phi_half_median"]
    ph_cac = b1_verif["species_distributions"]["Theobroma_cacao"]["phi_half_median"]
    add_c("C34_B1_PHI_HALF_COFFEE", "B1_NearSevering", "Bisected half-loss attenuation phi_half median in C. arabica (60 matched leaves)",
          f"{ph_cof:.4f}", float(ph_cof), 0.0005,
          f"T. cacao={ph_cac:.4f}; width(90-10)={b1_verif['species_distributions']['Coffea_arabica']['curve_width_phi90_minus_phi10_median']:.3f} vs {b1_verif['species_distributions']['Theobroma_cacao']['curve_width_phi90_minus_phi10_median']:.3f}",
          f"P_wilcoxon={b1_verif['paired_30_cacao_minus_coffee']['phi_half_p_wilcoxon']:.2e}",
          "data/counterfactuals/near_severing_verification_and_cv_v5.json",
          {"op": "json_key", "keys": ["species_distributions", "Coffea_arabica", "phi_half_median"]}, "EXECUTED_PASS")

    p2_r2 = b1_verif["precut_leaf_heldout_5fold_cv"]["log10_one_minus_phi_half"]["P2_PreCut_CutPlane_And_Energy"]["oof_r2"]
    p2_rho = b1_verif["precut_leaf_heldout_5fold_cv"]["log10_one_minus_phi_half"]["P2_PreCut_CutPlane_And_Energy"]["oof_spearman_rho"]
    p0_r2 = b1_verif["precut_leaf_heldout_5fold_cv"]["log10_one_minus_phi_half"]["P0_Geometry_And_Loops"]["oof_r2"]
    add_c("C35_B1_PRECUT_CV_PHIHALF", "B1_NearSevering", "5-fold leaf-held-out OOF R^2 predicting log10(1 - phi_half) from strictly pre-cut circuit features (P2)",
          f"{p2_r2:.3f}", float(p2_r2), 0.005,
          f"Spearman rho={p2_rho:.3f}; vs geometry+loops P0 R^2={p0_r2:.3f}",
          "60 matched leaves", "data/counterfactuals/near_severing_verification_and_cv_v5.json",
          {"op": "json_key", "keys": ["precut_leaf_heldout_5fold_cv", "log10_one_minus_phi_half", "P2_PreCut_CutPlane_And_Energy", "oof_r2"]}, "EXECUTED_PASS")

    b2_bb_fr = b2_sum[(b2_sum["weight_mode"] == "edge_weighted") & (b2_sum["intervention"] == "Backbone_Only") & (b2_sum["budget_mode"] == "IsoVol_FreedToNonBB")].iloc[0]
    b2_nbb_iso = b2_sum[(b2_sum["weight_mode"] == "edge_weighted") & (b2_sum["intervention"] == "NonBackbone_Only") & (b2_sum["budget_mode"] == "IsoVol_UniformAll")].iloc[0]
    b2_top_iso = b2_sum[(b2_sum["weight_mode"] == "edge_weighted") & (b2_sum["intervention"] == "TopDecile_Only") & (b2_sum["budget_mode"] == "IsoVol_UniformAll")].iloc[0]
    b2_rem_iso = b2_sum[(b2_sum["weight_mode"] == "edge_weighted") & (b2_sum["intervention"] == "Remaining90_Only") & (b2_sum["budget_mode"] == "IsoVol_UniformAll")].iloc[0]
    add_c("C36_B2_STRATUM_COFFEE_NONBB_ISOVOL", "B2_StratumControls", "Stratum-controlled coffee NonBackbone_Only IsoVol post-cut supply ratio (edge-W, 30 coffee leaves)",
          f"{b2_nbb_iso['median_K_damaged_rel_orig']:.3f}x", float(b2_nbb_iso["median_K_damaged_rel_orig"]), 0.003,
          f"CI [{b2_nbb_iso['ci95_lo_K_damaged_rel']:.3f}, {b2_nbb_iso['ci95_hi_K_damaged_rel']:.3f}]; BB_Freed={b2_bb_fr['median_K_damaged_rel_orig']:.3f}x; Top10={b2_top_iso['median_K_damaged_rel_orig']:.3f}x; Rem90={b2_rem_iso['median_K_damaged_rel_orig']:.3f}x",
          "5,000-rep leaf bootstrap", "data/counterfactuals/stratum_controlled_coffee_summary_v5.csv",
          {"op": "csv_cell", "filters": {"weight_mode": "edge_weighted", "intervention": "NonBackbone_Only", "budget_mode": "IsoVol_UniformAll"}, "col": "median_K_damaged_rel_orig"}, "EXECUTED_PASS")

    cdf_cof_bb = cdf_sum[(cdf_sum["species"] == "Coffea_arabica") & (cdf_sum["model"] == "CF5a_DonorProfile_EdgeWeighted_IsoVol") & (cdf_sum["stratum"] == "backbone")].iloc[0]
    cdf_cof_top = cdf_sum[(cdf_sum["species"] == "Coffea_arabica") & (cdf_sum["model"] == "CF5a_DonorProfile_EdgeWeighted_IsoVol") & (cdf_sum["stratum"] == "top_decile_nonbb")].iloc[0]
    cdf_cof_rem = cdf_sum[(cdf_sum["species"] == "Coffea_arabica") & (cdf_sum["model"] == "CF5a_DonorProfile_EdgeWeighted_IsoVol") & (cdf_sum["stratum"] == "remaining90_nonbb")].iloc[0]
    add_c("C37_DONOR_CDF_PAIRED_MEAN_BB", "Counterfactual", "Coffee edge-weighted Donor-CDF conserved paired-mean backbone volume delta (pp; 3 strata sum=0.00 pp)",
          f"{cdf_cof_bb['paired_mean_vol_share_delta_pp']:+.2f} pp", float(cdf_cof_bb["paired_mean_vol_share_delta_pp"]), 0.05,
          f"top_decile_nonbb={cdf_cof_top['paired_mean_vol_share_delta_pp']:+.2f} pp; remaining90_nonbb={cdf_cof_rem['paired_mean_vol_share_delta_pp']:+.2f} pp",
          "Conserved per-leaf budget", "data/stats/donor_cdf_allocation_summary_v5.csv",
          {"op": "csv_cell", "filters": {"species": "Coffea_arabica", "model": "CF5a_DonorProfile_EdgeWeighted_IsoVol", "stratum": "backbone"}, "col": "paired_mean_vol_share_delta_pp"}, "METHOD_FIXED")

    cv_d1 = d1_de["cv_and_lodo_and_E2025_recall"]["areole_cv_only"]
    add_c("C38_D1_WHOLE_LEAF_LODO_N38", "StageDE", "Unified closed-interior D1 whole-leaf verified-EXIF LODO (n=38, 7 dates) single-feature AUC",
          f"{cv_d1['verified_date_lodo_auc']:.3f}", float(cv_d1["verified_date_lodo_auc"]), 0.002,
          f"D24/E24 med={d1_de['D24_median']:.3f}/{d1_de['E24_median']:.3f}; adj beta={d1_de['hc3_beta_E']:.3f} [{d1_de['hc3_ci95'][0]:.3f}, {d1_de['hc3_ci95'][1]:.3f}]; same-def E25(n=36) recall={cv_d1['stageE2025_recall_same_def']*100:.1f}%",
          f"HC3 P={d1_de['hc3_p_E']:.2e}", "data/stats/de_cv_and_lodo_oof_predictions_v5.csv",
          {"op": "csv_auc", "filter_col": "date_provenance", "filter_eq": "verified_exif_date", "y_col": "is_E", "p_col": "lodo38_D1_closed_ge12px_le15pct_ddof0_areole_cv_only"}, "METHOD_FIXED",
          "native V5 sensitivity; zero train/test definition mixing")

    reg_df = pd.DataFrame(claims)
    reg_df.to_csv(OUT_ST / "claim_registry_v5.csv", index=False)

    # 10. analysis_changelog.csv (Complete V5 -> v1.0 release audit trail)
    phi1_g = b1_grid[np.isclose(b1_grid["attenuation_phi"], 1.0)]
    n_conn_exc = int((phi1_g["distal_source_connected_frac"] < 1.0 - 1e-12).sum())
    n_conn_zero = int((phi1_g["distal_source_connected_frac"] <= 1e-12).sum())
    d1_row_ar = de_comp_df[(de_comp_df["metric_definition"] == "D1_closed_ge12px_le15pct_ddof0") & (de_comp_df["model"] == "areole_cv_only")].iloc[0]
    exp20_dkr = float(exp_df[np.isclose(exp_df["nominal_area_frac"], 0.20)]["diff_E_Kret_pp"].iloc[0])
    lw_top_nr = b2_sum[(b2_sum["weight_mode"] == "length_weighted") & (b2_sum["intervention"] == "TopDecile_Only") & (b2_sum["budget_mode"] == "NoReinvest")].iloc[0]

    ch_rows = [
        ("V5_1-A", "Distal connectivity universal statement ('all distal sink conductance remained source-connected')", "CLAIM_NARROWED",
         "Results §3.5 and Discussion §4.1 stated all distal sinks remained topologically connected at phi=1.0",
         f"Updated Results §3.5 and Discussion §4.1 directly from near_severing_attenuation_60leaves_v5.csv: median distal connected fraction is 1.000 (55/60 fully connected), with {n_conn_exc}/60 exceptions including {n_conn_zero} cacao leaf (CACAO_3G_CCN51_L083) with complete distal disconnection (numerical-zero flux -2.21e-13)."),
        ("V5_1-B", "Stratum-control wording ('isolated', 'are required') and misattributed length-weighted TopDecile control", "CLAIM_NARROWED",
         "Results §3.5 and Conclusions claimed both changes 'are required'; 1.062x at 0.982x volume sat inside iso-volume parenthesis",
         f"Narrowed Results §3.5 and Conclusions to tested equal-volume controls ('Among the tested equal-volume controls, the full donor transplant produced the largest median gain; neither uniform reinvestment nor a single-stratum edit reproduced that median improvement'). Moved length-weighted no-reinvestment TopDecile_Only ({lw_top_nr['median_K_damaged_rel_orig']:.3f}x supply at {lw_top_nr['median_total_vol_rel_orig']:.3f}x total volume) into its own explicit no-reinvestment sentence."),
        ("V5_1-C1", "Transcription error: D1 whole-leaf Hedges' g (-1.94 -> -1.92)", "TRANSCRIPTION_FIXED",
         "Results §3.2 wrote Hedges' g = -1.94",
         f"Corrected to -1.92 matching de_whole_leaf_legacy_vs_D1_comparison_v5.csv raw value {d1_row_ar['hedges_g_D24_E24']:.4f} (no change to data or inference)."),
        ("V5_1-C2", "Transcription error: D1 auxiliary n=54 LODO AUC (0.884 -> 0.881)", "TRANSCRIPTION_FIXED",
         "Results §3.2 wrote D1 auxiliary n=54 LODO AUC = 0.884",
         f"Corrected to 0.881 matching de_whole_leaf_legacy_vs_D1_comparison_v5.csv raw value {d1_row_ar['aux_lodo_auc_n54']:.6f}."),
        ("V5_1-C3", "Transcription error: 1%-20% expected retention upper bound (+8.81 -> +8.76 pp)", "TRANSCRIPTION_FIXED",
         "Discussion §4.2 wrote +1.33 to +8.81 pp",
         f"Corrected to +8.76 pp matching exposure_consequence_absflow_decomposition_v4.csv 20% scale value {exp20_dkr:.3f} pp."),
        ("V5_1-C4", "Stale hardcoded C26 coffee B3 Delta R^2 CI in claim_registry_v5.csv and v5_04 generator", "METHOD_FIXED",
         "claim_registry_v5.csv C26 ci_or_range hardcoded [-0.235, +0.254]",
         f"Replaced hardcoded string in v5_04_stats_claims_and_xlsx.py with dynamic lookup from surrogate_B3_incremental_ci_v5.csv yielding [{b3_cof_kr['delta_r2_ci95_lo']:+.3f}, {b3_cof_kr['delta_r2_ci95_hi']:+.3f}]. Clarified Fig 5c sample counts as 20,055 interior bins (n>=10) + 608 overflow (>=8) = 20,663 displayed (1 singleton omitted)."),
        ("V5_1-D", "First-use definitions, standalone captions, concise Abstract/Conclusions, objective QC naming, and readability", "METHOD_FIXED",
         "phi_half/K0/K1/r_local/6-zones/DEFF/Robin/cut-plane ratio/volume-share notation lacked crisp first-use definitions; 'pristine' remained in prose; Results §3.5 had 3 dense paragraphs; SI used internal Gate/Extension B1/B2 labels",
         "Added exact first-use mathematical and prose definitions (K0=K(0), K1=K(1), K(phi_{100q})=K0-q(K0-K1), r_local, 6 blade zones, DEFF m/rho, Robin fixed-potential sink, local cut-plane conductance ratio vs post-cut bypass, spanning-tree gloss, volume-share f_j and sum Delta f_j=0.00 pp); upgraded standalone captions for Figs 1-7; adopted concise publication Abstract (<=200w) and Conclusions; replaced 'pristine' with objective QC sensitivity subset (677/706: solidity>=0.90 and no check_ image-review flag, stitching retained); split long Results §3.5 paragraphs; cleaned SI headings to descriptive titles."),
        ("V5_1-E", "Final placed figure font sizes (>=6.0 pt at DOCX placement width) and Fig 3d bar overlap", "METHOD_FIXED",
         "Placed base labels in Figs 3b/5a/6a/6d-f/7c-d measured 4.78-5.88 pt; Fig 3d 'AUC chance (0.5)' overlaid Combined bars",
         "Enlarged all ordinary base labels across Figs 2-7 to >=6.0 pt at final DOCX placement width (reflowed Fig 6a key into 2-col legible layout; removed cramped internal Fig 7d volume box and decoded abbreviations in caption; increased Fig 6a/f panel-letter spacing); moved Fig 3d 'AUC chance (0.5)' cleanly outside bar interiors and retitled panel 'Stage D-E classification'; added automated placed-width base-font audit gate (F02) to verifier."),
        ("V5_1-F", "Broken Crossref receipt_file paths (45/45) and citation scope precision", "METHOD_FIXED",
         "reference_claim_audit_v5.csv pointed to crossref_v4_*.json; [23,24] subject omitted experiments; [21] clDice linked to blind-tracing/MTF sentence",
         "Fixed all 45 receipt_file paths to docs/crossref_receipts/crossref_v5_01..45.json (and fixed generator in v5_00_init_provenance.py); added verifier gate B02 checking all 45 receipt paths exist; updated [23,24] subject to 'Spatially explicit leaf models and dehydration experiments'; removed [21] from blind-tracing/MTF Limitations sentence; updated Fig 1 alt text 'high-magnification' -> 'magnified'."),
        ("V5_2-A", "Discussion & Conclusions reader-centered synthesis + P068 regional flux balance (Section S4.1)", "INSIGHT_UPGRADED",
         "v1.0 Discussion repeated dense numerical results and ended §4.3 on coarse-lattice OT mesh seeds/iterations",
         "Reframed Discussion (§4.1-§4.5) and Conclusions (108 words) around core mechanistic questions grounded in existing archived tables (v5_2_04b_exploratory_contrasts.py): P068 whole-leaf retention (49.5% cacao vs 52.0% coffee) masks 0.0% vs 17.6% distal flux, all 60 leaves lose more distally than overall, 55 fully connected leaves retain median 10.3% (coffee) vs 24.6% (cacao) distal flux, and 37/60 leaves increase complementary-region flux."),
        ("V5_2-B", "Intact-baseline upper bound (38/47 pairs) & position-dependent overtaking (23->7->1 / 52, Section S4.2-S4.3)", "INSIGHT_UPGRADED",
         "v1.0 contrasted retention vs expected supply globally without isolating fixed-baseline bypass ceilings or base-to-tip rank reversals",
         "Added post-hoc exploratory checks showing 75/82 pairs favor cacao retention at 10% mean18, 47/75 favor coffee post-damage supply, and in 38/47 (42/82 overall) damaged coffee still exceeds intact cacao; on midrib-centered 10% disks cacao wins retention in 81/80/81 of 82 pairs yet overtakes coffee in 23/7/1 of 52 pairs (ordering conserved across all 7 sizes); cutting veins after closing exits adds 53.5/71.2 pp at basal 5% vs 2.0/7.0 pp at apical 5%; in 48/51 basal off-axis 10%->20% switches cacao midrib was already hit at 10% and coffee first hit at 20%."),
        ("V5_2-C", "Self-critical boundaries on caliber shuffling, half-loss P1, and 1-px blur ratio cancellation (Section S4.4)", "INSIGHT_UPGRADED",
         "v1.0 attributed 68% shuffle loss primarily to failed detours, did not report standalone P1 OOF R^2, and treated blur retention stability without numerator/denominator drift",
         "Explicitly reported pre-cut unrestricted shuffle collapse (0.428 cacao, 0.389 coffee), standalone P1 log bypass-to-cut ratio OOF R^2 = 0.125 (vs P2 0.771), and 1-px blur same-direction numerator/denominator cancellation in 35/36 leaves (intact 65.1%, post-cut 75.7%, retention 5.3%)."),
        ("V5_2-D", "Correction of 'finer Stage E areoles' phrasing using actual 2024 primary ROI medians (Section S4.4)", "FACTUAL_CORRECTED",
         "v1.0 Results §3.2 referred to 'finer Stage E areoles' despite Stage E median detected areole area being 73.8% larger",
         "Removed 'finer Stage E areoles' phrasing and added actual 2024 primary ROI medians (Stage D 0.1336 -> Stage E 0.2322 mm^2; within-leaf IQR/median 1.868 -> 1.425; IQR 0.3370 -> 0.3507 mm^2), framing developmental vs missed-boundary visibility hypotheses via CV scaling invariance."),
        ("V5_2-E", "Supplementary Figure S1, 35-sheet Supplementary_Data_v5_2.xlsx, and 43-check / 41-mutation verifier", "METHOD_FIXED",
         "v1.0 workbook had 24 sheets and verifier had 41 checks / 35 mutations covering v1.0 claims only",
         "Added deterministic S4 replay script (v5_2_04b_exploratory_contrasts.py), Supplementary Figure S1 (v5_2_05b_generate_si_fig_s1.py), 11 new 1:1 CSV-backed S4 worksheets (35 sheets total in Supplementary_Data_v5_2.xlsx), and expanded verifier to 43 checks + 41 adversarial mutations including 6 new S4 cross-number/denominator guards."),
    ]
    ch_df = pd.DataFrame(ch_rows, columns=["audit_id", "v5_issue_or_polish", "v5_2_disposition", "prior_state", "v5_2_resolution_and_evidence"])
    # Internal change ledger omitted in public repository
    pass

    # 11. Build Unified 35-Sheet Supplementary_Data_v5_2.xlsx (24 v1.0 sheets + 11 v1.0 S4 CSV-backed sheets)
    s4_dir = REV5 / "data" / "exploratory_s4"
    (REV5 / "supplementary").mkdir(parents=True, exist_ok=True)
    xlsx_path = REV5 / "supplementary" / "Supplementary_Data_S1.xlsx"
    sheets = {
        "03_Master_706_Leaves_V5": master,
        "04_Multigraph_vs_Collapsed": mg_cmp,
        "05_Gate_H1_Primary_36Leaf": h1_prim,
        "06_Gate_H1_Alt_Reshoots": h1_alt,
        "07_PSF_Linear_Limits_V4": psf,
        "08_Perturb_36Leaf_Dist": pert_dist,
        "09_Perturb_Cohort_Contr": pert_cont,
        "10_DE_6Zone_Unified_V5": z_df,
        "11_DE_Legacy_vs_D1_WholeLeaf": de_comp_df,
        "12_DE_CV_LODO_OOF_V5": oof_df,
        "13_TOST_CrossYear_V5": tost_df,
        "14_Species_x_Area_Slopes": pd.DataFrame(slope_rows),
        "15_Sensitivity_Boundaries": pd.DataFrame(sens_rows),
        "16_Matched_Pairs_5pct": p5,
        "17_Damage_42Cond_5pct": c42_5,
        "18_MC_Cluster_Inference_V5": pd.DataFrame(cl_rows),
        "19_Exposure_Consequence": exp_df,
        "20_CF_AbsFlow_And_DonorCDF": cdf_sum,
        "21_Surrogate_Ablations_V4": sur_cv,
        "22_Surrogate_B3_Species_CI": b3_ci_df,
        "23_B1_NearSevering_PhiHalf": b1_sum,
        "24_B2_Stratum_Coffee_Ctrl": b2_sum,
        "25_S4_Regional_Balance_60": pd.read_csv(s4_dir / "regional_balance.csv"),
        "26_S4_Connected_Cut_60": pd.read_csv(s4_dir / "connected_cut.csv"),
        "27_S4_Outlet_All_Placements": pd.read_csv(s4_dir / "outlet_all_placements.csv"),
        "28_S4_Within_Leaf_Checks": pd.read_csv(s4_dir / "within_leaf_checks.csv"),
        "29_S4_Paired_Ranks_All_49": pd.read_csv(s4_dir / "paired_rank_all_rules.csv"),
        "30_S4_Intact_Limit_All_49": pd.read_csv(s4_dir / "intact_limit_all_rules.csv"),
        "31_S4_OffAxis_Basal_10_20": pd.read_csv(s4_dir / "off_axis_basal_transitions.csv"),
        "32_S4_Primary_Areoles_DE": pd.read_csv(s4_dir / "primary_areoles.csv"),
        "33_S4_Blur_Perturb_36Leaf": pd.read_csv(s4_dir / "sensitivity_all.csv"),
        "34_S4_Shuffling_Ratios": pd.read_csv(s4_dir / "shuffling_ratios.csv"),
        "35_S4_HalfLoss_OOF_P012": pd.read_csv(s4_dir / "half_loss_check.csv"),
    }
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        for sname, sdf in sheets.items():
            sdf.to_excel(writer, sheet_name=sname[:31], index=False)

    seed_log_v4.save(REV5 / "data" / "provenance" / "seeds_v5_04_carried_v4.csv")
    seed_log_v5.save(REV5 / "data" / "provenance" / "seeds_v5_04.csv")

    print(f"=== v5_04 CONSOLIDATION COMPLETE: {len(reg_df)} executable claims & {len(sheets)}-sheet XLSX ===", flush=True)
    print("\n--- Legacy vs D1 Whole-Leaf Summary ---")
    print(de_comp_df[de_comp_df["model"] == "areole_cv_only"][
        ["metric_definition", "D24_median", "E24_median", "E25_same_def_median", "hc3_beta_E_adj", "hc3_ci95_lo", "hc3_ci95_hi", "hc3_p_E_adj", "oof_auc_5fold_n54", "verified_lodo_auc_n38", "e2025_test_n_same_def", "stageE2025_recall_same_def"]
    ].to_string(index=False))
    print("\n--- Donor-CDF Conserved Paired Means vs Medians (Coffee) ---")
    print(cdf_sum[cdf_sum["species"] == "Coffea_arabica"][
        ["model", "stratum", "paired_mean_vol_share_delta_pp", "paired_median_vol_share_delta_pp", "marginal_median_vol_share_before", "marginal_median_vol_share_after", "median_r_um_before", "median_r_um_after"]
    ].to_string(index=False))
    print("\n--- B3 Incremental Delta R^2 by Species ---")
    print(b3_ci_df[["cohort", "target", "comparison", "base_oof_r2", "plus_B3_oof_r2", "delta_r2_B3", "delta_r2_ci95_lo", "delta_r2_ci95_hi"]].to_string(index=False))


if __name__ == "__main__":
    main()

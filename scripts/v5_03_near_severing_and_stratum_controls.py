#!/usr/bin/env python3
"""
v5_03_near_severing_and_stratum_controls.py — Revision v5 Deep-Physics Graph Extensions (B1 & B2):

  B1. High-resolution near-severing attenuation curve & exact bisected phi_half (60 matched leaves):
      - Fixed midrib cut-edge mask (s=0.33, local_caliber) & fixed original sink conductances g_ox
        (no sink removal, strictly isolating vascular attenuation from sink excision).
      - Dense 15-point grid phi in {0, 1e-5, 1e-4, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.97, 0.99,
        0.995, 0.999, 0.9999, 1.00} + 45-iter bisection for phi_10, phi_half (phi_50), and phi_90.
      - Pre-specified coordinate-defined distal zone sink flux & source-connected fraction.
      - Built-in verification assertions: finite-difference derivative at 1e-5/1e-4 matches baseline
        cut-edge energy, strict Rayleigh monotonicity, endpoint agreement, power residual <= 1e-9*K0.
      - Leaf-held-out 5-fold CV testing whether strictly pre-cut circuit features (especially pre-cut
        bypass-to-cut conductance ratio) predict log10(1 - phi_half) and phi_half.

  B2. Stratum-controlled coffee interventions (30 C. arabica recipients from synchronized 30 pairs):
      - Fixes recipient coffee topology, original g_ox, and canonical midrib cut (s=0.33, local_caliber).
      - Pre-specified original-radius strata: backbone, top_decile_nonbb, remaining90_nonbb.
      - Runs paired NoReinvest AND IsoVol interventions for Backbone_Only (+ FreedToNonBB_IsoVol),
        NonBackbone_Only, TopDecile_Only, Remaining90_Only, and Full_Donor under both edge-weighted
        and length-weighted donor quantile mappings, recording K_intact, K_damaged, K_ret, distal
        sink delivery, total volume ratio, rescale factor, and exact per-stratum volume shares &
        median radii (never labeling iso-volume rescaling pure mediation).
      - Computes leaf-level paired differences/ratios with 5,000-replicate leaf bootstrap 95% CIs.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import cv2
cv2.setNumThreads(1)
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
REV5 = SCRIPT_DIR.parent
PROJ = REV5.parent
OUT_CF = REV5 / "data" / "counterfactuals"
OUT_CF.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(SCRIPT_DIR))
import v5_hydraulics_core as hc
from v5_seed_utils import BASE_SEED_V5, SeedLogger, resolve_graph_root


def exact_volume(r_mm: np.ndarray, el: np.ndarray, mask: np.ndarray | None = None) -> float:
    if mask is None:
        return float(np.sum(np.pi * (r_mm ** 2) * el))
    return float(np.sum(np.pi * (r_mm[mask] ** 2) * el[mask]))


def rescale_to_volume(r_mm: np.ndarray, el: np.ndarray, target_vol: float, active_mask: np.ndarray | None = None):
    cur_v = exact_volume(r_mm, el, active_mask)
    if cur_v <= 1e-30:
        return r_mm.copy(), 1.0
    scale = float(np.sqrt(target_vol / cur_v))
    r_new = r_mm.copy()
    if active_mask is None:
        r_new = r_new * scale
    else:
        r_new[active_mask] = r_new[active_mask] * scale
    return r_new, scale


def rank_quantile_transplant(
    r_recip: np.ndarray, el_recip: np.ndarray, r_donor: np.ndarray, el_donor: np.ndarray, length_weighted: bool = False
) -> np.ndarray:
    ord_r = np.argsort(r_recip, kind="mergesort")
    ord_d = np.argsort(r_donor, kind="mergesort")
    r_d_sorted = r_donor[ord_d]
    if not length_weighted:
        q_r = (np.arange(len(r_recip), dtype=np.float64) + 0.5) / len(r_recip)
        q_d = (np.arange(len(r_donor), dtype=np.float64) + 0.5) / len(r_donor)
    else:
        w_r = el_recip[ord_r]
        q_r = (np.cumsum(w_r) - 0.5 * w_r) / max(float(w_r.sum()), 1e-30)
        w_d = el_donor[ord_d]
        q_d = (np.cumsum(w_d) - 0.5 * w_d) / max(float(w_d.sum()), 1e-30)
    r_out = np.empty_like(r_recip)
    r_out[ord_r] = np.interp(q_r, q_d, r_d_sorted)
    return r_out


def eval_coffee_stratum_variant(
    leaf: dict,
    r_mm_var: np.ndarray,
    g_ox_fixed: np.ndarray,
    keep_mid: np.ndarray,
    sink_mid: np.ndarray,
    distal_m: np.ndarray,
    bb_m: np.ndarray,
    top10_m: np.ndarray,
    rem90_m: np.ndarray,
    orig_vol: float,
    K0_orig: float,
    Kd_orig: float,
    dist_flux_dmg_orig: float,
    rescale_factor: float,
    material_shift_note: str,
) -> dict:
    el = leaf["el"]
    k_var = (r_mm_var ** 4) / el
    base = hc.solve_robin_network(leaf["n"], leaf["src"], leaf["eu"], leaf["ev"], k_var, g_ox_fixed)
    cut = hc.solve_robin_network(
        leaf["n"], leaf["src"], leaf["eu"], leaf["ev"], k_var, g_ox_fixed,
        edge_mask=keep_mid, active_sink_mask=sink_mid,
    )
    K0 = float(base["K_leaf"])
    Kd = float(cut["K_leaf"])
    Kret = float(np.clip(Kd / max(K0, 1e-30), 0.0, 1.0))

    # Distal sink flux (restricted to active non-excised distal nodes under cut)
    dist_act_cut = distal_m & sink_mid
    dist_flux_int = float(np.sum(g_ox_fixed[distal_m] * (1.0 - base["P"][distal_m])))
    dist_flux_dmg = float(np.sum(g_ox_fixed[dist_act_cut] * (1.0 - cut["P"][dist_act_cut])))

    v_tot = exact_volume(r_mm_var, el)
    v_bb = exact_volume(r_mm_var, el, bb_m)
    v_top = exact_volume(r_mm_var, el, top10_m)
    v_rem = exact_volume(r_mm_var, el, rem90_m)

    return {
        "K_intact": K0,
        "K_damaged_mid33": Kd,
        "K_ret_mid33": Kret,
        "K_intact_rel_orig": K0 / max(K0_orig, 1e-30),
        "K_damaged_rel_orig_dmg": Kd / max(Kd_orig, 1e-30),
        "distal_sink_flux_intact": dist_flux_int,
        "distal_sink_flux_damaged": dist_flux_dmg,
        "distal_sink_flux_damaged_rel_orig": dist_flux_dmg / max(dist_flux_dmg_orig, 1e-30),
        "total_vol_mm3": v_tot,
        "total_vol_rel_orig": v_tot / max(orig_vol, 1e-30),
        "vol_rel_err": (v_tot - orig_vol) / max(orig_vol, 1e-30),
        "caliber_rescale_factor": float(rescale_factor),
        "backbone_vol_share": v_bb / max(v_tot, 1e-30),
        "top_decile_nonbb_vol_share": v_top / max(v_tot, 1e-30),
        "remaining90_nonbb_vol_share": v_rem / max(v_tot, 1e-30),
        "backbone_vol_rel_orig_total": v_bb / max(orig_vol, 1e-30),
        "top_decile_nonbb_vol_rel_orig_total": v_top / max(orig_vol, 1e-30),
        "remaining90_nonbb_vol_rel_orig_total": v_rem / max(orig_vol, 1e-30),
        "backbone_median_r_um": float(np.median(r_mm_var[bb_m]) * 1e3) if bb_m.any() else np.nan,
        "top_decile_nonbb_median_r_um": float(np.median(r_mm_var[top10_m]) * 1e3) if top10_m.any() else np.nan,
        "remaining90_nonbb_median_r_um": float(np.median(r_mm_var[rem90_m]) * 1e3) if rem90_m.any() else np.nan,
        "power_err_intact": float(base["power_err"]),
        "power_err_damaged": float(cut["power_err"]),
        "material_shift_note": material_shift_note,
    }


def worker_b1_b2_pair(task: dict):
    pair_id = task["pair_id"]
    cac_id = task["cacao_id"]
    cof_id = task["coffee_id"]
    graph_root = Path(task["graph_root"])

    lf_c = hc.prepare_canonical_leaf(hc.graph_spec_from_npz(graph_root / f"{cac_id}.npz", cac_id))
    lf_f = hc.prepare_canonical_leaf(hc.graph_spec_from_npz(graph_root / f"{cof_id}.npz", cof_id))

    b1_grid_rows = []
    b1_leaf_rows = []

    # --- PART B1: Both species (all 60 leaves) ---
    for sp_lbl, leaf in [("Theobroma_cacao", lf_c), ("Coffea_arabica", lf_f)]:
        lid = leaf["leaf_id"]
        b0 = hc.make_baseline_robin(leaf, eta_nom=0.50, exponent=4.0, demand_mode="voronoi")
        grows, lsum = hc.evaluate_near_severing_attenuation_b1(leaf, b0, s_frac_target=0.33)
        byp = hc.compute_bypass_capacity_features(leaf, b0, s_cut=0.33)
        for gr in grows:
            gr.update({"pair_id": pair_id, "physical_leaf_id": lid, "species": sp_lbl})
            b1_grid_rows.append(gr)
        lsum.update({
            "pair_id": pair_id,
            "physical_leaf_id": lid,
            "species": sp_lbl,
            "nonmidrib_flow_share": byp["nonmidrib_flow_share"],
            "cut_band_parallel_cond_ratio": byp["cut_band_parallel_cond_ratio"],
            "top5pct_energy_share": byp["top5pct_energy_share"],
        })
        b1_leaf_rows.append(lsum)

    # --- PART B2: Stratum-controlled interventions on C. arabica recipient (30 coffee leaves) ---
    leaf = lf_f
    donor = lf_c
    lid = leaf["leaf_id"]
    el = leaf["el"]
    r0 = leaf["er_mm"]
    orig_vol = leaf["total_vol_mm3"]
    all_e = np.ones(leaf["m"], dtype=bool)
    bb_m = leaf["bb_edge_mask"]
    non_bb = ~bb_m
    q90_nonbb = float(np.percentile(r0[non_bb], 90.0)) if non_bb.any() else float(np.max(r0))
    top10_m = non_bb & (r0 >= q90_nonbb)
    rem90_m = non_bb & (r0 < q90_nonbb)

    b0 = hc.make_baseline_robin(leaf, eta_nom=0.50, exponent=4.0, demand_mode="voronoi")
    g_ox_fixed = b0["g_ox"]
    cx_m, cy_m, cut_r, _ = hc.midrib_cut_disk(leaf, 0.33, "local_caliber")
    keep_mid = hc.segment_circle_keep_mask(leaf["xs"], leaf["ys"], leaf["eu"], leaf["ev"], cx_m, cy_m, cut_r)
    sink_mid = ((leaf["xs"] - cx_m) ** 2 + (leaf["ys"] - cy_m) ** 2) > (cut_r * cut_r)
    sink_mid[leaf["src"]] = True
    distal_m = hc.pre_specified_distal_node_mask(leaf, cx_m, cut_r)

    # Baseline reference solve
    cut_orig = hc.solve_robin_network(
        leaf["n"], leaf["src"], leaf["eu"], leaf["ev"], b0["k_e"], g_ox_fixed,
        edge_mask=keep_mid, active_sink_mask=sink_mid,
    )
    K0_orig = float(b0["K_leaf"])
    Kd_orig = float(cut_orig["K_leaf"])
    dist_act_cut = distal_m & sink_mid
    dist_flux_dmg_orig = float(np.sum(g_ox_fixed[dist_act_cut] * (1.0 - cut_orig["P"][dist_act_cut])))

    b2_rows = []

    def emit_b2(weight_mode: str, intervention: str, budget_mode: str, r_vec: np.ndarray, sc: float, note: str):
        rec = {
            "pair_id": pair_id,
            "physical_leaf_id": lid,
            "donor_cacao_id": donor["leaf_id"],
            "weight_mode": weight_mode,
            "intervention": intervention,
            "budget_mode": budget_mode,
        }
        rec.update(
            eval_coffee_stratum_variant(
                leaf, r_vec, g_ox_fixed, keep_mid, sink_mid, distal_m,
                bb_m, top10_m, rem90_m, orig_vol, K0_orig, Kd_orig, dist_flux_dmg_orig, sc, note,
            )
        )
        b2_rows.append(rec)

    emit_b2("shared", "Baseline", "Original", r0, 1.0, "Original unperturbed coffee leaf")

    for w_lbl, lw_flag in [("edge_weighted", False), ("length_weighted", True)]:
        r_raw = rank_quantile_transplant(r0, el, donor["er_mm"], donor["el"], length_weighted=lw_flag)
        r_full_iso, sc_full = rescale_to_volume(r_raw, el, orig_vol, active_mask=all_e)
        emit_b2(w_lbl, "Full_Donor", "IsoVol", r_full_iso, sc_full, "Full rank-quantile donor map rescaled globally to orig_vol")

        # 1. Backbone only:
        r_bb_nr = r0.copy()
        r_bb_nr[bb_m] = r_full_iso[bb_m]
        emit_b2(w_lbl, "Backbone_Only", "NoReinvest", r_bb_nr, 1.0, "Backbone replaced by donor-mapped radii; non-backbone untouched; total volume unrescaled")

        r_bb_iso, sc_bb_iso = rescale_to_volume(r_bb_nr, el, orig_vol, active_mask=all_e)
        emit_b2(w_lbl, "Backbone_Only", "IsoVol_UniformAll", r_bb_iso, sc_bb_iso, "Backbone replaced then ALL edges uniformly rescaled to orig_vol (shifts freed material to both backbone and non-backbone)")

        # Explicit reinvestment of freed backbone volume STRICTLY into untouched non-backbone (holding donor-mapped backbone fixed!)
        v_bb_new = exact_volume(r_bb_nr, el, bb_m)
        r_bb_freed, sc_bb_freed = rescale_to_volume(r_bb_nr, el, max(orig_vol - v_bb_new, 1e-12), active_mask=non_bb)
        emit_b2(w_lbl, "Backbone_Only", "IsoVol_FreedToNonBB", r_bb_freed, sc_bb_freed, "Backbone fixed at donor-mapped radii; freed backbone volume uniformly reinvested into non-backbone (preserving coffee non-backbone shape)")

        # 2. Non-backbone only (both non-backbone strata jointly):
        r_nbb_nr = r0.copy()
        r_nbb_nr[non_bb] = r_full_iso[non_bb]
        emit_b2(w_lbl, "NonBackbone_Only", "NoReinvest", r_nbb_nr, 1.0, "Non-backbone replaced by donor-mapped radii; backbone untouched; total volume increases")

        r_nbb_iso, sc_nbb_iso = rescale_to_volume(r_nbb_nr, el, orig_vol, active_mask=all_e)
        emit_b2(w_lbl, "NonBackbone_Only", "IsoVol_UniformAll", r_nbb_iso, sc_nbb_iso, "Non-backbone replaced then ALL edges uniformly rescaled to orig_vol (also thins backbone via global rescaling)")

        # 3. Original-radius top-decile non-backbone stratum only:
        r_top_nr = r0.copy()
        r_top_nr[top10_m] = r_full_iso[top10_m]
        emit_b2(w_lbl, "TopDecile_Only", "NoReinvest", r_top_nr, 1.0, "Top-decile non-backbone stratum replaced; backbone & remaining90 untouched")

        r_top_iso, sc_top_iso = rescale_to_volume(r_top_nr, el, orig_vol, active_mask=all_e)
        emit_b2(w_lbl, "TopDecile_Only", "IsoVol_UniformAll", r_top_iso, sc_top_iso, "Top-decile non-backbone replaced then ALL edges uniformly rescaled to orig_vol")

        # 4. Remaining 90% non-backbone stratum only:
        r_rem_nr = r0.copy()
        r_rem_nr[rem90_m] = r_full_iso[rem90_m]
        emit_b2(w_lbl, "Remaining90_Only", "NoReinvest", r_rem_nr, 1.0, "Remaining-90% non-backbone stratum replaced; backbone & top-decile untouched")

        r_rem_iso, sc_rem_iso = rescale_to_volume(r_rem_nr, el, orig_vol, active_mask=all_e)
        emit_b2(w_lbl, "Remaining90_Only", "IsoVol_UniformAll", r_rem_iso, sc_rem_iso, "Remaining-90% non-backbone replaced then ALL edges uniformly rescaled to orig_vol")

    return b1_grid_rows, b1_leaf_rows, b2_rows


def run_b1_precut_cv(b1_leaf: pd.DataFrame, master: pd.DataFrame, seed_log: SeedLogger) -> dict:
    """
    Leaf-held-out 5-fold CV predicting log10(1 - phi_half) and phi_half from strictly PRE-CUT features
    vs structural/loop baseline on identical folds (stratified by species).
    """
    df = b1_leaf.merge(
        master[["physical_leaf_id", "inner_area_mm2", "leaf_aspect_ratio", "dv_minor_mm_per_mm2", "loop_density_per_cm2"]],
        on="physical_leaf_id",
        how="left",
    ).sort_values("physical_leaf_id").reset_index(drop=True)
    df = df[np.isfinite(df["phi_half"]) & np.isfinite(df["log10_one_minus_phi_half"])].copy().reset_index(drop=True)
    df["log10_area"] = np.log10(np.maximum(df["inner_area_mm2"], 1.0))
    df["log10_bypass_to_cut_ratio"] = np.log10(np.maximum(df["precut_bypass_to_cut_cond_ratio"], 1e-12))
    df["log10_cut_energy_over_K0"] = np.log10(np.maximum(df["cut_energy_over_K0"], 1e-12))
    df["is_cacao"] = (df["species"] == "Theobroma_cacao").astype(int)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed_log.derive("b1_phi_half_5fold_cv", "60leaves"))
    splits = list(skf.split(df, df["is_cacao"]))

    feat_sets = {
        "P0_Geometry_And_Loops": ["log10_area", "leaf_aspect_ratio", "dv_minor_mm_per_mm2", "loop_density_per_cm2"],
        "P1_PreCut_BypassToCutRatio_Only": ["log10_bypass_to_cut_ratio"],
        "P2_PreCut_CutPlane_And_Energy": [
            "log10_bypass_to_cut_ratio", "cut_band_parallel_cond_ratio",
            "log10_cut_energy_over_K0", "cut_energy_over_power_vein", "nonmidrib_flow_share",
        ],
    }

    boot_rng = np.random.default_rng(seed_log.derive("b1_cv_boot", "5000"))
    n = len(df)
    b_idx = boot_rng.integers(0, n, size=(5000, n))

    cv_results = {}
    oof_out = df[["pair_id", "physical_leaf_id", "species", "phi_half", "log10_one_minus_phi_half", "precut_bypass_to_cut_cond_ratio", "cut_energy_over_K0"]].copy()

    for target in ["log10_one_minus_phi_half", "phi_half"]:
        y = df[target].to_numpy(dtype=float)
        cv_results[target] = {}
        preds = {}
        for fname, cols in feat_sets.items():
            X = df[cols].to_numpy(dtype=float)
            oof = np.zeros(n, dtype=float)
            for tr, te in splits:
                pipe = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 25)))
                pipe.fit(X[tr], y[tr])
                oof[te] = pipe.predict(X[te])
            preds[fname] = oof
            oof_out[f"oof_{target}_{fname}"] = oof
            r2_v = float(r2_score(y, oof))
            rmse_v = float(np.sqrt(mean_squared_error(y, oof)))
            rho_v = float(spearmanr(y, oof).statistic)
            # Fixed-OOF bootstrap 95% CI
            yb = y[b_idx]
            ob = oof[b_idx]
            ss_res = np.sum((yb - ob) ** 2, axis=1)
            ss_tot = np.sum((yb - yb.mean(axis=1, keepdims=True)) ** 2, axis=1)
            r2_b = 1.0 - ss_res / np.maximum(ss_tot, 1e-30)
            ci_r2 = np.percentile(r2_b, [2.5, 97.5])
            cv_results[target][fname] = {
                "n_leaves": int(n),
                "n_features": int(len(cols)),
                "oof_r2": round(r2_v, 5),
                "oof_r2_fixed_oof_boot_ci95": [round(float(ci_r2[0]), 5), round(float(ci_r2[1]), 5)],
                "oof_rmse": round(rmse_v, 5),
                "oof_spearman_rho": round(rho_v, 5),
            }
        # Paired Delta R^2 vs P0
        for fname in ["P1_PreCut_BypassToCutRatio_Only", "P2_PreCut_CutPlane_And_Energy"]:
            yb = y[b_idx]
            ss_tot = np.sum((yb - yb.mean(axis=1, keepdims=True)) ** 2, axis=1)
            r2_f = 1.0 - np.sum((yb - preds[fname][b_idx]) ** 2, axis=1) / np.maximum(ss_tot, 1e-30)
            r2_0 = 1.0 - np.sum((yb - preds["P0_Geometry_And_Loops"][b_idx]) ** 2, axis=1) / np.maximum(ss_tot, 1e-30)
            dr2 = r2_f - r2_0
            ci_d = np.percentile(dr2, [2.5, 97.5])
            cv_results[target][fname]["delta_r2_vs_P0"] = round(float(r2_score(y, preds[fname]) - r2_score(y, preds["P0_Geometry_And_Loops"])), 5)
            cv_results[target][fname]["delta_r2_vs_P0_fixed_oof_ci95"] = [round(float(ci_d[0]), 5), round(float(ci_d[1]), 5)]

    oof_out.to_csv(OUT_CF / "near_severing_phi_half_cv_oof_v5.csv", index=False)
    return cv_results


def summarize_b2_bootstrap(b2_df: pd.DataFrame, seed_log: SeedLogger, n_boot: int = 5000) -> pd.DataFrame:
    rng = np.random.default_rng(seed_log.derive("b2_coffee_leaf_boot", "5000"))
    rows = []
    # Keep deterministic leaf order
    for (wm, inv, bm), grp in b2_df.groupby(["weight_mode", "intervention", "budget_mode"], sort=True):
        g = grp.sort_values("physical_leaf_id")
        n_l = len(g)
        b_idx = rng.integers(0, n_l, size=(n_boot, n_l))

        k_dmg_rel = g["K_damaged_rel_orig_dmg"].to_numpy(dtype=float)
        k_int_rel = g["K_intact_rel_orig"].to_numpy(dtype=float)
        k_ret = g["K_ret_mid33"].to_numpy(dtype=float)
        dist_rel = g["distal_sink_flux_damaged_rel_orig"].to_numpy(dtype=float)

        # Paired difference vs baseline per leaf
        base_g = b2_df[b2_df["intervention"] == "Baseline"].sort_values("physical_leaf_id")
        dk_ret_pp = (k_ret - base_g["K_ret_mid33"].to_numpy(dtype=float)) * 100.0
        vol_rel = g["total_vol_rel_orig"].to_numpy(dtype=float)

        def med_ci(arr):
            med = float(np.median(arr))
            ci = np.percentile(np.median(arr[b_idx], axis=1), [2.5, 97.5])
            return round(med, 5), round(float(ci[0]), 5), round(float(ci[1]), 5)

        def mean_ci(arr):
            mn = float(np.mean(arr))
            ci = np.percentile(np.mean(arr[b_idx], axis=1), [2.5, 97.5])
            return round(mn, 5), round(float(ci[0]), 5), round(float(ci[1]), 5)

        kd_med, kd_lo, kd_hi = med_ci(k_dmg_rel)
        kd_mn, kd_mn_lo, kd_mn_hi = mean_ci(k_dmg_rel)
        ki_med, ki_lo, ki_hi = med_ci(k_int_rel)
        kr_med, kr_lo, kr_hi = med_ci(k_ret)
        dkr_med, dkr_lo, dkr_hi = med_ci(dk_ret_pp)
        df_med, df_lo, df_hi = med_ci(dist_rel)

        # Paired Wilcoxon test of log(K_damaged_rel_orig_dmg) != 0
        ldiff = np.log(np.maximum(k_dmg_rel, 1e-30))
        p_wil = float(wilcoxon(ldiff).pvalue) if np.any(np.abs(ldiff) > 1e-12) else 1.0

        # Paired mean volume share deltas vs baseline (zero-sum for IsoVol!)
        dbb_pp = (g["backbone_vol_share"].to_numpy() - base_g["backbone_vol_share"].to_numpy()) * 100.0
        dtop_pp = (g["top_decile_nonbb_vol_share"].to_numpy() - base_g["top_decile_nonbb_vol_share"].to_numpy()) * 100.0
        drem_pp = (g["remaining90_nonbb_vol_share"].to_numpy() - base_g["remaining90_nonbb_vol_share"].to_numpy()) * 100.0

        rows.append({
            "weight_mode": wm,
            "intervention": inv,
            "budget_mode": bm,
            "n_coffee_leaves": int(n_l),
            "median_K_damaged_rel_orig": kd_med,
            "ci95_lo_K_damaged_rel": kd_lo,
            "ci95_hi_K_damaged_rel": kd_hi,
            "mean_K_damaged_rel_orig": kd_mn,
            "mean_ci95_lo_K_damaged_rel": kd_mn_lo,
            "mean_ci95_hi_K_damaged_rel": kd_mn_hi,
            "pct_leaves_gt_1x_K_damaged": round(float(np.mean(k_dmg_rel > 1.0) * 100.0), 1),
            "p_wilcoxon_K_damaged_vs_base": p_wil,
            "median_K_intact_rel_orig": ki_med,
            "ci95_lo_K_intact_rel": ki_lo,
            "ci95_hi_K_intact_rel": ki_hi,
            "median_K_ret_mid33": kr_med,
            "ci95_lo_K_ret": kr_lo,
            "ci95_hi_K_ret": kr_hi,
            "paired_median_delta_Kret_pp": dkr_med,
            "ci95_lo_delta_Kret_pp": dkr_lo,
            "ci95_hi_delta_Kret_pp": dkr_hi,
            "median_distal_flux_dmg_rel_orig": df_med,
            "ci95_lo_distal_flux_dmg_rel": df_lo,
            "ci95_hi_distal_flux_dmg_rel": df_hi,
            "median_total_vol_rel_orig": round(float(np.median(vol_rel)), 5),
            "median_rescale_factor": round(float(g["caliber_rescale_factor"].median()), 5),
            "paired_mean_delta_bb_vol_share_pp": round(float(np.mean(dbb_pp)), 4),
            "paired_mean_delta_top10_vol_share_pp": round(float(np.mean(dtop_pp)), 4),
            "paired_mean_delta_rem90_vol_share_pp": round(float(np.mean(drem_pp)), 4),
            "median_bb_r_um": round(float(g["backbone_median_r_um"].median()), 2),
            "median_top10_r_um": round(float(g["top_decile_nonbb_median_r_um"].median()), 2),
            "median_rem90_r_um": round(float(g["remaining90_nonbb_median_r_um"].median()), 2),
        })
    return pd.DataFrame(rows)


def main():
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph-root", default=None)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    graph_root = resolve_graph_root(PROJ, args.graph_root)
    if graph_root is None:
        print("NOT_RUN_MISSING_INPUT: v5_03 requires 706 .npz graphs (--graph-root).", file=sys.stderr)
        sys.exit(5)

    seed_log = SeedLogger("v5_03_near_severing_and_stratum_controls.py", base_seed=BASE_SEED_V5)
    pairs30 = pd.read_csv(OUT_CF / "counterfactual_30pairs_synchronized_v4.csv")
    assert len(pairs30) == 30, f"Expected 30 synchronized pairs, got {len(pairs30)}"

    tasks = [
        {"pair_id": str(r["pair_id"]), "cacao_id": str(r["cacao_id"]), "coffee_id": str(r["coffee_id"]), "graph_root": str(graph_root)}
        for _, r in pairs30.iterrows()
    ]

    b1_grid_all, b1_leaf_all, b2_all = [], [], []
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = [ex.submit(worker_b1_b2_pair, t) for t in tasks]
        done_n = 0
        for fut in as_completed(futs):
            g_r, l_r, b2_r = fut.result()
            b1_grid_all.extend(g_r)
            b1_leaf_all.extend(l_r)
            b2_all.extend(b2_r)
            done_n += 1
            if done_n % 10 == 0 or done_n == len(tasks):
                print(f"  [B1+B2] Completed {done_n}/{len(tasks)} pairs ({time.time() - t0:.1f}s)", flush=True)

    b1_grid_df = pd.DataFrame(b1_grid_all).sort_values(["pair_id", "species", "attenuation_phi"]).reset_index(drop=True)
    b1_leaf_df = pd.DataFrame(b1_leaf_all).sort_values(["pair_id", "species"]).reset_index(drop=True)
    b2_df = pd.DataFrame(b2_all).sort_values(["pair_id", "weight_mode", "intervention", "budget_mode"]).reset_index(drop=True)

    # Verify B2 Full_Donor_IsoVol matches V4 CF5a / CF5b identically!
    cf_v4 = pd.read_csv(OUT_CF / "counterfactual_60leaves_all_models_v4.csv")
    for w_lbl, v4_mod in [("edge_weighted", "CF5a_DonorProfile_EdgeWeighted_IsoVol"), ("length_weighted", "CF5b_DonorProfile_LenWeighted_IsoVol")]:
        sub_b2 = b2_df[(b2_df["weight_mode"] == w_lbl) & (b2_df["intervention"] == "Full_Donor")].sort_values("physical_leaf_id")
        sub_v4 = cf_v4[(cf_v4["species"] == "Coffea_arabica") & (cf_v4["model"] == v4_mod)].sort_values("physical_leaf_id")
        max_diff = float(np.max(np.abs(sub_b2["K_damaged_rel_orig_dmg"].to_numpy() - sub_v4["K_damaged_mid33_rel_orig_dmg"].to_numpy())))
        assert max_diff < 1e-10, f"B2 Full_Donor {w_lbl} mismatch vs V4 {v4_mod}: {max_diff}"

    b1_grid_df.to_csv(OUT_CF / "near_severing_attenuation_60leaves_v5.csv", index=False)
    b1_leaf_df.to_csv(OUT_CF / "near_severing_phi_half_60leaves_v5.csv", index=False)
    b2_df.to_csv(OUT_CF / "stratum_controlled_coffee_30leaves_v5.csv", index=False)

    # Summarize B1 grid, species phi_half distributions, verification checks, and pre-cut CV
    m_v1 = pd.read_csv(REV5 / "data" / "upstream_frozen" / "digital_vascular_twin_706leaves_master.csv")
    cv_res = run_b1_precut_cv(b1_leaf_df, m_v1, seed_log)

    sp_stats = {}
    for sp, grp in b1_leaf_df.groupby("species"):
        sp_stats[sp] = {
            "n_leaves": int(len(grp)),
            "phi_10_median": round(float(grp["phi_10"].median()), 6),
            "phi_10_iqr": [round(float(np.percentile(grp["phi_10"], 25)), 6), round(float(np.percentile(grp["phi_10"], 75)), 6)],
            "phi_half_median": round(float(grp["phi_half"].median()), 6),
            "phi_half_iqr": [round(float(np.percentile(grp["phi_half"], 25)), 6), round(float(np.percentile(grp["phi_half"], 75)), 6)],
            "phi_90_median": round(float(grp["phi_90"].median()), 6),
            "phi_90_iqr": [round(float(np.percentile(grp["phi_90"], 25)), 6), round(float(np.percentile(grp["phi_90"], 75)), 6)],
            "one_minus_phi_half_median": round(float(grp["one_minus_phi_half"].median()), 6),
            "one_minus_phi_half_iqr": [round(float(np.percentile(grp["one_minus_phi_half"], 25)), 6), round(float(np.percentile(grp["one_minus_phi_half"], 75)), 6)],
            "curve_width_phi90_minus_phi10_median": round(float(grp["curve_width_phi90_minus_phi10"].median()), 6),
            "curve_width_iqr": [round(float(np.percentile(grp["curve_width_phi90_minus_phi10"], 25)), 6), round(float(np.percentile(grp["curve_width_phi90_minus_phi10"], 75)), 6)],
            "precut_bypass_to_cut_ratio_median": round(float(grp["precut_bypass_to_cut_cond_ratio"].median()), 6),
            "distal_sink_flux_rel_base_phi1_median": round(float(b1_grid_df[(b1_grid_df["species"] == sp) & np.isclose(b1_grid_df["attenuation_phi"], 1.0)]["distal_sink_flux_rel_base"].median()), 5),
            "distal_source_connected_frac_phi1_median": round(float(b1_grid_df[(b1_grid_df["species"] == sp) & np.isclose(b1_grid_df["attenuation_phi"], 1.0)]["distal_source_connected_frac"].median()), 5),
        }

    # Paired Wilcoxon on phi_half & 1 - phi_half across 30 pairs
    cac_b1 = b1_leaf_df[b1_leaf_df["species"] == "Theobroma_cacao"].sort_values("pair_id")
    cof_b1 = b1_leaf_df[b1_leaf_df["species"] == "Coffea_arabica"].sort_values("pair_id")
    diff_ph = cac_b1["phi_half"].to_numpy() - cof_b1["phi_half"].to_numpy()
    diff_omph_ratio = cac_b1["one_minus_phi_half"].to_numpy() / np.maximum(cof_b1["one_minus_phi_half"].to_numpy(), 1e-12)
    diff_w = cac_b1["curve_width_phi90_minus_phi10"].to_numpy() - cof_b1["curve_width_phi90_minus_phi10"].to_numpy()

    b1_verif = {
        "n_leaves": int(len(b1_leaf_df)),
        "n_grid_rows": int(len(b1_grid_df)),
        "all_monotonic_verified": bool(b1_leaf_df["monotonicity_verified"].all()),
        "max_fd_rel_err_1e5": float(b1_leaf_df["fd_rel_err_1e5"].max()),
        "median_fd_rel_err_1e5": float(b1_leaf_df["fd_rel_err_1e5"].median()),
        "max_fd_rel_err_1e4": float(b1_leaf_df["fd_rel_err_1e4"].max()),
        "max_endpoint_0_rel_err": float(b1_leaf_df["endpoint_0_rel_err"].max()),
        "max_power_rel_residual_over_K0": float(b1_leaf_df["max_power_rel_residual"].max()),
        "max_bisect_rel_err_half": float(b1_leaf_df["bisect_rel_err_half"].max()),
        "species_distributions": sp_stats,
        "paired_30_cacao_minus_coffee": {
            "phi_half_median_diff": round(float(np.median(diff_ph)), 6),
            "phi_half_p_wilcoxon": float(wilcoxon(diff_ph).pvalue),
            "one_minus_phi_half_median_ratio_cacao_over_coffee": round(float(np.median(diff_omph_ratio)), 4),
            "curve_width_median_diff": round(float(np.median(diff_w)), 6),
            "curve_width_p_wilcoxon": float(wilcoxon(diff_w).pvalue),
        },
        "precut_leaf_heldout_5fold_cv": cv_res,
    }
    (OUT_CF / "near_severing_verification_and_cv_v5.json").write_text(json.dumps(b1_verif, indent=2), encoding="utf-8")

    b2_sum = summarize_b2_bootstrap(b2_df, seed_log, n_boot=5000)
    b2_sum.to_csv(OUT_CF / "stratum_controlled_coffee_summary_v5.csv", index=False)

    seed_log.save(REV5 / "data" / "provenance" / "seeds_v5_03.csv")

    print(f"\n=== B1 VERIFICATION & PHI_HALF SUMMARY ({time.time() - t0:.1f}s) ===", flush=True)
    print(f"  Monotonic={b1_verif['all_monotonic_verified']}, max_FD_1e5={b1_verif['max_fd_rel_err_1e5']:.2e}, max_pow_res={b1_verif['max_power_rel_residual_over_K0']:.2e}, max_bisect_err={b1_verif['max_bisect_rel_err_half']:.2e}", flush=True)
    for sp, d in sp_stats.items():
        print(f"  {sp}: phi_half={d['phi_half_median']:.5f} (1-phi_half={d['one_minus_phi_half_median']:.5f}), width(90-10)={d['curve_width_phi90_minus_phi10_median']:.5f}, distal_flux_phi1={d['distal_sink_flux_rel_base_phi1_median']:.4f}", flush=True)
    print("  Pre-cut CV (log10(1-phi_half)):", json.dumps(cv_res["log10_one_minus_phi_half"], indent=2), flush=True)
    print("\n=== B2 STRATUM-CONTROLLED COFFEE INTERVENTIONS (EDGE-WEIGHTED) ===", flush=True)
    ew = b2_sum[b2_sum["weight_mode"].isin(["shared", "edge_weighted"])][
        ["intervention", "budget_mode", "median_K_damaged_rel_orig", "ci95_lo_K_damaged_rel", "ci95_hi_K_damaged_rel", "median_K_ret_mid33", "median_distal_flux_dmg_rel_orig", "median_total_vol_rel_orig"]
    ]
    print(ew.to_string(index=False), flush=True)
    print("\n=== B2 STRATUM-CONTROLLED COFFEE INTERVENTIONS (LENGTH-WEIGHTED) ===", flush=True)
    lw = b2_sum[b2_sum["weight_mode"].isin(["shared", "length_weighted"])][
        ["intervention", "budget_mode", "median_K_damaged_rel_orig", "ci95_lo_K_damaged_rel", "ci95_hi_K_damaged_rel", "median_K_ret_mid33", "median_distal_flux_dmg_rel_orig", "median_total_vol_rel_orig"]
    ]
    print(lw.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()

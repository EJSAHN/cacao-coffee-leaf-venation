#!/usr/bin/env python3
"""
v4_02_multigraph_hydraulics_and_damage.py — Revision v4 Step B (V3-01, V3-04):
  1. Runs canonical MULTIGRAPH-PRESERVING Voronoi-Robin hydraulics (v4_hydraulics_core) across ALL 706 .npz graphs:
     - Preserves original uncollapsed edges, original material volume sum(pi * r^2 * l), separate p=4 & p=3
       Laplacian sums, original backbone cut radius, beta1_multigraph vs beta1_simple, and pre-cut vs post-cut
       bypass/energy features.
     - Simultaneously runs the V3-style collapsed comparator on all 706 leaves and exports the exact
       706-leaf physical conservation audit table (multigraph_vs_collapsed_706leaves_v4.csv).
  2. Exact two-stage Maximum-Cardinality -> Minimum-Cost Hungarian matching (Gate M1 verified) at <=5% & <=15%.
  3. Full 6-zone x 7-scale (42 conditions) true-geometry lesion sweep + distinct sink-only operator checks.
  4. Multi-center 18-center x 7-scale = 20,664 simulated lesions across all 164 matched leaves (82 tight pairs),
     recording both total K_damaged and area-specific K_spec_damaged for Exposure x Consequence decomposition.
"""

from __future__ import annotations

import argparse
import itertools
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
from scipy.optimize import linear_sum_assignment
from scipy.stats import binomtest, wilcoxon

SCRIPT_DIR = Path(__file__).resolve().parent
REV4 = SCRIPT_DIR.parent
PROJ = REV4.parent
OUT_HYD = REV4 / "data" / "hydraulics"
OUT_HYD.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(SCRIPT_DIR))
import v4_hydraulics_core as hc
from v4_seed_utils import SeedLogger, resolve_graph_root

ZONES_6 = ["basal_midrib", "mid_midrib", "apical_midrib", "basal_lamina", "mid_lamina", "apical_lamina"]
SCALES_7 = [0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.35]


def optimal_max_card_min_cost_match(
    ids_a: np.ndarray, areas_a: np.ndarray, ids_b: np.ndarray, areas_b: np.ndarray, caliper_ratio: float = 0.05
) -> pd.DataFrame:
    la = np.log(np.asarray(areas_a, dtype=np.float64))
    lb = np.log(np.asarray(areas_b, dtype=np.float64))
    max_log_d = float(np.log(1.0 + caliper_ratio))
    nA, nB = len(la), len(lb)
    dist = np.abs(la[:, None] - lb[None, :])
    admissible = dist <= (max_log_d + 1e-12)
    M_CONST = float(max(nA, nB) * (max_log_d + 1.0) * 100.0 + 1e4)
    cost = np.where(admissible, dist, M_CONST)
    r_ind, c_ind = linear_sum_assignment(cost)

    pairs = []
    for i, j in zip(r_ind, c_ind):
        if admissible[i, j]:
            aa, ab = float(areas_a[i]), float(areas_b[j])
            pairs.append({
                "cacao_id": str(ids_a[i]),
                "coffee_id": str(ids_b[j]),
                "cacao_area_mm2": round(aa, 2),
                "coffee_area_mm2": round(ab, 2),
                "mean_pair_area_mm2": round(0.5 * (aa + ab), 2),
                "abs_log_area_diff": float(dist[i, j]),
                "ratio_mismatch_pct": round(abs(aa - ab) / min(aa, ab) * 100.0, 4),
                "sym_mismatch_pct": round(abs(aa - ab) / (0.5 * (aa + ab)) * 100.0, 4),
            })
    pdf = pd.DataFrame(pairs).sort_values("mean_pair_area_mm2").reset_index(drop=True)
    pdf.insert(0, "pair_id", [f"P{k + 1:03d}" for k in range(len(pdf))])
    return pdf


def verify_matching_gate_m1() -> dict:
    a = np.array([10.0, 10.4, 20.0, 20.8, 30.0, 50.0])
    b = np.array([10.1, 10.5, 20.1, 21.1, 45.0, 80.0])
    df_h = optimal_max_card_min_cost_match(np.array([f"A{i}" for i in range(6)]), a, np.array([f"B{j}" for j in range(6)]), b, 0.05)
    h_card, h_sum = len(df_h), float(df_h["abs_log_area_diff"].sum())
    max_d = np.log(1.05)
    best_card, best_sum = -1, float("inf")
    for perm in itertools.permutations(range(6)):
        c_cnt = 0; d_tot = 0.0
        for i, j in enumerate(perm):
            d = abs(np.log(a[i] / b[j]))
            if d <= max_d + 1e-12:
                c_cnt += 1; d_tot += d
        if c_cnt > best_card or (c_cnt == best_card and d_tot < best_sum):
            best_card, best_sum = c_cnt, d_tot
    assert h_card == best_card and abs(h_sum - best_sum) < 1e-12
    return {"gate": "M1_HUNGARIAN_BRUTE_FORCE", "card": h_card, "sum_log_diff": round(h_sum, 8), "err": abs(h_sum - best_sum), "status": "EXECUTED_PASS"}


def worker_706_leaf_hydraulics(task: dict):
    lid = task["physical_leaf_id"]
    npz_p = Path(task["npz_path"])
    inner_area = float(task["inner_area_mm2"])
    common_g_ox_per_mm2 = float(task["common_g_ox_per_mm2"])

    gs = hc.graph_spec_from_npz(npz_p, lid, "saved_npz")
    leaf = hc.prepare_canonical_leaf(gs)

    b050 = hc.make_baseline_robin(leaf, eta_nom=0.50, exponent=4.0, demand_mode="voronoi")
    b005 = hc.make_baseline_robin(leaf, eta_nom=0.05, exponent=4.0, demand_mode="voronoi")
    b200 = hc.make_baseline_robin(leaf, eta_nom=2.00, exponent=4.0, demand_mode="voronoi")
    b_r3 = hc.make_baseline_robin(leaf, eta_nom=0.50, exponent=3.0, demand_mode="voronoi")
    b_el = hc.make_baseline_robin(leaf, eta_nom=0.50, exponent=4.0, demand_mode="edge_length")
    g_common = common_g_ox_per_mm2 * leaf["leaf_poly_area_mm2"] * leaf["w_vor"]
    b_com = hc.make_baseline_robin(leaf, eta_nom=0.50, exponent=4.0, demand_mode="voronoi", g_ox_override=g_common)

    c33_050 = hc.evaluate_canonical_midrib_cut(leaf, 0.33, 0.50, 4.0, "voronoi", "local_caliber", base_state=b050)
    c20_050 = hc.evaluate_canonical_midrib_cut(leaf, 0.20, 0.50, 4.0, "voronoi", "local_caliber", base_state=b050)
    c50_050 = hc.evaluate_canonical_midrib_cut(leaf, 0.50, 0.50, 4.0, "voronoi", "local_caliber", base_state=b050)
    c67_050 = hc.evaluate_canonical_midrib_cut(leaf, 0.67, 0.50, 4.0, "voronoi", "local_caliber", base_state=b050)
    c33_005 = hc.evaluate_canonical_midrib_cut(leaf, 0.33, 0.05, 4.0, "voronoi", "local_caliber", base_state=b005)
    c33_200 = hc.evaluate_canonical_midrib_cut(leaf, 0.33, 2.00, 4.0, "voronoi", "local_caliber", base_state=b200)
    c33_r3 = hc.evaluate_canonical_midrib_cut(leaf, 0.33, 0.50, 3.0, "voronoi", "local_caliber", base_state=b_r3)
    c33_el = hc.evaluate_canonical_midrib_cut(leaf, 0.33, 0.50, 4.0, "edge_length", "local_caliber", base_state=b_el)
    c33_com = hc.evaluate_canonical_midrib_cut(leaf, 0.33, 0.50, 4.0, "voronoi", "local_caliber", base_state=b_com)
    c33_fix = hc.evaluate_canonical_midrib_cut(leaf, 0.33, 0.50, 4.0, "voronoi", "fixed_frac", 0.025, base_state=b050)
    byp = hc.compute_bypass_capacity_features(leaf, b050, s_cut=0.33)

    # V3-01 audit: compare exact original multigraph vs legacy V3 r^4-collapsed graph on this exact leaf!
    if gs["n_parallel_edges"] > 0:
        gs_col = hc.collapse_multigraph_v3_style_for_audit(gs, exponent=4.0)
        lf_col = hc.prepare_canonical_leaf(gs_col)
        bc_p4 = hc.make_baseline_robin(lf_col, eta_nom=0.50, exponent=4.0, demand_mode="voronoi")
        bc_p3 = hc.make_baseline_robin(lf_col, eta_nom=0.50, exponent=3.0, demand_mode="voronoi")
        cc_p4 = hc.evaluate_canonical_midrib_cut(lf_col, 0.33, 0.50, 4.0, "voronoi", "local_caliber", base_state=bc_p4)
        cc_p3 = hc.evaluate_canonical_midrib_cut(lf_col, 0.33, 0.50, 3.0, "voronoi", "local_caliber", base_state=bc_p3)
        vol_col = lf_col["total_vol_mm3"]
        k4_col, k3_col = bc_p4["K_leaf"], bc_p3["K_leaf"]
        kr4_col, kr3_col = cc_p4["K_ret"], cc_p3["K_ret"]
        cut_r_col = cc_p4["cut_r_mm"]
    else:
        vol_col = leaf["total_vol_mm3"]
        k4_col, k3_col = b050["K_leaf"], b_r3["K_leaf"]
        kr4_col, kr3_col = c33_050["K_ret"], c33_r3["K_ret"]
        cut_r_col = c33_050["cut_r_mm"]

    area_denom = max(inner_area, 1.0)
    hyd_row = {
        "physical_leaf_id": lid,
        "n_nodes_graph": leaf["n"],
        "n_edges_orig": leaf["n_edges_orig"],
        "n_edges_simple": leaf["n_edges_simple"],
        "n_parallel_edges": leaf["n_parallel_edges"],
        "beta1_multigraph": leaf["beta1_multigraph"],
        "beta1_simple": leaf["beta1_simple"],
        "leaf_poly_area_mm2": round(leaf["leaf_poly_area_mm2"], 2),
        "backbone_len_mm": round(leaf["backbone_len_mm"], 2),
        "total_vein_vol_mm3": round(leaf["total_vol_mm3"], 4),
        "K_vein0_vor_r4": b050["K_vein0"],
        "K_intact_eta050": b050["K_leaf"],
        "K_spec_eta050": b050["K_leaf"] / area_denom,
        "K_damaged_mid33_eta050": c33_050["K_damaged"],
        "K_spec_damaged_mid33_eta050": c33_050["K_damaged"] / area_denom,
        "midrib33_K_ret_eta050": c33_050["K_ret"],
        "midrib33_f_sup_eta050": c33_050["f_sup_orig"],
        "R_ox_over_R_vein_intact_eta050": c33_050["R_ox_over_R_vein_intact"],
        "R_ox_over_R_vein_damaged_eta050": c33_050["R_ox_over_R_vein_damaged"],
        "power_err_max": max(c33_050["power_err_intact"], c33_050["power_err_damaged"]),
        "midrib20_K_ret_eta050": c20_050["K_ret"],
        "midrib50_K_ret_eta050": c50_050["K_ret"],
        "midrib67_K_ret_eta050": c67_050["K_ret"],
        "midrib33_K_ret_eta005": c33_005["K_ret"],
        "midrib33_K_ret_eta200": c33_200["K_ret"],
        "K_intact_r3": b_r3["K_leaf"],
        "K_damaged_mid33_r3": c33_r3["K_damaged"],
        "midrib33_K_ret_r3": c33_r3["K_ret"],
        "midrib33_K_ret_edgelen": c33_el["K_ret"],
        "midrib33_K_ret_common_gox": c33_com["K_ret"],
        "K_intact_common_gox": b_com["K_leaf"],
        "K_damaged_common_gox": c33_com["K_damaged"],
        "midrib33_K_ret_fixed25": c33_fix["K_ret"],
        "midrib33_cut_r_mm": round(c33_050["cut_r_mm"], 4),
        "midrib33_n_removed_edges": c33_050["n_removed_edges"],
        "midrib33_removed_energy_frac": c33_050["removed_energy_frac"],
        "cut_energy_burden": byp["cut_energy_burden"],
        "cut_energy_over_K0": byp["cut_energy_over_K0"],
        "nonmidrib_flow_share": byp["nonmidrib_flow_share"],
        "cut_band_parallel_cond_ratio": byp["cut_band_parallel_cond_ratio"],
        "top5pct_energy_share": byp["top5pct_energy_share"],
        "K_bypass_eff": byp["K_bypass_eff"],
        "bypass_eff_ratio": byp["bypass_eff_ratio"],
        "bypass_cond_share": byp["bypass_cond_share"],
    }
    cmp_row = {
        "physical_leaf_id": lid,
        "n_edges_orig": leaf["n_edges_orig"],
        "n_edges_simple": leaf["n_edges_simple"],
        "n_parallel_edges": leaf["n_parallel_edges"],
        "parallel_edge_frac_pct": round(100.0 * leaf["n_parallel_edges"] / max(leaf["n_edges_orig"], 1), 4),
        "beta1_multigraph": leaf["beta1_multigraph"],
        "beta1_simple": leaf["beta1_simple"],
        "vol_multigraph_mm3": leaf["total_vol_mm3"],
        "vol_collapsed_mm3": vol_col,
        "vol_rel_diff_pct": 100.0 * (vol_col - leaf["total_vol_mm3"]) / max(leaf["total_vol_mm3"], 1e-30),
        "K4_intact_rel_diff_pct": 100.0 * (k4_col - b050["K_leaf"]) / max(b050["K_leaf"], 1e-30),
        "K3_intact_rel_diff_pct": 100.0 * (k3_col - b_r3["K_leaf"]) / max(b_r3["K_leaf"], 1e-30),
        "Kret4_diff_pp": 100.0 * (kr4_col - c33_050["K_ret"]),
        "Kret3_diff_pp": 100.0 * (kr3_col - c33_r3["K_ret"]),
        "cut_r_diff_mm": cut_r_col - c33_050["cut_r_mm"],
    }
    return hyd_row, cmp_row


def sample_18_area_normalized_centers(leaf: dict) -> list[dict]:
    gx, gy = leaf["gx_mm"], leaf["gy_mm"]
    x_min, x_max = float(gx.min()), float(gx.max())
    span_x = max(x_max - x_min, 1.0)
    u_all = (gx - x_min) / span_x if leaf["p_side"] == "left" else (x_max - gx) / span_x
    centers = []
    cid = 0
    for u_q in [0.25, 0.50, 0.75]:
        sl = np.abs(u_all - u_q) <= 0.04
        if sl.sum() < 20:
            sl = np.abs(u_all - u_q) <= 0.10
        gx_s, gy_s = gx[sl], gy[sl]
        cx_s = float(np.median(gx_s))
        _, by_s, _ = hc.backbone_point_at_s(leaf, u_q)
        for side_lbl, side_m in [("upper", gy_s >= by_s), ("lower", gy_s < by_s)]:
            ys_side = np.sort(gy_s[side_m])
            if len(ys_side) < 5:
                ys_side = np.sort(gy_s)
            ys_out = ys_side[::-1] if side_lbl == "lower" else ys_side
            for t_q in [0.15, 0.50, 0.85]:
                cy_s = float(ys_out[int(round(t_q * (len(ys_out) - 1)))])
                cid += 1
                centers.append({"center_id": f"C{cid:02d}", "long_q": u_q, "side": side_lbl, "trans_q": t_q, "cx_mm": cx_s, "cy_mm": cy_s})
    return centers


def worker_damage_leaf(task: dict):
    lid = task["physical_leaf_id"]
    sp = task["species"]
    inner_area = max(float(task["inner_area_mm2"]), 1.0)
    do_mc = bool(task["do_multicenter"])
    npz_p = Path(task["npz_path"])

    gs = hc.graph_spec_from_npz(npz_p, lid, "saved_npz")
    leaf = hc.prepare_canonical_leaf(gs)
    b050 = hc.make_baseline_robin(leaf, eta_nom=0.50, exponent=4.0, demand_mode="voronoi")

    zone_rows = []
    for zname in ZONES_6:
        cx, cy = hc.homologous_zone_center(leaf, zname)
        for sc in SCALES_7:
            ev = hc.evaluate_circular_lesion(leaf, cx, cy, sc, b050, mode="necrotic")
            ev.update({
                "physical_leaf_id": lid, "species": sp, "zone": zname,
                "damage_mode": "necrotic", "eta_nom": 0.50,
                "K_spec_intact": ev["K_intact"] / inner_area,
                "K_spec_damaged": ev["K_damaged"] / inner_area,
            })
            zone_rows.append(ev)
            if sc in (0.05, 0.20):
                ev_s = hc.evaluate_circular_lesion(leaf, cx, cy, sc, b050, mode="sink_only")
                ev_s.update({
                    "physical_leaf_id": lid, "species": sp, "zone": zname,
                    "damage_mode": "sink_only", "eta_nom": 0.50,
                    "K_spec_intact": ev_s["K_intact"] / inner_area,
                    "K_spec_damaged": ev_s["K_damaged"] / inner_area,
                })
                zone_rows.append(ev_s)

    mc_rows = []
    if do_mc:
        centers = sample_18_area_normalized_centers(leaf)
        for cinfo in centers:
            for sc in SCALES_7:
                ev = hc.evaluate_circular_lesion(leaf, cinfo["cx_mm"], cinfo["cy_mm"], sc, b050, mode="necrotic")
                ev.update({
                    "physical_leaf_id": lid, "species": sp,
                    "center_id": cinfo["center_id"], "long_q": cinfo["long_q"],
                    "side": cinfo["side"], "trans_q": cinfo["trans_q"],
                    "inner_area_mm2": inner_area,
                    "K_spec_intact": ev["K_intact"] / inner_area,
                    "K_spec_damaged": ev["K_damaged"] / inner_area,
                })
                mc_rows.append(ev)
    return zone_rows, mc_rows


def summarize_42_paired_contrasts(pairs_df: pd.DataFrame, dmg_df: pd.DataFrame, boot_seed: int, n_boot: int = 2000) -> pd.DataFrame:
    nec = dmg_df[dmg_df["damage_mode"] == "necrotic"].copy()
    idx_nec = nec.set_index(["physical_leaf_id", "zone", "nominal_area_frac"])
    n_pairs = len(pairs_df)
    rng = np.random.default_rng(boot_seed)
    boot_idx = rng.integers(0, n_pairs, size=(n_boot, n_pairs))

    rows = []
    for zname in ZONES_6:
        for sc in SCALES_7:
            c_kret, f_kret, c_kdmg, f_kdmg, c_hit, f_hit, c_rarea, f_rarea = [], [], [], [], [], [], [], []
            for _, pr in pairs_df.iterrows():
                rc = idx_nec.loc[(pr["cacao_id"], zname, sc)]
                rf = idx_nec.loc[(pr["coffee_id"], zname, sc)]
                c_kret.append(float(rc["K_ret"])); f_kret.append(float(rf["K_ret"]))
                c_kdmg.append(float(rc["K_damaged"])); f_kdmg.append(float(rf["K_damaged"]))
                c_hit.append(int(rc["backbone_hit"])); f_hit.append(int(rf["backbone_hit"]))
                c_rarea.append(float(rc["realized_area_frac"])); f_rarea.append(float(rf["realized_area_frac"]))

            c_k = np.array(c_kret); f_k = np.array(f_kret)
            diff_pp = (c_k - f_k) * 100.0
            med_d = float(np.median(diff_pp)); mean_d = float(np.mean(diff_pp))
            b_mat = diff_pp[boot_idx]
            med_lo, med_hi = np.percentile(np.median(b_mat, axis=1), [2.5, 97.5])
            mean_lo, mean_hi = np.percentile(np.mean(b_mat, axis=1), [2.5, 97.5])

            cof_wins = int(np.sum(f_k > c_k))
            nonzero = int(np.sum(np.abs(diff_pp) > 1e-9))
            pr_cof = cof_wins / max(n_pairs, 1)
            pr_lo, pr_hi = np.percentile(np.mean(b_mat < 0.0, axis=1), [2.5, 97.5])

            p_sign = float(binomtest(cof_wins, max(nonzero, 1), 0.5).pvalue) if nonzero > 0 else 1.0
            try:
                p_wilc = float(wilcoxon(diff_pp, zero_method="wilcox").pvalue) if nonzero > 0 else 1.0
            except Exception:
                p_wilc = 1.0

            log_r = np.log(np.maximum(np.array(c_kdmg), 1e-30) / np.maximum(np.array(f_kdmg), 1e-30))
            med_ratio_kdmg = float(np.exp(np.median(log_r)))
            r_lo, r_hi = np.exp(np.percentile(np.median(log_r[boot_idx], axis=1), [2.5, 97.5]))

            rows.append({
                "zone": zname, "nominal_area_frac": sc, "n_pairs": n_pairs,
                "cacao_median_Kret": round(float(np.median(c_k)), 4),
                "coffee_median_Kret": round(float(np.median(f_k)), 4),
                "paired_median_diff_pp": round(med_d, 3),
                "paired_median_ci_lo_pp": round(float(med_lo), 3),
                "paired_median_ci_hi_pp": round(float(med_hi), 3),
                "paired_mean_diff_pp": round(mean_d, 3),
                "paired_mean_ci_lo_pp": round(float(mean_lo), 3),
                "paired_mean_ci_hi_pp": round(float(mean_hi), 3),
                "coffee_wins_n": cof_wins,
                "pr_coffee_gt_cacao": round(pr_cof, 4),
                "pr_coffee_ci_lo": round(float(pr_lo), 4),
                "pr_coffee_ci_hi": round(float(pr_hi), 4),
                "p_wilcoxon": p_wilc, "p_sign_test": p_sign,
                "cacao_backbone_hit_rate": round(float(np.mean(c_hit)), 4),
                "coffee_backbone_hit_rate": round(float(np.mean(f_hit)), 4),
                "cacao_median_realized_frac": round(float(np.median(c_rarea)), 4),
                "coffee_median_realized_frac": round(float(np.median(f_rarea)), 4),
                "K_damaged_ratio_cacao_over_coffee": round(med_ratio_kdmg, 4),
                "K_damaged_ratio_ci_lo": round(float(r_lo), 4),
                "K_damaged_ratio_ci_hi": round(float(r_hi), 4),
            })

    out = pd.DataFrame(rows)
    for pcol, qcol in [("p_wilcoxon", "q_bh42_wilcoxon"), ("p_sign_test", "q_bh42_sign")]:
        pvals = out[pcol].to_numpy(dtype=float)
        m = len(pvals); order = np.argsort(pvals); ranked = pvals[order]
        q_raw = ranked * m / np.arange(1, m + 1)
        q_mon = np.minimum.accumulate(q_raw[::-1])[::-1]
        q_out = np.empty(m, dtype=float); q_out[order] = np.clip(q_mon, 0.0, 1.0)
        out[qcol] = q_out
    return out


def main():
    ap = argparse.ArgumentParser(description="Revision v4 Step B: Multigraph-preserving 706 hydraulics, conservation audit & damage geometry.")
    ap.add_argument("--graph-root", default=None)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    graph_root = resolve_graph_root(PROJ, args.graph_root)
    if graph_root is None or len(list(graph_root.glob("*.npz"))) != 706:
        print("NOT_RUN_MISSING_INPUT: v4_02 requires 706 .npz graphs (--graph-root).", file=sys.stderr)
        sys.exit(5)

    t0 = time.time()
    seed_log = SeedLogger("v4_02_multigraph_hydraulics_and_damage.py")
    m1 = verify_matching_gate_m1()
    print("GATE M1 PASSED:", m1, flush=True)

    df = pd.read_csv(PROJ / "ledgers" / "digital_vascular_twin_706leaves_master.csv")
    ov_all = df[(((df["species"] == "Theobroma_cacao") & (df["stage"] == "E")) | (df["species"] == "Coffea_arabica")) & df["inner_area_mm2"].between(2500, 8500)].sort_values("physical_leaf_id")

    sample_20 = ov_all.iloc[np.round(np.linspace(0, len(ov_all) - 1, 20)).astype(int)]
    g_per_a = []
    for _, r in sample_20.iterrows():
        gs = hc.graph_spec_from_npz(graph_root / f"{r['physical_leaf_id']}.npz", r["physical_leaf_id"])
        lf = hc.prepare_canonical_leaf(gs)
        kv0 = hc.compute_pure_vein_K(lf["n"], lf["src"], lf["eu"], lf["ev"], lf["k4"], lf["w_vor"])
        g_per_a.append((kv0 / 0.50) / max(lf["leaf_poly_area_mm2"], 1.0))
    common_g_ox_per_mm2 = float(np.median(g_per_a))
    print(f"Common g_ox per lamina area anchor (multigraph): {common_g_ox_per_mm2:.6e}", flush=True)

    # PART 1: All 706 leaves multigraph hydraulics + V3-01 multigraph-vs-collapsed impact audit
    print("\n=== PART 1: MULTIGRAPH HYDRAULICS & V3-01 COLLAPSE IMPACT AUDIT (706 LEAVES) ===", flush=True)
    tasks_706 = [
        {"physical_leaf_id": str(r["physical_leaf_id"]), "npz_path": str(graph_root / f"{r['physical_leaf_id']}.npz"),
         "inner_area_mm2": float(r["inner_area_mm2"]), "common_g_ox_per_mm2": common_g_ox_per_mm2}
        for _, r in df.iterrows()
    ]
    rows_706, cmp_706 = [], []
    t1 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(worker_706_leaf_hydraulics, t) for t in tasks_706]
        done = 0
        for fut in as_completed(futs):
            hr, cr = fut.result()
            rows_706.append(hr); cmp_706.append(cr)
            done += 1
            if done % 100 == 0 or done == len(tasks_706):
                print(f"  706-leaf multigraph progress: {done}/{len(tasks_706)} ({time.time()-t1:.1f}s)", flush=True)

    hyd_df = pd.DataFrame(rows_706).sort_values("physical_leaf_id")
    cmp_df = pd.DataFrame(cmp_706).sort_values("physical_leaf_id")
    assert len(hyd_df) == 706 and hyd_df["physical_leaf_id"].nunique() == 706
    assert (hyd_df["midrib33_K_ret_eta050"] >= 0.0).all() and (hyd_df["midrib33_K_ret_eta050"] <= 1.0).all()
    hyd_df.to_csv(OUT_HYD / "robin_hydraulics_706leaves_v4.csv", index=False)
    cmp_df.to_csv(OUT_HYD / "multigraph_vs_collapsed_706leaves_v4.csv", index=False)

    cmp_sum = {
        "n_leaves": 706,
        "n_leaves_with_parallel_edges": int((cmp_df["n_parallel_edges"] > 0).sum()),
        "total_parallel_edges": int(cmp_df["n_parallel_edges"].sum()),
        "median_parallel_edge_frac_pct": round(float(cmp_df["parallel_edge_frac_pct"].median()), 4),
        "max_parallel_edge_frac_pct": round(float(cmp_df["parallel_edge_frac_pct"].max()), 4),
        "vol_rel_diff_pct_median": round(float(cmp_df["vol_rel_diff_pct"].median()), 4),
        "vol_rel_diff_pct_p95_abs": round(float(np.percentile(np.abs(cmp_df["vol_rel_diff_pct"]), 95)), 4),
        "vol_rel_diff_pct_max_abs": round(float(np.max(np.abs(cmp_df["vol_rel_diff_pct"]))), 4),
        "K4_intact_rel_diff_pct_max_abs": round(float(np.max(np.abs(cmp_df["K4_intact_rel_diff_pct"]))), 6),
        "K3_intact_rel_diff_pct_median_abs": round(float(np.median(np.abs(cmp_df["K3_intact_rel_diff_pct"]))), 4),
        "K3_intact_rel_diff_pct_max_abs": round(float(np.max(np.abs(cmp_df["K3_intact_rel_diff_pct"]))), 4),
        "Kret4_diff_pp_median_abs": round(float(np.median(np.abs(cmp_df["Kret4_diff_pp"]))), 6),
        "Kret4_diff_pp_max_abs": round(float(np.max(np.abs(cmp_df["Kret4_diff_pp"]))), 6),
        "Kret3_diff_pp_median_abs": round(float(np.median(np.abs(cmp_df["Kret3_diff_pp"]))), 6),
        "Kret3_diff_pp_max_abs": round(float(np.max(np.abs(cmp_df["Kret3_diff_pp"]))), 6),
        "n_leaves_cut_r_changed": int((np.abs(cmp_df["cut_r_diff_mm"]) > 1e-9).sum()),
        "max_abs_cut_r_diff_mm": round(float(np.max(np.abs(cmp_df["cut_r_diff_mm"]))), 6),
    }
    (OUT_HYD / "multigraph_vs_collapsed_summary_v4.json").write_text(json.dumps(cmp_sum, indent=2), encoding="utf-8")
    print("V3-01 MULTIGRAPH VS COLLAPSED 706-LEAF IMPACT:", json.dumps(cmp_sum, indent=2), flush=True)

    # PART 2: Optimal two-stage Hungarian matching at <=5% & <=15%
    cac_ov = ov_all[ov_all["species"] == "Theobroma_cacao"].sort_values("physical_leaf_id")
    cof_ov = ov_all[ov_all["species"] == "Coffea_arabica"].sort_values("physical_leaf_id")
    p5 = optimal_max_card_min_cost_match(cac_ov["physical_leaf_id"].to_numpy(), cac_ov["inner_area_mm2"].to_numpy(),
                                         cof_ov["physical_leaf_id"].to_numpy(), cof_ov["inner_area_mm2"].to_numpy(), 0.05)
    p15 = optimal_max_card_min_cost_match(cac_ov["physical_leaf_id"].to_numpy(), cac_ov["inner_area_mm2"].to_numpy(),
                                          cof_ov["physical_leaf_id"].to_numpy(), cof_ov["inner_area_mm2"].to_numpy(), 0.15)
    p5.to_csv(OUT_HYD / "matched_pairs_5pct_v4.csv", index=False)
    p15.to_csv(OUT_HYD / "matched_pairs_15pct_v4.csv", index=False)

    matched_5_set = set(p5["cacao_id"]) | set(p5["coffee_id"])
    matched_15_set = set(p15["cacao_id"]) | set(p15["coffee_id"])
    unm_df = ov_all[["physical_leaf_id", "species", "inner_area_mm2"]].copy()
    unm_df["in_5pct_match"] = unm_df["physical_leaf_id"].isin(matched_5_set)
    unm_df["in_15pct_match"] = unm_df["physical_leaf_id"].isin(matched_15_set)
    unm_df.to_csv(OUT_HYD / "overlap_332_matching_membership_v4.csv", index=False)

    match_info = {
        "gate_m1": m1, "overlap_pool_total": int(len(ov_all)),
        "overlap_pool_cacao": int(len(cac_ov)), "overlap_pool_coffee": int(len(cof_ov)),
        "match_5pct_n_pairs": int(len(p5)),
        "match_5pct_median_ratio_mismatch_pct": round(float(p5["ratio_mismatch_pct"].median()), 4),
        "match_5pct_max_ratio_mismatch_pct": round(float(p5["ratio_mismatch_pct"].max()), 4),
        "match_15pct_n_pairs": int(len(p15)),
        "match_15pct_median_ratio_mismatch_pct": round(float(p15["ratio_mismatch_pct"].median()), 4),
        "match_15pct_max_ratio_mismatch_pct": round(float(p15["ratio_mismatch_pct"].max()), 4),
        "common_g_ox_per_mm2_anchor": common_g_ox_per_mm2,
    }
    (OUT_HYD / "matching_balance_v4.json").write_text(json.dumps(match_info, indent=2), encoding="utf-8")

    # PART 3: Full 42-cond zone sweep + 18-center x 7-scale = 20,664 simulated lesions on exact multigraph!
    print("\n=== PART 3: 42-COND SWEEP + 20,664 MULTIGRAPH SIMULATED LESIONS ===", flush=True)
    union_ids = sorted(matched_5_set | matched_15_set)
    sp_map = dict(zip(ov_all["physical_leaf_id"], ov_all["species"]))
    area_map = dict(zip(ov_all["physical_leaf_id"], ov_all["inner_area_mm2"]))
    dmg_tasks = [
        {"physical_leaf_id": lid, "species": sp_map[lid], "inner_area_mm2": float(area_map[lid]),
         "do_multicenter": lid in matched_5_set, "npz_path": str(graph_root / f"{lid}.npz")}
        for lid in union_ids
    ]
    t2 = time.time()
    all_zone, all_mc = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(worker_damage_leaf, t) for t in dmg_tasks]
        done = 0
        for fut in as_completed(futs):
            zr, mr = fut.result()
            all_zone.extend(zr); all_mc.extend(mr)
            done += 1
            if done % 30 == 0 or done == len(dmg_tasks):
                print(f"  Damage geometry progress: {done}/{len(dmg_tasks)} leaves ({time.time()-t2:.1f}s)", flush=True)

    z_df = pd.DataFrame(all_zone).sort_values(["physical_leaf_id", "damage_mode", "zone", "nominal_area_frac"])
    mc_df = pd.DataFrame(all_mc).sort_values(["physical_leaf_id", "center_id", "nominal_area_frac"])
    z_df.to_csv(OUT_HYD / "damage_42cond_matched_v4.csv", index=False)
    mc_df.to_csv(OUT_HYD / "damage_multicenter_raw_v4.csv", index=False)

    s5 = summarize_42_paired_contrasts(p5, z_df, seed_log.derive("boot_42cond", "match5pct", 0), n_boot=2000)
    s15 = summarize_42_paired_contrasts(p15, z_df, seed_log.derive("boot_42cond", "match15pct", 0), n_boot=2000)
    s5.to_csv(OUT_HYD / "damage_42cond_paired_contrasts_5pct_v4.csv", index=False)
    s15.to_csv(OUT_HYD / "damage_42cond_paired_contrasts_15pct_v4.csv", index=False)

    mc_leaf = mc_df.groupby(["physical_leaf_id", "species", "nominal_area_frac"]).agg(
        hit_prob=("backbone_hit", "mean"),
        mean_Kret=("K_ret", "mean"),
        median_Kret=("K_ret", "median"),
        mean_Kdamaged=("K_damaged", "mean"),
        mean_Kspec_damaged=("K_spec_damaged", "mean"),
        mean_realized_frac=("realized_area_frac", "mean"),
        n_centers=("center_id", "count"),
    ).reset_index()
    mc_leaf.to_csv(OUT_HYD / "damage_multicenter_leaf_summary_v4.csv", index=False)

    seed_log.save(REV4 / "data" / "provenance" / "seeds_v4_02.csv")
    print(f"ALL v4_02 MULTIGRAPH HYDRAULICS & DAMAGE COMPLETE in {(time.time()-t0)/60.0:.2f} min!", flush=True)


if __name__ == "__main__":
    main()

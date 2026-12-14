#!/usr/bin/env python3
"""
v4_03_counterfactuals_bypass_exposure_and_finite_cut.py — Revision v4 Steps D & E (V3-01, V3-02, V3-11 + Depth 1 & 2):
  1. Multigraph-preserving 30-pair (60-leaf) computational counterfactual suite:
     - Exact edge-ID Kruskal MST (beta1 == 0 strictly on multigraphs!), random-weight Kruskal null
       (accurately named rather than uniform spanning tree), exact uncollapsed volume sum(pi r^2 l).
     - Logs explicit before/after radius, volume, and energy allocation across backbone vs top-10% lateral
       highways vs minor veins under rank-preserving donor CDF transplant (donor_cdf_redistribution_60leaves_v4.csv).
  2. Depth Analysis 2: Finite cut progression (10%, 25%, 50%, 75%, 90%, 100% conductance attenuation at midrib cut)
     linking infinitesimal baseline cut-edge energy sensitivity to nonlinear finite loss & bypass power rerouting.
  3. Depth Analysis 1: Exposure x Consequence decomposition of modeled post-damage supply across all 20,664 lesions
     (82 tight pairs, 5,000-rep pair bootstrap CIs) for both K_spec_damaged and K_ret.
  4. Baseline-incremental 5-fold held-out surrogate benchmark (V3-02) on identical folds with strict in-fold
     preprocessing/nested RidgeCV comparing B0 (intact K_spec), B1 (geometry+loops), B2 (pre-cut energy+cut-plane),
     B3 (post-cut bypass), B4a (B0+B2), B4b (B0+B2+B3), and B5 (All) across K_ret, log10(K_ret), and log10(K_spec_damaged),
     exporting Delta R^2, Delta MAE (paired bootstrap CIs), calibration slopes, and full-precision OOF predictions.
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
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.stats import spearmanr, wilcoxon
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
REV4 = SCRIPT_DIR.parent
PROJ = REV4.parent
OUT_CF = REV4 / "data" / "counterfactuals"
OUT_CF.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(SCRIPT_DIR))
import v4_hydraulics_core as hc
from v4_seed_utils import BASE_SEED_V4, SeedLogger, resolve_graph_root, stable_seed


# ==============================================================================
# EXACT MULTIGRAPH VOLUME, UNION-FIND KRUSKAL SPANNING FOREST & QUANTILE HELPERS
# ==============================================================================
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


def kruskal_multigraph_spanning_forest(n: int, eu: np.ndarray, ev: np.ndarray, priority_desc: np.ndarray) -> np.ndarray:
    """
    Exact edge-ID Union-Find Kruskal spanning forest on a MULTIGRAPH (picks at most ONE edge_id per
    parallel pair, guaranteeing exact cycle rank beta_1 == 0!). Sorts edges in descending priority_desc.
    """
    parent = np.arange(n, dtype=np.int32)
    rank = np.zeros(n, dtype=np.int8)
    order = np.argsort(-priority_desc, kind="mergesort")
    keep = np.zeros(len(eu), dtype=bool)

    for e_i in order:
        a = int(eu[e_i])
        b = int(ev[e_i])
        # Iterative path compression
        ra = a
        while parent[ra] != ra:
            parent[ra] = parent[parent[ra]]
            ra = int(parent[ra])
        rb = b
        while parent[rb] != rb:
            parent[rb] = parent[parent[rb]]
            rb = int(parent[rb])
        if ra != rb:
            keep[e_i] = True
            if rank[ra] < rank[rb]:
                parent[ra] = rb
            elif rank[ra] > rank[rb]:
                parent[rb] = ra
            else:
                parent[rb] = ra
                rank[ra] += 1
    return keep


def count_loops_multigraph(n: int, eu: np.ndarray, ev: np.ndarray, edge_mask: np.ndarray) -> tuple[int, float]:
    au, av = eu[edge_mask], ev[edge_mask]
    m_act = int(len(au))
    if m_act == 0:
        return 0, 0.0
    adj = sparse.coo_matrix(
        (np.ones(2 * m_act, dtype=np.int8), (np.concatenate([au, av]), np.concatenate([av, au]))),
        shape=(n, n),
    ).tocsr()
    n_cc, _ = connected_components(adj, directed=False)
    deg = np.zeros(n, dtype=np.int32)
    np.add.at(deg, au, 1); np.add.at(deg, av, 1)
    active_nodes = int((deg > 0).sum())
    beta1 = max(0, m_act - n + int(n_cc))
    return beta1, float(2.0 * m_act / max(active_nodes, 1))


def rank_quantile_transplant(r_recip: np.ndarray, el_recip: np.ndarray, r_donor: np.ndarray, el_donor: np.ndarray, length_weighted: bool = False) -> np.ndarray:
    ord_r = np.argsort(r_recip, kind="mergesort")
    ord_d = np.argsort(r_donor, kind="mergesort")
    r_d_sorted = r_donor[ord_d]
    if not length_weighted:
        q_r = (np.arange(len(r_recip), dtype=np.float64) + 0.5) / len(r_recip)
        q_d = (np.arange(len(r_donor), dtype=np.float64) + 0.5) / len(r_donor)
    else:
        w_r = el_recip[ord_r]; q_r = (np.cumsum(w_r) - 0.5 * w_r) / max(float(w_r.sum()), 1e-30)
        w_d = el_donor[ord_d]; q_d = (np.cumsum(w_d) - 0.5 * w_d) / max(float(w_d.sum()), 1e-30)
    r_out = np.empty_like(r_recip)
    r_out[ord_r] = np.interp(q_r, q_d, r_d_sorted)
    return r_out


def eval_variant(
    leaf: dict, r_mm_var: np.ndarray, active_edge_mask: np.ndarray, g_ox_fixed: np.ndarray,
    les20_cx: float, les20_cy: float, orig_vol: float, K0_orig: float, Kd_mid_orig: float, Kd_les_orig: float,
    rescale_factor: float = 1.0, return_states: bool = False,
):
    k_var = np.where(active_edge_mask, (r_mm_var ** 4) / leaf["el"], 0.0)
    base = hc.solve_robin_network(leaf["n"], leaf["src"], leaf["eu"], leaf["ev"], k_var, g_ox_fixed, edge_mask=active_edge_mask)

    cx_m, cy_m, cut_r, _ = hc.midrib_cut_disk(leaf, 0.33, "local_caliber")
    keep_mid = active_edge_mask & hc.segment_circle_keep_mask(leaf["xs"], leaf["ys"], leaf["eu"], leaf["ev"], cx_m, cy_m, cut_r)
    sink_mid = ((leaf["xs"] - cx_m) ** 2 + (leaf["ys"] - cy_m) ** 2) > (cut_r * cut_r)
    sink_mid[leaf["src"]] = True
    cut_m = hc.solve_robin_network(leaf["n"], leaf["src"], leaf["eu"], leaf["ev"], k_var, g_ox_fixed, edge_mask=keep_mid, active_sink_mask=sink_mid)

    r_les20 = float(np.sqrt(0.20 * leaf["leaf_poly_area_mm2"] / np.pi))
    keep_les = active_edge_mask & hc.segment_circle_keep_mask(leaf["xs"], leaf["ys"], leaf["eu"], leaf["ev"], les20_cx, les20_cy, r_les20)
    sink_les = ((leaf["xs"] - les20_cx) ** 2 + (leaf["ys"] - les20_cy) ** 2) > (r_les20 * r_les20)
    sink_les[leaf["src"]] = True
    cut_l = hc.solve_robin_network(leaf["n"], leaf["src"], leaf["eu"], leaf["ev"], k_var, g_ox_fixed, edge_mask=keep_les, active_sink_mask=sink_les)

    v_var = exact_volume(r_mm_var, leaf["el"], active_edge_mask)
    vol_rel_err = (v_var - orig_vol) / max(orig_vol, 1e-30)
    beta1, mdeg = count_loops_multigraph(leaf["n"], leaf["eu"], leaf["ev"], active_edge_mask)
    K0, Kdm, Kdl = base["K_leaf"], cut_m["K_leaf"], cut_l["K_leaf"]
    rho_lr = float(spearmanr(leaf["el"][active_edge_mask], r_mm_var[active_edge_mask]).statistic) if active_edge_mask.sum() >= 5 else np.nan

    res = {
        "K_intact": K0, "K_damaged_mid33": Kdm,
        "K_ret_mid33": float(np.clip(Kdm / max(K0, 1e-30), 0.0, 1.0)),
        "K_damaged_les20": Kdl,
        "K_ret_les20": float(np.clip(Kdl / max(K0, 1e-30), 0.0, 1.0)),
        "K_intact_rel_orig": K0 / max(K0_orig, 1e-30),
        "K_damaged_mid33_rel_orig_dmg": Kdm / max(Kd_mid_orig, 1e-30),
        "K_damaged_les20_rel_orig_dmg": Kdl / max(Kd_les_orig, 1e-30),
        "vol_rel_err": vol_rel_err, "caliber_rescale_factor": rescale_factor, "len_rad_spearman": rho_lr,
        "n_active_edges": int(active_edge_mask.sum()), "n_loops_after": beta1, "mean_degree_after": round(mdeg, 4),
        "R_ox_over_R_vein_intact": base["R_ox_over_R_vein_actual"], "R_ox_over_R_vein_mid33": cut_m["R_ox_over_R_vein_actual"],
    }
    if return_states:
        return res, base, cut_m
    return res


def worker_counterfactual_pair_v4(task: dict):
    pair_id, cac_id, cof_id = task["pair_id"], task["cacao_id"], task["coffee_id"]
    graph_root = Path(task["graph_root"])
    lf_c = hc.prepare_canonical_leaf(hc.graph_spec_from_npz(graph_root / f"{cac_id}.npz", cac_id))
    lf_f = hc.prepare_canonical_leaf(hc.graph_spec_from_npz(graph_root / f"{cof_id}.npz", cof_id))

    pair_rows, seed_rows, fin_rows, cdf_rows = [], [], [], []

    for sp_lbl, leaf, donor_leaf in [("Theobroma_cacao", lf_c, lf_f), ("Coffea_arabica", lf_f, lf_c)]:
        lid, n, m = leaf["leaf_id"], leaf["n"], leaf["m"]
        el, r0, orig_vol = leaf["el"], leaf["er_mm"], leaf["total_vol_mm3"]
        all_e = np.ones(m, dtype=bool)
        bb_m = leaf["bb_edge_mask"]
        non_bb = ~bb_m
        non_bb_idx = np.where(non_bb)[0]

        b0 = hc.make_baseline_robin(leaf, eta_nom=0.50, exponent=4.0, demand_mode="voronoi")
        g_ox_fixed = b0["g_ox"]
        les20_cx, les20_cy = hc.homologous_zone_center(leaf, "mid_midrib")

        # Depth Analysis 2: Finite cut progression (10%, 25%, 50%, 75%, 90%, 100%) on exact multigraph!
        for fr in hc.evaluate_finite_cut_attenuation(leaf, b0, s_frac_target=0.33):
            fr.update({"pair_id": pair_id, "physical_leaf_id": lid, "species": sp_lbl})
            fin_rows.append(fr)

        c0, st0_base, st0_cut = eval_variant(leaf, r0, all_e, g_ox_fixed, les20_cx, les20_cy, orig_vol, b0["K_leaf"], 1.0, 1.0, return_states=True)
        K0_orig, Kd_mid_orig, Kd_les_orig = c0["K_intact"], c0["K_damaged_mid33"], c0["K_damaged_les20"]
        c0["K_intact_rel_orig"] = c0["K_damaged_mid33_rel_orig_dmg"] = c0["K_damaged_les20_rel_orig_dmg"] = 1.0

        def emit(model_name, stats_dict, rep_n=1, mc_se_kret=0.0, mc_se_kdmg=0.0):
            rec = {"pair_id": pair_id, "physical_leaf_id": lid, "species": sp_lbl, "model": model_name,
                   "n_replicates": rep_n, "mc_se_K_ret_mid33": round(mc_se_kret, 6), "mc_se_K_damaged_rel": round(mc_se_kdmg, 6)}
            rec.update(stats_dict)
            pair_rows.append(rec)

        emit("CF0_Real", c0)

        r_flat = np.full(m, np.sqrt(orig_vol / max(float(np.pi * el.sum()), 1e-30)), dtype=np.float64)
        emit("CF1_FlatCaliber_IsoVol", eval_variant(leaf, r_flat, all_e, g_ox_fixed, les20_cx, les20_cy, orig_vol, K0_orig, Kd_mid_orig, Kd_les_orig, 1.0))

        # Backbone distance for non-midrib edges
        emx = 0.5 * (leaf["xs"][leaf["eu"][non_bb_idx]] + leaf["xs"][leaf["ev"][non_bb_idx]])
        emy = 0.5 * (leaf["ys"][leaf["eu"][non_bb_idx]] + leaf["ys"][leaf["ev"][non_bb_idx]])
        bb_xy = np.column_stack([leaf["xs"][leaf["path_nodes"]], leaf["ys"][leaf["path_nodes"]]])
        d_bb_nonbb, _ = cKDTree(bb_xy).query(np.column_stack([emx, emy]), workers=1)

        def run_perm_family(tag: str, bin_labels: np.ndarray | None, n_reps: int = 10):
            rep_dicts = []
            for rep in range(n_reps):
                s_i = stable_seed(BASE_SEED_V4, "v4_03", tag, lid, rep)
                seed_rows.append({"script": "v4_03", "purpose": tag, "key": f"{lid}|{rep}", "seed_uint32": s_i})
                rng = np.random.default_rng(s_i)
                r_p = r0.copy()
                if bin_labels is None:
                    r_p[non_bb_idx] = rng.permutation(r0[non_bb_idx])
                else:
                    for b_id in np.unique(bin_labels):
                        sub_idx = non_bb_idx[bin_labels == b_id]
                        if len(sub_idx) > 1:
                            r_p[sub_idx] = rng.permutation(r0[sub_idx])
                bb_vol = exact_volume(r0, el, bb_m)
                r_p, sc_f = rescale_to_volume(r_p, el, max(orig_vol - bb_vol, 1e-12), active_mask=non_bb)
                rep_dicts.append(eval_variant(leaf, r_p, all_e, g_ox_fixed, les20_cx, les20_cy, orig_vol, K0_orig, Kd_mid_orig, Kd_les_orig, sc_f))
            agg = {k: float(np.nanmean([d[k] for d in rep_dicts])) for k in rep_dicts[0].keys()}
            emit(tag, agg, rep_n=n_reps,
                 mc_se_kret=float(np.nanstd([d["K_ret_mid33"] for d in rep_dicts], ddof=1) / np.sqrt(n_reps)),
                 mc_se_kdmg=float(np.nanstd([d["K_damaged_mid33_rel_orig_dmg"] for d in rep_dicts], ddof=1) / np.sqrt(n_reps)))

        len_bins = pd.qcut(el[non_bb_idx], q=5, labels=False, duplicates="drop").astype(int)
        dist_bins = pd.qcut(d_bb_nonbb, q=5, labels=False, duplicates="drop").astype(int)
        run_perm_family("CF2a_PermNonMidrib_Unrestricted_IsoVol", None, n_reps=10)
        run_perm_family("CF2b_PermNonMidrib_LengthStrat_IsoVol", len_bins, n_reps=10)
        run_perm_family("CF2c_PermNonMidrib_DistStrat_IsoVol", dist_bins, n_reps=10)

        # EXACT Multigraph Union-Find Kruskal Max-Conductance MST (strictly beta1 == 0!)
        mst_m = kruskal_multigraph_spanning_forest(n, leaf["eu"], leaf["ev"], leaf["k4"])
        loop_idx = np.where(~mst_m)[0]
        n_cut30 = int(round(0.30 * len(loop_idx)))

        # CF3a/b: Lowest-conductance 30% non-MST loop removal (preserves max-conductance backbone!)
        m_cut30 = all_e.copy()
        if n_cut30 > 0:
            m_cut30[loop_idx[np.argsort(leaf["k4"][loop_idx])[:n_cut30]]] = False
        emit("CF3a_LowCondLoopCut30_NoReinvest", eval_variant(leaf, r0, m_cut30, g_ox_fixed, les20_cx, les20_cy, orig_vol, K0_orig, Kd_mid_orig, Kd_les_orig, 1.0))
        r_30_iso, sc_30 = rescale_to_volume(r0, el, orig_vol, active_mask=m_cut30)
        emit("CF3b_LowCondLoopCut30_IsoVol", eval_variant(leaf, r_30_iso, m_cut30, g_ox_fixed, les20_cx, les20_cy, orig_vol, K0_orig, Kd_mid_orig, Kd_les_orig, sc_30))

        # CF3c/d: Random 30% non-MST loop removal (5 reps)
        rep_3c, rep_3d = [], []
        for rep in range(5):
            s_i = stable_seed(BASE_SEED_V4, "v4_03", "CF3_RandLoopCut30", lid, rep)
            seed_rows.append({"script": "v4_03", "purpose": "CF3_RandLoopCut30", "key": f"{lid}|{rep}", "seed_uint32": s_i})
            rng = np.random.default_rng(s_i)
            m_rc = all_e.copy()
            if n_cut30 > 0:
                m_rc[rng.choice(loop_idx, size=n_cut30, replace=False)] = False
            rep_3c.append(eval_variant(leaf, r0, m_rc, g_ox_fixed, les20_cx, les20_cy, orig_vol, K0_orig, Kd_mid_orig, Kd_les_orig, 1.0))
            r_rc_iso, sc_rc = rescale_to_volume(r0, el, orig_vol, active_mask=m_rc)
            rep_3d.append(eval_variant(leaf, r_rc_iso, m_rc, g_ox_fixed, les20_cx, les20_cy, orig_vol, K0_orig, Kd_mid_orig, Kd_les_orig, sc_rc))
        for tag, rlist in [("CF3c_RandLoopCut30_NoReinvest", rep_3c), ("CF3d_RandLoopCut30_IsoVol", rep_3d)]:
            agg = {k: float(np.nanmean([d[k] for d in rlist])) for k in rlist[0].keys()}
            emit(tag, agg, rep_n=5,
                 mc_se_kret=float(np.nanstd([d["K_ret_mid33"] for d in rlist], ddof=1) / np.sqrt(5)),
                 mc_se_kdmg=float(np.nanstd([d["K_damaged_mid33_rel_orig_dmg"] for d in rlist], ddof=1) / np.sqrt(5)))

        # CF4a/b: Max-Conductance MST (100% loop removal)
        emit("CF4a_MaxCondMST_NoReinvest", eval_variant(leaf, r0, mst_m, g_ox_fixed, les20_cx, les20_cy, orig_vol, K0_orig, Kd_mid_orig, Kd_les_orig, 1.0))
        r_mst_iso, sc_mst = rescale_to_volume(r0, el, orig_vol, active_mask=mst_m)
        emit("CF4b_MaxCondMST_IsoVol", eval_variant(leaf, r_mst_iso, mst_m, g_ox_fixed, les20_cx, les20_cy, orig_vol, K0_orig, Kd_mid_orig, Kd_les_orig, sc_mst))

        # CF4c/d: Random-Weight Kruskal Spanning-Tree Null (accurately named; NOT uniform spanning tree!)
        rep_4c, rep_4d = [], []
        for rep in range(5):
            s_i = stable_seed(BASE_SEED_V4, "v4_03", "CF4_RandWeightKruskalTree", lid, rep)
            seed_rows.append({"script": "v4_03", "purpose": "CF4_RandWeightKruskalTree", "key": f"{lid}|{rep}", "seed_uint32": s_i})
            rng = np.random.default_rng(s_i)
            rst_m = kruskal_multigraph_spanning_forest(n, leaf["eu"], leaf["ev"], rng.random(m))
            rep_4c.append(eval_variant(leaf, r0, rst_m, g_ox_fixed, les20_cx, les20_cy, orig_vol, K0_orig, Kd_mid_orig, Kd_les_orig, 1.0))
            r_rst_iso, sc_rst = rescale_to_volume(r0, el, orig_vol, active_mask=rst_m)
            rep_4d.append(eval_variant(leaf, r_rst_iso, rst_m, g_ox_fixed, les20_cx, les20_cy, orig_vol, K0_orig, Kd_mid_orig, Kd_les_orig, sc_rst))
        for tag, rlist in [("CF4c_RandWeightKruskal_NoReinvest", rep_4c), ("CF4d_RandWeightKruskal_IsoVol", rep_4d)]:
            agg = {k: float(np.nanmean([d[k] for d in rlist])) for k in rlist[0].keys()}
            emit(tag, agg, rep_n=5,
                 mc_se_kret=float(np.nanstd([d["K_ret_mid33"] for d in rlist], ddof=1) / np.sqrt(5)),
                 mc_se_kdmg=float(np.nanstd([d["K_damaged_mid33_rel_orig_dmg"] for d in rlist], ddof=1) / np.sqrt(5)))

        # CF5a & CF5b Donor Radius-Distribution Shape Transplant + explicit before/after allocation audit!
        q90_nonbb = float(np.percentile(r0[non_bb], 90.0)) if non_bb.any() else float(np.max(r0))
        lat_top10_m = non_bb & (r0 >= q90_nonbb)
        minor_bot90_m = non_bb & (r0 < q90_nonbb)

        for tag, lw_flag in [("CF5a_DonorProfile_EdgeWeighted_IsoVol", False), ("CF5b_DonorProfile_LenWeighted_IsoVol", True)]:
            r_tr = rank_quantile_transplant(r0, el, donor_leaf["er_mm"], donor_leaf["el"], length_weighted=lw_flag)
            r_tr_iso, sc_tr = rescale_to_volume(r_tr, el, orig_vol, active_mask=all_e)
            v_res, st_tr_base, st_tr_cut = eval_variant(leaf, r_tr_iso, all_e, g_ox_fixed, les20_cx, les20_cy, orig_vol, K0_orig, Kd_mid_orig, Kd_les_orig, sc_tr, return_states=True)
            emit(tag, v_res)
            # Record exact before/after volume share, median radius, & post-cut energy share across 3 edge strata!
            for stratum, smask in [("backbone", bb_m), ("lateral_top10pct_nonbb", lat_top10_m), ("minor_bot90pct_nonbb", minor_bot90_m)]:
                v_before = exact_volume(r0, el, smask) / max(orig_vol, 1e-30)
                v_after = exact_volume(r_tr_iso, el, smask) / max(orig_vol, 1e-30)
                e_cut_before = float(st0_cut["edge_energy"][smask].sum()) / max(st0_cut["power_vein"], 1e-30)
                e_cut_after = float(st_tr_cut["edge_energy"][smask].sum()) / max(st_tr_cut["power_vein"], 1e-30)
                cdf_rows.append({
                    "pair_id": pair_id, "physical_leaf_id": lid, "species": sp_lbl, "model": tag, "stratum": stratum,
                    "vol_share_before": round(v_before, 5), "vol_share_after": round(v_after, 5),
                    "vol_share_delta_pp": round((v_after - v_before) * 100.0, 3),
                    "median_r_um_before": round(float(np.median(r0[smask]) * 1e3), 2) if smask.any() else np.nan,
                    "median_r_um_after": round(float(np.median(r_tr_iso[smask]) * 1e3), 2) if smask.any() else np.nan,
                    "postcut_energy_share_before": round(e_cut_before, 5), "postcut_energy_share_after": round(e_cut_after, 5),
                })

    return pair_rows, seed_rows, fin_rows, cdf_rows


def compute_2x2_factorial_summary(cf_df: pd.DataFrame, boot_seed: int, n_boot: int = 3000) -> dict:
    rng = np.random.default_rng(boot_seed)
    out = {}
    for cf5_model, tag in [("CF5a_DonorProfile_EdgeWeighted_IsoVol", "edge_weighted_profile"), ("CF5b_DonorProfile_LenWeighted_IsoVol", "length_weighted_profile")]:
        p_ids = sorted(cf_df["pair_id"].unique())
        piv = cf_df[cf_df["model"].isin(["CF0_Real", cf5_model])].set_index(["pair_id", "species", "model"])
        for endpoint, col, scale_mult in [("midrib33_K_ret_pp", "K_ret_mid33", 100.0), ("les20_K_ret_pp", "K_ret_les20", 100.0), ("log10_K_damaged_mid33", "K_damaged_mid33", 1.0)]:
            cc, cf, fc, ff = [], [], [], []
            for pid in p_ids:
                vals = [float(piv.loc[(pid, sp, md), col]) for sp, md in [("Theobroma_cacao", "CF0_Real"), ("Theobroma_cacao", cf5_model), ("Coffea_arabica", cf5_model), ("Coffea_arabica", "CF0_Real")]]
                if endpoint.startswith("log10_"):
                    vals = [np.log10(max(v, 1e-30)) for v in vals]
                cc.append(vals[0] * scale_mult); cf.append(vals[1] * scale_mult); fc.append(vals[2] * scale_mult); ff.append(vals[3] * scale_mult)
            cc, cf, fc, ff = map(np.array, (cc, cf, fc, ff))
            gap = cc - ff; rec_eff = 0.5 * ((cc - fc) + (cf - ff)); pro_eff = 0.5 * ((cc - cf) + (fc - ff)); inter = (cc - cf) - (fc - ff)
            assert np.max(np.abs((rec_eff + pro_eff) - gap)) < 1e-10
            n_p = len(p_ids); b_idx = rng.integers(0, n_p, size=(n_boot, n_p))
            b_gap, b_rec, b_pro, b_int = gap[b_idx].mean(axis=1), rec_eff[b_idx].mean(axis=1), pro_eff[b_idx].mean(axis=1), inter[b_idx].mean(axis=1)
            mean_gap, mean_rec, mean_pro, mean_int = float(gap.mean()), float(rec_eff.mean()), float(pro_eff.mean()), float(inter.mean())
            denom_stable = bool(np.mean(np.sign(b_gap) == np.sign(mean_gap)) > 0.99 and abs(mean_gap) > 1e-6)
            sh_rec = mean_rec / mean_gap * 100.0 if denom_stable else np.nan
            sh_pro = mean_pro / mean_gap * 100.0 if denom_stable else np.nan
            sh_rec_ci = np.percentile(b_rec / b_gap * 100.0, [2.5, 97.5]) if denom_stable else [np.nan, np.nan]
            sh_pro_ci = np.percentile(b_pro / b_gap * 100.0, [2.5, 97.5]) if denom_stable else [np.nan, np.nan]
            out[f"{tag}__{endpoint}"] = {
                "n_pairs": n_p, "mean_gap": round(mean_gap, 4), "mean_gap_ci": [round(float(x), 4) for x in np.percentile(b_gap, [2.5, 97.5])],
                "mean_recipient_pkg_effect": round(mean_rec, 4), "mean_recipient_pkg_ci": [round(float(x), 4) for x in np.percentile(b_rec, [2.5, 97.5])],
                "mean_donor_profile_effect": round(mean_pro, 4), "mean_donor_profile_ci": [round(float(x), 4) for x in np.percentile(b_pro, [2.5, 97.5])],
                "mean_interaction": round(mean_int, 4), "mean_interaction_ci": [round(float(x), 4) for x in np.percentile(b_int, [2.5, 97.5])],
                "median_recipient_pkg_effect": round(float(np.median(rec_eff)), 4), "median_donor_profile_effect": round(float(np.median(pro_eff)), 4),
                "p_wilcoxon_recipient": float(wilcoxon(rec_eff).pvalue), "p_wilcoxon_profile": float(wilcoxon(pro_eff).pvalue), "p_wilcoxon_interaction": float(wilcoxon(inter).pvalue),
                "denom_stable_for_pct_share": denom_stable,
                "mean_share_recipient_pct": round(float(sh_rec), 2) if np.isfinite(sh_rec) else None,
                "mean_share_recipient_ci_pct": [round(float(x), 2) for x in sh_rec_ci] if np.isfinite(sh_rec) else None,
                "mean_share_profile_pct": round(float(sh_pro), 2) if np.isfinite(sh_pro) else None,
                "mean_share_profile_ci_pct": [round(float(x), 2) for x in sh_pro_ci] if np.isfinite(sh_pro) else None,
            }

    abs_rows = []
    for sp in ["Theobroma_cacao", "Coffea_arabica"]:
        sub_sp = cf_df[cf_df["species"] == sp]
        for mod, grp in sub_sp.groupby("model"):
            if mod == "CF0_Real":
                continue
            kr, rel_int, rel_dmg, rel_les = grp["K_ret_mid33"].to_numpy(), grp["K_intact_rel_orig"].to_numpy(), grp["K_damaged_mid33_rel_orig_dmg"].to_numpy(), grp["K_damaged_les20_rel_orig_dmg"].to_numpy()
            b_idx = rng.integers(0, len(rel_dmg), size=(n_boot, len(rel_dmg)))
            ci_dmg = np.percentile(np.median(rel_dmg[b_idx], axis=1), [2.5, 97.5])
            ci_int = np.percentile(np.median(rel_int[b_idx], axis=1), [2.5, 97.5])
            ci_kr = np.percentile(np.median(kr[b_idx], axis=1), [2.5, 97.5])
            abs_rows.append({
                "species": sp, "model": mod, "n_leaves": int(len(grp)),
                "median_K_ret_mid33": round(float(np.median(kr)), 4), "ci_K_ret_lo": round(float(ci_kr[0]), 4), "ci_K_ret_hi": round(float(ci_kr[1]), 4),
                "median_K_intact_rel_orig": round(float(np.median(rel_int)), 4), "ci_K_intact_rel_lo": round(float(ci_int[0]), 4), "ci_K_intact_rel_hi": round(float(ci_int[1]), 4),
                "median_K_damaged_mid33_rel_orig_dmg": round(float(np.median(rel_dmg)), 4), "ci_K_damaged_rel_lo": round(float(ci_dmg[0]), 4), "ci_K_damaged_rel_hi": round(float(ci_dmg[1]), 4),
                "median_K_damaged_les20_rel_orig_dmg": round(float(np.median(rel_les)), 4),
                "median_vol_rel_err": round(float(grp["vol_rel_err"].median()), 8),
                "median_caliber_rescale": round(float(grp["caliber_rescale_factor"].median()), 4),
                "median_len_rad_spearman": round(float(grp["len_rad_spearman"].median()), 4),
                "max_n_loops_after": int(grp["n_loops_after"].max()),
            })
    abs_df = pd.DataFrame(abs_rows).sort_values(["species", "model"])
    abs_df.to_csv(OUT_CF / "counterfactual_absolute_flow_summary_v4.csv", index=False)
    out["absolute_flow_highlights"] = {
        "flattened_cacao_Kret_median": float(abs_df[(abs_df["species"] == "Theobroma_cacao") & (abs_df["model"] == "CF1_FlatCaliber_IsoVol")]["median_K_ret_mid33"].iloc[0]),
        "flattened_cacao_Kdamaged_rel_orig_dmg_median": float(abs_df[(abs_df["species"] == "Theobroma_cacao") & (abs_df["model"] == "CF1_FlatCaliber_IsoVol")]["median_K_damaged_mid33_rel_orig_dmg"].iloc[0]),
        "cacao_profile_into_coffee_edgeW_Kdamaged_rel_median": float(abs_df[(abs_df["species"] == "Coffea_arabica") & (abs_df["model"] == "CF5a_DonorProfile_EdgeWeighted_IsoVol")]["median_K_damaged_mid33_rel_orig_dmg"].iloc[0]),
        "cacao_profile_into_coffee_lenW_Kdamaged_rel_median": float(abs_df[(abs_df["species"] == "Coffea_arabica") & (abs_df["model"] == "CF5b_DonorProfile_LenWeighted_IsoVol")]["median_K_damaged_mid33_rel_orig_dmg"].iloc[0]),
    }
    return out


# ==============================================================================
# DEPTH ANALYSIS 1: EXPOSURE x CONSEQUENCE SUPPLY DECOMPOSITION (82 PAIRS!)
# ==============================================================================
def compute_exposure_consequence_decomposition(mc_df: pd.DataFrame, p5: pd.DataFrame, boot_seed: int, n_boot: int = 5000) -> pd.DataFrame:
    """
    Exact law-of-total-expectation decomposition under uniform 18-center area-normalized sampling rule:
      E[Y] = P(hit) * E[Y | hit] + (1 - P(hit)) * E[Y | no hit]
    evaluated for BOTH Y = K_ret AND Y = K_spec_damaged (and ratio cacao/coffee) with 5,000-rep 82-pair bootstrap CIs!
    """
    rng = np.random.default_rng(boot_seed)
    n_p = len(p5)
    b_idx = rng.integers(0, n_p, size=(n_boot, n_p))
    rows = []

    for sc in sorted(mc_df["nominal_area_frac"].unique()):
        sub = mc_df[np.isclose(mc_df["nominal_area_frac"], sc)].copy()
        # Pre-aggregate per leaf for exact pair-level resampling
        l_map = {}
        for lid, g in sub.groupby("physical_leaf_id"):
            h = g["backbone_hit"].to_numpy(dtype=float)
            kr = g["K_ret"].to_numpy(dtype=float)
            ks = g["K_spec_damaged"].to_numpy(dtype=float)
            l_map[lid] = (h, kr, ks)

        c_arrs = [l_map[cid] for cid in p5["cacao_id"]]
        f_arrs = [l_map[fid] for fid in p5["coffee_id"]]

        def agg_sample(arrs, idxs):
            h = np.concatenate([arrs[i][0] for i in idxs])
            kr = np.concatenate([arrs[i][1] for i in idxs])
            ks = np.concatenate([arrs[i][2] for i in idxs])
            p_hit = float(h.mean())
            e_kr = float(kr.mean())
            e_ks = float(ks.mean())
            e_kr_h = float(kr[h == 1].mean()) if (h == 1).any() else np.nan
            e_kr_nh = float(kr[h == 0].mean()) if (h == 0).any() else np.nan
            e_ks_h = float(ks[h == 1].mean()) if (h == 1).any() else np.nan
            e_ks_nh = float(ks[h == 0].mean()) if (h == 0).any() else np.nan
            return p_hit, e_kr, e_kr_h, e_kr_nh, e_ks, e_ks_h, e_ks_nh

        all_idx = np.arange(n_p)
        c_pt = agg_sample(c_arrs, all_idx)
        f_pt = agg_sample(f_arrs, all_idx)
        # Verify exact total expectation identity: |P(hit)*E[Y|hit] + (1-P(hit))*E[Y|no hit] - E[Y]| < 1e-12
        if np.isfinite(c_pt[2]) and np.isfinite(c_pt[3]):
            assert abs(c_pt[0] * c_pt[2] + (1.0 - c_pt[0]) * c_pt[3] - c_pt[1]) < 1e-12
            assert abs(c_pt[0] * c_pt[5] + (1.0 - c_pt[0]) * c_pt[6] - c_pt[4]) < 1e-15

        # Fast vectorized leaf-level sum bootstrap (exact!)
        def prep_leaf_sums(arrs):
            n_c = np.array([len(a[0]) for a in arrs], dtype=float)
            s_h = np.array([a[0].sum() for a in arrs], dtype=float)
            s_kr = np.array([a[1].sum() for a in arrs], dtype=float)
            s_kr_h = np.array([a[1][a[0] == 1].sum() for a in arrs], dtype=float)
            s_kr_nh = np.array([a[1][a[0] == 0].sum() for a in arrs], dtype=float)
            s_ks = np.array([a[2].sum() for a in arrs], dtype=float)
            s_ks_h = np.array([a[2][a[0] == 1].sum() for a in arrs], dtype=float)
            s_ks_nh = np.array([a[2][a[0] == 0].sum() for a in arrs], dtype=float)
            return n_c, s_h, s_kr, s_kr_h, s_kr_nh, s_ks, s_ks_h, s_ks_nh

        cn, csh, cskr, cskrh, cskrnh, csks, csksh, csksnh = prep_leaf_sums(c_arrs)
        fn, fsh, fskr, fskrh, fskrnh, fsks, fsksh, fsksnh = prep_leaf_sums(f_arrs)

        bc_ph = csh[b_idx].sum(axis=1) / cn[b_idx].sum(axis=1)
        bf_ph = fsh[b_idx].sum(axis=1) / fn[b_idx].sum(axis=1)
        bc_kr = cskr[b_idx].sum(axis=1) / cn[b_idx].sum(axis=1)
        bf_kr = fskr[b_idx].sum(axis=1) / fn[b_idx].sum(axis=1)
        bc_ks = csks[b_idx].sum(axis=1) / cn[b_idx].sum(axis=1)
        bf_ks = fsks[b_idx].sum(axis=1) / fn[b_idx].sum(axis=1)

        dkr_ci = np.percentile((bc_kr - bf_kr) * 100.0, [2.5, 97.5])
        ks_ratio_ci = np.percentile(bc_ks / np.maximum(bf_ks, 1e-30), [2.5, 97.5])
        dph_ci = np.percentile((bc_ph - bf_ph) * 100.0, [2.5, 97.5])

        rows.append({
            "nominal_area_frac": float(sc), "sampling_rule": "uniform_18_area_normalized_centers", "n_pairs": n_p,
            "cacao_P_hit": round(c_pt[0], 4), "coffee_P_hit": round(f_pt[0], 4),
            "diff_P_hit_pp": round((c_pt[0] - f_pt[0]) * 100.0, 2),
            "diff_P_hit_ci_lo_pp": round(float(dph_ci[0]), 2), "diff_P_hit_ci_hi_pp": round(float(dph_ci[1]), 2),
            "cacao_E_Kret": round(c_pt[1], 4), "cacao_E_Kret_hit": round(c_pt[2], 4) if np.isfinite(c_pt[2]) else np.nan,
            "cacao_E_Kret_nohit": round(c_pt[3], 4) if np.isfinite(c_pt[3]) else np.nan,
            "coffee_E_Kret": round(f_pt[1], 4), "coffee_E_Kret_hit": round(f_pt[2], 4) if np.isfinite(f_pt[2]) else np.nan,
            "coffee_E_Kret_nohit": round(f_pt[3], 4) if np.isfinite(f_pt[3]) else np.nan,
            "diff_E_Kret_pp": round((c_pt[1] - f_pt[1]) * 100.0, 3),
            "diff_E_Kret_ci_lo_pp": round(float(dkr_ci[0]), 3), "diff_E_Kret_ci_hi_pp": round(float(dkr_ci[1]), 3),
            "cacao_E_Kspec_damaged": c_pt[4], "cacao_E_Kspec_hit": c_pt[5], "cacao_E_Kspec_nohit": c_pt[6],
            "coffee_E_Kspec_damaged": f_pt[4], "coffee_E_Kspec_hit": f_pt[5], "coffee_E_Kspec_nohit": f_pt[6],
            "ratio_E_Kspec_cacao_over_coffee": round(c_pt[4] / max(f_pt[4], 1e-30), 4),
            "ratio_E_Kspec_ci_lo": round(float(ks_ratio_ci[0]), 4), "ratio_E_Kspec_ci_hi": round(float(ks_ratio_ci[1]), 4),
        })
    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT_CF / "exposure_consequence_absflow_decomposition_v4.csv", index=False)
    return out_df


# ==============================================================================
# V3-02 BASELINE-INCREMENTAL HELD-OUT SURROGATE BENCHMARK (IDENTICAL FOLDS!)
# ==============================================================================
def run_baseline_incremental_surrogate_benchmark(hyd_df: pd.DataFrame, master_v1: pd.DataFrame, seed_log: SeedLogger) -> pd.DataFrame:
    """
    Identical 5-fold CV comparing intact baseline B0, geometry+loops B1, pre-cut energy+cut-plane B2,
    post-cut bypass B3, B2+B3, B0+B2, B0+B2+B3, and B5 (All) across:
      - midrib33_K_ret
      - log10_K_ret  (= log10(K_damaged / K_intact), exact incremental log loss!)
      - log10_K_spec_damaged (= log10(K_spec_intact) + log10(K_ret))
    Saves full-precision OOF predictions + paired-bootstrap Delta R^2 & Delta MAE vs B0 and vs B1!
    """
    m = master_v1.merge(hyd_df, on="physical_leaf_id", how="inner")
    ov = m[(((m["species"] == "Theobroma_cacao") & (m["stage"] == "E")) | (m["species"] == "Coffea_arabica")) & m["inner_area_mm2"].between(2500, 8500)].copy()

    n_zero_kdmg = int((ov["K_spec_damaged_mid33_eta050"] <= 0.0).sum())
    assert n_zero_kdmg == 0, f"Unexpected zero K_damaged rows ({n_zero_kdmg}); explicit censoring needed!"
    ov["log10_area"] = np.log10(ov["inner_area_mm2"])
    ov["log10_beta1_mg"] = np.log10(np.maximum(ov["beta1_multigraph"], 1.0))
    ov["log10_K_spec_intact"] = np.log10(ov["K_spec_eta050"])
    ov["log10_K_spec_damaged"] = np.log10(ov["K_spec_damaged_mid33_eta050"])
    ov["log10_K_ret"] = np.log10(ov["midrib33_K_ret_eta050"])
    ov["loopiness_mg"] = ov["beta1_multigraph"] / np.maximum(ov["n_edges_orig"], 1)

    feature_sets = {
        "B0_Intact_Kspec_Baseline": (["log10_K_spec_intact"], "pre_cut_baseline"),
        "B1_Geometry_And_Loops": (["log10_area", "leaf_aspect_ratio", "cost_vol_per_area_um", "loop_density_per_cm2", "loopiness_mg", "log10_beta1_mg"], "pre_cut_structural"),
        "B2_PreCut_Energy_CutPlane": (["cut_energy_burden", "cut_energy_over_K0", "nonmidrib_flow_share", "cut_band_parallel_cond_ratio"], "pre_cut_mechanistic"),
        "B3_PostCut_Bypass_Only": (["bypass_cond_share"], "post_cut_circuit_surrogate"),
        "B2B3_Energy_And_Bypass": (["cut_energy_burden", "cut_energy_over_K0", "nonmidrib_flow_share", "cut_band_parallel_cond_ratio", "bypass_cond_share"], "post_cut_circuit_surrogate"),
        "B4a_B0_Plus_PreCut": (["log10_K_spec_intact", "cut_energy_burden", "cut_energy_over_K0", "nonmidrib_flow_share", "cut_band_parallel_cond_ratio"], "pre_cut_incremental"),
        "B4b_B0_Plus_PreCut_PostCut": (["log10_K_spec_intact", "cut_energy_burden", "cut_energy_over_K0", "nonmidrib_flow_share", "cut_band_parallel_cond_ratio", "bypass_cond_share"], "post_cut_incremental"),
        "B5_All_Combined": (["log10_K_spec_intact", "log10_area", "leaf_aspect_ratio", "cost_vol_per_area_um", "loop_density_per_cm2", "loopiness_mg", "log10_beta1_mg",
                             "cut_energy_burden", "cut_energy_over_K0", "nonmidrib_flow_share", "cut_band_parallel_cond_ratio", "bypass_cond_share"], "post_cut_incremental"),
    }

    all_cols = sorted({c for fcols, _ in feature_sets.values() for c in fcols})
    rows, oof_rows = [], []

    for cohort_lbl, sub in [("Pooled_Overlap_332", ov), ("Within_Cacao_Overlap", ov[ov["species"] == "Theobroma_cacao"]), ("Within_Coffee_Overlap", ov[ov["species"] == "Coffea_arabica"])]:
        sub = sub.dropna(subset=all_cols + ["midrib33_K_ret_eta050", "log10_K_ret", "log10_K_spec_damaged"]).sort_values("physical_leaf_id").reset_index(drop=True)
        cv_seed = seed_log.derive("surrogate_cv_split", cohort_lbl)
        if cohort_lbl == "Pooled_Overlap_332":
            split_iter = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=cv_seed).split(sub, (sub["species"] == "Theobroma_cacao").astype(int)))
        else:
            split_iter = list(KFold(n_splits=5, shuffle=True, random_state=cv_seed).split(sub))

        fold_id = np.zeros(len(sub), dtype=int)
        for fi, (_, te) in enumerate(split_iter):
            fold_id[te] = fi

        boot_rng = np.random.default_rng(seed_log.derive("surrogate_delta_boot", cohort_lbl))
        b_idx = boot_rng.integers(0, len(sub), size=(2000, len(sub)))

        for target_lbl, y_col in [("midrib33_K_ret", "midrib33_K_ret_eta050"), ("log10_K_ret", "log10_K_ret"), ("log10_K_spec_damaged", "log10_K_spec_damaged")]:
            y = sub[y_col].to_numpy(dtype=np.float64)
            oof_store = {}
            for mname, (fcols, avail_tag) in feature_sets.items():
                X = sub[fcols].to_numpy(dtype=np.float64)
                oof = np.zeros(len(sub), dtype=np.float64)
                for tr, te in split_iter:
                    pipe = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 25)))
                    pipe.fit(X[tr], y[tr])
                    oof[te] = pipe.predict(X[te])
                oof_store[mname] = oof
                for i_leaf in range(len(sub)):
                    oof_rows.append({
                        "cohort": cohort_lbl, "target": target_lbl, "feature_set": mname,
                        "availability_class": avail_tag, "fold": int(fold_id[i_leaf]),
                        "physical_leaf_id": str(sub.loc[i_leaf, "physical_leaf_id"]),
                        "species": str(sub.loc[i_leaf, "species"]),
                        "y_true": float(y[i_leaf]), "y_oof_pred": float(oof[i_leaf]),
                    })

            # Paired bootstrap Delta R^2 and Delta MAE against B0 (for log10_K_spec_damaged) and B1 (for all targets)
            ref_name = "B0_Intact_Kspec_Baseline" if target_lbl == "log10_K_spec_damaged" else "B1_Geometry_And_Loops"
            oof_ref = oof_store[ref_name]
            for mname, (fcols, avail_tag) in feature_sets.items():
                oof = oof_store[mname]
                r2_pt = float(r2_score(y, oof))
                mae_pt = float(mean_absolute_error(y, oof))
                rmse_pt = float(np.sqrt(mean_squared_error(y, oof)))
                rho_pt = float(spearmanr(y, oof).statistic)
                # Calibration slope (OLS slope of y on oof)
                var_p = float(np.var(oof))
                cal_slope = float(np.cov(oof, y, ddof=0)[0, 1] / var_p) if var_p > 1e-18 else np.nan

                # Paired bootstrap vs reference baseline
                yb = y[b_idx]; pb = oof[b_idx]; rb = oof_ref[b_idx]
                ss_tot = np.sum((yb - yb.mean(axis=1, keepdims=True)) ** 2, axis=1)
                r2_b = 1.0 - np.sum((yb - pb) ** 2, axis=1) / np.maximum(ss_tot, 1e-30)
                r2_ref_b = 1.0 - np.sum((yb - rb) ** 2, axis=1) / np.maximum(ss_tot, 1e-30)
                dr2_b = r2_b - r2_ref_b
                dmae_b = np.mean(np.abs(yb - pb), axis=1) - np.mean(np.abs(yb - rb), axis=1)
                dr2_lo, dr2_hi = np.percentile(dr2_b, [2.5, 97.5])
                dmae_lo, dmae_hi = np.percentile(dmae_b, [2.5, 97.5])

                rows.append({
                    "cohort": cohort_lbl, "n_leaves": int(len(sub)), "target": target_lbl,
                    "feature_set": mname, "availability_class": avail_tag, "n_features": len(fcols),
                    "oof_r2": round(r2_pt, 5), "oof_rmse": round(rmse_pt, 5), "oof_mae": round(mae_pt, 5),
                    "oof_spearman_rho": round(rho_pt, 5), "calibration_slope": round(cal_slope, 4) if np.isfinite(cal_slope) else np.nan,
                    "ref_baseline": ref_name,
                    "delta_r2_vs_ref": round(r2_pt - float(r2_score(y, oof_ref)), 5),
                    "delta_r2_ci_lo": round(float(dr2_lo), 5), "delta_r2_ci_hi": round(float(dr2_hi), 5),
                    "delta_mae_vs_ref": round(mae_pt - float(mean_absolute_error(y, oof_ref)), 5),
                    "delta_mae_ci_lo": round(float(dmae_lo), 5), "delta_mae_ci_hi": round(float(dmae_hi), 5),
                    "n_zero_Kdamaged_excluded": n_zero_kdmg,
                })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT_CF / "heldout_surrogate_ablations_v4.csv", index=False)
    pd.DataFrame(oof_rows).to_csv(OUT_CF / "heldout_surrogate_oof_predictions_v4.csv", index=False)
    print("\n--- V3-02 BASELINE-INCREMENTAL HELD-OUT SURROGATE ABLATIONS (log10_K_spec_damaged & midrib33_K_ret) ---")
    print(out_df[out_df["target"].isin(["midrib33_K_ret", "log10_K_spec_damaged"])][["cohort", "target", "feature_set", "availability_class", "oof_r2", "delta_r2_vs_ref", "delta_r2_ci_lo", "delta_r2_ci_hi", "oof_mae"]].to_string(index=False), flush=True)
    return out_df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph-root", default=None)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    graph_root = resolve_graph_root(PROJ, args.graph_root)
    if graph_root is None or len(list(graph_root.glob("*.npz"))) != 706:
        print("NOT_RUN_MISSING_INPUT: v4_03 requires 706 .npz graphs.", file=sys.stderr)
        sys.exit(5)

    p5_path = REV4 / "data" / "hydraulics" / "matched_pairs_5pct_v4.csv"
    hyd_path = REV4 / "data" / "hydraulics" / "robin_hydraulics_706leaves_v4.csv"
    mc_path = REV4 / "data" / "hydraulics" / "damage_multicenter_raw_v4.csv"
    if not (p5_path.exists() and hyd_path.exists() and mc_path.exists()):
        print("ERROR: Run v4_02_multigraph_hydraulics_and_damage.py first.", file=sys.stderr)
        sys.exit(4)

    t0 = time.time()
    seed_log = SeedLogger("v4_03_counterfactuals_bypass_exposure_and_finite_cut.py")
    p5 = pd.read_csv(p5_path)
    idx30 = np.round(np.linspace(0, len(p5) - 1, 30)).astype(int)
    p30 = p5.iloc[idx30].copy().reset_index(drop=True)
    p30.to_csv(OUT_CF / "counterfactual_30pairs_synchronized_v4.csv", index=False)

    tasks = [{"pair_id": r["pair_id"], "cacao_id": r["cacao_id"], "coffee_id": r["coffee_id"], "graph_root": str(graph_root)} for _, r in p30.iterrows()]
    print(f"=== PART 1: 30-PAIR MULTIGRAPH COUNTERFACTUALS, FINITE-CUT PROGRESSION & CDF AUDIT ===", flush=True)
    all_rows, worker_seeds, all_fin, all_cdf = [], [], [], []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(worker_counterfactual_pair_v4, t) for t in tasks]
        done = 0
        for fut in as_completed(futs):
            pr, sr, fr, cr = fut.result()
            all_rows.extend(pr); worker_seeds.extend(sr); all_fin.extend(fr); all_cdf.extend(cr)
            done += 1
            if done % 6 == 0 or done == len(tasks):
                print(f"  Counterfactual & finite-cut progress: {done}/{len(tasks)} pairs ({time.time()-t0:.1f}s)", flush=True)

    cf_df = pd.DataFrame(all_rows).sort_values(["pair_id", "species", "model"])
    cf_df.to_csv(OUT_CF / "counterfactual_60leaves_all_models_v4.csv", index=False)
    fin_df = pd.DataFrame(all_fin).sort_values(["species", "physical_leaf_id", "attenuation_phi"])
    fin_df.to_csv(OUT_CF / "finite_cut_progression_60leaves_v4.csv", index=False)
    cdf_df = pd.DataFrame(all_cdf).sort_values(["species", "model", "stratum", "physical_leaf_id"])
    cdf_df.to_csv(OUT_CF / "donor_cdf_redistribution_60leaves_v4.csv", index=False)

    fac = compute_2x2_factorial_summary(cf_df, seed_log.derive("boot_2x2_factorial", "all"), n_boot=3000)
    (OUT_CF / "counterfactual_factorial_and_absflow_v4.json").write_text(json.dumps(fac, indent=2), encoding="utf-8")

    # Depth Analysis 1: Exposure x Consequence decomposition across 20,664 simulated lesions!
    print("\n=== PART 2: EXPOSURE x CONSEQUENCE SUPPLY DECOMPOSITION (82 PAIRS, 5000 BOOTSTRAPS) ===", flush=True)
    mc_df = pd.read_csv(mc_path)
    exp_df = compute_exposure_consequence_decomposition(mc_df, p5, seed_log.derive("boot_exposure_decomp", "82pairs"), n_boot=5000)
    print(exp_df[["nominal_area_frac", "cacao_P_hit", "coffee_P_hit", "diff_E_Kret_pp", "ratio_E_Kspec_cacao_over_coffee", "ratio_E_Kspec_ci_lo", "ratio_E_Kspec_ci_hi"]].to_string(index=False), flush=True)

    # V3-02 Baseline-Incremental Surrogate Benchmark
    print("\n=== PART 3: BASELINE-INCREMENTAL HELD-OUT SURROGATE ABLATIONS ===", flush=True)
    hyd_df = pd.read_csv(hyd_path)
    m_v1 = pd.read_csv(PROJ / "ledgers" / "digital_vascular_twin_706leaves_master.csv")
    run_baseline_incremental_surrogate_benchmark(hyd_df, m_v1, seed_log)

    seed_log.rows.extend(worker_seeds)
    seed_log.save(REV4 / "data" / "provenance" / "seeds_v4_03.csv")
    print(f"\nALL v4_03 COMPLETE in {(time.time()-t0)/60.0:.2f} min!", flush=True)


if __name__ == "__main__":
    main()

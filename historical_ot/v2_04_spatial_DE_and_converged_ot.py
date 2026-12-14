#!/usr/bin/env python3
"""
v2_04_spatial_DE_and_converged_ot.py — Revision v2 Step 5 (A3 + A5)
  Part A (A3): 6-Zone Spatial Areole & Intercostal SNR Decomposition of Post-Expansion Stage D -> E Remodeling
               across Stage D 2024 (n=25), Stage E 2024 (n=29), and Stage E 2025 SCA6 (n=36 stratified -> 90 leaves total)
               - 3 longitudinal bands (Basal, Mid, Apical) x 2 transverse bands (Midrib-proximal, Margin-distal)
               - Measures local areole_cv, areole_median, areole_p95, giant-pocket fraction (>1.5 & >2.0 mm^2),
                 local minor Dv, local loop density, and local intercostal OD & optical SNR!
               - Directly separates genuine post-expansion spatial areole homogenization from local detection dropout!
  Part B (A5): Properly Converged, Constant-Budget, Fixed-gamma Optimal-Transport Comparative Benchmark
               - 30 stratified leaves (15 mature Cacao E + 15 Hungarian-matched Coffee)
               - Fixed gamma = 2/3 across lambda in {0.0, 0.25, 0.50, 0.75, 1.0} (NO gamma-lambda coupling!)
               - Independent gamma sensitivity (gamma in {0.55, 0.667, 0.75}) + 2 mesh seeds (42, 137) on 10 leaves
               - Post-damping exact material budget renormalization EVERY step (rel_err < 1e-12!)
               - Convergence stopping criterion ||dC||_2 / ||C||_2 < 1e-3 (max 150 steps)
               - 100% UNIFIED Voronoi-area Rayleigh-Monotone Robin physics (IDENTICAL to real leaves in v2_03!)
               - Synthetic parameter recovery test + honest out-of-model empirical leaf count audit!
"""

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
from scipy import sparse, stats
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.sparse.linalg import splu, spsolve
from scipy.spatial import Delaunay, cKDTree

REV2 = Path(__file__).resolve().parent.parent
PROJ = REV2.parent
DATA_ROOT = Path(os.environ.get("RAW_LEAF_IMAGE_ROOT", str(PROJ / "data" / "raw_images")))
GRAPH_DIR = PROJ / "data" / "vascular_twins" / "graphs"

SPATIAL_DIR = REV2 / "data" / "spatial_de"
OT_DIR = REV2 / "data" / "ot_v2"
SPATIAL_DIR.mkdir(parents=True, exist_ok=True)
OT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(PROJ / "scripts"))
sys.path.insert(0, str(REV2 / "scripts"))

import phase1_01_vascular_twin_engine as eng
from v2_01_observability_psf_and_optical_nulls import extract_vein_mask_with_thresh_scale
from v2_03_unified_robin_hydraulics_and_damage_scale import (
    compute_pure_vein_K,
    segment_circle_keep_mask,
    solve_robin_network,
)

PX_PER_MM = eng.PX_PER_MM  # 28.3055


# ==============================================================================
# PART A (A3): 6-ZONE SPATIAL AREOLE & INTERCOSTAL SNR DECOMPOSITION (D vs E)
# ==============================================================================
def worker_spatial_de_leaf(task):
    lid, cohort, stage, jpg_rel, petiole_side = task
    bgr = eng.load_fullres_bgr(DATA_ROOT / jpg_rel)
    crop_bgr, leaf_mask, lamp_mask, _ = eng.segment_leaf_fullres(bgr)
    res = extract_vein_mask_with_thresh_scale(crop_bgr, leaf_mask, lamp_mask, 1.0)

    inner = res["inner_mask"] > 0
    vein = res["vein_mask"] > 0
    major = res["major_mask"] > 0
    od = res["od"]
    z_micro = res["z_micro"]

    # Ensure petiole is on x=0 (left) so longitudinal u in [0,1] ALWAYS runs Basal(petiole) -> Apical(tip)!
    if petiole_side == "right":
        inner = inner[:, ::-1]
        vein = vein[:, ::-1]
        major = major[:, ::-1]
        od = od[:, ::-1]
        z_micro = z_micro[:, ::-1]

    ys_in, xs_in = np.where(inner)
    if len(xs_in) < 500:
        return []
    xmin, xmax = int(xs_in.min()), int(xs_in.max())
    xspan = max(xmax - xmin, 1)

    # Compute local midrib y_mid(x) & local half-width W(x) at every column x from inner mask!
    h, w = inner.shape
    # Fast column-wise min/max y of inner mask
    y_min_col = np.full(w, h, dtype=np.float32)
    y_max_col = np.full(w, -1, dtype=np.float32)
    # Vectorized via argmax from top and bottom
    has_col = inner.any(axis=0)
    cols_ok = np.where(has_col)[0]
    y_min_col[cols_ok] = np.argmax(inner[:, cols_ok], axis=0)
    y_max_col[cols_ok] = h - 1 - np.argmax(inner[::-1, cols_ok], axis=0)
    y_mid_col = 0.5 * (y_min_col + y_max_col)
    half_w_col = np.maximum(0.5 * (y_max_col - y_min_col), 5.0)

    # Coordinate maps u (longitudinal 0..1) and |v| (transverse 0=midrib .. 1=margin)
    xx_grid = np.broadcast_to(np.arange(w, dtype=np.float32)[None, :], (h, w))
    yy_grid = np.broadcast_to(np.arange(h, dtype=np.float32)[:, None], (h, w))
    u_map = (xx_grid - xmin) / float(xspan)
    v_abs_map = np.abs(yy_grid - y_mid_col[None, :]) / half_w_col[None, :]

    # Extract ALL enclosed areoles (connected components of inner & ~vein, excluding touching outer boundary)
    areole_bin = (inner & (~vein)).astype(np.uint8)
    n_ar, ar_lbls, ar_st, ar_cent = cv2.connectedComponentsWithStats(areole_bin, connectivity=4)
    # Exclude components touching outside of inner_mask (unclosed border strips)
    border_ring = cv2.dilate((~inner).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    touch_lbls = set(np.unique(ar_lbls[border_ring & (ar_lbls > 0)]).tolist())

    # Skeleton for local minor vein density
    from skimage.morphology import skeletonize
    skel = skeletonize(vein)
    minor_skel = skel & (~cv2.dilate(major.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool))

    # Collect valid enclosed areoles with their (area_mm2, u_cent, v_abs_cent)
    ar_areas_mm2 = []
    ar_u = []
    ar_v = []
    px2_to_mm2 = 1.0 / (PX_PER_MM ** 2)
    for ll in range(1, n_ar):
        if ll in touch_lbls:
            continue
        apx = int(ar_st[ll, cv2.CC_STAT_AREA])
        if apx < 4:  # tiny 1-3 px skeleton noise
            continue
        cx_a, cy_a = float(ar_cent[ll, 0]), float(ar_cent[ll, 1])
        cxi = int(np.clip(round(cx_a), 0, w - 1))
        ua = (cx_a - xmin) / float(xspan)
        va = abs(cy_a - float(y_mid_col[cxi])) / float(half_w_col[cxi])
        ar_areas_mm2.append(apx * px2_to_mm2)
        ar_u.append(ua)
        ar_v.append(va)
    ar_areas_mm2 = np.asarray(ar_areas_mm2, dtype=np.float64)
    ar_u = np.asarray(ar_u, dtype=np.float64)
    ar_v = np.asarray(ar_v, dtype=np.float64)

    # Define 6 zones (3 longitudinal x 2 transverse) + WHOLE_LEAF summary row
    zone_defs = [
        ("WHOLE_LEAF", 0.0, 1.01, 0.0, 1.05),
        ("Basal_MidribProx", 0.0, 1.0 / 3.0, 0.0, 0.50),
        ("Basal_MarginDist", 0.0, 1.0 / 3.0, 0.50, 1.05),
        ("Mid_MidribProx", 1.0 / 3.0, 2.0 / 3.0, 0.0, 0.50),
        ("Mid_MarginDist", 1.0 / 3.0, 2.0 / 3.0, 0.50, 1.05),
        ("Apical_MidribProx", 2.0 / 3.0, 1.01, 0.0, 0.50),
        ("Apical_MarginDist", 2.0 / 3.0, 1.01, 0.50, 1.05),
    ]

    rows = []
    ic_mask_global = inner & (~major)
    for zname, u0, u1, v0, v1 in zone_defs:
        z_mask = inner & (u_map >= u0) & (u_map < u1) & (v_abs_map >= v0) & (v_abs_map < v1)
        z_area_mm2 = float(z_mask.sum()) * px2_to_mm2
        if z_area_mm2 < 5.0:
            continue

        # Areoles centered in this zone
        sel = (ar_u >= u0) & (ar_u < u1) & (ar_v >= v0) & (ar_v < v1)
        a_z = ar_areas_mm2[sel]
        n_a = int(len(a_z))
        if n_a >= 5:
            ar_mean = float(np.mean(a_z))
            ar_sd = float(np.std(a_z, ddof=1))
            ar_cv = ar_sd / max(ar_mean, 1e-9)
            ar_med = float(np.median(a_z))
            ar_p90 = float(np.percentile(a_z, 90.0))
            ar_p95 = float(np.percentile(a_z, 95.0))
            ar_iqr_over_med = float((np.percentile(a_z, 75.0) - np.percentile(a_z, 25.0)) / max(ar_med, 1e-9))
            giant15_area_frac = float(np.sum(a_z[a_z > 1.5]) / max(z_area_mm2, 1e-6))
            giant20_area_frac = float(np.sum(a_z[a_z > 2.0]) / max(z_area_mm2, 1e-6))
            giant20_count_frac = float(np.mean(a_z > 2.0))
        else:
            ar_mean = ar_sd = ar_cv = ar_med = ar_p90 = ar_p95 = ar_iqr_over_med = np.nan
            giant15_area_frac = giant20_area_frac = giant20_count_frac = np.nan

        # Local minor Dv & skeleton density
        dv_tot_z = float((skel & z_mask).sum()) * (1.12 / PX_PER_MM) / z_area_mm2
        dv_min_z = float((minor_skel & z_mask).sum()) * (1.12 / PX_PER_MM) / z_area_mm2
        ar_dens_cm2 = float(n_a / max(z_area_mm2 / 100.0, 1e-6))

        # Local optical density & intercostal vein-to-mesophyll SNR (tests detection dropout hypothesis!)
        z_ic = z_mask & ic_mask_global
        if z_ic.sum() >= 100:
            od_ic = od[z_ic]
            od_med = float(np.median(od_ic))
            od_p95 = float(np.percentile(od_ic, 95.0))
            od_p15 = float(np.percentile(od_ic, 15.0))
            od_iqr = float(np.percentile(od_ic, 75.0) - np.percentile(od_ic, 25.0))
            ic_snr = (od_p95 - od_p15) / max(od_iqr, 1e-4)
            zm_p90 = float(np.percentile(z_micro[z_ic], 90.0))
            vein_fill_frac = float((vein & z_ic).sum() / float(z_ic.sum()))
        else:
            od_med = ic_snr = zm_p90 = vein_fill_frac = np.nan

        rows.append({
            "physical_leaf_id": lid,
            "cohort": cohort,
            "stage": stage,
            "zone": zname,
            "zone_area_mm2": round(z_area_mm2, 2),
            "n_areoles": n_a,
            "areole_dens_per_cm2": round(ar_dens_cm2, 2),
            "areole_median_mm2": round(ar_med, 5) if np.isfinite(ar_med) else np.nan,
            "areole_mean_mm2": round(ar_mean, 5) if np.isfinite(ar_mean) else np.nan,
            "areole_cv": round(ar_cv, 5) if np.isfinite(ar_cv) else np.nan,
            "areole_iqr_over_med": round(ar_iqr_over_med, 5) if np.isfinite(ar_iqr_over_med) else np.nan,
            "areole_p90_mm2": round(ar_p90, 5) if np.isfinite(ar_p90) else np.nan,
            "areole_p95_mm2": round(ar_p95, 5) if np.isfinite(ar_p95) else np.nan,
            "giant_gt1p5mm2_area_frac": round(giant15_area_frac, 5) if np.isfinite(giant15_area_frac) else np.nan,
            "giant_gt2p0mm2_area_frac": round(giant20_area_frac, 5) if np.isfinite(giant20_area_frac) else np.nan,
            "giant_gt2p0mm2_count_frac": round(giant20_count_frac, 5) if np.isfinite(giant20_count_frac) else np.nan,
            "dv_total_zone": round(dv_tot_z, 4),
            "dv_minor_zone": round(dv_min_z, 4),
            "od_intercostal_med": round(od_med, 4) if np.isfinite(od_med) else np.nan,
            "intercostal_snr": round(ic_snr, 4) if np.isfinite(ic_snr) else np.nan,
            "z_micro_p90": round(zm_p90, 4) if np.isfinite(zm_p90) else np.nan,
            "vein_fill_frac": round(vein_fill_frac, 4) if np.isfinite(vein_fill_frac) else np.nan,
        })
    return rows


# ==============================================================================
# PART B (A5): CONVERGED, CONSTANT-BUDGET, FIXED-GAMMA OPTIMAL-TRANSPORT ENGINE
# ==============================================================================
def build_ot_lattice_and_voronoi(outline_mm: np.ndarray, n_grid_pts: int = 1200, petiole_side: str = "left", seed: int = 42):
    """Build quasi-uniform Delaunay lattice inside real leaf polygon + exact Voronoi lamina area weights per node!"""
    scale = 4.0  # px/mm
    xmin, ymin = outline_mm.min(axis=0)
    xmax, ymax = outline_mm.max(axis=0)
    w = int(np.ceil((xmax - xmin) * scale)) + 16
    h = int(np.ceil((ymax - ymin) * scale)) + 16
    poly = np.round((outline_mm - np.array([xmin, ymin])) * scale + 8).astype(np.int32)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [poly], 255)
    area_mm2 = float((mask > 0).sum()) / (scale ** 2)

    spacing_mm = np.sqrt(area_mm2 / float(n_grid_pts))
    dy = spacing_mm * np.sqrt(3.0) / 2.0
    dx = spacing_mm
    rng = np.random.default_rng(seed)

    pts = []
    row_i = 0
    y = ymin + dy * 0.5
    while y < ymax:
        x_off = (0.5 * dx) if (row_i % 2 == 1) else 0.0
        x = xmin + x_off + dx * 0.5
        while x < xmax:
            jx = x + rng.uniform(-0.18 * dx, 0.18 * dx)
            jy = y + rng.uniform(-0.18 * dy, 0.18 * dy)
            px = int(round((jx - xmin) * scale + 8))
            py = int(round((jy - ymin) * scale + 8))
            if 0 <= px < w and 0 <= py < h and mask[py, px] > 0:
                pts.append((jx, jy))
            x += dx
        y += dy
        row_i += 1

    pts = np.array(pts, dtype=np.float64)
    n = len(pts)
    tri = Delaunay(pts)
    edge_set = set()
    for s in tri.simplices:
        for a, b in [(s[0], s[1]), (s[1], s[2]), (s[2], s[0])]:
            edge_set.add((min(int(a), int(b)), max(int(a), int(b))))

    eu_l, ev_l, el_l = [], [], []
    for u, v in edge_set:
        d_mm = float(np.hypot(pts[u, 0] - pts[v, 0], pts[u, 1] - pts[v, 1]))
        if d_mm > 2.2 * spacing_mm:
            continue
        mx = int(round((0.5 * (pts[u, 0] + pts[v, 0]) - xmin) * scale + 8))
        my = int(round((0.5 * (pts[u, 1] + pts[v, 1]) - ymin) * scale + 8))
        if 0 <= mx < w and 0 <= my < h and mask[my, mx] > 0:
            eu_l.append(u); ev_l.append(v); el_l.append(max(d_mm, 0.05))

    eu = np.array(eu_l, dtype=np.int32)
    ev = np.array(ev_l, dtype=np.int32)
    el = np.array(el_l, dtype=np.float64)

    adj = sparse.coo_matrix((np.ones(len(eu) * 2), (np.concatenate([eu, ev]), np.concatenate([ev, eu]))), shape=(n, n))
    _, comp = connected_components(adj, directed=False)
    vc, cc = np.unique(comp, return_counts=True)
    keep = np.where(comp == vc[np.argmax(cc)])[0]
    remap = np.full(n, -1, dtype=np.int32)
    remap[keep] = np.arange(len(keep))
    pts = pts[keep]
    ok = (remap[eu] >= 0) & (remap[ev] >= 0)
    eu, ev, el = remap[eu[ok]], remap[ev[ok]], el[ok]
    n = len(pts)

    y_mid = float(np.median(pts[:, 1]))
    if petiole_side == "left":
        src = int(np.argmin(pts[:, 0] + 0.35 * np.abs(pts[:, 1] - y_mid)))
    else:
        src = int(np.argmax(pts[:, 0] - 0.35 * np.abs(pts[:, 1] - y_mid)))

    # Exact Voronoi lamina area weights on interior pixels (IDENTICAL demand definition to real leaves!)
    gy_i, gx_i = np.where(mask > 0)
    gx_mm = xmin + (gx_i.astype(np.float64) - 8.0) / scale
    gy_mm = ymin + (gy_i.astype(np.float64) - 8.0) / scale
    tree = cKDTree(pts)
    _, nn_idx = tree.query(np.column_stack([gx_mm, gy_mm]), workers=1)
    w_vor = np.bincount(nn_idx, minlength=n).astype(np.float64)
    w_vor[src] = 0.0
    w_vor /= max(w_vor.sum(), 1e-30)

    return pts, eu, ev, el, src, area_mm2, w_vor, gx_mm, gy_mm


def solve_converged_ot(pts, eu, ev, el, src, w_vor, lam, gamma_fixed=2.0 / 3.0, max_iter=150, tol=1e-3):
    """
    Fixed-gamma, exact-constant-budget, convergence-checked Katifori-Magnasco / Hu-Cai adaptive OT solver.
    Budget constraint: sum_e C_e^gamma * l_e == B0 enforced AFTER damping at EVERY iteration (<1e-12 residual!).
    """
    n, m = len(pts), len(eu)
    non_src = np.array([i for i in range(n) if i != src], dtype=np.int32)
    rows_idx = np.concatenate([eu, ev, eu, ev])
    cols_idx = np.concatenate([ev, eu, eu, ev])

    # Precompute 18 farthest-point localized load spots (weighted by w_vor!)
    x_span = max(float(pts[:, 0].max() - pts[:, 0].min()), 1.0)
    centers = [int(np.argmax(np.hypot(pts[:, 0] - pts[src, 0], pts[:, 1] - pts[src, 1])))]
    for _ in range(17):
        d2 = np.min([np.hypot(pts[:, 0] - pts[c, 0], pts[:, 1] - pts[c, 1]) for c in centers], axis=0)
        centers.append(int(np.argmax(d2)))
    sigma_spot = 0.14 * x_span
    q_storms = []
    for c in centers:
        ws = w_vor * np.exp(-0.5 * ((pts[:, 0] - pts[c, 0]) ** 2 + (pts[:, 1] - pts[c, 1]) ** 2) / (sigma_spot ** 2))
        ws[src] = 0.0
        ws /= max(ws.sum(), 1e-12)
        q_storms.append(ws)

    # Constant material budget B0 = sum_e C_e^gamma * l_e (gamma = 2/3 -> exact volume/cost proxy;
    # note C ~ r^4 => r^2 = C^0.5; in Katifori-Magnasco/Corson standard formulation budget = sum C^gamma * l)
    # Wait: let's fix material constraint explicitly to C^0.5 * l = sum(r^2 * l) (EXACT vascular volume proxy!)
    # Under constraint sum C^gamma_cost * l = B0 with gamma_cost = 0.5 (volume!), optimal update is:
    #   C_new ~ (Q2 / gamma_cost)^(1 / (1 + gamma_cost)) = Q2^(2/3) !!
    # That cleanly separates the update exponent alpha = 1/(1 + gamma_cost) = 2/3 from the exact volume budget sum(C^0.5 * l) = B0!
    gamma_cost = (1.0 / gamma_fixed) - 1.0  # When gamma_fixed = 2/3 -> gamma_cost = 0.5 (EXACT r^2 * l volume!)
    C = np.ones(m, dtype=np.float64)
    B0 = float(np.sum((C ** gamma_cost) * el))

    def renorm_budget(C_arr):
        C_pos = np.maximum(C_arr, 1e-14)
        cur_B = float(np.sum((C_pos ** gamma_cost) * el))
        scale = (B0 / max(cur_B, 1e-30)) ** (1.0 / gamma_cost)
        return C_pos * scale

    C = renorm_budget(C)
    rel_delta = 1.0
    n_it = 0
    for it in range(1, max_iter + 1):
        n_it = it
        k_e = C / el
        vals = np.concatenate([-k_e, -k_e, k_e, k_e])
        L = sparse.coo_matrix((vals, (rows_idx, cols_idx)), shape=(n, n)).tocsc()
        L_rr = L[non_src, :][:, non_src] + sparse.diags(np.full(len(non_src), 1e-12), format="csc")
        lu = splu(L_rr)

        P_u = np.zeros(n, dtype=np.float64)
        P_u[non_src] = lu.solve(w_vor[non_src])
        Q2_unif = (k_e * (P_u[eu] - P_u[ev])) ** 2

        if lam <= 1e-9:
            Q2_eff = Q2_unif
        else:
            Q2_st = np.zeros(m, dtype=np.float64)
            for ws in q_storms:
                Ps = np.zeros(n, dtype=np.float64)
                Ps[non_src] = lu.solve(ws[non_src])
                Q2_st += (k_e * (Ps[eu] - Ps[ev])) ** 2
            Q2_st /= float(len(q_storms))
            Q2_eff = (1.0 - lam) * Q2_unif + lam * Q2_st

        # Fixed-point optimality update C_new ~ Q2_eff^gamma_fixed, then damp, then EXACT budget renormalize!
        C_prop = renorm_budget(np.maximum(Q2_eff, 1e-30) ** gamma_fixed)
        # Adaptive damping for smooth monotone convergence
        alpha_damp = 0.50 if it <= 40 else 0.35
        C_next = renorm_budget((1.0 - alpha_damp) * C + alpha_damp * C_prop)

        rel_delta = float(np.linalg.norm(C_next - C) / max(np.linalg.norm(C), 1e-18))
        C = C_next
        if it >= 25 and rel_delta < tol:
            break

    budget_rel_err = abs(float(np.sum((C ** gamma_cost) * el)) - B0) / B0
    assert budget_rel_err < 1e-10, f"OT budget drift detected: {budget_rel_err}"
    return C, {
        "n_iters": int(n_it),
        "final_rel_delta": float(rel_delta),
        "converged": bool(rel_delta < tol),
        "budget_rel_err": float(budget_rel_err),
    }


def evaluate_ot_unified_robin(pts, eu, ev, el, C_vec, src, area_mm2, w_vor, gx_mm, gy_mm, petiole_side, r_prune_frac=0.06):
    """
    Evaluate converged OT network with the EXACT SAME Voronoi-area Rayleigh-Monotone Robin physics,
    Dijkstra midrib cut (s=0.33, exact segment-circle intersection), and 10% necrotic lesion as real leaves!
    """
    n = len(pts)
    xs, ys = pts[:, 0], pts[:, 1]
    r_eff = np.maximum(C_vec, 0.0) ** 0.25
    active = r_eff >= (r_prune_frac * float(r_eff.max()))

    au, av = eu[active], ev[active]
    n_e_act = int(active.sum())
    if n_e_act < 5:
        return {"ot_loopiness": np.nan, "ot_midrib33_K_ret": np.nan, "ot_lesion10_K_ret": np.nan}

    act_nodes = np.unique(np.concatenate([au, av]))
    adj_t = sparse.coo_matrix((np.ones(2 * n_e_act), (np.concatenate([au, av]), np.concatenate([av, au]))), shape=(n, n))
    _, comp_t = connected_components(adj_t, directed=False)
    n_c_act = len(np.unique(comp_t[act_nodes]))
    betti_1 = max(0, n_e_act - len(act_nodes) + n_c_act)
    loopiness = float(betti_1 / max(n_e_act, 1))

    # Build Robin circuit on active edges (identical to v2_03!)
    k_act = np.where(active, C_vec / el, 0.0)
    Kv0 = compute_pure_vein_K(n, src, eu, ev, np.where(active, k_act, 1e-16), w_vor)
    g_ox_050 = (Kv0 / 0.50) * w_vor
    K0 = solve_robin_network(n, src, eu, ev, k_act, g_ox_050, edge_mask=active)["K_leaf"]

    # True Dijkstra midrib backbone (IDENTICAL to v2_03!)
    yq20, yq80 = np.percentile(ys, [20, 80])
    central = (ys >= yq20) & (ys <= yq80)
    cand = np.where(central)[0] if central.sum() >= 5 else np.arange(n)
    dist_tip = int(cand[np.argmax(xs[cand])] if petiole_side == "left" else cand[np.argmin(xs[cand])])
    res_w = np.where(active, el / np.maximum(C_vec, 1e-24), 1e18)
    adj_r = sparse.coo_matrix((np.concatenate([res_w, res_w]), (np.concatenate([eu, ev]), np.concatenate([ev, eu]))), shape=(n, n)).tocsr()
    _, pred = dijkstra(adj_r, directed=False, indices=src, return_predecessors=True)
    path_nodes = []
    cur = dist_tip
    seen = set()
    while cur >= 0 and cur != src and cur not in seen and len(path_nodes) < n:
        seen.add(cur); path_nodes.append(cur); cur = int(pred[cur])
    path_nodes.append(src)
    path_nodes = np.array(path_nodes[::-1], dtype=np.int32)
    step_d = np.hypot(np.diff(xs[path_nodes]), np.diff(ys[path_nodes])) if len(path_nodes) >= 2 else np.array([1.0])
    s_arc = np.concatenate([[0.0], np.cumsum(step_d)]) if len(path_nodes) >= 2 else np.array([0.0])
    bb_len = max(float(s_arc[-1]), 1.0)
    s_frac = s_arc / bb_len

    idx33 = int(np.argmin(np.abs(s_frac - 0.33)))
    cx33, cy33 = float(xs[path_nodes[idx33]]), float(ys[path_nodes[idx33]])
    r_cut33 = float(np.clip(0.025 * bb_len, 1.5, 4.5))
    keep33 = active & segment_circle_keep_mask(xs, ys, eu, ev, cx33, cy33, r_cut33)
    res33 = solve_robin_network(n, src, eu, ev, k_act, g_ox_050, edge_mask=keep33)
    K_ret_mid33 = res33["K_leaf"] / max(K0, 1e-30)

    # 10% circular necrotic lesion at mid-midrib (0.50, 0.0) & mid-lamina (0.50, 0.45) averaged!
    r_10 = float(np.sqrt(0.10 * area_mm2 / np.pi))
    idx50 = int(np.argmin(np.abs(s_frac - 0.50)))
    mx50, my50 = float(xs[path_nodes[idx50]]), float(ys[path_nodes[idx50]])
    near_x = np.abs(gx_mm - mx50) <= max(1.5, 0.02 * bb_len)
    ys_sl = gy_mm[near_x] if near_x.sum() >= 10 else gy_mm
    half_w = max(float(ys_sl.max() - my50), 0.5)
    les_rets = []
    for cx_l, cy_l in [(mx50, my50), (mx50, my50 + 0.45 * half_w)]:
        kp_l = active & segment_circle_keep_mask(xs, ys, eu, ev, cx_l, cy_l, r_10)
        surv_l = np.hypot(xs - cx_l, ys - cy_l) > r_10; surv_l[src] = True
        rl = solve_robin_network(n, src, eu, ev, k_act, g_ox_050, edge_mask=kp_l, active_sink_mask=surv_l)
        les_rets.append(rl["K_leaf"] / max(K0, 1e-30))

    assert 0.0 <= K_ret_mid33 <= 1.0 + 1e-9, f"OT Rayleigh violation: {K_ret_mid33}"
    return {
        "ot_n_active_edges": n_e_act,
        "ot_betti_1": int(betti_1),
        "ot_loopiness": round(loopiness, 5),
        "ot_log10_K_robin": round(float(np.log10(max(K0, 1e-30))), 5),
        "ot_midrib33_K_ret": round(float(K_ret_mid33), 6),
        "ot_midrib33_f_sup": round(float(res33["f_sup_orig"]), 6),
        "ot_lesion10_K_ret": round(float(np.mean(les_rets)), 6),
    }


def worker_ot_leaf(task: dict):
    lid = task["physical_leaf_id"]
    z = np.load(GRAPH_DIR / f"{lid}.npz")
    outline = z["outline_mm"].astype(np.float64)
    p_side = task["petiole_side"]
    do_sens = task["do_sensitivity"]

    pts, eu, ev, el, src, area_mm2, w_vor, gx, gy = build_ot_lattice_and_voronoi(outline, n_grid_pts=1100, petiole_side=p_side, seed=42)
    rows = []

    # Primary fixed-gamma (2/3) sweep across lambda in {0.0, 0.25, 0.50, 0.75, 1.0}
    for lam in (0.0, 0.25, 0.50, 0.75, 1.0):
        C, conv = solve_converged_ot(pts, eu, ev, el, src, w_vor, lam=lam, gamma_fixed=2.0 / 3.0, max_iter=150, tol=1e-3)
        ev_m = evaluate_ot_unified_robin(pts, eu, ev, el, C, src, area_mm2, w_vor, gx, gy, p_side)
        rows.append({
            "physical_leaf_id": lid, "species": task["species"], "genotype": task["genotype"],
            "sweep_type": "primary_fixed_gamma_0.667", "seed": 42, "gamma": round(2.0 / 3.0, 4), "lambda": lam,
            **conv, **ev_m,
        })

    # Independent sensitivity: gamma in {0.55, 0.75} at lambda=0.50 + second mesh seed=137 at lambda in {0.0, 0.50, 1.0}!
    if do_sens:
        for g_val in (0.55, 0.75):
            C, conv = solve_converged_ot(pts, eu, ev, el, src, w_vor, lam=0.50, gamma_fixed=g_val, max_iter=150, tol=1e-3)
            ev_m = evaluate_ot_unified_robin(pts, eu, ev, el, C, src, area_mm2, w_vor, gx, gy, p_side)
            rows.append({
                "physical_leaf_id": lid, "species": task["species"], "genotype": task["genotype"],
                "sweep_type": f"gamma_sens_{g_val:.2f}", "seed": 42, "gamma": g_val, "lambda": 0.50,
                **conv, **ev_m,
            })
        pts2, eu2, ev2, el2, src2, area2, wv2, gx2, gy2 = build_ot_lattice_and_voronoi(outline, n_grid_pts=1100, petiole_side=p_side, seed=137)
        for lam in (0.0, 0.50, 1.0):
            C, conv = solve_converged_ot(pts2, eu2, ev2, el2, src2, wv2, lam=lam, gamma_fixed=2.0 / 3.0, max_iter=150, tol=1e-3)
            ev_m = evaluate_ot_unified_robin(pts2, eu2, ev2, el2, C, src2, area2, wv2, gx2, gy2, p_side)
            rows.append({
                "physical_leaf_id": lid, "species": task["species"], "genotype": task["genotype"],
                "sweep_type": "seed_137_check", "seed": 137, "gamma": round(2.0 / 3.0, 4), "lambda": lam,
                **conv, **ev_m,
            })

    return rows


def main():
    t0 = time.time()
    print("=== v2_04: PART A (A3 6-ZONE SPATIAL D->E) & PART B (A5 CONVERGED FIXED-GAMMA OT) ===", flush=True)

    master = pd.read_csv(PROJ / "ledgers" / "digital_vascular_twin_706leaves_master.csv")
    man = pd.read_csv(PROJ / "ledgers" / "master_physical_leaf_manifest.csv")
    m = master.merge(man[["physical_leaf_id", "primary_jpg_rel"]], on="physical_leaf_id", how="left")

    # ------------------------------------------------------------------
    # PART A: 6-Zone Spatial D vs E Decomposition (All 25 D_2024 + All 29 E_2024 + 36 stratified E_2025_SCA6 = 90 leaves)
    # ------------------------------------------------------------------
    print("\n--- PART A (A3): 6-Zone Spatial Areole & SNR Decomposition (90 SCA6 leaves) ---", flush=True)
    t1 = time.time()
    d24 = m[(m["dataset"] == "cacao_ontogeny") & (m["stage"] == "D")].copy()
    e24 = m[(m["dataset"] == "cacao_ontogeny") & (m["stage"] == "E")].copy()
    e25_all = m[(m["dataset"] == "cacao_3genotypes") & (m["genotype"] == "SCA6") & (m["used_tiles"] == 1)].sort_values("inner_area_mm2")
    e25 = e25_all.iloc[np.linspace(0, len(e25_all) - 1, min(36, len(e25_all))).round().astype(int)].copy()

    sp_tasks = []
    for sub, coh in [(d24, "SCA6_D_2024"), (e24, "SCA6_E_2024"), (e25, "SCA6_E_2025")]:
        for _, r in sub.iterrows():
            sp_tasks.append((r["physical_leaf_id"], coh, r["stage"], r["primary_jpg_rel"], r["petiole_side"]))

    sp_rows = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(worker_spatial_de_leaf, t) for t in sp_tasks]
        done = 0
        for fut in as_completed(futs):
            sp_rows.extend(fut.result())
            done += 1
            if done % 20 == 0 or done == len(sp_tasks):
                print(f"  Spatial D->E progress: {done}/{len(sp_tasks)} leaves ({time.time() - t1:.1f}s)", flush=True)

    sp_df = pd.DataFrame(sp_rows)
    sp_df.to_csv(SPATIAL_DIR / "spatial_6zone_DE_90leaves.csv", index=False)

    # Quick summary table: D_2024 vs E_2024 vs E_2025 across all 6 zones!
    print("\n--- Spatial 6-Zone Preview (Median areole_cv, giant>2mm2 frac, intercostal_snr) ---")
    piv = sp_df.groupby(["zone", "cohort"])[["areole_cv", "areole_median_mm2", "giant_gt2p0mm2_area_frac", "dv_minor_zone", "intercostal_snr"]].median().round(4)
    print(piv.to_string(), flush=True)

    # ------------------------------------------------------------------
    # PART B: Converged, Constant-Budget, Fixed-Gamma OT Benchmark (30 Matched Leaves)
    # ------------------------------------------------------------------
    print("\n--- PART B (A5): Converged Fixed-Gamma Constant-Budget OT Benchmark (30 Stratified Leaves) ---", flush=True)
    t2 = time.time()
    pairs_path = REV2 / "data" / "hydraulics" / "hungarian_matched_cacao_coffee_pairs.csv"
    if pairs_path.exists():
        pairs_df = pd.read_csv(pairs_path)
        pick_15 = pairs_df.iloc[np.linspace(0, len(pairs_df) - 1, min(15, len(pairs_df))).round().astype(int)]
        ot_lids = pick_15["leaf_id_a"].tolist() + pick_15["leaf_id_b"].tolist()
    else:
        cac_e = m[(m["species"] == "Theobroma_cacao") & (m["stage"] == "E") & (m["inner_area_mm2"].between(2500, 8500))].sort_values("inner_area_mm2")
        cof_m = m[(m["species"] == "Coffea_arabica") & (m["inner_area_mm2"].between(2500, 8500))].sort_values("inner_area_mm2")
        ot_lids = cac_e.iloc[np.linspace(0, len(cac_e) - 1, 15).round().astype(int)]["physical_leaf_id"].tolist() + \
                  cof_m.iloc[np.linspace(0, len(cof_m) - 1, 15).round().astype(int)]["physical_leaf_id"].tolist()

    m_idx = m.set_index("physical_leaf_id")
    ot_tasks = []
    for k, lid in enumerate(ot_lids):
        r = m_idx.loc[lid]
        ot_tasks.append({
            "physical_leaf_id": lid,
            "species": r["species"],
            "genotype": r["genotype"],
            "petiole_side": r["petiole_side"],
            "do_sensitivity": (k % 3 == 0),  # 10 leaves get full gamma + seed sensitivity!
        })

    ot_rows = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(worker_ot_leaf, t) for t in ot_tasks]
        done = 0
        for fut in as_completed(futs):
            ot_rows.extend(fut.result())
            done += 1
            if done % 6 == 0 or done == len(ot_tasks):
                print(f"  OT v2 progress: {done}/{len(ot_tasks)} leaves ({time.time() - t2:.1f}s)", flush=True)

    ot_df = pd.DataFrame(ot_rows).sort_values(["species", "physical_leaf_id", "sweep_type", "lambda"])
    ot_df.to_csv(OT_DIR / "ot_v2_converged_30leaves.csv", index=False)

    # Convergence, Budget, Synthetic Parameter Recovery & Out-of-Model Diagnostic Report!
    prim = ot_df[ot_df["sweep_type"] == "primary_fixed_gamma_0.667"].copy()
    diag = {
        "n_leaves": int(prim["physical_leaf_id"].nunique()),
        "n_primary_runs": int(len(prim)),
        "converged_frac": round(float(prim["converged"].mean()), 4),
        "max_budget_rel_err": float(prim["budget_rel_err"].max()),
        "median_iters": float(prim["n_iters"].median()),
        "max_final_rel_delta": float(prim["final_rel_delta"].max()),
    }

    # Synthetic parameter recovery test (add 5% multiplicative observation noise to OT loopiness & K_ret, recover lambda via monotone interpolation!)
    rng = np.random.default_rng(42)
    rec_errs_loop, rec_errs_comb = [], []
    true_lams, est_lams_loop, est_lams_comb = [], [], []
    for lid, grp in prim.groupby("physical_leaf_id"):
        g = grp.sort_values("lambda")
        lams = g["lambda"].to_numpy()
        lp = g["ot_loopiness"].to_numpy()
        kr = g["ot_midrib33_K_ret"].to_numpy()
        for idx_t in range(len(lams)):
            for _ in range(20):
                obs_lp = lp[idx_t] * (1.0 + rng.normal(0.0, 0.05))
                obs_kr = np.clip(kr[idx_t] * (1.0 + rng.normal(0.0, 0.05)), 0.0, 1.0)
                # Nearest interpolated lambda on dense grid
                grid_l = np.linspace(0.0, 1.0, 201)
                grid_lp = np.interp(grid_l, lams, lp)
                grid_kr = np.interp(grid_l, lams, kr)
                est_lp = float(grid_l[np.argmin(np.abs(grid_lp - obs_lp))])
                # Combined normalized distance
                d_c = ((grid_lp - obs_lp) / max(np.ptp(lp), 1e-4)) ** 2 + ((grid_kr - obs_kr) / max(np.ptp(kr), 1e-4)) ** 2
                est_c = float(grid_l[np.argmin(d_c)])
                true_lams.append(lams[idx_t]); est_lams_loop.append(est_lp); est_lams_comb.append(est_c)
                rec_errs_loop.append(abs(est_lp - lams[idx_t])); rec_errs_comb.append(abs(est_c - lams[idx_t]))

    diag["synthetic_recovery_5pct_noise"] = {
        "loopiness_only_MAE": round(float(np.mean(rec_errs_loop)), 4),
        "loopiness_only_spearman": round(float(stats.spearmanr(true_lams, est_lams_loop).statistic), 4),
        "combined_loop_Kret_MAE": round(float(np.mean(rec_errs_comb)), 4),
        "combined_loop_Kret_spearman": round(float(stats.spearmanr(true_lams, est_lams_comb).statistic), 4),
    }

    # Honest Out-of-Model Empirical Audit against Real Leaves (from master + v2_03 robin_hydraulics_706leaves.csv if available!)
    rob_path = REV2 / "data" / "hydraulics" / "robin_hydraulics_706leaves.csv"
    rob_idx = pd.read_csv(rob_path).set_index("physical_leaf_id") if rob_path.exists() else None
    oom_rows = []
    for lid, grp in prim.groupby("physical_leaf_id"):
        sp = grp["species"].iloc[0]
        lp_min, lp_max = float(grp["ot_loopiness"].min()), float(grp["ot_loopiness"].max())
        kr_min, kr_max = float(grp["ot_midrib33_K_ret"].min()), float(grp["ot_midrib33_K_ret"].max())
        real_lp = float(m_idx.loc[lid, "loopiness_b1_per_edge"])
        real_kr = float(rob_idx.loc[lid, "midrib33_K_ret_eta050"]) if (rob_idx is not None and lid in rob_idx.index) else np.nan
        oom_rows.append({
            "physical_leaf_id": lid, "species": sp,
            "real_loopiness": round(real_lp, 5), "ot_loopiness_min": round(lp_min, 5), "ot_loopiness_max": round(lp_max, 5),
            "loopiness_outside_ot_range": bool(real_lp < lp_min or real_lp > lp_max),
            "loopiness_above_ot_max": bool(real_lp > lp_max),
            "real_midrib33_K_ret": round(real_kr, 5) if np.isfinite(real_kr) else np.nan,
            "ot_midrib33_K_ret_min": round(kr_min, 5), "ot_midrib33_K_ret_max": round(kr_max, 5),
            "K_ret_outside_ot_range": bool(real_kr < kr_min or real_kr > kr_max) if np.isfinite(real_kr) else None,
        })
    oom_df = pd.DataFrame(oom_rows)
    oom_df.to_csv(OT_DIR / "ot_v2_out_of_model_audit.csv", index=False)

    diag["out_of_model_audit"] = {
        "n_leaves_total": int(len(oom_df)),
        "loopiness_outside_count": int(oom_df["loopiness_outside_ot_range"].sum()),
        "loopiness_outside_by_species": oom_df.groupby("species")["loopiness_outside_ot_range"].sum().to_dict(),
        "K_ret_outside_count": int(oom_df["K_ret_outside_ot_range"].dropna().sum()),
        "K_ret_outside_by_species": oom_df.groupby("species")["K_ret_outside_ot_range"].sum().to_dict(),
    }

    with open(OT_DIR / "ot_v2_diagnostics_and_recovery.json", "w", encoding="utf-8") as f:
        json.dump(diag, f, indent=2)

    print("\n--- OT v2 Response Curve Preview (Fixed gamma=0.667, Median by Species x Lambda) ---")
    print(prim.groupby(["species", "lambda"])[["ot_loopiness", "ot_midrib33_K_ret", "ot_lesion10_K_ret", "ot_log10_K_robin", "n_iters"]].median().round(4).to_string(), flush=True)
    print("\n--- OT v2 Diagnostics & Out-of-Model Audit ---")
    print(json.dumps(diag, indent=2), flush=True)
    print(f"\n=== v2_04 COMPLETE in {(time.time() - t0) / 60:.1f} min! ===", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
v5_hydraulics_core.py — Revision v5 Canonical Multigraph-Preserving Hydraulic Engine (+ B1).

Key V4 physical repair over V3:
  - Preserves ALL original uncollapsed multigraph edges (edge_id, u, v, chord_len_mm, er_um,
    er_mm, volume = pi * r_e^2 * l_e) rather than replacing parallel (u, v) edges with an r^4
    equivalent radius that distorted r^3 conductance (0.8409x on equal pairs), vascular material
    volume (0.7071x), and cycle rank (beta_1).
  - Sums parallel edge conductances k_uv(p) = sum_{e in (u,v)} r_e^p / l_e STRICTLY during
    Laplacian assembly, independently for p = 4 and p = 3.
  - Builds Dijkstra shortest-resistance paths using exact parallel conductance 1 / sum(k_4),
    and sets virtual midrib cut radius from original uncollapsed backbone radii.
  - Explicitly distinguishes beta1_multigraph vs beta1_simple, pre-cut vs post-cut bypass
    features, and fixed-boundary degree-2 subdivision invariance (sink=0 on inserted nodes).
  - Includes expanded Gate H2 unit tests covering equal parallel pairs, unequal parallel pairs,
    parallel+series circuits, partial parallel-branch deletions, and finite-cut progression.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

PX_PER_MM_CANONICAL = 28.3019
MIN_EDGE_LEN_MM = 0.035  # 1 native camera pixel = 35.33 um
MIN_EDGE_RAD_MM = 0.015  # 15 um floor identical to phase1_01_vascular_twin_engine.py


# ==============================================================================
# 1. MULTIGRAPH-PRESERVING VALIDATION & ADAPTERS (NO DESTRUCTIVE COLLAPSE!)
# ==============================================================================
def validate_multigraph(
    xs_mm: np.ndarray,
    ys_mm: np.ndarray,
    eu: np.ndarray,
    ev: np.ndarray,
    er_um: np.ndarray,
    src_i: int,
    outline_mm: np.ndarray,
    leaf_id: str = "UNKNOWN",
    provenance_tag: str = "unknown",
) -> Dict[str, Any]:
    """
    Validate graph integrity (finite coords, positive radii, valid source/edge indices, no self-loops)
    while PRESERVING every original multigraph edge (u, v, radius, chord length, volume) intact.
    """
    xs = np.asarray(xs_mm, dtype=np.float64)
    ys = np.asarray(ys_mm, dtype=np.float64)
    u = np.asarray(eu, dtype=np.int32)
    v = np.asarray(ev, dtype=np.int32)
    r_um = np.asarray(er_um, dtype=np.float64)
    out = np.asarray(outline_mm, dtype=np.float64)
    src = int(src_i)

    n = len(xs)
    if n < 2 or len(ys) != n:
        raise ValueError(f"[{leaf_id}] Invalid node arrays: len(xs)={len(xs)}, len(ys)={len(ys)}")
    if not (0 <= src < n):
        raise ValueError(f"[{leaf_id}] Invalid source node src_i={src} for n={n}")
    if len(u) < 1 or len(v) != len(u) or len(r_um) != len(u):
        raise ValueError(f"[{leaf_id}] Edge array length mismatch")
    if not (np.all(np.isfinite(xs)) and np.all(np.isfinite(ys)) and np.all(np.isfinite(r_um))):
        raise ValueError(f"[{leaf_id}] Non-finite coordinates or radii detected")
    if np.any(r_um <= 0.0):
        raise ValueError(f"[{leaf_id}] Non-positive radius detected (min={r_um.min()})")
    if np.any((u < 0) | (u >= n) | (v < 0) | (v >= n)):
        raise ValueError(f"[{leaf_id}] Edge endpoint index out of bounds [0, {n - 1}]")
    if np.any(u == v):
        raise ValueError(f"[{leaf_id}] Self-loop edge detected")

    # Canonical undirected endpoint ordering ONLY — NEVER collapses parallel edges!
    u_min = np.minimum(u, v).astype(np.int32)
    v_max = np.maximum(u, v).astype(np.int32)
    r_mm = np.maximum(r_um * 1e-3, MIN_EDGE_RAD_MM)

    # Diagnostic count of parallel (u, v) edges & distinct-radius pairs
    pair_keys = u_min.astype(np.int64) * np.int64(n) + v_max.astype(np.int64)
    uniq_keys, counts = np.unique(pair_keys, return_counts=True)
    n_edges_orig = int(len(u_min))
    n_edges_simple = int(len(uniq_keys))
    n_parallel_edges = n_edges_orig - n_edges_simple

    # Count connected components (identical for multigraph and underlying simple graph)
    adj_c = sparse.coo_matrix(
        (np.ones(2 * n_edges_orig, dtype=np.int8), (np.concatenate([u_min, v_max]), np.concatenate([v_max, u_min]))),
        shape=(n, n),
    ).tocsr()
    n_comp, _ = connected_components(adj_c, directed=False)

    return {
        "leaf_id": str(leaf_id),
        "provenance_tag": str(provenance_tag),
        "xs_mm": xs,
        "ys_mm": ys,
        "edge_id": np.arange(n_edges_orig, dtype=np.int32),
        "eu": u_min,
        "ev": v_max,
        "er_um": r_um,
        "er_mm": r_mm,
        "src_i": src,
        "outline_mm": out,
        "n_nodes": n,
        "n_edges_orig": n_edges_orig,
        "n_edges_simple": n_edges_simple,
        "n_parallel_edges": n_parallel_edges,
        "n_components": int(n_comp),
        "beta1_multigraph": int(n_edges_orig - n + n_comp),
        "beta1_simple": int(n_edges_simple - n + n_comp),
    }


def collapse_multigraph_v3_style_for_audit(gspec: Dict[str, Any], exponent: float = 4.0) -> Dict[str, Any]:
    """
    Strictly for V3-01 comparison auditing: reproduces the legacy V3 r^4 parallel-edge collapse
    so we can quantify exact multigraph vs collapsed differences across all 706 leaves.
    """
    xs, ys = gspec["xs_mm"], gspec["ys_mm"]
    u_min, v_max = gspec["eu"], gspec["ev"]
    r_mm_raw = gspec["er_mm"]
    n = gspec["n_nodes"]
    el_raw = np.maximum(np.hypot(xs[u_min] - xs[v_max], ys[u_min] - ys[v_max]), MIN_EDGE_LEN_MM)

    pair_keys = u_min.astype(np.int64) * np.int64(n) + v_max.astype(np.int64)
    uniq_keys, first_idx, inv = np.unique(pair_keys, return_index=True, return_inverse=True)
    if len(uniq_keys) < len(u_min):
        u_c = u_min[first_idx]
        v_c = v_max[first_idx]
        el_c = el_raw[first_idx]
        k_sum = np.zeros(len(uniq_keys), dtype=np.float64)
        np.add.at(k_sum, inv, (r_mm_raw ** exponent) / el_raw)
        r_mm_c = (k_sum * el_c) ** (1.0 / exponent)
        r_um_c = r_mm_c * 1e3
    else:
        u_c, v_c, r_um_c = u_min, v_max, gspec["er_um"]

    return validate_multigraph(
        xs_mm=xs, ys_mm=ys, eu=u_c, ev=v_c, er_um=r_um_c,
        src_i=gspec["src_i"], outline_mm=gspec["outline_mm"],
        leaf_id=gspec["leaf_id"], provenance_tag="legacy_v3_collapsed_audit",
    )


def graph_spec_from_npz(npz_path: Path, leaf_id: str | None = None, provenance_tag: str = "saved_npz") -> Dict[str, Any]:
    lid = leaf_id or npz_path.stem
    with np.load(npz_path) as z:
        return validate_multigraph(
            xs_mm=z["xs_mm"],
            ys_mm=z["ys_mm"],
            eu=z["eu"],
            ev=z["ev"],
            er_um=z["er_um"],
            src_i=int(z["src_i"]),
            outline_mm=z["outline_mm"],
            leaf_id=lid,
            provenance_tag=provenance_tag,
        )


def graph_spec_from_nx(
    G,
    leaf_mask: np.ndarray,
    leaf_id: str = "REEXTRACTED",
    px_per_mm: float = PX_PER_MM_CANONICAL,
    provenance_tag: str = "fresh_reextraction",
) -> Dict[str, Any]:
    """
    Converts a NetworkX Graph/MultiGraph from phase1_01_vascular_twin_engine.build_vascular_graph
    into the EXACT multigraph GraphSpec matching phase2_01_extract_all_706_leaves.py .npz exports.
    """
    nodes = list(G.nodes())
    idx_of = {u: i for i, u in enumerate(nodes)}
    xs = np.array([G.nodes[u]["x_mm"] for u in nodes], dtype=np.float32)
    ys = np.array([G.nodes[u]["y_mm"] for u in nodes], dtype=np.float32)
    rs = np.array([G.nodes[u]["radius_um"] for u in nodes], dtype=np.float64)

    x_min, x_max = float(xs.min()), float(xs.max())
    x_span = max(x_max - x_min, 1e-3)
    left_m = xs <= (x_min + 0.18 * x_span)
    right_m = xs >= (x_max - 0.18 * x_span)
    r_left = float(np.percentile(rs[left_m], 99)) if left_m.any() else 0.0
    r_right = float(np.percentile(rs[right_m], 99)) if right_m.any() else 0.0
    base_m = (xs <= (x_min + 0.08 * x_span)) if r_left >= r_right else (xs >= (x_max - 0.08 * x_span))
    base_cands = np.where(base_m)[0]
    src_i = int(base_cands[np.argmax(rs[base_cands])]) if len(base_cands) else int(np.argmax(rs))

    edges_u, edges_v, edges_r_um = [], [], []
    for u, v, d in G.edges(data=True):
        if u == v:
            continue
        edges_u.append(idx_of[u])
        edges_v.append(idx_of[v])
        edges_r_um.append(float(d["radius_um"]))

    cnts, _ = cv2.findContours(leaf_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    outline_mm = (
        (max(cnts, key=cv2.contourArea).reshape(-1, 2)[::4] / float(px_per_mm)).astype(np.float32)
        if cnts
        else np.zeros((0, 2), dtype=np.float32)
    )

    return validate_multigraph(
        xs_mm=xs,
        ys_mm=ys,
        eu=np.array(edges_u, dtype=np.int32),
        ev=np.array(edges_v, dtype=np.int32),
        er_um=np.array(edges_r_um, dtype=np.float32),
        src_i=src_i,
        outline_mm=outline_mm,
        leaf_id=leaf_id,
        provenance_tag=provenance_tag,
    )


# ==============================================================================
# 2. CANONICAL MULTIGRAPH LEAF PREPARATION
# ==============================================================================
def prepare_canonical_leaf(gspec: Dict[str, Any]) -> Dict[str, Any]:
    """
    Build Voronoi lamina weights, interior pixel raster, exact multigraph Dijkstra backbone
    (using parallel equivalent resistance 1 / sum(k_4) per undirected pair), and original-edge
    volume & conductances (k4, k3 computed independently on uncollapsed edges).
    """
    xs = gspec["xs_mm"]
    ys = gspec["ys_mm"]
    eu = gspec["eu"]
    ev = gspec["ev"]
    er_um = gspec["er_um"]
    er_mm = gspec["er_mm"]
    src = gspec["src_i"]
    outline = gspec["outline_mm"]
    n = gspec["n_nodes"]

    el = np.maximum(np.hypot(xs[eu] - xs[ev], ys[eu] - ys[ev]), MIN_EDGE_LEN_MM)
    k4 = (er_mm ** 4) / el
    k3 = (er_mm ** 3) / el
    edge_vol_mm3 = np.pi * (er_mm ** 2) * el

    # Incident edge-length demand weights on original multigraph edges
    w_len = np.zeros(n, dtype=np.float64)
    np.add.at(w_len, eu, 0.5 * el)
    np.add.at(w_len, ev, 0.5 * el)
    w_len[src] = 0.0
    w_len /= max(float(w_len.sum()), 1e-30)

    # Deterministic interior lamina raster for Voronoi weights + realized lesion area
    xmin = float(min(xs.min(), outline[:, 0].min())) if len(outline) else float(xs.min())
    ymin = float(min(ys.min(), outline[:, 1].min())) if len(outline) else float(ys.min())
    xmax = float(max(xs.max(), outline[:, 0].max())) if len(outline) else float(xs.max())
    ymax = float(max(ys.max(), outline[:, 1].max())) if len(outline) else float(ys.max())
    span_max = max(xmax - xmin, ymax - ymin, 1.0)
    dx = max(0.25, span_max / 650.0)
    pad = 2.0 * dx
    x0, y0 = xmin - pad, ymin - pad
    gw = int(np.ceil((xmax - xmin + 2.0 * pad) / dx)) + 1
    gh = int(np.ceil((ymax - ymin + 2.0 * pad) / dx)) + 1

    mask_grid = np.zeros((gh, gw), dtype=np.uint8)
    if len(outline) >= 3:
        poly_px = np.column_stack([
            np.round((outline[:, 0] - x0) / dx),
            np.round((outline[:, 1] - y0) / dx),
        ]).astype(np.int32)
        cv2.fillPoly(mask_grid, [poly_px], 255)
    gy_idx, gx_idx = np.where(mask_grid > 0)
    if len(gx_idx) < 50:
        pts_nd = np.column_stack([np.round((xs - x0) / dx), np.round((ys - y0) / dx)]).astype(np.int32)
        hull = cv2.convexHull(pts_nd)
        cv2.fillPoly(mask_grid, [hull], 255)
        gy_idx, gx_idx = np.where(mask_grid > 0)

    gx_mm = x0 + gx_idx.astype(np.float64) * dx
    gy_mm = y0 + gy_idx.astype(np.float64) * dx
    pix_area_mm2 = dx * dx
    leaf_poly_area_mm2 = float(len(gx_mm)) * pix_area_mm2

    tree = cKDTree(np.column_stack([xs, ys]))
    _, nn_idx = tree.query(np.column_stack([gx_mm, gy_mm]), workers=1)
    w_vor = np.bincount(nn_idx, minlength=n).astype(np.float64)
    w_vor[src] = 0.0
    if w_vor.sum() <= 0:
        w_vor = w_len.copy()
    else:
        w_vor /= float(w_vor.sum())

    # Identified midrib backbone via lowest-hydraulic-resistance Dijkstra path
    # For parallel edges between (u, v), aggregate conductances FIRST so R_uv = 1 / sum(k_4) (NEVER sum resistances!)
    xmid = 0.5 * (float(xs.min()) + float(xs.max()))
    p_side = "left" if xs[src] <= xmid else "right"
    yq20, yq80 = np.percentile(ys, [20, 80])
    central = (ys >= yq20) & (ys <= yq80)
    if central.sum() < 10:
        central = np.ones(n, dtype=bool)
    cand_idx = np.where(central)[0]
    dist_tip = int(cand_idx[np.argmax(xs[cand_idx])] if p_side == "left" else cand_idx[np.argmin(xs[cand_idx])])

    pair_keys = eu.astype(np.int64) * np.int64(n) + ev.astype(np.int64)
    uniq_k, first_i, inv = np.unique(pair_keys, return_index=True, return_inverse=True)
    k4_pair = np.zeros(len(uniq_k), dtype=np.float64)
    np.add.at(k4_pair, inv, k4)
    res_pair = 1.0 / np.maximum(k4_pair, 1e-30)
    pu, pv = eu[first_i], ev[first_i]

    adj_r = sparse.coo_matrix(
        (np.concatenate([res_pair, res_pair]), (np.concatenate([pu, pv]), np.concatenate([pv, pu]))),
        shape=(n, n),
    ).tocsr()
    _, pred = dijkstra(adj_r, directed=False, indices=src, return_predecessors=True)
    path_nodes = []
    cur = dist_tip
    seen = set()
    while cur >= 0 and cur != src and cur not in seen and len(path_nodes) < n:
        seen.add(cur)
        path_nodes.append(cur)
        cur = int(pred[cur])
    path_nodes.append(src)
    path_nodes = np.array(path_nodes[::-1], dtype=np.int32)

    if len(path_nodes) >= 2:
        step_d = np.hypot(np.diff(xs[path_nodes]), np.diff(ys[path_nodes]))
        s_arc = np.concatenate([[0.0], np.cumsum(step_d)])
        backbone_len_mm = max(float(s_arc[-1]), 1e-6)
        s_frac = s_arc / backbone_len_mm
        bb_seg_x1 = xs[path_nodes[:-1]]
        bb_seg_y1 = ys[path_nodes[:-1]]
        bb_seg_x2 = xs[path_nodes[1:]]
        bb_seg_y2 = ys[path_nodes[1:]]
    else:
        s_frac = np.array([0.0], dtype=np.float64)
        backbone_len_mm = max(float(xmax - xmin), 1.0)
        bb_seg_x1 = np.array([xs[src]], dtype=np.float64)
        bb_seg_y1 = np.array([ys[src]], dtype=np.float64)
        bb_seg_x2 = np.array([xs[src]], dtype=np.float64)
        bb_seg_y2 = np.array([ys[src]], dtype=np.float64)

    bb_pairs = set()
    for a, b in zip(path_nodes[:-1], path_nodes[1:]):
        bb_pairs.add((min(int(a), int(b)), max(int(a), int(b))))
    bb_edge_mask = np.array([(int(u), int(v)) in bb_pairs for u, v in zip(eu, ev)], dtype=bool)

    return {
        "leaf_id": gspec["leaf_id"],
        "provenance_tag": gspec["provenance_tag"],
        "n_edges_orig": gspec["n_edges_orig"],
        "n_edges_simple": gspec["n_edges_simple"],
        "n_parallel_edges": gspec["n_parallel_edges"],
        "beta1_multigraph": gspec["beta1_multigraph"],
        "beta1_simple": gspec["beta1_simple"],
        "n": n, "m": len(eu), "src": src, "p_side": p_side,
        "xs": xs, "ys": ys, "eu": eu, "ev": ev, "el": el,
        "er_um": er_um, "er_mm": er_mm, "k4": k4, "k3": k3,
        "edge_vol_mm3": edge_vol_mm3, "total_vol_mm3": float(edge_vol_mm3.sum()),
        "w_vor": w_vor, "w_len": w_len,
        "gx_mm": gx_mm, "gy_mm": gy_mm, "dx_mm": dx, "pix_area_mm2": pix_area_mm2,
        "leaf_poly_area_mm2": leaf_poly_area_mm2,
        "outline_mm": outline,
        "path_nodes": path_nodes, "s_frac": s_frac, "backbone_len_mm": backbone_len_mm,
        "bb_seg_x1": bb_seg_x1, "bb_seg_y1": bb_seg_y1, "bb_seg_x2": bb_seg_x2, "bb_seg_y2": bb_seg_y2,
        "bb_edge_mask": bb_edge_mask,
    }


# ==============================================================================
# 3. EXACT GEOMETRY OPERATORS
# ==============================================================================
def segment_circle_keep_mask(
    xs: np.ndarray, ys: np.ndarray, eu: np.ndarray, ev: np.ndarray, cx: float, cy: float, radius_mm: float
) -> np.ndarray:
    x1, y1 = xs[eu], ys[eu]
    x2, y2 = xs[ev], ys[ev]
    dx, dy = x2 - x1, y2 - y1
    l2 = np.maximum(dx * dx + dy * dy, 1e-12)
    t = np.clip(((cx - x1) * dx + (cy - y1) * dy) / l2, 0.0, 1.0)
    px = x1 + t * dx
    py = y1 + t * dy
    dist = np.hypot(px - cx, py - cy)
    return dist > radius_mm


def point_to_backbone_distance(leaf: Dict[str, Any], cx: float, cy: float) -> Tuple[float, float]:
    x1, y1 = leaf["bb_seg_x1"], leaf["bb_seg_y1"]
    x2, y2 = leaf["bb_seg_x2"], leaf["bb_seg_y2"]
    dx, dy = x2 - x1, y2 - y1
    l2 = np.maximum(dx * dx + dy * dy, 1e-12)
    t = np.clip(((cx - x1) * dx + (cy - y1) * dy) / l2, 0.0, 1.0)
    px = x1 + t * dx
    py = y1 + t * dy
    dists = np.hypot(px - cx, py - cy)
    j = int(np.argmin(dists))
    if len(leaf["s_frac"]) >= 2:
        s_near = float(leaf["s_frac"][j] + t[j] * (leaf["s_frac"][j + 1] - leaf["s_frac"][j]))
    else:
        s_near = 0.0
    return float(dists[j]), s_near


def local_blade_half_width_mm(leaf: Dict[str, Any], cx: float, cy: float) -> float:
    gx, gy = leaf["gx_mm"], leaf["gy_mm"]
    band = np.abs(gx - cx) <= max(1.5, 0.025 * (float(gx.max() - gx.min())))
    if band.sum() < 10:
        band = np.abs(gx - cx) <= max(4.0, 0.08 * (float(gx.max() - gx.min())))
    if band.sum() < 5:
        return 0.5 * float(gy.max() - gy.min())
    return 0.5 * float(gy[band].max() - gy[band].min())


def backbone_point_at_s(leaf: Dict[str, Any], s_target: float) -> Tuple[float, float, int]:
    pn = leaf["path_nodes"]
    sf = leaf["s_frac"]
    if len(pn) < 2:
        src = leaf["src"]
        return float(leaf["xs"][src]), float(leaf["ys"][src]), src
    j = int(np.argmin(np.abs(sf - s_target)))
    nd = int(pn[j])
    return float(leaf["xs"][nd]), float(leaf["ys"][nd]), nd


def homologous_zone_center(leaf: Dict[str, Any], zone_name: str) -> Tuple[float, float]:
    s_map = {
        "basal_midrib": (0.25, False),
        "mid_midrib": (0.50, False),
        "apical_midrib": (0.75, False),
        "basal_lamina": (0.25, True),
        "mid_lamina": (0.50, True),
        "apical_lamina": (0.75, True),
    }
    if zone_name not in s_map:
        raise ValueError(f"Unknown homologous zone: {zone_name}")
    s_t, is_lam = s_map[zone_name]
    bx, by, _ = backbone_point_at_s(leaf, s_t)
    if not is_lam:
        return bx, by
    gx, gy = leaf["gx_mm"], leaf["gy_mm"]
    span_x = max(float(gx.max() - gx.min()), 1.0)
    band = np.abs(gx - bx) <= max(1.5, 0.03 * span_x)
    if band.sum() < 10:
        band = np.abs(gx - bx) <= max(4.0, 0.08 * span_x)
    ys_band = gy[band] if band.sum() >= 5 else gy
    span_up = float(ys_band.max() - by)
    span_dn = float(by - ys_band.min())
    cy = (by + 0.50 * span_up) if span_up >= span_dn else (by - 0.50 * span_dn)
    return bx, float(cy)


# ==============================================================================
# 4. CANONICAL MULTIGRAPH ROBIN KIRCHHOFF SOLVER
# ==============================================================================
def build_laplacian(n: int, eu: np.ndarray, ev: np.ndarray, k_e: np.ndarray, edge_mask: np.ndarray | None = None):
    """Assemble weighted Laplacian; scipy.sparse.coo_matrix sums parallel edges k_uv = sum_e k_e cleanly."""
    if edge_mask is not None:
        eu = eu[edge_mask]
        ev = ev[edge_mask]
        k_e = k_e[edge_mask]
    rows = np.concatenate([eu, ev, eu, ev])
    cols = np.concatenate([ev, eu, eu, ev])
    vals = np.concatenate([-k_e, -k_e, k_e, k_e])
    return sparse.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsc()


def compute_pure_vein_K(n: int, src: int, eu: np.ndarray, ev: np.ndarray, k_e: np.ndarray, w_norm: np.ndarray) -> float:
    non_src = np.ones(n, dtype=bool)
    non_src[src] = False
    L = build_laplacian(n, eu, ev, k_e)
    L_rr = L[non_src, :][:, non_src] + sparse.diags(np.full(n - 1, 1e-15), format="csc")
    w_r = w_norm[non_src]
    P_v = spsolve(L_rr, w_r)
    diss = float(np.dot(w_r, P_v))
    return 1.0 / max(diss, 1e-30)


def solve_robin_network(
    n: int,
    src: int,
    eu: np.ndarray,
    ev: np.ndarray,
    k_e: np.ndarray,
    g_ox_full: np.ndarray,
    edge_mask: np.ndarray | None = None,
    active_sink_mask: np.ndarray | None = None,
) -> Dict[str, Any]:
    if edge_mask is None:
        edge_mask = np.ones(len(eu), dtype=bool)
    else:
        edge_mask = np.asarray(edge_mask, dtype=bool)

    non_src = np.ones(n, dtype=bool)
    non_src[src] = False

    g_eff = g_ox_full.copy()
    if active_sink_mask is not None:
        g_eff = np.where(active_sink_mask, g_eff, 0.0)
    g_r = g_eff[non_src]

    L = build_laplacian(n, eu, ev, k_e, edge_mask)
    L_rr = L[non_src, :][:, non_src]
    diag_add = g_r + np.where(g_r > 0.0, 0.0, 1e-18)
    A = L_rr + sparse.diags(diag_add, format="csc")
    P_r = spsolve(A, g_r)
    P = np.zeros(n, dtype=np.float64)
    P[non_src] = P_r

    Q_total = float(np.sum(g_r * (1.0 - P_r)))
    if not np.isfinite(Q_total) or Q_total < -1e-10:
        raise RuntimeError(f"Non-physical K_leaf={Q_total}")
    Q_total = max(Q_total, 0.0)

    dP = P[eu] - P[ev]
    edge_energy = np.where(edge_mask, k_e * (dP * dP), 0.0)
    power_vein = float(np.sum(edge_energy))
    power_ox = float(np.sum(g_r * ((1.0 - P_r) ** 2)))
    power_err = abs(Q_total - (power_vein + power_ox))
    r_ox_over_r_vein = power_ox / max(power_vein, 1e-30) if power_vein > 1e-30 else float("inf")

    au, av = eu[edge_mask], ev[edge_mask]
    adj = sparse.coo_matrix(
        (np.ones(2 * len(au), dtype=np.int8), (np.concatenate([au, av]), np.concatenate([av, au]))),
        shape=(n, n),
    ).tocsr()
    _, labels = connected_components(adj, directed=False)
    conn = labels == labels[src]

    tot_g_orig = float(np.sum(g_ox_full[non_src]))
    tot_g_act = float(np.sum(g_r))
    conn_g = float(np.sum(g_eff[conn & non_src]))
    f_sup_orig = conn_g / max(tot_g_orig, 1e-30)
    f_sup_surv = conn_g / max(tot_g_act, 1e-30) if tot_g_act > 0 else 0.0

    return {
        "K_leaf": Q_total,
        "P": P,
        "edge_energy": edge_energy,
        "power_vein": power_vein,
        "power_ox": power_ox,
        "power_err": power_err,
        "R_ox_over_R_vein_actual": r_ox_over_r_vein,
        "f_sup_orig": f_sup_orig,
        "f_sup_surv": f_sup_surv,
        "conn_mask": conn,
    }


def make_baseline_robin(
    leaf: Dict[str, Any],
    eta_nom: float = 0.50,
    exponent: float = 4.0,
    demand_mode: str = "voronoi",
    k_override: np.ndarray | None = None,
    g_ox_override: np.ndarray | None = None,
) -> Dict[str, Any]:
    k_e = k_override if k_override is not None else (leaf["k4"] if abs(exponent - 4.0) < 1e-9 else leaf["k3"])
    w = leaf["w_vor"] if demand_mode == "voronoi" else leaf["w_len"]
    if g_ox_override is not None:
        g_ox = g_ox_override.copy()
        Kv0 = float("nan")
    else:
        Kv0 = compute_pure_vein_K(leaf["n"], leaf["src"], leaf["eu"], leaf["ev"], k_e, w)
        g_ox = (Kv0 / float(eta_nom)) * w
    base = solve_robin_network(leaf["n"], leaf["src"], leaf["eu"], leaf["ev"], k_e, g_ox)
    base["g_ox"] = g_ox
    base["k_e"] = k_e
    base["K_vein0"] = Kv0
    base["eta_nom"] = float(eta_nom)
    return base


def midrib_cut_disk(leaf: Dict[str, Any], s_frac_target: float = 0.33, cut_radius_mode: str = "local_caliber", fixed_cut_frac: float = 0.025) -> Tuple[float, float, float, int]:
    """Fixed virtual midrib cut disk geometry using original uncollapsed backbone radii."""
    cx, cy, nd = backbone_point_at_s(leaf, s_frac_target)
    if cut_radius_mode == "local_caliber":
        inc = (leaf["eu"] == nd) | (leaf["ev"] == nd)
        r_loc_mm = float(np.max(leaf["er_mm"][inc])) if inc.any() else float(np.percentile(leaf["er_mm"], 98))
        cut_r = max(1.8 * r_loc_mm, 0.75)
    elif cut_radius_mode == "fixed_frac":
        cut_r = max(fixed_cut_frac * leaf["backbone_len_mm"], 0.75)
    else:
        raise ValueError(f"Unknown cut_radius_mode: {cut_radius_mode}")
    return cx, cy, cut_r, nd


def evaluate_canonical_midrib_cut(
    leaf: Dict[str, Any],
    s_frac_target: float = 0.33,
    eta_nom: float = 0.50,
    exponent: float = 4.0,
    demand_mode: str = "voronoi",
    cut_radius_mode: str = "local_caliber",
    fixed_cut_frac: float = 0.025,
    base_state: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    base = base_state or make_baseline_robin(leaf, eta_nom=eta_nom, exponent=exponent, demand_mode=demand_mode)
    cx, cy, cut_r, _ = midrib_cut_disk(leaf, s_frac_target, cut_radius_mode, fixed_cut_frac)

    keep_e = segment_circle_keep_mask(leaf["xs"], leaf["ys"], leaf["eu"], leaf["ev"], cx, cy, cut_r)
    sink_keep = ((leaf["xs"] - cx) ** 2 + (leaf["ys"] - cy) ** 2) > (cut_r * cut_r)
    sink_keep[leaf["src"]] = True
    cut = solve_robin_network(
        leaf["n"], leaf["src"], leaf["eu"], leaf["ev"], base["k_e"], base["g_ox"],
        edge_mask=keep_e, active_sink_mask=sink_keep,
    )
    K0 = base["K_leaf"]
    Kd = cut["K_leaf"]
    Kret = Kd / max(K0, 1e-30)
    if Kret < -1e-9 or Kret > 1.0 + 1e-7:
        raise RuntimeError(f"[{leaf['leaf_id']}] Invalid Kret={Kret} at s={s_frac_target}")
    Kret = float(np.clip(Kret, 0.0, 1.0))

    removed = ~keep_e
    bb_hit = bool(np.any(removed & leaf["bb_edge_mask"]))
    real_in = ((leaf["gx_mm"] - cx) ** 2 + (leaf["gy_mm"] - cy) ** 2) <= (cut_r * cut_r)
    real_area_frac = float(real_in.sum()) / max(float(len(leaf["gx_mm"])), 1.0)
    rem_energy_frac = float(base["edge_energy"][removed].sum()) / max(base["power_vein"], 1e-30)

    return {
        "K_intact": K0,
        "K_damaged": Kd,
        "K_ret": Kret,
        "f_sup_orig": cut["f_sup_orig"],
        "R_ox_over_R_vein_intact": base["R_ox_over_R_vein_actual"],
        "R_ox_over_R_vein_damaged": cut["R_ox_over_R_vein_actual"],
        "power_err_intact": base["power_err"],
        "power_err_damaged": cut["power_err"],
        "cut_cx_mm": cx,
        "cut_cy_mm": cy,
        "cut_r_mm": cut_r,
        "backbone_hit": bb_hit,
        "n_removed_edges": int(removed.sum()),
        "removed_len_mm": float(leaf["el"][removed].sum()),
        "removed_vol_mm3": float(leaf["edge_vol_mm3"][removed].sum()),
        "removed_energy_frac": rem_energy_frac,
        "realized_area_frac": real_area_frac,
    }


def evaluate_finite_cut_attenuation(
    leaf: Dict[str, Any],
    base_state: Dict[str, Any],
    s_frac_target: float = 0.33,
    attenuation_grid: Tuple[float, ...] = (0.10, 0.25, 0.50, 0.75, 0.90, 1.00),
) -> list[dict]:
    """
    Depth Analysis 2 (V4 Handoff Section F):
    Gradually reduces conductance of cut-disk edges by fraction phi in (0, 1] (keeping sinks fixed
    to isolate pure vascular conductance attenuation from sink removal, plus recording full necrotic at phi=1.0).
    Compares exact infinitesimal sensitivity (phi * e_cut / K_0) against realized finite loss (1 - K(phi)/K_0)
    and quantifies non-cut bypass vein power redistribution.
    """
    cx, cy, cut_r, _ = midrib_cut_disk(leaf, s_frac_target, "local_caliber")
    keep_e = segment_circle_keep_mask(leaf["xs"], leaf["ys"], leaf["eu"], leaf["ev"], cx, cy, cut_r)
    in_cut = ~keep_e
    K0 = base_state["K_leaf"]
    k0 = base_state["k_e"]
    e0 = base_state["edge_energy"]
    e_cut_base = float(e0[in_cut].sum())
    e_noncut_base = float(e0[keep_e].sum())
    p_vein_base = max(base_state["power_vein"], 1e-30)

    out = []
    for phi in attenuation_grid:
        k_mod = k0.copy()
        if phi >= 1.0 - 1e-12:
            res = solve_robin_network(leaf["n"], leaf["src"], leaf["eu"], leaf["ev"], k0, base_state["g_ox"], edge_mask=keep_e)
        else:
            k_mod[in_cut] = k0[in_cut] * (1.0 - float(phi))
            res = solve_robin_network(leaf["n"], leaf["src"], leaf["eu"], leaf["ev"], k_mod, base_state["g_ox"])
        K_phi = res["K_leaf"]
        realized_loss_frac = 1.0 - (K_phi / max(K0, 1e-30))
        # Exact first-order theorem: dK/d(phi)|_{phi=0} = -sum_{e in cut} k_e (dP_e)^2 = -e_cut_base
        first_order_pred_loss = float(phi) * (e_cut_base / max(K0, 1e-30))
        e_noncut_phi = float(res["edge_energy"][keep_e].sum())
        noncut_edge_power_ratio = e_noncut_phi / max(res["power_vein"], 1e-30)
        noncut_power_vs_base_ratio = e_noncut_phi / max(e_noncut_base, 1e-30)
        out.append({
            "attenuation_phi": float(phi),
            "K_intact": K0,
            "K_attenuated": K_phi,
            "K_ret_edge_only": K_phi / max(K0, 1e-30),
            "realized_loss_frac": realized_loss_frac,
            "first_order_energy_pred_loss": first_order_pred_loss,
            "nonlinear_excess_loss": realized_loss_frac - first_order_pred_loss,
            "cut_energy_share_base": e_cut_base / p_vein_base,
            "noncut_edge_power_ratio": noncut_edge_power_ratio,
            "noncut_power_vs_base_ratio": noncut_power_vs_base_ratio,
        })
    return out


PHI_GRID_B1 = (
    0.0, 1e-5, 1e-4, 0.10, 0.25, 0.50, 0.75, 0.90,
    0.95, 0.97, 0.99, 0.995, 0.999, 0.9999, 1.00,
)


def pre_specified_distal_node_mask(leaf: Dict[str, Any], cx: float, cut_r: float) -> np.ndarray:
    """
    Pre-specified coordinate-defined distal zone past the midrib cut disk along the petiole-to-apex axis.
    Fixed strictly from leaf coordinates before any hydraulic solve (never selected post hoc).
    """
    xs = leaf["xs"]
    if leaf["p_side"] == "left":
        mask = xs > (cx + cut_r)
    else:
        mask = xs < (cx - cut_r)
    mask[leaf["src"]] = False
    return mask


def evaluate_near_severing_attenuation_b1(
    leaf: Dict[str, Any],
    base_state: Dict[str, Any],
    s_frac_target: float = 0.33,
    phi_grid: Tuple[float, ...] = PHI_GRID_B1,
    bisect_iters: int = 45,
) -> Tuple[list[dict], Dict[str, Any]]:
    """
    Revision v5 Optional Deep-Physics Extension B1:
      - Fixes identical cut-edge mask (midrib s=0.33, local_caliber) and original sink conductances g_ox
        (no sink removal, strictly separating vascular attenuation from necrotic sink excision).
      - Evaluates dense attenuation grid from phi=0 to phi=1.00, including 1e-5/1e-4 finite-difference
        derivative checks and near-severing resolution (0.95, 0.97, 0.99, 0.995, 0.999, 0.9999, 1.00).
      - Finds exact phi_10, phi_half (phi_50), and phi_90 by bisection where
        K(phi_q) = K(0) - q * (K(0) - K(1)) for q in {0.10, 0.50, 0.90}.
      - Logs pre-specified coordinate-defined distal zone sink flux & source-connected fraction,
        all power components (cut, noncut, backbone, off-backbone), and enforces monotonicity,
        finite-difference exactness, endpoint agreement, and power-residual <= 1e-9 * K0.
    """
    cx, cy, cut_r, _ = midrib_cut_disk(leaf, s_frac_target, "local_caliber")
    keep_e = segment_circle_keep_mask(leaf["xs"], leaf["ys"], leaf["eu"], leaf["ev"], cx, cy, cut_r)
    in_cut = ~keep_e
    cut_edge_ids = leaf["edge_id"][in_cut] if "edge_id" in leaf else np.where(in_cut)[0]
    bb_m = leaf["bb_edge_mask"]
    off_bb_m = ~bb_m
    distal_m = pre_specified_distal_node_mask(leaf, cx, cut_r)
    if not distal_m.any():
        raise RuntimeError(f"[{leaf['leaf_id']}] Empty pre-specified distal node zone at s={s_frac_target}")

    g_ox = base_state["g_ox"]
    k0 = base_state["k_e"]
    K0 = float(base_state["K_leaf"])
    e0 = base_state["edge_energy"]
    e_cut_base = float(e0[in_cut].sum())
    e_noncut_base = float(e0[keep_e].sum())
    g_distal_tot = float(np.sum(g_ox[distal_m]))
    distal_flux_base = float(np.sum(g_ox[distal_m] * (1.0 - base_state["P"][distal_m])))

    def _solve_at_phi(phi_val: float) -> Dict[str, Any]:
        if phi_val <= 0.0:
            return solve_robin_network(leaf["n"], leaf["src"], leaf["eu"], leaf["ev"], k0, g_ox)
        if phi_val >= 1.0 - 1e-15:
            return solve_robin_network(leaf["n"], leaf["src"], leaf["eu"], leaf["ev"], k0, g_ox, edge_mask=keep_e)
        k_mod = k0.copy()
        k_mod[in_cut] = k0[in_cut] * (1.0 - float(phi_val))
        return solve_robin_network(leaf["n"], leaf["src"], leaf["eu"], leaf["ev"], k_mod, g_ox)

    grid_rows = []
    K_by_phi: Dict[float, float] = {}
    prev_K = None
    max_power_rel_res = 0.0

    for phi in phi_grid:
        res = _solve_at_phi(float(phi))
        K_phi = float(res["K_leaf"])
        K_by_phi[float(phi)] = K_phi
        power_rel_res = float(res["power_err"]) / max(K0, 1e-30)
        max_power_rel_res = max(max_power_rel_res, power_rel_res)
        if power_rel_res > 1e-9:
            raise RuntimeError(f"[{leaf['leaf_id']}] B1 power residual exceeded 1e-9*K0 at phi={phi}: {power_rel_res:.3e}")
        if prev_K is not None and K_phi > prev_K + 1e-11 * K0:
            raise RuntimeError(f"[{leaf['leaf_id']}] B1 monotonicity violated at phi={phi}: {K_phi} > {prev_K}")
        prev_K = K_phi

        realized_loss = 1.0 - (K_phi / max(K0, 1e-30))
        lin_pred = float(phi) * (e_cut_base / max(K0, 1e-30))
        e_phi = res["edge_energy"]
        p_vein_phi = max(float(res["power_vein"]), 1e-30)
        cut_pw = float(e_phi[in_cut].sum()) if phi < 1.0 - 1e-15 else 0.0
        noncut_pw = float(e_phi[keep_e].sum())
        bb_pw = float(e_phi[bb_m].sum())
        off_bb_pw = float(e_phi[off_bb_m].sum())
        dist_flux = float(np.sum(g_ox[distal_m] * (1.0 - res["P"][distal_m])))
        dist_conn_g = float(np.sum(g_ox[distal_m & res["conn_mask"]]))
        dist_conn_frac = dist_conn_g / max(g_distal_tot, 1e-30)

        grid_rows.append({
            "attenuation_phi": float(phi),
            "K_intact": K0,
            "K_attenuated": K_phi,
            "K_over_K0": K_phi / max(K0, 1e-30),
            "total_sink_flux": K_phi,
            "realized_loss_frac": realized_loss,
            "first_order_energy_pred_loss": lin_pred,
            "realized_over_linear_ratio": (realized_loss / lin_pred) if lin_pred > 1e-18 else np.nan,
            "nonlinear_excess_loss": realized_loss - lin_pred,
            "distal_source_connected_frac": dist_conn_frac,
            "distal_sink_flux": dist_flux,
            "distal_sink_flux_rel_base": dist_flux / max(distal_flux_base, 1e-30),
            "cut_power": cut_pw,
            "noncut_power": noncut_pw,
            "noncut_edge_power_ratio": noncut_pw / p_vein_phi,
            "noncut_power_vs_base_ratio": noncut_pw / max(e_noncut_base, 1e-30),
            "backbone_power": bb_pw,
            "off_backbone_power": off_bb_pw,
            "solver_residual": float(res["power_err"]),
            "solver_residual_over_K0": power_rel_res,
        })

    # Verification assertions
    K_0_grid = K_by_phi[0.0]
    K_1_grid = K_by_phi[1.0]
    endpoint_0_rel_err = abs(K_0_grid - K0) / max(K0, 1e-30)
    if endpoint_0_rel_err > 1e-12:
        raise RuntimeError(f"[{leaf['leaf_id']}] B1 phi=0 endpoint mismatch: {endpoint_0_rel_err}")

    fd_slope_1e5 = (K_0_grid - K_by_phi[1e-5]) / 1e-5
    fd_slope_1e4 = (K_0_grid - K_by_phi[1e-4]) / 1e-4
    fd_rel_err_1e5 = abs(fd_slope_1e5 - e_cut_base) / max(e_cut_base, 1e-30) if e_cut_base > 1e-24 else 0.0
    fd_rel_err_1e4 = abs(fd_slope_1e4 - e_cut_base) / max(e_cut_base, 1e-30) if e_cut_base > 1e-24 else 0.0
    if e_cut_base > 1e-24 and fd_rel_err_1e5 > 5e-3:
        raise RuntimeError(f"[{leaf['leaf_id']}] B1 finite-diff at 1e-5 mismatch: {fd_rel_err_1e5:.3e}")

    # Exact bisection for phi_10, phi_half (phi_50), phi_90
    total_drop = K_0_grid - K_1_grid

    def _bisect_q(q_frac: float) -> Tuple[float, float]:
        if total_drop <= 1e-12 * K0:
            return float("nan"), float("nan")
        K_tgt = K_0_grid - q_frac * total_drop
        lo, hi = 0.0, 1.0
        for _ in range(bisect_iters):
            mid = 0.5 * (lo + hi)
            Km = float(_solve_at_phi(mid)["K_leaf"])
            if Km > K_tgt:
                lo = mid
            else:
                hi = mid
        phi_q = 0.5 * (lo + hi)
        K_chk = float(_solve_at_phi(phi_q)["K_leaf"])
        return phi_q, abs(K_chk - K_tgt) / max(total_drop, 1e-30)

    phi_10, err_10 = _bisect_q(0.10)
    phi_half, err_half = _bisect_q(0.50)
    phi_90, err_90 = _bisect_q(0.90)

    # Pre-cut local bypass-to-cut conductance ratios strictly from intact baseline (no post-cut solve!)
    x1, x2 = leaf["xs"][leaf["eu"]], leaf["xs"][leaf["ev"]]
    cross = ((x1 <= cx) & (x2 > cx)) | ((x2 <= cx) & (x1 > cx))
    k_cut_sum = float(k0[in_cut].sum())
    k_cross_bypass = float(k0[cross & keep_e].sum())
    k_cross_tot = float(k0[cross].sum())

    summary = {
        "n_cut_edges": int(in_cut.sum()),
        "cut_edge_ids_json": json.dumps([int(x) for x in cut_edge_ids]),
        "cut_cx_mm": float(cx),
        "cut_cy_mm": float(cy),
        "cut_r_mm": float(cut_r),
        "n_distal_nodes": int(distal_m.sum()),
        "distal_sink_share_base": g_distal_tot / max(float(g_ox.sum()), 1e-30),
        "K_0": K_0_grid,
        "K_1_edge_only": K_1_grid,
        "K_ret_edge_only_phi1": K_1_grid / max(K_0_grid, 1e-30),
        "total_loss_frac_phi1": total_drop / max(K_0_grid, 1e-30),
        "cut_energy_over_K0": e_cut_base / max(K0, 1e-30),
        "cut_energy_over_power_vein": e_cut_base / max(float(base_state["power_vein"]), 1e-30),
        "precut_k_cut_sum": k_cut_sum,
        "precut_k_cross_bypass": k_cross_bypass,
        "precut_bypass_to_cut_cond_ratio": k_cross_bypass / max(k_cut_sum, 1e-30),
        "precut_cut_band_parallel_share": k_cross_bypass / max(k_cross_tot, 1e-30) if k_cross_tot > 0 else 0.0,
        "phi_10": phi_10,
        "phi_half": phi_half,
        "phi_90": phi_90,
        "curve_width_phi90_minus_phi10": (phi_90 - phi_10) if (np.isfinite(phi_90) and np.isfinite(phi_10)) else float("nan"),
        "one_minus_phi_half": (1.0 - phi_half) if np.isfinite(phi_half) else float("nan"),
        "log10_one_minus_phi_half": float(np.log10(max(1.0 - phi_half, 1e-12))) if np.isfinite(phi_half) else float("nan"),
        "bisect_rel_err_half": err_half,
        "fd_rel_err_1e5": fd_rel_err_1e5,
        "fd_rel_err_1e4": fd_rel_err_1e4,
        "endpoint_0_rel_err": endpoint_0_rel_err,
        "max_power_rel_residual": max_power_rel_res,
        "monotonicity_verified": True,
    }
    return grid_rows, summary


def evaluate_circular_lesion(
    leaf: Dict[str, Any],
    cx: float,
    cy: float,
    nominal_area_frac: float,
    base_state: Dict[str, Any],
    mode: str = "necrotic",
) -> Dict[str, Any]:
    A_leaf = leaf["leaf_poly_area_mm2"]
    r_lesion = float(np.sqrt(nominal_area_frac * A_leaf / np.pi))
    d_bb, s_near = point_to_backbone_distance(leaf, cx, cy)
    hw_loc = local_blade_half_width_mm(leaf, cx, cy)

    if mode == "necrotic":
        keep_e = segment_circle_keep_mask(leaf["xs"], leaf["ys"], leaf["eu"], leaf["ev"], cx, cy, r_lesion)
        sink_keep = ((leaf["xs"] - cx) ** 2 + (leaf["ys"] - cy) ** 2) > (r_lesion * r_lesion)
    elif mode == "sink_only":
        keep_e = np.ones(leaf["m"], dtype=bool)
        sink_keep = ((leaf["xs"] - cx) ** 2 + (leaf["ys"] - cy) ** 2) > (r_lesion * r_lesion)
    else:
        raise ValueError(f"Unknown lesion mode: {mode}")
    sink_keep[leaf["src"]] = True

    res = solve_robin_network(
        leaf["n"], leaf["src"], leaf["eu"], leaf["ev"], base_state["k_e"], base_state["g_ox"],
        edge_mask=keep_e, active_sink_mask=sink_keep,
    )
    K0 = base_state["K_leaf"]
    Kd = res["K_leaf"]
    Kret = float(np.clip(Kd / max(K0, 1e-30), 0.0, 1.0))

    removed = ~keep_e
    bb_hit = bool(np.any(removed & leaf["bb_edge_mask"]))
    real_in = ((leaf["gx_mm"] - cx) ** 2 + (leaf["gy_mm"] - cy) ** 2) <= (r_lesion * r_lesion)
    real_area_mm2 = float(real_in.sum()) * leaf["pix_area_mm2"]
    real_area_frac = real_area_mm2 / max(A_leaf, 1e-12)
    rem_energy_frac = float(base_state["edge_energy"][removed].sum()) / max(base_state["power_vein"], 1e-30)

    return {
        "cx_mm": float(cx),
        "cy_mm": float(cy),
        "r_lesion_mm": r_lesion,
        "dist_to_backbone_mm": d_bb,
        "s_near_backbone": s_near,
        "r_over_d_true": float(r_lesion / max(d_bb, 1e-6)),
        "backbone_hit": int(bb_hit),
        "local_half_width_mm": hw_loc,
        "nominal_area_frac": float(nominal_area_frac),
        "realized_area_mm2": real_area_mm2,
        "realized_area_frac": real_area_frac,
        "n_removed_edges": int(removed.sum()),
        "removed_len_mm": float(leaf["el"][removed].sum()),
        "removed_vol_mm3": float(leaf["edge_vol_mm3"][removed].sum()),
        "removed_energy_frac": rem_energy_frac,
        "K_intact": K0,
        "K_damaged": Kd,
        "K_ret": Kret,
        "f_sup_orig": res["f_sup_orig"],
        "R_ox_over_R_vein_damaged": res["R_ox_over_R_vein_actual"],
    }


def compute_bypass_capacity_features(leaf: Dict[str, Any], base_state: Dict[str, Any], s_cut: float = 0.33) -> Dict[str, float]:
    """
    Strictly separates:
      - Pre-cut features (intact baseline + cut-plane geometry; NO post-cut circuit solve):
          cut_energy_burden, cut_energy_over_K0, nonmidrib_flow_share, cut_band_parallel_cond_ratio, top5pct_energy_share
      - Post-cut circuit surrogate features (explicitly requires separate post-cut Laplace solve):
          K_bypass_eff, bypass_eff_ratio, bypass_cond_share
    """
    cx, cy, cut_r, _ = midrib_cut_disk(leaf, s_cut, "local_caliber")
    keep_e = segment_circle_keep_mask(leaf["xs"], leaf["ys"], leaf["eu"], leaf["ev"], cx, cy, cut_r)
    removed = ~keep_e

    e_en = base_state["edge_energy"]
    p_vein = max(base_state["power_vein"], 1e-30)
    cut_energy_burden = float(e_en[removed].sum() / p_vein)
    cut_energy_over_K0 = float(e_en[removed].sum() / max(base_state["K_leaf"], 1e-30))
    nonmidrib_flow_share = float(e_en[~leaf["bb_edge_mask"]].sum() / p_vein)

    x1, x2 = leaf["xs"][leaf["eu"]], leaf["xs"][leaf["ev"]]
    cross = ((x1 <= cx) & (x2 > cx)) | ((x2 <= cx) & (x1 > cx))
    k_e = base_state["k_e"]
    k_cross_tot = float(k_e[cross].sum())
    k_cross_bypass = float(k_e[cross & keep_e].sum())
    cut_band_parallel_cond_ratio = k_cross_bypass / max(k_cross_tot, 1e-30) if k_cross_tot > 0 else 0.0

    # Post-cut two-terminal effective bypass conductance (separate circuit solve on remaining edges)
    pn = leaf["path_nodes"]
    sf = leaf["s_frac"]
    prox_nodes = pn[sf <= max(0.05, s_cut - 0.06)]
    dist_nodes = pn[sf >= min(0.95, s_cut + 0.06)]
    if len(prox_nodes) == 0:
        prox_nodes = np.array([leaf["src"]], dtype=np.int32)
    if len(dist_nodes) == 0:
        dist_nodes = np.array([pn[-1]], dtype=np.int32)

    n = leaf["n"]
    fixed_0 = np.zeros(n, dtype=bool); fixed_0[prox_nodes] = True
    fixed_1 = np.zeros(n, dtype=bool); fixed_1[dist_nodes] = True
    fixed_1[fixed_0] = False
    free = ~(fixed_0 | fixed_1)

    L = build_laplacian(n, leaf["eu"], leaf["ev"], k_e, edge_mask=keep_e)
    if free.any() and fixed_1.any():
        L_ff = L[free, :][:, free] + sparse.diags(np.full(int(free.sum()), 1e-18), format="csc")
        rhs = -L[free, :][:, fixed_1] @ np.ones(int(fixed_1.sum()), dtype=np.float64)
        P_byp = np.zeros(n, dtype=np.float64)
        P_byp[fixed_1] = 1.0
        P_byp[free] = spsolve(L_ff, rhs)
        dP_b = P_byp[leaf["eu"]] - P_byp[leaf["ev"]]
        K_bypass_eff = float(np.sum(np.where(keep_e, k_e * (dP_b * dP_b), 0.0)))
    else:
        K_bypass_eff = 0.0
    bypass_eff_ratio = K_bypass_eff / max(base_state["K_leaf"], 1e-30)
    bypass_cond_share = bypass_eff_ratio / (1.0 + bypass_eff_ratio)

    e_sorted = np.sort(e_en)[::-1]
    k_top = max(1, int(np.ceil(0.05 * len(e_sorted))))
    top5pct_energy_share = float(e_sorted[:k_top].sum() / p_vein)

    return {
        "cut_energy_burden": cut_energy_burden,
        "cut_energy_over_K0": cut_energy_over_K0,
        "nonmidrib_flow_share": nonmidrib_flow_share,
        "cut_band_parallel_cond_ratio": cut_band_parallel_cond_ratio,
        "top5pct_energy_share": top5pct_energy_share,
        "K_bypass_eff": K_bypass_eff,
        "bypass_eff_ratio": bypass_eff_ratio,
        "bypass_cond_share": bypass_cond_share,
    }


# ==============================================================================
# 5. EXPANDED GATE H2: ANALYTICAL + MULTIGRAPH CONSERVATION UNIT TESTS (V3-01)
# ==============================================================================
def run_gate_h2_unit_tests(out_json: Path | None = None) -> Dict[str, Any]:
    # 1. Exact 3-node series chain
    k1, k2, g1, g2 = 2.0, 3.0, 0.5, 1.5
    eu = np.array([0, 1], dtype=np.int32)
    ev = np.array([1, 2], dtype=np.int32)
    ke = np.array([k1, k2], dtype=np.float64)
    g_ox = np.array([0.0, g1, g2], dtype=np.float64)
    res = solve_robin_network(3, 0, eu, ev, ke, g_ox)
    K_exact = (k1 * (g1 + (k2 * g2) / (k2 + g2))) / (k1 + g1 + (k2 * g2) / (k2 + g2))
    err_series = abs(res["K_leaf"] - K_exact)
    err_power = res["power_err"]

    # 2. Asymmetric 2-branch parallel circuit + nominal eta vs realized R_ox/R_vein
    eu_p = np.array([0, 0], dtype=np.int32)
    ev_p = np.array([1, 2], dtype=np.int32)
    ke_p = np.array([4.0, 0.5], dtype=np.float64)
    w_p = np.array([0.0, 0.5, 0.5], dtype=np.float64)
    Kv0_p = compute_pure_vein_K(3, 0, eu_p, ev_p, ke_p, w_p)
    g_p = (Kv0_p / 0.5) * w_p
    res_p = solve_robin_network(3, 0, eu_p, ev_p, ke_p, g_p)
    K_par_exact = (ke_p[0] * g_p[1]) / (ke_p[0] + g_p[1]) + (ke_p[1] * g_p[2]) / (ke_p[1] + g_p[2])
    err_parallel = abs(res_p["K_leaf"] - K_par_exact)
    r_ox_vein_actual_p = res_p["R_ox_over_R_vein_actual"]

    # 3. Disconnection test
    res_cut = solve_robin_network(3, 0, eu, ev, ke, g_ox, edge_mask=np.array([True, False]))
    err_disc_K = abs(res_cut["K_leaf"] - (k1 * g1) / (k1 + g1))
    err_disc_P2 = abs(res_cut["P"][2] - 1.0)

    # 4. V3-01 MULTIGRAPH PHYSICAL CONSERVATION TESTS (equal parallel, unequal parallel, parallel+series, partial deletion!)
    outline_toy = np.array([[0, 0], [3, 0], [3, 2], [0, 2]], dtype=np.float64)

    # 4a. Equal parallel pair between nodes 0 and 1 (r = 0.1 mm each, l = 1.0 mm)
    gs_eq = validate_multigraph([0.0, 1.0], [0.0, 0.0], [0, 0], [1, 1], [100.0, 100.0], 0, outline_toy, "TOY_EQ_PAR")
    lf_eq = prepare_canonical_leaf(gs_eq)
    vol_eq_exact = 2.0 * np.pi * (0.1 ** 2) * 1.0
    k4_eq_exact = 2.0 * (0.1 ** 4) / 1.0
    k3_eq_exact = 2.0 * (0.1 ** 3) / 1.0
    g_eq = np.array([0.0, 1.0e-3], dtype=np.float64)
    r4_eq = solve_robin_network(2, 0, lf_eq["eu"], lf_eq["ev"], lf_eq["k4"], g_eq)
    r3_eq = solve_robin_network(2, 0, lf_eq["eu"], lf_eq["ev"], lf_eq["k3"], g_eq)
    K4_eq_exact = (k4_eq_exact * g_eq[1]) / (k4_eq_exact + g_eq[1])
    K3_eq_exact = (k3_eq_exact * g_eq[1]) / (k3_eq_exact + g_eq[1])
    mg_eq_vol_err = abs(lf_eq["total_vol_mm3"] - vol_eq_exact)
    mg_eq_k4_err = abs(r4_eq["K_leaf"] - K4_eq_exact)
    mg_eq_k3_err = abs(r3_eq["K_leaf"] - K3_eq_exact)
    # Also verify legacy V3 collapse distortion matches theoretical 0.7071 vol & 0.8409 k3
    lf_eq_v3 = prepare_canonical_leaf(collapse_multigraph_v3_style_for_audit(gs_eq))
    v3_collapse_vol_ratio = lf_eq_v3["total_vol_mm3"] / vol_eq_exact
    v3_collapse_k3_ratio = float(lf_eq_v3["k3"].sum()) / k3_eq_exact

    # 4b. Unequal parallel pair (r1=0.20, r2=0.10 mm, l=1.0) + series tail (r3=0.15 mm, l=2.0) + partial branch deletion!
    gs_up = validate_multigraph([0.0, 1.0, 3.0], [0.0, 0.0, 0.0], [0, 0, 1], [1, 1, 2], [200.0, 100.0, 150.0], 0, outline_toy, "TOY_UNEQ_PS")
    lf_up = prepare_canonical_leaf(gs_up)
    vol_up_exact = np.pi * (0.20 ** 2 * 1.0 + 0.10 ** 2 * 1.0 + 0.15 ** 2 * 2.0)
    g_up = np.array([0.0, 5e-4, 5e-4], dtype=np.float64)
    # Analytical parallel+series for p=4 and p=3
    def _ps_exact(p):
        kp = (0.20 ** p + 0.10 ** p) / 1.0
        ks = (0.15 ** p) / 2.0
        return (kp * (g_up[1] + (ks * g_up[2]) / (ks + g_up[2]))) / (kp + g_up[1] + (ks * g_up[2]) / (ks + g_up[2]))
    r4_up = solve_robin_network(3, 0, lf_up["eu"], lf_up["ev"], lf_up["k4"], g_up)
    r3_up = solve_robin_network(3, 0, lf_up["eu"], lf_up["ev"], lf_up["k3"], g_up)
    mg_up_vol_err = abs(lf_up["total_vol_mm3"] - vol_up_exact)
    mg_up_k4_err = abs(r4_up["K_leaf"] - _ps_exact(4.0))
    mg_up_k3_err = abs(r3_up["K_leaf"] - _ps_exact(3.0))
    # Delete ONLY thinner parallel branch (edge 1, r=0.10)
    r4_up_del = solve_robin_network(3, 0, lf_up["eu"], lf_up["ev"], lf_up["k4"], g_up, edge_mask=np.array([True, False, True]))
    kp_rem = (0.20 ** 4) / 1.0
    ks_rem = (0.15 ** 4) / 2.0
    K4_del_exact = (kp_rem * (g_up[1] + (ks_rem * g_up[2]) / (ks_rem + g_up[2]))) / (kp_rem + g_up[1] + (ks_rem * g_up[2]) / (ks_rem + g_up[2]))
    mg_partial_del_err = abs(r4_up_del["K_leaf"] - K4_del_exact)
    # Verify original cut radius uses max original backbone radius (0.20 mm), NOT collapsed (0.20^4+0.10^4)^(1/4)=0.2030 mm!
    _, _, cut_r_up, _ = midrib_cut_disk(lf_up, s_frac_target=0.33, cut_radius_mode="local_caliber")
    cut_r_expected = max(1.8 * 0.20, 0.75)
    mg_cut_r_err = abs(cut_r_up - cut_r_expected)

    # 5. 5x5 weighted grid: 50 random edge deletions + distinct operator check
    rng = np.random.default_rng(7)
    N = 5
    u_l, v_l = [], []
    for r in range(N):
        for c in range(N):
            idx = r * N + c
            if c + 1 < N:
                u_l.append(idx); v_l.append(idx + 1)
            if r + 1 < N:
                u_l.append(idx); v_l.append(idx + N)
    eu_g, ev_g = np.array(u_l, dtype=np.int32), np.array(v_l, dtype=np.int32)
    ke_g = rng.uniform(0.2, 5.0, len(eu_g))
    w_g = rng.uniform(0.5, 2.0, N * N); w_g[0] = 0.0; w_g /= w_g.sum()
    Kv0_g = compute_pure_vein_K(N * N, 0, eu_g, ev_g, ke_g, w_g)
    g_g = (Kv0_g / 0.5) * w_g
    K0_g = solve_robin_network(N * N, 0, eu_g, ev_g, ke_g, g_g)["K_leaf"]
    krs = [solve_robin_network(N * N, 0, eu_g, ev_g, ke_g, g_g, edge_mask=(rng.random(len(eu_g)) > rng.uniform(0.05, 0.70)))["K_leaf"] / K0_g for _ in range(50)]
    min_kr, max_kr = float(min(krs)), float(max(krs))

    center = 12
    e_cut_center = (eu_g != center) & (ev_g != center)
    s_cut_center = np.ones(N * N, dtype=bool); s_cut_center[center] = False
    K_nec = solve_robin_network(N * N, 0, eu_g, ev_g, ke_g, g_g, edge_mask=e_cut_center, active_sink_mask=s_cut_center)["K_leaf"] / K0_g
    K_sink_only = solve_robin_network(N * N, 0, eu_g, ev_g, ke_g, g_g, edge_mask=None, active_sink_mask=s_cut_center)["K_leaf"] / K0_g
    e_single = np.ones(len(eu_g), dtype=bool); e_single[0] = False
    K_edge_only = solve_robin_network(N * N, 0, eu_g, ev_g, ke_g, g_g, edge_mask=e_single, active_sink_mask=None)["K_leaf"] / K0_g
    distinct_ops_ok = (abs(K_nec - K_sink_only) > 1e-4) and (abs(K_nec - K_edge_only) > 1e-4)

    # 6. Fixed-boundary (zero-sink on inserted nodes) degree-2 subdivision invariance test
    eu_t = np.array([0, 1, 0], dtype=np.int32)
    ev_t = np.array([1, 2, 2], dtype=np.int32)
    ke_t = np.array([2.0, 1.5, 1.0], dtype=np.float64)
    g_t = np.array([0.0, 0.8, 1.2], dtype=np.float64)
    res_t0 = solve_robin_network(3, 0, eu_t, ev_t, ke_t, g_t)
    eu_ts = np.array([0, 1, 0, 3, 4, 5, 6], dtype=np.int32)
    ev_ts = np.array([1, 2, 3, 4, 5, 6, 2], dtype=np.int32)
    ke_ts = np.array([2.0, 1.5, 5.0, 5.0, 5.0, 5.0, 5.0], dtype=np.float64)
    g_ts = np.array([0.0, 0.8, 1.2, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    res_t1 = solve_robin_network(7, 0, eu_ts, ev_ts, ke_ts, g_ts)
    subdiv_K_err = abs(res_t0["K_leaf"] - res_t1["K_leaf"])
    subdiv_path_energy_err = abs(float(res_t0["edge_energy"][2]) - float(res_t1["edge_energy"][2:].sum()))

    # 7. Invalid-input rejection tests
    rejected_invalid = 0
    for bad_case in [
        lambda: validate_multigraph([0, 1], [0, 0], [0], [1], [-5.0], 0, outline_toy),
        lambda: validate_multigraph([0, np.nan], [0, 0], [0], [1], [50.0], 0, outline_toy),
        lambda: validate_multigraph([0, 1], [0, 0], [0], [0], [50.0], 0, outline_toy),
        lambda: validate_multigraph([0, 1], [0, 0], [0], [1], [50.0], 9, outline_toy),
    ]:
        try:
            bad_case()
        except ValueError:
            rejected_invalid += 1

    assert err_series < 1e-12 and err_power < 1e-12 and err_parallel < 1e-12
    assert err_disc_K < 1e-12 and err_disc_P2 < 1e-12
    assert mg_eq_vol_err < 1e-14 and mg_eq_k4_err < 1e-14 and mg_eq_k3_err < 1e-14
    assert mg_up_vol_err < 1e-14 and mg_up_k4_err < 1e-14 and mg_up_k3_err < 1e-14
    assert mg_partial_del_err < 1e-14 and mg_cut_r_err < 1e-14
    assert lf_eq["beta1_multigraph"] == 1 and lf_eq["beta1_simple"] == 0
    assert min_kr >= -1e-12 and max_kr <= 1.0 + 1e-12
    assert distinct_ops_ok and subdiv_K_err < 1e-12 and subdiv_path_energy_err < 1e-12
    assert rejected_invalid == 4

    out = {
        "gate": "H2_MULTIGRAPH_ROBIN_UNIT_TESTS",
        "series_analytical_err": err_series,
        "parallel_analytical_err": err_parallel,
        "power_identity_err": err_power,
        "disconnection_K_err": err_disc_K,
        "disconnection_P_err": err_disc_P2,
        "asymmetric_parallel_eta_nom": 0.5,
        "asymmetric_parallel_R_ox_over_R_vein_actual": round(r_ox_vein_actual_p, 6),
        "multigraph_equal_pair_vol_err": mg_eq_vol_err,
        "multigraph_equal_pair_K4_err": mg_eq_k4_err,
        "multigraph_equal_pair_K3_err": mg_eq_k3_err,
        "multigraph_equal_pair_beta1_mg_vs_simple": [lf_eq["beta1_multigraph"], lf_eq["beta1_simple"]],
        "legacy_v3_collapse_vol_ratio_toy": round(v3_collapse_vol_ratio, 6),
        "legacy_v3_collapse_k3_ratio_toy": round(v3_collapse_k3_ratio, 6),
        "multigraph_unequal_ps_vol_err": mg_up_vol_err,
        "multigraph_unequal_ps_K4_err": mg_up_k4_err,
        "multigraph_unequal_ps_K3_err": mg_up_k3_err,
        "multigraph_partial_branch_del_err": mg_partial_del_err,
        "multigraph_cut_radius_err": mg_cut_r_err,
        "rayleigh_50_random_deletions_min_Kret": round(min_kr, 6),
        "rayleigh_50_random_deletions_max_Kret": round(max_kr, 6),
        "distinct_operators_K_necrotic": round(K_nec, 6),
        "distinct_operators_K_sink_only": round(K_sink_only, 6),
        "distinct_operators_K_edge_only": round(K_edge_only, 6),
        "distinct_operators_verified": distinct_ops_ok,
        "subdivision_fixed_boundary_scope": "Zero sink on inserted degree-2 nodes; does not claim Voronoi re-partition invariance",
        "subdivision_K_err": subdiv_K_err,
        "subdivision_physical_path_energy_err": subdiv_path_energy_err,
        "subdivision_beta1_over_E_before": round(1.0 / 3.0, 6),
        "subdivision_beta1_over_E_after": round(1.0 / 7.0, 6),
        "invalid_input_cases_rejected": rejected_invalid,
        "status": "EXECUTED_PASS",
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    out_p = Path(__file__).resolve().parent.parent / "data" / "hydraulics" / "gate_h2_unit_tests.json"
    res = run_gate_h2_unit_tests(out_p)
    print("GATE H2 MULTIGRAPH PASSED:", json.dumps(res, indent=2))

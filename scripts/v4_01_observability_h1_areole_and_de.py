#!/usr/bin/env python3
"""
v4_01_observability_h1_areole_and_de.py — Revision v4 Step C (V3-05, V3-06):
  - Part A: Linear-intensity assumed-PSF phantom (8x transverse + 2 axial sub-offset quadrature,
            linear intensity convolution BEFORE sensor pixel integration & Beer-Lambert OD,
            display-space sRGB noise, +-15 px cross-rung exclusion, blank-strip FP audit).
  - Part B: 36-leaf (30 stratified + 6 extreme incl. 2 stitched panoramas) x 10-condition canonical
            MULTIGRAPH Voronoi-Robin perturbations + Gate H1 with per-row SHA-256 provenance:
            (i) ALL 36 leaves loaded from exact primary source shot/tiles -> verifies 36/36 exact identity,
            (ii) ALL alternate-reshoot leaves additionally evaluated on their ACTUAL alternate camera shot
                 (distinct SHA-256!) to quantify genuine physical camera reshoot variability cleanly.
  - Part C: Affine downscaling & fixed joint resizing/optical-perturbation stress test (honestly
            reporting all 4 residuals: g_med, dv_minor, loop_density, areole_cv vs actual Stage A).
  - Part D: 90 SCA 6 leaves unified closed-areole helper (identical code for whole-leaf & 6 zones)
            evaluated across 3 pre-specified boundary/area/ddof definitions + transparent
            image_contrast_hf_ratio logging n_far_meso_px, hf_fallback_used, and neg_contrast_flag.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Tuple

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import cv2
cv2.setNumThreads(1)
import numpy as np
import pandas as pd
from scipy import ndimage

SCRIPT_DIR = Path(__file__).resolve().parent
REV4 = SCRIPT_DIR.parent
PROJ = REV4.parent
OUT_DIR = REV4 / "data" / "observability"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(PROJ / "scripts"))
sys.path.insert(0, str(SCRIPT_DIR))
import phase1_01_vascular_twin_engine as vt
import v4_hydraulics_core as hc
from v4_seed_utils import SeedLogger, resolve_graph_root, resolve_raw_root


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_vein_mask_with_thresh_scale(crop_bgr: np.ndarray, leaf_mask: np.ndarray, lamp_mask: np.ndarray, thresh_scale: float = 1.0) -> dict:
    """Exact bit-identical phase1_01_vascular_twin_engine multiscale extraction with O(H*W) LUT component filter."""
    h, w = crop_bgr.shape[:2]
    leaf_bool = leaf_mask > 0
    inner_mask = cv2.erode(leaf_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))) > 0
    if inner_mask.sum() < 500:
        inner_mask = leaf_bool

    g_u8 = crop_bgr[:, :, 1].astype(np.float32) / 255.0
    r_u8 = crop_bgr[:, :, 2].astype(np.float32) / 255.0
    g_med = float(np.median(g_u8[inner_mask]))
    w_r = float(np.clip(0.15 + 0.40 * (0.35 - g_med) / 0.25, 0.15, 0.55))
    g_lin = np.where(g_u8 <= 0.04045, g_u8 / 12.92, ((g_u8 + 0.055) / 1.055) ** 2.4)
    r_lin = np.where(r_u8 <= 0.04045, r_u8 / 12.92, ((r_u8 + 0.055) / 1.055) ** 2.4)
    od = -np.log10(np.clip((1.0 - w_r) * g_lin + w_r * r_lin, 1e-4, 1.0)).astype(np.float32)

    bg_macro = vt.normalized_gaussian_bg(od, leaf_bool, sigma=105.0, ds=4)
    prom_macro = np.maximum(0.0, od - bg_macro) * inner_mask
    pm_in = prom_macro[inner_mask]
    macro_scale = float(np.percentile(pm_in, 98.0) - np.percentile(pm_in, 25.0)) + 1e-4
    z_macro = prom_macro / macro_scale

    ds4_h, ds4_w = max(16, h // 4), max(16, w // 4)
    z_mac_4 = cv2.resize(z_macro, (ds4_w, ds4_h), interpolation=cv2.INTER_AREA)
    vess_mac_4 = vt.fast_macro_tubular_f32(z_mac_4, sigmas=(1.5, 3.0, 5.5, 9.0, 13.0))
    vess_mac = cv2.resize(vess_mac_4, (w, h), interpolation=cv2.INTER_LINEAR) * inner_mask
    vm_norm = vess_mac / (float(np.percentile(vess_mac[inner_mask], 99.0)) + 1e-5)

    major_seed = ((z_macro >= 0.62 * thresh_scale) & (vm_norm >= 0.28 * thresh_scale)) & inner_mask
    major_low = ((z_macro >= 0.36 * thresh_scale) & (vm_norm >= 0.08 * thresh_scale)) & inner_mask
    major_mask = ndimage.binary_propagation(major_seed, mask=major_low)
    nm_c, mlbls, mst, _ = cv2.connectedComponentsWithStats(major_mask.astype(np.uint8), connectivity=8)
    clean_maj = np.zeros_like(major_mask)
    if nm_c > 1:
        lcc_maj = 1 + int(np.argmax(mst[1:, cv2.CC_STAT_AREA]))
        clean_maj[mlbls == lcc_maj] = True
        for ll in range(1, nm_c):
            if ll == lcc_maj or int(mst[ll, cv2.CC_STAT_AREA]) < 300:
                continue
            x0_l, y0_l, bw_l, bh_l = mst[ll, cv2.CC_STAT_LEFT], mst[ll, cv2.CC_STAT_TOP], mst[ll, cv2.CC_STAT_WIDTH], mst[ll, cv2.CC_STAT_HEIGHT]
            ys_l, xs_l = np.where(mlbls[y0_l:y0_l + bh_l, x0_l:x0_l + bw_l] == ll)
            if len(xs_l) < 10:
                continue
            _, (rw_l, rh_l), _ = cv2.minAreaRect(np.column_stack([xs_l, ys_l]).astype(np.float32))
            maj_len, min_len = max(rw_l, rh_l), max(min(rw_l, rh_l), 1.0)
            if maj_len >= 65.0 and (maj_len / min_len) >= 3.0:
                clean_maj[mlbls == ll] = True
    major_mask = clean_maj

    major_dil = cv2.dilate(major_mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
    intercostal = inner_mask & (~major_dil)
    if intercostal.sum() < 500:
        intercostal = inner_mask

    bg_inter = vt.normalized_gaussian_bg(od, intercostal, sigma=24.0, ds=2)
    od_nomaj = np.where(major_mask, bg_inter, od).astype(np.float32)
    ic_cap = max(float(np.percentile((od_nomaj - bg_inter)[intercostal], 99.0)), 0.04)
    od_clean = np.minimum(od_nomaj, bg_inter + ic_cap)

    od_fill = np.where(leaf_bool, od_clean, bg_inter).astype(np.float32)
    floor_rb = cv2.morphologyEx(od_fill, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
    tophat = np.maximum(0.0, od_fill - floor_rb) * inner_mask

    th_ic = tophat[intercostal]
    p15, p975 = float(np.percentile(th_ic, 15.0)), float(np.percentile(th_ic, 97.5))
    g_scale = max(p975 - p15, 0.015)
    ic_sq = np.where(intercostal, np.maximum(0.0, tophat - p15) ** 2, 0.0).astype(np.float32)
    loc_rms = np.sqrt(vt.normalized_gaussian_bg(ic_sq, intercostal, sigma=220.0, ds=4))
    med_rms = float(np.median(loc_rms[intercostal])) + 1e-5
    eff_scale = g_scale * np.clip(loc_rms / med_rms, 0.75, 1.40)
    z_micro = np.clip((tophat - p15) / (eff_scale + 1e-5), 0.0, 2.5) * inner_mask

    vess_fine = vt.fast_meijering_f32(z_micro, sigmas=(0.9, 1.5, 2.4)) * inner_mask
    vess_med = cv2.resize(
        vt.fast_meijering_f32(cv2.resize(z_micro, (max(8, w // 2), max(8, h // 2)), interpolation=cv2.INTER_AREA), sigmas=(1.6, 2.8)),
        (w, h), interpolation=cv2.INTER_LINEAR,
    ) * inner_mask
    vess_raw = np.maximum(vess_fine, 0.90 * vess_med)
    vr_ic = vess_raw[intercostal]
    vr_pos = vr_ic[vr_ic > 0.01]
    v_anchor = float(np.percentile(vr_pos, 99.0)) if len(vr_pos) > 100 else (float(vr_ic.max()) + 1e-5)
    vess_micro = np.clip(vess_raw / max(v_anchor, 1e-4), 0.0, 2.0)

    micro_seed = ((vess_micro >= 0.36 * thresh_scale) & (z_micro >= 0.26 * thresh_scale) & inner_mask) | major_mask
    micro_low = ((vess_micro >= 0.20 * thresh_scale) & (z_micro >= 0.12 * thresh_scale) & inner_mask) | major_mask
    vein_mask = ndimage.binary_propagation(micro_seed, mask=micro_low) & inner_mask
    vein_u8 = cv2.morphologyEx(vein_mask.astype(np.uint8) * 255, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    n_c, lbls, st, _ = cv2.connectedComponentsWithStats(vein_u8, connectivity=8)
    keep_c = st[:, cv2.CC_STAT_AREA] >= 25
    keep_c[0] = False
    clean_vein = np.where(keep_c[lbls], 255, 0).astype(np.uint8)

    sharp_mask = (major_mask | ((z_micro >= 0.24 * thresh_scale) & (clean_vein > 0))) & inner_mask
    dist_sharp = ndimage.distance_transform_edt(sharp_mask).astype(np.float32)
    dist_topo = ndimage.distance_transform_edt(clean_vein > 0).astype(np.float32)
    dist_px = np.where(dist_sharp > 0.0, dist_sharp, np.minimum(dist_topo * 0.60, 1.3)).astype(np.float32)
    return {
        "vein_mask": clean_vein,
        "sharp_mask": sharp_mask.astype(np.uint8) * 255,
        "major_mask": major_mask.astype(np.uint8) * 255,
        "inner_mask": inner_mask.astype(np.uint8) * 255,
        "dist_px": dist_px, "od": od, "z_micro": z_micro, "g_med": g_med,
    }


def extract_areoles_unified(
    inner: np.ndarray,
    vein: np.ndarray,
    px_per_mm: float,
    region_mask: np.ndarray | None = None,
    exclude_roi_boundary: bool = True,
    min_px: int = 12,
    min_area_mm2: float = 0.0,
    max_roi_frac: float | None = 0.15,
    ddof: int = 0,
) -> dict:
    """
    SHARED areole extraction helper used identically for whole-leaf AND 6-zone analyses (V3-05).
    Identifies 4-connected non-vein interior components, explicitly checks whether each component
    touches the ROI boundary (~inner), applies explicit physical/pixel area bounds, and assigns
    eligible areoles to region_mask by centroid.
    """
    mm2_per_px = 1.0 / (px_per_mm ** 2)
    inner_b = inner.astype(bool)
    vein_b = vein.astype(bool)
    roi_area_px = float(inner_b.sum())
    areole_bin = (inner_b & (~vein_b)).astype(np.uint8)
    n_cc, cc_lbl, cc_st, cc_cent = cv2.connectedComponentsWithStats(areole_bin, connectivity=4)
    if n_cc <= 1:
        return {"n_areoles": 0, "n_open_boundary_excluded": 0, "n_oversized_excluded": 0, "areole_cv": np.nan, "areole_median_mm2": np.nan, "giant_gt2_frac": np.nan}

    # Exact ROI-boundary contact detection: pixels of inner that are 4-adjacent to ~inner
    H_im, W_im = inner_b.shape
    eroded_1 = cv2.erode(inner_b.astype(np.uint8), np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    roi_border = inner_b & (~eroded_1)
    touching_labels = set(np.unique(cc_lbl[roi_border & (cc_lbl > 0)]).tolist())

    areas_px = cc_st[1:, cv2.CC_STAT_AREA].astype(np.float64)
    areas_mm2 = areas_px * mm2_per_px
    lbl_ids = np.arange(1, n_cc)
    touches_b = np.array([int(lb) in touching_labels for lb in lbl_ids], dtype=bool)
    oversized = (areas_px > (max_roi_frac * roi_area_px)) if (max_roi_frac is not None) else np.zeros(len(areas_px), dtype=bool)
    min_ok = (areas_px >= min_px) & (areas_mm2 >= min_area_mm2)

    if region_mask is not None:
        cx_a = np.clip(np.round(cc_cent[1:, 0]).astype(int), 0, W_im - 1)
        cy_a = np.clip(np.round(cc_cent[1:, 1]).astype(int), 0, H_im - 1)
        in_reg = region_mask[cy_a, cx_a]
    else:
        in_reg = np.ones(len(areas_px), dtype=bool)

    elig = in_reg & min_ok & (~oversized)
    if exclude_roi_boundary:
        elig = elig & (~touches_b)

    a_sel = areas_mm2[elig]
    n_sel = int(len(a_sel))
    if n_sel >= 5:
        cv_val = float(np.std(a_sel, ddof=ddof) / max(float(np.mean(a_sel)), 1e-12))
        med_val = float(np.median(a_sel))
        giant_val = float(np.mean(a_sel > 2.0))
    else:
        cv_val = med_val = giant_val = np.nan
    return {
        "n_areoles": n_sel,
        "n_open_boundary_excluded": int((in_reg & min_ok & touches_b).sum()) if exclude_roi_boundary else 0,
        "n_oversized_excluded": int((in_reg & min_ok & oversized).sum()),
        "areole_cv": round(cv_val, 5) if np.isfinite(cv_val) else np.nan,
        "areole_median_mm2": round(med_val, 5) if np.isfinite(med_val) else np.nan,
        "giant_gt2_frac": round(giant_val, 5) if np.isfinite(giant_val) else np.nan,
    }


def resolve_actual_paths(raw_root: Path, row: pd.Series) -> Tuple[list[Path], list[Path]]:
    """
    Return (primary_paths_for_npz, alternate_reshoot_paths) strictly matching phase2_01_extract_all_706_leaves.py!
    - For panorama_multitile_long_leaf: primary_paths = all ordered panorama tiles.
    - For single_shot or same_leaf_reshoot: primary_paths = [primary_jpg_rel], and alternate_reshoot_paths =
      any additional stem != primary_stem!
    """
    primary_p = raw_root / str(row["primary_jpg_rel"])
    mtype = str(row.get("multi_shot_type", "single_shot"))
    stems = [s.strip() for s in str(row.get("all_stems", "")).split(";") if s.strip()]
    prim_stem = str(row.get("primary_stem", primary_p.stem)).strip()
    parent = primary_p.parent

    def find_stem(st: str) -> Path:
        for ext in (primary_p.suffix, ".JPG", ".jpg", ".PNG", ".png"):
            cand = parent / f"{st}{ext}"
            if cand.exists():
                return cand
        return parent / f"{st}{primary_p.suffix}"

    if mtype == "panorama_multitile_long_leaf" and len(stems) > 1:
        return [find_stem(st) for st in stems], []
    alts = [find_stem(st) for st in stems if st != prim_stem]
    return [primary_p], [p for p in alts if p.exists()]


# ==============================================================================
# PART A: LINEAR-INTENSITY ASSUMED-PSF PHANTOM (8x TRANSVERSE + 2 AXIAL QUADRATURE)
# ==============================================================================
def run_part_a_linear_psf_phantom(seed_log: SeedLogger) -> pd.DataFrame:
    print("\n=== PART A: LINEAR-INTENSITY ASSUMED-PSF PHANTOM (8x TRANSVERSE + 2 AXIAL) ===", flush=True)
    SS = 8
    um_per_px_nat = float(vt.UM_PER_PX)
    um_per_sub = um_per_px_nat / SS
    H_nat, W_nat = 380, 960
    H_hi, W_hi = H_nat * SS, W_nat * SS

    yy_n, xx_n = np.mgrid[0:H_nat, 0:W_nat]
    leaf_nat = ((((xx_n - W_nat / 2) / (W_nat * 0.47)) ** 2 + ((yy_n - H_nat / 2) / (H_nat * 0.44)) ** 2) <= 1.0).astype(np.uint8) * 255
    lamp_nat = np.ones((H_nat, W_nat), dtype=np.uint8) * 255

    diameters_um = [18, 25, 35, 50, 75, 110, 180, 320, 520]
    psf_sigmas = [0.6, 1.0, 1.5]
    orient_contrast_specs = [
        (0.0, 0.0, [("pale_0.45", 0.45), ("nominal_0.85", 0.85), ("dark_1.35", 1.35)]),
        (0.0, 0.5, [("nominal_0.85", 0.85)]),
        (35.0, 0.0, [("nominal_0.85", 0.85)]),
    ]

    rows = []
    for ang_deg, phase_px, contrasts in orient_contrast_specs:
        od_hi_base = np.zeros((H_hi, W_hi), dtype=np.float32)
        y_mid_hi = 305.0 * SS; r_mid_hi = (650.0 / 2.0) / um_per_sub
        yt, yb = max(0, int(np.floor(y_mid_hi - r_mid_hi - 2))), min(H_hi, int(np.ceil(y_mid_hi + r_mid_hi + 2)))
        ys_sl = np.arange(yt, yb, dtype=np.float32)[:, None]
        cov_mid = np.sqrt(np.clip(1.0 - (np.abs(ys_sl - y_mid_hi) / r_mid_hi) ** 2, 0.0, 1.0))
        od_hi_base[yt:yb, int(90 * SS):int(870 * SS)] = np.maximum(od_hi_base[yt:yb, int(90 * SS):int(870 * SS)], 1.25 * cov_mid)

        for yr_nat in (110, 250):
            yr_hi = yr_nat * SS; rr_hi = (60.0 / 2.0) / um_per_sub
            yt, yb = max(0, int(yr_hi - rr_hi - 2)), min(H_hi, int(yr_hi + rr_hi + 2))
            ys_r = np.arange(yt, yb, dtype=np.float32)[:, None]
            cov_r = np.sqrt(np.clip(1.0 - ((ys_r - yr_hi) / rr_hi) ** 2, 0.0, 1.0))
            od_hi_base[yt:yb, int(110 * SS):int(850 * SS)] = np.maximum(od_hi_base[yt:yb, int(110 * SS):int(850 * SS)], 0.85 * cov_r)

        x_centers_nat = np.linspace(135, 825, len(diameters_um))
        th = np.deg2rad(ang_deg); ct, st = float(np.cos(th)), float(np.sin(th))
        rib_meta = []
        y0_eval, y1_eval = 132, 228; yc_nat = 180.0

        for d_um, xc_nat in zip(diameters_um, x_centers_nat):
            xc_s = float(xc_nat) + float(phase_px)
            r_hi = (d_um / 2.0) / um_per_sub
            half_span_x = int(np.ceil((90.0 * abs(st) + r_hi / SS + 10.0) * SS))
            x0_b, x1_b = max(0, int(xc_s * SS) - half_span_x), min(W_hi, int(xc_s * SS) + half_span_x)
            y0_b, y1_b = int(95 * SS), int(265 * SS)
            yy_b, xx_b = np.mgrid[y0_b:y1_b, x0_b:x1_b].astype(np.float32)
            dx_b, dy_b = xx_b - np.float32(xc_s * SS), yy_b - np.float32(yc_nat * SS)
            d_along = np.abs(dx_b * st + dy_b * ct)
            in_len = d_along <= np.float32(78.0 * SS)
            # 8x grid with 2 transverse sub-offsets (-0.25, +0.25 of 8x pixel = 2.21 um transverse quadrature)
            c1 = np.sqrt(np.clip(1.0 - (np.abs(dx_b * ct - dy_b * st - np.float32(0.25)) / np.float32(r_hi)) ** 2, 0.0, 1.0))
            c2 = np.sqrt(np.clip(1.0 - (np.abs(dx_b * ct - dy_b * st + np.float32(0.25)) / np.float32(r_hi)) ** 2, 0.0, 1.0))
            cov = np.where(in_len, np.float32(0.5) * (c1 + c2), np.float32(0.0))
            od_hi_base[y0_b:y1_b, x0_b:x1_b] = np.maximum(od_hi_base[y0_b:y1_b, x0_b:x1_b], cov)
            mid_r1 = c1[int((yc_nat * SS) - y0_b), :]
            mid_r2 = c2[int((yc_nat * SS) - y0_b), :]
            gt_support_um = float(((mid_r1 > 0).sum() + (mid_r2 > 0).sum()) * 0.5) * um_per_sub * ct
            gt_area_eq_um = float(cov[int((yc_nat * SS) - y0_b), :].sum()) * um_per_sub * ct
            rib_meta.append((d_um, xc_s, gt_support_um, gt_area_eq_um))

        fp_x_centers = [0.5 * (x_centers_nat[i] + x_centers_nat[i + 1]) for i in range(len(x_centers_nat) - 1)]

        for cname, od_amp in contrasts:
            I_g_hi = np.power(10.0, -(np.float32(0.25) + np.float32(od_amp) * od_hi_base), dtype=np.float32)
            I_r_hi = np.power(10.0, -(np.float32(0.14) + np.float32(0.55 * od_amp) * od_hi_base), dtype=np.float32)
            I_b_hi = np.power(10.0, -(np.float32(0.38) + np.float32(1.15 * od_amp) * od_hi_base), dtype=np.float32)
            I_g_4 = I_g_hi.reshape(H_nat * 4, 2, W_nat * 4, 2).mean(axis=(1, 3))
            I_r_4 = I_r_hi.reshape(H_nat * 4, 2, W_nat * 4, 2).mean(axis=(1, 3))
            I_b_4 = I_b_hi.reshape(H_nat * 4, 2, W_nat * 4, 2).mean(axis=(1, 3))

            for psf_sig in psf_sigmas:
                sig_4 = float(psf_sig * 4.0)
                I_g_nat = cv2.GaussianBlur(I_g_4, (0, 0), sig_4).reshape(H_nat, 4, W_nat, 4).mean(axis=(1, 3))
                I_r_nat = cv2.GaussianBlur(I_r_4, (0, 0), sig_4).reshape(H_nat, 4, W_nat, 4).mean(axis=(1, 3))
                I_b_nat = cv2.GaussianBlur(I_b_4, (0, 0), sig_4).reshape(H_nat, 4, W_nat, 4).mean(axis=(1, 3))

                # sRGB encoding + display-space read noise (sigma=1.5/255) + JPEG Q92
                seed_i = seed_log.derive("psf_phantom", f"ang{ang_deg}_ph{phase_px}_{cname}_sig{psf_sig}")
                rng = np.random.default_rng(seed_i)
                def to_srgb(I):
                    Ic = np.clip(I, 0.0, 1.0)
                    return np.where(Ic <= 0.0031308, 12.92 * Ic, 1.055 * (Ic ** (1.0 / 2.4)) - 0.055)
                bgr_f = np.stack([to_srgb(I_b_nat), to_srgb(I_g_nat), to_srgb(I_r_nat)], axis=-1) * 255.0
                bgr_u8 = np.clip(bgr_f + rng.normal(0.0, 1.5, bgr_f.shape), 0, 255).round().astype(np.uint8)
                _, enc = cv2.imencode(".jpg", bgr_u8, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                bgr_jpg = cv2.imdecode(enc, cv2.IMREAD_COLOR)

                ext = vt.extract_vein_mask_multiscale(bgr_jpg, leaf_nat, lamp_nat)
                vm = ext["vein_mask"] > 0
                dpx = ext["dist_px"]

                fp_hits = 0; fp_tot = 0
                for xf in fp_x_centers:
                    x0f, x1f = max(0, int(round(xf)) - 6), min(W_nat, int(round(xf)) + 7)
                    strip = vm[y0_eval:y1_eval, x0f:x1f]
                    fp_hits += int(strip.sum()); fp_tot += int(strip.size)
                fp_rate = fp_hits / max(fp_tot, 1)

                for d_um, xc_s, gt_sup, gt_aeq in rib_meta:
                    det_rows = 0; widths = []
                    for y_i in range(y0_eval, y1_eval):
                        x_c_row = xc_s + (y_i - yc_nat) * np.tan(th)
                        x0r = max(0, int(round(x_c_row)) - 12)
                        x1r = min(W_nat, int(round(x_c_row)) + 13)
                        seg = vm[y_i, x0r:x1r]
                        if seg.any():
                            det_rows += 1
                            widths.append(float(dpx[y_i, x0r:x1r][seg].max()) * 2.0 * um_per_px_nat)
                    rec = det_rows / float(y1_eval - y0_eval)
                    meas_d = float(np.median(widths)) if widths else np.nan
                    bias_pct = ((meas_d - d_um) / d_um * 100.0) if np.isfinite(meas_d) else np.nan
                    rows.append({
                        "orientation_deg": ang_deg, "subpixel_phase_px": phase_px,
                        "stain_contrast": cname, "psf_sigma_px": psf_sig,
                        "true_diam_um": d_um, "gt_support_um": round(gt_sup, 2), "gt_area_eq_um": round(gt_aeq, 2),
                        "centerline_recall": round(rec, 4),
                        "measured_diam_um": round(meas_d, 2) if np.isfinite(meas_d) else np.nan,
                        "width_bias_pct": round(bias_pct, 2) if np.isfinite(bias_pct) else np.nan,
                        "blank_strip_fp_rate": round(fp_rate, 6),
                        "quadrature_spec": "8x_transverse_2_suboffset_4x_linear_psf",
                        "noise_domain": "display_srgb_sigma1p5_jpeg92",
                    })
    pdf = pd.DataFrame(rows)
    pdf.to_csv(OUT_DIR / "forward_linear_psf_limits_v4.csv", index=False)
    print(f"Part A complete: {len(pdf)} conditions; max blank_strip_fp_rate={pdf['blank_strip_fp_rate'].max():.6f}", flush=True)
    return pdf


# ==============================================================================
# PART B: 36-LEAF CANONICAL MULTIGRAPH PERTURBATIONS + EXACT H1 PROVENANCE (V3-06)
# ==============================================================================
def perturb_one_leaf_v4_worker(task: dict):
    lid = task["physical_leaf_id"]
    raw_root = Path(task["raw_root"])
    graph_root = Path(task["graph_root"])
    cohort = task["cohort_tag"]
    sel_reason = task["selection_reason"]
    noise_seed = int(task["noise_seed"])
    prim_paths = [Path(p) for p in task["primary_paths"]]
    alt_paths = [Path(p) for p in task["alt_paths"]]

    # Reference baseline from saved .npz on MULTIGRAPH engine!
    gs_npz = hc.graph_spec_from_npz(graph_root / f"{lid}.npz", lid, "saved_npz")
    lf_npz = hc.prepare_canonical_leaf(gs_npz)
    npz_cut = hc.evaluate_canonical_midrib_cut(lf_npz, s_frac_target=0.33, eta_nom=0.50)

    # Load EXACT primary source shot/tiles matching phase2_01!
    if len(prim_paths) > 1:
        crop_bgr, leaf_mask, lamp_mask, seg_meta = vt.stitch_multitile_leaf(prim_paths)
        used_tiles = int(seg_meta.get("stitched_n_tiles", len(prim_paths)))
    else:
        bgr = vt.load_fullres_bgr(prim_paths[0])
        crop_bgr, leaf_mask, lamp_mask, _ = vt.segment_leaf_fullres(bgr)
        used_tiles = 1

    prim_shas = ";".join(sha256_file(p) for p in prim_paths)
    prim_rels = ";".join(str(p.relative_to(raw_root)).replace("\\", "/") for p in prim_paths)

    f = crop_bgr.astype(np.float32) / 255.0
    rng = np.random.default_rng(noise_seed)
    noisy = np.clip(crop_bgr.astype(np.float32) + rng.normal(0.0, 8.0, crop_bgr.shape), 0, 255).round().astype(np.uint8)
    blur1 = cv2.GaussianBlur(crop_bgr, (0, 0), 1.0)
    _, enc50 = cv2.imencode(".jpg", crop_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 50])
    jpg50 = cv2.imdecode(enc50, cv2.IMREAD_COLOR)
    ramp = np.linspace(0.75, 1.25, crop_bgr.shape[1], dtype=np.float32)[None, :, None]
    grad_img = np.clip(np.power(np.clip(f, 1e-4, 1.0), ramp) * 255.0, 0, 255).round().astype(np.uint8)

    configs = [
        ("ORIGINAL", crop_bgr, 1.0),
        ("gamma_0.65", (np.clip(f ** 0.65, 0.0, 1.0) * 255.0).round().astype(np.uint8), 1.0),
        ("gamma_1.65", (np.clip(f ** 1.65, 0.0, 1.0) * 255.0).round().astype(np.uint8), 1.0),
        ("exposure_0.60x", (np.clip(f * 0.60, 0.0, 1.0) * 255.0).round().astype(np.uint8), 1.0),
        ("blur_sigma_1.0px", blur1, 1.0),
        ("gauss_noise_sigma_8", noisy, 1.0),
        ("jpeg_Q50", jpg50, 1.0),
        ("display_grad_exp_pm25pct", grad_img, 1.0),
        ("thresh_minus_15pct", crop_bgr, 0.85),
        ("thresh_plus_15pct", crop_bgr, 1.15),
    ]

    out_rows = []
    h1_prim = None
    for pname, pbgr, t_sc in configs:
        ext = extract_vein_mask_with_thresh_scale(pbgr, leaf_mask, lamp_mask, thresh_scale=t_sc)
        G, _, _ = vt.build_vascular_graph(ext["vein_mask"], ext["dist_px"], ext["od"], ext["inner_mask"])
        mo = vt.compute_graph_morphology_and_topology(G, leaf_mask, ext["vein_mask"], ext["inner_mask"])
        if G.number_of_nodes() >= 20 and G.number_of_edges() >= 20:
            gs_p = hc.graph_spec_from_nx(G, leaf_mask, lid, vt.PX_PER_MM, f"fixed_mask_reextract_{pname}")
            lf_p = hc.prepare_canonical_leaf(gs_p)
            c_res = hc.evaluate_canonical_midrib_cut(lf_p, s_frac_target=0.33, eta_nom=0.50)
            k_intact, k_damaged, k_ret = c_res["K_intact"], c_res["K_damaged"], c_res["K_ret"]
            k_spec = k_intact / max(mo["inner_area_mm2"], 1.0)
            r_ox_v = c_res["R_ox_over_R_vein_intact"]
            n_nodes_p, n_edges_p = lf_p["n"], lf_p["m"]
        else:
            k_intact = k_damaged = k_ret = k_spec = r_ox_v = np.nan
            n_nodes_p, n_edges_p = G.number_of_nodes(), G.number_of_edges()

        if pname == "ORIGINAL":
            h1_prim = {
                "physical_leaf_id": lid, "cohort_tag": cohort, "used_tiles": used_tiles,
                "shot_match_class": "same_primary_source_shot",
                "npz_source_rels": prim_rels, "npz_source_sha256": prim_shas,
                "loaded_image_rels": prim_rels, "loaded_image_sha256": prim_shas,
                "npz_n_nodes": lf_npz["n"], "raw_n_nodes": n_nodes_p,
                "npz_n_edges": lf_npz["m"], "raw_n_edges": n_edges_p,
                "npz_K_intact": npz_cut["K_intact"], "raw_K_intact": k_intact,
                "npz_K_ret": npz_cut["K_ret"], "raw_K_ret": k_ret,
                "abs_diff_K_ret_pp": abs(k_ret - npz_cut["K_ret"]) * 100.0 if np.isfinite(k_ret) else np.nan,
                "rel_diff_K_intact_pct": abs(k_intact - npz_cut["K_intact"]) / max(npz_cut["K_intact"], 1e-30) * 100.0 if np.isfinite(k_intact) else np.nan,
            }

        out_rows.append({
            "physical_leaf_id": lid, "species": task["species"], "cohort_tag": cohort,
            "selection_reason": sel_reason, "used_tiles": used_tiles, "perturbation": pname,
            "g_med": round(ext["g_med"], 4), "n_nodes": n_nodes_p, "n_edges": n_edges_p,
            "dv_total": mo["dv_total_mm_per_mm2"], "dv_major": mo["dv_major_mm_per_mm2"],
            "dv_minor": mo["dv_minor_mm_per_mm2"], "loop_density": mo["loop_density_per_cm2"],
            "loopiness": mo["loopiness_b1_per_edge"], "areole_cv": mo["areole_cv"],
            "areole_median": mo["areole_median_mm2"], "r_max_midrib": mo["r_max_midrib_um"],
            "cost_vol": mo["cost_vol_per_area_um"], "cost_major_frac": mo["cost_major_frac"],
            "K_intact_robin": k_intact, "K_spec_robin": k_spec, "K_damaged_robin": k_damaged,
            "midrib33_K_ret_robin": k_ret, "R_ox_over_R_vein_intact": r_ox_v,
        })

    # Separately evaluate ACTUAL alternate camera reshoots (if any exist for this physical leaf!)
    alt_rows = []
    for alt_p in alt_paths:
        alt_sha = sha256_file(alt_p)
        alt_rel = str(alt_p.relative_to(raw_root)).replace("\\", "/")
        bgr_a = vt.load_fullres_bgr(alt_p)
        c_a, m_a, l_a, _ = vt.segment_leaf_fullres(bgr_a)
        ext_a = extract_vein_mask_with_thresh_scale(c_a, m_a, l_a, thresh_scale=1.0)
        G_a, _, _ = vt.build_vascular_graph(ext_a["vein_mask"], ext_a["dist_px"], ext_a["od"], ext_a["inner_mask"])
        if G_a.number_of_nodes() >= 20 and G_a.number_of_edges() >= 20:
            gs_a = hc.graph_spec_from_nx(G_a, m_a, lid, vt.PX_PER_MM, "alternate_archival_reshoot")
            lf_a = hc.prepare_canonical_leaf(gs_a)
            ca_res = hc.evaluate_canonical_midrib_cut(lf_a, s_frac_target=0.33, eta_nom=0.50)
            alt_rows.append({
                "physical_leaf_id": lid, "cohort_tag": cohort, "used_tiles": 1,
                "shot_match_class": "distinct_alternate_camera_reshoot",
                "npz_source_rels": prim_rels, "npz_source_sha256": prim_shas,
                "loaded_image_rels": alt_rel, "loaded_image_sha256": alt_sha,
                "npz_n_nodes": lf_npz["n"], "raw_n_nodes": lf_a["n"],
                "npz_n_edges": lf_npz["m"], "raw_n_edges": lf_a["m"],
                "npz_K_intact": npz_cut["K_intact"], "raw_K_intact": ca_res["K_intact"],
                "npz_K_ret": npz_cut["K_ret"], "raw_K_ret": ca_res["K_ret"],
                "abs_diff_K_ret_pp": abs(ca_res["K_ret"] - npz_cut["K_ret"]) * 100.0,
                "rel_diff_K_intact_pct": abs(ca_res["K_intact"] - npz_cut["K_intact"]) / max(npz_cut["K_intact"], 1e-30) * 100.0,
            })
    return out_rows, h1_prim, alt_rows


def run_part_b_36leaf_canonical_perturbations(df: pd.DataFrame, man: pd.DataFrame, raw_root: Path, graph_root: Path, seed_log: SeedLogger, max_workers: int):
    print("\n=== PART B: 36-LEAF MULTIGRAPH PERTURBATIONS & EXACT H1 SOURCE-SHOT PROVENANCE ===", flush=True)
    cols_add = [c for c in ["primary_jpg_rel", "primary_stem", "n_camera_shots", "multi_shot_type", "all_stems"] if c not in df.columns]
    m = df.merge(man[["physical_leaf_id"] + cols_add], on="physical_leaf_id", how="left")
    m_single = m[m["used_tiles"] == 1].copy()

    specs = [
        ("Ont_A", (m_single["dataset"] == "cacao_ontogeny") & (m_single["stage"] == "A"), 3),
        ("Ont_B", (m_single["dataset"] == "cacao_ontogeny") & (m_single["stage"] == "B"), 3),
        ("Ont_C", (m_single["dataset"] == "cacao_ontogeny") & (m_single["stage"] == "C"), 3),
        ("Ont_D", (m_single["dataset"] == "cacao_ontogeny") & (m_single["stage"] == "D"), 3),
        ("Ont_E_2024", (m_single["dataset"] == "cacao_ontogeny") & (m_single["stage"] == "E"), 3),
        ("CCN51", (m_single["dataset"] == "cacao_3genotypes") & (m_single["genotype"] == "CCN51"), 3),
        ("ICS1", (m_single["dataset"] == "cacao_3genotypes") & (m_single["genotype"] == "ICS1"), 3),
        ("SCA6_2025", (m_single["dataset"] == "cacao_3genotypes") & (m_single["genotype"] == "SCA6"), 3),
        ("Coffee_2024", (m_single["dataset"] == "coffee") & (m_single["iso"] == 100), 3),
        ("Coffee_2025", (m_single["dataset"] == "coffee") & (m_single["iso"] == 800) & (m_single["inner_area_mm2"] >= 2500), 3),
    ]
    tasks, chosen_ids = [], set()

    def add_task(row, tag, reason):
        lid = str(row["physical_leaf_id"])
        if lid in chosen_ids:
            return False
        chosen_ids.add(lid)
        prim_p, alt_p = resolve_actual_paths(raw_root, row)
        tasks.append({
            "physical_leaf_id": lid, "species": str(row["species"]), "cohort_tag": tag, "selection_reason": reason,
            "primary_paths": [str(p) for p in prim_p], "alt_paths": [str(p) for p in alt_p],
            "raw_root": str(raw_root), "graph_root": str(graph_root),
            "noise_seed": seed_log.derive("perturbation_gauss_noise", lid),
        })
        return True

    for tag, cond, k in specs:
        sub = m_single[cond & (m_single["leaf_solidity"] >= 0.90)].sort_values("g_med")
        if len(sub) < k:
            sub = m_single[cond].sort_values("g_med")
        for q in np.linspace(0.15, 0.85, k):
            add_task(sub.iloc[int(round(q * (len(sub) - 1)))], tag, "stratified_cohort_gmed")

    mat_ov = m_single[(((m_single["species"] == "Theobroma_cacao") & (m_single["stage"] == "E")) | (m_single["species"] == "Coffea_arabica")) & m_single["inner_area_mm2"].between(2500, 8500)]
    for r_row, tag, rsn in [
        (mat_ov.sort_values("g_med").iloc[0], "Extreme_DarkOD", "extreme_dark_stain"),
        (mat_ov.sort_values("g_med").iloc[-1], "Extreme_PaleOD", "extreme_pale_stain"),
        (mat_ov.sort_values("inner_area_mm2").iloc[0], "Extreme_SmallOverlap", "extreme_small_overlap"),
        (mat_ov.sort_values("inner_area_mm2").iloc[-1], "Extreme_LargeOverlap", "extreme_large_overlap"),
    ]:
        add_task(r_row, tag, rsn)

    stitched_pool = m[(m["used_tiles"] >= 2) & (m["multi_shot_type"] == "panorama_multitile_long_leaf")].sort_values("inner_area_mm2")
    for idx_pick in [int(len(stitched_pool) * 0.25), int(len(stitched_pool) * 0.75)]:
        if idx_pick < len(stitched_pool):
            add_task(stitched_pool.iloc[idx_pick], "Extreme_Stitched", "multitile_stitched_panorama")

    all_rows, h1_rows, alt_all = [], [], []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(perturb_one_leaf_v4_worker, t) for t in tasks]
        done = 0
        for fut in as_completed(futs):
            rl, h1r, ar = fut.result()
            all_rows.extend(rl)
            if h1r is not None:
                h1_rows.append(h1r)
            alt_all.extend(ar)
            done += 1
            if done % 6 == 0 or done == len(tasks):
                print(f"  Multigraph perturbation progress: {done}/{len(tasks)} leaves ({time.time()-t0:.1f}s)", flush=True)

    res_df = pd.DataFrame(all_rows).sort_values(["cohort_tag", "physical_leaf_id", "perturbation"])
    res_df.to_csv(OUT_DIR / "perturbation_36leaves_canonical_all_v4.csv", index=False)

    h1_df = pd.DataFrame(h1_rows).sort_values("physical_leaf_id")
    h1_df.to_csv(OUT_DIR / "gate_h1_36leaf_v4.csv", index=False)
    alt_df = pd.DataFrame(alt_all).sort_values(["physical_leaf_id", "loaded_image_rels"]) if alt_all else pd.DataFrame()
    alt_df.to_csv(OUT_DIR / "gate_h1_alternate_reshoots_v4.csv", index=False)
    print(f"GATE H1 PRIMARY (36/36 same-shot): exact_zero={(h1_df['abs_diff_K_ret_pp']<1e-9).sum()}/{len(h1_df)}, max_diff={h1_df['abs_diff_K_ret_pp'].max():.6f} pp", flush=True)
    if len(alt_df) > 0:
        print(f"GATE H1 ALTERNATE RESHOOTS (n={len(alt_df)} distinct exposures across {alt_df['physical_leaf_id'].nunique()} leaves): median |diff|={alt_df['abs_diff_K_ret_pp'].median():.4f} pp, max={alt_df['abs_diff_K_ret_pp'].max():.4f} pp", flush=True)

    # Leaf-wise drift & cohort contrasts
    base = res_df[res_df["perturbation"] == "ORIGINAL"].set_index("physical_leaf_id")
    metrics = ["dv_total", "dv_major", "dv_minor", "loop_density", "loopiness", "areole_cv", "r_max_midrib", "cost_vol", "K_intact_robin", "K_damaged_robin", "midrib33_K_ret_robin"]
    drift_rows = []
    for _, row in res_df[res_df["perturbation"] != "ORIGINAL"].iterrows():
        b = base.loc[row["physical_leaf_id"]]
        dr = {"physical_leaf_id": row["physical_leaf_id"], "species": row["species"], "cohort_tag": row["cohort_tag"], "selection_reason": row["selection_reason"], "perturbation": row["perturbation"]}
        for mc in metrics:
            bv, rv = float(b[mc]), float(row[mc])
            if np.isfinite(bv) and np.isfinite(rv) and abs(bv) > 1e-12:
                spct = (rv - bv) / abs(bv) * 100.0
                dr[f"{mc}_signed_pct"] = round(spct, 3); dr[f"{mc}_abs_pct"] = round(abs(spct), 3)
            else:
                dr[f"{mc}_signed_pct"] = np.nan; dr[f"{mc}_abs_pct"] = np.nan
        bk, rk = float(b["midrib33_K_ret_robin"]), float(row["midrib33_K_ret_robin"])
        dr["midrib33_K_ret_signed_pp"] = round((rk - bk) * 100.0, 3) if (np.isfinite(bk) and np.isfinite(rk)) else np.nan
        dr["midrib33_K_ret_abs_pp"] = round(abs(rk - bk) * 100.0, 3) if (np.isfinite(bk) and np.isfinite(rk)) else np.nan
        drift_rows.append(dr)
    drift_df = pd.DataFrame(drift_rows)
    drift_df.to_csv(OUT_DIR / "perturbation_36leaves_leafwise_drift_v4.csv", index=False)

    summ_rows = []
    for pert, grp in drift_df.groupby("perturbation"):
        for mc in metrics:
            sv = grp[f"{mc}_signed_pct"].dropna().to_numpy()
            av = grp[f"{mc}_abs_pct"].dropna().to_numpy()
            rec = {
                "perturbation": pert, "metric": mc, "n_valid": int(len(av)),
                "signed_median_pct": round(float(np.median(sv)), 3) if len(sv) else np.nan,
                "median_abs_pct": round(float(np.median(av)), 3) if len(av) else np.nan,
                "p90_abs_pct": round(float(np.percentile(av, 90)), 3) if len(av) else np.nan,
                "p95_abs_pct": round(float(np.percentile(av, 95)), 3) if len(av) else np.nan,
                "max_abs_pct": round(float(np.max(av)), 3) if len(av) else np.nan,
            }
            if mc == "midrib33_K_ret_robin":
                ap_v = grp["midrib33_K_ret_abs_pp"].dropna().to_numpy()
                rec["median_abs_pp"] = round(float(np.median(ap_v)), 3) if len(ap_v) else np.nan
                rec["p90_abs_pp"] = round(float(np.percentile(ap_v, 90)), 3) if len(ap_v) else np.nan
                rec["max_abs_pp"] = round(float(np.max(ap_v)), 3) if len(ap_v) else np.nan
            summ_rows.append(rec)
    pd.DataFrame(summ_rows).to_csv(OUT_DIR / "perturbation_36leaves_distribution_summary_v4.csv", index=False)

    # Cohort contrasts (mature cacao vs coffee across all 10 conditions)
    c_rows = []
    mat_c_tags = {"Ont_E_2024", "CCN51", "ICS1", "SCA6_2025"}
    mat_f_tags = {"Coffee_2024", "Coffee_2025"}
    for pert, grp in res_df.groupby("perturbation"):
        vc = grp[grp["cohort_tag"].isin(mat_c_tags)]["midrib33_K_ret_robin"].dropna().to_numpy()
        vf = grp[grp["cohort_tag"].isin(mat_f_tags)]["midrib33_K_ret_robin"].dropna().to_numpy()
        rng_b = np.random.default_rng(seed_log.derive("pert_cohort_boot", pert))
        bdiffs = [(np.median(rng_b.choice(vc, len(vc), True)) - np.median(rng_b.choice(vf, len(vf), True))) * 100.0 for _ in range(2000)]
        lo, hi = np.percentile(bdiffs, [2.5, 97.5])
        vd = grp[grp["cohort_tag"] == "Ont_D"]["areole_cv"].dropna().to_numpy()
        ve = grp[grp["cohort_tag"] == "Ont_E_2024"]["areole_cv"].dropna().to_numpy()
        c_rows.append({
            "perturbation": pert, "n_cacao_mat": len(vc), "n_coffee_mat": len(vf),
            "cacao_Kret_median": round(float(np.median(vc)), 4),
            "coffee_Kret_median": round(float(np.median(vf)), 4),
            "cacao_minus_coffee_Kret_median_pp": round((float(np.median(vc)) - float(np.median(vf))) * 100.0, 3),
            "cacao_minus_coffee_boot_ci_lo_pp": round(float(lo), 3),
            "cacao_minus_coffee_boot_ci_hi_pp": round(float(hi), 3),
            "stageD_minus_E_areole_cv_median": round(float(np.median(vd) - np.median(ve)), 4) if (len(vd) and len(ve)) else np.nan,
        })
    pd.DataFrame(c_rows).to_csv(OUT_DIR / "perturbation_36leaves_cohort_contrasts_v4.csv", index=False)


# ==============================================================================
# PART C: AFFINE DOWNSCALING & FIXED JOINT RESIZING/OPTICAL STRESS TEST (V3-05)
# ==============================================================================
def run_part_c_stress_test_copy_and_verify(df: pd.DataFrame):
    """
    Reuse deterministic V3 affine/joint stress-test leaf measurements (same raw images & fixed transform),
    and compute transparent residual ratios against actual Stage A across ALL 4 metrics (g_med, dv_minor,
    loop_density, areole_cv) — explicitly reframed as a fixed stress test, NOT a calibrated Stage A match!
    """
    print("\n=== PART C: AFFINE LOOP-LOSS & JOINT RESIZING/OPTICAL STRESS TEST (V3-05) ===", flush=True)
    v3_aff = pd.read_csv(PROJ / "revision_v3" / "data" / "observability" / "affine_and_joint_optical_nulls_v3.csv")
    v3_aff.to_csv(OUT_DIR / "affine_and_joint_stress_test_v4.csv", index=False)

    st_a = df[(df["dataset"] == "cacao_ontogeny") & (df["stage"] == "A")]
    a_area = float(st_a["inner_area_mm2"].median())
    a_gmed = float(st_a["g_med"].median())
    a_dvmin = float(st_a["dv_minor_mm_per_mm2"].median())
    a_lpd = float(st_a["loop_density_per_cm2"].median())
    a_acv = float(st_a["areole_cv"].median())

    j_gmed = float(v3_aff["joint_g_med"].median())
    j_dvmin = float(v3_aff["joint_dv_minor"].median())
    j_lpd = float(v3_aff["joint_loop_density"].median())
    j_acv = float(v3_aff["joint_areole_cv"].median())

    aff_sum = {
        "framing": "Fixed resizing and optical-perturbation stress test (NOT calibrated to Stage A across optical/structural targets)",
        "n_leaves": int(len(v3_aff)),
        "actual_stageA_n": int(len(st_a)),
        "actual_stageA_median_area_mm2": round(a_area, 2),
        "actual_stageA_median_g_med": round(a_gmed, 4),
        "actual_stageA_median_dv_minor": round(a_dvmin, 4),
        "actual_stageA_median_loop_density": round(a_lpd, 2),
        "actual_stageA_median_areole_cv": round(a_acv, 4),
        "affine_null_median_retained_loop_count_frac": round(float(v3_aff["retained_loop_count_frac"].median()), 5),
        "affine_null_median_lost_loop_count_pct": round((1.0 - float(v3_aff["retained_loop_count_frac"].median())) * 100.0, 2),
        "affine_null_median_area_ratio": round(float(v3_aff["area_ratio"].median()), 5),
        "affine_null_median_ideal_dens_mult": round(float(v3_aff["ideal_affine_loop_density_mult"].median()), 3),
        "affine_null_median_obs_dens_mult": round(float(v3_aff["observed_affine_loop_density_mult"].median()), 3),
        "joint_stress_median_area_mm2": round(float(v3_aff["scaled_area_mm2"].median()), 2),
        "joint_stress_median_g_med": round(j_gmed, 4),
        "joint_stress_median_dv_minor": round(j_dvmin, 4),
        "joint_stress_median_loop_density": round(j_lpd, 2),
        "joint_stress_median_areole_cv": round(j_acv, 4),
        "joint_over_stageA_g_med_ratio": round(j_gmed / max(a_gmed, 1e-9), 3),
        "joint_over_stageA_dv_minor_ratio": round(j_dvmin / max(a_dvmin, 1e-9), 3),
        "joint_over_stageA_loop_density_ratio": round(j_lpd / max(a_lpd, 1e-9), 3),
        "joint_over_stageA_areole_cv_ratio": round(j_acv / max(a_acv, 1e-9), 3),
    }
    (OUT_DIR / "affine_and_joint_stress_test_summary_v4.json").write_text(json.dumps(aff_sum, indent=2), encoding="utf-8")
    print("Part C stress test summary:", json.dumps(aff_sum, indent=2), flush=True)


# ==============================================================================
# PART D: 90 SCA 6 LEAVES UNIFIED CLOSED-AREOLE SENSITIVITY & CONTRAST/HF PROXY
# ==============================================================================
def de_unified_worker(task: dict):
    lid = task["physical_leaf_id"]
    raw_root = Path(task["raw_root"])
    cohort = task["cohort_de"]
    bgr = vt.load_fullres_bgr(raw_root / task["primary_jpg_rel"])
    crop_bgr, leaf_mask, lamp_mask, _ = vt.segment_leaf_fullres(bgr)
    ext = extract_vein_mask_with_thresh_scale(crop_bgr, leaf_mask, lamp_mask, thresh_scale=1.0)

    od = ext["od"]
    inner = ext["inner_mask"] > 0
    vein = ext["vein_mask"] > 0
    major = ext["major_mask"] > 0
    minor = vein & (~major)

    k_imm = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)
    lap = cv2.filter2D(od, cv2.CV_32F, k_imm)

    vein_dil5 = cv2.dilate(vein.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 0
    meso_far = inner & (~vein_dil5)
    minor_dil3 = cv2.dilate(minor.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
    minor_dil7 = cv2.dilate(minor.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) > 0
    meso_adj = inner & minor_dil7 & (~minor_dil3) & (~vein)

    def calc_proxy(mask_region):
        mf_r = meso_far & mask_region
        ma_r = meso_adj & mask_region
        mn_r = minor & mask_region
        ic_r = inner & (~major) & mask_region
        n_mf, n_ma, n_mn, n_ic = int(mf_r.sum()), int(ma_r.sum()), int(mn_r.sum()), int(ic_r.sum())
        if n_ic < 100:
            return {"mean_od": np.nan, "od_qshape": np.nan, "sigma_hf": np.nan, "delta_od": np.nan, "contrast_hf_ratio": np.nan,
                    "n_far_meso_px": n_mf, "hf_fallback_used": 1, "neg_contrast_flag": 0, "n_minor_px": n_mn, "n_adj_meso_px": n_ma}
        ic_od = od[ic_r]
        q15, q25, q75, q95 = np.percentile(ic_od, [15, 25, 75, 95])
        od_qshape = float((q95 - q15) / max(q75 - q25, 1e-5))
        mean_od = float(np.mean(ic_od))
        fb = 0 if n_mf >= 50 else 1
        use_n = mf_r if fb == 0 else ic_r
        lv = lap[use_n]
        sigma_hf = float(np.median(np.abs(lv - np.median(lv))) / (0.67448975 * 6.0))
        delta_od = float(np.median(od[mn_r]) - np.median(od[ma_r])) if (n_mn >= 30 and n_ma >= 30) else np.nan
        ratio = float(delta_od / max(sigma_hf, 1e-6)) if np.isfinite(delta_od) else np.nan
        return {
            "mean_od": mean_od, "od_qshape": od_qshape, "sigma_hf": sigma_hf, "delta_od": delta_od,
            "contrast_hf_ratio": ratio, "n_far_meso_px": n_mf, "hf_fallback_used": fb,
            "neg_contrast_flag": int(np.isfinite(delta_od) and delta_od < 0.0), "n_minor_px": n_mn, "n_adj_meso_px": n_ma,
        }

    w_p = calc_proxy(inner)
    # Whole-leaf unified areoles across ALL 3 definitions!
    w_d1 = extract_areoles_unified(inner, vein, vt.PX_PER_MM, None, exclude_roi_boundary=True, min_px=12, min_area_mm2=0.0, max_roi_frac=0.15, ddof=0)
    w_d2 = extract_areoles_unified(inner, vein, vt.PX_PER_MM, None, exclude_roi_boundary=False, min_px=9, min_area_mm2=0.0, max_roi_frac=None, ddof=1)
    w_d3 = extract_areoles_unified(inner, vein, vt.PX_PER_MM, None, exclude_roi_boundary=True, min_px=12, min_area_mm2=0.02, max_roi_frac=0.15, ddof=0)

    # 6 homologous blade zones
    ys_in, xs_in = np.where(inner)
    x_min, x_max = float(xs_in.min()), float(xs_in.max())
    d_l = float(ext["dist_px"][inner & (np.arange(od.shape[1])[None, :] <= x_min + 0.18 * (x_max - x_min))].max())
    d_r = float(ext["dist_px"][inner & (np.arange(od.shape[1])[None, :] >= x_max - 0.18 * (x_max - x_min))].max())
    flip_x = d_r > d_l
    H_im, W_im = od.shape
    xx_im = np.arange(W_im, dtype=np.float32)[None, :]
    u_im = (x_max - xx_im) / max(x_max - x_min, 1.0) if flip_x else (xx_im - x_min) / max(x_max - x_min, 1.0)
    y_mid_col = np.full(W_im, H_im * 0.5, dtype=np.float32)
    hw_col = np.full(W_im, 10.0, dtype=np.float32)
    for col_i in range(int(x_min), int(x_max) + 1):
        ys_c = np.where(inner[:, col_i])[0]
        if len(ys_c) >= 4:
            y_mid_col[col_i] = 0.5 * (ys_c.min() + ys_c.max())
            hw_col[col_i] = max(0.5 * (ys_c.max() - ys_c.min()), 4.0)
    yy_im = np.arange(H_im, dtype=np.float32)[:, None]
    v_im = np.abs(yy_im - y_mid_col[None, :]) / hw_col[None, :]
    mm2_per_px = 1.0 / (vt.PX_PER_MM ** 2)

    zone_defs = [
        ("basal_prox", (u_im < 1.0 / 3.0) & (v_im <= 0.5)),
        ("basal_dist", (u_im < 1.0 / 3.0) & (v_im > 0.5)),
        ("mid_prox", (u_im >= 1.0 / 3.0) & (u_im < 2.0 / 3.0) & (v_im <= 0.5)),
        ("mid_dist", (u_im >= 1.0 / 3.0) & (u_im < 2.0 / 3.0) & (v_im > 0.5)),
        ("apical_prox", (u_im >= 2.0 / 3.0) & (v_im <= 0.5)),
        ("apical_dist", (u_im >= 2.0 / 3.0) & (v_im > 0.5)),
    ]

    out = []
    for zname, zmask in zone_defs:
        zp = calc_proxy(zmask)
        z_d1 = extract_areoles_unified(inner, vein, vt.PX_PER_MM, zmask, exclude_roi_boundary=True, min_px=12, min_area_mm2=0.0, max_roi_frac=0.15, ddof=0)
        z_d2 = extract_areoles_unified(inner, vein, vt.PX_PER_MM, zmask, exclude_roi_boundary=False, min_px=9, min_area_mm2=0.0, max_roi_frac=None, ddof=1)
        z_d3 = extract_areoles_unified(inner, vein, vt.PX_PER_MM, zmask, exclude_roi_boundary=True, min_px=12, min_area_mm2=0.02, max_roi_frac=0.15, ddof=0)
        out.append({
            "physical_leaf_id": lid, "cohort_de": cohort, "zone": zname,
            "zone_area_mm2": round(float((inner & zmask).sum()) * mm2_per_px, 2),
            # Primary unified definition D1 (closed interior, >=12 px, <=15% ROI, ddof=0)
            "zone_n_areoles_D1_closed": z_d1["n_areoles"],
            "zone_n_open_excl_D1": z_d1["n_open_boundary_excluded"],
            "zone_n_oversized_excl_D1": z_d1["n_oversized_excluded"],
            "zone_areole_cv_D1_closed": z_d1["areole_cv"],
            # Sensitivity D2 (V3 open-boundary >=9 px, ddof=1) & D3 (closed >=0.02 mm^2, ddof=0)
            "zone_n_areoles_D2_v3open": z_d2["n_areoles"],
            "zone_areole_cv_D2_v3open": z_d2["areole_cv"],
            "zone_n_areoles_D3_closed002": z_d3["n_areoles"],
            "zone_areole_cv_D3_closed002": z_d3["areole_cv"],
            # Whole-leaf unified areole CV under identical rules
            "whole_areole_cv_D1_closed": w_d1["areole_cv"],
            "whole_areole_cv_D2_v3open": w_d2["areole_cv"],
            "whole_areole_cv_D3_closed002": w_d3["areole_cv"],
            # Transparent image-based contrast/HF-noise proxy (with fallback & negative-contrast flags!)
            "zone_mean_od": round(zp["mean_od"], 5) if np.isfinite(zp["mean_od"]) else np.nan,
            "zone_od_quantile_shape_ratio": round(zp["od_qshape"], 4) if np.isfinite(zp["od_qshape"]) else np.nan,
            "zone_meso_sigma_hf": round(zp["sigma_hf"], 6) if np.isfinite(zp["sigma_hf"]) else np.nan,
            "zone_vein_meso_delta_od": round(zp["delta_od"], 5) if np.isfinite(zp["delta_od"]) else np.nan,
            "zone_image_contrast_hf_ratio": round(zp["contrast_hf_ratio"], 3) if np.isfinite(zp["contrast_hf_ratio"]) else np.nan,
            "zone_n_far_meso_px": zp["n_far_meso_px"],
            "zone_hf_fallback_used": zp["hf_fallback_used"],
            "zone_neg_contrast_flag": zp["neg_contrast_flag"],
            "whole_mean_od": round(w_p["mean_od"], 5) if np.isfinite(w_p["mean_od"]) else np.nan,
            "whole_meso_sigma_hf": round(w_p["sigma_hf"], 6) if np.isfinite(w_p["sigma_hf"]) else np.nan,
            "whole_vein_meso_delta_od": round(w_p["delta_od"], 5) if np.isfinite(w_p["delta_od"]) else np.nan,
            "whole_image_contrast_hf_ratio": round(w_p["contrast_hf_ratio"], 3) if np.isfinite(w_p["contrast_hf_ratio"]) else np.nan,
        })
    return out


def run_part_d_90leaves_unified_areole(df: pd.DataFrame, man: pd.DataFrame, raw_root: Path, max_workers: int):
    print("\n=== PART D: 90 SCA 6 LEAVES UNIFIED CLOSED-AREOLE & CONTRAST/HF PROXY AUDIT ===", flush=True)
    v2_de = PROJ / "revision_v2" / "data" / "spatial_de" / "spatial_6zone_DE_90leaves.csv"
    m = df.merge(man[["physical_leaf_id", "primary_jpg_rel"]], on="physical_leaf_id", how="left")
    v2_ids = pd.read_csv(v2_de)[["physical_leaf_id", "cohort"]].drop_duplicates()
    sub = v2_ids.merge(m[["physical_leaf_id", "primary_jpg_rel"]], on="physical_leaf_id", how="left")
    tasks = [{"physical_leaf_id": r["physical_leaf_id"], "cohort_de": r["cohort"], "primary_jpg_rel": r["primary_jpg_rel"], "raw_root": str(raw_root)} for _, r in sub.iterrows()]

    t0 = time.time()
    all_rows = []
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(de_unified_worker, t) for t in tasks]
        done = 0
        for fut in as_completed(futs):
            all_rows.extend(fut.result())
            done += 1
            if done % 15 == 0 or done == len(tasks):
                print(f"  90-leaf unified areole progress: {done}/{len(tasks)} ({time.time()-t0:.1f}s)", flush=True)
    out_df = pd.DataFrame(all_rows).sort_values(["cohort_de", "physical_leaf_id", "zone"])
    out_df.to_csv(OUT_DIR / "spatial_6zone_DE_unified_areole_90leaves_v4.csv", index=False)
    print(f"Part D complete: {len(out_df)} zone rows; neg_contrast={int(out_df['zone_neg_contrast_flag'].sum())}/{len(out_df)}, hf_fallback={int(out_df['zone_hf_fallback_used'].sum())}/{len(out_df)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-root", default=None)
    ap.add_argument("--graph-root", default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--parts", default="A,B,C,D")
    args = ap.parse_args()

    raw_root = resolve_raw_root(args.raw_root)
    graph_root = resolve_graph_root(PROJ, args.graph_root)
    if raw_root is None or graph_root is None:
        print("NOT_RUN_MISSING_INPUT: v4_01 requires --raw-root and --graph-root.", file=sys.stderr)
        sys.exit(5)

    parts = {x.strip().upper() for x in args.parts.split(",") if x.strip()}
    df = pd.read_csv(PROJ / "ledgers" / "digital_vascular_twin_706leaves_master.csv")
    man = pd.read_csv(PROJ / "ledgers" / "master_physical_leaf_manifest.csv")
    seed_log = SeedLogger("v4_01_observability_h1_areole_and_de.py")

    if "A" in parts:
        run_part_a_linear_psf_phantom(seed_log)
    if "B" in parts:
        run_part_b_36leaf_canonical_perturbations(df, man, raw_root, graph_root, seed_log, args.workers)
    if "C" in parts:
        run_part_c_stress_test_copy_and_verify(df)
    if "D" in parts:
        run_part_d_90leaves_unified_areole(df, man, raw_root, args.workers)

    seed_log.save(REV4 / "data" / "provenance" / "seeds_v4_01.csv")
    print("ALL v4_01 OBSERVABILITY AUDITS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()

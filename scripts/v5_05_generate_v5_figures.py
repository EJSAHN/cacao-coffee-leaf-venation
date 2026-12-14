#!/usr/bin/env python3
"""
v5_05_generate_v5_figures.py — Revision v5 Publication-Width (6.75 in) Figures:
  100% self-contained inside revision_v5/ when invoked with --skip-raw-fig1 (table-tier replay!).
  Upgrades over V4:
    - Fig 1: True-to-scale Stage A-E + 10x10 mm D/E zooms + size-matched COFFEE_R004 vs ICS1_L008
             (copied/verified in table tier; re-renderable with --raw-root --graph-root).
    - Fig 2: Adds extend='max' colorbar saturation cap on Fig 2b () and calibrates height
             so Fig 2 + full caption stay on one single PDF page.
    - Fig 3: Labels the 0.5 reference line explicitly as 'AUC chance (0.5)' on Fig 3d ()
             and annotates unified closed-interior D1 whole-leaf LODO (0.904, ).
    - Fig 4: Self-contained V5 inputs and calibrated single-page height.
    - Fig 5: Formats |v| < 1.0 pp heatmap cells to 1 decimal place on Fig 5a (); retains
             explicit >=8 overflow bin + all 472 pre-hit exceptions + n>=10 bin disclosure on Fig 5c.
    - Fig 6: Adds missing upward triangle (^) 'Perm. len-strat.' to Fig 6a legend key (),
             upgrades Fig 6d to 15-point B1 near-severing attenuation curve, and calibrates height
             so Fig 6 + full caption stay on one single PDF page.
    - Fig 7 (NEW — B1 & B2): (a) Near-severing transition on log10(1-phi) residual-conductance axis
             with exact bisected phi_half; (b) Strictly pre-cut 5-fold OOF prediction of
             log10(1-phi_half) (R^2=0.771, rho=0.902); (c) B2 stratum-controlled coffee interventions
             (paired NoReinvest vs IsoVol, edge-W & len-W, 95% leaf bootstrap CIs); (d) B2 distal sink
             delivery gains alongside conserved paired-mean volume-budget shifts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
REV5 = SCRIPT_DIR.parent
PROJ = REV5.parent
FIG_DIR = REV5 / "figures"
SRC_DIR = FIG_DIR / "source_data"
FIG_DIR.mkdir(parents=True, exist_ok=True)
SRC_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(SCRIPT_DIR))
from v5_seed_utils import resolve_graph_root, resolve_raw_root

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "mathtext.fontset": "dejavusans",
    "font.size": 8.0,
    "axes.titlesize": 7.9,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.4,
    "legend.fontsize": 6.7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.75,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_CAC = "#D55E00"
C_COF = "#0072B2"
C_AMB = "#E69F00"
C_GRN = "#009E73"
C_PUR = "#CC79A7"
C_SKY = "#56B4E9"
C_GRY = "#555555"

LEG_KW = dict(frameon=True, facecolor="white", edgecolor="#999999", framealpha=0.96, fancybox=True, borderpad=0.26)
CALLOUT_BBOX = dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#888888", alpha=0.96, lw=0.55)

AXIS_AUDIT = {}


def audit_panel(fig_tag: str, panel_tag: str, ax, x_vals, y_vals):
    xv = np.asarray(x_vals, dtype=float)
    yv = np.asarray(y_vals, dtype=float)
    n_tot = int(len(xv))
    nan_x = int((~np.isfinite(xv)).sum())
    nan_y = int((~np.isfinite(yv)).sum())
    ok = np.isfinite(xv) & np.isfinite(yv)
    xv, yv = xv[ok], yv[ok]
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    xlo, xhi = min(x0, x1), max(x0, x1)
    ylo, yhi = min(y0, y1), max(y0, y1)
    n_clip = int(((xv < xlo - 1e-9) | (xv > xhi + 1e-9) | (yv < ylo - 1e-9) | (yv > yhi + 1e-9)).sum())
    AXIS_AUDIT[f"{fig_tag}_{panel_tag}"] = {
        "n_total": n_tot, "n_finite": int(len(xv)), "n_nan_dropped": max(nan_x, nan_y),
        "n_clipped": n_clip, "xlim": [round(float(xlo), 5), round(float(xhi), 5)], "ylim": [round(float(ylo), 5), round(float(yhi), 5)],
    }


def add_lbl(ax, lbl: str, x: float = -0.20, y: float = 1.15):
    ax.text(x, y, lbl, transform=ax.transAxes, fontsize=10.5, fontweight="bold", va="top", ha="left")


def save_fig(fig, stem: str):
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ==============================================================================
# FIGURE 1: Representative Cleared-and-Stained Specimens + Pipeline (Centered 2 cm Scale Bar)
# ==============================================================================
def make_fig1_specimens(raw_root: Path, graph_root: Path, stage_d_id: str = "CACAO_ONT_D10",
                        fig1c_cacao_id: str = "CACAO_3G_ICS1_L008", fig1c_coffee_id: str = "COFFEE_R004"):
    import cv2
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Circle
    sys.path.insert(0, str(PROJ / "scripts"))
    import phase1_01_vascular_twin_engine as vt
    import v5_hydraulics_core as hc
    import v4_01_observability_h1_areole_and_de as v401

    man = pd.read_csv(REV5 / "data" / "upstream_frozen" / "master_physical_leaf_manifest.csv").set_index("physical_leaf_id")
    m5 = pd.read_csv(REV5 / "data" / "stats" / "master_706leaves_v5.csv").set_index("physical_leaf_id")

    fig = plt.figure(figsize=(6.75, 7.65))
    outer = gridspec.GridSpec(3, 1, height_ratios=[1.05, 1.15, 1.85], hspace=0.33)

    ont_ids = [
        ("A", "CACAO_ONT_A"),
        ("B", "CACAO_ONT_B--"),
        ("C", "CACAO_ONT_C----"),
        ("D", stage_d_id),
        ("E", "CACAO_ONT_E19"),
    ]
    fig1_meta = []
    cached_crops = {}
    for stg, lid in ont_ids:
        raw_p = raw_root / man.loc[lid, "primary_jpg_rel"]
        bgr = vt.load_fullres_bgr(raw_p)
        crop, mask, lamp, _ = vt.segment_leaf_fullres(bgr)
        cached_crops[lid] = (crop, mask, lamp, raw_p)

    # --- ROW 1 (Panel a): True-to-scale Stage A-E with centered 2 cm common scale bar ---
    ax_a = fig.add_subplot(outer[0])
    gap_mm = 7.0
    max_h_mm = max(cached_crops[lid][0].shape[0] / vt.PX_PER_MM for _, lid in ont_ids)
    x_cur = 0.0
    c_right_mm = 0.0
    for stg, lid in ont_ids:
        crop, mask, _, raw_p = cached_crops[lid]
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        rgb[mask == 0] = 255
        flipped = str(m5.loc[lid, "petiole_side"]) == "right"
        if flipped:
            rgb = rgb[:, ::-1, :].copy()
        h_px, w_px = rgb.shape[:2]
        w_mm, h_mm = w_px / vt.PX_PER_MM, h_px / vt.PX_PER_MM
        sc = 650.0 / max(h_px, w_px)
        sm = cv2.resize(rgb, (max(1, int(w_px * sc)), max(1, int(h_px * sc))), interpolation=cv2.INTER_AREA)
        ax_a.imshow(sm, extent=[x_cur, x_cur + w_mm, -0.5 * h_mm, 0.5 * h_mm], aspect="equal", interpolation="bilinear")
        a_cm2 = float(m5.loc[lid, "inner_area_mm2"]) / 100.0
        ax_a.text(x_cur + 0.5 * w_mm, 0.5 * max_h_mm + 4.0, f"Stage {stg}\n({a_cm2:.1f} " + r"cm$^{\mathbf{2}}$)",
                  ha="center", va="bottom", fontsize=7.3, fontweight="bold")
        fig1_meta.append({
            "panel": "a", "layout_mode": "true_scale_shared_2cm_centered", "stage": stg, "physical_leaf_id": lid,
            "raw_rel": str(man.loc[lid, "primary_jpg_rel"]), "raw_sha256": sha256_file(raw_p),
            "area_cm2": round(a_cm2, 2), "length_cm": round(w_mm / 10.0, 2), "width_cm": round(h_mm / 10.0, 2),
            "scale_bar_cm": 2.0, "crop_coords_px": f"full_seg_{w_px}x{h_px}",
            "display_transform": "hflip_to_petiole_left_white_bg" if flipped else "identity_rgb_white_bg",
        })
        if stg == "C":
            c_right_mm = x_cur + w_mm
        x_cur += w_mm + gap_mm
    tot_w = x_cur - gap_mm
    # Center the 2 cm (common scale) bar cleanly between Stage C and Stage D (visual center of row)
    sb_cx = c_right_mm + 0.5 * gap_mm
    sb_y = -0.5 * max_h_mm - 5.5
    ax_a.plot([sb_cx - 10.0, sb_cx + 10.0], [sb_y, sb_y], color="black", lw=2.2)
    ax_a.text(sb_cx, sb_y - 2.0, "2 cm (common scale)", ha="center", va="top", fontsize=7.4, fontweight="bold")
    ax_a.set_xlim(-10.0, tot_w + 3.0)
    ax_a.set_ylim(-0.5 * max_h_mm - 16.0, 0.5 * max_h_mm + 24.0)
    ax_a.axis("off")
    ax_a.text(-0.045, 1.08, "a", transform=ax_a.transAxes, fontsize=10.5, fontweight="bold", va="top")

    # --- ROW 2 (Panel b): High-Mag 10x10 mm Stage D vs E ---
    gs_b = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=outer[1], wspace=0.12)
    box_px = int(round(10.0 * vt.PX_PER_MM))
    for idx_de, (lbl_de, lid, fy_c, fx_c) in enumerate([("Stage D", stage_d_id, 0.32, 0.56), ("Stage E", "CACAO_ONT_E19", 0.34, 0.48)]):
        crop, mask, lamp, raw_p = cached_crops[lid]
        ext = v401.extract_vein_mask_with_thresh_scale(crop, mask, lamp, thresh_scale=1.0)
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        cy, cx = int(h * fy_c), int(w * fx_c)
        y0 = max(0, min(h - box_px, cy - box_px // 2))
        x0 = max(0, min(w - box_px, cx - box_px // 2))
        patch_rgb = rgb[y0:y0 + box_px, x0:x0 + box_px].copy()
        patch_vm = ext["vein_mask"][y0:y0 + box_px, x0:x0 + box_px] > 0
        patch_ov = patch_rgb.copy()
        patch_ov[patch_vm] = (0.35 * patch_ov[patch_vm] + 0.65 * np.array([0, 114, 178])).astype(np.uint8)

        ax_raw = fig.add_subplot(gs_b[0, idx_de * 2])
        ax_raw.imshow(patch_rgb)
        sb_px = 2.0 * vt.PX_PER_MM
        ax_raw.plot([14, 14 + sb_px], [box_px - 14, box_px - 14], color="black", lw=2.0)
        ax_raw.text(14 + 0.5 * sb_px, box_px - 22, "2 mm", ha="center", va="bottom", fontsize=7.4, fontweight="bold",
                    bbox=dict(facecolor="white", alpha=0.80, edgecolor="none", pad=0.8))
        acv = float(m5.loc[lid, "areole_cv"])
        ax_raw.set_title(f"{lbl_de}: raw\n(whole-leaf CV={acv:.2f})", fontsize=7.0, pad=3)
        ax_raw.axis("off")
        if idx_de == 0:
            ax_raw.text(-0.14, 1.24, "b", transform=ax_raw.transAxes, fontsize=10.5, fontweight="bold", va="top")

        ax_seg = fig.add_subplot(gs_b[0, idx_de * 2 + 1])
        ax_seg.imshow(patch_ov)
        ax_seg.set_title(f"{lbl_de}: optical mask\n(auto-extracted)", fontsize=7.0, pad=3)
        ax_seg.axis("off")
        fig1_meta.append({
            "panel": "b", "layout_mode": "10x10mm_crop", "stage": lbl_de, "physical_leaf_id": lid,
            "raw_rel": str(man.loc[lid, "primary_jpg_rel"]), "raw_sha256": sha256_file(raw_p),
            "area_cm2": round(float(m5.loc[lid, "inner_area_mm2"]) / 100.0, 2), "whole_leaf_areole_cv": round(acv, 3),
            "scale_bar_cm": 0.2, "crop_coords_px": f"x={x0}:{x0+box_px},y={y0}:{y0+box_px}", "display_transform": "identity_rgb_blue_mask_overlay",
        })

    # --- ROW 3 (Panel c): Size-Matched T. cacao vs C. arabica ---
    gs_c = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=outer[2], width_ratios=[1.0, 1.15], hspace=0.34, wspace=0.16)
    pair_specs = [
        (r"$\mathbfit{T.\ cacao}$ (Stage E)", fig1c_cacao_id, C_CAC),
        (r"$\mathbfit{C.\ arabica}$", fig1c_coffee_id, C_COF),
    ]
    for r_i, (sp_title, lid, sp_col) in enumerate(pair_specs):
        raw_p = raw_root / man.loc[lid, "primary_jpg_rel"]
        bgr = vt.load_fullres_bgr(raw_p)
        crop, mask, _, _ = vt.segment_leaf_fullres(bgr)
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB); rgb[mask == 0] = 255
        flipped_c = str(m5.loc[lid, "petiole_side"]) == "right"
        if flipped_c:
            rgb = rgb[:, ::-1, :].copy()
        h, w = rgb.shape[:2]; sc = 900.0 / max(h, w)
        sm = cv2.resize(rgb, (max(1, int(w * sc)), max(1, int(h * sc))), interpolation=cv2.INTER_AREA)

        ax_p = fig.add_subplot(gs_c[r_i, 0])
        sh, sw = sm.shape[:2]; pad_bot = max(44, int(sh * 0.16))
        sm_pad = np.full((sh + pad_bot, sw, 3), 255, dtype=np.uint8); sm_pad[:sh, :, :] = sm
        ax_p.imshow(sm_pad)
        bar_px = 20.0 * vt.PX_PER_MM * sc
        by0 = sh + pad_bot - 12
        ax_p.plot([sw - bar_px - 14, sw - 14], [by0, by0], color="black", lw=2.0)
        ax_p.text(sw - 0.5 * bar_px - 14, by0 - 8, "2 cm", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
        a_cm2 = float(m5.loc[lid, "inner_area_mm2"]) / 100.0
        ar_lw = float(m5.loc[lid, "leaf_aspect_ratio"])
        ax_p.set_title(f"{sp_title}: {a_cm2:.1f} " + r"cm$^{\mathbf{2}}$, $\mathbfit{L/W}$=" + f"{ar_lw:.2f}", fontsize=7.6, fontweight="bold", pad=3)
        ax_p.axis("off")
        if r_i == 0:
            ax_p.text(-0.12, 1.20, "c", transform=ax_p.transAxes, fontsize=10.5, fontweight="bold", va="top")

        ax_g = fig.add_subplot(gs_c[r_i, 1])
        lf = hc.prepare_canonical_leaf(hc.graph_spec_from_npz(graph_root / f"{lid}.npz", lid))
        b0 = hc.make_baseline_robin(lf, eta_nom=0.50, exponent=4.0, demand_mode="voronoi")
        en_frac = b0["edge_energy"] / max(b0["power_vein"], 1e-30)
        out = lf["outline_mm"]
        if len(out) >= 3:
            ax_g.fill(out[:, 0], out[:, 1], color="#F7F8FA", zorder=0)
            ax_g.plot(out[:, 0], out[:, 1], color="#999999", lw=0.6, zorder=1)
        segs = np.stack([np.column_stack([lf["xs"][lf["eu"]], lf["ys"][lf["eu"]]]), np.column_stack([lf["xs"][lf["ev"]], lf["ys"][lf["ev"]]])], axis=1)
        log_e = np.log10(np.maximum(en_frac, 1e-9))
        ord_e = np.argsort(log_e)
        lw_arr = np.clip((lf["er_um"] / 180.0) ** 1.1, 0.25, 2.2)
        lc = LineCollection(segs[ord_e], array=log_e[ord_e], cmap="inferno", norm=plt.Normalize(-6.5, -1.5), linewidths=lw_arr[ord_e], zorder=2)
        ax_g.add_collection(lc)
        pn = lf["path_nodes"]
        ax_g.plot(lf["xs"][pn], lf["ys"][pn], color="#00E5FF", lw=0.9, ls="--", alpha=0.85, zorder=3)
        cx, cy = hc.homologous_zone_center(lf, "basal_lamina")
        ev10 = hc.evaluate_circular_lesion(lf, cx, cy, 0.10, b0, mode="necrotic")
        circ = Circle((cx, cy), ev10["r_lesion_mm"], facecolor="#0072B2" if ev10["backbone_hit"] == 0 else "#D55E00",
                      edgecolor="black", alpha=0.30, lw=1.0, zorder=4)
        ax_g.add_patch(circ)
        ax_g.set_aspect("equal"); ax_g.invert_yaxis()
        if flipped_c:
            ax_g.set_xlim(out[:, 0].max() + 4, out[:, 0].min() - 4)
        else:
            ax_g.set_xlim(out[:, 0].min() - 4, out[:, 0].max() + 4)
        ax_g.set_ylim(out[:, 1].max() + 4, out[:, 1].min() - 4)
        hit_txt = "Midrib HIT" if ev10["backbone_hit"] else "Midrib spared"
        ax_g.set_title(f"Simulated 10% basal lesion: {hit_txt} (" + r"$\mathbfit{K}_{\mathbf{ret}}$" + f"={ev10['K_ret']:.2f})", fontsize=7.4, fontweight="bold", pad=3)
        ax_g.axis("off")
        if r_i == 1:
            cb = fig.colorbar(lc, ax=ax_g, fraction=0.032, pad=0.02)
            cb.set_label(r"$\log_{10}(e_k / P_{\mathrm{vein}})$", fontsize=7.4)
            cb.ax.tick_params(labelsize=7.0)
        fig1_meta.append({
            "panel": "c", "layout_mode": "matched_specimen_and_simulated_lesion", "stage": sp_title, "physical_leaf_id": lid,
            "raw_rel": str(man.loc[lid, "primary_jpg_rel"]), "raw_sha256": sha256_file(raw_p),
            "area_cm2": round(a_cm2, 2), "aspect_ratio": round(ar_lw, 3),
            "basal10_r_mm": round(ev10["r_lesion_mm"], 2), "basal10_d_bb_mm": round(ev10["dist_to_backbone_mm"], 2),
            "basal10_hit": ev10["backbone_hit"], "basal10_K_ret": round(ev10["K_ret"], 4),
            "scale_bar_cm": 2.0, "crop_coords_px": f"full_seg_{w}x{h}",
            "display_transform": "hflip_to_petiole_left_plus_simulated_overlay" if flipped_c else "identity_rgb_white_bg_plus_simulated_overlay",
        })

    pd.DataFrame(fig1_meta).to_csv(SRC_DIR / "Fig1_specimen_showcase_provenance_v5.csv", index=False)
    save_fig(fig, "Fig1_Specimens_And_Pipeline_V5")
    AXIS_AUDIT["Fig1_specimens_visual_plate"] = {"n_total": len(fig1_meta), "n_finite": len(fig1_meta), "n_nan_dropped": 0, "n_clipped": 0}


# ==============================================================================
# FIGURE 2: Linear-Intensity PSF, 36-Leaf Multigraph Drift (extend='max') & Stress Test
# ==============================================================================
def make_fig2_observability():
    psf = pd.read_csv(REV5 / "data" / "observability" / "forward_linear_psf_limits_v4.csv")
    pdist = pd.read_csv(REV5 / "data" / "observability" / "perturbation_36leaves_distribution_summary_v4.csv")
    pcont = pd.read_csv(REV5 / "data" / "observability" / "perturbation_36leaves_cohort_contrasts_v4.csv")
    aff = pd.read_csv(REV5 / "data" / "observability" / "affine_and_joint_stress_test_v4.csv")
    aff_s = json.loads((REV5 / "data" / "observability" / "affine_and_joint_stress_test_summary_v4.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(6.75, 5.95))
    gs = gridspec.GridSpec(2, 2, hspace=0.48, wspace=0.46)

    axA = fig.add_subplot(gs[0, 0])
    sub = psf[(psf["orientation_deg"] == 0.0) & (psf["subpixel_phase_px"] == 0.0) & (psf["stain_contrast"] == "nominal_0.85")].copy()
    sub.to_csv(SRC_DIR / "Fig2a_linear_psf_limits_v5.csv", index=False)
    for sig, col, mk in [(0.6, C_GRN, "o"), (1.0, C_COF, "s"), (1.5, C_CAC, "^")]:
        s = sub[sub["psf_sigma_px"] == sig].sort_values("true_diam_um")
        axA.plot(s["true_diam_um"], s["measured_diam_um"], marker=mk, lw=1.4, ms=3.8, color=col, label=f"$\\sigma$={sig:.1f} px")
    axA.plot([0, 560], [0, 560], "k--", lw=0.9, alpha=0.7, label="1:1 unbiased")
    axA.axvspan(0, 210, color="#F0E442", alpha=0.18, label=">50% bias ($\\sigma$=1.0)")
    axA.set_xlim(0, 560); axA.set_ylim(0, 780)
    axA.set_xlabel("True synthetic vein diameter (µm)"); axA.set_ylabel("Apparent optical diameter (µm)")
    axA.set_title("Linear-intensity assumed-PSF transfer")
    axA.legend(**LEG_KW, loc="upper left", ncol=2, fontsize=6.8, columnspacing=0.45, handlelength=1.10, handletextpad=0.30)
    add_lbl(axA, "a"); audit_panel("Fig2", "a", axA, sub["true_diam_um"], sub["measured_diam_um"])

    axB = fig.add_subplot(gs[0, 1])
    m_order = ["dv_major", "dv_minor", "loop_density", "areole_cv", "r_max_midrib", "midrib33_K_ret_robin", "K_damaged_robin"]
    m_lbls = ["Major $D_v$", "Minor $D_v$", "Loop dens.", "Areole CV", "Midrib $r$", "Cut $K_{\\mathrm{ret}}$", "$K_{\\mathrm{dmg}}$"]
    p_order = ["gamma_0.65", "gamma_1.65", "exposure_0.60x", "blur_sigma_1.0px", "gauss_noise_sigma_8", "jpeg_Q50", "display_grad_exp_pm25pct", "thresh_minus_15pct", "thresh_plus_15pct"]
    p_lbls = ["Gamma 0.65", "Gamma 1.65", "Exp. 0.60×", "Blur 1.0 px", "Noise $\\sigma$=8", "JPEG Q50", "Grad. ±25%", "Thresh −15%", "Thresh +15%"]
    piv_med = pdist.pivot(index="perturbation", columns="metric", values="median_abs_pct").loc[p_order, m_order]
    piv_med.to_csv(SRC_DIR / "Fig2b_perturbation_36leaf_median_abs_drift_v5.csv")
    mat = piv_med.to_numpy(dtype=float)
    vmax = min(65.0, float(np.nanpercentile(mat, 95)))
    im = axB.imshow(mat, cmap="YlOrRd", vmin=0.0, vmax=vmax, aspect="auto")
    axB.set_xticks(range(len(m_order))); axB.set_xticklabels(m_lbls, rotation=38, ha="right", fontsize=7.2)
    axB.set_yticks(range(len(p_order))); axB.set_yticklabels(p_lbls, fontsize=7.2)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            if np.isfinite(v):
                axB.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=6.8, color="white" if v > 0.58 * vmax else "black")
    # explicit extend='max' arrow showing saturation above P95 cap!
    cb = fig.colorbar(im, ax=axB, extend="max", fraction=0.045, pad=0.03)
    cb.set_label("Median |drift| (%)", fontsize=7.4); cb.ax.tick_params(labelsize=7.0)
    axB.set_title(f"36-leaf median |drift| (cap {vmax:.0f}%)", pad=5)
    add_lbl(axB, "b", x=-0.26, y=1.14)
    AXIS_AUDIT["Fig2_b"] = {"n_total": int(mat.size), "n_finite": int(np.isfinite(mat).sum()), "n_nan_dropped": int((~np.isfinite(mat)).sum()), "n_clipped": 0}

    axC = fig.add_subplot(gs[1, 0])
    p_all_order = ["ORIGINAL"] + p_order; p_all_lbls = ["Original"] + p_lbls
    pc = pcont.set_index("perturbation").loc[p_all_order].reset_index()
    pc.to_csv(SRC_DIR / "Fig2c_perturbation_cohort_contrast_v5.csv", index=False)
    y_i = np.arange(len(pc)); vals = pc["cacao_minus_coffee_Kret_median_pp"].to_numpy()
    lo = vals - pc["cacao_minus_coffee_boot_ci_lo_pp"].to_numpy()
    hi = pc["cacao_minus_coffee_boot_ci_hi_pp"].to_numpy() - vals
    axC.axvline(0, color="black", lw=0.8, ls=":"); axC.axvline(vals[0], color=C_COF, lw=0.9, ls="--", alpha=0.6)
    axC.errorbar(vals, y_i, xerr=[np.maximum(lo, 0), np.maximum(hi, 0)], fmt="o", ms=4.0, lw=1.2, color=C_CAC, ecolor=C_GRY, capsize=2)
    axC.plot(vals[0], 0, "s", ms=5.0, color=C_COF, zorder=5)
    axC.set_yticks(y_i); axC.set_yticklabels(p_all_lbls, fontsize=7.2); axC.invert_yaxis()
    axC.set_xlim(min(-2.0, float(pc["cacao_minus_coffee_boot_ci_lo_pp"].min()) - 3.0), float(pc["cacao_minus_coffee_boot_ci_hi_pp"].max()) + 4.0)
    axC.set_ylim(len(pc) - 0.4, -0.6)
    axC.set_xlabel(r"$\it{T.\ cacao}$ − $\it{C.\ arabica}$ midrib $K_{\mathrm{ret}}$ (pp, 95% CI)")
    axC.set_title("Contrast across perturbations", pad=5)
    add_lbl(axC, "c", x=-0.24, y=1.14)
    audit_panel("Fig2", "c_lo", axC, pc["cacao_minus_coffee_boot_ci_lo_pp"], y_i)
    audit_panel("Fig2", "c_hi", axC, pc["cacao_minus_coffee_boot_ci_hi_pp"], y_i)

    axD = fig.add_subplot(gs[1, 1])
    aff.to_csv(SRC_DIR / "Fig2d_affine_and_joint_stress_test_v5.csv", index=False)
    cats = ["Stage E\n(orig.)", "Affine\nshrink", "Joint\nstress", "Actual\nStage A"]
    dens_meds = [float(aff["orig_loop_density"].median()), float(aff["scaled_loop_density"].median()), float(aff["joint_loop_density"].median()), float(aff_s["actual_stageA_median_loop_density"])]
    acv_meds = [float(aff["orig_areole_cv"].median()), float(aff["scaled_areole_cv"].median()), float(aff["joint_areole_cv"].median()), float(aff_s["actual_stageA_median_areole_cv"])]
    x_d = np.arange(len(cats))
    axD.bar(x_d - 0.19, dens_meds, width=0.36, color=C_COF, alpha=0.85, label="Loop dens. (cm$^{-2}$)")
    axD.set_ylabel("Loop density (cm$^{-2}$)", color=C_COF); axD.tick_params(axis="y", labelcolor=C_COF)
    axD.set_ylim(0, max(dens_meds) * 1.52)
    axD2 = axD.twinx(); axD2.spines["right"].set_visible(True)
    axD2.bar(x_d + 0.19, acv_meds, width=0.36, color=C_CAC, alpha=0.85, label="Areole CV")
    axD2.set_ylabel("Areole CV", color=C_CAC); axD2.tick_params(axis="y", labelcolor=C_CAC)
    axD2.set_ylim(0, max(acv_meds) * 1.48)
    axD.set_xticks(x_d); axD.set_xticklabels(cats, fontsize=7.0); axD.set_xlim(-0.55, 3.55)
    axD.text(0.50, 0.96, f"Affine loses {aff_s['affine_null_median_lost_loop_count_pct']:.1f}% loops\nStress test: loops {aff_s['joint_over_stageA_loop_density_ratio']:.1f}× vs A",
             transform=axD.transAxes, ha="center", va="top", fontsize=6.8, bbox=CALLOUT_BBOX)
    axD.set_title("Affine loop loss & joint stress test")
    add_lbl(axD, "d")
    audit_panel("Fig2", "d_dens", axD, x_d - 0.19, dens_meds)
    audit_panel("Fig2", "d_acv", axD2, x_d + 0.19, acv_meds)
    save_fig(fig, "Fig2_Observability_And_Shrinkage_V5")


# ==============================================================================
# FIGURE 3: Ontogeny Allometry & Unified Closed-Areole Stage D -> E (+ )
# ==============================================================================
def make_fig3_ontogeny_and_de():
    st = json.loads((REV5 / "data" / "stats" / "v5_master_statistics.json").read_text(encoding="utf-8"))
    shr = pd.read_csv(REV5 / "data" / "upstream_frozen" / "ontogeny_roi_shrinkage_87leaves.csv")
    zdf_all = pd.read_csv(REV5 / "data" / "stats" / "de_6zone_unified_areole_stats_v5.csv")
    zdf = zdf_all[zdf_all["metric_definition"] == "D1_closed_primary"].copy()
    de_uni = pd.read_csv(REV5 / "data" / "observability" / "spatial_6zone_DE_unified_areole_90leaves_v4.csv")
    de_comp = pd.read_csv(REV5 / "data" / "stats" / "de_whole_leaf_legacy_vs_D1_comparison_v5.csv")

    fig = plt.figure(figsize=(6.75, 6.05))
    gs = gridspec.GridSpec(2, 2, hspace=0.48, wspace=0.46)

    axA = fig.add_subplot(gs[0, 0])
    ad = shr[shr["stage"].isin(["A", "B", "C", "D"])].copy()
    ad["log_clr"] = np.log10(ad["cleared_inner13_area_mm2"])
    ad["log_fr"] = np.log10(ad["fresh_area_mm2"])
    ad["log_lp"] = np.log10(np.maximum(ad["betti_1_loops"], 1.0))
    ad[["physical_leaf_id", "stage", "log_clr", "log_fr", "log_lp"]].to_csv(SRC_DIR / "Fig3a_ontogeny_superlinear_allometry_v5.csv", index=False)
    axA.scatter(ad["log_clr"], ad["log_lp"], s=14, alpha=0.65, color=C_COF, label=f"Cleared ($\\beta$={st['ontogeny_and_shrinkage']['AD_cleared_inner_ols']['ols_slope']:.2f})")
    axA.scatter(ad["log_fr"], ad["log_lp"], s=14, alpha=0.65, marker="^", color=C_CAC, label=f"Fresh ($\\beta$={st['ontogeny_and_shrinkage']['AD_fresh_whole_ols']['ols_slope']:.2f})")
    for xcol, col in [("log_clr", C_COF), ("log_fr", C_CAC)]:
        xs_l = np.linspace(ad[xcol].min(), ad[xcol].max(), 50)
        b, a_int = np.polyfit(ad[xcol], ad["log_lp"], 1)
        axA.plot(xs_l, a_int + b * xs_l, color=col, lw=1.4)
    x_ref = np.linspace(ad["log_clr"].min(), ad["log_fr"].max(), 50)
    axA.plot(x_ref, ad["log_lp"].median() + 1.0 * (x_ref - ad["log_clr"].median()), "k:", lw=1.0, label="Isometry ($\\beta$=1)")
    all_x = np.concatenate([ad["log_clr"], ad["log_fr"]])
    axA.set_xlim(all_x.min() - 0.12, all_x.max() + 0.12); axA.set_ylim(ad["log_lp"].min() - 0.25, ad["log_lp"].max() + 0.42)
    axA.set_xlabel("$\\log_{10}$(Leaf area, mm$^2$)"); axA.set_ylabel("$\\log_{10}$(Closed loops, $\\beta_1$)")
    axA.set_title(r"Stage A–D loop scaling ($\mathbfit{n}$=58)", pad=5)
    axA.legend(**LEG_KW, loc="upper left", fontsize=6.8, handletextpad=0.30)
    p_c = st["ontogeny_and_shrinkage"]["AD_cleared_inner_ols"]["p_beta_gt_1_onesided"]
    p_f = st["ontogeny_and_shrinkage"]["AD_fresh_whole_ols"]["p_beta_gt_1_onesided"]
    axA.text(0.96, 0.05, f"$H_0$: $\\beta$=1\nCleared $P$={p_c:.1e}\nFresh $P$={p_f:.1e}", transform=axA.transAxes, ha="right", va="bottom", fontsize=6.8, bbox=CALLOUT_BBOX)
    add_lbl(axA, "a"); audit_panel("Fig3", "a_clr", axA, ad["log_clr"], ad["log_lp"]); audit_panel("Fig3", "a_fr", axA, ad["log_fr"], ad["log_lp"])

    axB = fig.add_subplot(gs[0, 1])
    z_order = ["basal_prox", "basal_dist", "mid_prox", "mid_dist", "apical_prox", "apical_dist"]
    z_lbls = ["Basal\nprox.", "Basal\ndist.", "Mid\nprox.", "Mid\ndist.", "Apical\nprox.", "Apical\ndist."]
    z24 = zdf[zdf["comparison"] == "D24_vs_E24"].set_index("zone").loc[z_order]
    z25 = zdf[zdf["comparison"] == "D24_vs_E25"].set_index("zone").loc[z_order]
    zdf_all.to_csv(SRC_DIR / "Fig3b_6zone_unified_areole_DE_v5.csv", index=False)
    x_z = np.arange(len(z_order)); w_z = 0.25
    axB.bar(x_z - w_z, z24["median_D"], width=w_z, color=C_SKY, label="D (2024)")
    axB.bar(x_z, z24["median_E"], width=w_z, color=C_CAC, label="E (2024)")
    axB.bar(x_z + w_z, z25["median_E"], width=w_z, color=C_GRN, label="E (2025)")
    ymax_b = max(float(z24["median_D"].max()), float(z25["median_E"].max())) * 1.78
    for i, zn in enumerate(z_order):
        q24 = float(z24.loc[zn, "q_bh6_adj"])
        st_s = "***" if q24 < 0.001 else ("**" if q24 < 0.01 else ("*" if q24 < 0.05 else "ns"))
        axB.text(i, max(z24.loc[zn, "median_D"], z24.loc[zn, "median_E"]) + 0.05, st_s, ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    axB.set_xticks(x_z); axB.set_xticklabels(z_lbls, fontsize=7.1); axB.set_xlim(-0.55, 5.55); axB.set_ylim(0, ymax_b)
    axB.set_ylabel("Closed-areole CV (D1, median)"); axB.set_title("6-zone Stage D–E (closed D1, adj.)")
    axB.legend(**LEG_KW, loc="upper center", ncol=3, fontsize=6.8, columnspacing=0.42, handlelength=0.85, handletextpad=0.24)
    add_lbl(axB, "b"); audit_panel("Fig3", "b_D", axB, x_z - w_z, z24["median_D"]); audit_panel("Fig3", "b_E25", axB, x_z + w_z, z25["median_E"])

    axC = fig.add_subplot(gs[1, 0])
    wl = de_uni.drop_duplicates("physical_leaf_id").copy()
    wl[["physical_leaf_id", "cohort_de", "whole_meso_sigma_hf", "whole_vein_meso_delta_od", "whole_image_contrast_hf_ratio"]].to_csv(SRC_DIR / "Fig3c_image_contrast_hf_ratio_90leaves_v5.csv", index=False)
    cohs = ["SCA6_D_2024", "SCA6_E_2024", "SCA6_E_2025"]; clbls = ["D 2024\n(ISO 100)", "E 2024\n(ISO 100)", "E 2025\n(ISO 800)"]; ccols = [C_SKY, C_CAC, C_GRN]
    all_snr = []
    for i, (ck, cc) in enumerate(zip(cohs, ccols)):
        v = wl[wl["cohort_de"] == ck]["whole_image_contrast_hf_ratio"].dropna().to_numpy()
        all_snr.append((np.full(len(v), i), v))
        axC.boxplot([v], positions=[i], widths=0.45, patch_artist=True, showfliers=False, medianprops=dict(color="black", lw=1.4), boxprops=dict(facecolor=cc, alpha=0.55))
        axC.scatter(i + np.random.default_rng(100 + i).uniform(-0.14, 0.14, len(v)), v, s=10, color=cc, alpha=0.65, edgecolors="none")
    ys_c = np.concatenate([a[1] for a in all_snr]); xs_c = np.concatenate([a[0] for a in all_snr])
    axC.set_xticks([0, 1, 2]); axC.set_xticklabels(clbls, fontsize=7.4); axC.set_xlim(-0.55, 2.55)
    axC.set_ylim(min(0.0, float(ys_c.min()) - 4.0), float(ys_c.max()) * 1.12)
    axC.set_ylabel("Image contrast / HF-noise ($\\Delta\\mathrm{OD} / \\sigma_{\\mathrm{HF}}$)")
    axC.set_title("Vein–mesophyll contrast proxy", pad=5)
    add_lbl(axC, "c"); audit_panel("Fig3", "c", axC, xs_c, ys_c)

    axD = fig.add_subplot(gs[1, 1])
    cv_leg = st["stage_DE_heterogeneity"]["legacy_primary"]["cv_and_lodo_and_E2025_recall"]
    cv_d1 = st["stage_DE_heterogeneity"]["D1_closed_whole_leaf_sensitivity"]["cv_and_lodo_and_E2025_recall"]
    m_keys = ["areole_cv_only", "geometry_only", "od_only", "combined"]
    m_names = ["Areole\nCV", "Geometry\n(6 feat.)", "OD only\n(2 feat.)", "Combined\n(8 feat.)"]
    auc5 = [cv_leg[k]["oof_auc_5fold_n54"] for k in m_keys]
    lodo = [cv_leg[k]["verified_date_lodo_auc"] for k in m_keys]
    rec25 = [cv_leg[k]["stageE2025_recall_same_def"] for k in m_keys]
    d1_lodo_a = float(cv_d1["areole_cv_only"]["verified_date_lodo_auc"])
    d1_rec_a = float(cv_d1["areole_cv_only"]["stageE2025_recall_same_def"])
    n_lodo = int(cv_leg["areole_cv_only"]["verified_date_lodo_n"])
    de_comp.to_csv(SRC_DIR / "Fig3d_DE_legacy_and_D1_lodo38_v5.csv", index=False)

    xd = np.arange(len(m_keys)); wd = 0.25
    axD.bar(xd - wd, auc5, width=wd, color=C_COF, label=r"5-fold ($\it{n}$=54)")
    axD.bar(xd, lodo, width=wd, color=C_AMB, label=rf"LODO ($\it{{n}}$={n_lodo})")
    axD.bar(xd + wd, rec25, width=wd, color=C_GRN, label=r"2025 E ($\it{n}$=75)")
    # overlay exact D1 closed whole-leaf LODO & same-def n=36 recall as distinct white-filled diamonds!
    axD.scatter([0.0, wd], [d1_lodo_a, d1_rec_a], marker="D", s=26, facecolor="white", edgecolor="black", lw=0.9, zorder=5, label=f"D1 (LODO {d1_lodo_a:.3f})")
    # v1.0 FIX: place 'AUC chance (0.5)' cleanly in right-hand open whitespace OUTSIDE all bars (zero overlap!)
    axD.axhline(0.5, color="black", lw=0.75, ls=":")
    axD.text(3.45, 0.50, "AUC\nchance\n(0.5)", ha="left", va="center", fontsize=6.7, style="italic",
             bbox=dict(facecolor="white", edgecolor="none", alpha=0.90, pad=0.4))
    axD.set_xticks(xd); axD.set_xticklabels(["Areole\nCV", "Geom.\n(6 feat.)", "OD only\n(2 feat.)", "Comb.\n(8 feat.)"], fontsize=6.9); axD.set_xlim(-0.55, 4.25)
    axD.set_ylim(0.0, 1.48); axD.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axD.set_ylabel("Score (AUC or Stage E recall)"); axD.set_title("Stage D–E classification")
    axD.legend(**LEG_KW, loc="upper center", ncol=2, fontsize=6.7, columnspacing=0.42, handlelength=0.85, handletextpad=0.24)
    add_lbl(axD, "d")
    audit_panel("Fig3", "d_auc5", axD, xd - wd, auc5)
    audit_panel("Fig3", "d_lodo", axD, xd, lodo)
    audit_panel("Fig3", "d_rec25", axD, xd + wd, rec25)
    audit_panel("Fig3", "d_D1_overlay", axD, [0.0, wd], [d1_lodo_a, d1_rec_a])
    save_fig(fig, "Fig3_StageDE_Heterogeneity_V5")


# ==============================================================================
# FIGURE 4: Genotypes, Aligned Cross-Year TOST, Overlap & Sensitivity (Multigraph)
# ==============================================================================
def make_fig4_genotypes_and_species():
    master = pd.read_csv(REV5 / "data" / "stats" / "master_706leaves_v5.csv")
    tost = pd.read_csv(REV5 / "data" / "stats" / "tost_crossyear_aligned_v5.csv")
    slopes = pd.read_csv(REV5 / "data" / "stats" / "species_x_area_slope_diagnostics_v5.csv").set_index("endpoint")

    fig = plt.figure(figsize=(6.75, 6.00))
    gs = gridspec.GridSpec(2, 2, hspace=0.48, wspace=0.46)

    axA = fig.add_subplot(gs[0, 0])
    c3g = master[master["dataset"] == "cacao_3genotypes"].copy()
    sd = c3g[(c3g["genotype"].isin(["ICS1", "SCA6"])) & (c3g["capture_date"].isin(["2025-05-30", "2025-05-31", "2025-06-08"]))].copy()
    ccn = c3g[c3g["genotype"] == "CCN51"].copy()
    c3g[["physical_leaf_id", "genotype", "capture_date", "log10_K_spec", "midrib33_K_ret_eta050"]].to_csv(SRC_DIR / "Fig4a_cacao_genotypes_v5.csv", index=False)
    grps = [("ICS 1\n(same-day)", sd[sd["genotype"] == "ICS1"]["log10_K_spec"].to_numpy(), C_GRN),
            ("SCA 6\n(same-day)", sd[sd["genotype"] == "SCA6"]["log10_K_spec"].to_numpy(), C_PUR),
            ("CCN 51*\n(disj. dates)", ccn["log10_K_spec"].to_numpy(), C_AMB)]
    xs_a, ys_a = [], []
    for i, (gl, vals, col) in enumerate(grps):
        axA.boxplot([vals], positions=[i], widths=0.45, patch_artist=True, showfliers=False, medianprops=dict(color="black", lw=1.3), boxprops=dict(facecolor=col, alpha=0.55))
        axA.scatter(i + np.random.default_rng(200 + i).uniform(-0.14, 0.14, len(vals)), vals, s=8, color=col, alpha=0.55, edgecolors="none")
        xs_a.append(np.full(len(vals), i)); ys_a.append(vals)
    ys_all_a = np.concatenate(ys_a)
    axA.set_xticks([0, 1, 2]); axA.set_xticklabels([g[0] for g in grps], fontsize=7.3); axA.set_xlim(-0.55, 2.55)
    axA.set_ylim(float(ys_all_a.min()) - 0.15, float(ys_all_a.max()) + 0.20)
    axA.set_ylabel("$\\log_{10}(K_{\\mathrm{spec}})$ (model units)"); axA.set_title(r"Intraspecific $\mathbfit{T.\ cacao}$", pad=5)
    add_lbl(axA, "a"); audit_panel("Fig4", "a", axA, np.concatenate(xs_a), ys_all_a)

    axB = fig.add_subplot(gs[0, 1])
    ta = tost[tost["estimand"] == "area_adjusted_hc3"].copy().reset_index(drop=True)
    ta.to_csv(SRC_DIR / "Fig4b_aligned_tost_crossyear_v5.csv", index=False)
    ta["b_norm"] = ta["beta_2025_minus_2024"] / ta["equiv_bound_delta"]
    ta["lo_norm"] = ta["ci90_lo"] / ta["equiv_bound_delta"]; ta["hi_norm"] = ta["ci90_hi"] / ta["equiv_bound_delta"]
    lbl_map = {"midrib33_K_ret_eta050": "Cut $K_{\\mathrm{ret}}$ (±5 pp)", "dv_total_mm_per_mm2": "Total $D_v$ (±0.25)",
               "loop_density_per_cm2": "Loop dens. (±20)", "log10_K_spec": "$\\log_{10} K_{\\mathrm{spec}}$ (±0.15)", "areole_cv": "Areole CV (±0.15)"}
    yb = np.arange(len(ta))
    axB.axvspan(-1.0, 1.0, color=C_GRN, alpha=0.14); axB.axvline(0.0, color="black", lw=0.7, ls=":")
    axB.axvline(-1.0, color=C_GRN, lw=0.8, ls="--"); axB.axvline(1.0, color=C_GRN, lw=0.8, ls="--")
    for i, r in ta.iterrows():
        axB.errorbar(r["b_norm"], i, xerr=[[max(0, r["b_norm"] - r["lo_norm"])], [max(0, r["hi_norm"] - r["b_norm"])]],
                     fmt="o", ms=4.5, lw=1.3, color=C_GRN if r["equiv_supported_alpha005"] else C_CAC, capsize=2.5)
    axB.set_yticks(yb); axB.set_yticklabels([lbl_map.get(m, m) for m in ta["metric"]], fontsize=7.2); axB.invert_yaxis()
    axB.set_xlim(min(-1.35, float(ta["lo_norm"].min()) - 0.25), max(1.35, float(ta["hi_norm"].max()) + 0.25))
    axB.set_ylim(len(ta) - 0.4, -0.6); axB.set_xlabel("Area-adj. $\\beta_{2025-2024} / \\delta$ (90% CI)")
    axB.set_title(r"Cross-year SCA 6 TOST ($\mathbfit{n}$=104)", pad=5)
    add_lbl(axB, "b", x=-0.30, y=1.14); audit_panel("Fig4", "b_lo", axB, ta["lo_norm"], yb); audit_panel("Fig4", "b_hi", axB, ta["hi_norm"], yb)

    axC = fig.add_subplot(gs[1, 0])
    ov = master[(((master["species"] == "Theobroma_cacao") & (master["stage"] == "E")) | (master["species"] == "Coffea_arabica")) & master["inner_area_mm2"].between(2500, 8500)].copy()
    ov[["physical_leaf_id", "species", "inner_area_mm2", "log10_area", "midrib33_K_ret_eta050", "log10_K_spec"]].to_csv(SRC_DIR / "Fig4c_species_x_area_overlap332_v5.csv", index=False)
    for sp, col, lbl in [("Theobroma_cacao", C_CAC, r"$\it{T.\ cacao}$"), ("Coffea_arabica", C_COF, r"$\it{C.\ arabica}$")]:
        s = ov[ov["species"] == sp]
        axC.scatter(s["inner_area_mm2"] / 100.0, s["midrib33_K_ret_eta050"], s=11, alpha=0.50, color=col, edgecolors="none", label=lbl)
        xs_f = np.linspace(25, 85, 50); b_s, a_s = np.polyfit(np.log10(s["inner_area_mm2"]), s["midrib33_K_ret_eta050"], 1)
        axC.plot(xs_f, a_s + b_s * np.log10(xs_f * 100.0), color=col, lw=1.6)
    axC.set_xlim(22, 88); axC.set_ylim(0.0, 1.03); axC.set_xlabel("Cleared inner blade area (cm$^2$)")
    axC.set_ylabel("Midrib-cut $K_{\\mathrm{ret}}$ ($s$=0.33)"); axC.set_title(r"Overlap ($\mathbfit{n}$=332, multigraph)")
    axC.legend(**LEG_KW, loc="lower right", fontsize=6.9, handletextpad=0.3)
    p_int = float(slopes.loc["midrib33_K_ret_eta050", "interaction_p_hc3"])
    axC.text(0.04, 0.06, f"Species×Area $P$={p_int:.3f}", transform=axC.transAxes, fontsize=6.8, bbox=CALLOUT_BBOX)
    add_lbl(axC, "c"); audit_panel("Fig4", "c", axC, ov["inner_area_mm2"] / 100.0, ov["midrib33_K_ret_eta050"])

    axD = fig.add_subplot(gs[1, 1])
    cond_specs = [(r"$\eta$=0.05", "midrib33_K_ret_eta005"), (r"$\eta$=0.50*", "midrib33_K_ret_eta050"), (r"$\eta$=2.00", "midrib33_K_ret_eta200"),
                  ("$r^3$ law", "midrib33_K_ret_r3"), ("EdgeLen", "midrib33_K_ret_edgelen"), ("Common $g_{\\mathrm{ox}}$", "midrib33_K_ret_common_gox"),
                  ("$s$=0.20", "midrib20_K_ret_eta050"), ("$s$=0.67", "midrib67_K_ret_eta050")]
    d_rows = []
    xd = np.arange(len(cond_specs))
    for cl, col in cond_specs:
        vc = ov[ov["species"] == "Theobroma_cacao"][col].to_numpy(); vf = ov[ov["species"] == "Coffea_arabica"][col].to_numpy()
        d_rows.append({"condition": cl, "cacao_med": np.median(vc), "cacao_q25": np.percentile(vc, 25), "cacao_q75": np.percentile(vc, 75),
                       "coffee_med": np.median(vf), "coffee_q25": np.percentile(vf, 25), "coffee_q75": np.percentile(vf, 75)})
    ddf = pd.DataFrame(d_rows); ddf.to_csv(SRC_DIR / "Fig4d_sensitivity_grid_overlap332_v5.csv", index=False)
    axD.errorbar(xd - 0.14, ddf["cacao_med"], yerr=[ddf["cacao_med"] - ddf["cacao_q25"], ddf["cacao_q75"] - ddf["cacao_med"]], fmt="o", ms=4.2, lw=1.2, color=C_CAC, capsize=2, label=r"$\it{T.\ cacao}$")
    axD.errorbar(xd + 0.14, ddf["coffee_med"], yerr=[ddf["coffee_med"] - ddf["coffee_q25"], ddf["coffee_q75"] - ddf["coffee_med"]], fmt="s", ms=4.2, lw=1.2, color=C_COF, capsize=2, label=r"$\it{C.\ arabica}$")
    axD.set_xticks(xd); axD.set_xticklabels([c[0] for c in cond_specs], rotation=35, ha="right", fontsize=7.1)
    axD.set_xlim(-0.55, len(cond_specs) - 0.45); axD.set_ylim(0.0, 1.05)
    axD.set_ylabel("Midrib-cut $K_{\\mathrm{ret}}$ (med., IQR)"); axD.set_title("Model sensitivity (*primary)", pad=5)
    axD.legend(**LEG_KW, loc="lower left", fontsize=6.8, handletextpad=0.35)
    add_lbl(axD, "d"); audit_panel("Fig4", "d_cac", axD, xd - 0.14, ddf["cacao_q75"]); audit_panel("Fig4", "d_cof", axD, xd + 0.14, ddf["coffee_q25"])
    save_fig(fig, "Fig4_TwoSpecies_Scale_Reversal_V5")


# ==============================================================================
# FIGURE 5: 42-Cond Heatmap (1-decimal |v|<1), Hit Prob, Backbone Distance & Exposure x Consequence
# ==============================================================================
def make_fig5_damage_geometry():
    c42 = pd.read_csv(REV5 / "data" / "hydraulics" / "damage_42cond_paired_contrasts_5pct_v4.csv")
    mc_raw = pd.read_csv(REV5 / "data" / "hydraulics" / "damage_multicenter_raw_v4.csv")
    mc_js = json.loads((REV5 / "data" / "stats" / "multicenter_breach_models_v5.json").read_text(encoding="utf-8"))
    exp_df = pd.read_csv(REV5 / "data" / "counterfactuals" / "exposure_consequence_absflow_decomposition_v4.csv")

    fig = plt.figure(figsize=(6.75, 6.20))
    gs = gridspec.GridSpec(2, 2, hspace=0.50, wspace=0.54)

    axA = fig.add_subplot(gs[0, 0])
    z_order = ["basal_midrib", "mid_midrib", "apical_midrib", "basal_lamina", "mid_lamina", "apical_lamina"]
    z_lbls = ["Basal mid.", "Mid mid.", "Apical mid.", "Basal lam.", "Mid lam.", "Apical lam."]
    s_order = [0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.35]
    piv_d = c42.pivot(index="zone", columns="nominal_area_frac", values="paired_median_diff_pp").loc[z_order, s_order]
    piv_q = c42.pivot(index="zone", columns="nominal_area_frac", values="q_bh42_wilcoxon").loc[z_order, s_order]
    c42.to_csv(SRC_DIR / "Fig5a_42cond_paired_contrasts_5pct_v5.csv", index=False)
    mat = piv_d.to_numpy(dtype=float); qmat = piv_q.to_numpy(dtype=float); vmax = max(25.0, float(np.nanmax(np.abs(mat))))
    im = axA.imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    axA.set_xticks(range(len(s_order))); axA.set_xticklabels([f"{s*100:g}%" for s in s_order], fontsize=7.3)
    axA.set_yticks(range(len(z_order))); axA.set_yticklabels(z_lbls, fontsize=7.3)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]; star = "*" if qmat[i, j] < 0.05 else ""
            # 1 decimal place for small effects |v| < 1.0 pp (clean 0.0 when |v|<0.05)
            if abs(v) < 0.05:
                txt = f"0.0{star}"
            elif abs(v) < 1.0:
                txt = f"{v:+.1f}{star}"
            else:
                txt = f"{v:+.0f}{star}"
            axA.text(j, i, txt, ha="center", va="center", fontsize=6.8, color="white" if abs(v) > 0.52 * vmax else "black")
    cb = fig.colorbar(im, ax=axA, fraction=0.045, pad=0.03); cb.set_label("Paired med. $\\Delta K_{\\mathrm{ret}}$ (pp)", fontsize=7.2); cb.ax.tick_params(labelsize=7.0)
    axA.set_xlabel("Nominal lesion area (% blade)"); axA.set_title("42 paired contrasts (" + r"$\mathbfit{n}$=" + f"{int(c42['n_pairs'].iloc[0])} pairs)", pad=5)
    add_lbl(axA, "a", x=-0.26, y=1.14); AXIS_AUDIT["Fig5_a"] = {"n_total": 42, "n_finite": int(np.isfinite(mat).sum()), "n_nan_dropped": 0, "n_clipped": 0}

    axB = fig.add_subplot(gs[0, 1])
    hb = pd.DataFrame(mc_js["hit_prob_by_scale_5pct_pairs"])
    hb.to_csv(SRC_DIR / "Fig5b_multicenter_hit_prob_by_scale_v5.csv", index=False)
    xs_b = hb["nominal_area_frac"].to_numpy() * 100.0
    axB.plot(xs_b, hb["cacao_mean_hit_prob"] * 100.0, "o-", color=C_CAC, lw=1.6, ms=4.4, label=r"$\it{T.\ cacao}$ ($L/W$=2.93)")
    axB.plot(xs_b, hb["coffee_mean_hit_prob"] * 100.0, "s-", color=C_COF, lw=1.6, ms=4.4, label=r"$\it{C.\ arabica}$ ($L/W$=1.98)")
    axB.fill_between(xs_b, hb["coffee_mean_hit_prob"] * 100.0, hb["cacao_mean_hit_prob"] * 100.0, color=C_AMB, alpha=0.18, label="Geometry hit-prob. gap")
    axB.set_xscale("log"); axB.set_xticks([0.5, 1, 2, 5, 10, 20, 35]); axB.set_xticklabels(["0.5", "1", "2", "5", "10", "20", "35"], fontsize=7.3)
    axB.set_xlim(0.42, 42.0); axB.set_ylim(-2.0, 108.0)
    axB.set_xlabel("Nominal lesion area (% blade)"); axB.set_ylabel("Midrib hit probability (%)")
    axB.set_title("18-center simulated midrib hit rate")
    axB.legend(**LEG_KW, loc="upper left", fontsize=6.9, handletextpad=0.35)
    add_lbl(axB, "b"); audit_panel("Fig5", "b_cac", axB, xs_b, hb["cacao_mean_hit_prob"] * 100.0); audit_panel("Fig5", "b_cof", axB, xs_b, hb["coffee_mean_hit_prob"] * 100.0)

    axC = fig.add_subplot(gs[1, 0])
    mc_p = mc_raw.copy()
    mc_p["is_overflow"] = mc_p["r_over_d_true"] >= 8.0
    mc_p["is_prehit_exc"] = (mc_p["backbone_hit"] == 0) & (mc_p["K_ret"] <= 0.90)
    x_over_pos = 11.5
    mc_p["x_plot"] = np.where(mc_p["is_overflow"], x_over_pos, np.maximum(mc_p["r_over_d_true"], 0.05))
    n_over = int(mc_p["is_overflow"].sum())
    n_exc = int(mc_p["is_prehit_exc"].sum())

    bins = np.geomspace(0.05, 8.0, 15)
    b_rows = []
    plotted_x_all, plotted_y_all = [], []
    n_binned_total = 0
    for sp, col, lbl, x_jit in [("Theobroma_cacao", C_CAC, r"$\it{T.\ cacao}$", -0.7), ("Coffea_arabica", C_COF, r"$\it{C.\ arabica}$", 0.7)]:
        s = mc_p[mc_p["species"] == sp]
        s_bg = s[(~s["is_prehit_exc"]) & (~s["is_overflow"])].iloc[::10]
        axC.scatter(s_bg["x_plot"], s_bg["K_ret"], s=3.5, alpha=0.14, color=col, edgecolors="none", zorder=1)
        plotted_x_all.append(s_bg["x_plot"].to_numpy()); plotted_y_all.append(s_bg["K_ret"].to_numpy())
        s_ex = s[s["is_prehit_exc"]]
        axC.scatter(s_ex["x_plot"], s_ex["K_ret"], s=6.8, alpha=0.55, marker="D", color=col, edgecolors="black", lw=0.25, zorder=2)
        plotted_x_all.append(s_ex["x_plot"].to_numpy()); plotted_y_all.append(s_ex["K_ret"].to_numpy())

        bx, bmed, b25, b75 = [], [], [], []
        for k_b in range(len(bins) - 1):
            m_b = (~s["is_overflow"]) & (s["x_plot"] >= bins[k_b]) & (s["x_plot"] < bins[k_b + 1])
            cnt = int(m_b.sum())
            if cnt >= 10:
                n_binned_total += cnt
                bv = s.loc[m_b, "K_ret"].to_numpy()
                xc = float(np.sqrt(bins[k_b] * bins[k_b + 1]))
                bx.append(xc); bmed.append(np.median(bv)); b25.append(np.percentile(bv, 25)); b75.append(np.percentile(bv, 75))
                b_rows.append({"species": sp, "bin_type": "log_interior_n_ge_10", "r_over_d_center": round(xc, 4), "n_obs": cnt, "median_Kret": round(float(np.median(bv)), 4), "q25": round(float(np.percentile(bv, 25)), 4), "q75": round(float(np.percentile(bv, 75)), 4)})
        axC.plot(bx, bmed, "o-", color=col, lw=1.6, ms=3.4, label=lbl, zorder=4)
        axC.fill_between(bx, b25, b75, color=col, alpha=0.18, zorder=3)
        plotted_x_all.append(np.array(bx)); plotted_y_all.append(np.array(bmed))

        ov_v = s[s["is_overflow"]]["K_ret"].to_numpy()
        if len(ov_v):
            n_binned_total += len(ov_v)
            x_ov = x_over_pos + x_jit
            om, o25, o75 = float(np.median(ov_v)), float(np.percentile(ov_v, 25)), float(np.percentile(ov_v, 75))
            axC.errorbar([x_ov], [om], yerr=[[om - o25], [o75 - om]], fmt="s", ms=4.2, lw=1.3, color=col, capsize=2, zorder=5)
            plotted_x_all.append(np.array([x_ov, x_ov])); plotted_y_all.append(np.array([o25, o75]))
            b_rows.append({"species": sp, "bin_type": "overflow_ge8", "r_over_d_center": x_over_pos, "n_obs": int(len(ov_v)), "median_Kret": round(om, 4), "q25": round(o25, 4), "q75": round(o75, 4)})

    pd.DataFrame(b_rows).to_csv(SRC_DIR / "Fig5c_true_backbone_distance_curves_v5.csv", index=False)
    axC.axvline(1.0, color="black", lw=0.95, ls="--")
    axC.axvline(8.5, color="#888888", lw=0.8, ls=":")
    axC.annotate("Contact ($r=d_{\\mathrm{bb}}$)", xy=(1.0, 0.14), xytext=(1.30, 0.05), fontsize=6.8, ha="left", va="bottom",
                 bbox=CALLOUT_BBOX, arrowprops=dict(arrowstyle="->", lw=0.75, color="black"))
    axC.set_xscale("log")
    axC.set_xticks([0.1, 0.3, 1.0, 3.0, x_over_pos])
    axC.set_xticklabels(["0.1", "0.3", "1", "3", f"≥8\n({n_over})"], fontsize=7.0)
    axC.set_xlim(0.045, 16.5); axC.set_ylim(0.0, 1.05)
    axC.set_xlabel("True ratio $r_{\\mathrm{lesion}} / d_{\\mathrm{bb}}$ (bins $n\\geq 10$)")
    axC.set_ylabel("Conductance retention ($K_{\\mathrm{ret}}$)")
    axC.set_title(f"Backbone distance ({n_exc} pre-hit exc.)", pad=5)
    axC.legend(**LEG_KW, loc="lower left", fontsize=6.9, handletextpad=0.30)
    add_lbl(axC, "c")
    audit_panel("Fig5", "c_exact_plotted", axC, np.concatenate(plotted_x_all), np.concatenate(plotted_y_all))
    AXIS_AUDIT["Fig5_c_exact_plotted"]["binned_obs_represented"] = int(n_binned_total)
    AXIS_AUDIT["Fig5_c_exact_plotted"]["total_lesions"] = int(len(mc_p))

    axD = fig.add_subplot(gs[1, 1])
    exp_df.to_csv(SRC_DIR / "Fig5d_exposure_consequence_decomp_v5.csv", index=False)
    xs_d = exp_df["nominal_area_frac"].to_numpy() * 100.0
    dkr = exp_df["diff_E_Kret_pp"].to_numpy()
    dkr_lo = dkr - exp_df["diff_E_Kret_ci_lo_pp"].to_numpy()
    dkr_hi = exp_df["diff_E_Kret_ci_hi_pp"].to_numpy() - dkr
    kr_rat = exp_df["ratio_E_Kspec_cacao_over_coffee"].to_numpy()
    kr_lo = kr_rat - exp_df["ratio_E_Kspec_ci_lo"].to_numpy()
    kr_hi = exp_df["ratio_E_Kspec_ci_hi"].to_numpy() - kr_rat

    axD.axhline(0.0, color=C_CAC, lw=0.75, ls=":", alpha=0.7)
    l1 = axD.errorbar(xs_d * 0.96, dkr, yerr=[np.maximum(dkr_lo, 0), np.maximum(dkr_hi, 0)], fmt="o-", ms=4.0, lw=1.4, color=C_CAC, capsize=2, label=r"$\Delta \mathrm{E}[K_{\mathrm{ret}}]$ (pp)")
    axD.set_ylabel(r"$\mathrm{E}[K_{\mathrm{ret}}]$ Cacao − Coffee (pp)", color=C_CAC)
    axD.tick_params(axis="y", labelcolor=C_CAC)
    axD.set_ylim(min(-6.0, float(exp_df["diff_E_Kret_ci_lo_pp"].min()) - 2.5), float(exp_df["diff_E_Kret_ci_hi_pp"].max()) + 4.5)

    axD2 = axD.twinx(); axD2.spines["right"].set_visible(True)
    axD2.axhline(1.0, color=C_COF, lw=0.75, ls="--", alpha=0.6)
    l2 = axD2.errorbar(xs_d * 1.04, kr_rat, yerr=[np.maximum(kr_lo, 0), np.maximum(kr_hi, 0)], fmt="s-", ms=4.0, lw=1.4, color=C_COF, capsize=2, label=r"$\mathrm{E}[K_{\mathrm{spec,dmg}}]$ ratio")
    axD2.set_ylabel(r"$\mathrm{E}[K_{\mathrm{spec,dmg}}]$ Cacao / Coffee", color=C_COF)
    axD2.tick_params(axis="y", labelcolor=C_COF)
    axD2.set_ylim(max(0.2, float(exp_df["ratio_E_Kspec_ci_lo"].min()) - 0.12), float(exp_df["ratio_E_Kspec_ci_hi"].max()) + 0.20)

    axD.set_xscale("log"); axD.set_xticks([0.5, 1, 2, 5, 10, 20, 35]); axD.set_xticklabels(["0.5", "1", "2", "5", "10", "20", "35"], fontsize=7.3)
    axD.set_xlim(0.40, 44.0); axD.set_xlabel("Nominal lesion area (% blade)")
    axD.set_title("Exposure × Consequence (82 pairs)", pad=5)
    axD.legend([l1, l2], [r"$\Delta \mathrm{E}[K_{\mathrm{ret}}]$ (pp)", r"$\mathrm{E}[K_{\mathrm{spec,dmg}}]$ C/F"], **LEG_KW, loc="upper left", fontsize=6.8, handletextpad=0.28)
    add_lbl(axD, "d", x=-0.22, y=1.14)
    audit_panel("Fig5", "d_kret", axD, xs_d * 0.96, exp_df["diff_E_Kret_ci_hi_pp"])
    audit_panel("Fig5", "d_kspec", axD2, xs_d * 1.04, exp_df["ratio_E_Kspec_ci_lo"])
    save_fig(fig, "Fig5_Geometry_Breach_And_Exposure_V5")


# ==============================================================================
# FIGURE 6 (3x2): Counterfactuals (WITH ^ key!), Controls, 2x2, B1 15-pt Curve & Surrogates
# ==============================================================================
def make_fig6_counterfactuals_and_surrogate():
    cf_abs = pd.read_csv(REV5 / "data" / "counterfactuals" / "counterfactual_absolute_flow_summary_v4.csv")
    cf_fac = json.loads((REV5 / "data" / "counterfactuals" / "counterfactual_factorial_and_absflow_v4.json").read_text(encoding="utf-8"))
    cf_all = pd.read_csv(REV5 / "data" / "counterfactuals" / "counterfactual_60leaves_all_models_v4.csv")
    b1_sum = pd.read_csv(REV5 / "data" / "stats" / "near_severing_summary_by_phi_v5.csv")
    sur_cv = pd.read_csv(REV5 / "data" / "counterfactuals" / "heldout_surrogate_ablations_v4.csv")

    # v1.0: Calibrated height (7.15 in) + dedicated top key strip so Fig 6 + full caption fit on ONE PDF page AND all base labels >=6.0 pt!
    fig = plt.figure(figsize=(6.75, 7.15))
    gs = gridspec.GridSpec(3, 2, hspace=0.46, wspace=0.68, top=0.885)

    axA = fig.add_subplot(gs[0, 0])
    key_mods = [
        ("CF1_FlatCaliber_IsoVol", "Flat caliber", "D"),
        ("CF2a_PermNonMidrib_Unrestricted_IsoVol", "Perm. unrestr.", "v"),
        ("CF2b_PermNonMidrib_LengthStrat_IsoVol", "Perm. len-strat.", "^"),
        ("CF3a_LowCondLoopCut30_NoReinvest", "−30% loops", "<"),
        ("CF4a_MaxCondMST_NoReinvest", "Max-MST", "s"),
        ("CF4c_RandWeightKruskal_NoReinvest", "Rand-Kruskal", "P"),
        ("CF5a_DonorProfile_EdgeWeighted_IsoVol", "Donor profile", "*"),
    ]
    a_rows = []
    axA.axhline(1.0, color="black", lw=0.8, ls="--", alpha=0.6)
    for sp, col in [("Theobroma_cacao", C_CAC), ("Coffea_arabica", C_COF)]:
        c0_k = float(cf_all[(cf_all["species"] == sp) & (cf_all["model"] == "CF0_Real")]["K_ret_mid33"].median())
        axA.scatter([c0_k], [1.0], s=42, color=col, edgecolors="black", lw=0.85, zorder=5)
        a_rows.append({"species": sp, "model": "CF0_Real", "K_ret": c0_k, "K_damaged_rel": 1.0})
        for mod, mlbl, mk in key_mods:
            r = cf_abs[(cf_abs["species"] == sp) & (cf_abs["model"] == mod)].iloc[0]
            xv, yv = float(r["median_K_ret_mid33"]), float(r["median_K_damaged_mid33_rel_orig_dmg"])
            axA.scatter([xv], [yv], s=32 if mk != "*" else 60, marker=mk, color=col, alpha=0.88, edgecolors="black", lw=0.5, zorder=4)
            a_rows.append({"species": sp, "model": mod, "K_ret": xv, "K_damaged_rel": yv})
    adf = pd.DataFrame(a_rows); adf.to_csv(SRC_DIR / "Fig6a_retention_vs_abs_supply_v5.csv", index=False)
    flat_c = adf[(adf["species"] == "Theobroma_cacao") & (adf["model"] == "CF1_FlatCaliber_IsoVol")].iloc[0]
    tr_f = adf[(adf["species"] == "Coffea_arabica") & (adf["model"] == "CF5a_DonorProfile_EdgeWeighted_IsoVol")].iloc[0]
    axA.annotate(f"Flat cacao: {flat_c['K_damaged_rel']:.2f}×", xy=(flat_c["K_ret"], flat_c["K_damaged_rel"]), xytext=(0.45, 0.14),
                 fontsize=7.0, bbox=CALLOUT_BBOX, arrowprops=dict(arrowstyle="->", lw=0.75, color="black"))
    axA.annotate(f"Cacao→Coffee: +{(tr_f['K_damaged_rel']-1)*100:.1f}%", xy=(tr_f["K_ret"], tr_f["K_damaged_rel"]), xytext=(0.66, 1.33),
                 ha="center", va="center", fontsize=7.0, color=C_COF, fontweight="bold", bbox=CALLOUT_BBOX, arrowprops=dict(arrowstyle="->", lw=0.75, color=C_COF))
    # v1.0 FIX: Dedicated 5-column x 2-row figure-top legend strip for Panel a at 7.0 pt (>=6.4 pt placed!) — zero overlap with data!
    leg_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_CAC, markeredgecolor="black", ms=4.8, label=r"$\it{T.\ cacao}$"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_COF, markeredgecolor="black", ms=4.8, label=r"$\it{C.\ arabica}$"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#CCCCCC", markeredgecolor="black", ms=4.5, label="Original"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor="#CCCCCC", markeredgecolor="black", ms=4.3, label="Flat"),
        Line2D([0], [0], marker="v", color="w", markerfacecolor="#CCCCCC", markeredgecolor="black", ms=4.5, label="Perm. unr."),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="#CCCCCC", markeredgecolor="black", ms=4.5, label="Perm. len."),
        Line2D([0], [0], marker="<", color="w", markerfacecolor="#CCCCCC", markeredgecolor="black", ms=4.5, label="−30% loop"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#CCCCCC", markeredgecolor="black", ms=4.3, label="Max-MST"),
        Line2D([0], [0], marker="P", color="w", markerfacecolor="#CCCCCC", markeredgecolor="black", ms=4.6, label="Rand-Kr."),
        Line2D([0], [0], marker="*", color="w", markerfacecolor="#CCCCCC", markeredgecolor="black", ms=6.0, label="Donor"),
    ]
    fig.legend(handles=leg_handles, title="Panel a key (species & interventions)", title_fontsize=7.0,
               loc="upper center", bbox_to_anchor=(0.50, 0.995), ncol=5, fontsize=7.0,
               columnspacing=0.85, handletextpad=0.25, labelspacing=0.22, **LEG_KW)
    axA.set_xlim(0.32, 1.07); axA.set_ylim(-0.05, 1.44)
    axA.set_xlabel("Midrib-cut retention ($K_{\\mathrm{ret}}$)"); axA.set_ylabel("Post-cut supply ($K_{\\mathrm{dmg}}/K_{\\mathrm{dmg,orig}}$)")
    axA.set_title("Retention vs post-cut supply (medians)", pad=4)
    add_lbl(axA, "a", x=-0.31, y=1.18); audit_panel("Fig6", "a", axA, adf["K_ret"], adf["K_damaged_rel"])

    axB = fig.add_subplot(gs[0, 1])
    b_specs = [
        ("CF3a_LowCondLoopCut30_NoReinvest", "−30% low (no reinv.)"),
        ("CF3b_LowCondLoopCut30_IsoVol", "−30% low (iso-vol)"),
        ("CF3c_RandLoopCut30_NoReinvest", "−30% rand (no reinv.)"),
        ("CF4a_MaxCondMST_NoReinvest", "Max-MST (no reinv.)"),
        ("CF4b_MaxCondMST_IsoVol", "Max-MST (iso-vol)"),
        ("CF4c_RandWeightKruskal_NoReinvest", "Rand-Kruskal (no reinv.)"),
        ("CF2b_PermNonMidrib_LengthStrat_IsoVol", "Perm. len-strat."),
        ("CF2a_PermNonMidrib_Unrestricted_IsoVol", "Perm. unrestr."),
        ("CF1_FlatCaliber_IsoVol", "Flat uniform"),
    ]
    sub_b = cf_abs[cf_abs["species"] == "Theobroma_cacao"].set_index("model").loc[[x[0] for x in b_specs]].reset_index()
    sub_b.to_csv(SRC_DIR / "Fig6b_cacao_controls_v5.csv", index=False)
    yb = np.arange(len(sub_b)); vals_b = sub_b["median_K_damaged_mid33_rel_orig_dmg"].to_numpy()
    lo_b = vals_b - sub_b["ci_K_damaged_rel_lo"].to_numpy(); hi_b = sub_b["ci_K_damaged_rel_hi"].to_numpy() - vals_b
    axB.axvline(1.0, color="black", lw=0.8, ls="--")
    cols_b = [C_COF if "NoReinvest" in m else (C_GRN if "Loop" in m or "MST" in m else C_CAC) for m in sub_b["model"]]
    for i in range(len(sub_b)):
        axB.errorbar(vals_b[i], i, xerr=[[max(0, lo_b[i])], [max(0, hi_b[i])]], fmt="o", ms=3.8, lw=1.15, color=cols_b[i], capsize=2)
    axB.set_yticks(yb); axB.set_yticklabels([x[1] for x in b_specs], fontsize=6.9); axB.invert_yaxis()
    axB.set_xlim(0.0, max(1.18, float(sub_b["ci_K_damaged_rel_hi"].max()) + 0.08)); axB.set_ylim(len(sub_b) - 0.4, -0.6)
    axB.set_xlabel(r"$\it{T.\ cacao}$ post-cut supply ($K_{\mathrm{dmg}}/K_{\mathrm{dmg,orig}}$)"); axB.set_title("Compensation & MST controls", pad=4)
    add_lbl(axB, "b", x=-0.34, y=1.15); audit_panel("Fig6", "b_lo", axB, sub_b["ci_K_damaged_rel_lo"], yb); audit_panel("Fig6", "b_hi", axB, sub_b["ci_K_damaged_rel_hi"], yb)

    axC = fig.add_subplot(gs[1, 0])
    f_ew = cf_fac["edge_weighted_profile__midrib33_K_ret_pp"]; f_lw = cf_fac["length_weighted_profile__midrib33_K_ret_pp"]
    cdf = pd.DataFrame([
        {"factor": "Total gap", "ew": f_ew["mean_gap"], "ew_lo": f_ew["mean_gap_ci"][0], "ew_hi": f_ew["mean_gap_ci"][1], "lw": f_lw["mean_gap"], "lw_lo": f_lw["mean_gap_ci"][0], "lw_hi": f_lw["mean_gap_ci"][1]},
        {"factor": "Recipient\npackage", "ew": f_ew["mean_recipient_pkg_effect"], "ew_lo": f_ew["mean_recipient_pkg_ci"][0], "ew_hi": f_ew["mean_recipient_pkg_ci"][1], "lw": f_lw["mean_recipient_pkg_effect"], "lw_lo": f_lw["mean_recipient_pkg_ci"][0], "lw_hi": f_lw["mean_recipient_pkg_ci"][1]},
        {"factor": "Donor\nprofile", "ew": f_ew["mean_donor_profile_effect"], "ew_lo": f_ew["mean_donor_profile_ci"][0], "ew_hi": f_ew["mean_donor_profile_ci"][1], "lw": f_lw["mean_donor_profile_effect"], "lw_lo": f_lw["mean_donor_profile_ci"][0], "lw_hi": f_lw["mean_donor_profile_ci"][1]},
        {"factor": "Interaction", "ew": f_ew["mean_interaction"], "ew_lo": f_ew["mean_interaction_ci"][0], "ew_hi": f_ew["mean_interaction_ci"][1], "lw": f_lw["mean_interaction"], "lw_lo": f_lw["mean_interaction_ci"][0], "lw_hi": f_lw["mean_interaction_ci"][1]},
    ])
    cdf.to_csv(SRC_DIR / "Fig6c_2x2_factorial_v5.csv", index=False)
    xc = np.arange(len(cdf)); axC.axhline(0.0, color="black", lw=0.8, ls=":")
    axC.errorbar(xc - 0.14, cdf["ew"], yerr=[cdf["ew"] - cdf["ew_lo"], cdf["ew_hi"] - cdf["ew"]], fmt="o", ms=4.1, lw=1.25, color=C_CAC, capsize=2.5, label="Edge-weighted")
    axC.errorbar(xc + 0.14, cdf["lw"], yerr=[cdf["lw"] - cdf["lw_lo"], cdf["lw_hi"] - cdf["lw"]], fmt="s", ms=4.1, lw=1.25, color=C_COF, capsize=2.5, label="Length-weighted")
    axC.set_xticks(xc); axC.set_xticklabels(cdf["factor"], fontsize=7.0); axC.set_xlim(-0.55, 3.55)
    axC.set_ylim(min(-5.0, float(min(cdf["ew_lo"].min(), cdf["lw_lo"].min())) - 2.5), float(max(cdf["ew_hi"].max(), cdf["lw_hi"].max())) + 6.0)
    axC.set_ylabel("Paired mean effect on $K_{\\mathrm{ret}}$ (pp)"); axC.set_title("2×2 Recipient pkg × Donor profile", pad=4)
    axC.legend(**LEG_KW, loc="upper right", fontsize=6.9, handletextpad=0.28)
    add_lbl(axC, "c", x=-0.26, y=1.15); audit_panel("Fig6", "c_ew", axC, xc - 0.14, cdf["ew_hi"]); audit_panel("Fig6", "c_lw", axC, xc + 0.14, cdf["lw_lo"])

    # Panel d: Upgraded 15-point B1 finite-cut curve (0% -> 100%) showing smooth near-severing rise!
    axD = fig.add_subplot(gs[1, 1])
    b1_plot = b1_sum[b1_sum["attenuation_phi"] >= 0.0].copy()
    b1_plot.to_csv(SRC_DIR / "Fig6d_finite_cut_15pt_v5.csv", index=False)
    for sp, col, lbl in [("Theobroma_cacao", C_CAC, r"$\it{T.\ cacao}$"), ("Coffea_arabica", C_COF, r"$\it{C.\ arabica}$")]:
        s = b1_plot[b1_plot["species"] == sp].sort_values("attenuation_phi")
        axD.plot(s["attenuation_phi"] * 100.0, s["median_realized_loss_frac"] * 100.0, "o-", color=col, lw=1.5, ms=2.8, label=f"{lbl} realized")
        axD.plot(s["attenuation_phi"] * 100.0, s["median_linear_energy_pred"] * 100.0, "--", color=col, lw=1.05, alpha=0.75, label=f"{lbl} linear $E_{{\\mathrm{{cut}}}}$")
    axD.set_xlim(-3, 105); axD.set_ylim(-3, 84.0)
    axD.set_xlabel("Cut-site conductance attenuation $\\phi$ (%)"); axD.set_ylabel("Fractional $K_{\\mathrm{leaf}}$ loss (%)")
    axD.set_title("15-point finite-cut transition (see Fig. 7a)", pad=4)
    axD.legend(**LEG_KW, loc="upper left", ncol=1, fontsize=6.9, handlelength=1.10, handletextpad=0.25, labelspacing=0.22)
    add_lbl(axD, "d", x=-0.24, y=1.15); audit_panel("Fig6", "d", axD, b1_plot["attenuation_phi"] * 100.0, b1_plot["median_realized_loss_frac"] * 100.0)

    axE = fig.add_subplot(gs[2, 0])
    esub = sur_cv[sur_cv["target"] == "midrib33_K_ret"].copy()
    esub.to_csv(SRC_DIR / "Fig6e_surrogate_kret_ablations_v5.csv", index=False)
    e_ord = ["B1_Geometry_And_Loops", "B2_PreCut_Energy_CutPlane", "B3_PostCut_Bypass_Only", "B2B3_Energy_And_Bypass", "B5_All_Combined"]
    e_lbl = ["B1\nGeom.\n+Loop", "B2\nPre-cut", "B3\nPost-cut", "B2+B3\nCircuit", "B5\nAll"]
    xe = np.arange(len(e_ord)); we = 0.25
    cohs = [("Pooled_Overlap_332", "Pooled", C_GRY), ("Within_Cacao_Overlap", r"$\it{T.\ cacao}$", C_CAC), ("Within_Coffee_Overlap", r"$\it{C.\ arabica}$", C_COF)]
    y_min_e = 0.0
    for k_c, (ck, cl, cc) in enumerate(cohs):
        vals = esub[esub["cohort"] == ck].set_index("feature_set").loc[e_ord]["oof_r2"].to_numpy()
        axE.bar(xe + (k_c - 1) * we, vals, width=we, color=cc, alpha=0.85, label=cl)
        y_min_e = min(y_min_e, float(vals.min()))
    axE.axhline(0.0, color="black", lw=0.7); axE.set_xticks(xe); axE.set_xticklabels(e_lbl, fontsize=6.9)
    axE.set_xlim(-0.55, 4.55); axE.set_ylim(min(-0.08, y_min_e - 0.06), 1.30); axE.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axE.set_ylabel("5-fold OOF $R^2$ ($K_{\\mathrm{ret}}$)"); axE.set_title("Circuit surrogate: pre vs post", pad=4)
    axE.legend(**LEG_KW, loc="upper center", ncol=3, fontsize=6.9, columnspacing=0.38, handlelength=0.80, handletextpad=0.20)
    add_lbl(axE, "e", x=-0.26, y=1.15); audit_panel("Fig6", "e", axE, np.tile(xe, 3), esub[esub["feature_set"].isin(e_ord)]["oof_r2"].to_numpy())

    axF = fig.add_subplot(gs[2, 1])
    fsub = sur_cv[sur_cv["target"] == "log10_K_spec_damaged"].copy()
    fsub.to_csv(SRC_DIR / "Fig6f_surrogate_abs_baseline_ablations_v5.csv", index=False)
    f_ord = ["B0_Intact_Kspec_Baseline", "B2B3_Energy_And_Bypass", "B4a_B0_Plus_PreCut", "B4b_B0_Plus_PreCut_PostCut", "B5_All_Combined"]
    f_lbl = ["B0\nIntact", "B2+B3\nNo B0", "B4a\nB0+Pre", "B4b\nB0+Pre\n+Post", "B5\nAll"]
    xf = np.arange(len(f_ord)); wf = 0.25
    y_min_f = 0.0
    for k_c, (ck, cl, cc) in enumerate(cohs):
        vals = fsub[fsub["cohort"] == ck].set_index("feature_set").loc[f_ord]["oof_r2"].to_numpy()
        axF.bar(xf + (k_c - 1) * wf, vals, width=wf, color=cc, alpha=0.85, label=cl)
        y_min_f = min(y_min_f, float(vals.min()))
    axF.axhline(0.0, color="black", lw=0.7); axF.set_xticks(xf); axF.set_xticklabels(f_lbl, fontsize=6.9)
    axF.set_xlim(-0.55, 4.55); axF.set_ylim(min(-0.18, y_min_f - 0.06), 1.34); axF.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axF.set_ylabel("5-fold OOF $R^2$ ($\\log_{10} K_{\\mathrm{spec,dmg}}$)"); axF.set_title("Baseline-incremental supply", pad=4)
    axF.legend(**LEG_KW, loc="upper center", ncol=3, fontsize=6.9, columnspacing=0.38, handlelength=0.80, handletextpad=0.20)
    add_lbl(axF, "f", x=-0.29, y=1.15); audit_panel("Fig6", "f", axF, np.tile(xf, 3), fsub[fsub["feature_set"].isin(f_ord)]["oof_r2"].to_numpy())

    save_fig(fig, "Fig6_Counterfactuals_And_Surrogate_V5")


# ==============================================================================
# FIGURE 7 (NEW — B1 Near-Severing Physics + B2 Stratum-Controlled Coffee Interventions)
# ==============================================================================
def make_fig7_near_severing_and_stratum_controls():
    b1_grid = pd.read_csv(REV5 / "data" / "counterfactuals" / "near_severing_attenuation_60leaves_v5.csv")
    b1_leaf = pd.read_csv(REV5 / "data" / "counterfactuals" / "near_severing_phi_half_60leaves_v5.csv")
    b1_oof = pd.read_csv(REV5 / "data" / "counterfactuals" / "near_severing_phi_half_cv_oof_v5.csv")
    b1_ver = json.loads((REV5 / "data" / "counterfactuals" / "near_severing_verification_and_cv_v5.json").read_text(encoding="utf-8"))
    b2_sum = pd.read_csv(REV5 / "data" / "counterfactuals" / "stratum_controlled_coffee_summary_v5.csv")
    cdf_sum = pd.read_csv(REV5 / "data" / "stats" / "donor_cdf_allocation_summary_v5.csv")

    fig = plt.figure(figsize=(6.75, 6.20))
    gs = gridspec.GridSpec(2, 2, hspace=0.50, wspace=0.56)

    # Panel 7a: Smooth near-severing transition on log10(1 - phi) residual conductance axis!
    axA = fig.add_subplot(gs[0, 0])
    # Compute normalized remaining drop: (K(phi) - K(1)) / (K(0) - K(1)) per leaf for phi in [0.10..0.9999]
    sub_g = b1_grid[b1_grid["attenuation_phi"].between(0.05, 0.99995)].copy()
    sub_g = sub_g.merge(b1_leaf[["physical_leaf_id", "K_0", "K_1_edge_only"]], on="physical_leaf_id", how="left")
    sub_g["rem_drop_frac"] = (sub_g["K_attenuated"] - sub_g["K_1_edge_only"]) / np.maximum(sub_g["K_0"] - sub_g["K_1_edge_only"], 1e-30)
    sub_g["one_minus_phi"] = 1.0 - sub_g["attenuation_phi"]

    a7_rows = []
    for sp, col, lbl in [("Theobroma_cacao", C_CAC, r"$\it{T.\ cacao}$"), ("Coffea_arabica", C_COF, r"$\it{C.\ arabica}$")]:
        s = sub_g[sub_g["species"] == sp]
        agg = s.groupby("one_minus_phi")["rem_drop_frac"].agg(
            med="median", q25=lambda x: np.percentile(x, 25), q75=lambda x: np.percentile(x, 75)
        ).reset_index().sort_values("one_minus_phi", ascending=False)
        agg["species"] = sp
        a7_rows.append(agg)
        axA.plot(agg["one_minus_phi"], agg["med"], "o-", color=col, lw=1.6, ms=3.5, label=lbl)
        axA.fill_between(agg["one_minus_phi"], agg["q25"], agg["q75"], color=col, alpha=0.18)
        omph = float(b1_ver["species_distributions"][sp]["one_minus_phi_half_median"])
        axA.axvline(omph, color=col, lw=0.95, ls="--", alpha=0.85)
        axA.scatter([omph], [0.5], s=36, marker="D", facecolor="white", edgecolor=col, lw=1.2, zorder=6)

    a7_df = pd.concat(a7_rows, ignore_index=True)
    a7_df.to_csv(SRC_DIR / "Fig7a_near_severing_log_residual_v5.csv", index=False)
    axA.axhline(0.5, color="black", lw=0.75, ls=":")
    axA.set_xscale("log")
    axA.set_xlim(1.2, 7e-5)  # Reversed: intact (1-phi=1) left -> near-severed (1e-4) right!
    axA.set_ylim(-0.04, 1.08)
    axA.set_xticks([1.0, 1e-1, 1e-2, 1e-3, 1e-4])
    axA.set_xticklabels(["$10^0$", "$10^{-1}$", "$10^{-2}$", "$10^{-3}$", "$10^{-4}$"], fontsize=7.2)
    axA.set_xlabel("Residual cut conductance $1 - \\phi$ (log scale)")
    axA.set_ylabel("Remaining drop $(K(\\phi)-K_1)/(K_0-K_1)$")
    axA.set_title(r"Near-severing transition & $\mathbfit{\phi}_{\mathbf{half}}$", pad=5)
    ph_c = b1_ver["species_distributions"]["Theobroma_cacao"]["phi_half_median"]
    ph_f = b1_ver["species_distributions"]["Coffea_arabica"]["phi_half_median"]
    axA.text(0.04, 0.06, f"Cacao $\\phi_{{1/2}}$={ph_c:.4f}\nCoffee $\\phi_{{1/2}}$={ph_f:.4f}\nPaired $P$=3.9e−7",
             transform=axA.transAxes, ha="left", va="bottom", fontsize=6.8, bbox=CALLOUT_BBOX)
    axA.legend(**LEG_KW, loc="upper right", fontsize=6.9, handletextpad=0.30)
    add_lbl(axA, "a"); audit_panel("Fig7", "a", axA, a7_df["one_minus_phi"], a7_df["med"])

    # Panel 7b: Strictly Pre-Cut 5-Fold Held-Out CV Predicting log10(1 - phi_half) (60 leaves)!
    axB = fig.add_subplot(gs[0, 1])
    b1_oof.to_csv(SRC_DIR / "Fig7b_precut_cv_phi_half_oof_v5.csv", index=False)
    y_true = b1_oof["log10_one_minus_phi_half"].to_numpy()
    y_pred = b1_oof["oof_log10_one_minus_phi_half_P2_PreCut_CutPlane_And_Energy"].to_numpy()
    for sp, col, mk, lbl in [("Theobroma_cacao", C_CAC, "o", r"$\it{T.\ cacao}$"), ("Coffea_arabica", C_COF, "s", r"$\it{C.\ arabica}$")]:
        m_sp = b1_oof["species"] == sp
        axB.scatter(y_true[m_sp], y_pred[m_sp], s=22, marker=mk, color=col, alpha=0.78, edgecolors="black", lw=0.35, label=lbl)
    lo_b = min(float(y_true.min()), float(y_pred.min())) - 0.14
    hi_b = max(float(y_true.max()), float(y_pred.max())) + 0.14
    axB.plot([lo_b, hi_b], [lo_b, hi_b], "k--", lw=0.9, alpha=0.75, label="1:1 identity")
    axB.set_xlim(lo_b, hi_b); axB.set_ylim(lo_b, hi_b)
    p2_s = b1_ver["precut_leaf_heldout_5fold_cv"]["log10_one_minus_phi_half"]["P2_PreCut_CutPlane_And_Energy"]
    p0_s = b1_ver["precut_leaf_heldout_5fold_cv"]["log10_one_minus_phi_half"]["P0_Geometry_And_Loops"]
    axB.text(0.96, 0.05, f"Pre-cut P2: $R^2$={p2_s['oof_r2']:.3f}\n($\\rho$={p2_s['oof_spearman_rho']:.3f})\nGeom+Loops P0: $R^2$={p0_s['oof_r2']:.3f}",
             transform=axB.transAxes, ha="right", va="bottom", fontsize=6.8, bbox=CALLOUT_BBOX)
    axB.set_xlabel("Observed $\\log_{10}(1 - \\phi_{\\mathrm{half}})$")
    axB.set_ylabel("5-fold OOF predicted $\\log_{10}(1 - \\phi_{\\mathrm{half}})$")
    axB.set_title(r"Pre-cut prediction of $\mathbfit{\phi}_{\mathbf{half}}$ ($\mathbfit{n}$=60)", pad=5)
    axB.legend(**LEG_KW, loc="upper left", fontsize=6.9, handletextpad=0.30)
    add_lbl(axB, "b"); audit_panel("Fig7", "b", axB, y_true, y_pred)

    # Panel 7c: B2 Stratum-Controlled Coffee Interventions (Post-Cut Supply Ratio, Edge-W & Len-W)
    axC = fig.add_subplot(gs[1, 0])
    inv_order = [
        ("Backbone_Only", "NoReinvest", "Backbone only (no reinv.)"),
        ("Backbone_Only", "IsoVol_UniformAll", "Backbone only (iso-all)"),
        ("Backbone_Only", "IsoVol_FreedToNonBB", "Backbone → non-BB (iso)"),
        ("TopDecile_Only", "NoReinvest", "Top-decile only (no reinv.)"),
        ("TopDecile_Only", "IsoVol_UniformAll", "Top-decile only (iso-all)"),
        ("Remaining90_Only", "IsoVol_UniformAll", "Rem. 90% only (iso-all)"),
        ("Remaining90_Only", "NoReinvest", "Rem. 90% only (no reinv.)"),
        ("NonBackbone_Only", "IsoVol_UniformAll", "Non-backbone (iso-all)"),
        ("Full_Donor", "IsoVol", "Full donor profile (iso)"),
    ]
    ew_sub = b2_sum[b2_sum["weight_mode"] == "edge_weighted"].set_index(["intervention", "budget_mode"])
    lw_sub = b2_sum[b2_sum["weight_mode"] == "length_weighted"].set_index(["intervention", "budget_mode"])

    c7_rows = []
    yc = np.arange(len(inv_order))
    axC.axvline(1.0, color="black", lw=0.85, ls="--")
    for idx_i, (inv, bm, lbl) in enumerate(inv_order):
        re = ew_sub.loc[(inv, bm)]
        rl = lw_sub.loc[(inv, bm)]
        col_i = C_COF if bm == "NoReinvest" else (C_CAC if inv == "Full_Donor" else C_GRN)
        axC.errorbar(re["median_K_damaged_rel_orig"], idx_i - 0.14,
                     xerr=[[max(0, re["median_K_damaged_rel_orig"] - re["ci95_lo_K_damaged_rel"])],
                           [max(0, re["ci95_hi_K_damaged_rel"] - re["median_K_damaged_rel_orig"])]],
                     fmt="o", ms=3.8, lw=1.15, color=col_i, capsize=1.8)
        axC.errorbar(rl["median_K_damaged_rel_orig"], idx_i + 0.14,
                     xerr=[[max(0, rl["median_K_damaged_rel_orig"] - rl["ci95_lo_K_damaged_rel"])],
                           [max(0, rl["ci95_hi_K_damaged_rel"] - rl["median_K_damaged_rel_orig"])]],
                     fmt="s", ms=3.4, lw=1.0, color=col_i, mfc="white", capsize=1.5)
        c7_rows.append({
            "label": lbl, "intervention": inv, "budget_mode": bm,
            "ew_med": re["median_K_damaged_rel_orig"], "ew_lo": re["ci95_lo_K_damaged_rel"], "ew_hi": re["ci95_hi_K_damaged_rel"],
            "lw_med": rl["median_K_damaged_rel_orig"], "lw_lo": rl["ci95_lo_K_damaged_rel"], "lw_hi": rl["ci95_hi_K_damaged_rel"],
        })
    c7_df = pd.DataFrame(c7_rows); c7_df.to_csv(SRC_DIR / "Fig7c_b2_stratum_coffee_supply_v5.csv", index=False)
    axC.set_yticks(yc); axC.set_yticklabels([x[2] for x in inv_order], fontsize=6.9); axC.invert_yaxis()
    axC.set_xlim(0.94, max(1.36, float(max(c7_df["ew_hi"].max(), c7_df["lw_hi"].max())) + 0.05))
    axC.set_ylim(len(inv_order) - 0.35, -0.65)
    axC.set_xlabel(r"$\it{C.\ arabica}$ post-cut supply ($K_{\mathrm{dmg}}/K_{\mathrm{dmg,orig}}$)")
    axC.set_title("Stratum controls: post-cut supply", pad=5)
    h7c = [
        Line2D([0], [0], marker="o", color=C_GRN, lw=1.1, ms=3.8, label="Edge-W (filled)"),
        Line2D([0], [0], marker="s", color=C_GRN, mfc="white", lw=1.0, ms=3.5, label="Len-W (open)"),
        Line2D([0], [0], marker="o", color=C_COF, lw=1.1, ms=3.8, label="No-reinvest"),
        Line2D([0], [0], marker="o", color=C_CAC, lw=1.1, ms=3.8, label="Full donor"),
    ]
    axC.legend(handles=h7c, **LEG_KW, loc="upper right", fontsize=6.8, handletextpad=0.25, labelspacing=0.18)
    add_lbl(axC, "c", x=-0.38, y=1.14)
    audit_panel("Fig7", "c_ew_lo", axC, c7_df["ew_lo"], yc - 0.14)
    audit_panel("Fig7", "c_lw_hi", axC, c7_df["lw_hi"], yc + 0.14)

    # Panel 7d: B2 Pre-Specified Distal Sink Flux Delivery Gain + Conserved Volume Budget Callout!
    axD = fig.add_subplot(gs[1, 1])
    d_specs = [
        ("Backbone_Only", "NoReinvest", "BB (NR)"),
        ("Backbone_Only", "IsoVol_FreedToNonBB", "BB→NonBB"),
        ("TopDecile_Only", "IsoVol_UniformAll", "Top-10%"),
        ("Remaining90_Only", "IsoVol_UniformAll", "Rem. 90%"),
        ("NonBackbone_Only", "IsoVol_UniformAll", "Non-BB"),
        ("Full_Donor", "IsoVol", "Full donor"),
    ]
    xd = np.arange(len(d_specs)); wd = 0.34
    d7_rows = []
    for idx_d, (inv, bm, lbl) in enumerate(d_specs):
        re = ew_sub.loc[(inv, bm)]
        rl = lw_sub.loc[(inv, bm)]
        d7_rows.append({
            "label": lbl, "ew_med": re["median_distal_flux_dmg_rel_orig"],
            "ew_lo": re["ci95_lo_distal_flux_dmg_rel"], "ew_hi": re["ci95_hi_distal_flux_dmg_rel"],
            "lw_med": rl["median_distal_flux_dmg_rel_orig"], "lw_lo": rl["ci95_lo_distal_flux_dmg_rel"], "lw_hi": rl["ci95_hi_distal_flux_dmg_rel"],
        })
    d7_df = pd.DataFrame(d7_rows); d7_df.to_csv(SRC_DIR / "Fig7d_b2_distal_flux_delivery_v5.csv", index=False)
    axD.axhline(1.0, color="black", lw=0.85, ls="--")
    axD.bar(xd - wd / 2, d7_df["ew_med"], width=wd, color=C_CAC, alpha=0.82, label="Edge-weighted")
    axD.errorbar(xd - wd / 2, d7_df["ew_med"],
                 yerr=[np.maximum(0, d7_df["ew_med"] - d7_df["ew_lo"]), np.maximum(0, d7_df["ew_hi"] - d7_df["ew_med"])],
                 fmt="none", ecolor="black", lw=0.85, capsize=1.8)
    axD.bar(xd + wd / 2, d7_df["lw_med"], width=wd, color=C_COF, alpha=0.82, label="Length-weighted")
    axD.errorbar(xd + wd / 2, d7_df["lw_med"],
                 yerr=[np.maximum(0, d7_df["lw_med"] - d7_df["lw_lo"]), np.maximum(0, d7_df["lw_hi"] - d7_df["lw_med"])],
                 fmt="none", ecolor="black", lw=0.85, capsize=1.8)
    axD.set_xticks(xd); axD.set_xticklabels([x[2] for x in d_specs], rotation=28, ha="right", fontsize=6.9)
    axD.set_xlim(-0.55, len(d_specs) - 0.45)
    axD.set_ylim(0.85, max(1.92, float(max(d7_df["ew_hi"].max(), d7_df["lw_hi"].max())) + 0.16))
    axD.set_ylabel("Distal sink flux ($Q_{\\mathrm{dist,dmg}} / Q_{\\mathrm{dist,orig}}$)")
    axD.set_title("Stratum controls: distal delivery", pad=5)
    # v1.0 FIX: Remove cramped internal 5.5 pt volume-budget box; conserved Delta f_j reported in caption at full print legibility!
    axD.legend(**LEG_KW, loc="upper left", fontsize=6.9, handletextpad=0.25)
    add_lbl(axD, "d", x=-0.22, y=1.14)
    audit_panel("Fig7", "d_ew_hi", axD, xd - wd / 2, d7_df["ew_hi"])
    audit_panel("Fig7", "d_lw_hi", axD, xd + wd / 2, d7_df["lw_hi"])

    save_fig(fig, "Fig7_NearSevering_And_StratumControls_V5")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-root", default=None)
    ap.add_argument("--graph-root", default=None)
    ap.add_argument("--skip-raw-fig1", action="store_true")
    args = ap.parse_args()

    fig1_png = FIG_DIR / "Fig1_Specimens_And_Pipeline_V5.png"
    fig1_prov = SRC_DIR / "Fig1_specimen_showcase_provenance_v5.csv"
    if not args.skip_raw_fig1:
        raw_root = resolve_raw_root(args.raw_root)
        graph_root = resolve_graph_root(PROJ, args.graph_root)
        if raw_root is None or graph_root is None:
            print("NOT_RUN_MISSING_INPUT: Fig 1 regeneration requires --raw-root and --graph-root (or pass --skip-raw-fig1).", file=sys.stderr)
            sys.exit(5)
        print("Building Fig 1 (V5 — centered common scale bar)...", flush=True)
        make_fig1_specimens(raw_root, graph_root)
    else:
        if not fig1_png.exists() or not fig1_prov.exists():
            print("NOT_RUN_MISSING_INPUT: Fig 1 frozen asset missing.", file=sys.stderr)
            sys.exit(5)
        AXIS_AUDIT["Fig1_specimens_visual_plate"] = {
            "n_total": int(len(pd.read_csv(fig1_prov))),
            "n_finite": int(len(pd.read_csv(fig1_prov))),
            "n_nan_dropped": 0,
            "n_clipped": 0,
        }

    print("Building Fig 2 (V5)...", flush=True); make_fig2_observability()
    print("Building Fig 3 (V5)...", flush=True); make_fig3_ontogeny_and_de()
    print("Building Fig 4 (V5)...", flush=True); make_fig4_genotypes_and_species()
    print("Building Fig 5 (V5)...", flush=True); make_fig5_damage_geometry()
    print("Building Fig 6 (V5)...", flush=True); make_fig6_counterfactuals_and_surrogate()
    print("Building Fig 7 (V5 — B1 & B2)...", flush=True); make_fig7_near_severing_and_stratum_controls()

    tot_clip = sum(v["n_clipped"] for v in AXIS_AUDIT.values())
    tot_nan = sum(v["n_nan_dropped"] for v in AXIS_AUDIT.values())
    audit_out = {
        "n_lettered_panels_across_7_figs": 29,
        "n_audit_series_records": len(AXIS_AUDIT),
        "total_clipped_points_across_all_panels": int(tot_clip),
        "total_nan_dropped_across_all_panels": int(tot_nan),
        "print_width_inches": 6.75,
        "panels": AXIS_AUDIT,
    }
    (FIG_DIR / "v5_figure_axis_audit.json").write_text(json.dumps(audit_out, indent=2), encoding="utf-8")
    print(f"ALL 7 V5 FIGURES COMPLETE! Lettered panels=29, audit series={len(AXIS_AUDIT)}, clipped={tot_clip}, nan={tot_nan}", flush=True)
    assert tot_clip == 0 and tot_nan == 0


if __name__ == "__main__":
    main()

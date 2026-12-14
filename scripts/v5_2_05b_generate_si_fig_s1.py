#!/usr/bin/env python3
"""
v5_2_05b_generate_si_fig_s1.py — Generate Supplementary Figure S1 for Revision v1.0.

Draws the two-panel exploratory summary figure strictly from data/exploratory_s4/ CSVs:
  - Panel a: Whole-leaf conductance retained vs distal flux retained across 60 matched leaves
             at complete simulated midrib cut (phi = 1.0, fixed outlets), highlighting matched pair P068.
  - Panel b: 10% midrib-centered disk comparisons across Base, Middle, and Tip positions
             (higher retention in T. cacao out of 82 pairs vs T. cacao overtaking C. arabica out of 52 pairs).

Outputs:
  - figures/FigS1_Exploratory_Retention_And_Position_V5_2.png (300 DPI)
  - figures/FigS1_Exploratory_Retention_And_Position_V5_2.pdf (vector, fonttype=42, all placed fonts >= 6.5 pt)
  - figures/v5_2_si_figure_axis_audit.json
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
REV_DIR = SCRIPT_DIR.parent
S4_DIR = REV_DIR / "data" / "exploratory_s4"
FIG_DIR = REV_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def main():
    r = pd.read_csv(S4_DIR / "paired_rank_all_rules.csv")
    z = r[np.isclose(r["size"], 0.10)].set_index("rule").loc[["basal_midrib", "mid_midrib", "apical_midrib"]]
    v = pd.read_csv(S4_DIR / "regional_balance.csv")

    assert len(v) == 60
    assert (z["n"] == 82).all() and (z["both_hit"].astype(int) == 82).all() and (z["C_before"] == 30).all()

    ink = "#112e40"
    green = "#087568"
    orange = "#b44d20"
    slate = "#375987"
    grey = "#4a616c"

    mpl.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.0,
        "axes.labelcolor": ink,
        "text.color": ink,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#8ea3a8",
        "xtick.color": grey,
        "ytick.color": grey,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig = plt.figure(figsize=(8.2, 6.95), facecolor="white")

    # --- Panel a ---
    fig.text(0.02, 0.955, "a", fontsize=14.0, weight="bold", color=ink)
    fig.text(0.055, 0.955, "Where does the remaining water go?", fontsize=12.8, weight="bold", color=ink)
    fig.text(0.055, 0.916, r"Complete simulated cut at midrib (all outlets retained; $\mathit{n}$ = 60 matched leaves)", fontsize=10.0, color=grey)

    ax = fig.add_axes([0.105, 0.545, 0.455, 0.335])
    ax.set_xlim(20, 100)
    ax.set_ylim(-5, 100)
    ax.set_xticks([20, 40, 60, 80, 100])
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Whole-leaf conductance retained (%)", fontsize=10.2)
    ax.set_ylabel("Distal flux retained (%)", fontsize=10.2)
    ax.tick_params(labelsize=9.5)
    ax.grid(color="#e1e9ea", lw=0.7)
    ax.set_axisbelow(True)
    ax.plot([20, 100], [20, 100], ls="--", color="#8ea3a8", lw=1.2)

    clipped = 0
    nan_cnt = 0
    for sp, lab, c, m in [
        ("Theobroma_cacao", r"$\it{T.\ cacao}$", green, "o"),
        ("Coffea_arabica", r"$\it{C.\ arabica}$", orange, "^"),
    ]:
        t = v[v["species"] == sp]
        xs = t["K_over_K0"].to_numpy(dtype=float) * 100.0
        ys = np.clip(t["distal_sink_flux_rel_base"].to_numpy(dtype=float), 0.0, None) * 100.0
        nan_cnt += int(np.isnan(xs).sum() + np.isnan(ys).sum())
        clipped += int(((xs < 20) | (xs > 100) | (ys < -5) | (ys > 100)).sum())
        ax.scatter(xs, ys, s=34, c=c, marker=m, alpha=0.88, linewidth=0.55, edgecolors="white", label=lab, clip_on=False)
        q = t[t["pair_id"] == "P068"]
        qx = q["K_over_K0"].to_numpy(dtype=float) * 100.0
        qy = np.clip(q["distal_sink_flux_rel_base"].to_numpy(dtype=float), 0.0, None) * 100.0
        ax.scatter(qx, qy, s=115, facecolors="none", edgecolors=ink, lw=1.3, clip_on=False)

    ax.legend(loc="upper left", frameon=False, borderpad=0.2, handletextpad=0.25, fontsize=9.8)

    p68_c = v[(v["pair_id"] == "P068") & (v["species"] == "Theobroma_cacao")].iloc[0]
    p68_f = v[(v["pair_id"] == "P068") & (v["species"] == "Coffea_arabica")].iloc[0]
    c_dist = max(0.0, float(p68_c["distal_sink_flux_rel_base"]) * 100.0)
    f_dist = max(0.0, float(p68_f["distal_sink_flux_rel_base"]) * 100.0)

    fig.text(0.612, 0.840, "Matched pair P068", weight="bold", fontsize=11.6, color=ink)
    fig.text(
        0.612, 0.790,
        f"Both circled leaves kept ~50%\nwhole-leaf conductance ({p68_c['K_over_K0']*100:.1f}% vs {p68_f['K_over_K0']*100:.1f}%).",
        linespacing=1.35, va="top", fontsize=9.6, color=ink,
    )
    fig.text(0.612, 0.680, "Distal flux retained beyond cut:", fontsize=9.6, color=grey)
    fig.text(0.612, 0.630, r"$\it{T.\ cacao}$:", color=green, weight="bold", fontsize=11.4)
    fig.text(0.755, 0.630, f"{c_dist:.1f}%", color=green, weight="bold", fontsize=11.4)
    fig.text(0.612, 0.582, r"$\it{C.\ arabica}$:", color=orange, weight="bold", fontsize=11.4)
    fig.text(0.755, 0.582, f"{f_dist:.1f}%", color=orange, weight="bold", fontsize=11.4)
    fig.text(0.612, 0.542, "of original distal flux", fontsize=9.5, color=grey)

    # Divider line
    fig.add_artist(Line2D([0.02, 0.975], [0.440, 0.440], color="#cddadb", lw=1.0))

    # --- Panel b ---
    fig.text(0.02, 0.388, "b", fontsize=14.0, weight="bold", color=ink)
    fig.text(0.055, 0.388, "When does cacao overtake coffee?", fontsize=12.8, weight="bold", color=ink)
    fig.text(0.055, 0.348, "Simulated disks of 10% nominal blade area, centered on both midribs (82 matched pairs)", fontsize=10.0, color=grey)

    for x0, field, tot, col, label in [
        (0.155, "C_ret", 82, green, "Higher retention in cacao (of 82)"),
        (0.590, "F_to_C", 52, slate, "Cacao overtakes coffee (of 52)"),
    ]:
        a_b = fig.add_axes([x0, 0.100, 0.285, 0.165])
        y_pos = np.array([2, 1, 0])
        vals = z[field].to_numpy(dtype=int)
        a_b.barh(y_pos, [tot] * 3, height=0.52, color="#e6edee")
        a_b.barh(y_pos, vals, height=0.52, color=col)
        a_b.set_ylim(-0.55, 2.55)
        a_b.set_xlim(0, tot)
        a_b.axis("off")
        for yi, val, site in zip(y_pos, vals, ["Base", "Middle", "Tip"]):
            if field == "C_ret":
                a_b.text(-4.5, yi, site, ha="right", va="center", fontsize=10.5, color=ink)
            a_b.text(1.05 * tot, yi, f"{val}/{tot}", va="center", color=col, weight="bold", fontsize=10.2)
        fig.text(x0, 0.282, label, fontsize=10.4, weight="bold", color=col)

    fig.text(
        0.055, 0.042,
        "Left: all 82 size-matched pairs. Right: 52 pairs where coffee started with higher intact conductance per unit area.",
        color=grey, fontsize=9.4,
    )
    fig.text(
        0.055, 0.014,
        "Simulated cuts on image-derived networks; no experimental injury was applied to photographed leaves.",
        color=grey, fontsize=9.4, style="italic",
    )

    out_png = FIG_DIR / "FigS1_Exploratory_Retention_And_Position_V5_2.png"
    out_pdf = FIG_DIR / "FigS1_Exploratory_Retention_And_Position_V5_2.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.12)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)

    audit = {
        "figure": out_png.name,
        "n_panels": 2,
        "clipped_points": clipped,
        "nan_points": nan_cnt,
        "p068_cacao_K_over_K0_pct": round(float(p68_c["K_over_K0"] * 100.0), 2),
        "p068_coffee_K_over_K0_pct": round(float(p68_f["K_over_K0"] * 100.0), 2),
        "p068_cacao_distal_pct": round(c_dist, 2),
        "p068_coffee_distal_pct": round(f_dist, 2),
        "bar_higher_ret_of_82": [int(x) for x in z["C_ret"].tolist()],
        "bar_overtake_of_52": [int(x) for x in z["F_to_C"].tolist()],
    }
    (FIG_DIR / "v5_2_si_figure_axis_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print("Generated FigS1 v1.0:", audit, flush=True)


if __name__ == "__main__":
    main()

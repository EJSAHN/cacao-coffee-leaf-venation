#!/usr/bin/env python3
"""
v5_2_04b_exploratory_contrasts.py — Revision v1.0 Exploratory Within-Leaf & Paired Contrasts (Section S4).

Deterministically replays all post-hoc exploratory aggregations directly from the frozen
v1.0/v1.0 archived data tables (zero new simulations, zero new graph solves, zero model refits).
Outputs all CSV tables to data/exploratory_s4/ (or custom --out).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
REV_DIR = SCRIPT_DIR.parent


def main():
    p = argparse.ArgumentParser(description="Replay v1.0 Section S4 exploratory contrasts from archived tables.")
    p.add_argument("--source", type=Path, default=REV_DIR, help="Revision root containing data/ directory")
    p.add_argument("--out", type=Path, default=REV_DIR / "data" / "exploratory_s4", help="Output CSV directory")
    arg = p.parse_args()

    out = arg.out
    out.mkdir(parents=True, exist_ok=True)
    hashes: dict[str, str] = {}

    def read(rel: str) -> pd.DataFrame:
        fp = arg.source / "data" / rel
        hashes[rel] = hashlib.sha256(fp.read_bytes()).hexdigest()
        return pd.read_csv(fp)

    def save(df: pd.DataFrame, stem: str) -> None:
        df.to_csv(out / f"{stem}.csv", index=False, float_format="%.14g")

    # 1. Matched pairs & 42-condition necrotic vs sink-only outlet contrasts
    q = read("hydraulics/matched_pairs_5pct_v4.csv")
    ids = np.r_[q.cacao_id, q.coffee_id]
    assert len(q) == q.pair_id.nunique() == 82 and len(set(ids)) == 164

    d = read("hydraulics/damage_42cond_matched_v4.csv")
    d = d[d.physical_leaf_id.isin(ids)].copy()
    key = ["physical_leaf_id", "species", "zone", "nominal_area_frac"]
    a = d[d.damage_mode == "necrotic"].set_index(key).sort_index()
    b = d[d.damage_mode == "sink_only"].set_index(key).sort_index()
    assert a.index.is_unique and b.index.is_unique and len(a) == 164 * 42 and len(b) == 164 * 12

    a1 = a.loc[b.index]
    for col in ["cx_mm", "cy_mm", "r_lesion_mm", "realized_area_frac", "realized_area_mm2", "K_intact", "K_spec_intact", "eta_nom"]:
        assert np.allclose(a1[col], b[col], rtol=1e-11, atol=1e-15), col
    assert (b.n_removed_edges == 0).all()
    for s_df in (a, b):
        assert np.allclose(s_df.K_ret, s_df.K_spec_damaged / s_df.K_spec_intact, rtol=1e-9, atol=1e-10)

    x = a1[["realized_area_frac", "backbone_hit", "K_ret"]].rename(
        columns={"K_ret": "both_ret", "backbone_hit": "hit_when_cut"}
    ).copy()
    x["outlets_off_ret"] = b.K_ret
    x["extra_pp"] = 100.0 * (b.K_ret - a1.K_ret)
    assert x.extra_pp.min() >= -1e-7
    x = x.reset_index()
    save(x, "outlet_by_leaf")

    group = ["species", "nominal_area_frac", "zone"]
    s_out = x.groupby(group).agg(
        n=("extra_pp", "size"),
        hits=("hit_when_cut", "sum"),
        median_realized=("realized_area_frac", "median"),
        median_outlets_off_ret=("outlets_off_ret", "median"),
        median_both_ret=("both_ret", "median"),
        median_extra_pp=("extra_pp", "median"),
        extra_q25=("extra_pp", lambda v: v.quantile(0.25)),
        extra_q75=("extra_pp", lambda v: v.quantile(0.75)),
    ).reset_index()
    assert (s_out.n == 82).all()
    save(s_out, "outlet_all_placements")

    z_piv = x.pivot(
        index=["physical_leaf_id", "species"],
        columns=["zone", "nominal_area_frac"],
        values=["extra_pp", "realized_area_frac", "both_ret", "outlets_off_ret"],
    )
    outrows = []
    for f, g in [(0.05, 0.05), (0.2, 0.2), (0.05, 0.2)]:
        for sp, y in z_piv.groupby(level=1):
            gap = lambda c: y[c, "basal_midrib", f] - y[c, "apical_midrib", g]
            outrows.append([
                sp, f, g, len(y),
                int(sum(gap("realized_area_frac") < 0)),
                int(sum(gap("outlets_off_ret") < 0)),
                int(sum(gap("both_ret") < 0)),
                int(sum(gap("extra_pp") > 0)),
                float(gap("extra_pp").median()),
                float(gap("extra_pp").min()),
            ])
    o_w = pd.DataFrame(
        outrows,
        columns="species base tip n smaller_base_area lower_base_outlets_ret lower_base_both_ret larger_extra_at_base median_extra_gap_pp min_extra_gap_pp".split(),
    )
    save(o_w, "within_leaf_checks")

    # 2. Paired conductance rankings & intact-baseline upper bound (82 pairs x 49 rules)
    m = read("hydraulics/damage_multicenter_raw_v4.csv")
    assert set(m.physical_leaf_id) == set(ids) and len(m) == 20664
    assert not m.duplicated(["physical_leaf_id", "center_id", "nominal_area_frac"]).any()
    assert (m.groupby(["physical_leaf_id", "nominal_area_frac"]).size() == 18).all()
    assert np.allclose(m.K_spec_intact * m.K_ret, m.K_spec_damaged, rtol=1e-9, atol=1e-15)

    cols = ["K_ret", "K_spec_intact", "K_spec_damaged"]
    pooled = m.groupby(["nominal_area_frac", "physical_leaf_id"])[cols].mean().reset_index()
    rows = []

    def compare(site: str, f: float, y: pd.DataFrame):
        c_arr, h_arr = [y.loc[q[sp + "_id"], cols].to_numpy().T for sp in ("cacao", "coffee")]
        assert np.allclose(c_arr[1] * c_arr[0], c_arr[2], rtol=1e-9, atol=1e-15)
        assert np.allclose(h_arr[1] * h_arr[0], h_arr[2], rtol=1e-9, atol=1e-15)
        assert not (c_arr == h_arr).any()
        r_b, i_b, j_b = (c_arr > h_arr)
        v = q[["pair_id", "cacao_id", "coffee_id"]].copy()
        v["rule"] = site
        v["nominal_area_frac"] = f
        for sp, t_arr in [("cacao", c_arr), ("coffee", h_arr)]:
            for col, samples in zip(cols, t_arr):
                v[sp + "_" + col] = samples
        v["cacao_higher_ret"] = r_b
        v["cacao_higher_before"] = i_b
        v["cacao_higher_after"] = j_b
        v["changed"] = i_b != j_b
        v["both_hit"] = None if site == "mean18" else np.logical_and(*[y.loc[q[sp + "_id"], "backbone_hit"].to_numpy() for sp in ("cacao", "coffee")])
        rows.append(v)

    for f, y in pooled.groupby("nominal_area_frac"):
        compare("mean18", float(f), y.set_index("physical_leaf_id"))
    for (site, f), y in a.reset_index().groupby(["zone", "nominal_area_frac"]):
        compare(str(site), float(f), y.set_index("physical_leaf_id"))

    ranks = pd.concat(rows, ignore_index=True)
    assert len(ranks) == 82 * 49

    summary = []
    for (site, f), v in ranks.groupby(["rule", "nominal_area_frac"]):
        r_b, i_b, j_b = v.cacao_higher_ret, v.cacao_higher_before, v.cacao_higher_after
        summary.append([
            site, f, len(v), int(sum(i_b)), int(sum(r_b)), int(sum(j_b)),
            int(sum(r_b & ~j_b)), int(sum(~r_b & j_b)), int(sum(r_b & ~i_b)),
            int(sum(~i_b & j_b)), int(sum(i_b & ~j_b)), int(sum(i_b != j_b)),
            "-" if site == "mean18" else int(v.both_hit.sum()),
        ])
    rank = pd.DataFrame(
        summary,
        columns="rule size n C_before C_ret C_after C_ret_F_after F_ret_C_after C_ret_F_before F_to_C C_to_F flips both_hit".split(),
    )
    save(rank, "paired_rank_all_rules")

    # 3. Half-loss held-out OOF R^2 check (P0, P1, P2 from stored predictions)
    df_hl = read("counterfactuals/near_severing_phi_half_cv_oof_v5.csv")
    assert len(df_hl) == df_hl.physical_leaf_id.nunique() == 60
    target = "log10_one_minus_phi_half"
    y_hl = df_hl[target]
    assert np.allclose(y_hl, np.log10(1.0 - df_hl.phi_half))
    models_hl = pd.DataFrame(
        [[col, 1.0 - ((y_hl - df_hl[col]) ** 2).sum() / ((y_hl - y_hl.mean()) ** 2).sum()] for col in df_hl if col.startswith("oof_" + target)],
        columns=["prediction", "OOF_R2"],
    )
    save(models_hl, "half_loss_check")

    # 4. Complete-cut regional flux balance & P068 (60 matched leaves)
    df_att = read("counterfactuals/near_severing_attenuation_60leaves_v5.csv")
    cut = df_att[df_att.attenuation_phi == 1.0].copy()
    assert len(cut) == cut.physical_leaf_id.nunique() == 60
    cut["full"] = np.isclose(cut.distal_source_connected_frac, 1.0, rtol=0.0, atol=1e-10)
    save(cut[["physical_leaf_id", "species", "distal_source_connected_frac", "distal_sink_flux_rel_base", "full"]], "connected_cut")

    w_att = df_att[df_att.attenuation_phi.isin([0.0, 1.0])]
    z_att = w_att[w_att.attenuation_phi.eq(1.0)].set_index("physical_leaf_id")
    base_att = w_att[w_att.attenuation_phi.eq(0.0)].set_index("physical_leaf_id").loc[z_att.index]
    assert z_att.index.is_unique and base_att.index.is_unique and len(z_att) == 60
    assert (base_att.total_sink_flux > base_att.distal_sink_flux).all()
    t_bal = z_att[["pair_id", "species", "K_over_K0", "distal_sink_flux_rel_base", "distal_source_connected_frac"]].copy()
    t_bal["other_flux_rel"] = (z_att.total_sink_flux - z_att.distal_sink_flux) / (base_att.total_sink_flux - base_att.distal_sink_flux)
    t_bal["intact_distal_share"] = base_att.distal_sink_flux / base_att.total_sink_flux
    t_bal["weighted_total"] = t_bal.intact_distal_share * t_bal.distal_sink_flux_rel_base + (1.0 - t_bal.intact_distal_share) * t_bal.other_flux_rel
    assert (t_bal.weighted_total - t_bal.K_over_K0).abs().max() < 1e-8
    assert (t_bal.K_over_K0 < 1.0).all()
    save(t_bal.reset_index(), "regional_balance")

    # 5. Image perturbation numerator/denominator cancellation check (36 leaves)
    df_pt = read("observability/perturbation_36leaves_canonical_all_v4.csv")
    s_pt = df_pt.set_index(["perturbation", "physical_leaf_id"]).sort_index()
    assert s_pt.index.is_unique
    orig_pt = s_pt.loc["ORIGINAL"]
    bl_rows = []
    for perturb, v in df_pt.groupby("perturbation"):
        t_pt = v.set_index("physical_leaf_id").loc[orig_pt.index]
        assert len(t_pt) == 36
        x_pt = t_pt[["K_intact_robin", "K_damaged_robin", "midrib33_K_ret_robin"]] / orig_pt[["K_intact_robin", "K_damaged_robin", "midrib33_K_ret_robin"]]
        assert np.allclose(x_pt.iloc[:, 2], x_pt.iloc[:, 1] / x_pt.iloc[:, 0])
        extra_pt = 100.0 * (x_pt - 1.0).abs()
        ia, ib, r_p = extra_pt.to_numpy().T
        bl_rows.append([
            perturb, len(x_pt), *extra_pt.median().tolist(),
            int(sum((r_p < ia) & (r_p < ib))),
            int(sum((x_pt.iloc[:, 0] - 1.0) * (x_pt.iloc[:, 1] - 1.0) > 0.0)),
        ])
    bl_df = pd.DataFrame(bl_rows, columns="perturbation n abs_intact_pct abs_cut_pct abs_ret_pct retention_smaller_than_both same_sign".split())
    save(bl_df, "sensitivity_all")

    # 6. Intact-baseline ceiling across all 49 rules
    c_rat = ranks.coffee_K_spec_damaged / ranks.cacao_K_spec_intact
    mask_gap = ranks.cacao_higher_ret & ~ranks.cacao_higher_after
    assert (ranks[["cacao_K_ret", "coffee_K_ret"]].values <= 1.0 + 1e-8).all()
    assert (ranks[["cacao_K_ret", "coffee_K_ret"]].values >= -1e-8).all()
    ranks["coffee_post_over_cacao_intact"] = c_rat
    ranks["exceeds_ceiling"] = c_rat > 1.0
    ranks["gap_despite_higher_ret"] = mask_gap
    ranks["gap_above_ceiling"] = mask_gap & (c_rat > 1.0)
    save(ranks, "paired_rank_ledger")

    b_rows = []
    for (site, f), v in ranks.groupby(["rule", "nominal_area_frac"]):
        w_g = v[v.gap_despite_higher_ret]
        b_rows.append([
            site, f, len(v), int(v.exceeds_ceiling.sum()), len(w_g), int(w_g.gap_above_ceiling.sum()),
            float(np.median(v.cacao_K_ret / v.coffee_K_ret)),
            float(np.median(v.coffee_K_spec_damaged / v.cacao_K_spec_intact)),
        ])
    bound = pd.DataFrame(b_rows, columns="rule size n Fpost_above_Cintact Cret_Fpost subset_above_ceiling median_pair_ret_ratio median_Fpost_over_Cintact".split())
    save(bound, "intact_limit_all_rules")

    # 7. Fixed-center off-midrib basal 10% -> 20% transitions
    a10 = a.reset_index().query("zone=='basal_lamina' and nominal_area_frac==0.10").set_index("physical_leaf_id")
    a20 = a.reset_index().query("zone=='basal_lamina' and nominal_area_frac==0.20").set_index("physical_leaf_id").loc[a10.index]
    assert len(a10) == len(a20) == 164
    for col in ["cx_mm", "cy_mm", "dist_to_backbone_mm", "K_intact"]:
        assert np.allclose(a10[col], a20[col], rtol=1e-12, atol=1e-12)
    assert np.allclose(a20.r_lesion_mm, np.sqrt(2.0) * a10.r_lesion_mm)
    assert (a20.K_ret < a10.K_ret).all()
    changes = q[["pair_id", "cacao_id", "coffee_id"]].copy()
    for sz_lbl, tab in [("10", a10), ("20", a20)]:
        for sp in ["cacao", "coffee"]:
            for col in ["backbone_hit", "K_ret"]:
                changes[sp + sz_lbl + col] = tab.loc[q[sp + "_id"], col].to_numpy()
        changes["cacao_ahead" + sz_lbl] = changes["cacao" + sz_lbl + "K_ret"] > changes["coffee" + sz_lbl + "K_ret"]
        assert (changes["cacao" + sz_lbl + "K_ret"] != changes["coffee" + sz_lbl + "K_ret"]).all()
    changes["switch_to_C"] = ~changes.cacao_ahead10 & changes.cacao_ahead20
    changes["bothC_onlyFnew"] = (
        changes.cacao10backbone_hit.eq(1) & changes.cacao20backbone_hit.eq(1)
        & changes.coffee10backbone_hit.eq(0) & changes.coffee20backbone_hit.eq(1)
    )
    save(changes, "off_axis_basal_transitions")

    # 8. 2024 Stage D vs E primary ROI median areole size & IQR/median
    m706 = read("stats/master_706leaves_v5.csv")
    m_de = m706[(m706.dataset == "cacao_ontogeny") & m706.stage.isin(["D", "E"])].copy()
    assert m_de.physical_leaf_id.nunique() == 54 and m_de.stage.value_counts().to_dict() == {"E": 29, "D": 25}
    m_de["iqr_over_median"] = m_de.areole_iqr_mm2 / m_de.areole_median_mm2
    ar_cols = ["areole_median_mm2", "areole_iqr_mm2", "iqr_over_median", "areole_cv"]
    assert m_de[ar_cols].notna().all().all()
    save(m_de[["physical_leaf_id", "stage"] + ar_cols], "primary_areoles")

    # 9. Pre-cut shuffling ratios (CF2)
    cf = read("counterfactuals/counterfactual_60leaves_all_models_v4.csv")
    cf = cf[cf.model.str.startswith("CF2")].copy()
    assert len(cf) == 180 and not cf.duplicated(["model", "physical_leaf_id"]).any()
    agg_sh = cf.groupby(["species", "model"])[["K_intact_rel_orig", "K_damaged_mid33_rel_orig_dmg"]].median().reset_index()
    save(agg_sh, "shuffling_ratios")

    # 10. Illustrative hypothetical rescaling sensitivity (archived only, not cited as empirical error)
    u10 = ranks[(ranks.rule == "mean18") & (ranks.nominal_area_frac == 0.1)].copy()
    sc = []
    for scale in [0.8, 0.9, 1.0, 1.1, 1.2, 1.5]:
        odd = u10.cacao_higher_ret & (u10.cacao_K_spec_damaged * scale < u10.coffee_K_spec_damaged)
        sc.append([scale, int(sum(u10.coffee_post_over_cacao_intact > scale)), int(sum(odd)), int(sum(odd & (u10.coffee_post_over_cacao_intact > scale)))])
    save(pd.DataFrame(sc, columns=["multiplier_cacao_only", "n_above_bound", "n_discordant", "n_discordant_above_bound"]), "illustrative_rescaling_10pct_mean18")

    (out / "source_sha256.json").write_text(json.dumps(hashes, indent=2) + "\n", encoding="utf-8")

    # Core self-assertions
    assert (t_bal.K_over_K0 > t_bal.distal_sink_flux_rel_base).all() and int((t_bal.other_flux_rel > 1.0 + 1e-8).sum()) == 37
    assert int(cut.full.sum()) == 55
    assert int((t_bal.distal_source_connected_frac.abs() < 1e-10).sum()) == 1
    assert np.allclose(t_bal.loc[["CACAO_3G_CCN51_L083", "COFFEE_R054"], ["K_over_K0", "distal_sink_flux_rel_base"]].to_numpy(), [[0.495116, 0.0], [0.519799, 0.1757215]], atol=1e-6)
    assert len(u10) == 82 and int(u10.cacao_higher_ret.sum()) == 75 and int(u10.gap_despite_higher_ret.sum()) == 47 and int(u10.gap_above_ceiling.sum()) == 38
    assert int(u10.exceeds_ceiling.sum()) == 42 and int(u10.changed.sum()) == 1
    assert int(changes.switch_to_C.sum()) == 51 and int((changes.switch_to_C & changes.bothC_onlyFnew).sum()) == 48
    assert not (changes.cacao_ahead10 & ~changes.cacao_ahead20).any()
    assert (o_w.larger_extra_at_base == 82).all()
    assert (o_w[o_w.base != o_w.tip][["smaller_base_area", "lower_base_both_ret"]].values == 82).all()
    ac = rank[rank.rule.str.endswith("_midrib")]
    w_ov = ac.pivot(index="size", columns="rule", values="F_to_C")[["basal_midrib", "mid_midrib", "apical_midrib"]]
    assert np.all(np.diff(w_ov.values, axis=1) < 0) and w_ov.shape == (7, 3)
    assert (ac.C_before == 30).all() and (ac.C_to_F == 0).all() and (ac.both_hit == 82).all()
    assert w_ov.loc[0.1].tolist() == [23, 7, 1]
    assert ac[ac["size"] == 0.1].set_index("rule").loc[w_ov.columns].C_ret.tolist() == [81, 80, 81]
    print("=== v5_2_04b EXPLORATORY S4 REPLAY COMPLETE: ALL 14 CSVs & SELF-ASSERTIONS PASSED ===", flush=True)


if __name__ == "__main__":
    main()

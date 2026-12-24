#!/usr/bin/env python3
"""Generate publication-grade 300 DPI figure for Revisi 7 Appendix."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.patches import Polygon as MplPolygon
from shapely.geometry import shape

from flaresight.evaluation.triage import assign_advisory_tier


def _geom_to_patches(geom):
    patches = []
    if geom.geom_type == "Polygon":
        patches.append(MplPolygon(np.asarray(geom.exterior.coords), closed=True))
    elif geom.geom_type == "MultiPolygon":
        for p in geom.geoms:
            patches.append(MplPolygon(np.asarray(p.exterior.coords), closed=True))
    return patches


def _geom_to_lines(geom):
    lines = []
    if geom.geom_type == "LineString":
        lines.append(np.asarray(geom.coords))
    elif geom.geom_type == "MultiLineString":
        for g in geom.geoms:
            lines.append(np.asarray(g.coords))
    return lines


def main() -> None:
    ext_dir = Path("data/external")
    reports_dir = Path("reports")
    out_path = reports_dir / "figures" / "flaresight_revisi7_pilot_and_calibration.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Load spatial layers
    wk_data = json.loads((ext_dir / "esdm_wk_migas_konvensional.geojson").read_text(encoding="utf-8"))
    pipe_lines = []
    for pf in [
        "esdm_infrastruktur_pipa_gas.geojson",
        "esdm_pipa_transmisi_gas.geojson",
        "esdm_pipa_distribusi_gas.geojson",
    ]:
        pdata = json.loads((ext_dir / pf).read_text(encoding="utf-8"))
        for feat in pdata.get("features", []):
            if feat.get("geometry"):
                pipe_lines.extend(_geom_to_lines(shape(feat["geometry"])))

    wk_patches = []
    for feat in wk_data.get("features", []):
        if feat.get("geometry"):
            wk_patches.extend(_geom_to_patches(shape(feat["geometry"])))

    # Load 2025 h=2 predictions joined with ESDM spatial data
    pred_h2 = pd.read_csv(reports_dir / "v3_holdout_predictions_h2.csv")
    sp = pd.read_csv(reports_dir / "indonesia_sites_spatial_esdm.csv")
    df25 = pred_h2[pred_h2["target_year"] == 2025].merge(
        sp[["flare_id", "in_esdm_wk", "wk_name", "dist_to_gas_pipe_km", "within_5km_gas_pipe"]],
        on="flare_id",
        how="left",
    )
    df25["advisory_tier"] = df25.apply(assign_advisory_tier, axis=1)

    pilot = df25[df25["basin"].isin(["Sumatra", "East_Kalimantan"])].copy()
    rec_tiein = pilot[(pilot["advisory_tier"] == "Gas recovery") & (pilot["within_5km_gas_pipe"])]
    rec_onsite = pilot[(pilot["advisory_tier"] == "Gas recovery") & (~pilot["within_5km_gas_pipe"])]
    other_pilot = pilot[pilot["advisory_tier"] != "Gas recovery"]

    # Load verified summary numbers
    v3_sum = json.loads((reports_dir / "v3_results_summary.json").read_text(encoding="utf-8"))
    diag = json.loads((reports_dir / "scenario_b_diagnostics.json").read_text(encoding="utf-8"))

    # Create clean 2-panel figure (11.6 x 4.6 in)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.8,
        }
    )
    fig, (ax_map, ax_cal) = plt.subplots(
        1, 2, figsize=(11.6, 4.55), gridspec_kw={"width_ratios": [1.45, 1.0]}
    )

    # --- PANEL A: Spatial Pilot Map (Sumatra + East Kalimantan) ---
    ax_map.set_facecolor("#F8FAFC")
    # WK polygons
    pc = PatchCollection(
        wk_patches,
        facecolor="#E2E8F0",
        edgecolor="#94A3B8",
        linewidth=0.45,
        alpha=0.75,
        zorder=1,
    )
    ax_map.add_collection(pc)

    # ESDM Gas Pipelines
    lc = LineCollection(
        pipe_lines,
        colors="#0D9488",
        linewidths=0.9,
        alpha=0.72,
        zorder=2,
    )
    ax_map.add_collection(lc)

    # Pilot bounding boxes (subtle dashed frames)
    for b_label, (la0, la1, lo0, lo1), tx, ty in [
        ("Sumatra Pilot (212 sites, 60.3% vol.)", (-6.0, 5.8, 95.0, 106.5), 95.1, 6.02),
        ("East Kalimantan Pilot (68 sites, 13.2% vol.)", (-2.5, 4.5, 115.0, 119.5), 109.7, 4.78),
    ]:
        rect = mpatches.Rectangle(
            (lo0, la0),
            lo1 - lo0,
            la1 - la0,
            fill=False,
            edgecolor="#475569",
            linestyle="--",
            linewidth=0.8,
            alpha=0.65,
            zorder=2,
        )
        ax_map.add_patch(rect)
        ax_map.text(
            tx,
            ty,
            b_label,
            fontsize=7.3,
            fontweight="bold",
            color="#334155",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#CBD5E1", alpha=0.92),
            zorder=6,
        )

    # Plot sites
    ax_map.scatter(
        other_pilot["lon"],
        other_pilot["lat"],
        s=12,
        c="#64748B",
        alpha=0.45,
        edgecolors="none",
        label=f"Other pilot sites (n={len(other_pilot)})",
        zorder=3,
    )
    ax_map.scatter(
        rec_onsite["lon"],
        rec_onsite["lat"],
        s=44,
        c="#1D4ED8",
        marker="o",
        edgecolors="white",
        linewidths=0.7,
        label=f"Recovery >5 km on-site/FGRU (n={len(rec_onsite)}, {rec_onsite['pred_p50_mmscfd'].sum():.1f} MMSCFD)",
        zorder=4,
    )
    ax_map.scatter(
        rec_tiein["lon"],
        rec_tiein["lat"],
        s=78,
        c="#EA580C",
        marker="^",
        edgecolors="white",
        linewidths=0.8,
        label=f"Recovery ≤5 km pipeline tie-in (n={len(rec_tiein)}, {rec_tiein['pred_p50_mmscfd'].sum():.1f} MMSCFD)",
        zorder=5,
    )

    # Legend proxies for WK & Pipeline
    wk_proxy = mpatches.Patch(facecolor="#E2E8F0", edgecolor="#94A3B8", label="ESDM Working Areas (97.9% pilot mapped)")
    pipe_proxy = plt.Line2D([0], [0], color="#0D9488", lw=1.4, label="ESDM Natural Gas Pipelines (470 segments)")
    handles, labels = ax_map.get_legend_handles_labels()
    ax_map.legend(
        handles=[wk_proxy, pipe_proxy] + handles,
        loc="lower left",
        fontsize=6.9,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        framealpha=0.94,
    )

    ax_map.set_xlim(94.5, 120.2)
    ax_map.set_ylim(-6.6, 6.95)
    ax_map.set_xlabel("Longitude (°E)", fontsize=8.5, color="#334155")
    ax_map.set_ylabel("Latitude (°N)", fontsize=8.5, color="#334155")
    ax_map.tick_params(labelsize=7.8)
    ax_map.grid(True, linestyle=":", alpha=0.35, color="#94A3B8")
    ax_map.set_title(
        "A. Sumatra & East Kalimantan Spatial Pilot (h=2, Target 2025)",
        fontsize=9.6,
        fontweight="bold",
        color="#0F172A",
        pad=8,
    )

    # --- PANEL B: Calibration (PICP) & Sharpness (Winkler Score) ---
    # Use verified Revisi 6 / v3 exact PICP + Scenario B Winkler scores
    # Wait: let's read exact PICP directly from v3_results_summary.json so figure matches JSON 100%!
    h1_q = v3_sum["horizon_1_results"]["quantile_forecasting"]["Overall_All_Sites"]
    h2_q = v3_sum["horizon_2_zero_leakage_results"]["quantile_forecasting"]["Overall_All_Sites"]

    groups = ["h=1\n(No-Lag Ref.)", "h=2\n(Lag-Realistic)"]
    picp_idn = [
        h1_q["ML_IndonesiaOnly_Quantile"]["picp_p10_p90"] * 100,
        h2_q["ML_IndonesiaOnly_Quantile"]["picp_p10_p90"] * 100,
    ]
    picp_glob = [
        h1_q["ML_GlobalPooled_Quantile"]["picp_p10_p90"] * 100,
        h2_q["ML_GlobalPooled_Quantile"]["picp_p10_p90"] * 100,
    ]
    picp_reg = [
        h1_q["Baseline_LastYear_RegimeInterval"]["picp_p10_p90"] * 100,
        h2_q["Baseline_LastYear_RegimeInterval"]["picp_p10_p90"] * 100,
    ]

    w_ml = [
        diag["ml_extras"]["h1"]["sharpness_and_winkler"]["ML_GlobalPooled"]["winkler_score_log1p"],
        diag["ml_extras"]["h2"]["sharpness_and_winkler"]["ML_GlobalPooled"]["winkler_score_log1p"],
    ]
    w_reg = [
        diag["ml_extras"]["h1"]["sharpness_and_winkler"]["Baseline_LastYear_RegimeInterval"]["winkler_score_log1p"],
        diag["ml_extras"]["h2"]["sharpness_and_winkler"]["Baseline_LastYear_RegimeInterval"]["winkler_score_log1p"],
    ]

    x = np.arange(len(groups))
    bw = 0.25

    ax_cal.axhspan(75, 85, color="#DCFCE7", alpha=0.65, zorder=0, label="Target PICP band (75–85%)")
    ax_cal.axhline(80, color="#15803D", linestyle="--", linewidth=1.0, zorder=1, label="Nominal 80% coverage")

    b1 = ax_cal.bar(x - bw, picp_idn, bw, color="#94A3B8", label="IDN-Only LightGBM", zorder=3)
    b2 = ax_cal.bar(x, picp_glob, bw, color="#1B365D", label="Global Pooled LightGBM", zorder=3)
    b3 = ax_cal.bar(x + bw, picp_reg, bw, color="#CBD5E1", edgecolor="#64748B", linewidth=0.7, label="Regime Last-Yr Baseline", zorder=3)

    for bars, vals in [(b1, picp_idn), (b2, picp_glob), (b3, picp_reg)]:
        for bar, v in zip(bars, vals):
            ax_cal.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 0.9,
                f"{v:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold" if bars is b2 else "normal",
                color="#0F172A",
            )

    # Annotate Winkler scores (lower is better) inside/above bars cleanly
    for i in range(len(groups)):
        ax_cal.text(
            x[i],
            62.5,
            f"Winkler ↓\nML: {w_ml[i]:.3f}\nBase: {w_reg[i]:.3f}",
            ha="center",
            va="center",
            fontsize=7.1,
            color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#F8FAFC", edgecolor="#94A3B8", alpha=0.95),
            zorder=5,
        )

    ax_cal.set_xticks(x)
    ax_cal.set_xticklabels(groups, fontsize=8.5, fontweight="bold")
    ax_cal.set_ylim(55, 105)
    ax_cal.set_ylabel("P10–P90 Interval Coverage / PICP (%)", fontsize=8.5, color="#334155")
    ax_cal.tick_params(labelsize=7.8)
    ax_cal.grid(axis="y", linestyle=":", alpha=0.35, color="#94A3B8")
    ax_cal.legend(loc="upper center", fontsize=6.5, frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=2)
    ax_cal.set_title(
        "B. Uncertainty Calibration & Sharpness (2023–2025)",
        fontsize=9.6,
        fontweight="bold",
        color="#0F172A",
        pad=8,
    )

    fig.tight_layout(pad=1.2)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved figure to {out_path}")


if __name__ == "__main__":
    main()

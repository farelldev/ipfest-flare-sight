#!/usr/bin/env python3
"""Run Scenario B diagnostics: ESDM One Map spatial join pilot + extra v3 ML audits."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from flaresight.config import load_config
from flaresight.data.loader import assign_basin, load_catalog_raw
from flaresight.evaluation.metrics import (
    cluster_bootstrap_delta_ci,
    eval_quantile,
    pinball_loss_vec,
)
from flaresight.evaluation.triage import assign_advisory_tier
from flaresight.features.panel import build_causal_panel
from flaresight.spatial.esdm import download_esdm_layers, run_spatial_join_pilot


def winkler_score(y_true: np.ndarray, lo: np.ndarray, hi: np.ndarray, alpha: float = 0.20) -> float:
    """Interval score (Winkler score) for (1 - alpha) prediction interval (lower is better)."""
    lo_c = np.maximum(0.0, np.minimum(lo, hi))
    hi_c = np.maximum(lo_c, hi)
    width = hi_c - lo_c
    below = np.maximum(0.0, lo_c - y_true)
    above = np.maximum(0.0, y_true - hi_c)
    return float(np.mean(width + (2.0 / alpha) * (below + above)))


def main() -> None:
    cfg = load_config("config/config.yaml")
    ext_dir = Path("data/external")
    reports_dir = Path("reports")

    # 1. Download ESDM One Map official layers (cached if already present)
    layer_counts = download_esdm_layers(ext_dir, force=False)

    # 2. Load raw catalog & reconcile 374 vs 378 sites
    df_proc, load_audit = load_catalog_raw(cfg.paths.raw_catalog)
    idn_le22 = df_proc[(df_proc["is_idn"]) & (df_proc["year"] <= 2022)].copy()
    sites_proc_le22 = set(idn_le22["flare_id"].unique())
    sites_det_le22 = set(idn_le22.loc[idn_le22["n_det"] > 0, "flare_id"].unique())
    diff_4 = sorted(sites_proc_le22 - sites_det_le22)

    idn_2022 = df_proc[(df_proc["is_idn"]) & (df_proc["year"] == 2022)].copy()
    idn_2022["basin"] = [assign_basin(la, lo, cfg.basins) for la, lo in zip(idn_2022["lat"], idn_2022["lon"])]

    # Unique Indonesian sites across 2022 (378) + any holdout sites
    pred_h1 = pd.read_csv(reports_dir / "v3_holdout_predictions_h1.csv")
    pred_h2 = pd.read_csv(reports_dir / "v3_holdout_predictions_h2.csv")

    all_idn_sites = (
        df_proc[df_proc["is_idn"]]
        .sort_values("year")
        .groupby("flare_id", as_index=False)
        .last()[["flare_id", "lat", "lon", "upstream_class"]]
    )
    all_idn_sites["basin"] = [
        assign_basin(la, lo, cfg.basins) for la, lo in zip(all_idn_sites["lat"], all_idn_sites["lon"])
    ]

    # 3. Run real spatial join on all Indonesian sites
    sites_spatial, spatial_meta = run_spatial_join_pilot(all_idn_sites, ext_dir, tie_in_km=5.0)
    sites_spatial.to_csv(reports_dir / "indonesia_sites_spatial_esdm.csv", index=False)

    # Merge spatial attributes onto 2022 baseline (378 sites) and h=2 / h=1 2025 forecasts
    sp_cols = [
        "flare_id",
        "in_esdm_wk",
        "wk_name",
        "wk_operator",
        "wk_status",
        "dist_to_wk_km",
        "dist_to_gas_pipe_km",
        "nearest_pipe_layer",
        "within_5km_gas_pipe",
    ]
    idn_2022_sp = idn_2022.merge(sites_spatial[sp_cols], on="flare_id", how="left")
    pilot_2022 = idn_2022_sp[idn_2022_sp["basin"].isin(["Sumatra", "East_Kalimantan"])].copy()

    def summarize_spatial_cohort(df: pd.DataFrame) -> Dict:
        ge05 = df[df["mmscfd"] >= 0.5]
        pers_ge05 = df[(df["regime"] == "persistent") & (df["mmscfd"] >= 0.5)]
        oil = df[df["upstream_class"] == "oil"]
        oil_wk_totals = (
            oil[oil["in_esdm_wk"]]
            .groupby("wk_name")["mmscfd"]
            .agg(["count", "sum"])
            .sort_values("sum", ascending=False)
        )
        return {
            "n_sites": int(len(df)),
            "total_mmscfd": round(float(df["mmscfd"].sum()), 2),
            "in_esdm_wk_count": int(df["in_esdm_wk"].sum()),
            "in_esdm_wk_pct": round(float(df["in_esdm_wk"].mean() * 100.0), 1),
            "unique_esdm_wks": int(df.loc[df["in_esdm_wk"], "wk_name"].nunique()),
            "within_5km_pipe_all": int(df["within_5km_gas_pipe"].sum()),
            "within_5km_pipe_all_pct": round(float(df["within_5km_gas_pipe"].mean() * 100.0), 1),
            "median_dist_pipe_km": round(float(df["dist_to_gas_pipe_km"].median()), 2),
            "ge05_n": int(len(ge05)),
            "ge05_vol_mmscfd": round(float(ge05["mmscfd"].sum()), 2),
            "ge05_within_5km": int(ge05["within_5km_gas_pipe"].sum()),
            "ge05_within_5km_vol_mmscfd": round(float(ge05.loc[ge05["within_5km_gas_pipe"], "mmscfd"].sum()), 2),
            "ge05_gt_5km": int((~ge05["within_5km_gas_pipe"]).sum()),
            "ge05_gt_5km_vol_mmscfd": round(float(ge05.loc[~ge05["within_5km_gas_pipe"], "mmscfd"].sum()), 2),
            "pers_ge05_n": int(len(pers_ge05)),
            "pers_ge05_within_5km": int(pers_ge05["within_5km_gas_pipe"].sum()),
            "pers_ge05_within_5km_vol": round(float(pers_ge05.loc[pers_ge05["within_5km_gas_pipe"], "mmscfd"].sum()), 2),
            "pers_ge05_gt_5km": int((~pers_ge05["within_5km_gas_pipe"]).sum()),
            "pers_ge05_gt_5km_vol": round(float(pers_ge05.loc[~pers_ge05["within_5km_gas_pipe"], "mmscfd"].sum()), 2),
            "oil_wks_ge_2_mmscfd_count": int((oil_wk_totals["sum"] >= 2.0).sum()),
            "top_5_oil_wks": [
                {"wk_name": idx, "n_oil_flares": int(r["count"]), "oil_mmscfd": round(float(r["sum"]), 2)}
                for idx, r in oil_wk_totals.head(5).iterrows()
            ],
        }

    # Spatial join on h=2 & h=1 2025 forecast recovery shortlists (pilot basins + all IDN)
    forecast_spatial = {}
    for tag, pdf in [("h1", pred_h1), ("h2", pred_h2)]:
        df_sp = pdf.merge(sites_spatial[sp_cols], on="flare_id", how="left")
        df_sp["advisory_tier"] = df_sp.apply(assign_advisory_tier, axis=1)
        df_2025 = df_sp[df_sp["target_year"] == 2025]
        df_2025_pilot = df_2025[df_2025["basin"].isin(["Sumatra", "East_Kalimantan"])]
        rec_all = df_2025[df_2025["advisory_tier"] == "Gas recovery"]
        rec_pilot = df_2025_pilot[df_2025_pilot["advisory_tier"] == "Gas recovery"]
        forecast_spatial[tag] = {
            "all_2025_tier_counts": df_2025["advisory_tier"].value_counts().to_dict(),
            "pilot_2025_tier_counts": df_2025_pilot["advisory_tier"].value_counts().to_dict(),
            "all_2025_gas_recovery_total": int(len(rec_all)),
            "all_2025_gas_recovery_tiein_le5km": int(rec_all["within_5km_gas_pipe"].sum()),
            "all_2025_gas_recovery_onsite_gt5km": int((~rec_all["within_5km_gas_pipe"]).sum()),
            "all_2025_gas_recovery_tiein_pred_p50": round(float(rec_all.loc[rec_all["within_5km_gas_pipe"], "pred_p50_mmscfd"].sum()), 2),
            "all_2025_gas_recovery_onsite_pred_p50": round(float(rec_all.loc[~rec_all["within_5km_gas_pipe"], "pred_p50_mmscfd"].sum()), 2),
            "pilot_2025_gas_recovery_total": int(len(rec_pilot)),
            "pilot_2025_gas_recovery_tiein_le5km": int(rec_pilot["within_5km_gas_pipe"].sum()),
            "pilot_2025_gas_recovery_onsite_gt5km": int((~rec_pilot["within_5km_gas_pipe"]).sum()),
            "pilot_2025_gas_recovery_tiein_pred_p50": round(float(rec_pilot.loc[rec_pilot["within_5km_gas_pipe"], "pred_p50_mmscfd"].sum()), 2),
            "pilot_2025_gas_recovery_onsite_pred_p50": round(float(rec_pilot.loc[~rec_pilot["within_5km_gas_pipe"], "pred_p50_mmscfd"].sum()), 2),
            "pilot_2025_gas_recovery_in_wk": int(rec_pilot["in_esdm_wk"].sum()),
            "pilot_2025_gas_recovery_unique_wks": int(rec_pilot.loc[rec_pilot["in_esdm_wk"], "wk_name"].nunique()),
        }

    # 4. Extra ML Diagnostics (Sharpness/Winkler, NOAA-21 2023 vs 2024-2025, h=2 CI vs 3-yr mean, 2025 Top-20 drop)
    ml_extras: Dict = {}
    for h, pdf in [(1, pred_h1), (2, pred_h2)]:
        panel = build_causal_panel(df_proc, horizon=h)
        # Reconstruct exact baseline predictions on holdout for sharpness/Winkler/CI vs 3-yr mean & NOAA-21
        parts = []
        for ty in cfg.holdout_years:
            oy = ty - h
            tr_i = panel[(panel["is_idn"]) & (panel["target_year"] <= oy)]
            ho = panel[(panel["is_idn"]) & (panel["target_year"] == ty)].copy()
            res_p = (tr_i["target_y"] - tr_i["y_t"]).to_numpy()
            q10_p, q90_p = np.quantile(res_p, [0.10, 0.90])
            res_r = (tr_i["target_y"] - tr_i["y_roll3_mean"]).to_numpy()
            q10_r, q90_r = np.quantile(res_r, [0.10, 0.90])
            reg_q = (
                tr_i.assign(res=tr_i["target_y"] - tr_i["y_t"])
                .groupby("regime_code")["res"]
                .agg(rq10=lambda s: float(np.quantile(s, 0.10)), rq90=lambda s: float(np.quantile(s, 0.90)))
                .to_dict("index")
            )
            ho["b_reg_p10"] = [y + reg_q.get(r, {"rq10": q10_p})["rq10"] for y, r in zip(ho["y_t"], ho["regime_code"])]
            ho["b_reg_p50"] = ho["y_t"]
            ho["b_reg_p90"] = [y + reg_q.get(r, {"rq90": q90_p})["rq90"] for y, r in zip(ho["y_t"], ho["regime_code"])]
            ho["b_r3_p10"] = ho["y_roll3_mean"] + q10_r
            ho["b_r3_p50"] = ho["y_roll3_mean"]
            ho["b_r3_p90"] = ho["y_roll3_mean"] + q90_r
            parts.append(ho)

        ho_full = pd.concat(parts, ignore_index=True).merge(
            pdf[["flare_id", "year", "target_year", "pred_p10_mmscfd", "pred_p50_mmscfd", "pred_p90_mmscfd", "prob_pers_ml", "prob_high_ml"]],
            on=["flare_id", "year", "target_year"],
            how="inner",
        )
        assert len(ho_full) == len(pdf), f"Merge mismatch for h={h}"

        y_true = ho_full["target_y"].to_numpy()
        g10 = np.log1p(ho_full["pred_p10_mmscfd"].to_numpy())
        g50 = np.log1p(ho_full["pred_p50_mmscfd"].to_numpy())
        g90 = np.log1p(ho_full["pred_p90_mmscfd"].to_numpy())

        def pb_vec(p10, p50, p90):
            p10c = np.maximum(0.0, np.minimum(p10, p50))
            p90c = np.maximum(p90, p50)
            p50c = np.maximum(0.0, p50)
            return (
                pinball_loss_vec(y_true, p10c, 0.10)
                + pinball_loss_vec(y_true, p50c, 0.50)
                + pinball_loss_vec(y_true, p90c, 0.90)
            ) / 3.0

        l_ml = pb_vec(g10, g50, g90)
        l_reg = pb_vec(ho_full["b_reg_p10"].to_numpy(), ho_full["b_reg_p50"].to_numpy(), ho_full["b_reg_p90"].to_numpy())
        l_r3 = pb_vec(ho_full["b_r3_p10"].to_numpy(), ho_full["b_r3_p50"].to_numpy(), ho_full["b_r3_p90"].to_numpy())
        act = (ho_full["target_mmscfd"] > 0).to_numpy()

        # Sharpness & Winkler score (on log1p MMSCFD)
        sharpness = {}
        for name, lo, hi in [
            ("ML_GlobalPooled", g10, g90),
            ("Baseline_LastYear_RegimeInterval", ho_full["b_reg_p10"].to_numpy(), ho_full["b_reg_p90"].to_numpy()),
            ("Baseline_3YrMean_GlobalInterval", ho_full["b_r3_p10"].to_numpy(), ho_full["b_r3_p90"].to_numpy()),
        ]:
            lo_c = np.maximum(0.0, np.minimum(lo, hi))
            hi_c = np.maximum(lo_c, hi)
            sharpness[name] = {
                "mean_width_log1p": round(float(np.mean(hi_c - lo_c)), 4),
                "mean_width_mmscfd": round(float(np.mean(np.expm1(hi_c) - np.expm1(lo_c))), 4),
                "winkler_score_log1p": round(winkler_score(y_true, lo_c, hi_c, alpha=0.20), 4),
                "active_mean_width_log1p": round(float(np.mean((hi_c - lo_c)[act])), 4),
                "active_winkler_score_log1p": round(winkler_score(y_true[act], lo_c[act], hi_c[act], alpha=0.20), 4),
            }

        # Constellation stability: 2023 (2-sat) vs 2024-2025 (3-sat + NOAA-21)
        m23 = (ho_full["target_year"] == 2023).to_numpy()
        m2425 = ho_full["target_year"].isin([2024, 2025]).to_numpy()
        constellation = {
            "2023_2sat": {
                "n": int(m23.sum()),
                "ML": eval_quantile(y_true[m23], g10[m23], g50[m23], g90[m23]),
                "RegimeLastYr": eval_quantile(
                    y_true[m23], ho_full["b_reg_p10"].to_numpy()[m23], ho_full["b_reg_p50"].to_numpy()[m23], ho_full["b_reg_p90"].to_numpy()[m23]
                ),
                "Mean3Yr": eval_quantile(
                    y_true[m23], ho_full["b_r3_p10"].to_numpy()[m23], ho_full["b_r3_p50"].to_numpy()[m23], ho_full["b_r3_p90"].to_numpy()[m23]
                ),
            },
            "2024_2025_3sat_NOAA21": {
                "n": int(m2425.sum()),
                "ML": eval_quantile(y_true[m2425], g10[m2425], g50[m2425], g90[m2425]),
                "RegimeLastYr": eval_quantile(
                    y_true[m2425], ho_full["b_reg_p10"].to_numpy()[m2425], ho_full["b_reg_p50"].to_numpy()[m2425], ho_full["b_reg_p90"].to_numpy()[m2425]
                ),
                "Mean3Yr": eval_quantile(
                    y_true[m2425], ho_full["b_r3_p10"].to_numpy()[m2425], ho_full["b_r3_p50"].to_numpy()[m2425], ho_full["b_r3_p90"].to_numpy()[m2425]
                ),
            },
        }

        # Diagnose 2025 Top-20 >=0.5 MMSCFD false positives
        sub25 = ho_full[ho_full["target_year"] == 2025].sort_values("prob_high_ml", ascending=False).head(20)
        fp25 = sub25[sub25["target_ge_05_mmscfd"] == 0]
        # Also compare total positives per year
        pos_by_yr = ho_full.groupby("target_year")["target_ge_05_mmscfd"].sum().to_dict()
        vol_by_yr = ho_full.groupby("target_year")["target_mmscfd"].sum().round(2).to_dict()

        ml_extras[f"h{h}"] = {
            "bootstrap_95ci_overall_ml_vs_3yrmean": cluster_bootstrap_delta_ci(
                ho_full["flare_id"].to_numpy(), l_ml, l_r3, n_boot=cfg.pinball_resamples, seed=cfg.seed
            ),
            "bootstrap_95ci_active_ml_vs_3yrmean": cluster_bootstrap_delta_ci(
                ho_full["flare_id"].to_numpy()[act], l_ml[act], l_r3[act], n_boot=cfg.pinball_resamples, seed=cfg.seed
            ),
            "sharpness_and_winkler": sharpness,
            "constellation_stability": constellation,
            "positives_ge05_by_year": {str(int(k)): int(v) for k, v in pos_by_yr.items()},
            "total_target_mmscfd_by_year": {str(int(k)): float(v) for k, v in vol_by_yr.items()},
            "top20_2025_hits": int(sub25["target_ge_05_mmscfd"].sum()),
            "top20_2025_fp_count": int(len(fp25)),
            "top20_2025_fp_details": [
                {
                    "flare_id": r["flare_id"],
                    "origin_year": int(r["year"]),
                    "origin_mmscfd": round(float(r["mmscfd_t"]), 3),
                    "target_2025_mmscfd": round(float(r["target_mmscfd"]), 3),
                    "target_2025_n_clear": int(r["target_n_clear"]),
                    "prob_high_ml": round(float(r["prob_high_ml"]), 3),
                    "upstream_class": r["upstream_class"],
                }
                for _, r in fp25.iterrows()
            ],
        }

    out = {
        "esdm_layer_counts": layer_counts,
        "spatial_meta": spatial_meta,
        "reconcile_374_vs_378": {
            "processed_le2022": len(sites_proc_le22),
            "detected_le2022": len(sites_det_le22),
            "undetected_le2022_sites": diff_4,
        },
        "spatial_2022_all_idn_378": summarize_spatial_cohort(idn_2022_sp),
        "spatial_2022_pilot_280": summarize_spatial_cohort(pilot_2022),
        "spatial_2025_forecasts": forecast_spatial,
        "ml_extras": ml_extras,
    }
    out_path = reports_dir / "scenario_b_diagnostics.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

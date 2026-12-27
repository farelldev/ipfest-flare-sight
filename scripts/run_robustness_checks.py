#!/usr/bin/env python3
"""Backtest the recovery shortlist and Top-K capture from the saved holdout predictions.

Needs only the CSVs already in reports/. If the raw Zenodo catalog is present, the
capture interval is also computed against the 3-year-mean baseline.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from flaresight.config import load_config
from flaresight.data.loader import load_catalog_raw
from flaresight.evaluation.backtest import (
    cluster_bootstrap_capture_diff_ci,
    equal_length_comparison,
    recovery_backtest,
    simple_payback_years,
    summarize_shortlist,
    threshold_sensitivity,
)
from flaresight.features.panel import build_causal_panel

PILOT_BASINS = ("Sumatra", "East_Kalimantan")
# Asihono et al. (2024): sum of the five investment items, and the lowest yearly gas price.
ZONE4_CAPEX_MUSD = 4.924
PRICES_USD_PER_MMBTU = {"zone4_contract_low": 5.61, "hgbt_feedstock_2025": 6.5}


def last_year_rule(df: pd.DataFrame) -> pd.DataFrame:
    """Naive shortlist: persistent and >= 0.5 MMSCFD in the origin year."""
    return df[(df["regime"].str.lower() == "persistent") & (df["mmscfd_t"] >= 0.5)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/config.yaml"))
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()

    cfg = load_config(args.config)
    reports_dir = cfg.paths.reports_dir
    spatial = pd.read_csv(reports_dir / "indonesia_sites_spatial_esdm.csv")[["flare_id", "dist_to_gas_pipe_km"]]
    df_proc = load_catalog_raw(cfg.paths.raw_catalog)[0] if cfg.paths.raw_catalog.exists() else None

    out = {}
    for h in cfg.horizons:
        pred = pd.read_csv(reports_dir / f"v3_holdout_predictions_h{h}.csv").merge(
            spatial, on="flare_id", how="left", validate="many_to_one"
        )
        pilot = pred[pred["basin"].isin(PILOT_BASINS)]

        naive = {
            str(int(y)): summarize_shortlist(last_year_rule(g).assign(pred_p50_mmscfd=lambda d: d["mmscfd_t"]), g)
            for y, g in pilot.groupby("target_year")
        }
        naive["pooled"] = summarize_shortlist(
            last_year_rule(pilot).assign(pred_p50_mmscfd=lambda d: d["mmscfd_t"]), pilot
        )

        capture = {
            f"top_{k}_p50_vs_last_year": cluster_bootstrap_capture_diff_ci(
                pred, "pred_p50_mmscfd", "mmscfd_t", k=k, n_boot=args.n_boot, seed=cfg.seed
            )
            for k in cfg.top_k
        }
        if df_proc is not None:
            panel = build_causal_panel(df_proc, horizon=h)[["flare_id", "target_year", "y_roll3_mean"]]
            with_mean = pred.merge(panel, on=["flare_id", "target_year"], how="left", validate="one_to_one")
            for k in cfg.top_k:
                capture[f"top_{k}_p50_vs_3yr_mean"] = cluster_bootstrap_capture_diff_ci(
                    with_mean, "pred_p50_mmscfd", "y_roll3_mean", k=k, n_boot=args.n_boot, seed=cfg.seed
                )

        out[f"h{h}"] = {
            "pilot_recovery_backtest": recovery_backtest(pilot),
            "national_recovery_backtest": recovery_backtest(pred),
            "pilot_last_year_rule": naive,
            "pilot_equal_length": equal_length_comparison(pilot, last_year_rule(pilot), seed=cfg.seed),
            "volume_capture_diff": capture,
            "pilot_threshold_sensitivity": threshold_sensitivity(pilot),
        }

    out["simple_payback_years_at_zone4_capex"] = {
        name: {
            str(v): round(simple_payback_years(v, price, ZONE4_CAPEX_MUSD), 1) for v in (0.5, 0.75, 1.0, 1.5)
        }
        for name, price in PRICES_USD_PER_MMBTU.items()
    }

    out_path = reports_dir / "robustness_checks.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    for h in cfg.horizons:
        print(f"h={h} pilot recovery, pooled 2023-2025:", out[f"h{h}"]["pilot_recovery_backtest"]["pooled"]["all"])
        print(f"h={h} capture gaps:", out[f"h{h}"]["volume_capture_diff"])
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()

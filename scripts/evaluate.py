#!/usr/bin/env python3
"""CLI entry point to inspect saved v3 evaluation metrics, advisory tiers, and plots."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from flaresight.config import load_config
from flaresight.evaluation.plots import plot_v3_summary
from flaresight.evaluation.triage import assign_advisory_tier
from flaresight.utils.logging import get_logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect FlareSight v3 summary metrics, advisory tier counts, and regenerate figures"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/config.yaml"),
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=None,
        help="Directory containing v3_results_summary.json and holdout CSVs",
    )
    parser.add_argument(
        "--replot",
        action="store_true",
        help="Regenerate comparison figure from v3_results_summary.json",
    )
    parser.add_argument(
        "--export-triage",
        action="store_true",
        help="Export advisory-tiered prediction CSVs into data/processed/",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logger = get_logger("flaresight.evaluate")
    cfg = load_config(args.config)
    reports_dir = args.reports_dir or cfg.paths.reports_dir
    summary_path = reports_dir / "v3_results_summary.json"

    if not summary_path.exists():
        logger.error("Summary file not found: %s. Run scripts/train.py first.", summary_path)
        sys.exit(1)

    with open(summary_path, "r", encoding="utf-8") as f:
        report = json.load(f)

    for label, key in [
        ("Horizon h=1 (no-lag reference)", "horizon_1_results"),
        ("Horizon h=2 (lag-realistic)", "horizon_2_zero_leakage_results"),
    ]:
        res = report[key]
        overall = res["quantile_forecasting"]["Overall_All_Sites"]
        active = res["quantile_forecasting"]["Active_Target_Only_gt_0"]
        ml = overall["ML_GlobalPooled_Quantile"]
        reg = overall["Baseline_LastYear_RegimeInterval"]
        pers = res["task_a_persistent_metrics"]["ML_GlobalPooled_LightGBM"]
        high = res["task_b_ge_05_metrics"]["ML_GlobalPooled_LightGBM"]

        print(f"\n=== {label} ===")
        print(
            f"  Holdout rows: {res['holdout_idn_rows_2023_2025']} "
            f"(unique sites: {res['holdout_idn_unique_sites']}, zero-vol: {res['holdout_zero_volume_pct']}%)"
        )
        print(
            f"  Overall Pinball: ML={ml['mean_pinball_loss']} vs RegimeLastYr={reg['mean_pinball_loss']} "
            f"| PICP={ml['picp_p10_p90']}"
        )
        print(
            f"  Active  Pinball: ML={active['ML_GlobalPooled_Quantile']['mean_pinball_loss']} "
            f"vs RegimeLastYr={active['Baseline_LastYear_RegimeInterval']['mean_pinball_loss']}"
        )
        print(
            f"  Risk PR-AUC: Persistent={pers['pr_auc']} (Brier={pers['brier_score']}) | "
            f">=0.5 MMSCFD={high['pr_auc']} (Brier={high['brier_score']})"
        )

    for h in cfg.horizons:
        pred_csv = reports_dir / f"v3_holdout_predictions_h{h}.csv"
        if not pred_csv.exists():
            continue
        df = pd.read_csv(pred_csv)
        df["advisory_tier"] = df.apply(assign_advisory_tier, axis=1)
        latest_yr = int(df["target_year"].max())
        counts = df[df["target_year"] == latest_yr]["advisory_tier"].value_counts().to_dict()
        print(f"\n  Advisory Tiers (h={h}, target_year={latest_yr}, advisory only): {counts}")

        if args.export_triage:
            cfg.paths.processed_dir.mkdir(parents=True, exist_ok=True)
            out_triage = cfg.paths.processed_dir / f"v3_holdout_tiered_h{h}.csv"
            df.to_csv(out_triage, index=False)
            logger.info("Exported advisory-tiered predictions to %s", out_triage)

    if args.replot:
        fig_path = plot_v3_summary(
            report["horizon_1_results"],
            report["horizon_2_zero_leakage_results"],
            cfg.paths.figures_dir,
        )
        logger.info("Saved comparison figure to %s", fig_path)


if __name__ == "__main__":
    main()

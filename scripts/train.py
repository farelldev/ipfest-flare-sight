#!/usr/bin/env python3
"""CLI entry point to run FlareSight v3 expanding-window training & backtest."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from flaresight.config import load_config
from flaresight.models.pipeline import run_full_v3_pipeline
from flaresight.utils.logging import get_logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="FlareSight v3 — 100% Zero-Leakage Expanding-Window ML Pipeline"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/config.yaml"),
        help="Path to YAML configuration file (default: config/config.yaml)",
    )
    parser.add_argument(
        "--catalog-csv",
        type=Path,
        default=None,
        help="Override path to Zenodo MYC25Q4 annual_flare_site_records.csv",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Override reports output directory (default: from config.yaml)",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=None,
        help="Override directory for serialized fold models",
    )
    parser.add_argument(
        "--save-models",
        action="store_true",
        help="Persist trained LightGBM fold bundles (.joblib) into models/",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip generating comparison PNG figure in reports/figures/",
    )
    parser.add_argument(
        "--print-json",
        action="store_true",
        help="Print full JSON summary to stdout",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logger = get_logger("flaresight.train")
    cfg = load_config(args.config)

    catalog_csv = args.catalog_csv or cfg.paths.raw_catalog
    reports_dir = args.out_dir or cfg.paths.reports_dir
    figures_dir = reports_dir / "figures" if args.out_dir else cfg.paths.figures_dir
    models_dir = args.models_dir or cfg.paths.models_dir

    if not catalog_csv.exists():
        logger.error("Catalog CSV not found: %s", catalog_csv)
        sys.exit(1)

    report = run_full_v3_pipeline(
        catalog_csv=catalog_csv,
        reports_dir=reports_dir,
        figures_dir=figures_dir,
        models_dir=models_dir,
        cfg=cfg,
        save_models=args.save_models,
        generate_plots=not args.no_plots,
    )

    if args.print_json:
        print(json.dumps(report, indent=2))

    h1_pb = report["horizon_1_results"]["quantile_forecasting"]["Overall_All_Sites"]["ML_GlobalPooled_Quantile"]
    h2_pb = report["horizon_2_zero_leakage_results"]["quantile_forecasting"]["Overall_All_Sites"][
        "ML_GlobalPooled_Quantile"
    ]
    logger.info(
        "Done. h=1 Pinball=%.5f (PICP=%.4f) | h=2 Pinball=%.5f (PICP=%.4f) | Saved to %s",
        h1_pb["mean_pinball_loss"],
        h1_pb["picp_p10_p90"],
        h2_pb["mean_pinball_loss"],
        h2_pb["picp_p10_p90"],
        reports_dir.resolve(),
    )


if __name__ == "__main__":
    main()

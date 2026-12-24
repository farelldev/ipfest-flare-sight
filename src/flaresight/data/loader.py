"""Load and clean the open Zenodo MYC25Q4 annual flare catalog (zero future peeking)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Mapping, Tuple

import numpy as np
import pandas as pd

from flaresight.config import BCM_TO_MMSCFD, DEFAULT_MVP_BASINS

REQUIRED_CATALOG_COLUMNS = [
    "flare_id",
    "year",
    "lat",
    "lon",
    "country_iso",
    "upstream_class",
    "n_clear",
    "n_det",
    "months_detected",
    "months_observable",
    "bcm",
    "regime",
]


def assign_basin(
    lat: float,
    lon: float,
    basins: Mapping[str, Tuple[float, float, float, float]] = DEFAULT_MVP_BASINS,
) -> str:
    """Map site coordinates to MVP basin bounding boxes or Other_Indonesia."""
    for name, (lat_min, lat_max, lon_min, lon_max) in basins.items():
        if lat_min <= lat <= lat_max and lon_min <= lon <= lon_max:
            return name
    return "Other_Indonesia"


def is_indonesia_mask(series: pd.Series) -> pd.Series:
    """Return boolean mask identifying Indonesian records from country_iso."""
    norm = series.astype(str).str.strip().str.upper()
    return norm.isin({"IDN", "ID", "INDONESIA"}) | norm.str.contains("INDONESIA", na=False)


def load_catalog_raw(csv_path: Path | str) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Load Zenodo MYC25Q4 CSV and drop only rows unprocessed in their own year (n_clear <= 0)."""
    csv_path = Path(csv_path)
    df = pd.read_csv(csv_path, low_memory=False)
    missing = [c for c in REQUIRED_CATALOG_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing expected Zenodo MYC25Q4 columns: {missing}")

    df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")
    numeric_cols = [
        "lat",
        "lon",
        "n_clear",
        "n_det",
        "months_detected",
        "months_observable",
        "bcm",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["mmscfd"] = np.where(df["bcm"].notna(), df["bcm"].clip(lower=0.0) * BCM_TO_MMSCFD, np.nan)
    df["log1p_mmscfd"] = np.where(df["mmscfd"].notna(), np.log1p(df["mmscfd"]), np.nan)
    df["duty_cycle"] = np.where(df["n_clear"] > 0, df["n_det"] / df["n_clear"], np.nan)
    df["monthly_persistence"] = np.where(
        df["months_observable"] > 0,
        df["months_detected"] / df["months_observable"],
        np.nan,
    )
    df["is_idn"] = is_indonesia_mask(df["country_iso"])

    # Drop only rows unprocessed in their own year (zero future-year peeking)
    processed = df[df["n_clear"].fillna(0) > 0].copy()

    audit = {
        "raw_rows": int(len(df)),
        "processed_rows_n_clear_gt_0": int(len(processed)),
        "dropped_unprocessed_rows": int(len(df) - len(processed)),
        "global_unique_sites_processed": int(processed["flare_id"].nunique()),
        "idn_unique_sites_processed_all_years": int(processed.loc[processed["is_idn"], "flare_id"].nunique()),
        "idn_sites_detected_le2022": int(
            processed.loc[
                (processed["is_idn"]) & (processed["year"] <= 2022) & (processed["n_det"] > 0),
                "flare_id",
            ].nunique()
        ),
    }
    return processed, audit

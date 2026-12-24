"""Unit tests for data loading, basin mapping, and unprocessed-row filtering."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from flaresight.data.loader import assign_basin, is_indonesia_mask, load_catalog_raw


def test_assign_basin_boundaries() -> None:
    assert assign_basin(-3.37, 104.04) == "Sumatra"
    assert assign_basin(0.50, 117.20) == "East_Kalimantan"
    assert assign_basin(-7.50, 112.70) == "Other_Indonesia"


def test_is_indonesia_mask_variants() -> None:
    s = pd.Series(["IDN", "id", "Indonesia", "USA", "MYS", None])
    mask = is_indonesia_mask(s)
    assert mask.tolist() == [True, True, True, False, False, False]


def test_load_catalog_raw_drops_unprocessed_rows_and_preserves_nan(tmp_path: Path) -> None:
    csv_path = tmp_path / "sample_catalog.csv"
    df = pd.DataFrame(
        {
            "flare_id": ["s1", "s1", "s2"],
            "year": [2021, 2022, 2022],
            "lat": [-3.0, -3.0, 1.0],
            "lon": [104.0, 104.0, 117.0],
            "country_iso": ["IDN", "IDN", "IDN"],
            "upstream_class": ["oil", "oil", "gas"],
            "n_clear": [0, 50, 80],
            "n_det": [0, 10, 40],
            "months_detected": [0, 6, 11],
            "months_observable": [0, 12, 12],
            "bcm": [0.0, 0.01, 0.02],
            "regime": ["undetected", "intermittent", "persistent"],
        }
    )
    df.to_csv(csv_path, index=False)

    processed, audit = load_catalog_raw(csv_path)
    assert len(processed) == 2
    assert audit["raw_rows"] == 3
    assert audit["dropped_unprocessed_rows"] == 1
    assert audit["idn_sites_detected_le2022"] == 2
    assert np.all(processed["n_clear"] > 0)


def test_load_catalog_raw_raises_on_missing_columns(tmp_path: Path) -> None:
    bad_csv = tmp_path / "bad.csv"
    pd.DataFrame({"flare_id": ["s1"], "year": [2022]}).to_csv(bad_csv, index=False)
    with pytest.raises(ValueError, match="Missing expected Zenodo MYC25Q4 columns"):
        load_catalog_raw(bad_csv)

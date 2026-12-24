"""Unit tests for causal panel engineering, native NaNs, and cohort eligibility."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from flaresight.config import BCM_TO_MMSCFD
from flaresight.features.panel import FEATURE_COLS, build_causal_panel


def _make_sample_processed() -> pd.DataFrame:
    rows = []
    # Site A: undetected in 2019 (cum_det == 0), detected in 2020-2023
    for yr, ndet, bcm, reg in [
        (2019, 0, 0.0, "undetected"),
        (2020, 15, 0.01, "intermittent"),
        (2021, 30, 0.02, "persistent"),
        (2022, 35, 0.025, "persistent"),
        (2023, 25, 0.018, "persistent"),
    ]:
        mmscfd = bcm * BCM_TO_MMSCFD
        rows.append(
            {
                "flare_id": "site_A",
                "year": yr,
                "lat": -3.1,
                "lon": 104.1,
                "country_iso": "IDN",
                "is_idn": True,
                "upstream_class": "oil",
                "n_clear": 80.0,
                "n_det": float(ndet),
                "months_detected": 10.0 if ndet > 0 else 0.0,
                "months_observable": 12.0,
                "bcm": bcm,
                "mmscfd": mmscfd,
                "log1p_mmscfd": np.log1p(mmscfd),
                "duty_cycle": ndet / 80.0,
                "monthly_persistence": (10.0 / 12.0) if ndet > 0 else 0.0,
                "regime": reg,
            }
        )
    return pd.DataFrame(rows)


def test_feature_count_is_37() -> None:
    assert len(FEATURE_COLS) == 37
    assert len(set(FEATURE_COLS)) == 37


def test_causal_eligibility_and_native_nans() -> None:
    df_proc = _make_sample_processed()
    panel_h1 = build_causal_panel(df_proc, horizon=1)

    # 2019 row has cum_det_up_to_t == 0, so it MUST NOT enter the cohort (no future peeking)
    assert 2019 not in panel_h1["year"].tolist()
    assert panel_h1["year"].tolist() == [2020, 2021, 2022]
    assert panel_h1["target_year"].tolist() == [2021, 2022, 2023]

    # For origin 2020 (second observed year), y_lag2 must stay native NaN (never zero-filled)
    row_2020 = panel_h1[panel_h1["year"] == 2020].iloc[0]
    assert pd.isna(row_2020["y_lag2"])
    assert pd.notna(row_2020["y_lag1"])


def test_horizon_2_target_alignment() -> None:
    df_proc = _make_sample_processed()
    panel_h2 = build_causal_panel(df_proc, horizon=2)
    assert panel_h2["year"].tolist() == [2020, 2021]
    assert panel_h2["target_year"].tolist() == [2022, 2023]


def test_invalid_horizon_raises() -> None:
    df_proc = _make_sample_processed()
    with pytest.raises(ValueError, match="horizon must be >= 1"):
        build_causal_panel(df_proc, horizon=0)

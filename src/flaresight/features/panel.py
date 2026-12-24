"""Build causal panel features (strictly <= t, native NaN, causal cohort eligibility)."""

from __future__ import annotations

import numpy as np
import pandas as pd

CLASS_MAP = {"oil": 0, "gas": 1, "mixed-unknown": 2}
REGIME_MAP = {
    "undetected": 0,
    "insufficient_observations": 1,
    "sporadic": 2,
    "intermittent": 3,
    "persistent": 4,
}

# Exact 37 causal features (order preserved for deterministic column subsampling)
FEATURE_COLS = [
    "y_t", "y_lag1", "y_lag2",
    "y_roll3_mean", "y_roll3_std", "y_roll3_max", "y_roll3_min", "y_exp_mean",
    "y_diff_1yr", "y_diff_2yr", "y_ratio_to_exp",
    "dc_t", "dc_lag1", "dc_lag2", "dc_roll3_mean", "dc_diff_1yr",
    "mp_t", "mp_lag1", "mp_roll3_mean",
    "n_clear_t", "n_det_t", "n_clear_lag1", "obs_confidence_t",
    "months_obs_t", "months_det_t",
    "regime_code", "regime_lag1", "class_code",
    "cum_years_seen", "cum_active_years", "hist_active_rate",
    "cum_persistent_years", "hist_persistent_rate",
    "abs_lat", "is_tropical", "sat_count_t", "is_partial_2012",
]


def build_causal_panel(df_proc: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Construct causal site-year transition panel (t -> t + horizon) with native NaNs."""
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")

    df = df_proc.sort_values(["flare_id", "year"]).copy()
    df["class_code"] = df["upstream_class"].astype(str).str.lower().map(CLASS_MAP).fillna(2).astype(float)
    df["regime_code"] = df["regime"].astype(str).str.lower().map(REGIME_MAP).astype(float)
    df["abs_lat"] = df["lat"].abs()
    df["is_tropical"] = (df["abs_lat"] <= 15.0).astype(float)
    df["sat_count_t"] = np.where(df["year"] >= 2024, 3.0, np.where(df["year"] >= 2021, 2.0, 1.0))
    df["is_partial_2012"] = (df["year"] == 2012).astype(float)

    g = df.groupby("flare_id", sort=False)
    df["cum_det_up_to_t"] = g["n_det"].transform(lambda s: s.fillna(0.0).cumsum())

    df["y_t"] = df["log1p_mmscfd"]
    df["y_lag1"] = g["log1p_mmscfd"].shift(1)
    df["y_lag2"] = g["log1p_mmscfd"].shift(2)
    df["mmscfd_t"] = df["mmscfd"]

    df["dc_t"] = df["duty_cycle"]
    df["dc_lag1"] = g["duty_cycle"].shift(1)
    df["dc_lag2"] = g["duty_cycle"].shift(2)

    df["mp_t"] = df["monthly_persistence"]
    df["mp_lag1"] = g["monthly_persistence"].shift(1)

    df["n_clear_t"] = df["n_clear"]
    df["n_det_t"] = df["n_det"]
    df["n_clear_lag1"] = g["n_clear"].shift(1)
    df["months_obs_t"] = df["months_observable"]
    df["months_det_t"] = df["months_detected"]
    df["regime_lag1"] = g["regime_code"].shift(1)

    df["y_roll3_mean"] = g["log1p_mmscfd"].transform(lambda s: s.rolling(3, min_periods=1).mean())
    df["y_roll3_std"] = g["log1p_mmscfd"].transform(lambda s: s.rolling(3, min_periods=2).std())
    df["y_roll3_max"] = g["log1p_mmscfd"].transform(lambda s: s.rolling(3, min_periods=1).max())
    df["y_roll3_min"] = g["log1p_mmscfd"].transform(lambda s: s.rolling(3, min_periods=1).min())
    df["y_exp_mean"] = g["log1p_mmscfd"].transform(lambda s: s.expanding(min_periods=1).mean())
    df["dc_roll3_mean"] = g["dc_t"].transform(lambda s: s.rolling(3, min_periods=1).mean())
    df["mp_roll3_mean"] = g["mp_t"].transform(lambda s: s.rolling(3, min_periods=1).mean())

    df["y_diff_1yr"] = df["y_t"] - df["y_lag1"]
    df["y_diff_2yr"] = df["y_t"] - df["y_lag2"]
    df["y_ratio_to_exp"] = np.where(
        df["y_exp_mean"].notna(), df["y_t"] / (df["y_exp_mean"] + 0.05), np.nan
    )
    df["dc_diff_1yr"] = df["dc_t"] - df["dc_lag1"]
    df["obs_confidence_t"] = np.log1p(df["n_clear_t"])

    df["is_active_t"] = (df["n_det_t"].fillna(0.0) > 0).astype(float)
    df["is_persistent_t"] = (df["regime_code"] == 4).astype(float)
    df["cum_years_seen"] = g.cumcount() + 1.0
    df["cum_active_years"] = g["is_active_t"].cumsum()
    df["cum_persistent_years"] = g["is_persistent_t"].cumsum()
    df["hist_active_rate"] = df["cum_active_years"] / df["cum_years_seen"]
    df["hist_persistent_rate"] = df["cum_persistent_years"] / df["cum_years_seen"]

    df["target_year"] = g["year"].shift(-horizon)
    df["target_y"] = g["log1p_mmscfd"].shift(-horizon)
    df["target_mmscfd"] = g["mmscfd"].shift(-horizon)
    df["target_regime"] = g["regime_code"].shift(-horizon)
    df["target_n_clear"] = g["n_clear"].shift(-horizon)
    df["target_persistent"] = (df["target_regime"] == 4).astype(int)
    df["target_ge_05_mmscfd"] = (df["target_mmscfd"] >= 0.5).astype(int)

    eligible = (
        (df["cum_det_up_to_t"] > 0)
        & (df["target_year"] == df["year"] + horizon)
        & df["target_y"].notna()
        & (df["target_n_clear"].fillna(0) > 0)
    )
    out = df[eligible].copy()
    out["target_year"] = out["target_year"].astype(int)
    out["year"] = out["year"].astype(int)
    return out

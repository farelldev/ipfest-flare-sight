#!/usr/bin/env python3
"""
FlareSight v2 — Audited Annual Upstream Flaring ML Pipeline
IPFEST 2027 Hackathon (Chamber 3: Low-Carbon Petroleum Operations & Intelligent Emissions Management)

Addresses All Key Technical Audit Findings (F2, F3, F5):
  [F2] RELEASE-LAG REALISM (Dual Horizon):
       Evaluates BOTH horizon h=1 (t -> t+1) AND horizon h=2 (t -> t+2),
       simulating the ~10-month MYC25Q4 annual release lag (e.g., 2023 -> 2025).
  [F3] ZERO LOOK-AHEAD COHORT, CLEAN NaN HANDLING & ROLLING-ORIGIN CV:
       - Drops any site-origin peeking at future years: a site enters the eligible
         cohort at origin year t ONLY if cum_det_up_to_t > 0 (actually detected
         on or before year t). No peeking at 2023-2025 catalog entries!
       - Preserves genuine NaN values for missing lags / zero-clear-sky years
         instead of misleading fillna(0.0) (LightGBM handles NaN natively).
       - Runs rolling-origin temporal validation strictly inside target_year <= 2022
         (validation folds: 2020, 2021, 2022) to select n_estimators via early
         stopping — zero hyperparameter tuning on the 2023-2025 holdout!
  [F5] FAIR CONTINUOUS BASELINES, UNIQUE-SITE ANNUAL TOP-K & BOOTSTRAP 95% CI:
       - Replaces the weak binary persistence flag with continuous baselines:
         duty_cycle_t, monthly_persistence_t, and historical persistent rate
         (plus retains the binary flag solely for apples-to-apples comparison
         against v1).
       - Reports Precision@20, Recall@20, and Volume Captured@20 / @40 on UNIQUE
         SITES PER TARGET YEAR (no repeated site-years!).
       - Adds cluster-bootstrap 95% CIs (resampling by flare_id) for pinball
         loss gain and PR-AUC deltas.
       - Separates Oil vs Gas, Active-Only vs Zero-Included, and Active Large
         vs Small strata so zero-inflation never hides true model performance.

Usage:
  pip install pandas numpy scikit-learn lightgbm matplotlib
  python3 flaresight_annual_ml_v2.py \
      --catalog-csv ./annual_flare_site_records.csv \
      --out-dir ./v2_output
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    mean_absolute_error,
    roc_auc_score,
)

warnings.filterwarnings("ignore")

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# =============================================================================
# CONSTANTS
# =============================================================================
BCM_TO_MMSCFD = 35.3147 * 1000.0 / 365.0
CV_VAL_YEARS = [2020, 2021, 2022]
HOLDOUT_YEARS = [2023, 2024, 2025]
SEED = 42

MVP_BASINS = {
    "Sumatra": (-6.0, 5.8, 95.0, 106.5),
    "East_Kalimantan": (-2.5, 4.5, 115.0, 119.5),
}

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


def assign_basin(lat: float, lon: float) -> str:
    for name, (la0, la1, lo0, lo1) in MVP_BASINS.items():
        if la0 <= lat <= la1 and lo0 <= lon <= lo1:
            return name
    return "Other_Indonesia"


def pinball_loss_vec(y_true: np.ndarray, y_pred: np.ndarray, q: float) -> np.ndarray:
    diff = y_true - y_pred
    return np.maximum(q * diff, (q - 1.0) * diff)


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, q: float) -> float:
    return float(np.mean(pinball_loss_vec(y_true, y_pred, q)))


def is_indonesia_mask(series: pd.Series) -> pd.Series:
    norm = series.astype(str).str.strip().str.upper()
    return norm.isin({"IDN", "ID", "INDONESIA"}) | norm.str.contains("INDONESIA", na=False)


# =============================================================================
# STEP 1: LOAD RAW CATALOG (NO FUTURE-YEAR PEEKING!)
# =============================================================================
def load_catalog_raw(csv_path: Path) -> Tuple[pd.DataFrame, Dict]:
    df = pd.read_csv(csv_path, low_memory=False)
    required = [
        "flare_id", "year", "lat", "lon", "country_iso",
        "upstream_class", "n_clear", "n_det",
        "months_detected", "months_observable", "bcm", "regime",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing expected Zenodo MYC25Q4 columns: {missing}")

    df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")
    for col in ["lat", "lon", "n_clear", "n_det", "months_detected", "months_observable", "bcm"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["mmscfd"] = np.where(df["bcm"].notna(), df["bcm"].clip(lower=0.0) * BCM_TO_MMSCFD, np.nan)
    df["log1p_mmscfd"] = np.where(df["mmscfd"].notna(), np.log1p(df["mmscfd"]), np.nan)
    # Genuine NaN when n_clear == 0 (unobserved, NOT zero flaring!)
    df["duty_cycle"] = np.where(df["n_clear"] > 0, df["n_det"] / df["n_clear"], np.nan)
    df["monthly_persistence"] = np.where(
        df["months_observable"] > 0, df["months_detected"] / df["months_observable"], np.nan
    )
    df["is_idn"] = is_indonesia_mask(df["country_iso"])

    # Drop only rows that were never actually processed in that year (n_clear == 0 & NaN).
    # IMPORTANT: This uses ONLY the row's own year — zero peeking at 2023-2025!
    processed = df[df["n_clear"].fillna(0) > 0].copy()

    audit = {
        "raw_rows": int(len(df)),
        "processed_rows_n_clear_gt_0": int(len(processed)),
        "dropped_unprocessed_rows": int(len(df) - len(processed)),
        "global_unique_sites_processed": int(processed["flare_id"].nunique()),
        "idn_unique_sites_processed_all_years": int(processed.loc[processed["is_idn"], "flare_id"].nunique()),
        "idn_sites_detected_le2022": int(
            processed.loc[(processed["is_idn"]) & (processed["year"] <= 2022) & (processed["n_det"] > 0), "flare_id"].nunique()
        ),
    }
    return processed, audit


# =============================================================================
# STEP 2: STRICTLY CAUSAL FEATURE ENGINEERING (PRESERVING NaN!)
# =============================================================================
def build_causal_panel(df_proc: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    """
    Build strictly causal features at origin year t to predict target year t + horizon.
    Key safeguards:
      1. A site is eligible at origin year t ONLY if cum_det_up_to_t > 0
         (zero look-ahead survivorship into sites first discovered after year t).
      2. Lags and ratios with no prior observation stay NaN (never fillna(0.0)).
      3. Target rows must satisfy target_year == year + horizon AND target_n_clear > 0.
    """
    if horizon not in (1, 2):
        raise ValueError("Supported horizons are 1 (t -> t+1) and 2 (t -> t+2).")

    df = df_proc.sort_values(["flare_id", "year"]).copy()

    class_map = {"oil": 0, "gas": 1, "mixed-unknown": 2}
    regime_map = {
        "undetected": 0,
        "insufficient_observations": 1,
        "sporadic": 2,
        "intermittent": 3,
        "persistent": 4,
    }
    df["class_code"] = df["upstream_class"].astype(str).str.lower().map(class_map).fillna(2).astype(float)
    df["regime_code"] = df["regime"].astype(str).str.lower().map(regime_map).astype(float)

    df["abs_lat"] = df["lat"].abs()
    df["is_tropical"] = (df["abs_lat"] <= 15.0).astype(float)
    # MYC25Q4 constellation counts: S-NPP (2012+), NOAA-20 (2021+), NOAA-21 (2024+)
    df["sat_count_t"] = np.where(df["year"] >= 2024, 3.0, np.where(df["year"] >= 2021, 2.0, 1.0))
    df["is_partial_2012"] = (df["year"] == 2012).astype(float)

    g = df.groupby("flare_id", sort=False)

    # Strictly causal cumulative detection eligibility check at origin year t
    df["cum_det_up_to_t"] = g["n_det"].transform(lambda s: s.fillna(0.0).cumsum())

    # Strictly causal lags (keeping NaN when missing!)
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

    # Rolling & expanding causal stats up to year t (min_periods respected, NaN preserved)
    df["y_roll3_mean"] = g["log1p_mmscfd"].transform(lambda s: s.rolling(3, min_periods=1).mean())
    df["y_roll3_std"] = g["log1p_mmscfd"].transform(lambda s: s.rolling(3, min_periods=2).std())
    df["y_roll3_max"] = g["log1p_mmscfd"].transform(lambda s: s.rolling(3, min_periods=1).max())
    df["y_roll3_min"] = g["log1p_mmscfd"].transform(lambda s: s.rolling(3, min_periods=1).min())
    df["y_exp_mean"] = g["log1p_mmscfd"].transform(lambda s: s.expanding(min_periods=1).mean())
    df["dc_roll3_mean"] = g["dc_t"].transform(lambda s: s.rolling(3, min_periods=1).mean())
    df["mp_roll3_mean"] = g["mp_t"].transform(lambda s: s.rolling(3, min_periods=1).mean())

    # Dynamics (NaN preserved when lags don't exist!)
    df["y_diff_1yr"] = df["y_t"] - df["y_lag1"]
    df["y_diff_2yr"] = df["y_t"] - df["y_lag2"]
    df["y_ratio_to_exp"] = np.where(df["y_exp_mean"].notna(), df["y_t"] / (df["y_exp_mean"] + 0.05), np.nan)
    df["dc_diff_1yr"] = df["dc_t"] - df["dc_lag1"]
    df["obs_confidence_t"] = np.log1p(df["n_clear_t"])

    # Cumulative historical activity strictly up to year t
    df["is_active_t"] = (df["n_det_t"].fillna(0.0) > 0).astype(float)
    df["is_persistent_t"] = (df["regime_code"] == 4).astype(float)
    df["cum_years_seen"] = g.cumcount() + 1.0
    df["cum_active_years"] = g["is_active_t"].cumsum()
    df["cum_persistent_years"] = g["is_persistent_t"].cumsum()
    df["hist_active_rate"] = df["cum_active_years"] / df["cum_years_seen"]
    df["hist_persistent_rate"] = df["cum_persistent_years"] / df["cum_years_seen"]

    # Targets shifted strictly by -horizon
    df["target_year"] = g["year"].shift(-horizon)
    df["target_y"] = g["log1p_mmscfd"].shift(-horizon)
    df["target_mmscfd"] = g["mmscfd"].shift(-horizon)
    df["target_regime"] = g["regime_code"].shift(-horizon)
    df["target_n_clear"] = g["n_clear"].shift(-horizon)
    df["target_persistent"] = (df["target_regime"] == 4).astype(int)
    df["target_ge_05_mmscfd"] = (df["target_mmscfd"] >= 0.5).astype(int)

    # Strict eligibility: site MUST have been detected at least once <= year t
    # AND target row must be exactly year + horizon and processed (n_clear > 0)
    eligible = (
        (df["cum_det_up_to_t"] > 0)
        & (df["target_year"] == df["year"] + horizon)
        & df["target_y"].notna()
        & (df["target_n_clear"].fillna(0) > 0)
    )
    out = df[eligible].copy()
    out["target_year"] = out["target_year"].astype(int)
    return out


# =============================================================================
# STEP 3: ROLLING-ORIGIN CV INSIDE <=2022 TO TUNE n_estimators (NO LEAKAGE!)
# =============================================================================
def select_n_estimators_quantile_cv(train_df: pd.DataFrame, alpha: float, max_iter: int = 800) -> Tuple[int, float]:
    """Select n_estimators via rolling-origin temporal CV inside target_year <= 2022."""
    if not HAS_LGB:
        return 250, float("nan")

    best_iters: List[int] = []
    val_losses: List[float] = []
    for vy in CV_VAL_YEARS:
        tr = train_df[train_df["target_year"] < vy]
        va = train_df[train_df["target_year"] == vy]
        if len(tr) < 500 or len(va) < 100:
            continue
        m = lgb.LGBMRegressor(
            objective="quantile",
            alpha=alpha,
            n_estimators=max_iter,
            learning_rate=0.04,
            num_leaves=31,
            min_child_samples=40,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            random_state=SEED,
            n_jobs=-1,
            verbose=-1,
        )
        m.fit(
            tr[FEATURE_COLS], tr["target_y"].to_numpy(),
            eval_set=[(va[FEATURE_COLS], va["target_y"].to_numpy())],
            callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
        )
        best_iters.append(max(50, int(m.best_iteration_ or 200)))
        val_pred = m.predict(va[FEATURE_COLS])
        val_losses.append(pinball_loss(va["target_y"].to_numpy(), val_pred, alpha))

    chosen_n = int(round(np.median(best_iters))) if best_iters else 300
    mean_cv_loss = float(np.mean(val_losses)) if val_losses else float("nan")
    return chosen_n, mean_cv_loss


def select_n_estimators_clf_cv(train_df: pd.DataFrame, target_col: str, max_iter: int = 800) -> Tuple[int, float]:
    if not HAS_LGB:
        return 250, float("nan")

    best_iters: List[int] = []
    val_losses: List[float] = []
    for vy in CV_VAL_YEARS:
        tr = train_df[train_df["target_year"] < vy]
        va = train_df[train_df["target_year"] == vy]
        if len(tr) < 500 or len(va) < 100:
            continue
        y_va = va[target_col].to_numpy()
        if len(np.unique(y_va)) < 2:
            continue
        m = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=max_iter,
            learning_rate=0.04,
            num_leaves=31,
            min_child_samples=40,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            random_state=SEED,
            n_jobs=-1,
            verbose=-1,
        )
        m.fit(
            tr[FEATURE_COLS], tr[target_col].to_numpy(),
            eval_set=[(va[FEATURE_COLS], y_va)],
            callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
        )
        best_iters.append(max(50, int(m.best_iteration_ or 200)))
        val_prob = np.clip(m.predict_proba(va[FEATURE_COLS])[:, 1], 1e-6, 1 - 1e-6)
        val_losses.append(float(log_loss(y_va, val_prob)))

    chosen_n = int(round(np.median(best_iters))) if best_iters else 250
    mean_cv_loss = float(np.mean(val_losses)) if val_losses else float("nan")
    return chosen_n, mean_cv_loss


def fit_quantile(X: pd.DataFrame, y: np.ndarray, alpha: float, n_est: int):
    if HAS_LGB:
        m = lgb.LGBMRegressor(
            objective="quantile",
            alpha=alpha,
            n_estimators=n_est,
            learning_rate=0.04,
            num_leaves=31,
            min_child_samples=40,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            random_state=SEED,
            n_jobs=-1,
            verbose=-1,
        )
    else:
        m = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=alpha,
            max_iter=n_est,
            learning_rate=0.05,
            max_leaf_nodes=31,
            min_samples_leaf=40,
            random_state=SEED,
        )
    m.fit(X, y)
    return m


def fit_clf(X: pd.DataFrame, y: np.ndarray, n_est: int):
    if HAS_LGB:
        m = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=n_est,
            learning_rate=0.04,
            num_leaves=31,
            min_child_samples=40,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            random_state=SEED,
            n_jobs=-1,
            verbose=-1,
        )
    else:
        m = HistGradientBoostingClassifier(
            max_iter=n_est,
            learning_rate=0.05,
            max_leaf_nodes=31,
            min_samples_leaf=40,
            random_state=SEED,
        )
    m.fit(X, y)
    return m


# =============================================================================
# STEP 4: EVALUATION, PER-YEAR UNIQUE-SITE TOP-K & CLUSTER BOOTSTRAP 95% CI
# =============================================================================
def eval_quantile(y_true: np.ndarray, p10: np.ndarray, p50: np.ndarray, p90: np.ndarray) -> Dict:
    p10_c = np.maximum(0.0, np.minimum(p10, p50))
    p90_c = np.maximum(p90, p50)
    p50_c = np.maximum(0.0, p50)
    pb10 = pinball_loss(y_true, p10_c, 0.10)
    pb50 = pinball_loss(y_true, p50_c, 0.50)
    pb90 = pinball_loss(y_true, p90_c, 0.90)
    return {
        "n_eval": int(len(y_true)),
        "mean_pinball_loss": round((pb10 + pb50 + pb90) / 3.0, 5),
        "picp_p10_p90": round(float(np.mean((y_true >= p10_c) & (y_true <= p90_c))), 4),
        "mae_log1p_mmscfd": round(float(mean_absolute_error(y_true, p50_c)), 5),
        "mae_mmscfd": round(float(mean_absolute_error(np.expm1(y_true), np.expm1(p50_c))), 4),
    }


def eval_clf(y_true: np.ndarray, score: np.ndarray, is_prob: bool = True) -> Dict:
    y_bin = y_true.astype(int)
    s_clean = np.nan_to_num(score, nan=-1e-9)
    pos = int(y_bin.sum())
    if pos == 0 or pos == len(y_bin):
        return {"n_eval": int(len(y_bin)), "positives": pos}
    res = {
        "n_eval": int(len(y_bin)),
        "positives": pos,
        "pr_auc": round(float(average_precision_score(y_bin, s_clean)), 4),
        "roc_auc": round(float(roc_auc_score(y_bin, s_clean)), 4),
    }
    if is_prob:
        res["brier_score"] = round(float(brier_score_loss(y_bin, np.clip(s_clean, 0.0, 1.0))), 4)
    return res


def eval_unique_site_topk_by_year(
    df_hold: pd.DataFrame, score_col: str, target_col: str, k_list: List[int] = [20, 40]
) -> Dict:
    """
    Ranks UNIQUE sites strictly INSIDE each target_year (no repeated site-years!).
    Returns per-year and mean Precision@k, Recall@k, and Volume Captured@k (%).
    """
    out: Dict = {}
    for k in k_list:
        by_yr: Dict = {}
        precs, recs, caps = [], [], []
        for yr in sorted(df_hold["target_year"].unique()):
            sub = df_hold[df_hold["target_year"] == yr].copy()
            # Ensure 1 row per unique flare_id inside each year
            sub = sub.sort_values(score_col, ascending=False, na_position="last").drop_duplicates("flare_id")
            topk = sub.head(min(k, len(sub)))
            pos_total = int(sub[target_col].sum())
            vol_total = float(sub["target_mmscfd"].sum())
            prec = float(topk[target_col].mean()) if len(topk) > 0 else float("nan")
            rec = float(topk[target_col].sum() / pos_total) if pos_total > 0 else float("nan")
            cap = float(topk["target_mmscfd"].sum() / vol_total * 100.0) if vol_total > 0 else float("nan")
            by_yr[str(int(yr))] = {
                "n_unique_sites": int(len(sub)),
                f"hits_at_{k}": int(topk[target_col].sum()),
                f"precision_at_{k}": round(prec, 4),
                f"recall_at_{k}": round(rec, 4),
                f"volume_captured_pct_at_{k}": round(cap, 2),
            }
            precs.append(prec)
            recs.append(rec)
            caps.append(cap)
        out[f"top_{k}"] = {
            "mean_precision": round(float(np.nanmean(precs)), 4),
            "mean_recall": round(float(np.nanmean(recs)), 4),
            "mean_volume_captured_pct": round(float(np.nanmean(caps)), 2),
            "by_year": by_yr,
        }
    return out


def cluster_bootstrap_delta_ci(
    site_ids: np.ndarray,
    y_true: np.ndarray,
    loss_a: np.ndarray,
    loss_b: np.ndarray,
    n_boot: int = 1000,
    seed: int = SEED,
) -> Dict:
    """
    Paired cluster-bootstrap 95% CI for (mean(loss_a) - mean(loss_b)) / mean(loss_b) * 100
    where clusters are unique flare_id (accounts for temporal correlation across 2023-2025).
    Negative % means model A beats baseline B.
    """
    rng = np.random.default_rng(seed)
    unique_sites, inv = np.unique(site_ids, return_inverse=True)
    n_s = len(unique_sites)
    sum_a = np.bincount(inv, weights=loss_a, minlength=n_s)
    sum_b = np.bincount(inv, weights=loss_b, minlength=n_s)
    cnt = np.bincount(inv, minlength=n_s)

    deltas_pct = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n_s, size=n_s)
        ma = sum_a[idx].sum() / max(1, cnt[idx].sum())
        mb = sum_b[idx].sum() / max(1, cnt[idx].sum())
        deltas_pct[b] = (ma - mb) / max(1e-12, mb) * 100.0

    obs = (loss_a.mean() - loss_b.mean()) / max(1e-12, loss_b.mean()) * 100.0
    lo, hi = np.percentile(deltas_pct, [2.5, 97.5])
    return {
        "observed_pct_change": round(float(obs), 2),
        "ci_95_low_pct": round(float(lo), 2),
        "ci_95_high_pct": round(float(hi), 2),
    }


def cluster_bootstrap_prauc_diff_ci(
    site_ids: np.ndarray,
    y_true: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray,
    n_boot: int = 500,
    seed: int = SEED,
) -> Dict:
    rng = np.random.default_rng(seed)
    sa = np.nan_to_num(score_a, nan=-1e-9)
    sb = np.nan_to_num(score_b, nan=-1e-9)
    obs = average_precision_score(y_true, sa) - average_precision_score(y_true, sb)
    unique_sites = np.unique(site_ids)
    idx_map = {s: np.where(site_ids == s)[0] for s in unique_sites}

    diffs = []
    for _ in range(n_boot):
        chosen = rng.choice(unique_sites, size=len(unique_sites), replace=True)
        rows = np.concatenate([idx_map[s] for s in chosen])
        yb = y_true[rows]
        if yb.sum() == 0 or yb.sum() == len(yb):
            continue
        diffs.append(average_precision_score(yb, sa[rows]) - average_precision_score(yb, sb[rows]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "observed_prauc_diff": round(float(obs), 4),
        "ci_95_low": round(float(lo), 4),
        "ci_95_high": round(float(hi), 4),
    }


# =============================================================================
# STEP 5: RUN FULL EXPERIMENT FOR ONE HORIZON (h=1 OR h=2)
# =============================================================================
def run_horizon_experiment(df_proc: pd.DataFrame, horizon: int, out_dir: Path) -> Dict:
    print(f"[INFO] Running FlareSight v2 experiment for horizon h={horizon} (t -> t+{horizon})...", file=sys.stderr)
    panel = build_causal_panel(df_proc, horizon=horizon)

    train_global = panel[panel["target_year"] <= 2022].copy()
    train_idn = train_global[train_global["is_idn"]].copy()
    hold = panel[(panel["is_idn"]) & (panel["target_year"].isin(HOLDOUT_YEARS))].copy()

    # 1. Rolling-origin CV strictly inside <=2022 to select n_estimators
    n_q10, cv_q10 = select_n_estimators_quantile_cv(train_global, 0.10)
    n_q50, cv_q50 = select_n_estimators_quantile_cv(train_global, 0.50)
    n_q90, cv_q90 = select_n_estimators_quantile_cv(train_global, 0.90)
    n_cp, cv_cp = select_n_estimators_clf_cv(train_global, "target_persistent")
    n_ch, cv_ch = select_n_estimators_clf_cv(train_global, "target_ge_05_mmscfd")

    # 2. Fit Global Pooled Models on ALL target_year <= 2022 with CV-tuned n_estimators
    X_tr_g, y_tr_g = train_global[FEATURE_COLS], train_global["target_y"].to_numpy()
    X_ho, y_ho = hold[FEATURE_COLS], hold["target_y"].to_numpy()

    m_g10 = fit_quantile(X_tr_g, y_tr_g, 0.10, n_q10)
    m_g50 = fit_quantile(X_tr_g, y_tr_g, 0.50, n_q50)
    m_g90 = fit_quantile(X_tr_g, y_tr_g, 0.90, n_q90)
    g10, g50, g90 = m_g10.predict(X_ho), m_g50.predict(X_ho), m_g90.predict(X_ho)

    # Indonesia-only model (ablation for pooled global training benefit)
    X_tr_i, y_tr_i = train_idn[FEATURE_COLS], train_idn["target_y"].to_numpy()
    m_i10 = fit_quantile(X_tr_i, y_tr_i, 0.10, min(n_q10, 250))
    m_i50 = fit_quantile(X_tr_i, y_tr_i, 0.50, min(n_q50, 250))
    m_i90 = fit_quantile(X_tr_i, y_tr_i, 0.90, min(n_q90, 250))
    i10, i50, i90 = m_i10.predict(X_ho), m_i50.predict(X_ho), m_i90.predict(X_ho)

    # Fair Baselines (residuals fitted STRICTLY on train_idn <= 2022)
    res_p = (train_idn["target_y"] - train_idn["y_t"]).to_numpy()
    q10_p, q90_p = np.quantile(res_p, [0.10, 0.90])
    res_r = (train_idn["target_y"] - train_idn["y_roll3_mean"]).to_numpy()
    q10_r, q90_r = np.quantile(res_r, [0.10, 0.90])

    # Stronger Baseline 3: Regime-stratified residual quantiles on train_idn <= 2022
    reg_q = (
        train_idn.assign(res=train_idn["target_y"] - train_idn["y_t"])
        .groupby("regime_code")["res"]
        .agg(rq10=lambda s: float(np.quantile(s, 0.10)), rq90=lambda s: float(np.quantile(s, 0.90)))
        .to_dict("index")
    )
    reg_p10 = np.array([y + reg_q.get(r, {"rq10": q10_p})["rq10"] for y, r in zip(hold["y_t"], hold["regime_code"])])
    reg_p90 = np.array([y + reg_q.get(r, {"rq90": q90_p})["rq90"] for y, r in zip(hold["y_t"], hold["regime_code"])])

    preds = {
        "Baseline_LastYear_GlobalInterval": (hold["y_t"].to_numpy() + q10_p, hold["y_t"].to_numpy(), hold["y_t"].to_numpy() + q90_p),
        "Baseline_LastYear_RegimeInterval": (reg_p10, hold["y_t"].to_numpy(), reg_p90),
        "Baseline_3YrMean_GlobalInterval": (hold["y_roll3_mean"].to_numpy() + q10_r, hold["y_roll3_mean"].to_numpy(), hold["y_roll3_mean"].to_numpy() + q90_r),
        "ML_IndonesiaOnly_Quantile": (i10, i50, i90),
        "ML_GlobalPooled_Quantile": (g10, g50, g90),
    }

    # Stratified Masks (including Active-Only vs Zero-Included and Oil vs Gas!)
    active_med_le22 = float(train_idn.loc[train_idn["n_det_t"] > 0, "y_t"].median())
    strata = {
        "Overall_All_Sites": np.ones(len(hold), dtype=bool),
        "Active_Target_Only_gt_0": (hold["target_mmscfd"] > 0).to_numpy(),
        "Oil_Fields_Only": (hold["class_code"] == 0).to_numpy(),
        "Gas_Fields_Only": (hold["class_code"] == 1).to_numpy(),
        "Intermittent_or_ObsLimited": hold["regime_code"].isin([1, 2, 3]).to_numpy(),
        "Active_Small_Sites": ((hold["n_det_t"] > 0) & (hold["y_t"] <= active_med_le22)).to_numpy(),
        "Active_Large_Sites": ((hold["n_det_t"] > 0) & (hold["y_t"] > active_med_le22)).to_numpy(),
    }

    quantile_results = {}
    for s_name, mask in strata.items():
        if mask.sum() < 5:
            continue
        quantile_results[s_name] = {
            m_name: eval_quantile(y_ho[mask], p[0][mask], p[1][mask], p[2][mask])
            for m_name, p in preds.items()
        }

    # Cluster-bootstrap 95% CI on mean pinball loss: ML_Global vs Baseline_LastYear_RegimeInterval
    def mean_pb_vec(y, p10, p50, p90):
        p10c = np.maximum(0.0, np.minimum(p10, p50))
        p90c = np.maximum(p90, p50)
        p50c = np.maximum(0.0, p50)
        return (pinball_loss_vec(y, p10c, 0.10) + pinball_loss_vec(y, p50c, 0.50) + pinball_loss_vec(y, p90c, 0.90)) / 3.0

    loss_ml = mean_pb_vec(y_ho, g10, g50, g90)
    loss_b_glob = mean_pb_vec(y_ho, hold["y_t"].to_numpy() + q10_p, hold["y_t"].to_numpy(), hold["y_t"].to_numpy() + q90_p)
    loss_b_reg = mean_pb_vec(y_ho, reg_p10, hold["y_t"].to_numpy(), reg_p90)
    boot_pb_vs_glob = cluster_bootstrap_delta_ci(hold["flare_id"].to_numpy(), y_ho, loss_ml, loss_b_glob)
    boot_pb_vs_reg = cluster_bootstrap_delta_ci(hold["flare_id"].to_numpy(), y_ho, loss_ml, loss_b_reg)

    # 3. Classification & Per-Year Unique-Site Ranking (Fair CONTINUOUS Baselines!)
    clf_pers = fit_clf(X_tr_g, train_global["target_persistent"].to_numpy(), n_cp)
    clf_high = fit_clf(X_tr_g, train_global["target_ge_05_mmscfd"].to_numpy(), n_ch)
    hold["prob_pers_ml"] = clf_pers.predict_proba(X_ho)[:, 1]
    hold["prob_high_ml"] = clf_high.predict_proba(X_ho)[:, 1]
    hold["base_flag_pers"] = (hold["regime_code"] == 4).astype(float)
    hold["base_dc_t"] = hold["dc_t"].fillna(0.0)
    hold["base_mp_t"] = hold["mp_t"].fillna(0.0)
    hold["base_hist_pers"] = hold["hist_persistent_rate"].fillna(0.0)
    hold["base_vol_t"] = hold["y_t"].fillna(0.0)
    hold["base_roll3_vol"] = hold["y_roll3_mean"].fillna(0.0)
    hold["pred_p10_mmscfd"] = np.expm1(np.maximum(0.0, np.minimum(g10, g50)))
    hold["pred_p50_mmscfd"] = np.expm1(np.maximum(0.0, g50))
    hold["pred_p90_mmscfd"] = np.expm1(np.maximum(g90, g50))

    y_pers = hold["target_persistent"].to_numpy()
    y_high = hold["target_ge_05_mmscfd"].to_numpy()

    task_a_metrics = {
        "Baseline_BinaryFlag_v1": eval_clf(y_pers, hold["base_flag_pers"].to_numpy(), is_prob=False),
        "Baseline_Continuous_DutyCycle_t": eval_clf(y_pers, hold["base_dc_t"].to_numpy(), is_prob=True),
        "Baseline_Continuous_MonthlyPers_t": eval_clf(y_pers, hold["base_mp_t"].to_numpy(), is_prob=True),
        "Baseline_HistPersistentRate": eval_clf(y_pers, hold["base_hist_pers"].to_numpy(), is_prob=True),
        "ML_GlobalPooled_LightGBM": eval_clf(y_pers, hold["prob_pers_ml"].to_numpy(), is_prob=True),
    }
    task_a_topk = {
        "Baseline_Continuous_DutyCycle_t": eval_unique_site_topk_by_year(hold, "base_dc_t", "target_persistent", [20, 40]),
        "Baseline_Continuous_MonthlyPers_t": eval_unique_site_topk_by_year(hold, "base_mp_t", "target_persistent", [20, 40]),
        "ML_GlobalPooled_LightGBM": eval_unique_site_topk_by_year(hold, "prob_pers_ml", "target_persistent", [20, 40]),
    }
    boot_prauc_pers = cluster_bootstrap_prauc_diff_ci(
        hold["flare_id"].to_numpy(), y_pers, hold["prob_pers_ml"].to_numpy(), hold["base_dc_t"].to_numpy()
    )

    task_b_metrics = {
        "Baseline_LastYear_Volume_t": eval_clf(y_high, hold["base_vol_t"].to_numpy(), is_prob=False),
        "Baseline_3YrMean_Volume": eval_clf(y_high, hold["base_roll3_vol"].to_numpy(), is_prob=False),
        "ML_GlobalPooled_LightGBM": eval_clf(y_high, hold["prob_high_ml"].to_numpy(), is_prob=True),
    }
    task_b_topk = {
        "Baseline_LastYear_Volume_t": eval_unique_site_topk_by_year(hold, "base_vol_t", "target_ge_05_mmscfd", [20, 40]),
        "Baseline_3YrMean_Volume": eval_unique_site_topk_by_year(hold, "base_roll3_vol", "target_ge_05_mmscfd", [20, 40]),
        "ML_GlobalPooled_LightGBM_ProbGe05": eval_unique_site_topk_by_year(hold, "prob_high_ml", "target_ge_05_mmscfd", [20, 40]),
        "ML_GlobalPooled_LightGBM_P50": eval_unique_site_topk_by_year(hold, "pred_p50_mmscfd", "target_ge_05_mmscfd", [20, 40]),
    }
    boot_prauc_high = cluster_bootstrap_prauc_diff_ci(
        hold["flare_id"].to_numpy(), y_high, hold["prob_high_ml"].to_numpy(), hold["base_roll3_vol"].to_numpy()
    )

    # Save prediction tables
    cols_save = [
        "flare_id", "year", "target_year", "lat", "lon", "upstream_class", "regime",
        "mmscfd_t", "target_mmscfd", "target_persistent", "target_ge_05_mmscfd",
        "pred_p10_mmscfd", "pred_p50_mmscfd", "pred_p90_mmscfd",
        "prob_pers_ml", "prob_high_ml", "base_dc_t", "base_mp_t",
    ]
    hold["basin"] = [assign_basin(la, lo) for la, lo in zip(hold["lat"], hold["lon"])]
    hold[cols_save + ["basin"]].to_csv(out_dir / f"v2_holdout_predictions_h{horizon}.csv", index=False)

    # Save exact per-year unique Top-20 shortlist (for h=1)
    if horizon == 1:
        top20_rows = []
        for yr in sorted(hold["target_year"].unique()):
            sub = hold[hold["target_year"] == yr].sort_values("prob_pers_ml", ascending=False).drop_duplicates("flare_id").head(20)
            top20_rows.append(sub[cols_save + ["basin"]].assign(rank_in_year=range(1, len(sub) + 1)))
        pd.concat(top20_rows, ignore_index=True).to_csv(out_dir / "v2_top20_unique_by_year_h1.csv", index=False)

    return {
        "horizon_years": horizon,
        "train_global_rows_le2022": int(len(train_global)),
        "train_global_unique_sites": int(train_global["flare_id"].nunique()),
        "train_idn_rows_le2022": int(len(train_idn)),
        "holdout_idn_rows_2023_2025": int(len(hold)),
        "holdout_idn_unique_sites": int(hold["flare_id"].nunique()),
        "holdout_zero_volume_rows": int((hold["target_mmscfd"] == 0).sum()),
        "holdout_zero_volume_pct": round(float((hold["target_mmscfd"] == 0).mean() * 100.0), 1),
        "cv_selected_n_estimators": {
            "q10": n_q10, "q50": n_q50, "q90": n_q90,
            "clf_persistent": n_cp, "clf_ge_05": n_ch,
            "mean_cv_val_pinball_q50": round(cv_q50, 5) if np.isfinite(cv_q50) else None,
        },
        "quantile_forecasting": quantile_results,
        "bootstrap_95ci_pinball_ml_vs_lastyr_global": boot_pb_vs_glob,
        "bootstrap_95ci_pinball_ml_vs_lastyr_regime": boot_pb_vs_reg,
        "task_a_persistent_metrics": task_a_metrics,
        "task_a_unique_site_topk_by_year": task_a_topk,
        "bootstrap_95ci_prauc_diff_ml_vs_dutycycle": boot_prauc_pers,
        "task_b_ge_05_metrics": task_b_metrics,
        "task_b_unique_site_topk_by_year": task_b_topk,
        "bootstrap_95ci_prauc_diff_ml_vs_roll3vol": boot_prauc_high,
    }


def plot_summary(res_h1: Dict, res_h2: Dict, out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))

    # Panel A: Pinball Loss h=1 vs h=2 (Overall vs Active-Only)
    labels = ["h=1 Overall\n(incl. zeros)", "h=1 Active\nTarget > 0", "h=2 Overall\n(lag-realistic)", "h=2 Active\nTarget > 0"]
    b_reg = [
        res_h1["quantile_forecasting"]["Overall_All_Sites"]["Baseline_LastYear_RegimeInterval"]["mean_pinball_loss"],
        res_h1["quantile_forecasting"]["Active_Target_Only_gt_0"]["Baseline_LastYear_RegimeInterval"]["mean_pinball_loss"],
        res_h2["quantile_forecasting"]["Overall_All_Sites"]["Baseline_LastYear_RegimeInterval"]["mean_pinball_loss"],
        res_h2["quantile_forecasting"]["Active_Target_Only_gt_0"]["Baseline_LastYear_RegimeInterval"]["mean_pinball_loss"],
    ]
    ml_g = [
        res_h1["quantile_forecasting"]["Overall_All_Sites"]["ML_GlobalPooled_Quantile"]["mean_pinball_loss"],
        res_h1["quantile_forecasting"]["Active_Target_Only_gt_0"]["ML_GlobalPooled_Quantile"]["mean_pinball_loss"],
        res_h2["quantile_forecasting"]["Overall_All_Sites"]["ML_GlobalPooled_Quantile"]["mean_pinball_loss"],
        res_h2["quantile_forecasting"]["Active_Target_Only_gt_0"]["ML_GlobalPooled_Quantile"]["mean_pinball_loss"],
    ]
    x = np.arange(len(labels))
    w = 0.34
    ax1.bar(x - w / 2, b_reg, w, label="Last-Yr (Regime Interval)", color="#94A3B8")
    ax1.bar(x + w / 2, ml_g, w, label="FlareSight v2 LightGBM", color="#1B365D")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylabel("Mean Pinball Loss (log1p MMSCFD)  ↓ Lower is Better")
    ax1.set_title("A. Dual-Horizon & Zero-Inflation Audit", fontsize=10, fontweight="bold")
    ax1.legend(fontsize=8)
    ax1.grid(axis="y", alpha=0.25)

    # Panel B: Per-year Volume Captured@20 (Unique Sites, h=1)
    yrs = ["2023", "2024", "2025"]
    cap_vol = [res_h1["task_b_unique_site_topk_by_year"]["Baseline_LastYear_Volume_t"]["top_20"]["by_year"][y]["volume_captured_pct_at_20"] for y in yrs]
    cap_ml = [res_h1["task_b_unique_site_topk_by_year"]["ML_GlobalPooled_LightGBM_P50"]["top_20"]["by_year"][y]["volume_captured_pct_at_20"] for y in yrs]
    x2 = np.arange(len(yrs))
    ax2.bar(x2 - w / 2, cap_vol, w, label="Last-Yr Volume Rank", color="#94A3B8")
    ax2.bar(x2 + w / 2, cap_ml, w, label="FlareSight v2 P50 Rank", color="#0F766E")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([f"Target {y}\n(unique Top-20)" for y in yrs], fontsize=9)
    ax2.set_ylabel("Share of Actual Annual Volume Captured (%)  ↑ Higher")
    ax2.set_title("B. Per-Year Unique-Site Volume Captured@20 (h=1)", fontsize=10, fontweight="bold")
    ax2.legend(fontsize=8)
    ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_dir / "v2_pinball_and_captured_comparison.png", dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="FlareSight v2 — Audited Dual-Horizon ML Pipeline")
    parser.add_argument("--catalog-csv", type=Path, required=True, help="Path to Zenodo annual_flare_site_records.csv")
    parser.add_argument("--out-dir", type=Path, default=Path("./v2_output"), help="Output directory")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if not HAS_LGB:
        print("[WARN] lightgbm not installed; using sklearn HistGradientBoosting fallback. Run: pip install lightgbm", file=sys.stderr)

    df_proc, load_audit = load_catalog_raw(args.catalog_csv)
    res_h1 = run_horizon_experiment(df_proc, horizon=1, out_dir=args.out_dir)
    res_h2 = run_horizon_experiment(df_proc, horizon=2, out_dir=args.out_dir)
    plot_summary(res_h1, res_h2, args.out_dir)

    report = {
        "pipeline": "FlareSight v2 (F2 dual-horizon, F3 zero-lookahead cohort + rolling-origin CV + NaN-native, F5 continuous baselines + unique-site top-k + cluster bootstrap 95% CI)",
        "model_backend": "LightGBM" if HAS_LGB else "HistGradientBoosting",
        "load_audit": load_audit,
        "horizon_1_results": res_h1,
        "horizon_2_lag_realistic_results": res_h2,
    }
    out_json = args.out_dir / "v2_results_summary.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))
    print(f"\n[OK] FlareSight v2 outputs saved to: {args.out_dir.resolve()}", file=sys.stderr)


if __name__ == "__main__":
    main()
#!/usr/bin/env python3
"""
FlareSight v3 — 100% Zero-Leakage Expanding-Window Per-Origin-Year ML Pipeline
IPFEST 2027 Hackathon (Chamber 3: Low-Carbon Petroleum Operations & Intelligent Emissions Management)

Fixes R1 (Strict Per-Origin Training Cutoff):
  For EVERY holdout target_year in [2023, 2024, 2025] and horizon h in {1, 2}:
      origin_year = target_year - h
  ALL training rows, early-stopping validation rows, baseline residual intervals,
  and size-stratum thresholds MUST satisfy:
      train_target_year <= origin_year

  Specifically for h=2 (lag-realistic two-year forecast):
    - Predicting 2023 from 2021 data -> trained STRICTLY on target_year <= 2021 (NO 2022 labels!)
    - Predicting 2024 from 2022 data -> trained STRICTLY on target_year <= 2022
    - Predicting 2025 from 2023 data -> trained STRICTLY on target_year <= 2023

  Also retains all v2 safeguards:
    - Causal cohort eligibility (cum_det_up_to_t > 0; no future site peeking)
    - Native NaN handling for missing lags / zero-clear-sky years (no fillna(0.0))
    - Fair continuous baselines (duty_cycle_t, monthly_persistence_t, 3-yr mean volume)
    - Per-year unique-site Top-20 / Top-40 precision, recall, and volume captured@K
    - Active-only (target > 0) vs All-Sites reporting + Oil vs Gas strata
    - Cluster-bootstrap 95% CIs (resampling by unique flare_id)

Usage (Windows PowerShell / CMD):
  python flaresight_annual_ml_v3.py --catalog-csv .\annual_flare_site_records.csv --out-dir .\v3_output
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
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

BCM_TO_MMSCFD = 35.3147 * 1000.0 / 365.0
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
    df["duty_cycle"] = np.where(df["n_clear"] > 0, df["n_det"] / df["n_clear"], np.nan)
    df["monthly_persistence"] = np.where(
        df["months_observable"] > 0, df["months_detected"] / df["months_observable"], np.nan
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
            processed.loc[(processed["is_idn"]) & (processed["year"] <= 2022) & (processed["n_det"] > 0), "flare_id"].nunique()
        ),
    }
    return processed, audit


def build_causal_panel(df_proc: pd.DataFrame, horizon: int) -> pd.DataFrame:
    df = df_proc.sort_values(["flare_id", "year"]).copy()
    class_map = {"oil": 0, "gas": 1, "mixed-unknown": 2}
    regime_map = {
        "undetected": 0, "insufficient_observations": 1,
        "sporadic": 2, "intermittent": 3, "persistent": 4,
    }
    df["class_code"] = df["upstream_class"].astype(str).str.lower().map(class_map).fillna(2).astype(float)
    df["regime_code"] = df["regime"].astype(str).str.lower().map(regime_map).astype(float)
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
    df["y_ratio_to_exp"] = np.where(df["y_exp_mean"].notna(), df["y_t"] / (df["y_exp_mean"] + 0.05), np.nan)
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


def fit_quantile_tuned(train_df: pd.DataFrame, alpha: float, val_year: int, max_iter: int = 600):
    """Tune n_estimators on val_year strictly <= origin_year, then refit on ALL train_df."""
    if HAS_LGB:
        tr = train_df[train_df["target_year"] < val_year]
        va = train_df[train_df["target_year"] == val_year]
        if len(tr) >= 500 and len(va) >= 100:
            m_cv = lgb.LGBMRegressor(
                objective="quantile", alpha=alpha, n_estimators=max_iter,
                learning_rate=0.04, num_leaves=31, min_child_samples=40,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                random_state=SEED, n_jobs=-1, verbose=-1,
            )
            m_cv.fit(
                tr[FEATURE_COLS], tr["target_y"].to_numpy(),
                eval_set=[(va[FEATURE_COLS], va["target_y"].to_numpy())],
                callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
            )
            n_est = max(50, int(m_cv.best_iteration_ or 200))
        else:
            n_est = 200
        m = lgb.LGBMRegressor(
            objective="quantile", alpha=alpha, n_estimators=n_est,
            learning_rate=0.04, num_leaves=31, min_child_samples=40,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            random_state=SEED, n_jobs=-1, verbose=-1,
        )
    else:
        n_est = 220
        m = HistGradientBoostingRegressor(
            loss="quantile", quantile=alpha, max_iter=n_est,
            learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40, random_state=SEED,
        )
    m.fit(train_df[FEATURE_COLS], train_df["target_y"].to_numpy())
    return m, n_est


def fit_clf_tuned(train_df: pd.DataFrame, target_col: str, val_year: int, max_iter: int = 600):
    if HAS_LGB:
        tr = train_df[train_df["target_year"] < val_year]
        va = train_df[train_df["target_year"] == val_year]
        if len(tr) >= 500 and len(va) >= 100 and va[target_col].nunique() >= 2:
            m_cv = lgb.LGBMClassifier(
                objective="binary", n_estimators=max_iter,
                learning_rate=0.04, num_leaves=31, min_child_samples=40,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                random_state=SEED, n_jobs=-1, verbose=-1,
            )
            m_cv.fit(
                tr[FEATURE_COLS], tr[target_col].to_numpy(),
                eval_set=[(va[FEATURE_COLS], va[target_col].to_numpy())],
                callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
            )
            n_est = max(50, int(m_cv.best_iteration_ or 180))
        else:
            n_est = 180
        m = lgb.LGBMClassifier(
            objective="binary", n_estimators=n_est,
            learning_rate=0.04, num_leaves=31, min_child_samples=40,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            random_state=SEED, n_jobs=-1, verbose=-1,
        )
    else:
        n_est = 200
        m = HistGradientBoostingClassifier(
            max_iter=n_est, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40, random_state=SEED,
        )
    m.fit(train_df[FEATURE_COLS], train_df[target_col].to_numpy())
    return m, n_est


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


def eval_unique_site_topk_by_year(df_hold: pd.DataFrame, score_col: str, target_col: str, k_list: List[int] = [20, 40]) -> Dict:
    out: Dict = {}
    for k in k_list:
        by_yr: Dict = {}
        precs, recs, caps = [], [], []
        for yr in sorted(df_hold["target_year"].unique()):
            sub = df_hold[df_hold["target_year"] == yr].copy()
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


def cluster_bootstrap_delta_ci(site_ids: np.ndarray, loss_a: np.ndarray, loss_b: np.ndarray, n_boot: int = 1000, seed: int = SEED) -> Dict:
    rng = np.random.default_rng(seed)
    unique_sites, inv = np.unique(site_ids, return_inverse=True)
    n_s = len(unique_sites)
    sum_a = np.bincount(inv, weights=loss_a, minlength=n_s)
    sum_b = np.bincount(inv, weights=loss_b, minlength=n_s)
    cnt = np.bincount(inv, minlength=n_s)
    deltas = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n_s, size=n_s)
        ma = sum_a[idx].sum() / max(1, cnt[idx].sum())
        mb = sum_b[idx].sum() / max(1, cnt[idx].sum())
        deltas[b] = (ma - mb) / max(1e-12, mb) * 100.0
    obs = (loss_a.mean() - loss_b.mean()) / max(1e-12, loss_b.mean()) * 100.0
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return {"observed_pct_change": round(float(obs), 2), "ci_95_low_pct": round(float(lo), 2), "ci_95_high_pct": round(float(hi), 2)}


def cluster_bootstrap_prauc_diff_ci(site_ids: np.ndarray, y_true: np.ndarray, score_a: np.ndarray, score_b: np.ndarray, n_boot: int = 500, seed: int = SEED) -> Dict:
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
    return {"observed_prauc_diff": round(float(obs), 4), "ci_95_low": round(float(lo), 4), "ci_95_high": round(float(hi), 4)}


def run_expanding_origin_experiment(df_proc: pd.DataFrame, horizon: int, out_dir: Path) -> Dict:
    panel = build_causal_panel(df_proc, horizon=horizon)
    all_parts: List[pd.DataFrame] = []
    audit_folds: List[Dict] = []

    for ty in HOLDOUT_YEARS:
        origin_year = ty - horizon
        print(f"[INFO] h={horizon} | Predicting target_year={ty} from origin_year={origin_year} | Training strictly on target_year <= {origin_year}", file=sys.stderr)

        tr_g = panel[panel["target_year"] <= origin_year].copy()
        tr_i = tr_g[tr_g["is_idn"]].copy()
        ho = panel[(panel["is_idn"]) & (panel["target_year"] == ty)].copy()

        # Hard runtime assertion: ZERO future leakage possible!
        assert int(tr_g["target_year"].max()) <= origin_year, "LEAKAGE DETECTED!"
        assert int(ho["year"].max()) == origin_year, "ORIGIN MISMATCH!"

        # Tune & fit global pooled models strictly on target_year <= origin_year
        m_g10, n10 = fit_quantile_tuned(tr_g, 0.10, val_year=origin_year)
        m_g50, n50 = fit_quantile_tuned(tr_g, 0.50, val_year=origin_year)
        m_g90, n90 = fit_quantile_tuned(tr_g, 0.90, val_year=origin_year)
        m_cp, ncp = fit_clf_tuned(tr_g, "target_persistent", val_year=origin_year)
        m_ch, nch = fit_clf_tuned(tr_g, "target_ge_05_mmscfd", val_year=origin_year)

        # Indonesia-only ablation strictly on target_year <= origin_year
        m_i10, _ = fit_quantile_tuned(tr_i, 0.10, val_year=origin_year)
        m_i50, _ = fit_quantile_tuned(tr_i, 0.50, val_year=origin_year)
        m_i90, _ = fit_quantile_tuned(tr_i, 0.90, val_year=origin_year)

        # Baseline residual intervals fitted strictly on tr_i (target_year <= origin_year)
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
        active_med = float(tr_i.loc[tr_i["n_det_t"] > 0, "y_t"].median())

        X_ho = ho[FEATURE_COLS]
        ho["g10"] = m_g10.predict(X_ho)
        ho["g50"] = m_g50.predict(X_ho)
        ho["g90"] = m_g90.predict(X_ho)
        ho["i10"] = m_i10.predict(X_ho)
        ho["i50"] = m_i50.predict(X_ho)
        ho["i90"] = m_i90.predict(X_ho)
        ho["b_glob_p10"] = ho["y_t"] + q10_p
        ho["b_glob_p50"] = ho["y_t"]
        ho["b_glob_p90"] = ho["y_t"] + q90_p
        ho["b_reg_p10"] = [y + reg_q.get(r, {"rq10": q10_p})["rq10"] for y, r in zip(ho["y_t"], ho["regime_code"])]
        ho["b_reg_p50"] = ho["y_t"]
        ho["b_reg_p90"] = [y + reg_q.get(r, {"rq90": q90_p})["rq90"] for y, r in zip(ho["y_t"], ho["regime_code"])]
        ho["b_r3_p10"] = ho["y_roll3_mean"] + q10_r
        ho["b_r3_p50"] = ho["y_roll3_mean"]
        ho["b_r3_p90"] = ho["y_roll3_mean"] + q90_r
        ho["is_active_large"] = ((ho["n_det_t"] > 0) & (ho["y_t"] > active_med)).astype(int)
        ho["is_active_small"] = ((ho["n_det_t"] > 0) & (ho["y_t"] <= active_med)).astype(int)

        ho["prob_pers_ml"] = m_cp.predict_proba(X_ho)[:, 1]
        ho["prob_high_ml"] = m_ch.predict_proba(X_ho)[:, 1]
        ho["base_flag_pers"] = (ho["regime_code"] == 4).astype(float)
        ho["base_dc_t"] = ho["dc_t"].fillna(0.0)
        ho["base_mp_t"] = ho["mp_t"].fillna(0.0)
        ho["base_vol_t"] = ho["y_t"].fillna(0.0)
        ho["base_roll3_vol"] = ho["y_roll3_mean"].fillna(0.0)
        ho["pred_p10_mmscfd"] = np.expm1(np.maximum(0.0, np.minimum(ho["g10"], ho["g50"])))
        ho["pred_p50_mmscfd"] = np.expm1(np.maximum(0.0, ho["g50"]))
        ho["pred_p90_mmscfd"] = np.expm1(np.maximum(ho["g90"], ho["g50"]))

        audit_folds.append({
            "target_year": ty,
            "origin_year": origin_year,
            "max_train_target_year": int(tr_g["target_year"].max()),
            "train_global_rows": int(len(tr_g)),
            "train_idn_rows": int(len(tr_i)),
            "holdout_idn_rows": int(len(ho)),
            "n_est": {"q10": n10, "q50": n50, "q90": n90, "clf_pers": ncp, "clf_ge05": nch},
        })
        all_parts.append(ho)

    hold = pd.concat(all_parts, ignore_index=True)
    y_ho = hold["target_y"].to_numpy()

    strata = {
        "Overall_All_Sites": np.ones(len(hold), dtype=bool),
        "Active_Target_Only_gt_0": (hold["target_mmscfd"] > 0).to_numpy(),
        "Oil_Fields_Only": (hold["class_code"] == 0).to_numpy(),
        "Gas_Fields_Only": (hold["class_code"] == 1).to_numpy(),
        "Intermittent_or_ObsLimited": hold["regime_code"].isin([1, 2, 3]).to_numpy(),
        "Active_Small_Sites": (hold["is_active_small"] == 1).to_numpy(),
        "Active_Large_Sites": (hold["is_active_large"] == 1).to_numpy(),
    }
    model_cols = {
        "Baseline_LastYear_GlobalInterval": ("b_glob_p10", "b_glob_p50", "b_glob_p90"),
        "Baseline_LastYear_RegimeInterval": ("b_reg_p10", "b_reg_p50", "b_reg_p90"),
        "Baseline_3YrMean_GlobalInterval": ("b_r3_p10", "b_r3_p50", "b_r3_p90"),
        "ML_IndonesiaOnly_Quantile": ("i10", "i50", "i90"),
        "ML_GlobalPooled_Quantile": ("g10", "g50", "g90"),
    }

    quantile_results = {}
    for s_name, mask in strata.items():
        if mask.sum() < 5:
            continue
        quantile_results[s_name] = {
            m_name: eval_quantile(y_ho[mask], hold[c1].to_numpy()[mask], hold[c2].to_numpy()[mask], hold[c3].to_numpy()[mask])
            for m_name, (c1, c2, c3) in model_cols.items()
        }

    def pb_vec(c1, c2, c3):
        p10, p50, p90 = hold[c1].to_numpy(), hold[c2].to_numpy(), hold[c3].to_numpy()
        p10c = np.maximum(0.0, np.minimum(p10, p50))
        p90c = np.maximum(p90, p50)
        p50c = np.maximum(0.0, p50)
        return (pinball_loss_vec(y_ho, p10c, 0.10) + pinball_loss_vec(y_ho, p50c, 0.50) + pinball_loss_vec(y_ho, p90c, 0.90)) / 3.0

    l_ml = pb_vec("g10", "g50", "g90")
    l_glob = pb_vec("b_glob_p10", "b_glob_p50", "b_glob_p90")
    l_reg = pb_vec("b_reg_p10", "b_reg_p50", "b_reg_p90")
    l_idn = pb_vec("i10", "i50", "i90")
    act_mask = (hold["target_mmscfd"] > 0).to_numpy()

    boot_overall_vs_reg = cluster_bootstrap_delta_ci(hold["flare_id"].to_numpy(), l_ml, l_reg)
    boot_overall_vs_glob = cluster_bootstrap_delta_ci(hold["flare_id"].to_numpy(), l_ml, l_glob)
    boot_active_vs_reg = cluster_bootstrap_delta_ci(hold["flare_id"].to_numpy()[act_mask], l_ml[act_mask], l_reg[act_mask])
    boot_global_vs_idn = cluster_bootstrap_delta_ci(hold["flare_id"].to_numpy(), l_ml, l_idn)

    y_pers = hold["target_persistent"].to_numpy()
    y_high = hold["target_ge_05_mmscfd"].to_numpy()

    task_a_metrics = {
        "Baseline_BinaryFlag_v1": eval_clf(y_pers, hold["base_flag_pers"].to_numpy(), is_prob=False),
        "Baseline_Continuous_DutyCycle_t": eval_clf(y_pers, hold["base_dc_t"].to_numpy(), is_prob=True),
        "Baseline_Continuous_MonthlyPers_t": eval_clf(y_pers, hold["base_mp_t"].to_numpy(), is_prob=True),
        "ML_GlobalPooled_LightGBM": eval_clf(y_pers, hold["prob_pers_ml"].to_numpy(), is_prob=True),
    }
    task_a_topk = {
        "Baseline_Continuous_DutyCycle_t": eval_unique_site_topk_by_year(hold, "base_dc_t", "target_persistent", [20, 40]),
        "ML_GlobalPooled_LightGBM": eval_unique_site_topk_by_year(hold, "prob_pers_ml", "target_persistent", [20, 40]),
    }
    boot_prauc_pers = cluster_bootstrap_prauc_diff_ci(hold["flare_id"].to_numpy(), y_pers, hold["prob_pers_ml"].to_numpy(), hold["base_dc_t"].to_numpy())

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
    boot_prauc_high = cluster_bootstrap_prauc_diff_ci(hold["flare_id"].to_numpy(), y_high, hold["prob_high_ml"].to_numpy(), hold["base_roll3_vol"].to_numpy())

    hold["basin"] = [assign_basin(la, lo) for la, lo in zip(hold["lat"], hold["lon"])]
    cols_save = [
        "flare_id", "year", "target_year", "lat", "lon", "basin", "upstream_class", "regime",
        "mmscfd_t", "target_mmscfd", "target_persistent", "target_ge_05_mmscfd",
        "pred_p10_mmscfd", "pred_p50_mmscfd", "pred_p90_mmscfd", "prob_pers_ml", "prob_high_ml",
    ]
    hold[cols_save].to_csv(out_dir / f"v3_holdout_predictions_h{horizon}.csv", index=False)

    return {
        "horizon_years": horizon,
        "expanding_window_fold_audit": audit_folds,
        "holdout_idn_rows_2023_2025": int(len(hold)),
        "holdout_idn_unique_sites": int(hold["flare_id"].nunique()),
        "holdout_zero_volume_rows": int((hold["target_mmscfd"] == 0).sum()),
        "holdout_zero_volume_pct": round(float((hold["target_mmscfd"] == 0).mean() * 100.0), 1),
        "quantile_forecasting": quantile_results,
        "bootstrap_95ci_pinball_overall_ml_vs_lastyr_global": boot_overall_vs_glob,
        "bootstrap_95ci_pinball_overall_ml_vs_lastyr_regime": boot_overall_vs_reg,
        "bootstrap_95ci_pinball_active_only_ml_vs_lastyr_regime": boot_active_vs_reg,
        "bootstrap_95ci_pinball_global_vs_idn_only": boot_global_vs_idn,
        "task_a_persistent_metrics": task_a_metrics,
        "task_a_unique_site_topk_by_year": task_a_topk,
        "bootstrap_95ci_prauc_diff_ml_vs_dutycycle": boot_prauc_pers,
        "task_b_ge_05_metrics": task_b_metrics,
        "task_b_unique_site_topk_by_year": task_b_topk,
        "bootstrap_95ci_prauc_diff_ml_vs_roll3vol": boot_prauc_high,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="FlareSight v3 — 100% Zero-Leakage Expanding-Window ML Pipeline")
    parser.add_argument("--catalog-csv", type=Path, required=True, help="Path to Zenodo annual_flare_site_records.csv")
    parser.add_argument("--out-dir", type=Path, default=Path("./v3_output"), help="Output directory")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    df_proc, load_audit = load_catalog_raw(args.catalog_csv)
    res_h1 = run_expanding_origin_experiment(df_proc, horizon=1, out_dir=args.out_dir)
    res_h2 = run_expanding_origin_experiment(df_proc, horizon=2, out_dir=args.out_dir)

    report = {
        "pipeline": "FlareSight v3 (100% zero-leakage expanding-window per origin_year; target_year <= origin_year enforced by assert)",
        "model_backend": "LightGBM" if HAS_LGB else "HistGradientBoosting",
        "load_audit": load_audit,
        "horizon_1_results": res_h1,
        "horizon_2_zero_leakage_results": res_h2,
    }
    out_json = args.out_dir / "v3_results_summary.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))
    print(f"\n[OK] FlareSight v3 (100% clean) saved to: {args.out_dir.resolve()}", file=sys.stderr)


if __name__ == "__main__":
    main()
"""Quantile, classification, per-year unique-site Top-K, and cluster-bootstrap metrics."""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    mean_absolute_error,
    roc_auc_score,
)


def pinball_loss_vec(y_true: np.ndarray, y_pred: np.ndarray, q: float) -> np.ndarray:
    """Element-wise pinball (quantile) loss."""
    diff = y_true - y_pred
    return np.maximum(q * diff, (q - 1.0) * diff)


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, q: float) -> float:
    """Mean pinball (quantile) loss."""
    return float(np.mean(pinball_loss_vec(y_true, y_pred, q)))


def eval_quantile(
    y_true: np.ndarray,
    p10: np.ndarray,
    p50: np.ndarray,
    p90: np.ndarray,
) -> Dict[str, float | int]:
    """Evaluate non-crossing P10/P50/P90 predictions on log1p(MMSCFD) and MMSCFD."""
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


def eval_clf(y_true: np.ndarray, score: np.ndarray, is_prob: bool = True) -> Dict[str, float | int]:
    """Evaluate binary risk ranking (PR-AUC, ROC-AUC, and Brier score for probabilities)."""
    y_bin = y_true.astype(int)
    s_clean = np.nan_to_num(score, nan=-1e-9)
    pos = int(y_bin.sum())
    if pos == 0 or pos == len(y_bin):
        return {"n_eval": int(len(y_bin)), "positives": pos}
    res: Dict[str, float | int] = {
        "n_eval": int(len(y_bin)),
        "positives": pos,
        "pr_auc": round(float(average_precision_score(y_bin, s_clean)), 4),
        "roc_auc": round(float(roc_auc_score(y_bin, s_clean)), 4),
    }
    if is_prob:
        res["brier_score"] = round(float(brier_score_loss(y_bin, np.clip(s_clean, 0.0, 1.0))), 4)
    return res


def eval_unique_site_topk_by_year(
    df_hold: pd.DataFrame,
    score_col: str,
    target_col: str,
    k_list: Sequence[int] = (20, 40),
) -> Dict:
    """Evaluate per-year unique-site Top-K precision, recall, and volume captured."""
    out: Dict = {}
    for k in k_list:
        by_yr: Dict = {}
        precs: List[float] = []
        recs: List[float] = []
        caps: List[float] = []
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


def cluster_bootstrap_delta_ci(
    site_ids: np.ndarray,
    loss_a: np.ndarray,
    loss_b: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, float]:
    """Cluster-bootstrap 95% CI (resampling by unique flare_id) for % pinball loss change."""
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
    seed: int = 42,
) -> Dict[str, float]:
    """Cluster-bootstrap 95% CI (resampling by unique flare_id) for PR-AUC difference."""
    rng = np.random.default_rng(seed)
    sa = np.nan_to_num(score_a, nan=-1e-9)
    sb = np.nan_to_num(score_b, nan=-1e-9)
    obs = average_precision_score(y_true, sa) - average_precision_score(y_true, sb)
    unique_sites = np.unique(site_ids)
    idx_map = {s: np.where(site_ids == s)[0] for s in unique_sites}
    diffs: List[float] = []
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

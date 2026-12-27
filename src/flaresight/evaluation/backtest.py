"""Backtests of the recovery shortlist and Top-K volume capture against realized volumes."""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
import pandas as pd

from flaresight.evaluation.triage import assign_advisory_tier, needs_audit_flag

RECOVERY_TIER = "Gas recovery"


def summarize_shortlist(shortlist: pd.DataFrame, cohort: pd.DataFrame) -> Dict[str, float | int]:
    """Compare forecast P50 with realized volume for a shortlist drawn from a cohort."""
    realized = float(shortlist["target_mmscfd"].sum())
    cohort_volume = float(cohort["target_mmscfd"].sum())
    n = len(shortlist)
    return {
        "n_sites": int(n),
        "forecast_p50_mmscfd": round(float(shortlist["pred_p50_mmscfd"].sum()), 2),
        "realized_mmscfd": round(realized, 2),
        "stayed_ge_05": int(shortlist["target_ge_05_mmscfd"].sum()),
        "stayed_persistent": int(shortlist["target_persistent"].sum()),
        "share_of_cohort_sites_pct": round(n / len(cohort) * 100.0, 1) if len(cohort) else float("nan"),
        "share_of_cohort_volume_pct": (
            round(realized / cohort_volume * 100.0, 1) if cohort_volume > 0 else float("nan")
        ),
    }


def recovery_backtest(pred: pd.DataFrame, tie_in_km: float = 5.0, **tier_kwargs: float) -> Dict[str, Dict]:
    """Backtest the gas-recovery tier per holdout year and pooled, split by pipeline distance."""
    df = pred.copy()
    df["advisory_tier"] = df.apply(assign_advisory_tier, axis=1, **tier_kwargs)
    df["audit_flag"] = df.apply(needs_audit_flag, axis=1)
    df["is_tie_in"] = df["dist_to_gas_pipe_km"] <= tie_in_km

    out: Dict[str, Dict] = {}
    groups = [(str(int(y)), g) for y, g in df.groupby("target_year")] + [("pooled", df)]
    for label, cohort in groups:
        rec = cohort[cohort["advisory_tier"] == RECOVERY_TIER]
        flagged = cohort[cohort["audit_flag"]]
        out[label] = {
            "all": summarize_shortlist(rec, cohort),
            "tie_in": summarize_shortlist(rec[rec["is_tie_in"]], cohort),
            "on_site": summarize_shortlist(rec[~rec["is_tie_in"]], cohort),
            "audit_flags": {
                "n_sites": int(len(flagged)),
                "also_recovery": int((flagged["advisory_tier"] == RECOVERY_TIER).sum()),
                "stayed_ge_05": int(flagged["target_ge_05_mmscfd"].sum()),
            },
            "tier_counts": {k: int(v) for k, v in cohort["advisory_tier"].value_counts().items()},
        }
    return out


def equal_length_comparison(
    pred: pd.DataFrame, naive: pd.DataFrame, n_boot: int = 5000, seed: int = 42
) -> Dict[str, Dict]:
    """Compare the recovery tier with the largest last-year sites, using the same list length per year.

    The interval is for the pooled realized-volume gap (sum of annual rates), resampling sites.
    """
    rec = pred[pred.apply(assign_advisory_tier, axis=1) == RECOVERY_TIER]
    matched = pd.concat(
        [g.nlargest(int((rec["target_year"] == y).sum()), "mmscfd_t") for y, g in naive.groupby("target_year")]
    ).assign(pred_p50_mmscfd=lambda d: d["mmscfd_t"])

    sites = pred["flare_id"].unique()
    per_site = [
        d.groupby("flare_id")["target_mmscfd"].sum().reindex(sites).fillna(0.0).to_numpy() for d in (rec, matched)
    ]
    gap = per_site[0] - per_site[1]
    rng = np.random.default_rng(seed)
    boots = [gap[rng.integers(0, len(gap), len(gap))].sum() for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "recovery_tier": summarize_shortlist(rec, pred),
        "last_year_same_length": summarize_shortlist(matched, pred),
        "realized_gap_mmscfd": {
            "observed": round(float(gap.sum()), 2),
            "ci_95_low": round(float(lo), 2),
            "ci_95_high": round(float(hi), 2),
        },
    }


def _capture_pct(score: np.ndarray, volume: np.ndarray, k: int) -> float:
    top = np.argsort(-score, kind="stable")[:k]
    total = volume.sum()
    return float(volume[top].sum() / total * 100.0) if total > 0 else float("nan")


def cluster_bootstrap_capture_diff_ci(
    df: pd.DataFrame,
    score_a: str,
    score_b: str,
    k: int = 20,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    """95% CI for the mean-by-year Top-K volume-capture gap, resampling sites (flare_id).

    A site drawn twice counts as two sites in every year in which it appears.
    """
    data = df.assign(
        **{c: df[c].fillna(-np.inf) for c in (score_a, score_b)}
    )
    site_codes, sites = pd.factorize(data["flare_id"])
    years = [
        (
            site_codes[(data["target_year"] == y).to_numpy()],
            data.loc[data["target_year"] == y, score_a].to_numpy(dtype=float),
            data.loc[data["target_year"] == y, score_b].to_numpy(dtype=float),
            data.loc[data["target_year"] == y, "target_mmscfd"].to_numpy(dtype=float),
        )
        for y in sorted(data["target_year"].unique())
    ]

    def gap(weights: np.ndarray) -> float:
        gaps = []
        for codes, a, b, v in years:
            rows = np.repeat(np.arange(len(codes)), weights[codes])
            gaps.append(_capture_pct(a[rows], v[rows], k) - _capture_pct(b[rows], v[rows], k))
        return float(np.mean(gaps))

    n_sites = len(sites)
    observed = gap(np.ones(n_sites, dtype=int))
    rng = np.random.default_rng(seed)
    boots = [
        gap(np.bincount(rng.integers(0, n_sites, size=n_sites), minlength=n_sites))
        for _ in range(n_boot)
    ]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "observed_diff_pp": round(observed, 2),
        "ci_95_low_pp": round(float(lo), 2),
        "ci_95_high_pp": round(float(hi), 2),
    }


def simple_payback_years(
    mmscfd: float, price_usd_per_mmbtu: float, capex_musd: float, mmbtu_per_mmscfd_year: float = 378_505.0
) -> float:
    """Capex divided by gross gas revenue at constant volume (no Opex, decline, or CO2 removal)."""
    revenue = mmscfd * mmbtu_per_mmscfd_year * price_usd_per_mmbtu / 1e6
    return capex_musd / revenue if revenue > 0 else float("inf")


def threshold_sensitivity(
    pred: pd.DataFrame,
    volume_thresholds: Sequence[float] = (0.3, 0.5, 1.0),
    tie_in_distances_km: Sequence[float] = (3.0, 5.0, 10.0),
) -> list[Dict[str, float | int]]:
    """Pooled shortlist size, tie-in split, and realized volume under alternative cut-offs."""
    rows = []
    for v in volume_thresholds:
        for km in tie_in_distances_km:
            pooled = recovery_backtest(pred, tie_in_km=km, high_vol_mmscfd_threshold=v)["pooled"]
            rows.append(
                {
                    "p50_threshold_mmscfd": v,
                    "tie_in_km": km,
                    "n_shortlisted": pooled["all"]["n_sites"],
                    "n_tie_in": pooled["tie_in"]["n_sites"],
                    "forecast_p50_mmscfd": pooled["all"]["forecast_p50_mmscfd"],
                    "realized_mmscfd": pooled["all"]["realized_mmscfd"],
                    "realized_tie_in_mmscfd": pooled["tie_in"]["realized_mmscfd"],
                }
            )
    return rows

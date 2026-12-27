"""Unit tests for evaluation metrics, advisory tier guardrails, and config loading."""

from __future__ import annotations

import numpy as np
import pandas as pd

from flaresight.config import load_config
from flaresight.evaluation.metrics import (
    cluster_bootstrap_delta_ci,
    eval_quantile,
    eval_unique_site_topk_by_year,
)
from flaresight.evaluation.triage import assign_advisory_tier


def test_eval_quantile_enforces_non_crossing() -> None:
    y_true = np.array([0.5, 1.0, 1.5])
    # Deliberately crossed quantiles (p10 > p50 > p90)
    p10 = np.array([0.9, 1.2, 1.8])
    p50 = np.array([0.5, 1.0, 1.5])
    p90 = np.array([0.2, 0.8, 1.1])
    res = eval_quantile(y_true, p10, p50, p90)
    assert res["n_eval"] == 3
    assert res["mae_log1p_mmscfd"] == 0.0
    assert 0.0 <= res["picp_p10_p90"] <= 1.0


def test_unique_site_topk_deduplicates_per_year() -> None:
    df = pd.DataFrame(
        {
            "flare_id": ["a", "a", "b", "c"],
            "target_year": [2023, 2023, 2023, 2023],
            "score": [0.9, 0.8, 0.7, 0.1],
            "target": [1, 1, 0, 1],
            "target_mmscfd": [2.0, 2.0, 1.0, 1.0],
        }
    )
    res = eval_unique_site_topk_by_year(df, "score", "target", k_list=[2])
    assert res["top_2"]["by_year"]["2023"]["n_unique_sites"] == 3
    assert res["top_2"]["by_year"]["2023"]["hits_at_2"] == 1


def test_cluster_bootstrap_delta_ci_reproducible() -> None:
    sites = np.array(["s1", "s1", "s2", "s2", "s3", "s3", "s4", "s4"])
    loss_a = np.array([0.10, 0.12, 0.08, 0.09, 0.11, 0.10, 0.09, 0.08])
    loss_b = np.array([0.15, 0.16, 0.12, 0.14, 0.15, 0.13, 0.14, 0.12])
    r1 = cluster_bootstrap_delta_ci(sites, loss_a, loss_b, n_boot=200, seed=42)
    r2 = cluster_bootstrap_delta_ci(sites, loss_a, loss_b, n_boot=200, seed=42)
    assert r1 == r2
    assert r1["observed_pct_change"] < 0


def test_advisory_tier_guardrail_gas_never_ditjen_migas_prescreen() -> None:
    # Gas field with high >=0.5 prob but not persistent MUST NOT be flagged for oil 2 MMSCFD pre-screen
    gas_row = pd.Series(
        {
            "upstream_class": "gas",
            "regime": "intermittent",
            "prob_pers_ml": 0.30,
            "prob_high_ml": 0.85,
            "pred_p50_mmscfd": 1.2,
        }
    )
    assert assign_advisory_tier(gas_row) == "Monitor"

    oil_prescreen = pd.Series(
        {
            "upstream_class": "oil",
            "regime": "intermittent",
            "prob_pers_ml": 0.30,
            "prob_high_ml": 0.85,
            "pred_p50_mmscfd": 1.2,
        }
    )
    assert assign_advisory_tier(oil_prescreen) == "Ditjen Migas pre-screen"

    recovery_row = pd.Series(
        {
            "upstream_class": "gas",
            "regime": "persistent",
            "prob_pers_ml": 0.82,
            "prob_high_ml": 0.90,
            "pred_p50_mmscfd": 0.95,
        }
    )
    assert assign_advisory_tier(recovery_row) == "Gas recovery"

    reliability_row = pd.Series(
        {
            "upstream_class": "oil",
            "regime": "intermittent",
            "prob_pers_ml": 0.20,
            "prob_high_ml": 0.20,
            "pred_p50_mmscfd": 0.25,
        }
    )
    assert assign_advisory_tier(reliability_row) == "Reliability review"


def test_load_config_reads_yaml() -> None:
    cfg = load_config()
    assert cfg.seed == 42
    assert cfg.horizons == [1, 2]
    assert cfg.holdout_years == [2023, 2024, 2025]

"""Unit tests for the recovery-shortlist and Top-K capture backtests."""

from __future__ import annotations

import pandas as pd
import pytest

from flaresight.evaluation.backtest import (
    cluster_bootstrap_capture_diff_ci,
    equal_length_comparison,
    recovery_backtest,
    simple_payback_years,
)


@pytest.fixture
def pred() -> pd.DataFrame:
    rows = [
        # id, year, last, target, p50, prob_pers, km
        ("a", 2023, 1.0, 2.0, 1.5, 0.9, 1.0),
        ("b", 2023, 3.0, 0.2, 0.8, 0.8, 9.0),
        ("c", 2023, 0.1, 0.8, 0.1, 0.2, 2.0),
        ("a", 2024, 2.0, 1.0, 1.2, 0.9, 1.0),
        ("b", 2024, 0.2, 0.1, 0.1, 0.1, 9.0),
        ("c", 2024, 0.8, 0.9, 0.7, 0.4, 2.0),
    ]
    df = pd.DataFrame(
        rows,
        columns=[
            "flare_id", "target_year", "mmscfd_t", "target_mmscfd",
            "pred_p50_mmscfd", "prob_pers_ml", "dist_to_gas_pipe_km",
        ],
    )
    df["upstream_class"] = "oil"
    df["regime"] = "persistent"
    df["prob_high_ml"] = 0.0
    df["target_ge_05_mmscfd"] = (df["target_mmscfd"] >= 0.5).astype(int)
    df["target_persistent"] = 1
    return df


def test_recovery_backtest_splits_by_distance_and_pools_years(pred: pd.DataFrame) -> None:
    res = recovery_backtest(pred)
    assert res["2023"]["all"]["n_sites"] == 2
    assert res["2023"]["tie_in"]["realized_mmscfd"] == 2.0
    assert res["2023"]["on_site"]["realized_mmscfd"] == 0.2
    assert res["pooled"]["all"]["n_sites"] == 3
    assert res["pooled"]["all"]["forecast_p50_mmscfd"] == 3.5
    assert res["pooled"]["all"]["stayed_ge_05"] == 2


def test_capture_diff_matches_hand_calculation(pred: pd.DataFrame) -> None:
    res = cluster_bootstrap_capture_diff_ci(pred, "pred_p50_mmscfd", "mmscfd_t", k=1, n_boot=200)
    # 2023: model picks a (2.0/3.0), last year picks b (0.2/3.0). 2024: both pick a.
    assert res["observed_diff_pp"] == pytest.approx(30.0, abs=0.01)
    assert res["ci_95_low_pp"] <= res["observed_diff_pp"] <= res["ci_95_high_pp"]


def test_identical_scores_have_zero_gap(pred: pd.DataFrame) -> None:
    res = cluster_bootstrap_capture_diff_ci(pred, "mmscfd_t", "mmscfd_t", k=2, n_boot=50)
    assert res == {"observed_diff_pp": 0.0, "ci_95_low_pp": 0.0, "ci_95_high_pp": 0.0}


def test_simple_payback() -> None:
    assert simple_payback_years(0.5, 6.5, 4.924) == pytest.approx(4.0, abs=0.01)
    assert simple_payback_years(0.0, 6.5, 4.924) == float("inf")


def test_equal_length_comparison_matches_list_size_per_year(pred: pd.DataFrame) -> None:
    res = equal_length_comparison(pred, pred[pred["mmscfd_t"] >= 0.5], n_boot=50)
    # Recovery: a, b in 2023 and a in 2024. Last year: b, a in 2023 and a in 2024.
    assert res["recovery_tier"]["n_sites"] == res["last_year_same_length"]["n_sites"] == 3
    assert res["realized_gap_mmscfd"]["observed"] == 0.0


def test_audit_flag_overlaps_recovery_and_skips_gas_sites(pred: pd.DataFrame) -> None:
    pred.loc[pred["flare_id"] == "a", "prob_high_ml"] = 0.9
    pred.loc[pred["flare_id"] == "b", ["prob_high_ml", "upstream_class"]] = [0.9, "gas"]
    flags = recovery_backtest(pred)["2023"]["audit_flags"]
    assert flags == {"n_sites": 1, "also_recovery": 1, "stayed_ge_05": 1}

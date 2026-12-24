"""Publication-ready diagnostic figures for FlareSight v3 (300 DPI)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_v3_summary(res_h1: Dict, res_h2: Dict, figures_dir: Path | str) -> Path:
    """Render side-by-side Pinball Loss (h=1 vs h=2) and Volume Captured@20 figure."""
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "v3_pinball_and_captured_comparison.png"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    labels = [
        "h=1 Overall\n(incl. zeros)",
        "h=1 Active\nTarget > 0",
        "h=2 Overall\n(lag-realistic)",
        "h=2 Active\nTarget > 0",
    ]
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
    ax1.bar(x + w / 2, ml_g, w, label="FlareSight v3 LightGBM", color="#1B365D")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylabel("Mean Pinball Loss (log1p MMSCFD)  ↓ Lower is Better")
    ax1.set_title("A. Zero-Leakage Expanding-Window Pinball Loss", fontsize=10, fontweight="bold")
    ax1.legend(fontsize=8)
    ax1.grid(axis="y", alpha=0.25)

    yrs = ["2023", "2024", "2025"]
    cap_vol = [
        res_h1["task_b_unique_site_topk_by_year"]["Baseline_LastYear_Volume_t"]["top_20"]["by_year"][y]["volume_captured_pct_at_20"]
        for y in yrs
    ]
    cap_ml = [
        res_h1["task_b_unique_site_topk_by_year"]["ML_GlobalPooled_LightGBM_ProbGe05"]["top_20"]["by_year"][y]["volume_captured_pct_at_20"]
        for y in yrs
    ]
    x2 = np.arange(len(yrs))
    ax2.bar(x2 - w / 2, cap_vol, w, label="Last-Yr Volume Rank", color="#94A3B8")
    ax2.bar(x2 + w / 2, cap_ml, w, label="FlareSight v3 Prob(≥0.5) Rank", color="#0F766E")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([f"Target {y}\n(unique Top-20)" for y in yrs], fontsize=9)
    ax2.set_ylabel("Share of Actual Annual Volume Captured (%)  ↑ Higher")
    ax2.set_title("B. Per-Year Unique-Site Volume Captured@20 (h=1)", fontsize=10, fontweight="bold")
    ax2.legend(fontsize=8)
    ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path

"""Post-prediction advisory engineering triage (Revisi 6 Appendix 1).

Strictly advisory / decision-support only — never automated process control.
Annual satellite totals cannot prove breaches of the 2 MMSCFD oil or 3% gas-field
caps under Permen ESDM 17/2021 Article 5.
"""

from __future__ import annotations

import pandas as pd


def assign_advisory_tier(
    row: pd.Series,
    persistent_prob_threshold: float = 0.50,
    high_vol_prob_threshold: float = 0.50,
    high_vol_mmscfd_threshold: float = 0.50,
) -> str:
    """Assign one advisory tier in priority order (Revisi 6 Appendix 1).

    1. Gas recovery: prob_pers_ml > 0.50 and pred_p50_mmscfd >= 0.50 MMSCFD
    2. DG Migas pre-screen: other oil sites with prob_high_ml > 0.50
       (gas/mixed sites are NOT pre-screened against the 2 MMSCFD oil-field cap)
    3. Reliability review: other historically intermittent oil sites
    4. Monitor: all remaining sites
    """
    upstream_class = str(row.get("upstream_class", "")).strip().lower()
    regime = str(row.get("regime", "")).strip().lower()
    prob_pers = float(row.get("prob_pers_ml", 0.0))
    prob_high = float(row.get("prob_high_ml", 0.0))
    pred_p50 = float(row.get("pred_p50_mmscfd", 0.0))

    if prob_pers > persistent_prob_threshold and pred_p50 >= high_vol_mmscfd_threshold:
        return "Gas recovery"
    if upstream_class == "oil" and prob_high > high_vol_prob_threshold:
        return "DG Migas pre-screen"
    if upstream_class == "oil" and regime == "intermittent":
        return "Reliability review"
    return "Monitor"

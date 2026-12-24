"""Evaluation metrics, cluster-bootstrap CIs, advisory triage, and plots."""

from .metrics import (
    cluster_bootstrap_delta_ci,
    cluster_bootstrap_prauc_diff_ci,
    eval_clf,
    eval_quantile,
    eval_unique_site_topk_by_year,
    pinball_loss,
    pinball_loss_vec,
)
from .plots import plot_v3_summary
from .triage import assign_advisory_tier

__all__ = [
    "assign_advisory_tier",
    "cluster_bootstrap_delta_ci",
    "cluster_bootstrap_prauc_diff_ci",
    "eval_clf",
    "eval_quantile",
    "eval_unique_site_topk_by_year",
    "pinball_loss",
    "pinball_loss_vec",
    "plot_v3_summary",
]

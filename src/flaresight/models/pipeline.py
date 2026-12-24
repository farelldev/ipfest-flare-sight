"""FlareSight v3 zero-leakage expanding-window per-origin-year experiment pipeline."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from flaresight.config import ExperimentConfig
from flaresight.data.loader import assign_basin, load_catalog_raw
from flaresight.evaluation.metrics import (
    cluster_bootstrap_delta_ci,
    cluster_bootstrap_prauc_diff_ci,
    eval_clf,
    eval_quantile,
    eval_unique_site_topk_by_year,
    pinball_loss_vec,
)
from flaresight.evaluation.plots import plot_v3_summary
from flaresight.features.panel import FEATURE_COLS, build_causal_panel
from flaresight.models.trainer import (
    fit_clf_tuned,
    fit_quantile_tuned,
    get_model_backend_name,
    save_fold_models,
)
from flaresight.utils.logging import get_logger

warnings.filterwarnings("ignore")

PREDICTION_OUTPUT_COLS = [
    "flare_id",
    "year",
    "target_year",
    "lat",
    "lon",
    "basin",
    "upstream_class",
    "regime",
    "mmscfd_t",
    "target_mmscfd",
    "target_persistent",
    "target_ge_05_mmscfd",
    "pred_p10_mmscfd",
    "pred_p50_mmscfd",
    "pred_p90_mmscfd",
    "prob_pers_ml",
    "prob_high_ml",
]

PIPELINE_DESCRIPTION = (
    "FlareSight v3 (100% zero-leakage expanding-window per origin_year; "
    "target_year <= origin_year enforced by assert)"
)


def run_expanding_origin_experiment(
    df_proc: pd.DataFrame,
    horizon: int,
    out_dir: Path,
    cfg: ExperimentConfig | None = None,
    models_dir: Path | None = None,
    save_models: bool = False,
) -> Dict:
    """Run expanding-window per-origin-year backtest for horizon h in {1, 2}."""
    cfg = cfg or ExperimentConfig()
    logger = get_logger("flaresight.pipeline")

    panel = build_causal_panel(df_proc, horizon=horizon)
    all_parts: List[pd.DataFrame] = []
    audit_folds: List[Dict] = []

    for ty in cfg.holdout_years:
        origin_year = ty - horizon
        logger.info(
            "h=%d | Predicting target_year=%d from origin_year=%d | Training strictly on target_year <= %d",
            horizon,
            ty,
            origin_year,
            origin_year,
        )

        tr_g = panel[panel["target_year"] <= origin_year].copy()
        tr_i = tr_g[tr_g["is_idn"]].copy()
        ho = panel[(panel["is_idn"]) & (panel["target_year"] == ty)].copy()

        # Hard runtime assertion: ZERO future leakage possible
        assert int(tr_g["target_year"].max()) <= origin_year, "LEAKAGE DETECTED!"
        assert int(ho["year"].max()) == origin_year, "ORIGIN MISMATCH!"

        # Tune & fit global pooled models strictly on target_year <= origin_year
        m_g10, n10 = fit_quantile_tuned(tr_g, 0.10, val_year=origin_year, model_cfg=cfg.model, seed=cfg.seed)
        m_g50, n50 = fit_quantile_tuned(tr_g, 0.50, val_year=origin_year, model_cfg=cfg.model, seed=cfg.seed)
        m_g90, n90 = fit_quantile_tuned(tr_g, 0.90, val_year=origin_year, model_cfg=cfg.model, seed=cfg.seed)
        m_cp, ncp = fit_clf_tuned(tr_g, "target_persistent", val_year=origin_year, model_cfg=cfg.model, seed=cfg.seed)
        m_ch, nch = fit_clf_tuned(tr_g, "target_ge_05_mmscfd", val_year=origin_year, model_cfg=cfg.model, seed=cfg.seed)

        # Indonesia-only ablation strictly on target_year <= origin_year
        m_i10, _ = fit_quantile_tuned(tr_i, 0.10, val_year=origin_year, model_cfg=cfg.model, seed=cfg.seed)
        m_i50, _ = fit_quantile_tuned(tr_i, 0.50, val_year=origin_year, model_cfg=cfg.model, seed=cfg.seed)
        m_i90, _ = fit_quantile_tuned(tr_i, 0.90, val_year=origin_year, model_cfg=cfg.model, seed=cfg.seed)

        if save_models and models_dir is not None:
            saved_path = save_fold_models(
                {
                    "horizon": horizon,
                    "origin_year": origin_year,
                    "target_year": ty,
                    "feature_cols": FEATURE_COLS,
                    "global_q10": m_g10,
                    "global_q50": m_g50,
                    "global_q90": m_g90,
                    "clf_persistent": m_cp,
                    "clf_ge_05": m_ch,
                },
                models_dir=models_dir,
                horizon=horizon,
                target_year=ty,
            )
            logger.info("Saved serialized fold models to %s", saved_path)

        # Baseline residual intervals fitted strictly on tr_i (target_year <= origin_year)
        res_p = (tr_i["target_y"] - tr_i["y_t"]).to_numpy()
        q10_p, q90_p = np.quantile(res_p, [0.10, 0.90])
        res_r = (tr_i["target_y"] - tr_i["y_roll3_mean"]).to_numpy()
        q10_r, q90_r = np.quantile(res_r, [0.10, 0.90])

        reg_q = (
            tr_i.assign(res=tr_i["target_y"] - tr_i["y_t"])
            .groupby("regime_code")["res"]
            .agg(
                rq10=lambda s: float(np.quantile(s, 0.10)),
                rq90=lambda s: float(np.quantile(s, 0.90)),
            )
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

        audit_folds.append(
            {
                "target_year": ty,
                "origin_year": origin_year,
                "max_train_target_year": int(tr_g["target_year"].max()),
                "train_global_rows": int(len(tr_g)),
                "train_idn_rows": int(len(tr_i)),
                "holdout_idn_rows": int(len(ho)),
                "n_est": {"q10": n10, "q50": n50, "q90": n90, "clf_pers": ncp, "clf_ge05": nch},
            }
        )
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
            m_name: eval_quantile(
                y_ho[mask],
                hold[c1].to_numpy()[mask],
                hold[c2].to_numpy()[mask],
                hold[c3].to_numpy()[mask],
            )
            for m_name, (c1, c2, c3) in model_cols.items()
        }

    def pb_vec(c1: str, c2: str, c3: str) -> np.ndarray:
        p10, p50, p90 = hold[c1].to_numpy(), hold[c2].to_numpy(), hold[c3].to_numpy()
        p10c = np.maximum(0.0, np.minimum(p10, p50))
        p90c = np.maximum(p90, p50)
        p50c = np.maximum(0.0, p50)
        return (
            pinball_loss_vec(y_ho, p10c, 0.10)
            + pinball_loss_vec(y_ho, p50c, 0.50)
            + pinball_loss_vec(y_ho, p90c, 0.90)
        ) / 3.0

    l_ml = pb_vec("g10", "g50", "g90")
    l_glob = pb_vec("b_glob_p10", "b_glob_p50", "b_glob_p90")
    l_reg = pb_vec("b_reg_p10", "b_reg_p50", "b_reg_p90")
    l_idn = pb_vec("i10", "i50", "i90")
    act_mask = (hold["target_mmscfd"] > 0).to_numpy()

    boot_overall_vs_reg = cluster_bootstrap_delta_ci(
        hold["flare_id"].to_numpy(), l_ml, l_reg, n_boot=cfg.pinball_resamples, seed=cfg.seed
    )
    boot_overall_vs_glob = cluster_bootstrap_delta_ci(
        hold["flare_id"].to_numpy(), l_ml, l_glob, n_boot=cfg.pinball_resamples, seed=cfg.seed
    )
    boot_active_vs_reg = cluster_bootstrap_delta_ci(
        hold["flare_id"].to_numpy()[act_mask],
        l_ml[act_mask],
        l_reg[act_mask],
        n_boot=cfg.pinball_resamples,
        seed=cfg.seed,
    )
    boot_global_vs_idn = cluster_bootstrap_delta_ci(
        hold["flare_id"].to_numpy(), l_ml, l_idn, n_boot=cfg.pinball_resamples, seed=cfg.seed
    )

    y_pers = hold["target_persistent"].to_numpy()
    y_high = hold["target_ge_05_mmscfd"].to_numpy()

    task_a_metrics = {
        "Baseline_BinaryFlag_v1": eval_clf(y_pers, hold["base_flag_pers"].to_numpy(), is_prob=False),
        "Baseline_Continuous_DutyCycle_t": eval_clf(y_pers, hold["base_dc_t"].to_numpy(), is_prob=True),
        "Baseline_Continuous_MonthlyPers_t": eval_clf(y_pers, hold["base_mp_t"].to_numpy(), is_prob=True),
        "ML_GlobalPooled_LightGBM": eval_clf(y_pers, hold["prob_pers_ml"].to_numpy(), is_prob=True),
    }
    task_a_topk = {
        "Baseline_Continuous_DutyCycle_t": eval_unique_site_topk_by_year(
            hold, "base_dc_t", "target_persistent", cfg.top_k
        ),
        "ML_GlobalPooled_LightGBM": eval_unique_site_topk_by_year(
            hold, "prob_pers_ml", "target_persistent", cfg.top_k
        ),
    }
    boot_prauc_pers = cluster_bootstrap_prauc_diff_ci(
        hold["flare_id"].to_numpy(),
        y_pers,
        hold["prob_pers_ml"].to_numpy(),
        hold["base_dc_t"].to_numpy(),
        n_boot=cfg.prauc_resamples,
        seed=cfg.seed,
    )

    task_b_metrics = {
        "Baseline_LastYear_Volume_t": eval_clf(y_high, hold["base_vol_t"].to_numpy(), is_prob=False),
        "Baseline_3YrMean_Volume": eval_clf(y_high, hold["base_roll3_vol"].to_numpy(), is_prob=False),
        "ML_GlobalPooled_LightGBM": eval_clf(y_high, hold["prob_high_ml"].to_numpy(), is_prob=True),
    }
    task_b_topk = {
        "Baseline_LastYear_Volume_t": eval_unique_site_topk_by_year(
            hold, "base_vol_t", "target_ge_05_mmscfd", cfg.top_k
        ),
        "Baseline_3YrMean_Volume": eval_unique_site_topk_by_year(
            hold, "base_roll3_vol", "target_ge_05_mmscfd", cfg.top_k
        ),
        "ML_GlobalPooled_LightGBM_ProbGe05": eval_unique_site_topk_by_year(
            hold, "prob_high_ml", "target_ge_05_mmscfd", cfg.top_k
        ),
        "ML_GlobalPooled_LightGBM_P50": eval_unique_site_topk_by_year(
            hold, "pred_p50_mmscfd", "target_ge_05_mmscfd", cfg.top_k
        ),
    }
    boot_prauc_high = cluster_bootstrap_prauc_diff_ci(
        hold["flare_id"].to_numpy(),
        y_high,
        hold["prob_high_ml"].to_numpy(),
        hold["base_roll3_vol"].to_numpy(),
        n_boot=cfg.prauc_resamples,
        seed=cfg.seed,
    )

    hold["basin"] = [assign_basin(la, lo, cfg.basins) for la, lo in zip(hold["lat"], hold["lon"])]
    out_dir.mkdir(parents=True, exist_ok=True)
    hold[PREDICTION_OUTPUT_COLS].to_csv(out_dir / f"v3_holdout_predictions_h{horizon}.csv", index=False)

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


def run_full_v3_pipeline(
    catalog_csv: Path,
    reports_dir: Path,
    figures_dir: Path | None = None,
    models_dir: Path | None = None,
    cfg: ExperimentConfig | None = None,
    save_models: bool = False,
    generate_plots: bool = True,
) -> Dict:
    """Execute complete FlareSight v3 dual-horizon experiment and write reports."""
    cfg = cfg or ExperimentConfig()
    reports_dir.mkdir(parents=True, exist_ok=True)

    df_proc, load_audit = load_catalog_raw(catalog_csv)
    res_h1 = run_expanding_origin_experiment(
        df_proc,
        horizon=1,
        out_dir=reports_dir,
        cfg=cfg,
        models_dir=models_dir,
        save_models=save_models,
    )
    res_h2 = run_expanding_origin_experiment(
        df_proc,
        horizon=2,
        out_dir=reports_dir,
        cfg=cfg,
        models_dir=models_dir,
        save_models=save_models,
    )

    if generate_plots:
        plot_v3_summary(res_h1, res_h2, figures_dir or (reports_dir / "figures"))

    report = {
        "pipeline": PIPELINE_DESCRIPTION,
        "model_backend": get_model_backend_name(),
        "load_audit": load_audit,
        "horizon_1_results": res_h1,
        "horizon_2_zero_leakage_results": res_h2,
    }
    out_json = reports_dir / "v3_results_summary.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report

"""LightGBM (with HistGradientBoosting fallback) quantile & binary risk trainers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import pandas as pd

from flaresight.config import ModelConfig
from flaresight.features.panel import FEATURE_COLS

try:
    import lightgbm as lgb

    HAS_LGB = True
except ImportError:
    HAS_LGB = False
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor


def get_model_backend_name() -> str:
    """Return active gradient boosting backend name."""
    return "LightGBM" if HAS_LGB else "HistGradientBoosting"


def fit_quantile_tuned(
    train_df: pd.DataFrame,
    alpha: float,
    val_year: int,
    model_cfg: ModelConfig | None = None,
    seed: int = 42,
) -> Tuple[Any, int]:
    """Tune n_estimators on val_year strictly <= origin_year, then refit on all train_df."""
    cfg = model_cfg or ModelConfig()

    if HAS_LGB:
        lgb_params = {**cfg.lightgbm, "random_state": seed}
        tr = train_df[train_df["target_year"] < val_year]
        va = train_df[train_df["target_year"] == val_year]
        if len(tr) >= 500 and len(va) >= 100:
            m_cv = lgb.LGBMRegressor(
                objective="quantile",
                alpha=alpha,
                n_estimators=cfg.max_iter,
                **lgb_params,
            )
            m_cv.fit(
                tr[FEATURE_COLS],
                tr["target_y"].to_numpy(),
                eval_set=[(va[FEATURE_COLS], va["target_y"].to_numpy())],
                callbacks=[lgb.early_stopping(stopping_rounds=cfg.early_stopping_rounds, verbose=False)],
            )
            n_est = max(cfg.min_n_estimators, int(m_cv.best_iteration_ or cfg.default_quantile_n_estimators))
        else:
            n_est = cfg.default_quantile_n_estimators

        model = lgb.LGBMRegressor(
            objective="quantile",
            alpha=alpha,
            n_estimators=n_est,
            **lgb_params,
        )
    else:
        fb = cfg.fallback_hgb
        n_est = int(fb["quantile_max_iter"])
        model = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=alpha,
            max_iter=n_est,
            learning_rate=float(fb["learning_rate"]),
            max_leaf_nodes=int(fb["max_leaf_nodes"]),
            min_samples_leaf=int(fb["min_samples_leaf"]),
            random_state=seed,
        )

    model.fit(train_df[FEATURE_COLS], train_df["target_y"].to_numpy())
    return model, n_est


def fit_clf_tuned(
    train_df: pd.DataFrame,
    target_col: str,
    val_year: int,
    model_cfg: ModelConfig | None = None,
    seed: int = 42,
) -> Tuple[Any, int]:
    """Tune binary risk classifier on val_year strictly <= origin_year, then refit."""
    cfg = model_cfg or ModelConfig()

    if HAS_LGB:
        lgb_params = {**cfg.lightgbm, "random_state": seed}
        tr = train_df[train_df["target_year"] < val_year]
        va = train_df[train_df["target_year"] == val_year]
        if len(tr) >= 500 and len(va) >= 100 and va[target_col].nunique() >= 2:
            m_cv = lgb.LGBMClassifier(
                objective="binary",
                n_estimators=cfg.max_iter,
                **lgb_params,
            )
            m_cv.fit(
                tr[FEATURE_COLS],
                tr[target_col].to_numpy(),
                eval_set=[(va[FEATURE_COLS], va[target_col].to_numpy())],
                callbacks=[lgb.early_stopping(stopping_rounds=cfg.early_stopping_rounds, verbose=False)],
            )
            n_est = max(cfg.min_n_estimators, int(m_cv.best_iteration_ or cfg.default_clf_n_estimators))
        else:
            n_est = cfg.default_clf_n_estimators

        model = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=n_est,
            **lgb_params,
        )
    else:
        fb = cfg.fallback_hgb
        n_est = int(fb["clf_max_iter"])
        model = HistGradientBoostingClassifier(
            max_iter=n_est,
            learning_rate=float(fb["learning_rate"]),
            max_leaf_nodes=int(fb["max_leaf_nodes"]),
            min_samples_leaf=int(fb["min_samples_leaf"]),
            random_state=seed,
        )

    model.fit(train_df[FEATURE_COLS], train_df[target_col].to_numpy())
    return model, n_est


def save_fold_models(models_bundle: Dict[str, Any], models_dir: Path, horizon: int, target_year: int) -> Path:
    """Serialize trained fold models with joblib for reproducibility or downstream inference."""
    models_dir.mkdir(parents=True, exist_ok=True)
    out_path = models_dir / f"flaresight_v3_h{horizon}_target{target_year}.joblib"
    joblib.dump(models_bundle, out_path, compress=3)
    return out_path

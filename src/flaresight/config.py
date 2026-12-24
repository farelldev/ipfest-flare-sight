"""Configuration loading and domain constants for FlareSight v3."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import yaml

BCM_TO_MMSCFD: float = 35.3147 * 1000.0 / 365.0

DEFAULT_MVP_BASINS: Dict[str, Tuple[float, float, float, float]] = {
    "Sumatra": (-6.0, 5.8, 95.0, 106.5),
    "East_Kalimantan": (-2.5, 4.5, 115.0, 119.5),
}

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "config.yaml"


@dataclass(frozen=True)
class PathsConfig:
    raw_catalog: Path = Path("data/raw/annual_flare_site_records.csv")
    interim_dir: Path = Path("data/interim")
    processed_dir: Path = Path("data/processed")
    models_dir: Path = Path("models")
    reports_dir: Path = Path("reports")
    figures_dir: Path = Path("reports/figures")


@dataclass(frozen=True)
class ModelConfig:
    max_iter: int = 600
    early_stopping_rounds: int = 40
    min_n_estimators: int = 50
    default_quantile_n_estimators: int = 200
    default_clf_n_estimators: int = 180
    lightgbm: Dict = field(
        default_factory=lambda: {
            "learning_rate": 0.04,
            "num_leaves": 31,
            "min_child_samples": 40,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "n_jobs": -1,
            "verbose": -1,
        }
    )
    fallback_hgb: Dict = field(
        default_factory=lambda: {
            "quantile_max_iter": 220,
            "clf_max_iter": 200,
            "learning_rate": 0.05,
            "max_leaf_nodes": 31,
            "min_samples_leaf": 40,
        }
    )


@dataclass(frozen=True)
class ExperimentConfig:
    seed: int = 42
    horizons: List[int] = field(default_factory=lambda: [1, 2])
    holdout_years: List[int] = field(default_factory=lambda: [2023, 2024, 2025])
    quantiles: List[float] = field(default_factory=lambda: [0.10, 0.50, 0.90])
    top_k: List[int] = field(default_factory=lambda: [20, 40])
    pinball_resamples: int = 1000
    prauc_resamples: int = 500
    basins: Dict[str, Tuple[float, float, float, float]] = field(
        default_factory=lambda: dict(DEFAULT_MVP_BASINS)
    )
    paths: PathsConfig = field(default_factory=PathsConfig)
    model: ModelConfig = field(default_factory=ModelConfig)


def load_config(config_path: Path | str | None = None) -> ExperimentConfig:
    """Load experiment configuration from YAML, falling back to defaults."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not path.exists():
        return ExperimentConfig()

    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    proj = raw.get("project", {})
    paths_raw = raw.get("paths", {})
    exp = raw.get("experiment", {})
    boot = exp.get("bootstrap", {})
    mod = raw.get("model", {})
    basins_raw = raw.get("basins", DEFAULT_MVP_BASINS)

    basins = {k: tuple(float(v) for v in coords) for k, coords in basins_raw.items()}

    paths = PathsConfig(
        raw_catalog=Path(paths_raw.get("raw_catalog", PathsConfig.raw_catalog)),
        interim_dir=Path(paths_raw.get("interim_dir", PathsConfig.interim_dir)),
        processed_dir=Path(paths_raw.get("processed_dir", PathsConfig.processed_dir)),
        models_dir=Path(paths_raw.get("models_dir", PathsConfig.models_dir)),
        reports_dir=Path(paths_raw.get("reports_dir", PathsConfig.reports_dir)),
        figures_dir=Path(paths_raw.get("figures_dir", PathsConfig.figures_dir)),
    )

    model_defaults = ModelConfig()
    model = ModelConfig(
        max_iter=int(mod.get("max_iter", model_defaults.max_iter)),
        early_stopping_rounds=int(mod.get("early_stopping_rounds", model_defaults.early_stopping_rounds)),
        min_n_estimators=int(mod.get("min_n_estimators", model_defaults.min_n_estimators)),
        default_quantile_n_estimators=int(
            mod.get("default_quantile_n_estimators", model_defaults.default_quantile_n_estimators)
        ),
        default_clf_n_estimators=int(
            mod.get("default_clf_n_estimators", model_defaults.default_clf_n_estimators)
        ),
        lightgbm={**model_defaults.lightgbm, **mod.get("lightgbm", {})},
        fallback_hgb={**model_defaults.fallback_hgb, **mod.get("fallback_hgb", {})},
    )

    return ExperimentConfig(
        seed=int(proj.get("seed", 42)),
        horizons=[int(h) for h in exp.get("horizons", [1, 2])],
        holdout_years=[int(y) for y in exp.get("holdout_years", [2023, 2024, 2025])],
        quantiles=[float(q) for q in exp.get("quantiles", [0.10, 0.50, 0.90])],
        top_k=[int(k) for k in exp.get("top_k", [20, 40])],
        pinball_resamples=int(boot.get("pinball_resamples", 1000)),
        prauc_resamples=int(boot.get("prauc_resamples", 500)),
        basins=basins,
        paths=paths,
        model=model,
    )

# FlareSight v3 — Multi-Year Satellite ML for Upstream Gas Recovery & Audit Screening

**Competition Context:** Hackathon IPFEST 2027 — Chamber 3 (*Low-Carbon Petroleum Operations & Intelligent Emissions Management*).

> **Advisory-Only Notice:** FlareSight is strictly a **decision-support / screening** model, never automated process or valve control. Annual satellite volume estimates cannot prove breaches of the 2 MMSCFD oil-field or 3% gas-field routine flaring caps under Permen ESDM 17/2021 Article 5.

## Overview

FlareSight forecasts upstream flare persistence and annual volume uncertainty bands (`P10`, `P50`, `P90`) across two horizons (`h=1` no-lag reference and `h=2` lag-realistic two-year forecast) using the open Zenodo MYC25Q4 annual VIIRS Nightfire upstream flaring panel (2012–2025; Zhizhin et al., 2026, `doi:10.5281/zenodo.23091822`).

### Key Methodological Safeguards (`v3` / `Revisi 6`)
- **Zero-Leakage Expanding-Window Retraining:** For every holdout `target_year` in `[2023, 2024, 2025]` and horizon `h` in `{1, 2}`, all training rows, validation early-stopping rows, baseline residual intervals, and size-stratum thresholds strictly satisfy `train_target_year <= origin_year` (enforced via runtime `assert`).
- **Causal Cohort Eligibility:** Sites enter the cohort at origin year `t` only if detected on or before `t` (`cum_det_up_to_t > 0`); unprocessed rows (`n_clear == 0`) are excluded without peeking at future years.
- **Native Missingness:** Missing lags and zero-clear-sky observations remain native `NaN` (never zero-filled).
- **Audited Benchmarks:** Evaluates against regime-interval last-year persistence, 3-year rolling mean, continuous duty-cycle/monthly-persistence baselines, Indonesia-only ablation, per-year unique-site Top-20 / Top-40 precision & volume captured, active-only (`target > 0`) vs. all-sites strata, and site-clustered bootstrap 95% confidence intervals.

## Verified Holdout Results (Indonesia, 2023–2025)

| Horizon | Holdout Rows | Model Mean Pinball Loss (vs. Regime Last-Yr) | Active-Only Pinball Loss | P10–P90 PICP | Persistent PR-AUC | `>=0.5 MMSCFD` PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| **`h=1`** (no-lag ref) | `1,129` | **`0.02763`** (`−12.2%`, 95% CI `−16.1%` to `−7.4%`) | **`0.0363`** (`−8.5%`) | **`79.5%`** | **`0.852`** | **`0.775`** |
| **`h=2`** (lag-realistic) | `1,118` | **`0.03311`** (`−12.2%` vs. regime / `−11.0%` vs. 3-yr mean) | **`0.0429`** (`−8.9%`) | **`81.2%`** | **`0.798`** | **`0.689`** |

## Project Structure

```text
ipfest-flare-sight/
├── config/
│   └── config.yaml                     # Hyperparameters, paths, horizons, basin bounds
├── data/
│   ├── raw/                            # Place annual_flare_site_records.csv here (gitignored)
│   ├── interim/                        # Intermediate artifacts (gitignored)
│   └── processed/                      # Optional advisory-tiered exports (gitignored)
├── models/                             # Optional serialized LightGBM fold bundles (.joblib)
├── reports/
│   ├── v3_results_summary.json         # Verified dual-horizon metrics & 95% CIs
│   ├── v3_holdout_predictions_h1.csv   # Indonesia 2023–2025 holdout predictions (h=1)
│   ├── v3_holdout_predictions_h2.csv   # Indonesia 2023–2025 holdout predictions (h=2)
│   └── figures/
│       └── v3_pinball_and_captured_comparison.png
├── scripts/
│   ├── train.py                        # Run full expanding-window training & evaluation
│   └── evaluate.py                     # Print summary metrics, advisory tiers, & replot
├── src/flaresight/
│   ├── config.py                       # YAML config loader & constants
│   ├── data/loader.py                  # Zenodo MYC25Q4 loader & basin mapper
│   ├── features/panel.py               # 37 causal panel features (native NaN)
│   ├── models/trainer.py               # Tuned LightGBM quantile & binary trainers
│   ├── models/pipeline.py              # Zero-leakage expanding-window experiment runner
│   ├── evaluation/metrics.py           # Pinball, PICP, Top-K, & cluster-bootstrap CIs
│   ├── evaluation/triage.py            # 4-tier advisory post-prediction screening
│   ├── evaluation/plots.py             # 300 DPI comparison figure generator
│   └── utils/logging.py                # Structured stderr logger
├── tests/                              # Unit tests (pytest)
├── Makefile                            # Common workflow shortcuts
└── pyproject.toml                      # Dependencies & package metadata
```

## Quickstart

1. **Setup virtual environment and install package:**
   ```bash
   make setup
   ```
2. **Ensure dataset is placed at `data/raw/annual_flare_site_records.csv`** (download from Zenodo MYC25Q4: `https://zenodo.org/records/23091822`).
3. **Run the zero-leakage expanding-window pipeline (`h=1` and `h=2`):**
   ```bash
   make train
   ```
   *(Use `make train-save` to also persist fold models into `models/`.)*
4. **Inspect metrics, advisory tier counts, and regenerate figures:**
   ```bash
   make evaluate
   ```
5. **Run unit tests:**
   ```bash
   make test
   ```

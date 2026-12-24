#!/usr/bin/env python3
"""
FlareSight — Strictly <=2022 Exploratory Data Analysis (EDA) Pipeline
IPFEST 2027 Hackathon (Chamber 3: Low-Carbon Petroleum Operations & Intelligent Emissions Management)

Design Guarantees (Aligned with Abstract Revisi 4):
  1. ZERO HOLDOUT LEAKAGE: Hard temporal guard drops any record after 2022-12-31
     so 2023-2025 (including NOAA-21 launch) remains strictly untouched.
  2. LOCAL SOLAR-TIME DATING: Computes local solar date (UTC + lon/15 h) so
     WIB, WITA, and WIT nighttime overpasses never split across UTC midnight.
  3. OVERPASS NORMALIZATION: Normalizes radiant heat (RH) per clear-sky overpass
     and tracks S-NPP (2012+) vs. NOAA-20 (2018+) constellation exposure shift.
  4. TARGET NORMALIZATION PREP: Computes <=2022 training-only log(1 + RH) and
     per-site scaling statistics, plus small-vs-large site stratification.
  5. MONSOON SENSITIVITY (MCAR vs. MNAR): Compares Indonesian wet-season
     (Nov-Mar) vs. dry-season (May-Sep) detection duty cycles & RH quantiles.

Usage Examples:
  # Mode 1: Real daily VNF v4/v3 ezCSV directory (recommended once EOG access is ready)
  python3 flaresight_eda_le2022.py --vnf-dir ./data_vnf --out-dir ./eda_output

  # Mode 2: Immediate public Zenodo/World Bank Indonesia site catalog (<=2022 only)
  python3 flaresight_eda_le2022.py --catalog-csv ./annual_flare_site_records.csv --out-dir ./eda_output

  # Mode 3: Optional OGIM upstream asset & pipeline proximity enrichment
  python3 flaresight_eda_le2022.py --vnf-dir ./data_vnf --ogim-path ./OGIM_v3.gpkg --out-dir ./eda_output

  # Mode 4: Print ready-to-run NASA LAADS DAAC site-point cloud-mask sampling template
  python3 flaresight_eda_le2022.py --print-cloud-mask-template

  # Smoke test (synthetic data ONLY to verify your Python environment — never cite in abstract!)
  python3 flaresight_eda_le2022.py --demo-self-test --out-dir ./eda_smoke_test
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN

# Headless-safe matplotlib backend
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# =============================================================================
# CONSTANTS & PHYSICAL BOUNDS (INDONESIA UPSTREAM FLARING)
# =============================================================================
CUTOFF_DATE = pd.Timestamp("2022-12-31 23:59:59", tz="UTC")
EARTH_RADIUS_KM = 6371.0088

# Indonesia bounding box (generous maritime EEZ / offshore coverage)
IDN_LAT_MIN, IDN_LAT_MAX = -11.5, 6.5
IDN_LON_MIN, IDN_LON_MAX = 94.5, 141.5

# Gas flare physical temperature filter (Elvidge et al., 2016; NOAA/EOG VNF)
FLARE_TEMP_MIN_K = 1400.0
FLARE_TEMP_MAX_K = 2600.0

# High-density MVP basins (Sumatra & East Kalimantan — Revisi 4 MVP Scope)
MVP_BASINS = {
    "Sumatra": (-6.0, 5.8, 95.0, 106.5),
    "East_Kalimantan": (-2.5, 4.5, 115.0, 119.5),
}

# Indonesian monsoon months (wet: NDJFM; dry: MJJAS)
WET_MONTHS = {11, 12, 1, 2, 3}
DRY_MONTHS = {5, 6, 7, 8, 9}


# =============================================================================
# COLUMN HARMONIZATION (HANDLES VNF v3 & VNF v4 ezCSV SCHEMAS)
# =============================================================================
COL_ALIASES = {
    "lat": ["Lat_GMTCO", "lat", "Lat", "latitude", "Latitude", "LAT"],
    "lon": ["Lon_GMTCO", "lon", "Lon", "longitude", "Longitude", "LON"],
    "timestamp": ["Date_Mscan", "Date_Proc", "date_mscan", "timestamp", "datetime", "Date_UTC", "date"],
    "temp_k": ["Temp_BB", "temp_bb", "Temp_Bkg", "T_flare", "temp_k"],
    "rh_mw": ["RH", "rh", "RH_corr", "RH_v4", "Radiant_Heat", "radiant_heat_mw"],
    "area_m2": ["Area_BB", "area_bb", "Source_Area", "area_m2"],
    "sat": ["Sat", "sat", "Satellite", "satellite", "Platform"],
    "cloud": ["Cloud_Mask", "cloud_mask", "QF_Cloud", "Clear_Sky", "qf_cloud"],
    "qf": ["QF_Detect", "qf_detect", "QF_Fit", "qf_fit"],
}


def resolve_column(df: pd.DataFrame, canonical: str) -> Optional[str]:
    for cand in COL_ALIASES.get(canonical, []):
        if cand in df.columns:
            return cand
    lower_map = {c.lower(): c for c in df.columns}
    for cand in COL_ALIASES.get(canonical, []):
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def standardize_satellite_name(val: object) -> str:
    s = str(val).strip().upper()
    if any(k in s for k in ["NPP", "SNPP", "SUOMI", "SVDNB", "VNP"]):
        return "S-NPP"
    if any(k in s for k in ["N20", "NOAA20", "NOAA-20", "J01", "JPSS1", "VJ1"]):
        return "NOAA-20"
    if any(k in s for k in ["N21", "NOAA21", "NOAA-21", "J02", "JPSS2", "VJ2"]):
        return "NOAA-21"
    return s if s and s != "NAN" else "UNKNOWN"


def assign_basin(lat: float, lon: float) -> str:
    for name, (la0, la1, lo0, lo1) in MVP_BASINS.items():
        if la0 <= lat <= la1 and lo0 <= lon <= lo1:
            return name
    return "Other_Indonesia"


# =============================================================================
# CORE LOADING & STRICT <=2022 GUARD
# =============================================================================
def load_vnf_directory(vnf_dir: Path) -> Tuple[pd.DataFrame, Dict[str, int]]:
    patterns = ["*.csv", "*.csv.gz", "**/*.csv", "**/*.csv.gz"]
    files = sorted({p for pat in patterns for p in glob.glob(str(vnf_dir / pat), recursive=True)})
    if not files:
        raise FileNotFoundError(
            f"No VNF CSV/CSV.GZ files found in {vnf_dir}. "
            "Download VNF v4 ezCSV files from https://eogdata.mines.edu/products/vnf/ first."
        )

    frames: List[pd.DataFrame] = []
    audit = {
        "files_read": 0,
        "raw_rows": 0,
        "dropped_holdout_gt2022": 0,
        "dropped_outside_indonesia": 0,
        "dropped_non_flare_temp": 0,
        "dropped_invalid_rh": 0,
    }

    for fp in files:
        try:
            raw = pd.read_csv(fp, low_memory=False)
        except Exception as exc:
            print(f"[WARN] Skipping unreadable file {fp}: {exc}", file=sys.stderr)
            continue

        audit["files_read"] += 1
        audit["raw_rows"] += len(raw)

        c_lat = resolve_column(raw, "lat")
        c_lon = resolve_column(raw, "lon")
        c_ts = resolve_column(raw, "timestamp")
        c_rh = resolve_column(raw, "rh_mw")
        c_temp = resolve_column(raw, "temp_k")
        c_area = resolve_column(raw, "area_m2")
        c_sat = resolve_column(raw, "sat")
        c_cld = resolve_column(raw, "cloud")

        if not all([c_lat, c_lon, c_ts, c_rh]):
            print(f"[WARN] Missing required columns in {fp} (found: {list(raw.columns)[:10]})", file=sys.stderr)
            continue

        sub = pd.DataFrame({
            "lat": pd.to_numeric(raw[c_lat], errors="coerce"),
            "lon": pd.to_numeric(raw[c_lon], errors="coerce"),
            "timestamp_utc": pd.to_datetime(raw[c_ts], errors="coerce", utc=True),
            "rh_mw": pd.to_numeric(raw[c_rh], errors="coerce"),
            "temp_k": pd.to_numeric(raw[c_temp], errors="coerce") if c_temp else np.nan,
            "area_m2": pd.to_numeric(raw[c_area], errors="coerce") if c_area else np.nan,
            "satellite": raw[c_sat].map(standardize_satellite_name) if c_sat else "UNKNOWN",
            "cloud_flag": pd.to_numeric(raw[c_cld], errors="coerce") if c_cld else np.nan,
        })

        # 1) HARD TEMPORAL GUARD: <= 2022-12-31 ONLY (zero leakage into 2023-2025 holdout!)
        valid_ts = sub["timestamp_utc"].notna()
        le2022 = valid_ts & (sub["timestamp_utc"] <= CUTOFF_DATE)
        audit["dropped_holdout_gt2022"] += int((valid_ts & ~le2022).sum())
        sub = sub[le2022]

        # 2) Indonesia spatial filter
        in_idn = (
            sub["lat"].between(IDN_LAT_MIN, IDN_LAT_MAX)
            & sub["lon"].between(IDN_LON_MIN, IDN_LON_MAX)
        )
        audit["dropped_outside_indonesia"] += int((~in_idn).sum())
        sub = sub[in_idn]

        # 3) Gas flare temperature filter (remove biomass / low-temp fires)
        if c_temp is not None:
            is_flare_t = sub["temp_k"].between(FLARE_TEMP_MIN_K, FLARE_TEMP_MAX_K)
            audit["dropped_non_flare_temp"] += int((~is_flare_t).sum())
            sub = sub[is_flare_t]

        # 4) Positive radiant heat
        valid_rh = sub["rh_mw"].notna() & (sub["rh_mw"] > 0)
        audit["dropped_invalid_rh"] += int((~valid_rh).sum())
        sub = sub[valid_rh]

        if not sub.empty:
            frames.append(sub)

    if not frames:
        raise ValueError("No valid Indonesia <=2022 flare detections remained after filtering.")

    df = pd.concat(frames, ignore_index=True)

    # Local solar-time dating: UTC + lon/15 hours -> shift by -12h so each night maps to one solar night date
    solar_offset = pd.to_timedelta(df["lon"] / 15.0, unit="h")
    df["local_solar_dt"] = df["timestamp_utc"].dt.tz_localize(None) + solar_offset
    df["solar_night_date"] = (df["local_solar_dt"] - pd.Timedelta(hours=12)).dt.floor("D")
    df["year"] = df["solar_night_date"].dt.year
    df["month"] = df["solar_night_date"].dt.month
    df["season"] = np.where(
        df["month"].isin(WET_MONTHS),
        "Wet_Monsoon_NDJFM",
        np.where(df["month"].isin(DRY_MONTHS), "Dry_MJJAS", "Transition_AO"),
    )
    return df, audit


# =============================================================================
# PERSISTENT SITE CLUSTERING (HAVERSINE DBSCAN) & NORMALIZATION
# =============================================================================
def cluster_persistent_sites(
    df: pd.DataFrame, eps_km: float = 1.0, min_detections: int = 10
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    coords_rad = np.radians(df[["lat", "lon"]].to_numpy())
    eps_rad = eps_km / EARTH_RADIUS_KM

    model = DBSCAN(eps=eps_rad, min_samples=min_detections, metric="haversine", algorithm="ball_tree")
    df = df.copy()
    df["cluster_id"] = model.fit_predict(coords_rad)
    persistent = df[df["cluster_id"] >= 0].copy()

    if persistent.empty:
        raise ValueError("DBSCAN found 0 persistent clusters. Lower --min-detections or check data span.")

    # Overpass-level aggregation (per site, solar night, satellite) -> prevents multi-pixel double count
    overpass = (
        persistent.groupby(["cluster_id", "solar_night_date", "satellite", "year", "month", "season"], as_index=False)
        .agg(
            rh_overpass_mw=("rh_mw", "sum"),
            temp_k_mean=("temp_k", "mean"),
            area_m2_sum=("area_m2", "sum"),
            n_pixels=("rh_mw", "size"),
            lat=("lat", "mean"),
            lon=("lon", "mean"),
        )
    )
    overpass["log1p_rh"] = np.log1p(overpass["rh_overpass_mw"])

    # Night-level normalized RH = mean RH per detected clear-sky overpass (eliminates 1->2->3 sat exposure shift)
    night_norm = (
        overpass.groupby(["cluster_id", "solar_night_date", "year", "month", "season"], as_index=False)
        .agg(
            rh_per_overpass_mw=("rh_overpass_mw", "mean"),
            rh_raw_night_sum_mw=("rh_overpass_mw", "sum"),
            n_sat_overpasses=("satellite", "nunique"),
            temp_k=("temp_k_mean", "mean"),
            area_m2=("area_m2_sum", "mean"),
        )
    )
    night_norm["log1p_rh_per_overpass"] = np.log1p(night_norm["rh_per_overpass_mw"])

    # Training-only (<=2022) site catalog & normalization stats
    total_span_nights = max(
        1, int((night_norm["solar_night_date"].max() - night_norm["solar_night_date"].min()).days) + 1
    )

    site_stats = (
        overpass.groupby("cluster_id", as_index=False)
        .agg(
            site_lat=("lat", "mean"),
            site_lon=("lon", "mean"),
            n_overpass_detections=("rh_overpass_mw", "size"),
            n_detected_nights=("solar_night_date", "nunique"),
            first_night=("solar_night_date", "min"),
            last_night=("solar_night_date", "max"),
            rh_mean_mw=("rh_overpass_mw", "mean"),
            rh_median_mw=("rh_overpass_mw", "median"),
            rh_p90_mw=("rh_overpass_mw", lambda s: float(np.percentile(s, 90))),
            log1p_rh_mean_le2022=("log1p_rh", "mean"),
            log1p_rh_std_le2022=("log1p_rh", "std"),
            temp_median_k=("temp_k_mean", "median"),
        )
    )
    site_stats["site_id"] = site_stats["cluster_id"].map(lambda c: f"IDN_FLARE_{int(c):04d}")
    site_stats["basin"] = [assign_basin(la, lo) for la, lo in zip(site_stats["site_lat"], site_stats["site_lon"])]
    site_stats["detection_duty_cycle"] = site_stats["n_detected_nights"] / float(total_span_nights)

    # Size stratum for stratified evaluation (Small vs Medium vs Large sites by <=2022 median RH)
    q33, q67 = np.percentile(site_stats["rh_median_mw"], [33.3, 66.7])
    site_stats["size_stratum"] = np.where(
        site_stats["rh_median_mw"] <= q33,
        "Small",
        np.where(site_stats["rh_median_mw"] <= q67, "Medium", "Large"),
    )

    return night_norm.merge(site_stats[["cluster_id", "site_id", "basin", "size_stratum"]], on="cluster_id", how="left"), site_stats


# =============================================================================
# OPTIONAL OGIM UPSTREAM ASSET & PIPELINE PROXIMITY ENRICHMENT
# =============================================================================
def enrich_with_ogim(site_stats: pd.DataFrame, ogim_path: Optional[Path]) -> pd.DataFrame:
    if ogim_path is None:
        site_stats["ogim_nearest_pipeline_km"] = np.nan
        site_stats["ogim_matched"] = False
        return site_stats

    try:
        import geopandas as gpd
    except ImportError:
        print("[WARN] geopandas not installed; skipping OGIM spatial join. Install via pip install geopandas.", file=sys.stderr)
        site_stats["ogim_nearest_pipeline_km"] = np.nan
        site_stats["ogim_matched"] = False
        return site_stats

    sites_gdf = gpd.GeoDataFrame(
        site_stats.copy(),
        geometry=gpd.points_from_xy(site_stats["site_lon"], site_stats["site_lat"]),
        crs="EPSG:4326",
    ).to_crs("EPSG:3857")

    # Try pipeline layer if GeoPackage; otherwise read default layer
    try:
        import fiona
        layers = fiona.listlayers(str(ogim_path))
        pipe_layer = next((l for l in layers if "pipeline" in l.lower()), layers[0])
        ogim_gdf = gpd.read_file(str(ogim_path), layer=pipe_layer)
    except Exception:
        ogim_gdf = gpd.read_file(str(ogim_path))

    if ogim_gdf.crs is None:
        ogim_gdf = ogim_gdf.set_crs("EPSG:4326")
    ogim_gdf = ogim_gdf.cx[IDN_LON_MIN:IDN_LON_MAX, IDN_LAT_MIN:IDN_LAT_MAX].to_crs("EPSG:3857")

    if ogim_gdf.empty:
        site_stats["ogim_nearest_pipeline_km"] = np.nan
        site_stats["ogim_matched"] = False
        return site_stats

    joined = gpd.sjoin_nearest(sites_gdf, ogim_gdf[["geometry"]], how="left", distance_col="dist_m")
    joined = joined[~joined.index.duplicated(keep="first")]
    site_stats = site_stats.copy()
    site_stats["ogim_nearest_pipeline_km"] = (joined["dist_m"].to_numpy() / 1000.0).round(2)
    site_stats["ogim_matched"] = site_stats["ogim_nearest_pipeline_km"] <= 10.0
    return site_stats


# =============================================================================
# MODE 2: PUBLIC ANNUAL SITE CATALOG (ZENODO EOG / WORLD BANK — <=2022)
# =============================================================================
def run_catalog_eda(catalog_csv: Path, out_dir: Path) -> Dict:
    df = pd.read_csv(catalog_csv, low_memory=False)
    lower = {c.lower(): c for c in df.columns}

    c_country = next(
        (
            lower[k]
            for k in [
                "country_iso",
                "iso3",
                "iso_code",
                "country_code",
                "country",
                "country_name",
                "iso",
                "nation",
            ]
            if k in lower
        ),
        None,
    )
    c_year = next((lower[k] for k in ["year", "yr"] if k in lower), None)
    c_vol = next(
        (
            lower[k]
            for k in ["bcm", "volume_bcm", "flared_bcm", "gas_flared_bcm", "bcm_2022", "volume"]
            if k in lower
        ),
        None,
    )
    c_id = next((lower[k] for k in ["flare_id", "site_id", "id"] if k in lower), None)
    c_lat = resolve_column(df, "lat")
    c_lon = resolve_column(df, "lon")

    if c_country is None:
        raise ValueError(f"Could not find country column in {catalog_csv}. Columns: {list(df.columns)[:15]}")

    # Strict Indonesia filter (matches IDN, ID, or INDONESIA; never matches IND / India)
    country_norm = df[c_country].astype(str).str.strip().str.upper()
    is_idn = country_norm.isin({"IDN", "ID", "INDONESIA"}) | country_norm.str.contains("INDONESIA", na=False)
    idn = df[is_idn].copy()

    if idn.empty:
        sample_vals = country_norm.dropna().unique()[:15].tolist()
        raise ValueError(f"No Indonesia rows matched in column '{c_country}'. Sample values: {sample_vals}")

    if c_year is not None:
        idn[c_year] = pd.to_numeric(idn[c_year], errors="coerce")
        dropped_gt2022 = int((idn[c_year] > 2022).sum())
        idn = idn[idn[c_year] <= 2022].copy()
    else:
        dropped_gt2022 = 0

    if c_vol is not None:
        idn[c_vol] = pd.to_numeric(idn[c_vol], errors="coerce")
        # 1 bcm/yr * 35.3147 ft3/m3 * 1e9 / 365 / 1e6 = 96.7526 MMSCFD
        idn["mmscfd"] = idn[c_vol] * (35.3147 * 1000.0 / 365.0)
        idn["exceeds_2_mmscfd"] = idn["mmscfd"] > 2.0

    if "n_det" in lower and "n_clear" in lower:
        nd = pd.to_numeric(idn[lower["n_det"]], errors="coerce")
        nc = pd.to_numeric(idn[lower["n_clear"]], errors="coerce")
        idn["clear_sky_duty_cycle"] = np.where(nc > 0, nd / nc, np.nan)

    if "months_detected" in lower and "months_observable" in lower:
        md = pd.to_numeric(idn[lower["months_detected"]], errors="coerce")
        mo = pd.to_numeric(idn[lower["months_observable"]], errors="coerce")
        idn["monthly_persistence"] = np.where(mo > 0, md / mo, np.nan)

    if c_lat and c_lon:
        idn["basin"] = [
            assign_basin(la, lo)
            for la, lo in zip(
                pd.to_numeric(idn[c_lat], errors="coerce"),
                pd.to_numeric(idn[c_lon], errors="coerce"),
            )
        ]

    out_dir.mkdir(parents=True, exist_ok=True)
    idn.to_csv(out_dir / "indonesia_catalog_le2022.csv", index=False)

    summary: Dict = {
        "mode": "public_catalog_le2022",
        "source_file": str(catalog_csv),
        "country_column_used": c_country,
        "rows_indonesia_le2022": int(len(idn)),
        "rows_dropped_gt2022_holdout": dropped_gt2022,
        "years_covered": sorted(idn[c_year].dropna().astype(int).unique().tolist()) if c_year else [],
    }

    if c_id is not None:
        summary["unique_flare_sites_le2022"] = int(idn[c_id].nunique())

    if "upstream_class" in lower:
        summary["upstream_class_counts_le2022"] = idn[lower["upstream_class"]].astype(str).value_counts().to_dict()

    if "regime" in lower:
        summary["regime_counts_le2022"] = idn[lower["regime"]].astype(str).value_counts().to_dict()

    if "clear_sky_duty_cycle" in idn.columns and idn["clear_sky_duty_cycle"].notna().any():
        summary["median_clear_sky_duty_cycle_le2022"] = round(float(idn["clear_sky_duty_cycle"].median()), 4)
        summary["iqr_clear_sky_duty_cycle_le2022"] = [
            round(float(idn["clear_sky_duty_cycle"].quantile(0.25)), 4),
            round(float(idn["clear_sky_duty_cycle"].quantile(0.75)), 4),
        ]

    if "basin" in idn.columns:
        summary["basin_site_year_counts_le2022"] = idn["basin"].value_counts().to_dict()

    if c_vol is not None and c_year is not None:
        by_yr = (
            idn.groupby(c_year, as_index=False)
            .agg(
                active_sites=(c_vol, "count"),
                total_bcm=(c_vol, "sum"),
                total_mmscfd=("mmscfd", "sum"),
                median_site_mmscfd=("mmscfd", "median"),
                p90_site_mmscfd=("mmscfd", lambda s: float(np.nanpercentile(s, 90))),
                sites_gt_2_mmscfd=("exceeds_2_mmscfd", "sum"),
            )
        )
        by_yr.to_csv(out_dir / "indonesia_annual_totals_le2022.csv", index=False)
        summary["annual_totals_le2022"] = by_yr.round(4).to_dict(orient="records")

        # 2022 snapshot (last pre-holdout year)
        idn_2022 = idn[idn[c_year] == 2022]
        if not idn_2022.empty:
            snap: Dict = {
                "active_sites_2022": int(len(idn_2022)),
                "total_bcm_2022": round(float(idn_2022[c_vol].sum()), 4),
                "total_mmscfd_2022": round(float(idn_2022["mmscfd"].sum()), 2),
                "median_site_mmscfd_2022": round(float(idn_2022["mmscfd"].median()), 3),
                "sites_gt_2_mmscfd_2022": int(idn_2022["exceeds_2_mmscfd"].sum()),
            }
            if "clear_sky_duty_cycle" in idn_2022.columns and idn_2022["clear_sky_duty_cycle"].notna().any():
                snap["median_clear_sky_duty_cycle_2022"] = round(float(idn_2022["clear_sky_duty_cycle"].median()), 4)
            if "basin" in idn_2022.columns:
                basin_2022 = (
                    idn_2022.groupby("basin", as_index=False)
                    .agg(sites=(c_vol, "count"), total_mmscfd=("mmscfd", "sum"))
                )
                tot_2022 = max(1e-9, float(idn_2022["mmscfd"].sum()))
                basin_2022["share_pct"] = (basin_2022["total_mmscfd"] / tot_2022 * 100.0).round(1)
                snap["basin_breakdown_2022"] = basin_2022.round(3).to_dict(orient="records")
            if "upstream_class" in lower:
                snap["upstream_class_2022"] = idn_2022[lower["upstream_class"]].astype(str).value_counts().to_dict()
            if "regime" in lower:
                snap["regime_2022"] = idn_2022[lower["regime"]].astype(str).value_counts().to_dict()
            summary["snapshot_2022"] = snap

            # Publication-ready 300 DPI Figure 1: Annual Flaring & Active Sites (<=2022)
            fig, ax1 = plt.subplots(figsize=(9.0, 4.4))
            ax1.bar(by_yr[c_year], by_yr["total_mmscfd"], color="#1B365D", alpha=0.85, width=0.6, label="Total Flared Gas (MMSCFD)")
            ax1.set_ylabel("Total Indonesia Upstream Flaring (MMSCFD)", color="#1B365D")
            ax1.set_xlabel("Year (Strictly <=2022 Training Window)")
            ax1.axvline(2017.5, color="#64748B", linestyle=":", lw=1.3)
            ax1.text(2017.65, ax1.get_ylim()[1] * 0.92, "NOAA-20 Launch (2018)", fontsize=8.5, color="#475569")
            ax1.grid(axis="y", alpha=0.25)

            ax2 = ax1.twinx()
            ax2.plot(by_yr[c_year], by_yr["active_sites"], color="#D97706", marker="o", lw=2.0, label="Active Upstream Sites")
            ax2.set_ylabel("Active VIIRS Flare Sites (Count)", color="#D97706")
            plt.title("Indonesia Upstream Flaring & Active Sites (Strictly <=2022)", fontsize=10.5, fontweight="bold")
            fig.tight_layout()
            fig.savefig(out_dir / "indonesia_annual_flaring_le2022.png", dpi=300)
            plt.close(fig)

            # Publication-ready 300 DPI Figure 2: 2022 Site Rate Distribution vs 2 MMSCFD Threshold
            vals = idn_2022["mmscfd"].dropna()
            vals = vals[vals > 0]
            if not vals.empty:
                fig, ax = plt.subplots(figsize=(9.0, 4.2))
                bins = np.logspace(np.log10(max(0.01, vals.min())), np.log10(vals.max() * 1.1), 28)
                ax.hist(vals, bins=bins, color="#0070C0", alpha=0.8, edgecolor="white")
                ax.set_xscale("log")
                ax.axvline(2.0, color="#DC2626", linestyle="--", lw=1.8, label="ESDM 17/2021 Limit (2 MMSCFD, oil fields)")
                ax.set_xlabel("Site Annual Mean Flaring Rate (MMSCFD, log scale)")
                ax.set_ylabel("Number of Sites (2022)")
                ax.set_title(
                    f"Indonesia 2022 Site Flaring Distribution (n={len(vals)} sites; "
                    f"{int((vals > 2.0).sum())} sites > 2 MMSCFD)",
                    fontsize=10.5,
                    fontweight="bold",
                )
                ax.legend(frameon=True, fontsize=8.5)
                ax.grid(alpha=0.25)
                fig.tight_layout()
                fig.savefig(out_dir / "indonesia_2022_site_distribution.png", dpi=300)
                plt.close(fig)

            # Honest pre-filled snippet for optional abstract update
            snippet = (
                f"Preliminary <=2022 catalog exploration identified {snap['active_sites_2022']} active "
                f"Indonesian upstream flare sites in 2022 totaling {snap['total_bcm_2022']:.2f} bcm "
                f"({snap['total_mmscfd_2022']:.1f} MMSCFD; {snap['sites_gt_2_mmscfd_2022']} sites above "
                f"2 MMSCFD, median site rate {snap['median_site_mmscfd_2022']:.2f} MMSCFD"
            )
            if "median_clear_sky_duty_cycle_2022" in snap:
                snippet += f", median clear-sky detection duty cycle {snap['median_clear_sky_duty_cycle_2022']*100:.1f}%"
            snippet += "); 2023–2025 remains strictly held out."
            (out_dir / "abstract_ready_catalog_snippet.txt").write_text(snippet + "\n", encoding="utf-8")

    if c_id is not None and c_vol is not None:
        agg_dict = {
            "years_active_le2022": (c_year, "nunique") if c_year else (c_vol, "count"),
            "mean_mmscfd_le2022": ("mmscfd", "mean"),
            "max_mmscfd_le2022": ("mmscfd", "max"),
        }
        if c_lat and c_lon:
            agg_dict["lat"] = (c_lat, "mean")
            agg_dict["lon"] = (c_lon, "mean")
            agg_dict["basin"] = ("basin", "first")
        if "clear_sky_duty_cycle" in idn.columns:
            agg_dict["median_duty_cycle_le2022"] = ("clear_sky_duty_cycle", "median")
        site_sum = idn.groupby(c_id, as_index=False).agg(**agg_dict)
        site_sum.to_csv(out_dir / "indonesia_site_summary_le2022.csv", index=False)

    with open(out_dir / "eda_catalog_summary_le2022.json", "w") as f:
        json.dump(summary, f, indent=2)
    return summary


# =============================================================================
# DIAGNOSTIC PLOTS (PUBLICATION-READY 300 DPI)
# =============================================================================
def plot_diagnostics(
    night_norm: pd.DataFrame,
    site_stats: pd.DataFrame,
    out_dir: Path,
    is_synthetic: bool = False,
) -> None:
    tag = " [SYNTHETIC SMOKE TEST — DO NOT CITE]" if is_synthetic else " (Strictly <=2022 Training Window)"

    # Figure 1: Constellation shift comparison (Raw night sum vs Clear-Sky Overpass normalized RH)
    monthly = (
        night_norm.assign(ym=night_norm["solar_night_date"].dt.to_period("M").dt.to_timestamp())
        .groupby("ym", as_index=False)
        .agg(
            mean_raw_night_mw=("rh_raw_night_sum_mw", "mean"),
            mean_overpass_norm_mw=("rh_per_overpass_mw", "mean"),
            avg_sats_per_night=("n_sat_overpasses", "mean"),
        )
    )

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.5, 6.0), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    ax1.plot(monthly["ym"], monthly["mean_raw_night_mw"], color="#D97706", linestyle="--", lw=1.6, label="Raw Calendar-Night Sum (Exposed to Sat Shift)")
    ax1.plot(monthly["ym"], monthly["mean_overpass_norm_mw"], color="#1B365D", lw=2.0, label="Clear-Sky Overpass Normalized RH (FlareSight)")
    ax1.axvline(pd.Timestamp("2018-02-17"), color="#64748B", linestyle=":", lw=1.3)
    ax1.text(pd.Timestamp("2018-03-01"), ax1.get_ylim()[1] * 0.92, "NOAA-20 Launch (2018)", fontsize=8.5, color="#475569")
    ax1.set_ylabel("Mean Radiant Heat (MW)")
    ax1.set_title(f"Constellation Exposure Shift Check: Raw Night vs. Overpass Normalization{tag}", fontsize=10.5, fontweight="bold")
    ax1.legend(frameon=True, fontsize=8.5)
    ax1.grid(alpha=0.25)

    ax2.bar(monthly["ym"], monthly["avg_sats_per_night"], width=22, color="#0070C0", alpha=0.8)
    ax2.set_ylabel("Avg Sats / Night")
    ax2.set_xlabel("Local Solar Month (<=2022 Only)")
    ax2.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "constellation_shift_le2022.png", dpi=300)
    plt.close(fig)

    # Figure 2: Top persistent site time series (log(1 + RH) + rolling median/P90 reference)
    top_site = site_stats.sort_values("n_detected_nights", ascending=False).iloc[0]
    sub = night_norm[night_norm["cluster_id"] == top_site["cluster_id"]].sort_values("solar_night_date").copy()
    sub["roll_med_30"] = sub["rh_per_overpass_mw"].rolling(30, min_periods=5).median().shift(1)
    sub["roll_p90_30"] = sub["rh_per_overpass_mw"].rolling(30, min_periods=5).quantile(0.90).shift(1)

    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    ax.scatter(sub["solar_night_date"], sub["rh_per_overpass_mw"], s=12, color="#1B365D", alpha=0.65, label="Observed Clear-Sky Overpass RH (MW)")
    ax.plot(sub["solar_night_date"], sub["roll_med_30"], color="#137333", lw=1.6, label="Strictly Causal 30-Det Rolling Median (t-1)")
    ax.plot(sub["solar_night_date"], sub["roll_p90_30"], color="#DC2626", linestyle="--", lw=1.4, label="Strictly Causal 30-Det Rolling P90 (t-1)")
    ax.set_ylabel("Radiant Heat per Overpass (MW)")
    ax.set_xlabel("Local Solar Night Date (<=2022 Only)")
    ax.set_title(
        f"Example Persistent Flare Site {top_site['site_id']} ({top_site['basin']}, "
        f"n={int(top_site['n_detected_nights'])} nights){tag}",
        fontsize=10,
        fontweight="bold",
    )
    ax.legend(frameon=True, fontsize=8.5)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "example_site_le2022.png", dpi=300)
    plt.close(fig)


# =============================================================================
# SYNTHETIC SMOKE TEST GENERATOR (FOR ENVIRONMENT VERIFICATION ONLY)
# =============================================================================
def build_synthetic_smoke_data(seed: int = 42) -> Tuple[pd.DataFrame, Dict[str, int]]:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2017-01-01", "2022-12-31", freq="D", tz="UTC")
    sites = [
        (-1.15, 117.15, 18.0),  # East Kalimantan offshore-style large flare
        (0.92, 101.45, 5.5),    # Sumatra onshore medium flare
        (-2.85, 104.25, 2.2),   # South Sumatra smaller oil-field flare
    ]
    rows = []
    for d in dates:
        sats = ["S-NPP"] if d < pd.Timestamp("2018-02-17", tz="UTC") else ["S-NPP", "NOAA-20"]
        wet = d.month in WET_MONTHS
        clear_prob = 0.42 if wet else 0.68
        for la, lo, base_mw in sites:
            for sat in sats:
                if rng.random() < clear_prob:
                    spike = rng.uniform(2.5, 4.5) if rng.random() < 0.03 else 1.0
                    rh = max(0.3, base_mw * spike * rng.lognormal(0.0, 0.18))
                    rows.append({
                        "lat": la + rng.normal(0, 0.0012),
                        "lon": lo + rng.normal(0, 0.0012),
                        "timestamp_utc": d + pd.Timedelta(hours=18),
                        "rh_mw": rh,
                        "temp_k": float(rng.normal(1750, 90)),
                        "area_m2": float(max(0.5, rh * 0.45)),
                        "satellite": sat,
                        "cloud_flag": 0,
                    })
    df = pd.DataFrame(rows)
    solar_offset = pd.to_timedelta(df["lon"] / 15.0, unit="h")
    df["local_solar_dt"] = df["timestamp_utc"].dt.tz_localize(None) + solar_offset
    df["solar_night_date"] = (df["local_solar_dt"] - pd.Timedelta(hours=12)).dt.floor("D")
    df["year"] = df["solar_night_date"].dt.year
    df["month"] = df["solar_night_date"].dt.month
    df["season"] = np.where(
        df["month"].isin(WET_MONTHS),
        "Wet_Monsoon_NDJFM",
        np.where(df["month"].isin(DRY_MONTHS), "Dry_MJJAS", "Transition_AO"),
    )
    return df, {"mode": "SYNTHETIC_SMOKE_TEST", "raw_rows": len(df), "dropped_holdout_gt2022": 0}


# =============================================================================
# NASA LAADS DAAC SITE-POINT CLOUD MASK SAMPLING TEMPLATE
# =============================================================================
CLOUD_MASK_TEMPLATE = '''
# =============================================================================
# NASA LAADS DAAC Site-Point VIIRS L2 Cloud Mask Sampling Template
# Products:
#   - S-NPP (2012+):  CLDMSK_L2_VIIRS_SNPP   (doi:10.5067/VIIRS/CLDMSK_L2_VIIRS_SNPP.001)
#   - NOAA-20 (2018+): CLDMSK_L2_VIIRS_NOAA20 V2 (doi:10.5067/VIIRS/CLDMSK_L2_VIIRS_NOAA20.002)
#   - NOAA-21 (2023+): CLDMSK_L2_VIIRS_NOAA21 (doi:10.5067/VIIRS/CLDMSK_L2_VIIRS_NOAA21.001)
# Requires free NASA Earthdata Login: https://urs.earthdata.nasa.gov/
# Install: pip install earthaccess xarray netCDF4 scipy
# =============================================================================
import earthaccess
import netCDF4 as nc
import numpy as np
import pandas as pd

earthaccess.login(strategy="interactive")  # or set EARTHDATA_USERNAME / EARTHDATA_PASSWORD

# 1. Load persistent Indonesian flare site centroids from <=2022 EDA
sites = pd.read_csv("eda_output/site_catalog_le2022.csv")

# 2. Search granules for MVP basin (e.g., East Kalimantan) strictly <=2022 for training
granules = earthaccess.search_data(
    short_name="CLDMSK_L2_VIIRS_NOAA20",
    version="2",
    bounding_box=(115.0, -2.5, 119.5, 4.5),  # (min_lon, min_lat, max_lon, max_lat)
    temporal=("2022-01-01", "2022-12-31"),
    day_night_flag="night",
)
print(f"Matched nighttime granules: {len(granules)}")

# 3. Stream/download and sample ONLY nearest 750m pixel to each site centroid
#    Integer_Cloud_Mask values: 0=Confident Cloudy, 1=Probably Cloudy, 2=Probably Clear, 3=Confident Clear
#    Map {2, 3} -> clear-sky overpass; {0, 1} -> cloudy (MCAR/MNAR censored, NOT zero flaring!)
'''


def main() -> None:
    parser = argparse.ArgumentParser(description="FlareSight strictly <=2022 EDA pipeline (IPFEST 2027)")
    parser.add_argument("--vnf-dir", type=Path, help="Folder containing daily VNF v4/v3 ezCSV files")
    parser.add_argument("--catalog-csv", type=Path, help="Public annual site catalog CSV (Zenodo EOG or World Bank)")
    parser.add_argument("--ogim-path", type=Path, default=None, help="Optional OGIM GeoPackage/GeoJSON for pipeline distance")
    parser.add_argument("--out-dir", type=Path, default=Path("./eda_output"), help="Output folder")
    parser.add_argument("--eps-km", type=float, default=1.0, help="DBSCAN clustering radius in km (default: 1.0)")
    parser.add_argument("--min-detections", type=int, default=10, help="Min detections to keep persistent site")
    parser.add_argument("--print-cloud-mask-template", action="store_true", help="Print NASA earthaccess template")
    parser.add_argument("--demo-self-test", action="store_true", help="Run synthetic smoke test ONLY (never cite!)")
    args = parser.parse_args()

    if args.print_cloud_mask_template:
        print(CLOUD_MASK_TEMPLATE)
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.catalog_csv:
        summary = run_catalog_eda(args.catalog_csv, args.out_dir)
        print(json.dumps(summary, indent=2))
        return

    if args.demo_self_test:
        df, audit = build_synthetic_smoke_data()
        is_synth = True
    elif args.vnf_dir:
        df, audit = load_vnf_directory(args.vnf_dir)
        is_synth = False
    else:
        parser.error("Provide --vnf-dir, --catalog-csv, --print-cloud-mask-template, or --demo-self-test.")

    night_norm, site_stats = cluster_persistent_sites(df, eps_km=args.eps_km, min_detections=args.min_detections)
    site_stats = enrich_with_ogim(site_stats, args.ogim_path)

    # Monsoon seasonal breakdown (MCAR vs MNAR check)
    monsoon_summary = (
        night_norm.groupby("season", as_index=False)
        .agg(
            n_site_nights=("rh_per_overpass_mw", "size"),
            median_rh_mw=("rh_per_overpass_mw", "median"),
            p90_rh_mw=("rh_per_overpass_mw", lambda s: float(np.percentile(s, 90))),
        )
        .to_dict(orient="records")
    )

    # Stratified summary (Small / Medium / Large sites)
    stratum_summary = (
        site_stats.groupby("size_stratum", as_index=False)
        .agg(
            n_sites=("site_id", "count"),
            median_rh_mw=("rh_median_mw", "median"),
            median_duty_cycle=("detection_duty_cycle", "median"),
        )
        .to_dict(orient="records")
    )

    # Save tabular outputs
    site_stats.to_csv(args.out_dir / "site_catalog_le2022.csv", index=False)
    night_norm.to_csv(args.out_dir / "site_night_overpass_normalized_le2022.csv", index=False)

    summary = {
        "warning": "SYNTHETIC SMOKE TEST — DO NOT CITE IN ABSTRACT" if is_synth else "REAL VNF <=2022 EDA",
        "cutoff_enforced_utc": str(CUTOFF_DATE),
        "audit": audit,
        "date_range_solar_night": [
            str(night_norm["solar_night_date"].min().date()),
            str(night_norm["solar_night_date"].max().date()),
        ],
        "n_persistent_sites": int(len(site_stats)),
        "basin_counts": site_stats["basin"].value_counts().to_dict(),
        "median_detection_duty_cycle": round(float(site_stats["detection_duty_cycle"].median()), 4),
        "median_site_rh_mw": round(float(site_stats["rh_median_mw"].median()), 3),
        "p90_site_rh_mw": round(float(site_stats["rh_p90_mw"].median()), 3),
        "monsoon_sensitivity_le2022": monsoon_summary,
        "size_stratum_summary_le2022": stratum_summary,
    }

    with open(args.out_dir / "eda_summary_le2022.json", "w") as f:
        json.dump(summary, f, indent=2)

    plot_diagnostics(night_norm, site_stats, args.out_dir, is_synthetic=is_synth)

    # Generate honest abstract snippet ONLY for real data
    if not is_synth:
        snippet = (
            f"Preliminary <=2022 exploration identified {summary['n_persistent_sites']} persistent "
            f"upstream flare clusters across Indonesia (median detection duty cycle "
            f"{summary['median_detection_duty_cycle']*100:.1f}%, median overpass-normalized radiant heat "
            f"{summary['median_site_rh_mw']:.2f} MW; 2023–2025 remains strictly held out)."
        )
        (args.out_dir / "abstract_ready_snippet.txt").write_text(snippet + "\n", encoding="utf-8")

    print(json.dumps(summary, indent=2))
    print(f"\n[OK] Outputs saved to: {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()

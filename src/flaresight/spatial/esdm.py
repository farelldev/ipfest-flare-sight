"""Fetch public ESDM One Map vector layers and execute Sumatra & East Kalimantan spatial join."""

from __future__ import annotations

import json
import ssl
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from pyproj import Geod
from shapely.geometry import Point, shape
from shapely.ops import nearest_points
from shapely.strtree import STRtree

from flaresight.utils.logging import get_logger

ESDM_LAYERS: Dict[str, str] = {
    "esdm_wk_migas_konvensional.geojson": (
        "https://geoportal.esdm.go.id/gis3/rest/services/"
        "DMEW/Wilayah_Kerja_Migas_Konvensional/MapServer/0"
    ),
    "esdm_infrastruktur_pipa_gas.geojson": (
        "https://geoportal.esdm.go.id/gis3/rest/services/"
        "DMBS/Infrastruktur_Pipa_Gas_Bumi/MapServer/0"
    ),
    "esdm_pipa_transmisi_gas.geojson": (
        "https://geoportal.esdm.go.id/gis3/rest/services/"
        "PPI/Pipa_Transmisi_Gas_Bumi/MapServer/0"
    ),
    "esdm_pipa_distribusi_gas.geojson": (
        "https://geoportal.esdm.go.id/gis3/rest/services/"
        "PPI/Pipa_Distribusi_Gas_Bumi/MapServer/0"
    ),
}

WGS84_GEOD = Geod(ellps="WGS84")


def fetch_arcgis_geojson(
    base_url: str,
    out_path: Path,
    page_size: int = 50,
    max_allowable_offset: float = 0.0005,
) -> int:
    """Download all features from a public ArcGIS REST MapServer layer as GeoJSON (EPSG:4326)."""
    logger = get_logger("flaresight.spatial")
    ctx = ssl._create_unverified_context()
    features: List[Dict] = []
    offset = 0
    while True:
        params = urllib.parse.urlencode(
            {
                "where": "1=1",
                "outFields": "*",
                "returnGeometry": "true",
                "outSR": "4326",
                "maxAllowableOffset": str(max_allowable_offset),
                "resultOffset": offset,
                "resultRecordCount": page_size,
                "f": "geojson",
            }
        )
        url = f"{base_url}/query?{params}"
        req = urllib.request.Request(url, headers={"User-Agent": "FlareSight-Research/3.0"})
        with urllib.request.urlopen(req, timeout=25, context=ctx) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        batch = payload.get("features", [])
        features.extend(batch)
        logger.info("  fetched %s batch offset=%d count=%d", out_path.name, offset, len(batch))
        if not batch or (len(batch) < page_size and not payload.get("exceededTransferLimit")):
            break
        offset += len(batch)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"type": "FeatureCollection", "features": features}),
        encoding="utf-8",
    )
    return len(features)


def download_esdm_layers(external_dir: Path, force: bool = False) -> Dict[str, int]:
    """Download all ESDM One Map WK and natural gas pipeline layers if not already cached."""
    logger = get_logger("flaresight.spatial")
    counts: Dict[str, int] = {}
    for fname, url in ESDM_LAYERS.items():
        path = external_dir / fname
        if path.exists() and not force:
            data = json.loads(path.read_text(encoding="utf-8"))
            counts[fname] = len(data.get("features", []))
            logger.info("Using cached %s (%d features)", fname, counts[fname])
        else:
            n = fetch_arcgis_geojson(url, path)
            counts[fname] = n
            logger.info("Downloaded %s (%d features)", fname, n)
    return counts


def _geodesic_km(pt_a: Point, pt_b: Point) -> float:
    """Exact WGS84 ellipsoidal distance between two (lon, lat) Shapely points in km."""
    _, _, dist_m = WGS84_GEOD.inv(pt_a.x, pt_a.y, pt_b.x, pt_b.y)
    return float(dist_m / 1000.0)


def _load_wk_polygons(wk_path: Path) -> Tuple[List, List[Dict]]:
    data = json.loads(wk_path.read_text(encoding="utf-8"))
    geoms, props = [], []
    for feat in data.get("features", []):
        geom_raw = feat.get("geometry")
        if not geom_raw:
            continue
        geom = shape(geom_raw)
        if not geom.is_valid:
            geom = geom.buffer(0)
        if geom.is_empty:
            continue
        geoms.append(geom)
        props.append(feat.get("properties") or {})
    return geoms, props


def _load_pipeline_geoms(pipe_paths: List[Path]) -> Tuple[List, List[Dict]]:
    geoms, props = [], []
    for p in pipe_paths:
        if not p.exists():
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        for feat in data.get("features", []):
            geom_raw = feat.get("geometry")
            if not geom_raw:
                continue
            geom = shape(geom_raw)
            if geom.is_empty:
                continue
            p_meta = dict(feat.get("properties") or {})
            p_meta["_source_layer"] = p.stem
            geoms.append(geom)
            props.append(p_meta)
    return geoms, props


def _extract_wk_name(prop: Dict) -> str:
    for key in ["namobj", "NAMOBJ", "NAMA_WK", "nama_wk", "WK_NAME", "NAME", "WK", "Nama_WK"]:
        val = prop.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    for key, val in prop.items():
        if "wk" in key.lower() or "nama" in key.lower() or "namobj" in key.lower():
            if val is not None and str(val).strip():
                return str(val).strip()
    return "Unknown_WK"


def _extract_wk_operator(prop: Dict) -> str:
    for key in ["oprblk", "OPRBLK", "OPERATOR", "operator", "KKKS", "kkks", "NAMA_KKKS", "PERUSAHAAN"]:
        val = prop.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    return "Unknown"


def _extract_wk_status(prop: Dict) -> str:
    for key in ["STATUS", "status", "TAHAP", "tahap", "STATUS_WK", "WILAYAH", "LOKASI"]:
        val = prop.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    return "Unknown"


def run_spatial_join_pilot(
    sites_df: pd.DataFrame,
    external_dir: Path,
    tie_in_km: float = 5.0,
) -> Tuple[pd.DataFrame, Dict]:
    """Spatially join unique Indonesian flare sites to ESDM Working Areas and gas pipelines."""
    wk_path = external_dir / "esdm_wk_migas_konvensional.geojson"
    pipe_paths = [
        external_dir / "esdm_infrastruktur_pipa_gas.geojson",
        external_dir / "esdm_pipa_transmisi_gas.geojson",
        external_dir / "esdm_pipa_distribusi_gas.geojson",
    ]

    wk_geoms, wk_props = _load_wk_polygons(wk_path)
    pipe_geoms, pipe_props = _load_pipeline_geoms(pipe_paths)

    wk_tree = STRtree(wk_geoms)
    pipe_tree = STRtree(pipe_geoms)

    wk_names: List[str] = []
    wk_operators: List[str] = []
    wk_statuses: List[str] = []
    wk_in_polygon: List[bool] = []
    wk_dist_km: List[float] = []
    pipe_dist_km: List[float] = []
    pipe_source: List[str] = []

    for lat, lon in zip(sites_df["lat"], sites_df["lon"]):
        pt = Point(float(lon), float(lat))

        # 1. Working Area point-in-polygon (with nearest WK distance fallback)
        hit_idxs = wk_tree.query(pt, predicate="intersects")
        if len(hit_idxs) > 0:
            idx = int(hit_idxs[0])
            wk_in_polygon.append(True)
            wk_dist_km.append(0.0)
            wk_names.append(_extract_wk_name(wk_props[idx]))
            wk_operators.append(_extract_wk_operator(wk_props[idx]))
            wk_statuses.append(_extract_wk_status(wk_props[idx]))
        else:
            nearest_idx = int(wk_tree.nearest(pt))
            _, near_pt = nearest_points(pt, wk_geoms[nearest_idx])
            wk_in_polygon.append(False)
            wk_dist_km.append(round(_geodesic_km(pt, near_pt), 2))
            wk_names.append(_extract_wk_name(wk_props[nearest_idx]))
            wk_operators.append(_extract_wk_operator(wk_props[nearest_idx]))
            wk_statuses.append(_extract_wk_status(wk_props[nearest_idx]))

        # 2. Exact WGS84 distance to nearest ESDM natural gas pipeline
        p_idx = int(pipe_tree.nearest(pt))
        _, p_near = nearest_points(pt, pipe_geoms[p_idx])
        # Also verify against any pipeline within bounding envelope of nearest distance
        d_km = _geodesic_km(pt, p_near)
        deg_buf = max(0.05, d_km / 100.0 + 0.05)
        cand_idxs = pipe_tree.query(pt.buffer(deg_buf))
        best_idx = p_idx
        for c_i in cand_idxs:
            _, c_pt = nearest_points(pt, pipe_geoms[int(c_i)])
            cd = _geodesic_km(pt, c_pt)
            if cd < d_km:
                d_km = cd
                best_idx = int(c_i)

        pipe_dist_km.append(round(d_km, 2))
        pipe_source.append(str(pipe_props[best_idx].get("_source_layer", "esdm_gas_pipeline")))

    enriched = sites_df.copy()
    enriched["in_esdm_wk"] = wk_in_polygon
    enriched["wk_name"] = wk_names
    enriched["wk_operator"] = wk_operators
    enriched["wk_status"] = wk_statuses
    enriched["dist_to_wk_km"] = wk_dist_km
    enriched["dist_to_gas_pipe_km"] = pipe_dist_km
    enriched["nearest_pipe_layer"] = pipe_source
    enriched["within_5km_gas_pipe"] = enriched["dist_to_gas_pipe_km"] <= tie_in_km

    meta = {
        "wk_polygon_count": len(wk_geoms),
        "gas_pipeline_feature_count": len(pipe_geoms),
        "tie_in_threshold_km": tie_in_km,
        "wk_sample_fields": list(wk_props[0].keys()) if wk_props else [],
        "pipe_sample_fields": list(pipe_props[0].keys()) if pipe_props else [],
    }
    return enriched, meta

"""
Phase 1 Automated Verification Suite: CRS Compliance, Georeferencing & Fallback Resilience.
Automatisierte Tests für Phase 1 (EPSG:25832-Projektion, Topologie, Raster-DGM & Datenintegrität).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import rasterio

from src.config import TARGET_EPSG
from src.gis.crs_utils import CoordinateTransformer
from src.gis.data_ingestion import NordhausenDataPipeline


def test_coordinate_transformer_nordhausen_utm32() -> None:
    """Verify Nordhausen center (10.791°E, 51.505°N) projects accurately into UTM Zone 32N."""
    transformer = CoordinateTransformer()
    easting, northing = transformer.wgs84_to_utm(10.7910, 51.5050)
    # In ETRS89 / UTM Zone 32N, Nordhausen lies around E ~ 624,300 m, N ~ 5,707,500 m
    assert 620_000.0 < easting < 630_000.0
    assert 5_704_000.0 < northing < 5_711_000.0


def test_phase1_offline_pipeline_full_execution(tmp_path: Path) -> None:
    """
    Verify end-to-end Phase 1 execution in deterministic fallback mode:
    - All 9 vector layers and 1 DGM GeoTIFF exist and are non-empty
    - Every dataset is strictly projected in EPSG:25832
    - DGM captures realistic Nordhausen elevations (150m - 500m NHN) & slopes (>15% and <10%)
    """
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"

    pipeline = NordhausenDataPipeline(
        raw_dir=raw_dir,
        processed_dir=proc_dir,
        offline_mode=True,
    )
    bundle = pipeline.run()

    # 1. Verify DGM GeoTIFF
    assert bundle.dgm_path.exists()
    with rasterio.open(bundle.dgm_path) as src:
        assert src.crs.to_epsg() == TARGET_EPSG
        elev = src.read(1)
        assert elev.shape[0] > 200 and elev.shape[1] > 200
        assert 140.0 <= float(np.min(elev)) <= 185.0
        assert 320.0 <= float(np.max(elev)) <= 550.0

        # Verify gradient contains both buildable gentle terrain (<15%) and steep Harz slopes (>15%)
        dy, dx = np.gradient(elev, abs(src.res[1]), abs(src.res[0]))
        slope_pct = np.hypot(dx, dy) * 100.0
        assert float(np.percentile(slope_pct, 30)) < 10.0
        assert float(np.max(slope_pct)) > 15.0

    # 2. Verify all 9 Vector GeoDataFrames & EPSG:25832 compliance
    layers = [
        bundle.settlements,
        bundle.forests,
        bundle.water_bodies,
        bundle.field_blocks,
        bundle.protected_areas,
        bundle.substations,
        bundle.power_lines,
        bundle.motorway_a38,
        bundle.railways,
    ]
    for gdf in layers:
        assert not gdf.empty
        assert gdf.crs is not None
        assert gdf.crs.to_epsg() == TARGET_EPSG
        assert gdf.geometry.is_valid.all()

    # 3. Verify TLUBN protection types cover Natura 2000, NSG, and LSG
    prot_types = set(bundle.protected_areas["protection_type"].unique())
    assert {"NATURA_2000", "NSG", "LSG"}.issubset(prot_types)

    # 4. Verify Manifest JSON
    manifest_file = proc_dir / "phase1_ingestion_manifest.json"
    assert manifest_file.exists()
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert manifest["target_crs"] == f"EPSG:{TARGET_EPSG}"
    assert len(manifest["layers"]) == 10

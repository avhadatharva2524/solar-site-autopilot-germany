"""
Phase 2 Automated Verification Suite: Slope/Aspect Math, Hard Exclusions, MCDA Ranking & Exports.
Automatisierte Tests für Phase 2 (DGM-Gradienten, 500m-Siedlungspuffer, Top-5-GeoJSON & Karte).
"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.transform import from_origin

from src.config import SCREENING_CRITERIA, TARGET_EPSG
from src.gis.data_ingestion import NordhausenDataPipeline
from src.gis.site_screening import SiteScreeningPipeline
from src.gis.terrain_analysis import TerrainAnalyzer


def test_terrain_analyzer_cardinal_slope_and_aspect(tmp_path: Path) -> None:
    """
    Mathematically verify TerrainAnalyzer on a controlled synthetic south-facing 10% ramp:
    - Elevation rises northward at 0.10 m/m (10.0% slope) -> downhill faces due South (180°)!
    """
    dgm_test_path = tmp_path / "south_ramp_epsg25832.tif"
    res = 25.0
    width, height = 40, 40
    min_x, max_y = 620_000.0, 5_710_000.0

    # Row 0 is top (north = max_y), row 39 is bottom (south)
    rows = np.arange(height)[:, None]
    cols = np.arange(width)[None, :]
    # Moving north (decreasing row index) increases elevation by 0.10 * 25m = 2.5m per row
    elev = (200.0 + (height - 1 - rows) * (0.10 * res) + 0.0 * cols).astype(np.float32)

    with rasterio.open(
        dgm_test_path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=1,
        dtype="float32",
        crs=rasterio.crs.CRS.from_epsg(TARGET_EPSG),
        transform=from_origin(min_x, max_y, res, res),
    ) as dst:
        dst.write(elev, 1)

    analyzer = TerrainAnalyzer(dgm_test_path, max_slope_pct=15.0)
    grids = analyzer.grids

    # Interior pixels must show exact 10.0% slope and exact 180.0° (South) aspect
    np.testing.assert_allclose(grids.slope_pct[5:-5, 5:-5], 10.0, atol=1e-3)
    np.testing.assert_allclose(grids.aspect_deg[5:-5, 5:-5], 180.0, atol=1e-2)
    assert analyzer.extract_steep_slope_polygons().empty


def test_phase2_screening_end_to_end(tmp_path: Path) -> None:
    """
    Verify full Phase 1 -> Phase 2 integration:
    - Hard exclusions strictly exclude settlements + 500m buffer, forests, water, TLUBN zones,
      and slopes > 15% (zero spatial overlap between Top 5 sites and any exclusion polygon!)
    - Top 5 GeoJSON (EPSG:25832), summary CSV, and PNG screening map are generated cleanly
    - Composite MCDA scores are monotonically sorted descending in [0, 100]
    """
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    out_dir = tmp_path / "outputs"

    bundle = NordhausenDataPipeline(
        raw_dir=raw_dir,
        processed_dir=proc_dir,
        offline_mode=True,
    ).run()

    screening = SiteScreeningPipeline(
        processed_dir=proc_dir,
        outputs_dir=out_dir,
    )
    res = screening.run(bundle=bundle, render_map=True)

    # 1. Output files exist and are non-empty
    assert res.top5_geojson_path.exists()
    assert res.summary_csv_path.exists()
    assert res.exclusion_geojson_path.exists()
    assert res.map_image_path is not None and res.map_image_path.exists()
    assert res.map_image_path.stat().st_size > 50_000

    # 2. Top 5 GeoJSON is strictly in EPSG:25832 with 5 ranked contiguous Polygons
    top5_reloaded = gpd.read_file(res.top5_geojson_path)
    assert len(top5_reloaded) == 5
    assert top5_reloaded.crs.to_epsg() == TARGET_EPSG
    assert list(top5_reloaded["rank"]) == [1, 2, 3, 4, 5]
    assert (top5_reloaded.geometry.geom_type == "Polygon").all()

    # 3. Scores are sorted descending and within [0, 100]
    scores = top5_reloaded["composite_score"].to_numpy()
    assert np.all((scores >= 0.0) & (scores <= 100.0))
    assert np.all(np.diff(scores) <= 0.0)

    # 4. Verify ZERO intersection (beyond floating-point boundary touch < 1 m²) with hard exclusions!
    settlement_500m = bundle.settlements.geometry.buffer(
        SCREENING_CRITERIA.settlement_buffer_m
    ).union_all()
    excl_union = res.exclusion_zones.geometry.union_all()

    for _, site in top5_reloaded.iterrows():
        assert site.geometry.intersection(settlement_500m).area < 1.0
        assert site.geometry.intersection(excl_union).area < 1.0
        assert float(site["max_slope_pct"]) <= SCREENING_CRITERIA.max_slope_pct + 0.5

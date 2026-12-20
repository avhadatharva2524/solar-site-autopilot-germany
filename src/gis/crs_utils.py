"""
CRS & Spatial Reprojection Utilities (ETRS89 / UTM Zone 32N - EPSG:25832).
Koordinatentransformations- und Reprojektionswerkzeuge für amtliche Geodaten in Thüringen.

TECHNICAL JUSTIFICATION / FACHLICHE BEGRÜNDUNG:
-----------------------------------------------
- EN: All vector layers (GeoJSON/WFS/OSM) and raster datasets (DGM GeoTIFF) must share an
  identical metric Coordinate Reference System (EPSG:25832) before Phase 2 spatial joins,
  500 m settlement buffering, and numpy gradient slope calculations. Mixing degrees (EPSG:4326)
  with meters would yield nonsensical buffers and slopes.
- DE: Sämtliche Vektor- und Rasterdaten werden zwingend in das amtliche Lagereferenzsystem
  ETRS89 / UTM Zone 32N (EPSG:25832) transformiert. Dies garantiert verzerrungsfreie
  Abstandspuffer (z.B. 500 m Siedlungspuffer gemäß LEP Thüringen), exakte Hektar-Flächenmaße
  sowie physikalisch korrekte Hangneigungsgradienten (dz/dx, dz/dy in m/m).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Tuple

import geopandas as gpd
import rasterio
from pyproj import Transformer
from rasterio.warp import Resampling, calculate_default_transform, reproject
from shapely.geometry import Polygon, box
from shapely.validation import make_valid

from src.config import STUDY_AREA, TARGET_CRS, TARGET_EPSG, WGS84_CRS, StudyAreaConfig

logger = logging.getLogger(__name__)


class CoordinateTransformer:
    """
    Handles deterministic reprojection and validation to ETRS89 / UTM Zone 32N (EPSG:25832).
    Verwaltet die Reprojektion und Geometrievalidierung nach EPSG:25832.
    """

    def __init__(self, study_area: StudyAreaConfig = STUDY_AREA) -> None:
        self.study_area = study_area
        self._wgs84_to_utm = Transformer.from_crs(
            WGS84_CRS, TARGET_CRS, always_xy=True
        )
        self._utm_to_wgs84 = Transformer.from_crs(
            TARGET_CRS, WGS84_CRS, always_xy=True
        )

    def wgs84_to_utm(self, lon: float, lat: float) -> Tuple[float, float]:
        """Transform a single (lon, lat) coordinate pair into (easting, northing) in meters."""
        easting, northing = self._wgs84_to_utm.transform(lon, lat)
        return float(easting), float(northing)

    def get_study_area_bbox_utm(self) -> Tuple[float, float, float, float]:
        """
        Compute the axis-aligned metric bounding box (min_x, min_y, max_x, max_y) in EPSG:25832.
        Berechnet die metrische Bounding-Box des Untersuchungsgebiets in EPSG:25832.
        """
        min_lon, min_lat, max_lon, max_lat = self.study_area.bbox_wgs84
        # Project all 4 corners to account for meridian convergence east of 9°E
        corners_x = []
        corners_y = []
        for lon in (min_lon, max_lon):
            for lat in (min_lat, max_lat):
                x, y = self.wgs84_to_utm(lon, lat)
                corners_x.append(x)
                corners_y.append(y)
        return (min(corners_x), min(corners_y), max(corners_x), max(corners_y))

    def get_study_area_polygon_utm(self) -> Polygon:
        """Return the study area boundary as a Shapely Polygon in EPSG:25832."""
        min_x, min_y, max_x, max_y = self.get_study_area_bbox_utm()
        return box(min_x, min_y, max_x, max_y)

    def ensure_target_crs(
        self,
        gdf: gpd.GeoDataFrame,
        layer_name: str,
        clip_to_study_area: bool = True,
    ) -> gpd.GeoDataFrame:
        """
        Validate, repair geometries, reproject to EPSG:25832, and optionally clip to study bbox.
        Validiert Geometrien, transformiert nach EPSG:25832 und schneidet auf den Suchraum zu.
        """
        if gdf is None:
            raise ValueError(f"Layer '{layer_name}' GeoDataFrame cannot be None.")

        if gdf.empty:
            empty_gdf = gdf.copy()
            if empty_gdf.crs is None:
                empty_gdf = empty_gdf.set_crs(TARGET_CRS)
            else:
                empty_gdf = empty_gdf.to_crs(TARGET_CRS)
            return empty_gdf

        cleaned = gdf.copy()
        cleaned = cleaned[cleaned.geometry.notna() & ~cleaned.geometry.is_empty].copy()

        # Assign WGS84 if upstream source omitted CRS metadata, otherwise reproject
        if cleaned.crs is None:
            logger.warning(
                "Layer '%s' lacked CRS metadata; assuming %s prior to reprojection.",
                layer_name,
                WGS84_CRS,
            )
            cleaned = cleaned.set_crs(WGS84_CRS)

        if cleaned.crs.to_epsg() != TARGET_EPSG:
            cleaned = cleaned.to_crs(TARGET_CRS)

        # Repair self-intersecting polygons (common in raw OSM/WFS cadastre polygons)
        # DE: Selbstüberschneidungen in Rohpolygonen (z.B. aus WFS/OSM) mittels make_valid reparieren,
        # um Topologiefehler bei geopandas.overlay() in Phase 2 auszuschließen.
        cleaned["geometry"] = cleaned["geometry"].apply(
            lambda geom: make_valid(geom) if not geom.is_valid else geom
        )

        if clip_to_study_area and not cleaned.empty:
            boundary_gdf = gpd.GeoDataFrame(
                geometry=[self.get_study_area_polygon_utm()], crs=TARGET_CRS
            )
            cleaned = gpd.clip(cleaned, boundary_gdf)
            cleaned = cleaned[
                cleaned.geometry.notna() & ~cleaned.geometry.is_empty
            ].copy()

        cleaned = cleaned.reset_index(drop=True)

        if cleaned.crs is None or cleaned.crs.to_epsg() != TARGET_EPSG:
            raise RuntimeError(
                f"CRS constraint violation on layer '{layer_name}': expected EPSG:{TARGET_EPSG}."
            )

        return cleaned

    def ensure_raster_utm32(
        self,
        src_path: Path,
        dst_path: Path,
        target_resolution_m: float | None = None,
    ) -> Path:
        """
        Verify or warp a raster GeoTIFF into EPSG:25832 with exact metric pixel resolution.
        Prüft oder reprojiziert ein DGM-GeoTIFF nach EPSG:25832 (bilineare Interpolation).
        """
        resolution = target_resolution_m or self.study_area.dgm_resolution_m

        with rasterio.open(src_path) as src:
            if src.crs is not None and src.crs.to_epsg() == TARGET_EPSG:
                # If already in EPSG:25832 and src_path != dst_path, copy/normalize cleanly
                if src_path.resolve() == dst_path.resolve():
                    return dst_path

            dst_crs = rasterio.crs.CRS.from_epsg(TARGET_EPSG)
            transform, width, height = calculate_default_transform(
                src.crs,
                dst_crs,
                src.width,
                src.height,
                *src.bounds,
                resolution=resolution,
            )
            kwargs = src.meta.copy()
            kwargs.update(
                {
                    "crs": dst_crs,
                    "transform": transform,
                    "width": width,
                    "height": height,
                    "driver": "GTiff",
                    "dtype": "float32",
                    "nodata": -9999.0,
                }
            )

            dst_path.parent.mkdir(parents=True, exist_ok=True)
            with rasterio.open(dst_path, "w", **kwargs) as dst:
                for band_idx in range(1, src.count + 1):
                    reproject(
                        source=rasterio.band(src, band_idx),
                        destination=rasterio.band(dst, band_idx),
                        src_transform=src.transform,
                        src_crs=src.crs,
                        dst_transform=transform,
                        dst_crs=dst_crs,
                        # Bilinear resampling is required for continuous elevation surfaces
                        # to avoid artificial staircase artifacts ("Terrasseneffekte") in slope math!
                        resampling=Resampling.bilinear,
                    )

        with rasterio.open(dst_path) as check_ds:
            if check_ds.crs is None or check_ds.crs.to_epsg() != TARGET_EPSG:
                raise RuntimeError(
                    f"Raster '{dst_path}' failed EPSG:{TARGET_EPSG} verification."
                )

        return dst_path

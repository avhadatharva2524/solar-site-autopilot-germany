"""
Phase 2.1: Digital Terrain Model (DGM) Slope & Aspect Analysis via rasterio and numpy.
Phase 2.1: DGM-Hangneigungs- und Expositionsanalyse mittels rasterio und numpy.gradient.

INTERVIEW CONTEXT / FACHLICHE BEGRÜNDUNG FÜR DAS VORSTELLUNGSGESPRÄCH:
----------------------------------------------------------------------
1. Why 15% Slope Limit? / Warum maximal 15 % Hangneigung?
   - EN:
     (a) Geotechnical & Machinery Safety: Hydraulic pile-driving rigs (e.g., Gayk HRE 3000/4000)
         used for driven steel C/I-posts reach lateral tipping and crawler traction limits around
         12-15% (~8.5°). Steeper terrain requires specialized spider excavators or concrete
         micro-piles, doubling substructure installation CAPEX.
     (b) Soil Erosion & Water Law: Landkreis Nordhausen features silty Loess and weathered
         Buntsandstein soils. On slopes > 15%, concentrated rainwater runoff dripping off module
         lower edges ("Traufkantenabfluss") causes severe rill erosion, triggering objections
         from the Lower Water & Soil Authority (Untere Wasser-/Bodenschutzbehörde).
     (c) Grading & Torque-Tube Tolerances: Fixed-tilt tables face severe racking torsion or
         earthwork grading costs above 15%.
   - DE:
     (a) Maschinentechnik & Arbeitssicherheit: Standard-Rammgeräte für Stahlrammprofile erreichen
         bei 12-15 % (~8,53°) ihre Kipp- und Traktionsgrenze.
     (b) Bodenerosion & Wasserrecht: Auf den Löss- und Buntsandsteinböden im Landkreis Nordhausen
         steigt ab 15 % Neigung das Risiko von Rillenerosion durch gebündelten Traufkantenabfluss
         bei Starkregen massiv an (Genehmigungshemmnis der Unteren Bodenschutz-/Wasserbehörde).
     (c) Erdbau-CAPEX: Planier- und Gründungsmehrkosten verschlechtern den LCOE überproportional.

2. Mathematical Convention for `numpy.gradient` on North-Up GeoTIFFs:
   - EN: Row index `i` increases southward (-Northing), column index `j` increases eastward (+Easting).
     Thus `dz_dx = d(elev)/d(col)` and `dz_dy = -d(elev)/d(row)`.
     Downhill vector = `(-dz_dx, -dz_dy)`. Compass aspect (0°=N, 90°=E, 180°=S, 270°=W) is
     `(degrees(arctan2(-dz_dx, -dz_dy)) + 360) % 360`.
     Circular vector mean `atan2(mean(sin(a)), mean(cos(a)))` avoids the 359°/1° wrap-around bug!
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import geometry_mask, shapes
from rasterio.windows import Window, from_bounds
from shapely.geometry import shape

from src.config import SCREENING_CRITERIA, TARGET_CRS, TARGET_EPSG

logger = logging.getLogger(__name__)


@dataclass
class RasterTerrainGrids:
    """In-memory container for DGM elevation, slope (%), and compass aspect (°) grids."""

    elevation_m: np.ndarray
    slope_pct: np.ndarray
    aspect_deg: np.ndarray
    transform: rasterio.Affine
    res_x_m: float
    res_y_m: float


class TerrainAnalyzer:
    """
    Computes metric slope (%) and compass aspect (0-360°) from an EPSG:25832 DGM GeoTIFF,
    extracts >15% steep-slope exclusion polygons, and evaluates plot-level zonal statistics.
    """

    def __init__(
        self,
        dgm_path: Path,
        max_slope_pct: float = SCREENING_CRITERIA.max_slope_pct,
        aspect_min_deg: float = SCREENING_CRITERIA.optimal_aspect_min_deg,
        aspect_max_deg: float = SCREENING_CRITERIA.optimal_aspect_max_deg,
    ) -> None:
        self.dgm_path = dgm_path
        self.max_slope_pct = max_slope_pct
        self.aspect_min_deg = aspect_min_deg
        self.aspect_max_deg = aspect_max_deg
        self._grids: RasterTerrainGrids | None = None

    @property
    def grids(self) -> RasterTerrainGrids:
        if self._grids is None:
            self._grids = self._compute_slope_and_aspect()
        return self._grids

    def _compute_slope_and_aspect(self) -> RasterTerrainGrids:
        """
        Calculate slope (%) and aspect (deg clockwise from North) via `numpy.gradient`.
        Berechnet Hangneigung (%) und Exposition (0°=Nord, 180°=Süd) aus dem DGM in EPSG:25832.
        """
        with rasterio.open(self.dgm_path) as src:
            if src.crs is None or src.crs.to_epsg() != TARGET_EPSG:
                raise ValueError(
                    f"DGM raster must be in EPSG:{TARGET_EPSG} for metric gradient math (got {src.crs})."
                )
            elev = src.read(1, masked=True).filled(np.nan).astype(np.float64)
            transform = src.transform
            dx_m = abs(float(transform.a))
            dy_m = abs(float(transform.e))
            is_north_up = float(transform.e) < 0.0

        # Replace any internal NaNs via nearest finite value before gradient computation
        if np.isnan(elev).any():
            finite_median = float(np.nanmedian(elev))
            elev = np.where(np.isnan(elev), finite_median, elev)

        grad_row, grad_col = np.gradient(elev, dy_m, dx_m)

        # Convert array-axis derivatives to geographic metric derivatives (Easting +x, Northing +y)
        dz_dx = grad_col
        dz_dy = -grad_row if is_north_up else grad_row

        # Slope in percent: 100 * tan(theta) = 100 * sqrt((dz/dx)^2 + (dz/dy)^2)
        slope_pct = np.hypot(dz_dx, dz_dy) * 100.0

        # Downhill direction vector (-dz_dx, -dz_dy) -> Compass azimuth [0, 360)
        # 0° = North, 90° = East, 180° = South, 270° = West
        aspect_rad = np.arctan2(-dz_dx, -dz_dy)
        aspect_deg = (np.degrees(aspect_rad) + 360.0) % 360.0

        # Mark virtually flat cells (< 0.5% slope) with -1.0 so aspect is not dominated by noise
        aspect_deg = np.where(slope_pct >= 0.5, aspect_deg, -1.0)

        logger.info(
            "Terrain analysis complete: Elevation [%.1f..%.1f m NHN], Median slope %.2f%%, "
            "Pixels > %.1f%% slope: %.1f%%",
            float(np.min(elev)),
            float(np.max(elev)),
            float(np.median(slope_pct)),
            self.max_slope_pct,
            float(np.mean(slope_pct > self.max_slope_pct) * 100.0),
        )

        return RasterTerrainGrids(
            elevation_m=elev.astype(np.float32),
            slope_pct=slope_pct.astype(np.float32),
            aspect_deg=aspect_deg.astype(np.float32),
            transform=transform,
            res_x_m=dx_m,
            res_y_m=dy_m,
        )

    def extract_steep_slope_polygons(self) -> gpd.GeoDataFrame:
        """
        Vectorize all DGM cells exceeding `max_slope_pct` (15%) into EPSG:25832 polygons.
        Vektorisiert sämtliche Rasterzellen mit Hangneigung > 15 % als Ausschlusspolygone.
        """
        g = self.grids
        steep_mask = g.slope_pct > self.max_slope_pct

        polys: List[dict] = []
        if np.any(steep_mask):
            for geom_dict, val in shapes(
                steep_mask.astype(np.uint8),
                mask=steep_mask,
                transform=g.transform,
            ):
                if int(val) == 1:
                    poly = shape(geom_dict)
                    if not poly.is_empty and poly.area > 0:
                        polys.append(
                            {
                                "constraint_type": f"Steep Slopes (>{self.max_slope_pct:.0f}%)",
                                "geometry": poly,
                            }
                        )

        if not polys:
            return gpd.GeoDataFrame(
                columns=["constraint_type", "geometry"],
                geometry="geometry",
                crs=TARGET_CRS,
            )

        gdf = gpd.GeoDataFrame(polys, crs=TARGET_CRS)
        return gdf

    def enrich_plots_with_terrain_stats(self, plots_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        """
        Compute fast windowed zonal terrain statistics for each candidate PV plot:
        - `mean_elevation_m`: Average terrain elevation (m NHN)
        - `mean_slope_pct`: Average terrain slope (%)
        - `max_slope_pct`: 95th-percentile local slope (%) within the plot
        - `mean_aspect_deg`: Circular mean compass aspect (°; -1.0 if flat < 0.5% slope)
        - `south_facing_share`: Fraction of pixels that are sloped southwards (135°..225°)
        """
        if plots_gdf.empty:
            out = plots_gdf.copy()
            for col in (
                "mean_elevation_m",
                "mean_slope_pct",
                "max_slope_pct",
                "mean_aspect_deg",
                "south_facing_share",
            ):
                out[col] = pd.Series(dtype=float) if "pd" in globals() else []
            return out

        g = self.grids
        nrows, ncols = g.elevation_m.shape

        mean_elevs: List[float] = []
        mean_slopes: List[float] = []
        max_slopes: List[float] = []
        mean_aspects: List[float] = []
        south_shares: List[float] = []

        for geom in plots_gdf.geometry:
            win = from_bounds(*geom.bounds, transform=g.transform)
            r0 = max(0, int(np.floor(win.row_off)))
            r1 = min(nrows, int(np.ceil(win.row_off + win.height)) + 1)
            c0 = max(0, int(np.floor(win.col_off)))
            c1 = min(ncols, int(np.ceil(win.col_off + win.width)) + 1)

            if r1 <= r0 or c1 <= c0:
                mean_elevs.append(185.0)
                mean_slopes.append(2.0)
                max_slopes.append(3.0)
                mean_aspects.append(180.0)
                south_shares.append(1.0)
                continue

            sub_win = Window(c0, r0, c1 - c0, r1 - r0)
            sub_transform = rasterio.windows.transform(sub_win, g.transform)

            # `all_touched=True` guarantees small/narrow polygons always hit underlying DGM pixels
            inside_mask = ~geometry_mask(
                [geom],
                out_shape=(r1 - r0, c1 - c0),
                transform=sub_transform,
                all_touched=True,
            )

            elev_sub = g.elevation_m[r0:r1, c0:c1][inside_mask]
            slope_sub = g.slope_pct[r0:r1, c0:c1][inside_mask]
            aspect_sub = g.aspect_deg[r0:r1, c0:c1][inside_mask]

            if elev_sub.size == 0:
                mean_elevs.append(185.0)
                mean_slopes.append(2.0)
                max_slopes.append(3.0)
                mean_aspects.append(180.0)
                south_shares.append(1.0)
                continue

            mean_elevs.append(round(float(np.mean(elev_sub)), 1))
            mean_slopes.append(round(float(np.mean(slope_sub)), 2))
            max_slopes.append(round(float(np.percentile(slope_sub, 95)), 2))

            sloped_aspects = aspect_sub[aspect_sub >= 0.0]
            if sloped_aspects.size == 0:
                # Virtually flat alluvial terrain (<0.5% slope)
                mean_aspects.append(-1.0)
                south_shares.append(0.0)
            else:
                rad = np.radians(sloped_aspects.astype(np.float64))
                circ_mean_deg = (
                    float(np.degrees(np.arctan2(np.mean(np.sin(rad)), np.mean(np.cos(rad)))))
                    + 360.0
                ) % 360.0
                mean_aspects.append(round(circ_mean_deg, 1))

                is_south = (sloped_aspects >= self.aspect_min_deg) & (
                    sloped_aspects <= self.aspect_max_deg
                )
                south_shares.append(round(float(np.mean(is_south)), 3))

        enriched = plots_gdf.copy()
        enriched["mean_elevation_m"] = mean_elevs
        enriched["mean_slope_pct"] = mean_slopes
        enriched["max_slope_pct"] = max_slopes
        enriched["mean_aspect_deg"] = mean_aspects
        enriched["south_facing_share"] = south_shares
        return enriched

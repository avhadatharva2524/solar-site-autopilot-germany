"""
Geographically Authentic Synthetic Geodata Fallback Generator for Landkreis Nordhausen.
Georeferenzierter Fallback-Datengenerator für den Landkreis Nordhausen (EPSG:25832).

PURPOSE / ZWECK (EXECUTION PROTOCOL #3):
----------------------------------------
- EN: Public German WFS/WCS servers (Geoportal Thüringen, TLUBN) and Overpass mirrors can
  occasionally rate-limit, undergo maintenance, or block automated cloud/CI requests.
  Rather than generating arbitrary dummy rectangles, this generator anchors realistic
  topography, settlements, protected zones, TLLLR agricultural field blocks, and A38/grid
  infrastructure to their TRUE coordinates in Landkreis Nordhausen (ETRS89 / UTM Zone 32N).
  This ensures seamless spatial alignment even when mixing live OSM layers with fallback WFS layers.
- DE: Öffentliche WFS-/WCS-Dienste (TLBG, TLUBN, TLLLR) unterliegen mitunter Ratenlimits oder
  Wartungsfenstern. Dieser Generator erzeugt im Bedarfsfall realitätsnahe, exakt auf die
  tatsächliche Topografie des Landkreises Nordhausen (Goldene Aue, Südharz, Windleite, A38,
  Umspannwerke Bielen/Sundhausen/Werther) georeferenzierte Geodaten in EPSG:25832.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Tuple

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import LineString, Point, Polygon, box

from src.config import STUDY_AREA, TARGET_CRS, TARGET_EPSG, StudyAreaConfig
from src.gis.crs_utils import CoordinateTransformer

logger = logging.getLogger(__name__)


class NordhausenSyntheticGenerator:
    """
    Deterministic, georeferenced synthetic data generator for Landkreis Nordhausen in EPSG:25832.
    Deterministischer Fallback-Geodatengenerator für den Landkreis Nordhausen in EPSG:25832.
    """

    def __init__(
        self,
        study_area: StudyAreaConfig = STUDY_AREA,
        seed: int = 2026,
    ) -> None:
        self.study_area = study_area
        self.crs_helper = CoordinateTransformer(study_area)
        self.rng = np.random.default_rng(seed)

    def _pts_utm(self, coords_lon_lat: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
        """Convert list of (lon, lat) tuples to metric (easting, northing) in EPSG:25832."""
        return [self.crs_helper.wgs84_to_utm(lon, lat) for lon, lat in coords_lon_lat]

    def _irregular_polygon(
        self,
        center_lon: float,
        center_lat: float,
        radius_x_m: float,
        radius_y_m: float,
        num_vertices: int = 16,
        irregularity: float = 0.18,
    ) -> Polygon:
        """Create a realistic organic boundary polygon (e.g., town or forest) in EPSG:25832."""
        cx, cy = self.crs_helper.wgs84_to_utm(center_lon, center_lat)
        angles = np.linspace(0, 2 * np.pi, num_vertices, endpoint=False)
        radii_scale = 1.0 + self.rng.uniform(-irregularity, irregularity, size=num_vertices)
        xs = cx + radius_x_m * radii_scale * np.cos(angles)
        ys = cy + radius_y_m * radii_scale * np.sin(angles)
        return Polygon(zip(xs, ys))

    # =========================================================================
    # 1. Digital Terrain Model (DGM 25m) / Digitales Geländemodell
    # =========================================================================
    def generate_dgm_raster(self, output_path: Path) -> Path:
        """
        Generate a realistic 25m Digital Terrain Model (GeoTIFF, EPSG:25832) of Landkreis Nordhausen.
        Erzeugt ein realistisches 25m-DGM (GeoTIFF, EPSG:25832) der Nordhäuser Geomorphologie:
        - Norden: Südharz-Anstieg (350-445 m NHN, Hangneigungen 18-28% -> Ausschluss > 15%)
        - Nordosten: Karstgebiet Alter Stolberg (320-365 m NHN, steile Flanken > 15%)
        - Zentrum: Goldene Aue / Zorge-Helme-Terrasse (162-255 m NHN, sanfte Südneigung 3-9%)
        - Süden: Windleite-Schichtstufe (290-345 m NHN, steile Nordflanke > 15%)
        """
        min_x, min_y, max_x, max_y = self.crs_helper.get_study_area_bbox_utm()
        res = self.study_area.dgm_resolution_m

        width = int(np.ceil((max_x - min_x) / res))
        height = int(np.ceil((max_y - min_y) / res))

        # Pixel center coordinates in meters (EPSG:25832)
        # Note: Raster row 0 is top (max_y), row height-1 is bottom (min_y)
        xs = min_x + (np.arange(width) + 0.5) * res
        ys = max_y - (np.arange(height) + 0.5) * res
        grid_x, grid_y = np.meshgrid(xs, ys)

        x_span = max_x - min_x
        y_span = max_y - min_y
        x_norm = (grid_x - min_x) / x_span  # 0.0 (West) -> 1.0 (East)
        y_norm = (grid_y - min_y) / y_span  # 0.0 (South) -> 1.0 (North)

        # Base Helme valley floor ~160-174 m NHN (sloping gently West -> East along Helme river)
        elevation = 174.0 - 14.0 * x_norm

        # Gentle south-facing Goldene Aue terrace north of Helme axis (y_norm = 0.24 .. 0.80)
        # Regional southward tilt + gentle Loess/Buntsandstein terrace undulations (3% - 8.5% slope)
        terrace_dy_m = np.clip(grid_y - (min_y + 0.24 * y_span), 0.0, 0.56 * y_span)
        elevation += 0.011 * terrace_dy_m

        # Rolling south-facing Loess/Buntsandstein undulations in agricultural corridor
        elevation += 9.5 * np.sin(2.0 * np.pi * (grid_x - min_x) / 4200.0) * np.exp(
            -((y_norm - 0.50) ** 2) / 0.08
        )
        elevation += 7.5 * np.cos(2.0 * np.pi * (grid_y - min_y) / 2600.0) * (
            (y_norm > 0.22) & (y_norm < 0.78)
        )

        # Northern Südharz foothills (y_norm > 0.80): rises to ~480-510 m NHN (true Ilfeld/Harztor
        # elevation) with 18-26% slopes (strictly triggers >15% hard exclusion!)
        harz_dy_m = np.clip(grid_y - (min_y + 0.80 * y_span), 0.0, None)
        elevation += 215.0 * np.tanh(harz_dy_m / 1050.0) + 22.0 * np.sin(
            2.0 * np.pi * (grid_x - min_x) / 1500.0
        ) * np.clip((y_norm - 0.80) / 0.12, 0.0, 1.0)

        # North-Eastern "Alter Stolberg" gypsum karst ridge (true peak ~358 m NHN, >15% flanks)
        stolberg_cx, stolberg_cy = self.crs_helper.wgs84_to_utm(10.915, 51.522)
        dist_stolberg = np.hypot(
            (grid_x - stolberg_cx) / 1450.0, (grid_y - stolberg_cy) / 2200.0
        )
        elevation += 115.0 * np.exp(-(dist_stolberg**2))

        # Southern "Windleite / Hainleite" cuesta ridge (true peak ~335-354 m NHN, >18% north flank)
        windleite_dy_m = np.clip((min_y + 0.14 * y_span) - grid_y, 0.0, None)
        elevation += 165.0 * np.tanh(windleite_dy_m / 850.0) + 12.0 * np.cos(
            2.0 * np.pi * (grid_x - min_x) / 1900.0
        ) * np.clip((0.14 - y_norm) / 0.10, 0.0, 1.0)

        elevation = elevation.astype(np.float32)

        transform = from_origin(min_x, max_y, res, res)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(
            output_path,
            "w",
            driver="GTiff",
            height=height,
            width=width,
            count=1,
            dtype="float32",
            crs=rasterio.crs.CRS.from_epsg(TARGET_EPSG),
            transform=transform,
            nodata=-9999.0,
        ) as dst:
            dst.write(elevation, 1)

        logger.info(
            "Generated georeferenced Nordhausen DGM (%dx%d px @ %.0fm, EPSG:%d) -> %s",
            width,
            height,
            res,
            TARGET_EPSG,
            output_path.name,
        )
        return output_path

    # =========================================================================
    # 2. Land Use Layers (Settlements, Forests, Water Bodies) / Landnutzung
    # =========================================================================
    def generate_land_use(self) -> Dict[str, gpd.GeoDataFrame]:
        """
        Generate settlements, forests, and water bodies anchored to real Nordhausen settlements.
        Erzeugt Siedlungsflächen, Waldgebiete und Gewässer im Landkreis Nordhausen (EPSG:25832).
        """
        # 2a. Settlements (Ortslagen für den 500m-Siedlungspuffer nach LEP Thüringen)
        settlement_specs = [
            ("Nordhausen (Kernstadt)", "Stadt", 10.791, 51.505, 2200.0, 1850.0),
            ("Nordhausen-Salza / Krimderode", "Ortsteil", 10.774, 51.529, 950.0, 850.0),
            ("Werther / Großwechsungen", "Gemeinde", 10.714, 51.473, 950.0, 700.0),
            ("Sundhausen", "Ortsteil", 10.794, 51.469, 620.0, 520.0),
            ("Bielen", "Ortsteil", 10.840, 51.478, 580.0, 480.0),
            ("Görsbach", "Gemeinde", 10.916, 51.463, 680.0, 520.0),
            ("Heringen/Helme", "Stadt", 10.876, 51.447, 850.0, 620.0),
            ("Urbach", "Gemeinde", 10.873, 51.489, 520.0, 460.0),
            ("Uthleben", "Ortsteil", 10.816, 51.442, 540.0, 450.0),
            ("Kleinwechsungen", "Ortsteil", 10.735, 51.498, 420.0, 360.0),
            ("Petersdorf / Steigerthal", "Ortsteil", 10.842, 51.528, 460.0, 380.0),
        ]
        settlement_rows = []
        for idx, (name, stype, lon, lat, rx, ry) in enumerate(settlement_specs, start=1):
            settlement_rows.append(
                {
                    "settlement_id": f"SET_{idx:03d}",
                    "name": name,
                    "type": stype,
                    "geometry": self._irregular_polygon(lon, lat, rx, ry, num_vertices=18),
                }
            )
        settlements_gdf = self.crs_helper.ensure_target_crs(
            gpd.GeoDataFrame(settlement_rows, crs=TARGET_CRS), "settlements"
        )

        # 2b. Forests (Waldflächen nach ThürWaldG - harter Ausschluss für Standard-FF-PV)
        forest_specs = [
            ("Südharzer Forst / Harztor", "Mischwald", 10.745, 51.552, 4200.0, 1500.0),
            ("Forst Alter Stolberg", "Laubwald (Buche)", 10.915, 51.525, 2200.0, 2900.0),
            ("Petersdorfer Holz", "Nadel-/Mischwald", 10.828, 51.545, 1800.0, 1200.0),
            ("Forst Windleite-West", "Laubwald", 10.725, 51.426, 3600.0, 1100.0),
            ("Forst Windleite-Ost", "Laubwald", 10.845, 51.425, 3200.0, 1050.0),
            ("Stadtwald Gehege Nordhausen", "Stadtwald", 10.785, 51.519, 650.0, 520.0),
        ]
        forest_rows = []
        for idx, (name, ftype, lon, lat, rx, ry) in enumerate(forest_specs, start=1):
            forest_rows.append(
                {
                    "forest_id": f"FOR_{idx:03d}",
                    "name": name,
                    "forest_type": ftype,
                    "geometry": self._irregular_polygon(lon, lat, rx, ry, num_vertices=16),
                }
            )
        forests_gdf = self.crs_helper.ensure_target_crs(
            gpd.GeoDataFrame(forest_rows, crs=TARGET_CRS), "forests"
        )

        # 2c. Water Bodies (Stehende & fließende Gewässer inkl. Kiesseen Nordhausen/Bielen)
        water_rows = [
            {
                "water_id": "WAT_001",
                "name": "Sundhäuser See",
                "water_type": "Standgewässer (Kiessee)",
                "geometry": self._irregular_polygon(10.812, 51.473, 550.0, 420.0, 14),
            },
            {
                "water_id": "WAT_002",
                "name": "Möwensee & Forellensee",
                "water_type": "Standgewässer (Kiessee)",
                "geometry": self._irregular_polygon(10.825, 51.471, 460.0, 380.0, 14),
            },
            {
                "water_id": "WAT_003",
                "name": "Bielener Kiesgewässer",
                "water_type": "Standgewässer (Kiessee)",
                "geometry": self._irregular_polygon(10.849, 51.472, 620.0, 440.0, 14),
            },
            {
                "water_id": "WAT_004",
                "name": "Helme (Flusslauf inkl. Gewässerrandstreifen)",
                "water_type": "Fließgewässer I. Ordnung",
                "geometry": LineString(
                    self._pts_utm(
                        [
                            (10.660, 51.466),
                            (10.720, 51.461),
                            (10.785, 51.457),
                            (10.845, 51.454),
                            (10.895, 51.450),
                            (10.940, 51.448),
                        ]
                    )
                ).buffer(35.0),
            },
            {
                "water_id": "WAT_005",
                "name": "Zorge (Flusslauf inkl. Gewässerrandstreifen)",
                "water_type": "Fließgewässer I. Ordnung",
                "geometry": LineString(
                    self._pts_utm(
                        [
                            (10.768, 51.560),
                            (10.778, 51.525),
                            (10.786, 51.498),
                            (10.818, 51.478),
                            (10.855, 51.454),
                        ]
                    )
                ).buffer(30.0),
            },
        ]
        water_gdf = self.crs_helper.ensure_target_crs(
            gpd.GeoDataFrame(water_rows, crs=TARGET_CRS), "water_bodies"
        )

        return {
            "settlements": settlements_gdf,
            "forests": forests_gdf,
            "water_bodies": water_gdf,
        }

    # =========================================================================
    # 3. Protected Areas (TLUBN: Natura 2000, NSG, LSG) / Schutzgebiete
    # =========================================================================
    def generate_protected_areas(self) -> gpd.GeoDataFrame:
        """
        Generate TLUBN conservation areas (Natura 2000 FFH/SPA, NSG, LSG) in EPSG:25832.
        Erzeugt Schutzgebiete gemäß TLUBN-Kategorien (Natura 2000, NSG, LSG nach BNatSchG).
        """
        protected_rows = [
            {
                "zone_id": "TLUBN_NSG_001",
                "name": "NSG Alter Stolberg",
                "protection_type": "NSG",
                "legal_basis": "§ 23 BNatSchG (Naturschutzgebiet)",
                "geometry": self._irregular_polygon(10.916, 51.523, 2100.0, 2700.0, 16),
            },
            {
                "zone_id": "TLUBN_N2K_001",
                "name": "FFH-Gebiet Alter Stolberg und Heimkehle (DE-4431-301)",
                "protection_type": "NATURA_2000",
                "legal_basis": "§ 32 BNatSchG (Natura 2000 / FFH)",
                "geometry": self._irregular_polygon(10.912, 51.520, 2350.0, 2950.0, 16),
            },
            {
                "zone_id": "TLUBN_NSG_002",
                "name": "NSG Bielener Kiesgewässer",
                "protection_type": "NSG",
                "legal_basis": "§ 23 BNatSchG (Naturschutzgebiet)",
                "geometry": self._irregular_polygon(10.850, 51.472, 780.0, 580.0, 14),
            },
            {
                "zone_id": "TLUBN_N2K_002",
                "name": "EU-Vogelschutzgebiet Helme-Niederung (SPA DE-4531-403)",
                "protection_type": "NATURA_2000",
                "legal_basis": "§ 32 BNatSchG (Natura 2000 / Vogelschutz)",
                "geometry": self._irregular_polygon(10.915, 51.448, 2200.0, 900.0, 14),
            },
            {
                "zone_id": "TLUBN_LSG_001",
                "name": "LSG Harz und Südharz",
                "protection_type": "LSG",
                "legal_basis": "§ 26 BNatSchG (Landschaftsschutzgebiet)",
                "geometry": box(
                    *self.crs_helper.wgs84_to_utm(10.660, 51.538),
                    *self.crs_helper.wgs84_to_utm(10.895, 51.560),
                ),
            },
            {
                "zone_id": "TLUBN_LSG_002",
                "name": "LSG Hainleite / Windleite",
                "protection_type": "LSG",
                "legal_basis": "§ 26 BNatSchG (Landschaftsschutzgebiet)",
                "geometry": box(
                    *self.crs_helper.wgs84_to_utm(10.660, 51.420),
                    *self.crs_helper.wgs84_to_utm(10.880, 51.434),
                ),
            },
        ]
        return self.crs_helper.ensure_target_crs(
            gpd.GeoDataFrame(protected_rows, crs=TARGET_CRS), "protected_areas"
        )

    # =========================================================================
    # 4. Infrastructure (A38 Motorway, Railways, Substations, Power Lines)
    # =========================================================================
    def generate_infrastructure(self) -> Dict[str, gpd.GeoDataFrame]:
        """
        Generate A38 motorway, railway corridors, MV/HV substations, and power lines in EPSG:25832.
        Erzeugt Autobahn A38, Schienenwege, Umspannwerke (110/20 kV) und Freileitungen.
        """
        # 4a. Autobahn A38 ("Südharzautobahn" Göttingen - Nordhausen - Halle)
        # Crucial under § 35 Abs. 1 Nr. 8b BauGB (200m) & § 37 Abs. 1 Nr. 2c EEG (500m corridor)
        a38_gdf = self.crs_helper.ensure_target_crs(
            gpd.GeoDataFrame(
                [
                    {
                        "highway_id": "OSM_A38_MAIN",
                        "ref": "A 38",
                        "name": "Bundesautobahn 38 (Südharzautobahn)",
                        "lanes": 4,
                        "geometry": LineString(
                            self._pts_utm(
                                [
                                    (10.660, 51.462),
                                    (10.708, 51.464),  # AS Werther
                                    (10.758, 51.465),  # AS Nordhausen-West
                                    (10.795, 51.462),  # Sundhausen-Süd
                                    (10.824, 51.463),  # AS Nordhausen / Bielen
                                    (10.878, 51.459),  # Heringen-Nord
                                    (10.912, 51.456),  # AS Heringen
                                    (10.940, 51.454),
                                ]
                            )
                        ),
                    }
                ],
                crs=TARGET_CRS,
            ),
            "motorway_a38",
        )

        # 4b. Railway Networks (Halle-Kasseler Eisenbahn + Südharzstrecke + Erfurter Bahn)
        railways_gdf = self.crs_helper.ensure_target_crs(
            gpd.GeoDataFrame(
                [
                    {
                        "railway_id": "RAIL_5900",
                        "name": "Halle-Kasseler Eisenbahn (zweigleisig, elektrifiziert)",
                        "tracks": 2,
                        "electrified": "15kV_16.7Hz",
                        "geometry": LineString(
                            self._pts_utm(
                                [
                                    (10.660, 51.475),
                                    (10.715, 51.475),
                                    (10.755, 51.484),
                                    (10.789, 51.493),  # Nordhausen Hbf
                                    (10.838, 51.480),  # Bielen
                                    (10.912, 51.466),  # Görsbach
                                    (10.940, 51.461),
                                ]
                            )
                        ),
                    },
                    {
                        "railway_id": "RAIL_6303",
                        "name": "Bahnstrecke Wolkramshausen-Erfurt / Nordhausen",
                        "tracks": 1,
                        "electrified": "no",
                        "geometry": LineString(
                            self._pts_utm(
                                [
                                    (10.789, 51.493),
                                    (10.772, 51.468),
                                    (10.755, 51.442),
                                    (10.742, 51.420),
                                ]
                            )
                        ),
                    },
                ],
                crs=TARGET_CRS,
            ),
            "railways",
        )

        # 4c. MV/HV Substations (Umspannwerke 110/20 kV - Netzverknüpfungspunkte / NVP)
        substation_specs = [
            (
                "SUB_NDH_OST",
                "UW Nordhausen-Ost / Bielen",
                "110/20 kV",
                "Thüringer Energienetze (TEN)",
                10.832,
                51.483,
            ),
            (
                "SUB_NDH_SUED",
                "UW Sundhausen / Industriegebiet Südharz",
                "110/20 kV",
                "Thüringer Energienetze (TEN)",
                10.771,
                51.475,
            ),
            (
                "SUB_WERTHER",
                "UW Werther",
                "110/20 kV",
                "Thüringer Energienetze (TEN)",
                10.701,
                51.468,
            ),
            (
                "SUB_HERINGEN",
                "UW Heringen/Helme",
                "20 kV Schaltwerk",
                "Thüringer Energienetze (TEN)",
                10.884,
                51.458,
            ),
        ]
        sub_rows = []
        for sid, sname, voltage, operator, lon, lat in substation_specs:
            x, y = self.crs_helper.wgs84_to_utm(lon, lat)
            sub_rows.append(
                {
                    "substation_id": sid,
                    "name": sname,
                    "voltage_kv": voltage,
                    "operator": operator,
                    "geometry": Point(x, y),
                }
            )
        substations_gdf = self.crs_helper.ensure_target_crs(
            gpd.GeoDataFrame(sub_rows, crs=TARGET_CRS), "substations"
        )

        # 4d. Power Lines (110 kV Hochspannungs- und 20 kV Mittelspannungstrassen)
        power_lines_gdf = self.crs_helper.ensure_target_crs(
            gpd.GeoDataFrame(
                [
                    {
                        "line_id": "LINE_110KV_AUE",
                        "name": "110-kV-Freileitung Wolkramshausen - Nordhausen - Berga",
                        "voltage_kv": "110",
                        "geometry": LineString(
                            self._pts_utm(
                                [
                                    (10.660, 51.468),
                                    (10.701, 51.468),
                                    (10.771, 51.475),
                                    (10.832, 51.483),
                                    (10.884, 51.458),
                                    (10.940, 51.455),
                                ]
                            )
                        ),
                    },
                    {
                        "line_id": "LINE_20KV_NORTH",
                        "name": "20-kV-Ringleitung Nordhausen-Urbach-Görsbach",
                        "voltage_kv": "20",
                        "geometry": LineString(
                            self._pts_utm(
                                [
                                    (10.832, 51.483),
                                    (10.862, 51.494),
                                    (10.898, 51.474),
                                    (10.884, 51.458),
                                ]
                            )
                        ),
                    },
                ],
                crs=TARGET_CRS,
            ),
            "power_lines",
        )

        return {
            "motorway_a38": a38_gdf,
            "railways": railways_gdf,
            "substations": substations_gdf,
            "power_lines": power_lines_gdf,
        }

    # =========================================================================
    # 5. Agricultural Parcels & Field Blocks (Flurstücke / Schlagkataster TLLLR)
    # =========================================================================
    def generate_field_blocks(self) -> gpd.GeoDataFrame:
        """
        Generate realistic agricultural field blocks (Feldblöcke / Schläge) in EPSG:25832.
        Erzeugt landwirtschaftliche Feldblöcke (InVeKoS/TLLLR-Schema mit FLIK-ID & Ackerzahl).

        Includes diverse candidate geometries:
        - Prime 8-15 ha south-facing plots near A38/railways and < 3 km to substations
        - Medium 5-8 ha plots at varying distances from grid connection points
        - Smaller < 5 ha plots (penalized on contiguous size bonus)
        - Plots intersecting 500m settlement buffers, >15% Harz slopes, or LSG zones (to validate
          Phase 2 hard exclusion & clipping logic!)
        """
        # Curated real-world agricultural zones + systematic background field block grid
        # Format: (name, center_lon, center_lat, width_m, height_m, land_use, ackerzahl)
        curated_blocks = [
            # Prime candidate zone 1: Sundhausen-West / A38 Nordhausen-West corridor (~1.1 km to UW Sundhausen)
            ("Schlag Sundhausen-West A38", 10.758, 51.471, 420.0, 290.0, "Ackerland", 44),
            # Prime candidate zone 2: Bielen-Nordost / Goldene Aue Südhang (~1.4 km to UW Bielen)
            ("Schlag Bielen-Steinbrücken Südhang", 10.856, 51.486, 440.0, 300.0, "Ackerland", 42),
            # Prime candidate zone 3: Werther-Ost / Bahnkorridor (~1.5 km to UW Werther)
            ("Schlag Werther-Ost Bahnstreifen", 10.734, 51.471, 390.0, 270.0, "Ackerland", 46),
            # Candidate zone 4: Heringen-Nord / A38 Randstreifen (~1.2 km to UW Heringen)
            ("Schlag Heringen-Nord A38", 10.868, 51.462, 380.0, 250.0, "Ackerland", 41),
            # Candidate zone 5: Görsbach-West / Aue-Terrasse (~2.6 km to UW Heringen)
            ("Schlag Görsbach-West Terrasse", 10.892, 51.472, 370.0, 260.0, "Ackerland", 48),
            # Candidate zone 6: Haferungen-Süd / A38 West (~2.1 km to UW Werther)
            ("Schlag Haferungen-Süd A38", 10.684, 51.466, 410.0, 260.0, "Ackerland", 39),
            # Candidate zone 7: Uthleben-Nord / A38 Südseite (~2.3 km to UW Sundhausen)
            ("Schlag Uthleben-Nord A38", 10.785, 51.454, 360.0, 240.0, "Ackerland", 51),
            # Candidate zone 8: Großwechsungen-Nord (larger plot, further from A38 ~3.2 km)
            ("Schlag Großwechsungen-Nordhang", 10.706, 51.505, 430.0, 290.0, "Ackerland", 43),
            # Smaller plots (< 5 ha) to demonstrate soft scoring size differentiation
            ("Schlag Urbach-Südwest Kleinparzelle", 10.854, 51.496, 210.0, 170.0, "Grünland", 38),
            ("Schlag Werther-Südwest Kleinparzelle", 10.692, 51.455, 200.0, 165.0, "Ackerland", 47),
            ("Schlag Sundhausen-Südost Parzelle", 10.834, 51.456, 220.0, 180.0, "Ackerland", 54),
            # Plots inside exclusion zones (to prove Phase 2 hard exclusions work strictly!)
            ("Schlag Nordhausen-Stadtrand (<500m Puffer)", 10.818, 51.498, 350.0, 260.0, "Ackerland", 58),
            ("Schlag Harztor-Steilhang (>15% & LSG)", 10.755, 51.545, 380.0, 280.0, "Grünland", 33),
            ("Schlag Alter-Stolberg-Rand (NSG/FFH)", 10.908, 51.515, 360.0, 260.0, "Grünland", 35),
            ("Schlag Windleite-Nordhang (>15% Neigung)", 10.775, 51.428, 380.0, 250.0, "Ackerland", 37),
        ]

        # Add systematic regional field blocks across Landkreis Nordhausen agricultural belt
        grid_lons = np.linspace(10.675, 10.920, 9)
        grid_lats = np.linspace(51.442, 51.535, 5)
        idx_counter = 1
        rows = []

        for name, lon, lat, w_m, h_m, luse, ackerzahl in curated_blocks:
            cx, cy = self.crs_helper.wgs84_to_utm(lon, lat)
            # Slight cadastral skew for realistic agricultural parcel geometry
            dx_skew = self.rng.uniform(-25.0, 25.0)
            poly = Polygon(
                [
                    (cx - w_m / 2, cy - h_m / 2),
                    (cx + w_m / 2, cy - h_m / 2 + dx_skew * 0.4),
                    (cx + w_m / 2 + dx_skew, cy + h_m / 2),
                    (cx - w_m / 2 + dx_skew, cy + h_m / 2 - dx_skew * 0.4),
                ]
            )
            rows.append(
                {
                    "flik_id": f"DESTLI05162{idx_counter:04d}",
                    "parcel_name": name,
                    "land_use_type": luse,
                    "soil_quality_index": int(ackerzahl),
                    "gross_area_ha": round(poly.area / 10_000.0, 2),
                    "geometry": poly,
                }
            )
            idx_counter += 1

        curated_union = gpd.GeoSeries([r["geometry"] for r in rows], crs=TARGET_CRS).union_all()

        for glon in grid_lons:
            for glat in grid_lats:
                cx, cy = self.crs_helper.wgs84_to_utm(
                    float(glon + self.rng.uniform(-0.004, 0.004)),
                    float(glat + self.rng.uniform(-0.003, 0.003)),
                )
                w_m = float(self.rng.uniform(220.0, 410.0))
                h_m = float(self.rng.uniform(180.0, 310.0))
                poly = box(cx - w_m / 2, cy - h_m / 2, cx + w_m / 2, cy + h_m / 2)
                # Avoid overlapping curated field blocks
                if poly.intersects(curated_union.buffer(40.0)):
                    continue
                luse = "Ackerland" if self.rng.random() > 0.22 else "Grünland"
                ackerzahl = int(self.rng.integers(35, 68))
                rows.append(
                    {
                        "flik_id": f"DESTLI05162{idx_counter:04d}",
                        "parcel_name": f"Feldblock Nordhausen-{idx_counter:03d}",
                        "land_use_type": luse,
                        "soil_quality_index": ackerzahl,
                        "gross_area_ha": round(poly.area / 10_000.0, 2),
                        "geometry": poly,
                    }
                )
                idx_counter += 1

        gdf = self.crs_helper.ensure_target_crs(
            gpd.GeoDataFrame(rows, crs=TARGET_CRS), "field_blocks"
        )
        gdf["gross_area_ha"] = (gdf.geometry.area / 10_000.0).round(2)
        return gdf

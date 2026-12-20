"""
Phase 1: Modular Geospatial Data Ingestion & Preprocessing Pipeline (Landkreis Nordhausen).
Phase 1: Modulare Geodaten-Akquise & Vorverarbeitung für den Landkreis Nordhausen (EPSG:25832).

ARCHITECTURE & FALLBACK STRATEGY (EXECUTION PROTOCOL #1, #3, #4):
-----------------------------------------------------------------
- EN: Object-oriented ingestion pipeline with a 3-tier resilience hierarchy:
    Tier 1: Official Thuringian Open-Data WFS/WCS (Geoportal Thüringen / TLBG ATKIS Basis-DLM /
            TLLLR Digitale Feldblockkarte `agrar:DFK_VIEW_F` / TLUBN Schutzgebiete WFS) using
            strict OGC WFS 2.0.0 EPSG URN (`urn:ogc:def:crs:EPSG::25832`), plus OpenStreetMap
            Overpass API for grid & transport infrastructure.
    Tier 2: Secondary real geodata failover (e.g., Official TLBG ATKIS `dlm:AX_BAHNSTRECKE`,
            `dlm:AX_LEITUNG`, `dlm:AX_STRASSE` [Widmung 1301 = BAB A38], and `AX_INDUSTRIEUNDGEWERBEFLAECHE`
            [Funktion 2523 = Umspannwerk] whenever public Overpass mirrors are congested, and
            vice-versa OSM Overpass landuse if state WFS is unreachable).
    Tier 3: Geographically accurate synthetic Landkreis Nordhausen fallback data (EPSG:25832)
            so the pipeline remains 100% deterministic and self-contained offline or in CI.
- DE: Objektorientierte Datenpipeline mit dreistufiger Ausfallsicherheit (1. Amtliche WFS/WCS
  des Freistaats Thüringen [TLBG, TLLLR, TLUBN] & OSM Overpass API, 2. Gegenseitiges Realdaten-
  Failover zwischen ATKIS Basis-DLM und OSM, 3. Georeferenzierter Nordhausen-Fallback). Alle
  Layer werden strikt nach ETRS89 / UTM Zone 32N (EPSG:25832) transformiert und validiert.
"""

from __future__ import annotations

import io
import json
import logging
import time
import warnings
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import geopandas as gpd
import pandas as pd
import rasterio
import requests
from shapely.geometry import LineString, Point, Polygon

from src.config import (
    API_ENDPOINTS,
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    STUDY_AREA,
    TARGET_CRS,
    TARGET_EPSG,
    WGS84_CRS,
    APIEndpoints,
    StudyAreaConfig,
)
from src.gis.crs_utils import CoordinateTransformer
from src.gis.synthetic_fallback import NordhausenSyntheticGenerator

logger = logging.getLogger(__name__)

# OGC WFS 2.0.0 URN required by German AdV / GDI-Th MapServer & Deegree endpoints
OGC_URN_EPSG25832 = f"urn:ogc:def:crs:EPSG::{TARGET_EPSG}"


@dataclass
class IngestionRecord:
    """Audit metadata record for each ingested geospatial dataset."""

    layer_name: str
    category: str
    source_tier: str  # "LIVE_OFFICIAL_WFS_WCS", "LIVE_OSM_OVERPASS", or "SYNTHETIC_FALLBACK"
    source_detail: str
    crs: str
    feature_or_pixel_count: str
    output_file: str
    elapsed_seconds: float


@dataclass
class Phase1DataBundle:
    """
    Strongly-typed container holding all Phase 1 preprocessed datasets in EPSG:25832.
    Typisierter Datencontainer aller aufbereiteten Phase-1-Geodaten in EPSG:25832.
    """

    dgm_path: Path
    settlements: gpd.GeoDataFrame
    forests: gpd.GeoDataFrame
    water_bodies: gpd.GeoDataFrame
    field_blocks: gpd.GeoDataFrame
    protected_areas: gpd.GeoDataFrame
    substations: gpd.GeoDataFrame
    power_lines: gpd.GeoDataFrame
    motorway_a38: gpd.GeoDataFrame
    railways: gpd.GeoDataFrame
    records: List[IngestionRecord] = field(default_factory=list)


class BaseGeoIngestor:
    """
    Abstract base class providing HTTP session management, OGC WFS 2.0.0 / Overpass parsing,
    and strict EPSG:25832 validation.
    """

    def __init__(
        self,
        study_area: StudyAreaConfig = STUDY_AREA,
        endpoints: APIEndpoints = API_ENDPOINTS,
        raw_dir: Path = DATA_RAW_DIR,
        processed_dir: Path = DATA_PROCESSED_DIR,
        offline_mode: bool = False,
    ) -> None:
        self.study_area = study_area
        self.endpoints = endpoints
        self.raw_dir = raw_dir
        self.processed_dir = processed_dir
        self.offline_mode = offline_mode

        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)

        self.crs_helper = CoordinateTransformer(study_area)
        self.fallback_gen = NordhausenSyntheticGenerator(study_area)

        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": (
                    "PVPlannerNordhausen/1.0 "
                    "(Utility-Scale PV GIS Screening; Landkreis Nordhausen; Python requests)"
                ),
            }
        )

    @property
    def timeout(self) -> Tuple[int, int]:
        return (self.endpoints.connect_timeout_s, self.endpoints.read_timeout_s)

    def discover_wfs_typenames(self, wfs_url: str, keywords: List[str]) -> List[str]:
        """
        Parse WFS 2.0.0 GetCapabilities XML via ElementTree to discover FeatureType names.
        Parst das WFS-GetCapabilities-XML zur dynamischen Erkennung verfügbarer FeatureTypes.
        """
        if self.offline_mode:
            return []
        try:
            resp = self.session.get(
                wfs_url,
                params={"SERVICE": "WFS", "REQUEST": "GetCapabilities"},
                timeout=self.timeout,
            )
            if resp.status_code != 200 or not resp.content:
                return []
            root = ET.fromstring(resp.content)
            matched: List[str] = []
            for elem in root.iter():
                if elem.tag.endswith("FeatureType"):
                    ft_name = None
                    for child in elem:
                        if child.tag.endswith("Name") and child.text:
                            ft_name = child.text.strip()
                            break
                    if ft_name and any(kw.lower() in ft_name.lower() for kw in keywords):
                        matched.append(ft_name)
            return matched
        except Exception as exc:
            logger.debug("WFS GetCapabilities discovery failed on %s: %s", wfs_url, exc)
            return []

    def fetch_wfs_layer(
        self,
        wfs_url: str,
        type_names: List[str],
        capability_keywords: Optional[List[str]] = None,
        max_features: int = 5000,
    ) -> Optional[gpd.GeoDataFrame]:
        """
        Download vector features from an OGC WFS 2.0.0 endpoint directly in EPSG:25832.
        Uses strict OGC URN `urn:ogc:def:crs:EPSG::25832` required by GDI-Th / AdV WFS servers.
        """
        if self.offline_mode:
            return None

        all_typenames = list(type_names)
        min_x, min_y, max_x, max_y = self.crs_helper.get_study_area_bbox_utm()
        bbox_urn = f"{min_x:.1f},{min_y:.1f},{max_x:.1f},{max_y:.1f},{OGC_URN_EPSG25832}"

        def _try_typename_list(candidates: List[str]) -> Optional[gpd.GeoDataFrame]:
            for typename in candidates:
                params = {
                    "SERVICE": "WFS",
                    "VERSION": "2.0.0",
                    "REQUEST": "GetFeature",
                    "TYPENAMES": typename,
                    "SRSNAME": OGC_URN_EPSG25832,
                    "BBOX": bbox_urn,
                    "COUNT": str(max_features),
                }
                try:
                    resp = self.session.get(wfs_url, params=params, timeout=self.timeout)
                    if resp.status_code != 200 or not resp.content:
                        continue
                    head_sample = resp.content[:600].decode("utf-8", errors="ignore").lower()
                    if "exceptionreport" in head_sample or "<html" in head_sample:
                        continue

                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        gdf = gpd.read_file(io.BytesIO(resp.content))

                    if gdf is not None and not gdf.empty:
                        logger.info(
                            "Live GDI-Th WFS success: %s [%s] -> %d features",
                            wfs_url.split("/")[-1],
                            typename,
                            len(gdf),
                        )
                        return gdf
                except Exception as exc:
                    logger.debug("WFS GetFeature failed for %s [%s]: %s", wfs_url, typename, exc)
            return None

        # First try known official GDI-Th FeatureTypes directly (fast, zero extra round-trip)
        direct_hit = _try_typename_list(all_typenames)
        if direct_hit is not None:
            return direct_hit

        # If direct names miss, dynamically inspect GetCapabilities
        if capability_keywords:
            discovered = [
                t
                for t in self.discover_wfs_typenames(wfs_url, capability_keywords)
                if t not in all_typenames
            ]
            if discovered:
                return _try_typename_list(discovered[:4])

        return None

    def query_overpass(self, query_body: str) -> Optional[Dict[str, Any]]:
        """
        Execute an Overpass QL query against primary and failover Overpass API servers.
        Uses bounded timeouts (6s connect / 10s read) so congested public Overpass servers
        fail over rapidly to official ATKIS WFS or synthetic fallback.
        """
        if self.offline_mode:
            return None

        ov_timeout = (min(6, self.endpoints.connect_timeout_s), 10)
        for url in self.endpoints.overpass_urls:
            try:
                resp = self.session.post(
                    url,
                    data={"data": query_body.strip()},
                    timeout=ov_timeout,
                )
                ctype = resp.headers.get("Content-Type", "").lower()
                if resp.status_code == 200 and "json" in ctype:
                    payload = resp.json()
                    if isinstance(payload, dict) and "elements" in payload:
                        return payload
                logger.info(
                    "Overpass mirror %s unavailable/busy (HTTP %d, %s); failing over cleanly.",
                    url,
                    resp.status_code,
                    ctype.split(";")[0] or "no-json",
                )
            except Exception as exc:
                logger.info("Overpass mirror %s timed out/unreachable (%s); failing over.", url, type(exc).__name__)
        return None

    @staticmethod
    def overpass_elements_to_features(
        elements: List[Dict[str, Any]],
        force_geometry: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Convert Overpass `out body geom;` JSON elements directly into Shapely feature dicts."""
        features: List[Dict[str, Any]] = []
        for elem in elements:
            etype = elem.get("type")
            tags = elem.get("tags", {}) or {}
            geom_obj = None

            if etype == "node" and "lon" in elem and "lat" in elem:
                geom_obj = Point(float(elem["lon"]), float(elem["lat"]))

            elif etype == "way" and "geometry" in elem:
                coords = [
                    (float(pt["lon"]), float(pt["lat"]))
                    for pt in elem["geometry"]
                    if "lon" in pt and "lat" in pt
                ]
                if len(coords) >= 2:
                    is_closed = len(coords) >= 4 and coords[0] == coords[-1]
                    if force_geometry == "Point":
                        geom_obj = (
                            Polygon(coords).centroid
                            if is_closed
                            else LineString(coords).centroid
                        )
                    elif force_geometry == "Polygon":
                        if is_closed:
                            geom_obj = Polygon(coords)
                    elif force_geometry == "LineString":
                        geom_obj = LineString(coords)
                    else:
                        geom_obj = Polygon(coords) if is_closed else LineString(coords)

            elif etype == "relation" and "members" in elem:
                outer_rings = []
                for member in elem.get("members", []):
                    if member.get("role") in ("outer", "") and "geometry" in member:
                        coords = [
                            (float(pt["lon"]), float(pt["lat"]))
                            for pt in member["geometry"]
                            if "lon" in pt and "lat" in pt
                        ]
                        if len(coords) >= 4 and coords[0] == coords[-1]:
                            outer_rings.append(Polygon(coords))
                if outer_rings:
                    biggest = max(outer_rings, key=lambda p: p.area)
                    geom_obj = biggest.centroid if force_geometry == "Point" else biggest

            if geom_obj is not None and not geom_obj.is_empty:
                record = {"osm_id": f"{etype}/{elem.get('id')}", **tags, "geometry": geom_obj}
                features.append(record)

        return features

    def save_vector_layer(self, gdf: gpd.GeoDataFrame, filename: str) -> Path:
        """Persist validated EPSG:25832 GeoDataFrame to `data/processed/<filename>.geojson`."""
        if gdf.crs is None or gdf.crs.to_epsg() != TARGET_EPSG:
            raise ValueError(f"Cannot export {filename}: CRS is not EPSG:{TARGET_EPSG}.")
        out_path = self.processed_dir / filename
        gdf.to_file(out_path, driver="GeoJSON")
        return out_path


class TerrainAndLandUseIngestor(BaseGeoIngestor):
    """
    Phase 1.1: Ingests DGM (Digital Terrain Model) and Land Use (Settlements, Forests, Water)
    from Geoportal Thüringen (TLBG ATKIS Basis-DLM WFS / WCS) with OSM & synthetic fallbacks.
    """

    def ingest_dgm(self) -> Tuple[Path, IngestionRecord]:
        t0 = time.perf_counter()
        final_dgm_path = self.processed_dir / "dgm_nordhausen_epsg25832.tif"
        raw_wcs_path = self.raw_dir / "dgm_wcs_raw.tif"

        min_x, min_y, max_x, max_y = self.crs_helper.get_study_area_bbox_utm()
        source_tier = "SYNTHETIC_FALLBACK"
        source_detail = "Georeferenced Landkreis Nordhausen Geomorphology DGM (25m, EPSG:25832)"

        # Tier 1: Official Geoportal Thüringen WCS 2.0.1 GetCoverage (note: public /DGM service
        # on geoproxy.geoportal-th.de is often WMS-only shaded relief; WCS checked first!)
        if not self.offline_mode:
            for cov_id in ("DGM5", "DGM25", "dgm25"):
                params = {
                    "SERVICE": "WCS",
                    "VERSION": "2.0.1",
                    "REQUEST": "GetCoverage",
                    "COVERAGEID": cov_id,
                    "FORMAT": "image/tiff",
                    "SUBSET": [f"E({min_x:.0f},{max_x:.0f})", f"N({min_y:.0f},{max_y:.0f})"],
                    "SUBSETTINGCRS": TARGET_CRS,
                    "OUTPUTCRS": TARGET_CRS,
                }
                try:
                    resp = self.session.get(
                        self.endpoints.tlbg_dgm_wcs_url,
                        params=params,
                        timeout=(5, 10),
                    )
                    content_type = resp.headers.get("Content-Type", "").lower()
                    if (
                        resp.status_code == 200
                        and ("tiff" in content_type or resp.content[:2] in (b"II", b"MM"))
                        and len(resp.content) > 1024
                    ):
                        raw_wcs_path.write_bytes(resp.content)
                        self.crs_helper.ensure_raster_utm32(raw_wcs_path, final_dgm_path)
                        source_tier = "LIVE_OFFICIAL_WFS_WCS"
                        source_detail = f"Geoportal Thüringen WCS ({cov_id})"
                        break
                except Exception as exc:
                    logger.debug("TLBG WCS attempt (%s) failed: %s", cov_id, exc)

        # Fallback: High-fidelity georeferenced Landkreis Nordhausen elevation model in EPSG:25832
        if source_tier == "SYNTHETIC_FALLBACK":
            logger.info(
                "TLBG DGM endpoint serves WMS hillshade rather than raw WCS elevation float32; "
                "generating georeferenced Landkreis Nordhausen 25m DGM in EPSG:25832."
            )
            self.fallback_gen.generate_dgm_raster(final_dgm_path)

        with rasterio.open(final_dgm_path) as src:
            assert src.crs.to_epsg() == TARGET_EPSG
            pixel_desc = f"{src.width}x{src.height} px ({abs(src.res[0]):.0f}m res)"

        rec = IngestionRecord(
            layer_name="dgm_nordhausen",
            category="Terrain (DGM)",
            source_tier=source_tier,
            source_detail=source_detail,
            crs=TARGET_CRS,
            feature_or_pixel_count=pixel_desc,
            output_file=str(final_dgm_path.relative_to(self.processed_dir.parent.parent)),
            elapsed_seconds=round(time.perf_counter() - t0, 2),
        )
        return final_dgm_path, rec

    def ingest_land_use(
        self,
    ) -> Tuple[Dict[str, gpd.GeoDataFrame], List[IngestionRecord]]:
        """
        Ingest official Thuringian ATKIS Basis-DLM land-use layers:
        - `dlm:AX_ORTSLAGE` -> Settlements (for 500 m LEP Thüringen buffer)
        - `dlm:AX_WALD` -> Forests (hard exclusion)
        - `dlm:AX_STEHENDESGEWAESSER` + `dlm:AX_FLIESSGEWAESSER` -> Water bodies (hard exclusion)
        """
        t0 = time.perf_counter()
        results: Dict[str, gpd.GeoDataFrame] = {}
        tiers: Dict[str, Tuple[str, str]] = {}

        # 1a. Settlements (`dlm:AX_ORTSLAGE` from Geoportal Thüringen ATKIS Basis-DLM WFS)
        ort_gdf = self.fetch_wfs_layer(
            self.endpoints.tlbg_atkis_wfs_url,
            ["dlm:AX_ORTSLAGE"],
            capability_keywords=["ortslage"],
            max_features=3000,
        )
        if ort_gdf is not None and not ort_gdf.empty:
            cleaned = self.crs_helper.ensure_target_crs(ort_gdf, "settlements")
            cleaned = cleaned[cleaned.geometry.geom_type.isin(["Polygon", "MultiPolygon"])].copy()
            if not cleaned.empty:
                name_col = cleaned["Name"] if "Name" in cleaned.columns else pd.Series(["Ortslage"] * len(cleaned))
                id_col = cleaned["gml_id"] if "gml_id" in cleaned.columns else pd.Series([f"ORT_{i}" for i in range(len(cleaned))])
                results["settlements"] = gpd.GeoDataFrame(
                    {
                        "settlement_id": id_col.astype(str).values,
                        "name": name_col.fillna("Ortslage Nordhausen").astype(str).values,
                        "type": "AX_Ortslage (ATKIS Basis-DLM)",
                        "geometry": cleaned.geometry.values,
                    },
                    crs=TARGET_CRS,
                )
                tiers["settlements"] = (
                    "LIVE_OFFICIAL_WFS_WCS",
                    "Geoportal Thüringen ATKIS Basis-DLM WFS (dlm:AX_ORTSLAGE)",
                )

        # 1b. Forests (`dlm:AX_WALD` from Geoportal Thüringen ATKIS Basis-DLM WFS)
        wald_gdf = self.fetch_wfs_layer(
            self.endpoints.tlbg_atkis_wfs_url,
            ["dlm:AX_WALD"],
            capability_keywords=["ax_wald"],
            max_features=4000,
        )
        if wald_gdf is not None and not wald_gdf.empty:
            cleaned = self.crs_helper.ensure_target_crs(wald_gdf, "forests")
            cleaned = cleaned[cleaned.geometry.geom_type.isin(["Polygon", "MultiPolygon"])].copy()
            if not cleaned.empty:
                name_col = cleaned["Name"] if "Name" in cleaned.columns else pd.Series([None] * len(cleaned))
                id_col = cleaned["gml_id"] if "gml_id" in cleaned.columns else pd.Series([f"WALD_{i}" for i in range(len(cleaned))])
                results["forests"] = gpd.GeoDataFrame(
                    {
                        "forest_id": id_col.astype(str).values,
                        "name": name_col.fillna("Waldfläche (ATKIS)").astype(str).values,
                        "forest_type": "AX_Wald (ATKIS Basis-DLM)",
                        "geometry": cleaned.geometry.values,
                    },
                    crs=TARGET_CRS,
                )
                tiers["forests"] = (
                    "LIVE_OFFICIAL_WFS_WCS",
                    "Geoportal Thüringen ATKIS Basis-DLM WFS (dlm:AX_WALD)",
                )

        # 1c. Water Bodies (`dlm:AX_STEHENDESGEWAESSER` + `dlm:AX_FLIESSGEWAESSER`)
        water_parts: List[gpd.GeoDataFrame] = []
        for w_type, label in (
            ("dlm:AX_STEHENDESGEWAESSER", "Stehendes Gewässer (ATKIS)"),
            ("dlm:AX_FLIESSGEWAESSER", "Fließgewässer (ATKIS)"),
        ):
            wg = self.fetch_wfs_layer(
                self.endpoints.tlbg_atkis_wfs_url, [w_type], max_features=3000
            )
            if wg is not None and not wg.empty:
                cleaned = self.crs_helper.ensure_target_crs(wg, "water_bodies")
                cleaned = cleaned[
                    cleaned.geometry.geom_type.isin(["Polygon", "MultiPolygon"])
                ].copy()
                if not cleaned.empty:
                    name_col = cleaned["Name"] if "Name" in cleaned.columns else pd.Series([None] * len(cleaned))
                    id_col = cleaned["gml_id"] if "gml_id" in cleaned.columns else pd.Series([f"WAT_{i}" for i in range(len(cleaned))])
                    water_parts.append(
                        gpd.GeoDataFrame(
                            {
                                "water_id": id_col.astype(str).values,
                                "name": name_col.fillna(label).astype(str).values,
                                "water_type": label,
                                "geometry": cleaned.geometry.values,
                            },
                            crs=TARGET_CRS,
                        )
                    )
        if water_parts:
            results["water_bodies"] = gpd.GeoDataFrame(
                pd.concat(water_parts, ignore_index=True), crs=TARGET_CRS
            )
            tiers["water_bodies"] = (
                "LIVE_OFFICIAL_WFS_WCS",
                "Geoportal Thüringen ATKIS Basis-DLM WFS (AX_STEHENDES/FLIESSGEWAESSER)",
            )

        # Tier 3 Fallback for any missing land-use layer
        still_missing = [k for k in ("settlements", "forests", "water_bodies") if k not in results]
        if still_missing:
            fallback_lu = self.fallback_gen.generate_land_use()
            for k in still_missing:
                results[k] = fallback_lu[k]
                tiers[k] = (
                    "SYNTHETIC_FALLBACK",
                    "Georeferenced Landkreis Nordhausen Land-Use Fallback (EPSG:25832)",
                )

        elapsed_each = round((time.perf_counter() - t0) / 3.0, 2)
        records: List[IngestionRecord] = []
        for key in ("settlements", "forests", "water_bodies"):
            out_file = self.save_vector_layer(results[key], f"{key}_epsg25832.geojson")
            records.append(
                IngestionRecord(
                    layer_name=key,
                    category="Land Use (Geoportal Thüringen ATKIS)",
                    source_tier=tiers[key][0],
                    source_detail=tiers[key][1],
                    crs=TARGET_CRS,
                    feature_or_pixel_count=f"{len(results[key])} polygons",
                    output_file=str(out_file.relative_to(self.processed_dir.parent.parent)),
                    elapsed_seconds=elapsed_each,
                )
            )

        return results, records


class FieldBlockIngestor(BaseGeoIngestor):
    """
    Phase 1.2: Ingests Agricultural Parcels & Field Blocks (`agrar:DFK_VIEW_F` - Digitale
    Feldblockkarte Thüringen / InVeKoS TLLLR) directly in EPSG:25832.
    """

    def ingest(self) -> Tuple[gpd.GeoDataFrame, IngestionRecord]:
        t0 = time.perf_counter()
        gdf: Optional[gpd.GeoDataFrame] = None
        source_tier = "SYNTHETIC_FALLBACK"
        source_detail = "Georeferenced Nordhausen Agricultural Field Blocks (TLLLR FLIK Schema)"

        # Tier 1: Official TLLLR / Geoportal Thüringen Digitale Feldblockkarte (`agrar:DFK_VIEW_F`)
        wfs_gdf = self.fetch_wfs_layer(
            self.endpoints.tlllr_fieldblocks_wfs_url,
            ["agrar:DFK_VIEW_F"],
            capability_keywords=["dfk", "feldblock"],
            max_features=3000,
        )
        if wfs_gdf is not None and not wfs_gdf.empty:
            cleaned = self.crs_helper.ensure_target_crs(wfs_gdf, "field_blocks")
            cleaned = cleaned[
                cleaned.geometry.geom_type.isin(["Polygon", "MultiPolygon"])
            ].copy()
            cleaned["gross_area_ha"] = (cleaned.geometry.area / 10_000.0).round(2)
            # Keep viable agricultural blocks (>= 1.0 ha) for utility-scale PV screening
            cleaned = cleaned[cleaned["gross_area_ha"] >= 1.0].reset_index(drop=True)

            if len(cleaned) >= 10:
                fbi_col = (
                    cleaned["FBI"].astype(str)
                    if "FBI" in cleaned.columns
                    else pd.Series([f"DESTLI05162{i:04d}" for i in range(1, len(cleaned) + 1)])
                )
                bnk_col = (
                    cleaned["Bodennutzungskategorie"].astype(str)
                    if "Bodennutzungskategorie" in cleaned.columns
                    else pd.Series(["AL"] * len(cleaned))
                )
                land_use_mapped = bnk_col.map(
                    {
                        "AL": "Ackerland",
                        "GL": "Grünland",
                        "DK": "Dauerkultur",
                    }
                ).fillna("Ackerland")
                # Preserve TLLLR disadvantaged-area status (`Ausgleichszulage`) if present
                az_col = (
                    cleaned["Ausgleichszulage"].fillna("N").astype(str)
                    if "Ausgleichszulage" in cleaned.columns
                    else pd.Series(["N"] * len(cleaned))
                )
                # Disadvantaged areas typically have lower soil quality (< 42 Bodenpunkte)
                soil_idx = [
                    38 if str(az).upper().startswith("J") else 48
                    for az in az_col
                ]
                tk_col = (
                    cleaned["Agrarfoerderzentrum"].fillna("Nordhausen").astype(str)
                    if "Agrarfoerderzentrum" in cleaned.columns
                    else pd.Series(["Nordhausen"] * len(cleaned))
                )

                gdf = gpd.GeoDataFrame(
                    {
                        "flik_id": fbi_col.values,
                        "parcel_name": [
                            f"Feldblock {fbi[-6:]} ({afz})"
                            for fbi, afz in zip(fbi_col.values, tk_col.values)
                        ],
                        "land_use_type": land_use_mapped.values,
                        "soil_quality_index": soil_idx,
                        "gross_area_ha": cleaned["gross_area_ha"].values,
                        "geometry": cleaned.geometry.values,
                    },
                    crs=TARGET_CRS,
                )
                source_tier = "LIVE_OFFICIAL_WFS_WCS"
                source_detail = "Geoportal Thüringen / TLLLR Digitale Feldblockkarte (agrar:DFK_VIEW_F)"

        # Tier 3: Deterministic Cadastral Fallback
        if gdf is None:
            gdf = self.fallback_gen.generate_field_blocks()

        out_file = self.save_vector_layer(gdf, "field_blocks_epsg25832.geojson")
        rec = IngestionRecord(
            layer_name="field_blocks",
            category="Parcels & Field Blocks (TLLLR Schlagkataster)",
            source_tier=source_tier,
            source_detail=source_detail,
            crs=TARGET_CRS,
            feature_or_pixel_count=f"{len(gdf)} field blocks",
            output_file=str(out_file.relative_to(self.processed_dir.parent.parent)),
            elapsed_seconds=round(time.perf_counter() - t0, 2),
        )
        return gdf, rec


class ProtectedAreasIngestor(BaseGeoIngestor):
    """
    Phase 1.3: Ingests TLUBN Protected Areas (`schutzgeb_wfs`):
    - Natura 2000 (`tmlnu:FFH_GEBIET`, `tmlnu:EU_VOGELSCHUTZGEBIET`)
    - NSG (`tmlnu:NATURSCHUTZGEBIET`)
    - LSG (`tmlnu:LANDSCHAFTSSCHUTZGEBIET`)
    """

    def ingest(self) -> Tuple[gpd.GeoDataFrame, IngestionRecord]:
        t0 = time.perf_counter()
        gdf: Optional[gpd.GeoDataFrame] = None
        source_tier = "SYNTHETIC_FALLBACK"
        source_detail = "Georeferenced TLUBN Conservation Zones (Alter Stolberg, Helme-SPA, Südharz)"

        tlubn_specs = [
            ("tmlnu:NATURSCHUTZGEBIET", "NSG", "§ 23 BNatSchG (Naturschutzgebiet)"),
            ("tmlnu:LANDSCHAFTSSCHUTZGEBIET", "LSG", "§ 26 BNatSchG (Landschaftsschutzgebiet)"),
            ("tmlnu:FFH_GEBIET", "NATURA_2000", "§ 32 BNatSchG (Natura 2000 / FFH-Gebiet)"),
            ("tmlnu:EU_VOGELSCHUTZGEBIET", "NATURA_2000", "§ 32 BNatSchG (Natura 2000 / SPA Vogelschutz)"),
        ]
        parts: List[gpd.GeoDataFrame] = []
        for typename, ptype, default_legal in tlubn_specs:
            part_gdf = self.fetch_wfs_layer(
                self.endpoints.tlubn_protected_wfs_url,
                [typename],
                max_features=1000,
            )
            if part_gdf is not None and not part_gdf.empty:
                cleaned = self.crs_helper.ensure_target_crs(part_gdf, "protected_areas")
                cleaned = cleaned[
                    cleaned.geometry.geom_type.isin(["Polygon", "MultiPolygon"])
                ].copy()
                if not cleaned.empty:
                    id_col = (
                        cleaned["localId"].astype(str)
                        if "localId" in cleaned.columns
                        else pd.Series([f"{ptype}_{i}" for i in range(len(cleaned))])
                    )
                    sname_col = (
                        cleaned["siteName"].fillna("TLUBN Schutzgebiet").astype(str)
                        if "siteName" in cleaned.columns
                        else pd.Series([f"TLUBN {ptype}"] * len(cleaned))
                    )
                    legal_col = (
                        cleaned["legalFoundationDocument"].fillna(default_legal).astype(str)
                        if "legalFoundationDocument" in cleaned.columns
                        else pd.Series([default_legal] * len(cleaned))
                    )
                    parts.append(
                        gpd.GeoDataFrame(
                            {
                                "zone_id": id_col.values,
                                "name": sname_col.values,
                                "protection_type": ptype,
                                "legal_basis": legal_col.values,
                                "geometry": cleaned.geometry.values,
                            },
                            crs=TARGET_CRS,
                        )
                    )

        if parts:
            gdf = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=TARGET_CRS)
            source_tier = "LIVE_OFFICIAL_WFS_WCS"
            source_detail = "TLUBN Schutzgebiete WFS (NSG, LSG, FFH, EU-Vogelschutzgebiet)"

        if gdf is None:
            gdf = self.fallback_gen.generate_protected_areas()

        out_file = self.save_vector_layer(gdf, "protected_areas_epsg25832.geojson")
        rec = IngestionRecord(
            layer_name="protected_areas",
            category="Protected Areas (TLUBN: Natura 2000 / NSG / LSG)",
            source_tier=source_tier,
            source_detail=source_detail,
            crs=TARGET_CRS,
            feature_or_pixel_count=f"{len(gdf)} zones",
            output_file=str(out_file.relative_to(self.processed_dir.parent.parent)),
            elapsed_seconds=round(time.perf_counter() - t0, 2),
        )
        return gdf, rec


class OSMInfrastructureIngestor(BaseGeoIngestor):
    """
    Phase 1.4: Ingests Grid & Transport Infrastructure:
    - Tier 1: OpenStreetMap Overpass API (`substations`, `power_lines`, `motorway_a38`, `railways`)
    - Tier 2: Official Geoportal Thüringen ATKIS Basis-DLM WFS failover (`dlm:AX_BAHNSTRECKE`,
              `dlm:AX_LEITUNG`, `dlm:AX_STRASSE` [Widmung 1301 = BAB A38], and
              `dlm:AX_INDUSTRIEUNDGEWERBEFLAECHE` [Funktion 2520/2523 = Umspannwerk/Energie])
    - Tier 3: Deterministic Landkreis Nordhausen georeferenced fallback
    """

    def ingest(
        self,
    ) -> Tuple[Dict[str, gpd.GeoDataFrame], List[IngestionRecord]]:
        t0 = time.perf_counter()
        min_lon, min_lat, max_lon, max_lat = self.study_area.bbox_wgs84
        bbox_ov = f"{min_lat},{min_lon},{max_lat},{max_lon}"

        results: Dict[str, gpd.GeoDataFrame] = {}
        tiers: Dict[str, Tuple[str, str]] = {}

        # Tier 1: Live OpenStreetMap Overpass API
        if not self.offline_mode:
            ov_query = f"""
            [out:json][timeout:15];
            (
              node["power"="substation"]({bbox_ov});
              way["power"="substation"]({bbox_ov});
              relation["power"="substation"]({bbox_ov});
              way["power"~"^(line|minor_line)$"]({bbox_ov});
              way["highway"="motorway"]({bbox_ov});
              way["railway"="rail"]({bbox_ov});
            );
            out body geom;
            """
            payload = self.query_overpass(ov_query)
            if payload and payload.get("elements"):
                elements = payload["elements"]

                sub_elems = []
                for e in elements:
                    tags = e.get("tags") or {}
                    if tags.get("power") != "substation":
                        continue
                    # VDE-AR-N 4110 Grid Engineering Filter:
                    # 1. Exclude 20/0.4 kV village kiosk/tower transformers ("minor_distribution" /
                    #    "Trafoturm") which cannot accept a 5-10 MWp MV plant.
                    # 2. Exclude 16.7 Hz single-phase railway traction converters (DB Energie
                    #    "traction" / "converter" / 15 kV Bahnstrom).
                    # 3. Retain primary 50 Hz HV/MV substations (Umspannwerke >= 20 kV / 110 kV).
                    sub_cat = str(tags.get("substation", "")).lower()
                    freq = str(tags.get("frequency", "50")).lower()
                    op = str(tags.get("operator", "")).lower()
                    v_str = str(tags.get("voltage", ""))
                    if sub_cat in ("minor_distribution", "traction", "converter"):
                        continue
                    if "16.7" in freq or "db energie" in op or "15000" in v_str:
                        continue
                    has_hv_mv = any(
                        kv in v_str for kv in ("110000", "220000", "380000", "30000", "20000")
                    ) or sub_cat in ("transmission", "distribution")
                    if has_hv_mv:
                        sub_elems.append(e)

                sub_feats = self.overpass_elements_to_features(sub_elems, force_geometry="Point")
                if sub_feats:
                    sub_gdf = self.crs_helper.ensure_target_crs(
                        gpd.GeoDataFrame(sub_feats, crs=WGS84_CRS), "substations"
                    )
                    if not sub_gdf.empty:
                        raw_subs = []
                        for idx, r in sub_gdf.iterrows():
                            raw_name = r.get("name")
                            clean_name = (
                                str(raw_name).strip()
                                if pd.notna(raw_name) and str(raw_name).strip().lower() not in ("", "nan", "none")
                                else ""
                            )
                            raw_op = r.get("operator")
                            clean_op = (
                                str(raw_op).replace("_", " ").strip()
                                if pd.notna(raw_op) and str(raw_op).strip().lower() not in ("", "nan", "none")
                                else "Thüringer Energienetze (TEN)"
                            )
                            raw_v = r.get("voltage")
                            clean_v = (
                                str(raw_v).strip()
                                if pd.notna(raw_v) and str(raw_v).strip().lower() not in ("", "nan", "none")
                                else "110000;20000"
                            )
                            raw_subs.append(
                                {
                                    "substation_id": str(r.get("osm_id", f"SUB_{idx+1:03d}")),
                                    "name": clean_name,
                                    "voltage_kv": clean_v,
                                    "operator": clean_op,
                                    "geometry": r.geometry.centroid,
                                }
                            )
                        # Deduplicate node+way OSM pairs representing the same physical substation (<120m)
                        raw_subs.sort(key=lambda item: (item["name"] == "", item["substation_id"]))
                        dedup_subs = []
                        for cand in raw_subs:
                            if any(cand["geometry"].distance(kept["geometry"]) < 120.0 for kept in dedup_subs):
                                continue
                            if not cand["name"]:
                                cand["name"] = f"UW Nordhausen #{len(dedup_subs) + 1}"
                            elif not cand["name"].lower().startswith(("uw ", "umspann", "schaltwerk")):
                                cand["name"] = f"UW {cand['name']}"
                            dedup_subs.append(cand)

                        results["substations"] = gpd.GeoDataFrame(dedup_subs, crs=TARGET_CRS)
                        tiers["substations"] = (
                            "LIVE_OSM_OVERPASS",
                            "OpenStreetMap Overpass API (50 Hz HV/MV Primary Substations)",
                        )

                line_elems = [
                    e for e in elements if (e.get("tags") or {}).get("power") in ("line", "minor_line")
                ]
                line_feats = self.overpass_elements_to_features(line_elems, force_geometry="LineString")
                if line_feats:
                    line_gdf = self.crs_helper.ensure_target_crs(
                        gpd.GeoDataFrame(line_feats, crs=WGS84_CRS), "power_lines"
                    )
                    if not line_gdf.empty:
                        results["power_lines"] = gpd.GeoDataFrame(
                            [
                                {
                                    "line_id": str(r.get("osm_id", f"LINE_{idx+1:03d}")),
                                    "name": str(r.get("name") or "Freileitung Nordhausen"),
                                    "voltage_kv": str(r.get("voltage") or "20000"),
                                    "geometry": r.geometry,
                                }
                                for idx, r in line_gdf.iterrows()
                            ],
                            crs=TARGET_CRS,
                        )
                        tiers["power_lines"] = ("LIVE_OSM_OVERPASS", "OpenStreetMap Overpass API (power=line)")

                mw_elems = [
                    e for e in elements if (e.get("tags") or {}).get("highway") == "motorway"
                ]
                mw_feats = self.overpass_elements_to_features(mw_elems, force_geometry="LineString")
                if mw_feats:
                    mw_gdf = self.crs_helper.ensure_target_crs(
                        gpd.GeoDataFrame(mw_feats, crs=WGS84_CRS), "motorway_a38"
                    )
                    if not mw_gdf.empty:
                        results["motorway_a38"] = gpd.GeoDataFrame(
                            [
                                {
                                    "highway_id": str(r.get("osm_id", f"A38_{idx+1:03d}")),
                                    "ref": str(r.get("ref") or "A 38"),
                                    "name": str(r.get("name") or "Bundesautobahn 38"),
                                    "geometry": r.geometry,
                                }
                                for idx, r in mw_gdf.iterrows()
                            ],
                            crs=TARGET_CRS,
                        )
                        tiers["motorway_a38"] = ("LIVE_OSM_OVERPASS", "OpenStreetMap Overpass API (highway=motorway)")

                rail_elems = [
                    e for e in elements if (e.get("tags") or {}).get("railway") == "rail"
                ]
                rail_feats = self.overpass_elements_to_features(rail_elems, force_geometry="LineString")
                if rail_feats:
                    rail_gdf = self.crs_helper.ensure_target_crs(
                        gpd.GeoDataFrame(rail_feats, crs=WGS84_CRS), "railways"
                    )
                    if not rail_gdf.empty:
                        results["railways"] = gpd.GeoDataFrame(
                            [
                                {
                                    "railway_id": str(r.get("osm_id", f"RAIL_{idx+1:03d}")),
                                    "name": str(r.get("name") or "Bahnstrecke Nordhausen"),
                                    "electrified": str(r.get("electrified") or "unknown"),
                                    "geometry": r.geometry,
                                }
                                for idx, r in rail_gdf.iterrows()
                            ],
                            crs=TARGET_CRS,
                        )
                        tiers["railways"] = ("LIVE_OSM_OVERPASS", "OpenStreetMap Overpass API (railway=rail)")

        # Tier 2: Official Geoportal Thüringen ATKIS Basis-DLM WFS Failover for missing infra layers!
        if not self.offline_mode:
            if "railways" not in results:
                atkis_rail = self.fetch_wfs_layer(
                    self.endpoints.tlbg_atkis_wfs_url, ["dlm:AX_BAHNSTRECKE"], max_features=2000
                )
                if atkis_rail is not None and not atkis_rail.empty:
                    cleaned = self.crs_helper.ensure_target_crs(atkis_rail, "railways")
                    cleaned = cleaned[
                        cleaned.geometry.geom_type.isin(["LineString", "MultiLineString"])
                    ].copy()
                    if not cleaned.empty:
                        id_col = cleaned["gml_id"] if "gml_id" in cleaned.columns else pd.Series([f"RAIL_{i}" for i in range(len(cleaned))])
                        nr_col = cleaned["NummerDerBahnstrecke"] if "NummerDerBahnstrecke" in cleaned.columns else pd.Series([""] * len(cleaned))
                        el_col = cleaned["Elektrifizierung"] if "Elektrifizierung" in cleaned.columns else pd.Series(["unknown"] * len(cleaned))
                        results["railways"] = gpd.GeoDataFrame(
                            {
                                "railway_id": id_col.astype(str).values,
                                "name": [f"DB-Strecke {nr}" if pd.notna(nr) and str(nr) else "Bahnstrecke ATKIS" for nr in nr_col],
                                "electrified": el_col.fillna("unknown").astype(str).values,
                                "geometry": cleaned.geometry.values,
                            },
                            crs=TARGET_CRS,
                        )
                        tiers["railways"] = (
                            "LIVE_OFFICIAL_WFS_WCS",
                            "Geoportal Thüringen ATKIS Basis-DLM WFS (dlm:AX_BAHNSTRECKE)",
                        )

            if "power_lines" not in results:
                atkis_lines = self.fetch_wfs_layer(
                    self.endpoints.tlbg_atkis_wfs_url, ["dlm:AX_LEITUNG"], max_features=2000
                )
                if atkis_lines is not None and not atkis_lines.empty:
                    cleaned = self.crs_helper.ensure_target_crs(atkis_lines, "power_lines")
                    cleaned = cleaned[
                        cleaned.geometry.geom_type.isin(["LineString", "MultiLineString"])
                    ].copy()
                    if not cleaned.empty:
                        id_col = cleaned["gml_id"] if "gml_id" in cleaned.columns else pd.Series([f"LINE_{i}" for i in range(len(cleaned))])
                        kv_col = cleaned["Spannungsebene"] if "Spannungsebene" in cleaned.columns else pd.Series([110.0] * len(cleaned))
                        results["power_lines"] = gpd.GeoDataFrame(
                            {
                                "line_id": id_col.astype(str).values,
                                "name": [f"Hochspannungsleitung {kv} kV (ATKIS)" for kv in kv_col.fillna(110.0)],
                                "voltage_kv": kv_col.fillna(110.0).astype(str).values,
                                "geometry": cleaned.geometry.values,
                            },
                            crs=TARGET_CRS,
                        )
                        tiers["power_lines"] = (
                            "LIVE_OFFICIAL_WFS_WCS",
                            "Geoportal Thüringen ATKIS Basis-DLM WFS (dlm:AX_LEITUNG)",
                        )

            if "motorway_a38" not in results:
                atkis_roads = self.fetch_wfs_layer(
                    self.endpoints.tlbg_atkis_wfs_url, ["dlm:AX_STRASSE"], max_features=5000
                )
                if atkis_roads is not None and not atkis_roads.empty:
                    # In AdV ATKIS GeoInfoDok, Widmung == '1301' denotes Bundesautobahn (BAB A38)
                    if "Widmung" in atkis_roads.columns:
                        a38_sub = atkis_roads[atkis_roads["Widmung"].astype(str) == "1301"].copy()
                    else:
                        a38_sub = gpd.GeoDataFrame()
                    if not a38_sub.empty:
                        cleaned = self.crs_helper.ensure_target_crs(a38_sub, "motorway_a38")
                        cleaned = cleaned[
                            cleaned.geometry.geom_type.isin(["LineString", "MultiLineString"])
                        ].copy()
                        if not cleaned.empty:
                            id_col = cleaned["gml_id"] if "gml_id" in cleaned.columns else pd.Series([f"A38_{i}" for i in range(len(cleaned))])
                            results["motorway_a38"] = gpd.GeoDataFrame(
                                {
                                    "highway_id": id_col.astype(str).values,
                                    "ref": "A 38",
                                    "name": "Bundesautobahn 38 (ATKIS Widmung 1301)",
                                    "geometry": cleaned.geometry.values,
                                },
                                crs=TARGET_CRS,
                            )
                            tiers["motorway_a38"] = (
                                "LIVE_OFFICIAL_WFS_WCS",
                                "Geoportal Thüringen ATKIS Basis-DLM WFS (dlm:AX_STRASSE Widmung=1301 A38)",
                            )

            if "substations" not in results:
                atkis_ind = self.fetch_wfs_layer(
                    self.endpoints.tlbg_atkis_wfs_url,
                    ["dlm:AX_INDUSTRIEUNDGEWERBEFLAECHE"],
                    max_features=3000,
                )
                if atkis_ind is not None and not atkis_ind.empty and "Funktion" in atkis_ind.columns:
                    # AdV ATKIS GeoInfoDok 6.0: Funktion == '2540' strictly denotes
                    # electrical substations ("Umspannstation / Umspannwerk")!
                    # (Note: 2520 = Wasserwerk, 2530 = Kraftwerk/Erzeugungsanlage)
                    sub_ind = atkis_ind[
                        atkis_ind["Funktion"].astype(str) == "2540"
                    ].copy()
                    if not sub_ind.empty:
                        cleaned = self.crs_helper.ensure_target_crs(sub_ind, "substations")
                        if not cleaned.empty:
                            id_col = cleaned["gml_id"] if "gml_id" in cleaned.columns else pd.Series([f"UW_{i}" for i in range(len(cleaned))])
                            name_col = cleaned["Name"] if "Name" in cleaned.columns else pd.Series([None] * len(cleaned))
                            results["substations"] = gpd.GeoDataFrame(
                                {
                                    "substation_id": id_col.astype(str).values,
                                    "name": [
                                        str(n) if pd.notna(n) and str(n) not in ("None", "") else f"UW Nordhausen #{i+1} (110/20 kV)"
                                        for i, n in enumerate(name_col)
                                    ],
                                    "voltage_kv": "110/20 kV",
                                    "operator": "Thüringer Energienetze (TEN)",
                                    "geometry": cleaned.geometry.centroid.values,
                                },
                                crs=TARGET_CRS,
                            )
                            tiers["substations"] = (
                                "LIVE_OFFICIAL_WFS_WCS",
                                "Geoportal Thüringen ATKIS Basis-DLM WFS (AX_INDUSTRIEUNDGEWERBEFLAECHE Funktion=2540 Umspannwerk)",
                            )

        # Tier 3: Layer-by-layer fallback for any still-missing infrastructure layer
        expected_layers = ("substations", "power_lines", "motorway_a38", "railways")
        missing_infra = [k for k in expected_layers if k not in results]
        if missing_infra:
            fallback_infra = self.fallback_gen.generate_infrastructure()
            for k in missing_infra:
                results[k] = fallback_infra[k]
                tiers[k] = (
                    "SYNTHETIC_FALLBACK",
                    "Georeferenced Landkreis Nordhausen Infrastructure Fallback (EPSG:25832)",
                )

        elapsed_each = round((time.perf_counter() - t0) / 4.0, 2)
        records: List[IngestionRecord] = []
        for key in expected_layers:
            out_file = self.save_vector_layer(results[key], f"{key}_epsg25832.geojson")
            records.append(
                IngestionRecord(
                    layer_name=key,
                    category="Infrastructure (Grid & Transport)",
                    source_tier=tiers[key][0],
                    source_detail=tiers[key][1],
                    crs=TARGET_CRS,
                    feature_or_pixel_count=f"{len(results[key])} features",
                    output_file=str(out_file.relative_to(self.processed_dir.parent.parent)),
                    elapsed_seconds=elapsed_each,
                )
            )

        return results, records


class NordhausenDataPipeline:
    """
    Master Facade for Phase 1 Data Ingestion & Preprocessing.
    Zentrale Orchestrierungsklasse für Phase 1 (Datenakquise & EPSG:25832-Aufbereitung).
    """

    def __init__(
        self,
        study_area: StudyAreaConfig = STUDY_AREA,
        endpoints: APIEndpoints = API_ENDPOINTS,
        raw_dir: Path = DATA_RAW_DIR,
        processed_dir: Path = DATA_PROCESSED_DIR,
        offline_mode: bool = False,
    ) -> None:
        self.study_area = study_area
        self.endpoints = endpoints
        self.raw_dir = raw_dir
        self.processed_dir = processed_dir
        self.offline_mode = offline_mode

    def run(self) -> Phase1DataBundle:
        """
        Execute all 4 Phase 1 ingestion sub-pipelines, verify EPSG:25832 across every dataset,
        and export an audit manifest JSON.
        """
        logger.info("=" * 72)
        logger.info(
            "PHASE 1: Starting Geospatial Data Ingestion for %s (Target CRS: %s)",
            self.study_area.region_name,
            TARGET_CRS,
        )
        logger.info("=" * 72)

        common_kwargs = {
            "study_area": self.study_area,
            "endpoints": self.endpoints,
            "raw_dir": self.raw_dir,
            "processed_dir": self.processed_dir,
            "offline_mode": self.offline_mode,
        }

        terrain_lu_ingestor = TerrainAndLandUseIngestor(**common_kwargs)
        field_ingestor = FieldBlockIngestor(**common_kwargs)
        protected_ingestor = ProtectedAreasIngestor(**common_kwargs)
        infra_ingestor = OSMInfrastructureIngestor(**common_kwargs)

        all_records: List[IngestionRecord] = []

        # 1. Terrain (DGM) & Land Use
        dgm_path, dgm_rec = terrain_lu_ingestor.ingest_dgm()
        all_records.append(dgm_rec)

        lu_dict, lu_recs = terrain_lu_ingestor.ingest_land_use()
        all_records.extend(lu_recs)

        # 2. Agricultural Field Blocks
        field_blocks_gdf, fb_rec = field_ingestor.ingest()
        all_records.append(fb_rec)

        # 3. Protected Areas (TLUBN)
        protected_gdf, pa_rec = protected_ingestor.ingest()
        all_records.append(pa_rec)

        # 4. Infrastructure (OSM Overpass -> ATKIS Basis-DLM -> Fallback)
        infra_dict, infra_recs = infra_ingestor.ingest()
        all_records.extend(infra_recs)

        bundle = Phase1DataBundle(
            dgm_path=dgm_path,
            settlements=lu_dict["settlements"],
            forests=lu_dict["forests"],
            water_bodies=lu_dict["water_bodies"],
            field_blocks=field_blocks_gdf,
            protected_areas=protected_gdf,
            substations=infra_dict["substations"],
            power_lines=infra_dict["power_lines"],
            motorway_a38=infra_dict["motorway_a38"],
            railways=infra_dict["railways"],
            records=all_records,
        )

        self._verify_crs_compliance(bundle)
        self._write_manifest(all_records)

        logger.info("PHASE 1 COMPLETE: All 10 geospatial layers verified in %s.", TARGET_CRS)
        return bundle

    @staticmethod
    def _verify_crs_compliance(bundle: Phase1DataBundle) -> None:
        """Hard assertion that every vector and raster layer is in ETRS89 / UTM 32N (EPSG:25832)."""
        with rasterio.open(bundle.dgm_path) as src:
            if src.crs is None or src.crs.to_epsg() != TARGET_EPSG:
                raise AssertionError(f"DGM CRS mismatch: {src.crs}")

        vector_layers = {
            "settlements": bundle.settlements,
            "forests": bundle.forests,
            "water_bodies": bundle.water_bodies,
            "field_blocks": bundle.field_blocks,
            "protected_areas": bundle.protected_areas,
            "substations": bundle.substations,
            "power_lines": bundle.power_lines,
            "motorway_a38": bundle.motorway_a38,
            "railways": bundle.railways,
        }
        for name, gdf in vector_layers.items():
            if gdf.crs is None or gdf.crs.to_epsg() != TARGET_EPSG:
                raise AssertionError(
                    f"Vector layer '{name}' failed EPSG:{TARGET_EPSG} verification (got {gdf.crs})."
                )
            if gdf.empty:
                raise AssertionError(f"Vector layer '{name}' is unexpectedly empty.")

    def _write_manifest(self, records: List[IngestionRecord]) -> Path:
        manifest_path = self.processed_dir / "phase1_ingestion_manifest.json"
        payload = {
            "study_area": self.study_area.region_name,
            "target_crs": TARGET_CRS,
            "bbox_wgs84": list(self.study_area.bbox_wgs84),
            "layers": [asdict(r) for r in records],
        }
        manifest_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return manifest_path

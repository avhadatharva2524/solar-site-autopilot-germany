"""
Phase 2.2: GIS Hard-Constraint Site Screening ("Weißflächenanalyse") & Soft MCDA Scoring.
Phase 2.2: Harte Ausschlussanalyse & Multikriterielle Standortbewertung (Nutzwertanalyse).

INTERVIEW CONTEXT / RECHTLICHE & TECHNISCHE BEGRÜNDUNG:
-------------------------------------------------------
1. 500 m Settlement Buffer / 500 m Siedlungsabstand:
   - EN: Grounded in the Thuringian State Development Plan (Landesentwicklungsplan Thüringen -
     LEP Thüringen 2025) and the Regional Plan North Thuringia (Regionalplan Nordthüringen,
     Planungsregion Nordthüringen covering Landkreis Nordhausen). Unlike wind turbines, ground-
     mounted PV (> 1 MWp outside privileged 200 m BauGB strips) requires a municipal zoning plan
     ("Vorhabenbezogener Bebauungsplan" under § 12 BauGB). Maintaining a 500 m buffer from
     residential settlements ("AX_Ortslage") prevents visual encirclement ("Umzingelungswirkung"),
     eliminates reflection/glare complaints ("Blendgutachten"), and secures local municipal council
     approval ("Aufstellungsbeschluss").
   - DE: Verankert in den Raumordnungszielen/-grundsätzen des LEP Thüringen und des Regionalplans
     Nordthüringen. Da Freiflächen-PV jenseits des 200m-Privilegierungskorridors (§ 35 Abs. 1
     Nr. 8b BauGB) einer kommunalen Bauleitplanung (§ 12 BauGB vorhabenbezogener B-Plan) bedarf,
     sichert der 500-m-Puffer zu Ortslagen die kommunale Akzeptanz (Vermeidung optischer
     Bedrängung, Umzingelungswirkung und Blendung).

2. Hard Environmental Exclusions (TLUBN & Forestry/Water):
   - EN: Natura 2000 (FFH/SPA, § 32-34 BNatSchG), Nature Reserves (NSG, § 23 BNatSchG), Landscape
     Protection Areas (LSG, § 26 BNatSchG), Forests (ThürWaldG), and Water Bodies (§ 38 WHG)
     represent severe permitting blockers or outright legal prohibitions.

3. Soft MCDA Weights (Grid 35%, Contiguous Size 25%, Transport Corridor 25%, Orientation 15%):
   - EN:
     * Grid (< 3 km to MV substation, 35%): Medium-voltage (20 kV) underground cable routing
       costs ~95-135 EUR/m (~110-140k EUR/km) and dictates voltage drop / ohmic losses.
     * Size (> 5 ha contiguous, 25%): A 5-10 MWp utility-scale plant requires ~5.5-11 ha so fixed
       grid connection, transformer station, and B-Plan permitting costs (~150-250k EUR) amortize.
     * Infrastructure (< 2 km to A38 / railway, 25%): Aligns with § 37 Abs. 1 Nr. 2c EEG (500 m
       tender eligibility corridor along motorways/double-track railways), pre-existing landscape
       visual/acoustic pre-load ("Vorbelastung"), and heavy transformer delivery access.
     * South Orientation (135°-225° aspect, 15%): Natural southward slope reduces winter inter-row
       shading pitch, boosting Ground Coverage Ratio (GCR) and specific yield (kWh/kWp).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.validation import make_valid

from src.config import (
    DATA_PROCESSED_DIR,
    OUTPUTS_DIR,
    PLANT_DESIGN,
    SCREENING_CRITERIA,
    TARGET_CRS,
    TARGET_EPSG,
    PlantDesignConfig,
    ScreeningCriteriaConfig,
)
from src.gis.data_ingestion import Phase1DataBundle
from src.gis.terrain_analysis import TerrainAnalyzer

logger = logging.getLogger(__name__)


@dataclass
class Phase2ScreeningResult:
    """
    Strongly-typed container holding Phase 2 screening outputs in EPSG:25832.
    Ergebniscontainer der Standortanalyse (Ausschlussflächen, alle Kandidaten & Top-5-Standorte).
    """

    exclusion_zones: gpd.GeoDataFrame
    steep_slopes: gpd.GeoDataFrame
    all_ranked_sites: gpd.GeoDataFrame
    top5_sites: gpd.GeoDataFrame
    top5_geojson_path: Path
    summary_csv_path: Path
    exclusion_geojson_path: Path
    map_image_path: Optional[Path] = None


class HardConstraintScreener:
    """
    Executes GIS hard exclusions ("Weißflächenanalyse") in EPSG:25832:
    1. Settlements + 500 m buffer (LEP Thüringen / Regionalplan Nordthüringen)
    2. Forests (ThürWaldG)
    3. Water bodies (WHG / ThürWG)
    4. Protected areas (TLUBN: Natura 2000, NSG, LSG)
    5. Terrain slopes > 15% (DGM gradient via rasterio & numpy)
    """

    def __init__(
        self,
        criteria: ScreeningCriteriaConfig = SCREENING_CRITERIA,
        processed_dir: Path = DATA_PROCESSED_DIR,
    ) -> None:
        self.criteria = criteria
        self.processed_dir = processed_dir

    def build_exclusion_layers(
        self,
        bundle: Phase1DataBundle,
        steep_slopes_gdf: gpd.GeoDataFrame,
    ) -> gpd.GeoDataFrame:
        """
        Construct a dissolved, categorized GeoDataFrame of all 5 hard exclusion layers in EPSG:25832.
        Erstellt die 5 kategorisierten Ausschlusslayer inkl. 500-m-Siedlungspuffer in EPSG:25832.
        """
        records: List[Dict] = []

        # 1. Settlements buffered by 500 m (LEP Thüringen guideline)
        if not bundle.settlements.empty:
            buffered_settlements = bundle.settlements.geometry.buffer(
                self.criteria.settlement_buffer_m
            ).union_all()
            records.append(
                {
                    "constraint_id": "EXCL_SETTLEMENT_500M",
                    "constraint_type": f"Settlements ({self.criteria.settlement_buffer_m:.0f}m Buffer)",
                    "legal_reference": "LEP Thüringen / Regionalplan Nordthüringen",
                    "geometry": make_valid(buffered_settlements),
                }
            )

        # 2. Forests
        if not bundle.forests.empty:
            records.append(
                {
                    "constraint_id": "EXCL_FOREST",
                    "constraint_type": "Forests",
                    "legal_reference": "Thüringer Waldgesetz (ThürWaldG)",
                    "geometry": make_valid(bundle.forests.geometry.union_all()),
                }
            )

        # 3. Water Bodies
        if not bundle.water_bodies.empty:
            records.append(
                {
                    "constraint_id": "EXCL_WATER",
                    "constraint_type": "Water Bodies",
                    "legal_reference": "§ 38 WHG / ThürWG Gewässerschutz",
                    "geometry": make_valid(bundle.water_bodies.geometry.union_all()),
                }
            )

        # 4. Protected Areas (TLUBN: Natura 2000, NSG, LSG)
        if not bundle.protected_areas.empty:
            records.append(
                {
                    "constraint_id": "EXCL_PROTECTED_TLUBN",
                    "constraint_type": "Protected Areas (Natura 2000 / NSG / LSG)",
                    "legal_reference": "§ 23, § 26, § 32 BNatSchG (TLUBN)",
                    "geometry": make_valid(bundle.protected_areas.geometry.union_all()),
                }
            )

        # 5. Steep Slopes > 15%
        if not steep_slopes_gdf.empty:
            records.append(
                {
                    "constraint_id": "EXCL_SLOPE_GT15",
                    "constraint_type": f"Steep Slopes (>{self.criteria.max_slope_pct:.0f}%)",
                    "legal_reference": "Geotechnical Ramming & Soil Erosion Limit",
                    "geometry": make_valid(steep_slopes_gdf.geometry.union_all()),
                }
            )

        excl_gdf = gpd.GeoDataFrame(records, crs=TARGET_CRS)
        excl_gdf["excluded_area_ha"] = (excl_gdf.geometry.area / 10_000.0).round(1)
        return excl_gdf

    def filter_eligible_plots(
        self,
        field_blocks: gpd.GeoDataFrame,
        exclusion_zones: gpd.GeoDataFrame,
    ) -> gpd.GeoDataFrame:
        """
        Subtract all hard exclusion zones from agricultural field blocks, explode disconnected
        parts into strictly contiguous single polygons, remove narrow unbuildable road slivers,
        and filter fragments >= `min_viable_plot_ha`.
        """
        if field_blocks.crs.to_epsg() != TARGET_EPSG or exclusion_zones.crs.to_epsg() != TARGET_EPSG:
            raise ValueError(f"Both field_blocks and exclusion_zones must be in EPSG:{TARGET_EPSG}.")

        gross_total_ha = float(field_blocks.geometry.area.sum() / 10_000.0)

        # Explode exclusion MultiPolygons before overlay so Shapely STRtree spatial index stays tight!
        excl_exploded = exclusion_zones[["geometry"]].explode(index_parts=False).reset_index(drop=True)
        candidates = field_blocks.copy()
        candidates["geometry"] = candidates.geometry.apply(
            lambda g: make_valid(g) if not g.is_valid else g
        )

        # Spatial difference: Candidate Field Blocks MINUS Hard Exclusions
        diff_gdf = gpd.overlay(candidates, excl_exploded, how="difference", keep_geom_type=False)

        # Explode MultiPolygons into individual CONTIGUOUS Polygon candidates!
        # DE: Kritisch für die Bewertung zusammenhängender Flächen (> 5 ha): Zerschneidet ein
        # 500m-Puffer oder Fluss einen Schlag in zwei getrennte Teilflächen, muss jede Teilfläche
        # einzeln als zusammenhängendes Polygon bewertet werden.
        contiguous = diff_gdf.explode(index_parts=False).reset_index(drop=True)
        contiguous = contiguous[
            contiguous.geometry.notna()
            & ~contiguous.geometry.is_empty
            & (contiguous.geometry.geom_type == "Polygon")
        ].copy()

        # Calculate contiguous net buildable area in hectares
        contiguous["net_area_ha"] = (contiguous.geometry.area / 10_000.0).round(2)
        contiguous = contiguous[
            contiguous["net_area_ha"] >= self.criteria.min_viable_plot_ha
        ].copy()

        # Morphological buildability filter: require an interior core after 15m inward setback
        # (fence + perimeter access road) of at least 0.5 ha so paper-thin 10m roadside ribbons
        # created by buffer clipping are excluded!
        interior_core_ha = contiguous.geometry.buffer(-15.0).area / 10_000.0
        contiguous = contiguous[interior_core_ha >= 0.50].reset_index(drop=True)

        contiguous["plot_id"] = [f"NDH_PV_{i:03d}" for i in range(1, len(contiguous) + 1)]
        net_total_ha = float(contiguous["net_area_ha"].sum())

        logger.info(
            "Hard-constraint screening: %d raw field blocks (%.1f ha) -> %d contiguous buildable "
            "plots (%.1f ha net Weißfläche, %.1f%% area excluded).",
            len(field_blocks),
            gross_total_ha,
            len(contiguous),
            net_total_ha,
            100.0 * (1.0 - net_total_ha / max(gross_total_ha, 1.0)),
        )
        return contiguous


class SoftCriteriaScorer:
    """
    Multi-Criteria Decision Analysis (MCDA) Scoring Engine for remaining PV candidate plots:
    1. Contiguous Area Size (`> 5 ha` bonus, tailored to 5-10 MWp scale)
    2. South-Facing Terrain Orientation (`135° <= aspect <= 225°` bonus)
    3. Transport Infrastructure Proximity (`< 2 km` to A38 motorway or railways bonus)
    4. MV Grid Substation Proximity (`< 3 km` to nearest substation bonus)
    """

    def __init__(
        self,
        criteria: ScreeningCriteriaConfig = SCREENING_CRITERIA,
        plant_design: PlantDesignConfig = PLANT_DESIGN,
    ) -> None:
        self.criteria = criteria
        self.plant_design = plant_design

    def score_and_rank(
        self,
        plots_with_terrain: gpd.GeoDataFrame,
        substations: gpd.GeoDataFrame,
        motorway_a38: gpd.GeoDataFrame,
        railways: gpd.GeoDataFrame,
    ) -> gpd.GeoDataFrame:
        """Compute sub-scores, composite 0-100 score, and deterministic site rankings."""
        if plots_with_terrain.empty:
            raise RuntimeError("No eligible plots survived hard exclusions; check input layers.")

        df = plots_with_terrain.copy()

        # ---------------------------------------------------------------------
        # 1. Size Scoring: Bonus for contiguous areas > 5 hectares (5-10 MWp fit)
        # ---------------------------------------------------------------------
        areas = df["net_area_ha"].to_numpy(dtype=float)
        df["has_size_bonus"] = areas > self.criteria.bonus_contiguous_area_ha
        df["score_size"] = np.round(self._compute_size_score(areas), 4)

        # Estimate installable DC capacity (MWp) assuming ~0.92 MWp/ha net land efficiency,
        # capped at target 10.0 MWp project scope (sub-parcel lease on larger agricultural blocks)
        df["planned_capacity_mwp"] = np.round(
            np.clip(areas * 0.92, 0.0, self.plant_design.target_capacity_mwp), 2
        )

        # ---------------------------------------------------------------------
        # 2. Orientation Scoring: Bonus for south-facing slopes (135° - 225°)
        # ---------------------------------------------------------------------
        aspects = df["mean_aspect_deg"].to_numpy(dtype=float)
        slopes = df["mean_slope_pct"].to_numpy(dtype=float)
        is_south_sloped = (
            (slopes >= 0.5)
            & (aspects >= self.criteria.optimal_aspect_min_deg)
            & (aspects <= self.criteria.optimal_aspect_max_deg)
        )
        df["has_south_bonus"] = is_south_sloped
        df["score_orientation"] = np.round(
            self._compute_orientation_score(aspects, slopes), 4
        )

        # ---------------------------------------------------------------------
        # 3. Infrastructure Scoring: Bonus for proximity (< 2 km) to A38 or railways
        # ---------------------------------------------------------------------
        a38_union = motorway_a38.geometry.union_all()
        rail_union = railways.geometry.union_all()

        dist_a38_m = df.geometry.distance(a38_union).to_numpy(dtype=float)
        dist_rail_m = df.geometry.distance(rail_union).to_numpy(dtype=float)
        dist_transport_m = np.minimum(dist_a38_m, dist_rail_m)

        df["dist_a38_m"] = np.round(dist_a38_m, 1)
        df["dist_railway_m"] = np.round(dist_rail_m, 1)
        df["dist_transport_min_m"] = np.round(dist_transport_m, 1)
        df["has_infra_bonus"] = dist_transport_m < self.criteria.transport_corridor_max_dist_m
        df["score_infrastructure"] = np.round(
            self._compute_infra_score(dist_transport_m), 4
        )

        # ---------------------------------------------------------------------
        # 4. Grid Scoring: Bonus for proximity (< 3 km) to nearest MV substation
        # ---------------------------------------------------------------------
        nearest_ids: List[str] = []
        nearest_names: List[str] = []
        nearest_x: List[float] = []
        nearest_y: List[float] = []
        dist_sub_list: List[float] = []

        sub_geoms = list(substations.geometry)
        sub_ids = list(substations["substation_id"].astype(str))
        sub_names = list(substations["name"].astype(str))

        for geom in df.geometry:
            dists = [float(geom.distance(sg)) for sg in sub_geoms]
            best_idx = int(np.argmin(dists))
            best_pt = sub_geoms[best_idx].centroid
            dist_sub_list.append(round(dists[best_idx], 1))
            nearest_ids.append(sub_ids[best_idx])
            nearest_names.append(sub_names[best_idx])
            nearest_x.append(round(float(best_pt.x), 2))
            nearest_y.append(round(float(best_pt.y), 2))

        dist_sub_arr = np.array(dist_sub_list, dtype=float)
        df["nearest_substation_id"] = nearest_ids
        df["nearest_substation_name"] = nearest_names
        df["substation_easting_m"] = nearest_x
        df["substation_northing_m"] = nearest_y
        df["dist_substation_m"] = dist_sub_arr
        df["has_grid_bonus"] = dist_sub_arr < self.criteria.substation_max_dist_m
        df["score_grid"] = np.round(self._compute_grid_score(dist_sub_arr), 4)

        # ---------------------------------------------------------------------
        # 5. Composite MCDA Score (0 - 100) & Deterministic Ranking
        # ---------------------------------------------------------------------
        composite_0_1 = (
            self.criteria.weight_grid_proximity * df["score_grid"]
            + self.criteria.weight_area_size * df["score_size"]
            + self.criteria.weight_transport_corridor * df["score_infrastructure"]
            + self.criteria.weight_south_orientation * df["score_orientation"]
        )
        df["composite_score"] = np.round(composite_0_1 * 100.0, 2)

        df = df.sort_values(
            by=["composite_score", "dist_substation_m", "net_area_ha"],
            ascending=[False, True, False],
        ).reset_index(drop=True)
        df["rank"] = np.arange(1, len(df) + 1)

        return df

    def _compute_size_score(self, areas_ha: np.ndarray) -> np.ndarray:
        """
        Contiguous area utility curve:
        - <= 5.0 ha: No >5 ha bonus (0.10 .. 0.35)
        - > 5.0 .. 15.0 ha: Full >5 ha bonus + optimal 5-10 MWp parcel sizing (0.80 .. 1.00,
          peaking at 1.00 across 6.5 - 13.5 ha -> ~6 - 10 MWp without parcel subdivision)
        - > 15.0 ha: Retains >5 ha bonus (0.86 .. 0.80) requiring partial sub-lease ("Teilpacht")
        """
        thr = self.criteria.bonus_contiguous_area_ha
        scores = np.zeros_like(areas_ha, dtype=float)

        small = areas_ha <= thr
        scores[small] = 0.10 + 0.25 * np.clip(areas_ha[small] / thr, 0.0, 1.0)

        ideal_ramp = (areas_ha > thr) & (areas_ha < 6.5)
        scores[ideal_ramp] = 0.80 + 0.20 * ((areas_ha[ideal_ramp] - thr) / 1.5)

        sweet_spot = (areas_ha >= 6.5) & (areas_ha <= 14.0)
        scores[sweet_spot] = 1.00

        oversized = areas_ha > 14.0
        scores[oversized] = np.clip(0.88 - 0.0015 * (areas_ha[oversized] - 14.0), 0.78, 0.88)
        return scores

    def _compute_orientation_score(
        self, aspects_deg: np.ndarray, slopes_pct: np.ndarray
    ) -> np.ndarray:
        """
        Terrain orientation utility curve:
        - South-facing slope (135° <= aspect <= 225° and slope >= 0.5%): Bonus [0.85 .. 1.00],
          peaking at 1.00 for due South (180°).
        - Flat alluvial ground (slope < 0.5%): 0.65 (easy construction, zero terrain shading).
        - East/West slopes (45°-135° or 225°-315°): 0.40.
        - North-facing slopes (<45° or >315°): 0.12 (penalized for winter row self-shading).
        """
        scores = np.full_like(aspects_deg, 0.40, dtype=float)

        flat_mask = (slopes_pct < 0.5) | (aspects_deg < 0.0)
        scores[flat_mask] = 0.65

        south_mask = (
            ~flat_mask
            & (aspects_deg >= self.criteria.optimal_aspect_min_deg)
            & (aspects_deg <= self.criteria.optimal_aspect_max_deg)
        )
        # Cosine alignment peaking at 180° (due South)
        scores[south_mask] = 0.85 + 0.15 * np.cos(
            np.radians(aspects_deg[south_mask] - 180.0)
        )

        north_mask = ~flat_mask & ((aspects_deg < 45.0) | (aspects_deg > 315.0))
        scores[north_mask] = 0.12
        return scores

    def _compute_infra_score(self, dist_m: np.ndarray) -> np.ndarray:
        """
        A38 / Railway proximity utility curve (< 2,000 m bonus):
        - <= 500 m (EEG § 37 Abs. 1 Nr. 2c privileged 500m corridor): 0.95 .. 1.00
        - 500 m .. 2,000 m (< 2 km bonus zone): 0.95 -> 0.65
        - > 2,000 m: No bonus, decays 0.25 -> 0.00 by 6,000 m
        """
        max_d = self.criteria.transport_corridor_max_dist_m
        scores = np.zeros_like(dist_m, dtype=float)

        eeg_band = dist_m <= 500.0
        scores[eeg_band] = 1.00 - 0.05 * (dist_m[eeg_band] / 500.0)

        bonus_band = (dist_m > 500.0) & (dist_m < max_d)
        scores[bonus_band] = 0.95 - 0.30 * ((dist_m[bonus_band] - 500.0) / (max_d - 500.0))

        far_band = dist_m >= max_d
        scores[far_band] = np.clip(0.25 * (1.0 - (dist_m[far_band] - max_d) / 4000.0), 0.0, 0.25)
        return scores

    def _compute_grid_score(self, dist_m: np.ndarray) -> np.ndarray:
        """
        MV Substation proximity utility curve (< 3,000 m bonus):
        - < 3,000 m (< 3 km bonus zone): 1.00 (at 0 m) -> 0.65 (at 3,000 m)
        - >= 3,000 m: No bonus, decays 0.25 -> 0.00 by 8,000 m
        """
        max_d = self.criteria.substation_max_dist_m
        scores = np.zeros_like(dist_m, dtype=float)

        bonus_band = dist_m < max_d
        scores[bonus_band] = 1.00 - 0.35 * (dist_m[bonus_band] / max_d)

        far_band = dist_m >= max_d
        scores[far_band] = np.clip(0.25 * (1.0 - (dist_m[far_band] - max_d) / 5000.0), 0.0, 0.25)
        return scores


class SiteScreeningPipeline:
    """
    Master Facade for Phase 2 GIS Site Screening, MCDA Scoring & Output Export.
    Zentrale Orchestrierungsklasse für Phase 2 (Weißflächenanalyse, Scoring & Top-5-Export).
    """

    def __init__(
        self,
        criteria: ScreeningCriteriaConfig = SCREENING_CRITERIA,
        plant_design: PlantDesignConfig = PLANT_DESIGN,
        processed_dir: Path = DATA_PROCESSED_DIR,
        outputs_dir: Path = OUTPUTS_DIR,
    ) -> None:
        self.criteria = criteria
        self.plant_design = plant_design
        self.processed_dir = processed_dir
        self.outputs_dir = outputs_dir
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.outputs_dir.mkdir(parents=True, exist_ok=True)

    def run(
        self,
        bundle: Phase1DataBundle,
        render_map: bool = True,
    ) -> Phase2ScreeningResult:
        logger.info("=" * 72)
        logger.info("PHASE 2: Starting GIS Hard-Constraint Screening & MCDA Site Scoring")
        logger.info("=" * 72)

        # 1. DGM Slope & Aspect calculation via rasterio + numpy.gradient
        terrain = TerrainAnalyzer(
            dgm_path=bundle.dgm_path,
            max_slope_pct=self.criteria.max_slope_pct,
            aspect_min_deg=self.criteria.optimal_aspect_min_deg,
            aspect_max_deg=self.criteria.optimal_aspect_max_deg,
        )
        steep_slopes_gdf = terrain.extract_steep_slope_polygons()

        # 2. Hard exclusions (500 m settlement buffer, forests, water, TLUBN protected, >15% slope)
        screener = HardConstraintScreener(self.criteria, self.processed_dir)
        exclusion_zones = screener.build_exclusion_layers(bundle, steep_slopes_gdf)
        eligible_plots = screener.filter_eligible_plots(bundle.field_blocks, exclusion_zones)

        # 3. Enrich surviving buildable plots with zonal slope & aspect metrics
        plots_with_terrain = terrain.enrich_plots_with_terrain_stats(eligible_plots)

        # 4. Score & rank remaining plots across the 4 soft constraints
        scorer = SoftCriteriaScorer(self.criteria, self.plant_design)
        all_ranked = scorer.score_and_rank(
            plots_with_terrain=plots_with_terrain,
            substations=bundle.substations,
            motorway_a38=bundle.motorway_a38,
            railways=bundle.railways,
        )
        top5 = all_ranked.head(5).copy().reset_index(drop=True)

        # 5. Export GeoJSONs & CSV summary
        excl_path = self.processed_dir / "exclusion_zones_epsg25832.geojson"
        exclusion_zones.to_file(excl_path, driver="GeoJSON")

        all_ranked_path = self.outputs_dir / "all_ranked_pv_sites_nordhausen.geojson"
        all_ranked.to_file(all_ranked_path, driver="GeoJSON")

        top5_path = self.outputs_dir / "top5_pv_sites_nordhausen.geojson"
        top5.to_file(top5_path, driver="GeoJSON")

        summary_csv_path = self.outputs_dir / "top5_pv_sites_summary.csv"
        top5.drop(columns=["geometry"]).to_csv(summary_csv_path, index=False)

        map_path: Path | None = None
        if render_map:
            from src.gis.visualization import ScreeningMapRenderer

            renderer = ScreeningMapRenderer(outputs_dir=self.outputs_dir)
            map_path = renderer.render_screening_map(
                bundle=bundle,
                terrain=terrain,
                exclusion_zones=exclusion_zones,
                all_ranked_sites=all_ranked,
                top5_sites=top5,
            )

        logger.info(
            "PHASE 2 COMPLETE: Top #1 Site = %s (%.2f ha, %.2f MWp, Score %.2f/100, %.0f m to UW).",
            top5.iloc[0]["plot_id"],
            top5.iloc[0]["net_area_ha"],
            top5.iloc[0]["planned_capacity_mwp"],
            top5.iloc[0]["composite_score"],
            top5.iloc[0]["dist_substation_m"],
        )

        return Phase2ScreeningResult(
            exclusion_zones=exclusion_zones,
            steep_slopes=steep_slopes_gdf,
            all_ranked_sites=all_ranked,
            top5_sites=top5,
            top5_geojson_path=top5_path,
            summary_csv_path=summary_csv_path,
            exclusion_geojson_path=excl_path,
            map_image_path=map_path,
        )
